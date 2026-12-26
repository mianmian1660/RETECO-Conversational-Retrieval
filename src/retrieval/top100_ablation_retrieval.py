"""RETECO 2a 消融 R 覆盖诊断：候选池定义、覆盖指标与只读 BM25/BGE 复用。

实现计划 §7「R · 五个覆盖诊断」与 §8.1 评测口径：
- 五个仅覆盖条件：R-base（旧 BGE 锁定 100 + 混合补位 50）、R-dense
  （完整历史 BGE 前 150）、R-current（仅当前问题 BGE 前 150）、R-lex
  （完整历史 BM25 前 150，正分不足时按语料顺序补零分未选文档并披露）、
  R-rrf（原权重加权 RRF 前 150，不锁定 BGE）。
- R-base 必须逐轮重放旧 joint_hybrid.select_candidate_pool，并与旧来源
  S/shared/train/<domain>/candidates.jsonl 的文档顺序及
  candidates.meta.json 的 candidate_hash 完全一致，否则立即失败。
- 只读取旧来源 S：查询、候选表、BGE 检索排名、Train 标签、官方 qrels 与只读
  BM25 joblib 缓存；绝不读取 Dev 标签/Dev 预测，绝不修改 S 或在其中补写缓存。
- 所有新产物只写入调用方给定的输出根；先原子写临时文件再替换。
- R-lex 零分补位规则只应用于 R-lex，并在每个 NPZ/meta 与全局
  coverage.json 中同时给出补位披露与不补位指标。

对外稳定接口：
    load_domain_inputs(cfg, S, domain) -> dict
    pool_for_condition(condition_id, inputs, cfg=None, ...) -> dict
    coverage_metrics(cfg, S, domain, pools, predictions_root=None) -> dict
    build_coverage(root, cfg, *, source_root=None, domains=None,
                   resume=True, workers=1, predictions_root=None) -> dict
    rrf_top150(views_topk, weights, rrf_k=60, depth=150) -> dict
    bm25_top150_padded(scores, corpus_ids, docs=None, limit=150) -> dict
    cli_main(argv=None) -> dict

关键约束：
- 缺文件、签名/哈希不一致、池不足、重复文档一律显式抛错，不静默跳过。
- 浮点 nDCG 上限与覆盖率用 float64 计算，落盘按任务约定存 float32。
- 覆盖率宏平均先在域内逐轮平均，再对域等权平均；全量标准运行为 11 域。
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common.base as C  # noqa: E402
import common.joint as J  # noqa: E402
import common.top100 as T  # noqa: E402
from retrieval import joint_hybrid as H  # noqa: E402

SCHEMA_COVERAGE = 'top100-ablation-coverage-v1'
SCHEMA_DOMAIN_META = 'top100-ablation-coverage-domain-v1'
SCHEMA_CONDITION_META = 'top100-ablation-coverage-condition-v1'
SCHEMA_BM25_CACHE = 'top100-ablation-bm25-cache-v1'
SCHEMA_POOL = 'top100-ablation-coverage-pool-v1'
SCHEMA_SIGNATURE = 'top100-ablation-coverage-signature-v1'

CONDITION_IDS = ('R-base', 'R-dense', 'R-current', 'R-lex', 'R-rrf')
DEFAULT_COVERAGE_ROWS = (
    {'id': 'R-base', 'group': 'R', 'priority': 'P1', 'compute': 'coverage_only',
     'pool_source': 'locked100_plus50', 'change': '现有 BGE 锁定 100 加混合补位 50',
     'compare_to': None},
    {'id': 'R-dense', 'group': 'R', 'priority': 'P1', 'compute': 'coverage_only',
     'pool_source': 'dense_full_150', 'change': '完整历史 BGE 前 150',
     'compare_to': 'R-base'},
    {'id': 'R-current', 'group': 'R', 'priority': 'P1', 'compute': 'coverage_only',
     'pool_source': 'dense_current_150', 'change': '仅当前问题 BGE 前 150',
     'compare_to': 'R-dense'},
    {'id': 'R-lex', 'group': 'R', 'priority': 'P1', 'compute': 'coverage_only',
     'pool_source': 'bm25_full_150', 'change': '完整历史 BM25 前 150',
     'compare_to': 'R-base'},
    {'id': 'R-rrf', 'group': 'R', 'priority': 'P1', 'compute': 'coverage_only',
     'pool_source': 'rrf_150', 'change': '原权重 RRF 前 150，不锁定',
     'compare_to': 'R-base'},
)
POOL_SIZE = 150
BASE_DEPTH = 100
TOP10 = 10
SUPPLEMENT_BASE = 'bge_top100'
DEFAULT_SUPPLEMENT_SOURCES = ('hunter_rrf', 'hunter_extended_views', 'bge_101_plus')
DEFAULT_VIEWS = ('b1', 'b0', 'bl', 'df', 'dc')
DEFAULT_WEIGHTS_T1 = {'b1': 1.0, 'df': 1.5}
DEFAULT_WEIGHTS_T2 = {'b1': 0.8, 'b0': 0.4, 'bl': 0.4, 'df': 1.5, 'dc': 0.7}
DEFAULT_LEXICAL_INDEX_ROOT = 'runs/method-sweep-20261202'
DEFAULT_LEX_PADDING_POLICY = (
    'pad with full-corpus unselected zero-score docs in original corpus order; '
    'disclose; also report unpadded'
)

REQUIRED_NPZ_KEYS = (
    'topics', 'doc_ids', 'recall150', 'h_pool', 'R', 'no_positive',
    'ceiling10', 'padded', 'padded_count', 'unpadded_len',
    'unpadded_recall150', 'unpadded_h_pool', 'unpadded_ceiling10',
    'unpadded_no_positive', 'base_lost_positives', 'base_gained_positives',
    'base_h_pool',
)
OPTIONAL_RBASE_KEYS = ('supplement_source',)


def utc_now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def _plain_cfg(cfg: Mapping[str, Any]) -> dict:
    return {str(k): copy.deepcopy(v) for k, v in dict(cfg).items()
            if not str(k).startswith('_')}


def config_canonical_sha(cfg: Mapping[str, Any]) -> str:
    return J.fingerprint(_plain_cfg(cfg))


def config_raw_sha(cfg: Mapping[str, Any]) -> str | None:
    p = cfg.get('_config_path')
    if p:
        path = Path(str(p))
        if not path.is_absolute() and not path.is_file():
            alt = J.REPO / path
            if alt.is_file():
                path = alt
        if path.is_file():
            return J.sha256_file(path)
    return None


def _coverage_rows(cfg: Mapping[str, Any]) -> list[dict]:
    raw = cfg.get('coverage_only')
    if not raw:
        return [dict(r) for r in DEFAULT_COVERAGE_ROWS]
    if not isinstance(raw, list):
        raise ValueError('coverage_only 必须为列表')
    rows = [dict(r) for r in raw]
    ids = [str(r.get('id')) for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f'coverage_only ID 重复: {ids}')
    if set(ids) != set(CONDITION_IDS):
        raise ValueError(f'coverage_only 必须包含 {CONDITION_IDS}，收到 {ids}')
    out = []
    for r in rows:
        if r.get('compute') not in (None, 'coverage_only'):
            raise ValueError(f'{r.get("id")}: compute 必须为 coverage_only')
        out.append(r)
    return out


def _coverage_row_map(cfg: Mapping[str, Any]) -> dict[str, dict]:
    return {str(r['id']): r for r in _coverage_rows(cfg)}


def _hybrid_params(cfg: Mapping[str, Any]) -> dict:
    hy = cfg.get('hybrid') or {}
    cand = cfg.get('candidate') or {}
    pool_size = int(cand.get('pool_size', hy.get('pool_size', POOL_SIZE)))
    if pool_size != POOL_SIZE:
        raise ValueError(f'R 覆盖池固定为 {POOL_SIZE}，配置为 {pool_size}')
    retrieval_depth = int(hy.get('depth', 300))
    if retrieval_depth < 300:
        raise ValueError(f'R 覆盖要求检索深度 >= 300，配置为 {retrieval_depth}')
    rrf_k = float(hy.get('rrf_k', 60.0))
    if not math.isfinite(rrf_k) or rrf_k <= 0.0:
        raise ValueError(f'rrf_k 非法: {rrf_k!r}')
    weights_t1 = dict(hy.get('weights_first_turn') or DEFAULT_WEIGHTS_T1)
    weights_t2 = dict(hy.get('weights_follow_up') or DEFAULT_WEIGHTS_T2)
    for name, w in list(weights_t1.items()) + list(weights_t2.items()):
        if name not in DEFAULT_VIEWS:
            raise ValueError(f'RRF 视图非法: {name!r}')
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(float(w)):
            raise ValueError(f'{name}: 权重非法 {w!r}')
    locked_bge = int(cand.get('locked_bge', BASE_DEPTH))
    supplement_count = int(cand.get('hybrid_supplement', 50))
    if locked_bge < 0 or supplement_count < 0:
        raise ValueError(f'locked_bge/supplement_count 不能为负: {locked_bge}/{supplement_count}')
    if locked_bge + supplement_count < pool_size:
        raise ValueError(
            f'locked_bge+supplement_count={locked_bge + supplement_count} < {pool_size}')
    primary_pool_depth = int(hy.get('primary_pool_depth', BASE_DEPTH))
    if primary_pool_depth < 1:
        raise ValueError(f'primary_pool_depth 非法: {primary_pool_depth}')
    lex_root = hy.get('lexical_index_root', DEFAULT_LEXICAL_INDEX_ROOT)
    lex_path = Path(str(lex_root))
    if not lex_path.is_absolute():
        lex_path = J.REPO / lex_path
    return {
        'pool_size': pool_size,
        'retrieval_depth': retrieval_depth,
        'rrf_k': rrf_k,
        'weights_first_turn': {str(k): float(v) for k, v in weights_t1.items()},
        'weights_follow_up': {str(k): float(v) for k, v in weights_t2.items()},
        'locked_bge': locked_bge,
        'supplement_count': supplement_count,
        'primary_pool_depth': primary_pool_depth,
        'lexical_index_root': str(lex_path),
        'supplement_sources': tuple(
            str(x) for x in (hy.get('supplement_order') or DEFAULT_SUPPLEMENT_SOURCES)),
        'lex_padding_policy': str(
            ((cfg.get('ablation') or {}).get('coverage') or {}).get(
                'lex_zero_padding', DEFAULT_LEX_PADDING_POLICY)),
    }


def _require_cfg(cfg: Mapping[str, Any] | None) -> dict:
    if cfg is None:
        raise ValueError('cfg 不能为空')
    return dict(cfg)


# --------------------------------------------------------------------------- 纯排序辅助

def rrf_top150(views_topk: Mapping[str, tuple[np.ndarray, np.ndarray]],
               weights: Mapping[str, float], rrf_k: float = 60.0,
               depth: int = POOL_SIZE) -> dict:
    """加权 RRF：Σ w/(rrf_k + rank)，rank 为视图内 1-based 名次。

    与 joint_hybrid.select_candidate_pool 的 RRF 实现逐项一致：只累加 w>0 的视图；
    按 (-score, 语料下标) 排序，即同分时较小语料下标在前；不做 BGE 前百锁定。
    返回 dict: doc_indices, scores, rrf_map, rrf_ranked, depth（不要求一定填满）。
    """
    depth = int(depth)
    if depth < 1:
        raise ValueError(f'depth 必须 >= 1，收到 {depth}')
    rrf_k = float(rrf_k)
    if not math.isfinite(rrf_k) or rrf_k < 0.0:
        raise ValueError(f'rrf_k 非法: {rrf_k!r}')
    rank_maps: dict[str, dict[int, int]] = {}
    needed: set[str] = set()
    for name, w in weights.items():
        w = float(w)
        if not math.isfinite(w):
            raise ValueError(f'{name}: 权重非有限 {w!r}')
        if w <= 0.0:
            continue
        name = str(name)
        if name not in views_topk:
            raise KeyError(f'RRF 缺少视图: {name}')
        needed.add(name)
    for name in needed:
        idxs, scs = views_topk[name]
        idxs_arr = np.asarray(idxs)
        scs_arr = np.asarray(scs)
        if idxs_arr.ndim != 1 or scs_arr.ndim != 1:
            raise ValueError(f'{name}: 视图数组必须为一维')
        if len(idxs_arr) != len(scs_arr):
            raise ValueError(f'{name}: 视图 rank/score 长度不一致 {len(idxs_arr)} != {len(scs_arr)}')
        idx_list = [int(x) for x in idxs_arr.tolist()]
        if len(set(idx_list)) != len(idx_list):
            raise ValueError(f'{name}: 视图内出现重复文档下标')
        if any(i < 0 for i in idx_list):
            raise ValueError(f'{name}: 视图内出现负文档下标')
        rank_maps[name] = {doc_idx: rk for rk, doc_idx in enumerate(idx_list, 1)}
    rrf_map: dict[int, float] = {}
    # 按 weights 插入顺序累加，保证与 select_candidate_pool 浮点求和顺序一致。
    for name, w in weights.items():
        w = float(w)
        if w <= 0.0:
            continue
        for doc_idx, rk in rank_maps[str(name)].items():
            rrf_map[doc_idx] = rrf_map.get(doc_idx, 0.0) + w / (rrf_k + float(rk))
    rrf_ranked = sorted(rrf_map.items(), key=lambda x: (-x[1], x[0]))
    top = rrf_ranked[:depth]
    doc_indices = np.asarray([d for d, _ in top], dtype=np.int64)
    scores = np.asarray([s for _, s in top], dtype=np.float64)
    return {
        'doc_indices': doc_indices,
        'scores': scores,
        'rrf_map': rrf_map,
        'rrf_ranked': rrf_ranked,
        'depth': depth,
    }


def _bm25_order_indices(scores: np.ndarray) -> dict:
    """完整历史 BM25 分数排序：正分降序（同分按语料下标升），记录正分总数。"""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f'BM25 scores 必须为一维，收到 {arr.shape}')
    if not np.isfinite(arr).all():
        raise ValueError('BM25 scores 含非有限值')
    if (arr < 0.0).any():
        raise ValueError(f'BM25 scores 含负值（最小 {float(arr.min())!r}），拒绝零分补位语义')
    pos_idx = np.flatnonzero(arr > 0.0)
    if len(pos_idx) > 0:
        pos_sorted = pos_idx[np.lexsort((pos_idx, -arr[pos_idx]))]
    else:
        pos_sorted = np.empty(0, dtype=np.int64)
    return {
        'scores': arr,
        'positive_indices': pos_sorted.astype(np.int64),
        'positive_total': int(len(pos_sorted)),
    }


def bm25_top150_padded(scores: Sequence[float] | np.ndarray,
                       corpus_ids: Sequence[str],
                       docs: Sequence[str] | None = None,
                       limit: int = POOL_SIZE) -> dict:
    """完整历史 BM25 前 150 与零分补位（只用于 R-lex）。

    scores 为按官方语料顺序排列的全库 BM25 分数；corpus_ids 为等长文档 ID。
    - 正分文档按分数降序、同分按语料下标升序；docs=None 时取正分前 limit 篇。
    - 若 docs 给定，视为已按正分排好的未补位列表（必须为语料子集且无重复）。
    - 不足 limit 时，按语料原顺序补入未选中且分数恰为 0 的文档；
      若零分文档仍不足则抛出 ValueError（不伪造、不使用标签）。
    返回 padded/unpadded 两种列表与补齐计数。
    """
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f'scores 必须为一维，收到 {arr.shape}')
    ids = [str(x) for x in corpus_ids]
    if len(ids) != len(arr):
        raise ValueError(f'corpus_ids 长度 {len(ids)} != scores 长度 {len(arr)}')
    if any(not x for x in ids):
        raise ValueError('corpus_ids 含空字符串')
    if len(set(ids)) != len(ids):
        raise ValueError('corpus_ids 含重复文档')
    limit = int(limit)
    if limit < 1:
        raise ValueError(f'limit 必须 >= 1，收到 {limit}')
    order = _bm25_order_indices(arr)
    positive_indices = order['positive_indices']
    positive_total = order['positive_total']
    index_of = {doc_id: i for i, doc_id in enumerate(ids)}
    if docs is None:
        unpadded_indices = positive_indices[:limit].astype(np.int64)
    else:
        given = [str(d) for d in docs]
        if len(set(given)) != len(given):
            raise ValueError('docs 含重复文档')
        missing = [d for d in given if d not in index_of]
        if missing:
            raise ValueError(f'docs 含语料外文档: {missing[:3]}')
        if len(given) > limit:
            raise ValueError(f'docs 长度 {len(given)} 超过 limit={limit}')
        unpadded_indices = np.asarray([index_of[d] for d in given], dtype=np.int64)
    if len(ids) < limit:
        raise ValueError(f'语料仅 {len(ids)} 篇，不足 limit={limit}')
    selected = set(int(i) for i in unpadded_indices.tolist())
    padded_indices: list[int] = []
    if len(unpadded_indices) < limit:
        for i in range(len(ids)):
            if len(padded_indices) >= limit - len(unpadded_indices):
                break
            if i in selected:
                continue
            if arr[i] == 0.0:
                padded_indices.append(i)
                selected.add(i)
        if len(unpadded_indices) + len(padded_indices) < limit:
            raise ValueError(
                f'零分未选文档不足，无法补到 {limit}: 已有 {len(unpadded_indices)} 正分, '
                f'仅找到 {len(padded_indices)} 零分')
    final_indices = np.asarray(
        [int(i) for i in unpadded_indices.tolist()] + padded_indices, dtype=np.int64)
    if len(final_indices) != limit:
        raise ValueError(f'最终池长度 {len(final_indices)} != {limit}')
    if len(set(final_indices.tolist())) != limit:
        raise ValueError('最终池存在重复文档')
    unpadded_docs = [ids[int(i)] for i in unpadded_indices.tolist()]
    padded_docs = [ids[int(i)] for i in padded_indices]
    final_docs = [ids[int(i)] for i in final_indices.tolist()]
    return {
        'docs': final_docs,
        'doc_indices': final_indices,
        'unpadded_docs': unpadded_docs,
        'unpadded_indices': unpadded_indices,
        'padded_docs': padded_docs,
        'padded_indices': np.asarray(padded_indices, dtype=np.int64),
        'padded_count': int(len(padded_indices)),
        'unpadded_len': int(len(unpadded_indices)),
        'positive_total': int(positive_total),
        'limit': limit,
    }


# --------------------------------------------------------------------------- 只读来源加载

def _sha_or_none(path: Path) -> str | None:
    return J.sha256_file(path) if path.is_file() else None


def _read_supplement_sources(cand_path: Path, topics: Sequence[str],
                             docs150: Sequence[Sequence[str]],
                             allowed_sources: Iterable[str]) -> np.ndarray:
    """按 topic + merged_rank 对齐读取 S/candidates.jsonl 的 supplement_source。"""
    allowed = {str(x) for x in allowed_sources} | {SUPPLEMENT_BASE}
    topic_set = {str(t) for t in topics}
    raw = J.read_jsonl(cand_path)
    buckets: dict[str, list[tuple[int, str, str]]] = {}
    for lineno, item in enumerate(raw, 1):
        if not isinstance(item, Mapping):
            raise ValueError(f'{cand_path}:{lineno}: 候选行不是对象')
        topic = str(item.get('topic', ''))
        if topic not in topic_set:
            raise ValueError(f'{cand_path}:{lineno}: 未知 topic {topic!r}')
        for field in ('doc_id', 'merged_rank', 'supplement_source'):
            if field not in item:
                raise ValueError(f'{cand_path}:{lineno}: 缺少字段 {field}')
        try:
            rank = int(item['merged_rank'])
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f'{cand_path}:{lineno}: merged_rank 非法') from exc
        source = str(item['supplement_source'])
        if source not in allowed:
            raise ValueError(f'{cand_path}:{lineno}: 未知 supplement_source {source!r}')
        buckets.setdefault(topic, []).append((rank, str(item['doc_id']), source))
    out: list[list[str]] = []
    topic_pos = {str(t): i for i, t in enumerate(topics)}
    if set(buckets) != set(topics):
        raise ValueError(
            f'{cand_path}: topic 集合不一致。missing={sorted(set(topics) - set(buckets))[:3]}, '
            f'extra={sorted(set(buckets) - set(topics))[:3]}')
    for topic in topics:
        entries = buckets[topic]
        if len(entries) != POOL_SIZE:
            raise ValueError(f'{cand_path}/{topic}: 候选行数 {len(entries)} != {POOL_SIZE}')
        entries.sort(key=lambda x: x[0])
        if [e[0] for e in entries] != list(range(1, POOL_SIZE + 1)):
            raise ValueError(f'{cand_path}/{topic}: merged_rank 非 1..{POOL_SIZE} 连续')
        expected_docs = list(docs150[topic_pos[topic]])
        got_docs = [e[1] for e in entries]
        if got_docs != expected_docs:
            raise ValueError(
                f'{cand_path}/{topic}: doc_id 顺序与候选表不一致 '
                f'first={next((i for i, (a, b) in enumerate(zip(got_docs, expected_docs)) if a != b), None)}')
        out.append([e[2] for e in entries])
    return np.asarray(out, dtype=str)


def load_domain_inputs(cfg: Mapping[str, Any] | None, S: Path | str, domain: str) -> dict:
    """只读加载一个域的 Train 查询、语料、Train 标签、qrels 正例与 BGE 检索排名。

    返回字典（稳定字段）：
      domain, split, rows, topics, corpus_ids, corpus_texts, doc_index,
      labels{y,R,H,topics,label_sha,...}, y, R, H, positives（每轮全库正例 frozenset）,
      qrels_filtered{domain: {topic: {doc: rel}}},
      candidates{docs150, supplement_source, meta, meta_path, candidate_hash, queries_hash},
      bge_views{full:{topic:{doc_ids,scores,doc_indices}}, current:{...}},
      bge_depth, queries_hash, corpus_sha256, source_hashes, cfg。
    """
    ccfg = _require_cfg(cfg)
    S = Path(S)
    domain = str(domain)
    if not domain:
        raise ValueError('domain 不能为空')
    if not S.is_dir():
        raise FileNotFoundError(f'只读来源根不存在: {S}')
    queries_path = S / 'shared' / 'train' / domain / 'queries.json'
    if not queries_path.is_file():
        raise FileNotFoundError(f'缺少只读 S 查询表: {queries_path}')
    rows = T.load_queries_source(S, 'train', domain, ccfg)
    topics = [str(r['topic']) for r in rows]
    queries_hash = J.query_keys_hash(rows)

    corpus_ids, corpus_texts = J.corpus(domain, ccfg)
    if len(corpus_ids) != len(set(corpus_ids)):
        raise ValueError(f'{domain}: 语料存在重复 doc_id')
    doc_index = {d: i for i, d in enumerate(corpus_ids)}
    if any(not d for d in corpus_ids):
        raise ValueError(f'{domain}: 语料含空 doc_id')

    cand_rows, docs150, cand_qhash, cand_hash = T.load_candidate_table(
        S, 'train', domain, ccfg)
    if [str(r['topic']) for r in cand_rows] != topics or cand_qhash != queries_hash:
        raise ValueError(f'{domain}: 候选表按查询加载后 topic/query_hash 不一致')
    base_dir = S / 'shared' / 'train' / domain
    cand_path = base_dir / 'candidates.jsonl'
    cand_meta_path = base_dir / 'candidates.meta.json'
    cand_meta = J.read_json(cand_meta_path)
    if str(cand_meta.get('candidate_hash')) != cand_hash:
        raise ValueError(f'{domain}: candidates.meta candidate_hash 与重算不一致')
    params = _hybrid_params(ccfg)
    supplement_source = _read_supplement_sources(
        cand_path, topics, [list(x) for x in docs150.tolist()],
        params['supplement_sources'])

    labels = T.load_train_labels(S, ccfg, domain)
    if list(labels['topics']) != topics:
        raise ValueError(f'{domain}: labels topics 与 queries 不一致')
    filtered = J.filtered_judgments(domain, 'train', topics, ccfg)
    positives: list[frozenset[str]] = []
    y = np.asarray(labels['y'], dtype=np.uint8)
    R = np.asarray(labels['R'], dtype=np.int32)
    for i, topic in enumerate(topics):
        judged = filtered.get(topic, {})
        pos = frozenset(str(d) for d, rel in judged.items() if int(rel) > 0)
        if len(pos) != int(R[i]):
            raise ValueError(
                f'{domain}/{topic}: labels R={int(R[i])} 与 filtered_judgments 正例数 {len(pos)} 不一致')
        expected_y = np.asarray([1 if d in pos else 0 for d in docs150[i].tolist()],
                                dtype=np.uint8)
        if not np.array_equal(y[i], expected_y):
            bad = next((j for j in range(POOL_SIZE) if int(y[i, j]) != int(expected_y[j])), None)
            raise ValueError(f'{domain}/{topic}: labels y 与 qrels/doc_ids 不一致，首个位置 {bad}')
        positives.append(pos)
    H = np.asarray(labels['H'], dtype=np.int32)
    if not np.array_equal(H, y.sum(axis=1, dtype=np.int32)):
        raise ValueError(f'{domain}: labels H 与 y.sum 不一致')

    bge_path = base_dir / 'bge_rankings.json'
    if not bge_path.is_file():
        raise FileNotFoundError(f'缺少 BGE 检索排名: {bge_path}')
    rankings = J.read_json(bge_path)
    if rankings.get('schema') != 'joint-bge-rankings-v1':
        raise ValueError(f'{bge_path}: schema 错误 {rankings.get("schema")!r}')
    if str(rankings.get('domain')) != domain or str(rankings.get('split')) != 'train':
        raise ValueError(f'{bge_path}: domain/split 错位')
    if rankings.get('queries_hash') != queries_hash:
        raise ValueError(
            f'{bge_path}: queries_hash 不一致 {rankings.get("queries_hash")} != {queries_hash}')
    stored_depth = int(rankings.get('depth', 0))
    retrieval_depth = int(params['retrieval_depth'])
    required_depth = max(300, retrieval_depth)
    if stored_depth < required_depth:
        raise ValueError(f'{bge_path}: depth={stored_depth} < 要求 {required_depth}')
    views_raw = rankings.get('views')
    if not isinstance(views_raw, Mapping):
        raise ValueError(f'{bge_path}: views 不是对象')
    bge_views: dict[str, dict[str, dict[str, Any]]] = {'full': {}, 'current': {}}
    for view in ('full', 'current'):
        view_map = views_raw.get(view)
        if not isinstance(view_map, Mapping):
            raise ValueError(f'{bge_path}: 缺少视图 {view}')
        if set(str(k) for k in view_map.keys()) != set(topics):
            raise ValueError(f'{bge_path}/{view}: topic 集合不一致')
        for topic in topics:
            entry = view_map[topic]
            if not isinstance(entry, Mapping):
                raise ValueError(f'{bge_path}/{view}/{topic}: 排名项不是对象')
            doc_list = entry.get('doc_ids')
            score_list = entry.get('scores')
            if not isinstance(doc_list, (list, tuple)) or not isinstance(score_list, (list, tuple)):
                raise ValueError(f'{bge_path}/{view}/{topic}: 缺少 doc_ids/scores 列表')
            if len(doc_list) != len(score_list):
                raise ValueError(
                    f'{bge_path}/{view}/{topic}: doc_ids/scores 长度不一致 '
                    f'{len(doc_list)} != {len(score_list)}')
            if len(doc_list) < required_depth:
                raise ValueError(
                    f'{bge_path}/{view}/{topic}: 排名深度 {len(doc_list)} < {required_depth}')
            docs = [str(x) for x in doc_list]
            if any(not d for d in docs):
                raise ValueError(f'{bge_path}/{view}/{topic}: doc_ids 含空值')
            if len(set(docs)) != len(docs):
                raise ValueError(f'{bge_path}/{view}/{topic}: doc_ids 重复')
            try:
                scores = np.asarray([float(x) for x in score_list], dtype=np.float64)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f'{bge_path}/{view}/{topic}: scores 非数值') from exc
            if not np.isfinite(scores).all():
                raise ValueError(f'{bge_path}/{view}/{topic}: scores 含非有限值')
            missing = [d for d in docs if d not in doc_index]
            if missing:
                raise ValueError(
                    f'{bge_path}/{view}/{topic}: 文档不在语料 indices 中，例如 {missing[:3]}')
            indices = np.asarray([doc_index[d] for d in docs], dtype=np.int32)
            bge_views[view][topic] = {
                'doc_ids': docs,
                'scores': scores,
                'doc_indices': indices,
            }

    label_path = S / 'labels' / 'train' / f'{domain}.npz'
    source_hashes = {
        f'shared/train/{domain}/queries.json': _sha_or_none(base_dir / 'queries.json'),
        f'shared/train/{domain}/candidates.jsonl': _sha_or_none(cand_path),
        f'shared/train/{domain}/candidates.meta.json': _sha_or_none(cand_meta_path),
        f'shared/train/{domain}/bge_rankings.json': _sha_or_none(bge_path),
        f'labels/train/{domain}.npz': _sha_or_none(label_path),
        'folds/folds.json': _sha_or_none(S / 'folds' / 'folds.json'),
        'freeze/frozen.json': _sha_or_none(S / 'freeze' / 'frozen.json'),
    }
    if all(v is None for v in source_hashes.values()):
        raise ValueError(f'{S}: 未找到任何来源文件')
    corpus_sha256 = J.corpus_sha(domain, ccfg)
    inputs = {
        'domain': domain,
        'split': 'train',
        'rows': rows,
        'queries': rows,
        'topics': topics,
        'corpus_ids': corpus_ids,
        'ids': corpus_ids,
        'corpus_texts': corpus_texts,
        'doc_index': doc_index,
        'labels': {
            **labels,
            'y': y,
            'R': R,
            'H': H,
            'topics': topics,
        },
        'y': y,
        'R': R,
        'H': H,
        'positives': positives,
        'positives_by_topic': {t: p for t, p in zip(topics, positives)},
        'qrels_filtered': filtered,
        'candidates': {
            'docs150': np.asarray(docs150, dtype=str),
            'supplement_source': supplement_source,
            'meta': cand_meta,
            'meta_path': str(cand_meta_path),
            'candidates_path': str(cand_path),
            'candidate_hash': cand_hash,
            'queries_hash': cand_qhash,
        },
        'bge_views': bge_views,
        'bge_rankings': rankings,
        'bge_depth': stored_depth,
        'bge_rankings_path': str(bge_path),
        'bge_rankings_sha256': source_hashes[f'shared/train/{domain}/bge_rankings.json'],
        'source_root': str(S.resolve()),
        'queries_hash': queries_hash,
        'corpus_sha256': corpus_sha256,
        'label_sha': labels.get('label_sha'),
        'source_hashes': source_hashes,
        'cfg': ccfg,
    }
    return inputs


# --------------------------------------------------------------------------- 只读 BM25 与缓存

def _resolve_lexical_root(cfg: Mapping[str, Any]) -> Path:
    hy = cfg.get('hybrid') or {}
    root = Path(str(hy.get('lexical_index_root', DEFAULT_LEXICAL_INDEX_ROOT)))
    if not root.is_absolute():
        root = J.REPO / root
    return root


def _load_readonly_lexical(inputs: Mapping[str, Any], cfg: Mapping[str, Any]):
    """只读加载已有 BM25 joblib 缓存；缺缓存立即报错，绝不向索引根写入。"""
    index_root = _resolve_lexical_root(cfg)
    domain = str(inputs['domain'])
    cache = index_root / domain / 'lexical.joblib'
    if not cache.is_file():
        raise FileNotFoundError(
            f'缺少只读 BM25 索引缓存: {cache}；禁止在 {index_root} 写入或重建缓存')
    before = cache.stat()
    try:
        lexical = C.LexicalIndex(
            index_root, domain,
            ids=list(inputs['corpus_ids']), texts=list(inputs['corpus_texts']))
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f'加载只读官方 BM25 词法索引失败（需要 pyserini/Java 环境）: {exc}') from exc
    after = cache.stat()
    if (after.st_mtime_ns, after.st_size) != (before.st_mtime_ns, before.st_size):
        raise RuntimeError(f'只读 BM25 缓存被修改: {cache}')
    if list(getattr(lexical, 'ids', [])) != list(inputs['corpus_ids']):
        raise ValueError(f'{domain}: 词法索引文档顺序与官方语料不一致')
    if not hasattr(lexical, 'lookup') or not hasattr(lexical, 'scores'):
        raise ValueError(f'{domain}: 词法索引对象缺少 lookup/scores 接口')
    return lexical


def _bm25_signature(inputs: Mapping[str, Any], cfg: Mapping[str, Any]) -> str:
    params = _hybrid_params(cfg)
    index_root = _resolve_lexical_root(cfg)
    domain = str(inputs['domain'])
    cache = index_root / domain / 'lexical.joblib'
    payload = {
        'schema': SCHEMA_BM25_CACHE,
        'domain': domain,
        'query_hash': str(inputs.get('queries_hash') or J.query_keys_hash(inputs['rows'])),
        'corpus_sha256': str(inputs.get('corpus_sha256') or ''),
        'lexical_index_root': str(index_root),
        'lexical_cache_present': cache.is_file(),
        'lexical_cache_sha256': _sha_or_none(cache),
        'lexical_cache_bytes': cache.stat().st_size if cache.is_file() else None,
        'retrieval_depth': int(params['retrieval_depth']),
        'pool_size': int(params['pool_size']),
        'config_canonical_sha256': config_canonical_sha(cfg),
        'full_query_definition': 'common.joint.full_query',
        'bm25_query_last_turn_definition': 'retrieval.joint_hybrid.query_with_last_turn',
    }
    return J.fingerprint(payload)


def _compute_bm25_bundle(inputs: Mapping[str, Any], cfg: Mapping[str, Any],
                         *, lexical=None, cache_dir: Path | str | None = None) -> dict:
    """计算一个域 R-base/R-rrf/R-lex 所需的 BM25 紧凑视图。

    返回 bundle: {'domain','topics','signature','per_topic': {topic: {'views':
    {'b1':(idx,sc),'b0':...,'bl':...}, 'lex': {...}}}, 'cache_status'}。
    若给出 cache_dir，只写 <cache_dir>/bm25/<domain>.npz/.meta.json，不触碰来源根。
    """
    domain = str(inputs['domain'])
    rows = list(inputs['rows'])
    topics = [str(r['topic']) for r in rows]
    corpus_ids = list(inputs['corpus_ids'])
    n_docs = len(corpus_ids)
    params = _hybrid_params(cfg)
    retrieval_depth = int(params['retrieval_depth'])
    pool_size = int(params['pool_size'])
    bundle_path = None
    meta_path = None
    signature = None
    if cache_dir is not None:
        cdir = Path(cache_dir) / 'bm25'
        cdir_resolved = cdir.resolve()
        lex_root = _resolve_lexical_root(cfg).resolve()
        src_root = Path(str(inputs.get('source_root'))).resolve() if inputs.get('source_root') else None
        if cdir_resolved == lex_root or lex_root in cdir_resolved.parents:
            raise ValueError(f'BM25 缓存目录 {cdir} 位于只读索引根 {lex_root} 内，拒绝写入')
        if src_root is not None and (cdir_resolved == src_root or src_root in cdir_resolved.parents):
            raise ValueError(f'BM25 缓存目录 {cdir} 位于只读来源 S={src_root} 内，拒绝写入')
        bundle_path = cdir / f'{domain}.npz'
        meta_path = cdir / f'{domain}.meta.json'
        signature = _bm25_signature(inputs, cfg)
        if bundle_path.is_file() and meta_path.is_file():
            try:
                meta = J.read_json(meta_path)
            except Exception:  # noqa: BLE001
                meta = None
            if (isinstance(meta, Mapping)
                    and meta.get('schema') == SCHEMA_BM25_CACHE
                    and meta.get('signature') == signature
                    and meta.get('domain') == domain
                    and meta.get('npz_sha256') == J.sha256_file(bundle_path)):
                try:
                    loaded = _load_bm25_bundle_npz(bundle_path, inputs, cfg, retrieval_depth,
                                                   pool_size, signature)
                    loaded['cache_status'] = 'hit'
                    return loaded
                except Exception:  # noqa: BLE001
                    pass
    if lexical is None:
        lexical = _load_readonly_lexical(inputs, cfg)
    if list(getattr(lexical, 'ids', [])) != corpus_ids:
        raise ValueError(f'{domain}: 词法索引文档顺序与语料不一致')
    per_topic: dict[str, dict[str, Any]] = {}
    t0 = time.perf_counter()
    for row in rows:
        topic = str(row['topic'])
        fs = H._lexical_scores_safe(lexical, C.full_query(dict(row)), n_docs)
        qs = H._lexical_scores_safe(lexical, str(row['query']), n_docs)
        history = str(row.get('history') or '')
        last_text = H.extract_last_turn(history)
        qls = (H._lexical_scores_safe(lexical, H.query_with_last_turn(row), n_docs)
               if last_text else qs)
        views = {}
        for name, arr in (('b1', fs), ('b0', qs), ('bl', qls)):
            idx, sc = H._topk_1d(arr, retrieval_depth, positive_only=True)
            views[name] = (np.asarray(idx, dtype=np.int64), np.asarray(sc, dtype=np.float32))
        lex_padded = bm25_top150_padded(fs, corpus_ids, docs=None, limit=pool_size)
        lex = {
            'pos_indices': np.asarray(lex_padded['unpadded_indices'], dtype=np.int64),
            'pos_scores': np.asarray(
                [float(fs[i]) for i in lex_padded['unpadded_indices'].tolist()],
                dtype=np.float32),
            'padded_indices': np.asarray(lex_padded['doc_indices'], dtype=np.int64),
            'padded_scores': np.asarray(
                [float(fs[i]) for i in lex_padded['doc_indices'].tolist()],
                dtype=np.float32),
            'unpadded_len': int(lex_padded['unpadded_len']),
            'padded_count': int(lex_padded['padded_count']),
            'positive_total': int(lex_padded['positive_total']),
        }
        per_topic[topic] = {'views': views, 'lex': lex}
    bundle = {
        'schema': SCHEMA_BM25_CACHE,
        'domain': domain,
        'topics': topics,
        'signature': signature,
        'retrieval_depth': retrieval_depth,
        'pool_size': pool_size,
        'per_topic': per_topic,
        'seconds': time.perf_counter() - t0,
        'cache_status': 'computed',
    }
    if bundle_path is not None and meta_path is not None:
        _write_bm25_cache(bundle_path, meta_path, bundle, inputs, cfg, signature)
    return bundle


def _write_bm25_cache(bundle_path: Path, meta_path: Path,
                      bundle: Mapping[str, Any], inputs: Mapping[str, Any],
                      cfg: Mapping[str, Any], signature: str) -> None:
    topics = list(bundle['topics'])
    n = len(topics)
    depth = int(bundle['retrieval_depth'])
    pool_size = int(bundle['pool_size'])
    arrays: dict[str, np.ndarray] = {
        'topics': np.asarray(topics, dtype=str),
        'retrieval_depth': np.asarray(depth, dtype=np.int32),
        'pool_size': np.asarray(pool_size, dtype=np.int32),
    }
    for view in ('b1', 'b0', 'bl'):
        idx_mat = np.full((n, depth), -1, dtype=np.int32)
        sc_mat = np.zeros((n, depth), dtype=np.float32)
        lens = np.zeros(n, dtype=np.int32)
        for i, topic in enumerate(topics):
            idx, sc = bundle['per_topic'][topic]['views'][view]
            idx_arr = np.asarray(idx, dtype=np.int64)
            sc_arr = np.asarray(sc, dtype=np.float32)
            if len(idx_arr) > depth:
                raise ValueError(f'{view}: 视图长度 {len(idx_arr)} 超过 depth={depth}')
            if len(idx_arr) != len(sc_arr):
                raise ValueError(f'{view}: idx/score 长度不一致')
            if len(idx_arr):
                idx_mat[i, :len(idx_arr)] = idx_arr.astype(np.int32)
                sc_mat[i, :len(idx_arr)] = sc_arr
            lens[i] = len(idx_arr)
        arrays[f'{view}_idx'] = idx_mat
        arrays[f'{view}_scores'] = sc_mat
        arrays[f'{view}_len'] = lens
    lex_pos_idx = np.full((n, pool_size), -1, dtype=np.int32)
    lex_pos_sc = np.zeros((n, pool_size), dtype=np.float32)
    lex_pad_idx = np.full((n, pool_size), -1, dtype=np.int32)
    lex_pad_sc = np.zeros((n, pool_size), dtype=np.float32)
    lex_unpadded_len = np.zeros(n, dtype=np.int32)
    lex_padded_count = np.zeros(n, dtype=np.int32)
    lex_positive_total = np.zeros(n, dtype=np.int32)
    for i, topic in enumerate(topics):
        lex = bundle['per_topic'][topic]['lex']
        pos_idx = np.asarray(lex['pos_indices'], dtype=np.int64)
        pos_sc = np.asarray(lex['pos_scores'], dtype=np.float32)
        pad_idx = np.asarray(lex['padded_indices'], dtype=np.int64)
        pad_sc = np.asarray(lex['padded_scores'], dtype=np.float32)
        if len(pos_idx) > pool_size or len(pad_idx) != pool_size:
            raise ValueError(f'{topic}: R-lex 数组长度非法')
        if len(pos_idx):
            lex_pos_idx[i, :len(pos_idx)] = pos_idx.astype(np.int32)
            lex_pos_sc[i, :len(pos_idx)] = pos_sc
        lex_pad_idx[i, :] = pad_idx.astype(np.int32)
        lex_pad_sc[i, :] = pad_sc
        lex_unpadded_len[i] = int(lex['unpadded_len'])
        lex_padded_count[i] = int(lex['padded_count'])
        lex_positive_total[i] = int(lex['positive_total'])
    arrays.update({
        'lex_pos_idx': lex_pos_idx,
        'lex_pos_scores': lex_pos_sc,
        'lex_padded_idx': lex_pad_idx,
        'lex_padded_scores': lex_pad_sc,
        'lex_unpadded_len': lex_unpadded_len,
        'lex_padded_count': lex_padded_count,
        'lex_positive_total': lex_positive_total,
    })
    J.atomic_npz(bundle_path, **arrays)
    meta = {
        'schema': SCHEMA_BM25_CACHE,
        'domain': str(bundle['domain']),
        'signature': signature,
        'config_canonical_sha256': config_canonical_sha(cfg),
        'retrieval_depth': depth,
        'pool_size': pool_size,
        'topics': topics,
        'npz_sha256': J.sha256_file(bundle_path),
        'npz_bytes': bundle_path.stat().st_size,
        'created_utc': utc_now(),
        'seconds': float(bundle.get('seconds', 0.0)),
        'source_hashes': dict(inputs.get('source_hashes') or {}),
    }
    J.atomic_json(meta_path, meta)


def _load_bm25_bundle_npz(path: Path, inputs: Mapping[str, Any], cfg: Mapping[str, Any],
                          retrieval_depth: int, pool_size: int, signature: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        required = ['topics', 'retrieval_depth', 'pool_size']
        for view in ('b1', 'b0', 'bl'):
            required += [f'{view}_idx', f'{view}_scores', f'{view}_len']
        required += [
            'lex_pos_idx', 'lex_pos_scores', 'lex_padded_idx', 'lex_padded_scores',
            'lex_unpadded_len', 'lex_padded_count', 'lex_positive_total',
        ]
        missing = [k for k in required if k not in z.files]
        if missing:
            raise ValueError(f'{path}: 缺少数组 {missing}')
        arr = {k: np.asarray(z[k]) for k in required}
    topics = [str(t) for t in arr['topics'].tolist()]
    expected_topics = [str(r['topic']) for r in inputs['rows']]
    if topics != expected_topics:
        raise ValueError(f'{path}: topics 顺序与查询不一致')
    if int(arr['retrieval_depth']) != retrieval_depth or int(arr['pool_size']) != pool_size:
        raise ValueError(f'{path}: depth/pool_size 与当前配置不一致')
    n = len(topics)
    per_topic: dict[str, dict[str, Any]] = {}
    for i, topic in enumerate(topics):
        views = {}
        for view in ('b1', 'b0', 'bl'):
            lens = int(arr[f'{view}_len'][i])
            if lens < 0 or lens > retrieval_depth:
                raise ValueError(f'{path}/{topic}/{view}: 长度非法 {lens}')
            idx = np.asarray(arr[f'{view}_idx'][i, :lens], dtype=np.int64)
            sc = np.asarray(arr[f'{view}_scores'][i, :lens], dtype=np.float32)
            if (idx < 0).any():
                raise ValueError(f'{path}/{topic}/{view}: 有效区域内存在负下标')
            views[view] = (idx, sc)
        unpadded_len = int(arr['lex_unpadded_len'][i])
        padded_count = int(arr['lex_padded_count'][i])
        positive_total = int(arr['lex_positive_total'][i])
        if unpadded_len < 0 or unpadded_len > pool_size or padded_count < 0:
            raise ValueError(f'{path}/{topic}: R-lex 长度非法')
        if unpadded_len + padded_count != pool_size:
            raise ValueError(f'{path}/{topic}: R-lex unpadded+padded != pool_size')
        pos_idx = np.asarray(arr['lex_pos_idx'][i, :unpadded_len], dtype=np.int64)
        pos_sc = np.asarray(arr['lex_pos_scores'][i, :unpadded_len], dtype=np.float32)
        pad_idx = np.asarray(arr['lex_padded_idx'][i, :], dtype=np.int64)
        pad_sc = np.asarray(arr['lex_padded_scores'][i, :], dtype=np.float32)
        if (pos_idx < 0).any() or (pad_idx < 0).any():
            raise ValueError(f'{path}/{topic}: R-lex 下标含负值')
        per_topic[topic] = {
            'views': views,
            'lex': {
                'pos_indices': pos_idx,
                'pos_scores': pos_sc,
                'padded_indices': pad_idx,
                'padded_scores': pad_sc,
                'unpadded_len': unpadded_len,
                'padded_count': padded_count,
                'positive_total': positive_total,
            },
        }
    return {
        'schema': SCHEMA_BM25_CACHE,
        'domain': str(inputs['domain']),
        'topics': topics,
        'signature': signature,
        'retrieval_depth': retrieval_depth,
        'pool_size': pool_size,
        'per_topic': per_topic,
        'cache_status': 'hit',
    }


# --------------------------------------------------------------------------- 五个候选池

def _get_bge_views(inputs: Mapping[str, Any], view: str, topic: str, cap: int | None):
    try:
        entry = inputs['bge_views'][view][topic]
    except KeyError as exc:
        raise KeyError(f'缺少 BGE {view} 视图 topic={topic}') from exc
    docs = list(entry['doc_ids'])
    scores = np.asarray(entry['scores'], dtype=np.float32)
    indices = np.asarray(entry['doc_indices'], dtype=np.int32)
    if cap is not None:
        docs = docs[:cap]
        scores = scores[:cap]
        indices = indices[:cap]
    if len(docs) != len(scores) or len(docs) != len(indices):
        raise ValueError(f'BGE {view}/{topic}: 截断后长度不一致')
    return indices, scores, docs


def _validate_pool_docs(docs: Sequence[str], doc_index: Mapping[str, int],
                        name: str) -> np.ndarray:
    if len(docs) != POOL_SIZE:
        raise ValueError(f'{name}: 候选池长度 {len(docs)} != {POOL_SIZE}')
    if len(set(docs)) != POOL_SIZE:
        raise ValueError(f'{name}: 候选池存在重复文档')
    if any(not d for d in docs):
        raise ValueError(f'{name}: 候选池含空 doc_id')
    out = np.zeros(POOL_SIZE, dtype=np.int32)
    for j, d in enumerate(docs):
        if d not in doc_index:
            raise ValueError(f'{name}: 文档不在语料: {d}')
        out[j] = int(doc_index[d])
    return out


def pool_for_condition(condition_id: str,
                       inputs: Mapping[str, Any] | None = None,
                       cfg: Mapping[str, Any] | None = None,
                       *,
                       source_root: Path | str | None = None,
                       domain: str | None = None,
                       lexical=None,
                       score_cache: Mapping[str, Any] | None = None,
                       cache_dir: Path | str | None = None) -> dict:
    """为一个覆盖条件构造每轮 150 篇有序候选池及元数据。

    推荐调用：``pool_for_condition(cond, inputs, cfg)``；若 inputs 省略，则用
    ``cfg`` + ``source_root`` + ``domain`` 调 ``load_domain_inputs``。
    返回 dict 含 condition_id/domain/topics/doc_ids(N,150 str)/doc_indices/
    padded/padded_count/unpadded_len/metadata，R-base 另含 supplement_source 与
    candidate_hash_checks；多视角/BM25 细节见 metadata。
    """
    cid = str(condition_id)
    if cid not in CONDITION_IDS:
        raise ValueError(f'未知覆盖条件: {cid}')
    if inputs is None:
        if cfg is None or source_root is None or domain is None:
            raise ValueError('inputs 为空时必须同时提供 cfg、source_root、domain')
        inputs = load_domain_inputs(cfg, source_root, str(domain))
    else:
        if not isinstance(inputs, Mapping):
            raise ValueError('inputs 必须为对象')
        if 'rows' not in inputs or 'topics' not in inputs:
            # 允许只传 domain/config，重新加载
            if cfg is None or source_root is None or domain is None:
                raise ValueError('inputs 缺少 rows/topics 且未提供 source_root/domain')
            inputs = load_domain_inputs(cfg, source_root, str(domain))
    if cfg is None:
        cfg = inputs.get('cfg')
        if cfg is None:
            raise ValueError('缺少 cfg（inputs.cfg 也为空）')
    ccfg = dict(cfg)
    domain = str(inputs.get('domain') or domain or '')
    if not domain:
        raise ValueError('缺少 domain')
    rows = list(inputs['rows'])
    topics = [str(r['topic']) for r in rows]
    bge_views_in = inputs.get('bge_views') or {}
    for view_name in ('full', 'current'):
        if not isinstance(bge_views_in.get(view_name), Mapping):
            raise ValueError(f'{domain}: bge_views 缺少 {view_name} 视图')
        missing_topics = [t for t in topics if t not in bge_views_in[view_name]]
        if missing_topics:
            raise ValueError(f'{domain}: bge_views.{view_name} 未覆盖 topic {missing_topics[:3]}')
    corpus_ids = list(inputs['corpus_ids'])
    doc_index = dict(inputs.get('doc_index') or {d: i for i, d in enumerate(corpus_ids)})
    params = _hybrid_params(ccfg)
    pool_size = params['pool_size']
    retrieval_depth = params['retrieval_depth']
    n = len(rows)
    if n != len(topics) or len(set(topics)) != n:
        raise ValueError(f'{domain}: queries/topics 非法')

    docs_matrix: list[list[str]] = []
    indices_matrix: list[np.ndarray] = []
    padded_flags = np.zeros(n, dtype=np.uint8)
    padded_counts = np.zeros(n, dtype=np.int32)
    unpadded_lens = np.full(n, pool_size, dtype=np.int32)
    positive_totals = np.full(n, -1, dtype=np.int32)
    supplement_source = None
    candidate_checks: dict[str, Any] | None = None
    cond_meta: dict[str, Any] = {
        'schema': SCHEMA_POOL,
        'condition_id': cid,
        'domain': domain,
        'split': 'train',
        'pool_size': pool_size,
        'retrieval_depth': retrieval_depth,
        'rrf_k': params['rrf_k'],
        'weights_first_turn': params['weights_first_turn'],
        'weights_follow_up': params['weights_follow_up'],
        'locked_bge': params['locked_bge'],
        'supplement_count': params['supplement_count'],
        'primary_pool_depth': params['primary_pool_depth'],
        'lexical_index_root': params['lexical_index_root'],
        'source_hashes': dict(inputs.get('source_hashes') or {}),
        'queries_hash': inputs.get('queries_hash'),
        'corpus_sha256': inputs.get('corpus_sha256'),
        'created_utc': utc_now(),
    }
    row_map = _coverage_row_map(ccfg)
    cond_meta['pool_source'] = (row_map.get(cid) or {}).get('pool_source')

    if cid in ('R-dense', 'R-current'):
        view = 'full' if cid == 'R-dense' else 'current'
        for topic in topics:
            idx, sc, docs = _get_bge_views(inputs, view, topic, cap=pool_size)
            if len(docs) != pool_size:
                raise ValueError(f'{domain}/{topic}: BGE {view} 前 {pool_size} 深度不足')
            idx_row = _validate_pool_docs(docs, doc_index, f'{cid}/{domain}/{topic}')
            docs_matrix.append(docs)
            indices_matrix.append(idx_row)
        cond_meta.update({'bge_view': view, 'pool_depth': pool_size,
                          'lock_applied': False, 'supplement_count_applied': 0})
        props = {'lock_applied': False}

    elif cid == 'R-rrf':
        bundle = score_cache
        if bundle is None:
            bundle = _compute_bm25_bundle(inputs, ccfg, lexical=lexical,
                                          cache_dir=cache_dir)
        if bundle.get('domain') not in (None, domain):
            raise ValueError(f'{domain}: BM25 bundle domain={bundle.get("domain")!r} 不一致')
        if [str(t) for t in bundle.get('topics', [])] != topics:
            raise ValueError(f'{domain}: BM25 bundle topics 与查询不一致')
        cond_meta['bm25_cache_status'] = bundle.get('cache_status')
        for row, topic in zip(rows, topics):
            b_views = bundle['per_topic'][topic]['views']
            df_idx, df_sc, _ = _get_bge_views(inputs, 'full', topic, cap=retrieval_depth)
            dc_idx, dc_sc, _ = _get_bge_views(inputs, 'current', topic, cap=retrieval_depth)
            views_topk = {
                'b1': b_views['b1'],
                'b0': b_views['b0'],
                'bl': b_views['bl'],
                'df': (df_idx, df_sc),
                'dc': (dc_idx, dc_sc),
            }
            weights = (params['weights_first_turn'] if int(row['depth']) == 0
                       else params['weights_follow_up'])
            res = rrf_top150(views_topk, weights, rrf_k=params['rrf_k'], depth=pool_size)
            if len(res['doc_indices']) < pool_size:
                raise ValueError(
                    f'{domain}/{topic}: R-rrf 仅 {len(res["doc_indices"])} 篇可用，不足 {pool_size}')
            idx_arr = np.asarray(res['doc_indices'], dtype=np.int64)
            if len(set(idx_arr.tolist())) != pool_size or idx_arr.min() < 0 or idx_arr.max() >= len(corpus_ids):
                raise ValueError(f'{domain}/{topic}: R-rrf 下标非法')
            docs = [corpus_ids[int(i)] for i in idx_arr.tolist()]
            idx_row = idx_arr.astype(np.int32)
            docs_matrix.append(docs)
            indices_matrix.append(idx_row)
        cond_meta.update({'lock_applied': False, 'bge_lock_disabled': True,
                          'supplement_count_applied': 0})
        props = {'lock_applied': False}

    elif cid == 'R-lex':
        bundle = score_cache
        if bundle is None:
            bundle = _compute_bm25_bundle(inputs, ccfg, lexical=lexical,
                                          cache_dir=cache_dir)
        if bundle.get('domain') not in (None, domain):
            raise ValueError(f'{domain}: BM25 bundle domain={bundle.get("domain")!r} 不一致')
        if [str(t) for t in bundle.get('topics', [])] != topics:
            raise ValueError(f'{domain}: BM25 bundle topics 与查询不一致')
        cond_meta['bm25_cache_status'] = bundle.get('cache_status')
        for i, topic in enumerate(topics):
            lex = bundle['per_topic'][topic]['lex']
            pad_idx = np.asarray(lex['padded_indices'], dtype=np.int64)
            unpadded_len = int(lex['unpadded_len'])
            padded_count = int(lex['padded_count'])
            positive_total = int(lex['positive_total'])
            if len(pad_idx) != pool_size or unpadded_len + padded_count != pool_size:
                raise ValueError(f'{domain}/{topic}: R-lex bundle 长度不一致')
            if len(lex['pos_indices']) != unpadded_len:
                raise ValueError(f'{domain}/{topic}: R-lex 正分列表长度不一致')
            if pad_idx.min() < 0 or pad_idx.max() >= len(corpus_ids):
                raise ValueError(f'{domain}/{topic}: R-lex 下标越界')
            if len(set(pad_idx.tolist())) != pool_size:
                raise ValueError(f'{domain}/{topic}: R-lex 候选池存在重复文档')
            docs = [corpus_ids[int(j)] for j in pad_idx.tolist()]
            idx_row = _validate_pool_docs(docs, doc_index, f'{cid}/{domain}/{topic}')
            docs_matrix.append(docs)
            indices_matrix.append(idx_row)
            padded_counts[i] = padded_count
            padded_flags[i] = 1 if padded_count > 0 else 0
            unpadded_lens[i] = unpadded_len
            positive_totals[i] = positive_total
        cond_meta.update({
            'lock_applied': False,
            'supplement_count_applied': 0,
            'lex_padding_policy': params['lex_padding_policy'],
            'padded_turns': int(padded_flags.sum()),
            'padded_docs_total': int(padded_counts.sum()),
            'unpadded_turns': int((padded_counts == 0).sum()),
        })
        props = {'lock_applied': False}

    else:  # R-base
        bundle = score_cache
        if bundle is None:
            bundle = _compute_bm25_bundle(inputs, ccfg, lexical=lexical,
                                          cache_dir=cache_dir)
        if bundle.get('domain') not in (None, domain):
            raise ValueError(f'{domain}: BM25 bundle domain={bundle.get("domain")!r} 不一致')
        if [str(t) for t in bundle.get('topics', [])] != topics:
            raise ValueError(f'{domain}: BM25 bundle topics 与查询不一致')
        cond_meta['bm25_cache_status'] = bundle.get('cache_status')
        sources_rows: list[list[str]] = []
        expected_docs = inputs.get('candidates', {}).get('docs150')
        expected_sources = inputs.get('candidates', {}).get('supplement_source')
        for qi, (row, topic) in enumerate(zip(rows, topics)):
            dv = bundle['per_topic'][topic]['views']
            df_idx, df_sc, _ = _get_bge_views(inputs, 'full', topic, cap=retrieval_depth)
            dc_idx, dc_sc, _ = _get_bge_views(inputs, 'current', topic, cap=retrieval_depth)
            views_topk = {
                'b1': dv['b1'],
                'b0': dv['b0'],
                'bl': dv['bl'],
                'df': (df_idx, df_sc),
                'dc': (dc_idx, dc_sc),
            }
            fusion = H.select_candidate_pool(
                views_topk=views_topk,
                bge_full=(df_idx, df_sc),
                depth_turn=int(row['depth']),
                weights_t1=params['weights_first_turn'],
                weights_t2=params['weights_follow_up'],
                rrf_k=params['rrf_k'],
                pool_size=pool_size,
                locked_bge=params['locked_bge'],
                supplement_count=params['supplement_count'],
                primary_pool_depth=params['primary_pool_depth'],
                retrieval_depth=retrieval_depth,
            )
            selected = fusion['selected']
            if len(selected) != pool_size:
                raise ValueError(f'{domain}/{topic}: R-base 候选池长度 {len(selected)} != {pool_size}')
            idx_arr = np.asarray([int(s['doc_idx']) for s in selected], dtype=np.int64)
            if len(set(idx_arr.tolist())) != pool_size:
                raise ValueError(f'{domain}/{topic}: R-base 候选池重复文档')
            if idx_arr.min() < 0 or idx_arr.max() >= len(corpus_ids):
                raise ValueError(f'{domain}/{topic}: R-base 候选池下标越界')
            docs = [corpus_ids[int(j)] for j in idx_arr.tolist()]
            srcs = [str(s['supplement_source']) for s in selected]
            if expected_docs is not None:
                exp_docs = [str(d) for d in expected_docs[qi].tolist()]
                if docs != exp_docs:
                    bad = next((j for j, (a, b) in enumerate(zip(docs, exp_docs)) if a != b), None)
                    raise ValueError(
                        f'{domain}/{topic}: R-base 重放候选顺序与旧 candidates.jsonl 不一致；'
                        f'首个不同位置 merged_rank={None if bad is None else bad + 1}')
            if expected_sources is not None:
                exp_src = [str(s) for s in expected_sources[qi].tolist()]
                if srcs != exp_src:
                    bad = next((j for j, (a, b) in enumerate(zip(srcs, exp_src)) if a != b), None)
                    raise ValueError(
                        f'{domain}/{topic}: R-base supplement_source 与旧候选表不一致；'
                        f'位置={None if bad is None else bad + 1}')
            docs_matrix.append(docs)
            indices_matrix.append(idx_arr.astype(np.int32))
            sources_rows.append(srcs)
        replayed_hash = J.candidate_order_hash(topics, docs_matrix)
        meta_hash = (inputs.get('candidates', {}).get('candidate_hash')
                     or inputs.get('candidates', {}).get('meta', {}).get('candidate_hash'))
        if meta_hash is None:
            raise ValueError(f'{domain}: 缺少旧 candidates.meta candidate_hash，无法验收 R-base')
        if replayed_hash != str(meta_hash):
            raise ValueError(
                f'{domain}: R-base 重放 candidate_hash 不一致 {replayed_hash} != {meta_hash}')
        supplement_source = np.asarray(sources_rows, dtype=str)
        candidate_checks = {
            'domain': domain,
            'candidate_hash_expected': str(meta_hash),
            'candidate_hash_replayed': replayed_hash,
            'candidate_hash_match': True,
            'doc_order_match': True,
            'supplement_sources_match': True,
            'candidate_meta_sha256': (inputs.get('source_hashes') or {}).get(
                f'shared/train/{domain}/candidates.meta.json'),
            'candidates_jsonl_sha256': (inputs.get('source_hashes') or {}).get(
                f'shared/train/{domain}/candidates.jsonl'),
        }
        cond_meta.update({
            'candidate_hash_checks': candidate_checks,
            'lock_applied': True,
            'locked_bge': params['locked_bge'],
            'supplement_count_applied': params['supplement_count'],
            'supplement_order': list(params['supplement_sources']),
        })
        props = {'lock_applied': True}

    docs_arr = np.asarray(docs_matrix, dtype=str)
    if docs_arr.shape != (n, pool_size):
        raise ValueError(f'{domain}/{cid}: doc_ids 形状 {docs_arr.shape} != {(n, pool_size)}')
    idx_arr_all = np.stack(indices_matrix, axis=0).astype(np.int32)
    if idx_arr_all.shape != (n, pool_size):
        raise ValueError(f'{domain}/{cid}: doc_indices 形状错误')
    result = {
        'schema': SCHEMA_POOL,
        'condition_id': cid,
        'domain': domain,
        'split': 'train',
        'topics': topics,
        'doc_ids': docs_arr,
        'doc_indices': idx_arr_all,
        'padded': padded_flags,
        'padded_count': padded_counts,
        'unpadded_len': unpadded_lens,
        'positive_score_total': positive_totals,
        'metadata': cond_meta,
        'positives': list(inputs.get('positives') or []),
        'doc_index': doc_index,
        **props,
    }
    if supplement_source is not None:
        result['supplement_source'] = supplement_source
    if candidate_checks is not None:
        result['candidate_hash_checks'] = candidate_checks
    return result


# --------------------------------------------------------------------------- 覆盖指标

def _normalize_pools(cfg: Mapping[str, Any], pools: Any) -> dict[str, dict]:
    if isinstance(pools, Mapping):
        raw = dict(pools)
    elif isinstance(pools, Sequence) and not isinstance(pools, (str, bytes)):
        raw = {}
        for item in pools:
            if not isinstance(item, Mapping) or 'condition_id' not in item:
                raise ValueError('pools 序列中的元素必须为含 condition_id 的对象')
            cid = str(item['condition_id'])
            if cid in raw:
                raise ValueError(f'pools 条件重复: {cid}')
            raw[cid] = item
    else:
        raise ValueError('pools 必须为 {condition_id: pool} 或 pool 序列')
    if not raw:
        raise ValueError('pools 为空')
    valid = set(CONDITION_IDS)
    unknown = sorted(set(str(k) for k in raw) - valid)
    if unknown:
        raise ValueError(f'未知覆盖条件: {unknown}')
    out: dict[str, dict] = {}
    for cid, pool in raw.items():
        cid = str(cid)
        if isinstance(pool, (str, Path)):
            pool = _load_pool_npz(Path(pool), cfg, cid)
        if not isinstance(pool, Mapping):
            raise ValueError(f'{cid}: pool 必须为对象或 NPZ 路径')
        if pool.get('condition_id') not in (None, cid):
            raise ValueError(f'{cid}: pool.condition_id={pool.get("condition_id")!r} 不一致')
        if 'doc_ids' not in pool or 'topics' not in pool:
            raise ValueError(f'{cid}: pool 缺少 doc_ids/topics')
        d = dict(pool)
        d['condition_id'] = cid
        out[cid] = d
    return out


def _load_pool_npz(path: Path, cfg: Mapping[str, Any], cid: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f'缺少覆盖池 NPZ: {path}')
    with np.load(path, allow_pickle=False) as z:
        for key in ('topics', 'doc_ids', 'padded', 'padded_count', 'unpadded_len'):
            if key not in z.files:
                raise ValueError(f'{path}: 缺少数组 {key}')
        data = {k: np.asarray(z[k]) for k in z.files}
    topics = [str(t) for t in data['topics'].tolist()]
    doc_rows = [[str(d) for d in row] for row in data['doc_ids'].tolist()]
    out = {
        'condition_id': cid,
        'topics': topics,
        'doc_ids': np.asarray(data['doc_ids'], dtype=str),
        'padded': np.asarray(data['padded'], dtype=np.uint8),
        'padded_count': np.asarray(data['padded_count'], dtype=np.int32),
        'unpadded_len': np.asarray(data['unpadded_len'], dtype=np.int32),
        'doc_rows': doc_rows,
    }
    if 'supplement_source' in data:
        out['supplement_source'] = np.asarray(data['supplement_source'], dtype=str)
    meta_path = path.with_name(path.name.replace('.npz', '.meta.json'))
    if meta_path.is_file():
        try:
            meta = J.read_json(meta_path)
            out['candidate_hash_checks'] = meta.get('candidate_hash_checks')
            out['metadata'] = meta.get('pool_metadata') or {}
        except Exception:  # noqa: BLE001
            pass
    return out


def _align_pool_to_topics(pool: Mapping[str, Any], topics: Sequence[str],
                          cid: str) -> tuple[dict, int]:
    n = len(topics)
    pt = [str(t) for t in np.asarray(pool['topics']).tolist()]
    if len(pt) != n or set(pt) != set(topics):
        raise ValueError(f'{cid}: pool topics 与查询表不一致')
    if pt == list(topics):
        order = np.arange(n, dtype=np.int64)
    else:
        idx = {t: i for i, t in enumerate(pt)}
        order = np.asarray([idx[t] for t in topics], dtype=np.int64)
    d = dict(pool)
    doc_arr = pool['doc_ids']
    if isinstance(doc_arr, np.ndarray):
        if doc_arr.shape != (n, POOL_SIZE):
            raise ValueError(f'{cid}: doc_ids 形状 {doc_arr.shape} != {(n, POOL_SIZE)}')
        d['doc_ids'] = np.asarray(doc_arr[order], dtype=str)
    else:
        rows = [[str(x) for x in row] for row in doc_arr]
        if len(rows) != n or any(len(r) != POOL_SIZE for r in rows):
            raise ValueError(f'{cid}: doc_ids 行结构错误')
        d['doc_ids'] = np.asarray([rows[int(i)] for i in order.tolist()], dtype=str)
    for key, dtype in (('padded', np.uint8), ('padded_count', np.int32),
                       ('unpadded_len', np.int32), ('supplement_source', str)):
        if key in pool and pool[key] is not None:
            arr = np.asarray(pool[key])
            if arr.shape[0] != n:
                raise ValueError(f'{cid}: {key} 行数 {arr.shape[0]} != {n}')
            d[key] = np.asarray(arr[order], dtype=dtype)
    if 'positives' in pool and pool['positives'] is not None:
        pos = list(pool['positives'])
        if len(pos) != n:
            raise ValueError(f'{cid}: positives 长度 {len(pos)} != {n}')
        d['positives'] = [pos[int(i)] for i in order.tolist()]
    return d, n


def _compare_condition_pair(pool: Mapping[str, Any], pool_arrays: Mapping[str, np.ndarray],
                            ref: Mapping[str, Any], ref_arrays: Mapping[str, np.ndarray],
                            positives: Sequence[frozenset[str]], ref_name: str) -> dict:
    p_docs = [[str(x) for x in row] for row in np.asarray(pool['doc_ids']).tolist()]
    r_docs = [[str(x) for x in row] for row in np.asarray(ref['doc_ids']).tolist()]
    n = len(p_docs)
    if len(r_docs) != n:
        return {'status': 'reference_not_available', 'reference_condition': ref_name,
                'reason': f'turns {len(r_docs)} != {n}'}
    lost_total = gained_total = 0
    lost_unique: set[str] = set()
    gained_unique: set[str] = set()
    turns_lost = turns_gained = 0
    turns_lower = turns_higher = turns_equal = 0
    rec_lower = rec_higher = rec_equal = 0
    ceil_lower = ceil_higher = ceil_equal = 0
    set_same = order_same = 0
    delta_h = delta_rec = delta_ceil = 0.0
    delta_unpad_rec = delta_unpad_ceil = 0.0
    eps = 1e-12
    for i in range(n):
        pos = set(positives[i])
        pset = set(p_docs[i]) & pos
        rset = set(r_docs[i]) & pos
        lost = rset - pset
        gained = pset - rset
        lost_total += len(lost)
        gained_total += len(gained)
        if lost:
            turns_lost += 1
            lost_unique.update(lost)
        if gained:
            turns_gained += 1
            gained_unique.update(gained)
        if set(p_docs[i]) == set(r_docs[i]):
            set_same += 1
        if p_docs[i] == r_docs[i]:
            order_same += 1
        ph = int(pool_arrays['h_pool'][i])
        rh = int(ref_arrays['h_pool'][i])
        if ph < rh:
            turns_lower += 1
        elif ph > rh:
            turns_higher += 1
        else:
            turns_equal += 1
        pr = float(pool_arrays['recall150'][i])
        rr = float(ref_arrays['recall150'][i])
        if pr < rr - eps:
            rec_lower += 1
        elif pr > rr + eps:
            rec_higher += 1
        else:
            rec_equal += 1
        pc = float(pool_arrays['ceiling10'][i])
        rc = float(ref_arrays['ceiling10'][i])
        if pc < rc - eps:
            ceil_lower += 1
        elif pc > rc + eps:
            ceil_higher += 1
        else:
            ceil_equal += 1
        delta_h += float(ph - rh)
        delta_rec += pr - rr
        delta_ceil += pc - rc
        delta_unpad_rec += (float(pool_arrays['unpadded_recall150'][i])
                            - float(ref_arrays['unpadded_recall150'][i]))
        delta_unpad_ceil += (float(pool_arrays['unpadded_ceiling10'][i])
                             - float(ref_arrays['unpadded_ceiling10'][i]))
    denom = max(n, 1)

    def rate(x: int) -> float:
        return float(x) / float(denom)

    return {
        'status': 'ok',
        'reference_condition': ref_name,
        'turns': n,
        'lost_positives_total': int(lost_total),
        'gained_positives_total': int(gained_total),
        'lost_positive_unique_docs': int(len(lost_unique)),
        'gained_positive_unique_docs': int(len(gained_unique)),
        'turns_with_lost': int(turns_lost),
        'turns_with_gained': int(turns_gained),
        'turns_lower': int(turns_lower),
        'turns_higher': int(turns_higher),
        'turns_equal': int(turns_equal),
        'turns_lower_rate': rate(turns_lower),
        'turns_higher_rate': rate(turns_higher),
        'turns_equal_rate': rate(turns_equal),
        'turns_h_pool_lower': int(turns_lower),
        'turns_h_pool_higher': int(turns_higher),
        'turns_h_pool_equal': int(turns_equal),
        'turns_recall150_lower': int(rec_lower),
        'turns_recall150_higher': int(rec_higher),
        'turns_recall150_equal': int(rec_equal),
        'turns_ceiling10_lower': int(ceil_lower),
        'turns_ceiling10_higher': int(ceil_higher),
        'turns_ceiling10_equal': int(ceil_equal),
        'turns_pool_set_same': int(set_same),
        'turns_pool_order_same': int(order_same),
        'delta_h_pool_mean': float(delta_h / denom),
        'delta_recall150': float(delta_rec / denom),
        'delta_ceiling10': float(delta_ceil / denom),
        'delta_unpadded_recall150': float(delta_unpad_rec / denom),
        'delta_unpadded_ceiling10': float(delta_unpad_ceil / denom),
    }


def _load_oof_final_docs(predictions_root: Path | str | None, condition_id: str,
                         domain: str, topics: Sequence[str]) -> dict:
    """读取 <predictions_root>/oof/<condition>/<domain>.npz 的最终前百文档顺序。"""
    if predictions_root is None:
        return {'status': 'not_available', 'reason': 'predictions_root_not_provided',
                'path': None, 'file_sha256': None, 'top100': None, 'top10': None, 'top1': None}
    path = Path(predictions_root) / 'oof' / str(condition_id) / f'{domain}.npz'
    if not path.is_file():
        return {'status': 'not_available', 'reason': 'file_missing',
                'path': str(path), 'file_sha256': None, 'top100': None, 'top10': None, 'top1': None}
    with np.load(path, allow_pickle=False) as z:
        for key in ('topics', 'doc_ids', 'order_local'):
            if key not in z.files:
                raise ValueError(f'{path}: 缺少数组 {key}')
        stored_topics = [str(t) for t in np.asarray(z['topics']).tolist()]
        doc_ids = np.asarray(z['doc_ids'])
        order_local = np.asarray(z['order_local'], dtype=np.int64)
    n = len(topics)
    if doc_ids.dtype.kind != 'U' or doc_ids.ndim != 2:
        raise ValueError(f'{path}: doc_ids 必须为二维 unicode 数组，收到 dtype={doc_ids.dtype} shape={doc_ids.shape}')
    if order_local.ndim != 2 or order_local.shape != doc_ids.shape:
        raise ValueError(
            f'{path}: order_local 形状 {order_local.shape} != doc_ids {doc_ids.shape}')
    k = doc_ids.shape[1]
    if k < 100:
        raise ValueError(f'{path}: doc_ids 宽度 {k} < 100')
    if len(stored_topics) != doc_ids.shape[0] or len(stored_topics) != len(set(stored_topics)):
        raise ValueError(f'{path}: topics 长度/唯一性错误')
    if set(stored_topics) != set(topics):
        raise ValueError(f'{path}: topics 与查询表不一致')
    idx = {t: i for i, t in enumerate(stored_topics)}
    order = [idx[str(t)] for t in topics]
    doc_ids = doc_ids[order]
    order_local = order_local[order]
    arange = np.arange(k, dtype=np.int64)
    top100: list[list[str]] = []
    top10: list[list[str]] = []
    top1: list[list[str]] = []
    for i in range(n):
        ol = order_local[i]
        if ol.min() < 0 or ol.max() >= k or len(set(ol.tolist())) != k or not np.array_equal(np.sort(ol), arange):
            raise ValueError(f'{path}: 第 {i} 轮 order_local 不是 0..{k - 1} 排列')
        row_docs = [str(doc_ids[i, int(j)]) for j in ol.tolist()]
        if any(not d for d in row_docs) or len(set(row_docs)) != k:
            raise ValueError(f'{path}: 第 {i} 轮最终文档为空或重复')
        top100.append(row_docs[:100])
        top10.append(row_docs[:10])
        top1.append(row_docs[:1])
    return {
        'status': 'ok',
        'path': str(path),
        'file_sha256': J.sha256_file(path),
        'top100': top100,
        'top10': top10,
        'top1': top1,
    }


def _supplement_tracking(cfg: Mapping[str, Any], domain: str, topics: Sequence[str],
                         positives: Sequence[frozenset[str]], rbase_pool: Mapping[str, Any],
                         predictions_root: Path | str | None) -> dict:
    n = len(topics)
    src_arr = rbase_pool.get('supplement_source')
    if src_arr is None:
        return {'status': 'not_available', 'reason': 'supplement_source_missing',
                'domain': domain, 'turns': n}
    src = np.asarray(src_arr, dtype=str)
    docs_arr = np.asarray(rbase_pool['doc_ids'], dtype=str)
    if src.shape != (n, POOL_SIZE) or docs_arr.shape != (n, POOL_SIZE):
        raise ValueError(f'{domain}: R-base supplement_source/doc_ids 形状错误')
    a000 = _load_oof_final_docs(predictions_root, 'A000', domain, topics)
    a111 = _load_oof_final_docs(predictions_root, 'A111', domain, topics)

    supp_docs_total = 0
    supp_relevant_total = 0
    turns_with_relevant = 0
    unique_supp_docs: set[str] = set()
    unique_rel_docs: set[str] = set()
    by_source: dict[str, dict[str, int]] = {}
    targets_hits = {
        'a000_top100': {'relevant': 0, 'all': 0, 'turns_rel': 0, 'turns_all': 0, 'unique': set()},
        'a111_top10': {'relevant': 0, 'all': 0, 'turns_rel': 0, 'turns_all': 0, 'unique': set()},
        'a111_top1': {'relevant': 0, 'all': 0, 'turns_rel': 0, 'turns_all': 0, 'unique': set()},
    }
    target_availability = {
        'a000_top100': a000['status'] == 'ok',
        'a111_top10': a111['status'] == 'ok',
        'a111_top1': a111['status'] == 'ok',
    }
    target_rows = {
        'a000_top100': a000.get('top100'),
        'a111_top10': a111.get('top10'),
        'a111_top1': a111.get('top1'),
    }
    for i in range(n):
        pos = positives[i]
        supp_slots = [(str(src[i, j]), str(docs_arr[i, j]))
                      for j in range(POOL_SIZE) if str(src[i, j]) != SUPPLEMENT_BASE]
        if not supp_slots:
            continue
        supp_docs_total += len(supp_slots)
        relevant_pairs = [(s, d) for s, d in supp_slots if d in pos]
        supp_relevant_total += len(relevant_pairs)
        if relevant_pairs:
            turns_with_relevant += 1
        for s, d in supp_slots:
            unique_supp_docs.add(d)
            rec = by_source.setdefault(s, {'docs_total': 0, 'relevant_total': 0,
                                           **{f'{t}_hits_relevant': 0 for t in targets_hits},
                                           **{f'{t}_hits_all': 0 for t in targets_hits}})
            rec['docs_total'] += 1
        for s, d in relevant_pairs:
            unique_rel_docs.add(d)
            by_source.setdefault(s, {'docs_total': 0, 'relevant_total': 0,
                                     **{f'{t}_hits_relevant': 0 for t in targets_hits},
                                     **{f'{t}_hits_all': 0 for t in targets_hits}})
            by_source[s]['relevant_total'] += 1
        for tname in targets_hits:
            if not target_availability[tname]:
                continue
            target_set = set(target_rows[tname][i])
            relevant_hits = [(s, d) for s, d in relevant_pairs if d in target_set]
            all_hits = [(s, d) for s, d in supp_slots if d in target_set]
            targets_hits[tname]['relevant'] += len(relevant_hits)
            targets_hits[tname]['all'] += len(all_hits)
            if relevant_hits:
                targets_hits[tname]['turns_rel'] += 1
            if all_hits:
                targets_hits[tname]['turns_all'] += 1
            for s, d in relevant_hits:
                targets_hits[tname]['unique'].add(d)
                by_source.setdefault(s, {'docs_total': 0, 'relevant_total': 0,
                                         **{f'{t}_hits_relevant': 0 for t in targets_hits},
                                         **{f'{t}_hits_all': 0 for t in targets_hits}})
                by_source[s][f'{tname}_hits_relevant'] += 1
            for s, d in all_hits:
                by_source.setdefault(s, {'docs_total': 0, 'relevant_total': 0,
                                         **{f'{t}_hits_relevant': 0 for t in targets_hits},
                                         **{f'{t}_hits_all': 0 for t in targets_hits}})
                by_source[s][f'{tname}_hits_all'] += 1
    target_out: dict[str, Any] = {}
    for tname in targets_hits:
        if tname.startswith('a000'):
            src_res = a000
        else:
            src_res = a111
        if not target_availability[tname]:
            target_out[tname] = {
                'status': src_res['status'],
                'reason': src_res.get('reason'),
                'path': src_res.get('path'),
                'file_sha256': src_res.get('file_sha256'),
                'hits_relevant_total': None,
                'hits_all_total': None,
                'turns_with_relevant_hit': None,
                'turns_with_any_hit': None,
                'hits_relevant_unique_docs': None,
            }
        else:
            entry = targets_hits[tname]
            target_out[tname] = {
                'status': 'ok',
                'path': src_res.get('path'),
                'file_sha256': src_res.get('file_sha256'),
                'hits_relevant_total': int(entry['relevant']),
                'hits_all_total': int(entry['all']),
                'turns_with_relevant_hit': int(entry['turns_rel']),
                'turns_with_any_hit': int(entry['turns_all']),
                'hits_relevant_unique_docs': int(len(entry['unique'])),
            }
    return {
        'status': 'ok',
        'domain': domain,
        'turns': n,
        'supplement_docs_total': int(supp_docs_total),
        'supplement_relevant_total': int(supp_relevant_total),
        'supplement_relevant_unique_docs': int(len(unique_rel_docs)),
        'supplement_unique_docs': int(len(unique_supp_docs)),
        'turns_with_relevant_supplement': int(turns_with_relevant),
        'by_source': by_source,
        'targets': target_out,
        'a000_top100': target_out['a000_top100'],
        'a111_top10': target_out['a111_top10'],
        'a111_top1': target_out['a111_top1'],
        'prediction_root': str(predictions_root) if predictions_root is not None else None,
    }


def coverage_metrics(cfg: Mapping[str, Any] | None, S: Path | str, domain: str,
                     pools: Any, predictions_root: Path | str | None = None) -> dict:
    """计算一个域五个覆盖条件的逐轮指标、相对参照差、补位披露与补位跟踪。

    返回 dict：conditions[condition_id] 含 metrics（域内汇总，JSON 可序列化）、
    vs_base、vs_reference、arrays（逐轮 numpy 数组，用于写 NPZ）、pool_source、
    compare_to；另含 supplement_tracking（R-base 补位）、padding_disclosure、
    candidate_hash_checks、source_hashes。
    """
    ccfg = _require_cfg(cfg)
    S = Path(S)
    domain = str(domain)
    pool_map = _normalize_pools(ccfg, pools)
    rows = T.load_queries_source(S, 'train', domain, ccfg)
    topics = [str(r['topic']) for r in rows]
    labels = T.load_train_labels(S, ccfg, domain)
    if list(labels['topics']) != topics:
        raise ValueError(f'{domain}: labels topics 与查询表不一致')
    n = len(topics)
    R_labels = np.asarray(labels['R'], dtype=np.int32)
    # 正例集合：优先使用 pool 随附（由 load_domain_inputs 校验过）的正例；否则重读 qrels。
    positives = None
    for cid in CONDITION_IDS:
        if cid in pool_map and pool_map[cid].get('positives') is not None:
            positives = [frozenset(str(d) for d in p) for p in pool_map[cid]['positives']]
            if len(positives) != n:
                raise ValueError(f'{cid}: positives 长度 {len(positives)} != {n}')
            break
    if positives is None:
        filtered = J.filtered_judgments(domain, 'train', topics, ccfg)
        positives = [
            frozenset(str(d) for d, rel in (filtered.get(t, {}) or {}).items() if int(rel) > 0)
            for t in topics
        ]
    for i in range(n):
        if len(positives[i]) != int(R_labels[i]):
            raise ValueError(
                f'{domain}/{topics[i]}: positives 数 {len(positives[i])} != labels R={int(R_labels[i])}')

    aligned: dict[str, dict] = {}
    for cid in pool_map:
        aligned[cid], _ = _align_pool_to_topics(pool_map[cid], topics, cid)

    params = _hybrid_params(ccfg)
    row_map = _coverage_row_map(ccfg)
    condition_results: dict[str, dict] = {}
    padding_disclosure: dict[str, dict] = {}

    for cid in CONDITION_IDS:
        if cid not in aligned:
            continue
        pool = aligned[cid]
        docs = np.asarray(pool['doc_ids'], dtype=str)
        if docs.shape != (n, POOL_SIZE):
            raise ValueError(f'{cid}: doc_ids 形状 {docs.shape} != {(n, POOL_SIZE)}')
        padded_count = np.asarray(
            pool.get('padded_count', np.zeros(n, dtype=np.int32)), dtype=np.int32)
        if padded_count.shape != (n,):
            raise ValueError(f'{cid}: padded_count 形状错误')
        if padded_count.min() < 0 or padded_count.max() > POOL_SIZE:
            raise ValueError(f'{cid}: padded_count 越界')
        unpadded_len = np.asarray(
            pool.get('unpadded_len', np.full(n, POOL_SIZE, dtype=np.int32)), dtype=np.int32)
        if unpadded_len.shape != (n,):
            raise ValueError(f'{cid}: unpadded_len 形状错误')
        if cid != 'R-lex':
            if (padded_count != 0).any():
                raise ValueError(f'{cid}: 仅 R-lex 允许零分补位，但 padded_count 非零')
            if (unpadded_len != POOL_SIZE).any():
                raise ValueError(f'{cid}: 非 R-lex 的 unpadded_len 必须为 {POOL_SIZE}')
        else:
            if not np.array_equal(unpadded_len + padded_count, np.full(n, POOL_SIZE, dtype=np.int32)):
                raise ValueError(f'{cid}: unpadded_len + padded_count != {POOL_SIZE}')
        derived_flag = (padded_count > 0).astype(np.uint8)
        if 'padded' in pool and pool['padded'] is not None:
            flag = np.asarray(pool['padded'], dtype=np.uint8)
            if flag.shape != (n,):
                raise ValueError(f'{cid}: padded 形状错误')
            if not np.array_equal(flag, derived_flag):
                raise ValueError(f'{cid}: padded 标志与 padded_count 不一致')
        else:
            flag = derived_flag

        h_pool = np.zeros(n, dtype=np.int32)
        h_unpadded = np.zeros(n, dtype=np.int32)
        pool_positive_union: set[str] = set()
        doc_index_check = pool.get('doc_index')
        for i in range(n):
            row_docs = [str(x) for x in docs[i].tolist()]
            if len(set(row_docs)) != POOL_SIZE:
                raise ValueError(f'{cid}/{domain}/{topics[i]}: 候选池存在重复文档')
            if isinstance(doc_index_check, Mapping):
                missing_docs = [d for d in row_docs if d not in doc_index_check]
                if missing_docs:
                    raise ValueError(
                        f'{cid}/{domain}/{topics[i]}: 候选池含语料外文档 {missing_docs[:3]}')
            pos = set(positives[i])
            pool_positive_union.update(d for d in row_docs if d in pos)
            h_pool[i] = sum(1 for d in row_docs if d in pos)
            ulen = int(unpadded_len[i])
            if ulen < 0 or ulen > POOL_SIZE:
                raise ValueError(f'{cid}/{domain}/{topics[i]}: unpadded_len={ulen} 非法')
            h_unpadded[i] = sum(1 for d in row_docs[:ulen] if d in pos)
        R = R_labels.copy()
        recall150 = np.where(R > 0, h_pool.astype(np.float64) / np.maximum(R, 1), 0.0)
        ceiling10 = np.where(
            R > 0,
            J.idcg10(h_pool.astype(np.int64)) / np.maximum(J.idcg10(R.astype(np.int64)), 1e-30),
            0.0,
        )
        unpadded_recall = np.where(
            R > 0, h_unpadded.astype(np.float64) / np.maximum(R, 1), 0.0)
        unpadded_ceiling = np.where(
            R > 0,
            J.idcg10(h_unpadded.astype(np.int64)) / np.maximum(J.idcg10(R.astype(np.int64)), 1e-30),
            0.0,
        )
        no_positive = (h_pool == 0).astype(np.uint8)
        unpadded_no_positive = (h_unpadded == 0).astype(np.uint8)
        arrays = {
            'R': R.astype(np.int32),
            'h_pool': h_pool.astype(np.int32),
            'recall150': recall150.astype(np.float64),
            'ceiling10': ceiling10.astype(np.float64),
            'no_positive': no_positive,
            'padded': flag,
            'padded_count': padded_count.astype(np.int32),
            'unpadded_len': unpadded_len.astype(np.int32),
            'unpadded_h_pool': h_unpadded.astype(np.int32),
            'unpadded_recall150': unpadded_recall.astype(np.float64),
            'unpadded_ceiling10': unpadded_ceiling.astype(np.float64),
            'unpadded_no_positive': unpadded_no_positive,
        }
        slots = max(n * POOL_SIZE, 1)
        padded_turns = int(flag.sum())
        padded_docs = int(padded_count.sum())
        metrics = {
            'turns': int(n),
            'pool_size': POOL_SIZE,
            'R_total': int(R.sum()),
            'R_mean': float(R.mean()) if n else 0.0,
            'R_zero_turns': int((R == 0).sum()),
            'turns_with_R_gt_0': int((R > 0).sum()),
            'pool_positives_total': int(h_pool.sum()),
            'pool_positives_mean': float(h_pool.mean()) if n else 0.0,
            'pool_positive_unique_docs': int(len(pool_positive_union)),
            'full_positive_unique_docs': int(len(set().union(*positives))) if positives else 0,
            'turns_with_pool_positive': int((h_pool > 0).sum()),
            'recall150': float(recall150.mean()) if n else 0.0,
            'ceiling10': float(ceiling10.mean()) if n else 0.0,
            'no_positive_turns': int(no_positive.sum()),
            'no_positive_rate': float(no_positive.mean()) if n else 0.0,
            'padded_turns': padded_turns,
            'padded_rate': float(padded_turns) / float(n) if n else 0.0,
            'padded_docs_total': padded_docs,
            'padded_slot_share': float(padded_docs) / float(slots),
            'max_padded_per_turn': int(padded_count.max()) if n else 0,
            'min_padded_per_turn': int(padded_count.min()) if n else 0,
            'unpadded_len_total': int(unpadded_len.sum()),
            'unpadded_turns': int((unpadded_len == POOL_SIZE).sum()),
            'unpadded_h_pool_total': int(h_unpadded.sum()),
            'unpadded_recall150': float(unpadded_recall.mean()) if n else 0.0,
            'unpadded_ceiling10': float(unpadded_ceiling.mean()) if n else 0.0,
            'unpadded_no_positive_turns': int(unpadded_no_positive.sum()),
            'unpadded_no_positive_rate': float(unpadded_no_positive.mean()) if n else 0.0,
            'delta_recall150_vs_unpadded': float((recall150 - unpadded_recall).mean()) if n else 0.0,
            'delta_ceiling10_vs_unpadded': float((ceiling10 - unpadded_ceiling).mean()) if n else 0.0,
        }
        row = row_map.get(cid) or {}
        condition_results[cid] = {
            'condition_id': cid,
            'domain': domain,
            'pool_source': row.get('pool_source'),
            'compare_to': row.get('compare_to'),
            'metrics': metrics,
            'arrays': arrays,
            'vs_base': None,
            'vs_reference': None,
        }
        padding_disclosure[cid] = {
            'condition_id': cid,
            'turns': int(n),
            'turns_with_padding': padded_turns,
            'padded_turns_rate': float(padded_turns) / float(n) if n else 0.0,
            'padded_docs_total': padded_docs,
            'padded_slot_share': float(padded_docs) / float(slots),
            'max_padded_per_turn': int(padded_count.max()) if n else 0,
            'min_padded_per_turn': int(padded_count.min()) if n else 0,
            'mean_padded_per_padded_turn': (
                float(padded_docs) / float(padded_turns) if padded_turns else 0.0),
            'policy': (params['lex_padding_policy'] if cid == 'R-lex' else 'not_applicable'),
            'unpadded_metrics': {
                'recall150': metrics['unpadded_recall150'],
                'ceiling10': metrics['unpadded_ceiling10'],
                'h_pool_total': metrics['unpadded_h_pool_total'],
                'no_positive_turns': metrics['unpadded_no_positive_turns'],
                'no_positive_rate': metrics['unpadded_no_positive_rate'],
                'unpadded_len_total': metrics['unpadded_len_total'],
            },
        }

    # 相对 R-base 与配置参照的比较
    base = condition_results.get('R-base')
    for cid, res in condition_results.items():
        arrays = res['arrays']
        if base is not None:
            vs_base = _compare_condition_pair(
                aligned[cid], arrays, aligned['R-base'], base['arrays'], positives, 'R-base')
            if cid == 'R-base':
                # 自比较：依然走统一计算，结果全零/全等。
                pass
            res['vs_base'] = vs_base
            arrays['base_lost_positives'] = np.asarray(
                [len((set(aligned['R-base']['doc_ids'][i].tolist()) & set(positives[i]))
                     - (set(aligned[cid]['doc_ids'][i].tolist()) & set(positives[i])))
                 for i in range(n)], dtype=np.int32)
            arrays['base_gained_positives'] = np.asarray(
                [len((set(aligned[cid]['doc_ids'][i].tolist()) & set(positives[i]))
                     - (set(aligned['R-base']['doc_ids'][i].tolist()) & set(positives[i])))
                 for i in range(n)], dtype=np.int32)
            arrays['base_h_pool'] = np.asarray(base['arrays']['h_pool'], dtype=np.int32)
        else:
            res['vs_base'] = {'status': 'reference_not_available',
                              'reference_condition': 'R-base', 'reason': 'R-base pool missing'}
            arrays['base_lost_positives'] = np.zeros(n, dtype=np.int32)
            arrays['base_gained_positives'] = np.zeros(n, dtype=np.int32)
            arrays['base_h_pool'] = np.full(n, -1, dtype=np.int32)
        ref_id = res.get('compare_to')
        if ref_id and str(ref_id) in condition_results and str(ref_id) != 'R-base':
            res['vs_reference'] = _compare_condition_pair(
                aligned[cid], arrays, aligned[str(ref_id)],
                condition_results[str(ref_id)]['arrays'], positives, str(ref_id))
        elif ref_id and str(ref_id) == 'R-base' and base is not None:
            res['vs_reference'] = copy.deepcopy(res['vs_base'])
        else:
            res['vs_reference'] = {'status': 'not_applicable',
                                   'reference_condition': ref_id}

    # R-base 补位追踪
    supplement = None
    if 'R-base' in aligned:
        supplement = _supplement_tracking(
            ccfg, domain, topics, positives, aligned['R-base'], predictions_root)

    # 来源哈希 / candidate hash 检查
    source_hashes: dict[str, Any] = {}
    candidate_checks: Any = None
    for cid in CONDITION_IDS:
        if cid not in aligned:
            continue
        meta = dict(aligned[cid].get('metadata') or {})
        if not source_hashes and isinstance(meta.get('source_hashes'), Mapping):
            source_hashes = dict(meta['source_hashes'])
        if cid == 'R-base':
            candidate_checks = (aligned[cid].get('candidate_hash_checks')
                                or meta.get('candidate_hash_checks'))
    if candidate_checks is None:
        candidate_checks = {'status': 'not_available', 'reason': 'R-base pool missing'}

    return {
        'schema': 'top100-ablation-coverage-metrics-v1',
        'domain': domain,
        'turns': int(n),
        'topics': topics,
        'conditions': condition_results,
        'supplement_tracking': supplement,
        'padding_disclosure': padding_disclosure,
        'candidate_hash_checks': candidate_checks,
        'source_hashes': source_hashes,
    }


# --------------------------------------------------------------------------- 写入与恢复

def _domain_signature(cfg: Mapping[str, Any], source_root: Path, row: Mapping[str, Any],
                      domain: str, inputs: Mapping[str, Any]) -> str:
    params = _hybrid_params(cfg)
    payload = {
        'schema': SCHEMA_SIGNATURE,
        'condition_row': copy.deepcopy(dict(row)),
        'domain': str(domain),
        'split': 'train',
        'config_raw_sha256': config_raw_sha(cfg),
        'config_canonical_sha256': config_canonical_sha(cfg),
        'source_root': str(Path(source_root).resolve()),
        'source_hashes': dict(inputs.get('source_hashes') or {}),
        'queries_hash': inputs.get('queries_hash'),
        'corpus_sha256': inputs.get('corpus_sha256'),
        'label_sha': inputs.get('label_sha'),
        'candidate_hash': (inputs.get('candidates') or {}).get('candidate_hash'),
        'hybrid': {
            'pool_size': params['pool_size'],
            'retrieval_depth': params['retrieval_depth'],
            'rrf_k': params['rrf_k'],
            'weights_first_turn': params['weights_first_turn'],
            'weights_follow_up': params['weights_follow_up'],
            'locked_bge': params['locked_bge'],
            'supplement_count': params['supplement_count'],
            'primary_pool_depth': params['primary_pool_depth'],
            'lexical_index_root': params['lexical_index_root'],
            'supplement_sources': list(params['supplement_sources']),
            'lex_padding_policy': params['lex_padding_policy'],
        },
    }
    return J.fingerprint(payload)


def _domain_paths(root: Path, cid: str, domain: str) -> tuple[Path, Path]:
    base = Path(root) / 'coverage' / cid
    return base / f'{domain}.npz', base / f'{domain}.meta.json'


def _reconstruct_cached_pool(cid: str, domain: str, inputs: Mapping[str, Any],
                             npz_path: Path, meta: Mapping[str, Any]) -> dict:
    with np.load(npz_path, allow_pickle=False) as z:
        missing = [k for k in REQUIRED_NPZ_KEYS if k not in z.files]
        if cid == 'R-base' and 'supplement_source' not in z.files:
            missing.append('supplement_source')
        if missing:
            raise ValueError(f'{npz_path}: 缺少数组 {missing}')
        data = {k: np.asarray(z[k]) for k in z.files}
    n = len(inputs['topics'])
    topics = [str(t) for t in data['topics'].tolist()]
    if len(topics) != n or set(topics) != set(inputs['topics']):
        raise ValueError(f'{npz_path}: topics 与查询表不一致')
    if topics != list(inputs['topics']):
        order = [topics.index(str(t)) for t in inputs['topics']]
        for key in list(data):
            arr = data[key]
            if arr.ndim >= 1 and arr.shape[0] == n:
                data[key] = arr[np.asarray(order, dtype=np.int64)]
    doc_ids = np.asarray(data['doc_ids'])
    if doc_ids.shape != (n, POOL_SIZE) or doc_ids.dtype.kind != 'U':
        raise ValueError(f'{npz_path}: doc_ids 形状/类型错误 {doc_ids.shape}/{doc_ids.dtype}')
    for key, shape_tail in (('padded', ()), ('padded_count', ()), ('unpadded_len', ())):
        arr = np.asarray(data[key])
        if arr.shape != (n,) + shape_tail:
            raise ValueError(f'{npz_path}: {key} 形状错误 {arr.shape}')
    doc_index = dict(inputs['doc_index'])
    doc_indices = np.zeros((n, POOL_SIZE), dtype=np.int32)
    for i in range(n):
        row_docs = [str(d) for d in doc_ids[i].tolist()]
        if len(set(row_docs)) != POOL_SIZE:
            raise ValueError(f'{npz_path}: 第 {i} 行 doc_ids 重复')
        for j, d in enumerate(row_docs):
            if d not in doc_index:
                raise ValueError(f'{npz_path}: 第 {i} 行文档不在语料: {d}')
            doc_indices[i, j] = int(doc_index[d])
    pool = {
        'schema': SCHEMA_POOL,
        'condition_id': cid,
        'domain': domain,
        'split': 'train',
        'topics': list(inputs['topics']),
        'doc_ids': np.asarray(doc_ids, dtype=str),
        'doc_indices': doc_indices,
        'padded': np.asarray(data['padded'], dtype=np.uint8),
        'padded_count': np.asarray(data['padded_count'], dtype=np.int32),
        'unpadded_len': np.asarray(data['unpadded_len'], dtype=np.int32),
        'positives': list(inputs.get('positives') or []),
        'doc_index': dict(inputs.get('doc_index') or {}),
        'metadata': dict(meta.get('pool_metadata') or {}),
        'from_cache': True,
        'cached_meta': dict(meta),
    }
    if 'source_hashes' in meta and 'source_hashes' not in pool['metadata']:
        pool['metadata']['source_hashes'] = dict(meta.get('source_hashes') or {})
    if 'candidate_hash_checks' in meta:
        pool['candidate_hash_checks'] = meta.get('candidate_hash_checks')
    if 'supplement_source' in data:
        pool['supplement_source'] = np.asarray(data['supplement_source'], dtype=str)
    return pool


def _load_cached_domain(root: Path, cid: str, domain: str, signature: str,
                        inputs: Mapping[str, Any]) -> tuple[str, dict | None, dict | None, str | None]:
    npz_path, meta_path = _domain_paths(root, cid, domain)
    if not npz_path.exists() and not meta_path.exists():
        return 'missing', None, None, None
    if npz_path.exists() != meta_path.exists():
        return 'incomplete', None, None, (
            f'仅存在 {"npz" if npz_path.exists() else "meta"}，缺少另一文件')
    try:
        meta = J.read_json(meta_path)
    except Exception as exc:  # noqa: BLE001
        return 'invalid', None, None, f'meta 解析失败: {exc!r}'
    if not isinstance(meta, Mapping):
        return 'invalid', None, None, 'meta 不是 JSON 对象'
    if meta.get('schema') != SCHEMA_DOMAIN_META:
        return 'invalid', None, None, f'meta schema 错误: {meta.get("schema")!r}'
    if str(meta.get('condition_id')) != cid or str(meta.get('domain')) != domain:
        return 'invalid', None, None, 'meta condition/domain 不一致'
    if str(meta.get('signature')) != signature:
        return 'invalid', None, None, '签名与当前配置/S 来源不一致'
    actual_sha = J.sha256_file(npz_path)
    if str(meta.get('npz_sha256')) != actual_sha:
        return 'invalid', None, None, (
            f'npz 哈希不一致 {actual_sha} != {meta.get("npz_sha256")}')
    try:
        pool = _reconstruct_cached_pool(cid, domain, inputs, npz_path, meta)
    except Exception as exc:  # noqa: BLE001
        return 'invalid', None, None, f'npz 内容校验失败: {exc}'
    return 'valid', pool, dict(meta), None


def _write_domain_artifacts(root: Path, cfg: Mapping[str, Any], source_root: Path,
                            row: Mapping[str, Any], domain: str, signature: str,
                            inputs: Mapping[str, Any], pool: Mapping[str, Any],
                            cond_result: Mapping[str, Any],
                            padding_disclosure: Mapping[str, Any] | None) -> dict:
    cid = str(row['id'])
    npz_path, meta_path = _domain_paths(root, cid, domain)
    arrays_turn = cond_result['arrays']
    n = len(inputs['topics'])
    docs = np.asarray(pool['doc_ids'], dtype=str)
    if docs.shape != (n, POOL_SIZE):
        raise ValueError(f'{cid}: doc_ids 形状错误 {docs.shape}')
    out = {
        'topics': np.asarray(inputs['topics'], dtype=str),
        'doc_ids': docs,
        'recall150': np.asarray(arrays_turn['recall150'], dtype=np.float32),
        'h_pool': np.asarray(arrays_turn['h_pool'], dtype=np.int32),
        'R': np.asarray(arrays_turn['R'], dtype=np.int32),
        'no_positive': np.asarray(arrays_turn['no_positive'], dtype=np.uint8),
        'ceiling10': np.asarray(arrays_turn['ceiling10'], dtype=np.float32),
        'padded': np.asarray(arrays_turn['padded'], dtype=np.uint8),
        'padded_count': np.asarray(arrays_turn['padded_count'], dtype=np.int32),
        'unpadded_len': np.asarray(arrays_turn['unpadded_len'], dtype=np.int32),
        'unpadded_recall150': np.asarray(arrays_turn['unpadded_recall150'], dtype=np.float32),
        'unpadded_h_pool': np.asarray(arrays_turn['unpadded_h_pool'], dtype=np.int32),
        'unpadded_ceiling10': np.asarray(arrays_turn['unpadded_ceiling10'], dtype=np.float32),
        'unpadded_no_positive': np.asarray(arrays_turn['unpadded_no_positive'], dtype=np.uint8),
        'base_lost_positives': np.asarray(arrays_turn['base_lost_positives'], dtype=np.int32),
        'base_gained_positives': np.asarray(arrays_turn['base_gained_positives'], dtype=np.int32),
        'base_h_pool': np.asarray(arrays_turn['base_h_pool'], dtype=np.int32),
    }
    for key, arr in out.items():
        if arr.shape[0] != n:
            raise ValueError(f'{cid}: NPZ 数组 {key} 行数 {arr.shape[0]} != {n}')
    if cid == 'R-base':
        if 'supplement_source' not in pool:
            raise ValueError(f'{domain}: R-base pool 缺少 supplement_source')
        src = np.asarray(pool['supplement_source'], dtype=str)
        if src.shape != (n, POOL_SIZE):
            raise ValueError(f'{domain}: supplement_source 形状错误 {src.shape}')
        out['supplement_source'] = src
    J.atomic_npz(npz_path, **out)
    npz_sha = J.sha256_file(npz_path)
    meta = {
        'schema': SCHEMA_DOMAIN_META,
        'condition_id': cid,
        'domain': domain,
        'split': 'train',
        'turns': int(n),
        'topics': list(inputs['topics']),
        'signature': signature,
        'created_utc': utc_now(),
        'config': {
            'raw_sha256': config_raw_sha(cfg),
            'canonical_sha256': config_canonical_sha(cfg),
            'path': (str(cfg.get('_config_path')) if cfg.get('_config_path') else None),
        },
        'source_root': str(Path(source_root).resolve()),
        'source_hashes': dict(inputs.get('source_hashes') or {}),
        'queries_hash': inputs.get('queries_hash'),
        'corpus_sha256': inputs.get('corpus_sha256'),
        'label_sha': inputs.get('label_sha'),
        'pool_source': row.get('pool_source'),
        'compare_to': row.get('compare_to'),
        'pool_metadata': copy.deepcopy(dict(pool.get('metadata') or {})),
        'candidate_hash_checks': copy.deepcopy(
            pool.get('candidate_hash_checks') or (pool.get('metadata') or {}).get('candidate_hash_checks')),
        'padding_disclosure': copy.deepcopy(dict(padding_disclosure or {})),
        'metrics': copy.deepcopy(cond_result['metrics']),
        'vs_base': copy.deepcopy(cond_result['vs_base']),
        'vs_reference': copy.deepcopy(cond_result['vs_reference']),
        'arrays': {k: {'shape': list(v.shape), 'dtype': str(v.dtype)}
                   for k, v in out.items()},
        'required_arrays': list(REQUIRED_NPZ_KEYS) + (
            ['supplement_source'] if cid == 'R-base' else []),
        'npz_sha256': npz_sha,
        'npz_bytes': int(npz_path.stat().st_size),
    }
    J.atomic_json(meta_path, meta)
    return meta


def _domain_job(payload: Mapping[str, Any]) -> dict:
    root = Path(payload['root'])
    cfg = dict(payload['cfg'])
    source_root = Path(payload['source_root'])
    domain = str(payload['domain'])
    resume = bool(payload.get('resume', True))
    predictions_root = payload.get('predictions_root')
    inputs = load_domain_inputs(cfg, source_root, domain)
    rows = _coverage_rows(cfg)
    pools: dict[str, dict] = {}
    to_write: dict[str, tuple[dict, str]] = {}
    cache_status: dict[str, str] = {}
    cached_metas: dict[str, dict] = {}
    bm25_bundle = None
    lexical = None
    for row in rows:
        cid = str(row['id'])
        signature = _domain_signature(cfg, source_root, row, domain, inputs)
        if resume:
            status, cached_pool, cached_meta, reason = _load_cached_domain(
                root, cid, domain, signature, inputs)
            if status == 'valid':
                pools[cid] = cached_pool
                cache_status[cid] = 'hit'
                cached_metas[cid] = cached_meta or {}
                continue
            if status == 'invalid':
                npz_path, meta_path = _domain_paths(root, cid, domain)
                raise ValueError(
                    f'{domain}/{cid}: 现有覆盖缓存无效（{reason}）；请使用新运行根或检查文件: '
                    f'{npz_path} / {meta_path}')
        if cid in ('R-base', 'R-rrf', 'R-lex'):
            if bm25_bundle is None:
                bm25_bundle = _compute_bm25_bundle(
                    inputs, cfg, lexical=lexical,
                    cache_dir=root / 'coverage' / 'cache')
            pool = pool_for_condition(cid, inputs, cfg, score_cache=bm25_bundle,
                                      cache_dir=root / 'coverage' / 'cache')
        else:
            pool = pool_for_condition(cid, inputs, cfg)
        pools[cid] = pool
        to_write[cid] = (row, signature)
        cache_status[cid] = 'computed'
    metrics_all = coverage_metrics(cfg, source_root, domain, pools,
                                   predictions_root=predictions_root)
    artifacts: dict[str, dict] = {}
    for cid, (row, signature) in to_write.items():
        meta = _write_domain_artifacts(
            root, cfg, source_root, row, domain, signature, inputs, pools[cid],
            metrics_all['conditions'][cid], metrics_all['padding_disclosure'].get(cid))
        npz_path, meta_path = _domain_paths(root, cid, domain)
        artifacts[cid] = {
            'npz': npz_path.relative_to(root).as_posix(),
            'meta': meta_path.relative_to(root).as_posix(),
            'npz_sha256': meta['npz_sha256'],
            'meta_sha256': J.sha256_file(meta_path),
            'signature': signature,
        }
    for cid, meta in cached_metas.items():
        npz_path, meta_path = _domain_paths(root, cid, domain)
        artifacts[cid] = {
            'npz': npz_path.relative_to(root).as_posix(),
            'meta': meta_path.relative_to(root).as_posix(),
            'npz_sha256': meta.get('npz_sha256'),
            'meta_sha256': J.sha256_file(meta_path),
            'signature': meta.get('signature'),
        }
    conditions_out: dict[str, dict] = {}
    for row in rows:
        cid = str(row['id'])
        cres = metrics_all['conditions'][cid]
        conditions_out[cid] = {
            'condition_id': cid,
            'pool_source': cres.get('pool_source'),
            'compare_to': cres.get('compare_to'),
            'metrics': copy.deepcopy(cres['metrics']),
            'vs_base': copy.deepcopy(cres['vs_base']),
            'vs_reference': copy.deepcopy(cres['vs_reference']),
            'artifact': artifacts.get(cid),
            'cache_status': cache_status.get(cid),
        }
    return {
        'schema': 'top100-ablation-coverage-domain-result-v1',
        'status': 'ok',
        'domain': domain,
        'turns': metrics_all['turns'],
        'topics': metrics_all['topics'],
        'conditions': conditions_out,
        'supplement_tracking': metrics_all['supplement_tracking'],
        'padding_disclosure': metrics_all['padding_disclosure'],
        'candidate_hash_checks': metrics_all['candidate_hash_checks'],
        'source_hashes': dict(inputs.get('source_hashes') or {}),
        'source_hashes_full': dict(inputs.get('source_hashes') or {}),
        'queries_hash': inputs.get('queries_hash'),
        'corpus_sha256': inputs.get('corpus_sha256'),
        'label_sha': inputs.get('label_sha'),
        'cache_status': cache_status,
    }


# --------------------------------------------------------------------------- 聚合

_METRIC_COUNT_FIELDS = {
    'turns', 'R_total', 'R_zero_turns', 'turns_with_R_gt_0',
    'pool_positives_total', 'turns_with_pool_positive',
    'no_positive_turns', 'padded_turns', 'padded_docs_total',
    'unpadded_len_total', 'unpadded_turns', 'unpadded_h_pool_total',
    'unpadded_no_positive_turns',
}
_VS_COUNT_FIELDS = {
    'turns', 'lost_positives_total', 'gained_positives_total',
    'lost_positive_unique_docs', 'gained_positive_unique_docs',
    'turns_with_lost', 'turns_with_gained',
    'turns_lower', 'turns_higher', 'turns_equal',
    'turns_h_pool_lower', 'turns_h_pool_higher', 'turns_h_pool_equal',
    'turns_recall150_lower', 'turns_recall150_higher', 'turns_recall150_equal',
    'turns_ceiling10_lower', 'turns_ceiling10_higher', 'turns_ceiling10_equal',
    'turns_pool_set_same', 'turns_pool_order_same',
}


def _numeric_keys(dicts: Sequence[Mapping[str, Any]]) -> list[str]:
    keys: set[str] = set()
    for d in dicts:
        for k, v in d.items():
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                keys.add(k)
    return sorted(keys)


def _aggregate_macro_totals(domain_dicts: Sequence[Mapping[str, Any]],
                            count_fields: set[str]) -> tuple[dict, dict]:
    if not domain_dicts:
        return {}, {}
    keys = _numeric_keys(domain_dicts)
    macro: dict[str, Any] = {}
    totals: dict[str, Any] = {}
    for key in keys:
        vals = [float(d[key]) for d in domain_dicts if key in d and isinstance(d[key], (int, float))]
        if not vals:
            continue
        macro[key] = float(sum(vals) / len(vals))
        if key in count_fields:
            totals[key] = float(sum(vals))
    macro['domains'] = int(len(domain_dicts))
    totals['domains'] = int(len(domain_dicts))
    return macro, totals


def _aggregate_vs(domain_results: Sequence[Mapping[str, Any]],
                  kind: str) -> tuple[dict, dict]:
    dicts = []
    ref_name = None
    for res in domain_results:
        d = res.get(kind)
        if isinstance(d, Mapping) and d.get('status') == 'ok':
            dicts.append(d)
            if ref_name is None:
                ref_name = d.get('reference_condition')
        elif isinstance(d, Mapping) and ref_name is None:
            ref_name = d.get('reference_condition')
    if not dicts:
        return ({'status': 'not_available', 'reference_condition': ref_name},
                {'status': 'not_available', 'reference_condition': ref_name})
    macro, totals = _aggregate_macro_totals(dicts, _VS_COUNT_FIELDS)
    macro['status'] = 'ok'
    macro['reference_condition'] = ref_name
    totals['status'] = 'ok'
    totals['reference_condition'] = ref_name
    return macro, totals


def _aggregate_padding(per_domain: Mapping[str, Mapping[str, Any]],
                       domains: Sequence[str]) -> dict:
    conditions: dict[str, dict] = {}
    cids = set()
    for d in domains:
        cids.update((per_domain.get(d) or {}).keys())
    for cid in sorted(cids):
        dist = {}
        sums = {
            'turns': 0, 'turns_with_padding': 0, 'padded_docs_total': 0,
            'padded_slot_share_num': 0, 'padded_slot_share_den': 0,
            'max_padded_per_turn': 0, 'min_padded_per_turn': None,
        }
        policies = set()
        for d in domains:
            disc = (per_domain.get(d) or {}).get(cid)
            if disc is None:
                continue
            dist[str(d)] = copy.deepcopy(disc)
            tmp = int(disc.get('turns', 0))
            sums['turns'] += tmp
            sums['turns_with_padding'] += int(disc.get('turns_with_padding', 0))
            sums['padded_docs_total'] += int(disc.get('padded_docs_total', 0))
            sums['padded_slot_share_num'] += int(disc.get('padded_docs_total', 0))
            sums['padded_slot_share_den'] += tmp * POOL_SIZE
            sums['max_padded_per_turn'] = max(
                sums['max_padded_per_turn'], int(disc.get('max_padded_per_turn', 0)))
            mn = int(disc.get('min_padded_per_turn', 0))
            sums['min_padded_per_turn'] = mn if sums['min_padded_per_turn'] is None else min(
                sums['min_padded_per_turn'], mn)
            policies.add(str(disc.get('policy')))
        turns = sums['turns']
        totals = {
            'turns': int(turns),
            'turns_with_padding': int(sums['turns_with_padding']),
            'padded_turns_rate': float(sums['turns_with_padding']) / turns if turns else 0.0,
            'padded_docs_total': int(sums['padded_docs_total']),
            'padded_slot_share': (
                float(sums['padded_slot_share_num']) / float(sums['padded_slot_share_den'])
                if sums['padded_slot_share_den'] else 0.0),
            'max_padded_per_turn': int(sums['max_padded_per_turn']),
            'min_padded_per_turn': int(sums['min_padded_per_turn'] or 0),
            'policies': sorted(policies),
        }
        conditions[cid] = {
            'condition_id': cid,
            'domains': dist,
            'totals': totals,
            'policy': sorted(policies)[0] if len(policies) == 1 else sorted(policies),
        }
    return {'conditions': conditions, **({'R-lex': conditions['R-lex']} if 'R-lex' in conditions else {})}


def _aggregate_supplement(per_domain: Mapping[str, Mapping[str, Any] | None],
                          domains: Sequence[str]) -> dict:
    ok_domains = []
    missing = []
    totals_scalar = {
        'turns': 0,
        'supplement_docs_total': 0,
        'supplement_relevant_total': 0,
        'supplement_relevant_unique_docs': 0,
        'supplement_unique_docs': 0,
        'turns_with_relevant_supplement': 0,
    }
    source_totals: dict[str, dict[str, int]] = {}
    target_names = ('a000_top100', 'a111_top10', 'a111_top1')
    target_available = {t: [] for t in target_names}
    target_missing = {t: [] for t in target_names}
    target_sums = {
        t: {'hits_relevant_total': 0, 'hits_all_total': 0,
            'turns_with_relevant_hit': 0, 'turns_with_any_hit': 0,
            'hits_relevant_unique_docs': 0}
        for t in target_names
    }
    target_meta = {t: None for t in target_names}
    per_domain_out = {}
    for d in domains:
        rec = per_domain.get(str(d))
        if not isinstance(rec, Mapping) or rec.get('status') != 'ok':
            missing.append(str(d))
            per_domain_out[str(d)] = copy.deepcopy(rec) if isinstance(rec, Mapping) else {
                'status': 'not_available', 'reason': 'missing'}
            for t in target_names:
                target_missing[t].append(str(d))
            continue
        ok_domains.append(str(d))
        per_domain_out[str(d)] = copy.deepcopy(dict(rec))
        for k in totals_scalar:
            totals_scalar[k] += int(rec.get(k, 0))
        for src, vals in (rec.get('by_source') or {}).items():
            dst = source_totals.setdefault(str(src), {})
            for k, v in dict(vals).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    dst[k] = int(dst.get(k, 0)) + int(v)
        for t in target_names:
            trec = rec.get(t) or (rec.get('targets') or {}).get(t)
            if not isinstance(trec, Mapping):
                target_missing[t].append(str(d))
                continue
            if trec.get('status') == 'ok':
                target_available[t].append(str(d))
                if target_meta[t] is None or 'file_sha256' not in target_meta[t]:
                    target_meta[t] = {'path': trec.get('path'),
                                      'file_sha256': trec.get('file_sha256')}
                for k in target_sums[t]:
                    target_sums[t][k] += int(trec.get(k, 0) or 0)
            else:
                target_missing[t].append(str(d))
                if target_meta[t] is None:
                    target_meta[t] = {'status': trec.get('status'),
                                      'reason': trec.get('reason'),
                                      'path': trec.get('path')}
    targets_out: dict[str, Any] = {}
    for t in target_names:
        avail = target_available[t]
        miss = target_missing[t]
        if len(avail) == len(domains) and len(domains) > 0:
            status = 'ok'
        elif not avail:
            status = 'not_available'
        else:
            status = 'partial'
        entry: dict[str, Any] = {
            'status': status,
            'domains_available': avail,
            'domains_missing': miss,
        }
        if target_meta[t]:
            entry.update({k: v for k, v in target_meta[t].items() if k not in entry})
        if avail:
            entry.update({k: int(v) for k, v in target_sums[t].items()})
        else:
            for k in target_sums[t]:
                entry[k] = None
        targets_out[t] = entry
    if len(ok_domains) == len(domains) and domains:
        status = 'ok'
    elif not ok_domains:
        status = 'not_available'
    else:
        status = 'partial'
    totals = {**totals_scalar, 'by_source': source_totals, 'domains': len(ok_domains),
              **targets_out}
    return {
        'status': status,
        'domains_available': ok_domains,
        'domains_missing': missing,
        'totals': totals,
        'targets': targets_out,
        'per_domain': per_domain_out,
    }


def _aggregate_candidate_checks(per_domain: Mapping[str, Any],
                                domains: Sequence[str]) -> dict:
    checks = {}
    checked = []
    missing = []
    all_match = True
    for d in domains:
        rec = per_domain.get(str(d))
        if isinstance(rec, Mapping) and rec.get('candidate_hash_match') is not None:
            checks[str(d)] = copy.deepcopy(dict(rec))
            checked.append(str(d))
            if not (rec.get('candidate_hash_match') and rec.get('doc_order_match')
                    and rec.get('supplement_sources_match')):
                all_match = False
        else:
            missing.append(str(d))
            checks[str(d)] = copy.deepcopy(rec) if isinstance(rec, Mapping) else {
                'status': 'not_available'}
            all_match = False
    return {
        'all_match': bool(all_match and not missing),
        'domains_checked': checked,
        'domains_missing': missing,
        'domains': checks,
    }


def _write_condition_meta(root: Path, cfg: Mapping[str, Any], cid: str, entry: dict,
                          created_utc: str) -> Path:
    path = Path(root) / 'coverage' / cid / 'meta.json'
    payload = {
        'schema': SCHEMA_CONDITION_META,
        'condition_id': cid,
        'created_utc': created_utc,
        'config': {
            'raw_sha256': config_raw_sha(cfg),
            'canonical_sha256': config_canonical_sha(cfg),
        },
        'pool_source': entry.get('pool_source'),
        'compare_to': entry.get('compare_to'),
        'domains': list(entry.get('domains') or {}),
        'macro': entry.get('macro'),
        'totals': entry.get('totals'),
        'macro_vs_base': entry.get('macro_vs_base'),
        'totals_vs_base': entry.get('totals_vs_base'),
        'macro_vs_reference': entry.get('macro_vs_reference'),
        'totals_vs_reference': entry.get('totals_vs_reference'),
        'domain_artifacts': {
            d: (entry.get('domains') or {}).get(d, {}).get('artifact')
            for d in (entry.get('domains') or {})
        },
    }
    J.atomic_json(path, payload)
    return path


def build_coverage(root: Path | str, cfg: Mapping[str, Any] | None, *,
                   source_root: Path | str | None = None,
                   domains: Sequence[str] | None = None,
                   resume: bool = True, workers: int = 1,
                   predictions_root: Path | str | None = None) -> dict:
    """运行五个 R 覆盖诊断并写入 <root>/coverage 与 reports/coverage_raw.json。

    - source_root 默认取 cfg['source']['S']['root']（相对仓库根解析）。
    - 仅读取 S；所有输出写 root；resume=True 时校验已有 NPZ/meta 签名与文件哈希，
      不匹配立即报错（不覆盖），缺失或未完成则补算并原子写入。
    - workers>1 时按域并行（ProcessPoolExecutor）；单域失败记录到 errors/partial。
    """
    ccfg = _require_cfg(cfg)
    root = Path(root).resolve()
    if source_root is None:
        src = (ccfg.get('source') or {}).get('S') or {}
        if not src.get('root'):
            raise ValueError('source_root 为空且 cfg.source.S.root 缺失')
        S = Path(str(src['root']))
        if not S.is_absolute():
            S = J.REPO / S
    else:
        S = Path(source_root)
    S = S.resolve()
    if not S.is_dir():
        raise FileNotFoundError(f'只读来源根 S 不存在: {S}')
    if root == S or S in root.parents:
        raise ValueError(f'输出根 {root} 位于只读来源 S={S} 内，拒绝写入')
    lex_root = _resolve_lexical_root(ccfg).resolve()
    if root == lex_root or lex_root in root.parents:
        raise ValueError(f'输出根 {root} 位于 BM25 索引根 {lex_root} 内，拒绝写入')
    all_domains = [str(d) for d in (ccfg.get('domains') or [])]
    if not all_domains:
        raise ValueError('cfg.domains 为空')
    req_domains = [str(d) for d in (domains if domains is not None else all_domains)]
    if len(req_domains) != len(set(req_domains)):
        raise ValueError(f'domains 存在重复: {req_domains}')
    unknown = sorted(set(req_domains) - set(all_domains))
    if unknown:
        raise ValueError(f'domains 不在 cfg.domains 中: {unknown}')
    rows = _coverage_rows(ccfg)
    params = _hybrid_params(ccfg)
    if int(workers) < 1:
        raise ValueError(f'workers 必须 >=1，收到 {workers}')
    root.mkdir(parents=True, exist_ok=True)
    (root / 'coverage').mkdir(parents=True, exist_ok=True)
    (root / 'reports').mkdir(parents=True, exist_ok=True)
    # predictions_root 默认输出根：从 <root>/oof/A000、<root>/oof/A111 读取最终顺序；
    # 文件缺失时在 supplement_tracking 中记 not_available，不使覆盖计算失败。
    pred_root = Path(predictions_root).resolve() if predictions_root is not None else root
    payload_base = {
        'root': str(root),
        'cfg': copy.deepcopy(dict(ccfg)),
        'source_root': str(S),
        'resume': bool(resume),
        'predictions_root': str(pred_root),
    }
    domain_results: dict[str, dict] = {}
    errors: dict[str, dict] = {}
    if int(workers) > 1 and len(req_domains) > 1:
        with ProcessPoolExecutor(max_workers=min(int(workers), len(req_domains))) as ex:
            futures = {ex.submit(_domain_job, {**payload_base, 'domain': d}): d
                       for d in req_domains}
            for fut, d in futures.items():
                try:
                    domain_results[d] = fut.result()
                except Exception as exc:  # noqa: BLE001
                    errors[d] = {'error': repr(exc), 'traceback': traceback.format_exc()}
    else:
        for d in req_domains:
            try:
                domain_results[d] = _domain_job({**payload_base, 'domain': d})
            except Exception as exc:  # noqa: BLE001
                errors[d] = {'error': repr(exc), 'traceback': traceback.format_exc()}
    completed = [d for d in req_domains if d in domain_results]
    missing = [d for d in req_domains if d not in domain_results]
    created = utc_now()

    # 汇总条件
    conditions_out: dict[str, dict] = {}
    for row in rows:
        cid = str(row['id'])
        dom_out: dict[str, dict] = {}
        domain_meta_list: list[dict] = []
        for d in completed:
            cres = domain_results[d]['conditions'].get(cid)
            if cres is None:
                continue
            dom_out[d] = {
                'metrics': copy.deepcopy(cres['metrics']),
                'vs_base': copy.deepcopy(cres['vs_base']),
                'vs_reference': copy.deepcopy(cres['vs_reference']),
                'pool_source': cres.get('pool_source'),
                'compare_to': cres.get('compare_to'),
                'cache_status': cres.get('cache_status'),
                'artifact': copy.deepcopy(cres.get('artifact')),
            }
            domain_meta_list.append(cres)
        macro, totals = _aggregate_macro_totals(
            [x['metrics'] for x in domain_meta_list], _METRIC_COUNT_FIELDS)
        macro_vs_base, totals_vs_base = _aggregate_vs(domain_meta_list, 'vs_base')
        macro_vs_ref, totals_vs_ref = _aggregate_vs(domain_meta_list, 'vs_reference')
        total_turns = int(sum(int(x['metrics'].get('turns', 0)) for x in domain_meta_list))
        total_pool_pos = int(sum(int(x['metrics'].get('pool_positives_total', 0))
                                 for x in domain_meta_list))
        total_no_pos = int(sum(int(x['metrics'].get('no_positive_turns', 0))
                               for x in domain_meta_list))
        total_unique_pos = int(sum(int(x['metrics'].get('pool_positive_unique_docs', 0))
                                   for x in domain_meta_list))
        total_padded = int(sum(int(x['metrics'].get('padded_docs_total', 0))
                               for x in domain_meta_list))
        total_padded_turns = int(sum(int(x['metrics'].get('padded_turns', 0))
                                     for x in domain_meta_list))
        lost_total = int(sum(int(x['vs_base'].get('lost_positives_total', 0))
                             for x in domain_meta_list
                             if isinstance(x.get('vs_base'), Mapping)
                             and x['vs_base'].get('status') == 'ok'))
        gained_total = int(sum(int(x['vs_base'].get('gained_positives_total', 0))
                               for x in domain_meta_list
                               if isinstance(x.get('vs_base'), Mapping)
                               and x['vs_base'].get('status') == 'ok'))
        if len(dom_out) == len(all_domains) and len(dom_out) > 0:
            cid_status = 'complete'
        elif dom_out:
            cid_status = 'partial'
        else:
            cid_status = 'missing'
        entry = {
            'id': cid,
            'condition_id': cid,
            'status': cid_status,
            'group': row.get('group'),
            'priority': row.get('priority'),
            'compute': row.get('compute'),
            'pool_source': row.get('pool_source'),
            'compare_to': row.get('compare_to'),
            'change': row.get('change'),
            'turns': total_turns,
            'domains_reported': int(len(dom_out)),
            'domains_expected': int(len(all_domains)),
            'positives_in_pool': total_pool_pos,
            'no_positive_turns': total_no_pos,
            'unique_positives': total_unique_pos,
            'lost_positives': lost_total,
            'gained_positives': gained_total,
            'recall150': macro.get('recall150'),
            'recall150_unpadded': macro.get('unpadded_recall150'),
            'reachable_ndcg10_upper': macro.get('ceiling10'),
            'ceiling10': macro.get('ceiling10'),
            'zero_padding_count': total_padded,
            'padded_docs_total': total_padded,
            'padded_turns': total_padded_turns,
            'padded_turns_rate': (
                float(total_padded_turns) / float(total_turns) if total_turns else 0.0),
            'zero_padding_disclosed': bool(cid == 'R-lex'),
            'domains': dom_out,
            'domains_complete': [d for d in all_domains if d in dom_out],
            'domains_missing': [d for d in all_domains if d not in dom_out],
            'macro': macro,
            'totals': totals,
            'macro_vs_base': macro_vs_base,
            'totals_vs_base': totals_vs_base,
            'macro_vs_reference': macro_vs_ref,
            'totals_vs_reference': totals_vs_ref,
        }
        conditions_out[cid] = entry
        _write_condition_meta(root, ccfg, cid, entry, created)

    per_domain_metrics = {
        cid: {d: copy.deepcopy(entry['metrics']) for d, entry in cond['domains'].items()}
        for cid, cond in conditions_out.items()
    }
    padding_per_domain = {d: domain_results[d].get('padding_disclosure') or {}
                          for d in completed}
    padding_agg = _aggregate_padding(padding_per_domain, completed)
    padding_agg['policy'] = params['lex_padding_policy']

    supplement_per_domain = {
        d: domain_results[d].get('supplement_tracking') for d in completed
    }
    supplement_agg = _aggregate_supplement(supplement_per_domain, all_domains)
    if 'R-base' in conditions_out:
        supp_targets = supplement_agg.get('targets') or {}
        supp_totals = supplement_agg.get('totals') or {}
        rb = conditions_out['R-base']

        def _target_hits(name: str, field: str = 'hits_relevant_total'):
            t = supp_targets.get(name) or {}
            if t.get('status') in ('ok', 'partial') and t.get(field) is not None:
                return int(t[field])
            return None

        rb['supplement_relevant_docs'] = (
            int(supp_totals['supplement_relevant_total'])
            if supplement_agg.get('status') in ('ok', 'partial') else None)
        rb['supplement_to_A000_top100'] = _target_hits('a000_top100')
        rb['supplement_to_A111_top10'] = _target_hits('a111_top10')
        rb['supplement_to_A111_top1'] = _target_hits('a111_top1')
        rb['supplement_tracking'] = copy.deepcopy(supplement_agg)

    candidate_checks_per_domain = {
        d: domain_results[d].get('candidate_hash_checks') for d in completed
    }
    candidate_agg = _aggregate_candidate_checks(candidate_checks_per_domain, all_domains)

    source_hashes_by_domain = {
        d: copy.deepcopy(domain_results[d].get('source_hashes') or {})
        for d in completed
    }
    cache_status = {d: copy.deepcopy(domain_results[d].get('cache_status') or {})
                    for d in completed}
    status = ('complete' if not errors and not missing
              and all(d in domain_results for d in req_domains) else 'partial')
    complete_all = (set(completed) == set(all_domains) and not errors
                    and all(d in domain_results for d in all_domains))
    coverage = {
        'schema': SCHEMA_COVERAGE,
        'created_utc': created,
        'status': status,
        'complete_requested_domains': bool(not errors and not missing),
        'complete_all_config_domains': bool(complete_all),
        'domains_requested': req_domains,
        'domains_completed': completed,
        'domains_missing': missing,
        'domains_failed': sorted(errors.keys()),
        'errors': errors,
        'config': {
            'path': (str(ccfg.get('_config_path')) if ccfg.get('_config_path') else None),
            'raw_sha256': config_raw_sha(ccfg),
            'canonical_sha256': config_canonical_sha(ccfg),
            'coverage_rows': [copy.deepcopy(dict(r)) for r in rows],
            'pool_size': params['pool_size'],
            'retrieval_depth': params['retrieval_depth'],
            'rrf_k': params['rrf_k'],
            'weights_first_turn': params['weights_first_turn'],
            'weights_follow_up': params['weights_follow_up'],
            'locked_bge': params['locked_bge'],
            'supplement_count': params['supplement_count'],
            'primary_pool_depth': params['primary_pool_depth'],
            'lexical_index_root': params['lexical_index_root'],
            'lex_zero_padding': params['lex_padding_policy'],
        },
        'source': {
            'root': str(S),
            'config_source': copy.deepcopy(ccfg.get('source')),
            'hashes_by_domain': source_hashes_by_domain,
            'queries_hash_by_domain': {
                d: domain_results[d].get('queries_hash') for d in completed},
            'corpus_sha256_by_domain': {
                d: domain_results[d].get('corpus_sha256') for d in completed},
            'label_sha_by_domain': {
                d: domain_results[d].get('label_sha') for d in completed},
        },
        'source_hashes': source_hashes_by_domain,
        'conditions': conditions_out,
        'metrics': {cid: copy.deepcopy(c['macro']) for cid, c in conditions_out.items()},
        'macro': {cid: copy.deepcopy(c['macro']) for cid, c in conditions_out.items()},
        'totals': {cid: copy.deepcopy(c['totals']) for cid, c in conditions_out.items()},
        'per_domain': per_domain_metrics,
        'supplement_tracking': supplement_agg,
        'padding_disclosure': padding_agg,
        'candidate_hash_checks': candidate_agg,
        'cache_status': cache_status,
        'turns_total': int(sum(domain_results[d]['turns'] for d in completed)),
        'turns_by_domain': {d: int(domain_results[d]['turns']) for d in completed},
        'paths': {
            'coverage_json': 'coverage/coverage.json',
            'coverage_raw': 'reports/coverage_raw.json',
            'coverage_dir': 'coverage',
            'bm25_cache_dir': 'coverage/cache/bm25',
        },
        'notes': [
            'R 覆盖诊断仅使用 Train 查询、Train qrels 与只读 S 缓存；未读取 Dev。',
            'R-base 已逐轮重放 select_candidate_pool 并核对旧 candidate_hash 与文档顺序。',
            '仅 R-lex 使用零分补位；NPZ 同时保存补位与不补位指标。',
            '域内先对轮次平均，再对域等权宏平均；覆盖上限不是最终重排成绩。',
        ],
    }
    cov_path = root / 'coverage' / 'coverage.json'
    J.atomic_json(cov_path, coverage)
    J.atomic_json(root / 'reports' / 'coverage_raw.json', coverage)
    return coverage


# --------------------------------------------------------------------------- CLI

def _parse_domains(values: Sequence[str] | None) -> list[str] | None:
    if not values:
        return None
    out: list[str] = []
    for v in values:
        for token in str(v).replace(' ', ',').split(','):
            token = token.strip()
            if token:
                out.append(token)
    return out or None


def cli_main(argv: Sequence[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(
        description='RETECO 2a R 覆盖诊断（Train only，只读旧来源 S）')
    parser.add_argument('--root', required=True, help='新运行根（输出仅写此目录）')
    parser.add_argument(
        '--config', default=str(J.REPO / 'configs' / 'top100_ablation.json'),
        help='消融配置 JSON 路径')
    parser.add_argument('--source-root', default=None, help='只读旧来源 S 根；默认取配置')
    parser.add_argument('--domains', nargs='*', default=None, help='限定域（默认配置全部 11 域）')
    parser.add_argument('--resume', action='store_true', default=False,
                        help='复用签名/哈希一致的已有覆盖产物')
    parser.add_argument('--workers', type=int, default=1, help='域级并行进程数')
    parser.add_argument('--predictions-root', default=None,
                        help='读取 oof/A000、oof/A111 的根；默认同 --root')
    args = parser.parse_args(argv)
    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        raise FileNotFoundError(f'缺少消融配置: {cfg_path}')
    cfg = J.read_json(cfg_path)
    cfg['_config_path'] = str(cfg_path)
    root = Path(args.root)
    if not root.is_absolute():
        root = (Path.cwd() / root).resolve()
    result = build_coverage(
        root, cfg, source_root=args.source_root,
        domains=_parse_domains(args.domains), resume=bool(args.resume),
        workers=int(args.workers),
        predictions_root=args.predictions_root)
    print(json.dumps({
        'root': str(root),
        'status': result.get('status'),
        'domains_completed': result.get('domains_completed'),
        'domains_failed': result.get('domains_failed'),
        'coverage_json': str(root / 'coverage' / 'coverage.json'),
        'coverage_raw': str(root / 'reports' / 'coverage_raw.json'),
        'conditions': list((result.get('conditions') or {}).keys()),
    }, ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    cli_main()
