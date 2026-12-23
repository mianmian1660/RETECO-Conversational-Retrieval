"""百篇候选重排十组实验：独立评测、配对统计、选择规则与中文报告。

做什么：
- 严格读取并校验新格式预测 NPZ（固定前百、局部/原候选两套下标、头部活动区域）、
  Dev TREC 与无交换对照基线（从旧 150 列 scores 稳定降序恢复，不读旧 order/TREC）；
- 对 Train OOF 与公开 Dev 做独立评测：纯 Python 复算逐轮 nDCG@10 / MRR@100 / Hit@1 /
  Recall@100，可选 pytrec_eval 交叉复算（缺失时纯 Python 运行）；
- 封存与验证：严格从冻结的域、方法与产物类型生成预期清单，双向比对文件清单与哈希；
- 配对统计：按域内整段对话重采样的配对 bootstrap、对话级配对置换 + Holm 校正；
- 固定选择规则：0.003 门槛、至少 3/5 折为正、0.001 近似并列下按前向次数/耗时/表格顺序裁决；
- 仅对入选方法与对照做一次 Dev 主比较，输出增益分解与中文报告。

只读：评测绝不回写模型、特征、候选或配置；无商业 API、无远程推理、无云端缓存。
历史冻结结果（含交换 0.704352/0.682972；无交换对照 0.71436724/0.694134）只作来源展示，
不参与任何选择或排序计算。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json
import math
import os
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from common.joint import (
    REPO, atomic_json, atomic_write_bytes, config, dcg_at_k, filtered_judgments,
    fingerprint, idcg10, read_json, read_jsonl, sha256_file,
)
from common.joint import queries as official_queries

# --------------------------------------------------------------------------- 常量

SCHEMA = 'top100-independent-eval-v1'
SEAL_SCHEMA = 'top100-sealed-predictions-v1'
SELECTION_SCHEMA = 'top100-selection-v1'
REPORT_SCHEMA = 'top100-report-v1'

METHOD_IDS = (
    'discount_pair',
    'first_hit',
    'query_only',
    'current_chunk',
    'author_prompt',
    'qwen_check',
    'evidence_mean',
    'hard_negative',
    'hard_negative_head',
    'joint_evidence',
)
CONTROL_ID = 'direct_fusion'
METHOD_ORDER = {m: i for i, m in enumerate(METHOD_IDS)}

METHOD_NAMES_ZH = {
    'discount_pair': '折扣加权成对排序',
    'first_hit': '首位优先排序',
    'query_only': '当前问题独立判断',
    'current_chunk': '当前问题定位片段',
    'author_prompt': '专用提示重判',
    'qwen_check': '通用模型复核',
    'evidence_mean': '多视角证据融合',
    'hard_negative': '难负例微调',
    'hard_negative_head': '难负例微调仅重排头部',
    'joint_evidence': '联合证据重排',
}
CONTROL_NAME_ZH = '无交换直接融合排序（对照）'

# 历史冻结来源：仅展示，不参与任何选择、门槛、排序或统计复算。
HISTORICAL_FROZEN = {
    'with_swap': {
        'label': '原冻结联合重排（含交换）',
        'train_oof': 0.704352,
        'dev': 0.682972,
    },
    'no_swap': {
        'label': '联合分直接排序（无交换对照，旧结果事后复算）',
        'train_oof': 0.71436724,
        'dev': 0.694134,
    },
}
SWAP_CANCELLATION_GAIN = {
    'train_oof': round(0.71436724 - 0.704352, 12),
    'dev': round(0.694134 - 0.682972, 12),
    'note': '取消交换带来的增益单独列示，不与本轮十组方法增益合并。',
}
OLD_SOURCE_RUN = 'runs/local-only-joint-ranking-20261221-2f5c3c2'
OLD_FROZEN_GIT_SHA = 'b76144d75a26ff2ba84dad1cffe026777bb294f4'

TOP_DEPTH = 100
POOL_SIZE_DEFAULT = 150
MOVABLE_DEPTHS = (30, 100)
TOLERANCE = 1e-6
RECALL_TOLERANCE = 1e-9
SUPPORTED_SPLITS = ('train', 'dev')

# 计划预设的前向评分次数默认值（实际值优先取记录；可被 cfg 覆盖）。
# 头部微调也按百篇计 211300；joint_evidence 默认 = 适配器百篇 211300 + 四视角 253560。
DEFAULT_FORWARD_PAIRS = {
    CONTROL_ID: 0,
    'discount_pair': 0,
    'first_hit': 0,
    'query_only': 63390,
    'current_chunk': 63390,
    'author_prompt': 63390,
    'qwen_check': 63390,
    'evidence_mean': 253560,
    'hard_negative': 211300,
    'hard_negative_head': 211300,
    'joint_evidence': 464860,
}

MACRO_KEYS = (
    'ndcg10', 'mrr100', 'recip_rank', 'top1_hit', 'recall100',
    'u10', 'u100', 'u150', 'within10_gap', 'deep100_gap',
    'cutoff_gap', 'candidate_missing',
)
GROUP_KEYS = ('first_turn', 'follow_up', 'single_positive', 'multi_positive')


def utc_now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_sha() -> str | None:
    """返回当前仓库 HEAD（只读，失败返回 None）。"""
    try:
        import subprocess
        out = subprocess.run(
            ['git', 'rev-parse', 'HEAD'], cwd=str(REPO), capture_output=True,
            text=True, check=True)
        sha = out.stdout.strip()
        return sha or None
    except Exception:  # noqa: BLE001
        return None


def load_config(path: Path | str | None = None) -> dict:
    """加载配置并记录来源路径；默认读取 configs/top100_ranking.json。"""
    p = Path(path) if path is not None else REPO / 'configs/top100_ranking.json'
    if not p.is_file():
        raise FileNotFoundError(f'缺少顶层重构配置文件: {p}')
    cfg = config(p)
    cfg['_config_path'] = str(p)
    return cfg


def config_sha_for(cfg: dict, cfg_path: Path | str | None = None) -> str:
    """配置 SHA：优先原始配置文件哈希；无路径时用规范化 JSON 哈希。"""
    candidates = []
    if cfg_path is not None:
        candidates.append(Path(cfg_path))
    if isinstance(cfg, dict) and cfg.get('_config_path'):
        candidates.append(Path(str(cfg['_config_path'])))
    for p in candidates:
        if p.is_file():
            return sha256_file(p)
    clean = {k: v for k, v in cfg.items() if not str(k).startswith('_')}
    payload = json.dumps(clean, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _cfg_domains(cfg: dict) -> list[str]:
    domains = cfg.get('domains')
    if not isinstance(domains, (list, tuple)) or not domains:
        raise ValueError('配置缺少非空 domains 列表')
    out = [str(d) for d in domains]
    if len(out) != len(set(out)):
        raise ValueError('配置 domains 有重复')
    if any(not d for d in out):
        raise ValueError('配置 domains 含空值')
    return out


def _cfg_method_table(cfg: dict) -> dict[str, str]:
    """从 cfg 读取十个方法顺序与中文名；必须与冻结 METHOD_IDS 完全一致。"""
    raw = cfg.get('methods')
    if raw is None:
        raise ValueError('配置缺少 methods 列表')
    ids: list[str] = []
    names: dict[str, str] = {}
    if isinstance(raw, dict):
        items = [{'id': k, 'name': v if isinstance(v, str) else (v.get('name') if isinstance(v, dict) else None)}
                 for k, v in raw.items()]
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        raise ValueError('配置 methods 类型错误')
    for item in items:
        if isinstance(item, str):
            mid, name = item, None
        elif isinstance(item, Mapping):
            mid = item.get('id', item.get('method_id', item.get('key')))
            name = item.get('name', item.get('name_zh'))
        else:
            raise ValueError(f'配置 methods 条目无效: {item!r}')
        if not mid:
            raise ValueError('配置 methods 条目缺少 id')
        mid = str(mid)
        ids.append(mid)
        names[mid] = str(name) if name else METHOD_NAMES_ZH.get(mid, mid)
    if tuple(ids) != METHOD_IDS:
        raise ValueError(
            '配置 methods 必须按固定顺序恰好包含十个方法: '
            f'{list(METHOD_IDS)}，实际 {ids}')
    return names


def _expected(cfg: dict, split: str) -> dict:
    exp = cfg.get('expected') if isinstance(cfg.get('expected'), dict) else {}
    if split == 'train':
        turns = int(exp.get('train_turns', 2113))
        convs = int(exp.get('train_conversations', 496))
    else:
        turns = int(exp.get('dev_turns', 858))
        convs = int(exp.get('dev_conversations', 211))
    return {'turns': turns, 'conversations': convs}


def _expected_turns(cfg: dict, split: str) -> int:
    return _expected(cfg, split)['turns']


def _pool_size(cfg: dict) -> int:
    cand = cfg.get('candidate') if isinstance(cfg.get('candidate'), dict) else {}
    return int(cand.get('pool_size', POOL_SIZE_DEFAULT))


def _folds_n(cfg: dict) -> int:
    folds = cfg.get('folds') if isinstance(cfg.get('folds'), dict) else {}
    return int(folds.get('n', 5))


def _selection_rule(cfg: dict) -> dict:
    sel = cfg.get('selection') if isinstance(cfg.get('selection'), dict) else {}
    rule = cfg.get('selection_rule') if isinstance(cfg.get('selection_rule'), dict) else {}
    merged = {**rule, **sel}
    return {
        'min_macro_diff': float(merged.get('min_macro_diff', merged.get('min_gain', 0.003))),
        'min_positive_folds': int(merged.get('min_positive_folds', 3)),
        'tie_tolerance': float(merged.get('tie_tolerance', 0.001)),
        'alpha': float(merged.get('alpha', 0.05)),
        'n_folds': int(merged.get('n_folds', _folds_n(cfg))),
    }


# --------------------------------------------------------------------------- 基础校验工具

def _as_unicode_list(arr: Any, name: str, path: Path | str) -> list[str]:
    a = np.asarray(arr)
    if a.dtype.kind != 'U':
        raise ValueError(f'{path}: 字段 {name} 必须是 unicode 字符串数组，收到 dtype={a.dtype}')
    if a.ndim != 1:
        raise ValueError(f'{path}: 字段 {name} 必须是一维，收到形状 {a.shape}')
    vals = [str(v) for v in a.tolist()]
    if any(not v for v in vals):
        raise ValueError(f'{path}: 字段 {name} 含空字符串')
    return vals


def _as_int_array(arr: Any, name: str, path: Path | str, shape: tuple | None = None) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype.kind not in ('i', 'u'):
        raise ValueError(f'{path}: 字段 {name} 必须是整型数组，收到 dtype={a.dtype}')
    a = a.astype(np.int64)
    if shape is not None and a.shape != shape:
        raise ValueError(f'{path}: 字段 {name} 形状 {a.shape} != {shape}')
    return a


def _as_float_array(arr: Any, name: str, path: Path | str, shape: tuple | None = None) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype.kind not in ('f', 'i', 'u'):
        raise ValueError(f'{path}: 字段 {name} 必须是数值数组，收到 dtype={a.dtype}')
    a = a.astype(np.float64)
    if shape is not None and a.shape != shape:
        raise ValueError(f'{path}: 字段 {name} 形状 {a.shape} != {shape}')
    if not np.isfinite(a).all():
        raise ValueError(f'{path}: 字段 {name} 含非有限值（NaN/Inf）')
    return a


def _official_rows(domain: str, split: str, cfg: dict) -> list[dict]:
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f'未知 split: {split}')
    return official_queries(domain, split, cfg)


def _qrels_for_domain(domain: str, split: str, topics: Sequence[str], cfg: dict) -> dict[str, dict[str, int]]:
    return filtered_judgments(domain, split, list(topics), cfg)


# --------------------------------------------------------------------------- TREC 读取与校验

def load_trec(path: Path | str, expected_topics: Sequence[str] | None = None,
              depth: int = TOP_DEPTH,
              final_docs: Mapping[str, Sequence[str]] | None = None
              ) -> dict[str, list[tuple[str, float]]]:
    """严格读取 TREC：每查询恰好 depth 行、唯一文档、rank 1..depth 连续、score=101-rank。

    若给定 final_docs，还要求每个 topic 的文档顺序与最终顺序逐位一致。
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'缺少 TREC 文件: {path}')
    run: dict[str, list[tuple[str, float]]] = {}
    seen_docs: dict[str, set[str]] = {}
    for lineno, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 6:
            raise ValueError(f'{path}:{lineno}: TREC 行字段数 {len(parts)} != 6')
        topic, q0, doc, rank_s, score_s, _tag = parts
        if q0 != 'Q0':
            raise ValueError(f'{path}:{lineno}: Q0 列错误: {q0!r}')
        if not topic or not doc:
            raise ValueError(f'{path}:{lineno}: topic/doc 为空')
        try:
            rank = int(rank_s)
        except ValueError as exc:
            raise ValueError(f'{path}:{lineno}: rank 非整数: {rank_s!r}') from exc
        try:
            score = float(score_s)
        except ValueError as exc:
            raise ValueError(f'{path}:{lineno}: score 非数值: {score_s!r}') from exc
        if abs(score - float(101 - rank)) > 1e-12:
            raise ValueError(f'{path}:{lineno}: {topic} score 必须为 101-rank={101 - rank}，实际 {score}')
        pairs = run.setdefault(topic, [])
        if rank != len(pairs) + 1:
            raise ValueError(f'{path}:{lineno}: {topic} rank 不连续: 期望 {len(pairs) + 1}，实际 {rank}')
        docs = seen_docs.setdefault(topic, set())
        if doc in docs:
            raise ValueError(f'{path}:{lineno}: {topic} 文档重复: {doc}')
        docs.add(doc)
        pairs.append((doc, score))
    if not run:
        raise ValueError(f'{path}: TREC 为空')
    if expected_topics is not None:
        exp = [str(t) for t in expected_topics]
        if len(exp) != len(set(exp)):
            raise ValueError(f'{path}: expected_topics 含重复')
        missing = set(exp) - set(run)
        extra = set(run) - set(exp)
        if missing or extra:
            raise ValueError(f'{path}: topic 不匹配，缺 {len(missing)} 多 {len(extra)}')
    for topic, pairs in run.items():
        if len(pairs) != depth:
            raise ValueError(f'{path}: {topic} 行数 {len(pairs)} != {depth}')
    if final_docs is not None:
        if set(final_docs) != set(run):
            raise ValueError(f'{path}: final_docs topic 集合与 TREC 不一致')
        for topic, pairs in run.items():
            got = [d for d, _ in pairs]
            want = [str(d) for d in final_docs[topic]]
            if got != want:
                raise ValueError(f'{path}: {topic} TREC 文档顺序与最终预测顺序不一致')
    return run


# --------------------------------------------------------------------------- 候选表与预测读取

def _read_shared_candidates_file(path: Path, pool_size: int = POOL_SIZE_DEFAULT
                                 ) -> dict[str, list[str]]:
    by_topic: dict[str, list[tuple[int, str]]] = {}
    seen: set[tuple[str, int]] = set()
    for lineno, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        topic = str(row['topic'])
        try:
            rank = int(row['merged_rank'])
            doc = str(row['doc_id'])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f'{path}:{lineno}: 候选行缺少 topic/merged_rank/doc_id') from exc
        if (topic, rank) in seen:
            raise ValueError(f'{path}:{lineno}: 候选 merged_rank 重复 {topic}/{rank}')
        seen.add((topic, rank))
        by_topic.setdefault(topic, []).append((rank, doc))
    if not by_topic:
        raise ValueError(f'{path}: 候选表为空')
    out: dict[str, list[str]] = {}
    for topic, pairs in by_topic.items():
        pairs.sort()
        ranks = [r for r, _ in pairs]
        if ranks != list(range(1, pool_size + 1)):
            raise ValueError(f'{path}: {topic} merged_rank 非 1..{pool_size}')
        docs = [d for _, d in pairs]
        if len(set(docs)) != pool_size:
            raise ValueError(f'{path}: {topic} 候选文档重复')
        out[topic] = docs
    return out


def _load_candidate_docs(root: Path, source_root: Path | None, split: str, domain: str,
                         topics: Sequence[str], pool_size: int, cfg: dict | None
                         ) -> tuple[dict[str, list[str]], str]:
    """读取 150 篇原候选顺序；优先新 root，其次旧 source_root 的 shared 候选表。"""
    candidates = [Path(root) / 'shared' / split / domain / 'candidates.jsonl']
    if source_root is not None:
        candidates.append(Path(source_root) / 'shared' / split / domain / 'candidates.jsonl')
    for path in candidates:
        if path.is_file():
            cands = _read_shared_candidates_file(path, pool_size)
            want = set(str(t) for t in topics)
            if set(cands) != want:
                missing = sorted(want - set(cands))[:3]
                extra = sorted(set(cands) - want)[:3]
                raise ValueError(f'{path}: 候选 topic 与查询不一致，缺 {missing} 多 {extra}')
            return cands, str(path)
    raise FileNotFoundError(
        f'缺少 150 篇候选表: {candidates[0]}'
        + (f' 或 {candidates[1]}' if source_root is not None else '')
        + '（用于 U150/H150 与候选缺失统计）')


def _find_meta(path: Path, domain: str) -> Path | None:
    for name in (f'{domain}.meta.json', 'meta.json'):
        p = path.parent / name
        if p.is_file():
            return p
    return None


def load_prediction_npz(root: Path | str, split: str, method_id: str, domain: str,
                        cfg: dict | None = None, pool_size: int | None = None,
                        expected_topics: Sequence[Any] | None = None,
                        expected_queries: Sequence[Mapping[str, Any]] | None = None,
                        candidate_docs: Mapping[str, Sequence[str]] | None = None
                        ) -> dict:
    """读取并严格校验新格式顶层百篇预测 NPZ。

    必需字段：topics, conversation, turn, fold, base_index, doc_ids, base_score,
    final_score, order_local, order_pool, movable_depth（标量或 N）。
    Dev 还要求同目录 TREC；Train 若存在 TREC 也会交叉校验。
    """
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f'未知 split: {split}')
    root = Path(root)
    base_dir = 'predictions' if split == 'dev' else 'oof'
    path = root / base_dir / str(method_id) / f'{domain}.npz'
    if not path.is_file():
        raise FileNotFoundError(f'缺少预测文件: {path}')
    pool_size = int(pool_size if pool_size is not None else
                    (_pool_size(cfg) if cfg is not None else POOL_SIZE_DEFAULT))
    required = (
        'topics', 'conversation', 'turn', 'fold', 'base_index', 'doc_ids',
        'base_score', 'final_score', 'order_local', 'order_pool', 'movable_depth',
    )
    with np.load(path, allow_pickle=False) as data:
        files = list(data.files)
        missing = [k for k in required if k not in files]
        if missing:
            raise ValueError(f'{path}: 缺少必需字段 {missing}')
        arrays = {k: np.asarray(data[k]) for k in required}

    topics = _as_unicode_list(arrays['topics'], 'topics', path)
    n = len(topics)
    if n <= 0:
        raise ValueError(f'{path}: 预测为空')
    if len(set(topics)) != n:
        raise ValueError(f'{path}: topics 存在重复键')
    conversation = _as_unicode_list(arrays['conversation'], 'conversation', path)
    if len(conversation) != n:
        raise ValueError(f'{path}: conversation 长度 {len(conversation)} != {n}')
    keys = list(zip(conversation, [int(x) for x in _as_int_array(arrays['turn'], 'turn', path).tolist()]))
    if len(set(keys)) != n:
        raise ValueError(f'{path}: (conversation, turn) 存在重复键')
    turn = _as_int_array(arrays['turn'], 'turn', path, (n,))
    fold = _as_int_array(arrays['fold'], 'fold', path, (n,))
    n_folds = _folds_n(cfg) if cfg is not None else 5
    if split == 'dev':
        if not np.all(fold == -1):
            raise ValueError(f'{path}: Dev 的 fold 必须全为 -1，实际 {sorted(set(fold.tolist()))[:5]}')
    else:
        if np.any(fold < 0) or np.any(fold >= n_folds):
            raise ValueError(f'{path}: Train 的 fold 必须在 0..{n_folds - 1}，实际 {sorted(set(fold.tolist()))[:8]}')

    shape = (n, TOP_DEPTH)
    base_index = _as_int_array(arrays['base_index'], 'base_index', path, shape)
    doc_ids = arrays['doc_ids']
    if doc_ids.dtype.kind != 'U' or doc_ids.shape != shape:
        raise ValueError(f'{path}: doc_ids 必须是形状 {shape} 的 unicode 数组，收到 dtype={doc_ids.dtype} shape={doc_ids.shape}')
    if any(not str(d) for d in doc_ids.reshape(-1).tolist()):
        raise ValueError(f'{path}: doc_ids 含空字符串')
    base_score = _as_float_array(arrays['base_score'], 'base_score', path, shape)
    final_score = _as_float_array(arrays['final_score'], 'final_score', path, shape)
    order_local = _as_int_array(arrays['order_local'], 'order_local', path, shape)
    order_pool = _as_int_array(arrays['order_pool'], 'order_pool', path, shape)

    md_raw = np.asarray(arrays['movable_depth'])
    if md_raw.ndim == 0:
        if md_raw.dtype.kind not in ('i', 'u'):
            raise ValueError(f'{path}: movable_depth 标量必须为整数，收到 dtype={md_raw.dtype}')
        md_val = int(md_raw.tolist())
        if md_val not in MOVABLE_DEPTHS:
            raise ValueError(f'{path}: movable_depth={md_val} 不在允许值 {MOVABLE_DEPTHS}')
        movable_depth = np.full(n, md_val, dtype=np.int64)
    elif md_raw.shape == (n,):
        if md_raw.dtype.kind not in ('i', 'u'):
            raise ValueError(f'{path}: movable_depth 必须为整型')
        movable_depth = md_raw.astype(np.int64)
        bad = sorted(set(movable_depth.tolist()) - set(MOVABLE_DEPTHS))
        if bad:
            raise ValueError(f'{path}: movable_depth 含非法值 {bad}')
    else:
        raise ValueError(f'{path}: movable_depth 形状必须为标量或 ({n},)，收到 {md_raw.shape}')

    # base_index 与基线顺序
    for i in range(n):
        row = base_index[i]
        if row.min() < 0 or row.max() >= pool_size or len(set(row.tolist())) != TOP_DEPTH:
            raise ValueError(f'{path}: 第 {i} 轮 base_index 不是 0..{pool_size - 1} 中 {TOP_DEPTH} 个唯一下标')
    diffs = np.diff(base_score, axis=1)
    if np.any(diffs > 1e-6):
        raise ValueError(f'{path}: base_score 必须按基线位置非递增（stable 降序）')

    # doc_ids 唯一
    for i in range(n):
        row_docs = doc_ids[i].tolist()
        if len(set(row_docs)) != TOP_DEPTH:
            raise ValueError(f'{path}: 第 {i} 轮 doc_ids 存在重复文档')

    # order_local 每行 0..99 排列
    arange100 = np.arange(TOP_DEPTH, dtype=np.int64)
    for i in range(n):
        row = order_local[i]
        if row.min() < 0 or row.max() >= TOP_DEPTH or not np.array_equal(np.sort(row), arange100):
            raise ValueError(f'{path}: 第 {i} 轮 order_local 不是 0..99 的完整排列')

    # order_pool == base_index 按 order_local 取值
    expected_pool = np.take_along_axis(base_index, order_local, axis=1)
    if not np.array_equal(order_pool, expected_pool):
        bad_rows = np.where(np.any(order_pool != expected_pool, axis=1))[0][:5].tolist()
        raise ValueError(f'{path}: order_pool 与 base_index[order_local] 不一致（行 {bad_rows}）')

    # 在活动区域内按 final_score 独立重排（稳定，基线位置打破同分）
    expected_order = np.empty(shape, dtype=np.int64)
    for i in range(n):
        active = int(movable_depth[i])
        active_order = np.argsort(-final_score[i, :active], kind='stable').astype(np.int64)
        expected_order[i, :active] = active_order
        expected_order[i, active:] = np.arange(active, TOP_DEPTH, dtype=np.int64)
        if not np.array_equal(order_local[i], expected_order[i]):
            raise ValueError(
                f'{path}: 第 {i} 轮 order_local 与 final_score 活动区域独立重排不一致'
                f'（movable_depth={active}）')
    # 头部组硬边界：后 70 位必须逐位不变
    head_rows = np.where(movable_depth == 30)[0]
    for i in head_rows.tolist():
        if not np.array_equal(order_local[i, 30:], np.arange(30, TOP_DEPTH, dtype=np.int64)):
            raise ValueError(f'{path}: 第 {i} 轮头部组后 70 位顺序改变')

    final_docs: dict[str, list[str]] = {}
    for i, topic in enumerate(topics):
        docs = [str(doc_ids[i, int(k)]) for k in order_local[i].tolist()]
        if len(set(docs)) != TOP_DEPTH:
            raise ValueError(f'{path}: {topic} 最终前百存在重复文档')
        final_docs[topic] = docs

    # 原候选列再验证一次（若候选表可用）
    cands = candidate_docs
    cand_source = 'provided' if cands is not None else None
    if cands is None:
        for cand_root in (root,):
            cand_path = cand_root / 'shared' / split / domain / 'candidates.jsonl'
            if cand_path.is_file():
                cands = _read_shared_candidates_file(cand_path, pool_size)
                cand_source = str(cand_path)
                break
    if cands is not None:
        for i, topic in enumerate(topics):
            pool = [str(d) for d in cands.get(topic, [])]
            if len(pool) != pool_size or len(set(pool)) != pool_size:
                raise ValueError(f'{path}: 候选表 {topic} 不是 {pool_size} 篇唯一文档')
            want_docs = [pool[int(j)] for j in base_index[i].tolist()]
            if list(doc_ids[i].tolist()) != want_docs:
                raise ValueError(f'{path}: {topic} doc_ids 与 base_index 映射原候选列不一致')
            got_pool_docs = [pool[int(j)] for j in order_pool[i].tolist()]
            if got_pool_docs != final_docs[topic]:
                raise ValueError(f'{path}: {topic} order_pool 映射原候选列与最终文档不一致')

    # 元数据一致性（若存在）
    meta = None
    meta_path = _find_meta(path, domain)
    if meta_path is not None:
        meta = read_json(meta_path)
        if not isinstance(meta, dict):
            raise ValueError(f'{meta_path}: meta 必须为 JSON 对象')
        checks = (('split', split), ('domain', domain), ('method_id', method_id), ('method', method_id))
        for key, expected in checks:
            if key in meta and str(meta[key]) != str(expected):
                raise ValueError(f'{meta_path}: {key}={meta[key]!r} 与预期 {expected!r} 不一致')
        if 'turns' in meta and int(meta['turns']) != n:
            raise ValueError(f'{meta_path}: turns={meta["turns"]} != {n}')
        if 'pool_size' in meta and int(meta['pool_size']) != pool_size:
            raise ValueError(f'{meta_path}: pool_size={meta["pool_size"]} != {pool_size}')
        if 'top100_records' in meta and int(meta['top100_records']) != n * TOP_DEPTH:
            raise ValueError(f'{meta_path}: top100_records={meta["top100_records"]} != {n * TOP_DEPTH}')

    # 与官方查询表/预期 topic 一致（若可用）
    qlist = expected_queries
    if qlist is None and expected_topics is not None:
        et = list(expected_topics)
        if et and isinstance(et[0], Mapping):
            qlist = et
        else:
            exp = [str(t) for t in et]
            if len(exp) != len(set(exp)):
                raise ValueError(f'{path}: expected_topics 含重复')
            if set(exp) != set(topics):
                raise ValueError(f'{path}: topics 与预期集合不一致')
    if qlist is None and cfg is not None:
        qlist = _official_rows(domain, split, cfg)
    if qlist is not None:
        exp_map = {str(r['topic']): (str(r['conversation']), int(r['turn'])) for r in qlist}
        if set(exp_map) != set(topics):
            raise ValueError(
                f'{path}: topics 与 {split}/{domain} 官方查询不一致，'
                f'缺 {len(set(exp_map) - set(topics))} 多 {len(set(topics) - set(exp_map))}')
        for i, topic in enumerate(topics):
            ec, et_ = exp_map[topic]
            if conversation[i] != ec or int(turn[i]) != et_:
                raise ValueError(f'{path}: 第 {i} 轮 {topic} conversation/turn 与官方查询不一致')

    # TREC：Dev 必须有；Train 若存在则校验
    trec_path = path.parent / f'{domain}.trec'
    trec = None
    if split == 'dev' or trec_path.is_file():
        trec = load_trec(trec_path, expected_topics=topics, depth=TOP_DEPTH,
                         final_docs=final_docs)

    return {
        'path': str(path),
        'trec_path': str(trec_path) if trec_path.is_file() else None,
        'meta': meta,
        'meta_path': str(meta_path) if meta_path is not None else None,
        'split': split,
        'method_id': str(method_id),
        'domain': domain,
        'pool_size': pool_size,
        'topics': topics,
        'conversation': conversation,
        'turn': turn,
        'fold': fold,
        'base_index': base_index,
        'doc_ids': doc_ids.astype(str),
        'base_score': base_score,
        'final_score': final_score,
        'order_local': order_local,
        'order_pool': order_pool,
        'movable_depth': movable_depth,
        'final_docs': final_docs,
        'trec': trec,
        'candidate_verified': cands is not None,
        'candidate_source': cand_source,
    }


# --------------------------------------------------------------------------- 旧对照基线恢复

def baseline_direct_order(source_root: Path | str, split: str, domain: str,
                          cfg: dict | None = None,
                          pool_size: int | None = None) -> dict:
    """从旧只读运行恢复无交换对照基线前百。

    仅读取旧 oof/（Train）或 predictions/（Dev）的 joint_rerank/<domain>.npz 中 150 列
    scores，按 stable 降序取前 100 列下标。禁止读取旧 order 或旧 TREC 百篇集合。
    """
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f'未知 split: {split}')
    pool_size = int(pool_size if pool_size is not None else
                    (_pool_size(cfg) if cfg is not None else POOL_SIZE_DEFAULT))
    base_dir = 'predictions' if split == 'dev' else 'oof'
    path = Path(source_root) / base_dir / 'joint_rerank' / f'{domain}.npz'
    if not path.is_file():
        raise FileNotFoundError(f'缺少旧对照分数文件: {path}')
    with np.load(path, allow_pickle=False) as data:
        if 'scores' not in data.files:
            raise ValueError(f'{path}: 旧预测缺少 scores 数组')
        if 'topics' not in data.files:
            raise ValueError(f'{path}: 旧预测缺少 topics 数组')
        scores = np.asarray(data['scores'], dtype=np.float64)
        topics_arr = np.asarray(data['topics'])
    if scores.ndim != 2 or scores.shape[1] != pool_size:
        raise ValueError(f'{path}: scores 形状 {scores.shape} != (N,{pool_size})')
    if not np.isfinite(scores).all():
        raise ValueError(f'{path}: scores 含非有限值')
    if topics_arr.dtype.kind != 'U' or topics_arr.ndim != 1 or len(topics_arr) != scores.shape[0]:
        raise ValueError(f'{path}: topics 必须是与 scores 行数一致的 unicode 一维数组')
    topics = [str(t) for t in topics_arr.tolist()]
    if len(set(topics)) != len(topics):
        raise ValueError(f'{path}: topics 存在重复')
    order = np.argsort(-scores, axis=1, kind='stable')[:, :TOP_DEPTH].astype(np.int64)
    base_score = np.take_along_axis(scores, order, axis=1)
    return {
        'topics': topics,
        'base_index': order,
        'base_score': base_score,
        'split': split,
        'domain': domain,
        'pool_size': pool_size,
        'source_path': str(path),
        'rule': '旧 joint_rerank 150 列 scores stable 降序取前 100；不读旧 order/TREC',
    }


def _normalize_baseline_entry(entry: Any, official_rows: Sequence[Mapping[str, Any]],
                              pool_size: int, domain: str) -> dict:
    """把调用方 baseline 规范化成按官方 topic 顺序的 {base_index, base_docs}。"""
    topics = [str(r['topic']) for r in official_rows]
    n = len(topics)
    base_index = None
    base_docs: dict[str, list[str]] | None = None

    def _check_index(arr: Any) -> np.ndarray:
        a = np.asarray(arr)
        if a.dtype.kind not in ('i', 'u') or a.shape != (n, TOP_DEPTH):
            raise ValueError(f'baseline/{domain}: base_index 形状/类型错误 {a.dtype} {a.shape}')
        a = a.astype(np.int64)
        for i in range(n):
            row = a[i]
            if row.min() < 0 or row.max() >= pool_size or len(set(row.tolist())) != TOP_DEPTH:
                raise ValueError(f'baseline/{domain}: 第 {i} 行 base_index 非法')
        return a

    if isinstance(entry, np.ndarray):
        base_index = _check_index(entry)
    elif isinstance(entry, Mapping):
        if 'topics' in entry and 'base_index' in entry:
            bt = [str(t) for t in entry['topics']]
            if len(bt) != len(set(bt)) or set(bt) != set(topics):
                raise ValueError(f'baseline/{domain}: topics 与官方查询不一致')
            arr = np.asarray(entry['base_index'])
            if arr.ndim != 2 or arr.shape[0] != len(bt) or arr.shape[1] != TOP_DEPTH:
                raise ValueError(f'baseline/{domain}: base_index 形状错误')
            idx = {t: i for i, t in enumerate(bt)}
            aligned = np.stack([arr[idx[t]] for t in topics], axis=0)
            base_index = _check_index(aligned)
        elif 'base_index' in entry:
            base_index = _check_index(entry['base_index'])
        if 'base_docs' in entry and entry['base_docs'] is not None:
            bd = entry['base_docs']
            if isinstance(bd, Mapping):
                if set(str(k) for k in bd) != set(topics):
                    raise ValueError(f'baseline/{domain}: base_docs topic 不一致')
                base_docs = {str(k): [str(x) for x in v] for k, v in bd.items()}
            else:
                arr_d = np.asarray(bd)
                if arr_d.dtype.kind != 'U' or arr_d.shape != (n, TOP_DEPTH):
                    raise ValueError(f'baseline/{domain}: base_docs 形状/类型错误')
                base_docs = {t: [str(x) for x in arr_d[i].tolist()] for i, t in enumerate(topics)}
        elif 'doc_ids' in entry and entry['doc_ids'] is not None:
            dd = entry['doc_ids']
            if isinstance(dd, Mapping):
                if set(str(k) for k in dd) != set(topics):
                    raise ValueError(f'baseline/{domain}: doc_ids topic 不一致')
                base_docs = {str(k): [str(x) for x in v] for k, v in dd.items()}
            else:
                arr_d = np.asarray(dd)
                if arr_d.dtype.kind != 'U' or arr_d.shape != (n, TOP_DEPTH):
                    raise ValueError(f'baseline/{domain}: doc_ids 形状/类型错误')
                if 'topics' in entry:
                    bt = [str(t) for t in entry['topics']]
                    if set(bt) != set(topics) or len(bt) != len(topics):
                        raise ValueError(f'baseline/{domain}: doc_ids topics 不一致')
                    idx = {t: i for i, t in enumerate(bt)}
                    base_docs = {t: [str(x) for x in arr_d[idx[t]].tolist()] for t in topics}
                else:
                    base_docs = {t: [str(x) for x in arr_d[i].tolist()] for i, t in enumerate(topics)}
        if base_index is None and base_docs is None:
            # 可能是 {topic: [doc_ids...]} 映射
            if all(str(k) in set(topics) for k in entry.keys()) and len(entry) == n:
                base_docs = {str(k): [str(x) for x in v] for k, v in entry.items()}
            else:
                raise ValueError(f'baseline/{domain}: 无法识别的 baseline 结构')
    else:
        raise ValueError(f'baseline/{domain}: baseline 类型不支持: {type(entry)}')

    if base_docs is not None:
        for topic, docs in base_docs.items():
            if len(docs) != TOP_DEPTH or len(set(docs)) != TOP_DEPTH or any(not d for d in docs):
                raise ValueError(f'baseline/{domain}: {topic} base_docs 必须为 100 篇唯一非空文档')
    return {'topics': topics, 'base_index': base_index, 'base_docs': base_docs}


def _baseline_for_domain(source_root: Path | str | None, split: str, domain: str,
                         baselines: Mapping[str, Any] | None,
                         official_rows: Sequence[Mapping[str, Any]],
                         pool_size: int, cfg: dict | None) -> dict | None:
    norm = None
    if baselines is not None:
        if domain not in baselines:
            raise ValueError(f'baselines 缺少域 {domain}')
        norm = _normalize_baseline_entry(baselines[domain], official_rows, pool_size, domain)
    if source_root is not None:
        src = baseline_direct_order(source_root, split, domain, cfg, pool_size)
        topics = [str(r['topic']) for r in official_rows]
        if set(src['topics']) != set(topics) or len(src['topics']) != len(topics):
            raise ValueError(f'旧基线 {domain}: topics 与官方查询不一致')
        idx = {t: i for i, t in enumerate(src['topics'])}
        src_index = np.stack([src['base_index'][idx[t]] for t in topics], axis=0)
        if norm is None:
            norm = {'topics': topics, 'base_index': src_index, 'base_docs': None}
        elif norm.get('base_index') is not None and not np.array_equal(norm['base_index'], src_index):
            raise ValueError(f'baselines 与 source_root 旧基线在 {domain} 不一致')
    return norm


def _check_npz_matches_baseline(npz: dict, baseline: dict, domain: str, method_id: str) -> None:
    topics = npz['topics']
    idx = {t: i for i, t in enumerate(topics)}
    if baseline.get('base_index') is not None:
        b_idx = {t: i for i, t in enumerate(baseline['topics'])}
        for t in npz['topics']:
            want = baseline['base_index'][b_idx[t]]
            got = npz['base_index'][idx[t]]
            if not np.array_equal(got, want):
                raise ValueError(f'{method_id}/{domain}/{t}: base_index 与无交换对照基线不一致')
    if baseline.get('base_docs') is not None:
        bd = baseline['base_docs']
        for i, t in enumerate(topics):
            got = [str(x) for x in npz['doc_ids'][i].tolist()]
            if t not in bd:
                raise ValueError(f'{method_id}/{domain}: 基线缺少 topic {t}')
            if got != [str(x) for x in bd[t]]:
                raise ValueError(f'{method_id}/{domain}/{t}: doc_ids 基线段与基线文档不一致')


# --------------------------------------------------------------------------- 封存

def _sealed_path(root: Path | str, split: str = 'dev') -> Path:
    root = Path(root)
    return (root / 'predictions/sealed.json') if split == 'dev' else (root / 'oof/sealed.json')


def _split_expected(root: Path, cfg: dict, split: str, methods: Sequence[str],
                    domains: Sequence[str]) -> dict:
    turns = _expected_turns(cfg, split)
    n_methods = len(methods)
    n_domains = len(domains)
    files_per_method = n_domains * 2
    return {
        'split': split,
        'methods': list(methods),
        'domains': list(domains),
        'turns_per_method': int(turns),
        'rows_per_method': int(turns),
        'pool_size': _pool_size(cfg),
        'top100_rows_per_method': int(turns) * TOP_DEPTH,
        'trec_records_per_method': int(turns) * TOP_DEPTH,
        'files_per_method': files_per_method,
        'files_total': files_per_method * n_methods,
        'methods_count': n_methods,
        'domains_count': n_domains,
    }


def _expected_file_names(domains: Sequence[str]) -> set[str]:
    names: set[str] = set()
    for d in domains:
        names.add(f'{d}.npz')
        names.add(f'{d}.trec')
    return names


def verify_seal(root: Path | str, cfg: dict, methods: Sequence[str] | None = None,
                domains: Sequence[str] | None = None, require: bool = True,
                split: str = 'dev') -> dict | None:
    """严格校验封存：预期集合 = 冻结的域 × 方法 × 产物类型（.npz/.trec）。

    双向比对清单：缺域/多域/缺文件/多文件/空清单/大小或 SHA-256 不符一律 raise；
    seal 含 frozen_sha256/config_sha/git_sha 时逐项校验。
    methods=None 时从 seal 方法列表反推预期（仍严格要求与清单双向一致）。
    """
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f'未知 split: {split}')
    cfg_domains = _cfg_domains(cfg)
    if domains is None:
        exp_domains = list(cfg_domains)
    else:
        exp_domains = [str(d) for d in domains]
        if set(exp_domains) != set(cfg_domains) or len(exp_domains) != len(cfg_domains):
            raise ValueError(f'预期域必须与冻结配置 domains 完全一致: {exp_domains} vs {cfg_domains}')
    root = Path(root)
    seal_path = _sealed_path(root, split)
    if not seal_path.is_file():
        if require:
            raise RuntimeError(f'预测尚未封印（{seal_path} 缺失），拒绝评测/访问标签')
        return None
    try:
        seal = read_json(seal_path)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f'{seal_path}: 无法解析 JSON') from exc
    if not isinstance(seal, dict):
        raise ValueError(f'{seal_path}: seal 必须为 JSON 对象')
    if seal.get('schema') != SEAL_SCHEMA:
        raise ValueError(f'{seal_path}: schema 错误: {seal.get("schema")!r}')
    if methods is None:
        raw_methods = seal.get('methods')
        if not isinstance(raw_methods, list) or not raw_methods:
            raise ValueError(f'{seal_path}: seal methods 列表缺失或为空')
        exp_methods = [str(m) for m in raw_methods]
    else:
        exp_methods = [str(m) for m in methods]
    if not exp_methods:
        raise ValueError('verify_seal: 预期方法列表为空')
    if len(exp_methods) != len(set(exp_methods)):
        raise ValueError('verify_seal: 预期方法列表含重复')
    if seal.get('methods') != exp_methods:
        raise ValueError(f'{seal_path}: 方法列表 {seal.get("methods")} != 预期 {exp_methods}')
    files = seal.get('files')
    if not isinstance(files, dict) or not files:
        raise ValueError(f'{seal_path}: files 清单为空')
    exp_method_set = set(exp_methods)
    if set(files) != exp_method_set:
        missing = sorted(exp_method_set - set(files))
        extra = sorted(set(files) - exp_method_set)
        raise ValueError(f'{seal_path}: 文件清单方法不匹配，缺 {missing} 多 {extra}')
    expected_names = _expected_file_names(exp_domains)
    exp_domains_set = set(exp_domains)
    base_dir = 'predictions' if split == 'dev' else 'oof'
    root_resolved = root.resolve()
    verified_files = 0
    for m in exp_methods:
        recs = files[m]
        if not isinstance(recs, dict) or not recs:
            raise ValueError(f'{seal_path}: 方法 {m} 文件清单为空')
        if set(recs) != expected_names:
            missing = sorted(expected_names - set(recs))
            extra = sorted(set(recs) - expected_names)
            raise ValueError(f'{seal_path}: {m} 文件集合不匹配，缺 {missing} 多 {extra}')
        for name in sorted(expected_names):
            rec = recs[name]
            if not isinstance(rec, dict):
                raise ValueError(f'{seal_path}: {m}/{name} 记录格式错误')
            for key in ('path', 'bytes', 'sha256'):
                if key not in rec:
                    raise ValueError(f'{seal_path}: {m}/{name} 缺少 {key}')
            expected_rel = f'{base_dir}/{m}/{name}'
            if str(rec['path']) != expected_rel:
                raise ValueError(f'{seal_path}: {m}/{name} path={rec["path"]!r} != {expected_rel!r}')
            file_path = root / str(rec['path'])
            try:
                resolved = file_path.resolve()
                resolved.relative_to(root_resolved)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f'{seal_path}: 文件路径越界: {rec["path"]}') from exc
            if not file_path.is_file():
                raise FileNotFoundError(f'封印产物缺失: {file_path}')
            if file_path.stat().st_size != int(rec['bytes']):
                raise ValueError(f'封印产物大小改变: {file_path}')
            if sha256_file(file_path) != str(rec['sha256']):
                raise ValueError(f'封印产物哈希改变: {file_path}')
            verified_files += 1

    # counts / expected 与冻结配置双向核对
    exp = _split_expected(root, cfg, split, exp_methods, exp_domains)
    if 'expected' in seal or 'counts' in seal:
        if 'expected' not in seal or 'counts' not in seal:
            raise ValueError(f'{seal_path}: expected/counts 必须同时存在')
        se = seal['expected']
        if not isinstance(se, dict):
            raise ValueError(f'{seal_path}: expected 必须为对象')
        for key in ('split', 'methods', 'domains', 'turns_per_method', 'trec_records_per_method',
                    'files_total'):
            if key in se and se[key] != exp[key]:
                raise ValueError(f'{seal_path}: expected.{key}={se[key]!r} != {exp[key]!r}')
        sc = seal['counts']
        if not isinstance(sc, dict):
            raise ValueError(f'{seal_path}: counts 必须为对象')
        by_m = sc.get('by_method')
        if not isinstance(by_m, dict) or set(by_m) != exp_method_set:
            raise ValueError(f'{seal_path}: counts.by_method 方法集合不匹配')
        for m in exp_methods:
            rec = by_m[m]
            if not isinstance(rec, dict):
                raise ValueError(f'{seal_path}: counts.by_method[{m}] 格式错误')
            if 'turns' in rec and int(rec['turns']) != exp['turns_per_method']:
                raise ValueError(f'{seal_path}: counts.by_method[{m}].turns 不符')
            if 'trec_records' in rec and int(rec['trec_records']) != exp['trec_records_per_method']:
                raise ValueError(f'{seal_path}: counts.by_method[{m}].trec_records 不符')
        if 'total_rows' in sc and int(sc['total_rows']) != exp['top100_rows_per_method'] * len(exp_methods):
            raise ValueError(f'{seal_path}: counts.total_rows 不符')
        if 'total_trec_records' in sc and int(sc['total_trec_records']) != exp['trec_records_per_method'] * len(exp_methods):
            raise ValueError(f'{seal_path}: counts.total_trec_records 不符')

    # 可选身份字段校验
    if seal.get('config_sha') is not None:
        want_cfg = config_sha_for(cfg)
        if str(seal['config_sha']) != want_cfg:
            raise ValueError(f'{seal_path}: config_sha 不符')
    if seal.get('git_sha') is not None:
        current = git_sha()
        if current is not None and str(seal['git_sha']) != current:
            raise ValueError(f'{seal_path}: git_sha 不符（seal={seal["git_sha"]} 当前={current}）')
    if seal.get('frozen_sha256') is not None:
        frozen_path = root / 'freeze/frozen.json'
        if not frozen_path.is_file():
            raise ValueError(f'{seal_path}: seal 含 frozen_sha256 但缺少 {frozen_path}')
        if sha256_file(frozen_path) != str(seal['frozen_sha256']):
            raise ValueError(f'{seal_path}: frozen_sha256 不符')
    return seal


def seal_predictions(root: Path | str, cfg: dict, methods: Sequence[str],
                     domains: Sequence[str] | None = None,
                     extra: Mapping[str, Any] | None = None,
                     split: str = 'dev') -> dict:
    """校验每个方法每域 .npz/.trec 后写入封存清单；已存在则转 verify_seal。"""
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f'未知 split: {split}')
    root = Path(root)
    cfg_domains = _cfg_domains(cfg)
    exp_domains = list(cfg_domains) if domains is None else [str(d) for d in domains]
    if set(exp_domains) != set(cfg_domains) or len(exp_domains) != len(cfg_domains):
        raise ValueError('seal_predictions: domains 必须与配置 domains 完全一致')
    exp_methods = [str(m) for m in methods]
    if not exp_methods:
        raise ValueError('seal_predictions: methods 不能为空')
    if len(exp_methods) != len(set(exp_methods)):
        raise ValueError('seal_predictions: methods 含重复')
    seal_path = _sealed_path(root, split)
    if seal_path.is_file():
        out = verify_seal(root, cfg, exp_methods, exp_domains, require=True, split=split)
        assert out is not None
        return out

    base_dir = 'predictions' if split == 'dev' else 'oof'
    expected_turns = _expected_turns(cfg, split)
    pool_size = _pool_size(cfg)
    files: dict[str, dict[str, dict]] = {}
    counts_by_method: dict[str, dict] = {}
    total_rows = 0
    total_trec_records = 0
    rows_by_domain: dict[str, list[dict]] = {}
    for domain in exp_domains:
        rows_by_domain[domain] = _official_rows(domain, split, cfg)
    for m in exp_methods:
        files[m] = {}
        method_rows = 0
        method_trec = 0
        for domain in exp_domains:
            rows = rows_by_domain[domain]
            topics = [r['topic'] for r in rows]
            npz = load_prediction_npz(root, split, m, domain, cfg=cfg, pool_size=pool_size,
                                      expected_queries=rows)
            n = len(topics)
            if n != len(rows):
                raise AssertionError(f'{m}/{domain}: 行数 {n} != {len(rows)}')
            if npz['trec'] is None:
                raise FileNotFoundError(f'缺少 TREC 文件: {root / base_dir / m / (domain + ".trec")}')
            if len(npz['trec']) != n:
                raise ValueError(f'{m}/{domain}: TREC topic 数 {len(npz["trec"])} != {n}')
            for name in (f'{domain}.npz', f'{domain}.trec'):
                p = root / base_dir / m / name
                if not p.is_file():
                    raise FileNotFoundError(f'缺少封存产物: {p}')
                files[m][name] = {
                    'path': f'{base_dir}/{m}/{name}',
                    'bytes': p.stat().st_size,
                    'sha256': sha256_file(p),
                }
            method_rows += n
            method_trec += n * TOP_DEPTH
        if method_rows != expected_turns:
            raise AssertionError(f'{m}: {split} 行数 {method_rows} != 预期 {expected_turns}')
        if method_trec != expected_turns * TOP_DEPTH:
            raise AssertionError(f'{m}: TREC 记录 {method_trec} != {expected_turns * TOP_DEPTH}')
        counts_by_method[m] = {
            'turns': method_rows,
            'top100_rows': method_rows * TOP_DEPTH,
            'trec_records': method_trec,
        }
        total_rows += method_rows * TOP_DEPTH
        total_trec_records += method_trec

    if total_trec_records != expected_turns * TOP_DEPTH * len(exp_methods):
        raise AssertionError('TREC 总记录数不符')
    frozen_path = root / 'freeze/frozen.json'
    seal = {
        'schema': SEAL_SCHEMA,
        'split': split,
        'created_utc': utc_now(),
        'methods': exp_methods,
        'files': files,
        'counts': {
            'by_method': counts_by_method,
            'by_domain': {d: {'turns': len(rows_by_domain[d])} for d in exp_domains},
            'total_rows': total_rows,
            'total_trec_records': total_trec_records,
            'total_files': sum(len(v) for v in files.values()),
        },
        'expected': _split_expected(root, cfg, split, exp_methods, exp_domains),
        'frozen_sha256': sha256_file(frozen_path) if frozen_path.is_file() else None,
        'config_sha': config_sha_for(cfg),
        'git_sha': git_sha(),
    }
    if extra:
        for k, v in extra.items():
            if k in seal:
                raise ValueError(f'seal extra 不能覆盖保留字段 {k}')
            seal[k] = v
    atomic_json(seal_path, seal)
    try:
        os.chmod(seal_path, 0o444)
    except OSError:
        pass
    return seal


# --------------------------------------------------------------------------- 指标

def _turn_key(domain: str, topic: str) -> str:
    return f'{domain}|{topic}'


def _pure_turn_metrics(ranked_docs: Sequence[str], rel_docs: set[str], R: int,
                       k10: int = 10, k100: int = 100) -> dict[str, float]:
    if R <= 0:
        return {'ndcg10': 0.0, 'mrr100': 0.0, 'recip_rank': 0.0,
                'top1_hit': 0.0, 'recall100': 0.0}
    dcg = 0.0
    for idx, doc in enumerate(ranked_docs[:k10], 1):
        if doc in rel_docs:
            dcg += 1.0 / math.log2(idx + 1)
    ideal = dcg_at_k(R, k10)
    ndcg = dcg / ideal if ideal > 0 else 0.0
    hits100 = sum(1 for doc in ranked_docs[:k100] if doc in rel_docs)
    recall = hits100 / R
    mrr = 0.0
    for idx, doc in enumerate(ranked_docs[:k100], 1):
        if doc in rel_docs:
            mrr = 1.0 / idx
            break
    top1 = 1.0 if ranked_docs and ranked_docs[0] in rel_docs else 0.0
    return {
        'ndcg10': float(ndcg), 'mrr100': float(mrr), 'recip_rank': float(mrr),
        'top1_hit': float(top1), 'recall100': float(recall),
    }


def _try_import_pytrec():
    try:
        import pytrec_eval  # type: ignore
        return pytrec_eval
    except Exception:  # noqa: BLE001
        return None


def _pytrec_turn_metrics(ranked: Mapping[str, Sequence[str]],
                         qrels: Mapping[str, Mapping[str, int]],
                         pytrec_eval_module) -> dict[str, dict[str, float]]:
    present = {q: {d: float(101 - i) for i, d in enumerate(list(docs)[:TOP_DEPTH], 1)}
               for q, docs in ranked.items()}
    qrels_clean = {}
    for q, docs in qrels.items():
        keep = {d: int(v) for d, v in docs.items() if int(v) > 0}
        if keep and q in present:
            qrels_clean[q] = keep
    evaluated: dict[str, dict] = {}
    if qrels_clean:
        evaluator = pytrec_eval_module.RelevanceEvaluator(
            qrels_clean, {'ndcg_cut_10', 'recall_100', 'recip_rank'})
        evaluated = evaluator.evaluate({q: present[q] for q in qrels_clean})
    out: dict[str, dict[str, float]] = {}
    for q in ranked:
        val = evaluated.get(q, {})
        out[q] = {
            'ndcg10': float(val.get('ndcg_cut_10', 0.0)),
            'recall100': float(val.get('recall_100', 0.0)),
            'mrr100': float(val.get('recip_rank', 0.0)),
        }
    return out


def _mean(values: Sequence[float]) -> float:
    return float(np.mean([float(v) for v in values])) if values else 0.0


def _group_summary(entries_by_domain: Mapping[str, list[dict]],
                   domains: Sequence[str], pred) -> dict:
    present: list[tuple[str, list[dict]]] = []
    pooled: list[dict] = []
    for d in domains:
        items = [e for e in entries_by_domain.get(d, []) if pred(e)]
        if not items:
            continue
        present.append((d, items))
        pooled.extend(items)
    per_domain = {}
    for d, items in present:
        row = {'turns': len(items)}
        for k in MACRO_KEYS:
            row[k] = _mean([e[k] for e in items])
        per_domain[d] = row
    result: dict[str, Any] = {
        'turns': len(pooled),
        'domains': len(present),
        'zero_score_turns': int(sum(1 for e in pooled if e['zero_score'])),
        'perfect_score_turns': int(sum(1 for e in pooled if e['perfect_score'])),
    }
    for k in MACRO_KEYS:
        result[k] = _mean([per_domain[d][k] for d, _ in present]) if present else 0.0
    result['pooled'] = {k: _mean([e[k] for e in pooled]) for k in MACRO_KEYS}
    result['per_domain'] = per_domain
    return result


def _build_method_record(entries_by_domain: Mapping[str, list[dict]],
                         domains: Sequence[str]) -> dict:
    per_domain: dict[str, dict] = {}
    per_turn: dict[str, dict] = {}
    all_entries: list[dict] = []
    for d in domains:
        entries = entries_by_domain.get(d, [])
        all_entries.extend(entries)
        row = {
            'turns': len(entries),
            'zero_score_turns': int(sum(1 for e in entries if e['zero_score'])),
            'perfect_score_turns': int(sum(1 for e in entries if e['perfect_score'])),
        }
        for k in MACRO_KEYS:
            row[k] = _mean([e[k] for e in entries])
        for band in ('11-30', '31-100', 'other'):
            row[f'entered_top10_from_{band}'] = int(sum(
                e.get('entered_top10_from', {}).get(band, 0) for e in entries))
            row[f'left_top10_to_{band}'] = int(sum(
                e.get('left_top10_to', {}).get(band, 0) for e in entries))
        per_domain[d] = row
        for e in entries:
            per_turn[_turn_key(d, e['topic'])] = e
    metrics = {}
    for k in MACRO_KEYS:
        metrics[k] = _mean([per_domain[d][k] for d in domains])
    metrics['turns'] = len(all_entries)
    metrics['zero_score_turns'] = int(sum(1 for e in all_entries if e['zero_score']))
    metrics['perfect_score_turns'] = int(sum(1 for e in all_entries if e['perfect_score']))
    groups = {
        'first_turn': _group_summary(entries_by_domain, domains, lambda e: bool(e['is_first_turn'])),
        'follow_up': _group_summary(entries_by_domain, domains, lambda e: not bool(e['is_first_turn'])),
        'single_positive': _group_summary(entries_by_domain, domains, lambda e: int(e['R']) == 1),
        'multi_positive': _group_summary(entries_by_domain, domains, lambda e: int(e['R']) > 1),
    }
    coverage = {
        'macro': {k: metrics[k] for k in
                  ('within10_gap', 'deep100_gap', 'cutoff_gap', 'candidate_missing')},
        'per_domain': {d: {k: per_domain[d][k] for k in
                           ('within10_gap', 'deep100_gap', 'cutoff_gap', 'candidate_missing')}
                       for d in domains},
    }
    return {
        'metrics': metrics,
        'macro': dict(metrics),
        'per_domain': per_domain,
        'groups': groups,
        'coverage_decomposition': coverage,
        'per_turn': per_turn,
    }


def assert_recall100_consistent(per_method: Mapping[str, dict], control_id: str = CONTROL_ID,
                                tolerance: float = RECALL_TOLERANCE) -> int:
    """逐轮断言每个方法 Recall@100 与 direct_fusion 一致（tol 1e-9）。"""
    if control_id not in per_method:
        raise AssertionError(f'缺少对照 {control_id}，无法核对 Recall@100 一致性')
    ctrl = per_method[control_id].get('per_turn') or {}
    checked = 0
    for mid, rec in per_method.items():
        if mid == control_id:
            continue
        pt = rec.get('per_turn') or {}
        if set(pt) != set(ctrl):
            missing = len(set(ctrl) - set(pt))
            extra = len(set(pt) - set(ctrl))
            raise AssertionError(f'{mid}: per_turn 键与对照不一致，缺 {missing} 多 {extra}')
        for key, e in pt.items():
            c = ctrl[key]
            a = float(e.get('recall100', float('nan')))
            b = float(c.get('recall100', float('nan')))
            if not (math.isfinite(a) and math.isfinite(b)):
                raise AssertionError(f'{mid}/{key}: Recall@100 非有限值')
            if abs(a - b) > tolerance:
                raise AssertionError(
                    f'{mid}/{key}: Recall@100={a} 与对照 {b} 差 {abs(a - b)} > {tolerance}')
            checked += 1
    return checked


def _entry_positive_ranks(entry: dict) -> dict[str, int]:
    return {str(k): int(v) for k, v in (entry.get('positive_final_ranks') or {}).items()}


def _apply_transitions(entries_by_method: Mapping[str, Mapping[str, list[dict]]],
                       domains: Sequence[str], method_ids: Sequence[str]) -> None:
    """为每个方法每轮记录相对 control 的正例进入/掉出前十及其来源区间。"""
    if CONTROL_ID not in entries_by_method:
        return
    for m in method_ids:
        for d in domains:
            ctrl_map = entries_by_method[CONTROL_ID].get(d, [])
            ctrl_by_topic = {e['topic']: e for e in ctrl_map}
            for e in entries_by_method[m].get(d, []):
                c = ctrl_by_topic.get(e['topic'])
                if c is None:
                    raise ValueError(f'{m}/{d}/{e["topic"]}: 对照缺少同轮记录')
                er = _entry_positive_ranks(e)
                cr = _entry_positive_ranks(c)
                entered = {'11-30': 0, '31-100': 0, 'other': 0}
                left = {'11-30': 0, '31-100': 0, 'other': 0}
                for doc in set(er) | set(cr):
                    old_rank = cr.get(doc)
                    new_rank = er.get(doc)
                    if (new_rank is not None and new_rank <= 10) and not (old_rank is not None and old_rank <= 10):
                        if old_rank is not None and 11 <= old_rank <= 30:
                            entered['11-30'] += 1
                        elif old_rank is not None and 31 <= old_rank <= 100:
                            entered['31-100'] += 1
                        else:
                            entered['other'] += 1
                    if (old_rank is not None and old_rank <= 10) and not (new_rank is not None and new_rank <= 10):
                        if new_rank is not None and 11 <= new_rank <= 30:
                            left['11-30'] += 1
                        elif new_rank is not None and 31 <= new_rank <= 100:
                            left['31-100'] += 1
                        else:
                            left['other'] += 1
                e['entered_top10_from'] = entered
                e['left_top10_to'] = left


# --------------------------------------------------------------------------- 独立评测入口

def evaluate_orders(root: Path | str, split: str, cfg: dict | None = None,
                    methods: Sequence[str] | None = None,
                    source_root: Path | str | None = None,
                    baselines: Mapping[str, Any] | None = None,
                    use_pytrec: Any = 'auto',
                    tolerance: float = TOLERANCE) -> dict:
    """按方法/域读取预测与独立 qrels，计算逐轮指标、分组、覆盖分解与增益分解。

    调用方必须保证仅在可读标签阶段调用（Dev 必须先 verify_seal）。
    """
    cfg = cfg or config()
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f'未知 split: {split}')
    domains = _cfg_domains(cfg)
    if methods is None:
        method_list = [CONTROL_ID] + list(METHOD_IDS)
    else:
        method_list = [str(m) for m in methods]
    if not method_list:
        raise ValueError('evaluate_orders: methods 不能为空')
    if len(method_list) != len(set(method_list)):
        raise ValueError('evaluate_orders: methods 含重复')
    pool_size = _pool_size(cfg)
    if use_pytrec is True:
        pe_module = _try_import_pytrec()
        if pe_module is None:
            raise RuntimeError('要求 pytrec_eval 但当前环境不可用')
    elif use_pytrec in (None, 'auto', False):
        pe_module = _try_import_pytrec() if use_pytrec is not False else None
    else:
        raise ValueError(f'use_pytrec 参数无效: {use_pytrec!r}')
    use_pe = pe_module is not None

    eval_ids = list(method_list)
    if CONTROL_ID not in eval_ids:
        eval_ids.append(CONTROL_ID)
    # 保持 control 最终也在 entries 中
    entries: dict[str, dict[str, list[dict]]] = {m: {} for m in eval_ids}
    baseline_source = None
    candidate_sources: dict[str, str] = {}
    baseline_domains_checked = 0
    pe_checked = 0

    for domain in domains:
        rows = _official_rows(domain, split, cfg)
        topics = [str(r['topic']) for r in rows]
        qrels = _qrels_for_domain(domain, split, topics, cfg)
        cands, cand_src = _load_candidate_docs(root, source_root, split, domain,
                                               topics, pool_size, cfg)
        candidate_sources[domain] = cand_src
        loaded: dict[str, dict] = {}
        for m in method_list:
            npz = load_prediction_npz(root, split, m, domain, cfg=cfg, pool_size=pool_size,
                                      expected_queries=rows, candidate_docs=cands)
            npz.pop('trec', None)
            loaded[m] = npz
        ctrl_loaded = loaded.get(CONTROL_ID)
        if ctrl_loaded is None:
            ctrl_path = Path(root) / ('predictions' if split == 'dev' else 'oof') / CONTROL_ID / f'{domain}.npz'
            if ctrl_path.is_file():
                ctrl_loaded = load_prediction_npz(root, split, CONTROL_ID, domain, cfg=cfg,
                                                  pool_size=pool_size,
                                                  expected_queries=rows, candidate_docs=cands)
                ctrl_loaded.pop('trec', None)
        baseline = _baseline_for_domain(source_root, split, domain, baselines, rows, pool_size, cfg)
        if baseline is None:
            if ctrl_loaded is None:
                raise ValueError(
                    '缺少无交换对照 direct_fusion，且未提供 source_root/baselines，无法确定共同前百基线')
            baseline = {'topics': topics, 'base_index': ctrl_loaded['base_index'], 'base_docs': None}
            if baseline_source is None:
                baseline_source = 'direct_fusion_prediction'
        else:
            if baseline.get('base_index') is None:
                if ctrl_loaded is None:
                    raise ValueError('baselines 仅含文档序但缺少 direct_fusion 预测，无法恢复原候选下标')
            if baseline_source is None:
                baseline_source = 'source_root' if source_root is not None else 'baselines'

        if ctrl_loaded is not None:
            _check_npz_matches_baseline(ctrl_loaded, baseline, domain, CONTROL_ID)
            if not np.all(ctrl_loaded['order_local'] == np.arange(TOP_DEPTH, dtype=np.int64)):
                raise ValueError(f'{CONTROL_ID}/{domain}: 无交换对照 order_local 必须为恒等排列')
        for m in method_list:
            _check_npz_matches_baseline(loaded[m], baseline, domain, m)

        # 同域各方法在同一基线位置上的文档必须一致（固定同一前百）
        if ctrl_loaded is not None:
            ref_npz = ctrl_loaded
        else:
            ref_npz = loaded[method_list[0]]
        ref_by_topic = {t: ref_npz['doc_ids'][i].tolist()
                        for i, t in enumerate(ref_npz['topics'])}
        for m in method_list:
            npz = loaded[m]
            for i, t in enumerate(npz['topics']):
                if [str(x) for x in npz['doc_ids'][i].tolist()] != [str(x) for x in ref_by_topic[t]]:
                    raise ValueError(f'{m}/{domain}/{t}: doc_ids 与共同基线百篇不一致')

        # 若 ctrl 缺失但基线已知，用基线直接排序构造无交换对照
        if ctrl_loaded is None:
            if baseline.get('base_index') is None:
                raise ValueError('缺少 direct_fusion 预测且 baseline 不含 base_index')
            ref = loaded[method_list[0]]
            b_index = baseline['base_index']
            ref_idx = {t: i for i, t in enumerate(ref['topics'])}
            order_idx = [ref_idx[t] for t in topics]
            ctrl_loaded = {
                'topics': topics,
                'conversation': [ref['conversation'][i] for i in order_idx],
                'turn': ref['turn'][order_idx],
                'fold': ref['fold'][order_idx],
                'base_index': b_index,
                'doc_ids': ref['doc_ids'][order_idx],
                'base_score': ref['base_score'][order_idx],
                'final_score': ref['base_score'][order_idx],
                'order_local': np.tile(np.arange(TOP_DEPTH, dtype=np.int64), (len(topics), 1)),
                'order_pool': b_index,
                'movable_depth': np.full(len(topics), TOP_DEPTH, dtype=np.int64),
                'final_docs': {},
            }
            for i, t in enumerate(topics):
                ctrl_loaded['final_docs'][t] = [str(x) for x in ctrl_loaded['doc_ids'][i].tolist()]
        loaded[CONTROL_ID] = ctrl_loaded

        for m in eval_ids:
            npz = loaded[m]
            topic_idx = {t: i for i, t in enumerate(npz['topics'])}
            domain_entries: list[dict] = []
            for r in rows:
                topic = str(r['topic'])
                i = topic_idx.get(topic)
                if i is None:
                    raise ValueError(f'{m}/{domain}: 预测缺少 topic {topic}')
                docs_row = [str(x) for x in npz['doc_ids'][i].tolist()]
                order_row = [int(x) for x in npz['order_local'][i].tolist()]
                final_order = [docs_row[k] for k in order_row]
                base_positions = {d: pos + 1 for pos, d in enumerate(docs_row)}
                final_positions = {d: pos + 1 for pos, d in enumerate(final_order)}
                judged = qrels.get(topic, {})
                rel = {str(d) for d, v in judged.items() if int(v) > 0}
                R = len(rel)
                pure = _pure_turn_metrics(final_order, rel, R)
                H10 = int(sum(1 for d in final_order[:10] if d in rel))
                H100 = int(sum(1 for d in final_order[:100] if d in rel))
                pool = cands[topic]
                H150 = int(sum(1 for d in pool if d in rel))
                ideal = dcg_at_k(R, 10)
                if R > 0 and ideal > 0:
                    u10 = dcg_at_k(H10, 10) / ideal
                    u100 = dcg_at_k(H100, 10) / ideal
                    u150 = dcg_at_k(H150, 10) / ideal
                    within10_gap = max(0.0, u10 - pure['ndcg10'])
                    deep100_gap = max(0.0, u100 - u10)
                    cutoff_gap = max(0.0, u150 - u100)
                    candidate_missing = max(0.0, 1.0 - u150)
                else:
                    u10 = u100 = u150 = 0.0
                    within10_gap = deep100_gap = cutoff_gap = candidate_missing = 0.0
                pos_base_ranks = {d: base_positions[d] for d in rel if d in base_positions}
                pos_final_ranks = {d: final_positions[d] for d in rel if d in final_positions}
                rel_positions = [
                    {'doc_id': d, 'base_rank': base_positions.get(d),
                     'final_rank': final_positions.get(d)}
                    for d in sorted(rel, key=lambda x: (base_positions.get(x, 10 ** 9),
                                                        final_positions.get(x, 10 ** 9), x))
                    if d in base_positions or d in final_positions
                ]
                entry = {
                    'domain': domain,
                    'conversation': str(r['conversation']),
                    'turn': int(r['turn']),
                    'topic': topic,
                    'depth': int(r.get('depth', 0)),
                    'is_first_turn': int(r.get('depth', 0)) == 0,
                    'fold': int(npz['fold'][i]),
                    'R': R,
                    'H10': H10,
                    'H100': H100,
                    'H150': H150,
                    **pure,
                    'u10': float(u10),
                    'u100': float(u100),
                    'u150': float(u150),
                    'within10_gap': float(within10_gap),
                    'deep100_gap': float(deep100_gap),
                    'cutoff_gap': float(cutoff_gap),
                    'candidate_missing': float(candidate_missing),
                    'top1_rel': bool(final_order and final_order[0] in rel),
                    'zero_score': bool(pure['ndcg10'] <= 0.0),
                    'perfect_score': bool(abs(pure['ndcg10'] - 1.0) <= 1e-9),
                    'movable_depth': int(npz['movable_depth'][i]),
                    'final_top10_docs': final_order[:10],
                    'order_local_top10': order_row[:10],
                    'positive_base_ranks': pos_base_ranks,
                    'positive_final_ranks': pos_final_ranks,
                    'rel_positions': rel_positions,
                }
                domain_entries.append(entry)
            entries[m][domain] = domain_entries

        # 可选 pytrec_eval 独立复算（缺失时纯 Python 已足够）
        if use_pe:
            for m in eval_ids:
                ranked_map = loaded[m]['final_docs']
                got_pe = _pytrec_turn_metrics(ranked_map, qrels, pe_module)
                for e in entries[m][domain]:
                    topic = e['topic']
                    got = got_pe.get(topic, {})
                    for key in ('ndcg10', 'recall100', 'mrr100'):
                        diff = abs(float(e[key]) - float(got.get(key, 0.0)))
                        if diff > tolerance:
                            raise AssertionError(
                                f'{m}/{domain}/{topic} {key} 纯 Python={e[key]} '
                                f'pytrec_eval={got.get(key)} 差 {diff} > {tolerance}')
                        pe_checked += 1
        baseline_domains_checked += 1

    # 相对对照的逐轮正例进入/掉出及来源区间
    _apply_transitions(entries, domains, eval_ids)

    records: dict[str, dict] = {}
    for m in eval_ids:
        records[m] = _build_method_record(entries[m], domains)
    control_record = records[CONTROL_ID]
    combined = {m: records[m] for m in method_list}
    if CONTROL_ID not in combined:
        combined[CONTROL_ID] = control_record
    checked_recall = assert_recall100_consistent(combined, CONTROL_ID, RECALL_TOLERANCE)
    for m in eval_ids:
        combined[m]['vs_control'] = compare_pair(combined, CONTROL_ID, m, split, cfg)
    # 记住对照来源与候选来源
    result_methods = {m: records[m] for m in method_list}
    result = {
        'schema': SCHEMA,
        'split': split,
        'config_sha': config_sha_for(cfg),
        'domains': domains,
        'methods_order': method_list,
        'methods': result_methods,
        'control': control_record,
        'control_source': CONTROL_ID if CONTROL_ID in method_list else baseline_source,
        'baseline_check': {
            'source': baseline_source,
            'domains_checked': baseline_domains_checked,
            'passed': True,
            'rule': '所有方法 base_index 必须等于无交换对照基线；对照 order_local 为恒等排列',
        },
        'candidate_sources': candidate_sources,
        'independent_check': {
            'tolerance': tolerance,
            'passed': True,
            'pytrec_eval_available': use_pe,
            'pytrec_checked_metric_values': pe_checked,
            'metric_source': 'pure-python+pytrec_eval' if use_pe else 'pure-python',
        },
        'recall100_consistency': {
            'tolerance': RECALL_TOLERANCE,
            'passed': True,
            'checked_turns': checked_recall,
            'control_id': CONTROL_ID,
        },
    }
    return result


# --------------------------------------------------------------------------- 对比与增益分解

def compare_pair(per_method: Mapping[str, dict], old_id: str, new_id: str,
                 split: str, cfg: dict) -> dict:
    """两方法配对差、正例进入/掉出前十、修正/误降第一与增益分解。"""
    if old_id not in per_method or new_id not in per_method:
        raise KeyError(f'compare_pair 缺少方法: {old_id} / {new_id}')
    old = per_method[old_id]
    new = per_method[new_id]
    domains = _cfg_domains(cfg)
    delta_keys = ('ndcg10', 'mrr100', 'recip_rank', 'top1_hit', 'recall100',
                  'u10', 'u100', 'u150', 'within10_gap', 'deep100_gap',
                  'cutoff_gap', 'candidate_missing')
    delta = {k: float(new['metrics'][k]) - float(old['metrics'][k]) for k in delta_keys}
    delta_points = {k: 100.0 * v for k, v in delta.items()}

    old_pt = old.get('per_turn') or {}
    new_pt = new.get('per_turn') or {}
    if set(old_pt) != set(new_pt):
        raise ValueError(f'compare_pair: per_turn 键不一致 {old_id} vs {new_id}')

    entered_band = {'11-30': 0, '31-100': 0, 'other': 0}
    left_band = {'11-30': 0, '31-100': 0, 'other': 0}
    top1 = {'corrected': 0, 'misranked': 0, 'corrected_first_turn': 0,
            'misranked_first_turn': 0}
    per_domain_trans: dict[str, dict] = {
        d: {'entered': {'11-30': 0, '31-100': 0, 'other': 0},
            'left': {'11-30': 0, '31-100': 0, 'other': 0},
            'top1_corrected': 0, 'top1_misranked': 0}
        for d in domains
    }
    for key in sorted(old_pt):
        o = old_pt[key]
        n = new_pt[key]
        d = str(n.get('domain', o.get('domain')))
        or_ = _entry_positive_ranks(o)
        nr = _entry_positive_ranks(n)
        for doc in set(or_) | set(nr):
            old_rank = or_.get(doc)
            new_rank = nr.get(doc)
            if (new_rank is not None and new_rank <= 10) and not (old_rank is not None and old_rank <= 10):
                if old_rank is not None and 11 <= old_rank <= 30:
                    band = '11-30'
                elif old_rank is not None and 31 <= old_rank <= 100:
                    band = '31-100'
                else:
                    band = 'other'
                entered_band[band] += 1
                if d in per_domain_trans:
                    per_domain_trans[d]['entered'][band] += 1
            if (old_rank is not None and old_rank <= 10) and not (new_rank is not None and new_rank <= 10):
                if new_rank is not None and 11 <= new_rank <= 30:
                    band = '11-30'
                elif new_rank is not None and 31 <= new_rank <= 100:
                    band = '31-100'
                else:
                    band = 'other'
                left_band[band] += 1
                if d in per_domain_trans:
                    per_domain_trans[d]['left'][band] += 1
        old_top = bool(o.get('top1_rel'))
        new_top = bool(n.get('top1_rel'))
        is_first = bool(n.get('is_first_turn', o.get('is_first_turn')))
        if (not old_top) and new_top:
            top1['corrected'] += 1
            if is_first:
                top1['corrected_first_turn'] += 1
            if d in per_domain_trans:
                per_domain_trans[d]['top1_corrected'] += 1
        if old_top and (not new_top):
            top1['misranked'] += 1
            if is_first:
                top1['misranked_first_turn'] += 1
            if d in per_domain_trans:
                per_domain_trans[d]['top1_misranked'] += 1

    per_domain = {}
    improved_domains = []
    degraded_domains = []
    for d in domains:
        opd = old['per_domain'][d]
        npd = new['per_domain'][d]
        o_ndcg = float(opd['ndcg10'])
        n_ndcg = float(npd['ndcg10'])
        o_u10 = float(opd['u10'])
        n_u10 = float(npd['u10'])
        o_gap = float(opd['within10_gap'])
        n_gap = float(npd['within10_gap'])
        delta_d = n_ndcg - o_ndcg
        delta_u10_d = n_u10 - o_u10
        gap_change_d = n_gap - o_gap
        gap_reduction_d = o_gap - n_gap
        if delta_d > 1e-12:
            status = 'improved'
            improved_domains.append(d)
        elif delta_d < -1e-12:
            status = 'degraded'
            degraded_domains.append(d)
        else:
            status = 'unchanged'
        per_domain[d] = {
            'old_ndcg10': o_ndcg,
            'new_ndcg10': n_ndcg,
            'delta_ndcg10': delta_d,
            'delta_ndcg10_points': 100.0 * delta_d,
            'old_u10': o_u10,
            'new_u10': n_u10,
            'delta_u10': delta_u10_d,
            'old_within10_gap': o_gap,
            'new_within10_gap': n_gap,
            'delta_within10_gap': gap_change_d,
            'within10_gap_reduction': gap_reduction_d,
            'delta_u10_plus_gap_reduction': delta_u10_d + gap_reduction_d,
            'identity_residual': delta_d - (delta_u10_d + gap_reduction_d),
            'old_recall100': float(opd['recall100']),
            'new_recall100': float(npd['recall100']),
            'old_mrr100': float(opd['mrr100']),
            'new_mrr100': float(npd['mrr100']),
            'delta_mrr100': float(npd['mrr100']) - float(opd['mrr100']),
            'old_top1_hit': float(opd['top1_hit']),
            'new_top1_hit': float(npd['top1_hit']),
            'delta_top1_hit': float(npd['top1_hit']) - float(opd['top1_hit']),
            'entered_top10_from': dict(per_domain_trans[d]['entered']),
            'left_top10_to': dict(per_domain_trans[d]['left']),
            'entered_top10_total': int(sum(per_domain_trans[d]['entered'].values())),
            'left_top10_total': int(sum(per_domain_trans[d]['left'].values())),
            'top1_corrected': int(per_domain_trans[d]['top1_corrected']),
            'top1_misranked': int(per_domain_trans[d]['top1_misranked']),
            'status': status,
        }

    old_m = old['metrics']
    new_m = new['metrics']
    delta_ndcg = float(new_m['ndcg10']) - float(old_m['ndcg10'])
    delta_u10 = float(new_m['u10']) - float(old_m['u10'])
    gap_change = float(new_m['within10_gap']) - float(old_m['within10_gap'])
    gap_reduction = float(old_m['within10_gap']) - float(new_m['within10_gap'])
    gap_deep_change = float(new_m['deep100_gap']) - float(old_m['deep100_gap'])
    gap_deep_reduction = float(old_m['deep100_gap']) - float(new_m['deep100_gap'])
    gap_cutoff_change = float(new_m['cutoff_gap']) - float(old_m['cutoff_gap'])
    gap_cutoff_reduction = float(old_m['cutoff_gap']) - float(new_m['cutoff_gap'])
    identity_check = delta_u10 + gap_reduction
    gain_decomposition = {
        'delta_ndcg10': delta_ndcg,
        'delta_u10': delta_u10,
        'delta_within10_gap': gap_change,
        'within10_gap_reduction': gap_reduction,
        'delta_ndcg10_check_u10_plus_gap_reduction': identity_check,
        'identity_residual': delta_ndcg - identity_check,
        'delta_deep100_gap': gap_deep_change,
        'deep100_gap_reduction': gap_deep_reduction,
        'delta_cutoff_gap': gap_cutoff_change,
        'cutoff_gap_reduction': gap_cutoff_reduction,
        'delta_candidate_missing': float(new_m['candidate_missing']) - float(old_m['candidate_missing']),
        'entered_top10_total': int(sum(entered_band.values())),
        'left_top10_total': int(sum(left_band.values())),
        'entered_top10_from': dict(entered_band),
        'left_top10_to': dict(left_band),
        'formula': 'ΔnDCG@10 = ΔU10 + (旧 within10_gap - 新 within10_gap)',
    }

    groups_delta = {}
    for g in GROUP_KEYS:
        og = old.get('groups', {}).get(g, {})
        ng = new.get('groups', {}).get(g, {})
        row = {'old_turns': og.get('turns'), 'new_turns': ng.get('turns')}
        for k in ('ndcg10', 'mrr100', 'recip_rank', 'top1_hit', 'recall100'):
            if k in og and k in ng:
                row[f'old_{k}'] = float(og[k])
                row[f'new_{k}'] = float(ng[k])
                row[f'delta_{k}'] = float(ng[k]) - float(og[k])
        groups_delta[g] = row

    return {
        'from': old_id,
        'to': new_id,
        'split': split,
        'delta': delta,
        'delta_points': delta_points,
        'gain_decomposition': gain_decomposition,
        'positive_transitions': {
            'entered_top10_total': int(sum(entered_band.values())),
            'left_top10_total': int(sum(left_band.values())),
            'entered_top10_from': dict(entered_band),
            'left_top10_to': dict(left_band),
            'per_domain': {d: {'entered': per_domain_trans[d]['entered'],
                               'left': per_domain_trans[d]['left']}
                           for d in domains},
        },
        'top1': dict(top1),
        'top1_corrected': int(top1['corrected']),
        'top1_misranked': int(top1['misranked']),
        'top1_corrected_first': int(top1['corrected_first_turn']),
        'top1_misranked_first': int(top1['misranked_first_turn']),
        'per_domain': per_domain,
        'per_domain_delta_ndcg10': {d: per_domain[d]['delta_ndcg10'] for d in domains},
        'per_domain_status': {d: per_domain[d]['status'] for d in domains},
        'per_domain_improved': improved_domains,
        'per_domain_degraded': degraded_domains,
        'groups_delta': groups_delta,
        'note': '正例进入/掉出前十按旧名次 11-30 / 31-100 分区间；首位修正/误降按对照第一名是否相关判定。',
    }


# --------------------------------------------------------------------------- 配对统计

def _record_usable(rec: Any) -> bool:
    if not isinstance(rec, dict):
        return False
    if rec.get('complete') is False:
        return False
    status = str(rec.get('status', '')).lower()
    if status in ('failed', 'incomplete', 'missing', 'error'):
        return False
    if rec.get('failure_reason') or rec.get('error'):
        return False
    return isinstance(rec.get('per_turn'), dict) and bool(rec.get('per_turn'))


def _metric_layout(per_method: Mapping[str, dict], methods: Sequence[str],
                   metric: str, split: str, cfg: dict) -> tuple[dict, dict]:
    domains = _cfg_domains(cfg)
    base = methods[0]
    layouts: dict[str, dict] = {}
    points: dict[str, float] = {}
    for m in methods:
        if not _record_usable(per_method.get(m)):
            raise ValueError(f'统计方法记录不可用: {m}')
    for domain in domains:
        base_entries = [e for e in per_method[base]['per_turn'].values()
                        if str(e.get('domain')) == domain]
        if not base_entries:
            raise ValueError(f'域 {domain} 没有逐轮记录')
        convs = sorted({str(e['conversation']) for e in base_entries})
        cidx = {c: i for i, c in enumerate(convs)}
        counts = np.zeros(len(convs), dtype=np.float64)
        base_topics = set()
        for e in base_entries:
            ci = cidx[str(e['conversation'])]
            counts[ci] += 1.0
            base_topics.add(str(e['topic']))
        sums = {m: np.zeros(len(convs), dtype=np.float64) for m in methods}
        for m in methods:
            entries = [e for e in per_method[m]['per_turn'].values()
                       if str(e.get('domain')) == domain]
            topics = {str(e['topic']) for e in entries}
            if topics != base_topics or len(entries) != len(base_entries):
                raise ValueError(f'{m}/{domain}: 逐轮键与基准方法不一致，无法配对')
            for e in entries:
                ci = cidx.get(str(e['conversation']))
                if ci is None:
                    raise ValueError(f'{m}/{domain}: 对话键未对齐')
                val = e.get(metric)
                if val is None or not math.isfinite(float(val)):
                    raise ValueError(f'{m}/{domain}: 指标 {metric} 缺失或非有限')
                sums[m][ci] += float(val)
        layouts[domain] = {'convs': convs, 'counts': counts, 'sums': sums}
    for m in methods:
        domain_means = []
        for domain in domains:
            lay = layouts[domain]
            denom = float(lay['counts'].sum())
            if denom <= 0:
                raise ValueError(f'域 {domain} 轮数为零')
            dm = float(lay['sums'][m].sum()) / denom
            recorded = per_method[m].get('per_domain', {}).get(domain, {}).get(metric)
            if recorded is not None and abs(float(recorded) - dm) > 1e-9:
                raise ValueError(
                    f'{m}/{domain}: 点估计与逐轮布局不一致 {recorded} vs {dm}')
            domain_means.append(dm)
        points[m] = float(np.mean(domain_means))
        recorded_macro = per_method[m].get('metrics', {}).get(metric)
        if recorded_macro is not None and abs(float(recorded_macro) - points[m]) > 1e-9:
            raise ValueError(f'{m}: 宏平均点估计与逐轮布局不一致 {recorded_macro} vs {points[m]}')
    return points, layouts


def paired_bootstrap(per_method: Mapping[str, dict],
                     pairs: Iterable[tuple[str, str]] | None = None,
                     split: str = 'train', cfg: dict | None = None,
                     repeats: int = 10000, seed: int = 42,
                     metric: str = 'ndcg10') -> dict:
    """域内整段对话有放回重采样，同一抽样用于两方法，重算 11 域宏平均差与 95% CI。"""
    cfg = cfg or config()
    if repeats < 1:
        raise ValueError('repeats 必须 >= 1')
    pair_list = [(str(a), str(b)) for a, b in (pairs if pairs is not None else
                 [(CONTROL_ID, m) for m in METHOD_IDS])]
    methods = sorted({m for pair in pair_list for m in pair})
    if not methods:
        raise ValueError('paired_bootstrap: 没有可统计的方法对')
    points, layouts = _metric_layout(per_method, methods, metric, split, cfg)
    domains = _cfg_domains(cfg)
    rng = np.random.default_rng(int(seed))
    draws = {m: np.zeros(int(repeats), dtype=np.float64) for m in methods}
    for domain in domains:
        lay = layouts[domain]
        n_conv = len(lay['convs'])
        counts_draw = rng.multinomial(n_conv, np.ones(n_conv) / n_conv,
                                      size=int(repeats)).astype(np.float64)
        denom = counts_draw @ lay['counts']
        if np.any(denom <= 0):
            raise ValueError(f'bootstrap 在域 {domain} 抽到零轮次样本')
        for m in methods:
            draws[m] += ((counts_draw @ lay['sums'][m]) / denom) / len(domains)
    result: dict[str, Any] = {
        'repeats': int(repeats),
        'seed': int(seed),
        'metric': metric,
        'unit': 'domain-conversation',
        'split': split,
        'methods': {},
        'pairs': {},
        'note': '域内按整段对话有放回重采样（同一次抽样用于两方法），先域内轮平均再跨域等权宏平均；CI 为 2.5/97.5 百分位。',
    }
    for m in methods:
        vals = draws[m]
        result['methods'][m] = {
            'point': float(points[m]),
            'ci95': [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
        }
    for old, new in pair_list:
        if old not in points or new not in points:
            raise KeyError(f'paired_bootstrap 缺少方法: {old}/{new}')
        diff = draws[new] - draws[old]
        result['pairs'][f'{old}__vs__{new}'] = {
            'from': old,
            'to': new,
            'point': float(points[new] - points[old]),
            'ci95': [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
        }
    return result


def _pair_domain_deltas(per_method: Mapping[str, dict], old: str, new: str,
                        metric: str, domains: Sequence[str]) -> tuple[dict, float]:
    out = {}
    obs_parts = []
    for domain in domains:
        old_entries = {k: e for k, e in per_method[old]['per_turn'].items()
                       if str(e.get('domain')) == domain}
        new_entries = {k: e for k, e in per_method[new]['per_turn'].items()
                       if str(e.get('domain')) == domain}
        if set(old_entries) != set(new_entries):
            raise ValueError(f'{old}/{new}/{domain}: 逐轮键不一致')
        if not old_entries:
            raise ValueError(f'{old}/{new}/{domain}: 没有逐轮记录')
        convs = sorted({str(e['conversation']) for e in old_entries.values()})
        cidx = {c: i for i, c in enumerate(convs)}
        delta = np.zeros(len(convs), dtype=np.float64)
        for key, oe in old_entries.items():
            ne = new_entries[key]
            if str(oe['conversation']) != str(ne['conversation']):
                raise ValueError(f'{old}/{new}/{key}: 对话键不一致')
            ov = oe.get(metric)
            nv = ne.get(metric)
            if ov is None or nv is None or not (math.isfinite(float(ov)) and math.isfinite(float(nv))):
                raise ValueError(f'{old}/{new}/{key}: 指标 {metric} 缺失或非有限')
            delta[cidx[str(oe['conversation'])]] += float(nv) - float(ov)
        n_turns = len(old_entries)
        out[domain] = {'convs': convs, 'delta': delta, 'turns': n_turns}
        obs_parts.append(float(delta.sum()) / n_turns)
    return out, float(np.mean(obs_parts))


def paired_permutation_holm(per_method: Mapping[str, dict],
                            pairs: Sequence[tuple[str, str]] | None = None,
                            split: str = 'train', cfg: dict | None = None,
                            repeats: int = 10000, seed: int = 42,
                            alpha: float = 0.05,
                            metric: str = 'ndcg10',
                            all_pairs: Sequence[tuple[str, str]] | None = None,
                            completed_methods: Iterable[str] | None = None) -> dict:
    """对话级配对置换：域内每段对话整体交换方法归属符号，双侧 p，Holm 校正。

    默认比较十项 vs direct_fusion；未完成/缺失方法按 p=1 占位参与 Holm（m=10）。
    随机种子固定 seed=42，每项使用 default_rng(seed + pair_index) 派生（文档记录）。
    all_pairs/completed_methods 可强制保留十项占位与完成集合口径。
    """
    cfg = cfg or config()
    if repeats < 1:
        raise ValueError('repeats 必须 >= 1')
    if all_pairs is not None:
        pair_list = [(str(a), str(b)) for a, b in all_pairs]
        if pairs is not None:
            for p in [(str(a), str(b)) for a, b in pairs]:
                if p not in pair_list:
                    pair_list.append(p)
    elif pairs is None:
        pair_list = [(CONTROL_ID, m) for m in METHOD_IDS]
    else:
        pair_list = [(str(a), str(b)) for a, b in pairs]
    completed_set = None if completed_methods is None else {str(x) for x in completed_methods}
    domains = _cfg_domains(cfg)
    raw: dict[str, dict] = {}
    for idx, (old, new) in enumerate(pair_list):
        key = f'{old}__vs__{new}'
        seed_used = int(seed) + idx
        if completed_set is not None and (old not in completed_set or new not in completed_set):
            raw[key] = {
                'from': old, 'to': new, 'observed_diff': None,
                'p_value': 1.0, 'repeats': int(repeats), 'seed_used': seed_used,
                'placeholder': True, 'reason': 'not_in_completed_methods',
                'metric': metric, 'split': split,
            }
            continue
        if not _record_usable(per_method.get(old)) or not _record_usable(per_method.get(new)):
            raw[key] = {
                'from': old, 'to': new, 'observed_diff': None,
                'p_value': 1.0, 'repeats': int(repeats), 'seed_used': seed_used,
                'placeholder': True,
                'reason': 'incomplete_or_missing_method',
                'metric': metric, 'split': split,
            }
            continue
        try:
            layouts, obs = _pair_domain_deltas(per_method, old, new, metric, domains)
        except KeyError:
            raw[key] = {
                'from': old, 'to': new, 'observed_diff': None,
                'p_value': 1.0, 'repeats': int(repeats), 'seed_used': seed_used,
                'placeholder': True, 'reason': 'missing_method',
                'metric': metric, 'split': split,
            }
            continue
        rng = np.random.default_rng(seed_used)
        perm = np.zeros(int(repeats), dtype=np.float64)
        for domain in domains:
            lay = layouts[domain]
            n_conv = len(lay['convs'])
            signs = rng.integers(0, 2, size=(int(repeats), n_conv), dtype=np.int8) * 2 - 1
            perm += (signs.astype(np.float64) @ lay['delta']) / lay['turns']
        perm /= len(domains)
        extreme = int(np.sum(np.abs(perm) >= abs(obs) - 1e-12))
        p = (1.0 + extreme) / (float(repeats) + 1.0)
        raw[key] = {
            'from': old, 'to': new,
            'observed_diff': float(obs),
            'p_value': float(p),
            'repeats': int(repeats),
            'seed_used': seed_used,
            'placeholder': False,
            'metric': metric, 'split': split,
        }
    order = sorted(raw.keys(), key=lambda k: (raw[k]['p_value'], list(raw.keys()).index(k)))
    m_tests = len(order)
    running = 0.0
    for rank, key in enumerate(order):
        adj = min(1.0, raw[key]['p_value'] * (m_tests - rank))
        running = max(running, adj)
        raw[key]['holm_adjusted_p'] = float(running)
        raw[key]['significant_0.05'] = bool(running < alpha)
    return {
        'alpha': float(alpha),
        'pairs': raw,
        'n_pairs': m_tests,
        'repeats': int(repeats),
        'seed_fixed': int(seed),
        'metric': metric,
        'split': split,
        'method': '域内整段对话配对符号翻转置换（双侧），p=(1+extreme)/(repeats+1)，Holm 校正',
        'seed_derivation': '每项 rng=default_rng(seed + pair_index)，pair_index 按给定比较列表顺序；同输入可复现。',
        'placeholder_rule': '未完成/缺失方法按 p=1 占位并计入 Holm 检验数。',
    }


# --------------------------------------------------------------------------- 固定选择规则

def _rec_value(rec: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for k in keys:
        if k in rec and rec[k] is not None:
            return rec[k]
    return None


def _record_oof_value(rec: Mapping[str, Any], metric: str) -> float | None:
    key_map = {
        'ndcg10': ('oof_ndcg', 'oof_ndcg10', 'ndcg10'),
        'mrr100': ('oof_mrr', 'oof_mrr100', 'mrr100'),
        'top1_hit': ('oof_top1', 'oof_top1_hit', 'top1_hit', 'hit1'),
        'recall100': ('oof_recall100', 'recall100'),
    }
    keys = key_map.get(metric, (metric,))
    val = _rec_value(rec, keys)
    if val is None:
        oof = rec.get('oof')
        if isinstance(oof, Mapping):
            for container in (oof, oof.get('macro'), oof.get('metrics')):
                if isinstance(container, Mapping) and container.get(metric) is not None:
                    val = container.get(metric)
                    break
    if val is None:
        for container in (rec.get('metrics'), rec.get('macro')):
            if isinstance(container, Mapping):
                if container.get(metric) is not None:
                    val = container.get(metric)
                    break
                for subkey in ('macro', 'metrics'):
                    sub = container.get(subkey)
                    if isinstance(sub, Mapping) and sub.get(metric) is not None:
                        val = sub.get(metric)
                        break
                if val is not None:
                    break
    if val is None:
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _extract_per_fold(rec: Mapping[str, Any], n_folds: int) -> list[float] | None:
    raw = _rec_value(rec, ('per_fold_ndcg', 'per_fold_macro_ndcg', 'fold_ndcg', 'per_fold',
                           'per_fold_macro', 'per_fold_metrics'))
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        vals = []
        for i in range(n_folds):
            item = raw.get(i, raw.get(str(i), raw.get(f'fold{i}', raw.get(f'fold_{i}'))))
            if item is None:
                return None
            vals.append(item)
        raw = vals
    if not isinstance(raw, (list, tuple)) or len(raw) != n_folds:
        return None
    vals: list[float] = []
    for item in raw:
        v = item
        if isinstance(item, Mapping):
            v = None
            for k in ('ndcg10', 'macro_ndcg10', 'ndcg_cut_10', 'ndcg', 'value'):
                if item.get(k) is not None:
                    v = item[k]
                    break
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(fv):
            return None
        vals.append(fv)
    return vals


def _cfg_cost_map(cfg: Mapping[str, Any] | None, field: str) -> Mapping[str, Any]:
    if not isinstance(cfg, Mapping):
        return {}
    containers = []
    for key in ('forward_pairs', 'lightweight_calls', 'cost_defaults', 'costs', 'selection'):
        sub = cfg.get(key)
        if isinstance(sub, Mapping):
            if key in ('cost_defaults', 'costs', 'selection') and isinstance(sub.get(field), Mapping):
                containers.append(sub[field])
            elif key in ('forward_pairs', 'lightweight_calls'):
                containers.append(sub)
    for entry in cfg.get('methods') or []:
        if isinstance(entry, Mapping) and entry.get(field) is not None:
            mid = entry.get('id', entry.get('method_id', entry.get('key')))
            if mid:
                containers.append({str(mid): entry[field]})
    merged: dict[str, Any] = {}
    for c in containers:
        merged.update(c)
    return merged


def _resolve_forward_pairs(method_id: str, rec: Mapping[str, Any] | None,
                           cfg: Mapping[str, Any] | None) -> tuple[Any, str | None]:
    if isinstance(rec, Mapping):
        if rec.get('forward_pairs') is not None:
            return rec.get('forward_pairs'), 'record'
        cost = rec.get('cost')
        if isinstance(cost, Mapping) and cost.get('forward_pairs') is not None:
            return cost.get('forward_pairs'), 'record.cost'
    cfg_map = _cfg_cost_map(cfg, 'forward_pairs')
    if method_id in cfg_map and cfg_map[method_id] is not None:
        return cfg_map[method_id], 'config'
    if method_id in DEFAULT_FORWARD_PAIRS:
        return DEFAULT_FORWARD_PAIRS[method_id], 'default'
    return None, None


def _resolve_lightweight_calls(method_id: str, rec: Mapping[str, Any] | None,
                               cfg: Mapping[str, Any] | None) -> Any:
    if isinstance(rec, Mapping):
        val = _rec_value(rec, ('lightweight_calls', 'lightweight_call_count', 'calls'))
        if val is not None:
            return val
        cost = rec.get('cost')
        if isinstance(cost, Mapping) and cost.get('lightweight_calls') is not None:
            return cost.get('lightweight_calls')
        return None
    cfg_map = _cfg_cost_map(cfg, 'lightweight_calls')
    if method_id in cfg_map and cfg_map[method_id] is not None:
        return cfg_map[method_id]
    return None


def _resolve_inference_seconds(rec: Mapping[str, Any] | None) -> float | None:
    if not isinstance(rec, Mapping):
        return None
    val = _rec_value(rec, ('inference_seconds', 'seconds', 'wall_seconds'))
    if val is None:
        costs = rec.get('costs')
        if isinstance(costs, Mapping):
            val = _rec_value(costs, ('inference_seconds', 'seconds', 'wall_seconds'))
    if val is None:
        costs = rec.get('cost')
        if isinstance(costs, Mapping):
            val = _rec_value(costs, ('inference_seconds', 'seconds', 'wall_seconds'))
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _normalize_selection_input(method_id: str, rec: Any, cfg: Mapping[str, Any],
                               n_folds: int) -> dict:
    info: dict[str, Any] = {
        'method_id': method_id,
        'status': 'missing',
        'complete': False,
        'failure_reason': 'missing_record',
        'completed_folds': None,
        'samples': None,
        'oof_ndcg': None,
        'oof_mrr100': None,
        'oof_top1_hit': None,
        'oof_recall100': None,
        'per_fold_ndcg': None,
        'macro_diff_vs_control': None,
        'fold_diffs': None,
        'positive_folds': None,
        'gate_pass': False,
        'ineligible_reason': None,
        'forward_pairs': None,
        'forward_pairs_source': None,
        'lightweight_calls': None,
        'inference_seconds': None,
        'table_index': METHOD_ORDER.get(method_id),
    }
    if rec is None:
        fwd, src = _resolve_forward_pairs(method_id, None, cfg)
        info['forward_pairs'] = fwd
        info['forward_pairs_source'] = src
        info['lightweight_calls'] = _resolve_lightweight_calls(method_id, None, cfg)
        info['inference_seconds'] = None
        return info
    if not isinstance(rec, Mapping):
        info['status'] = 'failed'
        info['failure_reason'] = 'invalid_record_type'
        return info
    reason = rec.get('failure_reason') or rec.get('error') or rec.get('reason') or rec.get('failure')
    status_raw = rec.get('status')
    complete_raw = rec.get('complete')
    if complete_raw is None:
        complete = status_raw is None or str(status_raw).lower() in (
            'complete', 'completed', 'ok', 'done', 'success')
    else:
        complete = bool(complete_raw)
    if reason:
        complete = False
    info['completed_folds'] = rec.get('completed_folds', rec.get('folds_completed'))
    info['samples'] = rec.get('samples', rec.get('turns'))
    pairs_fwd, fwd_src = _resolve_forward_pairs(method_id, rec, cfg)
    info['forward_pairs'] = pairs_fwd
    info['forward_pairs_source'] = fwd_src
    info['lightweight_calls'] = _resolve_lightweight_calls(method_id, rec, cfg)
    info['inference_seconds'] = _resolve_inference_seconds(rec)
    if not complete:
        status_low = str(status_raw).lower() if status_raw is not None else ''
        if status_low in ('failed', 'error', 'timeout_error'):
            info['status'] = 'failed'
        elif status_low in ('incomplete', 'partial', 'pending', 'unfinished', 'timeout', 'stopped'):
            info['status'] = 'incomplete'
        elif reason:
            info['status'] = 'failed'
        else:
            info['status'] = 'incomplete'
        info['failure_reason'] = str(reason) if reason else (str(status_raw) if status_raw else 'incomplete')
        return info
    oof_ndcg = _record_oof_value(rec, 'ndcg10')
    per_fold = _extract_per_fold(rec, n_folds)
    if info['completed_folds'] is None and per_fold is not None:
        info['completed_folds'] = sum(1 for v in per_fold if v is not None)
    if oof_ndcg is None:
        info['status'] = 'incomplete'
        info['complete'] = False
        info['failure_reason'] = 'complete 记录缺少 oof_ndcg'
        return info
    if per_fold is None:
        info['status'] = 'incomplete'
        info['complete'] = False
        info['failure_reason'] = f'complete 记录缺少合法长度 {n_folds} 的 per_fold_ndcg'
        return info
    info['status'] = 'complete'
    info['complete'] = True
    info['failure_reason'] = None
    info['oof_ndcg'] = oof_ndcg
    info['oof_mrr100'] = _record_oof_value(rec, 'mrr100')
    info['oof_top1_hit'] = _record_oof_value(rec, 'top1_hit')
    info['oof_recall100'] = _record_oof_value(rec, 'recall100')
    info['per_fold_ndcg'] = per_fold
    return info


def _method_dependencies(method_id: str, rec: Any, cfg: Mapping[str, Any]) -> list[str]:
    deps: list[str] = []
    if isinstance(rec, Mapping):
        for k in ('dependencies', 'modules', 'requires', 'depends_on'):
            val = rec.get(k)
            if isinstance(val, (list, tuple)):
                deps = [str(x) for x in val]
                break
    if not deps:
        raw = cfg.get('methods')
        if isinstance(raw, (list, tuple)):
            for entry in raw:
                if isinstance(entry, Mapping):
                    mid = entry.get('id', entry.get('method_id', entry.get('key')))
                    if str(mid) == method_id:
                        for k in ('modules', 'dependencies', 'requires', 'depends_on'):
                            val = entry.get(k)
                            if isinstance(val, (list, tuple)):
                                deps = [str(x) for x in val]
                                break
                        break
    return deps


def select_method(oof_records: Mapping[str, Any], cfg: dict,
                  control_id: str = CONTROL_ID,
                  methods: Sequence[str] | None = None) -> dict:
    """按预设固定规则从 Train OOF 记录选择一个候选；无合格返回 selected=None。

    资格：完整方法、相对 control 宏平均差 >= 0.003 且至少 3/5 折为正。
    合格方法中以最高 OOF 为基准，差距 <= 0.001 的近似并列者依次按新增前向次数、
    实测推理耗时、表格顺序裁决。禁止根据 Dev 成绩选择或调参。
    返回同时提供 selected / selected_method、eligible / qualifying、tie_break / tie_analysis、gate。
    """
    if not isinstance(oof_records, Mapping):
        raise TypeError('oof_records 必须是 method_id -> record 的映射')
    # 兼容 {'methods': {method_id: record}} 包装
    if 'methods' in oof_records and isinstance(oof_records.get('methods'), Mapping) \
            and control_id not in oof_records and not any(m in oof_records for m in METHOD_IDS):
        oof_records = oof_records['methods']
    cfg = cfg or {}
    if methods is None:
        method_list = list(METHOD_IDS)
    else:
        method_list = [str(m) for m in methods if str(m) != control_id]
        if not method_list:
            method_list = list(METHOD_IDS)
    order_map = {m: i for i, m in enumerate(method_list)}
    rule = _selection_rule(cfg)
    n_folds = rule['n_folds']
    min_gain = rule['min_macro_diff']
    min_pos = rule['min_positive_folds']
    tie_tol = rule['tie_tolerance']

    control_info = _normalize_selection_input(control_id, oof_records.get(control_id), cfg, n_folds)
    methods_info: dict[str, dict] = {}
    for m in method_list:
        methods_info[m] = _normalize_selection_input(m, oof_records.get(m), cfg, n_folds)

    result: dict[str, Any] = {
        'schema': SELECTION_SCHEMA,
        'rule': {
            'min_macro_diff': min_gain,
            'min_positive_folds': min_pos,
            'n_folds': n_folds,
            'tie_tolerance': tie_tol,
            'tie_break_order': ['forward_pairs', 'inference_seconds', 'table_order'],
            'control_id': control_id,
            'eligible_rule': 'complete & macro_diff>=min_macro_diff & positive_folds>=min_positive_folds',
            'note': '门槛是成本决策，不能代替显著性检验；最高 OOF 存在乐观偏差；固定规则，禁止用 Dev 调参。',
        },
        'control': control_info,
        'methods': methods_info,
        'eligible': [],
        'qualifying': [],
        'best_oof': None,
        'near_tie': [],
        'tie_break': None,
        'selected': None,
        'selected_method': None,
        'selected_name': None,
        'stop': True,
        'evaluate_dev': False,
        'final_dependencies': [],
        'error': None,
        'notes': [],
    }
    if not control_info.get('complete'):
        result['error'] = f'{control_id} 对照不完整，无法选择: {control_info.get("failure_reason")}'
        result['notes'].append('对照缺失或未完成，各组均不参选；报告对照与十组状态并停止。')
        result['gate'] = {'rule': result['rule'], 'results': {}}
        result['tie_analysis'] = {'near_tie': [], 'tie_break': None}
        return result
    control_oof = float(control_info['oof_ndcg'])
    control_folds = control_info['per_fold_ndcg']

    eligible: list[str] = []
    for m in method_list:
        info = methods_info[m]
        info['table_index'] = order_map.get(m)
        if not info['complete']:
            info['gate_pass'] = False
            info['ineligible_reason'] = info['failure_reason']
            continue
        macro_diff = float(info['oof_ndcg']) - control_oof
        fold_diffs = [float(a) - float(b) for a, b in zip(info['per_fold_ndcg'], control_folds)]
        positive_folds = int(sum(1 for d in fold_diffs if d > 0.0))
        info['macro_diff_vs_control'] = macro_diff
        info['fold_diffs'] = fold_diffs
        info['positive_folds'] = positive_folds
        reasons = []
        if macro_diff < min_gain - 1e-12:
            reasons.append(f'macro_diff {macro_diff:.6f} < {min_gain}')
        if positive_folds < min_pos:
            reasons.append(f'positive_folds {positive_folds}/{n_folds} < {min_pos}')
        info['gate_pass'] = not reasons
        info['ineligible_reason'] = '; '.join(reasons) if reasons else None
        if not reasons:
            eligible.append(m)
    result['eligible'] = list(eligible)
    result['qualifying'] = list(eligible)
    result['gate'] = {
        'rule': result['rule'],
        'results': {
            m: {
                'complete': methods_info[m].get('complete'),
                'macro_diff_vs_control': methods_info[m].get('macro_diff_vs_control'),
                'fold_diffs': methods_info[m].get('fold_diffs'),
                'positive_folds': methods_info[m].get('positive_folds'),
                'gate_pass': methods_info[m].get('gate_pass'),
                'ineligible_reason': methods_info[m].get('ineligible_reason'),
            } for m in method_list
        },
    }

    if not eligible:
        result['stop'] = True
        result['evaluate_dev'] = False
        result['selected'] = None
        result['selected_method'] = None
        result['notes'].append('无方法通过门槛；报告对照与十组结果并停止，不评 Dev。')
        result['tie_analysis'] = {'near_tie': [], 'tie_break': None, 'criterion': None}
        return result

    best_oof = max(float(methods_info[m]['oof_ndcg']) for m in eligible)
    best_method = sorted([m for m in eligible if abs(float(methods_info[m]['oof_ndcg']) - best_oof) <= 1e-12],
                         key=lambda m: order_map.get(m, 10 ** 6))[0]
    result['best_oof'] = {'method_id': best_method, 'oof_ndcg': best_oof}
    near = [m for m in eligible if best_oof - float(methods_info[m]['oof_ndcg']) <= tie_tol + 1e-12]
    near = sorted(near, key=lambda m: order_map.get(m, 10 ** 6))

    def _key(m: str):
        info = methods_info[m]
        fp = info['forward_pairs']
        sec = info['inference_seconds']
        fp_key = float(fp) if fp is not None else float('inf')
        sec_key = float(sec) if sec is not None else float('inf')
        return (fp_key, sec_key, order_map.get(m, 10 ** 6))

    near_sorted = sorted(near, key=_key)
    selected = near_sorted[0]
    if len(near) == 1:
        criterion = 'single_near_tie_candidate'
    else:
        fp_keys = [(_key(m)[0]) for m in near]
        if len(set(fp_keys)) > 1:
            criterion = 'forward_pairs'
        else:
            sec_keys = [(_key(m)[1]) for m in near]
            if len(set(sec_keys)) > 1:
                criterion = 'inference_seconds'
            else:
                criterion = 'table_order'
    near_rows = []
    for m in near:
        info = methods_info[m]
        near_rows.append({
            'method_id': m,
            'method_name': METHOD_NAMES_ZH.get(m, m),
            'oof_ndcg': info['oof_ndcg'],
            'gap_to_best': best_oof - float(info['oof_ndcg']),
            'forward_pairs': info['forward_pairs'],
            'forward_pairs_source': info['forward_pairs_source'],
            'lightweight_calls': info['lightweight_calls'],
            'inference_seconds': info['inference_seconds'],
            'table_index': order_map.get(m),
            'selected': m == selected,
        })
    result['near_tie'] = near_rows
    result['tie_break'] = {
        'criterion': criterion,
        'best_oof_method': best_method,
        'best_oof_ndcg': best_oof,
        'tie_tolerance': tie_tol,
        'ordered_candidates': [m for m in near_sorted],
        'comparisons': near_rows,
        'note': '仅对与最高 OOF 差距 <= 0.001 的合格方法做近似并列裁决：前向次数少者优先，再实测推理耗时，再表格顺序。',
    }
    result['tie_analysis'] = {
        'criterion': criterion,
        'best_oof': result['best_oof'],
        'tie_tolerance': tie_tol,
        'near_tie': near_rows,
        'ordered_candidates': [m for m in near_sorted],
        'note': result['tie_break']['note'],
    }
    result['selected'] = selected
    result['selected_method'] = selected
    result['selected_name'] = METHOD_NAMES_ZH.get(selected, selected)
    result['stop'] = False
    result['evaluate_dev'] = True
    result['final_dependencies'] = _method_dependencies(selected, oof_records.get(selected), cfg)
    result['notes'].append('固定规则选择完成；后续 Dev 仅运行 direct_fusion 与 selected 一次主比较，不得换第二名。')
    return result


# --------------------------------------------------------------------------- OOF 记录构建

def _read_ledger(root: Path | str) -> list[dict]:
    path = Path(root) / 'jobs/ledger.jsonl'
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _ledger_method_cost(ledger: Sequence[Mapping[str, Any]], method_id: str) -> dict:
    events = [e for e in ledger
              if str(e.get('method_id', e.get('method', ''))) == method_id
              and not bool(e.get('shared'))]
    out = {
        'events': len(events),
        'attempts': len(events),
        'failures': 0,
        'seconds': 0.0,
        'forward_pairs': 0.0,
        'forward_pairs_present': False,
        'lightweight_calls': 0.0,
        'lightweight_present': False,
        'peak_memory_mb': None,
        'cache_hits': 0,
        'cache_misses': 0,
        'stages': {},
    }
    for e in events:
        status = str(e.get('status', 'ok')).lower()
        if status not in ('ok', 'success', 'complete', 'skipped'):
            out['failures'] += 1
        sec = e.get('seconds', e.get('wall_seconds'))
        if sec is not None:
            out['seconds'] += float(sec or 0.0)
        if e.get('forward_pairs') is not None:
            out['forward_pairs'] += float(e['forward_pairs'])
            out['forward_pairs_present'] = True
        if e.get('lightweight_calls') is not None:
            out['lightweight_calls'] += float(e['lightweight_calls'])
            out['lightweight_present'] = True
        mem = e.get('peak_memory_mb', e.get('memory_mb'))
        if mem is not None:
            out['peak_memory_mb'] = max(float(mem), out['peak_memory_mb'] or 0.0)
        out['cache_hits'] += int(e.get('cache_hits', 0) or 0)
        out['cache_misses'] += int(e.get('cache_misses', 0) or 0)
        stage = str(e.get('stage', '?'))
        rec = out['stages'].setdefault(stage, {'events': 0, 'seconds': 0.0, 'failures': 0})
        rec['events'] += 1
        rec['seconds'] += float(sec or 0.0)
        if status not in ('ok', 'success', 'complete', 'skipped'):
            rec['failures'] += 1
    return out


def _read_cost_json(root: Path | str) -> dict | None:
    for rel in ('oof/costs.json', 'audit/costs.json', 'audit/cost.json'):
        p = Path(root) / rel
        if p.is_file():
            data = read_json(p)
            if isinstance(data, dict):
                return data
    return None


def _provided_method_cost(cost_map: Mapping[str, Any] | None, method_id: str) -> dict:
    if not isinstance(cost_map, Mapping):
        return {}
    methods = cost_map.get('methods') if isinstance(cost_map.get('methods'), Mapping) else cost_map
    if isinstance(methods, Mapping) and isinstance(methods.get(method_id), Mapping):
        return dict(methods[method_id])
    return {}


def build_oof_records(root: Path | str, cfg: dict,
                      source_root: Path | str | None = None,
                      use_pytrec: Any = 'auto') -> dict[str, dict]:
    """独立读取 OOF 预测与 Train 标签，构建 select_method 输入记录（只读）。"""
    root = Path(root)
    domains = _cfg_domains(cfg)
    expected_turns = _expected_turns(cfg, 'train')
    n_folds = _folds_n(cfg)
    ledger = _read_ledger(root)
    provided_costs = _read_cost_json(root)
    all_methods = [CONTROL_ID] + list(METHOD_IDS)
    status: dict[str, dict] = {}
    for m in all_methods:
        status[m] = {'complete': False, 'reason': None, 'folds_seen': set(), 'rows': 0}

    for domain in domains:
        rows = _official_rows(domain, 'train', cfg)
        topics = [str(r['topic']) for r in rows]
        for m in all_methods:
            if status[m]['reason'] is not None:
                continue
            try:
                npz = load_prediction_npz(root, 'train', m, domain, cfg=cfg,
                                          expected_queries=rows)
            except Exception as exc:  # noqa: BLE001
                status[m]['reason'] = f'{domain}: {type(exc).__name__}: {exc}'
                continue
            n = len(topics)
            status[m]['rows'] += n
            status[m]['folds_seen'].update(int(x) for x in np.unique(npz['fold']).tolist())
            trec_path = root / 'oof' / m / f'{domain}.trec'
            if not trec_path.is_file():
                status[m]['reason'] = f'{domain}: 缺少 Train TREC {trec_path.name}'
                continue
            try:
                line_count = sum(1 for ln in trec_path.read_text(encoding='utf-8').splitlines() if ln.strip())
            except OSError as exc:
                status[m]['reason'] = f'{domain}: TREC 无法读取: {exc}'
                continue
            if line_count != n * TOP_DEPTH:
                status[m]['reason'] = f'{domain}: TREC 行数 {line_count} != {n * TOP_DEPTH}'
    for m in all_methods:
        st = status[m]
        if st['reason'] is None:
            if st['rows'] != expected_turns:
                st['reason'] = f'Train 行数 {st["rows"]} != 预期 {expected_turns}'
            elif not set(range(n_folds)).issubset(st['folds_seen']):
                st['reason'] = f'折覆盖不完整: 已见 {sorted(st["folds_seen"])}'
        st['complete'] = st['reason'] is None

    records: dict[str, dict] = {}
    complete_ids = [m for m in all_methods if status[m]['complete']]
    if not status[CONTROL_ID]['complete']:
        for m in all_methods:
            lc = _ledger_method_cost(ledger, m)
            provided = _provided_method_cost(provided_costs, m)
            fwd, fwd_src = _resolve_forward_pairs(m, None, cfg)
            if provided.get('forward_pairs') is not None:
                fwd, fwd_src = provided['forward_pairs'], 'cost_file'
            elif lc['forward_pairs_present']:
                fwd, fwd_src = lc['forward_pairs'], 'ledger'
            rec = {
                'complete': False,
                'status': 'failed' if m == CONTROL_ID else 'incomplete',
                'failure_reason': status[m]['reason'] or 'control_incomplete',
                'forward_pairs': fwd,
                'forward_pairs_source': fwd_src,
                'lightweight_calls': provided.get('lightweight_calls', lc['lightweight_calls'] if lc['lightweight_present'] else None),
                'inference_seconds': provided.get('inference_seconds', lc['seconds'] if lc['events'] else None),
            }
            records[m] = rec
        return records

    eval_ids = [CONTROL_ID] + [m for m in METHOD_IDS if status[m]['complete']]
    metrics = evaluate_orders(root, 'train', cfg, eval_ids, source_root=source_root,
                              use_pytrec=use_pytrec)

    for m in all_methods:
        lc = _ledger_method_cost(ledger, m)
        provided = _provided_method_cost(provided_costs, m)
        fwd, fwd_src = _resolve_forward_pairs(m, None, cfg)
        if provided.get('forward_pairs') is not None:
            fwd, fwd_src = provided['forward_pairs'], 'cost_file'
        elif lc['forward_pairs_present']:
            fwd, fwd_src = lc['forward_pairs'], 'ledger'
        if provided.get('lightweight_calls') is not None:
            lw = provided['lightweight_calls']
        elif lc['lightweight_present']:
            lw = lc['lightweight_calls']
        else:
            lw = _resolve_lightweight_calls(m, None, cfg)
        sec = provided.get('inference_seconds', provided.get('wall_seconds'))
        if sec is None and lc['events']:
            sec = lc['seconds']
        if not status[m]['complete']:
            records[m] = {
                'complete': False,
                'status': 'incomplete',
                'failure_reason': status[m]['reason'] or 'incomplete',
                'forward_pairs': fwd,
                'forward_pairs_source': fwd_src,
                'lightweight_calls': lw,
                'inference_seconds': sec,
            }
            continue
        rec_metrics = metrics['methods'][m]['metrics']
        pt = metrics['methods'][m]['per_turn']
        per_fold: list[float | None] = []
        fold_domains: dict[str, list[str]] = {}
        for f in range(n_folds):
            domain_means = []
            for d in domains:
                vals = [e['ndcg10'] for e in pt.values()
                        if str(e.get('domain')) == d and int(e.get('fold', -1)) == f]
                if vals:
                    domain_means.append(_mean(vals))
            if domain_means:
                per_fold.append(_mean(domain_means))
                fold_domains[str(f)] = [d for d in domains
                                        if any(str(e.get('domain')) == d and int(e.get('fold', -1)) == f
                                               for e in pt.values())]
            else:
                per_fold.append(None)
        completed_folds = sum(1 for v in per_fold if v is not None)
        records[m] = {
            'complete': True,
            'status': 'complete',
            'oof_ndcg': float(rec_metrics['ndcg10']),
            'oof_mrr100': float(rec_metrics['mrr100']),
            'oof_top1_hit': float(rec_metrics['top1_hit']),
            'oof_recall100': float(rec_metrics['recall100']),
            'per_fold_ndcg': per_fold,
            'completed_folds': completed_folds,
            'samples': int(rec_metrics['turns']),
            'forward_pairs': fwd,
            'forward_pairs_source': fwd_src,
            'lightweight_calls': lw,
            'inference_seconds': sec,
            'fold_domains_used': fold_domains,
            'source': 'oof_predictions_independent_eval',
        }
    return records


# --------------------------------------------------------------------------- Dev 独立评测入口

def _strip_per_turn(record: Mapping[str, Any]) -> dict:
    return {k: v for k, v in record.items() if k != 'per_turn'}


def _selected_from_root(root: Path) -> dict | None:
    for rel in ('oof/selection.json', 'audit/selection.json', 'audit/oof_selection.json'):
        p = root / rel
        if p.is_file():
            return read_json(p)
    return None


def evaluate_dev(root: Path | str, cfg: dict, methods: Sequence[str],
                 source_root: Path | str | None = None,
                 bootstrap_repeats: int = 10000,
                 permutation_repeats: int = 10000,
                 seed: int = 42,
                 baselines: Mapping[str, Any] | None = None,
                 selection: Mapping[str, Any] | None = None,
                 use_pytrec: Any = 'auto',
                 write: bool = True,
                 tolerance: float = TOLERANCE) -> dict:
    """入选后 Dev 一次性主比较：仅允许 [direct_fusion, selected]，先验封存后读标签。"""
    cfg = cfg or config()
    root = Path(root)
    if isinstance(methods, str):
        method_list = [m.strip() for m in methods.split(',') if m.strip()]
    else:
        method_list = [str(m) for m in methods]
    if len(method_list) != 2 or len(set(method_list)) != 2:
        raise ValueError('evaluate_dev 仅允许 methods=[direct_fusion, selected] 两个方法')
    if CONTROL_ID not in method_list:
        raise ValueError(f'evaluate_dev 的 methods 必须包含对照 {CONTROL_ID}')
    selected = [m for m in method_list if m != CONTROL_ID][0]
    if selected not in METHOD_IDS:
        raise ValueError(f'evaluate_dev 的入选方法必须来自十个预设方法，收到 {selected}')
    normalized_methods = [CONTROL_ID, selected]

    sel = selection if selection is not None else _selected_from_root(root)
    if sel is not None:
        if sel.get('schema') != SELECTION_SCHEMA:
            raise ValueError('selection 记录 schema 错误')
        if sel.get('selected') != selected:
            raise ValueError(
                f'Dev 方法 {selected} 与选择记录 selected={sel.get("selected")} 不一致；禁止根据 Dev 换方法')
        if sel.get('stop') or sel.get('evaluate_dev') is False:
            raise ValueError('选择记录标记停止/不评 Dev，拒绝评测 Dev')

    domains = _cfg_domains(cfg)
    # 必须先验证封存，之后才允许触碰 Dev 标签
    seal = verify_seal(root, cfg, normalized_methods, domains=domains, require=True, split='dev')
    assert seal is not None
    label_opened_utc = utc_now()
    if write:
        atomic_json(root / 'audit/label_opening.json', {
            'schema': 'top100-label-opening-v1',
            'label_opened_utc': label_opened_utc,
            'split': 'dev',
            'methods': normalized_methods,
            'sealed_sha256': sha256_file(_sealed_path(root, 'dev')),
            'seal_created_utc': seal.get('created_utc'),
            'note': '封存验证通过后才记录标签开放时点并读取 Dev qrels。',
        })

    metrics = evaluate_orders(root, 'dev', cfg, normalized_methods,
                              source_root=source_root, baselines=baselines,
                              use_pytrec=use_pytrec, tolerance=tolerance)
    expected = _expected(cfg, 'dev')
    turns = int(metrics['methods'][selected]['metrics']['turns'])
    if turns != expected['turns']:
        raise AssertionError(f'Dev 总轮数 {turns} != 预期 {expected["turns"]}')
    for m in normalized_methods:
        if int(metrics['methods'][m]['metrics']['turns']) != turns:
            raise AssertionError(f'{m}: Dev 轮数与其他方法不一致')
    convs = set()
    for m in normalized_methods:
        pt = metrics['methods'][m]['per_turn']
        convs = {(str(e['domain']), str(e['conversation'])) for e in pt.values()}
        if len(convs) != expected['conversations']:
            raise AssertionError(
                f'{m}: Dev 对话数 {len(convs)} != 预期 {expected["conversations"]}')
    domains_present = sorted({str(e['domain']) for e in metrics['methods'][selected]['per_turn'].values()})
    if domains_present != sorted(domains):
        raise AssertionError('Dev 域集合与配置不一致')

    assert_recall100_consistent(metrics['methods'], CONTROL_ID, RECALL_TOLERANCE)
    comparison = compare_pair(metrics['methods'], CONTROL_ID, selected, 'dev', cfg)
    bootstrap = paired_bootstrap(metrics['methods'], [(CONTROL_ID, selected)], 'dev', cfg,
                                 repeats=bootstrap_repeats, seed=seed)
    boot_key = f'{CONTROL_ID}__vs__{selected}'
    boot_point = float(bootstrap['pairs'][boot_key]['point'])
    if abs(boot_point - float(comparison['delta']['ndcg10'])) > 1e-9:
        raise AssertionError(
            f'bootstrap 点估计 {boot_point} 与主对比差 {comparison["delta"]["ndcg10"]} 不一致')
    permutation = paired_permutation_holm(metrics['methods'], [(CONTROL_ID, selected)], 'dev', cfg,
                                          repeats=permutation_repeats, seed=seed)
    recall_check = metrics['recall100_consistency']
    if not recall_check.get('passed'):
        raise AssertionError('Recall@100 一致性断言未通过')

    result: dict[str, Any] = {
        'schema': SCHEMA,
        'stage': 'independent-dev-eval',
        'split': 'dev',
        'config_sha': config_sha_for(cfg),
        'methods_order': normalized_methods,
        'selected': selected,
        'sealed_sha256': sha256_file(_sealed_path(root, 'dev')),
        'sealed_at': seal.get('created_utc'),
        'label_opened_utc': label_opened_utc,
        'methods': {m: _strip_per_turn(metrics['methods'][m]) for m in normalized_methods},
        'control': _strip_per_turn(metrics['control']),
        'comparison': comparison,
        'bootstrap': bootstrap,
        'permutation_holm': permutation,
        'recall100_consistency': recall_check,
        'recall100_assertion': {
            'passed': True,
            'tolerance': RECALL_TOLERANCE,
            'checked_turns': recall_check.get('checked_turns'),
            'detail': '逐轮 Recall@100 与 direct_fusion 完全一致（tol 1e-9）；固定前百集合保证。',
        },
        'independent_check': metrics['independent_check'],
        'baseline_check': metrics['baseline_check'],
        'seal_verification': {
            'verified': True,
            'sealed_sha256': sha256_file(_sealed_path(root, 'dev')),
            'files_checked': sum(len(v) for v in seal.get('files', {}).values()),
            'methods': normalized_methods,
            'domains': domains,
        },
        'expected': {
            'dev_turns': expected['turns'],
            'dev_conversations': expected['conversations'],
            'domains': len(domains),
        },
        'read_only': True,
        'per_turn_path': 'audit/dev_per_turn.json',
        'note': '公开 Dev 仅对预选方法与对照做一次主比较；结果不作为换方法或调参依据。',
    }
    if write:
        atomic_json(root / 'audit/dev_eval.json', result)
        # 兼容编排层/独立评测进程的约定文件名
        atomic_json(root / 'audit/independent_eval.json', result)
        per_turn = {m: metrics['methods'][m]['per_turn'] for m in normalized_methods}
        atomic_json(root / 'audit/dev_per_turn.json', per_turn)
        atomic_json(root / 'audit/per_turn_metrics.json', per_turn)
    return result


# --------------------------------------------------------------------------- 资源与成本汇总

def _finalize_cost_record(rec: dict) -> dict:
    out = dict(rec)
    attempts = out.get('attempts')
    failures = out.get('failures')
    if attempts is not None and failures is not None:
        out['failure_rate'] = (float(failures) / float(attempts)) if int(attempts) > 0 else None
    hits = out.get('cache_hits')
    misses = out.get('cache_misses')
    if hits is not None and misses is not None:
        total = int(hits) + int(misses)
        out['cache_hit_rate'] = (float(hits) / total) if total > 0 else None
    return out


def summarize_costs(ledger: Sequence[Mapping[str, Any]] | None = None,
                    cost: Mapping[str, Any] | None = None) -> dict:
    """汇总资源账本与调用方 cost dict；共享成本只记一次，不分摊重复累加至各方法。"""
    ledger = list(ledger or [])
    ok_status = {'ok', 'success', 'complete', 'completed', 'skipped'}
    by_stage: dict[str, dict] = {}
    by_method_ledger: dict[str, dict] = {}
    shared_ledger = {
        'events': 0, 'seconds': 0.0, 'failures': 0, 'attempts': 0,
        'peak_memory_mb': None, 'cache_hits': 0, 'cache_misses': 0,
        'forward_pairs': 0.0, 'lightweight_calls': 0.0,
    }
    for event in ledger:
        stage = str(event.get('stage', '?'))
        sec = float(event.get('seconds', event.get('wall_seconds', 0.0)) or 0.0)
        status = str(event.get('status', 'ok')).lower()
        failed = status not in ok_status
        rec = by_stage.setdefault(stage, {'events': 0, 'seconds': 0.0, 'failures': 0})
        rec['events'] += 1
        rec['seconds'] += sec
        if failed:
            rec['failures'] += 1
        mid = event.get('method_id', event.get('method'))
        is_shared = bool(event.get('shared')) or mid is None or str(mid) in ('', 'shared', 'all', 'global')
        if is_shared:
            shared_ledger['events'] += 1
            shared_ledger['attempts'] += 1
            shared_ledger['seconds'] += sec
            if failed:
                shared_ledger['failures'] += 1
            mem = event.get('peak_memory_mb', event.get('memory_mb'))
            if mem is not None:
                shared_ledger['peak_memory_mb'] = max(float(mem), shared_ledger['peak_memory_mb'] or 0.0)
            shared_ledger['cache_hits'] += int(event.get('cache_hits', 0) or 0)
            shared_ledger['cache_misses'] += int(event.get('cache_misses', 0) or 0)
            if event.get('forward_pairs') is not None:
                shared_ledger['forward_pairs'] += float(event['forward_pairs'])
            if event.get('lightweight_calls') is not None:
                shared_ledger['lightweight_calls'] += float(event['lightweight_calls'])
        else:
            mid = str(mid)
            mrec = by_method_ledger.setdefault(mid, {
                'events': 0, 'attempts': 0, 'failures': 0, 'seconds': 0.0,
                'forward_pairs': 0.0, 'forward_pairs_present': False,
                'lightweight_calls': 0.0, 'lightweight_present': False,
                'peak_memory_mb': None, 'cache_hits': 0, 'cache_misses': 0,
            })
            mrec['events'] += 1
            mrec['attempts'] += 1
            mrec['seconds'] += sec
            if failed:
                mrec['failures'] += 1
            if event.get('forward_pairs') is not None:
                mrec['forward_pairs'] += float(event['forward_pairs'])
                mrec['forward_pairs_present'] = True
            if event.get('lightweight_calls') is not None:
                mrec['lightweight_calls'] += float(event['lightweight_calls'])
                mrec['lightweight_present'] = True
            mem = event.get('peak_memory_mb', event.get('memory_mb'))
            if mem is not None:
                mrec['peak_memory_mb'] = max(float(mem), mrec['peak_memory_mb'] or 0.0)
            mrec['cache_hits'] += int(event.get('cache_hits', 0) or 0)
            mrec['cache_misses'] += int(event.get('cache_misses', 0) or 0)
    by_stage_final = {k: _finalize_cost_record(v) for k, v in by_stage.items()}
    by_method_final = {k: _finalize_cost_record(v) for k, v in by_method_ledger.items()}
    shared_ledger_final = _finalize_cost_record(shared_ledger)

    provided_norm = None
    if cost is not None:
        if not isinstance(cost, Mapping):
            raise TypeError('cost 必须是映射')
        raw_methods = cost.get('methods') if isinstance(cost.get('methods'), Mapping) else {}
        provided_norm = {
            'methods': {str(k): dict(v) for k, v in raw_methods.items() if isinstance(v, Mapping)},
            'shared': dict(cost['shared']) if isinstance(cost.get('shared'), Mapping) else cost.get('shared'),
            'stages': dict(cost['stages']) if isinstance(cost.get('stages'), Mapping)
            else (dict(cost['by_stage']) if isinstance(cost.get('by_stage'), Mapping) else None),
            'note': cost.get('note'),
        }

    method_ids = [CONTROL_ID] + list(METHOD_IDS)
    if provided_norm:
        for k in provided_norm['methods']:
            if k not in method_ids:
                method_ids.append(k)
    effective: dict[str, dict] = {}
    for m in method_ids:
        led = by_method_ledger.get(m, {})
        prov = (provided_norm or {}).get('methods', {}).get(m, {})
        has_led = bool(led.get('events', 0))
        out: dict[str, Any] = {'method_id': m, 'sources': []}
        if prov:
            out['sources'].append('provided')
        if has_led:
            out['sources'].append('ledger')
        attempts = prov.get('attempts', prov.get('events'))
        failures = prov.get('failures')
        if attempts is None and has_led:
            attempts = led['attempts']
        if failures is None and has_led:
            failures = led['failures']
        out['attempts'] = int(attempts) if attempts is not None else None
        out['failures'] = int(failures) if failures is not None else None
        sec = prov.get('inference_seconds', prov.get('seconds', prov.get('wall_seconds')))
        if sec is None and has_led:
            sec = led['seconds']
        out['inference_seconds'] = float(sec) if sec is not None else None
        wall = prov.get('wall_seconds', prov.get('seconds'))
        if wall is None and has_led:
            wall = led['seconds']
        out['wall_seconds'] = float(wall) if wall is not None else None
        fp = prov.get('forward_pairs')
        fp_src = 'provided' if fp is not None else None
        if fp is None and led.get('forward_pairs_present'):
            fp, fp_src = led['forward_pairs'], 'ledger'
        out['forward_pairs'] = fp
        out['forward_pairs_source'] = fp_src
        lw = prov.get('lightweight_calls')
        lw_src = 'provided' if lw is not None else None
        if lw is None and led.get('lightweight_present'):
            lw, lw_src = led['lightweight_calls'], 'ledger'
        out['lightweight_calls'] = lw
        out['lightweight_calls_source'] = lw_src
        mem = prov.get('peak_memory_mb', prov.get('memory_mb'))
        mem_src = 'provided' if mem is not None else None
        if mem is None and has_led and led.get('peak_memory_mb') is not None:
            mem, mem_src = led['peak_memory_mb'], 'ledger'
        out['peak_memory_mb'] = float(mem) if mem is not None else None
        out['peak_memory_source'] = mem_src
        hits = prov.get('cache_hits')
        misses = prov.get('cache_misses')
        if hits is None and has_led and ('cache_hits' in led or led.get('cache_hits')):
            hits = led['cache_hits']
        if misses is None and has_led and ('cache_misses' in led or led.get('cache_misses')):
            misses = led['cache_misses']
        out['cache_hits'] = int(hits) if hits is not None else None
        out['cache_misses'] = int(misses) if misses is not None else None
        effective[m] = _finalize_cost_record(out)

    shared_provided = provided_norm.get('shared') if provided_norm else None
    shared_effective = shared_provided if shared_provided not in (None, {}) else shared_ledger_final
    return {
        'ledger': {
            'events': len(ledger),
            'by_stage': by_stage_final,
            'by_method': by_method_final,
            'shared': shared_ledger_final,
            'failed_events': int(sum(1 for e in ledger
                                     if str(e.get('status', 'ok')).lower() not in ok_status)),
        },
        'provided': provided_norm,
        'effective_by_method': effective,
        'shared': {
            'effective': shared_effective,
            'provided': shared_provided,
            'ledger': shared_ledger_final,
            'policy': '共享建库/检索/特征成本只在 shared 段记录一次，不分摊重复累加至各方法；'
                      '方法成本只计归属该方法的实际事件或调用方提供值。',
        },
        'note': '读取 jobs/ledger.jsonl 与调用方 cost dict；分方法与分阶段记录墙钟、显存、缓存命中与失败率。',
    }


# --------------------------------------------------------------------------- 中文报告

def _fmt(x: Any, digits: int = 6) -> str:
    if x is None:
        return '—'
    try:
        return f'{float(x):.{digits}f}'
    except (TypeError, ValueError):
        return '—'


def _fmt_signed(x: Any, digits: int = 6) -> str:
    if x is None:
        return '—'
    try:
        return f'{float(x):+.{digits}f}'
    except (TypeError, ValueError):
        return '—'


def _fmt_points(x: Any) -> str:
    if x is None:
        return '—'
    try:
        return f'{float(x):+.4f}'
    except (TypeError, ValueError):
        return '—'


def _fmt_rate(x: Any) -> str:
    if x is None:
        return '—'
    try:
        return f'{100.0 * float(x):.2f}%'
    except (TypeError, ValueError):
        return '—'


def _fmt_ci(ci: Any) -> str:
    if not ci or len(ci) != 2:
        return '—'
    return f'[{float(ci[0]):+.6f}, {float(ci[1]):+.6f}]'


def _read_optional_json(path: Path) -> Any:
    if path.is_file():
        try:
            return read_json(path)
        except Exception:  # noqa: BLE001
            return None
    return None


def _normalize_failure(item: Any, default_stage: str = '') -> dict:
    if isinstance(item, Mapping):
        out = dict(item)
        out.setdefault('method_id', out.get('method_id', out.get('method')))
        out.setdefault('stage', out.get('stage', default_stage))
        reason = out.get('reason') or out.get('failure_reason') or out.get('error')
        out['reason'] = str(reason) if reason is not None else None
        out.setdefault('impact', out.get('impact'))
        out.setdefault('completed', out.get('completed'))
        out.setdefault('resume_from', out.get('resume_from'))
        return out
    return {'method_id': None, 'stage': default_stage, 'reason': str(item),
            'impact': None, 'completed': None, 'resume_from': None}


def _status_item(value: Any, detail: str = '') -> dict:
    if isinstance(value, Mapping):
        status = str(value.get('status', 'unverified')).lower()
        if status in ('passed', 'pass', 'ok', 'verified', 'true'):
            status = 'verified'
        elif status in ('failed', 'fail', 'error', 'false'):
            status = 'failed'
        elif status in ('not_applicable', 'na', 'n/a'):
            status = 'not_applicable'
        else:
            status = 'unverified'
        return {'status': status,
                'detail': value.get('detail', value.get('note', detail or value))}
    if value is True or (isinstance(value, str) and value.lower() in ('verified', 'passed', 'pass', 'ok', 'true')):
        return {'status': 'verified', 'detail': detail or value}
    if value is False or (isinstance(value, str) and value.lower() in ('failed', 'fail', 'error', 'false')):
        return {'status': 'failed', 'detail': detail or value}
    if isinstance(value, str) and value.lower() in ('not_applicable', 'na', 'n/a'):
        return {'status': 'not_applicable', 'detail': detail or value}
    return {'status': 'unverified', 'detail': detail or (value if value is not None else '未提供验证证据')}


def _build_leakage_audit(root: Path, cfg: dict, selection: Mapping[str, Any] | None,
                         dev_eval: Mapping[str, Any] | None,
                         audit_input: Mapping[str, Any] | None,
                         manifest: Mapping[str, Any] | None) -> dict:
    audit_input = dict(audit_input) if isinstance(audit_input, Mapping) else {}
    if not audit_input:
        for rel in ('audit/leakage_audit.json', 'audit/audit.json', 'audit/top100_audit.json'):
            loaded = _read_optional_json(root / rel)
            if isinstance(loaded, Mapping):
                audit_input = dict(loaded)
                break
    selected = selection.get('selected') if isinstance(selection, Mapping) else None
    items: dict[str, dict] = {}

    seal_path = _sealed_path(root, 'dev')
    seal = None
    if seal_path.is_file():
        try:
            seal = read_json(seal_path)
        except Exception:  # noqa: BLE001
            seal = None
    file_count = 0
    if isinstance(seal, Mapping):
        file_count = sum(len(v) for v in seal.get('files', {}).values() if isinstance(v, Mapping))
    else:
        for base in ('predictions', 'oof'):
            pdir = root / base
            if pdir.is_dir():
                file_count += sum(1 for p in pdir.rglob('*') if p.is_file() and p.suffix in ('.npz', '.trec'))
    items['prediction_file_count'] = {
        'status': 'verified' if file_count > 0 else 'unverified',
        'detail': f'统计到 {file_count} 个预测/TREC 文件'
                  + ('（来自封存清单）' if isinstance(seal, Mapping) else '（扫描 predictions/ 与 oof/）'),
        'count': file_count,
    }

    if isinstance(seal, Mapping):
        expected_methods = None
        if isinstance(dev_eval, Mapping) and dev_eval.get('methods_order'):
            expected_methods = list(dev_eval['methods_order'])
        elif selected:
            expected_methods = [CONTROL_ID, selected]
        if expected_methods is None:
            expected_methods = list(seal.get('methods') or [])
        try:
            verify_seal(root, cfg, expected_methods, domains=cfg['domains'], require=True, split='dev')
            hash_count = sum(len(v) for v in seal.get('files', {}).values() if isinstance(v, Mapping))
            items['seal_verification'] = {
                'status': 'verified',
                'detail': f"封存清单双向匹配、{hash_count} 个文件大小与 SHA-256 校验通过；sealed_sha256={sha256_file(seal_path)}",
                'files_checked': hash_count,
            }
            items['hash_checks'] = {
                'status': 'verified',
                'detail': f'{hash_count} 个封印文件 SHA-256 与字节数一致',
                'files_checked': hash_count,
            }
        except Exception as exc:  # noqa: BLE001
            items['seal_verification'] = {'status': 'failed', 'detail': f'{type(exc).__name__}: {exc}'}
            items['hash_checks'] = {'status': 'failed', 'detail': '封存校验失败，无法确认哈希一致'}
    else:
        if selected and isinstance(dev_eval, Mapping):
            items['seal_verification'] = {'status': 'failed', 'detail': 'Dev 评测存在但封存文件缺失'}
        else:
            items['seal_verification'] = {'status': 'unverified', 'detail': '未发现 predictions/sealed.json'}
        items['hash_checks'] = {'status': 'unverified', 'detail': '缺少封存清单，未执行哈希比对'}

    if 'fold_disjoint' in audit_input:
        items['fold_disjoint'] = _status_item(audit_input['fold_disjoint'])
    else:
        folds_path = root / 'folds/folds.json'
        if folds_path.is_file():
            try:
                from common.joint import load_folds, validate_folds
                validate_folds(load_folds(root), cfg)
                items['fold_disjoint'] = {
                    'status': 'verified',
                    'detail': 'folds.json 哈希校验通过；逐域对话与轮次互斥且覆盖完整 Train',
                }
            except Exception as exc:  # noqa: BLE001
                items['fold_disjoint'] = {'status': 'failed', 'detail': f'{type(exc).__name__}: {exc}'}
        else:
            items['fold_disjoint'] = {'status': 'unverified', 'detail': '缺少 folds/folds.json 证据'}

    if 'a_internal_prior' in audit_input:
        items['a_internal_prior'] = _status_item(audit_input['a_internal_prior'])
    elif 'prior_audit' in audit_input:
        items['a_internal_prior'] = _status_item(audit_input['prior_audit'])
    else:
        prior_ev = _read_optional_json(root / 'audit/prior_audit.json')
        if isinstance(prior_ev, Mapping):
            items['a_internal_prior'] = _status_item(prior_ev)
        else:
            items['a_internal_prior'] = {
                'status': 'unverified', 'detail': '未提供 A 内先验/外折隔离审计证据（需由训练/特征阶段审计文件补充）'}

    whitelist = audit_input.get('prediction_read_whitelist')
    if whitelist is None and isinstance(manifest, Mapping):
        whitelist = manifest.get('prediction_read_whitelist')
    if whitelist is None:
        for rel in ('audit/read_whitelist.json', 'audit/prediction_whitelist.json'):
            loaded = _read_optional_json(root / rel)
            if loaded is not None:
                whitelist = loaded
                break
    if whitelist is not None:
        items['prediction_read_whitelist'] = _status_item(
            whitelist, detail=str(whitelist) if isinstance(whitelist, str) else '已提供读入白名单清单')
    else:
        items['prediction_read_whitelist'] = {
            'status': 'unverified', 'detail': '未提供预测进程读入白名单清单（禁止项：标签/旧审计/报告/逐轮指标/商业缓存）'}

    if isinstance(dev_eval, Mapping):
        label_open = dev_eval.get('label_opened_utc')
        seal_created = dev_eval.get('sealed_at')
        if label_open and seal_created and str(label_open) < str(seal_created):
            items['label_opening'] = {
                'status': 'failed',
                'detail': f'label_opened_utc={label_open} 早于 seal_created_utc={seal_created}'}
        elif label_open:
            items['label_opening'] = {
                'status': 'verified',
                'detail': f'最后封存 UTC={seal_created}，标签开放 UTC={label_open}（封存验证后记录）'}
        else:
            items['label_opening'] = {'status': 'unverified', 'detail': 'Dev 评测缺少 label_opened_utc'}
    else:
        lo = _read_optional_json(root / 'audit/label_opening.json')
        if isinstance(lo, Mapping) and lo.get('label_opened_utc'):
            items['label_opening'] = {'status': 'verified', 'detail': str(lo)}
        elif isinstance(selection, Mapping) and (selection.get('stop') or selection.get('selected') is None):
            items['label_opening'] = {'status': 'not_applicable', 'detail': '无方法通过门槛，未评 Dev，Dev 标签未开启'}
        else:
            items['label_opening'] = {'status': 'unverified', 'detail': '未找到 label_opened_utc'}

    if isinstance(dev_eval, Mapping) and isinstance(dev_eval.get('independent_check'), Mapping):
        ic = dev_eval['independent_check']
        passed = bool(ic.get('passed'))
        rc = dev_eval.get('recall100_consistency', {}) if isinstance(dev_eval.get('recall100_consistency'), Mapping) else {}
        items['independent_recompute'] = {
            'status': 'verified' if passed and rc.get('passed') else 'failed',
            'detail': (f"metric_source={ic.get('metric_source')} tolerance={ic.get('tolerance')} "
                       f"passed={ic.get('passed')} recall100_passed={rc.get('passed')} "
                       f"checked_turns={rc.get('checked_turns')}"),
        }
    else:
        items['independent_recompute'] = {
            'status': 'unverified', 'detail': '缺少 Dev 独立评测复算记录'}

    known = set(items)
    for key, val in audit_input.items():
        if key in known or key in ('unverified_items',):
            continue
        status = _status_item(val)
        if isinstance(val, Mapping) and 'status' in val:
            status['detail'] = val.get('detail', val.get('note', str(val)))
        items[key] = status
    extra_unverified = audit_input.get('unverified_items')
    if isinstance(extra_unverified, (list, tuple)):
        for idx, u in enumerate(extra_unverified):
            items[f'unverified_item_{idx + 1}'] = _status_item(u)
    unverified = []
    for key, val in items.items():
        if val.get('status') == 'unverified':
            unverified.append({'item': key, 'detail': val.get('detail')})
    failed = [{'item': k, 'detail': v.get('detail')} for k, v in items.items() if v.get('status') == 'failed']
    return {
        'file_count': file_count,
        'items': [{'item': k, **v} for k, v in items.items()],
        'unverified_items': unverified,
        'failed_items': failed,
        'verified_count': sum(1 for v in items.values() if v.get('status') == 'verified'),
        'note': '未验证项单列，不写成通过；每个审计字段附具体检查与来源。',
    }


def write_report(root: Path | str, cfg: dict, *,
                 oof_records: Mapping[str, Any] | None = None,
                 selection: Mapping[str, Any] | None = None,
                 oof_eval: Mapping[str, Any] | None = None,
                 oof_stats: Mapping[str, Any] | None = None,
                 oof_bootstrap: Mapping[str, Any] | None = None,
                 oof_permutation: Mapping[str, Any] | None = None,
                 dev_eval: Mapping[str, Any] | None = None,
                 cost: Mapping[str, Any] | None = None,
                 audit: Mapping[str, Any] | None = None,
                 failures: Sequence[Any] | None = None) -> dict:
    """生成 reports/report.json 与 reports/report.md（中文）；无 Dev 时生成 train-only 报告。"""
    cfg = cfg or config()
    root = Path(root)
    manifest = _read_optional_json(root / 'manifest.json') or {}
    oof_eval = oof_eval or _read_optional_json(root / 'audit/oof_eval.json')
    oof_stats = oof_stats or _read_optional_json(root / 'audit/oof_stats.json')
    if selection is None:
        selection = _selected_from_root(root)
    if selection is None and oof_records is not None:
        selection = select_method(oof_records, cfg)
    if dev_eval is None:
        dev_eval = _read_optional_json(root / 'audit/dev_eval.json')
        if dev_eval is None:
            dev_eval = _read_optional_json(root / 'audit/independent_eval.json')
    ledger = _read_ledger(root)
    cost_summary = summarize_costs(ledger, cost)
    boot = oof_bootstrap or (oof_stats.get('bootstrap') if isinstance(oof_stats, Mapping) else None)
    perm = oof_permutation or (oof_stats.get('permutation_holm') if isinstance(oof_stats, Mapping) else None)
    names = _cfg_method_table(cfg) if cfg.get('methods') is not None else dict(METHOD_NAMES_ZH)

    sel = selection if isinstance(selection, Mapping) else None
    sel_methods = sel.get('methods', {}) if sel else {}
    sel_control = sel.get('control', {}) if sel else {}
    eval_methods = (oof_eval or {}).get('methods', {}) if isinstance(oof_eval, Mapping) else {}
    control_eval = (oof_eval or {}).get('control') if isinstance(oof_eval, Mapping) else None
    raw_records = oof_records if isinstance(oof_records, Mapping) else {}

    control_oof = None
    if isinstance(control_eval, Mapping):
        control_oof = float(control_eval['metrics']['ndcg10'])
    elif isinstance(sel_control, Mapping) and sel_control.get('complete'):
        control_oof = sel_control.get('oof_ndcg')
    else:
        raw_c = raw_records.get(CONTROL_ID)
        if isinstance(raw_c, Mapping):
            control_oof = _record_oof_value(raw_c, 'ndcg10')

    def _row_cost(m: str, info: Mapping[str, Any], raw: Mapping[str, Any] | None) -> dict:
        ce = cost_summary['effective_by_method'].get(m, {})
        raw = raw if isinstance(raw, Mapping) else {}
        fp = ce.get('forward_pairs')
        fp_src = ce.get('forward_pairs_source')
        if fp is None:
            fp = info.get('forward_pairs') if info else raw.get('forward_pairs')
            fp_src = info.get('forward_pairs_source') if info and info.get('forward_pairs') is not None else (
                raw.get('forward_pairs_source') if raw.get('forward_pairs') is not None else None)
        sec = ce.get('inference_seconds')
        if sec is None:
            sec = info.get('inference_seconds') if info else raw.get('inference_seconds')
        lw = ce.get('lightweight_calls')
        if lw is None:
            lw = info.get('lightweight_calls') if info else raw.get('lightweight_calls')
        return {
            'forward_pairs': fp,
            'forward_pairs_source': fp_src,
            'lightweight_calls': lw,
            'inference_seconds': sec,
            'wall_seconds': ce.get('wall_seconds'),
            'peak_memory_mb': ce.get('peak_memory_mb'),
            'cache_hits': ce.get('cache_hits'),
            'cache_misses': ce.get('cache_misses'),
            'cache_hit_rate': ce.get('cache_hit_rate'),
            'attempts': ce.get('attempts'),
            'failures': ce.get('failures'),
            'failure_rate': ce.get('failure_rate'),
            'sources': ce.get('sources', []),
        }

    control_raw = raw_records.get(CONTROL_ID) if isinstance(raw_records.get(CONTROL_ID), Mapping) else {}
    control_info = sel_control if isinstance(sel_control, Mapping) else {}
    control_complete = bool(control_info.get('complete')) if control_info else (control_oof is not None)
    control_turns = None
    if isinstance(control_eval, Mapping):
        control_turns = control_eval.get('metrics', {}).get('turns')
    control_row = {
        'block': '无交换对照',
        'method_id': CONTROL_ID,
        'method_name': CONTROL_NAME_ZH,
        'status': '完整' if control_complete else '未完成/缺失',
        'complete': control_complete,
        'failure_reason': None if control_complete else (control_info.get('failure_reason') or control_raw.get('failure_reason') or '对照记录缺失'),
        'completed_folds': control_info.get('completed_folds', control_raw.get('completed_folds')),
        'samples': control_raw.get('samples', control_raw.get('turns', control_turns)),
        'oof_ndcg10': control_oof,
        'delta_vs_control_points': 0.0 if control_oof is not None else None,
        'fold_directions': None,
        'ci95': None,
        'holm_p': None,
        'cost': _row_cost(CONTROL_ID, control_info, control_raw),
        'gate_pass': None,
        'ineligible_reason': None,
    }

    oof_rows: list[dict] = []
    n_folds_cfg = _folds_n(cfg)
    for m in METHOD_IDS:
        info = sel_methods.get(m, {}) if isinstance(sel_methods, Mapping) else {}
        raw = raw_records.get(m) if isinstance(raw_records.get(m), Mapping) else {}
        eval_m = eval_methods.get(m) if isinstance(eval_methods, Mapping) else None
        if info:
            complete = bool(info.get('complete'))
            info_status = str(info.get('status', '')) if info.get('status') is not None else ''
            reason = info.get('failure_reason')
        else:
            complete = None
            info_status = ''
            reason = None
            if 'complete' in raw:
                complete = bool(raw.get('complete'))
                reason = raw.get('failure_reason') or raw.get('error')
            elif raw.get('failure_reason') or raw.get('error'):
                complete = False
                reason = raw.get('failure_reason') or raw.get('error')
            elif eval_m is not None:
                complete = True
            else:
                complete = False
                reason = '无记录或未运行'
        holm_payload = None
        if not complete:
            failure_reason = reason or raw.get('failure_reason') or raw.get('error') or '未完成'
            failed_marker = info_status == 'failed' or str(raw.get('status', '')).lower() in ('failed', 'error') \
                or (not info and bool(raw.get('error')))
            status_text = ('失败: ' if failed_marker else '未完成: ') + str(failure_reason)
            oof_val = None
            delta_pp = None
            fold_dirs = None
            ci95 = None
            holm_payload = {
                'p_value': 1.0, 'holm_adjusted_p': 1.0, 'placeholder': True,
                'reason': '未完成项按 p=1 占位（计入 Holm 检验数）',
            }
        else:
            status_text = '完整'
            failure_reason = None
            oof_val = None
            if isinstance(eval_m, Mapping):
                oof_val = float(eval_m['metrics']['ndcg10'])
            elif info.get('oof_ndcg') is not None:
                oof_val = float(info['oof_ndcg'])
            else:
                oof_val = _record_oof_value(raw, 'ndcg10')
            delta_pp = (100.0 * (oof_val - control_oof)
                        if oof_val is not None and control_oof is not None else None)
            fold_diffs = info.get('fold_diffs')
            if fold_diffs is None and raw:
                raw_pf = _extract_per_fold(raw, n_folds_cfg)
                ctrl_pf = sel_control.get('per_fold_ndcg') if isinstance(sel_control, Mapping) else None
                if ctrl_pf is None and isinstance(control_raw, Mapping):
                    ctrl_pf = _extract_per_fold(control_raw, n_folds_cfg)
                if raw_pf is not None and ctrl_pf is not None and len(raw_pf) == len(ctrl_pf):
                    fold_diffs = [a - b for a, b in zip(raw_pf, ctrl_pf)]
            fold_dirs = None
            if isinstance(fold_diffs, (list, tuple)):
                fold_dirs = ['+' if float(d) > 1e-12 else ('-' if float(d) < -1e-12 else '0')
                             for d in fold_diffs]
            key = f'{CONTROL_ID}__vs__{m}'
            ci95 = None
            if isinstance(boot, Mapping):
                pair = (boot.get('pairs') or {}).get(key)
                if isinstance(pair, Mapping):
                    ci95 = pair.get('ci95')
            if isinstance(perm, Mapping):
                pair = (perm.get('pairs') or {}).get(key)
                if isinstance(pair, Mapping):
                    holm_payload = {
                        'p_value': pair.get('p_value'),
                        'holm_adjusted_p': pair.get('holm_adjusted_p'),
                        'significant_0.05': pair.get('significant_0.05'),
                        'placeholder': bool(pair.get('placeholder')),
                        'observed_diff': pair.get('observed_diff'),
                        'reason': pair.get('reason'),
                    }
        completed_folds = info.get('completed_folds') if info else None
        if completed_folds is None:
            completed_folds = raw.get('completed_folds', raw.get('folds_completed')) if raw else None
        if completed_folds is None and complete and raw:
            pf = _extract_per_fold(raw, n_folds_cfg)
            if pf is not None:
                completed_folds = len(pf)
        samples = None
        if info.get('samples') is not None:
            samples = info.get('samples')
        elif raw.get('samples') is not None:
            samples = raw.get('samples')
        elif raw.get('turns') is not None:
            samples = raw.get('turns')
        elif isinstance(eval_m, Mapping):
            samples = eval_m.get('metrics', {}).get('turns')
        name = names.get(m, METHOD_NAMES_ZH.get(m, m))
        oof_rows.append({
            'block': '十组新增',
            'method_id': m,
            'method_name': name,
            'status': status_text,
            'complete': bool(complete),
            'failure_reason': failure_reason,
            'completed_folds': completed_folds,
            'samples': samples,
            'oof_ndcg10': oof_val,
            'oof_mrr100': (eval_m.get('metrics', {}).get('mrr100') if complete and isinstance(eval_m, Mapping)
                           else (_record_oof_value(raw, 'mrr100') if complete and raw else None)),
            'oof_top1_hit': (eval_m.get('metrics', {}).get('top1_hit') if complete and isinstance(eval_m, Mapping)
                             else (_record_oof_value(raw, 'top1_hit') if complete and raw else None)),
            'delta_vs_control_points': delta_pp,
            'fold_directions': fold_dirs,
            'ci95': ci95,
            'holm_p': holm_payload,
            'cost': _row_cost(m, info, raw),
            'gate_pass': info.get('gate_pass') if info else None,
            'positive_folds': info.get('positive_folds') if info else None,
            'macro_diff_vs_control': info.get('macro_diff_vs_control') if info else None,
            'ineligible_reason': info.get('ineligible_reason') if info else None,
        })

    historical_rows = []
    for key in ('with_swap', 'no_swap'):
        h = HISTORICAL_FROZEN[key]
        historical_rows.append({
            'block': '历史冻结',
            'method_id': None,
            'method_name': h['label'],
            'source_key': key,
            'status': '历史冻结（仅来源展示，不参与选择）',
            'train_oof': h['train_oof'],
            'dev': h['dev'],
            'note': '旧运行只读复算/冻结值，不参与本轮门槛、统计或选择。',
        })
    historical_source = {
        'old_run': OLD_SOURCE_RUN,
        'old_frozen_git_sha': OLD_FROZEN_GIT_SHA,
        'baseline_rule': '旧 oof/predictions joint_rerank 150 列 scores stable 降序取前 100；不读旧 order/TREC',
        'entries': HISTORICAL_FROZEN,
        'swap_cancellation_gain': SWAP_CANCELLATION_GAIN,
    }
    oof_table = [control_row] + oof_rows + historical_rows

    selected = sel.get('selected') if sel else None
    dev_section: dict[str, Any]
    if sel is not None and (sel.get('stop') or selected is None):
        dev_section = {
            'evaluated': False, 'selected': None,
            'reason': '无方法通过门槛，按计划停止且不评 Dev', 'rows': [],
        }
    elif not isinstance(dev_eval, Mapping):
        dev_section = {
            'evaluated': False, 'selected': selected,
            'reason': 'Dev 尚未独立评测或缺少 audit/dev_eval.json', 'rows': [],
        }
    else:
        dev_methods = dev_eval.get('methods', {}) if isinstance(dev_eval.get('methods'), Mapping) else {}
        comp = dev_eval.get('comparison', {}) if isinstance(dev_eval.get('comparison'), Mapping) else {}
        dev_rows = []
        for m in [CONTROL_ID, selected]:
            rec = dev_methods.get(m) if isinstance(dev_methods.get(m), Mapping) else {}
            metrics = rec.get('metrics', {}) if isinstance(rec.get('metrics'), Mapping) else {}
            row = {
                'method_id': m,
                'method_name': CONTROL_NAME_ZH if m == CONTROL_ID else names.get(m, METHOD_NAMES_ZH.get(m, m)),
                'ndcg10': metrics.get('ndcg10'),
                'mrr100': metrics.get('mrr100'),
                'recip_rank': metrics.get('recip_rank'),
                'top1_hit': metrics.get('top1_hit'),
                'recall100': metrics.get('recall100'),
                'turns': metrics.get('turns'),
            }
            if m == selected:
                top1 = comp.get('top1', {})
                row['top1_corrected'] = top1.get('corrected')
                row['top1_misranked'] = top1.get('misranked')
                row['top1_corrected_first'] = top1.get('corrected_first_turn')
                row['top1_misranked_first'] = top1.get('misranked_first_turn')
            dev_rows.append(row)
        key = f'{CONTROL_ID}__vs__{selected}'
        dev_boot = ((dev_eval.get('bootstrap') or {}).get('pairs') or {}).get(key)
        dev_perm = ((dev_eval.get('permutation_holm') or {}).get('pairs') or {}).get(key)
        dev_section = {
            'evaluated': True,
            'selected': selected,
            'rows': dev_rows,
            'per_domain': comp.get('per_domain'),
            'per_domain_improved': comp.get('per_domain_improved'),
            'per_domain_degraded': comp.get('per_domain_degraded'),
            'groups': {
                'control': (dev_methods.get(CONTROL_ID) or {}).get('groups'),
                'selected': (dev_methods.get(selected) or {}).get('groups'),
                'delta': comp.get('groups_delta'),
            },
            'gain_decomposition': comp.get('gain_decomposition'),
            'positive_transitions': comp.get('positive_transitions'),
            'top1': comp.get('top1'),
            'delta': comp.get('delta'),
            'delta_points': comp.get('delta_points'),
            'bootstrap_ci95': dev_boot.get('ci95') if isinstance(dev_boot, Mapping) else None,
            'bootstrap_point': dev_boot.get('point') if isinstance(dev_boot, Mapping) else None,
            'permutation_p': dev_perm.get('p_value') if isinstance(dev_perm, Mapping) else None,
            'permutation_holm_p': dev_perm.get('holm_adjusted_p') if isinstance(dev_perm, Mapping) else None,
            'recall100_consistency': dev_eval.get('recall100_consistency'),
            'recall100_assertion': dev_eval.get('recall100_assertion'),
            'independent_check': dev_eval.get('independent_check'),
            'seal_verification': dev_eval.get('seal_verification'),
            'label_opened_utc': dev_eval.get('label_opened_utc'),
            'sealed_at': dev_eval.get('sealed_at'),
            'sealed_sha256': dev_eval.get('sealed_sha256'),
            'expected': dev_eval.get('expected'),
            'note': 'Dev 仅对预选方法与对照做一次主比较；公开 Dev 已探索，不能宣称盲测。',
        }

    # 描述性消融/方法间比较（仅描述，不作选择依据）
    def _oof_for(m: str) -> float | None:
        r = next((x for x in oof_rows if x.get('method_id') == m), None)
        return r.get('oof_ndcg10') if r and r.get('complete') else None

    descriptive_groups = [
        ('文本单项（四个视角）', ['query_only', 'current_chunk', 'author_prompt', 'qwen_check']),
        ('多视角证据融合', ['evidence_mean']),
        ('损失改动', ['discount_pair', 'first_hit']),
        ('难负例微调（百篇 vs 仅头部）', ['hard_negative', 'hard_negative_head']),
        ('联合证据重排', ['joint_evidence']),
    ]
    descriptive = []
    for label, mids in descriptive_groups:
        for m in mids:
            val = _oof_for(m)
            row = next((x for x in oof_rows if x.get('method_id') == m), {})
            descriptive.append({
                'group': label,
                'method_id': m,
                'method_name': row.get('method_name', METHOD_NAMES_ZH.get(m, m)),
                'status': row.get('status'),
                'oof_ndcg10': val,
                'delta_vs_control_points': row.get('delta_vs_control_points'),
            })
    singles = [_oof_for(m) for m in ('query_only', 'current_chunk', 'author_prompt', 'qwen_check')]
    mean_single = float(np.mean(singles)) if all(v is not None for v in singles) else None
    extra_desc = []
    for label, a, b in [
        ('evidence_mean - 四个单项均值', _oof_for('evidence_mean'), mean_single),
        ('hard_negative_head - hard_negative（隔离第 31-100 名参与）', _oof_for('hard_negative_head'), _oof_for('hard_negative')),
        ('joint_evidence - hard_negative', _oof_for('joint_evidence'), _oof_for('hard_negative')),
        ('joint_evidence - evidence_mean', _oof_for('joint_evidence'), _oof_for('evidence_mean')),
        ('joint_evidence - discount_pair', _oof_for('joint_evidence'), _oof_for('discount_pair')),
    ]:
        extra_desc.append({
            'comparison': label, 'left': a, 'right': b,
            'delta_points': (100.0 * (a - b)) if a is not None and b is not None else None,
        })
    descriptive_section = {
        'groups': descriptive,
        'mean_of_four_single_views_oof_ndcg10': mean_single,
        'extra_descriptive': extra_desc,
        'note': '仅作描述性方法间比较，不作选择依据；不用于选择、门槛、配权重或补估计；单项/多视角/微调/联合不构成纯因果归因。',
    }

    # 失败记录
    failures_out: list[dict] = []
    seen_fail: set[tuple] = set()

    def _add_failure(item: dict) -> None:
        key = (str(item.get('method_id')), str(item.get('stage')), str(item.get('reason')))
        if key not in seen_fail:
            seen_fail.add(key)
            failures_out.append(item)

    for f in failures or []:
        _add_failure(_normalize_failure(f))
    for row in oof_rows:
        if not row.get('complete'):
            _add_failure({
                'method_id': row['method_id'], 'stage': 'oof',
                'reason': row.get('failure_reason') or row.get('status'),
                'impact': '该组不参与选择；禁止补估计值',
                'completed': row.get('completed_folds'),
                'resume_from': '检查缺失折/域产物或失败日志后重跑该独立任务',
            })
    for ev in ledger:
        status = str(ev.get('status', 'ok')).lower()
        if status not in ('ok', 'success', 'complete', 'completed', 'skipped'):
            _add_failure({
                'method_id': ev.get('method_id', ev.get('method')),
                'stage': ev.get('stage'),
                'reason': f"status={ev.get('status')} {ev.get('note', '')}".strip(),
                'impact': '对应任务失败，依赖该任务的下游方法不可用',
                'completed': None,
                'resume_from': f'root={root} ledger 事件',
            })

    audit_section = _build_leakage_audit(root, cfg, sel, dev_eval, audit, manifest)
    remaining: list[str] = []
    incomplete_names = [f"{r['method_name']}({r['method_id']}): {r['status']}"
                        for r in oof_rows if not r.get('complete')]
    remaining.extend(incomplete_names)
    if sel is not None and (sel.get('stop') or selected is None):
        remaining.append('无方法通过门槛，按计划停止，未评 Dev。')
    elif selected and not dev_section.get('evaluated'):
        remaining.append('入选方法 Dev 尚未完成独立评测/封存。')
    for u in audit_section['unverified_items']:
        remaining.append(f"未验证项：{u['item']} - {u.get('detail')}")
    if not sel:
        remaining.append('选择记录未运行或缺失（需运行 select）。')

    limitations = [
        '公开 Dev 已被探索；本轮仅对预选方法与对照做一次主比较，属探索性复核，不能宣称盲测。',
        '选择后的最高 OOF 存在乐观偏差；选择规则仅按预设门槛、前向次数、耗时与表格顺序执行。',
        '旧冻结含交换结果与无交换对照分列，取消交换增益单独列示，不与本轮方法增益合并。',
        '部分方法为单种子/共享组件，方法间描述性差值不代表纯因果归因。',
        '数据、权重、索引、模型输出与逐轮文件仅保存在自有服务器；未使用商业 API、远程推理或云端缓存。',
    ]
    root_disp = str(root)
    cfg_disp = cfg.get('_config_path') or 'configs/top100_ranking.json'
    src_disp = cfg.get('_source_root') or 'SOURCE_ROOT'
    selected_disp = selected or '<selected>'
    reproduction_commands = [
        'python3 -m pytest tests/test_top100_eval.py',
        f'python3 src/evaluation/top100_eval.py --root {root_disp} --config {cfg_disp} --source-root {src_disp} --split train --stage evaluate',
        f'python3 src/evaluation/top100_eval.py --root {root_disp} --config {cfg_disp} --source-root {src_disp} --split train --stage select',
        f'python3 src/evaluation/top100_eval.py --root {root_disp} --config {cfg_disp} --split dev --stage seal --methods {CONTROL_ID} {selected_disp}',
        f'python3 src/evaluation/top100_eval.py --root {root_disp} --config {cfg_disp} --source-root {src_disp} --split dev --stage evaluate --methods {CONTROL_ID} {selected_disp}',
        f'python3 src/evaluation/top100_eval.py --root {root_disp} --config {cfg_disp} --stage report',
    ]

    report = {
        'schema': REPORT_SCHEMA,
        'generated_utc': utc_now(),
        'root': root_disp,
        'config_sha': config_sha_for(cfg),
        'git_sha': manifest.get('git_sha') if isinstance(manifest, Mapping) else None,
        'historical_source': historical_source,
        'oof_table': oof_table,
        'control': control_row,
        'methods': oof_rows,
        'historical_rows': historical_rows,
        'selection': sel if sel is not None else {'present': False, 'note': '未运行选择或缺少选择记录'},
        'selected': selected,
        'dev': dev_section,
        'descriptive_comparisons': descriptive_section,
        'ablation_descriptive': descriptive_section,
        'costs': cost_summary,
        'leakage_audit': audit_section,
        'failures': failures_out,
        'limitations': limitations,
        'public_dev_explored_limitation': '公开 Dev 已多次探索；结果不作为换方法、调参或追加实验依据。',
        'remaining': remaining,
        'unverified_items': audit_section['unverified_items'],
        'reproduction_commands': reproduction_commands,
    }
    atomic_json(root / 'reports/report.json', report)
    md = _render_markdown(report, cfg)
    atomic_write_bytes(root / 'reports/report.md', md.encode('utf-8'))
    return report


def _render_markdown(report: dict, cfg: dict) -> str:
    L: list[str] = []
    L.append('# 百篇候选重排十组实验：本地独立评测报告\n')
    L.append(f"- 生成时间（UTC）：{report['generated_utc']}")
    L.append(f"- 运行根：`{report['root']}`")
    L.append(f"- 配置 SHA：`{report['config_sha']}`；Git SHA：`{report.get('git_sha')}`")
    sel = report.get('selection') or {}
    L.append(f"- 固定规则选择结果：`{report.get('selected')}`；停止={sel.get('stop')}；评 Dev={sel.get('evaluate_dev')}\n")

    hs = report['historical_source']
    L.append('## 1. 旧对照来源（只作历史/来源展示，不参与选择）\n')
    L.append(f"- 旧运行目录：`{hs['old_run']}`；旧冻结提交：`{hs['old_frozen_git_sha']}`")
    L.append(f"- 基线恢复规则：{hs['baseline_rule']}")
    L.append('\n| 来源 | Train OOF | 公开 Dev | 说明 |')
    L.append('|---|---:|---:|---|')
    for key in ('with_swap', 'no_swap'):
        h = hs['entries'][key]
        L.append(f"| {h['label']} | {_fmt(h['train_oof'])} | {_fmt(h['dev'])} | 历史冻结，{'含交换' if key == 'with_swap' else '无交换对照'} |")
    g = hs['swap_cancellation_gain']
    L.append(f"\n**取消交换增益（单独列示）：** Train OOF {_fmt_signed(g['train_oof'])}，公开 Dev {_fmt_signed(g['dev'])}。{g['note']}\n")

    L.append('## 2. 十组 Train OOF 主表（对照 + 十组 + 历史冻结）\n')
    L.append('| 方法（键） | 状态 | 完成折数 | 样本数 | OOF nDCG@10 | 相对对照(百分点) | 逐折方向 | 95% CI | Holm p | 大模型新增评分对数 | 大模型评分任务累计秒数 | 显存(MB) | 缓存命中 | 失败率 |')
    L.append('|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|')
    for row in report['oof_table']:
        if row['block'] == '历史冻结':
            L.append(f"| {row['method_name']}（历史） | {row['status']} | — | — | {_fmt(row['train_oof'])} | — | — | — | — | — | — | — | — | — |")
            continue
        name = f"{row['method_name']} (`{row['method_id']}`)"
        cost = row.get('cost') or {}
        fold_dirs = ''.join(row.get('fold_directions') or []) or '—'
        holm = row.get('holm_p')
        if isinstance(holm, dict):
            holm_s = _fmt(holm.get('holm_adjusted_p'), 4) + ('（占位）' if holm.get('placeholder') or not row.get('complete') else '')
        else:
            holm_s = '—'
        L.append(
            f"| {name} | {row['status']} | {row.get('completed_folds') if row.get('completed_folds') is not None else '—'} | "
            f"{row.get('samples') if row.get('samples') is not None else '—'} | {_fmt(row.get('oof_ndcg10'))} | "
            f"{_fmt_points(row.get('delta_vs_control_points'))} | {fold_dirs} | {_fmt_ci(row.get('ci95'))} | {holm_s} | "
            f"{cost.get('forward_pairs') if cost.get('forward_pairs') is not None else '—'} | "
            f"{_fmt(cost.get('inference_seconds'), 1)} | {_fmt(cost.get('peak_memory_mb'), 1)} | "
            f"{_fmt_rate(cost.get('cache_hit_rate'))} | {_fmt_rate(cost.get('failure_rate'))} |")
    L.append('\n说明：未完成/失败方法不补估计值，Holm p 按 p=1 占位并计入检验数；评分时间不含训练、轻量排序和融合，并行任务累计时间不同于墙钟耗时。成本优先调用方/账本实际值，缺失以 — 表示。\n')

    L.append('## 3. 选择记录（固定规则，禁止 Dev 反向选择）\n')
    if not sel or sel.get('present') is False:
        L.append(f"未运行选择或缺少记录：{sel.get('note') if isinstance(sel, dict) else ''}\n")
    else:
        rule = sel.get('rule', {})
        L.append('```json')
        L.append(json.dumps({
            'rule': rule,
            'eligible': sel.get('eligible'),
            'best_oof': sel.get('best_oof'),
            'near_tie': sel.get('near_tie'),
            'tie_break': sel.get('tie_break'),
            'selected': sel.get('selected'),
            'selected_name': sel.get('selected_name'),
            'stop': sel.get('stop'),
            'evaluate_dev': sel.get('evaluate_dev'),
            'final_dependencies': sel.get('final_dependencies'),
            'error': sel.get('error'),
            'notes': sel.get('notes'),
        }, ensure_ascii=False, indent=2))
        L.append('```\n')
        L.append('| 方法 | 完整 | 相对对照宏差 | 逐折差 | 正折数/总折数 | 门槛通过 | 大模型新增评分对数 | 大模型评分任务累计秒数 | 不合格原因 |')
        L.append('|---|---|---:|---|---:|---|---:|---:|---|')
        for m in METHOD_IDS:
            info = (sel.get('methods') or {}).get(m, {})
            fold_diffs = info.get('fold_diffs')
            fold_s = ', '.join(f'{d:+.6f}' for d in fold_diffs) if isinstance(fold_diffs, list) else '—'
            L.append(f"| {info.get('method_id', m)} | {info.get('complete')} | "
                     f"{_fmt_signed(info.get('macro_diff_vs_control'))} | {fold_s} | "
                     f"{info.get('positive_folds') if info.get('positive_folds') is not None else '—'}/{rule.get('n_folds')} | "
                     f"{info.get('gate_pass')} | {info.get('forward_pairs') if info.get('forward_pairs') is not None else '—'} | "
                     f"{_fmt(info.get('inference_seconds'), 1)} | {info.get('ineligible_reason') or info.get('failure_reason') or '—'} |")
        L.append('')

    L.append('## 4. 公开 Dev 主比较（仅 direct_fusion 与 selected）\n')
    dev = report.get('dev') or {}
    if not dev.get('evaluated'):
        L.append(f"Dev 未评测：{dev.get('reason')}\n")
    else:
        L.append(f"- 入选方法：`{dev['selected']}`；封存时间：{dev.get('sealed_at')}；标签开放时间：{dev.get('label_opened_utc')}")
        L.append(f"- sealed_sha256：`{dev.get('sealed_sha256')}`")
        L.append('\n| 方法 | nDCG@10 | MRR@100 | Hit@1 | Recall@100 | 修正第一 | 误降第一 |')
        L.append('|---|---:|---:|---:|---:|---:|---:|')
        for row in dev.get('rows', []):
            L.append(f"| {row['method_name']} (`{row['method_id']}`) | {_fmt(row.get('ndcg10'))} | "
                     f"{_fmt(row.get('mrr100'))} | {_fmt(row.get('top1_hit'))} | {_fmt(row.get('recall100'))} | "
                     f"{row.get('top1_corrected', '—')} | {row.get('top1_misranked', '—')} |")
        gd = dev.get('gain_decomposition') or {}
        L.append('\n### 4.1 总增益分解（ΔnDCG = ΔU10 + 内部排序损失减少）\n')
        L.append(f"- ΔnDCG@10：{_fmt_signed(gd.get('delta_ndcg10'))}（{_fmt_points((gd.get('delta_ndcg10') or 0) * 100)} 百分点）")
        L.append(f"- ΔU10（前十可达上限变化）：{_fmt_signed(gd.get('delta_u10'))}")
        L.append(f"- within10_gap 变化（新-旧）：{_fmt_signed(gd.get('delta_within10_gap'))}；内部损失减少（旧-新）：{_fmt_signed(gd.get('within10_gap_reduction'))}")
        L.append(f"- 恒等式校验：ΔU10 + gap 减少 = {_fmt_signed(gd.get('delta_ndcg10_check_u10_plus_gap_reduction'))}；残差 = {_fmt_signed(gd.get('identity_residual'))}")
        ent = gd.get('entered_top10_from') or {}
        lef = gd.get('left_top10_to') or {}
        L.append(f"- 正例进入前十：total={gd.get('entered_top10_total')}（来自 11-30：{ent.get('11-30', 0)}，31-100：{ent.get('31-100', 0)}，其他：{ent.get('other', 0)}）")
        L.append(f"- 正例掉出前十：total={gd.get('left_top10_total')}（掉至 11-30：{lef.get('11-30', 0)}，31-100：{lef.get('31-100', 0)}，其他：{lef.get('other', 0)}）")
        L.append(f"- 首位修正：{dev.get('top1', {}).get('corrected')}；首位误降：{dev.get('top1', {}).get('misranked')}（首轮 {dev.get('top1', {}).get('corrected_first_turn')}/{dev.get('top1', {}).get('misranked_first_turn')}）\n")

        L.append('### 4.2 分域结果（改善/退化均保留）\n')
        L.append('| 域 | 对照 nDCG | 入选 nDCG | ΔnDCG(百分点) | ΔU10 | gap 减少 | 升入 11-30/31-100 | 掉出 11-30/31-100 | 修正/误降第一 | 状态 |')
        L.append('|---|---:|---:|---:|---:|---:|---|---|---|---|')
        for d, row in (dev.get('per_domain') or {}).items():
            ent_d = row.get('entered_top10_from') or {}
            lef_d = row.get('left_top10_to') or {}
            L.append(f"| {d} | {_fmt(row.get('old_ndcg10'), 4)} | {_fmt(row.get('new_ndcg10'), 4)} | "
                     f"{_fmt_points(row.get('delta_ndcg10_points'))} | {_fmt_signed(row.get('delta_u10'))} | "
                     f"{_fmt_signed(row.get('within10_gap_reduction'))} | "
                     f"{ent_d.get('11-30', 0)}/{ent_d.get('31-100', 0)} | {lef_d.get('11-30', 0)}/{lef_d.get('31-100', 0)} | "
                     f"{row.get('top1_corrected')}/{row.get('top1_misranked')} | {row.get('status')} |")
        L.append('')

        L.append('### 4.3 分组（首轮/追问、单正例/多正例）\n')
        L.append('| 分组 | 对照 nDCG | 入选 nDCG | ΔnDCG | 对照 Recall@100 | 入选 Recall@100 | 对照 Hit@1 | 入选 Hit@1 |')
        L.append('|---|---:|---:|---:|---:|---:|---:|---:|')
        for gname, gdrow in (dev.get('groups', {}).get('delta') or {}).items():
            L.append(f"| {gname} | {_fmt(gdrow.get('old_ndcg10'))} | {_fmt(gdrow.get('new_ndcg10'))} | "
                     f"{_fmt_signed(gdrow.get('delta_ndcg10'))} | {_fmt(gdrow.get('old_recall100'))} | "
                     f"{_fmt(gdrow.get('new_recall100'))} | {_fmt(gdrow.get('old_top1_hit'))} | {_fmt(gdrow.get('new_top1_hit'))} |")
        L.append('')

        L.append('### 4.4 配对统计与独立复算\n')
        L.append(f"- 对话级配对 bootstrap 95% CI（ΔnDCG@10）：{_fmt_ci(dev.get('bootstrap_ci95'))}；点估计 {_fmt_signed(dev.get('bootstrap_point'))}")
        L.append(f"- 对话级配对置换 p={_fmt(dev.get('permutation_p'), 6)}，Holm 调整 p={_fmt(dev.get('permutation_holm_p'), 6)}")
        rcheck = dev.get('recall100_assertion') or {}
        L.append(f"- Recall@100 逐轮一致性断言：passed={rcheck.get('passed')}，容差={rcheck.get('tolerance')}，检查轮次={rcheck.get('checked_turns')}")
        ic = dev.get('independent_check') or {}
        L.append(f"- 独立复算：metric_source={ic.get('metric_source')}，tolerance={ic.get('tolerance')}，passed={ic.get('passed')}\n")

    L.append('## 5. 消融 / 方法间描述性比较（仅描述，不作选择依据）\n')
    desc = report.get('descriptive_comparisons') or {}
    L.append('| 组别 | 方法（键） | 状态 | OOF nDCG@10 | 相对对照(百分点) |')
    L.append('|---|---|---|---:|---:|')
    for row in desc.get('groups', []):
        L.append(f"| {row['group']} | {row['method_name']} (`{row['method_id']}`) | {row['status']} | "
                 f"{_fmt(row.get('oof_ndcg10'))} | {_fmt_points(row.get('delta_vs_control_points'))} |")
    L.append('')
    for row in desc.get('extra_descriptive', []):
        L.append(f"- {row['comparison']}：{_fmt_signed(row.get('left'))} - {_fmt_signed(row.get('right'))} = "
                 f"{_fmt_points(row.get('delta_points'))} 百分点")
    L.append(f"\n{desc.get('note', '')}\n")

    L.append('## 6. 防泄漏与封存审计\n')
    aud = report.get('leakage_audit') or {}
    L.append(f"- 预测/TREC 文件计数：{aud.get('file_count')}；已验证项：{aud.get('verified_count')}；未验证项：{len(aud.get('unverified_items', []))}")
    L.append('\n| 审计项 | 状态 | 详情 |')
    L.append('|---|---|---|')
    for item in aud.get('items', []):
        L.append(f"| {item.get('item')} | {item.get('status')} | {str(item.get('detail', '')).replace('|', '/')} |")
    if aud.get('unverified_items'):
        L.append('\n**未验证项（单列，不写成通过）：**')
        for u in aud['unverified_items']:
            L.append(f"- `{u['item']}`：{u.get('detail')}")
    if aud.get('failed_items'):
        L.append('\n**失败项：**')
        for u in aud['failed_items']:
            L.append(f"- `{u['item']}`：{u.get('detail')}")
    L.append('')

    L.append('## 7. 成本与资源\n')
    L.append('```json')
    L.append(json.dumps(report.get('costs', {}), ensure_ascii=False, indent=2))
    L.append('```\n')

    L.append('## 8. 失败记录\n')
    if not report.get('failures'):
        L.append('无已记录失败。\n')
    else:
        L.append('| 方法 | 阶段 | 原因 | 影响 | 已完成 | 恢复位置 |')
        L.append('|---|---|---|---|---|---|')
        for f in report['failures']:
            L.append(f"| {f.get('method_id') or '—'} | {f.get('stage') or '—'} | {str(f.get('reason')).replace('|', '/')} | "
                     f"{f.get('impact') or '—'} | {f.get('completed') if f.get('completed') is not None else '—'} | {f.get('resume_from') or '—'} |")
        L.append('')

    L.append('## 9. 公开 Dev 已探索限制、未完成事项与复现\n')
    L.append('**限制：**')
    for item in report.get('limitations', []):
        L.append(f'- {item}')
    L.append('\n**未完成/未验证事项：**')
    if not report.get('remaining'):
        L.append('- 无')
    else:
        for item in report['remaining']:
            L.append(f'- {item}')
    L.append('\n**复现命令：**\n```bash')
    L.extend(report.get('reproduction_commands', []))
    L.append('```\n')
    return '\n'.join(L)


# --------------------------------------------------------------------------- CLI

def _parse_methods_arg(raw: Any) -> list[str] | None:
    if raw is None:
        return None
    tokens: list[str] = []
    if isinstance(raw, str):
        raw_items = [raw]
    else:
        raw_items = list(raw)
    for item in raw_items:
        for part in str(item).replace(',', ' ').split():
            if part:
                tokens.append(part)
    return tokens or None


def _available_oof_methods(root: Path, cfg: dict, candidates: Sequence[str]) -> list[str]:
    domains = _cfg_domains(cfg)
    out = []
    for m in candidates:
        if all((root / 'oof' / m / f'{d}.npz').is_file() for d in domains):
            out.append(m)
    return out


def _strip_eval_for_disk(result: Mapping[str, Any]) -> dict:
    out = dict(result)
    methods = {}
    for m, rec in (result.get('methods') or {}).items():
        methods[m] = {k: v for k, v in rec.items() if k != 'per_turn'}
    out['methods'] = methods
    ctrl = result.get('control')
    if isinstance(ctrl, Mapping):
        out['control'] = {k: v for k, v in ctrl.items() if k != 'per_turn'}
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='百篇候选重排十组实验：独立评测/选择/封存/报告')
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=None)
    parser.add_argument('--source-root', type=Path, default=None)
    parser.add_argument('--split', default='dev', choices=['train', 'dev'])
    parser.add_argument('--stage', default='evaluate', choices=['seal', 'evaluate', 'select', 'report'])
    parser.add_argument('--methods', nargs='+', default=None,
                        help='方法列表，空格或逗号分隔；Dev 仅允许 direct_fusion 与 selected')
    parser.add_argument('--bootstrap-repeats', type=int, default=10000)
    parser.add_argument('--permutation-repeats', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--skip-pytrec', action='store_true', help='仅用纯 Python 复算（合成测试/无 pytrec_eval）')
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.config is not None:
        cfg = load_config(args.config)
    else:
        cfg = load_config()
    if args.source_root is not None:
        cfg['_source_root'] = str(args.source_root)
    root = Path(args.root)
    methods_arg = _parse_methods_arg(args.methods)
    use_pytrec: Any = False if args.skip_pytrec else 'auto'

    if args.stage == 'seal':
        if methods_arg is None:
            if args.split == 'dev':
                sel = _selected_from_root(root)
                if sel is None:
                    raise FileNotFoundError('缺少选择记录，无法确定 Dev 封存方法（请运行 select 或传 --methods）')
                if sel.get('selected') is None or sel.get('stop'):
                    print(json.dumps({'stage': 'seal', 'sealed': False,
                                      'reason': '无方法通过门槛，不封存/不评 Dev'}, ensure_ascii=False))
                    return 0
                methods_arg = [CONTROL_ID, str(sel['selected'])]
            else:
                methods_arg = [CONTROL_ID] + list(METHOD_IDS)
        seal = seal_predictions(root, cfg, methods_arg, domains=cfg['domains'], split=args.split)
        print(json.dumps({
            'stage': 'seal', 'split': args.split, 'sealed': True,
            'methods': seal.get('methods'), 'files': sum(len(v) for v in seal.get('files', {}).values()),
            'seal_path': str(_sealed_path(root, args.split)), 'created_utc': seal.get('created_utc'),
        }, ensure_ascii=False))
        return 0

    if args.stage == 'select':
        records = build_oof_records(root, cfg, source_root=args.source_root, use_pytrec=use_pytrec)
        selection = select_method(records, cfg)
        atomic_json(root / 'oof/selection.json', selection)
        atomic_json(root / 'audit/oof_selection.json', selection)
        atomic_json(root / 'audit/oof_records.json', records)
        print(json.dumps({
            'stage': 'select', 'selected': selection.get('selected'),
            'selected_method': selection.get('selected_method'),
            'eligible': selection.get('eligible'), 'stop': selection.get('stop'),
            'evaluate_dev': selection.get('evaluate_dev'),
            'tie_break': (selection.get('tie_break') or {}).get('criterion'),
            'error': selection.get('error'),
        }, ensure_ascii=False))
        return 0

    if args.stage == 'evaluate' and args.split == 'train':
        if methods_arg is None:
            requested = _available_oof_methods(root, cfg, [CONTROL_ID] + list(METHOD_IDS))
            if not requested:
                requested = [CONTROL_ID]
        else:
            requested = methods_arg
        if CONTROL_ID not in requested and source_root_missing(args.source_root):
            requested = [CONTROL_ID] + requested
        result = evaluate_orders(root, 'train', cfg, requested,
                                 source_root=args.source_root, use_pytrec=use_pytrec)
        atomic_json(root / 'audit/oof_eval.json', _strip_eval_for_disk(result))
        per_turn = {m: result['methods'][m]['per_turn'] for m in result['methods']}
        atomic_json(root / 'audit/oof_per_turn.json', per_turn)
        combined = {m: result['methods'][m] for m in result['methods']}
        if CONTROL_ID not in combined:
            combined[CONTROL_ID] = result['control']
        usable = {m for m, rec in combined.items() if _record_usable(rec)}
        pairs_available = [(CONTROL_ID, m) for m in METHOD_IDS
                           if m in combined and m in usable and CONTROL_ID in usable]
        boot = (paired_bootstrap(combined, pairs_available, 'train', cfg,
                                 repeats=args.bootstrap_repeats, seed=args.seed)
                if pairs_available else None)
        perm = paired_permutation_holm(
            combined, pairs_available, 'train', cfg,
            repeats=args.permutation_repeats, seed=args.seed,
            all_pairs=[(CONTROL_ID, m) for m in METHOD_IDS],
            completed_methods=usable)
        atomic_json(root / 'audit/oof_stats.json', {
            'schema': 'top100-oof-stats-v1',
            'bootstrap': boot,
            'permutation_holm': perm,
        })
        print(json.dumps({
            'stage': 'evaluate', 'split': 'train', 'methods': result['methods_order'],
            'oof_ndcg10': {m: result['methods'][m]['metrics']['ndcg10'] for m in result['methods']},
            'output': str(root / 'audit/oof_eval.json'),
        }, ensure_ascii=False))
        return 0

    if args.stage == 'evaluate' and args.split == 'dev':
        sel = _selected_from_root(root)
        if methods_arg is not None:
            method_list = methods_arg
            if sel is not None and sel.get('selected') is not None and sel.get('selected') not in method_list:
                raise ValueError(
                    f'--methods {method_list} 与选择记录 selected={sel.get("selected")} 不一致；禁止根据 Dev 换方法')
        else:
            if sel is None:
                raise FileNotFoundError('缺少 oof/selection.json；Dev 评测前必须先完成 select')
            if sel.get('selected') is None or sel.get('stop'):
                print(json.dumps({'stage': 'evaluate', 'split': 'dev', 'dev_evaluated': False,
                                  'selected': None,
                                  'reason': '无方法通过门槛，按计划停止且不评 Dev'}, ensure_ascii=False))
                return 0
            method_list = [CONTROL_ID, str(sel['selected'])]
        result = evaluate_dev(root, cfg, method_list, source_root=args.source_root,
                              bootstrap_repeats=args.bootstrap_repeats,
                              permutation_repeats=args.permutation_repeats,
                              seed=args.seed, selection=sel,
                              use_pytrec=use_pytrec, write=True)
        print(json.dumps({
            'stage': 'evaluate', 'split': 'dev', 'methods': result['methods_order'],
            'selected': result['selected'],
            'ndcg10': {m: result['methods'][m]['metrics']['ndcg10'] for m in result['methods']},
            'recall100_ok': result['recall100_consistency']['passed'],
            'label_opened_utc': result['label_opened_utc'],
            'output': str(root / 'audit/independent_eval.json'),
        }, ensure_ascii=False))
        return 0

    if args.stage == 'report':
        report = write_report(root, cfg)
        print(json.dumps({
            'stage': 'report', 'selected': report.get('selected'),
            'dev_evaluated': (report.get('dev') or {}).get('evaluated'),
            'report_json': str(root / 'reports/report.json'),
            'report_md': str(root / 'reports/report.md'),
        }, ensure_ascii=False))
        return 0

    parser.error(f'未知组合: stage={args.stage} split={args.split}')
    return 2


def source_root_missing(source_root: Any) -> bool:
    return source_root is None


if __name__ == '__main__':
    raise SystemExit(main())
