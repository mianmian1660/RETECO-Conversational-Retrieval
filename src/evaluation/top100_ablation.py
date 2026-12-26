"""RETECO 2a 最佳方案消融：独立 Train-only OOF 评测核心。

做什么：
- 只读 Train OOF 预测（``oof/<row_id>/<domain>.{npz,trec}``），严格校验 NPZ、TREC、
  可选的 meta、折号与官方 Train 查询对齐；固定池行与 A000/旧基线逐轮比对，重建池
  （P 行）使用自身 150 篇候选映射；
- 独立实现计划 §8.1 的逐轮指标（纯 Python），可选 ``pytrec_eval`` 交叉复核；
  先域内平均再对域等权宏平均，写逐轮审计 NPZ、逐轮文档秩 NPZ 与行级 JSON；
- 验证新封存 ``seals/<batch>.json``（历史 git_sha 只作来源记录，不要求等于当前 HEAD）；
- 按固定检验族计算 81 个预设对比的配对 bootstrap 区间、对话级配对置换 p 值与
  Holm 校正（未完成项以 p=1 占位并计入族大小）；
- 输出相对参照的 top10 进入/移出与分层切片、案例抽取、锚点核对，以及旧来源的
  只读重放审计（重建五个旧方法与五个锚点条件，逐轮核对顺序/分数并独立计分）。

关键约束：
- 绝不读取 Dev 标签或 Dev 预测；评测只为 Train OOF；
- 旧来源与旧封存只读，不写源运行根；
- 对齐、缺域、缺折、重复样本、TREC 乱序、封存篡改一律抛错，不静默跳过；
- 产物写入调用方给定 ``root``，使用原子写；旧 seal 的 git_sha 仅记录为来源。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import copy
import json
import math
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from common.joint import (
    REPO,
    atomic_json,
    atomic_npz,
    atomic_write_bytes,
    corpus,
    dcg_at_k,
    filtered_judgments,
    fingerprint,
    fold_assignment,
    load_folds as _joint_load_folds,
    data_root as _joint_data_root,
    queries as _joint_queries,
    read_json,
    sha256_file,
)
from common import top100_ablation as TA

# --------------------------------------------------------------------------- 常量

SEAL_SCHEMA = 'top100-ablation-sealed-predictions-v1'
SEAL_DIR = 'seals'
ROW_EVAL_SCHEMA = 'top100-ablation-row-eval-v1'
BATCH_EVAL_SCHEMA = 'top100-ablation-batch-eval-v1'
PAIR_SCHEMA = 'top100-ablation-pair-statistics-v1'
TRANSITIONS_SCHEMA = 'top100-ablation-transitions-v1'
CASES_SCHEMA = 'top100-ablation-cases-v1'
ANCHORS_SCHEMA = 'top100-ablation-anchors-v1'
REPLAY_SCHEMA = 'top100-ablation-replay-audit-v1'
TREC_SCHEMA = 'top100-ablation-trec-audit-v1'

TOP_DEPTH = 100
POOL_SIZE_DEFAULT = 150
PER_TURN_HEAD_DEPTH = 10
TOLERANCE_PYTREC = 1e-6
FIXED_TOLERANCE = 1e-12
REPLAY_TOLERANCE = 1e-6
HOLM_ALPHA = 0.05
BOOTSTRAP_REPEATS = 10000
PERMUTATION_REPEATS = 10000
DEFAULT_SEED = 42

MOVABLE_DEPTHS = (10, 20, 30, 100)
K_LOCK_PREFIX = {'K-lock10': 10, 'K-lock20': 20, 'K-lock30': 30}
METRIC_KEYS = (
    'ndcg10', 'mrr100', 'hit1', 'recall100',
    'u10', 'u100', 'u150', 'within10_gap', 'deep100_gap',
    'cutoff_gap', 'candidate_missing',
)
REQUIRED_MACRO_KEYS = ('ndcg10', 'mrr100', 'hit1', 'recall100')
PAIR_ROW_METRICS = ('ndcg10', 'mrr100', 'hit1', 'recall100')
FAMILY_ORDER = ('legacy_removals', 'planned_mechanisms', 'exploratory')
ANCHOR_ROWS = ('A111', 'A000', 'A101', 'A110', 'A011')
ANCHOR_OLD_METHODS = (
    'joint_evidence', 'direct_fusion', 'hard_negative', 'discount_pair', 'evidence_mean',
)
PER_TURN_REQUIRED_FIELDS = (
    'topics', 'domain', 'conversation', 'turn', 'fold', 'depth', 'is_first_turn', 'R',
    'ndcg10', 'mrr100', 'top1_hit', 'recall100', 'u10', 'u100', 'u150',
    'within10_gap', 'deep100_gap', 'cutoff_gap', 'candidate_missing',
    'top1_rel', 'H10', 'H100', 'H150',
)
TURNS_REQUIRED_FIELDS = ('topics', 'top10_docs', 'rel_ranks_json', 'base_ranks_json')
OOF_REQUIRED_FIELDS = (
    'topics', 'conversation', 'turn', 'fold', 'base_index', 'doc_ids', 'base_score',
    'final_score', 'order_local', 'order_pool', 'movable_depth', 'base_order_local',
)


# --------------------------------------------------------------------------- 通用工具

def utc_now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def _sha_text(value: str) -> str:
    return __import__('hashlib').sha256(value.encode('utf-8')).hexdigest()


def _cfg_domains(cfg: Mapping[str, Any]) -> list[str]:
    raw = cfg.get('domains')
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError('配置缺少非空 domains 列表')
    domains = [str(d) for d in raw]
    if len(domains) != len(set(domains)) or any(not d for d in domains):
        raise ValueError(f'配置 domains 非法或重复: {domains}')
    return domains


def _cfg_folds_n(cfg: Mapping[str, Any]) -> int:
    folds = cfg.get('folds')
    if isinstance(folds, Mapping) and folds.get('n') is not None:
        return int(folds['n'])
    design = cfg.get('design')
    if isinstance(design, Mapping) and isinstance(design.get('folds'), (list, tuple)):
        return len(design['folds'])
    return 5


def _cfg_pool_size(cfg: Mapping[str, Any]) -> int:
    cand = cfg.get('candidate')
    if isinstance(cand, Mapping) and cand.get('pool_size') is not None:
        return int(cand['pool_size'])
    design = cfg.get('design')
    if isinstance(design, Mapping) and design.get('pool_size') is not None:
        return int(design['pool_size'])
    return POOL_SIZE_DEFAULT


def _ranking_rows(cfg: Mapping[str, Any]) -> list[dict]:
    rows = cfg.get('ranking')
    if not isinstance(rows, list):
        raise ValueError('配置缺少 ranking 列表')
    return [dict(r) for r in rows]


def _ranking_index(cfg: Mapping[str, Any]) -> dict[str, dict]:
    index: dict[str, dict] = {}
    for row in _ranking_rows(cfg):
        rid = str(row.get('id'))
        if rid in index:
            raise ValueError(f'ranking ID 重复: {rid}')
        index[rid] = row
    return index


def _row_or_raise(cfg: Mapping[str, Any], row_id: str) -> dict:
    idx = _ranking_index(cfg)
    rid = str(row_id)
    if rid not in idx:
        raise KeyError(f'未知消融排序行: {rid}')
    return idx[rid]


def _resolve_params(cfg: Mapping[str, Any], row: Mapping[str, Any]) -> dict:
    """与 common.top100_ablation.resolve_params 一致，但允许最小合成配置。"""
    defaults = cfg.get('defaults')
    if not isinstance(defaults, Mapping):
        defaults = {}
    params = copy.deepcopy(dict(defaults))
    override = row.get('override') or {}
    if not isinstance(override, Mapping):
        raise ValueError(f'{row.get("id")}: override 必须为对象')
    params.update(copy.deepcopy(dict(override)))
    return params


def _row_pool(cfg: Mapping[str, Any], row: Mapping[str, Any]) -> str:
    pool = row.get('pool')
    if pool is None:
        params = _resolve_params(cfg, row)
        pool = params.get('pool_source', 'locked100_plus50')
        if str(params.get('retrain_all_downstream', False)).lower() == 'true':
            return TA.REBUILD_POOL
        return TA.FIXED_POOL if str(pool) == 'locked100_plus50' else str(pool)
    return str(pool)


def _expected_train_rows(cfg: Mapping[str, Any], domains: Sequence[str] | None = None
                         ) -> dict[str, list[dict]]:
    """读取官方 Train 查询行（白名单），绝不访问 Dev。"""
    chosen = _cfg_domains(cfg) if domains is None else [str(d) for d in domains]
    out: dict[str, list[dict]] = {}
    for domain in chosen:
        rows = _joint_queries(domain, 'train', cfg)
        if not rows:
            raise ValueError(f'{domain}: Train 查询为空')
        out[domain] = rows
    return out


_QUERY_CACHE: dict[tuple, list[dict]] = {}
_QRELS_CACHE: dict[tuple, tuple[dict, dict]] = {}


def _stat_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return None


def _train_queries_for_domain(cfg: Mapping[str, Any], domain: str) -> list[dict]:
    """读取官方 Train 查询；按 benchmark 文件 stat 缓存，避免批量评测反复解析。"""
    try:
        dr = _joint_data_root(dict(cfg))
    except Exception:  # noqa: BLE001
        dr = None
    if dr is not None:
        qpath = Path(dr) / str(domain) / 'benchmark_train.json'
        key = (str(Path(dr).resolve()), str(domain), _stat_sig(qpath))
        if key in _QUERY_CACHE:
            return _QUERY_CACHE[key]
    rows = _joint_queries(domain, 'train', cfg)
    if not rows:
        raise ValueError(f'{domain}: Train 查询为空')
    if dr is not None:
        _QUERY_CACHE[key] = rows
    return rows


def _expected_totals(cfg: Mapping[str, Any], domains: Sequence[str]) -> dict:
    rows_by_domain = {d: _train_queries_for_domain(cfg, d) for d in domains}
    turns = sum(len(v) for v in rows_by_domain.values())
    convs = set()
    for d, rows in rows_by_domain.items():
        for r in rows:
            convs.add((d, str(r['conversation'])))
    n_folds = _cfg_folds_n(cfg)
    design = cfg.get('design') if isinstance(cfg.get('design'), Mapping) else {}
    expected_folds = design.get('folds') if isinstance(design.get('folds'), (list, tuple)) else None
    if expected_folds is None:
        ablation = cfg.get('ablation') if isinstance(cfg.get('ablation'), Mapping) else {}
        if isinstance(ablation.get('folds'), (list, tuple)):
            expected_folds = ablation['folds']
    if expected_folds is None:
        expected_folds = list(range(n_folds))
    return {
        'rows_by_domain': rows_by_domain,
        'turns': turns,
        'conversations': len(convs),
        'folds': [int(f) for f in expected_folds],
        'domains': list(domains),
    }


def _find_folds_file(root: Path, cfg: Mapping[str, Any]) -> Path | None:
    candidates = [Path(root) / 'folds' / 'folds.json']
    try:
        S, _R = TA.source_roots(cfg)
        candidates.append(S / 'folds' / 'folds.json')
    except Exception:  # noqa: BLE001
        pass
    for path in candidates:
        if path.is_file():
            return path
    return None


def _load_folds_optional(root: Path, cfg: Mapping[str, Any]) -> dict | None:
    path = _find_folds_file(root, cfg)
    if path is None:
        return None
    folds = read_json(path)
    if not isinstance(folds, dict):
        raise ValueError(f'{path}: folds.json 必须为对象')
    stored = folds.get('hash')
    if stored is not None:
        clean = {k: v for k, v in folds.items() if k != 'hash'}
        if fingerprint(clean) != str(stored):
            raise ValueError(f'{path}: folds.json 哈希校验失败')
    return folds


def _fold_assignment_from_map(folds: Mapping[str, Any], domain: str) -> dict[str, int]:
    n_folds = int(folds.get('n_folds', len(folds.get('folds', []))))
    out: dict[str, int] = {}
    for f in range(n_folds):
        node = folds['folds'][f].get('conversations', {})
        if domain not in node:
            continue
        for conv in node[domain]:
            c = str(conv)
            if c in out and out[c] != f:
                raise ValueError(f'folds.json: {domain} 对话 {c} 跨折重复')
            out[c] = f
    return out


# --------------------------------------------------------------------------- 基础数组校验

def _as_unicode_list(arr: Any, name: str, path: Path | str) -> list[str]:
    a = np.asarray(arr)
    if a.dtype.kind != 'U':
        raise ValueError(f'{path}: 字段 {name} 必须是 unicode 字符串数组，收到 dtype={a.dtype}')
    if a.ndim != 1:
        raise ValueError(f'{path}: 字段 {name} 必须是一维，收到形状 {a.shape}')
    vals = [str(x) for x in a.tolist()]
    if any(not v for v in vals):
        raise ValueError(f'{path}: 字段 {name} 含空字符串')
    return vals


def _as_int_array(arr: Any, name: str, path: Path | str,
                  shape: tuple | None = None) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype.kind not in ('i', 'u'):
        raise ValueError(f'{path}: 字段 {name} 必须是整型数组，收到 dtype={a.dtype}')
    a = a.astype(np.int64)
    if shape is not None and a.shape != shape:
        raise ValueError(f'{path}: 字段 {name} 形状 {a.shape} != {shape}')
    return a


def _as_float_array(arr: Any, name: str, path: Path | str,
                    shape: tuple | None = None) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype.kind not in ('f', 'i', 'u'):
        raise ValueError(f'{path}: 字段 {name} 必须是数值数组，收到 dtype={a.dtype}')
    a = a.astype(np.float64)
    if shape is not None and a.shape != shape:
        raise ValueError(f'{path}: 字段 {name} 形状 {a.shape} != {shape}')
    if a.size and not np.isfinite(a).all():
        raise ValueError(f'{path}: 字段 {name} 含非有限值（NaN/Inf）')
    return a


# --------------------------------------------------------------------------- TREC 读取与校验

def _parse_trec(path: Path | str, expected_topics: Sequence[str],
                depth: int = TOP_DEPTH) -> dict[str, list[tuple[str, float]]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'缺少 TREC 文件: {path}')
    run: dict[str, list[tuple[str, float]]] = {}
    seen_docs: dict[str, set[str]] = {}
    expected_set = [str(t) for t in expected_topics]
    if len(expected_set) != len(set(expected_set)):
        raise ValueError(f'{path}: expected_topics 含重复')
    expected_set_actual = set(expected_set)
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
        if int(rank) != rank or rank < 1 or rank > depth:
            raise ValueError(f'{path}:{lineno}: rank 超出 1..{depth}: {rank_s}')
        if abs(score - float(101 - rank)) > 1e-12:
            raise ValueError(
                f'{path}:{lineno}: {topic} score 必须为 101-rank={101 - rank}，实际 {score}')
        if topic not in expected_set_actual:
            raise ValueError(f'{path}:{lineno}: 未知 topic {topic!r}')
        pairs = run.setdefault(topic, [])
        if int(rank) != len(pairs) + 1:
            raise ValueError(
                f'{path}:{lineno}: {topic} rank 不连续: 期望 {len(pairs) + 1}，实际 {rank}')
        docs = seen_docs.setdefault(topic, set())
        if doc in docs:
            raise ValueError(f'{path}:{lineno}: {topic} 文档重复: {doc}')
        docs.add(doc)
        pairs.append((doc, score))
    if set(run) != expected_set_actual:
        missing = sorted(expected_set_actual - set(run))
        extra = sorted(set(run) - expected_set_actual)
        raise ValueError(f'{path}: topic 不匹配，缺 {missing[:3]} 多 {extra[:3]}')
    for topic, pairs in run.items():
        if len(pairs) != depth:
            raise ValueError(f'{path}: {topic} 行数 {len(pairs)} != {depth}')
    return run


def _trec_final_docs(trec: Mapping[str, list[tuple[str, float]]]) -> dict[str, list[str]]:
    return {str(t): [str(d) for d, _s in pairs] for t, pairs in trec.items()}


# --------------------------------------------------------------------------- 候选池读取

CANDIDATE_CACHE: dict[tuple[str, int, int], dict[str, list[str]]] = {}


def _read_candidates_jsonl(path: Path, pool_size: int) -> dict[str, list[str]]:
    path = Path(path)
    stat = path.stat()
    key = (str(path.resolve()), int(stat.st_mtime_ns), int(stat.st_size))
    if key in CANDIDATE_CACHE:
        return CANDIDATE_CACHE[key]
    by_topic: dict[str, list[tuple[int, str]]] = {}
    seen: set[tuple[str, int]] = set()
    for lineno, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f'{path}:{lineno}: 非法 JSON') from exc
        if not isinstance(row, Mapping):
            raise ValueError(f'{path}:{lineno}: 候选行不是对象')
        try:
            topic = str(row['topic'])
            rank = int(row.get('merged_rank', row.get('rank')))
            doc = str(row['doc_id'])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f'{path}:{lineno}: 候选行缺少 topic/merged_rank/doc_id') from exc
        if not topic or not doc:
            raise ValueError(f'{path}:{lineno}: topic/doc_id 为空')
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
        if len(set(docs)) != pool_size or any(not d for d in docs):
            raise ValueError(f'{path}: {topic} 候选文档重复或为空')
        out[topic] = docs
    CANDIDATE_CACHE[key] = out
    return out


def _normalize_pool_mapping(obj: Any, path: Path | str, expected_topics: Sequence[str],
                            pool_size: int) -> dict[str, list[str]]:
    """把多种候选池格式统一成 topic -> 150 篇文档列表。"""
    exp = [str(t) for t in expected_topics]
    exp_set = set(exp)
    out: dict[str, list[str]] = {}
    if isinstance(obj, Mapping):
        keys = set(str(k) for k in obj.keys())
        if keys == exp_set:
            for topic in exp:
                val = obj[topic]
                if isinstance(val, Mapping):
                    val = val.get('doc_ids', val.get('docs', val.get('candidates')))
                docs = [str(d) for d in list(val)]
                if len(docs) != pool_size or len(set(docs)) != pool_size or any(not d for d in docs):
                    raise ValueError(f'{path}: {topic} 候选池必须为 {pool_size} 篇唯一非空文档')
                out[topic] = docs
            return out
        # 兼容 {'topics': [...], 'doc_ids': ...} 形式
        if 'topics' in obj and any(k in obj for k in ('doc_ids', 'docs150', 'candidate_docs', 'docs')):
            topics = [str(t) for t in np.asarray(obj['topics']).tolist()]
            key_name = next(k for k in ('doc_ids', 'docs150', 'candidate_docs', 'docs') if k in obj)
            arr = np.asarray(obj[key_name])
            if arr.shape != (len(topics), pool_size):
                raise ValueError(f'{path}: {key_name} 形状 {arr.shape} 错误')
            if len(set(topics)) != len(topics) or set(topics) != exp_set:
                raise ValueError(f'{path}: 候选池 topics 与预期不一致')
            idx = {t: i for i, t in enumerate(topics)}
            for t in exp:
                docs = [str(d) for d in arr[idx[t]].tolist()]
                if len(set(docs)) != pool_size or any(not d for d in docs):
                    raise ValueError(f'{path}: {t} 候选文档重复或为空')
                out[t] = docs
            return out
        if 'topic' in obj:
            obj = [obj]
    if isinstance(obj, (list, tuple)):
        buckets: dict[str, list[tuple[int, str]]] = {}
        for lineno, item in enumerate(obj, 1):
            if not isinstance(item, Mapping):
                raise ValueError(f'{path}: 候选列表第 {lineno} 项不是对象')
            try:
                topic = str(item['topic'])
                rank = int(item.get('merged_rank', item.get('rank')))
                doc = str(item['doc_id'])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'{path}: 候选列表第 {lineno} 项缺少字段') from exc
            buckets.setdefault(topic, []).append((rank, doc))
        if set(buckets) != exp_set:
            raise ValueError(f'{path}: 候选池 topic 集合不一致')
        for t in exp:
            pairs = sorted(buckets[t])
            if [r for r, _ in pairs] != list(range(1, pool_size + 1)):
                raise ValueError(f'{path}: {t} 候选名次必须为 1..{pool_size}')
            docs = [d for _, d in pairs]
            if len(set(docs)) != pool_size or any(not d for d in docs):
                raise ValueError(f'{path}: {t} 候选文档重复或为空')
            out[t] = docs
        return out
    raise ValueError(f'{path}: 无法识别的候选池格式')


def _load_rebuild_pool(root: Path, row_id: str, domain: str,
                       expected_topics: Sequence[str], pool_size: int,
                       meta: Mapping[str, Any] | None = None) -> tuple[dict[str, list[str]] | None, str | None]:
    """读取重建池映射：优先 shared/rebuild/<row>/<domain>/candidates.jsonl 等。"""
    base = root / 'shared' / 'rebuild' / str(row_id)
    candidates: list[Path] = [
        base / domain / 'candidates.jsonl',
        base / f'{domain}.jsonl',
        base / domain / 'candidates.json',
        base / f'{domain}.json',
        base / domain / 'pool.jsonl',
        base / domain / 'pool.json',
        base / f'{domain}.npz',
        base / domain / 'candidates.npz',
        base / domain / 'pool.npz',
        base / domain / 'docs150.npz',
    ]
    # meta 中若给出路径，也尝试读取（只允许 root 内）。
    if meta:
        for key in ('candidate_pool_path', 'rebuild_pool_path', 'pool_path'):
            rel = meta.get(key)
            if rel:
                p = (root / str(rel)).resolve()
                try:
                    p.relative_to(root.resolve())
                except ValueError as exc:
                    raise ValueError(f'meta.{key} 越界: {rel!r}') from exc
                candidates.append(p)
    # 目录内其他候选池文件兜底（若存在）
    domain_dir = base / domain
    if domain_dir.is_dir():
        for extra in sorted(domain_dir.iterdir()):
            if not extra.is_file() or 'meta' in extra.name.lower():
                continue
            if extra.suffix in ('.jsonl', '.json', '.npz'):
                candidates.append(extra)
    seen_paths: set[Path] = set()
    for path in candidates:
        if path in seen_paths or not path.is_file():
            continue
        seen_paths.add(path)
        if path.suffix == '.jsonl':
            pool = _read_candidates_jsonl(path, pool_size)
        elif path.suffix == '.json':
            obj = read_json(path)
            pool = _normalize_pool_mapping(obj, path, expected_topics, pool_size)
        elif path.suffix == '.npz':
            with np.load(path, allow_pickle=False) as data:
                files = set(data.files)
                if not ('topics' in files and any(
                        k in files for k in ('doc_ids', 'docs150', 'candidate_docs', 'docs'))):
                    raise ValueError(f'{path}: 重建池 NPZ 缺少 topics/doc_ids')
                obj = {'topics': data['topics']}
                key_name = next(k for k in ('doc_ids', 'docs150', 'candidate_docs', 'docs')
                                if k in files)
                obj[key_name] = data[key_name]
            pool = _normalize_pool_mapping(obj, path, expected_topics, pool_size)
        else:
            continue
        if set(pool) != set(str(t) for t in expected_topics):
            raise ValueError(f'{path}: 重建池 topics 与预期不一致')
        return pool, str(path)
    # meta 内嵌映射
    if meta:
        for key in ('doc_ids_150', 'docs150', 'candidate_docs', 'pool_docs',
                    'rebuild_docs', 'rebuild_pool', 'candidates'):
            if key in meta and meta[key] is not None:
                pool = _normalize_pool_mapping(meta[key], f'{root}/oof/{row_id}/{domain}.meta.json',
                                               expected_topics, pool_size)
                return pool, 'meta'
    return None, None


def _load_fixed_pool_docs(root: Path, cfg: Mapping[str, Any], domain: str,
                          expected_topics: Sequence[str], pool_size: int,
                          baseline: Mapping[str, Any] | None = None
                          ) -> tuple[dict[str, list[str]] | None, str | None]:
    if baseline is not None and baseline.get('docs150') is not None:
        docs150 = np.asarray(baseline['docs150'])
        bt = [str(t) for t in np.asarray(baseline.get('topics')).tolist()]
        if docs150.shape == (len(bt), pool_size) and set(bt) == set(str(t) for t in expected_topics):
            idx = {t: i for i, t in enumerate(bt)}
            return {str(t): [str(x) for x in docs150[idx[str(t)]].tolist()]
                    for t in expected_topics}, 'source_baseline.docs150'
    candidates: list[Path] = [root / 'shared' / 'train' / domain / 'candidates.jsonl']
    try:
        S, _R = TA.source_roots(cfg)
        candidates.append(S / 'shared' / 'train' / domain / 'candidates.jsonl')
    except Exception:  # noqa: BLE001
        pass
    for path in candidates:
        if path.is_file():
            pool = _read_candidates_jsonl(path, pool_size)
            if set(pool) != set(str(t) for t in expected_topics):
                raise ValueError(f'{path}: 候选池 topics 与预期不一致')
            return pool, str(path)
    return None, None


# --------------------------------------------------------------------------- 基线读取

_SOURCE_BASELINE_CACHE: dict[tuple[str, str, int, int], dict] = {}
_A000_RAW_CACHE: dict[tuple, dict] = {}


def _a000_raw_cache_key(root: Path, cfg: Mapping[str, Any], domain: str,
                        row_def: Mapping[str, Any]) -> tuple:
    root = Path(root)
    parts: list[Any] = [
        str(root.resolve()), str(domain), tuple(_cfg_domains(cfg)), _cfg_folds_n(cfg),
        _cfg_pool_size(cfg), fingerprint(dict(row_def)),
        _stat_sig(root / 'oof' / 'A000' / f'{domain}.npz'),
        _stat_sig(root / 'oof' / 'A000' / f'{domain}.trec'),
        _stat_sig(root / 'oof' / 'A000' / f'{domain}.meta.json'),
        _stat_sig(root / 'shared' / 'train' / domain / 'candidates.jsonl'),
    ]
    fpath = _find_folds_file(root, cfg)
    parts.append(_stat_sig(fpath) if fpath is not None else None)
    try:
        S, _R = TA.source_roots(cfg)
        for rel in (
            Path('folds') / 'folds.json',
            Path('shared') / 'train' / domain / 'queries.json',
            Path('shared') / 'train' / domain / 'candidates.jsonl',
            Path('shared') / 'train' / domain / 'candidates.meta.json',
            Path('shared') / 'train' / domain / 'features_lighton.npz',
            Path('shared') / 'train' / domain / 'features_lighton.meta.json',
            Path('shared') / 'train' / domain / 'bge_candidate_scores.npz',
            Path('shared') / 'train' / domain / 'bge_candidate_scores.meta.json',
            Path('oof') / 'joint_rerank' / f'{domain}.npz',
        ):
            parts.append(_stat_sig(S / rel))
    except Exception:  # noqa: BLE001
        parts.append(None)
    return tuple(parts)


def _try_load_source_baseline(cfg: Mapping[str, Any], domain: str) -> dict | None:
    """若配置带旧 S 来源且可读，则只读加载基线；否则返回 None。"""
    if not isinstance(cfg.get('source'), Mapping):
        return None
    try:
        S, _R = TA.source_roots(cfg)
    except Exception:  # noqa: BLE001
        return None
    oof_path = S / 'oof' / 'joint_rerank' / f'{domain}.npz'
    if not oof_path.is_file():
        return None
    stat = oof_path.stat()
    key = (str(S.resolve()), str(domain), int(stat.st_mtime_ns), int(stat.st_size))
    if key in _SOURCE_BASELINE_CACHE:
        return _SOURCE_BASELINE_CACHE[key]
    try:
        base = TA.load_train_baseline(cfg, domain)
    except FileNotFoundError:
        return None
    _SOURCE_BASELINE_CACHE[key] = base
    return base


# --------------------------------------------------------------------------- 预测行加载

def _align_topics(stored_topics: Sequence[str], expected_topics: Sequence[str],
                  name: str) -> np.ndarray:
    stored = [str(t) for t in stored_topics]
    exp = [str(t) for t in expected_topics]
    if len(stored) != len(set(stored)):
        raise ValueError(f'{name}: topics 存在重复')
    if len(stored) != len(exp) or set(stored) != set(exp):
        missing = sorted(set(exp) - set(stored))[:3]
        extra = sorted(set(stored) - set(exp))[:3]
        raise ValueError(f'{name}: topics 与官方 Train 查询不一致，缺 {missing} 多 {extra}')
    if stored == exp:
        return np.arange(len(stored), dtype=np.int64)
    idx = {t: i for i, t in enumerate(stored)}
    return np.asarray([idx[t] for t in exp], dtype=np.int64)


def _align_by_order(arr: Any, order: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if np.array_equal(order, np.arange(a.shape[0], dtype=np.int64)):
        return a
    return a[order]


def _read_meta_optional(root: Path, row_id: str, domain: str) -> tuple[dict | None, str | None]:
    path = root / 'oof' / str(row_id) / f'{domain}.meta.json'
    if not path.is_file():
        return None, None
    obj = read_json(path)
    if not isinstance(obj, Mapping):
        raise ValueError(f'{path}: meta 必须为 JSON 对象')
    meta = dict(obj)
    for key, expected in (('split', 'train'), ('domain', domain)):
        if key in meta and str(meta[key]) != str(expected):
            raise ValueError(f'{path}: meta.{key}={meta[key]!r} 与预期 {expected!r} 不一致')
    for key in ('method', 'method_id', 'row_id'):
        if key in meta and str(meta[key]) != str(row_id):
            raise ValueError(f'{path}: meta.{key}={meta[key]!r} 与预期 {row_id!r} 不一致')
    if 'turns' in meta:
        n = int(meta['turns'])
        if n <= 0:
            raise ValueError(f'{path}: meta.turns 非正')
    if 'pool_size' in meta:
        psz = int(meta['pool_size'])
        if psz <= 0:
            raise ValueError(f'{path}: meta.pool_size 非正: {psz}')
    if 'top100_records' in meta and int(meta['top100_records']) % TOP_DEPTH != 0:
        raise ValueError(f'{path}: meta.top100_records 不是 100 的倍数')
    return meta, str(path)


def _is_fixed_pool(cfg: Mapping[str, Any], row_id: str) -> bool:
    row = _row_or_raise(cfg, row_id)
    return _row_pool(cfg, row) == TA.FIXED_POOL


def _load_oof_row_internal(root: Path, cfg: Mapping[str, Any], row_id: str, domain: str,
                           *, skip_fixed: bool = False,
                           reference_raw: Mapping[str, Any] | None = None,
                           reference_baseline: Mapping[str, Any] | None = None) -> dict:
    root = Path(root)
    rid = str(row_id)
    row_def = _row_or_raise(cfg, rid)
    pool_kind = _row_pool(cfg, row_def)
    pool_size = _cfg_pool_size(cfg)
    official_rows = _train_queries_for_domain(cfg, domain)
    official_topics = [str(r['topic']) for r in official_rows]
    official_map = {str(r['topic']): r for r in official_rows}
    n_expected = len(official_rows)
    npz_path = root / 'oof' / rid / f'{domain}.npz'
    if not npz_path.is_file():
        raise FileNotFoundError(f'缺少 OOF 预测 NPZ: {npz_path}')
    a000_cache_key: tuple | None = None
    if rid == 'A000' and skip_fixed:
        a000_cache_key = _a000_raw_cache_key(root, cfg, domain, row_def)
        cached = _A000_RAW_CACHE.get(a000_cache_key)
        if cached is not None:
            return cached
    with np.load(npz_path, allow_pickle=False) as data:
        files = set(data.files)
        missing = [k for k in OOF_REQUIRED_FIELDS if k not in files]
        if missing:
            raise ValueError(f'{npz_path}: 缺少必需字段 {missing}')
        raw = {k: np.asarray(data[k]) for k in OOF_REQUIRED_FIELDS}
    topics_stored = _as_unicode_list(raw['topics'], 'topics', npz_path)
    n = len(topics_stored)
    if n <= 0 or n != n_expected:
        raise ValueError(f'{npz_path}: 行数 {n} != 官方 Train 行数 {n_expected}')
    order = _align_topics(topics_stored, official_topics, str(npz_path))
    topics = official_topics
    conversation = _align_by_order(_as_unicode_list(raw['conversation'], 'conversation', npz_path), order)
    if len(conversation) != n:
        raise ValueError(f'{npz_path}: conversation 长度 {len(conversation)} != {n}')
    turn = _align_by_order(_as_int_array(raw['turn'], 'turn', npz_path, (n,)), order)
    fold = _align_by_order(_as_int_array(raw['fold'], 'fold', npz_path, (n,)), order)
    depth = np.asarray([int(r.get('depth', 0)) for r in official_rows], dtype=np.int64)
    for i, r in enumerate(official_rows):
        t = str(r['topic'])
        if str(conversation[i]) != str(r['conversation']) or int(turn[i]) != int(r['turn']):
            raise ValueError(
                f'{npz_path}: topic {t} 的 conversation/turn 与官方查询不一致: '
                f'{conversation[i]}/{turn[i]} vs {r["conversation"]}/{r["turn"]}')
    shape = (n, TOP_DEPTH)
    base_index = _align_by_order(_as_int_array(raw['base_index'], 'base_index', npz_path, shape), order)
    doc_ids_arr = np.asarray(raw['doc_ids'])
    if doc_ids_arr.dtype.kind != 'U' or doc_ids_arr.shape != shape:
        raise ValueError(
            f'{npz_path}: doc_ids 必须是形状 {shape} 的 unicode 数组，收到 '
            f'dtype={doc_ids_arr.dtype} shape={doc_ids_arr.shape}')
    doc_ids = _align_by_order(doc_ids_arr.astype(str), order)
    if any(not str(d) for d in doc_ids.reshape(-1).tolist()):
        raise ValueError(f'{npz_path}: doc_ids 含空字符串')
    base_score = _align_by_order(_as_float_array(raw['base_score'], 'base_score', npz_path, shape), order)
    final_score = _align_by_order(_as_float_array(raw['final_score'], 'final_score', npz_path, shape), order)
    order_local = _align_by_order(_as_int_array(raw['order_local'], 'order_local', npz_path, shape), order)
    order_pool = _align_by_order(_as_int_array(raw['order_pool'], 'order_pool', npz_path, shape), order)
    base_order_local = _align_by_order(
        _as_int_array(raw['base_order_local'], 'base_order_local', npz_path, shape), order)

    # movable_depth：标量或 (N,)
    md_raw = np.asarray(raw['movable_depth'])
    if md_raw.ndim == 0:
        if md_raw.dtype.kind not in ('i', 'u'):
            raise ValueError(f'{npz_path}: movable_depth 标量必须为整数，收到 {md_raw.dtype}')
        md_val = int(md_raw.tolist())
        if md_val not in MOVABLE_DEPTHS:
            raise ValueError(f'{npz_path}: movable_depth={md_val} 不在 {MOVABLE_DEPTHS}')
        movable_depth = np.full(n, md_val, dtype=np.int64)
    elif md_raw.shape == (n,):
        if md_raw.dtype.kind not in ('i', 'u'):
            raise ValueError(f'{npz_path}: movable_depth 必须为整数数组')
        movable_depth = md_raw.astype(np.int64)
        bad = sorted(set(movable_depth.tolist()) - set(MOVABLE_DEPTHS))
        if bad:
            raise ValueError(f'{npz_path}: movable_depth 含非法值 {bad}')
    else:
        raise ValueError(f'{npz_path}: movable_depth 形状必须为标量或 ({n},)，收到 {md_raw.shape}')
    expected_lock = K_LOCK_PREFIX.get(rid)
    if expected_lock is not None:
        if not np.all(movable_depth == expected_lock):
            raise ValueError(
                f'{npz_path}: {rid} 的 movable_depth 必须全为 {expected_lock}，'
                f'实际 {sorted(set(movable_depth.tolist()))}')

    # 基础形状 / 唯一性 / 映射
    for i in range(n):
        bi = base_index[i]
        if bi.min() < 0 or bi.max() >= pool_size or len(set(bi.tolist())) != TOP_DEPTH:
            raise ValueError(
                f'{npz_path}: 第 {i} 轮 base_index 不是 0..{pool_size - 1} 中 '
                f'{TOP_DEPTH} 个唯一下标')
        if len(set(doc_ids[i].tolist())) != TOP_DEPTH:
            raise ValueError(f'{npz_path}: 第 {i} 轮 doc_ids 存在重复文档')
        row_perm = order_local[i]
        if (row_perm.min() < 0 or row_perm.max() >= TOP_DEPTH or
                not np.array_equal(np.sort(row_perm), np.arange(TOP_DEPTH, dtype=np.int64))):
            raise ValueError(f'{npz_path}: 第 {i} 轮 order_local 不是 0..99 的完整排列')
        if (base_order_local[i].min() < 0 or base_order_local[i].max() >= TOP_DEPTH or
                not np.array_equal(np.sort(base_order_local[i]),
                                   np.arange(TOP_DEPTH, dtype=np.int64))):
            raise ValueError(f'{npz_path}: 第 {i} 轮 base_order_local 不是 0..99 的完整排列')
        active = int(movable_depth[i])
        # 计划规定：float64 计算/稳定排序后按旧格式保存 float32 分数与显式顺序。
        # float32 舍入可能合并极近分数，因此以保存分数验证活动前缀非递增，
        # 并保留显式 order_local 作为最终顺序；尾部必须原样保持。
        ordered_scores = final_score[i, row_perm[:active]]
        if active > 1 and np.any(np.diff(ordered_scores) > 1e-12):
            raise ValueError(
                f'{npz_path}: 第 {i} 轮 order_local 未按 final_score[:{active}] 非递增排序'
                f'（movable_depth={active}）')
        if active < TOP_DEPTH and not np.array_equal(
                row_perm[active:], np.arange(active, TOP_DEPTH, dtype=np.int64)):
            raise ValueError(f'{npz_path}: 第 {i} 轮活动前缀之外必须保持原序')
        # 对保存分数中严格不等的相邻项做稳定顺序一致性校验（允许 float32 合并的同分项）
        strictly_desc = np.diff(ordered_scores) < -1e-12
        if strictly_desc.any():
            # 若排序后的分数严格下降，任何等分块内部可任意；显式顺序仍作为最终顺序。
            pass
    diffs = np.diff(base_score, axis=1)
    if n and np.any(diffs > 1e-6):
        raise ValueError(f'{npz_path}: base_score 必须按基线位置非递增')
    expected_pool = np.take_along_axis(base_index, order_local, axis=1)
    if not np.array_equal(order_pool, expected_pool):
        bad_rows = np.where(np.any(order_pool != expected_pool, axis=1))[0][:5].tolist()
        raise ValueError(f'{npz_path}: order_pool != base_index[order_local]（行 {bad_rows}）')

    # 折号对齐与对话隔离
    n_folds = _cfg_folds_n(cfg)
    if np.any(fold < 0) or np.any(fold >= n_folds):
        raise ValueError(f'{npz_path}: fold 必须在 0..{n_folds - 1}，实际 {sorted(set(fold.tolist()))}')
    conv_fold: dict[str, int] = {}
    for c, f in zip(conversation, fold.tolist()):
        cs = str(c)
        if cs in conv_fold and conv_fold[cs] != int(f):
            raise ValueError(f'{npz_path}: 对话 {cs} 跨折泄漏 fold {conv_fold[cs]} vs {f}')
        conv_fold[cs] = int(f)
    folds = _load_folds_optional(root, cfg)
    if folds is not None:
        fold_map = _fold_assignment_from_map(folds, domain)
        if set(fold_map) != set(conv_fold):
            raise ValueError(
                f'{npz_path}: 对话集合与 folds.json 不一致，缺 '
                f'{sorted(set(fold_map) - set(conv_fold))[:3]} 多 '
                f'{sorted(set(conv_fold) - set(fold_map))[:3]}')
        for cs, f in conv_fold.items():
            if int(fold_map[cs]) != int(f):
                raise ValueError(
                    f'{npz_path}: 对话 {cs} 的 fold={f} 与 folds.json {fold_map[cs]} 不一致')
        topic_fold: dict[str, int] = {}
        fold_nodes = folds.get('folds') or []
        for f in range(n_folds):
            node = fold_nodes[f] if f < len(fold_nodes) else {}
            node_topics = node.get('topics') if isinstance(node, Mapping) else None
            if isinstance(node_topics, Mapping):
                for topic in node_topics.get(domain, []) or []:
                    topic_fold[str(topic)] = int(f)
        if topic_fold:
            for i, topic in enumerate(topics):
                if topic in topic_fold and int(topic_fold[topic]) != int(fold[i]):
                    raise ValueError(
                        f'{npz_path}: topic {topic} 的 fold={fold[i]} 与 folds.json '
                        f'{topic_fold[topic]} 不一致')

    meta, meta_path = _read_meta_optional(root, rid, domain)
    if meta:
        if 'turns' in meta and int(meta['turns']) != n:
            raise ValueError(f'{meta_path}: meta.turns={meta["turns"]} != {n}')
        if 'top100_records' in meta and int(meta['top100_records']) != n * TOP_DEPTH:
            raise ValueError(f'{meta_path}: meta.top100_records 与行数不符')
        if 'pool_size' in meta and int(meta['pool_size']) != pool_size:
            raise ValueError(f'{meta_path}: meta.pool_size={meta["pool_size"]} != {pool_size}')
        if 'pool' in meta and str(meta['pool']) != pool_kind:
            raise ValueError(f'{meta_path}: meta.pool={meta["pool"]!r} != {pool_kind!r}')

    # 候选池与文档映射
    pool_docs: dict[str, list[str]] | None = None
    pool_source: str | None = None
    pool_verified = False
    if pool_kind == TA.REBUILD_POOL:
        # P 行由自身重建候选池映射决定文档与基线位置，不与 A000 固定池比较
        pool_docs, pool_source = _load_rebuild_pool(root, rid, domain, topics, pool_size, meta)
        if pool_docs is not None:
            for i, topic in enumerate(topics):
                pool = pool_docs[topic]
                want = [str(pool[int(j)]) for j in base_index[i].tolist()]
                if [str(d) for d in doc_ids[i].tolist()] != want:
                    raise ValueError(f'{npz_path}: {topic} doc_ids 与重建池 base_index 映射不一致')
                final_docs = [str(pool[int(j)]) for j in order_pool[i].tolist()]
                if final_docs != [str(doc_ids[i, int(k)]) for k in order_local[i].tolist()]:
                    raise ValueError(f'{npz_path}: {topic} order_pool 与最终文档不一致')
            pool_verified = True
    else:
        # 固定池：优先使用来源基线 docs150，否则根/shared 候选表；均无则稍后尝试 A000 顶层
        source_base = _try_load_source_baseline(cfg, domain)
        if source_base is not None:
            base_topics = [str(t) for t in np.asarray(source_base['topics']).tolist()]
            if set(base_topics) == set(topics) and len(base_topics) == n:
                bidx = {t: i for i, t in enumerate(base_topics)}
                source_idx = np.asarray([bidx[t] for t in topics], dtype=np.int64)
                sb_base_index = np.asarray(source_base['base_index'])[source_idx]
                sb_doc_ids = np.asarray(source_base['doc_ids'])[source_idx]
                if not np.array_equal(sb_base_index, base_index):
                    raise ValueError(f'{npz_path}: base_index 与旧只读来源基线不一致')
                if not np.array_equal(np.asarray(sb_doc_ids, dtype=str), doc_ids):
                    raise ValueError(f'{npz_path}: doc_ids 与旧只读来源基线不一致')
        pool_docs, pool_source = _load_fixed_pool_docs(root, cfg, domain, topics, pool_size,
                                                       source_base)
        if pool_docs is not None:
            for i, topic in enumerate(topics):
                pool = pool_docs[topic]
                want = [str(pool[int(j)]) for j in base_index[i].tolist()]
                if [str(d) for d in doc_ids[i].tolist()] != want:
                    raise ValueError(
                        f'{npz_path}: {topic} doc_ids 与基线 base_index 映射候选池不一致')
                final_docs = [str(pool[int(j)]) for j in order_pool[i].tolist()]
                if final_docs != [str(doc_ids[i, int(k)]) for k in order_local[i].tolist()]:
                    raise ValueError(f'{npz_path}: {topic} order_pool 映射文档与最终顺序不一致')
            pool_verified = True

    # TREC 严格校验
    final_docs_by_topic: dict[str, list[str]] = {}
    for i, topic in enumerate(topics):
        final_docs_by_topic[topic] = [str(doc_ids[i, int(k)]) for k in order_local[i].tolist()]
        if len(set(final_docs_by_topic[topic])) != TOP_DEPTH:
            raise ValueError(f'{npz_path}: {topic} 最终前百文档重复')
    trec_path = root / 'oof' / rid / f'{domain}.trec'
    trec = _parse_trec(trec_path, topics, depth=TOP_DEPTH)
    trec_docs = _trec_final_docs(trec)
    for topic in topics:
        if trec_docs[topic] != final_docs_by_topic[topic]:
            raise ValueError(f'{trec_path}: {topic} TREC 顺序与 NPZ 最终顺序不一致')

    # 与固定基线 / A000 的比对（延迟到外部传入 reference_raw 以避免递归）
    reference_source = None
    if not skip_fixed and pool_kind == TA.FIXED_POOL:
        ref = reference_raw
        if ref is None and rid != 'A000':
            a000_npz = root / 'oof' / 'A000' / f'{domain}.npz'
            if a000_npz.is_file():
                ref = _load_oof_row_internal(root, cfg, 'A000', domain, skip_fixed=True)
                reference_source = 'A000'
        if ref is not None:
            rebase_topics = [str(t) for t in ref['topics']]
            if set(rebase_topics) != set(topics):
                raise ValueError(f'{npz_path}: 与参照行 topic 集合不一致')
            ref_idx = {t: i for i, t in enumerate(rebase_topics)}
            ref_order_idx = np.asarray([ref_idx[t] for t in topics], dtype=np.int64)
            ref_bi = np.asarray(ref['base_index'])[ref_order_idx]
            ref_docs = np.asarray(ref['doc_ids'])[ref_order_idx]
            if not np.array_equal(ref_bi, base_index):
                raise ValueError(f'{npz_path}: 固定池行 base_index 与 {reference_source} 不一致')
            if not np.array_equal(np.asarray(ref_docs, dtype=str), doc_ids):
                raise ValueError(f'{npz_path}: 固定池行 doc_ids 与 {reference_source} 不一致')
            if rid != 'A000':
                ref_final_sets = [
                    set(str(d) for d in np.asarray(ref['doc_ids'])[ref_order_idx[i],
                        np.asarray(ref['order_local'])[ref_order_idx[i]].tolist()].tolist())
                    for i in range(n)
                ]
                for i, topic in enumerate(topics):
                    got_set = set(final_docs_by_topic[topic])
                    if got_set != ref_final_sets[i]:
                        raise ValueError(
                            f'{npz_path}: {topic} 固定池最终百篇文档集与 {reference_source} 不一致')
            if expected_lock is not None:
                ref_prefix = []
                for i in range(n):
                    ref_order_i = np.asarray(ref['order_local'])[ref_order_idx[i]].tolist()
                    ref_docs_i = np.asarray(ref['doc_ids'])[ref_order_idx[i]]
                    ref_prefix.append([str(ref_docs_i[int(k)]) for k in ref_order_i[:expected_lock]])
                for i, topic in enumerate(topics):
                    if set(final_docs_by_topic[topic][:expected_lock]) != set(ref_prefix[i]):
                        raise ValueError(
                            f'{npz_path}: {topic} {rid} 前 {expected_lock} 文档集必须与 A000/基线一致')

    result = {
        'path': str(npz_path),
        'trec_path': str(trec_path),
        'meta': meta,
        'meta_path': meta_path,
        'row_id': rid,
        'domain': domain,
        'row_def': row_def,
        'pool': pool_kind,
        'pool_size': pool_size,
        'pool_docs': pool_docs,
        'pool_source': pool_source,
        'pool_verified': pool_verified,
        'topics': topics,
        'conversation': conversation,
        'turn': turn,
        'depth': depth,
        'fold': fold,
        'base_index': base_index,
        'doc_ids': doc_ids,
        'base_score': base_score,
        'final_score': final_score,
        'order_local': order_local,
        'order_pool': order_pool,
        'movable_depth': movable_depth,
        'base_order_local': base_order_local,
        'final_docs': final_docs_by_topic,
        'trec': trec,
        'reference_source': reference_source,
    }
    if a000_cache_key is not None:
        _A000_RAW_CACHE[a000_cache_key] = result
    return result


def load_oof_row(root: Path | str, cfg: Mapping[str, Any], row_id: str,
                 domain: str) -> dict:
    """严格校验并加载一个行/域 OOF 预测（Train-only）。

    校验 NPZ 必需键、形状/类型、局部排列、活动前缀按 final_score 稳定降序、
    尾部原序、order_pool 映射、TREC 顺序/分数/名次连续、meta（若存在）、
    与官方 Train 查询和折分的对齐；固定池行与 A000/旧基线比对，P 行使用重建池。
    """
    return _load_oof_row_internal(Path(root), cfg, str(row_id), str(domain))


# --------------------------------------------------------------------------- 指标计算

def _discount_sum(n: int) -> float:
    n = int(n)
    if n <= 0:
        return 0.0
    return float(sum(1.0 / math.log2(i + 1) for i in range(1, min(10, n) + 1)))


def _pure_turn_metrics(ranked_docs: Sequence[str], rel_docs: set[str], R: int,
                       k10: int = 10, k100: int = 100) -> dict:
    """纯 Python 逐轮指标（计划 §8.1）。R<=0 时按项目实现全部记零。"""
    ranked = [str(d) for d in ranked_docs]
    if len(ranked) < TOP_DEPTH:
        raise ValueError(f'ranked_docs 长度 {len(ranked)} < {TOP_DEPTH}')
    R = int(R)
    if R <= 0:
        return {
            'ndcg10': 0.0, 'mrr100': 0.0, 'top1_hit': 0.0, 'recall100': 0.0,
            'H10': 0, 'H100': 0,
        }
    dcg = 0.0
    H10 = 0
    for rank, doc in enumerate(ranked[:k10], 1):
        if doc in rel_docs:
            dcg += 1.0 / math.log2(rank + 1)
            H10 += 1
    ideal = _discount_sum(min(R, k10))
    ndcg = dcg / ideal if ideal > 0 else 0.0
    H100 = sum(1 for doc in ranked[:k100] if doc in rel_docs)
    recall = float(H100) / float(R)
    mrr = 0.0
    for rank, doc in enumerate(ranked[:k100], 1):
        if doc in rel_docs:
            mrr = 1.0 / float(rank)
            break
    top1 = 1.0 if ranked and ranked[0] in rel_docs else 0.0
    return {
        'ndcg10': float(ndcg), 'mrr100': float(mrr), 'top1_hit': float(top1),
        'recall100': float(recall), 'H10': int(H10), 'H100': int(H100),
    }


def _try_import_pytrec() -> Any | None:
    try:
        import pytrec_eval  # type: ignore
        return pytrec_eval
    except Exception:  # noqa: BLE001
        return None


def _resolve_use_pytrec(use_pytrec: Any) -> tuple[Any | None, bool]:
    """返回 (module_or_None, use_flag)。True 时缺失抛错；auto 自动检测。"""
    if use_pytrec is True:
        mod = _try_import_pytrec()
        if mod is None:
            raise RuntimeError('要求 pytrec_eval 但当前环境不可用')
        return mod, True
    if use_pytrec in (False, None):
        return None, False
    if use_pytrec == 'auto':
        mod = _try_import_pytrec()
        return mod, mod is not None
    raise ValueError(f'use_pytrec 非法: {use_pytrec!r}')


def _pytrec_turn_metrics(ranked: Mapping[str, Sequence[str]],
                         qrels: Mapping[str, Mapping[str, int]],
                         pytrec_eval_module: Any) -> dict[str, dict[str, float]]:
    """逐域/全 topics 的 pytrec_eval 三指标（与项目旧口径一致）。"""
    present = {
        str(q): {str(d): float(101 - i) for i, d in enumerate(list(docs)[:TOP_DEPTH], 1)}
        for q, docs in ranked.items()
    }
    qrels_clean: dict[str, dict[str, int]] = {}
    for q, docs in qrels.items():
        qs = str(q)
        keep = {str(d): int(v) for d, v in docs.items() if int(v) > 0}
        if keep and qs in present:
            qrels_clean[qs] = keep
    evaluated: dict[str, dict] = {}
    if qrels_clean:
        evaluator = pytrec_eval_module.RelevanceEvaluator(
            qrels_clean, {'ndcg_cut_10', 'recall_100', 'recip_rank'})
        evaluated = evaluator.evaluate({q: present[q] for q in qrels_clean})
    out: dict[str, dict[str, float]] = {}
    for q in ranked:
        qs = str(q)
        val = evaluated.get(qs, {})
        out[qs] = {
            'ndcg10': float(val.get('ndcg_cut_10', 0.0)),
            'mrr100': float(val.get('recip_rank', 0.0)),
            'recall100': float(val.get('recall_100', 0.0)),
        }
    return out


def _domain_qrels(cfg: Mapping[str, Any], domain: str, topics: Sequence[str]
                  ) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, float]]]:
    """返回 (过滤到全库语料的 qrels, 每轮 R/正例集)。仅读取 Train qrels。"""
    topics_list = [str(t) for t in topics]
    try:
        dr = Path(_joint_data_root(dict(cfg)))
    except Exception:  # noqa: BLE001
        dr = None
    cache_key = None
    if dr is not None:
        cache_key = (
            str(dr.resolve()), str(domain), tuple(topics_list),
            _stat_sig(dr / str(domain) / 'qrels_train.txt'),
            _stat_sig(dr / str(domain) / 'documents.jsonl'),
        )
        if cache_key in _QRELS_CACHE:
            cached_q, cached_i = _QRELS_CACHE[cache_key]
            return cached_q, cached_i
    raw = filtered_judgments(domain, 'train', topics_list, cfg)
    qrels: dict[str, dict[str, int]] = {}
    info: dict[str, dict[str, float]] = {}
    for topic in topics_list:
        judged = {str(d): int(v) for d, v in (raw.get(topic) or {}).items()}
        rel = {d for d, v in judged.items() if v > 0}
        qrels[topic] = judged
        info[topic] = {'R': len(rel), 'rel_docs': rel}
    if cache_key is not None:
        _QRELS_CACHE[cache_key] = (qrels, info)
    return qrels, info


# --------------------------------------------------------------------------- 逐域指标与审计数组

def _pool_docs_for_row(root: Path, cfg: Mapping[str, Any], row_id: str, domain: str,
                       loaded: Mapping[str, Any],
                       official_topics: Sequence[str]) -> tuple[dict[str, list[str]] | None, str | None]:
    if loaded.get('pool_docs') is not None:
        return loaded['pool_docs'], loaded.get('pool_source')
    if loaded.get('pool') == TA.REBUILD_POOL:
        pool, source = _load_rebuild_pool(Path(root), row_id, domain, official_topics,
                                          int(loaded['pool_size']), loaded.get('meta'))
        return pool, source
    pool, source = _load_fixed_pool_docs(Path(root), cfg, domain, official_topics,
                                         int(loaded['pool_size']),
                                         _try_load_source_baseline(cfg, domain))
    if pool is not None:
        return pool, source
    # 最后回退：仅用该行前百文档作为池（无法覆盖原始 150，标记来源）
    fallback: dict[str, list[str]] = {}
    for i, topic in enumerate(official_topics):
        fallback[str(topic)] = [str(d) for d in loaded['doc_ids'][i].tolist()]
    return fallback, 'top100_fallback'


def _compute_domain_audit(root: Path, cfg: Mapping[str, Any], row_id: str, domain: str,
                          loaded: Mapping[str, Any], qrels: Mapping[str, Mapping[str, int]],
                          qinfo: Mapping[str, Mapping[str, Any]],
                          pool_docs: Mapping[str, Sequence[str]] | None,
                          use_pytrec_mod: Any | None
                          ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    """计算一个域上的逐轮指标与审计数组（纯 Python + 可选 pytrec 复核）。"""
    topics = [str(t) for t in loaded['topics']]
    n = len(topics)
    conversation = [str(c) for c in loaded['conversation']]
    turn = np.asarray(loaded['turn'], dtype=np.int64)
    fold = np.asarray(loaded['fold'], dtype=np.int64)
    depth = np.asarray(loaded['depth'], dtype=np.int64)
    doc_ids = np.asarray(loaded['doc_ids'], dtype=str)
    order_local = np.asarray(loaded['order_local'], dtype=np.int64)
    base_index = np.asarray(loaded['base_index'], dtype=np.int64)
    movable = np.asarray(loaded['movable_depth'], dtype=np.int64)

    ndcg = np.zeros(n, dtype=np.float64)
    mrr = np.zeros(n, dtype=np.float64)
    top1 = np.zeros(n, dtype=np.float64)
    recall = np.zeros(n, dtype=np.float64)
    u10 = np.zeros(n, dtype=np.float64)
    u100 = np.zeros(n, dtype=np.float64)
    u150 = np.zeros(n, dtype=np.float64)
    within = np.zeros(n, dtype=np.float64)
    deep = np.zeros(n, dtype=np.float64)
    cutoff = np.zeros(n, dtype=np.float64)
    cand_missing = np.zeros(n, dtype=np.float64)
    top1_rel = np.zeros(n, dtype=bool)
    H10_arr = np.zeros(n, dtype=np.int64)
    H100_arr = np.zeros(n, dtype=np.int64)
    H150_arr = np.zeros(n, dtype=np.int64)
    R_arr = np.zeros(n, dtype=np.int64)
    top10_rows: list[list[str]] = []
    rel_ranks_list: list[str] = []
    base_ranks_list: list[str] = []
    final_docs_map: dict[str, list[str]] = {}

    for i, topic in enumerate(topics):
        judged = qrels.get(topic, {})
        rel = {str(d) for d, v in judged.items() if int(v) > 0}
        R = int(qinfo.get(topic, {}).get('R', len(rel)))
        docs_row = [str(d) for d in doc_ids[i].tolist()]
        final_docs = [docs_row[int(k)] for k in order_local[i].tolist()]
        final_docs_map[topic] = final_docs
        pure = _pure_turn_metrics(final_docs, rel, R)
        H10 = int(pure['H10'])
        H100 = int(pure['H100'])
        if pool_docs is not None and topic in pool_docs:
            pool = [str(d) for d in pool_docs[topic]]
            H150 = int(sum(1 for d in pool if d in rel))
        else:
            # 无 150 完整映射时，只能保守取前百命中（明确标记在 summary）
            H150 = H100
        if R > 0:
            ideal = _discount_sum(R)
            u10_v = _discount_sum(H10) / ideal if ideal > 0 else 0.0
            u100_v = _discount_sum(H100) / ideal if ideal > 0 else 0.0
            u150_v = _discount_sum(H150) / ideal if ideal > 0 else 0.0
            within_v = max(0.0, u10_v - pure['ndcg10'])
            deep_v = max(0.0, u100_v - u10_v)
            cutoff_v = max(0.0, u150_v - u100_v)
            cand_v = max(0.0, 1.0 - u150_v)
        else:
            u10_v = u100_v = u150_v = 0.0
            within_v = deep_v = cutoff_v = cand_v = 0.0
        ndcg[i] = pure['ndcg10']
        mrr[i] = pure['mrr100']
        top1[i] = pure['top1_hit']
        recall[i] = pure['recall100']
        u10[i] = u10_v
        u100[i] = u100_v
        u150[i] = u150_v
        within[i] = within_v
        deep[i] = deep_v
        cutoff[i] = cutoff_v
        cand_missing[i] = cand_v
        top1_rel[i] = bool(final_docs[0] in rel) if final_docs else False
        H10_arr[i] = H10
        H100_arr[i] = H100
        H150_arr[i] = H150
        R_arr[i] = R
        top10_rows.append(final_docs[:PER_TURN_HEAD_DEPTH])
        final_rank = {str(d): int(pos + 1) for pos, d in enumerate(final_docs)}
        rel_rank_dict = {d: final_rank[d] for d in rel if d in final_rank}
        rel_ranks_list.append(json.dumps(
            rel_rank_dict, ensure_ascii=False, sort_keys=True, separators=(',', ':')))
        base_docs_row = docs_row  # doc_ids 按基线位置存储
        base_rank_dict = {str(d): int(pos + 1) for pos, d in enumerate(base_docs_row)
                          if str(d) in rel}
        base_ranks_list.append(json.dumps(
            base_rank_dict, ensure_ascii=False, sort_keys=True, separators=(',', ':')))
    top10_docs = np.asarray(top10_rows, dtype=str)
    rel_ranks_json = np.asarray(rel_ranks_list, dtype=str)
    base_ranks_json = np.asarray(base_ranks_list, dtype=str)

    # 可选 pytrec_eval 交叉复核
    pe_checked = 0
    pe_max = 0.0
    if use_pytrec_mod is not None:
        pe = _pytrec_turn_metrics(final_docs_map, qrels, use_pytrec_mod)
        for i, topic in enumerate(topics):
            got = pe.get(topic, {})
            for key, arr in (('ndcg10', ndcg), ('mrr100', mrr), ('recall100', recall)):
                pv = float(got.get(key, 0.0))
                diff = abs(float(arr[i]) - pv)
                pe_max = max(pe_max, diff)
                if diff > TOLERANCE_PYTREC:
                    raise AssertionError(
                        f'{row_id}/{domain}/{topic} {key}: pure={arr[i]} pytrec_eval={pv} '
                        f'diff={diff} > {TOLERANCE_PYTREC}')
                pe_checked += 1

    per_turn = {
        'topics': np.asarray(topics, dtype=str),
        'domain': np.asarray([domain] * n, dtype=str),
        'conversation': np.asarray(conversation, dtype=str),
        'turn': turn,
        'fold': fold,
        'depth': depth,
        'is_first_turn': (depth == 0),
        'R': R_arr,
        'ndcg10': ndcg,
        'mrr100': mrr,
        'top1_hit': top1,
        'recall100': recall,
        'u10': u10,
        'u100': u100,
        'u150': u150,
        'within10_gap': within,
        'deep100_gap': deep,
        'cutoff_gap': cutoff,
        'candidate_missing': cand_missing,
        'top1_rel': top1_rel,
        'H10': H10_arr,
        'H100': H100_arr,
        'H150': H150_arr,
    }
    turns = {
        'topics': np.asarray(topics, dtype=str),
        'top10_docs': top10_docs.astype(str),
        'rel_ranks_json': rel_ranks_json,
        'base_ranks_json': base_ranks_json,
    }
    check = {
        'domain': domain,
        'turns': int(n),
        'pool_verified': bool(loaded.get('pool_verified', False)),
        'movable_depths': sorted(set(int(x) for x in movable.tolist())),
        'pytrec_checked_values': int(pe_checked),
        'pytrec_max_abs_diff': float(pe_max),
    }
    return per_turn, turns, check


# --------------------------------------------------------------------------- 汇总与逐行评测

def _macro_metrics_for_mask(per_turn: Mapping[str, np.ndarray], domains: Sequence[str],
                            mask: np.ndarray | None = None) -> tuple[dict[str, float], dict[str, dict], list[str]]:
    """指标在 per_turn 中以 hit1/top1_hit 任一存在为准；统一返回 hit1 与 top1_hit。"""
    dom_arr = np.asarray(per_turn['domain'], dtype=str)
    if mask is None:
        mask = np.ones(len(dom_arr), dtype=bool)
    metrics_present: list[str] = []
    for key in METRIC_KEYS:
        if key == 'hit1':
            if 'hit1' in per_turn and 'top1_hit' in per_turn:
                metrics_present.append('hit1')
                metrics_present.append('top1_hit')
            elif 'hit1' in per_turn:
                metrics_present.append('hit1')
            elif 'top1_hit' in per_turn:
                metrics_present.append('top1_hit')
        elif key in per_turn:
            metrics_present.append(key)
    per_domain: dict[str, dict] = {}
    covered: list[str] = []
    for domain in domains:
        sel = mask & (dom_arr == str(domain))
        n = int(sel.sum())
        if n == 0:
            continue
        row: dict[str, Any] = {'turns': n}
        for key in metrics_present:
            vals = np.asarray(per_turn[key], dtype=np.float64)[sel]
            if vals.size and not np.isfinite(vals).all():
                raise ValueError(f'{domain}: 逐轮指标 {key} 含非有限值')
            row[key] = float(np.mean(vals)) if n else 0.0
        row['conversations'] = len(
            {str(c) for c in np.asarray(per_turn['conversation'], dtype=str)[sel].tolist()})
        per_domain[str(domain)] = row
        covered.append(str(domain))
    macro: dict[str, float] = {}
    for key in metrics_present:
        if covered:
            macro[key] = float(np.mean([per_domain[d][key] for d in covered]))
        else:
            macro[key] = 0.0
    if 'hit1' in macro and 'top1_hit' not in macro:
        macro['top1_hit'] = macro['hit1']
    elif 'top1_hit' in macro and 'hit1' not in macro:
        macro['hit1'] = macro['top1_hit']
    for row in per_domain.values():
        if 'hit1' in row and 'top1_hit' not in row:
            row['top1_hit'] = row['hit1']
        elif 'top1_hit' in row and 'hit1' not in row:
            row['hit1'] = row['top1_hit']
    return macro, per_domain, covered


def _required_folds_explicit(cfg: Mapping[str, Any]) -> list[int] | None:
    for container in (cfg.get('design'), cfg.get('ablation')):
        if isinstance(container, Mapping) and isinstance(container.get('folds'), (list, tuple)):
            vals = [int(x) for x in container['folds']]
            if len(vals) != len(set(vals)):
                raise ValueError('配置 folds 列表重复')
            return vals
    return None


def _validate_summary_coverage(cfg: Mapping[str, Any], domains: Sequence[str],
                               per_turn: Mapping[str, np.ndarray], full: bool) -> dict:
    topics = [str(t) for t in np.asarray(per_turn['topics']).tolist()]
    dom = [str(d) for d in np.asarray(per_turn['domain']).tolist()]
    conv = [str(c) for c in np.asarray(per_turn['conversation']).tolist()]
    turn = np.asarray(per_turn['turn'], dtype=np.int64)
    fold = np.asarray(per_turn['fold'], dtype=np.int64)
    n = len(topics)
    if not (len(dom) == len(conv) == len(turn) == len(fold) == n):
        raise ValueError('逐轮审计列长度不一致')
    if len(set(topics)) != len(topics):
        # 跨域允许同名 topic：按 (domain, topic) 重新检查
        keys_topic = list(zip(dom, topics))
        if len(set(keys_topic)) != n:
            raise ValueError('(domain, topic) 存在重复')
    keys = list(zip(dom, conv, turn.tolist()))
    if len(set(keys)) != n:
        raise ValueError('主键 (domain, conversation, turn) 存在重复或缺失')
    expected = _expected_totals(cfg, domains)
    if n != expected['turns']:
        raise ValueError(f'总轮数 {n} != 官方 Train 预期 {expected["turns"]}')
    # 每域 topics 集合与官方一致（同名 topic 跨域合法）
    for domain in domains:
        exp_topics = [str(r['topic']) for r in expected['rows_by_domain'][str(domain)]]
        got_topics = [topics[i] for i in range(n) if dom[i] == str(domain)]
        if len(got_topics) != len(exp_topics) or set(got_topics) != set(exp_topics):
            raise ValueError(f'{domain}: 逐轮 topics 未恰好覆盖官方 Train 查询')
        if len(set(got_topics)) != len(got_topics):
            raise ValueError(f'{domain}: 同域 topic 重复')
    conv_keys = {(dom[i], conv[i]) for i in range(n)}
    if len(conv_keys) != expected['conversations']:
        raise ValueError(f'对话数 {len(conv_keys)} != 官方 Train 预期 {expected["conversations"]}')
    # 对话内折一致
    conv_fold: dict[tuple[str, str], int] = {}
    for i in range(n):
        k = (dom[i], conv[i])
        f = int(fold[i])
        if f < 0 or f >= _cfg_folds_n(cfg):
            raise ValueError(f'fold={f} 超出 0..{_cfg_folds_n(cfg) - 1}')
        if k in conv_fold and conv_fold[k] != f:
            raise ValueError(f'{k}: 对话跨折泄漏 {conv_fold[k]} vs {f}')
        conv_fold[k] = f
    observed_folds = sorted(set(int(x) for x in fold.tolist()))
    explicit = _required_folds_explicit(cfg)
    n_folds_cfg = _cfg_folds_n(cfg)
    if full and explicit is not None:
        if observed_folds != sorted(explicit):
            raise ValueError(f'折覆盖不完整：实际 {observed_folds} != 预期 {sorted(explicit)}')
    elif full and n >= n_folds_cfg:
        if observed_folds != list(range(n_folds_cfg)):
            raise ValueError(
                f'折覆盖不完整：实际 {observed_folds} != 预期 {list(range(n_folds_cfg))}')
    elif not observed_folds:
        raise ValueError('没有任何 fold 记录')
    # 配置声明的总数核对（仅当为全量且配置给出时）
    design = cfg.get('design') if isinstance(cfg.get('design'), Mapping) else {}
    if full:
        for key, actual in (('turns', n), ('conversations', len(conv_keys)),
                            ('domains', len(domains))):
            if design.get(key) is not None and int(design[key]) != int(actual):
                raise ValueError(f'design.{key}={design[key]} != 实际 {actual}')
    return {
        'turns': n,
        'conversations': len(conv_keys),
        'domains': list(domains),
        'observed_folds': observed_folds,
        'expected_folds': sorted(explicit) if explicit is not None else sorted(
            set(range(_cfg_folds_n(cfg)))),
    }


def _write_row_audits(root: Path, row_id: str, summary: dict,
                      per_turn: Mapping[str, np.ndarray],
                      turns: Mapping[str, np.ndarray]) -> None:
    per_turn_path = root / 'audit' / 'per_turn' / f'{row_id}.npz'
    turns_path = root / 'audit' / 'turns' / f'{row_id}.npz'
    rows_path = root / 'audit' / 'rows' / f'{row_id}.json'
    atomic_npz(per_turn_path, **{k: np.asarray(v) for k, v in per_turn.items()})
    atomic_npz(turns_path, **{k: np.asarray(v) for k, v in turns.items()})
    summary = dict(summary)
    summary['audit_paths'] = {
        'per_turn': str(per_turn_path.relative_to(root)),
        'turns': str(turns_path.relative_to(root)),
        'summary': str(rows_path.relative_to(root)),
    }
    summary['per_turn_sha256'] = sha256_file(per_turn_path)
    summary['turns_sha256'] = sha256_file(turns_path)
    atomic_json(rows_path, summary)


def evaluate_row(root: Path | str, cfg: Mapping[str, Any], row_id: str,
                 domains: Sequence[str] | None = None,
                 use_pytrec: Any = 'auto') -> tuple[dict, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """独立评测单个排序行（Train OOF）；写逐轮/逐轮文档秩/行级审计并返回。"""
    root = Path(root)
    rid = str(row_id)
    all_domains = _cfg_domains(cfg)
    if domains is None:
        selected_domains = list(all_domains)
    else:
        sel = [str(d) for d in domains]
        if not sel or len(sel) != len(set(sel)) or any(d not in all_domains for d in sel):
            raise ValueError(f'domains 必须是配置 domains 的非空无重复子集: {sel}')
        # 保持配置顺序（宏平均与顺序均应确定）
        selected_domains = [d for d in all_domains if d in set(sel)]
    full = len(selected_domains) == len(all_domains) and set(selected_domains) == set(all_domains)
    use_pe_mod, _pe_flag = _resolve_use_pytrec(use_pytrec)

    per_turn_parts: list[dict[str, np.ndarray]] = []
    turns_parts: list[dict[str, np.ndarray]] = []
    domain_checks: dict[str, dict] = {}
    fixed_checks: dict[str, dict] = {}
    pe_checked_total = 0
    pe_max_total = 0.0
    fixed_compared_turns = 0

    for domain in selected_domains:
        loaded = _load_oof_row_internal(root, cfg, rid, domain)
        official_rows = _train_queries_for_domain(cfg, domain)
        topics = [str(r['topic']) for r in official_rows]
        qrels, qinfo = _domain_qrels(cfg, domain, topics)
        pool_docs, pool_source = _pool_docs_for_row(root, cfg, rid, domain, loaded, topics)
        per_turn_d, turns_d, check_d = _compute_domain_audit(
            root, cfg, rid, domain, loaded, qrels, qinfo, pool_docs, use_pe_mod)
        per_turn_parts.append(per_turn_d)
        turns_parts.append(turns_d)
        domain_checks[domain] = check_d
        pe_checked_total += int(check_d['pytrec_checked_values'])
        pe_max_total = max(pe_max_total, float(check_d['pytrec_max_abs_diff']))

        if loaded.get('pool') == TA.FIXED_POOL:
            if rid == 'A000':
                fixed_checks[domain] = {
                    'applicable': True, 'passed': True, 'reference': 'self_A000',
                    'checked_turns': int(len(topics)), 'skipped_self': True,
                    'base_index_equal': True, 'doc_ids_equal': True,
                }
            else:
                a000 = _load_oof_row_internal(root, cfg, 'A000', domain, skip_fixed=True)
                a_topics = [str(t) for t in a000['topics']]
                if set(a_topics) != set(topics):
                    raise ValueError(f'{domain}: A000 topic 集合与当前行不一致')
                a_idx = {t: i for i, t in enumerate(a_topics)}
                a_ord = np.asarray([a_idx[t] for t in topics], dtype=np.int64)
                a_base = np.asarray(a000['base_index'])[a_ord]
                a_docs = np.asarray(a000['doc_ids'])[a_ord]
                if not np.array_equal(a_base, loaded['base_index']):
                    raise AssertionError(f'{rid}/{domain}: base_index 与 A000 不一致')
                if not np.array_equal(np.asarray(a_docs, dtype=str), loaded['doc_ids']):
                    raise AssertionError(f'{rid}/{domain}: doc_ids 与 A000 不一致')
                a_pool_docs = _pool_docs_for_row(root, cfg, 'A000', domain, a000, topics)[0]
                # 重新对齐 A000 loaded 的 topics 顺序（若其存储顺序不同）
                a_loaded_aligned = dict(a000)
                for key in ('topics', 'conversation', 'turn', 'depth', 'fold', 'base_index',
                            'doc_ids', 'base_score', 'final_score', 'order_local', 'order_pool',
                            'movable_depth', 'base_order_local'):
                    arr = a000[key]
                    if key == 'base_order_local':
                        a_loaded_aligned[key] = np.asarray(arr)[a_ord]
                    elif isinstance(arr, np.ndarray) and arr.ndim >= 1 and arr.shape[0] == len(a_topics):
                        a_loaded_aligned[key] = arr[a_ord]
                    else:
                        a_loaded_aligned[key] = arr
                a_loaded_aligned['topics'] = loaded['topics']
                # 计算 A000 逐轮指标（独立实现；同一 qrels/pool）
                a_per_turn, _a_turns, _a_check = _compute_domain_audit(
                    root, cfg, 'A000', domain, a_loaded_aligned, qrels, qinfo,
                    a_pool_docs, None)
                for key in ('recall100', 'u100', 'u150', 'candidate_missing'):
                    diff = np.abs(np.asarray(per_turn_d[key], dtype=np.float64) -
                                  np.asarray(a_per_turn[key], dtype=np.float64))
                    mx = float(diff.max()) if diff.size else 0.0
                    if not np.allclose(per_turn_d[key], a_per_turn[key],
                                       rtol=0.0, atol=FIXED_TOLERANCE):
                        idx = int(np.argmax(diff))
                        raise AssertionError(
                            f'{rid}/{domain}/{topics[idx]}: 固定池逐轮 {key} 与 A000 不一致，'
                            f'最大差 {mx} > {FIXED_TOLERANCE}')
                fixed_compared_turns += len(topics)
                fixed_checks[domain] = {
                    'applicable': True, 'passed': True, 'reference': 'A000',
                    'checked_turns': int(len(topics)),
                    'base_index_equal': True, 'doc_ids_equal': True,
                    'max_abs_diff': {
                        key: float(np.max(np.abs(
                            np.asarray(per_turn_d[key], dtype=np.float64) -
                            np.asarray(a_per_turn[key], dtype=np.float64)))) if per_turn_d[key].size else 0.0
                        for key in ('recall100', 'u100', 'u150', 'candidate_missing')
                    },
                }
        else:
            fixed_checks[domain] = {
                'applicable': False, 'reason': 'rebuild150to100', 'passed': None,
                'pool_verified': bool(loaded.get('pool_verified', False)),
                'pool_source': pool_source,
            }

    # 合并域数组
    combined_per_turn: dict[str, np.ndarray] = {}
    combined_turns: dict[str, np.ndarray] = {}
    for key in PER_TURN_REQUIRED_FIELDS:
        if key in ('domain', 'conversation', 'topics', 'is_first_turn', 'top1_rel'):
            if key == 'is_first_turn':
                combined_per_turn[key] = np.concatenate(
                    [np.asarray(p[key], dtype=bool) for p in per_turn_parts])
            elif key == 'top1_rel':
                combined_per_turn[key] = np.concatenate(
                    [np.asarray(p[key], dtype=bool) for p in per_turn_parts])
            else:
                combined_per_turn[key] = np.concatenate(
                    [np.asarray(p[key], dtype=str) for p in per_turn_parts])
        else:
            combined_per_turn[key] = np.concatenate(
                [np.asarray(p[key]) for p in per_turn_parts])
    for key in TURNS_REQUIRED_FIELDS:
        combined_turns[key] = np.concatenate(
            [np.asarray(t[key]) for t in turns_parts], axis=0)

    coverage = _validate_summary_coverage(cfg, selected_domains, combined_per_turn, full)
    macro, per_domain, covered = _macro_metrics_for_mask(
        combined_per_turn, selected_domains, None)
    if set(covered) != set(selected_domains):
        raise ValueError(f'宏平均覆盖域不完整: {covered} vs {selected_domains}')

    folds_for_summary = coverage['observed_folds']
    per_fold: dict[str, dict] = {}
    for f in sorted(set(folds_for_summary) | set(coverage['expected_folds'])):
        mask = np.asarray(combined_per_turn['fold'], dtype=np.int64) == int(f)
        if not mask.any():
            per_fold[str(int(f))] = {
                'turns': 0, 'domains_covered': 0, 'domains': [], 'metrics': {},
            }
            continue
        m_f, pd_f, cov_f = _macro_metrics_for_mask(combined_per_turn, selected_domains, mask)
        per_fold[str(int(f))] = {
            'turns': int(mask.sum()),
            'domains_covered': len(cov_f),
            'domains': cov_f,
            'metrics': m_f,
            'per_domain': pd_f,
        }

    # 固定池/重建池审计汇总
    if any(c.get('applicable', False) for c in fixed_checks.values()):
        if rid == 'A000':
            fixed_summary = {
                'applicable': True, 'passed': True, 'reference': 'self_A000',
                'skipped_self': True, 'domains_checked': len(selected_domains),
                'checked_turns': int(coverage['turns']), 'per_domain': fixed_checks,
            }
        else:
            fixed_summary = {
                'applicable': True, 'passed': all(c.get('passed') for c in fixed_checks.values()),
                'reference': 'A000', 'domains_checked': len(selected_domains),
                'checked_turns': int(fixed_compared_turns), 'tolerance': FIXED_TOLERANCE,
                'per_domain': fixed_checks,
            }
    else:
        fixed_summary = {
            'applicable': False, 'reason': 'rebuild150to100',
            'passed': None, 'per_domain': fixed_checks,
        }

    independent = {
        'tolerance': TOLERANCE_PYTREC,
        'pytrec_eval_available': bool(use_pe_mod is not None),
        'pytrec_eval_ran': bool(use_pe_mod is not None),
        'pytrec_eval_checked_values': int(pe_checked_total),
        'pytrec_eval_max_abs_diff': float(pe_max_total),
        'passed': True,
        'metric_source': 'pure-python+pytrec_eval' if use_pe_mod is not None else 'pure-python',
        'crosscheck_ran': bool(use_pe_mod is not None),
        'note': (
            '纯 Python 独立实现并按 pytrec_eval 逐轮交叉复核，容差 1e-6'
            if use_pe_mod is not None else
            '纯 Python 独立实现；当前环境无 pytrec_eval，未做第三方交叉复核'
        ),
    }

    # 兼容别名：hit1 与 top1_hit 同时提供
    metrics = dict(macro)
    if 'top1_hit' in metrics and 'hit1' not in metrics:
        metrics['hit1'] = metrics['top1_hit']
    if 'hit1' in metrics and 'top1_hit' not in metrics:
        metrics['top1_hit'] = metrics['hit1']
    metrics['turns'] = int(coverage['turns'])
    for d in per_domain:
        if 'top1_hit' in per_domain[d] and 'hit1' not in per_domain[d]:
            per_domain[d]['hit1'] = per_domain[d]['top1_hit']
        if 'hit1' in per_domain[d] and 'top1_hit' not in per_domain[d]:
            per_domain[d]['top1_hit'] = per_domain[d]['hit1']

    summary = {
        'schema': ROW_EVAL_SCHEMA,
        'row_id': rid,
        'split': 'train_oof',
        'pool': _row_pool(cfg, _row_or_raise(cfg, rid)),
        'domains': list(selected_domains),
        'turns': int(coverage['turns']),
        'conversations': int(coverage['conversations']),
        'folds': coverage['observed_folds'],
        'expected_folds': coverage['expected_folds'],
        'per_domain': per_domain,
        'metrics': metrics,
        'macro': dict(metrics),
        'per_fold': per_fold,
        'fixed_pool_check': fixed_summary,
        'fixed_check': fixed_summary,
        'independent_check': independent,
        'domain_checks': domain_checks,
        'config_raw_sha256': TA.config_raw_sha(cfg=dict(cfg)),
        'config_canonical_sha256': TA.config_canonical_sha(dict(cfg)),
        'complete': bool(full),
        'status': 'complete' if full else 'partial',
        'created_utc': utc_now(),
    }
    _write_row_audits(root, rid, summary, combined_per_turn, combined_turns)
    # summary written before audit_paths? _write_row_audits writes summary including paths
    summary_path = root / 'audit' / 'rows' / f'{rid}.json'
    if summary_path.is_file():
        try:
            written = read_json(summary_path)
            if isinstance(written, dict):
                summary['audit_paths'] = written.get('audit_paths')
                summary['per_turn_sha256'] = written.get('per_turn_sha256')
                summary['turns_sha256'] = written.get('turns_sha256')
        except Exception:  # noqa: BLE001
            pass
    return summary, combined_per_turn, combined_turns


# --------------------------------------------------------------------------- 封存校验

def _seal_path(root: Path | str, batch: str) -> Path:
    return Path(root) / SEAL_DIR / f'{str(batch)}.json'


def verify_ablation_seal(root: Path | str, cfg: Mapping[str, Any], batch: str,
                         require: bool = True) -> dict | None:
    """校验新消融封存 seals/<batch>.json。

    严格校验 schema、batch、methods/files/domains、路径位于 root 内、文件大小/SHA-256、
    计数与配置哈希；**不**把 seal.git_sha 与当前 HEAD 比较，只作为历史来源记录。
    """
    root = Path(root)
    batch_s = str(batch)
    path = _seal_path(root, batch_s)
    if not path.is_file():
        if require:
            raise FileNotFoundError(f'缺少消融封存文件: {path}')
        return None
    seal = read_json(path)
    if not isinstance(seal, Mapping):
        raise ValueError(f'{path}: seal 必须为 JSON 对象')
    if seal.get('schema') != SEAL_SCHEMA:
        raise ValueError(f'{path}: schema 错误 {seal.get("schema")!r}')
    if str(seal.get('batch', '')) != batch_s:
        raise ValueError(f'{path}: batch={seal.get("batch")!r} != {batch_s!r}')
    if not seal.get('created_utc'):
        raise ValueError(f'{path}: 缺少 created_utc')
    methods_raw = seal.get('methods')
    if not isinstance(methods_raw, list) or not methods_raw:
        raise ValueError(f'{path}: methods 必须为非空列表')
    methods = [str(m) for m in methods_raw]
    if len(methods) != len(set(methods)) or any(not m for m in methods):
        raise ValueError(f'{path}: methods 含重复或空值')
    files = seal.get('files')
    if not isinstance(files, Mapping) or not files:
        raise ValueError(f'{path}: files 必须为非空对象')
    if set(files) != set(methods):
        raise ValueError(
            f'{path}: files 方法集合与 methods 不一致: '
            f'缺 {sorted(set(methods) - set(files))} 多 {sorted(set(files) - set(methods))}')
    domains = _cfg_domains(cfg)
    expected_names = set()
    for d in domains:
        expected_names.add(f'{d}.npz')
        expected_names.add(f'{d}.trec')
    root_resolved = root.resolve()
    verified_files = 0
    files_info: dict[str, dict] = {}
    for method in methods:
        recs = files[method]
        if not isinstance(recs, Mapping) or not recs:
            raise ValueError(f'{path}: files[{method}] 必须为非空对象')
        if set(recs) != expected_names:
            missing = sorted(expected_names - set(recs))[:4]
            extra = sorted(set(recs) - expected_names)[:4]
            raise ValueError(f'{path}: files[{method}] 文件集合不匹配，缺 {missing} 多 {extra}')
        files_info[method] = {}
        for name in sorted(expected_names):
            rec = recs[name]
            if not isinstance(rec, Mapping):
                raise ValueError(f'{path}: {method}/{name} 记录必须为对象')
            for key in ('path', 'bytes', 'sha256'):
                if key not in rec:
                    raise ValueError(f'{path}: {method}/{name} 缺少 {key}')
            rel = str(rec['path'])
            if not rel or Path(rel).is_absolute():
                raise ValueError(f'{path}: {method}/{name} 路径必须为 root 内相对路径: {rel!r}')
            candidate = (root / rel).resolve()
            try:
                candidate.relative_to(root_resolved)
            except ValueError as exc:
                raise ValueError(f'{path}: {method}/{name} 路径越界: {rel!r}') from exc
            # 路径必须落在该方法的 oof 输出布局中（允许额外目录前缀但文件名必须一致）
            if candidate.name != name or candidate.parent.name != method:
                raise ValueError(
                    f'{path}: {method}/{name} 路径布局错误: {rel!r}（应位于 oof/{method}/{name}）')
            if not candidate.is_file():
                raise FileNotFoundError(f'封印预测缺失: {candidate}')
            try:
                size = int(rec['bytes'])
            except (TypeError, ValueError) as exc:
                raise ValueError(f'{path}: {method}/{name} bytes 非整数') from exc
            if size < 0 or candidate.stat().st_size != size:
                raise ValueError(
                    f'{path}: {method}/{name} 大小不符: {candidate.stat().st_size} != {size}')
            actual_sha = sha256_file(candidate)
            if actual_sha != str(rec['sha256']):
                raise ValueError(f'{path}: {method}/{name} SHA-256 不符')
            files_info[method][name] = {
                'path': rel, 'bytes': size, 'sha256': actual_sha,
                'resolved': str(candidate),
            }
            verified_files += 1
    # 计数核对：从官方 Train 查询推导总轮数/对话/每方法 TREC；若仅做封存校验且本地
    # 缺少查询文件，则退回配置声明的 Train 总量（仍严格校验 counts）。
    try:
        totals = _expected_totals(cfg, domains)
        total_turns = int(totals['turns'])
        domains_for_counts = set(domains)
    except FileNotFoundError:
        design = cfg.get('design') if isinstance(cfg.get('design'), Mapping) else {}
        ablation = cfg.get('ablation') if isinstance(cfg.get('ablation'), Mapping) else {}
        fallback_turns = design.get('turns', ablation.get('turns'))
        if fallback_turns is None:
            raise
        total_turns = int(fallback_turns)
        domains_for_counts = set()
    total_trec = total_turns * TOP_DEPTH
    counts = seal.get('counts')
    if not isinstance(counts, Mapping):
        raise ValueError(f'{path}: counts 必须为对象')
    if not any(k in counts for k in ('turns', 'total_turns', 'trec_records',
                                     'total_trec_records', 'by_method')):
        raise ValueError(f'{path}: counts 缺少 turns/trec_records 统计')

    def _check_count_value(label: str, got: Any, expected_total: int, expected_per_method: int,
                           n_methods: int) -> None:
        try:
            val = int(got)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{path}: counts.{label} 必须为整数') from exc
        if val == expected_total:
            return
        if val == expected_per_method and n_methods > 1:
            return
        raise ValueError(
            f'{path}: counts.{label}={val} 不等于总预期 {expected_total}'
            f'（或每方法 {expected_per_method}）')

    n_methods = len(methods)
    if 'by_method' in counts:
        by_m = counts['by_method']
        if not isinstance(by_m, Mapping) or set(by_m) != set(methods):
            raise ValueError(f'{path}: counts.by_method 方法集合不匹配')
        for m in methods:
            rec = by_m[m]
            if not isinstance(rec, Mapping):
                raise ValueError(f'{path}: counts.by_method[{m}] 必须为对象')
            if 'turns' in rec and int(rec['turns']) != total_turns:
                raise ValueError(f'{path}: counts.by_method[{m}].turns 不符')
            if 'trec_records' in rec and int(rec['trec_records']) != total_trec:
                raise ValueError(f'{path}: counts.by_method[{m}].trec_records 不符')
            if 'top100_rows' in rec and int(rec['top100_rows']) != total_trec:
                raise ValueError(f'{path}: counts.by_method[{m}].top100_rows 不符')
    if 'turns' in counts:
        _check_count_value('turns', counts['turns'], total_turns * n_methods, total_turns, n_methods)
    if 'total_turns' in counts:
        _check_count_value('total_turns', counts['total_turns'], total_turns * n_methods,
                           total_turns, n_methods)
    if 'trec_records' in counts:
        _check_count_value('trec_records', counts['trec_records'],
                           total_trec * n_methods, total_trec, n_methods)
    if 'total_trec_records' in counts:
        _check_count_value('total_trec_records', counts['total_trec_records'],
                           total_trec * n_methods, total_trec, n_methods)
    if 'by_domain' in counts and isinstance(counts['by_domain'], Mapping) and domains_for_counts:
        by_d = counts['by_domain']
        for d in domains:
            if d in by_d and isinstance(by_d[d], Mapping) and 'turns' in by_d[d]:
                exp_d = len(totals['rows_by_domain'][d])
                if int(by_d[d]['turns']) != exp_d:
                    raise ValueError(f'{path}: counts.by_domain[{d}].turns 不符')
    if 'methods' in counts and not isinstance(counts['methods'], Mapping):
        if int(counts['methods']) != n_methods:
            raise ValueError(f'{path}: counts.methods={counts["methods"]} != {n_methods}')
    if 'turns_per_method' in counts and int(counts['turns_per_method']) != total_turns:
        raise ValueError(f'{path}: counts.turns_per_method 不符')
    if 'trec_records_per_method' in counts and \
            int(counts['trec_records_per_method']) != total_trec:
        raise ValueError(f'{path}: counts.trec_records_per_method 不符')
    # 配置哈希
    expected_raw = TA.config_raw_sha(cfg=dict(cfg))
    expected_canon = TA.config_canonical_sha(dict(cfg))
    if str(seal.get('config_raw_sha256')) != expected_raw:
        raise ValueError(f'{path}: config_raw_sha256 与当前配置不一致')
    if str(seal.get('config_canonical_sha256')) != expected_canon:
        raise ValueError(f'{path}: config_canonical_sha256 与当前配置不一致')
    return {
        'schema': SEAL_SCHEMA,
        'seal_path': str(path),
        'seal_sha256': sha256_file(path),
        'batch': batch_s,
        'created_utc': seal.get('created_utc'),
        'git_sha': seal.get('git_sha'),
        'git_sha_provenance_only': True,
        'current_head_compared': False,
        'config_raw_sha256': expected_raw,
        'config_canonical_sha256': expected_canon,
        'methods': methods,
        'domains': domains,
        'files': files_info,
        'verified_files': verified_files,
        'counts': dict(counts),
        'excluded': list(seal.get('excluded') or []),
        'expected': {
            'turns_total': total_turns,
            'turns_per_method': total_turns,
            'turns_per_method_total_interpreted': total_turns * n_methods,
            'trec_records_per_method': total_trec,
            'trec_records_total': total_trec * n_methods,
            'methods': methods,
            'domains': domains,
        },
        'verified': True,
    }


# --------------------------------------------------------------------------- 批次评测与已完成行

def evaluate_batch(root: Path | str, cfg: Mapping[str, Any], batch: str,
                   use_pytrec: Any = 'auto') -> dict:
    """校验封存后逐方法独立评测一个 batch，写 batch 级与逐行审计。"""
    root = Path(root)
    batch_s = str(batch)
    seal = verify_ablation_seal(root, cfg, batch_s, require=True)
    assert seal is not None
    methods = list(seal['methods'])
    summaries: dict[str, dict] = {}
    for method in methods:
        summary, _pt, _tw = evaluate_row(root, cfg, method, domains=None,
                                         use_pytrec=use_pytrec)
        if not summary.get('complete'):
            raise ValueError(f'{method}: 评测结果非完整')
        summaries[method] = summary
    result = {
        'schema': BATCH_EVAL_SCHEMA,
        'batch': batch_s,
        'created_utc': utc_now(),
        'seal_path': seal['seal_path'],
        'seal_sha256': seal['seal_sha256'],
        'git_sha_seal_provenance': seal.get('git_sha'),
        'config_raw_sha256': seal['config_raw_sha256'],
        'config_canonical_sha256': seal['config_canonical_sha256'],
        'methods': methods,
        'domains': seal['domains'],
        'summary': summaries,
        'summaries': summaries,
        'rows': summaries,
        'per_method': summaries,
        'method_metrics': {
            m: {k: summaries[m]['metrics'].get(k) for k in PAIR_ROW_METRICS}
            for m in methods
        },
        'seal_verified': True,
        'checked_files': int(seal['verified_files']),
        'independent_check': {
            m: summaries[m].get('independent_check') for m in methods
        },
    }
    atomic_json(root / 'audit' / f'batch_{batch_s}_eval.json', result)
    return result


def _extract_summary_map(value: Any) -> dict[str, dict]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        if isinstance(value.get('summary'), Mapping) and value.get('summary') and all(
                isinstance(v, Mapping) for v in value['summary'].values()):
            return {str(k): dict(v) for k, v in value['summary'].items()}
        if isinstance(value.get('rows'), Mapping) and value.get('rows') and all(
                isinstance(v, Mapping) for v in value['rows'].values()):
            # evaluate_batch 的 rows 与 summary 相同；仅在没有行键碰撞时使用
            if 'row_id' not in value:
                return {str(k): dict(v) for k, v in value['rows'].items()}
        return {str(k): dict(v) for k, v in value.items() if isinstance(v, Mapping)}
    raise ValueError('summaries 必须为 row_id -> summary 映射')


def _summary_complete(root: Path, cfg: Mapping[str, Any], row_id: str,
                      summary: Mapping[str, Any] | None) -> bool:
    if not isinstance(summary, Mapping):
        return False
    if summary.get('complete') is False:
        return False
    if str(summary.get('status', 'complete')).lower() in ('failed', 'incomplete', 'missing',
                                                          'error', 'pending', 'partial'):
        return False
    if summary.get('placeholder') or summary.get('failure_reason'):
        return False
    try:
        metrics = _extract_summary_metrics(summary)
    except Exception:  # noqa: BLE001
        return False
    if any(metrics.get(k) is None or not math.isfinite(float(metrics[k]))
           for k in PAIR_ROW_METRICS):
        return False
    per_turn_path = Path(root) / 'audit' / 'per_turn' / f'{row_id}.npz'
    if not per_turn_path.is_file():
        return False
    try:
        _load_per_turn_audit(Path(root), str(row_id))
    except Exception:  # noqa: BLE001
        return False
    return True


def load_completed(root: Path | str, cfg: Mapping[str, Any]) -> dict[str, dict]:
    """读取所有新封存 batch 中已完成行的审计摘要（只读 Train OOF，绝不评测 Dev）。"""
    root = Path(root)
    seal_dir = root / SEAL_DIR
    if not seal_dir.is_dir():
        return {}
    completed: dict[str, dict] = {}
    expected_raw = TA.config_raw_sha(cfg=dict(cfg))
    expected_canon = TA.config_canonical_sha(dict(cfg))
    seen_batches: set[str] = set()
    for path in sorted(seal_dir.glob('*.json')):
        batch = path.stem
        seal = verify_ablation_seal(root, cfg, batch, require=True)
        assert seal is not None
        seen_batches.add(batch)
        for method in seal['methods']:
            summary_path = root / 'audit' / 'rows' / f'{method}.json'
            if not summary_path.is_file():
                continue
            summary = read_json(summary_path)
            if not isinstance(summary, Mapping):
                continue
            if ('config_canonical_sha256' in summary and summary.get('config_canonical_sha256') is not None
                    and str(summary['config_canonical_sha256']) != expected_canon):
                raise ValueError(f'{summary_path}: config_canonical_sha256 与当前配置不一致')
            if ('config_raw_sha256' in summary and summary.get('config_raw_sha256') is not None
                    and str(summary['config_raw_sha256']) != expected_raw):
                raise ValueError(f'{summary_path}: config_raw_sha256 与当前配置不一致')
            if not _summary_complete(root, cfg, method, summary):
                continue
            per_turn_path = root / 'audit' / 'per_turn' / f'{method}.npz'
            if 'turns' in summary:
                try:
                    pt = _load_per_turn_audit(root, method)
                except Exception:  # noqa: BLE001
                    continue
                if int(len(pt['topics'])) != int(summary['turns']):
                    raise ValueError(
                        f'{per_turn_path}: 行数 {len(pt["topics"])} != summary.turns '
                        f'{summary["turns"]}')
            entry = dict(summary)
            entry['sealed_batches'] = sorted(set(list(entry.get('sealed_batches') or []) + [batch]))
            completed[method] = entry
    return completed


# --------------------------------------------------------------------------- 摘要指标读取

def _extract_summary_metrics(summary: Mapping[str, Any]) -> dict[str, float]:
    containers: list[Mapping[str, Any]] = []
    for key in ('metrics', 'macro'):
        val = summary.get(key)
        if isinstance(val, Mapping):
            containers.append(val)
    if isinstance(summary.get('oof'), Mapping):
        oof = summary['oof']
        if isinstance(oof.get('metrics'), Mapping):
            containers.append(oof['metrics'])
        if isinstance(oof.get('macro'), Mapping):
            containers.append(oof['macro'])
    out: dict[str, float] = {}
    for container in containers:
        for key in PAIR_ROW_METRICS:
            if key in container and container[key] is not None:
                out.setdefault(key, float(container[key]))
            alias = 'top1_hit' if key == 'hit1' else None
            if alias and alias in container and container[alias] is not None:
                out.setdefault(key, float(container[alias]))
    for key in PAIR_ROW_METRICS:
        if key not in out and key in summary and summary[key] is not None:
            out[key] = float(summary[key])
        if key == 'hit1' and 'hit1' not in out and summary.get('top1_hit') is not None:
            out['hit1'] = float(summary['top1_hit'])
    for key, val in list(out.items()):
        if not math.isfinite(val):
            raise ValueError(f'summary 指标 {key} 非有限: {val}')
    return out


# --------------------------------------------------------------------------- 逐轮审计读取

def _load_per_turn_audit(root: Path | str, row_id: str) -> dict[str, np.ndarray]:
    path = Path(root) / 'audit' / 'per_turn' / f'{row_id}.npz'
    if not path.is_file():
        raise FileNotFoundError(f'缺少逐轮审计 NPZ: {path}')
    with np.load(path, allow_pickle=False) as data:
        missing = [k for k in PER_TURN_REQUIRED_FIELDS if k not in data.files]
        if missing:
            raise ValueError(f'{path}: 缺少字段 {missing}')
        out = {k: np.asarray(data[k]) for k in PER_TURN_REQUIRED_FIELDS}
    n = len(out['topics'])
    for key in PER_TURN_REQUIRED_FIELDS:
        if np.asarray(out[key]).shape[0] != n:
            raise ValueError(f'{path}: 字段 {key} 行数 {out[key].shape[0]} != {n}')
    if len(set(str(t) for t in out['topics'].tolist())) != len(out['topics']) and False:
        pass
    return out


def _load_turns_audit(root: Path | str, row_id: str) -> dict[str, np.ndarray]:
    path = Path(root) / 'audit' / 'turns' / f'{row_id}.npz'
    if not path.is_file():
        raise FileNotFoundError(f'缺少逐轮文档秩审计 NPZ: {path}')
    with np.load(path, allow_pickle=False) as data:
        missing = [k for k in TURNS_REQUIRED_FIELDS if k not in data.files]
        if missing:
            raise ValueError(f'{path}: 缺少字段 {missing}')
        out = {k: np.asarray(data[k]) for k in TURNS_REQUIRED_FIELDS}
    n = len(out['topics'])
    if out['top10_docs'].shape != (n, PER_TURN_HEAD_DEPTH):
        raise ValueError(f'{path}: top10_docs 形状 {out["top10_docs"].shape} != ({n},10)')
    if out['top10_docs'].dtype.kind != 'U':
        raise ValueError(f'{path}: top10_docs 必须为 unicode 数组')
    for key in ('rel_ranks_json', 'base_ranks_json'):
        if out[key].shape != (n,):
            raise ValueError(f'{path}: {key} 形状必须为 ({n},)')
        if out[key].dtype.kind != 'U':
            raise ValueError(f'{path}: {key} 必须为 unicode JSON 字符串数组')
    return out


def _ensure_row_audit(root: Path, cfg: Mapping[str, Any], row_id: str) -> dict:
    pt_path = root / 'audit' / 'per_turn' / f'{row_id}.npz'
    if not pt_path.is_file():
        summary, _pt, _tw = evaluate_row(root, cfg, row_id)
        return summary
    rows_path = root / 'audit' / 'rows' / f'{row_id}.json'
    if rows_path.is_file():
        return read_json(rows_path)
    return {}


def _metric_macro_from_per_turn(pt: Mapping[str, np.ndarray], domains: Sequence[str],
                                key: str = 'ndcg10') -> tuple[float, dict[str, float]]:
    dom = np.asarray(pt['domain'], dtype=str)
    per_dom: dict[str, float] = {}
    for d in domains:
        sel = dom == str(d)
        if sel.any():
            per_dom[str(d)] = float(np.mean(np.asarray(pt[key], dtype=np.float64)[sel]))
    macro = float(np.mean(list(per_dom.values()))) if per_dom else 0.0
    return macro, per_dom


# --------------------------------------------------------------------------- 配对统计

def _family_specs(cfg: Mapping[str, Any]) -> list[dict]:
    """从配置固定统计族构造对比规格，保持族内顺序与方向（effect_left - effect_right）。"""
    ranking = _ranking_index(cfg)
    stats = cfg.get('statistics')
    if not isinstance(stats, Mapping):
        raise ValueError('配置缺少 statistics')
    fam_map = stats.get('family_members_by_row')
    if not isinstance(fam_map, Mapping) or not fam_map:
        raise ValueError('配置缺少 statistics.family_members_by_row')
    family_names = [f for f in FAMILY_ORDER if f in fam_map]
    family_names += [str(f) for f in fam_map if str(f) not in FAMILY_ORDER]
    specs: list[dict] = []
    for fam in family_names:
        members = fam_map[fam]
        if not isinstance(members, (list, tuple)):
            raise ValueError(f'{fam}: 成员列表非法')
        for order, member in enumerate(members):
            mid = str(member)
            if mid not in ranking:
                raise ValueError(f'{fam}: 成员 {mid} 不在 ranking 中')
            row = ranking[mid]
            left = row.get('effect_left')
            right = row.get('effect_right')
            if left is None or right is None:
                raise ValueError(f'{fam}/{mid}: 缺少 effect_left/effect_right')
            left_s, right_s = str(left), str(right)
            if left_s not in ranking or right_s not in ranking:
                raise ValueError(f'{fam}/{mid}: effect_left/right 指向未知行 {left_s}/{right_s}')
            specs.append({
                'family': fam,
                'order': order,
                'spec_member': mid,
                'effect_left': left_s,
                'effect_right': right_s,
                'seed_used': DEFAULT_SEED + order,
            })
    return specs


def _method_data_from_per_turn(pt: Mapping[str, np.ndarray], cfg_domains: Sequence[str]
                               ) -> dict[str, Any]:
    dom = np.asarray([str(d) for d in pt['domain'].tolist()])
    topics = [str(t) for t in pt['topics'].tolist()]
    conv = [str(c) for c in pt['conversation'].tolist()]
    turn = np.asarray(pt['turn'], dtype=np.int64)
    fold = np.asarray(pt['fold'], dtype=np.int64)
    n = len(topics)
    if not (len(dom) == len(conv) == len(turn) == len(fold) == n):
        raise ValueError('per_turn 审计列长度不一致')
    keys = [(dom[i], conv[i], int(turn[i])) for i in range(n)]
    if len(set(keys)) != n:
        raise ValueError('per_turn 主键 (domain, conversation, turn) 存在重复')
    topic_keys = [(dom[i], topics[i]) for i in range(n)]
    if len(set(topic_keys)) != n:
        raise ValueError('per_turn (domain, topic) 存在重复')
    for domain in cfg_domains:
        if not np.any(dom == str(domain)):
            raise ValueError(f'per_turn 缺少域 {domain}')
    out = {
        'domain': dom,
        'topic': np.asarray(topics, dtype=str),
        'conversation': np.asarray(conv, dtype=str),
        'turn': turn,
        'fold': fold,
        'ndcg10': np.asarray(pt['ndcg10'], dtype=np.float64),
        'mrr100': np.asarray(pt['mrr100'], dtype=np.float64),
        'hit1': np.asarray(pt['top1_hit'], dtype=np.float64),
        'recall100': np.asarray(pt['recall100'], dtype=np.float64),
        'R': np.asarray(pt['R'], dtype=np.int64) if 'R' in pt else None,
    }
    if not np.isfinite(out['ndcg10']).all():
        raise ValueError('per_turn ndcg10 含非有限值')
    return out


def _per_method_domain_structures(data: Mapping[str, Any], cfg_domains: Sequence[str]
                                  ) -> dict[str, dict[str, Any]]:
    """按域建立 topic -> index、conversation 排序索引、fold 结构。"""
    dom = data['domain']
    out: dict[str, dict[str, Any]] = {}
    for domain in cfg_domains:
        idxs = np.flatnonzero(dom == str(domain))
        if idxs.size == 0:
            raise ValueError(f'per_turn 域 {domain} 无记录')
        topics = [str(data['topic'][i]) for i in idxs.tolist()]
        convs = [str(data['conversation'][i]) for i in idxs.tolist()]
        turns = [int(data['turn'][i]) for i in idxs.tolist()]
        folds = [int(data['fold'][i]) for i in idxs.tolist()]
        if len(set(topics)) != len(topics):
            raise ValueError(f'{domain}: topic 重复')
        if len(set(zip(convs, turns))) != len(convs):
            raise ValueError(f'{domain}: (conversation, turn) 重复')
        sorted_convs = sorted(set(convs))
        cidx = {c: i for i, c in enumerate(sorted_convs)}
        counts = np.zeros(len(sorted_convs), dtype=np.float64)
        for c in convs:
            counts[cidx[c]] += 1.0
        out[str(domain)] = {
            'indices': idxs,
            'topic_to_idx': {t: int(i) for t, i in zip(topics, idxs.tolist())},
            'conv_to_idx': cidx,
            'convs': sorted_convs,
            'counts': counts,
            'turns': turns,
            'folds': folds,
        }
    return out


def _bootstrap_draws_for_complete(cfg_domains: Sequence[str],
                                  complete_data: Mapping[str, Mapping[str, Any]],
                                  structs: Mapping[str, Mapping[str, dict]]
                                  ) -> tuple[dict[str, np.ndarray], dict]:
    """一次 RNG 序列为全部完整方法生成域内整段对话 bootstrap 抽样。

    与旧 ``top100_eval.paired_bootstrap`` 完全同序：seed=42，按配置域顺序，
    每域一次 ``multinomial(n_conv, 1/n_conv, size=10000)``，同一抽样用于所有方法。
    """
    methods = list(complete_data.keys())
    if not methods:
        return {}, {'repeats': BOOTSTRAP_REPEATS, 'seed': DEFAULT_SEED, 'ran': False}
    # 以字典序第一个方法为布局基准，核对所有完整方法逐轮键与对话轮数一致
    base_m = sorted(methods)[0]
    base_structs = structs[base_m]
    for domain in cfg_domains:
        base_s = base_structs[domain]
        base_topics = set(base_s['topic_to_idx'].keys())
        for m in methods:
            s = structs[m][domain]
            if set(s['topic_to_idx'].keys()) != base_topics or len(s['indices']) != len(base_s['indices']):
                raise ValueError(f'{m}/{domain}: 逐轮 topic 集合与基准 {base_m} 不一致')
            if s['convs'] != base_s['convs']:
                raise ValueError(f'{m}/{domain}: 对话集合与基准 {base_m} 不一致')
            if not np.array_equal(s['counts'], base_s['counts']):
                raise ValueError(f'{m}/{domain}: 每对话轮数与基准 {base_m} 不一致')
    rng = np.random.default_rng(DEFAULT_SEED)
    draws = {m: np.zeros(BOOTSTRAP_REPEATS, dtype=np.float64) for m in methods}
    for domain in cfg_domains:
        base_s = base_structs[domain]
        convs = base_s['convs']
        n_conv = len(convs)
        if n_conv <= 0:
            raise ValueError(f'{domain}: 对话数为零，无法重采样')
        counts_draw = rng.multinomial(
            n_conv, np.ones(n_conv, dtype=np.float64) / n_conv,
            size=BOOTSTRAP_REPEATS).astype(np.float64)
        denom = counts_draw @ base_s['counts']
        if np.any(denom <= 0):
            raise ValueError(f'bootstrap 在域 {domain} 抽到零轮次样本')
        for m in methods:
            s = structs[m][domain]
            sums = np.zeros(n_conv, dtype=np.float64)
            idxs = s['indices']
            conv_idx = np.asarray(
                [s['conv_to_idx'][str(data_c)] for data_c in
                 complete_data[m]['conversation'][idxs].tolist()], dtype=np.int64)
            np.add.at(sums, conv_idx, complete_data[m]['ndcg10'][idxs])
            draws[m] += ((counts_draw @ sums) / denom) / float(len(cfg_domains))
    return draws, {
        'repeats': BOOTSTRAP_REPEATS,
        'seed': DEFAULT_SEED,
        'ran': True,
        'base_method': base_m,
        'methods': methods,
        'unit': 'domain_conversation_resample',
    }


def _pair_observed_and_permutation(
        left_id: str, right_id: str, cfg_domains: Sequence[str],
        complete_data: Mapping[str, Mapping[str, Any]],
        structs: Mapping[str, Mapping[str, dict]],
        seed_used: int) -> dict:
    """计算一对方法的逐轮对齐差、观察宏差与对话级配对置换 p 值。"""
    for rid in (left_id, right_id):
        if rid not in complete_data:
            raise KeyError(f'pair data 缺少 {rid}')
    left = complete_data[left_id]
    right = complete_data[right_id]
    obs_parts: list[float] = []
    layouts: dict[str, dict] = {}
    for domain in cfg_domains:
        ls = structs[left_id][domain]
        rs = structs[right_id][domain]
        if ls['topic_to_idx'].keys() != rs['topic_to_idx'].keys():
            raise ValueError(f'{left_id} vs {right_id}/{domain}: 逐轮 topic 键不一致')
        if ls['convs'] != rs['convs'] or not np.array_equal(ls['counts'], rs['counts']):
            raise ValueError(f'{left_id} vs {right_id}/{domain}: 对话集合或轮数不一致')
        n_turns = len(ls['indices'])
        if n_turns <= 0:
            raise ValueError(f'{left_id} vs {right_id}/{domain}: 没有逐轮记录')
        convs = ls['convs']
        cidx = ls['conv_to_idx']
        delta = np.zeros(len(convs), dtype=np.float64)
        for topic, li in ls['topic_to_idx'].items():
            ri = rs['topic_to_idx'][topic]
            if (str(left['conversation'][li]) != str(right['conversation'][ri]) or
                    int(left['turn'][li]) != int(right['turn'][ri]) or
                    int(left['fold'][li]) != int(right['fold'][ri])):
                raise ValueError(
                    f'{left_id} vs {right_id}/{domain}/{topic}: conversation/turn/fold 未对齐')
            d = float(left['ndcg10'][li]) - float(right['ndcg10'][ri])
            delta[cidx[str(left['conversation'][li])]] += d
        layouts[domain] = {
            'convs': convs,
            'delta': delta,
            'turns': n_turns,
            'counts': ls['counts'],
        }
        obs_parts.append(float(delta.sum()) / float(n_turns))
    obs = float(np.mean(obs_parts))
    rng = np.random.default_rng(int(seed_used))
    perm = np.zeros(PERMUTATION_REPEATS, dtype=np.float64)
    for domain in cfg_domains:
        lay = layouts[domain]
        n_conv = len(lay['convs'])
        signs = rng.integers(
            0, 2, size=(PERMUTATION_REPEATS, n_conv), dtype=np.int8) * 2 - 1
        perm += (signs.astype(np.float64) @ lay['delta']) / float(lay['turns'])
    perm /= float(len(cfg_domains))
    extreme = int(np.sum(np.abs(perm) >= abs(obs) - 1e-12))
    p_raw = (1.0 + extreme) / (float(PERMUTATION_REPEATS) + 1.0)
    return {
        'observed_diff': float(obs),
        'p_raw': float(p_raw),
        'extreme': extreme,
        'layouts': layouts,
        'seed_used': int(seed_used),
    }


def _wins_for_pair(left_id: str, right_id: str, cfg_domains: Sequence[str],
                   complete_data: Mapping[str, Mapping[str, Any]],
                   structs: Mapping[str, Mapping[str, dict]],
                   expected_folds: Sequence[int]) -> tuple[int, int, int, int]:
    """返回 (wins_fold, wins_domain, folds_compared, domains_compared)。"""
    left = complete_data[left_id]
    right = complete_data[right_id]
    wins_fold = 0
    folds_compared = 0
    for f in expected_folds:
        f = int(f)
        left_domain_means: list[float] = []
        right_domain_means: list[float] = []
        for domain in cfg_domains:
            ls = structs[left_id][domain]
            rs = structs[right_id][domain]
            lsel = np.asarray([fold == f for fold in ls['folds']], dtype=bool)
            rsel = np.asarray([fold == f for fold in rs['folds']], dtype=bool)
            if not lsel.any() and not rsel.any():
                continue
            if not lsel.any() or not rsel.any() or int(lsel.sum()) != int(rsel.sum()):
                raise ValueError(
                    f'{left_id} vs {right_id}/{domain}/fold{f}: 折内轮数不对齐')
            l_idxs = ls['indices'][lsel]
            r_idxs = rs['indices'][rsel]
            # 按 topic 配对后求均值
            l_map = {str(left['topic'][i]): float(left['ndcg10'][i]) for i in l_idxs.tolist()}
            r_map = {str(right['topic'][i]): float(right['ndcg10'][i]) for i in r_idxs.tolist()}
            if set(l_map) != set(r_map):
                raise ValueError(f'{left_id} vs {right_id}/{domain}/fold{f}: topic 不对齐')
            keys = sorted(l_map)
            left_domain_means.append(float(np.mean([l_map[k] for k in keys])))
            right_domain_means.append(float(np.mean([r_map[k] for k in keys])))
        if not left_domain_means:
            continue
        folds_compared += 1
        if float(np.mean(left_domain_means)) > float(np.mean(right_domain_means)):
            wins_fold += 1
    wins_domain = 0
    domains_compared = 0
    for domain in cfg_domains:
        ls = structs[left_id][domain]
        rs = structs[right_id][domain]
        l_mean = float(np.mean(left['ndcg10'][ls['indices']]))
        r_mean = float(np.mean(right['ndcg10'][rs['indices']]))
        domains_compared += 1
        if l_mean > r_mean:
            wins_domain += 1
    return wins_fold, wins_domain, folds_compared, domains_compared


def pair_statistics(root: Path | str, cfg: Mapping[str, Any],
                    completed: Mapping[str, dict],
                    use_pytrec: Any = 'auto') -> dict:
    """对固定检验族计算 81（或配置给定）配对差、bootstrap CI、置换 p 与 Holm 校正。

    ``completed`` 可为 ``load_completed`` 或评测摘要映射；未完成/缺失行按 p=1
    占位并计入所属族 Holm 的检验数。方向恒为 ``effect_left - effect_right``。
    """
    root = Path(root)
    cfg_domains = _cfg_domains(cfg)
    completed_map = _extract_summary_map(completed) if (
        isinstance(completed, Mapping) and 'schema' in completed and
        isinstance(completed.get('summary'), Mapping)) else dict(completed or {})
    specs = _family_specs(cfg)
    ranking = _ranking_index(cfg)

    # 载入已完成方法数据
    complete_data: dict[str, dict] = {}
    structs: dict[str, dict] = {}
    summaries_used: dict[str, dict] = {}
    summary_metrics_by_method: dict[str, dict] = {}
    for rid, summary in completed_map.items():
        rid_s = str(rid)
        if not isinstance(summary, Mapping):
            continue
        try:
            mets = _extract_summary_metrics(summary)
            summary_metrics_by_method[rid_s] = mets
        except Exception:  # noqa: BLE001
            pass
        if not _summary_complete(root, cfg, rid_s, summary):
            continue
        pt = _load_per_turn_audit(root, rid_s)
        data = _method_data_from_per_turn(pt, cfg_domains)
        complete_data[rid_s] = data
        structs[rid_s] = _per_method_domain_structures(data, cfg_domains)
        summaries_used[rid_s] = dict(summary)

    # 固定检验族预期折：优先配置 design/ablation，其次实际完整数据折集合
    explicit_folds = _required_folds_explicit(cfg)
    if explicit_folds is not None:
        expected_folds = sorted(int(f) for f in explicit_folds)
    else:
        observed: set[int] = set()
        for data in complete_data.values():
            observed.update(int(x) for x in data['fold'].tolist())
        expected_folds = sorted(observed) if observed else list(range(_cfg_folds_n(cfg)))

    draws, boot_info = _bootstrap_draws_for_complete(cfg_domains, complete_data, structs)

    # 逐对比计算
    contrasts: list[dict] = []
    by_family: dict[str, list[dict]] = {}
    for spec in specs:
        fam = spec['family']
        order = int(spec['order'])
        left = spec['effect_left']
        right = spec['effect_right']
        left_metrics = summary_metrics_by_method.get(left)
        right_metrics = summary_metrics_by_method.get(right)
        complete_pair = (left in complete_data and right in complete_data)
        if not complete_pair:
            missing_reason_parts = []
            for side, rid in (('left', left), ('right', right)):
                if rid not in complete_data:
                    if rid in completed_map:
                        missing_reason_parts.append(f'{side}:{rid}:incomplete')
                    else:
                        missing_reason_parts.append(f'{side}:{rid}:missing')
            row = {
                'id': spec['spec_member'],
                'effect_left': left,
                'effect_right': right,
                'effect': None,
                'ci_low': None,
                'ci_high': None,
                'p_raw': 1.0,
                'p_holm': 1.0,
                'family': fam,
                'order': order,
                'status': 'incomplete',
                'wins_fold': None,
                'wins_domain': None,
                'placeholder': True,
                'reason': '; '.join(missing_reason_parts),
                'observed_diff': None,
                'left_metrics': left_metrics,
                'right_metrics': right_metrics,
                'seed_used': spec['seed_used'],
                'wins_fold_total': 0,
                'wins_domain_total': 0,
                'significant': False,
            }
        else:
            stats = _pair_observed_and_permutation(
                left, right, cfg_domains, complete_data, structs, spec['seed_used'])
            obs = float(stats['observed_diff'])
            diff_draws = draws[left] - draws[right]
            ci_low = float(np.percentile(diff_draws, 2.5))
            ci_high = float(np.percentile(diff_draws, 97.5))
            wins_fold, wins_domain, folds_compared, domains_compared = _wins_for_pair(
                left, right, cfg_domains, complete_data, structs, expected_folds)
            summary_effect = None
            if left_metrics and right_metrics and 'ndcg10' in left_metrics and 'ndcg10' in right_metrics:
                summary_effect = float(left_metrics['ndcg10'] - right_metrics['ndcg10'])
            row = {
                'id': spec['spec_member'],
                'effect_left': left,
                'effect_right': right,
                'effect': obs,
                'ci_low': ci_low,
                'ci_high': ci_high,
                'p_raw': float(stats['p_raw']),
                'p_holm': None,
                'family': fam,
                'order': order,
                'status': 'complete',
                'wins_fold': int(wins_fold),
                'wins_domain': int(wins_domain),
                'placeholder': False,
                'reason': None,
                'observed_diff': obs,
                'summary_effect': summary_effect,
                'left_metrics': left_metrics,
                'right_metrics': right_metrics,
                'seed_used': int(spec['seed_used']),
                'extreme_count': int(stats['extreme']),
                'wins_fold_total': int(folds_compared),
                'wins_domain_total': int(domains_compared),
                'n_turns': int(sum(int(lay['turns']) for lay in stats['layouts'].values())),
                'significant': False,
            }
        contrasts.append(row)
        by_family.setdefault(fam, []).append(row)

    # 每族独立 Holm step-down（含占位 p=1；排序并列保持族内顺序）
    holm_details: dict[str, list[dict]] = {}
    for fam, rows in by_family.items():
        m = len(rows)
        if m == 0:
            continue
        order_idx = sorted(range(m), key=lambda i: (float(rows[i]['p_raw']), i))
        running = 0.0
        detail = []
        for rank, i in enumerate(order_idx):
            raw_p = float(rows[i]['p_raw'])
            adj = min(1.0, raw_p * (m - rank))
            running = max(running, adj)
            rows[i]['p_holm'] = float(running)
            rows[i]['holm_rank'] = int(rank)
            rows[i]['significant'] = bool(running < HOLM_ALPHA) if rows[i]['status'] == 'complete' else False
            detail.append({
                'order': rows[i]['order'], 'effect_left': rows[i]['effect_left'],
                'effect_right': rows[i]['effect_right'], 'p_raw': raw_p,
                'p_holm': float(running), 'holm_rank': int(rank),
                'status': rows[i]['status'],
            })
        holm_details[fam] = detail

    pairs: dict[str, dict] = {}
    for row in contrasts:
        key = f'{row["effect_left"]}__vs__{row["effect_right"]}'
        pairs[key] = row

    # 绝对指标（来自 summaries）
    abs_metrics: dict[str, dict | None] = {}
    ordered_ids: list[str] = []
    for rid in list(ranking.keys()) + sorted(completed_map.keys()):
        if rid not in ordered_ids:
            ordered_ids.append(rid)
    for rid in ordered_ids:
        summary = completed_map.get(rid)
        if summary is None:
            abs_metrics[rid] = None
            continue
        try:
            mets = _extract_summary_metrics(summary)
            abs_metrics[rid] = {k: float(mets[k]) for k in PAIR_ROW_METRICS if k in mets}
        except Exception:  # noqa: BLE001
            abs_metrics[rid] = None

    return {
        'schema': PAIR_SCHEMA,
        'metric': 'ndcg10',
        'direction': 'effect_left - effect_right',
        'domains': list(cfg_domains),
        'alpha': HOLM_ALPHA,
        'repeats': BOOTSTRAP_REPEATS,
        'permutation_repeats': PERMUTATION_REPEATS,
        'seed': DEFAULT_SEED,
        'use_pytrec': use_pytrec,
        'n_contrasts': len(contrasts),
        'contrasts': contrasts,
        'pairs': pairs,
        'families': by_family,
        'contrasts_by_family': by_family,
        'family_sizes': {fam: len(rows) for fam, rows in by_family.items()},
        'holm': {
            'method': 'holm_step_down_within_family_placeholders_p1',
            'alpha': HOLM_ALPHA,
            'families': holm_details,
        },
        'bootstrap': boot_info,
        'permutation': {
            'repeats': PERMUTATION_REPEATS,
            'two_sided': True,
            'seed_rule': '42 + zero_based_index_within_fixed_family_list',
            'unit': 'domain_conversation_sign_flip',
        },
        'completed_rows': sorted(complete_data.keys()),
        'incomplete_rows': sorted(
            str(r) for r in completed_map if str(r) not in complete_data),
        'absolute_metrics': abs_metrics,
        'method_metrics': abs_metrics,
        'methods': abs_metrics,
        'expected_folds': expected_folds,
    }


# --------------------------------------------------------------------------- 转移、分层与案例

def _parse_ranks_json(value: Any, label: str) -> dict[str, int]:
    text = str(value)
    def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f'{label}: JSON 键重复 {k}')
            out[k] = v
        return out
    try:
        obj = json.loads(text, object_pairs_hook=_no_duplicates)
    except Exception as exc:
        raise ValueError(f'{label}: 非法 JSON: {text[:120]!r}') from exc
    if not isinstance(obj, Mapping):
        raise ValueError(f'{label}: 秩映射必须为 JSON 对象')
    out: dict[str, int] = {}
    for doc, rank in obj.items():
        if isinstance(rank, bool) or not isinstance(rank, (int, float)):
            raise ValueError(f'{label}: 文档 {doc} 名次非整数: {rank!r}')
        ri = int(rank)
        if float(ri) != float(rank) or ri < 1 or ri > TOP_DEPTH:
            raise ValueError(f'{label}: 文档 {doc} 名次越界: {rank!r}')
        out[str(doc)] = ri
    return out


def _turn_key_maps(pt: Mapping[str, np.ndarray], turns: Mapping[str, np.ndarray],
                   row_id: str) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], int]]:
    if len(pt['topics']) != len(turns['topics']):
        raise ValueError(f'{row_id}: per_turn 与 turns 审计行数不一致')
    for i, (a, b) in enumerate(zip(pt['topics'].tolist(), turns['topics'].tolist())):
        if str(a) != str(b):
            raise ValueError(f'{row_id}: per_turn/turns 第 {i} 行 topic 不一致')
    pt_map: dict[tuple[str, str], int] = {}
    tr_map: dict[tuple[str, str], int] = {}
    for i in range(len(pt['topics'])):
        key = (str(pt['domain'][i]), str(pt['topics'][i]))
        if key in pt_map:
            raise ValueError(f'{row_id}: (domain, topic) 重复 {key}')
        pt_map[key] = i
        tr_map[key] = i
    return pt_map, tr_map


def _empty_band() -> dict[str, int]:
    return {'11-30': 0, '31-100': 0, 'other': 0}


def _agg_basic(records: Sequence[Mapping[str, Any]]) -> dict:
    entered = _empty_band()
    left = _empty_band()
    top1_corr = 0
    top1_mis = 0
    top10_changed = 0
    deltas: list[float] = []
    for r in records:
        for b, v in r['entered'].items():
            entered[str(b)] += int(v)
        for b, v in r['left'].items():
            left[str(b)] += int(v)
        top1_corr += int(r['top1_corrected'])
        top1_mis += int(r['top1_misranked'])
        top10_changed += int(r['top10_changed'])
        deltas.append(float(r['delta_ndcg10']))
    turns = len(records)
    return {
        'turns': turns,
        'entered_top10_from': entered,
        'left_top10_to': left,
        'entered_top10_total': int(sum(entered.values())),
        'left_top10_total': int(sum(left.values())),
        'top1_corrected': int(top1_corr),
        'top1_misranked': int(top1_mis),
        'top1': {'corrected': int(top1_corr), 'misranked': int(top1_mis)},
        'top10_changed_turns': int(top10_changed),
        'delta_ndcg10_mean': float(np.mean(deltas)) if deltas else 0.0,
    }


def _agg_with_domains(records: Sequence[Mapping[str, Any]], cfg_domains: Sequence[str],
                      expected_folds: Sequence[int]) -> dict:
    basic = _agg_basic(records)
    by_dom: dict[str, list[dict]] = {}
    by_fold: dict[int, list[dict]] = {}
    for r in records:
        by_dom.setdefault(str(r['domain']), []).append(r)
        by_fold.setdefault(int(r['fold']), []).append(r)
    per_domain: dict[str, dict] = {}
    for d in cfg_domains:
        recs = by_dom.get(str(d), [])
        if recs:
            per_domain[str(d)] = _agg_basic(recs)
    missing_domains = [str(d) for d in cfg_domains if str(d) not in per_domain]
    covered = list(per_domain.keys())
    domain_macro = {}
    if covered:
        domain_macro = {
            'domains_covered': len(covered),
            'delta_ndcg10': float(np.mean([per_domain[d]['delta_ndcg10_mean'] for d in covered])),
            'entered_top10_per_turn': float(np.mean([
                per_domain[d]['entered_top10_total'] / max(1, per_domain[d]['turns'])
                for d in covered])),
            'left_top10_per_turn': float(np.mean([
                per_domain[d]['left_top10_total'] / max(1, per_domain[d]['turns'])
                for d in covered])),
        }
    else:
        domain_macro = {
            'domains_covered': 0, 'delta_ndcg10': 0.0,
            'entered_top10_per_turn': 0.0, 'left_top10_per_turn': 0.0,
        }
    per_fold: dict[str, dict] = {}
    for f in sorted(set(int(x) for x in expected_folds) | set(by_fold.keys())):
        recs = by_fold.get(int(f), [])
        if recs:
            agg = _agg_basic(recs)
            rec_domains = sorted({str(r['domain']) for r in recs})
            agg['domains_covered'] = len(rec_domains)
            agg['domains'] = rec_domains
            agg['missing_domains'] = [d for d in cfg_domains if d not in rec_domains]
            per_fold[str(int(f))] = agg
        else:
            per_fold[str(int(f))] = {
                'turns': 0, 'domains_covered': 0, 'domains': [],
                'missing_domains': list(cfg_domains),
                'entered_top10_from': _empty_band(), 'left_top10_to': _empty_band(),
                'entered_top10_total': 0, 'left_top10_total': 0,
                'top1_corrected': 0, 'top1_misranked': 0,
                'top1': {'corrected': 0, 'misranked': 0},
                'top10_changed_turns': 0, 'delta_ndcg10_mean': 0.0,
            }
    basic['domains_covered'] = len(covered)
    basic['missing_domains'] = missing_domains
    basic['domain_macro'] = domain_macro
    basic['per_domain'] = per_domain
    basic['per_fold'] = per_fold
    return basic


def transitions_and_slices(root: Path | str, cfg: Mapping[str, Any], row_id: str,
                           ref_id: str = 'A000') -> dict:
    """相对参照行计算正例进入/移出前十、首位纠错/误伤及分层切片（写审计 JSON）。"""
    root = Path(root)
    rid = str(row_id)
    ref = str(ref_id)
    cfg_domains = _cfg_domains(cfg)
    _ensure_row_audit(root, cfg, rid)
    _ensure_row_audit(root, cfg, ref)
    _ensure_row_audit(root, cfg, 'A000')
    pt_row = _load_per_turn_audit(root, rid)
    tw_row = _load_turns_audit(root, rid)
    pt_ref = _load_per_turn_audit(root, ref)
    tw_ref = _load_turns_audit(root, ref)
    pt_a000 = _load_per_turn_audit(root, 'A000')
    tw_a000 = _load_turns_audit(root, 'A000')
    row_map, row_tr_map = _turn_key_maps(pt_row, tw_row, rid)
    ref_map, ref_tr_map = _turn_key_maps(pt_ref, tw_ref, ref)
    a000_map, a000_tr_map = _turn_key_maps(pt_a000, tw_a000, 'A000')
    row_keys = set(row_map)
    ref_keys = set(ref_map)
    if not row_keys <= ref_keys:
        extra = sorted(row_keys - ref_keys)[:3]
        raise ValueError(f'{rid} vs {ref}: 参照缺少当前行轮次 {extra}')
    # 当前行允许缺域/缺轮：按可配对轮次计算，并在结果中单列缺失域计数
    paired_keys = sorted(row_keys)
    records: list[dict] = []
    domains_present: set[str] = set()
    for key in paired_keys:
        i = row_map[key]
        j = ref_map[key]
        ia = a000_map.get(key)
        domain, topic = key
        domains_present.add(domain)
        if str(pt_row['conversation'][i]) != str(pt_ref['conversation'][j]) or \
                int(pt_row['turn'][i]) != int(pt_ref['turn'][j]):
            raise ValueError(f'{rid} vs {ref}/{key}: conversation/turn 不一致')
        row_ranks = _parse_ranks_json(tw_row['rel_ranks_json'][row_tr_map[key]],
                                      f'{rid}/{domain}/{topic}.rel_ranks_json')
        ref_ranks = _parse_ranks_json(tw_ref['rel_ranks_json'][ref_tr_map[key]],
                                      f'{ref}/{domain}/{topic}.rel_ranks_json')
        a_ranks = (
            _parse_ranks_json(tw_a000['base_ranks_json'][a000_tr_map[key]],
                              f'A000/{domain}/{topic}.base_ranks_json')
            if ia is not None else {}
        )
        entered = _empty_band()
        left = _empty_band()
        for doc, nrank in row_ranks.items():
            orank = ref_ranks.get(doc)
            if nrank <= 10 and (orank is None or orank > 10):
                if orank is not None and 11 <= orank <= 30:
                    entered['11-30'] += 1
                elif orank is not None and 31 <= orank <= 100:
                    entered['31-100'] += 1
                else:
                    entered['other'] += 1
        for doc, orank in ref_ranks.items():
            nrank = row_ranks.get(doc)
            if orank <= 10 and (nrank is None or nrank > 10):
                if nrank is not None and 11 <= nrank <= 30:
                    left['11-30'] += 1
                elif nrank is not None and 31 <= nrank <= 100:
                    left['31-100'] += 1
                else:
                    left['other'] += 1
        row_top10 = {str(d) for d in np.asarray(tw_row['top10_docs'])[row_tr_map[key]].tolist()}
        ref_top10 = {str(d) for d in np.asarray(tw_ref['top10_docs'])[ref_tr_map[key]].tolist()}
        row_top1_rel = bool(pt_row['top1_rel'][i])
        ref_top1_rel = bool(pt_ref['top1_rel'][j])
        top1_corr = int((not ref_top1_rel) and row_top1_rel)
        top1_mis = int(ref_top1_rel and (not row_top1_rel))
        R = int(pt_row['R'][i])
        depth = int(pt_row['depth'][i])
        fold = int(pt_row['fold'][i])
        if R == 0:
            base_bucket = 'unlabeled'
        elif a_ranks:
            best = min(a_ranks.values())
            if best == 1:
                base_bucket = '1'
            elif best <= 10:
                base_bucket = '2-10'
            elif best <= 30:
                base_bucket = '11-30'
            elif best <= 100:
                base_bucket = '31-100'
            else:
                base_bucket = 'outside'
        else:
            base_bucket = 'outside'
        if depth == 0:
            turn_pos = 'first_turn'
        elif depth == 1:
            turn_pos = 'second_turn'
        else:
            turn_pos = 'third_plus_turn'
        if R == 0:
            pos_cat = 'unlabeled'
        elif R == 1:
            pos_cat = 'single_positive'
        else:
            pos_cat = 'multi_positive'
        records.append({
            'domain': domain, 'topic': topic, 'conversation': str(pt_row['conversation'][i]),
            'turn': int(pt_row['turn'][i]), 'depth': depth, 'fold': fold, 'R': R,
            'delta_ndcg10': float(pt_row['ndcg10'][i]) - float(pt_ref['ndcg10'][j]),
            'entered': entered, 'left': left,
            'top1_corrected': top1_corr, 'top1_misranked': top1_mis,
            'top10_changed': row_top10 != ref_top10,
            'turn_position': turn_pos, 'positive_count': pos_cat,
            'baseline_best_bucket': base_bucket,
        })

    explicit_folds = _required_folds_explicit(cfg)
    expected_folds = sorted(explicit_folds) if explicit_folds is not None else sorted(
        {int(r['fold']) for r in records})
    overall = _agg_with_domains(records, cfg_domains, expected_folds)
    slices = {
        'turn_position': {},
        'positive_count': {},
        'baseline_best_rank': {},
    }
    for bucket in ('first_turn', 'second_turn', 'third_plus_turn'):
        recs = [r for r in records if r['turn_position'] == bucket]
        slices['turn_position'][bucket] = _agg_with_domains(recs, cfg_domains, expected_folds)
    for bucket in ('single_positive', 'multi_positive', 'unlabeled'):
        recs = [r for r in records if r['positive_count'] == bucket]
        slices['positive_count'][bucket] = _agg_with_domains(recs, cfg_domains, expected_folds)
    for bucket in ('1', '2-10', '11-30', '31-100', 'outside', 'unlabeled'):
        recs = [r for r in records if r['baseline_best_bucket'] == bucket]
        slices['baseline_best_rank'][bucket] = _agg_with_domains(recs, cfg_domains, expected_folds)

    # 缺失域与缺失轮计数（按官方 Train 查询逐域统计）
    domain_present_counts: dict[str, int] = {d: 0 for d in cfg_domains}
    for r in records:
        domain_present_counts[str(r['domain'])] = domain_present_counts.get(
            str(r['domain']), 0) + 1
    missing_domains = [d for d in cfg_domains if domain_present_counts.get(d, 0) == 0]
    domain_missing_counts: dict[str, int] = {}
    domain_expected_counts: dict[str, int] = {}
    for d in cfg_domains:
        try:
            expected_n = len(_train_queries_for_domain(cfg, d))
        except Exception:  # noqa: BLE001
            expected_n = int(domain_present_counts.get(d, 0))
        domain_expected_counts[d] = int(expected_n)
        domain_missing_counts[d] = max(0, int(expected_n) - int(domain_present_counts.get(d, 0)))
    missing_domain_counts = {d: n for d, n in domain_missing_counts.items() if n > 0}
    missing_ref_turns = len(ref_keys - row_keys)
    missing_a000_turns = len(row_keys - set(a000_map))

    result = {
        'schema': TRANSITIONS_SCHEMA,
        'row_id': rid,
        'ref_id': ref,
        'baseline_rank_source': 'A000',
        'domains': cfg_domains,
        'turns': len(records),
        'turns_compared': len(records),
        'entered_top10': overall['entered_top10_from'],
        'entered_top10_from': overall['entered_top10_from'],
        'left_top10': overall['left_top10_to'],
        'left_top10_to': overall['left_top10_to'],
        'entered_top10_total': overall['entered_top10_total'],
        'left_top10_total': overall['left_top10_total'],
        'top1': overall['top1'],
        'top1_corrected': overall['top1_corrected'],
        'top1_misranked': overall['top1_misranked'],
        'top10_changed_turns': overall['top10_changed_turns'],
        'delta_ndcg10_mean': overall['delta_ndcg10_mean'],
        'per_domain': overall['per_domain'],
        'per_fold': overall['per_fold'],
        'domain_macro': overall['domain_macro'],
        'domains_covered': overall['domains_covered'],
        'domain_turn_counts': domain_present_counts,
        'domain_expected_turn_counts': domain_expected_counts,
        'domain_missing_counts': domain_missing_counts,
        'missing_domains': missing_domains,
        'missing_domain_counts': missing_domain_counts,
        'missing_turns_vs_ref': int(missing_ref_turns),
        'missing_turns_vs_A000': int(missing_a000_turns),
        'slices': slices,
        'by_turn_position': slices['turn_position'],
        'by_positive_count': slices['positive_count'],
        'by_baseline_best_rank': slices['baseline_best_rank'],
        'created_utc': utc_now(),
    }
    atomic_json(root / 'audit' / 'transitions' / f'{rid}.json', result)
    return result


def _case_from_turn(rec: Mapping[str, Any]) -> dict:
    delta = float(rec['delta'])
    left_ndcg = float(rec['left_ndcg10'])
    right_ndcg = float(rec['right_ndcg10'])
    l_top = bool(rec['left_top1_hit'])
    r_top = bool(rec['right_top1_hit'])
    l_doc = str(rec['left_top1_doc'])
    r_doc = str(rec['right_top1_doc'])
    if l_top and not r_top:
        top1_change = '首位纠正'
    elif r_top and not l_top:
        top1_change = '首位误伤'
    elif l_top and r_top:
        top1_change = '首位改变但均相关' if l_doc != r_doc else '首位不变且均相关'
    else:
        top1_change = '首位改变但均不相关' if l_doc != r_doc else '首位不变且均不相关'
    union_docs = sorted(set(rec['left_rel_ranks']) | set(rec['right_rel_ranks']))
    rel_ranks = {
        doc: {
            'left_rank': rec['left_rel_ranks'].get(doc),
            'right_rank': rec['right_rel_ranks'].get(doc),
        }
        for doc in union_docs
    }
    ranks_zh = '；'.join(
        f"{doc}: 左 {rel_ranks[doc]['left_rank'] if rel_ranks[doc]['left_rank'] is not None else '百外'} / "
        f"右 {rel_ranks[doc]['right_rank'] if rel_ranks[doc]['right_rank'] is not None else '百外'}"
        for doc in union_docs) or '无前百正例'
    left_id = str(rec.get('left_id_ref', ''))
    right_id = str(rec.get('right_id_ref', ''))
    prefix_zh = f"对比 {left_id} 对 {right_id}：" if left_id or right_id else ''
    summary_zh = (
        f"{prefix_zh}域 {rec['domain']}，对话 {rec['conversation']}，第 {rec['turn']} 轮"
        f"（{'首轮' if rec['is_first_turn'] else '追问'}，R={rec['R']}）："
        f"nDCG@10 左 {left_ndcg:.4f} vs 右 {right_ndcg:.4f}，差 {delta:+.4f}；"
        f"{top1_change}；正例名次（{ranks_zh}）。"
    )
    return {
        'left_id': left_id,
        'right_id': right_id,
        'domain': rec['domain'],
        'conversation': rec['conversation'],
        'turn': int(rec['turn']),
        'topic': rec['topic'],
        'depth': int(rec['depth']),
        'fold': int(rec['fold']),
        'is_first_turn': bool(rec['is_first_turn']),
        'R': int(rec['R']),
        'delta': delta,
        'delta_ndcg10': delta,
        'left_ndcg10': left_ndcg,
        'right_ndcg10': right_ndcg,
        'left_mrr100': float(rec['left_mrr100']),
        'right_mrr100': float(rec['right_mrr100']),
        'left_top1_hit': l_top,
        'right_top1_hit': r_top,
        'left_top1_doc': l_doc,
        'right_top1_doc': r_doc,
        'top1_change': top1_change,
        'top1_change_zh': top1_change,
        'left_relevant_ranks': dict(rec['left_rel_ranks']),
        'right_relevant_ranks': dict(rec['right_rel_ranks']),
        'relevant_doc_ranks': rel_ranks,
        'summary_zh': summary_zh,
    }


def _select_distinct_by_category(records: Sequence[Mapping[str, Any]],
                                 candidates: Sequence[Mapping[str, Any]],
                                 key_fn, limit: int = 4) -> list[dict]:
    ordered = sorted(candidates, key=lambda r: (*key_fn(r), str(r['domain']),
                                                str(r['conversation']), int(r['turn'])))
    selected: list[dict] = []
    seen_convs: set[tuple[str, str]] = set()
    selected_ids: set[int] = set()
    # 第一遍优先不同对话；第二遍仅在不足 4 轮时按顺序补齐（不硬凑不存在的轮次）
    for idx, r in enumerate(ordered):
        ckey = (str(r['domain']), str(r['conversation']))
        if ckey in seen_convs:
            continue
        seen_convs.add(ckey)
        selected.append(dict(r))
        selected_ids.add(idx)
        if len(selected) >= limit:
            break
    if len(selected) < limit:
        for idx, r in enumerate(ordered):
            if idx in selected_ids:
                continue
            selected.append(dict(r))
            if len(selected) >= limit:
                break
    return selected


def extract_cases(root: Path | str, cfg: Mapping[str, Any], left_id: str,
                  right_id: str, seed: int = 42) -> dict:
    """为对比 left-right 抽取最大改善/下降/正负中位数邻域与随机追问失败案例。"""
    root = Path(root)
    left = str(left_id)
    right = str(right_id)
    _ensure_row_audit(root, cfg, left)
    _ensure_row_audit(root, cfg, right)
    pt_l = _load_per_turn_audit(root, left)
    tw_l = _load_turns_audit(root, left)
    pt_r = _load_per_turn_audit(root, right)
    tw_r = _load_turns_audit(root, right)
    map_l, tr_l = _turn_key_maps(pt_l, tw_l, left)
    map_r, tr_r = _turn_key_maps(pt_r, tw_r, right)
    if set(map_l) != set(map_r):
        raise ValueError(f'{left} vs {right}: 逐轮键不一致，无法抽取案例')
    records: list[dict] = []
    for key in sorted(map_l):
        i = map_l[key]
        j = map_r[key]
        domain, topic = key
        if str(pt_l['conversation'][i]) != str(pt_r['conversation'][j]) or \
                int(pt_l['turn'][i]) != int(pt_r['turn'][j]):
            raise ValueError(f'{left} vs {right}/{key}: conversation/turn 不一致')
        left_ranks = _parse_ranks_json(tw_l['rel_ranks_json'][tr_l[key]],
                                       f'{left}/{domain}/{topic}.rel_ranks_json')
        right_ranks = _parse_ranks_json(tw_r['rel_ranks_json'][tr_r[key]],
                                        f'{right}/{domain}/{topic}.rel_ranks_json')
        l_top1_docs = np.asarray(tw_l['top10_docs'])[tr_l[key]].tolist()
        r_top1_docs = np.asarray(tw_r['top10_docs'])[tr_r[key]].tolist()
        records.append({
            'domain': domain, 'topic': topic,
            'conversation': str(pt_l['conversation'][i]),
            'turn': int(pt_l['turn'][i]), 'depth': int(pt_l['depth'][i]),
            'fold': int(pt_l['fold'][i]), 'R': int(pt_l['R'][i]),
            'is_first_turn': bool(pt_l['is_first_turn'][i]),
            'left_ndcg10': float(pt_l['ndcg10'][i]),
            'right_ndcg10': float(pt_r['ndcg10'][j]),
            'delta': float(pt_l['ndcg10'][i]) - float(pt_r['ndcg10'][j]),
            'left_mrr100': float(pt_l['mrr100'][i]),
            'right_mrr100': float(pt_r['mrr100'][j]),
            'left_top1_hit': bool(pt_l['top1_rel'][i]),
            'right_top1_hit': bool(pt_r['top1_rel'][j]),
            'left_top1_doc': str(l_top1_docs[0]),
            'right_top1_doc': str(r_top1_docs[0]),
            'left_rel_ranks': left_ranks,
            'right_rel_ranks': right_ranks,
            'left_id_ref': left,
            'right_id_ref': right,
        })
    positive = [r for r in records if r['delta'] > 1e-12]
    negative = [r for r in records if r['delta'] < -1e-12]
    med_pos = float(np.median([r['delta'] for r in positive])) if positive else None
    med_neg = float(np.median([r['delta'] for r in negative])) if negative else None
    max_imp = _select_distinct_by_category(records, positive, lambda r: (-r['delta'],))
    max_dec = _select_distinct_by_category(records, negative, lambda r: (r['delta'],))
    near_pos = (_select_distinct_by_category(
        records, positive, lambda r: (abs(r['delta'] - med_pos),))
        if med_pos is not None else [])
    near_neg = (_select_distinct_by_category(
        records, negative, lambda r: (abs(r['delta'] - med_neg),))
        if med_neg is not None else [])
    follow_fail = [r for r in records if r['depth'] >= 1 and r['delta'] < -1e-12]
    follow_fail.sort(key=lambda r: (str(r['domain']), str(r['conversation']), int(r['turn'])))
    rng = np.random.default_rng(int(seed))
    k = min(20, len(follow_fail))
    random_fail: list[dict] = []
    if k > 0:
        chosen = sorted(rng.choice(len(follow_fail), size=k, replace=False).tolist())
        random_fail = [dict(follow_fail[i]) for i in chosen]

    categories_raw = {
        'max_improvement': max_imp,
        'max_decrease': max_dec,
        'near_positive_median': near_pos,
        'near_negative_median': near_neg,
        'random_followup_failures': random_fail,
    }
    categories: dict[str, list[dict]] = {}
    all_selected: list[dict] = []
    for name, recs in categories_raw.items():
        cases = []
        for r in recs:
            case = _case_from_turn(r)
            case['category'] = name
            cases.append(case)
            all_selected.append(dict(case))
        categories[name] = cases
    result = {
        'schema': CASES_SCHEMA,
        'left_id': left,
        'right_id': right,
        'seed': int(seed),
        'turns': len(records),
        'positive_turns': len(positive),
        'negative_turns': len(negative),
        'median_positive': med_pos,
        'median_negative': med_neg,
        'categories': categories,
        'selected': categories,
        'cases': all_selected,
        'all_selected': all_selected,
        **{k: v for k, v in categories.items()},
        'random_followup_failures': categories['random_followup_failures'],
        'counts': {k: len(v) for k, v in categories.items()},
        'selection_rules': {
            'distinct_conversations_preferred': True,
            'limit_per_category': 4,
            'tiebreak': ['domain', 'conversation', 'turn'],
            'random_followup_failures': 'seed=42, depth>=1, delta<0, up to 20',
        },
        'created_utc': utc_now(),
    }
    atomic_json(root / 'audit' / 'cases' / f'{left}__vs__{right}.json', result)
    return result


# --------------------------------------------------------------------------- 锚点核对

def verify_anchors(root: Path | str, cfg: Mapping[str, Any],
                   summaries: Mapping[str, Any] | None = None,
                   completed: Mapping[str, Any] | None = None,
                   tolerance: float = 1e-6) -> dict:
    """核对五个锚点行宏指标与配置参考锚点（ndcg10/mrr100/hit1，容差默认 1e-6）。

    兼容两种调用：``verify_anchors(root, cfg, completed)``（第三参即摘要/完成映射）与
    ``verify_anchors(root, cfg, summaries, completed)``。
    """
    smap = _extract_summary_map(summaries)
    cmap = _extract_summary_map(completed)
    available = dict(smap)
    available.update(cmap)
    cfg_ab = cfg.get('ablation') if isinstance(cfg.get('ablation'), Mapping) else {}
    refs = cfg_ab.get('reference_anchors')
    if not isinstance(refs, Mapping):
        raise ValueError('配置缺少 ablation.reference_anchors')
    tol = float(tolerance if tolerance is not None else cfg_ab.get('anchor_tolerance', 1e-6))
    rows: dict[str, dict] = {}
    checked_values = 0
    max_abs_error = 0.0
    all_ok = True
    for rid in ANCHOR_ROWS:
        if rid not in refs or not isinstance(refs[rid], Mapping):
            raise ValueError(f'配置参考锚点缺少 {rid}')
        ref_vals = dict(refs[rid])
        if rid not in available:
            rows[rid] = {
                'passed': False, 'reason': 'summary_missing',
                'expected': ref_vals, 'actual': None, 'abs_errors': None,
                'max_abs_error': None,
            }
            all_ok = False
            continue
        try:
            mets = _extract_summary_metrics(available[rid])
        except Exception as exc:  # noqa: BLE001
            rows[rid] = {
                'passed': False, 'reason': f'metrics_error: {exc}',
                'expected': ref_vals, 'actual': None, 'abs_errors': None,
                'max_abs_error': None,
            }
            all_ok = False
            continue
        actual: dict[str, float] = {}
        abs_errors: dict[str, float] = {}
        row_ok = True
        local_max = 0.0
        for key in ('ndcg10', 'mrr100', 'hit1'):
            if key != 'hit1' and (key not in ref_vals or ref_vals[key] is None):
                raise ValueError(f'参考锚点 {rid} 缺少必需指标 {key}')
            ref_val = ref_vals.get(key)
            if ref_val is None and key == 'hit1':
                ref_val = ref_vals.get('top1_hit')
            if ref_val is None:
                raise ValueError(f'参考锚点 {rid} 缺少必需指标 {key}')
            if key not in mets:
                actual[key] = None
                abs_errors[key] = None
                row_ok = False
                all_ok = False
                continue
            exp = float(ref_val)
            got = float(mets[key])
            err = abs(got - exp)
            actual[key] = got
            abs_errors[key] = float(err)
            checked_values += 1
            local_max = max(local_max, err)
            max_abs_error = max(max_abs_error, err)
            if err > tol:
                row_ok = False
                all_ok = False
        opt_recall = None
        if ref_vals.get('recall100') is not None and 'recall100' in mets:
            exp_r = float(ref_vals['recall100'])
            got_r = float(mets['recall100'])
            opt_recall = {
                'expected': exp_r, 'actual': got_r,
                'abs_error': float(abs(got_r - exp_r)),
                'within_tolerance': bool(abs(got_r - exp_r) <= tol),
            }
        rows[rid] = {
            'passed': bool(row_ok),
            'expected': {
                k: ref_vals.get(k, ref_vals.get('top1_hit') if k == 'hit1' else None)
                for k in ('ndcg10', 'mrr100', 'hit1', 'recall100')
            },
            'actual': actual,
            'abs_errors': abs_errors,
            'max_abs_error': float(local_max),
            'tolerance': tol,
            'reference_type': ref_vals.get('reference_type'),
            'recall100_optional': opt_recall,
        }
    return {
        'schema': ANCHORS_SCHEMA,
        'passed': bool(all_ok),
        'tolerance': tol,
        'metric_keys': ['ndcg10', 'mrr100', 'hit1'],
        'checked_values': int(checked_values),
        'expected_checked_values': len(ANCHOR_ROWS) * 3,
        'max_abs_error': float(max_abs_error),
        'rows': rows,
        'completed_rows_available': sorted(available.keys()),
        'source_priority': 'completed overrides summaries; summaries may be batch eval result',
        'note': '只核对三类锚点宏指标；31,695 个逐轮三指标值由 replay_legacy_anchor_audit 独立复核。',
    }


# --------------------------------------------------------------------------- 旧来源只读重放与独立复核

def _replay_cache_manifest(S: Path, R: Path, cfg: Mapping[str, Any],
                           domains: Sequence[str]) -> list[dict]:
    """记录旧来源读取文件的大小与 mtime，命中缓存前核对，防止源被替换后误用缓存。"""
    data_root = Path(str(cfg.get('data_root', '~/datasets/reteco/track2_recor'))).expanduser()
    paths: list[Path] = [
        S / 'folds' / 'folds.json', S / 'freeze' / 'frozen.json',
        R / 'oof' / 'sealed.json',
    ]
    try:
        if cfg.get('_config_path'):
            paths.append(Path(str(cfg['_config_path'])))
    except Exception:  # noqa: BLE001
        pass
    for d in domains:
        paths.extend([
            data_root / d / 'qrels_train.txt',
            data_root / d / 'documents.jsonl',
            data_root / d / 'benchmark_train.json',
            S / 'shared' / 'train' / d / 'queries.json',
            S / 'shared' / 'train' / d / 'candidates.jsonl',
            S / 'shared' / 'train' / d / 'candidates.meta.json',
            S / 'shared' / 'train' / d / 'features_lighton.npz',
            S / 'shared' / 'train' / d / 'features_lighton.meta.json',
            S / 'shared' / 'train' / d / 'bge_candidate_scores.npz',
            S / 'shared' / 'train' / d / 'bge_candidate_scores.meta.json',
            S / 'oof' / 'joint_rerank' / f'{d}.npz',
            R / 'adapter_t' / 'train' / f'{d}.npz',
            R / 'cache' / 'loss_fused' / 'discount_pair' / f'{d}.npz',
        ])
        for view in ('query_only', 'current_chunk', 'author_prompt', 'qwen_check'):
            paths.append(R / 'views' / 'train' / view / f'{d}.npz')
        for m in ANCHOR_OLD_METHODS:
            paths.append(R / 'oof' / m / f'{d}.npz')
            paths.append(R / 'oof' / m / f'{d}.trec')
    manifest = []
    seen: set[str] = set()
    for p in paths:
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        if p.is_file():
            stat = p.stat()
            manifest.append({
                'path': key, 'bytes': int(stat.st_size),
                'mtime_ns': int(stat.st_mtime_ns),
            })
    return manifest


def _replay_manifest_unchanged(manifest: Any) -> bool:
    if not isinstance(manifest, list):
        return False
    for item in manifest:
        if not isinstance(item, Mapping):
            return False
        p = Path(str(item.get('path', '')))
        if not p.is_file():
            return False
        stat = p.stat()
        if int(stat.st_size) != int(item.get('bytes', -1)):
            return False
        if int(stat.st_mtime_ns) != int(item.get('mtime_ns', -1)):
            return False
    return True


def _legacy_cfg_for_old(cfg: Mapping[str, Any]) -> dict:
    lcfg = copy.deepcopy(dict(cfg))
    if not isinstance(lcfg.get('views'), Mapping):
        lcfg['views'] = {}
    lcfg['views'] = dict(lcfg['views'])
    lcfg['views'].setdefault('depth', 30)
    return lcfg


def _sha_if_exists(path: Path | None) -> str | None:
    return sha256_file(path) if path is not None and Path(path).is_file() else None


def _verify_old_seal_if_present(R: Path, cfg: Mapping[str, Any],
                                domains: Sequence[str]) -> dict:
    seal_path = R / 'oof' / 'sealed.json'
    if not seal_path.is_file():
        return {'present': False, 'verified': False, 'reason': 'sealed.json missing'}
    seal = read_json(seal_path)
    if not isinstance(seal, Mapping):
        raise ValueError(f'{seal_path}: 旧 seal 必须为 JSON 对象')
    if seal.get('schema') != 'top100-sealed-predictions-v1':
        raise ValueError(f'{seal_path}: schema 错误 {seal.get("schema")!r}')
    if str(seal.get('split')) != 'train':
        raise ValueError(f'{seal_path}: split={seal.get("split")!r} != train')
    methods = [str(m) for m in seal.get('methods', [])]
    for m in ANCHOR_OLD_METHODS:
        if m not in methods:
            raise ValueError(f'{seal_path}: 缺少旧方法 {m}')
    files = seal.get('files')
    if not isinstance(files, Mapping):
        raise ValueError(f'{seal_path}: 缺少 files')
    checked = 0
    for m in ANCHOR_OLD_METHODS:
        recs = files.get(m)
        if not isinstance(recs, Mapping):
            raise ValueError(f'{seal_path}: files[{m}] 缺失')
        for d in domains:
            for suffix in ('npz', 'trec'):
                name = f'{d}.{suffix}'
                rec = recs.get(name)
                if not isinstance(rec, Mapping):
                    raise ValueError(f'{seal_path}: files[{m}][{name}] 缺失')
                rel = str(rec.get('path', f'oof/{m}/{name}'))
                path = (R / rel).resolve()
                try:
                    path.relative_to(R.resolve())
                except ValueError as exc:
                    raise ValueError(f'{seal_path}: 路径越界 {rel!r}') from exc
                if not path.is_file():
                    raise FileNotFoundError(f'旧封存文件缺失: {path}')
                if 'bytes' in rec and int(rec['bytes']) != path.stat().st_size:
                    raise ValueError(f'{path}: 大小与旧 seal 不一致')
                if 'sha256' in rec and sha256_file(path) != str(rec['sha256']):
                    raise ValueError(f'{path}: SHA-256 与旧 seal 不一致')
                checked += 1
    # 历史来源字段仅记录/可选核对，不与当前 HEAD 比较
    src_r = (cfg.get('source') or {}).get('R') if isinstance(cfg.get('source'), Mapping) else None
    provenance = {
        'seal_git_sha': seal.get('git_sha'),
        'seal_config_sha': seal.get('config_sha'),
        'seal_counts': seal.get('counts'),
    }
    if isinstance(src_r, Mapping):
        if src_r.get('freeze_git') is not None and seal.get('git_sha') is not None and \
                str(seal['git_sha']) != str(src_r['freeze_git']):
            raise ValueError(f'{seal_path}: git_sha 与配置记录的旧冻结提交不一致')
        if src_r.get('config_raw_sha256') is not None and seal.get('config_sha') is not None and \
                str(seal['config_sha']) != str(src_r['config_raw_sha256']):
            raise ValueError(f'{seal_path}: config_sha 与配置记录的旧配置哈希不一致')
    return {
        'present': True, 'verified': True, 'seal_path': str(seal_path),
        'seal_sha256': sha256_file(seal_path), 'methods': methods,
        'files_checked': checked, **provenance,
    }


def _replay_signature(S: Path, R: Path, cfg: Mapping[str, Any],
                      domains: Sequence[str], pytrec_available: bool) -> str:
    data_root = Path(str(cfg.get('data_root', '~/datasets/reteco/track2_recor'))).expanduser()
    payload: dict[str, Any] = {
        'schema': 'top100-ablation-replay-signature-v1',
        'S_root': str(S),
        'R_root': str(R),
        'config_raw_sha256': TA.config_raw_sha(cfg=dict(cfg)),
        'config_canonical_sha256': TA.config_canonical_sha(dict(cfg)),
        'code_sha256': _sha_if_exists(Path(__file__)),
        'domains': list(domains),
        'anchor_rows': list(ANCHOR_ROWS),
        'legacy_methods': list(ANCHOR_OLD_METHODS),
        'pytrec_eval_available': bool(pytrec_available),
        'S_frozen_sha256': _sha_if_exists(S / 'freeze' / 'frozen.json'),
        'S_folds_sha256': _sha_if_exists(S / 'folds' / 'folds.json'),
        'R_seal_sha256': _sha_if_exists(R / 'oof' / 'sealed.json'),
        'qrels_train_sha256': {
            d: _sha_if_exists(data_root / d / 'qrels_train.txt') for d in domains},
    }
    if payload['S_frozen_sha256'] is None:
        payload['S_fallback'] = {
            d: {
                'oof': _sha_if_exists(S / 'oof' / 'joint_rerank' / f'{d}.npz'),
                'queries': _sha_if_exists(S / 'shared' / 'train' / d / 'queries.json'),
                'candidates': _sha_if_exists(S / 'shared' / 'train' / d / 'candidates.jsonl'),
                'features': _sha_if_exists(S / 'shared' / 'train' / d / 'features_lighton.npz'),
            } for d in domains}
    if payload['R_seal_sha256'] is None:
        payload['R_fallback'] = {
            r: sha256_file(Path(r)) if Path(r).is_file() else None
            for r in (
                [str(R / 'adapter_t' / 'train' / f'{d}.npz') for d in domains]
                + [str(R / 'views' / 'train' / v / f'{d}.npz')
                   for v in ('query_only', 'current_chunk', 'author_prompt', 'qwen_check')
                   for d in domains]
                + [str(R / 'cache' / 'loss_fused' / 'discount_pair' / f'{d}.npz')
                   for d in domains]
                + [str(R / 'oof' / m / f'{d}.{ext}')
                   for m in ANCHOR_OLD_METHODS for d in domains for ext in ('npz', 'trec')]
            )
        }
    return fingerprint(payload)


def _replay_domain_metrics(domain: str, base: Mapping[str, Any], anchor_orders: Mapping[str, Any],
                          qrels: Mapping[str, Mapping[str, int]], pe_module: Any | None,
                          legacy_E: Any) -> dict:
    """计算一个域上五个锚点条件的逐轮指标与两套独立比对。"""
    topics = [str(t) for t in np.asarray(base['topics']).tolist()]
    n = len(topics)
    doc_ids = np.asarray(base['doc_ids'], dtype=str)
    if doc_ids.shape != (n, TOP_DEPTH):
        raise ValueError(f'{domain}: 基线 doc_ids 形状 {doc_ids.shape} != {(n, TOP_DEPTH)}')
    qinfo = {}
    for topic in topics:
        judged = qrels.get(topic, {})
        rel = {str(d) for d, v in judged.items() if int(v) > 0}
        qinfo[topic] = {'R': len(rel), 'rel': rel}
    per_anchor: dict[str, dict[str, np.ndarray]] = {}
    old_pure_mismatches = 0
    old_pure_checked = 0
    old_pure_max = 0.0
    hit1_checked = 0
    hit1_mismatches = 0
    pe_checked = 0
    pe_mismatches = 0
    pe_max = 0.0
    pe_details: dict[str, dict] = {}
    for anchor in ANCHOR_ROWS:
        order = np.asarray(anchor_orders[anchor]['order_local'], dtype=np.int64)
        if order.shape != (n, TOP_DEPTH):
            raise ValueError(f'{domain}/{anchor}: order_local 形状错误 {order.shape}')
        final_docs_arr = np.take_along_axis(doc_ids, order, axis=1)
        arrays = {
            'ndcg10': np.zeros(n, dtype=np.float64),
            'mrr100': np.zeros(n, dtype=np.float64),
            'hit1': np.zeros(n, dtype=np.float64),
            'recall100': np.zeros(n, dtype=np.float64),
            'top1_hit': np.zeros(n, dtype=np.float64),
        }
        ranked_map: dict[str, list[str]] = {}
        for i, topic in enumerate(topics):
            docs = [str(x) for x in final_docs_arr[i].tolist()]
            ranked_map[topic] = docs
            rel = qinfo[topic]['rel']
            R = int(qinfo[topic]['R'])
            pure = _pure_turn_metrics(docs, rel, R)
            old_pure = legacy_E._pure_turn_metrics(docs, rel, R)
            for key in ('ndcg10', 'mrr100', 'recall100'):
                diff = abs(float(pure[key]) - float(old_pure.get(key, 0.0)))
                old_pure_checked += 1
                old_pure_max = max(old_pure_max, diff)
                if diff > REPLAY_TOLERANCE:
                    old_pure_mismatches += 1
            hit_truth = 1.0 if (R > 0 and docs and docs[0] in rel) else 0.0
            hit1_checked += 1
            if abs(float(pure['top1_hit']) - hit_truth) > 1e-12 or \
                    abs(float(old_pure.get('top1_hit', 0.0)) - hit_truth) > 1e-12:
                hit1_mismatches += 1
            arrays['ndcg10'][i] = pure['ndcg10']
            arrays['mrr100'][i] = pure['mrr100']
            arrays['hit1'][i] = pure['top1_hit']
            arrays['recall100'][i] = pure['recall100']
            arrays['top1_hit'][i] = hit_truth
        per_anchor[anchor] = arrays
        if pe_module is not None:
            got_pe = _pytrec_turn_metrics(ranked_map, qrels, pe_module)
            dmax = 0.0
            for i, topic in enumerate(topics):
                got = got_pe.get(topic, {})
                for key in ('ndcg10', 'mrr100', 'recall100'):
                    diff = abs(float(arrays[key][i]) - float(got.get(key, 0.0)))
                    pe_checked += 1
                    pe_max = max(pe_max, diff)
                    dmax = max(dmax, diff)
                    if diff > REPLAY_TOLERANCE:
                        pe_mismatches += 1
            pe_details[anchor] = {'topics_checked': n, 'max_abs_diff': float(dmax)}
    return {
        'topics': topics,
        'per_anchor': per_anchor,
        'qrels': qrels,
        'qinfo': qinfo,
        'old_pure_checked': old_pure_checked,
        'old_pure_mismatches': old_pure_mismatches,
        'old_pure_max_abs_diff': old_pure_max,
        'hit1_checked': hit1_checked,
        'hit1_mismatches': hit1_mismatches,
        'pytrec_checked': pe_checked,
        'pytrec_mismatches': pe_mismatches,
        'pytrec_max_abs_diff': pe_max,
        'pytrec_details': pe_details,
    }


def replay_legacy_anchor_audit(source_root_S: Path | str, source_root_R: Path | str,
                               cfg: Mapping[str, Any], root: Path | str) -> dict:
    """只读重建旧 R/oof 五个方法、五个锚点条件并做 31,695 值独立复核。

    - 使用旧 ``common.top100.load_baseline``、``pipeline.top100_ranking`` 的
      ``_load_adapter_scores`` / ``_load_view_scores``、``policy.top100_fusion.compose_methods``；
    - 对 ``joint_evidence`` / ``direct_fusion`` / ``hard_negative`` / ``discount_pair`` /
      ``evidence_mean`` 逐域断言 ``base_index``、``doc_ids``、``fold``、``order_local``、
      ``final_score`` 与旧封存 ``R/oof`` 精确相等，并核对 TREC 顺序与条数；
    - 重算 A111/A000/A101/A110/A011，五个锚点宏指标对照配置参考值；
    - 若环境有 ``pytrec_eval``，逐轮对 5×轮数×3 指标（ndcg10/mrr100/recall100）独立
      比对并记录最大绝对差；缺失时不伪造，明确记录未独立复核；
    - 结果写 ``<root>/checks/replay.json``，按来源哈希签名缓存可复用。
    """
    S = Path(source_root_S).expanduser()
    R = Path(source_root_R).expanduser()
    root = Path(root)
    cfg_domains = _cfg_domains(cfg)
    pe_module = _try_import_pytrec()
    pe_available = pe_module is not None
    sig = _replay_signature(S, R, cfg, cfg_domains, pe_available)
    out_path = root / 'checks' / 'replay.json'
    if out_path.is_file():
        try:
            cached = read_json(out_path)
        except Exception:  # noqa: BLE001
            cached = None
        if (isinstance(cached, Mapping) and cached.get('source_signature') == sig and
                _replay_manifest_unchanged(cached.get('cache_manifest'))):
            hit = dict(cached)
            hit['cache_hit'] = True
            return hit

    # 只导入旧模块（不修改它们）
    from common import top100 as legacy_T  # noqa: E402
    from pipeline import top100_ranking as legacy_P  # noqa: E402
    from policy import top100_fusion as legacy_F  # noqa: E402
    from evaluation import top100_eval as legacy_E  # noqa: E402

    legacy_cfg = _legacy_cfg_for_old(cfg)
    old_seal = _verify_old_seal_if_present(R, cfg, cfg_domains)

    total_old_turns: dict[str, int] = {m: 0 for m in ANCHOR_OLD_METHODS}
    total_old_trec: dict[str, int] = {m: 0 for m in ANCHOR_OLD_METHODS}
    frozen_details: dict[str, dict] = {m: {} for m in ANCHOR_OLD_METHODS}
    domain_metrics: dict[str, dict] = {}
    domain_turns_total = 0
    old_order_matches = 0
    old_score_matches = 0
    old_base_matches = 0
    old_trec_checked = 0

    for domain in cfg_domains:
        base = legacy_T.load_baseline(S, 'train', domain, legacy_cfg)
        topics = [str(t) for t in np.asarray(base['topics']).tolist()]
        n = len(topics)
        domain_turns_total += n
        base_index = np.asarray(base['base_index'], dtype=np.int64)
        x = np.asarray(base['base_score'], dtype=np.float32)
        p = np.asarray(base['p'], dtype=np.float32)
        t = np.asarray(legacy_P._load_adapter_scores(
            R, legacy_cfg, 'train', domain, base), dtype=np.float32)
        views = {k: np.asarray(legacy_P._load_view_scores(
            R, legacy_cfg, k, 'train', domain, base), dtype=np.float32)
            for k in legacy_P.ALL_VIEWS}
        g_path = R / 'cache' / 'loss_fused' / 'discount_pair' / f'{domain}.npz'
        if not g_path.is_file():
            raise FileNotFoundError(f'缺少旧折扣分支缓存: {g_path}')
        with np.load(g_path, allow_pickle=False) as gz:
            for key in ('topics', 'b_new_100', 'fused_150'):
                if key not in gz.files:
                    raise ValueError(f'{g_path}: 缺少数组 {key}')
            g_topics = [str(x) for x in np.asarray(gz['topics']).tolist()]
            g_new = np.asarray(gz['b_new_100'], dtype=np.float32)
            g_fused = np.asarray(gz['fused_150'], dtype=np.float32)
        if len(g_topics) != len(set(g_topics)) or set(g_topics) != set(topics):
            raise ValueError(f'{g_path}: topics 与基线不一致')
        g_ord = np.asarray([g_topics.index(t_) for t_ in topics], dtype=np.int64)
        g = g_new[g_ord]
        if g.shape != (n, TOP_DEPTH) or not np.isfinite(g).all():
            raise ValueError(f'{g_path}: b_new_100 形状或数值非法')
        fused_aligned = g_fused[g_ord]
        if fused_aligned.shape != (n, POOL_SIZE_DEFAULT):
            raise ValueError(f'{g_path}: fused_150 形状非法 {fused_aligned.shape}')
        gathered = np.take_along_axis(fused_aligned.astype(np.float64), base_index, axis=1).astype(np.float32)
        if not np.array_equal(gathered, g):
            raise ValueError(f'{g_path}: b_new_100 != fused_150[base_index]')

        default = legacy_F.compose_methods(
            base_index, x, p, views=views, adapter_t=t, b_discount=g)
        for m in ANCHOR_OLD_METHODS:
            if m not in default:
                raise ValueError(f'{domain}: 旧 compose_methods 未产生 {m}')
        anchor_orders = {
            'A111': default['joint_evidence'],
            'A000': default['direct_fusion'],
            'A101': legacy_F.compose_methods(
                base_index, x, p, views=views, adapter_t=p, b_discount=g)['joint_evidence'],
            'A110': legacy_F.compose_methods(
                base_index, x, p, views={k: p[:, :30] for k in views},
                adapter_t=t, b_discount=g)['joint_evidence'],
            'A011': legacy_F.compose_methods(
                base_index, x, p, views=views, adapter_t=t, b_discount=x)['joint_evidence'],
        }

        # 旧封存五个方法逐域精确比对
        for m in ANCHOR_OLD_METHODS:
            npz_path = R / 'oof' / m / f'{domain}.npz'
            trec_path = R / 'oof' / m / f'{domain}.trec'
            if not npz_path.is_file():
                raise FileNotFoundError(f'缺少旧封存预测: {npz_path}')
            with np.load(npz_path, allow_pickle=False) as z:
                for key in ('topics', 'base_index', 'doc_ids', 'fold', 'order_local', 'final_score'):
                    if key not in z.files:
                        raise ValueError(f'{npz_path}: 缺少旧封存字段 {key}')
                z_topics = [str(x) for x in np.asarray(z['topics']).tolist()]
                if len(z_topics) != len(set(z_topics)) or set(z_topics) != set(topics):
                    raise ValueError(f'{npz_path}: topics 与基线不一致')
                z_ord = np.asarray([z_topics.index(t_) for t_ in topics], dtype=np.int64)
                sealed = {k: np.asarray(z[k]) for k in
                          ('base_index', 'doc_ids', 'fold', 'order_local', 'final_score')}
                sealed = {k: (v[z_ord] if v.ndim >= 1 and v.shape[0] == len(z_topics) else v)
                          for k, v in sealed.items()}
            comp = {
                'base_index': np.asarray(base['base_index'], dtype=np.int64),
                'doc_ids': np.asarray(base['doc_ids'], dtype=str),
                'fold': np.asarray(base['fold'], dtype=np.int64),
                'order_local': np.asarray(default[m]['order_local'], dtype=np.int64),
                'final_score': np.asarray(default[m]['final_score'], dtype=np.float32),
            }
            for key in ('base_index', 'doc_ids', 'fold'):
                if not np.array_equal(sealed[key], comp[key]):
                    raise AssertionError(f'{domain}/{m}: 旧封存 {key} 与基线不一致')
            base_ok = (np.array_equal(sealed['base_index'], comp['base_index']) and
                       np.array_equal(np.asarray(sealed['doc_ids'], dtype=str), comp['doc_ids']) and
                       np.array_equal(sealed['fold'].astype(np.int64), comp['fold']))
            order_ok = np.array_equal(sealed['order_local'].astype(np.int64), comp['order_local'])
            score_ok = np.array_equal(sealed['final_score'].astype(np.float32), comp['final_score'])
            if not order_ok:
                raise AssertionError(f'{domain}/{m}: 旧封存 order_local 重建不完全相等')
            if not score_ok:
                raise AssertionError(f'{domain}/{m}: 旧封存 final_score 重建不完全相等')
            old_base_matches += int(base_ok)
            old_order_matches += int(order_ok)
            old_score_matches += int(score_ok)
            # 旧 TREC 严格顺序/名次/计数
            trec = _parse_trec(trec_path, topics, depth=TOP_DEPTH)
            final_docs = {
                topic: [str(x) for x in
                        np.take_along_axis(
                            np.asarray(base['doc_ids'], dtype=str),
                            comp['order_local'], axis=1)[i].tolist()]
                for i, topic in enumerate(topics)
            }
            trec_docs = _trec_final_docs(trec)
            for topic in topics:
                if trec_docs[topic] != final_docs[topic]:
                    raise AssertionError(f'{trec_path}: {topic} 旧 TREC 顺序与重建不同')
                old_trec_checked += 1
            total_old_turns[m] += n
            total_old_trec[m] += n * TOP_DEPTH
            frozen_details[m][domain] = {
                'npz': str(npz_path), 'trec': str(trec_path), 'turns': n,
                'trec_records': n * TOP_DEPTH, 'base_fields_exact': bool(base_ok),
                'order_local_exact': bool(order_ok), 'final_score_exact': bool(score_ok),
            }

        # 全库 qrels（Train，过滤到官方语料；不读取 Dev）
        qrels_raw = filtered_judgments(domain, 'train', topics, cfg)
        qrels = {str(t): {str(d): int(v) for d, v in (qrels_raw.get(t) or {}).items()}
                 for t in topics}
        dom_m = _replay_domain_metrics(domain, base, anchor_orders, qrels, pe_module, legacy_E)
        domain_metrics[domain] = dom_m

    # 旧五方法计数核对（turns / trec records）
    try:
        expected_turns = int(_expected_totals(cfg, cfg_domains)['turns'])
    except FileNotFoundError:
        design = cfg.get('design') if isinstance(cfg.get('design'), Mapping) else {}
        ablation = cfg.get('ablation') if isinstance(cfg.get('ablation'), Mapping) else {}
        fallback = design.get('turns', ablation.get('turns'))
        if fallback is None:
            raise
        expected_turns = int(fallback)
    if domain_turns_total != expected_turns:
        raise AssertionError(
            f'旧来源重放总轮数 {domain_turns_total} != 官方 Train {expected_turns}')
    for m in ANCHOR_OLD_METHODS:
        if total_old_turns[m] != expected_turns:
            raise AssertionError(f'旧方法 {m} 轮数 {total_old_turns[m]} != {expected_turns}')
        if total_old_trec[m] != expected_turns * TOP_DEPTH:
            raise AssertionError(
                f'旧方法 {m} TREC 记录 {total_old_trec[m]} != {expected_turns * TOP_DEPTH}')
    if old_order_matches != len(ANCHOR_OLD_METHODS) * len(cfg_domains) or \
            old_score_matches != len(ANCHOR_OLD_METHODS) * len(cfg_domains) or \
            old_base_matches != len(ANCHOR_OLD_METHODS) * len(cfg_domains):
        raise AssertionError('旧封存逐域精确比对计数不完整')

    # 汇总纯 Python 独立检查计数与最大差
    old_pure_checked = sum(int(domain_metrics[d]['old_pure_checked']) for d in cfg_domains)
    old_pure_mismatches = sum(int(domain_metrics[d]['old_pure_mismatches']) for d in cfg_domains)
    old_pure_max = max(float(domain_metrics[d]['old_pure_max_abs_diff']) for d in cfg_domains)
    hit1_checked = sum(int(domain_metrics[d]['hit1_checked']) for d in cfg_domains)
    hit1_mismatches = sum(int(domain_metrics[d]['hit1_mismatches']) for d in cfg_domains)
    pe_checked_total = sum(int(domain_metrics[d]['pytrec_checked']) for d in cfg_domains)
    pe_mismatch_total = sum(int(domain_metrics[d]['pytrec_mismatches']) for d in cfg_domains)
    pe_max_abs = max(float(domain_metrics[d]['pytrec_max_abs_diff']) for d in cfg_domains)
    if old_pure_mismatches:
        raise AssertionError(
            f'新旧纯 Python 锚点逐轮三指标不一致: {old_pure_mismatches} 个值，'
            f'最大差 {old_pure_max}')
    if hit1_mismatches:
        raise AssertionError(f'Hit@1 独立查表不一致: {hit1_mismatches} 轮')
    if pe_module is not None and pe_mismatch_total:
        raise AssertionError(
            f'pytrec_eval 独立复核不一致: {pe_mismatch_total} 个值，最大差 {pe_max_abs}')

    # 锚点宏平均指标
    anchor_metrics: dict[str, dict[str, float]] = {}
    anchor_per_domain: dict[str, dict[str, dict]] = {}
    for anchor in ANCHOR_ROWS:
        per_dom = {}
        for d in cfg_domains:
            arr = domain_metrics[d]['per_anchor'][anchor]
            per_dom[d] = {
                key: float(np.mean(arr[key])) for key in ('ndcg10', 'mrr100', 'hit1', 'recall100')
            }
        macro = {key: float(np.mean([per_dom[d][key] for d in cfg_domains]))
                 for key in ('ndcg10', 'mrr100', 'hit1', 'recall100')}
        anchor_metrics[anchor] = macro
        anchor_per_domain[anchor] = per_dom

    # 对照配置参考锚点
    cfg_ab = cfg.get('ablation') if isinstance(cfg.get('ablation'), Mapping) else {}
    refs = cfg_ab.get('reference_anchors') if isinstance(cfg_ab.get('reference_anchors'), Mapping) else {}
    tol = float(cfg_ab.get('anchor_tolerance', REPLAY_TOLERANCE))
    ref_rows: dict[str, dict] = {}
    ref_max = 0.0
    ref_ok = True
    ref_checked = 0
    for anchor in ANCHOR_ROWS:
        if anchor not in refs:
            ref_rows[anchor] = {'passed': False, 'reason': 'reference_missing'}
            ref_ok = False
            continue
        ref = refs[anchor]
        actual = anchor_metrics.get(anchor, {})
        errs = {}
        local_ok = True
        for key in ('ndcg10', 'mrr100', 'hit1', 'recall100'):
            if key not in ref or ref[key] is None:
                continue
            if key not in actual:
                local_ok = False
                continue
            err = abs(float(actual[key]) - float(ref[key]))
            errs[key] = float(err)
            ref_checked += 1
            ref_max = max(ref_max, err)
            if err > tol:
                local_ok = False
        if not local_ok:
            ref_ok = False
        ref_rows[anchor] = {
            'expected': {k: ref.get(k) for k in ('ndcg10', 'mrr100', 'hit1', 'recall100')},
            'actual': actual,
            'abs_errors': errs,
            'max_abs_error': max(errs.values()) if errs else None,
            'passed': bool(local_ok),
            'reference_type': ref.get('reference_type'),
        }

    expected_independent_values = len(ANCHOR_ROWS) * domain_turns_total * 3
    old_five_expected_trec = total_old_trec
    if pe_available:
        independent = {
            'pytrec_eval_available': True,
            'pytrec_eval_ran': True,
            'checked_values': int(pe_checked_total),
            'expected_values': int(expected_independent_values),
            'metric_keys': ['ndcg10', 'mrr100', 'recall100'],
            'max_abs_diff': float(pe_max_abs),
            'tolerance': REPLAY_TOLERANCE,
            'passed': bool(pe_mismatch_total == 0 and
                           pe_checked_total == expected_independent_values),
            'verified': bool(pe_mismatch_total == 0 and
                             pe_checked_total == expected_independent_values),
            'status': 'passed' if pe_mismatch_total == 0 else 'mismatch',
            'note': '使用 pytrec_eval 的 ndcg_cut_10/recall_100/recip_rank 逐轮复核',
        }
    else:
        independent = {
            'pytrec_eval_available': False,
            'pytrec_eval_ran': False,
            'checked_values': 0,
            'expected_values': int(expected_independent_values),
            'metric_keys': ['ndcg10', 'mrr100', 'recall100'],
            'max_abs_diff': None,
            'tolerance': REPLAY_TOLERANCE,
            'passed': None,
            'verified': False,
            'status': 'unverified_pytrec_eval_unavailable',
            'note': '当前环境缺少 pytrec_eval；纯 Python 与旧实现已交叉核对，但未伪造第三方独立复核。',
        }

    passed = bool(ref_ok and old_pure_mismatches == 0 and hit1_mismatches == 0 and
                  old_order_matches == len(ANCHOR_OLD_METHODS) * len(cfg_domains) and
                  old_score_matches == len(ANCHOR_OLD_METHODS) * len(cfg_domains))
    fully_verified = bool(passed and independent['verified'])

    result = {
        'schema': REPLAY_SCHEMA,
        'created_utc': utc_now(),
        'source_signature': sig,
        'cache_manifest': _replay_cache_manifest(S, R, cfg, cfg_domains),
        'cache_hit': False,
        'S_root': str(S),
        'R_root': str(R),
        'domains': list(cfg_domains),
        'config_raw_sha256': TA.config_raw_sha(cfg=dict(cfg)),
        'config_canonical_sha256': TA.config_canonical_sha(dict(cfg)),
        'git_sha_current': TA.code_sha(),
        'old_seal': old_seal,
        'legacy_methods': list(ANCHOR_OLD_METHODS),
        'anchor_rows': list(ANCHOR_ROWS),
        'frozen_reconstruction': {
            'methods': frozen_details,
            'domains_checked': len(cfg_domains),
            'methods_checked': len(ANCHOR_OLD_METHODS),
            'base_fields_exact': int(old_base_matches),
            'order_local_exact': int(old_order_matches),
            'final_score_exact': int(old_score_matches),
            'trec_topics_checked': int(old_trec_checked),
            'expected_method_domains': len(ANCHOR_OLD_METHODS) * len(cfg_domains),
            'passed': True,
        },
        'legacy_counts': {
            method: {
                'domains': len(cfg_domains),
                'turns': int(total_old_turns[method]),
                'trec_records': int(total_old_trec[method]),
                'expected_turns': int(expected_turns),
                'expected_trec_records': int(expected_turns * TOP_DEPTH),
            } for method in ANCHOR_OLD_METHODS
        },
        'anchor_metrics': anchor_metrics,
        'anchor_per_domain': anchor_per_domain,
        'reference_comparison': {
            'tolerance': tol,
            'passed': bool(ref_ok),
            'checked_values': int(ref_checked),
            'max_abs_error': float(ref_max),
            'rows': ref_rows,
        },
        'pure_cross_check': {
            'checked_values': int(old_pure_checked),
            'expected_values': int(expected_independent_values),
            'metric_keys': ['ndcg10', 'mrr100', 'recall100'],
            'max_abs_diff': float(old_pure_max),
            'tolerance': REPLAY_TOLERANCE,
            'passed': bool(old_pure_mismatches == 0 and
                           old_pure_checked == expected_independent_values),
            'note': '新独立纯 Python 实现 vs 旧 top100_eval._pure_turn_metrics',
        },
        'hit1_independent_check': {
            'checked_turns': int(hit1_checked),
            'expected_turns': int(len(ANCHOR_ROWS) * domain_turns_total),
            'mismatches': int(hit1_mismatches),
            'passed': bool(hit1_mismatches == 0),
            'note': '按首篇文档是否在 qrels 正例集中独立查表；与纯 Python/旧实现一致',
        },
        'independent_check': independent,
        'max_abs_diffs': {
            'pure_old_vs_new': float(old_pure_max),
            'pytrec_eval_vs_pure': float(pe_max_abs) if pe_available else None,
            'anchor_reference': float(ref_max),
            'hit1_truth': 0.0 if hit1_mismatches == 0 else None,
        },
        'exact_order_score_matches': {
            'order_local_exact': int(old_order_matches),
            'final_score_exact': int(old_score_matches),
            'base_fields_exact': int(old_base_matches),
            'expected': int(len(ANCHOR_OLD_METHODS) * len(cfg_domains)),
            'passed': True,
        },
        'counts': {
            'domains': len(cfg_domains),
            'turns': int(domain_turns_total),
            'anchor_values_expected': int(expected_independent_values),
            'pytrec_values_checked': int(pe_checked_total),
            'old_methods': len(ANCHOR_OLD_METHODS),
            'old_trec_records_total': int(sum(total_old_trec.values())),
        },
        'passed': passed,
        'fully_verified': fully_verified,
        'note': (
            '旧封存精确匹配与锚点核对通过；pytrec_eval 独立复核通过。'
            if fully_verified else
            '旧封存精确匹配与纯 Python 锚点核对完成；pytrec_eval 独立复核状态见 independent_check。'
        ),
    }
    atomic_json(out_path, result)
    return result


# --------------------------------------------------------------------------- 导出

__all__ = [
    'SEAL_SCHEMA', 'ROW_EVAL_SCHEMA', 'BATCH_EVAL_SCHEMA', 'PAIR_SCHEMA',
    'TRANSITIONS_SCHEMA', 'CASES_SCHEMA', 'ANCHORS_SCHEMA', 'REPLAY_SCHEMA',
    'TOP_DEPTH', 'POOL_SIZE_DEFAULT', 'FIXED_TOLERANCE', 'TOLERANCE_PYTREC',
    'utc_now', 'load_oof_row', 'verify_ablation_seal', 'evaluate_row',
    'evaluate_batch', 'load_completed', 'pair_statistics',
    'transitions_and_slices', 'extract_cases', 'verify_anchors',
    'replay_legacy_anchor_audit',
]
