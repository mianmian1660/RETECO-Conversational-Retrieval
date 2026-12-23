"""百篇候选重排：只读输入加载、校验、对齐、稳定排序与哈希。

做什么：
- 固定十个新方法的机器键、中文名与顺序，以及无交换对照 `direct_fusion`；
- 只读加载旧运行根下的共享查询/候选表、LightOn/BGE 特征与基线分数；
- 从原始 150 列分数稳定降序恢复固定前百，绝不读取旧 `order` 或旧 TREC；
- 校验旧冻结清单（清单哈希、schema、git/config SHA、文件清单哈希与折分）；
- 提供预测数组校验、对话隔离键计算与五折隔离审计。

关键约束：
- 所有输入均只读；不修改 source_root，不写任何输出；
- 不复用旧 pipeline 的 `_check_frozen`（它要求当前 HEAD 等于旧冻结 SHA）；
- 候选池固定 150，基线局部前百深度固定 100，头部预算固定 30；
- 失败一律抛 ValueError/FileNotFoundError，不静默跳过。
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Mapping, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.joint import (  # noqa: E402,F401  (re-exported)
    atomic_json,
    atomic_npz,
    atomic_write_bytes,
    build_folds,
    candidate_order_hash,
    config,
    fingerprint,
    fold_assignment,
    label_matrix,
    load_folds,
    queries,
    query_keys_hash,
    read_json,
    read_jsonl,
    sha256_file,
    validate_folds,
)

__all__ = [
    'METHOD_IDS', 'CONTROL_ID', 'OUTPUT_METHOD_IDS', 'METHOD_NAMES_ZH',
    'METHOD_ORDER', 'TEXT_VIEW_IDS', 'POOL_SIZE', 'BASE_DEPTH', 'HEAD_DEPTH',
    'atomic_json', 'atomic_npz', 'atomic_write_bytes', 'build_folds',
    'candidate_order_hash', 'config', 'fingerprint', 'load_folds', 'queries',
    'query_keys_hash', 'read_json', 'read_jsonl', 'sha256_file', 'validate_folds',
    'load_candidate_table', 'load_source_features', 'load_baseline',
    'validate_source_root', 'load_train_labels', 'load_queries_source',
    'check_fold_isolation', 'split_conversation_keys',
    'conversation_intersection', 'stable_order', 'validate_prediction_arrays',
]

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
OUTPUT_METHOD_IDS = (CONTROL_ID,) + METHOD_IDS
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
METHOD_ORDER = {m: i for i, m in enumerate(METHOD_IDS)}
TEXT_VIEW_IDS = ('query_only', 'current_chunk', 'author_prompt', 'qwen_check')

POOL_SIZE = 150
BASE_DEPTH = 100
HEAD_DEPTH = 30

_WHITELIST_QUERY_FIELDS = (
    'split', 'domain', 'conversation', 'turn', 'topic', 'depth', 'query', 'history',
)


# --------------------------------------------------------------------------- 基础校验

def _pool_size(cfg: Optional[Mapping[str, Any]]) -> int:
    if not cfg:
        return POOL_SIZE
    cand = cfg.get('candidate') or {}
    pool = int(cand.get('pool_size', POOL_SIZE))
    if pool != POOL_SIZE:
        raise ValueError(f'top100 固定候选池为 {POOL_SIZE}，配置给的是 {pool}')
    return pool


def _n_folds(cfg: Optional[Mapping[str, Any]], folds: Optional[Mapping[str, Any]] = None) -> int:
    default = 5
    if folds is not None and folds.get('n_folds') is not None:
        default = int(folds['n_folds'])
    if cfg and isinstance(cfg.get('folds'), Mapping) and cfg['folds'].get('n') is not None:
        return int(cfg['folds']['n'])
    return default


def _as_int(value: Any, field: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{field} 不能为布尔值')
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, str) and value.strip().lstrip('-').isdigit():
        return int(value)
    raise ValueError(f'{field} 非整数: {value!r}')


def _normalize_query_row(item: Any, split: str, domain: str, index: int) -> dict:
    if not isinstance(item, Mapping):
        raise ValueError(f'查询行不是对象: index={index}')
    for field in ('split', 'domain', 'conversation', 'turn', 'topic'):
        if field not in item:
            raise ValueError(f'查询行缺少字段 {field}: index={index}')
    if str(item['split']) != split or str(item['domain']) != domain:
        raise ValueError(
            f'查询行 split/domain 与路径不一致: {item["split"]}/{item["domain"]} != {split}/{domain}')
    topic = str(item['topic'])
    if not topic:
        raise ValueError(f'查询行 topic 为空: index={index}')
    conversation = str(item['conversation'])
    if not conversation:
        raise ValueError(f'查询行 conversation 为空: topic={topic}')
    turn = _as_int(item['turn'], f'topic={topic} turn')
    depth_raw = item.get('depth', index)
    depth = _as_int(depth_raw, f'topic={topic} depth')
    return {
        'split': split,
        'domain': domain,
        'conversation': conversation,
        'turn': turn,
        'topic': topic,
        'depth': depth,
        'query': str(item.get('query', '') or ''),
        'history': str(item.get('history', '') or ''),
    }


def _validate_query_rows(rows: Sequence[Mapping[str, Any]], split: str, domain: str) -> None:
    if not rows:
        raise ValueError(f'{domain}/{split}: 查询表为空')
    seen_topics: set[str] = set()
    seen_keys: set[tuple[str, int]] = set()
    for row in rows:
        topic = str(row['topic'])
        key = (str(row['conversation']), int(row['turn']))
        if topic in seen_topics:
            raise ValueError(f'{domain}/{split}: 查询 topic 重复: {topic}')
        if key in seen_keys:
            raise ValueError(f'{domain}/{split}: 查询 (conversation, turn) 重复: {key}')
        seen_topics.add(topic)
        seen_keys.add(key)


def _read_raw_candidate_items(root: Path, split: str, domain: str,
                              rows: Sequence[Mapping[str, Any]]) -> list[list[dict]]:
    """按查询表顺序 + merged_rank 还原候选明细；校验 topic 集合与每轮 150 行。"""
    cpath = root / 'shared' / split / domain / 'candidates.jsonl'
    if not cpath.is_file():
        raise FileNotFoundError(f'缺少候选表: {cpath}')
    topics = [str(r['topic']) for r in rows]
    topic_to_row = {str(r['topic']): r for r in rows}
    buckets: dict[str, list[dict]] = {}
    raw = read_jsonl(cpath)
    for lineno, item in enumerate(raw, 1):
        if not isinstance(item, Mapping):
            raise ValueError(f'{cpath}:{lineno}: 候选行不是对象')
        topic = str(item.get('topic', ''))
        if topic not in topic_to_row:
            raise ValueError(f'{cpath}:{lineno}: 未知 topic {topic!r}')
        if 'split' in item and item.get('split') is not None and str(item['split']) != split:
            raise ValueError(f'{cpath}:{lineno}: split 错位 {item.get("split")!r}')
        if 'domain' in item and item.get('domain') is not None and str(item['domain']) != domain:
            raise ValueError(f'{cpath}:{lineno}: domain 错位 {item.get("domain")!r}')
        q = topic_to_row[topic]
        if 'conversation' in item and str(item['conversation']) != str(q['conversation']):
            raise ValueError(f'{cpath}:{lineno}: conversation 错位')
        if 'turn' in item and _as_int(item['turn'], 'candidate.turn') != int(q['turn']):
            raise ValueError(f'{cpath}:{lineno}: turn 错位')
        for field in ('doc_id', 'merged_rank'):
            if field not in item:
                raise ValueError(f'{cpath}:{lineno}: 候选行缺少 {field}')
        buckets.setdefault(topic, []).append(dict(item))
    if set(buckets) != set(topics):
        missing = sorted(set(topics) - set(buckets))[:3]
        extra = sorted(set(buckets) - set(topics))[:3]
        raise ValueError(
            f'{domain}/{split}: 候选 topic 集合不一致 missing={missing} extra={extra}')
    aligned: list[list[dict]] = []
    for topic in topics:
        items = buckets[topic]
        if len(items) != POOL_SIZE:
            raise ValueError(f'{domain}/{split}/{topic}: 候选数 {len(items)} != {POOL_SIZE}')
        ranked: list[tuple[int, dict]] = []
        for item in items:
            rank = _as_int(item['merged_rank'], f'{topic}.merged_rank')
            ranked.append((rank, item))
        ranked.sort(key=lambda pair: pair[0])
        ranks = [r for r, _ in ranked]
        if ranks != list(range(1, POOL_SIZE + 1)):
            raise ValueError(f'{domain}/{split}/{topic}: merged_rank 不是 1..{POOL_SIZE} 的排列')
        docs = [str(item['doc_id']) for _, item in ranked]
        if any(not d for d in docs) or len(set(docs)) != POOL_SIZE:
            raise ValueError(f'{domain}/{split}/{topic}: doc_id 缺失或重复')
        aligned.append([item for _, item in ranked])
    return aligned


# --------------------------------------------------------------------------- 查询与候选表

def load_queries_source(source_root: Path | str, split: str, domain: str,
                        cfg: Optional[Mapping[str, Any]] = None) -> list[dict]:
    """加载白名单查询行：优先 shared/<split>/<domain>/queries.json，校验 query_hash。"""
    if split not in ('train', 'dev'):
        raise ValueError(f'未知 split: {split}')
    root = Path(source_root)
    qpath = root / 'shared' / split / domain / 'queries.json'
    if qpath.is_file():
        raw = read_json(qpath)
        if not isinstance(raw, list) or not raw:
            raise ValueError(f'查询表为空或格式错误: {qpath}')
        rows = [_normalize_query_row(item, split, domain, i) for i, item in enumerate(raw)]
        source = 'shared'
    else:
        if cfg is None:
            raise FileNotFoundError(f'缺少查询表: {qpath}')
        raw_rows = queries(domain, split, dict(cfg))
        rows = [_normalize_query_row(item, split, domain, i) for i, item in enumerate(raw_rows)]
        source = 'dataset'
    _validate_query_rows(rows, split, domain)
    qhash = query_keys_hash(rows)
    meta_path = root / 'shared' / split / domain / 'candidates.meta.json'
    if meta_path.is_file():
        meta = read_json(meta_path)
        if meta.get('query_hash') != qhash:
            raise ValueError(
                f'{meta_path}: query_hash 不一致 {meta.get("query_hash")} != {qhash}')
        if meta.get('split') not in (None, split) or meta.get('domain') not in (None, domain):
            raise ValueError(f'{meta_path}: split/domain 与路径不一致')
    # 保留白名单查询字段（source 仅内部记录，不改变返回字段）。
    return [{k: row[k] for k in _WHITELIST_QUERY_FIELDS} for row in rows]


def load_candidate_table(source_root: Path | str, split: str, domain: str,
                         cfg: Optional[Mapping[str, Any]] = None
                         ) -> tuple[list[dict], np.ndarray, str, str]:
    """加载 shared 候选表并校验 query_hash/candidate_hash、150 篇唯一、merged_rank 1..150。

    返回 (rows, docs150[N,150] str, query_hash, candidate_hash)。
    """
    root = Path(source_root)
    base = root / 'shared' / split / domain
    qpath = base / 'queries.json'
    cpath = base / 'candidates.jsonl'
    mpath = base / 'candidates.meta.json'
    if not qpath.is_file():
        raise FileNotFoundError(f'缺少查询表: {qpath}')
    if not cpath.is_file():
        raise FileNotFoundError(f'缺少候选表: {cpath}')
    if not mpath.is_file():
        raise FileNotFoundError(f'缺少候选表 meta: {mpath}')
    _pool_size(cfg)
    rows = load_queries_source(root, split, domain, cfg)
    meta = read_json(mpath)
    schema = meta.get('schema')
    if schema is not None and schema != 'joint-candidates-meta-v1':
        raise ValueError(f'{mpath}: schema 错误 {schema!r}')
    if meta.get('split') not in (None, split) or meta.get('domain') not in (None, domain):
        raise ValueError(f'{mpath}: split/domain 与路径不一致')
    qhash = query_keys_hash(rows)
    if meta.get('query_hash') != qhash:
        raise ValueError(f'{mpath}: query_hash 不一致 {meta.get("query_hash")} != {qhash}')
    aligned = _read_raw_candidate_items(root, split, domain, rows)
    topics = [str(r['topic']) for r in rows]
    docs = [[str(item['doc_id']) for item in items] for items in aligned]
    chash = candidate_order_hash(topics, docs)
    if meta.get('candidate_hash') != chash:
        raise ValueError(
            f'{mpath}: candidate_hash 不一致 {meta.get("candidate_hash")} != {chash}')
    docs150 = np.asarray(docs, dtype=str)
    if docs150.shape != (len(rows), POOL_SIZE):
        raise ValueError(f'{domain}/{split}: docs150 形状错误 {docs150.shape}')
    return rows, docs150, qhash, chash


# --------------------------------------------------------------------------- 特征对齐

def _align_matrix_by_topics(array: np.ndarray, stored_topics: Any,
                            expected_topics: Sequence[str], name: str) -> np.ndarray:
    topics = [str(t) for t in np.asarray(stored_topics).tolist()]
    if len(topics) != len(expected_topics):
        raise ValueError(f'{name}: topics 长度 {len(topics)} != {len(expected_topics)}')
    if len(set(topics)) != len(topics):
        raise ValueError(f'{name}: topics 存在重复')
    if set(topics) != set(expected_topics):
        raise ValueError(f'{name}: topics 集合不一致')
    if topics == list(expected_topics):
        return array
    index = {t: i for i, t in enumerate(topics)}
    order = np.asarray([index[t] for t in expected_topics], dtype=np.int64)
    return array[order]


def load_source_features(source_root: Path | str, split: str, domain: str,
                         cfg: Optional[Mapping[str, Any]] = None) -> dict:
    """读取并对齐 LightOn/BGE 源特征与候选表（只读）。"""
    root = Path(source_root)
    base = root / 'shared' / split / domain
    rows, docs150, qhash, chash = load_candidate_table(root, split, domain, cfg)
    n_queries = len(rows)
    topics = [str(r['topic']) for r in rows]

    fpath = base / 'features_lighton.npz'
    fmpath = base / 'features_lighton.meta.json'
    spath = base / 'bge_candidate_scores.npz'
    smpath = base / 'bge_candidate_scores.meta.json'
    for path in (fpath, fmpath, spath, smpath):
        if not path.is_file():
            raise FileNotFoundError(f'缺少源特征文件: {path}')
    fmeta = read_json(fmpath)
    smeta = read_json(smpath)
    for meta, name in ((fmeta, str(fmpath)), (smeta, str(smpath))):
        if meta.get('query_hash') != qhash:
            raise ValueError(f'{name}: query_hash 不一致')
        if meta.get('candidate_hash') != chash:
            raise ValueError(f'{name}: candidate_hash 不一致')

    with np.load(fpath, allow_pickle=False) as data:
        for key in ('raw_diff', 'best_chunk'):
            if key not in data.files:
                raise ValueError(f'{fpath}: 缺少数组 {key}')
        raw_diff = np.asarray(data['raw_diff'], dtype=np.float32)
        lighton_best = np.asarray(data['best_chunk'], dtype=np.int32)
    if raw_diff.shape != (n_queries, POOL_SIZE):
        raise ValueError(f'{fpath}: raw_diff 形状 {raw_diff.shape} != {(n_queries, POOL_SIZE)}')
    if lighton_best.shape != raw_diff.shape:
        raise ValueError(f'{fpath}: best_chunk 形状 {lighton_best.shape} != {raw_diff.shape}')
    if not np.isfinite(raw_diff).all():
        raise ValueError(f'{fpath}: raw_diff 含非有限值')

    with np.load(spath, allow_pickle=False) as data:
        for key in ('full_best_chunk', 'current_best_chunk', 'chunk_count', 'text_sha'):
            if key not in data.files:
                raise ValueError(f'{spath}: 缺少数组 {key}')
        full_best = np.asarray(data['full_best_chunk'], dtype=np.int32)
        current_best = np.asarray(data['current_best_chunk'], dtype=np.int32)
        chunk_count = np.asarray(data['chunk_count'], dtype=np.int32)
        text_sha = np.asarray(data['text_sha'], dtype=str)
        if 'topics' in data.files:
            topics_arr = data['topics']
        else:
            topics_arr = None
    expected_shape = (n_queries, POOL_SIZE)
    for arr, name in ((full_best, 'full_best_chunk'), (current_best, 'current_best_chunk'),
                      (chunk_count, 'chunk_count'), (text_sha, 'text_sha')):
        if arr.shape != expected_shape:
            raise ValueError(f'{spath}: {name} 形状 {arr.shape} != {expected_shape}')
    if topics_arr is not None:
        full_best = _align_matrix_by_topics(full_best, topics_arr, topics, 'bge.full_best_chunk')
        current_best = _align_matrix_by_topics(current_best, topics_arr, topics,
                                               'bge.current_best_chunk')
        chunk_count = _align_matrix_by_topics(chunk_count, topics_arr, topics, 'bge.chunk_count')
        text_sha = _align_matrix_by_topics(text_sha, topics_arr, topics, 'bge.text_sha')
    if (chunk_count < 1).any():
        raise ValueError(f'{spath}: chunk_count 存在非正值')
    if np.array_equal(lighton_best, full_best):
        pass
    else:
        raise ValueError('features_lighton.best_chunk 与 bge_candidate_scores.full_best_chunk 不一致')
    if ((full_best < 0) | (full_best >= chunk_count)).any():
        raise ValueError(f'{spath}: full_best_chunk 超出 chunk_count 范围')
    if ((current_best < 0) | (current_best >= chunk_count)).any():
        raise ValueError(f'{spath}: current_best_chunk 超出 chunk_count 范围')

    aligned_items = _read_raw_candidate_items(root, split, domain, rows)
    bge_rank = np.full((n_queries, POOL_SIZE), np.nan, dtype=np.float64)
    bge_chunk_count = np.empty((n_queries, POOL_SIZE), dtype=np.int32)
    bge_text_sha_rows: list[list[str]] = []
    text_sha_list = text_sha.tolist()
    for i, items in enumerate(aligned_items):
        sha_row: list[str] = []
        for j, item in enumerate(items):
            if str(item['doc_id']) != str(docs150[i, j]):
                raise ValueError(f'{domain}/{split}/{topics[i]}: 候选文档顺序错位')
            raw_rank = item.get('bge_rank')
            if raw_rank is not None and raw_rank != '':
                try:
                    rank_val = float(raw_rank)
                except (TypeError, ValueError) as error:
                    raise ValueError(f'{domain}/{split}/{topics[i]}: bge_rank 非法') from error
                if not np.isfinite(rank_val) or rank_val <= 0:
                    raise ValueError(f'{domain}/{split}/{topics[i]}: bge_rank 非有限或非正')
                bge_rank[i, j] = rank_val
            if 'bge_chunk_count' not in item or item.get('bge_chunk_count') is None:
                raise ValueError(f'{domain}/{split}/{topics[i]}: 候选缺 bge_chunk_count')
            cc = _as_int(item['bge_chunk_count'], 'bge_chunk_count')
            if cc != int(chunk_count[i, j]):
                raise ValueError(
                    f'{domain}/{split}/{topics[i]}/{item["doc_id"]}: '
                    f'bge_chunk_count={cc} != chunk_count={int(chunk_count[i, j])}')
            bge_chunk_count[i, j] = cc
            if 'bge_text_sha' not in item or not item.get('bge_text_sha'):
                raise ValueError(f'{domain}/{split}/{topics[i]}: 候选缺 bge_text_sha')
            sha = str(item['bge_text_sha'])
            if sha != str(text_sha_list[i][j]):
                raise ValueError(
                    f'{domain}/{split}/{topics[i]}/{item["doc_id"]}: bge_text_sha 与 text_sha 不一致')
            sha_row.append(sha)
            if item.get('bge_best_chunk') is not None:
                if _as_int(item['bge_best_chunk'], 'bge_best_chunk') != int(lighton_best[i, j]):
                    raise ValueError(
                        f'{domain}/{split}/{topics[i]}/{item["doc_id"]}: '
                        'bge_best_chunk 与 features best_chunk 不一致')
        bge_text_sha_rows.append(sha_row)
    bge_text_sha = np.asarray(bge_text_sha_rows, dtype=str)
    return {
        'split': split,
        'domain': domain,
        'rows': rows,
        'topics': topics,
        'conversation': [str(r['conversation']) for r in rows],
        'turn': np.asarray([int(r['turn']) for r in rows], dtype=np.int64),
        'depth': np.asarray([int(r['depth']) for r in rows], dtype=np.int64),
        'docs150': docs150,
        'raw_diff': raw_diff,
        'best_chunk': lighton_best,
        'full_best_chunk': full_best,
        'current_best_chunk': current_best,
        'chunk_count': chunk_count,
        'text_sha': text_sha,
        'bge_rank': bge_rank,
        'bge_chunk_count': bge_chunk_count,
        'bge_text_sha': bge_text_sha,
        'query_hash': qhash,
        'candidate_hash': chash,
    }


# --------------------------------------------------------------------------- 稳定排序与基线

def stable_order(scores: np.ndarray) -> np.ndarray:
    """按分数降序稳定排序，返回下标；并列时保持原位置顺序。拒绝非有限值。"""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError(f'scores 必须为 1D 或 2D，收到 {arr.shape}')
    if arr.size == 0:
        return np.zeros(arr.shape, dtype=np.int64)
    if not np.isfinite(arr).all():
        raise ValueError('scores 含非有限值')
    return np.argsort(-arr, axis=-1, kind='stable').astype(np.int64)


def _load_npz(path: Path, keys: Sequence[str], allow_pickle: bool = False) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f'缺少文件: {path}')
    with np.load(path, allow_pickle=allow_pickle) as data:
        for key in keys:
            if key not in data.files:
                raise ValueError(f'{path}: 缺少数组 {key}')
        return {key: np.asarray(data[key]) for key in keys}


def _align_rows(topics_stored: Any, expected_topics: Sequence[str], arrays: Mapping[str, np.ndarray],
                name: str) -> tuple[list[str], dict]:
    topics = [str(t) for t in np.asarray(topics_stored).tolist()]
    if len(topics) != len(expected_topics):
        raise ValueError(f'{name}: topics 长度 {len(topics)} != {len(expected_topics)}')
    if len(set(topics)) != len(topics):
        raise ValueError(f'{name}: topics 存在重复')
    if set(topics) != set(expected_topics):
        raise ValueError(f'{name}: topics 集合与查询表不一致')
    order = None
    if topics != list(expected_topics):
        index = {t: i for i, t in enumerate(topics)}
        order = np.asarray([index[t] for t in expected_topics], dtype=np.int64)
    out = {}
    for key, arr in arrays.items():
        if arr.shape[0] != len(topics):
            raise ValueError(f'{name}: {key} 行数 {arr.shape[0]} != {len(topics)}')
        out[key] = arr if order is None else arr[order]
    return topics, out


def _verify_dev_sealed(root: Path, domain: str, npz_path: Path) -> dict:
    seal_path = root / 'predictions' / 'sealed.json'
    if not seal_path.is_file():
        raise FileNotFoundError(f'Dev 预测尚未封印，缺少 {seal_path}')
    seal = read_json(seal_path)
    if seal.get('schema') is not None and seal.get('schema') != 'joint-sealed-predictions-v1':
        raise ValueError(f'{seal_path}: schema 错误 {seal.get("schema")!r}')
    methods = seal.get('methods')
    if methods is not None and 'joint_rerank' not in list(methods):
        raise ValueError(f'{seal_path}: 封印方法列表缺少 joint_rerank')
    files = seal.get('files') or {}
    method_files = files.get('joint_rerank') or {}
    record = method_files.get(f'{domain}.npz')
    if not isinstance(record, Mapping):
        raise ValueError(f'{seal_path}: 缺少 joint_rerank/{domain}.npz 的记录')
    rel = record.get('path')
    if rel is not None:
        resolved = (root / str(rel)).resolve()
        if resolved != npz_path.resolve():
            raise ValueError(f'{seal_path}: 记录路径与预期不一致 {rel!r}')
    expected_sha = record.get('sha256')
    if not expected_sha:
        raise ValueError(f'{seal_path}: 记录缺少 sha256')
    actual_sha = sha256_file(npz_path)
    if actual_sha != expected_sha:
        raise ValueError(f'{npz_path}: 文件哈希与 sealed.json 不一致')
    if record.get('bytes') is not None and int(record['bytes']) != npz_path.stat().st_size:
        raise ValueError(f'{npz_path}: 文件大小与 sealed.json 不一致')
    return {'sealed_path': str(seal_path), 'sealed_sha256': sha256_file(seal_path),
            'record': dict(record)}


def _validate_train_folds(root: Path, domain: str, topics: Sequence[str],
                          conversations: Sequence[str], fold_arr: np.ndarray,
                          cfg: Optional[Mapping[str, Any]]) -> None:
    fold = np.asarray(fold_arr)
    if fold.ndim != 1 or len(fold) != len(topics):
        raise ValueError(f'{domain}: fold 形状错误 {fold.shape}')
    if not np.issubdtype(fold.dtype, np.integer):
        if np.issubdtype(fold.dtype, np.floating):
            if not np.equal(fold, np.floor(fold)).all():
                raise ValueError(f'{domain}: fold 非整数')
        else:
            raise ValueError(f'{domain}: fold 非整数类型')
    fold_i = fold.astype(np.int64)
    folds_path = root / 'folds' / 'folds.json'
    folds = load_folds(root) if folds_path.is_file() else None
    n_folds = _n_folds(cfg, folds)
    if folds is not None and int(folds.get('n_folds', n_folds)) != n_folds:
        raise ValueError(f'{domain}: folds.json n_folds 与配置不一致')
    if ((fold_i < 0) | (fold_i >= n_folds)).any():
        raise ValueError(f'{domain}: fold 取值越界或存在未分配行')
    conv_fold: dict[str, int] = {}
    for conv, f in zip(conversations, fold_i.tolist()):
        c = str(conv)
        if c in conv_fold and conv_fold[c] != int(f):
            raise ValueError(f'{domain}: 对话 {c} 跨折')
        conv_fold[c] = int(f)
    if folds is not None:
        try:
            expected = fold_assignment(folds, domain)
        except KeyError as error:
            raise ValueError(f'{domain}: folds.json 缺少该域折分配') from error
        if set(expected) != set(conv_fold):
            raise ValueError(f'{domain}: fold 对话集合与 folds.json 不一致')
        for c, f in conv_fold.items():
            if int(expected[c]) != f:
                raise ValueError(f'{domain}: 对话 {c} 的 fold={f} 与 folds.json {expected[c]} 不一致')
        topic_fold = {}
        for f in range(n_folds):
            for t in folds['folds'][f].get('topics', {}).get(domain, []):
                topic_fold[str(t)] = f
        if set(topic_fold) != set(map(str, topics)):
            raise ValueError(f'{domain}: fold topics 集合与基线 topics 不一致')
        for t, f in zip(topics, fold_i.tolist()):
            if topic_fold[str(t)] != int(f):
                raise ValueError(f'{domain}: topic {t} 的 fold={f} 与 folds.json 不一致')


def load_baseline(source_root: Path | str, split: str, domain: str,
                  cfg: Optional[Mapping[str, Any]] = None) -> dict:
    """加载无交换基线：scores 稳定降序取前 100，返回按基线位置对齐的全部数组。

    Train 读 oof/joint_rerank/<domain>.npz（scores/topics/fold）；
    Dev 读 predictions/joint_rerank/<domain>.npz 并核验 sealed.json 哈希。
    绝不读取旧 order 或旧 TREC 决定基线。
    """
    if split not in ('train', 'dev'):
        raise ValueError(f'未知 split: {split}')
    root = Path(source_root)
    feats = load_source_features(root, split, domain, cfg)
    rows = feats['rows']
    n_queries = len(rows)
    topics = list(feats['topics'])
    conversations = list(feats['conversation'])
    qhash = feats['query_hash']
    chash = feats['candidate_hash']
    seal_info = None
    if split == 'train':
        score_path = root / 'oof' / 'joint_rerank' / f'{domain}.npz'
        loaded = _load_npz(score_path, ('scores', 'topics', 'fold'))
        _, aligned = _align_rows(loaded['topics'], topics,
                                 {'scores': loaded['scores'], 'fold': loaded['fold']},
                                 f'oof/joint_rerank/{domain}.npz')
        scores_arr = aligned['scores']
        fold_arr = aligned['fold'].astype(np.int64)
        _validate_train_folds(root, domain, topics, conversations, fold_arr, cfg)
    else:
        score_path = root / 'predictions' / 'joint_rerank' / f'{domain}.npz'
        if not score_path.is_file():
            raise FileNotFoundError(f'缺少 Dev 预测文件: {score_path}')
        seal_info = _verify_dev_sealed(root, domain, score_path)
        loaded = _load_npz(score_path, ('scores', 'topics'))
        _, aligned = _align_rows(loaded['topics'], topics, {'scores': loaded['scores']},
                                 f'predictions/joint_rerank/{domain}.npz')
        scores_arr = aligned['scores']
        fold_arr = np.full(n_queries, -1, dtype=np.int64)
    if scores_arr.shape != (n_queries, POOL_SIZE):
        raise ValueError(f'{score_path}: scores 形状 {scores_arr.shape} != {(n_queries, POOL_SIZE)}')
    scores64 = np.asarray(scores_arr, dtype=np.float64)
    if not np.isfinite(scores64).all():
        raise ValueError(f'{score_path}: scores 含非有限值')
    score_sha = sha256_file(score_path)

    # 稳定降序取前 100；并列由原 150 列次序（即基线位置顺序）打破。
    order150 = stable_order(scores64)
    base_index = order150[:, :BASE_DEPTH].astype(np.int64)
    row_index = np.arange(n_queries, dtype=np.int64)[:, None]
    docs150 = np.asarray(feats['docs150'], dtype=str)
    doc_ids = docs150[row_index, base_index]
    novel = np.array([len(set(doc_ids[i].tolist())) == BASE_DEPTH for i in range(n_queries)],
                     dtype=bool)
    if not novel.all():
        raise ValueError(f'{domain}/{split}: 基线前百存在重复文档')

    scores150 = np.asarray(scores_arr, dtype=np.float32)
    base_score = scores150[row_index, base_index].astype(np.float32)
    p_full = np.asarray(feats['raw_diff'], dtype=np.float32)
    p = p_full[row_index, base_index].astype(np.float32)
    full_best_chunk = np.asarray(feats['full_best_chunk'], dtype=np.int32)[row_index, base_index]
    current_best_chunk = np.asarray(feats['current_best_chunk'], dtype=np.int32)[row_index,
                                                                                base_index]
    lighton_best_chunk = np.asarray(feats['best_chunk'], dtype=np.int32)[row_index, base_index]
    bge_rank = np.asarray(feats['bge_rank'], dtype=np.float64)[row_index, base_index]
    base_order_local = np.tile(np.arange(BASE_DEPTH, dtype=np.int64), (n_queries, 1))
    baseline_hash = fingerprint({
        'query_hash': qhash,
        'candidate_hash': chash,
        'file_sha256': score_sha,
    })
    return {
        'split': split,
        'domain': domain,
        'topics': np.asarray(topics, dtype=str),
        'conversation': np.asarray(conversations, dtype=str),
        'turn': np.asarray([int(r['turn']) for r in rows], dtype=np.int64),
        'depth': np.asarray([int(r['depth']) for r in rows], dtype=np.int64),
        'fold': fold_arr,
        'docs150': docs150,
        'scores150': scores150,
        'base_index': base_index,
        'doc_ids': doc_ids,
        'base_score': base_score,
        'p': p,
        'p_full': p_full,
        'full_best_chunk': full_best_chunk,
        'current_best_chunk': current_best_chunk,
        'lighton_best_chunk': lighton_best_chunk,
        'base_order_local': base_order_local,
        'baseline_hash': baseline_hash,
        'query_hash': qhash,
        'candidate_hash': chash,
        'bge_full_rank': bge_rank,
        'query_rows': rows,
        'score_file': score_path.relative_to(root).as_posix(),
        'score_file_sha256': score_sha,
        'seal': seal_info,
    }


# --------------------------------------------------------------------------- 旧冻结只读审计

def _check_file_record(path: Path, record: Mapping[str, Any], label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f'{label} 缺失: {path}')
    if record.get('sha256') is not None:
        actual = sha256_file(path)
        if actual != record['sha256']:
            raise ValueError(f'{label} 哈希不匹配: {path}')
    if record.get('bytes') is not None and int(record['bytes']) != path.stat().st_size:
        raise ValueError(f'{label} 大小不匹配: {path}')


def validate_source_root(source_root: Path | str,
                         cfg: Optional[Mapping[str, Any]] = None) -> dict:
    """只读核验旧冻结清单与文件；不要求当前 HEAD 等于旧冻结 SHA。"""
    root = Path(source_root)
    frozen_path = root / 'freeze' / 'frozen.json'
    sidecar = root / 'freeze' / 'frozen.sha256'
    if not frozen_path.is_file():
        raise FileNotFoundError(f'缺少旧冻结清单: {frozen_path}')
    if not sidecar.is_file():
        raise FileNotFoundError(f'缺少旧冻结哈希: {sidecar}')
    frozen_sha = sha256_file(frozen_path)
    recorded_sha = sidecar.read_text(encoding='utf-8').strip()
    if frozen_sha != recorded_sha:
        raise ValueError('frozen.json 哈希与 frozen.sha256 不一致')
    frozen = read_json(frozen_path)
    if frozen.get('schema') != 'joint-frozen-v1':
        raise ValueError(f'frozen.json schema 错误: {frozen.get("schema")!r}')
    source_cfg = (cfg or {}).get('source') if isinstance(cfg, Mapping) else None
    source_cfg = source_cfg if isinstance(source_cfg, Mapping) else {}
    if 'frozen_git_sha' in source_cfg and source_cfg['frozen_git_sha'] is not None:
        if frozen.get('git_sha') != source_cfg['frozen_git_sha']:
            raise ValueError(
                f'冻结 git_sha 不一致: {frozen.get("git_sha")} != {source_cfg["frozen_git_sha"]}')
    if 'config_sha' in source_cfg and source_cfg['config_sha'] is not None:
        if frozen.get('config_sha') != source_cfg['config_sha']:
            raise ValueError(
                f'冻结 config_sha 不一致: {frozen.get("config_sha")} != {source_cfg["config_sha"]}')

    # folds 哈希
    folds_path = root / 'folds' / 'folds.json'
    if not folds_path.is_file():
        raise FileNotFoundError(f'缺少折分文件: {folds_path}')
    folds = load_folds(root)
    folds_hash = folds.get('hash')
    train_fit = frozen.get('train_fit_scope') or {}
    if train_fit.get('folds_hash') is not None and train_fit['folds_hash'] != folds_hash:
        raise ValueError('folds.json hash 与冻结记录不一致')

    # oof_hashes 列出的每个文件存在且哈希一致
    oof_hashes = frozen.get('oof_hashes')
    if not isinstance(oof_hashes, Mapping) or not oof_hashes:
        raise ValueError('frozen.json 缺少 oof_hashes')
    oof_checked = 0
    for method_id, domains_map in oof_hashes.items():
        if not isinstance(domains_map, Mapping):
            raise ValueError(f'oof_hashes[{method_id}] 格式错误')
        for domain, record in domains_map.items():
            path = root / 'oof' / str(method_id) / f'{domain}.npz'
            _check_file_record(path, record, f'oof/{method_id}/{domain}.npz')
            oof_checked += 1

    # feature_artifacts 列出的每个文件存在且哈希一致
    feature_artifacts = frozen.get('feature_artifacts')
    if not isinstance(feature_artifacts, Mapping) or not isinstance(
            feature_artifacts.get('files'), Mapping):
        raise ValueError('frozen.json 缺少 feature_artifacts.files')
    feature_files = feature_artifacts['files']
    if feature_artifacts.get('digest') is not None:
        if fingerprint(feature_files) != feature_artifacts['digest']:
            raise ValueError('feature_artifacts.digest 与文件记录不一致')
    feature_checked = 0
    for domain, records in feature_files.items():
        if not isinstance(records, Mapping):
            raise ValueError(f'feature_artifacts.files[{domain}] 格式错误')
        for name, record in records.items():
            path = root / 'shared' / 'train' / str(domain) / str(name)
            _check_file_record(path, record, f'shared/train/{domain}/{name}')
            feature_checked += 1

    # labels/train 文件存在（并核对冻结记录中的哈希）
    label_files = train_fit.get('label_files')
    domains: list[str] = []
    if isinstance(label_files, Mapping) and label_files:
        domains = [str(d) for d in label_files.keys()]
    elif cfg and isinstance(cfg, Mapping) and cfg.get('domains'):
        domains = [str(d) for d in cfg['domains']]
    else:
        domains = [str(d) for d in feature_files.keys()]
    labels_checked = 0
    computed_records = {}
    for domain in domains:
        path = root / 'labels' / 'train' / f'{domain}.npz'
        if not path.is_file():
            raise FileNotFoundError(f'缺少 Train 标签: {path}')
        record = label_files.get(domain) if isinstance(label_files, Mapping) else None
        if record is not None:
            _check_file_record(path, record, f'labels/train/{domain}.npz')
            computed_records[domain] = {'bytes': record.get('bytes', path.stat().st_size),
                                        'sha256': record.get('sha256', sha256_file(path))}
        else:
            computed_records[domain] = {'bytes': path.stat().st_size,
                                        'sha256': sha256_file(path)}
        labels_checked += 1
    if isinstance(label_files, Mapping) and label_files and train_fit.get('label_digest') is not None:
        if fingerprint(dict(label_files)) != train_fit['label_digest']:
            raise ValueError('train_fit_scope.label_digest 与 label_files 不一致')

    # 若冻结记录包含 selection 文件记录，也核对哈希
    selection_audit = None
    selection = frozen.get('selection')
    if isinstance(selection, Mapping) and selection.get('path'):
        sel_path = root / str(selection['path'])
        if not sel_path.is_file():
            raise FileNotFoundError(f'缺少冻结选择记录: {sel_path}')
        if selection.get('sha256') is not None and sha256_file(sel_path) != selection['sha256']:
            raise ValueError('冻结选择记录哈希不匹配')
        selection_audit = {'path': str(selection['path']),
                           'sha256': sha256_file(sel_path)}

    audit = {
        'schema': 'top100-source-audit-v1',
        'source_root': str(root),
        'frozen_path': str(frozen_path),
        'frozen_sha256': frozen_sha,
        'frozen_sha256_match': True,
        'frozen_schema': frozen.get('schema'),
        'git_sha': frozen.get('git_sha'),
        'config_sha': frozen.get('config_sha'),
        'recommended_method': frozen.get('recommended_method'),
        'folds_hash': folds_hash,
        'oof_files_checked': oof_checked,
        'feature_files_checked': feature_checked,
        'label_files_checked': labels_checked,
        'label_files': computed_records,
        'selection': selection_audit,
        'verified': True,
        'checks': [
            'frozen.sha256 == sha256(frozen.json)',
            'schema == joint-frozen-v1',
            'config git/config sha (when provided)',
            'folds.json hash',
            'oof_hashes files exist and sha256 match',
            'feature_artifacts files exist and sha256 match',
            'labels/train files exist and match frozen records',
        ],
    }
    if source_cfg:
        audit['expected_git_sha'] = source_cfg.get('frozen_git_sha')
        audit['expected_config_sha'] = source_cfg.get('config_sha')
    return audit


# --------------------------------------------------------------------------- 标签

def load_train_labels(source_root: Path | str, cfg: Optional[Mapping[str, Any]],
                      domain: str) -> dict:
    """读取 labels/train/<domain>.npz，校验 topics 对齐与 y/R/H 形状。"""
    root = Path(source_root)
    path = root / 'labels' / 'train' / f'{domain}.npz'
    if not path.is_file():
        raise FileNotFoundError(f'缺少 Train 标签: {path}')
    rows = load_queries_source(root, 'train', domain, cfg)
    topics = [str(r['topic']) for r in rows]
    data = np.load(path, allow_pickle=True)
    for key in ('topics', 'y', 'R', 'H'):
        if key not in data.files:
            raise ValueError(f'{path}: 缺少数组 {key}')
    stored = [str(t) for t in np.asarray(data['topics']).tolist()]
    if stored != topics:
        if len(stored) == len(topics) and set(stored) == set(topics):
            raise ValueError(f'{path}: 标签 topics 顺序与查询表不一致')
        raise ValueError(f'{path}: 标签 topics 与查询表不一致')
    n_queries = len(rows)
    y = np.asarray(data['y'], dtype=np.uint8)
    R = np.asarray(data['R'], dtype=np.int32)
    H = np.asarray(data['H'], dtype=np.int32)
    if y.shape != (n_queries, POOL_SIZE):
        raise ValueError(f'{path}: y 形状 {y.shape} != {(n_queries, POOL_SIZE)}')
    if ((y != 0) & (y != 1)).any():
        raise ValueError(f'{path}: y 含 0/1 之外的值')
    if R.shape != (n_queries,) or H.shape != (n_queries,):
        raise ValueError(f'{path}: R/H 形状错误 R={R.shape} H={H.shape}')
    if (R < 0).any() or (H < 0).any():
        raise ValueError(f'{path}: R/H 含负值')
    if not np.array_equal(H, y.sum(axis=1, dtype=np.int32)):
        raise ValueError(f'{path}: H 与 y.sum 不一致')
    if (H > R).any():
        raise ValueError(f'{path}: 池内正例 H 超过全库正例 R')
    label_sha = str(np.asarray(data['label_sha']).tolist()[0]) if 'label_sha' in data.files else None
    return {
        'domain': str(domain),
        'split': 'train',
        'topics': topics,
        'y': y,
        'R': R,
        'H': H,
        'label_sha': label_sha,
        'path': str(path),
        'sha256': sha256_file(path),
    }


# --------------------------------------------------------------------------- 折分隔离

def split_conversation_keys(folds: Mapping[str, Any], domain: str, fold: int
                            ) -> tuple[set, set]:
    """返回 (A_keys, B_keys)：A 为 fold!=f，B 为 fold==f，键为 (domain, conversation)。"""
    if isinstance(folds, Mapping) and 'folds' in folds:
        assignment = fold_assignment(folds, domain)
    elif isinstance(folds, Mapping):
        assignment = {str(k): int(v) for k, v in folds.items()}
    else:
        raise ValueError('folds 必须为 folds 字典或 conversation->fold 映射')
    fold_int = int(fold)
    a_keys: set = set()
    b_keys: set = set()
    for conv, f in assignment.items():
        key = (str(domain), str(conv))
        if int(f) == fold_int:
            b_keys.add(key)
        else:
            a_keys.add(key)
    return a_keys, b_keys


def conversation_intersection(a_keys: Sequence[Any], b_keys: Sequence[Any]) -> set:
    return set(a_keys) & set(b_keys)


def check_fold_isolation(source_root: Path | str,
                         cfg: Optional[Mapping[str, Any]] = None) -> dict:
    """验证五折按 domain+conversation 完整分组、train 行 fold 分配与 A/B 交集为空。"""
    root = Path(source_root)
    folds = load_folds(root)
    n_folds = _n_folds(cfg, folds)
    if int(folds.get('n_folds', n_folds)) != n_folds:
        raise ValueError('folds.json n_folds 与配置不一致')
    domains: list[str] = []
    if cfg and isinstance(cfg, Mapping) and cfg.get('domains'):
        domains = [str(d) for d in cfg['domains']]
    else:
        doms: set[str] = set()
        for f in range(n_folds):
            doms.update((folds['folds'][f].get('conversations') or {}).keys())
        domains = sorted(doms)
    per_fold: list[dict] = []
    domain_reports: dict[str, dict] = {}
    for domain in domains:
        conv_assignment: dict[str, int] = {}
        fold_conversations: dict[int, list[str]] = {}
        for f in range(n_folds):
            node = folds['folds'][f].get('conversations') or {}
            if domain not in node:
                raise ValueError(f'folds.json fold{f} 缺少域 {domain}')
            convs = [str(c) for c in node[domain]]
            if len(convs) != len(set(convs)):
                raise ValueError(f'{domain}: fold{f} 对话列表重复')
            for c in convs:
                if c in conv_assignment:
                    raise ValueError(f'{domain}: 对话 {c} 跨折重复')
                conv_assignment[c] = f
            fold_conversations[f] = convs
        fold_topics: dict[int, list[str]] = {}
        all_topics: list[str] = []
        for f in range(n_folds):
            node = folds['folds'][f].get('topics') or {}
            topics_f = [str(t) for t in node.get(domain, [])]
            if len(topics_f) != len(set(topics_f)):
                raise ValueError(f'{domain}: fold{f} topics 重复')
            fold_topics[f] = topics_f
            all_topics.extend(topics_f)
        if len(all_topics) != len(set(all_topics)):
            raise ValueError(f'{domain}: 轮次跨折重复')
        for f in range(n_folds):
            turns_node = folds['folds'][f].get('turns') or {}
            if domain in turns_node and int(turns_node[domain]) != len(fold_topics[f]):
                raise ValueError(f'{domain}: fold{f} turns 字段与 topics 数不一致')

        qpath = root / 'shared' / 'train' / domain / 'queries.json'
        qrows = load_queries_source(root, 'train', domain, cfg) if qpath.is_file() else None
        if qrows is not None:
            qtopics = [str(r['topic']) for r in qrows]
            qconv_topic = {str(r['topic']): str(r['conversation']) for r in qrows}
            if set(qtopics) != set(all_topics):
                raise ValueError(f'{domain}: folds topics 与查询表不一致')
            if set(conv_assignment) != set(str(r['conversation']) for r in qrows):
                raise ValueError(f'{domain}: folds 对话集合与查询表不一致')
            for f in range(n_folds):
                for topic in fold_topics[f]:
                    conv = qconv_topic[topic]
                    if conv_assignment.get(conv) != f:
                        raise ValueError(f'{domain}: topic {topic} 的对话 {conv} 不在 fold{f}')
        else:
            qtopics = None

        topic_fold = {t: f for f in range(n_folds) for t in fold_topics[f]}
        for f in range(n_folds):
            a_keys, b_keys = split_conversation_keys(folds, domain, f)
            inter = conversation_intersection(a_keys, b_keys)
            if inter:
                raise ValueError(f'{domain}: fold{f} A/B 对话交集非空: {sorted(inter)[:3]}')
            # A/B 必须恰好等于 fold 分配定义
            expected_b = {(domain, c) for c in fold_conversations[f]}
            if b_keys != expected_b:
                raise ValueError(f'{domain}: fold{f} B 对话集合不一致')
            if a_keys & expected_b:
                raise ValueError(f'{domain}: fold{f} A/B 对话交集非空')
            per_fold.append({
                'fold': f,
                'domain': domain,
                'conversations_train': len(a_keys),
                'conversations_eval': len(b_keys),
                'turns_train': int(sum(len(fold_topics[g]) for g in range(n_folds) if g != f)),
                'turns_eval': len(fold_topics[f]),
                'conversation_intersection': len(inter),
            })

        labels_checked = False
        labels_path = root / 'labels' / 'train' / f'{domain}.npz'
        if labels_path.is_file():
            lab = np.load(labels_path, allow_pickle=True)
            if 'topics' not in lab.files:
                raise ValueError(f'{labels_path}: 缺少 topics')
            lab_topics = [str(t) for t in np.asarray(lab['topics']).tolist()]
            if len(lab_topics) != len(set(lab_topics)):
                raise ValueError(f'{labels_path}: topics 重复')
            if set(lab_topics) != set(all_topics):
                raise ValueError(f'{labels_path}: topics 与 folds 不一致')
            if qtopics is not None and lab_topics != qtopics:
                raise ValueError(f'{labels_path}: topics 顺序与查询表不一致')
            lab_fold = np.asarray([topic_fold[t] for t in lab_topics], dtype=np.int64)
            for f in range(n_folds):
                if int((lab_fold == f).sum()) != len(fold_topics[f]):
                    raise ValueError(f'{domain}: fold{f} 标签行数不一致')
            labels_checked = True

        oof_checked = False
        oof_path = root / 'oof' / 'joint_rerank' / f'{domain}.npz'
        if oof_path.is_file():
            oof = np.load(oof_path, allow_pickle=False)
            if 'topics' not in oof.files or 'fold' not in oof.files:
                raise ValueError(f'{oof_path}: 缺少 topics/fold，无法验证外折分配')
            oof_topics = [str(t) for t in np.asarray(oof['topics']).tolist()]
            oof_fold = np.asarray(oof['fold'], dtype=np.int64)
            if len(oof_topics) != len(oof_fold) or len(oof_topics) != len(set(oof_topics)):
                raise ValueError(f'{oof_path}: topics/fold 长度或唯一性错误')
            if set(oof_topics) != set(all_topics):
                raise ValueError(f'{oof_path}: topics 与 folds 不一致')
            for topic, f in zip(oof_topics, oof_fold.tolist()):
                if int(f) != topic_fold[topic]:
                    raise ValueError(f'{oof_path}: topic {topic} fold={f} 与折分不一致')
            oof_checked = True

        domain_reports[domain] = {
            'conversations': len(conv_assignment),
            'turns': len(all_topics),
            'fold_turns': [len(fold_topics[f]) for f in range(n_folds)],
            'conversations_per_fold': [len(fold_conversations[f]) for f in range(n_folds)],
            'labels_checked': labels_checked,
            'oof_checked': oof_checked,
        }
    conv_key_payload = {
        dom: [domain_reports[dom]['conversations_per_fold']] for dom in domains
    }
    report = {
        'schema': 'top100-fold-isolation-v1',
        'source_root': str(root),
        'n_folds': n_folds,
        'domains': domain_reports,
        'per_fold': per_fold,
        'conversation_key_hash': fingerprint(conv_key_payload),
        'checks': [
            'folds.json hash',
            'conversation belongs to exactly one fold per domain',
            'fold topics partition query topics',
            'labels/train row fold assignment matches folds',
            'oof joint_rerank fold assignment matches folds (when present)',
            'A(fold!=f) and B(fold==f) conversation key intersection empty',
        ],
    }
    report['report_hash'] = fingerprint(report)
    return report


# --------------------------------------------------------------------------- 预测数组校验

def validate_prediction_arrays(order_local: Any, base_index: Any, movable_depth: int,
                               base_order_local: Any = None) -> dict:
    """校验十组预测局部顺序与基线前百映射。

    - order_local 与 base_index 形状均为 (N,100)；
    - order_local 每行是 0..99 的完整排列（因此前十必为前百子集）；
    - base_index 每行是 100 个唯一非负原候选下标；
    - 按 order_local 取 base_index 得到 100 个唯一原候选下标；
    - movable_depth==30 时后 70 位 order_local[:,30:]==30..99；
    - movable_depth==100 时允许整百篇重排。
    失败一律抛 ValueError。
    """
    order = np.asarray(order_local)
    base = np.asarray(base_index)
    if order.ndim != 2 or order.shape[1] != BASE_DEPTH:
        raise ValueError(f'order_local 形状必须为 (N,{BASE_DEPTH})，收到 {order.shape}')
    if base.shape != order.shape:
        raise ValueError(f'base_index 形状 {base.shape} != order_local {order.shape}')
    if not np.issubdtype(order.dtype, np.integer):
        raise ValueError(f'order_local 必须为整数类型，收到 {order.dtype}')
    if not np.issubdtype(base.dtype, np.integer):
        raise ValueError(f'base_index 必须为整数类型，收到 {base.dtype}')
    if isinstance(movable_depth, (bool, np.bool_)) or not isinstance(
            movable_depth, (int, np.integer)) or int(movable_depth) not in (HEAD_DEPTH, BASE_DEPTH):
        raise ValueError(f'movable_depth 必须为 {HEAD_DEPTH} 或 {BASE_DEPTH}，收到 {movable_depth!r}')
    mov = int(movable_depth)
    n_rows = order.shape[0]
    if n_rows:
        if ((order < 0) | (order >= BASE_DEPTH)).any():
            raise ValueError('order_local 取值超出 0..99')
        expected_perm = np.tile(np.arange(BASE_DEPTH, dtype=np.int64), (n_rows, 1))
        if not np.array_equal(np.sort(order.astype(np.int64), axis=1), expected_perm):
            raise ValueError('order_local 每行必须为 0..99 的完整排列')
        if (base < 0).any():
            raise ValueError('base_index 含负下标')
        base_sorted = np.sort(base.astype(np.int64), axis=1)
        if (base_sorted[:, 1:] == base_sorted[:, :-1]).any():
            raise ValueError('base_index 每行原候选下标必须唯一')
        gathered = np.take_along_axis(base.astype(np.int64), order.astype(np.int64), axis=1)
        gathered_sorted = np.sort(gathered, axis=1)
        if (gathered_sorted[:, 1:] == gathered_sorted[:, :-1]).any():
            raise ValueError('按 order_local 取 base_index 存在重复原候选下标')
        base_sets = [set(base[i].astype(np.int64).tolist()) for i in range(n_rows)]
        for i in range(n_rows):
            if not set(gathered[i, :10].tolist()).issubset(base_sets[i]):
                raise ValueError('前十原候选必须是前百子集')
        if mov == HEAD_DEPTH:
            expected_tail = np.tile(
                np.arange(HEAD_DEPTH, BASE_DEPTH, dtype=np.int64), (n_rows, 1))
            if not np.array_equal(order[:, HEAD_DEPTH:].astype(np.int64), expected_tail):
                raise ValueError('movable_depth=30 时后 70 位必须逐位保持 30..99')
    if base_order_local is not None:
        base_order = np.asarray(base_order_local)
        if base_order.shape != order.shape:
            raise ValueError('base_order_local 形状必须与 order_local 一致')
        if not np.issubdtype(base_order.dtype, np.integer):
            raise ValueError('base_order_local 必须为整数类型')
        if n_rows:
            expected_perm = np.tile(np.arange(BASE_DEPTH, dtype=np.int64), (n_rows, 1))
            if not np.array_equal(np.sort(base_order.astype(np.int64), axis=1), expected_perm):
                raise ValueError('base_order_local 每行必须为 0..99 的排列')
        if mov == HEAD_DEPTH and n_rows:
            if not np.array_equal(order[:, HEAD_DEPTH:].astype(np.int64),
                                  base_order[:, HEAD_DEPTH:].astype(np.int64)):
                raise ValueError('movable_depth=30 时后 70 位必须等于 base_order_local')
    return {'rows': int(n_rows), 'movable_depth': mov, 'valid': True}
