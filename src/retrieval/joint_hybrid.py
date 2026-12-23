"""本地多源混合检索：BM25 三路 + BGE 双视角 RRF60、候选合并与基础特征。

做什么（全程本地，禁用任何云端/商业特征）：
1. `merge`：读取 BGE search 的 full/current 深度排名与官方 BM25 词法索引，
   构造五视角 RRF60（首轮 b1+df；追问 b1/b0/bl/df/dc），先锁定 BGE 前百，
   再按 Hunter RRF 顺序补 50（不足时延长融合列表，仍不足才用 BGE 第 101 名起），
   落盘每轮 150 行候选表（各来源真实名次/原始分/出现标记），并预计算词法、
   RRF 与上下文特征。词法特征需要 pyserini 官方 BM25 环境。
2. `features`：在 joint_bge rescore 回写真实 BGE 候选分数/名次后，加入 BGE 双视角
   特征与留一语义中心（本地 RRF 前 5 文档的 BGE 均值向量，排除自身），输出
   最终 candidates（若有更新）、`base_features.npz/.meta.json` 与 `context.npz/.meta.json`。
   该阶段只读磁盘索引向量，不需要 pyserini 或 BGE 权重。

关键约束：
- 不读 qrels/标签；第一组白名单不包含 LightOn/先验/历史特征，本模块也不产生它们。
- 候选表缺失的来源名次记为 null，不用并集行号代替；换序后按主键还原一致。
- 形状固定 N×150×F；缺值用 NaN + mask=False，禁止零填充损坏。
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common.base as C  # noqa: E402
from common.joint import (  # noqa: E402
    REPO,
    atomic_json,
    atomic_jsonl,
    atomic_npz,
    candidate_order_hash,
    config,
    config_sha,
    corpus,
    corpus_sha,
    fingerprint,
    queries,
    query_keys_hash,
    read_json,
    read_jsonl,
    sha256_file,
    validate_feature_columns,
)
from retrieval import joint_bge  # noqa: E402

SCHEMA_CANDIDATES = 'joint-candidate-v1'
SCHEMA_CANDIDATES_META = 'joint-candidates-meta-v1'
SCHEMA_BASE_FEATURES = 'joint-base-features-v1'
SCHEMA_CONTEXT = 'joint-context-v1'
SCHEMA_PRE = 'joint-pre-bge-features-v1'
IMPLEMENTATION_VERSION = 'joint-hybrid-v1'

PRONOUNS = frozenset({
    'it', 'its', 'itself', 'this', 'that', 'these', 'those',
    'they', 'them', 'their', 'theirs', 'he', 'him', 'his',
    'she', 'her', 'hers', 'such', 'same', 'former', 'latter', 'above',
})
TURN_HEADER_RE = re.compile(
    r'(?:^|\n)(?=(?:Turn\s*\d+\s*:|User\s*:|Question\s*:|Q\d*\s*:))', re.I)
USER_LINE_RE = re.compile(r'^(?:User|Question|Q\d*)\s*:\s*(.*)$', re.I)
ASSISTANT_LINE_RE = re.compile(r'^(?:Assistant|Answer|A\d*|System)\s*:', re.I)

# 与 Hunter build_hybrid_pool.py 的 MinMax 权重保持同一纯本地定义。
MINMAX_WEIGHTS_T1 = {'b1': 0.38, 'df': 0.62}
MINMAX_WEIGHTS_T2 = {'b1': 0.32, 'b0': 0.08, 'bl': 0.08, 'df': 0.52, 'dc': 0.22}
VIEWS = ('b1', 'b0', 'bl', 'df', 'dc')

LEXICAL_COLUMNS = [
    'bm25_b1_raw', 'bm25_b1_ratio', 'bm25_b1_z',
    'current_bm25_raw', 'current_bm25_ratio', 'current_bm25_z',
    'history_bm25_raw', 'history_bm25_ratio',
    'last_turn_bm25_raw', 'last_turn_bm25_ratio',
    'full_cover', 'full_idf_cover',
    'current_cover', 'current_idf_cover',
    'history_cover', 'history_idf_cover',
    'last_turn_cover',
    'full_maxp_idf_cover', 'current_maxp_idf_cover', 'history_maxp_idf_cover',
    'full_bigram_cover', 'current_bigram_cover', 'history_bigram_cover',
    'full_min_span_prox', 'current_min_span_prox',
    'cover_product', 'bm25_q_minus_h', 'history_only_signal', 'qh_overlap',
]
BGE_COLUMNS = [
    'bge_full_raw', 'bge_full_ratio', 'bge_full_z',
    'bge_current_raw', 'bge_current_ratio', 'bge_current_z',
    'bge_full_minus_current',
    'bge_rank_inv_full', 'bge_rank_inv_current',
    'bge_best_chunk_index', 'bge_chunk_count', 'bge_doc_tokens_log',
    'bge_full_top100_flag', 'bge_in_extended_depth',
]
RRF_COLUMNS = [
    'rrf_score', 'rrf_score_z', 'rrf_rank_inv', 'rrf_minmax_score',
    'rrf_b1_inv_rank', 'rrf_b0_inv_rank', 'rrf_bl_inv_rank',
    'rrf_df_inv_rank', 'rrf_dc_inv_rank',
    'multi_source_cnt', 'both_lex_dense', 'df_minus_b1_rank', 'lex_dense_agreement',
]
LOO_COLUMNS = ['loo_center_cos']
TURN_COLUMNS = ['depth_norm', 'query_len_log', 'has_pronoun']
PRE_BGE_COLUMNS = LEXICAL_COLUMNS + RRF_COLUMNS + TURN_COLUMNS
BASE_FEATURE_COLUMNS = (
    LEXICAL_COLUMNS + BGE_COLUMNS + RRF_COLUMNS + LOO_COLUMNS + TURN_COLUMNS
)
CONTEXT_COLUMNS = [
    'is_first_turn', 'has_history', 'history_len_log',
    'bge_full_gap_top1_top2', 'bge_full_gap_top1_top10', 'rrf_gap_top1_top2',
    'bm25_b1_gap_top1_top10',
    'top10_overlap_bge_full_rrf', 'top10_overlap_bge_full_bm25_b1',
    'top10_overlap_rrf_bm25_b1', 'top10_overlap_bge_full_current',
]
COLUMN_ALIASES = {
    'anchor_bm25_full_z': 'bm25_b1_z',
    'anchor_bge_full_z': 'bge_full_z',
    'anchor_hybrid_rrf_z': 'rrf_score_z',
}


# --------------------------------------------------------------------------- 文本工具（移植 Hunter prepare.py 纯本地部分）

def extract_last_turn(history: str) -> str:
    text = (history or '').strip()
    if not text:
        return ''
    blocks = [b.strip() for b in TURN_HEADER_RE.split(text) if b.strip()]
    if len(blocks) >= 2:
        return blocks[-1]
    paras = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
    if len(paras) >= 2:
        return paras[-1]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ''


def query_with_last_turn(row: Mapping[str, Any]) -> str:
    last = extract_last_turn(str(row.get('history') or ''))
    return str(row['query']) + (f'\n\nConversation History:\n{last}' if last else '')


def content_bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    return {
        (tokens[i], tokens[i + 1])
        for i in range(len(tokens) - 1)
        if not (tokens[i] in C.STOP and tokens[i + 1] in C.STOP)
    }


def min_distinct_term_proximity(matched_terms: set[str], pos_map: Mapping[str, Sequence[int]],
                                idf: Mapping[str, float], max_terms: int = 8) -> float:
    if len(matched_terms) < 2:
        return 0.0
    if len(matched_terms) > max_terms:
        terms = sorted(matched_terms, key=lambda w: -idf.get(w, 0.0))[:max_terms]
    else:
        terms = list(matched_terms)
    events = []
    for tid, w in enumerate(terms):
        for p in pos_map.get(w, ()):
            events.append((p, tid))
    if len(events) < 2:
        return 0.0
    events.sort()
    min_dist = None
    prev_p, prev_t = events[0]
    for p, t in events[1:]:
        if t != prev_t:
            d = p - prev_p
            if min_dist is None or d < min_dist:
                min_dist = d
                if min_dist <= 1:
                    break
        prev_p, prev_t = p, t
    if min_dist is None:
        return 0.0
    return 1.0 / math.log2(2.0 + min_dist)


def cross_term_proximity(q_matched: set[str], h_matched: set[str],
                         pos_map: Mapping[str, Sequence[int]],
                         idf: Mapping[str, float], max_terms: int = 8) -> float:
    if not q_matched or not h_matched:
        return 0.0
    h_side = (h_matched - q_matched) or h_matched
    q_list = sorted(q_matched, key=lambda w: -idf.get(w, 0.0))[:max_terms]
    h_list = sorted(h_side, key=lambda w: -idf.get(w, 0.0))[:max_terms]
    events = []
    for w in q_list:
        for p in pos_map.get(w, ()):
            events.append((p, 0))
    for w in h_list:
        for p in pos_map.get(w, ()):
            events.append((p, 1))
    if len(events) < 2:
        return 0.0
    events.sort()
    min_dist = None
    prev_p, prev_s = events[0]
    for p, s in events[1:]:
        if s != prev_s:
            d = p - prev_p
            if min_dist is None or d < min_dist:
                min_dist = d
                if min_dist <= 1:
                    break
        prev_p, prev_s = p, s
    if min_dist is None:
        return 0.0
    return 1.0 / math.log2(2.0 + min_dist)


def extract_identifiers(text: str) -> set[str]:
    found = re.findall(
        r'\b(?:[A-Z][A-Za-z0-9_-]{2,}|[a-z]+[_-][a-z0-9_-]+|[a-z]+\d+[a-z0-9]*)\b',
        text or '',
    )
    return {t.lower() for t in found} - C.STOP


class DocPassageCache:
    """惰性文档窗口/二元组/位置缓存（与 Hunter prepare.py 相同参数）。"""

    def __init__(self, doc_tokens: list[list[str]], window_size: int = 150, stride: int = 75):
        self.doc_tokens = doc_tokens
        self.window_size = window_size
        self.stride = stride
        self._cache: dict[int, dict] = {}

    def get(self, idx: int) -> dict:
        entry = self._cache.get(idx)
        if entry is not None:
            return entry
        tokens = self.doc_tokens[idx]
        doc_set = set(tokens)
        n = len(tokens)
        if n <= self.window_size:
            windows = [(doc_set, max(n, 1))]
        else:
            windows = []
            pos = 0
            while pos < n:
                chunk = tokens[pos:pos + self.window_size]
                windows.append((set(chunk), len(chunk)))
                if pos + self.window_size >= n:
                    break
                pos += self.stride
        bigrams = content_bigrams(tokens)
        pos_map: dict[str, list[int]] = defaultdict(list)
        for i, tok in enumerate(tokens):
            if tok not in C.STOP:
                pos_map[tok].append(i)
        entry = {
            'len': n,
            'set': doc_set,
            'windows': windows,
            'bigrams': bigrams,
            'pos': dict(pos_map),
        }
        self._cache[idx] = entry
        return entry


def compute_lexical_row(row: Mapping[str, Any], candidate_doc_ids: Sequence[str],
                        doc_cache: DocPassageCache, idf: Mapping[str, float],
                        lexical, score_cache: Mapping[str, np.ndarray]) -> np.ndarray:
    """返回 (K, 29) 的 LEXICAL_COLUMNS 特征矩阵（无缺值）。"""
    q_text = str(row['query'])
    h_text = str(row.get('history') or '')
    last_text = extract_last_turn(h_text)
    full_text = C.full_query(dict(row))

    q_all = C.tokenize(q_text)
    h_all = C.tokenize(h_text)
    q_terms = set(q_all) - C.STOP
    h_terms = set(h_all) - C.STOP
    last_terms = set(C.tokenize(last_text)) - C.STOP
    full_terms = q_terms | h_terms

    q_bigrams = content_bigrams(q_all)
    h_bigrams = content_bigrams(h_all)
    full_bigrams = q_bigrams | h_bigrams

    qs = score_cache['q']
    hs = score_cache['h']
    fs = score_cache['full']
    ls = score_cache['last']
    q_max = max(float(qs.max()) if len(qs) else 0.0, 1e-6)
    h_max = max(float(hs.max()) if len(hs) else 0.0, 1e-6)
    f_max = max(float(fs.max()) if len(fs) else 0.0, 1e-6)
    l_max = max(float(ls.max()) if len(ls) else 0.0, 1e-6)

    q_idf_denom = sum(idf.get(w, 0.0) for w in q_terms)
    h_idf_denom = sum(idf.get(w, 0.0) for w in h_terms)
    f_idf_denom = sum(idf.get(w, 0.0) for w in full_terms)

    def cover(words: set[str], target: set[str]) -> float:
        return len(words & target) / max(len(words), 1)

    def idf_cover(hit: set[str], denom: float) -> float:
        if denom <= 1e-12:
            return 0.0
        return sum(idf.get(w, 0.0) for w in hit) / denom

    depth_norm = min(int(row.get('depth', 0)), 8) / 8.0
    query_len_log = math.log1p(len(q_terms))
    has_pronoun = 1.0 if any(t in PRONOUNS for t in q_all) else 0.0
    qh_overlap = len(q_terms & h_terms) / max(len(q_terms), 1)

    rows_out = []
    for doc_id in candidate_doc_ids:
        idx = lexical.lookup[str(doc_id)]
        entry = doc_cache.get(idx)
        doc_set = entry['set']

        f_raw = float(fs[idx])
        q_raw = float(qs[idx])
        h_raw = float(hs[idx])
        l_raw = float(ls[idx])
        f_ratio = f_raw / f_max
        q_ratio = q_raw / q_max
        h_ratio = h_raw / h_max
        l_ratio = l_raw / l_max

        q_matched = q_terms & doc_set
        h_matched = h_terms & doc_set
        f_matched = full_terms & doc_set
        fc = len(f_matched) / max(len(full_terms), 1)
        qc = len(q_matched) / max(len(q_terms), 1)
        hc = len(h_matched) / max(len(h_terms), 1)
        lc = cover(last_terms, doc_set)

        max_f_idf, max_q_idf, max_h_idf = 0.0, 0.0, 0.0
        for w_set, _w_len in entry['windows']:
            f_hit = f_matched & w_set
            if f_hit and f_idf_denom > 1e-12:
                v = sum(idf.get(w, 0.0) for w in f_hit) / f_idf_denom
                if v > max_f_idf:
                    max_f_idf = v
            q_hit = q_matched & w_set
            if q_hit and q_idf_denom > 1e-12:
                vq = sum(idf.get(w, 0.0) for w in q_hit) / q_idf_denom
                if vq > max_q_idf:
                    max_q_idf = vq
            h_hit = h_matched & w_set
            if h_hit and h_idf_denom > 1e-12:
                vh = sum(idf.get(w, 0.0) for w in h_hit) / h_idf_denom
                if vh > max_h_idf:
                    max_h_idf = vh

        doc_bg = entry['bigrams']
        f_bg = len(full_bigrams & doc_bg) / max(len(full_bigrams), 1) if full_bigrams else 0.0
        q_bg = len(q_bigrams & doc_bg) / max(len(q_bigrams), 1) if q_bigrams else 0.0
        h_bg = len(h_bigrams & doc_bg) / max(len(h_bigrams), 1) if h_bigrams else 0.0
        pos_map = entry['pos']
        f_prox = min_distinct_term_proximity(f_matched, pos_map, idf)
        q_prox = min_distinct_term_proximity(q_matched, pos_map, idf)

        rows_out.append([
            f_raw, f_ratio, 0.0,
            q_raw, q_ratio, 0.0,
            h_raw, h_ratio,
            l_raw, l_ratio,
            fc, idf_cover(f_matched, f_idf_denom),
            qc, idf_cover(q_matched, q_idf_denom),
            hc, idf_cover(h_matched, h_idf_denom),
            lc,
            max_f_idf, max_q_idf, max_h_idf,
            f_bg, q_bg, h_bg,
            f_prox, q_prox,
            qc * hc, q_ratio - h_ratio, (1.0 - qc) * hc, qh_overlap,
        ])
    arr = np.asarray(rows_out, dtype=np.float32)
    if arr.shape[1] != len(LEXICAL_COLUMNS):
        raise AssertionError('lexical columns mismatch')
    # 查询内 Z 分数（对 150 候选；零方差 -> 0）
    for raw_col, z_col in ((0, 2), (3, 5)):
        values = arr[:, raw_col]
        mean = float(values.mean())
        std = float(values.std())
        arr[:, z_col] = 0.0 if std < 1e-8 else (values - mean) / std
    # 轮次常量列
    k = arr.shape[0]
    turn = np.tile(np.asarray([depth_norm, query_len_log, has_pronoun], dtype=np.float32), (k, 1))
    return arr, turn


# --------------------------------------------------------------------------- 视图/融合工具

def _topk_1d(arr: np.ndarray, k: int, positive_only: bool = False):
    n = len(arr)
    k_eff = min(int(k), n)
    if k_eff <= 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    if k_eff < n:
        part = np.argpartition(-arr, k_eff - 1)[:k_eff]
        order = part[np.lexsort((part, -arr[part]))]
    else:
        order = np.argsort(-arr, kind='stable')
    scores = arr[order].astype(np.float32)
    if positive_only:
        keep = scores > 0.0
        order = order[keep]
        scores = scores[keep]
    return order.astype(np.int32), scores


def _minmax_norm(scores: np.ndarray) -> np.ndarray:
    if len(scores) == 0:
        return scores
    lo = float(scores.min())
    hi = float(scores.max())
    if hi - lo < 1e-8:
        return np.zeros_like(scores, dtype=np.float32)
    return ((scores - lo) / (hi - lo)).astype(np.float32)


def _row_zscore(values: np.ndarray, valid_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """对一行做 Z 分数；零方差返回 0；无效位置 NaN 并 mask False。"""
    x = np.asarray(values, dtype=np.float64)
    if valid_mask is None:
        valid_mask = np.isfinite(x)
    out = np.full(len(x), np.nan, dtype=np.float32)
    mask = np.zeros(len(x), dtype=bool)
    idx = np.flatnonzero(valid_mask & np.isfinite(x))
    if len(idx) == 0:
        return out, mask
    vals = x[idx]
    std = float(vals.std())
    if std < 1e-8:
        z = np.zeros(len(idx), dtype=np.float32)
    else:
        z = ((vals - vals.mean()) / std).astype(np.float32)
    out[idx] = z
    mask[idx] = True
    return out, mask


def _view_topk_from_bge(entry: Mapping[str, Any], doc_index: Mapping[str, int]):
    doc_ids = entry.get('doc_ids') or []
    scores = entry.get('scores') or []
    if len(doc_ids) != len(scores):
        raise ValueError('BGE 排名 doc_ids/scores 长度不一致')
    indices = []
    for d in doc_ids:
        d = str(d)
        if d not in doc_index:
            raise KeyError(f'BGE 排名文档不在语料: {d}')
        indices.append(int(doc_index[d]))
    return (
        np.asarray(indices, dtype=np.int32),
        np.asarray(scores, dtype=np.float32),
    )


def select_candidate_pool(
    views_topk: Mapping[str, tuple[np.ndarray, np.ndarray]],
    bge_full: tuple[np.ndarray, np.ndarray],
    depth_turn: int,
    weights_t1: Mapping[str, float],
    weights_t2: Mapping[str, float],
    rrf_k: float,
    pool_size: int,
    locked_bge: int,
    supplement_count: int,
    primary_pool_depth: int = 100,
    retrieval_depth: int = 300,
) -> dict:
    """锁定 BGE 前百并补足候选池；返回选中顺序、各视图名次、RRF 与补位来源。"""
    weights = dict(weights_t1 if int(depth_turn) == 0 else weights_t2)
    rank_maps: dict[str, dict[int, int]] = {}
    score_maps: dict[str, dict[int, float]] = {}
    mm_maps: dict[str, dict[int, float]] = {}
    for name in VIEWS:
        idxs, scs = views_topk[name]
        if len(idxs) != len(scs):
            raise ValueError(f'{name}: 视图 rank/score 长度不一致')
        rank_maps[name] = {int(d): rk for rk, d in enumerate(idxs.tolist(), 1)}
        score_maps[name] = {int(d): float(s) for d, s in zip(idxs.tolist(), scs.tolist())}
        normed = _minmax_norm(scs)
        mm_maps[name] = {int(d): float(normed[rk]) for rk, d in enumerate(idxs.tolist())}
    # RRF 分数（全部出现在被加权视图深度列表内的文档）
    rrf_map: dict[int, float] = {}
    for name, w in weights.items():
        if w <= 0:
            continue
        if name not in rank_maps:
            raise KeyError(f'未知 RRF 视图: {name}')
        for doc_idx, rk in rank_maps[name].items():
            rrf_map[doc_idx] = rrf_map.get(doc_idx, 0.0) + float(w) / (float(rrf_k) + rk)
    rrf_ranked = sorted(rrf_map.items(), key=lambda x: (-x[1], x[0]))
    rrf_rank = {d: i for i, (d, _) in enumerate(rrf_ranked, 1)}

    bge_indices, _bge_scores = bge_full
    locked_list = [int(d) for d in bge_indices[:locked_bge].tolist()]
    selected: list[dict] = []
    seen: set[int] = set()
    for d in locked_list:
        if d in seen:
            raise ValueError('BGE 前百出现重复文档')
        selected.append({'doc_idx': int(d), 'supplement_source': 'bge_top100'})
        seen.add(int(d))
    supplements_added = 0

    def add_supplements(sequence: Sequence[int], source: str, limit: int | None):
        nonlocal supplements_added
        for d in sequence:
            if supplements_added >= (supplement_count if limit is None else limit):
                return
            if int(d) in seen:
                continue
            selected.append({'doc_idx': int(d), 'supplement_source': source})
            seen.add(int(d))
            supplements_added += 1

    add_supplements([d for d, _ in rrf_ranked[:primary_pool_depth]], 'hunter_rrf', None)
    if supplements_added < supplement_count:
        add_supplements([d for d, _ in rrf_ranked[primary_pool_depth:]], 'hunter_extended_views', None)
    if supplements_added < supplement_count:
        add_supplements(bge_indices[locked_bge:].tolist(), 'bge_101_plus', None)
    if len(selected) < pool_size:
        raise ValueError(
            f'候选池不足: 仅 {len(selected)} < {pool_size}；'
            '请检查 BGE 排名深度/语料规模（正式协议要求 150）'
        )
    selected = selected[:pool_size]
    # 再次按 merged_rank 保持顺序：BGE 前百 + 补位顺序
    mm_weights = dict(
        (MINMAX_WEIGHTS_T1 if int(depth_turn) == 0 else MINMAX_WEIGHTS_T2)
    )
    return {
        'selected': selected,
        'rank_maps': rank_maps,
        'score_maps': score_maps,
        'mm_maps': mm_maps,
        'mm_weights': mm_weights,
        'rrf_map': rrf_map,
        'rrf_ranked': rrf_ranked,
        'rrf_rank': rrf_rank,
    }


def _make_lexical_index(domain: str, cfg: dict, ids: Sequence[str], texts: Sequence[str]):
    root = cfg.get('hybrid', {}).get('lexical_index_root', 'runs/method-sweep-20261202')
    root_path = Path(root)
    if not root_path.is_absolute():
        root_path = REPO / root_path
    try:
        return C.LexicalIndex(root_path, domain, ids=list(ids), texts=list(texts))
    except Exception as error:  # noqa: BLE001
        raise RuntimeError(
            f'加载官方 BM25 词法索引失败（需要 pyserini/Java 环境）: {error}'
        ) from error


def _empty_lexical_scores(n_docs: int) -> np.ndarray:
    return np.zeros(n_docs, dtype=np.float32)


def _lexical_scores_safe(lexical, text: str, n_docs: int) -> np.ndarray:
    if not text or not str(text).strip():
        return _empty_lexical_scores(n_docs)
    scores = lexical.scores(str(text))
    arr = np.asarray(scores, dtype=np.float32)
    if arr.shape != (n_docs,):
        raise ValueError(f'BM25 分数长度错误: {arr.shape} != {n_docs}')
    if not np.isfinite(arr).all():
        raise ValueError('BM25 分数非有限')
    return arr


# --------------------------------------------------------------------------- stage merge

def _merge_fingerprint(cfg: dict, domain: str, split: str, rows: Sequence[Mapping[str, Any]],
                       rankings_info: Mapping[str, Any], corpus_sha_value: str,
                       lexical_root: str) -> dict:
    hy = cfg['hybrid']
    cand = cfg['candidate']
    return {
        'schema': SCHEMA_CANDIDATES_META,
        'implementation': IMPLEMENTATION_VERSION,
        'config_sha256': config_sha(),
        'domain': domain,
        'split': split,
        'queries_hash': query_keys_hash(rows),
        'bge_rankings_fingerprint': rankings_info.get('fingerprint'),
        'bge_rankings_sha256': rankings_info.get('sha256'),
        'bge_index_fingerprint': rankings_info.get('index_fingerprint'),
        'corpus_sha256': corpus_sha_value,
        'lexical_index_root': lexical_root,
        'pool_size': int(cand['pool_size']),
        'locked_bge': int(cand['locked_bge']),
        'supplement': int(cand['hybrid_supplement']),
        'depth': int(hy['depth']),
        'rrf_k': float(hy['rrf_k']),
        'weights_first_turn': hy['weights_first_turn'],
        'weights_follow_up': hy['weights_follow_up'],
        'primary_pool_depth': int(hy.get('primary_pool_depth', 100)),
        'backends': {'bm25': 'official Lucene (common.base.LexicalIndex)',
                     'bge': 'local reason-embed-qwen3-8b-0928'},
        'local_only': True,
    }


def merge_domain(domain: str, split: str, root: Path | str, cfg: dict | None = None,
                 force: bool = False) -> dict:
    """stage merge：构造候选池并写 pre-BGE 词法/RRF 特征与上下文。"""
    cfg = cfg or config()
    root = Path(root)
    out_dir = root / 'shared' / split / domain
    out_dir.mkdir(parents=True, exist_ok=True)
    cand_path = out_dir / 'candidates.jsonl'
    meta_path = out_dir / 'candidates.meta.json'
    pre_path = out_dir / 'base_pre_bge.npz'
    pre_meta_path = out_dir / 'base_pre_bge.meta.json'
    context_path = out_dir / 'context.npz'
    context_meta_path = out_dir / 'context.meta.json'
    state_dir = root / 'cache/hybrid' / split
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / f'{domain}.json'

    rows = queries(domain, split, cfg)
    topics = [r['topic'] for r in rows]
    rankings_path = out_dir / 'bge_rankings.json'
    if not rankings_path.exists():
        raise FileNotFoundError(f'缺少 BGE 排名，请先运行 joint_bge.py --stage search: {rankings_path}')
    rankings = read_json(rankings_path)
    if rankings.get('schema') != joint_bge.SCHEMA_RANKINGS:
        raise ValueError('BGE 排名 schema 不匹配')
    if rankings.get('domain') != domain or rankings.get('split') != split:
        raise ValueError('BGE 排名 split/domain 错位')
    if rankings.get('queries_hash') != query_keys_hash(rows):
        raise ValueError('BGE 排名 query_hash 与当前查询表不一致')
    rankings_info = dict(rankings)
    rankings_info['sha256'] = sha256_file(rankings_path)
    if set(rankings.get('topics', [])) != set(topics):
        raise ValueError('BGE 排名 topic 集合不匹配')

    ids, texts = corpus(domain, cfg)
    if len(ids) != len(set(ids)):
        raise ValueError('语料 doc_id 重复')
    n_docs = len(ids)
    doc_index = {d: i for i, d in enumerate(ids)}
    csha = corpus_sha(domain, cfg)
    hy = cfg['hybrid']
    cand_cfg = cfg['candidate']
    pool_size = int(cand_cfg['pool_size'])
    if pool_size > n_docs:
        raise ValueError(f'pool_size {pool_size} > 语料规模 {n_docs}')
    lexical_root_text = str(hy.get('lexical_index_root', 'runs/method-sweep-20261202'))
    fp_spec = _merge_fingerprint(cfg, domain, split, rows, rankings_info, csha, lexical_root_text)
    fp = fingerprint(fp_spec)
    qpath = out_dir / 'queries.json'
    if meta_path.exists() and not force:
        existing = read_json(meta_path)
        if existing.get('merge_fingerprint') == fp:
            for p in (cand_path, pre_path, pre_meta_path, context_path, context_meta_path, state_path):
                if not p.exists():
                    raise FileNotFoundError(f'缓存产物缺失，需重建 merge: {p}')
            # 断点续跑不能只看文件存在：校验查询/候选哈希、行数与数组形状。
            qhash_cached = query_keys_hash(rows)
            if existing.get('query_hash') != qhash_cached:
                raise ValueError(f'候选缓存 query_hash 不一致: {meta_path}')
            cached_rows = read_jsonl(cand_path)
            if len(cached_rows) != len(rows) * pool_size:
                raise ValueError(f'候选缓存行数 {len(cached_rows)} != {len(rows) * pool_size}')
            cached_docs: list[list[tuple[int, str]]] = [[] for _ in rows]
            tindex = {t: i for i, t in enumerate(topics)}
            for item in cached_rows:
                tp = str(item.get('topic', ''))
                if tp not in tindex:
                    raise ValueError(f'候选缓存含未知 topic: {tp}')
                cached_docs[tindex[tp]].append((int(item['merged_rank']), str(item['doc_id'])))
            doc_ids_cached = []
            for i, pairs in enumerate(cached_docs):
                pairs.sort()
                if [r for r, _ in pairs] != list(range(1, pool_size + 1)):
                    raise ValueError(f'候选缓存 merged_rank 不连续: {topics[i]}')
                doc_ids_cached.append([d for _, d in pairs])
            chash_cached = candidate_order_hash(topics, doc_ids_cached)
            if existing.get('candidate_hash') != chash_cached:
                raise ValueError(f'候选缓存 candidate_hash 不一致: {meta_path}')
            pre_cached = np.load(pre_path)
            ctx_cached = np.load(context_path)
            if (str(pre_cached['query_hash']) != qhash_cached
                    or str(pre_cached['candidate_hash']) != chash_cached
                    or pre_cached['features'].shape != (len(rows), pool_size, len(PRE_BGE_COLUMNS))):
                raise ValueError(f'候选缓存 pre-BGE 特征损坏或哈希不一致: {pre_path}')
            if (str(ctx_cached['query_hash']) != qhash_cached
                    or str(ctx_cached['candidate_hash']) != chash_cached
                    or ctx_cached['context'].shape != (len(rows), len(CONTEXT_COLUMNS))):
                raise ValueError(f'候选缓存 context 损坏或哈希不一致: {context_path}')
            pre_cached.close(); ctx_cached.close()
            atomic_json(qpath, rows)
            return existing
        raise ValueError(f'已有候选合并签名不一致，使用新运行根或 --force: {meta_path}')

    # 读取 BGE 索引文档表（仅用于块数/未截断长度；不加载模型）
    index_dir = root / 'indexes/bge' / domain
    index_docs = read_json(index_dir / 'documents.json')
    if index_docs.get('ids') != ids:
        raise ValueError('BGE 索引文档顺序与语料不一致')
    idx_chunk_counts = np.asarray(index_docs['chunk_counts'], dtype=np.int32)
    idx_token_counts = np.asarray(index_docs['token_counts'], dtype=np.int32)
    if len(idx_chunk_counts) != n_docs or len(idx_token_counts) != n_docs:
        raise ValueError('BGE 索引文档表长度错误')

    lexical = _make_lexical_index(domain, cfg, ids, texts)
    if list(lexical.ids) != ids:
        raise AssertionError('词法索引文档顺序与语料不一致')
    doc_tokens = [C.tokenize(t) for t in texts]
    df = Counter(t for ts in doc_tokens for t in set(ts))
    idf = {t: math.log((n_docs + 1) / (n + 1)) + 1.0 for t, n in df.items()}
    doc_cache = DocPassageCache(doc_tokens, window_size=150, stride=75)

    views_bge = rankings['views']
    depth = int(hy['depth'])
    rrf_k = float(hy['rrf_k'])
    locked_bge = int(cand_cfg['locked_bge'])
    supplement_count = int(cand_cfg['hybrid_supplement'])
    primary_pool_depth = int(hy.get('primary_pool_depth', 100))
    retrieval_depth = int(hy.get('depth', 300))

    K = pool_size
    N = len(rows)
    pre_F = len(PRE_BGE_COLUMNS)
    pre_features = np.full((N, K, pre_F), np.nan, dtype=np.float32)
    pre_mask = np.zeros((N, K, pre_F), dtype=bool)
    G = len(CONTEXT_COLUMNS)
    context = np.zeros((N, G), dtype=np.float32)
    context_mask = np.ones((N, G), dtype=bool)
    candidates_rows: list[dict] = []
    doc_ids_matrix: list[list[str]] = []
    rrf_top5: dict[str, list[str]] = {}
    supplement_counts: Counter = Counter()

    lex_idx = {name: i for i, name in enumerate(LEXICAL_COLUMNS)}
    rrf_idx = {name: len(LEXICAL_COLUMNS) + i for i, name in enumerate(RRF_COLUMNS)}
    turn_idx = {name: len(LEXICAL_COLUMNS) + len(RRF_COLUMNS) + i
                for i, name in enumerate(TURN_COLUMNS)}

    t0 = time.perf_counter()
    for qi, row in enumerate(rows):
        topic = row['topic']
        # ---- BM25 全库分数
        qs = _lexical_scores_safe(lexical, row['query'], n_docs)
        fs = _lexical_scores_safe(lexical, C.full_query(dict(row)), n_docs)
        h_text = str(row.get('history') or '')
        hs = _lexical_scores_safe(lexical, h_text, n_docs)
        last_text = extract_last_turn(h_text)
        ls = _lexical_scores_safe(lexical, last_text, n_docs)
        qls = _lexical_scores_safe(lexical, query_with_last_turn(row), n_docs) if last_text else qs

        # ---- 五路视图 top-depth
        b1_idx, b1_sc = _topk_1d(fs, retrieval_depth, positive_only=True)
        b0_idx, b0_sc = _topk_1d(qs, retrieval_depth, positive_only=True)
        bl_idx, bl_sc = _topk_1d(qls, retrieval_depth, positive_only=True)
        df_entry = views_bge['full'].get(topic)
        dc_entry = views_bge['current'].get(topic)
        if df_entry is None or dc_entry is None:
            raise ValueError(f'BGE 排名缺少 topic {topic}')
        df_idx, df_sc = _view_topk_from_bge(df_entry, doc_index)
        dc_idx, dc_sc = _view_topk_from_bge(dc_entry, doc_index)
        views_topk = {
            'b1': (b1_idx, b1_sc),
            'b0': (b0_idx, b0_sc),
            'bl': (bl_idx, bl_sc),
            'df': (df_idx, df_sc),
            'dc': (dc_idx, dc_sc),
        }
        fusion = select_candidate_pool(
            views_topk=views_topk,
            bge_full=(df_idx, df_sc),
            depth_turn=int(row['depth']),
            weights_t1=hy['weights_first_turn'],
            weights_t2=hy['weights_follow_up'],
            rrf_k=rrf_k,
            pool_size=pool_size,
            locked_bge=locked_bge,
            supplement_count=supplement_count,
            primary_pool_depth=primary_pool_depth,
            retrieval_depth=retrieval_depth,
        )
        selected = fusion['selected']
        rrf_map = fusion['rrf_map']
        rrf_rank = fusion['rrf_rank']
        rrf_ranked = fusion['rrf_ranked']
        rank_maps = fusion['rank_maps']
        score_maps = fusion['score_maps']
        mm_maps = fusion['mm_maps']
        mm_weights = fusion['mm_weights']
        doc_indices = [s['doc_idx'] for s in selected]
        doc_ids = [ids[d] for d in doc_indices]
        doc_ids_matrix.append(doc_ids)
        rrf_top5[topic] = [ids[int(d)] for d, _ in rrf_ranked[:5]]

        # ---- 候选表行（BGE 分数等待 rescore 补算；先用排名可得的字段）
        bge_rank_from_search = {int(d): rk for rk, d in enumerate(df_idx.tolist(), 1)}
        bge_score_from_search = {int(d): float(s) for d, s in zip(df_idx.tolist(), df_sc.tolist())}
        bc_values = df_entry.get('best_chunk')
        if not isinstance(bc_values, list) or len(bc_values) != len(df_entry['doc_ids']):
            bc_values = [0] * len(df_entry['doc_ids'])
        bge_chunk_from_search = {
            int(doc_index[str(d)]): int(c) for d, c in zip(df_entry['doc_ids'], bc_values)
        }
        view_rank_maps = rank_maps
        view_score_maps = score_maps
        for merged_rank, sel in enumerate(selected, 1):
            d = sel['doc_idx']
            source = sel['supplement_source']
            supplement_counts[source] += 1
            views_out = {}
            for name in VIEWS:
                if name in ('df', 'dc'):
                    rk = view_rank_maps[name].get(d)
                    sc = view_score_maps[name].get(d)
                else:
                    rk = view_rank_maps[name].get(d)
                    sc = view_score_maps[name].get(d)
                views_out[name] = {
                    'rank': int(rk) if rk is not None else None,
                    'score': float(sc) if sc is not None else None,
                    'present': rk is not None,
                }
            rrf_s = rrf_map.get(d)
            row_out = {
                'schema': SCHEMA_CANDIDATES,
                'split': split,
                'domain': domain,
                'conversation': str(row['conversation']),
                'turn': int(row['turn']),
                'topic': topic,
                'doc_id': ids[d],
                'merged_rank': merged_rank,
                'bge_rank': int(bge_rank_from_search[d]) if d in bge_rank_from_search else None,
                'bge_score': float(bge_score_from_search[d]) if d in bge_score_from_search else None,
                'bge_best_chunk': bge_chunk_from_search.get(d),
                'bge_chunk_count': int(idx_chunk_counts[d]),
                'bge_doc_tokens': int(idx_token_counts[d]),
                'bge_text_sha': None,
                'rrf_rank': int(rrf_rank[d]) if d in rrf_rank else None,
                'rrf_score': float(rrf_s) if rrf_s is not None else None,
                'supplement_source': source,
                'views': views_out,
                'text_preview': texts[d][:200],
            }
            candidates_rows.append(row_out)

        # ---- 词法特征
        lex_feats, turn_feats = compute_lexical_row(
            row, doc_ids, doc_cache, idf, lexical,
            {'q': qs, 'h': hs, 'full': fs, 'last': ls},
        )
        pre_features[qi, :, :len(LEXICAL_COLUMNS)] = lex_feats
        pre_mask[qi, :, :len(LEXICAL_COLUMNS)] = True
        pre_features[qi, :, len(LEXICAL_COLUMNS) + len(RRF_COLUMNS):] = turn_feats
        pre_mask[qi, :, len(LEXICAL_COLUMNS) + len(RRF_COLUMNS):] = True

        # ---- RRF 特征
        rrf_vals = np.full(K, np.nan, dtype=np.float32)
        for ci, d in enumerate(doc_indices):
            rrf_s = rrf_map.get(d)
            if rrf_s is not None:
                rrf_vals[ci] = float(rrf_s)
        rrf_z, rrf_z_mask = _row_zscore(rrf_vals)
        for ci, d in enumerate(doc_indices):
            rk_d = rank_maps
            vals = {
                'rrf_score': float(rrf_map[d]) if d in rrf_map else np.nan,
                'rrf_score_z': float(rrf_z[ci]) if rrf_z_mask[ci] else np.nan,
                'rrf_rank_inv': 1.0 / rrf_rank[d] if d in rrf_rank else np.nan,
                'rrf_minmax_score': float(sum(
                    float(w) * float(mm_maps[name].get(d, 0.0))
                    for name, w in mm_weights.items()
                )),
                'multi_source_cnt': float(sum(
                    1 for name in VIEWS
                    if rank_maps[name].get(d) is not None and rank_maps[name].get(d) <= 100
                )),
                'both_lex_dense': 1.0 if (
                    rank_maps['b1'].get(d) is not None and rank_maps['b1'][d] <= 100
                    and rank_maps['df'].get(d) is not None and rank_maps['df'][d] <= 100
                ) else 0.0,
            }
            for name in VIEWS:
                rk = rank_maps[name].get(d)
                vals[f'rrf_{name}_inv_rank'] = (
                    1.0 / (rrf_k + rk) if rk is not None else np.nan
                )
            depth_f = float(retrieval_depth)
            rk_b1 = rank_maps['b1'].get(d)
            rk_df = rank_maps['df'].get(d)
            b1_pct = (depth_f - min(float(rk_b1) if rk_b1 is not None else depth_f, depth_f)) / depth_f
            df_pct = (depth_f - min(float(rk_df) if rk_df is not None else depth_f, depth_f)) / depth_f
            vals['df_minus_b1_rank'] = float(df_pct - b1_pct)
            vals['lex_dense_agreement'] = float(1.0 - abs(df_pct - b1_pct))
            for name, val in vals.items():
                idx = rrf_idx[name]
                if isinstance(val, float) and math.isnan(val):
                    pre_features[qi, ci, idx] = np.nan
                    pre_mask[qi, ci, idx] = False
                else:
                    pre_features[qi, ci, idx] = float(val)
                    pre_mask[qi, ci, idx] = True

        # ---- 上下文门控（无监督）
        df_scores_list = [float(x) for x in df_entry.get('scores', [])]
        dc_scores_list = [float(x) for x in dc_entry.get('scores', [])]
        rrf_sorted_scores = [float(s) for _, s in rrf_ranked]
        b1_top_scores = [float(x) for x in b1_sc.tolist()]
        gap_bge_1_2 = (df_scores_list[0] - df_scores_list[1]) if len(df_scores_list) >= 2 else 0.0
        gap_bge_1_10 = (
            df_scores_list[0] - df_scores_list[min(9, len(df_scores_list) - 1)]
            if len(df_scores_list) >= 2 else 0.0
        )
        gap_rrf = (rrf_sorted_scores[0] - rrf_sorted_scores[1]) if len(rrf_sorted_scores) >= 2 else 0.0
        gap_bm25 = (
            b1_top_scores[0] - b1_top_scores[min(9, len(b1_top_scores) - 1)]
            if len(b1_top_scores) >= 2 else 0.0
        )
        df_top10 = set(int(x) for x in df_idx[:10].tolist())
        dc_top10 = set(int(x) for x in dc_idx[:10].tolist())
        b1_top10 = set(int(x) for x in b1_idx[:10].tolist())
        rrf_top10 = set(int(d) for d, _ in rrf_ranked[:10])
        context[qi] = np.asarray([
            1.0 if int(row['depth']) == 0 else 0.0,
            1.0 if h_text.strip() else 0.0,
            math.log1p(len(C.tokenize(h_text))),
            gap_bge_1_2, gap_bge_1_10, gap_rrf, gap_bm25,
            len(df_top10 & rrf_top10) / 10.0,
            len(df_top10 & b1_top10) / 10.0,
            len(rrf_top10 & b1_top10) / 10.0,
            len(df_top10 & dc_top10) / 10.0,
        ], dtype=np.float32)
        if qi % 32 == 0 or qi + 1 == N:
            print(f'MERGE_HYBRID {domain}/{split} {qi + 1}/{N} elapsed={time.perf_counter() - t0:.1f}s', flush=True)

    cand_hash = candidate_order_hash(topics, doc_ids_matrix)
    qhash = query_keys_hash(rows)
    cand_meta = {
        'schema': SCHEMA_CANDIDATES_META,
        'merge_fingerprint': fp,
        **fp_spec,
        'query_hash': qhash,
        'candidate_hash': cand_hash,
        'n_queries': N,
        'pool_size': K,
        'candidate_hash_definition': 'sha256(json([[topic,[doc_id,...]],...])) ordered by candidate order',
        'supplement_counts': dict(supplement_counts),
        'bge_provisional': True,
        'bge_rescore': None,
        'context_columns': CONTEXT_COLUMNS,
        'pre_bge_columns': PRE_BGE_COLUMNS,
        'feature_hash': None,
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    atomic_json(qpath, rows)
    atomic_jsonl(cand_path, candidates_rows)
    atomic_json(meta_path, cand_meta)
    atomic_npz(
        pre_path,
        features=pre_features,
        mask=pre_mask,
        query_hash=np.asarray(qhash),
        candidate_hash=np.asarray(cand_hash),
    )
    atomic_json(pre_meta_path, {
        'schema': SCHEMA_PRE,
        'columns': PRE_BGE_COLUMNS,
        'masked_columns': ['rrf_score', 'rrf_score_z', 'rrf_rank_inv',
                           'rrf_b1_inv_rank', 'rrf_b0_inv_rank', 'rrf_bl_inv_rank',
                           'rrf_df_inv_rank', 'rrf_dc_inv_rank'],
        'query_hash': qhash,
        'candidate_hash': cand_hash,
        'merge_fingerprint': fp,
        'input_sources': ['official_bm25_lexical_index', 'bge_local_index_rankings'],
        'rrf_k': rrf_k,
        'rrf_weights_first_turn': hy['weights_first_turn'],
        'rrf_weights_follow_up': hy['weights_follow_up'],
        'minmax_weights_first_turn': MINMAX_WEIGHTS_T1,
        'minmax_weights_follow_up': MINMAX_WEIGHTS_T2,
        'retrieval_depth': retrieval_depth,
    })
    atomic_npz(
        context_path,
        context=context,
        context_mask=context_mask,
        columns=np.asarray(CONTEXT_COLUMNS),
        query_hash=np.asarray(qhash),
        candidate_hash=np.asarray(cand_hash),
    )
    atomic_json(context_meta_path, {
        'schema': SCHEMA_CONTEXT,
        'columns': CONTEXT_COLUMNS,
        'query_hash': qhash,
        'candidate_hash': cand_hash,
        'definitions': {
            'is_first_turn': '1 if depth==0 else 0',
            'has_history': '1 if official conversation_history non-empty',
            'history_len_log': 'log1p(number of C.tokenize(history) tokens)',
            'bge_full_gap_top1_top2': 'BGE full view MaxP top1 - top2 (0 if <2)',
            'bge_full_gap_top1_top10': 'BGE full view MaxP top1 - top10 (0 if <2)',
            'rrf_gap_top1_top2': 'local Hunter RRF top1 - top2 (0 if <2)',
            'bm25_b1_gap_top1_top10': 'full-history BM25 top1 - top10 (0 if <2)',
            'top10_overlap_*': '|A_top10 ∩ B_top10| / 10, doc sets within same domain',
        },
        'input_sources': ['official_bm25_lexical_index', 'bge_local_index_rankings'],
    })
    atomic_json(state_path, {
        'schema': 'joint-hybrid-state-v1',
        'domain': domain,
        'split': split,
        'query_hash': qhash,
        'candidate_hash': cand_hash,
        'merge_fingerprint': fp,
        'rrf_top5': rrf_top5,
        'context_columns': CONTEXT_COLUMNS,
    })
    return cand_meta


# --------------------------------------------------------------------------- stage features

def _base_features_fingerprint(cfg: dict, domain: str, split: str, cand_meta: Mapping[str, Any],
                               pre_meta: Mapping[str, Any],
                               scores_meta: Mapping[str, Any]) -> dict:
    return {
        'schema': SCHEMA_BASE_FEATURES,
        'implementation': IMPLEMENTATION_VERSION,
        'config_sha256': config_sha(),
        'domain': domain,
        'split': split,
        'query_hash': cand_meta.get('query_hash'),
        'candidate_hash': cand_meta.get('candidate_hash'),
        'merge_fingerprint': pre_meta.get('merge_fingerprint'),
        'bge_rescore_fingerprint': scores_meta.get('fingerprint'),
        'bge_scores_sha256': scores_meta.get('scores_sha256'),
        'base_columns': BASE_FEATURE_COLUMNS,
    }


def features_domain(domain: str, split: str, root: Path | str, cfg: dict | None = None,
                    force: bool = False) -> dict:
    """stage features：合并 pre-BGE 特征、rescore 的 BGE 特征与留一语义中心。"""
    cfg = cfg or config()
    root = Path(root)
    out_dir = root / 'shared' / split / domain
    cand_path = out_dir / 'candidates.jsonl'
    meta_path = out_dir / 'candidates.meta.json'
    pre_path = out_dir / 'base_pre_bge.npz'
    pre_meta_path = out_dir / 'base_pre_bge.meta.json'
    scores_path = out_dir / 'bge_candidate_scores.npz'
    scores_meta_path = out_dir / 'bge_candidate_scores.meta.json'
    context_path = out_dir / 'context.npz'
    context_meta_path = out_dir / 'context.meta.json'
    state_path = root / 'cache/hybrid' / split / f'{domain}.json'
    feat_path = out_dir / 'base_features.npz'
    feat_meta_path = out_dir / 'base_features.meta.json'
    for p in (cand_path, meta_path, pre_path, pre_meta_path, scores_path, scores_meta_path,
              context_path, context_meta_path, state_path):
        if not p.exists():
            raise FileNotFoundError(f'缺少前置产物，请按 merge→rescore 顺序运行: {p}')
    cand_meta = read_json(meta_path)
    pre_meta = read_json(pre_meta_path)
    scores_meta = read_json(scores_meta_path)
    state = read_json(state_path)
    if scores_meta.get('query_hash') != cand_meta.get('query_hash') or \
            scores_meta.get('candidate_hash') != cand_meta.get('candidate_hash'):
        raise ValueError('BGE rescore 与候选表哈希不一致')
    if pre_meta.get('query_hash') != cand_meta.get('query_hash') or \
            pre_meta.get('candidate_hash') != cand_meta.get('candidate_hash'):
        raise ValueError('pre-BGE 特征与候选表哈希不一致')
    if state.get('query_hash') != cand_meta.get('query_hash') or \
            state.get('candidate_hash') != cand_meta.get('candidate_hash'):
        raise ValueError('hybrid state 与候选表哈希不一致')

    rows = queries(domain, split, cfg)
    topics = [r['topic'] for r in rows]
    N = len(rows)
    K = int(cand_meta['pool_size'])
    fp_spec = _base_features_fingerprint(cfg, domain, split, cand_meta, pre_meta, scores_meta)
    fp = fingerprint(fp_spec)
    if feat_path.exists() and feat_meta_path.exists() and not force:
        existing = read_json(feat_meta_path)
        if existing.get('fingerprint') == fp and existing.get('features_sha256') == sha256_file(feat_path):
            return existing
        raise ValueError(f'已有基础特征签名不一致: {feat_meta_path}')

    # 读取候选表，校验每行已有 rescore 字段且哈希一致
    cand_rows = read_jsonl(cand_path)
    grouped: dict[str, list[dict]] = {}
    for entry in cand_rows:
        if 'bge_rank' not in entry or entry.get('bge_rank') is None:
            raise ValueError('候选表缺少 rescore 结果，请先运行 joint_bge.py --stage rescore')
        if entry.get('bge_text_sha') in (None, ''):
            raise ValueError('候选表缺少 bge_text_sha，请完成 rescore')
        grouped.setdefault(str(entry['topic']), []).append(entry)
    if set(grouped) != set(topics):
        raise ValueError('候选表 topic 集合与查询表不一致')
    doc_ids_matrix: list[list[str]] = []
    for topic in topics:
        items = sorted(grouped[topic], key=lambda x: int(x['merged_rank']))
        if len(items) != K:
            raise ValueError(f'{topic}: 候选数 {len(items)} != {K}')
        if [int(x['merged_rank']) for x in items] != list(range(1, K + 1)):
            raise ValueError(f'{topic}: merged_rank 非连续')
        doc_ids_matrix.append([str(x['doc_id']) for x in items])
    cand_hash = candidate_order_hash(topics, doc_ids_matrix)
    if cand_hash != cand_meta['candidate_hash']:
        raise ValueError('候选表哈希与 meta 不一致')

    # 载入 pre-BGE 特征并按 query/candidate hash 校验
    pre_npz = np.load(pre_path)
    pre_features = np.asarray(pre_npz['features'], dtype=np.float32)
    pre_mask = np.asarray(pre_npz['mask'], dtype=bool)
    if pre_features.shape[:2] != (N, K):
        raise ValueError('pre-BGE 特征形状错误')
    pre_cols = pre_meta['columns']
    pre_col_idx = {name: i for i, name in enumerate(pre_cols)}

    # 载入 rescore 数组，按 topic 映射（允许文件换序）
    sc_npz = np.load(scores_path)
    sc_topics = [str(x) for x in sc_npz['topics'].tolist()]
    sc_map = {t: i for i, t in enumerate(sc_topics)}
    if set(sc_map) != set(topics) or len(sc_topics) != len(topics):
        raise ValueError('BGE rescore topics 不匹配')
    def _take(key):
        arr = sc_npz[key]
        if len(arr) != N:
            raise ValueError(f'rescore 数组长度错误: {key}')
        if sc_topics == topics:
            return arr
        return arr[[sc_map[t] for t in topics]]
    full_score = np.asarray(_take('full_score'), dtype=np.float32)
    current_score = np.asarray(_take('current_score'), dtype=np.float32)
    full_rank = np.asarray(_take('full_rank'), dtype=np.int32)
    current_rank = np.asarray(_take('current_rank'), dtype=np.int32)
    full_best_chunk = np.asarray(_take('full_best_chunk'), dtype=np.int32)
    chunk_count = np.asarray(_take('chunk_count'), dtype=np.int32)
    doc_tokens = np.asarray(_take('doc_tokens'), dtype=np.int32)
    if full_score.shape != (N, K) or current_score.shape != (N, K):
        raise ValueError('rescore 分数形状错误')
    # 与候选表逐行核对 doc_id 一致（防止换序错位）
    for qi, topic in enumerate(topics):
        cand_docs = doc_ids_matrix[qi]
        for ci, entry in enumerate(sorted(grouped[topic], key=lambda x: int(x['merged_rank']))):
            if int(full_rank[qi, ci]) != int(entry['bge_rank']):
                raise ValueError(f'{topic} 候选 {cand_docs[ci]} bge_rank 与 rescore 不一致')

    # BGE 特征
    bge_feats = np.zeros((N, K, len(BGE_COLUMNS)), dtype=np.float32)
    for qi in range(N):
        fs = full_score[qi]
        cs = current_score[qi]
        fz, _ = _row_zscore(fs)
        cz, _ = _row_zscore(cs)
        fmax = float(np.max(fs)) if K else 0.0
        cmax = float(np.max(cs)) if K else 0.0
        fden = max(fmax, 1e-6)
        cden = max(cmax, 1e-6)
        depth_cfg = int(cfg['hybrid']['depth'])
        bge_feats[qi, :, 0] = fs
        bge_feats[qi, :, 1] = fs / fden
        bge_feats[qi, :, 2] = fz
        bge_feats[qi, :, 3] = cs
        bge_feats[qi, :, 4] = cs / cden
        bge_feats[qi, :, 5] = cz
        bge_feats[qi, :, 6] = fs - cs
        bge_feats[qi, :, 7] = 1.0 / full_rank[qi].astype(np.float32)
        bge_feats[qi, :, 8] = 1.0 / current_rank[qi].astype(np.float32)
        bge_feats[qi, :, 9] = full_best_chunk[qi].astype(np.float32)
        bge_feats[qi, :, 10] = chunk_count[qi].astype(np.float32)
        bge_feats[qi, :, 11] = np.log1p(doc_tokens[qi].astype(np.float32))
        bge_feats[qi, :, 12] = (full_rank[qi] <= 100).astype(np.float32)
        bge_feats[qi, :, 13] = (full_rank[qi] <= depth_cfg).astype(np.float32)
    bge_mask = np.ones((N, K, len(BGE_COLUMNS)), dtype=bool)

    # 留一语义中心
    loo_feats = np.full((N, K, 1), np.nan, dtype=np.float32)
    loo_mask = np.zeros((N, K, 1), dtype=bool)
    index_dir = root / 'indexes/bge' / domain
    rrf_top5 = state.get('rrf_top5')
    if not isinstance(rrf_top5, dict):
        raise ValueError('hybrid state 缺少 rrf_top5')
    needed: list[str] = []
    seen_docs: set[str] = set()
    for qi_topic, topic in enumerate(topics):
        for d in doc_ids_matrix[qi_topic]:
            if d not in seen_docs:
                seen_docs.add(d)
                needed.append(d)
        for d in rrf_top5.get(topic, []):
            if d not in seen_docs:
                seen_docs.add(d)
                needed.append(d)
    vec_map: dict[str, np.ndarray] = {}
    if needed:
        vecs = joint_bge.doc_mean_vectors(index_dir, needed)
        vec_map = {d: vecs[i] for i, d in enumerate(needed)}
    for qi, topic in enumerate(topics):
        top5 = [str(d) for d in rrf_top5.get(topic, [])][:5]
        if not top5:
            continue
        weights = np.asarray([1.0 / (j + 1) for j in range(len(top5))], dtype=np.float32)
        weights = weights / weights.sum()
        top_vecs = np.stack([vec_map[d] for d in top5], axis=0)
        total = (weights[:, None] * top_vecs).sum(axis=0).astype(np.float32)
        pos_in_top5 = {d: j for j, d in enumerate(top5)}
        for ci, doc_id in enumerate(doc_ids_matrix[qi]):
            v_cand = vec_map[doc_id]
            if doc_id in pos_in_top5:
                j = pos_in_top5[doc_id]
                center = total - weights[j] * top_vecs[j]
            else:
                center = total
            norm = float(np.linalg.norm(center))
            if not np.isfinite(norm) or norm <= 1e-12:
                loo_feats[qi, ci, 0] = np.nan
                loo_mask[qi, ci, 0] = False
            else:
                loo_feats[qi, ci, 0] = float(np.dot(v_cand, center / norm))
                loo_mask[qi, ci, 0] = True

    # 按 BASE_FEATURE_COLUMNS 组装
    parts = []
    masks = []
    sources = []
    for name in BASE_FEATURE_COLUMNS:
        if name in pre_col_idx:
            parts.append(pre_features[:, :, pre_col_idx[name]:pre_col_idx[name] + 1])
            masks.append(pre_mask[:, :, pre_col_idx[name]:pre_col_idx[name] + 1])
            sources.append('pre_bge')
        elif name in BGE_COLUMNS:
            j = BGE_COLUMNS.index(name)
            parts.append(bge_feats[:, :, j:j + 1])
            masks.append(bge_mask[:, :, j:j + 1])
            sources.append('bge_rescore')
        elif name in LOO_COLUMNS:
            parts.append(loo_feats)
            masks.append(loo_mask)
            sources.append('loo_bge_mean_vectors')
        else:
            raise KeyError(f'未知特征列: {name}')
    final_features = np.concatenate(parts, axis=2).astype(np.float32)
    final_mask = np.concatenate(masks, axis=2).astype(bool)
    if final_features.shape != (N, K, len(BASE_FEATURE_COLUMNS)):
        raise AssertionError('最终特征形状错误')
    # 缺值位置必须 NaN 且 mask False；有效位置必须有限
    if not np.isfinite(final_features[final_mask]).all():
        raise ValueError('有效特征位置出现非有限值')
    if np.any(np.isfinite(final_features[~final_mask])):
        raise ValueError('无效特征位置未置 NaN/标缺失')
    validate_feature_columns(
        BASE_FEATURE_COLUMNS,
        allowed=BASE_FEATURE_COLUMNS,
        forbidden=('lighton', 'prior', 'hist_', 'memory', 'answer'),
    )
    atomic_npz(feat_path, features=final_features, mask=final_mask,
               query_hash=np.asarray(cand_meta['query_hash']),
               candidate_hash=np.asarray(cand_meta['candidate_hash']))
    meta = {
        **fp_spec,
        'fingerprint': fp,
        'features_sha256': sha256_file(feat_path),
        'columns': BASE_FEATURE_COLUMNS,
        'masked_columns': [
            'rrf_score', 'rrf_score_z', 'rrf_rank_inv',
            'rrf_b1_inv_rank', 'rrf_b0_inv_rank', 'rrf_bl_inv_rank',
            'rrf_df_inv_rank', 'rrf_dc_inv_rank', 'loo_center_cos',
        ],
        'column_aliases': COLUMN_ALIASES,
        'turn_level_columns': TURN_COLUMNS,
        'input_sources': ['official_bm25_lexical_index', 'bge_local_index_rankings',
                          'bge_candidate_rescore', 'bge_doc_mean_vectors'],
        'definitions': {
            'bm25_*': 'official Lucene BM25 via common.base.LexicalIndex; ratios divided by corpus max',
            'bm25_b1_z': 'query-wise Z over 150 candidates of full-history BM25 raw',
            'bge_full_*': 'local BGE-0928 full view FP32 max-over-chunks cosine score',
            'bge_current_*': 'local BGE-0928 current-question-only view score',
            'bge_full_z': 'query-wise Z over 150 candidates; zero-variance -> 0',
            'bge_full_ratio': 'score / max(1e-6, max score in 150 candidates)',
            'bge_best_chunk_index': 'local chunk order in full view (0-based)',
            'rrf_*': 'Hunter RRF60 over local BM25 views + local BGE views; missing rank -> NaN/mask',
            'rrf_*_inv_rank': '1/(rrf_k + 1-based view rank) if present, else NaN',
            'multi_source_cnt': 'count of 5 views ranking doc in top 100 (0..5)',
            'df_minus_b1_rank': 'df_pct - b1_pct with depth=300; missing treated as depth',
            'lex_dense_agreement': '1 - |df_pct - b1_pct|',
            'loo_center_cos': 'cosine to LOO inverse-rank-weighted mean BGE doc vector of RRF top5',
        },
        'semantics': 'unsupervised; no qrels or labels read in this module',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    atomic_json(feat_meta_path, meta)
    cand_meta = dict(cand_meta)
    cand_meta['bge_provisional'] = False
    cand_meta['feature_hash'] = fp
    cand_meta['base_features'] = {
        'fingerprint': fp,
        'features_sha256': meta['features_sha256'],
        'meta_sha256': sha256_file(feat_meta_path),
        'columns': BASE_FEATURE_COLUMNS,
        'context_sha256': sha256_file(context_path),
        'context_meta_sha256': sha256_file(context_meta_path),
    }
    atomic_json(meta_path, cand_meta)
    return meta


# --------------------------------------------------------------------------- CLI

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', choices=['merge', 'features'], required=True)
    parser.add_argument('--split', choices=['train', 'dev'], default='train')
    parser.add_argument('--domains', nargs='+', default=None)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args(argv)
    cfg = config()
    domains = list(args.domains) if args.domains else list(cfg['domains'])
    for domain in domains:
        if args.stage == 'merge':
            meta = merge_domain(domain, args.split, args.root, cfg, force=args.force)
            print(f'MERGE {domain}/{args.split}: queries={meta["n_queries"]} '
                  f'pool={meta["pool_size"]} supplement={meta["supplement_counts"]}', flush=True)
            # 如果 rescore 已经完成，自动衔接 features 阶段
            scores_meta = Path(args.root) / 'shared' / args.split / domain / 'bge_candidate_scores.meta.json'
            if scores_meta.exists():
                fm = features_domain(domain, args.split, args.root, cfg, force=args.force)
                print(f'FEATURES {domain}/{args.split}: columns={len(fm["columns"])}', flush=True)
        else:
            meta = features_domain(domain, args.split, args.root, cfg, force=args.force)
            print(f'FEATURES {domain}/{args.split}: columns={len(meta["columns"])} '
                  f'shape_info=ok', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
