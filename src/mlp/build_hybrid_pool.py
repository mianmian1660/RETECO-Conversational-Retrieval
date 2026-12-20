#!/usr/bin/env python3
"""Multi-view Hybrid Retrieval (BM25 + Full-Corpus Qwen3.7 Dense) Pool & Feature Builder.

Builds a standalone high-recall experiment root (e.g. `runs/mlp-v4-hybrid/`)
using cached Official BM25 indexes and the full-corpus Qwen3.7-flash embedding
index (`full_docs.npz`), at zero additional Embedding API cost.

For each domain and split (`train`, `dev`), produces:
  1. `<root>/mlp_data/<domain>/{train,dev}.npz` — 44-dim v2 base features over
     the multi-view RRF60 hybrid Top-100 candidate pool (dev strictly excludes
     `labels` and `ideal_dcg10`).
  2. `<root>/<domain>/{train,dev,valid}/{b0,b1,b1_last1,04_hybrid_rrf,04_hybrid_minmax}.trec`
  3. `<root>/extra_features/q37_emb_flash/` — 14-dim Qwen3.7 multi-view MaxP +
     PRF + topic-drift Sidecar computed directly from cached `full_docs.npz`
     and `*_queries.npz` (¥0).
  4. `<root>/extra_features/v4_ret/` — 12-dim global retrieval metadata Sidecar
     (RRF60, MinMax, per-view global inverse ranks, cross-retriever agreement).
  5. `<root>/extra_features/v4_q37_emb_session/` — 4-dim strictly causal
     cross-turn Qwen3.7 embedding carryover Sidecar (turns 0..t-1, T1=0).

Usage (from repo root):
    .venv-mlp/bin/python src/mlp/build_hybrid_pool.py \
        --root runs/mlp-v4-hybrid \
        --lexical-cache runs/mlp-exp/lexical_cache \
        --full-index-dir runs/mlp-v2/full_corpus_emb/q37_emb_flash/index \
        --query-emb-dir runs/mlp-v2/extra_features/q37_emb_flash \
        --semantic-model BAAI/bge-small-en-v1.5 \
        --splits train dev
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from collections import Counter, defaultdict
import json
import math
import time
import numpy as np
import torch

import common.base as C
from mlp.dataset import compute_candidates_hash
from mlp.extract_bailian_emb import (
    _atomic_savez,
    build_sidecar_schema as build_q37_emb_schema,
    compute_14_features,
)
from mlp.prepare import (
    DocPassageCache,
    FEATURE_NAMES,
    OfficialBM25Wrapper,
    StarterBM25Wrapper,
    compute_lexical_features_for_row,
    extract_last_turn,
    load_corpus_from,
    load_filtered_qrels_from,
    load_queries_from,
    query_with_last_turn,
    write_schema,
)


RRF_K = 60.0
RETRIEVAL_DEPTH = 300

# Train-tuned multi-view RRF60 weights (5 standard views, zero PRF/exotic hacks)
RRF_WEIGHTS_T1 = {'b1': 1.0, 'df': 1.5}
RRF_WEIGHTS_T2 = {'b1': 0.8, 'b0': 0.4, 'bl': 0.4, 'df': 1.5, 'dc': 0.7}

# Complementary MinMax score-fusion weights (used for v4_ret feature & baseline TREC)
MINMAX_WEIGHTS_T1 = {'b1': 0.38, 'df': 0.62}
MINMAX_WEIGHTS_T2 = {'b1': 0.32, 'b0': 0.08, 'bl': 0.08, 'df': 0.52, 'dc': 0.22}


V4_RET_SCHEMA = {
    'feature_names': [
        'ret_rrf_score',
        'ret_minmax_score',
        'ret_b1_inv_rank',
        'ret_b0_inv_rank',
        'ret_bl_inv_rank',
        'ret_df_inv_rank',
        'ret_dc_inv_rank',
        'ret_in_b1_top100',
        'ret_in_df_top100',
        'ret_both_lex_dense',
        'ret_df_minus_b1_rank',
        'ret_multi_source_cnt',
    ],
    'branch_map': {
        'ret_rrf_score': 'cross',
        'ret_minmax_score': 'cross',
        'ret_b1_inv_rank': 'cross',
        'ret_b0_inv_rank': 'current',
        'ret_bl_inv_rank': 'cross',
        'ret_df_inv_rank': 'cross',
        'ret_dc_inv_rank': 'current',
        'ret_in_b1_top100': 'cross',
        'ret_in_df_top100': 'cross',
        'ret_both_lex_dense': 'cross',
        'ret_df_minus_b1_rank': 'cross',
        'ret_multi_source_cnt': 'cross',
    },
    'turn_level_features': [],
    'score_gap_features': [
        'ret_rrf_score',
        'ret_minmax_score',
        'ret_b1_inv_rank',
        'ret_df_inv_rank',
    ],
    'history_only_cross_features': [],
}

V4_Q37_EMB_SESSION_SCHEMA = {
    'feature_names': [
        'sess_prev1_q37f_sim',
        'sess_max_prev_q37f_sim',
        'sess_t1_q37f_sim',
        'q37f_full_rank_pct',
    ],
    'branch_map': {
        'sess_prev1_q37f_sim': 'history',
        'sess_max_prev_q37f_sim': 'history',
        'sess_t1_q37f_sim': 'history',
        'q37f_full_rank_pct': 'cross',
    },
    'turn_level_features': [],
    'score_gap_features': [
        'sess_max_prev_q37f_sim',
    ],
    'history_only_cross_features': [],
}


def compute_maxp_scores(
    q_vecs: np.ndarray,
    chunk_vecs: np.ndarray,
    chunk_offsets: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    """Compute exact full-corpus MaxP cosine similarity (N_q, N_docs) in float32."""
    n_q = q_vecs.shape[0]
    n_docs = len(chunk_offsets) - 1
    if n_q == 0 or n_docs == 0:
        return np.zeros((n_q, n_docs), dtype=np.float32)

    n_chunks = chunk_vecs.shape[0]
    has_multi = n_chunks > n_docs
    if has_multi:
        counts = np.diff(chunk_offsets)
        chunk_to_doc = np.repeat(np.arange(n_docs, dtype=np.int64), counts)
        chunk_to_doc_t = torch.from_numpy(chunk_to_doc).to(device)
    else:
        chunk_to_doc_t = None

    use_fp16 = device.type == 'cuda'
    dtype = torch.float16 if use_fp16 else torch.float32
    q_t = torch.from_numpy(np.asarray(q_vecs, dtype=np.float16 if use_fp16 else np.float32)).to(device=device, dtype=dtype)
    c_t = torch.from_numpy(np.asarray(chunk_vecs, dtype=np.float16 if use_fp16 else np.float32)).to(device=device, dtype=dtype)

    scores_all = np.empty((n_q, n_docs), dtype=np.float32)
    with torch.inference_mode():
        for s in range(0, n_q, batch_size):
            e = min(s + batch_size, n_q)
            sim_c = torch.matmul(q_t[s:e], c_t.T).float()
            if not has_multi:
                scores_all[s:e] = sim_c.cpu().numpy()
            else:
                doc_max = torch.full((e - s, n_docs), -1e9, dtype=torch.float32, device=device)
                idx_exp = chunk_to_doc_t.unsqueeze(0).expand(e - s, -1)
                doc_max.scatter_reduce_(1, idx_exp, sim_c, reduce='amax', include_self=True)
                scores_all[s:e] = doc_max.cpu().numpy()

    del q_t, c_t
    if chunk_to_doc_t is not None:
        del chunk_to_doc_t
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return scores_all


def _topk_1d(arr: np.ndarray, k: int, positive_only: bool = False):
    """Return sorted top-k (indices, scores) for a 1D score array."""
    n = len(arr)
    k_eff = min(k, n)
    if k_eff <= 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    if k_eff < n:
        part = np.argpartition(-arr, k_eff - 1)[:k_eff]
        order = part[np.argsort(-arr[part], kind='stable')]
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


def fuse_query_hybrid_top_k(
    views_topk: dict,
    depth: int,
    n_docs: int,
    pool_depth: int = 100,
    rrf_k: float = RRF_K,
):
    """Fuse multi-view top-K lists into Top-`pool_depth` candidates + 12-dim retrieval features.

    Args:
        views_topk: dict mapping view name ('b1','b0','bl','df','dc') -> (indices_1d, scores_1d)
        depth: 0-based turn depth
        n_docs: total corpus size (for safe fallback if fewer than pool_depth hits)
        pool_depth: number of candidates to select (default 100)
        rrf_k: RRF constant (default 60.0)

    Returns:
        cand_indices: (pool_depth,) int32
        rrf_scores: (pool_depth,) float32
        minmax_scores: (pool_depth,) float32
        ret_feats: (pool_depth, 12) float32
    """
    is_t1 = (int(depth) == 0)
    w_rrf = RRF_WEIGHTS_T1 if is_t1 else RRF_WEIGHTS_T2
    w_mm = MINMAX_WEIGHTS_T1 if is_t1 else MINMAX_WEIGHTS_T2

    # Build per-view rank maps and minmax maps
    rank_maps = {}
    mm_maps = {}
    for name in ('b1', 'b0', 'bl', 'df', 'dc'):
        idxs, scs = views_topk[name]
        rank_maps[name] = {int(d): rk for rk, d in enumerate(idxs.tolist())}
        normed = _minmax_norm(scs)
        mm_maps[name] = {int(d): float(normed[rk]) for rk, d in enumerate(idxs.tolist())}

    rrf_map = {}
    for name, w in w_rrf.items():
        if w <= 0:
            continue
        for d, rk in rank_maps[name].items():
            rrf_map[d] = rrf_map.get(d, 0.0) + w / (rrf_k + rk + 1.0)

    # Sort descending by RRF score, deterministic tie-break by doc index
    ranked = sorted(rrf_map.items(), key=lambda x: (-x[1], x[0]))[:pool_depth]
    cand_list = [d for d, _ in ranked]
    rrf_list = [s for _, s in ranked]

    # Safety padding if a tiny synthetic corpus/empty query returned < pool_depth docs
    if len(cand_list) < min(pool_depth, n_docs):
        seen = set(cand_list)
        df_idxs = views_topk['df'][0].tolist()
        for d in df_idxs:
            if d not in seen:
                cand_list.append(int(d))
                rrf_list.append(0.0)
                seen.add(int(d))
                if len(cand_list) >= min(pool_depth, n_docs):
                    break
        if len(cand_list) < min(pool_depth, n_docs):
            for d in range(n_docs):
                if d not in seen:
                    cand_list.append(d)
                    rrf_list.append(0.0)
                    seen.add(d)
                    if len(cand_list) >= min(pool_depth, n_docs):
                        break

    k_out = len(cand_list)
    cand_indices = np.asarray(cand_list, dtype=np.int32)
    rrf_scores = np.asarray(rrf_list, dtype=np.float32)
    minmax_scores = np.zeros(k_out, dtype=np.float32)
    ret_feats = np.zeros((k_out, 12), dtype=np.float32)

    max_rk = float(RETRIEVAL_DEPTH)
    for ci, d in enumerate(cand_list):
        mm_val = 0.0
        for name, w in w_mm.items():
            mm_val += w * mm_maps[name].get(d, 0.0)
        minmax_scores[ci] = mm_val

        rk_b1 = rank_maps['b1'].get(d, RETRIEVAL_DEPTH)
        rk_b0 = rank_maps['b0'].get(d, RETRIEVAL_DEPTH)
        rk_bl = rank_maps['bl'].get(d, RETRIEVAL_DEPTH)
        rk_df = rank_maps['df'].get(d, RETRIEVAL_DEPTH)
        rk_dc = rank_maps['dc'].get(d, RETRIEVAL_DEPTH)

        inv_b1 = 1.0 / (rrf_k + rk_b1 + 1.0) if rk_b1 < RETRIEVAL_DEPTH else 0.0
        inv_b0 = 1.0 / (rrf_k + rk_b0 + 1.0) if rk_b0 < RETRIEVAL_DEPTH else 0.0
        inv_bl = 1.0 / (rrf_k + rk_bl + 1.0) if rk_bl < RETRIEVAL_DEPTH else 0.0
        inv_df = 1.0 / (rrf_k + rk_df + 1.0) if rk_df < RETRIEVAL_DEPTH else 0.0
        inv_dc = 1.0 / (rrf_k + rk_dc + 1.0) if rk_dc < RETRIEVAL_DEPTH else 0.0

        in_b1_100 = 1.0 if rk_b1 < 100 else 0.0
        in_df_100 = 1.0 if rk_df < 100 else 0.0
        both_100 = in_b1_100 * in_df_100

        # Positive when dense ranks doc much better than BM25
        b1_pct = (max_rk - min(rk_b1, RETRIEVAL_DEPTH)) / max_rk
        df_pct = (max_rk - min(rk_df, RETRIEVAL_DEPTH)) / max_rk
        df_minus_b1 = df_pct - b1_pct

        src_cnt = sum(1 for rk in (rk_b1, rk_b0, rk_bl, rk_df, rk_dc) if rk < 100) / 5.0

        ret_feats[ci] = [
            rrf_scores[ci],
            mm_val,
            inv_b1,
            inv_b0,
            inv_bl,
            inv_df,
            inv_dc,
            in_b1_100,
            in_df_100,
            both_100,
            df_minus_b1,
            src_cnt,
        ]

    return cand_indices, rrf_scores, minmax_scores, ret_feats


def compute_v4_q37_emb_session_features(
    rows: list,
    candidates: np.ndarray,
    q37_emb_feats: np.ndarray,
) -> np.ndarray:
    """Strictly causal (turns 0..t-1, integer depth ordered) Qwen3.7 embedding carryover."""
    n_q, k_c = candidates.shape
    out = np.zeros((n_q, k_c, 4), dtype=np.float32)
    if n_q == 0 or k_c == 0:
        return out

    full_sim = q37_emb_feats[:, :, 0].astype(np.float32)  # q37f_full_maxp

    # Feature 3: within-query rank percentile of q37f_full_maxp
    denom = max(k_c - 1, 1)
    for qi in range(n_q):
        order = np.argsort(-full_sim[qi], kind='stable')
        ranks = np.empty(k_c, dtype=np.float32)
        ranks[order] = np.arange(k_c, dtype=np.float32)
        out[qi, :, 3] = 1.0 - (ranks / denom)

    # Group by conversation, sort strictly by integer depth
    conv_groups = defaultdict(list)
    for qi, row in enumerate(rows):
        conv_groups[str(row['conversation'])].append((int(row['depth']), qi))

    for conv_id, turns in conv_groups.items():
        turns.sort(key=lambda x: x[0])
        prev_sim_map = {}
        max_sim_map = {}
        t1_sim_map = {}

        for step_idx, (depth_val, qi) in enumerate(turns):
            cands_q = candidates[qi].tolist()
            if step_idx > 0 and depth_val > 0:
                for ci, doc_idx in enumerate(cands_q):
                    out[qi, ci, 0] = prev_sim_map.get(doc_idx, 0.0)
                    out[qi, ci, 1] = max_sim_map.get(doc_idx, 0.0)
                    out[qi, ci, 2] = t1_sim_map.get(doc_idx, 0.0)

            cur_map = {doc_idx: float(full_sim[qi, ci]) for ci, doc_idx in enumerate(cands_q)}
            if step_idx == 0:
                t1_sim_map = cur_map
            prev_sim_map = cur_map
            for doc_idx, val in cur_map.items():
                if doc_idx not in max_sim_map or val > max_sim_map[doc_idx]:
                    max_sim_map[doc_idx] = val

    return out


def write_sidecar_meta(root: Path, tag: str, schema: dict, extra: dict = None):
    meta_dir = root / 'extra_features' / tag
    meta_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(schema)
    payload['tag'] = tag
    if extra:
        payload.update(extra)
    C.dump(meta_dir / 'meta.json', payload)


def build_domain_hybrid(
    data_dir: Path,
    root: Path,
    domain: str,
    splits: list,
    full_index_dir: Path,
    query_emb_dir: Path,
    lexical_cache: Path,
    backend: str = 'official',
    depth: int = 100,
    retrieval_depth: int = RETRIEVAL_DEPTH,
    device: torch.device = None,
    semantic_encoder=None,
    force: bool = False,
):
    started = time.perf_counter()
    mlp_dir = root / 'mlp_data'
    domain_out = mlp_dir / domain
    domain_out.mkdir(parents=True, exist_ok=True)

    q37_dir = root / 'extra_features/q37_emb_flash' / domain
    ret_dir = root / 'extra_features/v4_ret' / domain
    sess_dir = root / 'extra_features/v4_q37_emb_session' / domain
    for d in (q37_dir, ret_dir, sess_dir):
        d.mkdir(parents=True, exist_ok=True)

    if not force and all(
        (domain_out / f'{sp}.npz').exists()
        and (q37_dir / f'{sp}.npz').exists()
        and (ret_dir / f'{sp}.npz').exists()
        and (sess_dir / f'{sp}.npz').exists()
        for sp in splits
    ):
        print(f'[cached] {domain} ({",".join(splits)})', flush=True)
        return

    ids, texts = load_corpus_from(data_dir, domain)
    valid_id_set = set(ids)
    n_docs = len(ids)
    actual_depth = min(depth, n_docs)
    corpus_sha = C.sha(data_dir / domain / 'documents.jsonl')

    # Load full-corpus Qwen3.7 embeddings
    full_npz = np.load(full_index_dir / domain / 'full_docs.npz')
    full_doc_ids = full_npz['doc_ids'].tolist()
    assert full_doc_ids == ids, f'{domain}: full_docs.npz doc_ids mismatch with documents.jsonl!'
    chunk_vectors = full_npz['chunk_vectors']
    chunk_offsets = full_npz['chunk_offsets']
    doc_corpus_indices = np.arange(n_docs, dtype=np.int32)

    # Load BM25 index
    cache_dir = lexical_cache or (root / 'lexical_cache')
    if backend == 'official':
        lexical = OfficialBM25Wrapper(cache_dir, domain, ids, texts, corpus_sha)
    elif backend == 'starter':
        lexical = StarterBM25Wrapper(ids, texts)
    else:
        raise ValueError(f'Unknown backend: {backend}')

    doc_tokens = [C.tokenize(t) for t in texts]
    df = Counter(t for ts in doc_tokens for t in set(ts))
    idf = {t: math.log((n_docs + 1) / (n + 1)) + 1.0 for t, n in df.items()}
    doc_cache = DocPassageCache(doc_tokens, window_size=150, stride=75)

    C.dump(domain_out / 'document_ids.json', ids)

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for split in splits:
        npz_path = domain_out / f'{split}.npz'
        q37_path = q37_dir / f'{split}.npz'
        ret_path = ret_dir / f'{split}.npz'
        sess_path = sess_dir / f'{split}.npz'

        if not force and npz_path.exists() and q37_path.exists() and ret_path.exists() and sess_path.exists():
            print(f'[cached] {domain}/{split}', flush=True)
            continue

        split_started = time.perf_counter()
        rows = load_queries_from(data_dir, domain, split)
        truth = load_filtered_qrels_from(data_dir, domain, split, valid_id_set)
        if truth is not None:
            rows = [r for r in rows if r['topic'] in truth]

        # Load cached 7-view query embeddings for this split
        q_emb_npz = np.load(query_emb_dir / domain / 'raw_embeddings' / f'{split}_queries.npz')
        q_topics = q_emb_npz['topics'].tolist()
        expected_topics = [r['topic'] for r in rows]
        assert q_topics == expected_topics, f'{domain}/{split}: query topics mismatch!'
        q_vecs = q_emb_npz['vectors']  # (N, 7, D)
        q_valid_mask = q_emb_npz['valid_mask']  # (N, 7)

        # Full-corpus GPU Dense MaxP for full (0) and curr (1)
        d_full_all = compute_maxp_scores(q_vecs[:, 0, :], chunk_vectors, chunk_offsets, device)
        d_curr_all = compute_maxp_scores(q_vecs[:, 1, :], chunk_vectors, chunk_offsets, device)

        b0_run, b1_run, b1_last1_run = {}, {}, {}
        hybrid_rrf_run, hybrid_minmax_run = {}, {}
        lex_feat_list, bm25_raw_list, cand_idx_list, ret_feat_list = [], [], [], []

        for qi, row in enumerate(rows):
            topic = row['topic']
            qs = lexical.scores(row['query'])
            fs = lexical.scores(C.full_query(row))
            hs = lexical.scores(row['history']) if row['history'] else np.zeros(n_docs, dtype=np.float32)
            last_text = extract_last_turn(row['history'])
            ls = lexical.scores(last_text) if last_text else np.zeros(n_docs, dtype=np.float32)
            qls = lexical.scores(query_with_last_turn(row)) if last_text else qs

            b0_ranked = C.ranked(qs, ids, depth=actual_depth)
            b1_ranked = C.ranked(fs, ids, depth=actual_depth)
            b1_last1_ranked = C.ranked(qls, ids, depth=actual_depth)
            b0_run[topic] = b0_ranked
            b1_run[topic] = b1_ranked
            b1_last1_run[topic] = b1_last1_ranked

            views_topk = {
                'b1': _topk_1d(fs, retrieval_depth, positive_only=True),
                'b0': _topk_1d(qs, retrieval_depth, positive_only=True),
                'bl': _topk_1d(qls, retrieval_depth, positive_only=True),
                'df': _topk_1d(d_full_all[qi], retrieval_depth, positive_only=False),
                'dc': _topk_1d(d_curr_all[qi], retrieval_depth, positive_only=False),
            }

            cand_idx, rrf_sc, mm_sc, ret_f = fuse_query_hybrid_top_k(
                views_topk=views_topk,
                depth=row['depth'],
                n_docs=n_docs,
                pool_depth=actual_depth,
                rrf_k=RRF_K,
            )

            hybrid_ranked = [(ids[int(di)], float(sc)) for di, sc in zip(cand_idx.tolist(), rrf_sc.tolist())]
            mm_order = np.argsort(-mm_sc, kind='stable')
            mm_ranked = [(ids[int(cand_idx[j])], float(mm_sc[j])) for j in mm_order.tolist()]
            hybrid_rrf_run[topic] = hybrid_ranked
            hybrid_minmax_run[topic] = mm_ranked

            feats, raw_b = compute_lexical_features_for_row(
                row,
                hybrid_ranked,
                doc_cache,
                idf,
                lexical,
                {'q': qs, 'h': hs, 'full': fs, 'last': ls},
            )
            lex_feat_list.append(feats)
            bm25_raw_list.append(raw_b)
            cand_idx_list.append(cand_idx.tolist())
            ret_feat_list.append(ret_f)

        del d_full_all, d_curr_all

        lex_features = np.stack(lex_feat_list, axis=0).astype(np.float32)  # (N, K, 39)
        candidates_arr = np.asarray(cand_idx_list, dtype=np.int32)
        depths_arr = np.asarray([r['depth'] for r in rows], dtype=np.int32)
        ret_features = np.stack(ret_feat_list, axis=0).astype(np.float32)  # (N, K, 12)

        # Lightweight local BGE semantic features (#7, 5 dims)
        sem_started = time.perf_counter()
        if semantic_encoder is not None:
            from mlp.semantic import compute_semantic_features_for_split
            sem_features = compute_semantic_features_for_split(
                encoder=semantic_encoder,
                rows=rows,
                candidates_by_row=cand_idx_list,
                corpus_texts=texts,
                last_turn_fn=extract_last_turn,
                full_query_fn=C.full_query,
            )
        else:
            sem_features = np.zeros((len(rows), actual_depth, 5), dtype=np.float32)
        sem_seconds = time.perf_counter() - sem_started

        all_features = np.concatenate([lex_features, sem_features], axis=-1).astype(np.float32)
        assert all_features.shape[-1] == len(FEATURE_NAMES)

        # Write TREC runs (if depth == 100)
        if actual_depth == 100:
            C.write_run(C.run_path(root, domain, split, 'b0'), b0_run)
            C.write_run(C.run_path(root, domain, split, 'b1'), b1_run)
            C.write_run(C.run_path(root, domain, split, 'b1_last1'), b1_last1_run)
            C.write_run(C.run_path(root, domain, split, '04_hybrid_rrf'), hybrid_rrf_run)
            C.write_run(C.run_path(root, domain, split, '04_hybrid_minmax'), hybrid_minmax_run)

        payload = {
            'features': all_features,
            'bm25_raw': np.stack(bm25_raw_list, axis=0).astype(np.float32),
            'candidates': candidates_arr,
            'depths': depths_arr,
        }

        if split == 'train':
            parts = C.partition(rows, seed=42, fraction=0.2)
            held = set(parts['valid'])
            payload['is_valid'] = np.asarray([r['topic'] in held for r in rows], dtype=bool)
            assert truth is not None, f'Missing qrels_train.txt for {domain}'
            labels = np.asarray(
                [[truth[r['topic']].get(ids[di], 0) for di in cand_idx_list[qi]] for qi, r in enumerate(rows)],
                dtype=np.float32,
            )
            payload['labels'] = labels
            ideal_dcg10 = np.asarray(
                [
                    sum(
                        max(rel, 0) / math.log2(i + 2)
                        for i, rel in enumerate(sorted(truth[r['topic']].values(), reverse=True)[:10])
                    )
                    for r in rows
                ],
                dtype=np.float64,
            )
            payload['ideal_dcg10'] = ideal_dcg10

            if actual_depth == 100:
                valid_topics = {r['topic'] for r in rows if r['topic'] in held}
                for mname, mrun in (
                    ('b0', b0_run),
                    ('b1', b1_run),
                    ('b1_last1', b1_last1_run),
                    ('04_hybrid_rrf', hybrid_rrf_run),
                    ('04_hybrid_minmax', hybrid_minmax_run),
                ):
                    C.write_run(C.run_path(root, domain, 'valid', mname), {q: mrun[q] for q in valid_topics})

        _atomic_savez(npz_path, **payload)
        C.dump(
            domain_out / f'{split}.rows.json',
            [{'topic': r['topic'], 'conversation': r['conversation'], 'depth': r['depth'], 'domain': domain} for r in rows],
        )

        # Compute & save zero-cost 14-dim Qwen3.7 Embedding Sidecar directly from full_docs.npz
        cand_hash = compute_candidates_hash(candidates_arr)
        q37_feats = compute_14_features(
            candidates=candidates_arr,
            depths=depths_arr,
            doc_corpus_indices=doc_corpus_indices,
            doc_chunk_offsets=chunk_offsets,
            doc_chunk_vectors=chunk_vectors,
            query_vectors=q_vecs,
            query_valid_mask=q_valid_mask,
        )
        _atomic_savez(
            q37_path,
            features=q37_feats.astype(np.float32),
            topics=np.asarray(expected_topics, dtype=str),
            candidates_hash=np.asarray(cand_hash),
        )

        # Save 12-dim global retrieval Sidecar
        _atomic_savez(
            ret_path,
            features=ret_features.astype(np.float32),
            topics=np.asarray(expected_topics, dtype=str),
            candidates_hash=np.asarray(cand_hash),
        )

        # Compute & save 4-dim causal Qwen3.7 embedding session carryover Sidecar
        sess_feats = compute_v4_q37_emb_session_features(rows, candidates_arr, q37_feats)
        _atomic_savez(
            sess_path,
            features=sess_feats.astype(np.float32),
            topics=np.asarray(expected_topics, dtype=str),
            candidates_hash=np.asarray(cand_hash),
        )

        print(
            f'[hybrid] {domain:18s}/{split:5s}: {len(rows):3d} q | base={all_features.shape} | '
            f'sem={sem_seconds:.1f}s | total={time.perf_counter() - split_started:.1f}s',
            flush=True,
        )

    print(f'[done] {domain} total {time.perf_counter() - started:.1f}s', flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=C.DATA)
    p.add_argument('--root', type=Path, default=C.REPO / 'runs/mlp-v4-hybrid')
    p.add_argument('--lexical-cache', type=Path, default=C.REPO / 'runs/mlp-exp/lexical_cache')
    p.add_argument(
        '--full-index-dir',
        type=Path,
        default=C.REPO / 'runs/mlp-v2/full_corpus_emb/q37_emb_flash/index',
    )
    p.add_argument(
        '--query-emb-dir',
        type=Path,
        default=C.REPO / 'runs/mlp-v2/extra_features/q37_emb_flash',
    )
    p.add_argument('--domains', nargs='+', default=C.config()['domains'])
    p.add_argument('--splits', nargs='+', choices=['train', 'dev'], default=['train', 'dev'])
    p.add_argument('--backend', choices=['official', 'starter'], default='official')
    p.add_argument('--semantic-model', default='BAAI/bge-small-en-v1.5')
    p.add_argument('--semantic-device', default='auto')
    p.add_argument('--semantic-batch-size', type=int, default=128)
    p.add_argument('--depth', type=int, default=100)
    p.add_argument('--force', action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    encoder = None
    if args.semantic_model and args.semantic_model.lower() != 'none':
        from mlp.semantic import LightweightSemanticEncoder
        encoder = LightweightSemanticEncoder(
            model_name=args.semantic_model,
            device=args.semantic_device,
            batch_size=args.semantic_batch_size,
        )

    write_schema(args.root, args.backend, args.data_dir, args.domains, args.semantic_model)
    write_sidecar_meta(
        args.root,
        'q37_emb_flash',
        build_q37_emb_schema('q37f'),
        {'source': 'full_corpus_index_zero_cost', 'model': 'qwen3.7-text-embedding-flash'},
    )
    write_sidecar_meta(
        args.root,
        'v4_ret',
        V4_RET_SCHEMA,
        {'rrf_k': RRF_K, 'retrieval_depth': RETRIEVAL_DEPTH},
    )
    write_sidecar_meta(
        args.root,
        'v4_q37_emb_session',
        V4_Q37_EMB_SESSION_SCHEMA,
        {'causal': True, 'depth_ordered': True},
    )

    for domain in args.domains:
        build_domain_hybrid(
            data_dir=args.data_dir,
            root=args.root,
            domain=domain,
            splits=args.splits,
            full_index_dir=args.full_index_dir,
            query_emb_dir=args.query_emb_dir,
            lexical_cache=args.lexical_cache,
            backend=args.backend,
            depth=args.depth,
            device=device,
            semantic_encoder=encoder,
            force=args.force,
        )


if __name__ == '__main__':
    main()
