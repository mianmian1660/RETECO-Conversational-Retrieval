#!/usr/bin/env python3
"""Build rich zero-leakage v4 Rerank-calibration, Leave-One-Out PRF, and Causal Doc-Cluster Sidecar.

Generates `<root>/extra_features/v4_rich/` (24 dims, ¥0 API cost) strictly from
cached candidate pools, Qwen3.7 Rerank Top-40 scores, full-corpus Qwen3.7 doc
embeddings (`full_docs.npz`), and document lengths:

  1. Within-Top-40 Rerank Distribution & Calibration (10 dims):
     - `rr_top40_z_full`, `rr_top40_z_curr`: Z-score computed ONLY over the 40
       valid Rerank docs (not diluted by the 60 unscored zeros!).
     - `rr_softmax_t1`, `rr_softmax_t2`: within-Top-40 softmax probabilities
       over `q37r_full_logit` (T=1.0 and T=2.0).
     - `rr_gap_to_2nd`: `full_logit - 2nd_best_full_logit` (positive only for #1).
     - `rr_max_fc_logit`, `rr_min_fc_logit`, `rr_mean_fc_logit`: combined full/curr logits.
     - `rr_curr_rank_pct`, `rr_rank_diff_fc`: curr rank percentile & (full_pct - curr_pct).
  2. Document Truncation & Length Calibration (3 dims):
     - `doc_trunc_ratio`: `min(1.0, 1200 / max(word_count, 1))` (fraction of doc seen by Rerank).
     - `doc_was_truncated`: `1.0` if doc exceeded 1200 words or 5500 chars else `0.0`.
     - `rr_x_minmax`: `q37r_full_score * ret_minmax_score` agreement interaction.
  3. Leave-One-Out Rerank-Weighted Semantic PRF & Consensus (4 dims):
     - `rr_prf_top1_sim`: cosine sim to #1 Rerank doc's Qwen3.7 embedding (LOO: #1 compares to #2).
     - `rr_prf_top3_sim`: cosine sim to Rerank-weighted Top-3 doc centroid (strictly LOO).
     - `rr_prf_top5_sim`: cosine sim to Rerank-weighted Top-5 doc centroid (strictly LOO).
     - `cand_top10_cluster_sim`: mean cosine sim to Top-10 hybrid/Rerank docs (strictly LOO).
  4. Strictly Causal Cross-Turn Evidence Similarity & Persistence (3 dims, turns 0..t-1, T1=0):
     - `sess_prev1_top1_doc_sim`: cosine sim to previous turn's #1 Rerank doc embedding.
     - `sess_max_prev_top1_doc_sim`: max cosine sim to any prior turn's #1 Rerank doc embedding.
     - `sess_prev_appear_frac`: fraction of prior turns where this doc appeared in Top-100.
  5. Turn-Level Rerank Confidence & Topic-Shift Context (4 dims, preserved un-centered):
     - `rr_ctx_top1_prob`: highest `q37r_full_score` in this query.
     - `rr_ctx_top1_margin`: `top1_logit - top2_logit` (Rerank #1 confidence margin).
     - `rr_ctx_entropy`: normalized entropy of Top-40 softmax (sharpness of Rerank distribution).
     - `rr_ctx_curr_vs_full_top1`: `max(curr_score) - max(full_score)` (topic-shift detector).

Usage (from repo root):
    .venv-mlp/bin/python src/mlp/build_v4_rich.py --root runs/mlp-v4-hybrid --splits train dev
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from collections import defaultdict
import json
import math
import time
import numpy as np

import common.base as C
from mlp.dataset import compute_candidates_hash
from mlp.extract_bailian_emb import _atomic_savez, resolve_data_dir


V4_RICH_SCHEMA = {
    'feature_names': [
        # 0..9: Within-Top-40 Rerank distribution
        'rr_top40_z_full',
        'rr_top40_z_curr',
        'rr_softmax_t1',
        'rr_softmax_t2',
        'rr_gap_to_2nd',
        'rr_max_fc_logit',
        'rr_min_fc_logit',
        'rr_mean_fc_logit',
        'rr_curr_rank_pct',
        'rr_rank_diff_fc',
        # 10..12: Truncation & agreement calibration
        'doc_trunc_ratio',
        'doc_was_truncated',
        'rr_x_minmax',
        # 13..16: Leave-one-out Rerank-weighted semantic PRF & cluster centrality
        'rr_prf_top1_sim',
        'rr_prf_top3_sim',
        'rr_prf_top5_sim',
        'cand_top10_cluster_sim',
        # 17..19: Strictly causal cross-turn evidence doc similarity & persistence
        'sess_prev1_top1_doc_sim',
        'sess_max_prev_top1_doc_sim',
        'sess_prev_appear_frac',
        # 20..23: Turn-level Rerank confidence context
        'rr_ctx_top1_prob',
        'rr_ctx_top1_margin',
        'rr_ctx_entropy',
        'rr_ctx_curr_vs_full_top1',
    ],
    'branch_map': {
        'rr_top40_z_full': 'cross',
        'rr_top40_z_curr': 'current',
        'rr_softmax_t1': 'cross',
        'rr_softmax_t2': 'cross',
        'rr_gap_to_2nd': 'cross',
        'rr_max_fc_logit': 'cross',
        'rr_min_fc_logit': 'cross',
        'rr_mean_fc_logit': 'cross',
        'rr_curr_rank_pct': 'current',
        'rr_rank_diff_fc': 'cross',
        'doc_trunc_ratio': 'cross',
        'doc_was_truncated': 'cross',
        'rr_x_minmax': 'cross',
        'rr_prf_top1_sim': 'cross',
        'rr_prf_top3_sim': 'cross',
        'rr_prf_top5_sim': 'cross',
        'cand_top10_cluster_sim': 'cross',
        'sess_prev1_top1_doc_sim': 'history',
        'sess_max_prev_top1_doc_sim': 'history',
        'sess_prev_appear_frac': 'history',
        'rr_ctx_top1_prob': 'context',
        'rr_ctx_top1_margin': 'context',
        'rr_ctx_entropy': 'context',
        'rr_ctx_curr_vs_full_top1': 'context',
    },
    'turn_level_features': [
        'rr_ctx_top1_prob',
        'rr_ctx_top1_margin',
        'rr_ctx_entropy',
        'rr_ctx_curr_vs_full_top1',
    ],
    'score_gap_features': [
        'rr_top40_z_full',
        'rr_mean_fc_logit',
        'rr_prf_top3_sim',
        'cand_top10_cluster_sim',
    ],
    'history_only_cross_features': [
        'rr_rank_diff_fc',
    ],
}


def _doc_repr_vector(doc_idx: int, chunk_offsets: np.ndarray, chunk_vectors: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 doc vector (mean of chunks if multi-chunk, exact chunk0 for 99.8% docs)."""
    lo = int(chunk_offsets[doc_idx])
    hi = int(chunk_offsets[doc_idx + 1])
    if hi <= lo:
        return np.zeros(chunk_vectors.shape[1], dtype=np.float32)
    if hi - lo == 1:
        return chunk_vectors[lo].astype(np.float32)
    v = chunk_vectors[lo:hi].astype(np.float32).mean(axis=0)
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-12 else np.zeros(chunk_vectors.shape[1], dtype=np.float32)


def compute_v4_rich_features(
    rows: list,
    candidates: np.ndarray,
    depths: np.ndarray,
    rr_feats: np.ndarray,
    ret_minmax: np.ndarray,
    doc_word_counts: np.ndarray,
    doc_char_counts: np.ndarray,
    chunk_offsets: np.ndarray,
    chunk_vectors: np.ndarray,
    max_doc_words: int = 1200,
    max_doc_chars: int = 5500,
) -> np.ndarray:
    """Compute the 24-dim rich Rerank-calibration + LOO-PRF + Causal Doc-Cluster tensor (N_q, K, 24)."""
    n_q, k_c = candidates.shape
    out = np.zeros((n_q, k_c, len(V4_RICH_SCHEMA['feature_names'])), dtype=np.float32)
    if n_q == 0 or k_c == 0:
        return out

    # rr_feats columns: ['q37r_full_score', 'q37r_full_logit', 'q37r_in_top40', 'q37r_curr_score', 'q37r_curr_logit', 'q37r_q_minus_f']
    f_score = rr_feats[:, :, 0].astype(np.float64)
    f_logit = rr_feats[:, :, 1].astype(np.float64)
    in40 = rr_feats[:, :, 2] > 0.5
    c_score = rr_feats[:, :, 3].astype(np.float64)
    c_logit = rr_feats[:, :, 4].astype(np.float64)

    # Pre-cache normalized doc vectors for all unique candidate docs in this split
    unique_cids = np.unique(candidates).tolist()
    doc_vec_map = {
        int(cid): _doc_repr_vector(int(cid), chunk_offsets, chunk_vectors)
        for cid in unique_cids
    }
    dim = chunk_vectors.shape[1]

    top1_doc_vec_by_q = [np.zeros(dim, dtype=np.float32) for _ in range(n_q)]
    cand_vecs_by_q = []

    for qi in range(n_q):
        m = in40[qi]
        n_m = int(m.sum())
        fl = f_logit[qi]
        cl = c_logit[qi]
        fs = f_score[qi]
        cs = c_score[qi]
        is_t1 = (int(depths[qi]) == 0)

        # Gather candidate doc vectors (K, D)
        c_ids = candidates[qi].tolist()
        c_mat = np.stack([doc_vec_map[int(cid)] for cid in c_ids], axis=0)  # (K, D)
        cand_vecs_by_q.append(c_mat)

        # 1) Within-Top-40 distribution features
        if n_m >= 2:
            fl_m = fl[m]
            cl_m = cl[m]
            mu_f, sd_f = float(fl_m.mean()), float(fl_m.std())
            mu_c, sd_c = float(cl_m.mean()), float(cl_m.std())
            if sd_f > 1e-6:
                out[qi, m, 0] = ((fl_m - mu_f) / sd_f).astype(np.float32)
            if sd_c > 1e-6:
                out[qi, m, 1] = ((cl_m - mu_c) / sd_c).astype(np.float32)
            # Outside Top-40: set to min(top40_z) - 0.5 so ordering is monotone below Top-40
            if n_m < k_c:
                out[qi, ~m, 0] = float(out[qi, m, 0].min()) - 0.5
                out[qi, ~m, 1] = float(out[qi, m, 1].min()) - 0.5

            # Softmax over Top-40 logits (T=1.0 and T=2.0)
            fl_shift = fl_m - fl_m.max()
            p1 = np.exp(np.clip(fl_shift, -30.0, 0.0))
            p1 /= (p1.sum() + 1e-12)
            out[qi, m, 2] = p1.astype(np.float32)

            p2 = np.exp(np.clip(fl_shift / 2.0, -30.0, 0.0))
            p2 /= (p2.sum() + 1e-12)
            out[qi, m, 3] = p2.astype(np.float32)

            # Gap to 2nd best logit
            ord_f = np.argsort(-fl_m, kind='stable')
            second_best = float(fl_m[ord_f[1]])
            out[qi, m, 4] = (fl_m - second_best).astype(np.float32)
            if n_m < k_c:
                out[qi, ~m, 4] = float(out[qi, m, 4].min()) - 1.0

            # Turn-level Rerank confidence context
            top1_prob = float(fs[m].max())
            top1_margin = float(fl_m[ord_f[0]] - second_best)
            ent = float(-np.sum(p1 * np.log(p1 + 1e-12)) / math.log(max(n_m, 2)))
            curr_vs_full = 0.0 if is_t1 else float(cs[m].max() - top1_prob)
            out[qi, :, 20] = top1_prob
            out[qi, :, 21] = top1_margin
            out[qi, :, 22] = ent
            out[qi, :, 23] = curr_vs_full

        # Combined full/curr logits
        out[qi, :, 5] = np.maximum(fl, cl).astype(np.float32)
        out[qi, :, 6] = np.minimum(fl, cl).astype(np.float32)
        out[qi, :, 7] = (0.65 * fl + 0.35 * cl).astype(np.float32)

        # Rank percentiles (full & curr)
        denom = max(k_c - 1, 1)
        ord_full_all = np.argsort(-fl, kind='stable')
        rk_f = np.empty(k_c, dtype=np.float32)
        rk_f[ord_full_all] = np.arange(k_c, dtype=np.float32)
        pct_f = 1.0 - rk_f / denom

        ord_curr_all = np.argsort(-cl, kind='stable')
        rk_c = np.empty(k_c, dtype=np.float32)
        rk_c[ord_curr_all] = np.arange(k_c, dtype=np.float32)
        pct_c = 1.0 - rk_c / denom

        out[qi, :, 8] = pct_c
        out[qi, :, 9] = 0.0 if is_t1 else (pct_f - pct_c)

        # 2) Document truncation & agreement calibration
        w_cnt = doc_word_counts[candidates[qi]].astype(np.float32)
        ch_cnt = doc_char_counts[candidates[qi]].astype(np.float32)
        out[qi, :, 10] = np.minimum(1.0, float(max_doc_words) / np.maximum(w_cnt, 1.0))
        out[qi, :, 11] = ((w_cnt > max_doc_words) | (ch_cnt > max_doc_chars)).astype(np.float32)
        out[qi, :, 12] = (fs * ret_minmax[qi]).astype(np.float32)

        # 3) Strictly Leave-One-Out Rerank-Weighted Semantic PRF & Cluster Centrality
        # Rank candidates by Rerank full_score (falling back to ret_minmax outside Top-40)
        rank_key = np.where(m, fs + 10.0, ret_minmax[qi])
        top_ord = np.argsort(-rank_key, kind='stable')
        top1_idx = int(top_ord[0])
        top2_idx = int(top_ord[min(1, k_c - 1)])
        top1_doc_vec_by_q[qi] = c_mat[top1_idx]

        # Pairwise cosine sim matrix against top-10 anchors: (K, M)
        k10 = min(10, k_c)
        top10_pos = top_ord[:k10]
        top10_vecs = c_mat[top10_pos]  # (k10, D)
        sim_to_top10 = c_mat @ top10_vecs.T  # (K, k10)

        # Feature 13: rr_prf_top1_sim (LOO: #1 compares to #2)
        prf1 = sim_to_top10[:, 0].copy()
        if k10 >= 2:
            prf1[top1_idx] = float(sim_to_top10[top1_idx, 1])
        out[qi, :, 13] = prf1.astype(np.float32)

        # Weights for Top-3 / Top-5 LOO centroids (Rerank probs floored at 0.05)
        w_top10 = np.maximum(fs[top10_pos], 0.05).astype(np.float32)

        for feat_col, top_m in ((14, min(3, k10)), (15, min(5, k10))):
            if top_m < 2:
                continue
            pos_m = top10_pos[:top_m]
            w_m = w_top10[:top_m]
            vecs_m = top10_vecs[:top_m]  # (top_m, D)
            # Full weighted sum vector
            sum_v = (w_m[:, None] * vecs_m).sum(axis=0)  # (D,)
            full_norm = float(np.linalg.norm(sum_v))
            if full_norm > 1e-12:
                centroid_all = (sum_v / full_norm).astype(np.float32)
                sims = c_mat @ centroid_all
            else:
                sims = np.zeros(k_c, dtype=np.float32)
            # Strictly LOO for the `top_m` anchor docs themselves
            for j_local in range(top_m):
                ci = int(pos_m[j_local])
                loo_v = sum_v - w_m[j_local] * vecs_m[j_local]
                loo_norm = float(np.linalg.norm(loo_v))
                if loo_norm > 1e-12:
                    sims[ci] = float(np.dot(c_mat[ci], loo_v / loo_norm))
                else:
                    sims[ci] = 0.0
            out[qi, :, feat_col] = sims.astype(np.float32)

        # Feature 16: cand_top10_cluster_sim (mean cosine sim to Top-10 docs, strictly LOO)
        if k10 >= 2:
            row_sum = sim_to_top10.sum(axis=1)
            mean_sim = row_sum / float(k10)
            for j_local, ci in enumerate(top10_pos.tolist()):
                mean_sim[ci] = (row_sum[ci] - sim_to_top10[ci, j_local]) / float(k10 - 1)
            out[qi, :, 16] = mean_sim.astype(np.float32)

    # 4) Strictly Causal Cross-Turn Evidence Similarity & Persistence (sorted by integer depth)
    conv_groups = defaultdict(list)
    for qi, row in enumerate(rows):
        conv_groups[str(row['conversation'])].append((int(row['depth']), qi))

    for conv_id, turns in conv_groups.items():
        turns.sort(key=lambda x: x[0])
        prev_top1_vecs = []
        appear_counts = defaultdict(int)

        for step_idx, (depth_val, qi) in enumerate(turns):
            c_ids = candidates[qi].tolist()
            if step_idx > 0 and depth_val > 0 and prev_top1_vecs:
                c_mat = cand_vecs_by_q[qi]  # (K, D)
                prev_mat = np.stack(prev_top1_vecs, axis=0)  # (T_prev, D)
                sims_prev = c_mat @ prev_mat.T  # (K, T_prev)
                out[qi, :, 17] = sims_prev[:, -1].astype(np.float32)
                out[qi, :, 18] = sims_prev.max(axis=1).astype(np.float32)
                n_prev = float(step_idx)
                for ci, cid in enumerate(c_ids):
                    out[qi, ci, 19] = appear_counts.get(int(cid), 0) / n_prev

            prev_top1_vecs.append(top1_doc_vec_by_q[qi])
            for cid in c_ids:
                appear_counts[int(cid)] += 1

    if not np.isfinite(out).all():
        raise ValueError('Non-finite values in v4_rich features!')
    return out


def build_v4_rich(
    root: Path,
    full_index_dir: Path,
    data_dir: Path = None,
    domains: list = None,
    splits: list = ('train', 'dev'),
    rerank_tag: str = 'q37_rerank_top40',
    ret_tag: str = 'v4_ret',
):
    mlp_dir = root / 'mlp_data'
    resolved_data = resolve_data_dir(mlp_dir, data_dir)
    out_root = root / 'extra_features/v4_rich'
    out_root.mkdir(parents=True, exist_ok=True)
    C.dump(out_root / 'meta.json', {
        'tag': 'v4_rich',
        'source_rerank_tag': rerank_tag,
        'source_ret_tag': ret_tag,
        'causal': True,
        'loo_prf': True,
        **V4_RICH_SCHEMA,
    })

    for dom in (domains or C.config()['domains']):
        t0 = time.perf_counter()
        dom_out = out_root / dom
        dom_out.mkdir(parents=True, exist_ok=True)

        # Load word & char counts from documents.jsonl
        doc_ids = json.loads((mlp_dir / dom / 'document_ids.json').read_text(encoding='utf-8'))
        word_counts = np.zeros(len(doc_ids), dtype=np.int32)
        char_counts = np.zeros(len(doc_ids), dtype=np.int32)
        with (resolved_data / dom / 'documents.jsonl').open(encoding='utf-8') as fh:
            for i, line in enumerate(fh):
                r = json.loads(line)
                txt = (r.get('content') or '').strip()
                word_counts[i] = len(txt.split())
                char_counts[i] = len(txt)

        # Load full-corpus Qwen3.7 embeddings
        with np.load(full_index_dir / dom / 'full_docs.npz') as fd:
            assert fd['doc_ids'].tolist() == doc_ids, f'{dom}: full_docs doc_ids mismatch'
            chunk_offsets = fd['chunk_offsets'].copy()
            chunk_vectors = fd['chunk_vectors'].copy()

        for sp in splits:
            rows = json.loads((mlp_dir / dom / f'{sp}.rows.json').read_text(encoding='utf-8'))
            topics = [r['topic'] for r in rows]
            with np.load(mlp_dir / dom / f'{sp}.npz') as base_npz:
                candidates = base_npz['candidates'].copy()
                depths = base_npz['depths'].copy()
            cand_hash = compute_candidates_hash(candidates)

            with np.load(root / 'extra_features' / rerank_tag / dom / f'{sp}.npz') as rr_npz:
                assert rr_npz['topics'].tolist() == topics
                assert str(rr_npz['candidates_hash']) == cand_hash
                rr_feats = rr_npz['features'].copy()

            with np.load(root / 'extra_features' / ret_tag / dom / f'{sp}.npz') as ret_npz:
                assert ret_npz['topics'].tolist() == topics
                assert str(ret_npz['candidates_hash']) == cand_hash
                ret_minmax = ret_npz['features'][:, :, 1].copy()

            rich = compute_v4_rich_features(
                rows=rows,
                candidates=candidates,
                depths=depths,
                rr_feats=rr_feats,
                ret_minmax=ret_minmax,
                doc_word_counts=word_counts,
                doc_char_counts=char_counts,
                chunk_offsets=chunk_offsets,
                chunk_vectors=chunk_vectors,
            )
            _atomic_savez(
                dom_out / f'{sp}.npz',
                features=rich,
                topics=np.asarray(topics, dtype=str),
                candidates_hash=np.asarray(cand_hash),
            )
        print(f'[v4_rich:{dom:18s}] built ({len(doc_ids):6d} docs) in {time.perf_counter()-t0:.2f}s', flush=True)
    print(f'[done] v4_rich saved to {out_root}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=C.REPO / 'runs/mlp-v4-hybrid')
    p.add_argument(
        '--full-index-dir',
        type=Path,
        default=C.REPO / 'runs/mlp-v2/full_corpus_emb/q37_emb_flash/index',
    )
    p.add_argument('--data-dir', type=Path, default=None)
    p.add_argument('--domains', nargs='+', default=None)
    p.add_argument('--splits', nargs='+', choices=['train', 'dev'], default=['train', 'dev'])
    args = p.parse_args()
    build_v4_rich(
        root=args.root,
        full_index_dir=args.full_index_dir,
        data_dir=args.data_dir,
        domains=args.domains,
        splits=args.splits,
    )


if __name__ == '__main__':
    main()
