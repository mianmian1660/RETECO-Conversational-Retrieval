#!/usr/bin/env python3
"""Build strictly causal v3 multi-turn Sidecar feature packs for src/mlp/.

Generates two decoupled, zero-leakage Sidecar packs under `<root>/extra_features/`:
  1. `v3_local/` (18 dims, 100% local / open-source, zero Bailian dependency):
     - Causal cross-turn document memory (Session Carryover over turns 0..t-1:
       B1 reciprocal ranks, B1 Z-score, T1 anchor rank, Top-10 history fraction,
       exponentially decayed cumulative RR, and cached BGE semantic scores).
     - Q:/A: history lexical decomposition (user history, assistant history,
       last assistant turn, first question Q1) + novel current-turn focus terms
       (`q_terms - h_terms` full & sliding-window MaxP IDF coverage).
     - `b1_last1` score / reciprocal rank + within-query rank percentiles.
  2. `v3_q37_session/` (10 dims, built only when `q37_emb_flash` and `q37_rerank_top40`
     exist under `<root>/extra_features/`):
     - Strictly causal cross-turn memory over prior turns' Qwen3.7 Embedding
       similarities and Qwen3.7 Top-40 Rerank scores/ranks, plus within-query
       percentile ranks.

Usage (from repo root):
    .venv-mlp/bin/python src/mlp/build_v3_local.py --root runs/mlp-v2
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

import common.base as C
from mlp.dataset import compute_candidates_hash
from mlp.extract_bailian_emb import (
    ASSISTANT_CONTENT_RE,
    _atomic_savez,
    _load_corpus_subset,
    _load_queries_by_topic,
    extract_assistant_history,
    extract_first_question,
    resolve_data_dir,
)
from mlp.prepare import (
    DocPassageCache,
    FEATURE_NAMES,
    USER_LINE_RE,
    extract_user_history,
)

FULL_SEM_IDX = FEATURE_NAMES.index('full_sem_sim')
CURR_BM25_IDX = FEATURE_NAMES.index('current_bm25_raw')

V3_LOCAL_SCHEMA = {
    'feature_names': [
        'sess_prev1_b1_rr',
        'sess_prev1_b1_z',
        'sess_t1_b1_rr',
        'sess_hist_top10_frac',
        'sess_hist_decay_rr',
        'sess_prev1_sem_sim',
        'sess_max_prev_sem_sim',
        'uhist_idf_cover',
        'ahist_idf_cover',
        'last_asst_idf_cover',
        'first_q_idf_cover',
        'novel_q_idf_cover',
        'novel_q_maxp_cover',
        'b1_last1_score',
        'b1_last1_rr',
        'full_bm25_rank_pct',
        'curr_bm25_rank_pct',
        'full_sem_rank_pct',
    ],
    'branch_map': {
        'sess_prev1_b1_rr': 'history',
        'sess_prev1_b1_z': 'history',
        'sess_t1_b1_rr': 'history',
        'sess_hist_top10_frac': 'history',
        'sess_hist_decay_rr': 'history',
        'sess_prev1_sem_sim': 'history',
        'sess_max_prev_sem_sim': 'history',
        'uhist_idf_cover': 'history',
        'ahist_idf_cover': 'history',
        'last_asst_idf_cover': 'history',
        'first_q_idf_cover': 'history',
        'novel_q_idf_cover': 'current',
        'novel_q_maxp_cover': 'current',
        'b1_last1_score': 'cross',
        'b1_last1_rr': 'cross',
        'full_bm25_rank_pct': 'cross',
        'curr_bm25_rank_pct': 'current',
        'full_sem_rank_pct': 'cross',
    },
    'turn_level_features': [],
    'score_gap_features': [
        'sess_hist_decay_rr',
        'b1_last1_score',
        'novel_q_idf_cover',
        'novel_q_maxp_cover',
    ],
    'history_only_cross_features': [],
}

V3_Q37_SESSION_SCHEMA = {
    'feature_names': [
        'sess_prev1_q37f_sim',
        'sess_max_prev_q37f_sim',
        'sess_t1_q37f_sim',
        'sess_prev1_q37r_score',
        'sess_max_prev_q37r_score',
        'sess_t1_q37r_score',
        'sess_hist_q37r_top5_frac',
        'sess_hist_q37r_decay_rr',
        'q37f_full_rank_pct',
        'q37r_full_rank_pct',
    ],
    'branch_map': {
        'sess_prev1_q37f_sim': 'history',
        'sess_max_prev_q37f_sim': 'history',
        'sess_t1_q37f_sim': 'history',
        'sess_prev1_q37r_score': 'history',
        'sess_max_prev_q37r_score': 'history',
        'sess_t1_q37r_score': 'history',
        'sess_hist_q37r_top5_frac': 'history',
        'sess_hist_q37r_decay_rr': 'history',
        'q37f_full_rank_pct': 'cross',
        'q37r_full_rank_pct': 'cross',
    },
    'turn_level_features': [],
    'score_gap_features': [
        'sess_prev1_q37r_score',
        'sess_max_prev_q37r_score',
        'sess_hist_q37r_decay_rr',
    ],
    'history_only_cross_features': [],
}


def extract_last_assistant(history: str) -> str:
    """Extract the most recent assistant answer (A:) from conversation_history."""
    text = (history or '').strip()
    if not text:
        return ''
    blocks = []
    cur = []
    collecting = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        m_asst = ASSISTANT_CONTENT_RE.match(stripped)
        if m_asst:
            if cur:
                blocks.append('\n'.join(cur).strip())
                cur = []
            collecting = True
            if m_asst.group(1).strip():
                cur.append(m_asst.group(1).strip())
            continue
        if USER_LINE_RE.match(stripped):
            if cur:
                blocks.append('\n'.join(cur).strip())
                cur = []
            collecting = False
            continue
        if collecting:
            cur.append(stripped)
    if cur:
        blocks.append('\n'.join(cur).strip())
    return blocks[-1] if blocks else ''


def _content_terms(text: str) -> set:
    if not text:
        return set()
    return {t for t in C.tokenize(text) if t not in C.STOP}


def _idf_cover(terms: set, doc_set: set, idf: dict) -> float:
    if not terms:
        return 0.0
    denom = sum(idf.get(t, 1.0) for t in terms)
    if denom <= 0.0:
        return 0.0
    return sum(idf.get(t, 1.0) for t in (terms & doc_set)) / denom


def _maxp_idf_cover(terms: set, windows: list, idf: dict) -> float:
    if not terms or not windows:
        return 0.0
    denom = sum(idf.get(t, 1.0) for t in terms)
    if denom <= 0.0:
        return 0.0
    best = 0.0
    for wset, _ in windows:
        hit = terms & wset
        if hit:
            val = sum(idf.get(t, 1.0) for t in hit) / denom
            if val > best:
                best = val
    return best


def within_query_rank_pct(scores: np.ndarray) -> np.ndarray:
    """Compute within-query percentile rank in [0, 1] (1.0 = highest score, 0.0 = lowest)."""
    arr = np.asarray(scores, dtype=np.float64)
    n_q, k = arr.shape
    out = np.zeros((n_q, k), dtype=np.float32)
    denom = max(k - 1, 1)
    for qi in range(n_q):
        if float(arr[qi].max() - arr[qi].min()) <= 1e-12:
            out[qi, :] = 0.5
            continue
        order = np.argsort(-arr[qi], kind='stable')
        ranks = np.empty(k, dtype=np.float32)
        ranks[order] = np.arange(k, dtype=np.float32)
        out[qi] = (denom - ranks) / float(denom)
    return out


def _group_conversations_by_depth(rows: list) -> dict:
    """Group row indices by conversation ID, strictly ordered by integer `depth` ascending."""
    by_conv = defaultdict(list)
    for qi, r in enumerate(rows):
        by_conv[str(r['conversation'])].append((int(r['depth']), qi))
    for cid in by_conv:
        by_conv[cid].sort(key=lambda x: x[0])
    return by_conv


def compute_local_session_carryover(
    rows: list,
    candidates: np.ndarray,
    bm25_raw: np.ndarray,
    full_sem_sim: np.ndarray,
    decay: float = 0.7,
) -> np.ndarray:
    """Compute 7 strictly causal local session carryover features (N, K, 7).

    For turn at position t in a conversation (strictly ordered by integer depth),
    ONLY turns strictly earlier (depth_k < depth_t) are read; T1 (t == 0) is exact 0.0.
    """
    n_q, k_c = candidates.shape
    out = np.zeros((n_q, k_c, 7), dtype=np.float32)
    by_conv = _group_conversations_by_depth(rows)

    # Precompute per-query Z-scored BM25
    b_mean = bm25_raw.mean(axis=1, keepdims=True)
    b_std = bm25_raw.std(axis=1, keepdims=True)
    b_z = np.where(b_std > 1e-6, (bm25_raw - b_mean) / np.where(b_std > 1e-6, b_std, 1.0), 0.0)

    for _, turns in by_conv.items():
        # Store per-prior-turn maps: doc_id_idx -> (rr, b1_z, in_top10, sem_sim)
        prior_maps = []
        for t_idx, (depth, qi) in enumerate(turns):
            cands = candidates[qi].tolist()
            if t_idx > 0 and prior_maps:
                prev_map = prior_maps[-1]
                t1_map = prior_maps[0]
                n_prev = len(prior_maps)
                for ci, doc_idx in enumerate(cands):
                    if doc_idx in prev_map:
                        out[qi, ci, 0] = prev_map[doc_idx][0]  # sess_prev1_b1_rr
                        out[qi, ci, 1] = prev_map[doc_idx][1]  # sess_prev1_b1_z
                        out[qi, ci, 5] = prev_map[doc_idx][3]  # sess_prev1_sem_sim
                    if doc_idx in t1_map:
                        out[qi, ci, 2] = t1_map[doc_idx][0]    # sess_t1_b1_rr

                    top10_hits = 0
                    decay_rr = 0.0
                    max_sem = 0.0
                    found_sem = False
                    for pk, pmap in enumerate(prior_maps):
                        entry = pmap.get(doc_idx)
                        if entry is not None:
                            rr, _, in10, sem = entry
                            if in10:
                                top10_hits += 1
                            age = (n_prev - 1) - pk
                            decay_rr += (decay ** age) * rr
                            if (not found_sem) or (sem > max_sem):
                                max_sem = sem
                                found_sem = True
                    out[qi, ci, 3] = float(top10_hits) / float(n_prev)
                    out[qi, ci, 4] = float(decay_rr)
                    out[qi, ci, 6] = float(max_sem) if found_sem else 0.0

            # Record current turn AFTER computing its features (strict causality!)
            order = np.argsort(-bm25_raw[qi], kind='stable')
            ranks = np.empty(k_c, dtype=np.int32)
            ranks[order] = np.arange(k_c, dtype=np.int32)
            cur_map = {}
            for ci, doc_idx in enumerate(cands):
                r = int(ranks[ci])
                cur_map[doc_idx] = (
                    1.0 / float(r + 1),
                    float(b_z[qi, ci]),
                    r < 10,
                    float(full_sem_sim[qi, ci]),
                )
            prior_maps.append(cur_map)

    return out


def compute_q37_session_features(
    rows: list,
    candidates: np.ndarray,
    q37f_full_maxp: np.ndarray,
    q37r_full_score: np.ndarray,
    q37r_in_top40: np.ndarray,
    decay: float = 0.7,
) -> np.ndarray:
    """Compute 10 strictly causal Qwen3.7 session carryover + rank-percentile features (N, K, 10)."""
    n_q, k_c = candidates.shape
    out = np.zeros((n_q, k_c, 10), dtype=np.float32)
    by_conv = _group_conversations_by_depth(rows)

    for _, turns in by_conv.items():
        prior_maps = []
        for t_idx, (_, qi) in enumerate(turns):
            cands = candidates[qi].tolist()
            if t_idx > 0 and prior_maps:
                prev_map = prior_maps[-1]
                t1_map = prior_maps[0]
                n_prev = len(prior_maps)
                for ci, doc_idx in enumerate(cands):
                    if doc_idx in prev_map:
                        out[qi, ci, 0] = prev_map[doc_idx][0]  # sess_prev1_q37f_sim
                        out[qi, ci, 3] = prev_map[doc_idx][1]  # sess_prev1_q37r_score
                    if doc_idx in t1_map:
                        out[qi, ci, 2] = t1_map[doc_idx][0]    # sess_t1_q37f_sim
                        out[qi, ci, 5] = t1_map[doc_idx][1]    # sess_t1_q37r_score

                    max_f = 0.0
                    found_f = False
                    max_r = 0.0
                    top5_hits = 0
                    decay_rr = 0.0
                    for pk, pmap in enumerate(prior_maps):
                        entry = pmap.get(doc_idx)
                        if entry is not None:
                            f_sim, r_sc, r_rr, in_top5 = entry
                            if (not found_f) or (f_sim > max_f):
                                max_f = f_sim
                                found_f = True
                            if r_sc > max_r:
                                max_r = r_sc
                            if in_top5:
                                top5_hits += 1
                            age = (n_prev - 1) - pk
                            decay_rr += (decay ** age) * r_rr
                    out[qi, ci, 1] = float(max_f) if found_f else 0.0
                    out[qi, ci, 4] = float(max_r)
                    out[qi, ci, 6] = float(top5_hits) / float(n_prev)
                    out[qi, ci, 7] = float(decay_rr)

            # Record current turn AFTER computing its features (strict causality!)
            # Rank only Top-40 reranked candidates for rerank RR & Top-5
            eff_r = np.where(q37r_in_top40[qi] > 0.5, q37r_full_score[qi], -1e9)
            r_order = np.argsort(-eff_r, kind='stable')
            r_ranks = np.empty(k_c, dtype=np.int32)
            r_ranks[r_order] = np.arange(k_c, dtype=np.int32)

            cur_map = {}
            for ci, doc_idx in enumerate(cands):
                in40 = bool(q37r_in_top40[qi, ci] > 0.5)
                r_sc = float(q37r_full_score[qi, ci]) if in40 else 0.0
                r_rk = int(r_ranks[ci])
                r_rr = (1.0 / float(r_rk + 1)) if in40 else 0.0
                cur_map[doc_idx] = (
                    float(q37f_full_maxp[qi, ci]),
                    r_sc,
                    r_rr,
                    in40 and (r_rk < 5),
                )
            prior_maps.append(cur_map)

    out[:, :, 8] = within_query_rank_pct(q37f_full_maxp)
    out[:, :, 9] = within_query_rank_pct(q37r_full_score)
    return out


def _load_b1_last1_lookup(root: Path, domain: str, split: str) -> dict:
    """Load precomputed b1_last1.scores.json -> {topic: {doc_id: (score, rr)}}."""
    path = C.run_path(root, domain, split, 'b1_last1').with_suffix('.scores.json')
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding='utf-8'))
    out = {}
    for topic, pairs in raw.items():
        dmap = {}
        for rank, (did, score) in enumerate(pairs):
            dmap[did] = (float(score), 1.0 / float(rank + 1))
        out[topic] = dmap
    return out


def build_v3_local_domain(
    root: Path,
    data_dir: Path,
    domain: str,
    splits: list,
    out_dir: Path,
) -> dict:
    t0 = time.perf_counter()
    src_dir = root / 'mlp_data' / domain
    doc_ids_all = json.loads((src_dir / 'document_ids.json').read_text(encoding='utf-8'))

    split_data = {}
    needed_corpus_idx = set()
    for sp in splits:
        npz = np.load(src_dir / f'{sp}.npz')
        rows = json.loads((src_dir / f'{sp}.rows.json').read_text(encoding='utf-8'))
        split_data[sp] = {'npz': npz, 'rows': rows}
        needed_corpus_idx.update(int(x) for x in np.unique(npz['candidates']).tolist())

    # Load only unique candidate documents for this domain and build passage cache + IDF
    sorted_idx = sorted(needed_corpus_idx)
    idx_to_local = {cid: i for i, cid in enumerate(sorted_idx)}
    needed_doc_ids = {doc_ids_all[cid] for cid in sorted_idx}
    doc_text_map = _load_corpus_subset(data_dir, domain, needed_doc_ids)

    local_tokens = [C.tokenize(doc_text_map[doc_ids_all[cid]]) for cid in sorted_idx]
    df = Counter(t for ts in local_tokens for t in set(ts))
    n_docs = max(len(local_tokens), 1)
    idf = {t: math.log((n_docs + 1.0) / (n + 1.0)) + 1.0 for t, n in df.items()}
    passage_cache = DocPassageCache(local_tokens, window_size=150, stride=75)

    dom_out = out_dir / domain
    dom_out.mkdir(parents=True, exist_ok=True)
    stats = {}

    for sp in splits:
        npz = split_data[sp]['npz']
        rows = split_data[sp]['rows']
        candidates = npz['candidates']
        bm25_raw = npz['bm25_raw']
        base_feats = npz['features']
        full_sem = base_feats[:, :, FULL_SEM_IDX]
        curr_bm25 = base_feats[:, :, CURR_BM25_IDX]
        n_q, k_c = candidates.shape

        # 0..6: Causal local session carryover
        sess = compute_local_session_carryover(rows, candidates, bm25_raw, full_sem)

        # 7..12: Q:/A: decomposition + novel focus terms
        raw_q_map = _load_queries_by_topic(data_dir, domain, sp)
        b1_last1_map = _load_b1_last1_lookup(root, domain, sp)

        lex_feats = np.zeros((n_q, k_c, 6), dtype=np.float32)
        last1_feats = np.zeros((n_q, k_c, 2), dtype=np.float32)

        for qi, r in enumerate(rows):
            topic = r['topic']
            raw_r = raw_q_map[topic]
            q_terms = _content_terms(raw_r['query'])
            hist = raw_r['history']
            h_terms = _content_terms(hist)
            novel_terms = (q_terms - h_terms) if hist else q_terms

            uhist_terms = _content_terms(extract_user_history(hist)) if hist else set()
            ahist_terms = _content_terms(extract_assistant_history(hist)) if hist else set()
            last_asst_terms = _content_terms(extract_last_assistant(hist)) if hist else set()
            first_q_terms = _content_terms(extract_first_question(hist)) if hist else set()

            l1_topic = b1_last1_map.get(topic, {})
            for ci, cid in enumerate(candidates[qi].tolist()):
                entry = passage_cache.get(idx_to_local[int(cid)])
                dset = entry['set']
                wins = entry['windows']
                if hist:
                    lex_feats[qi, ci, 0] = _idf_cover(uhist_terms, dset, idf)
                    lex_feats[qi, ci, 1] = _idf_cover(ahist_terms, dset, idf)
                    lex_feats[qi, ci, 2] = _idf_cover(last_asst_terms, dset, idf)
                    lex_feats[qi, ci, 3] = _idf_cover(first_q_terms, dset, idf)
                lex_feats[qi, ci, 4] = _idf_cover(novel_terms, dset, idf)
                lex_feats[qi, ci, 5] = _maxp_idf_cover(novel_terms, wins, idf)

                did = doc_ids_all[int(cid)]
                if did in l1_topic:
                    last1_feats[qi, ci, 0] = l1_topic[did][0]
                    last1_feats[qi, ci, 1] = l1_topic[did][1]

        # 15..17: Rank percentiles
        rp_full_bm25 = within_query_rank_pct(bm25_raw)[:, :, None]
        rp_curr_bm25 = within_query_rank_pct(curr_bm25)[:, :, None]
        rp_full_sem = within_query_rank_pct(full_sem)[:, :, None]

        feats = np.concatenate(
            [sess, lex_feats, last1_feats, rp_full_bm25, rp_curr_bm25, rp_full_sem],
            axis=-1,
        ).astype(np.float32)
        assert feats.shape == (n_q, k_c, len(V3_LOCAL_SCHEMA['feature_names']))
        assert np.isfinite(feats).all(), f'Non-finite v3_local features in {domain}/{sp}'

        _atomic_savez(
            dom_out / f'{sp}.npz',
            features=feats,
            topics=np.asarray([r['topic'] for r in rows]),
            candidates_hash=np.asarray(compute_candidates_hash(candidates)),
        )
        stats[sp] = {'queries': n_q, 'shape': list(feats.shape)}

    elapsed = round(time.perf_counter() - t0, 2)
    print(f'[v3_local:{domain}] built {len(sorted_idx)} unique docs in {elapsed:.1f}s', flush=True)
    return {'domain': domain, 'unique_docs': len(sorted_idx), 'elapsed_s': elapsed, 'splits': stats}


def build_v3_q37_session_domain(
    root: Path,
    domain: str,
    splits: list,
    emb_tag: str,
    rerank_tag: str,
    out_dir: Path,
) -> dict:
    t0 = time.perf_counter()
    src_dir = root / 'mlp_data' / domain
    emb_dir = root / 'extra_features' / emb_tag / domain
    rr_dir = root / 'extra_features' / rerank_tag / domain
    dom_out = out_dir / domain
    dom_out.mkdir(parents=True, exist_ok=True)
    stats = {}

    for sp in splits:
        npz = np.load(src_dir / f'{sp}.npz')
        rows = json.loads((src_dir / f'{sp}.rows.json').read_text(encoding='utf-8'))
        topics = [r['topic'] for r in rows]
        candidates = npz['candidates']
        cand_hash = compute_candidates_hash(candidates)

        emb = np.load(emb_dir / f'{sp}.npz')
        rr = np.load(rr_dir / f'{sp}.npz')
        assert emb['topics'].tolist() == topics and str(emb['candidates_hash']) == cand_hash
        assert rr['topics'].tolist() == topics and str(rr['candidates_hash']) == cand_hash

        q37f_full = emb['features'][:, :, 0]
        q37r_full = rr['features'][:, :, 0]
        q37r_in40 = rr['features'][:, :, 2]

        feats = compute_q37_session_features(
            rows=rows,
            candidates=candidates,
            q37f_full_maxp=q37f_full,
            q37r_full_score=q37r_full,
            q37r_in_top40=q37r_in40,
        )
        assert feats.shape == (len(rows), candidates.shape[1], len(V3_Q37_SESSION_SCHEMA['feature_names']))
        assert np.isfinite(feats).all()

        _atomic_savez(
            dom_out / f'{sp}.npz',
            features=feats,
            topics=np.asarray(topics),
            candidates_hash=np.asarray(cand_hash),
        )
        stats[sp] = {'queries': len(rows), 'shape': list(feats.shape)}

    elapsed = round(time.perf_counter() - t0, 2)
    print(f'[v3_q37_session:{domain}] built in {elapsed:.2f}s', flush=True)
    return {'domain': domain, 'elapsed_s': elapsed, 'splits': stats}


def main():
    p = argparse.ArgumentParser(description='Build v3_local and v3_q37_session causal Sidecar features.')
    p.add_argument('--root', type=Path, default=Path('runs/mlp-v2'))
    p.add_argument('--data-dir', type=Path, default=None)
    p.add_argument('--domains', nargs='+', default=None)
    p.add_argument('--splits', nargs='+', default=['train', 'dev'], choices=['train', 'dev'])
    p.add_argument('--emb-tag', default='q37_emb_flash')
    p.add_argument('--rerank-tag', default='q37_rerank_top40')
    p.add_argument('--skip-local', action='store_true')
    p.add_argument('--skip-q37-session', action='store_true')
    args = p.parse_args()

    domains = args.domains or C.config()['domains']
    data_dir = resolve_data_dir(args.root / 'mlp_data', args.data_dir)

    if not args.skip_local:
        local_out = args.root / 'extra_features' / 'v3_local'
        local_out.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        dom_stats = {}
        for dom in domains:
            dom_stats[dom] = build_v3_local_domain(args.root, data_dir, dom, args.splits, local_out)
        C.dump(local_out / 'meta.json', {
            'tag': 'v3_local',
            'splits': list(args.splits),
            'domains': list(domains),
            'elapsed_s': round(time.perf_counter() - t0, 2),
            'domain_stats': dom_stats,
            **V3_LOCAL_SCHEMA,
        })
        print(f'[done] v3_local saved to {local_out}', flush=True)

    if not args.skip_q37_session:
        emb_meta = args.root / 'extra_features' / args.emb_tag / 'meta.json'
        rr_meta = args.root / 'extra_features' / args.rerank_tag / 'meta.json'
        if emb_meta.exists() and rr_meta.exists():
            q37_out = args.root / 'extra_features' / 'v3_q37_session'
            q37_out.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            dom_stats = {}
            for dom in domains:
                dom_stats[dom] = build_v3_q37_session_domain(
                    args.root, dom, args.splits, args.emb_tag, args.rerank_tag, q37_out
                )
            C.dump(q37_out / 'meta.json', {
                'tag': 'v3_q37_session',
                'emb_tag': args.emb_tag,
                'rerank_tag': args.rerank_tag,
                'splits': list(args.splits),
                'domains': list(domains),
                'elapsed_s': round(time.perf_counter() - t0, 2),
                'domain_stats': dom_stats,
                **V3_Q37_SESSION_SCHEMA,
            })
            print(f'[done] v3_q37_session saved to {q37_out}', flush=True)
        else:
            print('[skip] v3_q37_session: emb or rerank meta.json not found', flush=True)


if __name__ == '__main__':
    main()
