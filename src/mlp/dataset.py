"""Feature normalization (Query-wise / Global) and query-level dataset for src/mlp/."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hashlib
import json
import math
import numpy as np

from common.base import DATA as DEFAULT_DATA_DIR, read_run, run_path
from mlp.prepare import FEATURE_GROUPS, FEATURE_NAMES, SCORE_GAP_FEATURES, TURN_LEVEL_FEATURES

BASE_HISTORY_ONLY_CROSS_FEATURES = frozenset({
    'cover_product',
    'bm25_q_minus_h',
    'history_only_signal',
    'joint_maxp_cover',
    'qh_cross_prox',
    'sem_q_minus_h',
})


def compute_candidates_hash(candidates: np.ndarray) -> str:
    """Deterministic SHA256 fingerprint of a (N, K) candidate index matrix."""
    arr = np.ascontiguousarray(candidates, dtype=np.int64)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def load_extra_feature_meta(root: Path, extra_features: list = None) -> dict:
    """Load and merge Sidecar meta.json schemas from `<root>/extra_features/<tag>/`."""
    tags = list(extra_features or [])
    extra_names = []
    branch_map = {}
    turn_level = set(TURN_LEVEL_FEATURES)
    score_gap = set(SCORE_GAP_FEATURES)
    history_only_cross = set(BASE_HISTORY_ONLY_CROSS_FEATURES)
    seen = set(FEATURE_NAMES)

    for tag in tags:
        meta_path = Path(root) / 'extra_features' / tag / 'meta.json'
        if not meta_path.exists():
            raise FileNotFoundError(f'Extra feature meta.json not found: {meta_path}')
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        names = list(meta['feature_names'])
        for n in names:
            if n in seen:
                raise ValueError(f'Duplicate extra feature name `{n}` in sidecar tag `{tag}`')
            seen.add(n)
        extra_names.extend(names)
        branch_map.update(meta.get('branch_map') or {})
        turn_level.update(meta.get('turn_level_features') or [])
        score_gap.update(meta.get('score_gap_features') or [])
        history_only_cross.update(meta.get('history_only_cross_features') or [])

    return {
        'tags': tags,
        'extra_names': extra_names,
        'all_names': list(FEATURE_NAMES) + extra_names,
        'branch_map': branch_map,
        'turn_level_features': frozenset(turn_level),
        'score_gap_features': frozenset(score_gap),
        'history_only_cross_features': frozenset(history_only_cross),
    }

NAME_TO_IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}

V1_INDICES = list(range(28))
MAXP_INDICES = [NAME_TO_IDX[n] for n in FEATURE_GROUPS['maxp']]
PROX_INDICES = [NAME_TO_IDX[n] for n in FEATURE_GROUPS['proximity']]
SEM_INDICES = [NAME_TO_IDX[n] for n in FEATURE_GROUPS['semantic']]

FEATURE_SETS = {
    # v1 baseline (original 28 features)
    'v1_dual': V1_INDICES,
    'v1_concat': [NAME_TO_IDX[n] for n in FEATURE_GROUPS['v1_concat']],
    # Controlled concat baselines (v2 pure lexical vs v2 + semantic)
    'concat': [NAME_TO_IDX[n] for n in FEATURE_GROUPS['concat']],
    'concat_sem': [NAME_TO_IDX[n] for n in FEATURE_GROUPS['concat_sem']],
    # Step-by-step feature ablations on top of v1_dual
    'dual_maxp': V1_INDICES + MAXP_INDICES,
    'dual_prox': V1_INDICES + PROX_INDICES,
    'dual_lex': V1_INDICES + MAXP_INDICES + PROX_INDICES,
    'dual_sem_only': V1_INDICES + SEM_INDICES,
    # Full v2 dual features (v1 + #4 MaxP + #5 Bigram/Prox + #7 Semantic)
    'dual': list(range(len(FEATURE_NAMES))),
    # History-range ablations (pure lexical)
    'no_history': [NAME_TO_IDX[n] for n in (
        [
            'current_bm25_raw', 'current_bm25_ratio', 'current_cover',
            'current_idf_cover', 'current_precision', 'current_identifier_cover',
            'current_maxp_idf_cover', 'current_bigram_cover', 'current_min_span_prox',
            'inverse_rank', 'log_rank', 'log_doc_length', 'query_len_log', 'has_pronoun',
        ]
    )],
    'last_turn': [NAME_TO_IDX[n] for n in (
        [
            'current_bm25_raw', 'current_bm25_ratio', 'current_cover',
            'current_idf_cover', 'current_precision', 'current_identifier_cover',
            'current_maxp_idf_cover', 'current_bigram_cover', 'current_min_span_prox',
            'last_turn_bm25_raw', 'last_turn_cover',
            'inverse_rank', 'log_rank', 'log_doc_length', 'depth_norm', 'query_len_log', 'has_pronoun',
        ]
    )],
}


def query_wise_anchor(bm25_raw: np.ndarray) -> np.ndarray:
    """Compute per-query Z-scored BM25 anchor (N, K), preserving exact within-query order."""
    x = np.asarray(bm25_raw, dtype=np.float32)
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    safe_std = np.where(std < 1e-6, 1.0, std)
    out = (x - mean) / safe_std
    return np.where(std < 1e-6, 0.0, out).astype(np.float32)


def transform_features(
    raw_features: np.ndarray,
    selected_indices: list,
    norm: str = 'query',
    add_gap_to_max: bool = True,
    global_stats: tuple = None,
    feature_names: list = None,
    turn_level_features=None,
    score_gap_features=None,
):
    """Normalize (N, K, D_all) -> (N, K, D_out) with Query-wise or Global normalization."""
    all_names = FEATURE_NAMES if feature_names is None else feature_names
    turn_set = TURN_LEVEL_FEATURES if turn_level_features is None else turn_level_features
    gap_set = SCORE_GAP_FEATURES if score_gap_features is None else score_gap_features

    names = [all_names[i] for i in selected_indices]
    x = raw_features[:, :, selected_indices].astype(np.float32, copy=True)

    if norm == 'query':
        doc_cols = [j for j, n in enumerate(names) if n not in turn_set]
        out_parts = []
        normed = x.copy()
        if doc_cols:
            sub = x[:, :, doc_cols]
            mean = sub.mean(axis=1, keepdims=True)
            std = sub.std(axis=1, keepdims=True)
            safe_std = np.where(std < 1e-6, 1.0, std)
            z = np.where(std < 1e-6, 0.0, (sub - mean) / safe_std)
            normed[:, :, doc_cols] = z
        out_parts.append(normed)
        out_names = list(names)

        if add_gap_to_max:
            gap_cols = [j for j, n in enumerate(names) if n in gap_set]
            if gap_cols:
                sub = x[:, :, gap_cols]
                gap = sub - sub.max(axis=1, keepdims=True)
                gap_scaled = -np.log1p(np.maximum(-gap, 0.0))
                out_parts.append(gap_scaled.astype(np.float32))
                out_names += [f'{names[j]}_gap' for j in gap_cols]

        return np.concatenate(out_parts, axis=-1).astype(np.float32), out_names, None

    if norm == 'global':
        if global_stats is None:
            flat = x.reshape(-1, x.shape[-1])
            mean = flat.mean(axis=0, dtype=np.float64).astype(np.float32)
            std = flat.std(axis=0, dtype=np.float64).astype(np.float32)
            std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
            global_stats = (mean, std)
        mean, std = global_stats
        normed = (x - mean[None, None, :]) / std[None, None, :]
        return normed.astype(np.float32), names, global_stats

    if norm == 'none':
        return x, names, None

    raise ValueError(f'Unknown norm mode: {norm}')


def branch_slices(transformed_names: list, extra_meta: dict = None) -> dict:
    """Return index lists for GatedDualMLP branches given transformed feature names."""
    q_base = set(FEATURE_GROUPS['current'])
    h_base = set(FEATURE_GROUPS['history'])
    ctx_base = set(FEATURE_GROUPS['context']) | {'has_history', 'b0_b1_top10_overlap'}
    hist_cross_set = set(BASE_HISTORY_ONLY_CROSS_FEATURES)
    if extra_meta:
        for fname, br in (extra_meta.get('branch_map') or {}).items():
            if br == 'current':
                q_base.add(fname)
            elif br == 'history':
                h_base.add(fname)
            elif br == 'context':
                ctx_base.add(fname)
        hist_cross_set.update(extra_meta.get('history_only_cross_features') or [])

    q_idx, h_idx, ctx_idx, cross_idx = [], [], [], []
    cross_hist_local = []
    has_history_idx = None
    for i, name in enumerate(transformed_names):
        base_name = name[:-4] if name.endswith('_gap') else name
        if base_name in q_base:
            q_idx.append(i)
        elif base_name in h_base:
            h_idx.append(i)
        elif base_name in ctx_base:
            ctx_idx.append(i)
            if name == 'has_history' or (name == 'depth_norm' and has_history_idx is None):
                has_history_idx = i
        else:
            if base_name in hist_cross_set:
                cross_hist_local.append(len(cross_idx))
            cross_idx.append(i)
    return {
        'q': q_idx,
        'h': h_idx,
        'ctx': ctx_idx,
        'cross': cross_idx,
        'cross_hist_local': cross_hist_local,
        'has_history': has_history_idx,
    }


def _compute_b0_b1_overlap(root: Path, domain: str, npz_split: str, rows: list) -> np.ndarray:
    """Compute top-10 overlap between b0 (current-only) and b1 (full-history) BM25 runs."""
    b0_path = run_path(root, domain, npz_split, 'b0')
    b1_path = run_path(root, domain, npz_split, 'b1')
    if not (b0_path.exists() and b1_path.exists()):
        return np.asarray([1.0 if r['depth'] == 0 else 0.5 for r in rows], dtype=np.float32)
    b0 = read_run(b0_path, raw=False)
    b1 = read_run(b1_path, raw=False)
    overlaps = []
    for r in rows:
        q = r['topic']
        if q in b0 and q in b1:
            t0 = {d for d, _ in b0[q][:10]}
            t1 = {d for d, _ in b1[q][:10]}
            overlaps.append(len(t0 & t1) / 10.0)
        else:
            overlaps.append(1.0 if r['depth'] == 0 else 0.5)
    return np.asarray(overlaps, dtype=np.float32)


def conversation_fold_mask(rows: list, fold_idx: int, n_folds: int = 5, fold_seed: int = 42) -> np.ndarray:
    """Return boolean mask selecting validation rows for fold_idx using conversation-level K-fold."""
    assert 0 <= fold_idx < n_folds, f'Invalid fold_idx={fold_idx} for n_folds={n_folds}'
    conv_ids = sorted({str(r['conversation']) for r in rows})
    shuffled = conv_ids.copy()
    np.random.default_rng(fold_seed).shuffle(shuffled)
    held = {cid for i, cid in enumerate(shuffled) if (i % n_folds) == fold_idx}
    return np.asarray([str(r['conversation']) in held for r in rows], dtype=bool)


def _compute_exact_train_ideal_dcg10(root: Path, domain: str, rows: list, doc_ids: list):
    """Compute exact full-qrels linear-gain IDCG@10 for train rows (matching audit.py).

    Only ever called on train-derived splits when ideal_dcg10 is absent from cached train.npz.
    Returns None if qrels_train.txt cannot be found (e.g., synthetic cache).
    """
    data_dir = DEFAULT_DATA_DIR
    schema_path = root / 'mlp_data' / 'schema.json'
    if schema_path.exists():
        try:
            schema = json.loads(schema_path.read_text(encoding='utf-8'))
            if schema.get('data_dir'):
                cand_dir = Path(schema['data_dir'])
                if (cand_dir / domain / 'qrels_train.txt').exists():
                    data_dir = cand_dir
        except Exception:
            pass

    qrels_path = data_dir / domain / 'qrels_train.txt'
    if not qrels_path.exists():
        return None

    valid_ids = set(doc_ids)
    gold = {}
    for line in qrels_path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        topic, _, doc, rel = line.split()
        if doc in valid_ids:
            gold.setdefault(topic, {})[doc] = int(rel)

    ideals = []
    for r in rows:
        q_gold = gold.get(r['topic'])
        if not q_gold:
            return None
        top_rels = sorted(q_gold.values(), reverse=True)[:10]
        idcg = sum(max(rel, 0) / math.log2(i + 2) for i, rel in enumerate(top_rels))
        ideals.append(idcg)
    return np.asarray(ideals, dtype=np.float64)


def load_domain_bundle(
    root: Path,
    domain: str,
    split: str,
    fold_idx: int = None,
    n_folds: int = 5,
    fold_seed: int = 42,
    extra_features: list = None,
):
    """Load one domain's cached .npz, optional aligned Sidecar features, row metadata, and document_ids."""
    folder = root / 'mlp_data' / domain
    npz_split = 'train' if split in ('fit', 'valid', 'train') else 'dev'
    arrays = dict(np.load(folder / f'{npz_split}.npz'))
    rows = json.loads((folder / f'{npz_split}.rows.json').read_text(encoding='utf-8'))
    doc_ids = json.loads((folder / 'document_ids.json').read_text(encoding='utf-8'))

    if extra_features:
        expected_topics = [r['topic'] for r in rows]
        expected_cand_hash = compute_candidates_hash(arrays['candidates'])
        feat_parts = [arrays['features'].astype(np.float32, copy=False)]
        for tag in extra_features:
            ext_path = Path(root) / 'extra_features' / tag / domain / f'{npz_split}.npz'
            if not ext_path.exists():
                raise FileNotFoundError(f'Extra feature file missing: {ext_path}')
            ext = np.load(ext_path)
            assert 'labels' not in ext.files and 'ideal_dcg10' not in ext.files, (
                f'Leakage violation: labels found in sidecar {ext_path}'
            )
            assert ext['topics'].tolist() == expected_topics, (
                f'Topic order mismatch in sidecar {ext_path}'
            )
            assert str(ext['candidates_hash']) == expected_cand_hash, (
                f'Candidate matrix hash mismatch in sidecar {ext_path}'
            )
            ext_feats = ext['features'].astype(np.float32, copy=False)
            assert ext_feats.shape[:2] == arrays['features'].shape[:2], (
                f'Shape mismatch in sidecar {ext_path}: {ext_feats.shape} vs {arrays["features"].shape}'
            )
            assert np.isfinite(ext_feats).all(), f'Non-finite values in sidecar {ext_path}'
            feat_parts.append(ext_feats)
        arrays['features'] = np.concatenate(feat_parts, axis=-1).astype(np.float32)

    if npz_split == 'train' and 'ideal_dcg10' not in arrays:
        exact_idcg = _compute_exact_train_ideal_dcg10(root, domain, rows, doc_ids)
        if exact_idcg is not None:
            arrays['ideal_dcg10'] = exact_idcg

    b0_b1_overlap = _compute_b0_b1_overlap(root, domain, npz_split, rows)

    if split in ('fit', 'valid'):
        if fold_idx is not None:
            val_mask = conversation_fold_mask(rows, fold_idx=fold_idx, n_folds=n_folds, fold_seed=fold_seed)
        else:
            val_mask = arrays['is_valid']
        mask = (~val_mask) if split == 'fit' else val_mask
        for key in ('features', 'bm25_raw', 'candidates', 'depths', 'labels', 'is_valid', 'ideal_dcg10'):
            if key in arrays:
                arrays[key] = arrays[key][mask]
        rows = [r for r, keep in zip(rows, mask) if keep]
        b0_b1_overlap = b0_b1_overlap[mask]

    arrays['b0_b1_top10_overlap'] = b0_b1_overlap
    return {'domain': domain, 'arrays': arrays, 'rows': rows, 'doc_ids': doc_ids}


def load_split_dataset(
    root: Path,
    domains: list,
    split: str,
    feature_set: str = 'dual',
    norm: str = 'query',
    add_gap_to_max: bool = True,
    global_stats: tuple = None,
    add_gate_context: bool = False,
    fold_idx: int = None,
    n_folds: int = 5,
    fold_seed: int = 42,
    extra_features: list = None,
):
    """Load and normalize multiple domains for a split ('fit', 'valid', 'train', 'dev')."""
    extra_tags = list(extra_features or [])
    extra_meta = load_extra_feature_meta(root, extra_tags)
    base_selected = list(FEATURE_SETS[feature_set])
    extra_selected = list(range(len(FEATURE_NAMES), len(extra_meta['all_names'])))
    selected = base_selected + extra_selected

    bundles = [
        load_domain_bundle(
            root, d, split, fold_idx=fold_idx, n_folds=n_folds, fold_seed=fold_seed,
            extra_features=extra_tags,
        )
        for d in domains
    ]

    if norm == 'global' and global_stats is None:
        all_raw = np.concatenate([b['arrays']['features'][:, :, selected] for b in bundles], axis=0)
        flat = all_raw.reshape(-1, all_raw.shape[-1])
        mean = flat.mean(axis=0, dtype=np.float64).astype(np.float32)
        std = flat.std(axis=0, dtype=np.float64).astype(np.float32)
        std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        global_stats = (mean, std)

    out_names = None
    for b in bundles:
        x_norm, names, _ = transform_features(
            b['arrays']['features'],
            selected_indices=selected,
            norm=norm,
            add_gap_to_max=add_gap_to_max,
            global_stats=global_stats,
            feature_names=extra_meta['all_names'],
            turn_level_features=extra_meta['turn_level_features'],
            score_gap_features=extra_meta['score_gap_features'],
        )
        if add_gate_context:
            n_q, k_c, _ = x_norm.shape
            has_hist = (b['arrays']['depths'] > 0).astype(np.float32)[:, None, None]
            has_hist = np.broadcast_to(has_hist, (n_q, k_c, 1))
            ov = b['arrays']['b0_b1_top10_overlap'].astype(np.float32)[:, None, None]
            ov = np.broadcast_to(ov, (n_q, k_c, 1))
            x_norm = np.concatenate([x_norm, has_hist, ov], axis=-1).astype(np.float32)
            names = list(names) + ['has_history', 'b0_b1_top10_overlap']
        out_names = names
        b['x'] = x_norm
        b['anchor'] = query_wise_anchor(b['arrays']['bm25_raw'])
        b['labels'] = b['arrays'].get('labels')
        b['ideal_dcg10'] = b['arrays'].get('ideal_dcg10')

    return {
        'bundles': bundles,
        'feature_names': out_names,
        'global_stats': global_stats,
        'extra_meta': extra_meta,
    }
