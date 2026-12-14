"""Feature normalization (Query-wise / Global) and query-level dataset for src/mlp/."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import numpy as np

from mlp.prepare import FEATURE_GROUPS, FEATURE_NAMES, SCORE_GAP_FEATURES, TURN_LEVEL_FEATURES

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
):
    """Normalize (N, K, D_all) -> (N, K, D_out) with Query-wise or Global normalization."""
    names = [FEATURE_NAMES[i] for i in selected_indices]
    x = raw_features[:, :, selected_indices].astype(np.float32, copy=True)

    if norm == 'query':
        doc_cols = [j for j, n in enumerate(names) if n not in TURN_LEVEL_FEATURES]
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
            gap_cols = [j for j, n in enumerate(names) if n in SCORE_GAP_FEATURES]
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


def branch_slices(transformed_names: list) -> dict:
    """Return index lists for GatedDualMLP branches given transformed feature names."""
    q_base = set(FEATURE_GROUPS['current'])
    h_base = set(FEATURE_GROUPS['history'])
    ctx_base = set(FEATURE_GROUPS['context'])
    q_idx, h_idx, ctx_idx, cross_idx = [], [], [], []
    for i, name in enumerate(transformed_names):
        base_name = name[:-4] if name.endswith('_gap') else name
        if base_name in q_base:
            q_idx.append(i)
        elif base_name in h_base:
            h_idx.append(i)
        elif base_name in ctx_base:
            ctx_idx.append(i)
        else:
            cross_idx.append(i)
    return {'q': q_idx, 'h': h_idx, 'ctx': ctx_idx, 'cross': cross_idx}


def load_domain_bundle(root: Path, domain: str, split: str):
    """Load one domain's cached .npz, row metadata, and document_ids."""
    folder = root / 'mlp_data' / domain
    npz_split = 'train' if split in ('fit', 'valid', 'train') else 'dev'
    arrays = dict(np.load(folder / f'{npz_split}.npz'))
    rows = json.loads((folder / f'{npz_split}.rows.json').read_text(encoding='utf-8'))
    doc_ids = json.loads((folder / 'document_ids.json').read_text(encoding='utf-8'))

    if split in ('fit', 'valid'):
        mask = (~arrays['is_valid']) if split == 'fit' else arrays['is_valid']
        for key in ('features', 'bm25_raw', 'candidates', 'depths', 'labels', 'is_valid'):
            if key in arrays:
                arrays[key] = arrays[key][mask]
        rows = [r for r, keep in zip(rows, mask) if keep]

    return {'domain': domain, 'arrays': arrays, 'rows': rows, 'doc_ids': doc_ids}


def load_split_dataset(
    root: Path,
    domains: list,
    split: str,
    feature_set: str = 'dual',
    norm: str = 'query',
    add_gap_to_max: bool = True,
    global_stats: tuple = None,
):
    """Load and normalize multiple domains for a split ('fit', 'valid', 'train', 'dev')."""
    selected = FEATURE_SETS[feature_set]
    bundles = [load_domain_bundle(root, d, split) for d in domains]

    if norm == 'global' and global_stats is None:
        all_raw = np.concatenate([b['arrays']['features'][:, :, selected] for b in bundles], axis=0)
        flat = all_raw.reshape(-1, all_raw.shape[-1])
        mean = flat.mean(axis=0, dtype=np.float64).astype(np.float32)
        std = flat.std(axis=0, dtype=np.float64).astype(np.float32)
        std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        global_stats = (mean, std)

    out_names = None
    for b in bundles:
        x_norm, out_names, _ = transform_features(
            b['arrays']['features'],
            selected_indices=selected,
            norm=norm,
            add_gap_to_max=add_gap_to_max,
            global_stats=global_stats,
        )
        b['x'] = x_norm
        b['anchor'] = query_wise_anchor(b['arrays']['bm25_raw'])
        b['labels'] = b['arrays'].get('labels')

    return {
        'bundles': bundles,
        'feature_names': out_names,
        'global_stats': global_stats,
    }
