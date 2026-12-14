"""Feature normalization (Query-wise / Global) and query-level dataset for src/mlp/."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import numpy as np

from mlp.prepare import FEATURE_GROUPS, FEATURE_NAMES, SCORE_GAP_FEATURES, TURN_LEVEL_FEATURES

NAME_TO_IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}

FEATURE_SETS = {
    # Pure full-query concatenation baseline (no separate q vs h features)
    'concat': [NAME_TO_IDX[n] for n in FEATURE_GROUPS['concat']],
    # Current query only + doc stats (history-range ablation: no history)
    'no_history': [NAME_TO_IDX[n] for n in (
        FEATURE_GROUPS['current'] + ['inverse_rank', 'log_rank', 'log_doc_length', 'query_len_log', 'has_pronoun']
    )],
    # Current query + last turn only (history-range ablation: last 1 turn)
    'last_turn': [NAME_TO_IDX[n] for n in (
        FEATURE_GROUPS['current']
        + FEATURE_GROUPS['last_turn_only']
        + ['inverse_rank', 'log_rank', 'log_doc_length', 'depth_norm', 'query_len_log', 'has_pronoun']
    )],
    # Full dual-branch features (current + history + cross + context)
    'dual': list(range(len(FEATURE_NAMES))),
}


def query_wise_anchor(bm25_raw: np.ndarray) -> np.ndarray:
    """Compute per-query Z-scored BM25 anchor (N, K), preserving exact within-query order."""
    x = np.asarray(bm25_raw, dtype=np.float32)
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    safe_std = np.where(std < 1e-6, 1.0, std)
    out = (x - mean) / safe_std
    # If all scores in a query are identical, anchor is exactly 0.
    return np.where(std < 1e-6, 0.0, out).astype(np.float32)


def transform_features(
    raw_features: np.ndarray,
    selected_indices: list,
    norm: str = 'query',
    add_gap_to_max: bool = True,
    global_stats: tuple = None,
):
    """Normalize (N, K, D_all) -> (N, K, D_out) with Query-wise or Global normalization.

    Key safety rules:
    1. Constant columns within a query (e.g., history features at turn 0) never divide by zero.
    2. Turn-level context features (depth_norm, query_len_log, has_pronoun, qh_overlap) are
       NOT centered per query, because they are constant across all K candidates of a query.
    3. When add_gap_to_max=True and norm='query', appends `x - max_k(x)` for score/overlap
       columns so the model sees both relative rank standing (z-score) and gap to #1.
    """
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
                # Scale gap gently with log1p(|gap|) sign-preserving to keep gradients well-behaved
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

    # Fit global stats across all loaded domains if requested and not supplied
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
