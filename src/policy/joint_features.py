"""多源证据融合与历史感知重排：方法特征白名单、锚点源与统一特征加载。

做什么：
- 维护六组方法的显式特征白名单（方法 1 只有共享基础特征；方法 2 仅新增
  LightOn 五列；方法 3 新增条件长度先验与动态锚点门控输入；方法 4/5/6 再新增
  严格因果历史证据特征）；拒绝非白名单、云端/标签列与后续模块派生列；
- `load_method_features(root, split, domain, method_id, fold=None)` 读取并校验
  共享特征、LightOn 特征、折内先验、历史特征与门控输入，核对每份文件的
  query_hash / candidate_hash，按方法白名单拼接为 (N,150,F)，保留缺失 mask；
- 生成四源锚点 `anchor_sources/anchor_mask`（方法 1/2 只允许 bm25_full 源）。

关键约束：
- 方法 1 不加载 LightOn/先验/历史文件；方法 2 不加载先验/历史；方法 3 不加载历史；
- 缺文件、缺列、哈希不一致、形状不一致、有效掩码处非有限值均直接报错；
- 缺失值用 NaN + mask=False，禁止静默零填充；不读任何标签或在线资产。
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Mapping, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.joint import (  # noqa: E402
    FORBIDDEN_ONLINE_TOKENS,
    METHOD_IDS,
    config,
    fingerprint,
    read_json,
)
from policy.joint_history import (  # noqa: E402
    HISTORY_COLUMNS,
    HISTORY_GATE_COLUMNS,
    MEMORY_COLUMNS,
    load_history_bundle,
)
from policy.joint_prior import (  # noqa: E402
    COLUMNS as PRIOR_COLUMNS,
    load_domain_candidates,
    load_prior_feature,
)

# 基础特征固定列（至少包含这些名称；顺序固定；meta 可有额外基础列）。
BASE_FEATURE_COLUMNS = [
    'bm25_b1_raw', 'bm25_b1_ratio', 'bm25_b1_z',
    'current_bm25_raw', 'current_bm25_ratio', 'current_bm25_z',
    'history_bm25_raw', 'history_bm25_ratio',
    'last_turn_bm25_raw', 'last_turn_bm25_ratio',
    'full_cover', 'full_idf_cover', 'current_cover', 'current_idf_cover',
    'history_cover', 'history_idf_cover', 'last_turn_cover',
    'full_maxp_idf_cover', 'current_maxp_idf_cover', 'history_maxp_idf_cover',
    'full_bigram_cover', 'current_bigram_cover', 'history_bigram_cover',
    'full_min_span_prox', 'current_min_span_prox',
    'cover_product', 'bm25_q_minus_h', 'history_only_signal', 'qh_overlap',
    'bge_full_raw', 'bge_full_ratio', 'bge_full_z',
    'bge_current_raw', 'bge_current_ratio', 'bge_current_z',
    'bge_full_minus_current', 'bge_rank_inv_full', 'bge_rank_inv_current',
    'bge_best_chunk_index', 'bge_chunk_count', 'bge_doc_tokens_log',
    'bge_full_top100_flag', 'bge_in_extended_depth',
    'rrf_score', 'rrf_score_z', 'rrf_rank_inv', 'rrf_minmax_score',
    'rrf_b1_inv_rank', 'rrf_b0_inv_rank', 'rrf_bl_inv_rank',
    'rrf_df_inv_rank', 'rrf_dc_inv_rank',
    'multi_source_cnt', 'both_lex_dense', 'df_minus_b1_rank', 'lex_dense_agreement',
    'loo_center_cos',
    'depth_norm', 'query_len_log', 'has_pronoun',
]

LIGHTON_COLUMNS = [
    'lighton_raw_diff',
    'lighton_z',
    'lighton_rank_pct',
    'lighton_gap_max',
    'lighton_minus_bge_rank',
]

# 动态锚点门控的查询级输入（顺序固定，均来自共享 context）。
ANCHOR_GATE_COLUMNS = [
    'is_first_turn',
    'has_history',
    'history_len_log',
    'bge_full_gap_top1_top2',
    'rrf_gap_top1_top2',
    'bm25_b1_gap_top1_top10',
    'top10_overlap_bge_full_rrf',
    'top10_overlap_bge_full_bm25_b1',
    'top10_overlap_rrf_bm25_b1',
    'top10_overlap_bge_full_current',
]

ANCHOR_SOURCE_COLUMNS = ['bm25_b1_z', 'bge_full_z', 'rrf_score_z', 'lighton_z']
ANCHOR_SOURCE_NAMES = ['bm25_full', 'bge_full', 'hybrid_rrf', 'lighton']

METHOD_STAGE = {
    'hybrid_retrieval': 1,
    'full_pool_rerank': 2,
    'adaptive_prior': 3,
    'history_evidence': 4,
    'ndcg_gain': 4,
    'joint_rerank': 4,
}

_FORBIDDEN_ANY = (
    'dashscope', 'bailian', 'aliyun', 'aliyuncs', 'qwen3.7', 'cloud', 'remote_',
    'commercial', 'label', 'gold', 'qrel', 'ideal_dcg',
) + tuple(t.lower() for t in FORBIDDEN_ONLINE_TOKENS)


def _check_method(method_id: str) -> str:
    if method_id not in METHOD_IDS:
        raise ValueError(f'未知方法名: {method_id!r}')
    return method_id


def canonical_base_columns(base_columns: Optional[Sequence[str]] = None) -> list[str]:
    """校验并规范化基础特征列：必须含固定列且不含任何禁止来源。"""
    if base_columns is None:
        cols = list(BASE_FEATURE_COLUMNS)
    else:
        cols = [str(c) for c in base_columns]
    if len(cols) != len(set(cols)):
        raise ValueError('基础特征列存在重复')
    missing = [c for c in BASE_FEATURE_COLUMNS if c not in set(cols)]
    if missing:
        raise ValueError(f'基础特征缺少固定列: {missing}')
    for c in cols:
        low = c.lower()
        if any(tok in low for tok in _FORBIDDEN_ANY):
            raise ValueError(f'基础特征列命中禁止来源/标签标记: {c!r}')
        if low.startswith('lighton_') or low.startswith('prior_') or low.startswith('hist_'):
            raise ValueError(f'基础特征列不得含后续模块列: {c!r}')
    # 固定列按声明顺序在前，其余基础列按 meta 原顺序追加。
    extras = [c for c in cols if c not in set(BASE_FEATURE_COLUMNS)]
    return list(BASE_FEATURE_COLUMNS) + extras


def columns_for_method(method_id: str,
                       base_columns: Optional[Sequence[str]] = None) -> list[str]:
    _check_method(method_id)
    base = canonical_base_columns(base_columns)
    stage = METHOD_STAGE[method_id]
    cols = list(base)
    if stage >= 2:
        cols += list(LIGHTON_COLUMNS)
    if stage >= 3:
        cols += list(PRIOR_COLUMNS)
    if stage >= 4:
        cols += list(HISTORY_COLUMNS)
    return cols


def allowed_columns(method_id: str, cfg: Optional[dict] = None,
                    base_columns: Optional[Sequence[str]] = None) -> list[str]:
    """供编排层读取方法白名单列（cfg 参数仅为兼容统一调用签名）。"""
    return columns_for_method(method_id, base_columns)


def assert_columns(method_id: str, columns: Sequence[str],
                   base_columns: Optional[Sequence[str]] = None) -> None:
    """显式白名单校验；任何未知/禁止/越级列立即失败。"""
    _check_method(method_id)
    cols = [str(c) for c in columns]
    if len(cols) != len(set(cols)):
        raise ValueError('特征列存在重复')
    allowed = set(columns_for_method(method_id, base_columns))
    unknown = [c for c in cols if c not in allowed]
    if unknown:
        raise ValueError(f'方法 {method_id} 出现非白名单特征列: {unknown}')
    stage = METHOD_STAGE[method_id]
    lighton_set, prior_set, history_set = set(LIGHTON_COLUMNS), set(PRIOR_COLUMNS), set(HISTORY_COLUMNS)
    if stage < 2 and any(c in lighton_set for c in cols):
        raise ValueError(f'方法 {method_id} 不得使用 LightOn 特征列')
    if stage < 3 and any(c in prior_set for c in cols):
        raise ValueError(f'方法 {method_id} 不得使用先验特征列')
    if stage < 4 and any(c in history_set for c in cols):
        raise ValueError(f'方法 {method_id} 不得使用历史证据特征列')
    for c in cols:
        low = c.lower()
        if any(tok in low for tok in _FORBIDDEN_ANY):
            raise ValueError(f'特征列命中禁止来源/标签标记: {c!r} (method={method_id})')


# --------------------------------------------------------------------------- 读取工具

def _load_matrix_bundle(path: Path, value_keys: Sequence[str], mask_keys: Sequence[str],
                        required_cols: Optional[Sequence[str]] = None
                        ) -> tuple[np.ndarray, np.ndarray, dict, list[str]]:
    if not path.is_file():
        raise FileNotFoundError(f'缺少特征文件: {path}')
    meta_path = path.with_suffix('.meta.json')
    if not meta_path.is_file():
        raise FileNotFoundError(f'缺少特征元数据: {meta_path}')
    meta = read_json(meta_path)
    columns = meta.get('columns')
    if not isinstance(columns, list) or not columns:
        raise ValueError(f'{meta_path} 缺少 columns')
    columns = [str(c) for c in columns]
    if len(columns) != len(set(columns)):
        raise ValueError(f'{meta_path} columns 重复')
    if required_cols is not None:
        missing = [c for c in required_cols if c not in set(columns)]
        if missing:
            raise ValueError(f'{meta_path} 缺少必需特征列: {missing}')
    data = np.load(path)
    value_key = next((k for k in value_keys if k in data.files), None)
    mask_key = next((k for k in mask_keys if k in data.files), None)
    if value_key is None:
        raise ValueError(f'{path} 缺少数组键 {value_keys}，实际 {data.files}')
    if mask_key is None:
        raise ValueError(f'{path} 缺少掩码键 {mask_keys}，实际 {data.files}')
    features = np.asarray(data[value_key], dtype=np.float32)
    mask = np.asarray(data[mask_key], dtype=bool)
    if features.ndim not in (2, 3):
        raise ValueError(f'{path} 特征必须为二维或三维，收到 {features.shape}')
    if features.shape[-1] != len(columns):
        raise ValueError(f'{path} 列数 {features.shape[-1]} != meta.columns {len(columns)}')
    if mask.shape != features.shape:
        raise ValueError(f'{path} mask 形状 {mask.shape} != features {features.shape}')
    if not np.isfinite(features[mask]).all():
        raise ValueError(f'{path} 有效掩码处存在非有限值')
    features = features.copy()
    features[~mask] = np.nan
    return features, mask, meta, columns


def _check_hashes(meta: Mapping[str, Any], table: Mapping[str, Any], source: str) -> None:
    if meta.get('query_hash') != table['query_hash']:
        raise ValueError(f'{source} query_hash 与共享候选表不一致')
    if meta.get('candidate_hash') != table['candidate_hash']:
        raise ValueError(f'{source} candidate_hash 与共享候选表不一致')


def _select_columns(features: np.ndarray, mask: np.ndarray, columns: Sequence[str],
                    wanted: Sequence[str], source: str) -> tuple[np.ndarray, np.ndarray]:
    mapping = {c: i for i, c in enumerate(columns)}
    missing = [c for c in wanted if c not in mapping]
    if missing:
        raise ValueError(f'{source} 缺少列: {missing}')
    idx = [mapping[c] for c in wanted]
    return features[:, :, idx], mask[:, :, idx]


def _check_query_dim(name: str, arr: np.ndarray, n_queries: int, pool: int) -> None:
    if arr.ndim != 3 or arr.shape[0] != n_queries or arr.shape[1] != pool:
        raise ValueError(f'{name} 形状 {arr.shape} != ({n_queries},{pool},F)')


# --------------------------------------------------------------------------- 统一加载

def load_method_features(root: Path | str, split: str, domain: str, method_id: str,
                         fold: Optional[int] = None,
                         cfg: Optional[dict] = None) -> dict[str, Any]:
    """按方法白名单加载并拼接特征；缺失或损坏立即抛出异常。"""
    cfg = cfg or config()
    _check_method(method_id)
    if split not in ('train', 'dev'):
        raise ValueError(f'未知 split: {split}')
    root = Path(root)
    stage = METHOD_STAGE[method_id]
    if split == 'train' and stage >= 3 and fold is None:
        raise ValueError(f'方法 {method_id} 在 Train 必须给出外折 fold 以选 prior_fold')
    if split == 'dev':
        fold = None

    table = load_domain_candidates(root, split, domain, cfg)
    n_queries = len(table['rows'])
    pool = int(cfg['candidate']['pool_size'])
    base_dir = root / 'shared' / split / domain

    # 1) 共享基础特征
    base_features, base_mask, base_meta, base_cols_raw = _load_matrix_bundle(
        base_dir / 'base_features.npz', ('features',), ('mask',), None)
    _check_hashes(base_meta, table, f'{base_dir}/base_features.npz')
    base_cols = canonical_base_columns(base_cols_raw)
    base_features_raw, base_mask_raw = base_features, base_mask
    base_features, base_mask = _select_columns(
        base_features_raw, base_mask_raw, base_cols_raw, base_cols,
        f'{base_dir}/base_features.npz')
    _check_query_dim('base_features', base_features, n_queries, pool)

    feat_parts = [base_features]
    mask_parts = [base_mask]
    columns = list(base_cols)

    lighton_features = None
    lighton_mask = None
    if stage >= 2:
        lo_feat, lo_mask, lo_meta, lo_cols_raw = _load_matrix_bundle(
            base_dir / 'features_lighton.npz', ('features',), ('mask',),
            LIGHTON_COLUMNS)
        _check_hashes(lo_meta, table, f'{base_dir}/features_lighton.npz')
        _check_query_dim('features_lighton', lo_feat, n_queries, pool)
        lighton_features, lighton_mask = _select_columns(
            lo_feat, lo_mask, lo_cols_raw, LIGHTON_COLUMNS,
            f'{base_dir}/features_lighton.npz')
        feat_parts.append(lighton_features)
        mask_parts.append(lighton_mask)
        columns += list(LIGHTON_COLUMNS)

    if stage >= 3:
        prior_path = (base_dir / f'prior_fold{int(fold)}.npz' if split == 'train'
                      else base_dir / 'prior_dev.npz')
        prior_feat, prior_meta = load_prior_feature(root, split, domain, fold, cfg)
        _check_query_dim('prior_feature', prior_feat, n_queries, pool)
        if prior_feat.shape[2] != len(PRIOR_COLUMNS):
            raise ValueError('先验特征列数不匹配')
        prior_mask = np.ones(prior_feat.shape, dtype=bool)
        if not np.isfinite(prior_feat).all():
            raise ValueError(f'{prior_path} 先验特征存在非有限值')
        feat_parts.append(prior_feat.astype(np.float32))
        mask_parts.append(prior_mask)
        columns += list(PRIOR_COLUMNS)

    history_loaded = None
    if stage >= 4:
        bundle = load_history_bundle(root, split, domain)
        _check_hashes(bundle['meta'], table, f'{base_dir}/history_features.npz')
        _check_hashes(bundle['gate_meta'], table, f'{base_dir}/history_gate.npz')
        h_feat, h_mask = _select_columns(
            bundle['features'], bundle['mask'], bundle['meta']['columns'],
            HISTORY_COLUMNS, f'{base_dir}/history_features.npz')
        _check_query_dim('history_features', h_feat, n_queries, pool)
        gate, gate_mask = _select_columns(
            bundle['gate'][:, None, :], bundle['gate_mask'][:, None, :],
            bundle['gate_meta']['columns'], HISTORY_GATE_COLUMNS,
            f'{base_dir}/history_gate.npz')
        gate = gate[:, 0, :]
        gate_mask = gate_mask[:, 0, :]
        if gate.shape != (n_queries, len(HISTORY_GATE_COLUMNS)):
            raise ValueError('history_gate 形状不匹配')
        if not np.isfinite(gate[gate_mask]).all():
            raise ValueError(f'{base_dir}/history_gate.npz 有效掩码处非有限')
        gate = gate.astype(np.float32).copy()
        gate[~gate_mask] = np.nan
        feat_parts.append(h_feat)
        mask_parts.append(h_mask)
        columns += list(HISTORY_COLUMNS)
        history_loaded = {'gate': gate, 'gate_mask': gate_mask,
                          'gate_columns': list(HISTORY_GATE_COLUMNS)}

    features = np.concatenate(feat_parts, axis=2).astype(np.float32)
    mask = np.concatenate(mask_parts, axis=2).astype(bool)
    features[~mask] = np.nan
    if not np.isfinite(features[mask]).all():
        raise ValueError('拼接后特征在有效掩码处存在非有限值')
    assert_columns(method_id, columns, base_cols_raw)

    # 4) 查询级 context 与动态锚点门控输入
    if method_id in ('hybrid_retrieval', 'full_pool_rerank'):
        if stage >= 4:
            raise AssertionError('不可达')
    context_path = base_dir / 'context.npz'
    context_all, context_mask_all, context_meta, ctx_cols_raw = _load_matrix_bundle(
        context_path, ('context', 'features'), ('context_mask', 'mask'),
        ANCHOR_GATE_COLUMNS)
    _check_hashes(context_meta, table, f'{base_dir}/context.npz')
    if context_all.ndim == 2:
        context_sel, context_mask_sel = _select_columns(
            context_all[:, None, :], context_mask_all[:, None, :], ctx_cols_raw,
            ANCHOR_GATE_COLUMNS, f'{base_dir}/context.npz')
        context = context_sel[:, 0, :]
        context_mask = context_mask_sel[:, 0, :]
    elif context_all.ndim == 3:
        context_sel, context_mask_sel = _select_columns(
            context_all, context_mask_all, ctx_cols_raw, ANCHOR_GATE_COLUMNS,
            f'{base_dir}/context.npz')
        if context_sel.shape[1] != 1:
            raise ValueError('context 第三维应为 1（查询级）')
        context = context_sel[:, 0, :]
        context_mask = context_mask_sel[:, 0, :]
    else:
        raise ValueError('context 维度错误')
    if context.shape != (n_queries, len(ANCHOR_GATE_COLUMNS)):
        raise ValueError('context 形状不匹配')
    if not np.isfinite(context[context_mask]).all():
        raise ValueError(f'{base_dir}/context.npz 有效掩码处非有限')
    context = context.astype(np.float32).copy()
    context[~context_mask] = np.nan

    # 5) 四源锚点：顺序 bm25_full, bge_full, hybrid_rrf, lighton
    anchor_sources = np.full((n_queries, pool, 4), np.nan, dtype=np.float32)
    anchor_mask = np.zeros((n_queries, pool, 4), dtype=bool)
    # 源 0：bm25_full（始终固定可用）
    bm25_arr, bm25_mask = _select_columns(
        base_features, base_mask, columns[:len(base_cols)], ['bm25_b1_z'],
        '基础特征锚点')
    anchor_sources[:, :, 0] = bm25_arr[:, :, 0]
    anchor_mask[:, :, 0] = bm25_mask[:, :, 0]
    anchor_allowed = [True, False, False, False] if stage <= 2 else [True, True, True, True]
    if stage >= 3:
        # 源 1：bge_full_z；源 2：rrf_score_z；源 3：lighton_z
        bge_arr, bge_msk = _select_columns(
            base_features, base_mask, columns[:len(base_cols)], ['bge_full_z'],
            '基础特征锚点')
        rrf_arr, rrf_msk = _select_columns(
            base_features, base_mask, columns[:len(base_cols)], ['rrf_score_z'],
            '基础特征锚点')
        anchor_sources[:, :, 1] = bge_arr[:, :, 0]
        anchor_mask[:, :, 1] = bge_msk[:, :, 0]
        anchor_sources[:, :, 2] = rrf_arr[:, :, 0]
        anchor_mask[:, :, 2] = rrf_msk[:, :, 0]
        assert lighton_features is not None and lighton_mask is not None
        lighton_index = LIGHTON_COLUMNS.index('lighton_z')
        anchor_sources[:, :, 3] = lighton_features[:, :, lighton_index]
        anchor_mask[:, :, 3] = lighton_mask[:, :, lighton_index]
    else:
        # 方法 1/2 只允许 bm25_full 源：其余源掩码显式置 False。
        anchor_sources[:, :, 1:] = np.nan
        anchor_mask[:, :, 1:] = False
    # 无效掩码处统一 NaN；有效处必须有限。
    anchor_sources[~anchor_mask] = np.nan
    if not np.isfinite(anchor_sources[anchor_mask]).all():
        raise ValueError('锚点源在有效掩码处存在非有限值')

    if history_loaded is not None:
        history_gate = history_loaded['gate']
        history_gate_mask = history_loaded['gate_mask']
        history_gate_columns = history_loaded['gate_columns']
        memory_columns = list(MEMORY_COLUMNS)
    else:
        history_gate = np.zeros((n_queries, 0), dtype=np.float32)
        history_gate_mask = np.zeros((n_queries, 0), dtype=bool)
        history_gate_columns = []
        memory_columns = []

    whitelist_sha = fingerprint({
        'method_id': method_id,
        'columns': columns,
        'anchor_allowed': anchor_allowed,
        'memory_columns': memory_columns,
    })
    return {
        'features': features,
        'mask': mask,
        'columns': columns,
        'context': context,
        'context_mask': context_mask,
        'context_columns': list(ANCHOR_GATE_COLUMNS),
        'anchor_sources': anchor_sources,
        'anchors': anchor_sources,
        'anchor_mask': anchor_mask,
        'anchor_sources_names': list(ANCHOR_SOURCE_NAMES),
        'anchor_allowed_sources': list(anchor_allowed),
        'history_gate': history_gate,
        'history_gate_mask': history_gate_mask,
        'history_gate_columns': history_gate_columns,
        'memory_columns': memory_columns,
        'query_hash': table['query_hash'],
        'candidate_hash': table['candidate_hash'],
        'feature_whitelist_sha': whitelist_sha,
        'method_id': method_id,
        'split': split,
        'domain': domain,
        'fold': int(fold) if fold is not None else None,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(description='校验并查看方法特征白名单加载结果')
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--split', choices=['train', 'dev'], required=True)
    parser.add_argument('--domain', required=True)
    parser.add_argument('--method', choices=list(METHOD_IDS), required=True)
    parser.add_argument('--fold', type=int, default=None)
    args = parser.parse_args(argv)
    bundle = load_method_features(args.root, args.split, args.domain, args.method, args.fold)
    print(json.dumps({
        'method': args.method, 'shape': list(bundle['features'].shape),
        'columns': bundle['columns'], 'whitelist_sha': bundle['feature_whitelist_sha'],
        'anchor_allowed_sources': bundle['anchor_allowed_sources'],
        'memory_columns': bundle['memory_columns'],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
