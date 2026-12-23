"""完整联合重排：LightGBM LambdaRank、收益回归器、固定融合、选择性交换与 TREC 导出。

做什么：
- 本地 LightGBM LambdaRank（31 叶 / 0.05 / 固定 200 轮 / 截断 15 / 特征采样 0.9，三种子），
  直接保留 150 篇全候选，缺失值保留 NaN 并附有效掩码列；
- 收益回归器 MLP（64、32 隐藏层，sigmoid 输出），目标 y_i / D(R_q)；
- 固定权重融合 0.6×Z(SetRank 均分)+0.4×Z(LightGBM 均分)；
- 选择性交换纯函数：三种子方向一致、平均收益严格为正、至多两对互不相交、
  并列先少交换再按原排名顺序；只应用一次；
- TREC 导出每轮前 100 篇，分数 101-rank 严格降序。

关键约束：
- 禁止任何商业 API/在线特征；不读取云端向量或分数；
- 交换只依据独立收益回归器 μ，禁止用真实标签筛选；
- 所有种子分数先在查询内标准化（零方差返回 0），权重事前固定，不搜索 Dev/OOF 最优权重。
"""
from __future__ import annotations

import itertools
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.joint import (atomic_json, atomic_write_bytes, config, fingerprint,
                          idcg10, inverse_domain_turn_weights)

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None
    nn = None

_NNModule = nn.Module if nn is not None else object

SCHEMA_LGBM_META = 'joint-lgbm-lambdarank-v1'
SCHEMA_GAIN_CHECKPOINT = 'joint-gain-regressor-checkpoint-v1'


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError('需要安装 torch 才能运行收益回归器')


def _require_lightgbm():
    try:
        import lightgbm as lgb  # type: ignore
    except Exception as error:  # pragma: no cover - 依赖环境
        raise RuntimeError(
            '需要安装 lightgbm（例如从本地镜像安装到当前 venv）才能训练/预测 LambdaRank'
        ) from error
    return lgb


# --------------------------------------------------------------------------- 纯数值工具

def query_wise_zscore(scores: np.ndarray) -> np.ndarray:
    """按最后一维（每轮候选）做 Z 标准化；方差 < 1e-8 时整轮返回 0。"""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim < 1:
        raise ValueError('scores 至少一维')
    mean = arr.mean(axis=-1, keepdims=True)
    std = arr.std(axis=-1, keepdims=True)
    safe = np.where(std < 1e-8, 1.0, std)
    out = np.where(std < 1e-8, 0.0, (arr - mean) / safe)
    return out.astype(np.float32)


def stable_order(scores: np.ndarray) -> np.ndarray:
    """按分数降序稳定排序，返回候选下标；并列时保持原候选顺序。"""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError('scores 必须为 1D 或 2D')
    return np.argsort(-arr, axis=-1, kind='stable').astype(np.int64)


def ensemble_seed_scores(seed_scores: Sequence[np.ndarray]) -> np.ndarray:
    """多种子排名分数：各查询内 Z 后逐元素取平均。"""
    if not seed_scores:
        raise ValueError('至少需要一个种子分数矩阵')
    stacked = [query_wise_zscore(np.asarray(s, dtype=np.float64)) for s in seed_scores]
    base_shape = stacked[0].shape
    for s in stacked:
        if s.shape != base_shape:
            raise ValueError(f'种子分数形状不一致: {s.shape} vs {base_shape}')
    return (np.mean(np.stack(stacked, axis=0), axis=0)).astype(np.float32)


def _fusion_params(cfg: Mapping[str, Any] | None) -> dict:
    cfg = cfg or config()
    fusion = cfg.get('fusion', {})
    return {
        'setrank_weight': float(fusion.get('setrank_weight', 0.6)),
        'lgbm_weight': float(fusion.get('lgbm_weight', 0.4)),
        'max_swaps': int(fusion.get('max_swaps', 2)),
        'top_k': int(fusion.get('swap_discount_top_k', 10)),
        'required_agree': int(fusion.get('swap_required_seed_agreement', 3)),
        'require_positive_mean': bool(fusion.get('swap_require_positive_mean_gain', True)),
    }


def fuse_components(setrank_seed_scores: Sequence[np.ndarray],
                    lgbm_seed_scores: Sequence[np.ndarray],
                    cfg: Mapping[str, Any] | None = None) -> dict:
    """计算融合所需各分量；形状 (N, K) 必须一致。"""
    params = _fusion_params(cfg)
    sr = np.stack([np.asarray(s, dtype=np.float64) for s in setrank_seed_scores], axis=0)
    lg = np.stack([np.asarray(s, dtype=np.float64) for s in lgbm_seed_scores], axis=0)
    if sr.ndim != 3 or lg.ndim != 3 or sr.shape[1:] != lg.shape[1:]:
        raise ValueError(f'SetRank/LightGBM 种子分数形状不一致: {sr.shape} vs {lg.shape}')
    setrank_mean = np.mean(sr, axis=0).astype(np.float32)
    lgbm_mean = np.mean(lg, axis=0).astype(np.float32)
    # 每种子的 Z 分均值，再在融合公式内对均分作查询内 Z。
    setrank_seed_z_mean = ensemble_seed_scores(setrank_seed_scores)
    lgbm_seed_z_mean = ensemble_seed_scores(lgbm_seed_scores)
    setrank_z = query_wise_zscore(setrank_seed_z_mean)
    lgbm_z = query_wise_zscore(lgbm_seed_z_mean)
    fused = (params['setrank_weight'] * setrank_z +
             params['lgbm_weight'] * lgbm_z).astype(np.float32)
    if not np.isfinite(fused).all():
        raise ValueError('融合分数出现非有限值')
    return {
        'fused': fused,
        'setrank_mean': setrank_mean,
        'lgbm_mean': lgbm_mean,
        'setrank_seed_z_mean': setrank_seed_z_mean,
        'lgbm_seed_z_mean': lgbm_seed_z_mean,
        'setrank_z': setrank_z,
        'lgbm_z': lgbm_z,
        'weights': {'setrank': params['setrank_weight'], 'lgbm': params['lgbm_weight']},
    }


def fuse_scores(setrank_seed_scores: Sequence[np.ndarray],
                lgbm_seed_scores: Sequence[np.ndarray],
                cfg: Mapping[str, Any] | None = None) -> np.ndarray:
    return fuse_components(setrank_seed_scores, lgbm_seed_scores, cfg)['fused']


def _discount(position: int, top_k: int = 10) -> float:
    """0 起始位置 position 的折扣 w_i=1/log2(i+1)（1 起始）；前十之外为 0。"""
    if position >= top_k:
        return 0.0
    return 1.0 / math.log2(position + 2)


def _pair_key(i: int, j: int, gain: float, n_seeds: int = 3) -> tuple:
    """解的比较键：收益大者优；并列优先更少交换；再按原排名顺序字典序。

    返回可直接比较的元组（无需外部比较函数）：收益按容差处理在 _better 中完成。
    """
    return (gain, -1 if n_seeds == 1 else -2, (i, j))


def _better_solution(a: tuple[float, tuple], b: tuple[float, tuple],
                     eps: float = 1e-12) -> bool:
    """比较两个解：(total_gain, sorted_pairs_tuple)。a 是否严格优于 b。"""
    gain_a, pairs_a = a
    gain_b, pairs_b = b
    if gain_a > gain_b + eps:
        return True
    if gain_a < gain_b - eps:
        return False
    # 收益并列：先少交换，再按原排名顺序（排序后的 pair 元组字典序）
    if len(pairs_a) != len(pairs_b):
        return len(pairs_a) < len(pairs_b)
    return pairs_a < pairs_b


def _select_swaps_single(order: Sequence[int], mu_by_seed: Sequence[np.ndarray],
                         max_swaps: int, top_k: int,
                         doc_ids_by_candidate: Sequence[str] | None = None) -> list[dict]:
    order_arr = np.asarray(order, dtype=np.int64)
    k = len(order_arr)
    if k == 0:
        return []
    if len(set(order_arr.tolist())) != k:
        raise ValueError('order 存在重复候选下标')
    mus = [np.asarray(m, dtype=np.float64) for m in mu_by_seed]
    if not mus or any(m.shape != (k,) for m in mus):
        raise ValueError(f'mu_by_seed 每个元素形状必须为 ({k},)')
    # µ 按候选原始下标提供；按当前排序映射到位置
    mu_pos = np.stack([m[order_arr] for m in mus], axis=0)  # (S, K)
    mean_mu = mu_pos.mean(axis=0)
    eff_top = min(top_k, k)

    edges: list[tuple[int, int, float, list[float]]] = []
    for i in range(eff_top):
        wi = _discount(i, top_k)
        for j in range(i + 1, k):
            wj = _discount(j, top_k)
            dw = wi - wj
            if dw <= 0:
                continue
            seed_gains = [float(dw * (mu_pos[s, j] - mu_pos[s, i]))
                          for s in range(mu_pos.shape[0])]
            mean_gain = float(dw * (mean_mu[j] - mean_mu[i]))
            # 所有种子方向一致（严格为正）且平均收益严格大于零。
            if all(g > 0.0 for g in seed_gains) and mean_gain > 0.0:
                edges.append((i, j, mean_gain, seed_gains))
    if max_swaps <= 0 or not edges:
        return []
    if max_swaps > 2:
        raise ValueError('选择性交换最多允许两对')

    def make_swap(i: int, j: int, gain: float, seed_gains: list[float]) -> dict:
        rec = {
            'pos_a': int(i),
            'pos_b': int(j),
            'rank_a': int(i + 1),
            'rank_b': int(j + 1),
            'candidate_index_a': int(order_arr[i]),
            'candidate_index_b': int(order_arr[j]),
            'estimated_gain': float(gain),
            'seed_gains': [float(g) for g in seed_gains],
        }
        if doc_ids_by_candidate is not None:
            rec['doc_a'] = str(doc_ids_by_candidate[order_arr[i]])
            rec['doc_b'] = str(doc_ids_by_candidate[order_arr[j]])
        return rec

    # 最佳单对
    best_single: tuple[float, tuple] = (0.0, ())
    single_rec = None
    for i, j, gain, seed_gains in edges:
        pairs = ((i, j),)
        cand = (gain, pairs)
        if _better_solution(cand, best_single):
            best_single = cand
            single_rec = (i, j, gain, seed_gains)

    best_solution = best_single
    best_swaps: list[tuple[int, int, float, list[float]]] = (
        [single_rec] if single_rec is not None else [])

    if max_swaps >= 2 and len(edges) >= 2:
        sorted_edges = sorted(edges, key=lambda e: (-e[2], e[0], e[1]))
        top_gain = sorted_edges[0][2]
        best_pair_gain = -1.0
        best_pair_pairs: tuple | None = None
        best_pair_records: list | None = None
        n_edges = len(sorted_edges)
        for a in range(n_edges):
            ia, ja, ga, sa = sorted_edges[a]
            if ga + top_gain < best_pair_gain - 1e-12:
                break
            for b in range(a + 1, n_edges):
                ib, jb, gb, sb = sorted_edges[b]
                total = ga + gb
                if total < best_pair_gain - 1e-12:
                    break
                if ia == ib or ia == jb or ja == ib or ja == jb:
                    continue
                pairs = tuple(sorted([(ia, ja), (ib, jb)]))
                if total > best_pair_gain + 1e-12 or (
                        abs(total - best_pair_gain) <= 1e-12 and
                        (best_pair_pairs is None or pairs < best_pair_pairs)):
                    best_pair_gain = total
                    best_pair_pairs = pairs
                    best_pair_records = [(ia, ja, ga, sa), (ib, jb, gb, sb)]
        if best_pair_records is not None and best_pair_pairs is not None:
            pair_solution = (best_pair_gain, best_pair_pairs)
            if _better_solution(pair_solution, best_solution):
                best_solution = pair_solution
                best_swaps = sorted(best_pair_records, key=lambda r: (r[0], r[1]))

    swaps = [make_swap(i, j, g, sg) for (i, j, g, sg) in best_swaps]
    swaps.sort(key=lambda r: (r['pos_a'], r['pos_b']))
    return swaps


def select_swaps(order: Any, mu_by_seed: Sequence[np.ndarray],
                 cfg: Mapping[str, Any] | None = None,
                 doc_ids: Any = None) -> Any:
    """选择性交换纯函数。

    - order 为 1D（单轮）或 2D (N,K)；值为候选下标。
    - mu_by_seed 为若干种子的 μ 矩阵：单轮时每个 (K,)，多轮时每个 (N,K)，
      与候选下标对齐（不是位置对齐）。
    - doc_ids 可选，与候选下标对齐的文档 ID 矩阵。
    返回单轮 swap 列表；多轮返回逐轮 swap 列表（list[list[dict]]）。
    """
    params = _fusion_params(cfg)
    max_swaps = params['max_swaps']
    top_k = params['top_k']
    order_arr = np.asarray(order, dtype=np.int64)
    if order_arr.ndim == 1:
        doc_by_candidate = None
        if doc_ids is not None:
            doc_arr = np.asarray(doc_ids, dtype=object)
            if doc_arr.shape != order_arr.shape:
                raise ValueError('单轮 doc_ids 形状必须与 order 长度一致')
            doc_by_candidate = doc_arr
        return _select_swaps_single(order_arr, mu_by_seed, max_swaps, top_k,
                                    doc_ids_by_candidate=doc_by_candidate)
    if order_arr.ndim == 2:
        n, k = order_arr.shape
        mus = [np.asarray(m, dtype=np.float64) for m in mu_by_seed]
        if not mus or any(m.shape != (n, k) for m in mus):
            raise ValueError(f'多轮 mu_by_seed 每个形状必须为 {(n, k)}')
        doc_mat = None
        if doc_ids is not None:
            doc_mat = np.asarray(doc_ids, dtype=object)
            if doc_mat.shape != (n, k):
                raise ValueError(f'doc_ids 形状必须为 {(n, k)}')
        results = []
        for q in range(n):
            doc_by_candidate = None if doc_mat is None else doc_mat[q]
            results.append(_select_swaps_single(
                order_arr[q], [m[q] for m in mus], max_swaps, top_k,
                doc_ids_by_candidate=doc_by_candidate))
        return results
    raise ValueError('order 必须为 1D 或 2D')


def apply_swaps(order: Sequence[int], swaps: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """对单轮顺序一次性应用互不相交交换（不迭代）。"""
    arr = np.asarray(order, dtype=np.int64).copy()
    used: set[int] = set()
    for sw in swaps:
        i, j = int(sw['pos_a']), int(sw['pos_b'])
        if i == j or i < 0 or j < 0 or i >= len(arr) or j >= len(arr):
            raise ValueError(f'非法交换位置: {i}, {j}')
        if i in used or j in used:
            raise ValueError('交换对相互冲突，禁止重叠位置')
        used.add(i)
        used.add(j)
        arr[i], arr[j] = arr[j], arr[i]
    return arr


def fuse_and_swap(setrank_seed_scores: Sequence[np.ndarray],
                  lgbm_seed_scores: Sequence[np.ndarray],
                  mu_seed_scores: Sequence[np.ndarray],
                  cfg: Mapping[str, Any] | None = None,
                  candidate_doc_ids: Any = None,
                  topics: Sequence[str] | None = None) -> dict:
    """融合六组最终排序：融合排序 → 独立 μ 判断最多两对交换 → 保留 150 顺序。"""
    params = _fusion_params(cfg)
    comps = fuse_components(setrank_seed_scores, lgbm_seed_scores, cfg)
    fused = comps['fused']
    n, k = fused.shape
    mus = [np.asarray(m, dtype=np.float64) for m in mu_seed_scores]
    if not mus or any(m.shape != (n, k) for m in mus):
        raise ValueError(f'mu_seed_scores 每个形状必须为 {(n, k)}')
    if topics is not None and len(topics) != n:
        raise ValueError('topics 长度与查询数不一致')
    doc_mat = None
    if candidate_doc_ids is not None:
        doc_mat = np.asarray(candidate_doc_ids, dtype=object)
        if doc_mat.shape != (n, k):
            raise ValueError(f'candidate_doc_ids 形状必须为 {(n, k)}')
    order_before = stable_order(fused)
    order_final = np.zeros_like(order_before)
    all_swaps: list[list[dict]] = []
    swap_count = 0
    for q in range(n):
        doc_row = None if doc_mat is None else doc_mat[q]
        swaps = _select_swaps_single(
            order_before[q], [m[q] for m in mus], params['max_swaps'],
            params['top_k'], doc_ids_by_candidate=doc_row)
        if topics is not None:
            for sw in swaps:
                sw['topic'] = str(topics[q])
                sw['query_index'] = int(q)
        order_final[q] = apply_swaps(order_before[q], swaps)
        all_swaps.append(swaps)
        swap_count += len(swaps)
    return {
        'fused': fused,
        'setrank_mean': comps['setrank_mean'],
        'lgbm_mean': comps['lgbm_mean'],
        'setrank_seed_z_mean': comps['setrank_seed_z_mean'],
        'lgbm_seed_z_mean': comps['lgbm_seed_z_mean'],
        'order_before': order_before.astype(np.int64),
        'order_final': order_final.astype(np.int64),
        'swaps': all_swaps,
        'swap_count': int(swap_count),
        'queries_with_swaps': int(sum(1 for s in all_swaps if s)),
    }


# --------------------------------------------------------------------------- TREC 导出

def build_trec_lines(topics: Sequence[str], doc_ids_matrix: Any,
                     order: Any, top_k: int = 100,
                     tag: str = 'joint-ranking') -> list[str]:
    """内部 150 顺序截取前 100，分数 101-rank 严格降序。"""
    order_arr = np.asarray(order, dtype=np.int64)
    docs = np.asarray(doc_ids_matrix, dtype=object)
    if order_arr.ndim != 2:
        raise ValueError(f'order 必须为 (N,K)，收到 {order_arr.shape}')
    n, k = order_arr.shape
    if len(topics) != n:
        raise ValueError('topics 数量与 order 行数不一致')
    if docs.shape != (n, k):
        raise ValueError(f'doc_ids_matrix 形状 {docs.shape} != {(n, k)}')
    if top_k > k:
        raise ValueError(f'top_k={top_k} 超过候选池大小 {k}')
    lines: list[str] = []
    for q in range(n):
        perm = order_arr[q]
        if len(set(perm.tolist())) != k or not np.array_equal(
                np.sort(perm), np.arange(k)):
            raise ValueError(f'topic {topics[q]} 的 order 不是完整排列')
        seen: set[str] = set()
        top = perm[:top_k]
        for rank, pos in enumerate(top, start=1):
            doc = str(docs[q, pos])
            if doc in seen:
                raise ValueError(f'topic {topics[q]} 前 {top_k} 篇文档重复: {doc}')
            seen.add(doc)
            score = 101 - rank
            lines.append(f'{topics[q]} Q0 {doc} {rank} {score} {tag}')
    return lines


def write_trec(path: Path | str, topics: Sequence[str], doc_ids_matrix: Any,
               order: Any, top_k: int = 100, tag: str = 'joint-ranking') -> Path:
    lines = build_trec_lines(topics, doc_ids_matrix, order, top_k=top_k, tag=tag)
    text = ('\n'.join(lines) + '\n') if lines else ''
    return atomic_write_bytes(Path(path), text.encode('utf-8'))


# --------------------------------------------------------------------------- LightGBM LambdaRank

def _prepare_gbm_features(bundle: Mapping[str, Any]) -> dict:
    """保留 NaN + 1=有效掩码列；返回展平矩阵与分组信息（每查询 K 篇）。"""
    columns = [str(c) for c in bundle['columns']]
    features = np.asarray(bundle['features'], dtype=np.float32)
    if features.ndim != 3:
        raise ValueError(f'features 必须为 (N,K,F)，收到 {features.shape}')
    n, k, f_dim = features.shape
    if len(columns) != f_dim:
        raise ValueError('columns 与特征维不一致')
    if np.isinf(features).any():
        raise ValueError('特征矩阵包含 inf')
    finite = np.isfinite(features)
    raw_mask = bundle.get('mask')
    if raw_mask is None:
        valid = finite
    else:
        valid = np.asarray(raw_mask, dtype=bool)
        if valid.shape != features.shape:
            raise ValueError('mask 形状与 features 不一致')
        if (valid & ~finite).any():
            raise ValueError('缺口掩码标记有效但数值非有限')
    x_nan = np.where(valid, features, np.nan).astype(np.float32)
    # 与 SetRank 的数据层一致：非 turn-level 列在每轮有效候选内做 z 标准化，
    # 无效位置保留 NaN；turn-level 常量列保持原值。随后附 1=有效掩码列。
    from methods.joint_setrank import TURN_LEVEL_COLUMNS
    turn_set = set(c for c in TURN_LEVEL_COLUMNS if c in columns)
    x_norm = np.full_like(x_nan, np.nan, dtype=np.float32)
    for j, name in enumerate(columns):
        if name in turn_set:
            x_norm[:, :, j] = x_nan[:, :, j]
            continue
        for qi in range(n):
            m = valid[qi, :, j]
            if not m.any():
                continue
            v = features[qi, m, j].astype(np.float64)
            mean = float(v.mean())
            std = float(v.std())
            if std < 1e-6:
                x_norm[qi, m, j] = 0.0
            else:
                x_norm[qi, m, j] = ((v - mean) / std).astype(np.float32)
    mask_channel = valid.astype(np.float32)
    x_all = np.concatenate([x_norm, mask_channel], axis=-1)
    names = columns + [f'{c}__valid' for c in columns]
    x_flat = x_all.reshape(n * k, x_all.shape[-1])
    return {
        'X': x_flat,
        'feature_names': names,
        'group_ids': np.repeat(np.arange(n), k),
        'group': np.full(n, k, dtype=np.int32),
        'n_queries': n,
        'n_candidates': k,
        'raw_columns': columns,
        'mask_channel_value': 1.0,
    }


def lgbm_query_weights(bundle: Mapping[str, Any]) -> np.ndarray:
    n = int(np.asarray(bundle['y']).shape[0]) if 'y' in bundle else int(
        np.asarray(bundle['features']).shape[0])
    if bundle.get('query_weights') is not None:
        w = np.asarray(bundle['query_weights'], dtype=np.float32)
        if w.shape != (n,):
            raise ValueError('query_weights 形状错误')
        return w
    domains = bundle.get('domains')
    if domains is None:
        return np.ones(n, dtype=np.float32)
    if len(domains) != n:
        raise ValueError('domains 长度与查询数不一致')
    return inverse_domain_turn_weights(domains)


def train_lgbm(bundle: Mapping[str, Any], cfg: Mapping[str, Any],
               method_id: str = 'joint_rerank',
               seeds: Sequence[int] | None = None,
               save_dir: Path | str | None = None,
               num_threads: int | None = None) -> list:
    """训练固定 200 轮的 LambdaRank 三种子；不做任何 early stopping。"""
    lgb = _require_lightgbm()
    cfg = cfg or config()
    seeds = list(seeds if seeds is not None else cfg['lgbm']['seeds'])
    y = np.asarray(bundle['y'], dtype=np.float32)
    R = np.asarray(bundle['R'], dtype=np.int64)
    prep = _prepare_gbm_features(bundle)
    n, k = prep['n_queries'], prep['n_candidates']
    if y.shape != (n, k):
        raise ValueError(f'y 形状 {y.shape} != {(n, k)}')
    if np.any(R <= 0):
        raise ValueError('R=0 审计失败：存在没有本域正例的训练轮次')
    labels_flat = (y.reshape(-1) > 0).astype(np.int32)
    w_q = lgbm_query_weights(bundle)
    weight_flat = np.repeat(w_q, k).astype(np.float32)

    lgb_cfg = cfg['lgbm']
    n_estimators = int(lgb_cfg['n_estimators'])
    base_params = {
        'objective': 'lambdarank',
        'metric': 'ndcg',
        'ndcg_eval_at': [10],
        'lambdarank_truncation_level': int(lgb_cfg.get('truncation_level', 15)),
        'label_gain': [0, 1],
        'num_leaves': int(lgb_cfg.get('num_leaves', 31)),
        'learning_rate': float(lgb_cfg.get('learning_rate', 0.05)),
        'feature_fraction': float(lgb_cfg.get('feature_fraction', 0.9)),
        'verbose': -1,
    }
    if num_threads is not None:
        base_params['num_threads'] = int(num_threads)

    models = []
    model_paths, metas = [], []
    for seed in seeds:
        params = dict(base_params)
        params.update({
            'seed': int(seed),
            'feature_fraction_seed': int(seed),
            'bagging_seed': int(seed),
            'data_random_seed': int(seed),
        })
        dtrain = lgb.Dataset(
            prep['X'], label=labels_flat, group=prep['group'],
            weight=weight_flat, feature_name=prep['feature_names'],
            free_raw_data=False,
        )
        booster = lgb.train(params, dtrain, num_boost_round=n_estimators)
        models.append(booster)
        if save_dir is not None:
            out = Path(save_dir)
            out.mkdir(parents=True, exist_ok=True)
            model_path = out / f'lgbm_{method_id}_seed{int(seed)}.txt'
            tmp = model_path.with_name(f'.{model_path.name}.tmp.{os.getpid()}')
            booster.save_model(str(tmp))
            os.replace(tmp, model_path)
            model_paths.append(str(model_path))
            metas.append({
                'seed': int(seed),
                'model_file': model_path.name,
                'params': {k2: v for k2, v in params.items()},
                'num_boost_round': n_estimators,
            })
    if save_dir is not None:
        atomic_json(Path(save_dir) / f'lgbm_{method_id}_meta.json', {
            'schema': SCHEMA_LGBM_META,
            'method_id': method_id,
            'seeds': [int(s) for s in seeds],
            'feature_names': prep['feature_names'],
            'raw_columns': prep['raw_columns'],
            'n_queries': n,
            'n_candidates': k,
            'feature_hash': fingerprint({
                'query_hash': bundle.get('query_hash'),
                'candidate_hash': bundle.get('candidate_hash'),
                'columns': prep['raw_columns'],
            }),
            'models': metas,
            'early_stopping': False,
        })
    return models


def load_lgbm_models(save_dir: Path | str, method_id: str = 'joint_rerank') -> list:
    lgb = _require_lightgbm()
    meta = json.loads((Path(save_dir) / f'lgbm_{method_id}_meta.json')
                      .read_text(encoding='utf-8'))
    models = []
    for rec in meta['models']:
        models.append(lgb.Booster(model_file=str(Path(save_dir) / rec['model_file'])))
    return models


def predict_lgbm(models: Sequence[Any], bundle: Mapping[str, Any]) -> list[np.ndarray]:
    """对每个 seed booster 返回原始 (N,K) 分数矩阵列表。"""
    if not models:
        raise ValueError('需要至少一个 LightGBM booster')
    prep = _prepare_gbm_features(bundle)
    n, k = prep['n_queries'], prep['n_candidates']
    outputs = []
    for booster in models:
        preds = booster.predict(prep['X'])
        arr = np.asarray(preds, dtype=np.float32).reshape(n, k)
        if not np.isfinite(arr).all():
            raise ValueError('LightGBM 预测出现非有限值')
        outputs.append(arr)
    return outputs


# --------------------------------------------------------------------------- 收益回归器

def prepare_regressor_inputs(bundle: Mapping[str, Any]) -> dict:
    """与 SetRank 相同的查询内标准化特征 + 1=有效掩码通道（无门控/锚点）。"""
    _require_torch()
    from methods.joint_setrank import TURN_LEVEL_COLUMNS, _query_norm_valid
    columns = [str(c) for c in bundle['columns']]
    features = np.asarray(bundle['features'], dtype=np.float32)
    if features.ndim != 3:
        raise ValueError('features 必须为 (N,K,F)')
    n, k, f_dim = features.shape
    if len(columns) != f_dim:
        raise ValueError('columns 与特征维不一致')
    if np.isinf(features).any():
        raise ValueError('特征矩阵包含 inf')
    finite = np.isfinite(features)
    raw_mask = bundle.get('mask')
    if raw_mask is None:
        valid = finite
    else:
        valid = np.asarray(raw_mask, dtype=bool)
        if valid.shape != features.shape:
            raise ValueError('mask 形状与 features 不一致')
        if (valid & ~finite).any():
            raise ValueError('缺口掩码标记有效但数值非有限')
    turn_set = set(c for c in TURN_LEVEL_COLUMNS if c in columns)
    norm = np.zeros_like(features, dtype=np.float32)
    for j, name in enumerate(columns):
        x = features[:, :, j]
        m = valid[:, :, j]
        if name in turn_set:
            norm[:, :, j] = np.where(m, x, 0.0).astype(np.float32)
        else:
            norm[:, :, j] = _query_norm_valid(x, m)
    x_in = np.concatenate([norm, valid.astype(np.float32)], axis=-1)
    if not np.isfinite(x_in).all():
        raise ValueError('回归器输入包含非有限值')
    return {
        'x': x_in.astype(np.float32),
        'input_dim': int(x_in.shape[-1]),
        'columns': columns,
        'n_queries': n,
        'n_candidates': k,
    }


def gain_targets(y: np.ndarray, R: np.ndarray) -> np.ndarray:
    """目标 y_i / D(R_q)；H=0 轮次保留全零目标。"""
    y = np.asarray(y, dtype=np.float32)
    R = np.asarray(R, dtype=np.int64)
    if y.ndim != 2:
        raise ValueError('y 必须为 (N,K)')
    if R.shape != (y.shape[0],):
        raise ValueError('R 形状错误')
    if np.any(R <= 0):
        raise ValueError('R=0 审计失败：收益回归存在无本域正例轮次')
    D = idcg10(R).astype(np.float32)
    if not np.isfinite(D).all() or (D <= 0).any():
        raise ValueError('D(R) 非正或非有限')
    return (y / D[:, None]).astype(np.float32)


class GainRegressorMLP(_NNModule):
    """轻量逐候选收益回归器：隐藏层 64、32，sigmoid 单值输出。"""

    def __init__(self, input_dim: int, hidden: Sequence[int] = (64, 32),
                 arch_meta: Mapping[str, Any] | None = None):
        _require_torch()
        super().__init__()
        h1, h2 = int(hidden[0]), int(hidden[1])
        self.input_dim = int(input_dim)
        self.hidden = [h1, h2]
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, 1),
        )
        self.arch_meta = dict(arch_meta or {})
        self.arch_meta.update({
            'schema': SCHEMA_GAIN_CHECKPOINT,
            'input_dim': self.input_dim,
            'hidden': [h1, h2],
            'output': 'sigmoid',
            'activation': 'relu',
        })

    def forward(self, x: Any) -> Any:
        logits = self.net(x).squeeze(-1)
        return torch.sigmoid(logits)


def _gain_inputs(bundle: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(bundle['y'], dtype=np.float32)
    R = np.asarray(bundle['R'], dtype=np.int64)
    target = gain_targets(y, R)
    prep = prepare_regressor_inputs(bundle)
    if prep['n_queries'] != y.shape[0] or prep['n_candidates'] != y.shape[1]:
        raise ValueError('回归器特征与标签形状不一致')
    return prep['x'], target, R


def train_gain_regressor(bundle: Mapping[str, Any], cfg: Mapping[str, Any],
                         method_id: str = 'joint_rerank',
                         seeds: Sequence[int] | None = None,
                         device: Any = 'cpu',
                         save_dir: Path | str | None = None,
                         epochs: int | None = None) -> list[GainRegressorMLP]:
    """按查询平均 MSE 训练收益回归器，保留 H=0 全零样本。"""
    _require_torch()
    cfg = cfg or config()
    seeds = list(seeds if seeds is not None else cfg['gain_regressor']['seeds'])
    dev = torch.device(device if device is not None else 'cpu')
    if dev.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('请求 CUDA 但当前环境不可用')
    x, target, _R = _gain_inputs(bundle)
    n, k, d = x.shape
    rg = cfg['gain_regressor']
    n_epochs = int(epochs if epochs is not None else rg['epochs'])
    batch_queries = int(rg['batch_queries'])
    weights = None
    if bundle.get('query_weights') is not None:
        weights = np.asarray(bundle['query_weights'], dtype=np.float32)
        if weights.shape != (n,):
            raise ValueError('query_weights 形状错误')
    elif bundle.get('domains') is not None:
        # 与主模型/LightGBM 一致的域内轮数倒数权重；域权重归一在批内加权平均中完成。
        weights = inverse_domain_turn_weights(bundle['domains'])
        if weights.shape != (n,):
            raise ValueError('domains 长度与查询数不一致')
    if not np.isfinite(x).all() or not np.isfinite(target).all():
        raise ValueError('回归器输入或目标含非有限值')

    models = []
    meta_records = []
    for seed in seeds:
        torch.manual_seed(int(seed))
        if dev.type == 'cuda':
            torch.cuda.manual_seed_all(int(seed))
        rng = np.random.default_rng(int(seed))
        arch_meta = {
            'method_id': method_id,
            'columns': [str(c) for c in bundle['columns']],
            'feature_hash': fingerprint({
                'query_hash': bundle.get('query_hash'),
                'candidate_hash': bundle.get('candidate_hash'),
                'columns': [str(c) for c in bundle['columns']],
            }),
        }
        model = GainRegressorMLP(d, hidden=rg.get('hidden', [64, 32]),
                                 arch_meta=arch_meta).to(dev)
        optimizer = torch.optim.AdamW(model.parameters(),
                                      lr=float(rg['learning_rate']),
                                      weight_decay=float(rg['weight_decay']))
        history = []
        started = time.perf_counter()
        for epoch in range(1, n_epochs + 1):
            model.train()
            order = rng.permutation(n)
            total, seen = 0.0, 0
            for start in range(0, n, batch_queries):
                idx = order[start:start + batch_queries]
                bx = torch.as_tensor(x[idx], dtype=torch.float32, device=dev)
                bt = torch.as_tensor(target[idx], dtype=torch.float32, device=dev)
                optimizer.zero_grad(set_to_none=True)
                pred = model(bx)  # (B,K)
                per_query = ((pred - bt) ** 2).mean(dim=1)
                if weights is not None:
                    bw = torch.as_tensor(weights[idx], dtype=torch.float32, device=dev)
                    loss = (per_query * bw).sum() / bw.sum().clamp_min(1e-8)
                else:
                    loss = per_query.mean()
                loss.backward()
                optimizer.step()
                total += float(loss.detach().item()) * len(idx)
                seen += len(idx)
            history.append({'epoch': epoch,
                            'query_mse': total / max(seen, 1),
                            'queries': int(seen)})
        model.eval()
        train_seconds = time.perf_counter() - started
        model.arch_meta['trained_epochs'] = n_epochs
        model.arch_meta['history'] = history
        model.arch_meta['train_seconds'] = train_seconds
        model.arch_meta['seed'] = int(seed)
        model.arch_meta['method_id'] = method_id
        model.arch_meta['target'] = 'y_i / D(R)'
        model.arch_meta['loss'] = 'query_mean_squared_error'
        models.append(model)
        meta_records.append({
            'seed': int(seed),
            'final_query_mse': history[-1]['query_mse'] if history else None,
            'train_seconds': train_seconds,
            'feature_hash': arch_meta['feature_hash'],
        })
        if save_dir is not None:
            out = Path(save_dir)
            out.mkdir(parents=True, exist_ok=True)
            path = out / f'gain_regressor_{method_id}_seed{int(seed)}.pt'
            tmp = path.with_name(f'.{path.name}.tmp.{os.getpid()}')
            torch.save({'state_dict': {k2: v.detach().cpu() for k2, v in model.state_dict().items()},
                        'meta': {'schema': SCHEMA_GAIN_CHECKPOINT,
                                 'arch': dict(model.arch_meta)}}, tmp)
            os.replace(tmp, path)
            atomic_json(out / f'gain_regressor_{method_id}_seed{int(seed)}.json',
                        {'schema': SCHEMA_GAIN_CHECKPOINT,
                         'method_id': method_id,
                         'seed': int(seed),
                         'arch': dict(model.arch_meta)})
    if save_dir is not None:
        atomic_json(Path(save_dir) / f'gain_regressor_{method_id}_meta.json', {
            'schema': SCHEMA_GAIN_CHECKPOINT,
            'method_id': method_id,
            'seeds': [int(s) for s in seeds],
            'epochs': n_epochs,
            'records': meta_records,
        })
    return models


def load_gain_regressor(path: Path | str, map_location: Any = 'cpu') -> tuple[GainRegressorMLP, dict]:
    _require_torch()
    try:
        payload = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location=map_location)
    meta = payload['meta']
    arch = meta['arch']
    model = GainRegressorMLP(int(arch['input_dim']),
                             hidden=arch.get('hidden', [64, 32]),
                             arch_meta=arch)
    model.load_state_dict(payload['state_dict'])
    model.eval()
    return model, meta


def predict_gain(models: Sequence[GainRegressorMLP], bundle: Mapping[str, Any],
                 device: Any = 'cpu', method_id: str = 'joint_rerank'
                 ) -> np.ndarray:
    """返回每种子的原尺度 μ 预测，形状 (S, N, K) float32。"""
    _require_torch()
    if not models:
        raise ValueError('需要至少一个收益回归器模型')
    dev = torch.device(device if device is not None else 'cpu')
    prep = prepare_regressor_inputs(bundle)
    x = prep['x']
    n, k, _d = x.shape
    outs = []
    with torch.no_grad():
        for model in models:
            model = model.to(dev)
            model.eval()
            preds = np.zeros((n, k), dtype=np.float32)
            for start in range(0, n, 64):
                idx = slice(start, min(start + 64, n))
                bx = torch.as_tensor(x[idx], dtype=torch.float32, device=dev)
                preds[idx] = model(bx).detach().cpu().numpy().astype(np.float32)
            if not np.isfinite(preds).all():
                raise ValueError('收益回归预测出现非有限值')
            outs.append(preds)
    return np.stack(outs, axis=0).astype(np.float32)
