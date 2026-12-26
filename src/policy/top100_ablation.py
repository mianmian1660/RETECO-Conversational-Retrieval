"""RETECO 2a 最佳方案消融：固定池条件的纯融合计算。

做什么：
- 精确实现统一计算式：
    B = Z100(x)，D = Z100(g)，T = C(Z_k(t)-Z_k(p))，Ev = C(Z_k(v)-Z_k(p[:k]))，
    E = pad_to_100(selected Ev 的均值，分母 view_denominator)，J = B + wD(D-B) + wT*T + wE*E；
- 支持全部固定池消融开关：A 的 2^3 组合、V/VN 视角集合、K 的 mask/local/lock/view、
  W 的权重与截断/残差形式、G 的排序器/损失/种子子集、H 的单模型排序与 H-delta 替换 T；
- 提供 G 条件从种子缓存重建 x/g 的融合辅助，以及 A 的交互与 Shapley 分析；
- 所有输入按原始前百基线位置对齐；退化行按计划令对应修正为零并计数。

关键约束：
- 纯函数，不读写文件、不读取标签、不访问 Dev；所有排序用 float64 稳定降序，
  最终分数按旧格式转 float32；并列按原基线顺序。
- 不重新选择基线前百 I；G 重建也按原始 I 截取。
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.top100_ablation import ALL_VIEW_IDS, BASE_DEPTH, DEFAULT_VIEW_IDS, VIEW_KEYS, resolve_params  # noqa: E402
from policy import joint_gbm as GBM  # noqa: E402

STD_EPS = 1e-6
CLIP_DEFAULT = 2.0
__all__ = [
    'STD_EPS', 'zscore_rows', 'clip', 'compose_condition', 'prepare_ranker_arrays',
    'shapley_decomposition', 'interaction_table', 'combine_view_scores',
]


def zscore_rows(values: Any, eps: float = STD_EPS) -> tuple[np.ndarray, np.ndarray]:
    """最后一维总体标准化 (x-mean)/std (ddof=0)；std<eps 的行返回 0 并标记退化。"""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim < 1:
        raise ValueError('zscore_rows 输入至少一维')
    if arr.shape[-1] == 0:
        raise ValueError('zscore_rows 最后一维不能为 0')
    if arr.size and not np.isfinite(arr).all():
        raise ValueError('zscore_rows 输入含非有限值')
    mean = arr.mean(axis=-1, keepdims=True)
    std = arr.std(axis=-1, keepdims=True)
    deg = std < float(eps)
    safe = np.where(deg, 1.0, std)
    z = np.where(deg, 0.0, (arr - mean) / safe)
    return z, np.asarray(deg[..., 0], dtype=bool)


def clip(values: Any, bound: float | None) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if bound is None:
        return arr
    b = float(bound)
    if b <= 0:
        raise ValueError(f'clip 边界必须为正: {bound}')
    return np.clip(arr, -b, b)


def _matrix(values: Any, name: str, width: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != width:
        raise ValueError(f'{name} 形状必须为 (N,{width})，收到 {arr.shape}')
    if arr.size and not np.isfinite(arr).all():
        raise ValueError(f'{name} 含非有限值')
    return arr


def _T_matrix(t: np.ndarray, p: np.ndarray, support: int, norm: int,
              clip_bound: float | None, residual: bool) -> tuple[np.ndarray, dict]:
    """T = clip(Z_norm(t)-Z_norm(p))，只保留前 support 列，其余补零。"""
    if support < 1 or norm < 1 or support > BASE_DEPTH or norm > BASE_DEPTH:
        raise ValueError(f'T 参数非法 support={support} norm={norm}')
    if support > norm:
        raise ValueError(f'T 要求 support<=norm，收到 {support}>{norm}')
    tt = t[:, :norm]
    pp = p[:, :norm]
    zt, deg_t = zscore_rows(tt)
    zp, deg_p = zscore_rows(pp)
    deg = deg_t | deg_p
    raw = (zt - zp) if residual else zt
    out = clip(raw, clip_bound)
    out[deg, :] = 0.0
    if support < norm:
        out[:, support:] = 0.0
    full = np.zeros_like(t, dtype=np.float64)
    full[:, :norm] = out
    counts = {
        'adapter_degenerate_rows': int(deg_t.sum()),
        'p_degenerate_rows': int(deg_p.sum()),
        'T_degenerate_rows': int(deg.sum()),
    }
    return full, counts


def _view_E_matrix(views: Mapping[str, np.ndarray], view_keys: Sequence[str], p: np.ndarray,
                   support: int, norm: int, clip_bound: float | None,
                   residual: bool, denominator: int) -> tuple[np.ndarray, dict]:
    """E = pad_to_100(Σ_selected Ev / denominator)，每个 Ev 仅前 support 列，
    在 norm 列上做 Z；缺失视角贡献 0，分母不变。"""
    n = p.shape[0]
    if not view_keys:
        return np.zeros((n, BASE_DEPTH), dtype=np.float64), {
            'selected_views': [], 'view_degenerate': {}, 'nonzero_rows': 0,
        }
    if support < 1 or norm < 1 or norm > 30 or support > norm:
        raise ValueError(f'视角参数非法 support={support} norm={norm}')
    acc = np.zeros((n, 30), dtype=np.float64)
    deg_counts: dict[str, int] = {}
    union_deg = np.zeros(n, dtype=bool)
    for key in view_keys:
        if key not in views:
            raise ValueError(f'缺少视角原始分: {key}')
        v = _matrix(views[key], f'view[{key}]', 30)
        if v.shape[0] != n:
            raise ValueError(f'view[{key}] 行数 {v.shape[0]} != {n}')
        vv = v[:, :norm]
        pp = p[:, :norm]
        zv, deg_v = zscore_rows(vv)
        zp, deg_p = zscore_rows(pp)
        deg = deg_v | deg_p
        raw = (zv - zp) if residual else zv
        out = clip(raw, clip_bound)
        out[deg, :] = 0.0
        if support < norm:
            out[:, support:] = 0.0
        pad = np.zeros((n, 30), dtype=np.float64)
        pad[:, :norm] = out
        acc += pad
        deg_counts[key] = int(deg.sum())
        union_deg |= deg
    acc /= float(denominator)
    full = np.zeros((n, BASE_DEPTH), dtype=np.float64)
    full[:, :30] = acc
    return full, {
        'selected_views': list(view_keys),
        'view_degenerate': deg_counts,
        'view_union_degenerate_rows': int(union_deg.sum()),
        'nonzero_rows': int((np.abs(full) > 0).any(axis=1).sum()),
    }


def combine_view_scores(views: Mapping[str, np.ndarray], selected: Sequence[str],
                        denominator: int) -> np.ndarray:
    """仅对原始视角分按给定分母取平均（用于诊断）。"""
    n = next(iter(views.values())).shape[0]
    acc = np.zeros((n, 30), dtype=np.float64)
    for key in selected:
        acc += np.asarray(views[key], dtype=np.float64)
    return acc / float(denominator)


def compose_condition(cfg: Mapping[str, Any] | None, row: Mapping[str, Any] | None,
                      arrays: Mapping[str, Any], *, params: Mapping[str, Any] | None = None,
                      x: Any | None = None, g: Any | None = None,
                      p: Any | None = None, t: Any | None = None,
                      views: Mapping[str, Any] | None = None,
                      p_for_T: Any | None = None, t_for_T: Any | None = None,
                      rank_score: Any | None = None) -> dict:
    """按行参数/显式参数生成一个条件在一个域上的 order_local 与 final_score。

    arrays 需含 x,g,p,t,views；x/g/p/t 可通过关键字覆盖。``p_for_T``/``t_for_T`` 用于
    H-delta（仅替换 T 的输入）；``rank_score`` 用于 H 的已选单模型排序分。
    """
    if params is None:
        if cfg is None or row is None:
            raise ValueError('compose_condition 需要 params 或 (cfg,row)')
        params = resolve_params(cfg, row)
    src = dict(arrays)
    if x is not None:
        src['x'] = x
    if g is not None:
        src['g'] = g
    if p is not None:
        src['p'] = p
    if t is not None:
        src['t'] = t
    if views is not None:
        src['views'] = views
    x_arr = _matrix(src['x'], 'x', BASE_DEPTH)
    g_arr = _matrix(src['g'], 'g', BASE_DEPTH)
    p_arr = _matrix(src['p'], 'p', BASE_DEPTH)
    t_arr = _matrix(src['t'], 't', BASE_DEPTH)
    n = x_arr.shape[0]
    for name, arr in (('g', g_arr), ('p', p_arr), ('t', t_arr)):
        if arr.shape[0] != n:
            raise ValueError(f'{name} 行数 {arr.shape[0]} != {n}')
    view_map = {k: _matrix(v, f'view[{k}]', 30) for k, v in (src.get('views') or {}).items()}
    for k, arr in view_map.items():
        if arr.shape[0] != n:
            raise ValueError(f'view[{k}] 行数 {arr.shape[0]} != {n}')

    # H 单模型排序：按原始前百分数排序，不进入联合公式
    if params.get('rank_only') is not None:
        mode = str(params['rank_only'])
        if rank_score is not None:
            score = _matrix(rank_score, 'rank_score', BASE_DEPTH)
        elif mode == 'plain':
            score = p_arr
        elif mode == 'lora':
            score = t_arr
        else:
            raise ValueError(f'rank_only 非法: {mode!r}')
        order = np.argsort(-score, axis=1, kind='stable').astype(np.int64)
        return {
            'order_local': order,
            'order_pool': None,
            'final_score': score.astype(np.float32),
            'movable_depth': BASE_DEPTH,
            'order_mode': 'rank_only',
            'counts': {'rows': int(n), 'rank_only': mode},
            'components': {'rank_score': score},
            'params': dict(params),
        }

    pE = p_arr if src.get('p_for_E') is None else _matrix(src['p_for_E'], 'p_for_E', BASE_DEPTH)
    pT = _matrix(p_for_T, 'p_for_T', BASE_DEPTH) if p_for_T is not None else p_arr
    tT = _matrix(t_for_T, 't_for_T', BASE_DEPTH) if t_for_T is not None else t_arr
    if pT.shape[0] != n or tT.shape[0] != n:
        raise ValueError('p_for_T/t_for_T 行数不一致')

    B, deg_base = zscore_rows(x_arr)
    D, deg_d = zscore_rows(g_arr)
    T, t_counts = _T_matrix(
        tT, pT, int(params['adapter_support']), int(params['adapter_norm']),
        params.get('clipT'), bool(params['residualT']))
    selected = [str(k) for k in params['views']]
    E, e_counts = _view_E_matrix(
        view_map, selected, pE, int(params['view_support']), int(params['view_norm']),
        params.get('clipE'), bool(params['residualE']), int(params['view_denominator']))

    wD = float(params['wD'])
    wT = float(params['wT'])
    wE = float(params['wE'])
    disc_corr = wD * (D - B)
    disc_corr[deg_d, :] = 0.0
    J = B + disc_corr + wT * T + wE * E
    if not np.isfinite(J).all():
        raise ValueError('J 含非有限值')
    active = int(params['movable_prefix'])
    if active < 1 or active > BASE_DEPTH:
        raise ValueError(f'movable_prefix 非法: {active}')
    if active == BASE_DEPTH:
        order = np.argsort(-J, axis=1, kind='stable').astype(np.int64)
        order_mode = 'full'
    else:
        order = np.empty((n, BASE_DEPTH), dtype=np.int64)
        if n:
            order[:, :active] = np.argsort(-J[:, :active], axis=1, kind='stable').astype(np.int64)
            order[:, active:] = np.arange(active, BASE_DEPTH, dtype=np.int64)[None, :]
        order_mode = f'prefix_lock_{active}'
    if deg_base.any():
        identity = np.arange(BASE_DEPTH, dtype=np.int64)
        order[deg_base, :] = identity[None, :]
    counts = {
        'rows': int(n),
        'baseline_degenerate_rows': int(deg_base.sum()),
        'discount_degenerate_rows': int(deg_d.sum()),
        'correction_zero_rows': int((deg_base | deg_d).sum()),
        **t_counts,
        **e_counts,
        'nonzero_T_rows': int((np.abs(T) > 0).any(axis=1).sum()),
        'nonzero_E_rows': int((np.abs(E) > 0).any(axis=1).sum()),
        'nonzero_D_correction_rows': int((np.abs(disc_corr) > 0).any(axis=1).sum()),
        'D_equals_B_rows': int((np.abs(D - B) <= 1e-12).all(axis=1).sum()),
    }
    return {
        'order_local': order,
        'order_pool': None,
        'final_score': J.astype(np.float32),
        'movable_depth': active,
        'order_mode': order_mode,
        'counts': counts,
        'components': {'B': B, 'D': D, 'T': T, 'E': E, 'disc_correction': disc_corr, 'J64': J},
        'params': dict(params),
    }


def _fuse_selected(sr: np.ndarray, lg: np.ndarray, seed_indices: Sequence[int],
                   w_sr: float, w_lg: float) -> np.ndarray:
    selected_sr = [sr[i] for i in seed_indices]
    selected_lg = [lg[i] for i in seed_indices]
    comp = GBM.fuse_components(selected_sr, selected_lg,
                               {'fusion': {'setrank_weight': float(w_sr),
                                           'lgbm_weight': float(w_lg)}})
    return np.asarray(comp['fused'], dtype=np.float32)


def prepare_ranker_arrays(cfg: Mapping[str, Any], params: Mapping[str, Any],
                          inputs: Mapping[str, Any], row_id: str | None = None) -> dict:
    """按 G 参数从种子缓存重建 x/g；非 G 行直接返回缓存值。

    inputs 需含 baseline、x、g、replay、discount_seeds。返回 {'x','g','audit'}。
    """
    seed_to_idx = {42: 0, 43: 1, 44: 2}
    seeds = [int(s) for s in params['ranker_seeds']]
    if any(s not in seed_to_idx for s in seeds):
        raise ValueError(f'未知种子: {seeds}')
    idx = [seed_to_idx[s] for s in seeds]
    w_sr = float(params['setrank_weight'])
    w_lg = float(params['lgbm_weight'])
    aux = str(params['auxiliary_loss'])
    defaults = cfg['defaults']
    is_default_seed = list(params['ranker_seeds']) == list(defaults['ranker_seeds'])
    is_default_fuse = abs(w_sr - float(defaults['setrank_weight'])) < 1e-15 and \
        abs(w_lg - float(defaults['lgbm_weight'])) < 1e-15
    is_default_aux = aux == defaults['auxiliary_loss']
    if is_default_seed and is_default_fuse and is_default_aux:
        return {'x': np.asarray(inputs['x'], dtype=np.float32),
                'g': np.asarray(inputs['g'], dtype=np.float32),
                'audit': {'mode': 'cached', 'reconstructed': False}}
    base = inputs['baseline']
    I = np.asarray(base['base_index'], dtype=np.int64)
    replay = inputs['replay']
    sr = np.asarray(replay['setrank_seed_scores'], dtype=np.float64)
    lg = np.asarray(replay['lgbm_seed_scores'], dtype=np.float64)
    x150 = _fuse_selected(sr, lg, idx, w_sr, w_lg)
    x = np.take_along_axis(x150.astype(np.float64), I, axis=1).astype(np.float32)
    audit = {'mode': 'reconstructed', 'reconstructed': True, 'seeds': seeds,
             'weights': {'setrank': w_sr, 'lgbm': w_lg}, 'auxiliary_loss': aux}
    if aux == 'discount_pair':
        disc = np.asarray(inputs['discount_seeds']['discount_seed_scores'], dtype=np.float64)
        g150 = _fuse_selected(disc, lg, idx, w_sr, w_lg)
        g = np.take_along_axis(g150.astype(np.float64), I, axis=1).astype(np.float32)
        audit['branch'] = 'discount_pair_seeds_reconstructed'
    elif aux == 'first_hit':
        if not (is_default_seed and is_default_fuse):
            raise ValueError('first_hit 仅支持默认种子与默认融合权重（矩阵 G-hit）')
        # 复用 R/cache/loss_fused/first_hit 的 b_new_100（已按原始 I 截取）
        g = np.asarray(inputs['g_first_hit'] if 'g_first_hit' in inputs else inputs['g'],
                       dtype=np.float32)
        audit['branch'] = 'first_hit_cache'
    else:
        raise ValueError(f'未知 auxiliary_loss: {aux}')
    if row_id is not None:
        audit['row_id'] = row_id
    return {'x': x, 'g': g, 'audit': audit}


def _id_to_bits(row_id: str) -> tuple[int, int, int]:
    mid = str(row_id)
    if not mid.startswith('A') or len(mid) != 4 or any(c not in '01' for c in mid[1:]):
        raise ValueError(f'不是 A 组合行: {mid}')
    return int(mid[1]), int(mid[2]), int(mid[3])


def shapley_decomposition(values: Mapping[str, float]) -> dict:
    """对 A 的 2^3 宏平均做 Shapley 分摊；键为 3 位位串 '000'..'111'。"""
    def f(bits: tuple[int, int, int]) -> float:
        key = ''.join(str(b) for b in bits)
        if key not in values:
            raise KeyError(f'缺少组合 {key}')
        return float(values[key])

    items = (0, 1, 2)
    contrib = {i: 0.0 for i in items}
    perms = list(itertools.permutations(items))
    for perm in perms:
        state = [0, 0, 0]
        prev = f(tuple(state))
        for i in perm:
            state[i] = 1
            cur = f(tuple(state))
            contrib[i] += (cur - prev) / len(perms)
            prev = cur
    names = ('D', 'T', 'E')
    total = f((1, 1, 1)) - f((0, 0, 0))
    summed = sum(contrib.values())
    return {
        'shapley': {names[i]: float(contrib[i]) for i in items},
        'sum': float(summed),
        'total': float(total),
        'identity_residual': float(summed - total),
        'identity_ok': bool(abs(summed - total) <= 1e-10),
        'values': {k: float(v) for k, v in values.items()},
    }


def interaction_table(values: Mapping[str, float]) -> dict:
    """输出 2^3 设计的每项边际差与两两交互。"""
    def f(d: int, a: int, e: int) -> float:
        key = f'{d}{a}{e}'
        if key not in values:
            raise KeyError(f'缺少组合 {key}')
        return float(values[key])

    names = ('D', 'T', 'E')
    marginals = {}
    for idx, name in enumerate(names):
        states = []
        rem = [j for j in range(3) if j != idx]
        for others in itertools.product((0, 1), repeat=2):
            bits = [0, 0, 0]
            bits[rem[0]], bits[rem[1]] = others
            bits[idx] = 1
            on = f(*bits)
            bits[idx] = 0
            off = f(*bits)
            states.append({'other': {'d': others[0] if idx != 0 else None,
                                     'a': others[1] if idx == 0 else None} if False else others,
                           'gain': on - off})
        gains = [s['gain'] for s in states]
        marginals[name] = {
            'by_other_state': states,
            'mean': float(np.mean(gains)),
            'min': float(min(gains)),
            'max': float(max(gains)),
            'reversed': bool(any(g < 0 for g in gains)),
        }
    interactions = {}
    for i, j in itertools.combinations(range(3), 2):
        remaining = 3 - i - j
        vals = {}
        for state in (0, 1):
            bits = [0, 0, 0]
            bits[remaining] = state
            v00 = f(*bits)
            bits[i] = 1
            v10 = f(*bits)
            bits[j] = 1
            v11 = f(*bits)
            bits[i] = 0
            v01 = f(*bits)
            vals[str(state)] = float(v11 - v10 - v01 + v00)
        interactions[f'{names[i]}x{names[j]}'] = vals
    return {'marginals': marginals, 'interactions': interactions,
            'values': {k: float(v) for k, v in values.items()}}
