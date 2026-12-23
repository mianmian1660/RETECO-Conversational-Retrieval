"""百篇候选重排十组方案的纯融合函数。

做什么：
- 对固定基线前 100/30 篇做行内总体标准化（ddof=0）、截断修正与稳定排序；
- 严格按执行计划公式组合十组方法，输出相对基线局部位置的顺序和按基线位置存储的分数；
- 仅接收分数、候选映射与视角/适配器分数，不接收任何标签、答案或指标。

关键约束：
- 纯函数：不读写文件、不访问网络、不依赖监督信号；
- 统一分数：Z_k 对同一轮基线前 k 篇做总体标准化；C(x)=clip(x,-2,2)；
- 头部组 movable_depth=30，后 70 位逐位不变；百篇组 movable_depth=100；
- 退化（std<1e-6）修正为零并计数；基线退化沿用基线顺序并计数；
- 缺失 joint_evidence 所需组件直接抛 ValueError，禁止当作 0。
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Mapping, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.top100 import (  # noqa: E402
    BASE_DEPTH,
    HEAD_DEPTH,
    METHOD_IDS,
    CONTROL_ID,
    TEXT_VIEW_IDS,
    validate_prediction_arrays,
)

__all__ = [
    'METHOD_IDS', 'CONTROL_ID', 'TEXT_VIEW_IDS',
    'zscore_rows', 'clip_correction', 'compute_text_E', 'compute_adapter_T',
    'compose_methods', 'validate_outputs',
]

STD_EPS = 1e-6
CLIP_BOUND = 2.0
TEXT_WEIGHT = 0.25
ADAPTER_WEIGHT = 0.25
JOINT_DISCOUNT_WEIGHT = 0.5
JOINT_ADAPTER_WEIGHT = 0.20
JOINT_VIEWS_WEIGHT = 0.15

# expected_config 中若出现以下固定常量键，则必须与计划一致（未知键忽略）。
_FIXED_CONSTANTS = {
    'clip': CLIP_BOUND,
    'clip_bound': CLIP_BOUND,
    'head_depth': HEAD_DEPTH,
    'head_size': HEAD_DEPTH,
    'head_top_k': HEAD_DEPTH,
    'movable_head': HEAD_DEPTH,
    'top_k': BASE_DEPTH,
    'base_depth': BASE_DEPTH,
    'text_weight': TEXT_WEIGHT,
    'text_correction_weight': TEXT_WEIGHT,
    'weight_text': TEXT_WEIGHT,
    'adapter_weight': ADAPTER_WEIGHT,
    'adapter_correction_weight': ADAPTER_WEIGHT,
    'weight_adapter': ADAPTER_WEIGHT,
    'joint_discount_weight': JOINT_DISCOUNT_WEIGHT,
    'joint_adapter_weight': JOINT_ADAPTER_WEIGHT,
    'joint_views_weight': JOINT_VIEWS_WEIGHT,
}


# --------------------------------------------------------------------------- 数值基元

def _as_float_matrix(values: Any, name: str, width: Optional[int] = None) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f'{name} 必须为二维 (N,K)，收到形状 {arr.shape}')
    if width is not None and arr.shape[1] != width:
        raise ValueError(f'{name} 第二维必须为 {width}，收到形状 {arr.shape}')
    if not np.isfinite(arr).all():
        raise ValueError(f'{name} 含非有限值')
    return arr


def zscore_rows(values: Any, eps: float = STD_EPS
                ) -> tuple[np.ndarray, np.ndarray]:
    """对最后一维做总体标准化 (x-mean)/std（ddof=0）。

    std < eps 的行返回全 0，并在 degenerate 布尔数组中标记 True。
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim < 1:
        raise ValueError('values 至少一维')
    if arr.size and not np.isfinite(arr).all():
        raise ValueError('values 含非有限值')
    if arr.shape[-1] == 0:
        raise ValueError('最后一维长度不能为 0')
    mean = arr.mean(axis=-1, keepdims=True)
    std = arr.std(axis=-1, keepdims=True)
    degenerate = std < float(eps)
    safe = np.where(degenerate, 1.0, std)
    z = np.where(degenerate, 0.0, (arr - mean) / safe)
    return z, np.asarray(degenerate[..., 0], dtype=bool)


def clip_correction(x: Any) -> np.ndarray:
    """逐项裁剪到 [-2, 2]。"""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size and not np.isfinite(arr).all():
        raise ValueError('clip_correction 输入含非有限值')
    return np.clip(arr, -CLIP_BOUND, CLIP_BOUND)


def _text_E_detail(p_top30: Any, v_top30: Any
                   ) -> tuple[np.ndarray, np.ndarray, dict]:
    p = _as_float_matrix(p_top30, 'p_top30', HEAD_DEPTH)
    v = _as_float_matrix(v_top30, 'v_top30', HEAD_DEPTH)
    if p.shape != v.shape:
        raise ValueError(f'v_top30 形状 {v.shape} != p_top30 {p.shape}')
    z_v, deg_v = zscore_rows(v)
    z_p, deg_p = zscore_rows(p)
    deg = deg_v | deg_p
    e = clip_correction(z_v - z_p)
    e[deg] = 0.0
    flags = {
        'rows': int(p.shape[0]),
        'degenerate_rows': int(deg.sum()),
        'view_degenerate': int(deg_v.sum()),
        'baseline_degenerate': int(deg_p.sum()),
    }
    return e, deg, flags


def compute_text_E(p_top30: Any, v_top30: Any) -> tuple[np.ndarray, dict]:
    """文本视角修正 E = C(Z_30(v) - Z_30(p))；任一方退化则该行 E=0 并计数。"""
    e, _deg, flags = _text_E_detail(p_top30, v_top30)
    return e, flags


def _adapter_T_detail(t_100: Any, p_100: Any
                      ) -> tuple[np.ndarray, np.ndarray, dict]:
    t = _as_float_matrix(t_100, 'adapter_t', BASE_DEPTH)
    p = _as_float_matrix(p_100, 'p', BASE_DEPTH)
    if t.shape != p.shape:
        raise ValueError(f'适配器分数形状 {t.shape} != 基线 p 形状 {p.shape}')
    z_t, deg_t = zscore_rows(t)
    z_p, deg_p = zscore_rows(p)
    deg = deg_t | deg_p
    corr = clip_correction(z_t - z_p)
    corr[deg] = 0.0
    flags = {
        'rows': int(t.shape[0]),
        'degenerate_rows': int(deg.sum()),
        'adapter_degenerate': int(deg_t.sum()),
        'baseline_degenerate': int(deg_p.sum()),
    }
    return corr, deg, flags


def compute_adapter_T(t_100: Any, p_100: Any) -> tuple[np.ndarray, dict]:
    """适配器修正 T = C(Z_100(t) - Z_100(p))；退化行 T=0 并计数。"""
    t, _deg, flags = _adapter_T_detail(t_100, p_100)
    return t, flags


def _check_expected_config(expected_config: Optional[Mapping[str, Any]]) -> None:
    if expected_config is None:
        return
    if not isinstance(expected_config, Mapping):
        raise ValueError('expected_config 必须为映射或 None')
    stack: list[Any] = [expected_config]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        if not isinstance(node, Mapping):
            continue
        if id(node) in seen:
            continue
        seen.add(id(node))
        for key, value in node.items():
            if key in _FIXED_CONSTANTS:
                try:
                    number = float(value)
                except (TypeError, ValueError) as error:
                    raise ValueError(f'expected_config.{key} 非数值: {value!r}') from error
                if abs(number - float(_FIXED_CONSTANTS[key])) > 1e-12:
                    raise ValueError(
                        f'expected_config.{key}={value!r} 与固定常量 '
                        f'{_FIXED_CONSTANTS[key]} 不一致')
            elif isinstance(value, Mapping):
                stack.append(value)


def _validate_base_inputs(base_index: Any, base_score: Any, p: Any
                          ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    base_idx = np.asarray(base_index)
    if base_idx.ndim != 2 or base_idx.shape[1] != BASE_DEPTH:
        raise ValueError(f'base_index 形状必须为 (N,{BASE_DEPTH})，收到 {base_idx.shape}')
    if not np.issubdtype(base_idx.dtype, np.integer):
        raise ValueError('base_index 必须为整数类型')
    base_idx = base_idx.astype(np.int64)
    if base_idx.size:
        if (base_idx < 0).any():
            raise ValueError('base_index 含负下标')
        sorted_idx = np.sort(base_idx, axis=1)
        if (sorted_idx[:, 1:] == sorted_idx[:, :-1]).any():
            raise ValueError('base_index 每行原候选下标必须唯一')
    score = _as_float_matrix(base_score, 'base_score', BASE_DEPTH)
    p_arr = _as_float_matrix(p, 'p', BASE_DEPTH)
    if score.shape != base_idx.shape or p_arr.shape != base_idx.shape:
        raise ValueError(
            f'base_score/p 形状必须与 base_index 一致: '
            f'{score.shape}/{p_arr.shape} vs {base_idx.shape}')
    return base_idx, score, p_arr


def _counts(correction_zero: int, baseline_degenerate: int,
            extras: Optional[Mapping[str, Any]] = None) -> dict:
    out: dict[str, Any] = {
        'correction_zero': int(correction_zero),
        'baseline_degenerate': int(baseline_degenerate),
        'component_missing': 0,
    }
    if extras:
        out.update(dict(extras))
    return out


def _pack(order: np.ndarray, final_score: np.ndarray, movable_depth: int,
          counts: Mapping[str, Any]) -> dict:
    order_i = np.asarray(order, dtype=np.int64)
    final = np.asarray(final_score, dtype=np.float32)
    if not np.isfinite(final).all():
        raise ValueError('final_score 含非有限值')
    return {
        'order_local': order_i,
        'final_score': final,
        'movable_depth': int(movable_depth),
        'counts': dict(counts),
    }


# --------------------------------------------------------------------------- 十组组合

def _head_order(head_score: np.ndarray, n_rows: int) -> np.ndarray:
    order = np.empty((n_rows, BASE_DEPTH), dtype=np.int64)
    if n_rows:
        order[:, :HEAD_DEPTH] = np.argsort(-head_score, axis=1, kind='stable')
        order[:, HEAD_DEPTH:] = np.arange(HEAD_DEPTH, BASE_DEPTH, dtype=np.int64)
    return order


def _head_final_score(head_score: np.ndarray, b: np.ndarray) -> np.ndarray:
    final = np.empty_like(b, dtype=np.float64)
    final[:, :HEAD_DEPTH] = head_score
    final[:, HEAD_DEPTH:] = b[:, HEAD_DEPTH:]
    return final


def compose_methods(base_index: Any, base_score: Any, p: Any,
                    views: Optional[Mapping[str, Any]] = None,
                    adapter_t: Any = None,
                    b_discount: Any = None,
                    b_first_hit: Any = None,
                    expected_config: Optional[Mapping[str, Any]] = None,
                    allow_partial: bool = False) -> dict:
    """按计划公式组合方法顺序与分数。

    输入均按基线前百位置对齐：
    - base_index: (N,100) 基线降序对应的原 150 列零基下标；
    - base_score, p: (N,100)；
    - views: dict，键为 TEXT_VIEW_IDS，值各 (N,30) 原始分；
    - adapter_t: (N,100)；b_discount / b_first_hit: (N,100)。
    返回 {方法名: {order_local, final_score, movable_depth, counts}}。
    ``order_local`` 是最终顺序相对基线位置的局部下标排列；
    ``final_score`` 始终按基线位置存储（不重排到最终顺序）。
    """
    _check_expected_config(expected_config)
    base_idx, base_score_arr, p_arr = _validate_base_inputs(base_index, base_score, p)
    n_rows = base_idx.shape[0]

    views_present = views is not None
    view_arrays: dict[str, np.ndarray] = {}
    if views_present:
        if not isinstance(views, Mapping):
            raise ValueError('views 必须为映射')
        unknown_views = [key for key in views if key not in TEXT_VIEW_IDS]
        if unknown_views:
            raise ValueError(f'views 含未知文本视角: {unknown_views}')
        for key in TEXT_VIEW_IDS:
            if key not in views:
                continue
            arr = _as_float_matrix(views[key], f'views[{key}]', HEAD_DEPTH)
            if arr.shape[0] != n_rows:
                raise ValueError(f'views[{key}] 行数 {arr.shape[0]} != {n_rows}')
            view_arrays[key] = arr
    adapter_arr = None
    if adapter_t is not None:
        adapter_arr = _as_float_matrix(adapter_t, 'adapter_t', BASE_DEPTH)
        if adapter_arr.shape[0] != n_rows:
            raise ValueError(f'adapter_t 行数 {adapter_arr.shape[0]} != {n_rows}')
    discount_arr = None
    if b_discount is not None:
        discount_arr = _as_float_matrix(b_discount, 'b_discount', BASE_DEPTH)
        if discount_arr.shape[0] != n_rows:
            raise ValueError(f'b_discount 行数 {discount_arr.shape[0]} != {n_rows}')
    first_hit_arr = None
    if b_first_hit is not None:
        first_hit_arr = _as_float_matrix(b_first_hit, 'b_first_hit', BASE_DEPTH)
        if first_hit_arr.shape[0] != n_rows:
            raise ValueError(f'b_first_hit 行数 {first_hit_arr.shape[0]} != {n_rows}')

    all_views_present = views_present and all(key in view_arrays for key in TEXT_VIEW_IDS)
    joint_missing: list[str] = []
    if not all_views_present:
        joint_missing.append('views')
    if adapter_arr is None:
        joint_missing.append('adapter_t')
    if discount_arr is None:
        joint_missing.append('b_discount')
    # 允许按单组调用（pipeline 逐方法组装）：缺失组件只影响依赖它的方法。
    # 但若同时提供了两组及以上 joint 依赖却仍缺组件，视为 joint_evidence 缺失组件，
    # 必须报错而非把缺失当作 0；allow_partial=True 时降级为跳过缺失方法。
    family_groups = sum([
        bool(view_arrays),
        adapter_arr is not None,
        discount_arr is not None,
    ])
    if not allow_partial and joint_missing and family_groups >= 2:
        raise ValueError(
            f'joint_evidence 缺少必需组件，禁止视为 0: {joint_missing}')

    identity = np.arange(BASE_DEPTH, dtype=np.int64)
    identity_rows = np.tile(identity, (n_rows, 1))

    b, deg_base = zscore_rows(base_score_arr)
    n_deg_base = int(deg_base.sum())
    results: dict[str, dict] = {}

    # 无交换对照：直接固定基线顺序，分数为 B=Z_100(b)。
    results[CONTROL_ID] = _pack(
        identity_rows.copy(), b, BASE_DEPTH,
        _counts(0, n_deg_base))

    # ---- 折扣加权 / 首位优先：直接对 Z_100(b_new) 排序
    def _direct_order(z: np.ndarray, deg: np.ndarray, extra_key: str
                      ) -> tuple[np.ndarray, dict]:
        order = np.tile(identity, (n_rows, 1))
        if n_rows:
            order = np.argsort(-z, axis=1, kind='stable').astype(np.int64)
            force_identity = deg | deg_base
            if force_identity.any():
                order[force_identity] = identity
        cnt = _counts(int(deg.sum()), n_deg_base, {extra_key: int(deg.sum())})
        return order, cnt

    if discount_arr is not None:
        z_d, deg_d = zscore_rows(discount_arr)
        order_d, cnt_d = _direct_order(z_d, deg_d, 'discount_degenerate')
        results['discount_pair'] = _pack(order_d, z_d, BASE_DEPTH, cnt_d)

    if first_hit_arr is not None:
        z_f, deg_f = zscore_rows(first_hit_arr)
        order_f, cnt_f = _direct_order(z_f, deg_f, 'first_hit_degenerate')
        results['first_hit'] = _pack(order_f, z_f, BASE_DEPTH, cnt_f)

    # ---- 四种文本单项（只动前 30）
    def _head_from_E(e: np.ndarray, correction_zero: int, extras: Mapping[str, Any]
                     ) -> dict:
        head_score = b[:, :HEAD_DEPTH] + TEXT_WEIGHT * e
        order = _head_order(head_score, n_rows)
        if n_rows and deg_base.any():
            order[deg_base] = identity
        final = _head_final_score(head_score, b)
        return _pack(order, final, HEAD_DEPTH,
                     _counts(correction_zero, n_deg_base, extras))

    for key in TEXT_VIEW_IDS:
        if key not in view_arrays:
            continue
        e_v, _deg_v, flags_v = _text_E_detail(p_arr[:, :HEAD_DEPTH],
                                              view_arrays[key])
        results[key] = _head_from_E(
            e_v, flags_v['degenerate_rows'],
            {'view_degenerate': flags_v['view_degenerate'],
             'p_degenerate': flags_v['baseline_degenerate']})
    if all_views_present:
        # 多视角证据融合：四个 E_v 等权平均
        e_list = []
        union_deg = np.zeros(n_rows, dtype=bool)
        view_deg_counts: dict[str, int] = {}
        for key in TEXT_VIEW_IDS:
            e_v, deg_v_union, flags_v = _text_E_detail(
                p_arr[:, :HEAD_DEPTH], view_arrays[key])
            e_list.append(e_v)
            union_deg |= deg_v_union
            view_deg_counts[key] = flags_v['degenerate_rows']
        e_mean = np.mean(np.stack(e_list, axis=0), axis=0)
        results['evidence_mean'] = _head_from_E(
            e_mean, int(union_deg.sum()),
            {'view_degenerate_counts': view_deg_counts})

    # ---- 微调（百篇与仅头部共用同一组百篇统计量 T）
    if adapter_arr is not None:
        t_full, deg_t, flags_t = _adapter_T_detail(adapter_arr, p_arr)
        score_full = b + ADAPTER_WEIGHT * t_full
        order_full = np.tile(identity, (n_rows, 1))
        if n_rows:
            order_full = np.argsort(-score_full, axis=1, kind='stable').astype(np.int64)
            if deg_base.any():
                order_full[deg_base] = identity
        results['hard_negative'] = _pack(
            order_full, score_full, BASE_DEPTH,
            _counts(int(deg_t.sum()), n_deg_base,
                    {'adapter_degenerate': flags_t['adapter_degenerate'],
                     'p_degenerate': flags_t['baseline_degenerate']}))
        head_score_t = b[:, :HEAD_DEPTH] + ADAPTER_WEIGHT * t_full[:, :HEAD_DEPTH]
        order_head_t = _head_order(head_score_t, n_rows)
        if n_rows and deg_base.any():
            order_head_t[deg_base] = identity
        final_head_t = _head_final_score(head_score_t, b)
        results['hard_negative_head'] = _pack(
            order_head_t, final_head_t, HEAD_DEPTH,
            _counts(int(deg_t.sum()), n_deg_base,
                    {'adapter_degenerate': flags_t['adapter_degenerate'],
                     'p_degenerate': flags_t['baseline_degenerate']}))

    # ---- 联合证据：要求 b_discount/adapter_t/四个 views 全部存在
    joint_ready = (all_views_present and adapter_arr is not None
                   and discount_arr is not None)
    if joint_ready:
        t_full, deg_t, flags_t = _adapter_T_detail(adapter_arr, p_arr)
        e_list = []
        union_view_deg = np.zeros(n_rows, dtype=bool)
        view_deg_counts = {}
        for key in TEXT_VIEW_IDS:
            e_v, deg_v_union, flags_v = _text_E_detail(
                p_arr[:, :HEAD_DEPTH], view_arrays[key])
            e_list.append(e_v)
            union_view_deg |= deg_v_union
            view_deg_counts[key] = flags_v['degenerate_rows']
        e_mean = np.mean(np.stack(e_list, axis=0), axis=0)
        e_all = np.zeros((n_rows, BASE_DEPTH), dtype=np.float64)
        e_all[:, :HEAD_DEPTH] = e_mean
        z_d, deg_d = zscore_rows(discount_arr)
        disc_corr = JOINT_DISCOUNT_WEIGHT * (z_d - b)
        disc_corr[deg_d] = 0.0
        final_joint = (b + disc_corr + JOINT_ADAPTER_WEIGHT * t_full
                       + JOINT_VIEWS_WEIGHT * e_all)
        order_joint = np.tile(identity, (n_rows, 1))
        if n_rows:
            order_joint = np.argsort(-final_joint, axis=1, kind='stable').astype(np.int64)
            if deg_base.any():
                order_joint[deg_base] = identity
        union_all_deg = deg_d | deg_t | union_view_deg
        component_zero = int(deg_d.sum() + deg_t.sum()
                             + sum(view_deg_counts.values()))
        results['joint_evidence'] = _pack(
            order_joint, final_joint, BASE_DEPTH,
            _counts(int(union_all_deg.sum()), n_deg_base, {
                'discount_degenerate': int(deg_d.sum()),
                'adapter_degenerate': int(deg_t.sum()),
                'view_degenerate_counts': view_deg_counts,
                'p_adapter_degenerate': flags_t['baseline_degenerate'],
                'correction_zero_components': component_zero,
            }))

    # 输出校验（形状、排列、头部边界与唯一映射）
    base_order = identity_rows
    for name, res in results.items():
        validate_prediction_arrays(res['order_local'], base_idx,
                                   res['movable_depth'], base_order_local=base_order)
    return results


def validate_outputs(order_local: Any, base_index: Any, movable_depth: int,
                     base_order_local: Any = None) -> dict:
    """包装 common.top100.validate_prediction_arrays。"""
    return validate_prediction_arrays(order_local, base_index, movable_depth,
                                      base_order_local=base_order_local)
