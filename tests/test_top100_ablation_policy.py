"""统一融合公式、A/V/VN/K/W/G 开关与 Shapley 的合成测试。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from common import top100_ablation as C  # noqa: E402
from policy import top100_ablation as F  # noqa: E402
from policy import top100_fusion as OLD  # noqa: E402

CFG = C.load_config()
DEFAULTS = CFG['defaults']
OLD_VIEW_IDS = ('query_only', 'current_chunk', 'author_prompt', 'qwen_check')


def _synthetic(seed=0, n=6):
    rng = np.random.default_rng(seed)
    k = 150
    base_index = np.stack([rng.permutation(k)[:100] for _ in range(n)]).astype(np.int64)
    x = np.zeros((n, 100), dtype=np.float32)
    for i in range(n):
        x[i] = np.sort(rng.normal(size=100))[::-1]
    p = rng.normal(size=(n, 100)).astype(np.float32)
    t = rng.normal(size=(n, 100)).astype(np.float32)
    g = rng.normal(size=(n, 100)).astype(np.float32)
    old_views = {v: rng.normal(size=(n, 30)).astype(np.float32) for v in OLD_VIEW_IDS}
    views = {k: old_views[v] for k, v in zip(('U', 'C', 'A', 'Q'), OLD_VIEW_IDS)}
    return base_index, x, g, p, t, old_views, views


def test_matches_old_joint_and_direct_fusion():
    base_index, x, g, p, t, old_views, views = _synthetic(1)
    old = OLD.compose_methods(base_index, x, p, old_views, t, g)
    arr = {'x': x, 'g': g, 'p': p, 't': t, 'views': views}
    ours = F.compose_condition(None, None, arr, params=DEFAULTS)
    assert np.array_equal(old['joint_evidence']['order_local'], ours['order_local'])
    assert np.array_equal(old['joint_evidence']['final_score'], ours['final_score'])
    direct_params = {**DEFAULTS, 'wD': 0.0, 'wT': 0.0, 'wE': 0.0}
    ours_d = F.compose_condition(None, None, arr, params=direct_params)
    assert np.array_equal(old['direct_fusion']['order_local'], ours_d['order_local'])
    assert np.array_equal(old['direct_fusion']['final_score'], ours_d['final_score'])


@pytest.mark.parametrize('rid,subs,override', [
    ('A101', {'t': 'p'}, {'wT': 0.0}),
    ('A110', {'views': 'p'}, {'wE': 0.0}),
    ('A011', {'g': 'x'}, {'wD': 0.0}),
])
def test_matches_old_removal_substitutions(rid, subs, override):
    base_index, x, g, p, t, old_views, views = _synthetic(2)
    old_t = p if subs.get('t') == 'p' else t
    old_views_arg = ({k: p[:, :30] for k in OLD_VIEW_IDS}
                     if subs.get('views') == 'p' else old_views)
    old_g = x if subs.get('g') == 'x' else g
    old = OLD.compose_methods(base_index, x, p, old_views_arg, old_t, old_g)['joint_evidence']
    arr = {'x': x, 'g': g, 'p': p, 't': t, 'views': views}
    ours = F.compose_condition(None, None, arr, params={**DEFAULTS, **override})
    assert np.array_equal(old['order_local'], ours['order_local'])
    assert np.array_equal(old['final_score'], ours['final_score'])


def test_v_and_vn_weights():
    base_index, x, g, p, t, old_views, views = _synthetic(3)
    arr = {'x': x, 'g': g, 'p': p, 't': t, 'views': views}
    full = F.compose_condition(None, None, arr, params=DEFAULTS)
    empty = F.compose_condition(None, None, arr, params={**DEFAULTS, 'views': []})
    a110 = F.compose_condition(None, None, arr, params={**DEFAULTS, 'wE': 0.0})
    assert np.array_equal(empty['final_score'], a110['final_score'])
    v_u = F.compose_condition(None, None, arr, params={**DEFAULTS, 'views': ['U']})
    vn_u = F.compose_condition(None, None, arr,
                               params={**DEFAULTS, 'views': ['U'], 'view_denominator': 3})
    # denominator 3 -> E 是 Ev/3 而非 Ev/4，即 VN 的 E 是 V 的 4/3 倍
    assert np.abs(v_u['components']['E'] - 0.75 * vn_u['components']['E']).max() < 1e-12
    # V-UCA 只去掉 Q：分母仍 4
    v_uca = F.compose_condition(None, None, arr, params={**DEFAULTS, 'views': ['U', 'C', 'A']})
    assert v_uca['counts']['selected_views'] == ['U', 'C', 'A']
    assert full['counts']['selected_views'] == ['U', 'C', 'A', 'Q']


def test_k_mask_local_and_lock():
    base_index, x, g, p, t, old_views, views = _synthetic(4)
    arr = {'x': x, 'g': g, 'p': p, 't': t, 'views': views}
    full = F.compose_condition(None, None, arr, params=DEFAULTS)
    mask10 = F.compose_condition(None, None, arr,
                                 params={**DEFAULTS, 'adapter_support': 10})
    assert np.allclose(mask10['components']['T'][:, :10], full['components']['T'][:, :10])
    assert np.all(mask10['components']['T'][:, 10:] == 0)
    local10 = F.compose_condition(None, None, arr,
                                  params={**DEFAULTS, 'adapter_support': 10, 'adapter_norm': 10})
    assert np.all(local10['components']['T'][:, 10:] == 0)
    # mask 与 local 的差别仅在标准化范围：mask 前10项与 full 一致，local 与 full 不同
    assert not np.array_equal(local10['components']['T'][:, :10], full['components']['T'][:, :10])
    # K-lock10：Top10 集合与直接基线的 Top10 集合相同，仅内部换位
    lock10 = F.compose_condition(None, None, arr, params={**DEFAULTS, 'movable_prefix': 10})
    assert lock10['movable_depth'] == 10
    for i in range(len(x)):
        assert np.array_equal(lock10['order_local'][i, 10:], np.arange(10, 100))
        assert set(lock10['order_local'][i, :10].tolist()) == set(range(10))
        assert np.array_equal(lock10['order_local'][i, :10],
                              np.argsort(-full['components']['J64'][i, :10], kind='stable'))
    # K-mask10 允许后 90 位参与重排（与 lock10 不同）
    assert not np.array_equal(mask10['order_local'][:, 10:], np.tile(np.arange(10, 100), (len(x), 1)))


def test_k_view_support_and_w_variants():
    base_index, x, g, p, t, old_views, views = _synthetic(5)
    arr = {'x': x, 'g': g, 'p': p, 't': t, 'views': views}
    full = F.compose_condition(None, None, arr, params=DEFAULTS)
    v10 = F.compose_condition(None, None, arr,
                              params={**DEFAULTS, 'view_support': 10, 'view_norm': 10})
    assert np.all(v10['components']['E'][:, 10:] == 0)
    assert np.all(full['components']['E'][:, 30:] == 0)
    # 截断关闭：修正可能超出 [-2,2]；残差关闭：absT 使用 Z(t) 不减去 p
    free_t = F.compose_condition(None, None, arr, params={**DEFAULTS, 'clipT': None})
    assert np.abs(free_t['components']['T']).max() > 2.0
    assert np.abs(full['components']['T']).max() <= 2.0 + 1e-12
    abs_t = F.compose_condition(None, None, arr, params={**DEFAULTS, 'residualT': False})
    assert not np.allclose(abs_t['components']['T'], full['components']['T'])
    free_e = F.compose_condition(None, None, arr, params={**DEFAULTS, 'clipE': None})
    assert np.allclose(free_e['components']['E'][:, 30:], 0)
    abs_e = F.compose_condition(None, None, arr, params={**DEFAULTS, 'residualE': False})
    assert not np.allclose(abs_e['components']['E'], full['components']['E'])


def test_weight_changes_are_applied():
    base_index, x, g, p, t, old_views, views = _synthetic(6)
    arr = {'x': x, 'g': g, 'p': p, 't': t, 'views': views}
    vals = {}
    for rid in ('A111', 'W-Dlow', 'W-Dhigh', 'W-Tlow', 'W-Thigh', 'W-Elow', 'W-Ehigh'):
        row = C.row_by_id(CFG, rid)
        vals[rid] = F.compose_condition(CFG, row, arr)
    assert not np.array_equal(vals['A111']['components']['J64'], vals['W-Dlow']['components']['J64'])
    assert not np.array_equal(vals['A111']['components']['J64'], vals['W-Thigh']['components']['J64'])
    assert np.array_equal(vals['A111']['components']['E'],
                          vals['W-Elow']['components']['E'])  # 权重在最后相乘


def test_degenerate_and_ties_and_nan():
    base_index, x, g, p, t, old_views, views = _synthetic(7)
    x = x.copy(); x[0] = 3.0
    g = g.copy(); g[1] = 2.0
    t = t.copy(); t[2] = 1.0
    views = {k: v.copy() for k, v in views.items()}; views['U'][3] = 0.0
    arr = {'x': x, 'g': g, 'p': p, 't': t, 'views': views}
    res = F.compose_condition(None, None, arr, params=DEFAULTS)
    c = res['counts']
    assert c['baseline_degenerate_rows'] == 1
    assert c['discount_degenerate_rows'] == 1
    assert c['adapter_degenerate_rows'] == 1
    assert c['view_degenerate']['U'] == 1
    # 基线退化行保留原序
    assert np.array_equal(res['order_local'][0], np.arange(100))
    # NaN 直接失败
    bad = x.copy(); bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        F.compose_condition(None, None, {**arr, 'x': bad}, params=DEFAULTS)
    # ties：全相同 J 时稳定按基线顺序
    z = np.ones((1, 100), dtype=np.float32)
    arr_tie = {'x': z, 'g': z, 'p': z, 't': z,
               'views': {k: np.ones((1, 30), dtype=np.float32) for k in views}}
    # 注意 x 全相同会按基线退化处理（std<1e-6）
    rt = F.compose_condition(None, None, arr_tie, params=DEFAULTS)
    assert rt['counts']['baseline_degenerate_rows'] == 1
    assert np.array_equal(rt['order_local'][0], np.arange(100))


def test_h_rank_only_and_delta_T():
    base_index, x, g, p, t, old_views, views = _synthetic(8)
    arr = {'x': x, 'g': g, 'p': p, 't': t, 'views': views}
    rp = F.compose_condition(None, None, arr, params={**DEFAULTS, 'rank_only': 'plain'})
    assert np.array_equal(rp['order_local'],
                          np.argsort(-p.astype(np.float64), axis=1, kind='stable'))
    rl = F.compose_condition(None, None, arr, params={**DEFAULTS, 'rank_only': 'lora'})
    assert np.array_equal(rl['order_local'],
                          np.argsort(-t.astype(np.float64), axis=1, kind='stable'))
    # H-delta：只替换 T，B/D/E 不变
    p_h = p + 0.1
    t_h = t - 0.1
    hd = F.compose_condition(None, None, arr, params={**DEFAULTS, 'adapter_pair_history': 'none'},
                             p_for_T=p_h, t_for_T=t_h)
    base = F.compose_condition(None, None, arr, params=DEFAULTS)
    assert np.array_equal(hd['components']['B'], base['components']['B'])
    assert np.array_equal(hd['components']['D'], base['components']['D'])
    assert np.array_equal(hd['components']['E'], base['components']['E'])
    assert not np.array_equal(hd['components']['T'], base['components']['T'])


def test_shapley_identity_and_interactions():
    values = {'000': 0.70, '100': 0.73, '010': 0.72, '001': 0.705,
              '110': 0.735, '101': 0.728, '011': 0.724, '111': 0.740}
    sh = F.shapley_decomposition(values)
    assert sh['identity_ok']
    assert abs(sh['sum'] - 0.040) < 1e-12
    inter = F.interaction_table(values)
    assert set(inter['interactions']) == {'DxT', 'DxE', 'TxE'}
    assert 'D' in inter['marginals'] and len(inter['marginals']['D']['by_other_state']) == 4


def test_prepare_ranker_arrays_synthetic():
    rng = np.random.default_rng(9)
    n = 3
    base_index = np.stack([rng.permutation(150)[:100] for _ in range(n)]).astype(np.int64)
    sr = rng.normal(size=(3, n, 150)).astype(np.float32)
    lg = rng.normal(size=(3, n, 150)).astype(np.float32)
    disc = rng.normal(size=(3, n, 150)).astype(np.float32)
    x = np.take_along_axis(sr.mean(0) + lg.mean(0), base_index, axis=1).astype(np.float32)
    g = np.take_along_axis(disc.mean(0) + lg.mean(0), base_index, axis=1).astype(np.float32)
    inputs = {'baseline': {'base_index': base_index}, 'x': x, 'g': g,
              'replay': {'setrank_seed_scores': sr, 'lgbm_seed_scores': lg},
              'discount_seeds': {'discount_seed_scores': disc}}
    # 默认参数直接返回缓存
    out = F.prepare_ranker_arrays(CFG, DEFAULTS, inputs)
    assert np.array_equal(out['x'], x) and np.array_equal(out['g'], g)
    # G-tree: 权重 0/1 -> x 与 g 相同
    p_tree = {**DEFAULTS, 'setrank_weight': 0.0, 'lgbm_weight': 1.0}
    out_tree = F.prepare_ranker_arrays(CFG, p_tree, inputs)
    assert np.array_equal(out_tree['x'], out_tree['g'])
    # G-seed42: 仅取单种子；结果与默认不同
    p_s42 = {**DEFAULTS, 'ranker_seeds': [42]}
    out_s42 = F.prepare_ranker_arrays(CFG, p_s42, inputs)
    assert out_s42['audit']['seeds'] == [42]
    assert not np.array_equal(out_s42['x'], x)


def test_interactions_hold_third_factor_fixed():
    # Distinct two-way coefficients, plus a three-way interaction.
    values = {
        f'{d}{t}{e}': d*t + 2*d*e + 3*t*e + 7*d*t*e
        for d in (0, 1) for t in (0, 1) for e in (0, 1)
    }
    assert F.interaction_table(values)['interactions'] == {
        'DxT': {'0': 1, '1': 8},
        'DxE': {'0': 2, '1': 9},
        'TxE': {'0': 3, '1': 10},
    }
