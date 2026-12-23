"""top100 十组纯融合函数：公式、退化计数、边界与缺失组件测试。

运行（仓库根目录）：
    python3 -m unittest tests/test_top100_fusion.py -v
或：
    python3 -m pytest tests/test_top100_fusion.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import common.top100 as T  # noqa: E402
import policy.top100_fusion as F  # noqa: E402


def _inputs(n: int = 4, seed: int = 5) -> dict:
    rng = np.random.default_rng(seed)
    base_index = np.stack([rng.permutation(150)[:100] for _ in range(n)]).astype(np.int64)
    base_score = np.asarray(
        [-np.arange(100, dtype=np.float64) + 0.05 * rng.normal(size=100)
         for _ in range(n)], dtype=np.float32)
    # 保证基线前百分数按位置非增（同分由原位置顺序打破）
    base_score = np.sort(base_score, axis=1)[:, ::-1].astype(np.float32)
    base_score[:, 0] = base_score[:, 1]  # 顶部同分
    p = rng.normal(0.0, 1.5, size=(n, 100)).astype(np.float32)
    views = {key: rng.normal(0.0, 1.0, size=(n, 30)).astype(np.float32)
             for key in T.TEXT_VIEW_IDS}
    adapter_t = rng.normal(0.0, 1.0, size=(n, 100)).astype(np.float32)
    b_discount = rng.normal(0.0, 1.0, size=(n, 100)).astype(np.float32)
    b_first_hit = rng.normal(0.0, 1.0, size=(n, 100)).astype(np.float32)
    return {
        'base_index': base_index, 'base_score': base_score, 'p': p,
        'views': views, 'adapter_t': adapter_t,
        'b_discount': b_discount, 'b_first_hit': b_first_hit,
    }


def _compose(data: dict, **kwargs) -> dict:
    return F.compose_methods(
        data['base_index'], data['base_score'], data['p'],
        views=data.get('views'), adapter_t=data.get('adapter_t'),
        b_discount=data.get('b_discount'), b_first_hit=data.get('b_first_hit'),
        **kwargs)


class Top100FusionTest(unittest.TestCase):
    # ---- 数值基元
    def test_zscore_rows_population_and_degenerate(self):
        values = np.asarray([[1.0, 2.0, 3.0], [5.0, 5.0, 5.0], [0.0, 0.0, 0.0]])
        z, deg = F.zscore_rows(values)
        self.assertAlmostEqual(float(z[0].mean()), 0.0, places=12)
        self.assertAlmostEqual(float(z[0].std(ddof=0)), 1.0, places=12)
        np.testing.assert_allclose(z[0], (values[0] - 2.0) / np.std(values[0]))
        np.testing.assert_array_equal(z[1], np.zeros(3))
        np.testing.assert_array_equal(z[2], np.zeros(3))
        np.testing.assert_array_equal(deg, [False, True, True])
        # 自定义 eps
        nearly = np.asarray([[0.0, 1e-9]])
        z2, deg2 = F.zscore_rows(nearly, eps=1e-6)
        np.testing.assert_array_equal(z2, [[0.0, 0.0]])
        self.assertTrue(bool(deg2[0]))
        with self.assertRaises(ValueError):
            F.zscore_rows([[1.0, np.inf]])

    def test_clip_correction(self):
        out = F.clip_correction(np.asarray([-3.0, -2.0, 0.5, 2.0, 4.0]))
        np.testing.assert_allclose(out, [-2.0, -2.0, 0.5, 2.0, 2.0])

    def test_compute_text_E_formula_and_flags(self):
        rng = np.random.default_rng(1)
        p = rng.normal(size=(3, 30))
        v = rng.normal(size=(3, 30))
        v[1] = 7.0  # 退化视角行
        p[2] = -1.0  # 退化基线行
        e, flags = F.compute_text_E(p, v)
        z_v, _ = F.zscore_rows(v)
        z_p, _ = F.zscore_rows(p)
        expected = np.clip(z_v - z_p, -2.0, 2.0)
        expected[1] = 0.0
        expected[2] = 0.0
        np.testing.assert_allclose(e, expected, atol=1e-12)
        self.assertEqual(flags['rows'], 3)
        self.assertEqual(flags['degenerate_rows'], 2)
        self.assertEqual(flags['view_degenerate'], 1)
        self.assertEqual(flags['baseline_degenerate'], 1)
        with self.assertRaises(ValueError):
            F.compute_text_E(np.zeros((2, 29)), np.zeros((2, 29)))
        with self.assertRaises(ValueError):
            F.compute_text_E(np.zeros((2, 30)), np.zeros((3, 30)))

    def test_compute_adapter_T_formula_and_flags(self):
        rng = np.random.default_rng(2)
        p = rng.normal(size=(3, 100))
        t = rng.normal(size=(3, 100))
        t[0] = 3.0  # 退化适配器行
        p[2] = 0.0  # 退化基线行
        corr, flags = F.compute_adapter_T(t, p)
        z_t, _ = F.zscore_rows(t)
        z_p, _ = F.zscore_rows(p)
        expected = np.clip(z_t - z_p, -2.0, 2.0)
        expected[0] = 0.0
        expected[2] = 0.0
        np.testing.assert_allclose(corr, expected, atol=1e-12)
        self.assertEqual(flags['degenerate_rows'], 2)
        self.assertEqual(flags['adapter_degenerate'], 1)
        self.assertEqual(flags['baseline_degenerate'], 1)
        with self.assertRaises(ValueError):
            F.compute_adapter_T(np.zeros((1, 99)), np.zeros((1, 99)))
        with self.assertRaises(ValueError):
            F.compute_adapter_T(np.zeros((1, 100)), np.zeros((2, 100)))

    # ---- 公式与输出合同
    def test_compose_methods_all_methods_formula(self):
        data = _inputs(n=4)
        results = _compose(data)
        self.assertEqual(set(results), {T.CONTROL_ID} | set(T.METHOD_IDS))
        base = data['base_index']
        n = base.shape[0]
        base_order = np.tile(np.arange(100, dtype=np.int64), (n, 1))
        for name, res in results.items():
            self.assertEqual(res['order_local'].shape, (n, 100), name)
            self.assertEqual(res['order_local'].dtype, np.int64, name)
            self.assertEqual(res['final_score'].shape, (n, 100), name)
            self.assertEqual(res['final_score'].dtype, np.float32, name)
            self.assertIn('correction_zero', res['counts'])
            self.assertIn('baseline_degenerate', res['counts'])
            self.assertIn('component_missing', res['counts'])
            F.validate_outputs(res['order_local'], base, res['movable_depth'], base_order)
        # movable_depth 规范
        for name in ('direct_fusion', 'discount_pair', 'first_hit',
                     'hard_negative', 'joint_evidence'):
            self.assertEqual(results[name]['movable_depth'], 100, name)
        for name in ('query_only', 'current_chunk', 'author_prompt', 'qwen_check',
                     'evidence_mean', 'hard_negative_head'):
            self.assertEqual(results[name]['movable_depth'], 30, name)

        b, _ = F.zscore_rows(data['base_score'])
        p = data['p'].astype(np.float64)
        # direct_fusion
        np.testing.assert_array_equal(results[T.CONTROL_ID]['order_local'], base_order)
        np.testing.assert_allclose(results[T.CONTROL_ID]['final_score'],
                                   b.astype(np.float32), atol=1e-5)
        # discount_pair / first_hit
        for name, arr in (('discount_pair', data['b_discount']),
                          ('first_hit', data['b_first_hit'])):
            z, _ = F.zscore_rows(arr)
            expected_order = np.argsort(-z, axis=1, kind='stable')
            np.testing.assert_array_equal(results[name]['order_local'], expected_order)
            np.testing.assert_allclose(results[name]['final_score'],
                                       z.astype(np.float32), atol=1e-5)
        # 四个文本单项 + 多视角
        z_p30, _ = F.zscore_rows(p[:, :30])
        e_views = {}
        for key in T.TEXT_VIEW_IDS:
            z_v30, _ = F.zscore_rows(data['views'][key].astype(np.float64))
            e = np.clip(z_v30 - z_p30, -2.0, 2.0)
            e_views[key] = e
            head_score = b[:, :30] + 0.25 * e
            expected_head = np.argsort(-head_score, axis=1, kind='stable')
            expected_order = np.concatenate(
                [expected_head, np.tile(np.arange(30, 100), (n, 1))], axis=1)
            np.testing.assert_array_equal(results[key]['order_local'], expected_order)
            expected_final = np.concatenate([head_score, b[:, 30:]], axis=1)
            np.testing.assert_allclose(results[key]['final_score'],
                                       expected_final.astype(np.float32), atol=1e-5)
        e_mean = np.mean(np.stack([e_views[k] for k in T.TEXT_VIEW_IDS], axis=0), axis=0)
        head_mean = b[:, :30] + 0.25 * e_mean
        np.testing.assert_allclose(
            results['evidence_mean']['final_score'][:, :30],
            head_mean.astype(np.float32), atol=1e-5)
        np.testing.assert_allclose(
            results['evidence_mean']['final_score'][:, 30:],
            b[:, 30:].astype(np.float32), atol=1e-5)
        # 微调：T 使用百篇统计量
        z_t, _ = F.zscore_rows(data['adapter_t'].astype(np.float64))
        z_p100, _ = F.zscore_rows(p)
        t_corr = np.clip(z_t - z_p100, -2.0, 2.0)
        full_score = b + 0.25 * t_corr
        np.testing.assert_array_equal(
            results['hard_negative']['order_local'],
            np.argsort(-full_score, axis=1, kind='stable'))
        np.testing.assert_allclose(results['hard_negative']['final_score'],
                                   full_score.astype(np.float32), atol=1e-5)
        head_t = b[:, :30] + 0.25 * t_corr[:, :30]
        expected_head_t = np.argsort(-head_t, axis=1, kind='stable')
        expected_order_t = np.concatenate(
            [expected_head_t, np.tile(np.arange(30, 100), (n, 1))], axis=1)
        np.testing.assert_array_equal(results['hard_negative_head']['order_local'],
                                      expected_order_t)
        expected_final_t = np.concatenate([head_t, b[:, 30:]], axis=1)
        np.testing.assert_allclose(results['hard_negative_head']['final_score'],
                                   expected_final_t.astype(np.float32), atol=1e-5)
        # 联合证据
        z_d, _ = F.zscore_rows(data['b_discount'].astype(np.float64))
        e_all = np.zeros((n, 100))
        e_all[:, :30] = e_mean
        joint_final = (b + 0.5 * (z_d - b) + 0.20 * t_corr + 0.15 * e_all)
        np.testing.assert_array_equal(
            results['joint_evidence']['order_local'],
            np.argsort(-joint_final, axis=1, kind='stable'))
        np.testing.assert_allclose(results['joint_evidence']['final_score'],
                                   joint_final.astype(np.float32), atol=1e-5)

    def test_zero_correction_reproduces_baseline(self):
        data = _inputs(n=5)
        p = data['p']
        data['adapter_t'] = p.copy()
        data['views'] = {key: p[:, :30].copy() for key in T.TEXT_VIEW_IDS}
        data['b_discount'] = data['base_score'].copy()
        data['b_first_hit'] = data['base_score'].copy()
        results = _compose(data)
        b, deg = F.zscore_rows(data['base_score'])
        self.assertFalse(deg.any())
        identity = np.tile(np.arange(100, dtype=np.int64), (p.shape[0], 1))
        for name, res in results.items():
            np.testing.assert_array_equal(res['order_local'], identity, err_msg=name)
            np.testing.assert_allclose(res['final_score'], b.astype(np.float32),
                                       atol=1e-5, err_msg=name)
            self.assertEqual(res['counts']['correction_zero'], 0, name)
            self.assertEqual(res['counts']['baseline_degenerate'], 0, name)
            self.assertEqual(res['counts']['component_missing'], 0, name)
        np.testing.assert_array_equal(results['joint_evidence']['order_local'],
                                      results[T.CONTROL_ID]['order_local'])

    def test_head_boundary_vs_full_pool_movement(self):
        # 基线：第 1 名是巨大离群值，其余 99 篇同分；位置 29 是第 30 名，
        # 位置 30 是第 31 名。修正上限 0.5 足以让第 31 名进入头部、
        # 第 30 名掉出前 30（百篇组），但头部组后 70 位必须逐位不动。
        base_index = np.tile(np.arange(150, dtype=np.int64), (1, 1))[0, :100][None, :]
        base_score = np.zeros((1, 100), dtype=np.float32)
        base_score[0, 0] = 1e6  # 巨大离群值；其余为 0（同分按基线位置稳定）
        p = np.linspace(-1.0, 1.0, 100, dtype=np.float64)[None, :]
        adapter_t = p.copy()
        adapter_t[0, 30] = 1e6   # 第 31 名极高分
        adapter_t[0, 29] = -1e6  # 第 30 名极低分
        rng = np.random.default_rng(9)
        views = {key: rng.normal(size=(1, 30)).astype(np.float32)
                 for key in T.TEXT_VIEW_IDS}
        # 文本视角也给头部极端分，验证只影响前 30
        views['query_only'][0, 29] = 1e6
        b_discount = base_score.copy()
        b_first_hit = base_score.copy()
        results = F.compose_methods(
            base_index, base_score, p, views=views,
            adapter_t=adapter_t, b_discount=b_discount, b_first_hit=b_first_hit)
        tail_expected = np.arange(30, 100, dtype=np.int64)
        # 头部组后 70 位逐位不变
        for name in ('query_only', 'current_chunk', 'author_prompt', 'qwen_check',
                     'evidence_mean', 'hard_negative_head'):
            np.testing.assert_array_equal(results[name]['order_local'][0, 30:],
                                          tail_expected, err_msg=name)
        # 第 30 名给极低分：头部组内仍只在前 30 移动，第 30 名落到头内末位
        self.assertEqual(int(results['hard_negative_head']['order_local'][0, 29]), 29)
        self.assertNotIn(30, results['hard_negative_head']['order_local'][0, :30].tolist())
        # 百篇组允许越界：第 31 名进入前十，第 30 名掉出前 30
        full_order = results['hard_negative']['order_local'][0].tolist()
        self.assertIn(30, full_order[:10])
        self.assertNotIn(29, full_order[:30])
        self.assertGreater(full_order.index(29), 30)
        # 联合组同样是百篇移动范围
        joint_order = results['joint_evidence']['order_local'][0].tolist()
        self.assertIn(30, joint_order[:10])
        self.assertNotIn(29, joint_order[:30])

    # ---- 退化处理与计数
    def test_baseline_degenerate_keeps_order_and_counts(self):
        data = _inputs(n=2)
        data['base_score'][1] = 3.0  # 整行常数 -> B 退化
        results = _compose(data)
        identity = np.arange(100, dtype=np.int64)
        for name, res in results.items():
            np.testing.assert_array_equal(res['order_local'][1], identity, err_msg=name)
            self.assertGreaterEqual(res['counts']['baseline_degenerate'], 1, name)
            self.assertGreaterEqual(res['counts']['baseline_degenerate'], 1, name)
        # 无修正为零计数（因 B 退化只影响顺序）
        self.assertEqual(results[T.CONTROL_ID]['counts']['correction_zero'], 0)

    def test_text_degenerate_zero_correction_and_count(self):
        data = _inputs(n=2)
        data['p'][0] = 4.0  # 退化基线行
        data['views']['query_only'][0, :] = 2.0  # 退化视角行
        results = _compose(data)
        self.assertEqual(results['query_only']['counts']['correction_zero'], 1)
        self.assertEqual(results['query_only']['counts']['p_degenerate'], 1)
        # 未退化行仍正常修正
        b, _ = F.zscore_rows(data['base_score'])
        np.testing.assert_allclose(results['query_only']['final_score'][0, :30],
                                   b[0, :30].astype(np.float32), atol=1e-5)
        # 仅视角退化（p 未退化）
        data2 = _inputs(n=2)
        data2['views']['query_only'][0, :] = -5.0
        results2 = _compose(data2)
        self.assertEqual(results2['query_only']['counts']['correction_zero'], 1)
        self.assertEqual(results2['query_only']['counts']['view_degenerate'], 1)
        self.assertEqual(results2['query_only']['counts']['p_degenerate'], 0)
        # evidence_mean 任意视角退化计入 correction_zero
        data2['views']['current_chunk'][1, :] = 0.0
        results3 = _compose(data2)
        self.assertEqual(results3['evidence_mean']['counts']['correction_zero'], 2)

    def test_adapter_degenerate_zero_correction_and_count(self):
        data = _inputs(n=2)
        data['adapter_t'][0] = 1.0  # 退化适配器行
        results = _compose(data)
        self.assertEqual(results['hard_negative']['counts']['correction_zero'], 1)
        self.assertEqual(results['hard_negative']['counts']['adapter_degenerate'], 1)
        self.assertEqual(results['hard_negative_head']['counts']['correction_zero'], 1)
        self.assertEqual(results['joint_evidence']['counts']['correction_zero'], 1)
        b, _ = F.zscore_rows(data['base_score'])
        np.testing.assert_allclose(results['hard_negative']['final_score'][0],
                                   b[0].astype(np.float32), atol=1e-5)

    def test_discount_degenerate_order_and_joint_zero_correction(self):
        data = _inputs(n=2)
        data['b_discount'][0] = 2.0  # 退化 b_discount
        results = _compose(data)
        np.testing.assert_array_equal(results['discount_pair']['order_local'][0],
                                      np.arange(100))
        self.assertEqual(results['discount_pair']['counts']['correction_zero'], 1)
        self.assertEqual(results['joint_evidence']['counts']['discount_degenerate'], 1)
        self.assertGreaterEqual(results['joint_evidence']['counts']['correction_zero'], 1)

    # ---- 缺失组件
    def test_missing_components_raise(self):
        data = _inputs(n=2)
        # views 缺一个视角
        views_bad = dict(data['views'])
        views_bad.pop('qwen_check')
        with self.assertRaises(ValueError):
            F.compose_methods(data['base_index'], data['base_score'], data['p'],
                              views=views_bad, adapter_t=data['adapter_t'],
                              b_discount=data['b_discount'],
                              b_first_hit=data['b_first_hit'])
        # joint_evidence 缺 adapter_t
        with self.assertRaises(ValueError):
            F.compose_methods(data['base_index'], data['base_score'], data['p'],
                              views=data['views'], adapter_t=None,
                              b_discount=data['b_discount'],
                              b_first_hit=data['b_first_hit'])
        # joint_evidence 缺 b_discount
        with self.assertRaises(ValueError):
            F.compose_methods(data['base_index'], data['base_score'], data['p'],
                              views=data['views'], adapter_t=data['adapter_t'],
                              b_discount=None, b_first_hit=data['b_first_hit'])
        # joint_evidence 缺 views
        with self.assertRaises(ValueError):
            F.compose_methods(data['base_index'], data['base_score'], data['p'],
                              views=None, adapter_t=data['adapter_t'],
                              b_discount=data['b_discount'],
                              b_first_hit=data['b_first_hit'])
        # joint 所需组件齐全但缺 b_first_hit 时只跳过 first_hit，不影响 joint
        partial_first = F.compose_methods(
            data['base_index'], data['base_score'], data['p'],
            views=data['views'], adapter_t=data['adapter_t'],
            b_discount=data['b_discount'], b_first_hit=None)
        self.assertNotIn('first_hit', partial_first)
        self.assertIn('joint_evidence', partial_first)
        self.assertIn('discount_pair', partial_first)
        # 非法形状/非有限值
        bad_adapter = data['adapter_t'].copy()
        bad_adapter[0, 0] = np.nan
        with self.assertRaises(ValueError):
            _compose({**data, 'adapter_t': bad_adapter})
        with self.assertRaises(ValueError):
            _compose({**data, 'views': {**data['views'],
                                        'query_only': np.zeros((2, 100))}})
        with self.assertRaises(ValueError):
            _compose({**data, 'b_discount': np.zeros((2, 99))})

    def test_single_method_calls_like_pipeline(self):
        data = _inputs(n=2)
        # pipeline 逐方法组装：每次只传相关组件，不应因其它组件缺失而报错
        r_disc = F.compose_methods(
            data['base_index'], data['base_score'], data['p'],
            b_discount=data['b_discount'])
        self.assertEqual(set(r_disc), {T.CONTROL_ID, 'discount_pair'})
        r_first = F.compose_methods(
            data['base_index'], data['base_score'], data['p'],
            b_first_hit=data['b_first_hit'])
        self.assertEqual(set(r_first), {T.CONTROL_ID, 'first_hit'})
        r_view = F.compose_methods(
            data['base_index'], data['base_score'], data['p'],
            views={'query_only': data['views']['query_only']})
        self.assertEqual(set(r_view), {T.CONTROL_ID, 'query_only'})
        r_mean = F.compose_methods(
            data['base_index'], data['base_score'], data['p'],
            views=data['views'])
        self.assertEqual(set(r_mean), {
            T.CONTROL_ID, 'query_only', 'current_chunk', 'author_prompt',
            'qwen_check', 'evidence_mean'})
        r_adapter = F.compose_methods(
            data['base_index'], data['base_score'], data['p'],
            adapter_t=data['adapter_t'])
        self.assertEqual(set(r_adapter), {
            T.CONTROL_ID, 'hard_negative', 'hard_negative_head'})
        r_joint = F.compose_methods(
            data['base_index'], data['base_score'], data['p'],
            views=data['views'], adapter_t=data['adapter_t'],
            b_discount=data['b_discount'])
        self.assertIn('joint_evidence', r_joint)
        self.assertNotIn('first_hit', r_joint)

    def test_allow_partial_and_no_components(self):
        data = _inputs(n=2)
        # 完全无组件：直接给 direct_fusion
        results = F.compose_methods(data['base_index'], data['base_score'], data['p'])
        self.assertEqual(set(results), {T.CONTROL_ID})
        # 仅 views：partial 模式给对照 + 四个单项 + 多视角，不含 joint
        partial = F.compose_methods(
            data['base_index'], data['base_score'], data['p'],
            views=data['views'], allow_partial=True)
        self.assertEqual(set(partial), {
            T.CONTROL_ID, 'query_only', 'current_chunk', 'author_prompt',
            'qwen_check', 'evidence_mean'})
        # 仅 adapter：partial 模式给对照 + 两个微调组
        partial2 = F.compose_methods(
            data['base_index'], data['base_score'], data['p'],
            adapter_t=data['adapter_t'], allow_partial=True)
        self.assertEqual(set(partial2), {
            T.CONTROL_ID, 'hard_negative', 'hard_negative_head'})

    def test_expected_config_validation(self):
        data = _inputs(n=2)
        F.compose_methods(
            data['base_index'], data['base_score'], data['p'],
            views=data['views'], adapter_t=data['adapter_t'],
            b_discount=data['b_discount'], b_first_hit=data['b_first_hit'],
            expected_config={
                'text_weight': 0.25,
                'joint_adapter_weight': 0.20,
                'fusion': {'head_depth': 30, 'clip': 2.0},
            })
        with self.assertRaises(ValueError):
            F.compose_methods(
                data['base_index'], data['base_score'], data['p'],
                views=data['views'], adapter_t=data['adapter_t'],
                b_discount=data['b_discount'], b_first_hit=data['b_first_hit'],
                expected_config={'text_weight': 0.5})
        with self.assertRaises(ValueError):
            F.compose_methods(
                data['base_index'], data['base_score'], data['p'],
                views=data['views'], adapter_t=data['adapter_t'],
                b_discount=data['b_discount'], b_first_hit=data['b_first_hit'],
                expected_config={'fusion': {'head_depth': 100}})

    def test_invalid_base_index(self):
        data = _inputs(n=1)
        dup = data['base_index'].copy()
        dup[0, 1] = dup[0, 0]
        with self.assertRaises(ValueError):
            F.compose_methods(dup, data['base_score'], data['p'],
                              views=data['views'], adapter_t=data['adapter_t'],
                              b_discount=data['b_discount'],
                              b_first_hit=data['b_first_hit'])
        with self.assertRaises(ValueError):
            F.compose_methods(data['base_index'][:, :99], data['base_score'],
                              data['p'], views=data['views'],
                              adapter_t=data['adapter_t'],
                              b_discount=data['b_discount'],
                              b_first_hit=data['b_first_hit'])


if __name__ == '__main__':
    unittest.main()
