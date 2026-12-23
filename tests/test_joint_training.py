"""合成不变量测试：SetRank 列表损失、动态锚点、历史门控、融合、交换与 TREC 导出。

本地无 torch/lightgbm 时自动跳过对应测试；纯 numpy 的损失权重、交换与 TREC
测试始终运行。所有夹具都是小型合成数据，不接触真实语料或 qrels。
"""
from __future__ import annotations

import copy
import itertools
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))

from common.joint import config, idcg10, inverse_domain_turn_weights  # noqa: E402
from methods import joint_setrank as js  # noqa: E402
from policy import joint_gbm as jg  # noqa: E402

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

try:
    import lightgbm  # type: ignore  # noqa: F401
    HAS_LGBM = True
except Exception:  # pragma: no cover
    HAS_LGBM = False


def small_cfg(epochs: int = 2, batch_queries: int = 2) -> dict:
    cfg = copy.deepcopy(config())
    cfg['train']['hidden_dim'] = 8
    cfg['train']['heads'] = 2
    cfg['train']['layers'] = 1
    cfg['train']['dropout'] = 0.0
    cfg['train']['epochs'] = epochs
    cfg['train']['batch_queries'] = batch_queries
    cfg['dynamic_anchor']['gate_hidden'] = 4
    cfg['gain_regressor']['hidden'] = [8, 4]
    cfg['gain_regressor']['epochs'] = epochs
    cfg['gain_regressor']['batch_queries'] = batch_queries
    return cfg


def make_bundle(n: int = 3, k: int = 150, f: int = 4, *, missing_memory: bool = False) -> dict:
    rng = np.random.default_rng(7)
    features = rng.normal(size=(n, k, f)).astype(np.float32)
    features[0, 5, 0] = np.nan  # 一个显式缺失值
    mask = np.isfinite(features)
    columns = ['f0', 'hist_mem_cos', 'depth_norm', 'f3']
    context_columns = list(js.ANCHOR_GATE_COLUMN_PREFERENCES)
    context = rng.normal(size=(n, len(context_columns))).astype(np.float32)
    context_mask = np.ones_like(context, dtype=bool)
    history_gate_columns = list(js.HISTORY_GATE_COLUMN_PREFERENCES)
    history_gate = rng.normal(size=(n, len(history_gate_columns))).astype(np.float32)
    history_gate_mask = np.ones_like(history_gate, dtype=bool)
    if missing_memory:
        history_gate_mask[:, 0] = False
    anchor_sources = rng.normal(size=(n, k, 4)).astype(np.float32)
    anchor_mask = np.ones((n, k, 4), dtype=bool)
    # 第二问缺失 LightOn 源，用于验证缺失源屏蔽后归一。
    anchor_mask[1, :, 3] = False
    y = np.zeros((n, k), dtype=np.uint8)
    y[0, 0] = 1
    y[0, 3] = 1
    y[1, 1] = 1
    if n > 2:
        y[2, 2] = 1
    R = np.array([2, 1, 1][:n], dtype=np.int64)
    if n > 3:
        R = np.concatenate([R, np.ones(n - 3, dtype=np.int64)])
    domains = ['biology', 'biology', 'drones'][:n]
    if n > 3:
        domains = domains + ['drones'] * (n - 3)
    return {
        'features': features,
        'mask': mask,
        'columns': columns,
        'context': context,
        'context_mask': context_mask,
        'context_columns': context_columns,
        'history_gate': history_gate,
        'history_gate_mask': history_gate_mask,
        'history_gate_columns': history_gate_columns,
        'memory_columns': ['hist_mem_cos'],
        'anchor_sources': anchor_sources,
        'anchor_mask': anchor_mask,
        'y': y,
        'R': R,
        'domains': domains,
        'query_hash': 'synthetic-query-hash',
        'candidate_hash': 'synthetic-candidate-hash',
        'feature_whitelist_sha': 'synthetic-whitelist',
    }


def brute_force_swaps(order, mu_by_seed, max_swaps=2, top_k=10):
    """测试参考实现：穷举至多两对不相交交换并应用并列规则。"""
    order = np.asarray(order)
    k = len(order)
    mus = np.stack([np.asarray(m, dtype=np.float64)[order] for m in mu_by_seed], axis=0)
    mean_mu = mus.mean(axis=0)

    def w(p):
        return 1.0 / math.log2(p + 2) if p < min(top_k, k) else 0.0

    edges = []
    for i in range(k):
        for j in range(i + 1, k):
            dw = w(i) - w(j)
            if dw <= 0:
                continue
            sg = [float(dw * (mus[s, j] - mus[s, i])) for s in range(mus.shape[0])]
            mg = float(dw * (mean_mu[j] - mean_mu[i]))
            if all(g > 0 for g in sg) and mg > 0:
                edges.append((i, j, mg, tuple(sg)))

    def better(a, b):
        # a,b = (gain, sorted_pairs)
        ga, pa = a
        gb, pb = b
        if ga > gb + 1e-12:
            return True
        if ga < gb - 1e-12:
            return False
        if len(pa) != len(pb):
            return len(pa) < len(pb)
        return pa < pb

    best = (0.0, ())
    for e in edges:
        sol = (e[2], ((e[0], e[1]),))
        if better(sol, best):
            best = sol
    if max_swaps >= 2:
        for a, b in itertools.combinations(edges, 2):
            if len({a[0], a[1], b[0], b[1]}) < 4:
                continue
            sol = (a[2] + b[2], tuple(sorted([(a[0], a[1]), (b[0], b[1])])))
            if better(sol, best):
                best = sol
    swaps = []
    for i, j in best[1]:
        m = [e for e in edges if e[0] == i and e[1] == j][0]
        swaps.append({'pos_a': i, 'pos_b': j, 'estimated_gain': m[2],
                      'seed_gains': list(m[3])})
    swaps.sort(key=lambda x: (x['pos_a'], x['pos_b']))
    return swaps


class TestNumpyMath(unittest.TestCase):
    def test_idcg_and_domain_weights(self):
        D = idcg10(np.array([1, 2, 11]))
        self.assertAlmostEqual(D[0], 1.0)
        self.assertAlmostEqual(D[1], 1.0 + 1.0 / math.log2(3))
        self.assertAlmostEqual(
            D[2], sum(1.0 / math.log2(i + 1) for i in range(1, 11)))
        w = inverse_domain_turn_weights(['a', 'a', 'b'])
        np.testing.assert_allclose(w, [0.5, 0.5, 1.0], rtol=1e-6)

    def test_gain_targets_and_R0(self):
        y = np.array([[1, 0, 0], [0, 0, 0]], dtype=np.float32)
        R = np.array([1, 3], dtype=np.int64)
        target = jg.gain_targets(y, R)
        self.assertAlmostEqual(float(target[0, 0]), 1.0)
        np.testing.assert_allclose(target[1], 0.0)
        with self.assertRaises(ValueError):
            jg.gain_targets(np.array([[1.0, 0.0]]), np.array([0]))


class TestQueryNormalization(unittest.TestCase):
    def test_zscore_zero_variance_and_stable_order(self):
        x = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 3.0]])
        z = jg.query_wise_zscore(x)
        np.testing.assert_allclose(z[0], 0.0)
        self.assertAlmostEqual(float(z[1].mean()), 0.0, places=6)
        self.assertAlmostEqual(float(z[1].std()), 1.0, places=5)
        scores = np.array([[0.5, 0.5, 1.0]])
        np.testing.assert_array_equal(jg.stable_order(scores), [[2, 0, 1]])

    def test_ensemble_seed_scores(self):
        a = np.array([[1.0, 2.0, 3.0]])
        b = np.array([[3.0, 2.0, 1.0]])
        out = jg.ensemble_seed_scores([a, b])
        expected = 0.5 * (jg.query_wise_zscore(a) + jg.query_wise_zscore(b))
        np.testing.assert_allclose(out, expected, rtol=1e-6)
        np.testing.assert_allclose(out, 0.0, atol=1e-6)

    def test_prepare_regressor_inputs_mask_and_nan(self):
        if torch is None:
            self.skipTest('torch missing')
        bundle = make_bundle(n=2, k=150, f=4)
        prep = js.prepare_inputs(bundle, 'hybrid_retrieval', small_cfg())
        self.assertEqual(prep['x'].shape, (2, 150, 8))
        # 缺失位置填 0 且掩码通道为 0；有效位置掩码通道为 1。
        self.assertEqual(float(prep['x'][0, 5, 0]), 0.0)
        self.assertEqual(float(prep['x'][0, 5, 4 + 0]), 0.0)
        self.assertEqual(float(prep['x'][0, 0, 4 + 0]), 1.0)
        # turn-level 常量列不中心化：depth_norm 位于第 2 列。
        np.testing.assert_allclose(
            prep['x'][:, :, 2], bundle['features'][:, :, 2], rtol=1e-6)
        bad_mask = bundle['mask'].copy()
        bad_mask[0, 5, 0] = True
        bad = dict(bundle)
        bad['mask'] = bad_mask
        with self.assertRaises(ValueError):
            js.prepare_inputs(bad, 'hybrid_retrieval', small_cfg())


@unittest.skipUnless(torch is not None, 'torch missing')
class TestListwiseLoss(unittest.TestCase):
    def test_single_positive_ce_and_ndcg(self):
        scores = torch.tensor([[2.0, 0.5, -1.0]], requires_grad=True)
        y = torch.tensor([[1.0, 0.0, 0.0]])
        R = torch.tensor([1])
        ce = js.per_query_losses(scores, y, R, 'ce')[0]
        logp = torch.log_softmax(scores, dim=-1)[0]
        self.assertAlmostEqual(float(ce), float(-logp[0]), places=6)
        ndcg1 = js.per_query_losses(scores, y, R, 'ndcg_gain')[0]
        self.assertAlmostEqual(float(ndcg1), float(ce), places=6)
        # R=2 时 D=1+1/log2(3)，ndcg = ce * H/D（H=1）。
        R2 = torch.tensor([2])
        ndcg2 = js.per_query_losses(scores, y, R2, 'ndcg_gain')[0]
        D = 1.0 + 1.0 / math.log2(3)
        self.assertAlmostEqual(float(ndcg2), float(ce) / D, places=6)

    def test_multi_positive_idcg_multiplier(self):
        scores = torch.tensor([[1.5, 0.7, 0.2, -0.4]])
        y = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
        R = torch.tensor([2])
        logp = torch.log_softmax(scores, dim=-1)[0]
        H = 2.0
        D = 1.0 + 1.0 / math.log2(3)
        ce = js.per_query_losses(scores, y, R, 'ce')[0]
        ndcg = js.per_query_losses(scores, y, R, 'ndcg_gain')[0]
        self.assertAlmostEqual(float(ce), float(-(logp[0] + logp[1]) / H), places=6)
        self.assertAlmostEqual(float(ndcg), float(-(logp[0] + logp[1]) / D), places=6)
        self.assertAlmostEqual(float(ndcg), float(ce * H / D), places=6)

    def test_missed_recall_H_zero_kept_in_denominator(self):
        scores = torch.tensor([[1.0, 0.5, 0.0], [0.2, 0.1, 0.3]],
                              requires_grad=True)
        y = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        R = torch.tensor([2, 1])
        per = js.per_query_losses(scores, y, R, 'ce')
        self.assertEqual(float(per[0]), 0.0)
        self.assertGreater(float(per[1]), 0.0)
        loss = js.listwise_loss(scores, y, R, domains=['biology', 'biology'],
                                loss_mode='ce')
        self.assertAlmostEqual(float(loss), float(per[1]), places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(scores.grad).all())

    def test_more_than_ten_positives_uses_min_R_10(self):
        k = 15
        scores = torch.linspace(3.0, -2.0, k).unsqueeze(0)
        y = torch.zeros(1, k)
        y[0, :12] = 1.0
        R = torch.tensor([12])
        logp = torch.log_softmax(scores, dim=-1)[0]
        D = sum(1.0 / math.log2(i + 1) for i in range(1, 11))
        ndcg = js.per_query_losses(scores, y, R, 'ndcg_gain')[0]
        ce = js.per_query_losses(scores, y, R, 'ce')[0]
        self.assertAlmostEqual(float(ndcg), float(-logp[:12].sum() / D), places=5)
        self.assertAlmostEqual(float(ndcg), float(ce * 12.0 / D), places=5)

    def test_top10_zero_hit_finite(self):
        # 正例都在第 11 名之后（前十零命中），损失仍按 Softmax 定义计算。
        scores = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0,
                                -3.0, -4.0, -5.0, -6.0]])
        y = torch.zeros(1, 12)
        y[0, 10] = 1.0
        y[0, 11] = 1.0
        R = torch.tensor([2])
        per = js.per_query_losses(scores, y, R, 'ndcg_gain')[0]
        logp = torch.log_softmax(scores, dim=-1)[0]
        D = 1.0 + 1.0 / math.log2(3)
        self.assertTrue(math.isfinite(float(per)))
        self.assertAlmostEqual(float(per), float(-(logp[10] + logp[11]) / D), places=6)

    def test_R_zero_raises_audit(self):
        scores = torch.tensor([[1.0, 0.0]])
        y = torch.tensor([[1.0, 0.0]])
        with self.assertRaises(ValueError):
            js.per_query_losses(scores, y, torch.tensor([0]), 'ce')

    def test_weighted_aggregation_does_not_cancel_H_over_D(self):
        scores = torch.tensor([[2.0, 1.0, 0.0], [1.0, 0.0, -1.0], [0.5, 0.2, -0.3]])
        y = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        R = torch.tensor([2, 5, 3])
        domains = ['a', 'a', 'b']
        w = inverse_domain_turn_weights(domains)
        per = js.per_query_losses(scores, y, R, 'ndcg_gain')
        expected = float((per * torch.as_tensor(w)).sum() / torch.as_tensor(w).sum())
        got = float(js.listwise_loss(scores, y, R, domains=domains, loss_mode='ndcg_gain'))
        self.assertAlmostEqual(got, expected, places=6)
        # 与普通 CE 的比值逐轮恰为 H/D(R)，非单一全局常数。
        ce = js.per_query_losses(scores, y, R, 'ce')
        H = y.sum(dim=1)
        for i in range(3):
            self.assertAlmostEqual(
                float(per[i] / ce[i]), float(H[i] / idcg10([int(R[i])])[0]), places=5)

    def test_all_H_zero_returns_zero(self):
        scores = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
        y = torch.zeros(2, 2)
        R = torch.tensor([1, 1])
        loss = js.listwise_loss(scores, y, R, loss_mode='ndcg_gain')
        self.assertEqual(float(loss.detach()), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(scores.grad).all())


@unittest.skipUnless(torch is not None, 'torch missing')
class TestSetRankModels(unittest.TestCase):
    def test_fixed_anchor_zero_init_reproduces_anchor(self):
        cfg = small_cfg()
        bundle = make_bundle(n=2, k=150, f=4)
        arch = js.method_architecture('hybrid_retrieval', cfg)
        self.assertFalse(arch['dynamic_anchor'])
        self.assertEqual(arch['loss_mode'], 'ce')
        prepared = js.prepare_inputs(bundle, 'hybrid_retrieval', cfg)
        model = js._build_model(prepared, 'hybrid_retrieval', cfg).eval()
        tensors = js._tensorize_batch(prepared, np.arange(2), 'cpu')
        with torch.no_grad():
            out = model(tensors['x'], anchors=tensors['anchors'],
                        anchor_mask=tensors['anchor_mask'])
        expected = prepared['anchors'][:, :, 0] * prepared['anchor_mask'][:, :, 0]
        np.testing.assert_allclose(out.numpy(), expected, atol=1e-5)

    def test_dynamic_anchor_masks_missing_source_and_renormalizes(self):
        cfg = small_cfg()
        bundle = make_bundle(n=2, k=150, f=4)
        arch = js.method_architecture('adaptive_prior', cfg)
        self.assertTrue(arch['dynamic_anchor'])
        prepared = js.prepare_inputs(bundle, 'adaptive_prior', cfg)
        model = js._build_model(prepared, 'adaptive_prior', cfg).eval()
        tensors = js._tensorize_batch(prepared, np.arange(2), 'cpu')
        with torch.no_grad():
            out1 = model(tensors['x'], anchors=tensors['anchors'],
                         anchor_mask=tensors['anchor_mask'],
                         anchor_gate_ctx=tensors['anchor_gate'])
            # 缺失源（第二问 LightOn 列）改动不应影响输出。
            anchors2 = tensors['anchors'].clone()
            anchors2[1, :, 3] = 123.0
            out2 = model(tensors['x'], anchors=anchors2,
                         anchor_mask=tensors['anchor_mask'],
                         anchor_gate_ctx=tensors['anchor_gate'])
        np.testing.assert_allclose(out1.numpy(), out2.numpy(), atol=1e-5)
        # 有效源当且仅当 mask 有 True；各候选权重和为 1。
        present = prepared['anchor_mask'].any(axis=1)
        self.assertFalse(bool(present[1, 3]))
        self.assertTrue(bool(present[0, 3]))
        with torch.no_grad():
            anchor = model._dynamic_anchor(tensors['anchors'],
                                           tensors['anchor_mask'],
                                           tensors['anchor_gate'])
        self.assertTrue(torch.isfinite(anchor).all())
        # 第一问与第二问的缺失模式不同，动态锚点不应退化为固定首源。
        self.assertFalse(np.allclose(anchor.numpy()[:, :, ],
                                     prepared['anchors'][:, :, 0],
                                     atol=1e-4))

    def test_history_gate_scales_only_memory_columns(self):
        cfg = small_cfg()
        bundle = make_bundle(n=2, k=150, f=4)
        arch = js.method_architecture('history_evidence', cfg)
        self.assertTrue(arch['history_gate'])
        prepared = js.prepare_inputs(bundle, 'history_evidence', cfg)
        self.assertEqual(prepared['memory_indices'], [1])
        self.assertIn('has_history', prepared['history_gate_columns'])
        model = js._build_model(prepared, 'history_evidence', cfg).eval()
        # 将输出头置为非零，使历史门控对输出可见。
        with torch.no_grad():
            torch.manual_seed(0)
            model.out_head.weight.normal_(0, 0.5)
            model.out_head.bias.zero_()
        tensors = js._tensorize_batch(prepared, np.arange(2), 'cpu')
        hg0 = tensors['history_gate'].clone()
        hg1 = tensors['history_gate'] + 2.0
        with torch.no_grad():
            out0 = model(tensors['x'], anchors=tensors['anchors'],
                         anchor_mask=tensors['anchor_mask'],
                         anchor_gate_ctx=tensors['anchor_gate'],
                         history_gate_ctx=hg0)
            out1 = model(tensors['x'], anchors=tensors['anchors'],
                         anchor_mask=tensors['anchor_mask'],
                         anchor_gate_ctx=tensors['anchor_gate'],
                         history_gate_ctx=hg1)
        self.assertFalse(torch.allclose(out0, out1, atol=1e-6))
        # 门控值在 (0,1)；缺省无历史输入下同样有限。
        with torch.no_grad():
            g = torch.sigmoid(model.history_gate_net(hg0))
        self.assertTrue(((g > 0) & (g < 1)).all())

    def test_missing_history_gate_column_raises(self):
        cfg = small_cfg()
        bundle = make_bundle(n=2, k=150, f=4)
        bundle['history_gate_columns'] = ['q_only']
        with self.assertRaises(ValueError):
            js.prepare_inputs(bundle, 'history_evidence', cfg)

    def test_train_predict_deterministic_and_checkpoint_roundtrip(self):
        cfg = small_cfg(epochs=2, batch_queries=2)
        bundle = make_bundle(n=3, k=150, f=4)
        m1 = js.train_setrank(bundle, cfg, 'hybrid_retrieval', seed=42, device='cpu')
        m2 = js.train_setrank(bundle, cfg, 'hybrid_retrieval', seed=42, device='cpu')
        for (k1, v1), (k2, v2) in zip(m1.state_dict().items(), m2.state_dict().items()):
            self.assertEqual(k1, k2)
            self.assertTrue(torch.allclose(v1, v2), k1)
        p1 = js.predict_setrank(m1, bundle, 'hybrid_retrieval', device='cpu')
        self.assertEqual(p1.shape, (3, 150))
        self.assertTrue(np.isfinite(p1).all())
        p2 = js.predict_setrank(m2, bundle, 'hybrid_retrieval', device='cpu')
        np.testing.assert_allclose(p1, p2, atol=1e-6)
        with tempfile.TemporaryDirectory() as tmp:
            m3 = js.train_setrank(bundle, cfg, 'hybrid_retrieval', seed=42,
                                  device='cpu', save_dir=tmp)
            files = list(Path(tmp).glob('setrank_hybrid_retrieval_seed42.pt'))
            self.assertEqual(len(files), 1)
            loaded, meta = js.load_setrank_checkpoint(files[0])
            self.assertEqual(meta['method_id'], 'hybrid_retrieval')
            p_loaded = js.predict_setrank(loaded, bundle, 'hybrid_retrieval',
                                          device='cpu')
            np.testing.assert_allclose(p1, p_loaded, atol=1e-6)

    def test_ndcg_gain_trains_and_architecture_flags(self):
        cfg = small_cfg(epochs=1)
        bundle = make_bundle(n=3, k=150, f=4)
        a5 = js.method_architecture('ndcg_gain', cfg)
        a6 = js.method_architecture('joint_rerank', cfg)
        self.assertEqual(a5['loss_mode'], 'ndcg_gain')
        self.assertEqual(a6['loss_mode'], 'ndcg_gain')
        self.assertTrue(a5['dynamic_anchor'] and a5['history_gate'])
        self.assertTrue(a6['dynamic_anchor'] and a6['history_gate'])
        # 方法4（普通 CE）与方法5（nDCG 增益）同架构、仅损失不同。
        a4 = js.method_architecture('history_evidence', cfg)
        self.assertEqual(a4['loss_mode'], 'ce')
        self.assertEqual(
            (a4['dynamic_anchor'], a4['history_gate']),
            (a5['dynamic_anchor'], a5['history_gate']),
        )
        m = js.train_setrank(bundle, cfg, 'ndcg_gain', seed=42, device='cpu')
        p = js.predict_setrank(m, bundle, 'ndcg_gain', device='cpu')
        self.assertEqual(p.shape, (3, 150))
        self.assertTrue(np.isfinite(p).all())

    def test_history_evidence_forward_backward_step(self):
        cfg = small_cfg(epochs=1)
        bundle = make_bundle(n=2, k=150, f=4)
        m = js.train_setrank(bundle, cfg, 'history_evidence', seed=43, device='cpu')
        p = js.predict_setrank(m, bundle, 'history_evidence', device='cpu')
        self.assertEqual(p.shape, (2, 150))
        self.assertTrue(np.isfinite(p).all())

    def test_train_rejects_R_zero(self):
        cfg = small_cfg(epochs=1)
        bundle = make_bundle(n=2, k=150, f=4)
        bundle['R'] = np.array([0, 1])
        with self.assertRaises(ValueError):
            js.train_setrank(bundle, cfg, 'hybrid_retrieval', seed=42, device='cpu')


class TestSelectiveSwaps(unittest.TestCase):
    def test_no_positive_edge_no_swap(self):
        cfg = small_cfg()
        k = 12
        order = np.arange(k)
        mu = np.linspace(1.0, 0.0, k)
        swaps = jg.select_swaps(order, [mu, mu, mu], cfg)
        self.assertEqual(swaps, [])
        new_order = jg.apply_swaps(order, swaps)
        np.testing.assert_array_equal(new_order, order)

    def test_single_swap_gain_formula(self):
        cfg = small_cfg()
        cfg['fusion']['swap_discount_top_k'] = 10
        k = 12
        order = np.arange(k)
        mu = np.zeros(k)
        mu[5] = 0.5
        swaps = jg.select_swaps(order, [mu, mu, mu], cfg)
        self.assertEqual(len(swaps), 1)
        sw = swaps[0]
        self.assertEqual((sw['pos_a'], sw['pos_b']), (0, 5))
        self.assertEqual((sw['rank_a'], sw['rank_b']), (1, 6))
        expected = (1.0 - 1.0 / math.log2(7)) * 0.5
        self.assertAlmostEqual(sw['estimated_gain'], expected, places=9)
        new_order = jg.apply_swaps(order, swaps)
        self.assertEqual(int(new_order[0]), 5)
        self.assertEqual(int(new_order[5]), 0)

    def test_mu_aligned_to_candidate_not_position(self):
        cfg = small_cfg()
        k = 12
        order = np.array([5, 0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11])
        mu = np.zeros(k)
        mu[0] = 1.0  # 候选 0 位于当前位置 1
        mu[5] = 0.0  # 候选 5 位于当前位置 0
        swaps = jg.select_swaps(order, [mu, mu, mu], cfg)
        self.assertEqual(len(swaps), 1)
        self.assertEqual((swaps[0]['pos_a'], swaps[0]['pos_b']), (0, 1))
        self.assertEqual((swaps[0]['candidate_index_a'],
                          swaps[0]['candidate_index_b']), (5, 0))

    def test_seed_disagreement_excluded(self):
        cfg = small_cfg()
        k = 11
        order = np.arange(k)
        s0 = np.zeros(k)
        s1 = np.zeros(k)
        s2 = np.zeros(k)
        s0[1] = 0.5
        s1[1] = 0.5
        s2[1] = -0.5
        swaps = jg.select_swaps(order, [s0, s1, s2], cfg)
        self.assertEqual(swaps, [])

    def test_tie_prefers_fewer_swaps(self):
        # 收益并列时更少交换优先（直接测试比较规则），再按原排名顺序字典序。
        single = (1.0, ((0, 2),))
        pair = (1.0, ((0, 2), (1, 3)))
        self.assertFalse(jg._better_solution(pair, single))
        self.assertTrue(jg._better_solution(single, pair))
        self.assertTrue(jg._better_solution((1.0 + 1e-9, ((2, 3), (0, 2))), single))
        lex_small = (1.0, ((0, 3),))
        lex_big = (1.0, ((0, 4),))
        self.assertTrue(jg._better_solution(lex_small, lex_big))

    def test_tie_lexicographic_original_order(self):
        cfg = small_cfg()
        cfg['fusion']['swap_discount_top_k'] = 2
        k = 4
        order = np.arange(k)
        mu = np.array([0.0, 1.0, 1.0, 1.0])
        swaps = jg.select_swaps(order, [mu, mu, mu], cfg)
        # 单边 (0,2) 与 (0,3) 收益同为 1，且无法组合互不相交的第二对；
        # 并列按原排名顺序选 (0,2)。
        self.assertEqual(len(swaps), 1)
        self.assertEqual((swaps[0]['pos_a'], swaps[0]['pos_b']), (0, 2))

    def test_disjoint_max_two_swaps_and_bruteforce_equivalence(self):
        cfg = small_cfg()
        rng = np.random.default_rng(11)
        for k, n in ((20, 4), (150, 3)):
            mu_seeds = [rng.normal(size=(n, k)).astype(np.float64) for _ in range(3)]
            fused = rng.normal(size=(n, k))
            orders = jg.stable_order(fused)
            all_swaps = jg.select_swaps(orders, mu_seeds, cfg)
            for q in range(n):
                ours = all_swaps[q]
                ref = brute_force_swaps(orders[q], [m[q] for m in mu_seeds],
                                        max_swaps=2, top_k=10)
                self.assertLessEqual(len(ours), 2)
                positions = []
                for sw in ours:
                    positions.extend([sw['pos_a'], sw['pos_b']])
                self.assertEqual(len(positions), len(set(positions)))
                self.assertEqual(len(ours), len(ref))
                total_ours = sum(s['estimated_gain'] for s in ours)
                total_ref = sum(s['estimated_gain'] for s in ref)
                self.assertAlmostEqual(total_ours, total_ref, places=9)
                if ref:
                    self.assertEqual(
                        [(s['pos_a'], s['pos_b']) for s in ours],
                        [(s['pos_a'], s['pos_b']) for s in ref],
                    )
                else:
                    self.assertEqual(ours, [])

    def test_apply_swaps_rejects_overlap(self):
        with self.assertRaises(ValueError):
            jg.apply_swaps([0, 1, 2], [
                {'pos_a': 0, 'pos_b': 1},
                {'pos_a': 1, 'pos_b': 2},
            ])


class TestFusionAndTrec(unittest.TestCase):
    def test_fuse_weights_and_zero_variance(self):
        cfg = small_cfg()
        sr_seeds = [np.array([[1.0, 2.0, 3.0]]) for _ in range(3)]
        lg_seeds = [np.array([[3.0, 2.0, 1.0]]), np.array([[1.0, 1.0, 1.0]]),
                    np.array([[3.0, 2.0, 1.0]])]
        comps = jg.fuse_components(sr_seeds, lg_seeds, cfg)
        sr_z = jg.query_wise_zscore(jg.ensemble_seed_scores(sr_seeds))
        lg_z = jg.query_wise_zscore(jg.ensemble_seed_scores(lg_seeds))
        expected = 0.6 * sr_z + 0.4 * lg_z
        np.testing.assert_allclose(comps['fused'], expected, rtol=1e-6)
        self.assertEqual(comps['weights'], {'setrank': 0.6, 'lgbm': 0.4})
        # 零方差种子 Z 值为 0，不污染均值。
        single = jg.ensemble_seed_scores([np.array([[1.0, 1.0]]),
                                          np.array([[1.0, 1.0]])])
        np.testing.assert_allclose(single, 0.0)

    def test_fuse_and_swap_end_to_end(self):
        cfg = small_cfg()
        rng = np.random.default_rng(3)
        n, k = 2, 150
        sr = [rng.normal(size=(n, k)).astype(np.float32) for _ in range(3)]
        lg = [rng.normal(size=(n, k)).astype(np.float32) for _ in range(3)]
        mu = [rng.normal(size=(n, k)).astype(np.float32) for _ in range(3)]
        docs = np.array([[f'd{q}_{i}' for i in range(k)] for q in range(n)], dtype=object)
        out = jg.fuse_and_swap(sr, lg, mu, cfg, candidate_doc_ids=docs,
                               topics=['t0', 't1'])
        self.assertEqual(out['order_before'].shape, (n, k))
        self.assertEqual(out['order_final'].shape, (n, k))
        for q in range(n):
            self.assertEqual(len(set(out['order_final'][q].tolist())), k)
            ref_swaps = jg.select_swaps(out['order_before'][q],
                                        [m[q] for m in mu], cfg, doc_ids=docs[q])
            self.assertEqual(len(out['swaps'][q]), len(ref_swaps))
            expected_order = jg.apply_swaps(out['order_before'][q], ref_swaps)
            np.testing.assert_array_equal(out['order_final'][q], expected_order)
            for sw in out['swaps'][q]:
                self.assertIn('topic', sw)
                self.assertIn('doc_a', sw)
                self.assertEqual(sw['doc_a'], docs[q, sw['candidate_index_a']])
                self.assertEqual(sw['doc_b'], docs[q, sw['candidate_index_b']])

    def test_write_trec_top100_strict_descending(self):
        rng = np.random.default_rng(5)
        n, k = 2, 150
        topics = ['t0', 't1']
        docs = np.array([[f'd{q}_{i}' for i in range(k)] for q in range(n)], dtype=object)
        order = jg.stable_order(rng.normal(size=(n, k)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'run.trec'
            jg.write_trec(path, topics, docs, order, top_k=100, tag='joint')
            lines = path.read_text(encoding='utf-8').strip().splitlines()
        self.assertEqual(len(lines), n * 100)
        by_topic = {}
        for line in lines:
            topic, q0, doc, rank, score, tag = line.split()
            self.assertEqual(q0, 'Q0')
            self.assertEqual(tag, 'joint')
            rank_i, score_i = int(rank), float(score)
            self.assertEqual(score_i, 101 - rank_i)
            by_topic.setdefault(topic, []).append((rank_i, doc, score_i))
        for topic in topics:
            rows = by_topic[topic]
            self.assertEqual([r[0] for r in rows], list(range(1, 101)))
            scores = [r[2] for r in rows]
            self.assertTrue(all(scores[i] > scores[i + 1] for i in range(99)))
            self.assertEqual(len({r[1] for r in rows}), 100)
        with self.assertRaises(ValueError):
            jg.build_trec_lines(topics, docs, order, top_k=151)
        bad_order = order.copy()
        bad_order[0, 0] = bad_order[0, 1]
        with self.assertRaises(ValueError):
            jg.build_trec_lines(topics, docs, bad_order)

    def test_lgbm_feature_preparation(self):
        bundle = make_bundle(n=2, k=150, f=4)
        prep = jg._prepare_gbm_features(bundle)
        self.assertEqual(prep['X'].shape, (300, 8))
        self.assertEqual(prep['group'].tolist(), [150, 150])
        self.assertEqual(prep['feature_names'][:4], bundle['columns'])
        # 缺失位置保留 NaN；有效掩码通道 1=有效。
        self.assertTrue(np.isnan(prep['X'][0 * 150 + 5, 0]))
        self.assertEqual(float(prep['X'][0 * 150 + 5, 4 + 0]), 0.0)
        self.assertEqual(float(prep['X'][0 * 150 + 0, 4 + 0]), 1.0)
        w = jg.lgbm_query_weights(bundle)
        self.assertEqual(w.shape, (2,))
        np.testing.assert_allclose(w, [0.5, 0.5])


@unittest.skipUnless(torch is not None, 'torch missing')
class TestGainRegressor(unittest.TestCase):
    def test_train_predict_and_checkpoint(self):
        cfg = small_cfg(epochs=2, batch_queries=2)
        bundle = make_bundle(n=3, k=150, f=4)
        # 加入一个 H=0 全零目标轮次，确认保留且不产生 NaN。
        bundle['y'][2, :] = 0
        bundle['R'][2] = 1
        m1 = jg.train_gain_regressor(bundle, cfg, seeds=[42, 43], device='cpu')
        self.assertEqual(len(m1), 2)
        preds = jg.predict_gain(m1, bundle, device='cpu')
        self.assertEqual(preds.shape, (2, 3, 150))
        self.assertTrue(np.isfinite(preds).all())
        self.assertTrue(((preds >= 0) & (preds <= 1)).all())
        m2 = jg.train_gain_regressor(bundle, cfg, seeds=[42], device='cpu')
        preds2 = jg.predict_gain(m2, bundle, device='cpu')
        np.testing.assert_allclose(preds[0], preds2[0], atol=1e-6)
        with tempfile.TemporaryDirectory() as tmp:
            jg.train_gain_regressor(bundle, cfg, seeds=[42], device='cpu',
                                    save_dir=tmp)
            path = Path(tmp) / 'gain_regressor_joint_rerank_seed42.pt'
            self.assertTrue(path.exists())
            loaded, meta = jg.load_gain_regressor(path)
            p_loaded = jg.predict_gain([loaded], bundle, device='cpu')
            np.testing.assert_allclose(preds[0], p_loaded[0], atol=1e-6)
            self.assertEqual(meta['arch']['output'], 'sigmoid')

    def test_gain_targets_zero_preserved(self):
        bundle = make_bundle(n=2, k=150, f=4)
        bundle['y'] = np.zeros((2, 150), dtype=np.uint8)
        bundle['R'] = np.array([2, 1])
        _, target, _ = jg._gain_inputs(bundle)
        np.testing.assert_allclose(target, 0.0)


@unittest.skipUnless(HAS_LGBM and torch is not None, 'lightgbm/torch missing')
class TestLightGBMTraining(unittest.TestCase):
    def test_train_predict_save_load(self):
        cfg = small_cfg()
        bundle = make_bundle(n=3, k=150, f=4)
        with tempfile.TemporaryDirectory() as tmp:
            models = jg.train_lgbm(bundle, cfg, seeds=[42], save_dir=tmp,
                                   num_threads=2)
            preds = jg.predict_lgbm(models, bundle)
            self.assertEqual(len(preds), 1)
            self.assertEqual(preds[0].shape, (3, 150))
            self.assertTrue(np.isfinite(preds[0]).all())
            loaded = jg.load_lgbm_models(tmp, 'joint_rerank')
            preds2 = jg.predict_lgbm(loaded, bundle)
            np.testing.assert_allclose(preds[0], preds2[0], atol=1e-6)


if __name__ == '__main__':
    unittest.main()
