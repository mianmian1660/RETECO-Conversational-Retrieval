"""合成测试：百篇候选重排的两个新逐轮损失（discount_pair / first_hit）。

本地无 torch 时用 pytest.importorskip 跳过 torch 部分；纯 numpy 数学参照
（名次、折扣权重矩阵、辅助项、权重规范化）始终运行。所有输入均为合成小张量。
"""
from __future__ import annotations

import copy
import json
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

try:
    import pytest
except Exception:  # pragma: no cover
    pytest = None

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


def require_torch():
    if pytest is not None:
        return pytest.importorskip('torch')
    if torch is None:
        raise unittest.SkipTest('torch missing')
    return torch


def softplus_np(x: float) -> float:
    return math.log1p(math.exp(-abs(x))) + max(x, 0.0)


class TestPureNumpyLossMath(unittest.TestCase):
    def test_loss_weight_defaults_override_and_errors(self):
        self.assertEqual(js.DEFAULT_LOSS_WEIGHTS, {'base': 0.7, 'aux': 0.3})
        self.assertEqual(js.normalize_loss_weights(), {'base': 0.7, 'aux': 0.3})
        self.assertEqual(js.normalize_loss_weights(None), {'base': 0.7, 'aux': 0.3})
        self.assertEqual(js.normalize_loss_weights({'aux': 0.4}),
                         {'base': 0.7, 'aux': 0.4})
        self.assertEqual(js.normalize_loss_weights({'base': 0.5, 'aux': 0.5}),
                         {'base': 0.5, 'aux': 0.5})
        for bad in ({'other': 1.0}, {'base': -0.1}, {'base': float('nan')},
                    {'base': 0.0, 'aux': 0.0}, 'not-a-mapping'):
            with self.assertRaises(ValueError):
                js.normalize_loss_weights(bad)
        self.assertEqual(js.loss_target_function('ce'), 'listwise_ce')
        self.assertEqual(js.loss_target_function('ndcg_gain'),
                         'idcg_weighted_listwise')
        self.assertIn('discount_weighted_pairwise_softplus',
                      js.loss_target_function('discount_pair'))
        self.assertIn('first_hit_logsumexp',
                      js.loss_target_function('first_hit'))
        with self.assertRaises(ValueError):
            js.loss_target_function('unknown')

    def test_stable_ranks_and_discount_ties(self):
        scores = np.array([[1.0, 1.0, 0.0, 0.0]])
        ranks = js.stable_ranks_desc_np(scores)
        np.testing.assert_array_equal(ranks, [[1, 2, 3, 4]])
        discounts = js.discount_by_rank_np(ranks)
        expected = [1.0, 1.0 / math.log2(3), 0.5, 1.0 / math.log2(5)]
        np.testing.assert_allclose(discounts[0], expected, rtol=1e-12)
        # 第 11 名及以后折扣为零。
        d11 = js.discount_by_rank_np(np.arange(1, 13)[None, :])[0]
        self.assertEqual(float(d11[10]), 0.0)
        self.assertEqual(float(d11[11]), 0.0)
        self.assertAlmostEqual(float(d11[9]), 1.0 / math.log2(11), places=12)

    def test_discount_pair_single_positive_hand_calculated(self):
        scores = np.array([[1.5, 0.7, 0.2, -0.4]])
        y = np.array([[1.0, 0.0, 0.0, 0.0]])
        R = np.array([1])
        weights = js.discount_pair_weight_matrix_np(scores, y, R)
        self.assertEqual(weights.shape, (1, 4, 4))
        # 降序名次就是候选序 1..4；D(1)=1。
        d = [1.0, 1.0 / math.log2(3), 0.5, 1.0 / math.log2(5)]
        for j in (1, 2, 3):
            self.assertAlmostEqual(float(weights[0, 0, j]), 1.0 - d[j], places=12)
        # 只有 pos x nonpos 配对非零。
        for i in (0, 1, 2, 3):
            self.assertAlmostEqual(float(weights[0, i, 0]), 0.0, places=12)
        for j in (1, 2, 3):
            for i in (1, 2, 3):
                self.assertAlmostEqual(float(weights[0, i, j]), 0.0, places=12)
        w_sum = sum(1.0 - d[j] for j in (1, 2, 3))
        self.assertGreater(w_sum, 1.0)  # 触发 /max(1, Σw) 的分母分支
        num = sum((1.0 - d[j]) * softplus_np(scores[0, j] - scores[0, 0])
                  for j in (1, 2, 3))
        expected_aux = num / max(1.0, w_sum)
        got = js.discount_pair_aux_np(scores, y, R)[0]
        self.assertAlmostEqual(float(got), expected_aux, places=12)
        self.assertAlmostEqual(w_sum, 3.0 - sum(d[1:]), places=12)

    def test_discount_pair_multi_positive_hand_calculated(self):
        scores = np.array([[2.0, 0.5, -1.0, -0.5]])
        y = np.array([[1.0, 1.0, 0.0, 0.0]])
        R = np.array([2])
        # 候选序按分数：0(1),1(2),3(3),2(4)。
        ranks = js.stable_ranks_desc_np(scores)[0]
        np.testing.assert_array_equal(ranks, [1, 2, 4, 3])
        d = {0: 1.0, 1: 1.0 / math.log2(3),
             2: 1.0 / math.log2(5), 3: 1.0 / math.log2(4)}
        D = 1.0 + 1.0 / math.log2(3)
        weights = js.discount_pair_weight_matrix_np(scores, y, R)[0]
        for i in (0, 1):
            for j in (2, 3):
                expected_w = abs(d[i] - d[j]) / D
                self.assertAlmostEqual(float(weights[i, j]), expected_w, places=12)
        w_sum = sum(abs(d[i] - d[j]) / D for i in (0, 1) for j in (2, 3))
        self.assertLess(w_sum, 1.0)  # 分母 max(1, Σw) 取 1
        num = sum(abs(d[i] - d[j]) / D * softplus_np(scores[0, j] - scores[0, i])
                  for i in (0, 1) for j in (2, 3))
        got = js.discount_pair_aux_np(scores, y, R)[0]
        self.assertAlmostEqual(float(got), num / 1.0, places=12)

    def test_discount_pair_outside_top10_only_top10_pairs_nonzero(self):
        k = 12
        scores = np.linspace(12.0, 1.0, k)[None, :]
        y = np.zeros((1, k))
        y[0, 10] = 1.0  # 正例排第 11，折扣为 0
        R = np.array([1])
        weights = js.discount_pair_weight_matrix_np(scores, y, R)[0]
        discounts = js.discount_by_rank_np(
            js.stable_ranks_desc_np(scores))[0]
        for j in range(k):
            expected = abs(discounts[10] - discounts[j]) if j != 10 else 0.0
            self.assertAlmostEqual(float(weights[10, j]), expected, places=12)
        # 正例与第 12 名（折扣同为 0）权重为零。
        self.assertEqual(float(weights[10, 11]), 0.0)
        for j in range(10):
            self.assertGreater(float(weights[10, j]), 0.0)

    def test_first_hit_aux_hand_and_ordering(self):
        scores = np.array([[2.0, 0.5, -1.0]])
        y = np.array([[1.0, 0.0, 0.0]])
        expected = math.log(1.0 + math.exp(-1.5) + math.exp(-3.0))
        got = js.first_hit_aux_np(scores, y)[0]
        self.assertAlmostEqual(float(got), expected, places=12)
        # 多正例：logsumexp(全部) - logsumexp(正例)。
        y_multi = np.array([[1.0, 1.0, 0.0]])
        expected_multi = math.log(
            (1.0 + math.exp(-1.5) + math.exp(-3.0))
            / (1.0 + math.exp(-1.5)))
        got_multi = js.first_hit_aux_np(scores, y_multi)[0]
        self.assertAlmostEqual(float(got_multi), expected_multi, places=12)
        self.assertGreaterEqual(float(got_multi), 0.0)
        self.assertLess(float(got_multi), float(got))
        # 同一组分数把正例放到更低名次，辅助项变大；H=0 行为 0。
        base = np.array([3.0, 2.0, 1.0])
        s_two = np.stack([base, base])
        y_two = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        aux_two = js.first_hit_aux_np(s_two, y_two)
        self.assertGreaterEqual(float(aux_two[0]), 0.0)
        self.assertGreater(float(aux_two[1]), float(aux_two[0]))
        y_zero = np.array([[0.0, 0.0, 0.0]])
        self.assertEqual(float(js.first_hit_aux_np(scores, y_zero)[0]), 0.0)

    def test_discount_pair_aux_zero_for_h_zero(self):
        scores = np.array([[1.0, 0.0], [0.2, 0.1]])
        y = np.array([[0.0, 0.0], [1.0, 0.0]])
        R = np.array([2, 1])
        aux = js.discount_pair_aux_np(scores, y, R)
        self.assertEqual(float(aux[0]), 0.0)
        self.assertTrue(math.isfinite(float(aux[1])))


class TestTorchTop100Losses(unittest.TestCase):
    def setUp(self):
        require_torch()

    # ---------------- 旧模式保持不变
    def test_old_modes_unchanged(self):
        scores = torch.tensor([[2.0, 0.5, -1.0]], requires_grad=True)
        y = torch.tensor([[1.0, 0.0, 0.0]])
        R = torch.tensor([1])
        logp = torch.log_softmax(scores, dim=-1)[0]
        ce = js.per_query_losses(scores, y, R, 'ce')[0]
        ndcg = js.per_query_losses(scores, y, R, 'ndcg_gain')[0]
        self.assertAlmostEqual(float(ce), float(-logp[0]), places=6)
        self.assertAlmostEqual(float(ndcg), float(-logp[0]), places=6)
        # 多正例 IDCG 加权。
        s2 = torch.tensor([[1.5, 0.7, 0.2, -0.4]])
        y2 = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
        R2 = torch.tensor([2])
        logp2 = torch.log_softmax(s2, dim=-1)[0]
        D = 1.0 + 1.0 / math.log2(3)
        self.assertAlmostEqual(
            float(js.per_query_losses(s2, y2, R2, 'ndcg_gain')[0]),
            float(-(logp2[0] + logp2[1]) / D), places=6)
        self.assertAlmostEqual(
            float(js.per_query_losses(s2, y2, R2, 'ce')[0]),
            float(-(logp2[0] + logp2[1]) / 2.0), places=6)

    # ---------------- discount_pair 手算
    def test_discount_pair_single_and_multi_positive_hand(self):
        # 单正例：sum w > 1，需要除以 sum w；同时检查 max(1, Σw)。
        scores = torch.tensor([[1.5, 0.7, 0.2, -0.4]])
        y = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        R = torch.tensor([1])
        l0 = -torch.log_softmax(scores, dim=-1)[0, 0]
        d = [1.0, 1.0 / math.log2(3), 0.5, 1.0 / math.log2(5)]
        w = [1.0 - d[j] for j in (1, 2, 3)]
        num = sum(w[k] * softplus_np(float(scores[0, j] - scores[0, 0]))
                  for k, j in enumerate((1, 2, 3)))
        aux = num / max(1.0, sum(w))
        expected = 0.7 * float(l0) + 0.3 * aux
        got = float(js.per_query_losses(scores, y, R, 'discount_pair')[0])
        self.assertAlmostEqual(got, expected, places=5)
        # 默认权重必须等于显式 0.7/0.3；可覆盖。
        explicit = float(js.per_query_losses(
            scores, y, R, 'discount_pair', loss_weights={'base': 0.7, 'aux': 0.3})[0])
        self.assertAlmostEqual(got, explicit, places=6)
        custom = float(js.per_query_losses(
            scores, y, R, 'discount_pair', loss_weights={'base': 0.5, 'aux': 0.5})[0])
        self.assertAlmostEqual(custom, 0.5 * float(l0) + 0.5 * aux, places=5)

        # 多正例：sum w < 1，分母取 1；与 numpy 参照一致。
        s2 = torch.tensor([[2.0, 0.5, -1.0, -0.5]])
        y2 = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
        R2 = torch.tensor([2])
        D = 1.0 + 1.0 / math.log2(3)
        logp_m = torch.log_softmax(s2, dim=-1)
        l0_m = -(logp_m[0, 0] + logp_m[0, 1]) / D
        aux_m = float(js.discount_pair_aux_np(s2.numpy(), y2.numpy(), R2.numpy())[0])
        expected_m = 0.7 * float(l0_m) + 0.3 * aux_m
        got_m = float(js.per_query_losses(s2, y2, R2, 'discount_pair')[0])
        self.assertAlmostEqual(got_m, expected_m, places=5)

    def test_discount_pair_ties_and_outside_top10(self):
        # 同分按候选序：候选 0 名次 1、候选 1 名次 2。
        scores = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
        y = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
        R = torch.tensor([1])
        weights = js.discount_pair_weight_matrix_np(
            scores.numpy(), y.numpy(), R.numpy())
        aux_np = js.discount_pair_aux_np(
            scores.numpy(), y.numpy(), R.numpy())[0]
        l0 = -torch.log_softmax(scores, dim=-1)[0, 1]
        expected = 0.7 * float(l0) + 0.3 * float(aux_np)
        got = float(js.per_query_losses(scores, y, R, 'discount_pair')[0])
        self.assertAlmostEqual(got, expected, places=5)
        # 手算核对：正例 rank=2 折扣 1/log2(3)，非正例 rank=1/3/4。
        d = [1.0, 1.0 / math.log2(3), 0.5, 1.0 / math.log2(5)]
        self.assertAlmostEqual(float(weights[0, 1, 0]),
                               abs(d[1] - d[0]), places=12)
        self.assertAlmostEqual(float(weights[0, 1, 2]),
                               abs(d[1] - d[2]), places=12)
        self.assertAlmostEqual(float(weights[0, 1, 3]),
                               abs(d[1] - d[3]), places=12)

        # 正例在第 11 名：与第 12 名（同样折扣 0）配对权重为 0。
        k = 12
        s_long = torch.linspace(12.0, 1.0, k).unsqueeze(0)
        y_long = torch.zeros(1, k)
        y_long[0, 10] = 1.0
        R_long = torch.tensor([1])
        aux_long = js.discount_pair_aux_np(
            s_long.numpy(), y_long.numpy(), R_long.numpy())[0]
        l0_long = -torch.log_softmax(s_long, dim=-1)[0, 10]
        got_long = float(js.per_query_losses(
            s_long, y_long, R_long, 'discount_pair')[0])
        self.assertAlmostEqual(got_long,
                               0.7 * float(l0_long) + 0.3 * float(aux_long),
                               places=5)

    def test_discount_pair_rank_uses_detached_scores(self):
        # 名次权重来自 detached 分数，但 softplus 对分数可导。
        scores = torch.tensor([[2.0, 1.0, 0.0]], requires_grad=True)
        y = torch.tensor([[1.0, 0.0, 0.0]])
        R = torch.tensor([1])
        loss = js.per_query_losses(scores, y, R, 'discount_pair').sum()
        loss.backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertGreater(float(scores.grad.abs().sum()), 0.0)

    def test_h_zero_and_r_zero_and_all_h_zero(self):
        for mode in ('discount_pair', 'first_hit'):
            scores = torch.tensor([[1.0, 0.5, 0.0], [0.2, 0.1, 0.3]],
                                  requires_grad=True)
            y = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
            R = torch.tensor([2, 1])
            per = js.per_query_losses(scores, y, R, mode)
            self.assertEqual(float(per[0]), 0.0)
            self.assertGreater(float(per[1]), 0.0)
            loss = js.listwise_loss(scores, y, R, loss_mode=mode,
                                    sample_weights=torch.tensor([100.0, 1.0]))
            self.assertAlmostEqual(float(loss), float(per[1]), places=6)
            loss.backward()
            self.assertTrue(torch.isfinite(scores.grad).all())
            # H=0 行梯度严格为零。
            self.assertTrue(torch.equal(scores.grad[0], torch.zeros(3)))
            self.assertGreater(float(scores.grad[1].abs().sum()), 0.0)

            # R=0 审计拒绝。
            with self.assertRaises(ValueError):
                js.per_query_losses(torch.tensor([[1.0, 0.0]]),
                                    torch.tensor([[1.0, 0.0]]),
                                    torch.tensor([0]), mode)
            # 全部 H=0 返回零损失且保留梯度图。
            z_scores = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
            z_loss = js.listwise_loss(z_scores, torch.zeros(2, 2),
                                      torch.tensor([1, 1]), loss_mode=mode)
            self.assertEqual(float(z_loss.detach()), 0.0)
            self.assertTrue(z_loss.requires_grad)
            z_loss.backward()
            self.assertTrue(torch.isfinite(z_scores.grad).all())

    # ---------------- first_hit 手算与大小关系
    def test_first_hit_hand_and_relationships(self):
        scores = torch.tensor([[2.0, 0.5, -1.0]], requires_grad=True)
        y = torch.tensor([[1.0, 0.0, 0.0]])
        R = torch.tensor([1])
        logp = torch.log_softmax(scores, dim=-1)[0]
        l0 = -logp[0]
        lse_all = torch.logsumexp(scores[0], dim=0)
        lse_pos = torch.logsumexp(
            scores[0].masked_fill(y[0] <= 0, float('-inf')), dim=0)
        aux = lse_all - lse_pos
        expected = 0.7 * l0 + 0.3 * aux
        got = js.per_query_losses(scores, y, R, 'first_hit')[0]
        self.assertAlmostEqual(float(got), float(expected), places=6)
        hand_aux = math.log(1.0 + math.exp(-1.5) + math.exp(-3.0))
        self.assertAlmostEqual(float(aux), hand_aux, places=6)
        self.assertGreaterEqual(float(aux), 0.0)

        # 多正例手算。
        y2 = torch.tensor([[1.0, 1.0, 0.0]])
        R2 = torch.tensor([2])
        aux2 = js.first_hit_aux_np(scores.detach().numpy(), y2.numpy())[0]
        logp2 = torch.log_softmax(scores, dim=-1)[0]
        l0_2 = -(logp2[0] + logp2[1]) / (1.0 + 1.0 / math.log2(3))
        expected2 = 0.7 * l0_2 + 0.3 * aux2
        got2 = js.per_query_losses(scores, y2, R2, 'first_hit')[0]
        self.assertAlmostEqual(float(got2), float(expected2), places=5)

        # 同一组分数给正例更高分：辅助项与总损失下降。
        s_hi = torch.tensor([[3.0, 2.0, 1.0]])
        s_lo = torch.tensor([[1.0, 2.0, 3.0]])
        y_one = torch.tensor([[1.0, 0.0, 0.0]])
        R_one = torch.tensor([1])
        hi = float(js.per_query_losses(s_hi, y_one, R_one, 'first_hit')[0])
        lo = float(js.per_query_losses(s_lo, y_one, R_one, 'first_hit')[0])
        self.assertLess(hi, lo)
        # 梯度连通且有限。
        s_grad = torch.tensor([[2.0, 0.5, -1.0]], requires_grad=True)
        js.per_query_losses(s_grad, y, R, 'first_hit').sum().backward()
        self.assertTrue(torch.isfinite(s_grad.grad).all())
        self.assertGreater(float(s_grad.grad.abs().sum()), 0.0)

    # ---------------- 域权重只应用一次与分母
    def test_listwise_domain_weights_applied_once(self):
        scores = torch.tensor([[2.0, 1.0, 0.0],
                               [1.0, 0.0, -1.0],
                               [0.5, 0.2, -0.3]])
        y = torch.tensor([[1.0, 1.0, 0.0],
                          [1.0, 0.0, 0.0],
                          [1.0, 1.0, 0.0]])
        R = torch.tensor([2, 5, 2])
        domains = ['a', 'a', 'b']
        w_np = inverse_domain_turn_weights(domains)
        w = torch.as_tensor(w_np, dtype=scores.dtype)
        for mode in ('discount_pair', 'first_hit'):
            per = js.per_query_losses(scores, y, R, mode)
            expected = float((per * w).sum() / w.sum())
            got_dom = float(js.listwise_loss(scores, y, R, domains=domains,
                                             loss_mode=mode))
            got_w = float(js.listwise_loss(scores, y, R, loss_mode=mode,
                                           sample_weights=w_np))
            self.assertAlmostEqual(got_dom, expected, places=6)
            self.assertAlmostEqual(got_w, expected, places=6)
            # 自定义 loss_weights 经由 listwise_loss 正确传递且只合并一次。
            per_c = js.per_query_losses(scores, y, R, mode,
                                        loss_weights={'base': 0.5, 'aux': 0.5})
            got_c = float(js.listwise_loss(
                scores, y, R, domains=domains, loss_mode=mode,
                loss_weights={'base': 0.5, 'aux': 0.5}))
            self.assertAlmostEqual(
                got_c, float((per_c * w).sum() / w.sum()), places=6)

    def test_listwise_h_zero_excluded_from_denominator(self):
        scores = torch.tensor([[2.0, 0.0, 0.0],
                               [0.0, 0.0, 0.0],
                               [1.0, 1.0, 1.0]])
        y = torch.tensor([[1.0, 0.0, 0.0],
                          [0.0, 0.0, 0.0],
                          [1.0, 0.0, 0.0]])
        R = torch.tensor([1, 2, 1])
        domains = ['a', 'b', 'a']
        w_all = torch.as_tensor(
            inverse_domain_turn_weights(domains), dtype=scores.dtype)
        valid = torch.tensor([True, False, True])
        for mode in ('discount_pair', 'first_hit'):
            per = js.per_query_losses(scores, y, R, mode)
            self.assertEqual(float(per[1]), 0.0)
            w_valid = w_all[valid]
            expected = float((per[valid] * w_valid).sum() / w_valid.sum())
            got = float(js.listwise_loss(scores, y, R, domains=domains,
                                         loss_mode=mode))
            self.assertAlmostEqual(got, expected, places=6)
            # 显式样本权重下 H=0 轮次即使权重极大也不进入分子/分母。
            sw = torch.tensor([2.0, 1000.0, 5.0])
            expected_sw = float((per[0] * 2.0 + per[2] * 5.0) / 7.0)
            got_sw = float(js.listwise_loss(scores, y, R, loss_mode=mode,
                                            sample_weights=sw))
            self.assertAlmostEqual(got_sw, expected_sw, places=6)

    # ---------------- prepare_inputs / train_setrank / checkpoint 兼容
    def _small_cfg(self, epochs: int = 1, batch_queries: int = 2) -> dict:
        cfg = copy.deepcopy(config())
        cfg['train']['hidden_dim'] = 8
        cfg['train']['heads'] = 2
        cfg['train']['layers'] = 1
        cfg['train']['dropout'] = 0.0
        cfg['train']['epochs'] = epochs
        cfg['train']['batch_queries'] = batch_queries
        cfg['dynamic_anchor']['gate_hidden'] = 4
        return cfg

    def _bundle(self, n: int = 3, k: int = 12, f: int = 4) -> dict:
        rng = np.random.default_rng(13)
        features = rng.normal(size=(n, k, f)).astype(np.float32)
        mask = np.isfinite(features)
        columns = ['f0', 'hist_mem_cos', 'depth_norm', 'f3']
        context_columns = list(js.ANCHOR_GATE_COLUMN_PREFERENCES)
        context = rng.normal(size=(n, len(context_columns))).astype(np.float32)
        history_gate_columns = list(js.HISTORY_GATE_COLUMN_PREFERENCES)
        history_gate = rng.normal(
            size=(n, len(history_gate_columns))).astype(np.float32)
        anchor_sources = rng.normal(size=(n, k, 4)).astype(np.float32)
        y = np.zeros((n, k), dtype=np.uint8)
        y[0, 0] = 1
        y[0, 3] = 1
        y[1, 1] = 1
        if n > 2:
            y[2, 2] = 1
        R = np.array([2, 1, 1][:n], dtype=np.int64)
        domains = ['biology', 'biology', 'drones'][:n]
        if n > 3:
            domains = domains + ['drones'] * (n - 3)
        return {
            'features': features, 'mask': mask, 'columns': columns,
            'context': context, 'context_mask': np.ones_like(context, dtype=bool),
            'context_columns': context_columns,
            'history_gate': history_gate,
            'history_gate_mask': np.ones_like(history_gate, dtype=bool),
            'history_gate_columns': history_gate_columns,
            'memory_columns': ['hist_mem_cos'],
            'anchor_sources': anchor_sources,
            'anchor_mask': np.ones((n, k, 4), dtype=bool),
            'y': y, 'R': R, 'domains': domains,
            'query_hash': 'synthetic-query-hash',
            'candidate_hash': 'synthetic-candidate-hash',
            'feature_whitelist_sha': 'synthetic-whitelist',
        }

    def test_prepare_inputs_accepts_new_loss_modes(self):
        cfg = self._small_cfg()
        bundle = self._bundle()
        old = js.prepare_inputs(bundle, 'ndcg_gain', cfg)
        self.assertEqual(old['loss_mode'], 'ndcg_gain')
        self.assertNotIn('loss_weights', old)
        for mode in ('discount_pair', 'first_hit'):
            prep = js.prepare_inputs(bundle, 'ndcg_gain', cfg, loss_mode=mode)
            self.assertEqual(prep['loss_mode'], mode)
            self.assertEqual(prep['loss_weights'], {'base': 0.7, 'aux': 0.3})
            self.assertTrue(prep['dynamic_anchor'])
            self.assertTrue(prep['history_gate_enabled'])
        prep_custom = js.prepare_inputs(
            bundle, 'ndcg_gain', cfg, loss_mode='discount_pair',
            loss_weights={'base': 0.6, 'aux': 0.4})
        self.assertEqual(prep_custom['loss_weights'],
                         {'base': 0.6, 'aux': 0.4})
        with self.assertRaises(ValueError):
            js.prepare_inputs(bundle, 'ndcg_gain', cfg, loss_mode='bad')

    def test_train_new_losses_records_metadata_and_roundtrip(self):
        cfg = self._small_cfg(epochs=2, batch_queries=2)
        bundle = self._bundle()
        bundle['y'][2, :] = 0  # 一个 H=0 轮次：保留在数据中但不产生梯度
        bundle['R'][2] = 1
        with tempfile.TemporaryDirectory() as tmp:
            model = js.train_setrank(
                bundle, cfg, 'ndcg_gain', seed=42, device='cpu', save_dir=tmp,
                loss_mode='discount_pair', method_label='discount_pair')
            ckpt = Path(tmp) / 'setrank_discount_pair_seed42.pt'
            log = Path(tmp) / 'training_log_discount_pair_seed42.json'
            self.assertTrue(ckpt.exists())
            self.assertTrue(log.exists())
            meta = json.loads(log.read_text(encoding='utf-8'))
            self.assertEqual(meta['method_id'], 'ndcg_gain')
            self.assertEqual(meta['method_label'], 'discount_pair')
            self.assertEqual(meta['loss_mode'], 'discount_pair')
            self.assertEqual(meta['arch']['loss_mode'], 'discount_pair')
            self.assertEqual(meta['loss_weights'], {'base': 0.7, 'aux': 0.3})
            self.assertEqual(meta['arch']['loss_weights'],
                             {'base': 0.7, 'aux': 0.3})
            self.assertEqual(meta['target_function'],
                             js.loss_target_function('discount_pair'))
            self.assertEqual(meta['arch']['target_function'],
                             js.loss_target_function('discount_pair'))
            self.assertEqual(meta['valid_positive_turns'], 2)
            self.assertEqual(meta['arch']['valid_positive_turns'], 2)
            self.assertEqual(meta['epochs'], 2)
            self.assertEqual(len(meta['history']), 2)
            for entry in meta['history']:
                self.assertEqual(set(entry),
                                 {'epoch', 'train_loss', 'queries', 'batches'})
                self.assertTrue(math.isfinite(entry['train_loss']))
                self.assertEqual(entry['queries'], 3)
                self.assertEqual(entry['batches'], 2)
            loaded, loaded_meta = js.load_setrank_checkpoint(ckpt)
            self.assertEqual(loaded_meta['loss_mode'], 'discount_pair')
            self.assertEqual(loaded.arch_meta['loss_mode'], 'discount_pair')
            pred = js.predict_setrank(loaded, bundle, 'ndcg_gain', device='cpu')
            self.assertEqual(pred.shape, (3, 12))
            self.assertTrue(np.isfinite(pred).all())
            # 模型可前向（与直接训练返回的模型一致加载）。
            self.assertIsNotNone(model)

        # first_hit 自定义权重：允许 method_id 仍为 ndcg_gain。
        with tempfile.TemporaryDirectory() as tmp:
            js.train_setrank(
                bundle, cfg, 'ndcg_gain', seed=43, device='cpu', save_dir=tmp,
                epochs=1, loss_mode='first_hit',
                loss_weights={'base': 0.6, 'aux': 0.4},
                method_label='first_hit')
            meta = json.loads(
                (Path(tmp) / 'training_log_first_hit_seed43.json')
                .read_text(encoding='utf-8'))
            self.assertEqual(meta['loss_mode'], 'first_hit')
            self.assertEqual(meta['loss_weights'], {'base': 0.6, 'aux': 0.4})
            self.assertEqual(meta['arch']['loss_weights'],
                             {'base': 0.6, 'aux': 0.4})
            self.assertEqual(
                meta['target_function'],
                js.loss_target_function('first_hit', {'base': 0.6, 'aux': 0.4}))
            self.assertEqual(meta['valid_positive_turns'], 2)

    def test_train_old_mode_metadata_schema_unchanged(self):
        cfg = self._small_cfg(epochs=1, batch_queries=2)
        bundle = self._bundle()
        with tempfile.TemporaryDirectory() as tmp:
            js.train_setrank(bundle, cfg, 'hybrid_retrieval', seed=42,
                             device='cpu', save_dir=tmp)
            ckpt = Path(tmp) / 'setrank_hybrid_retrieval_seed42.pt'
            log = Path(tmp) / 'training_log_hybrid_retrieval_seed42.json'
            self.assertTrue(ckpt.exists())
            self.assertTrue(log.exists())
            meta = json.loads(log.read_text(encoding='utf-8'))
            self.assertEqual(meta['method_id'], 'hybrid_retrieval')
            self.assertEqual(meta['loss_mode'], 'ce')
            for key in ('loss_weights', 'target_function',
                        'valid_positive_turns', 'method_label'):
                self.assertNotIn(key, meta)
                self.assertNotIn(key, meta['arch'])
            self.assertEqual(meta['history'][0].keys(),
                             {'epoch', 'train_loss', 'queries', 'batches'})
            loaded, loaded_meta = js.load_setrank_checkpoint(ckpt)
            self.assertEqual(loaded_meta['loss_mode'], 'ce')

    def test_train_new_mode_rejects_R_zero(self):
        cfg = self._small_cfg(epochs=1)
        bundle = self._bundle()
        bundle['R'] = np.array([0, 1, 1])
        with self.assertRaises(ValueError):
            js.train_setrank(bundle, cfg, 'ndcg_gain', seed=42, device='cpu',
                             loss_mode='discount_pair')


if __name__ == '__main__':
    unittest.main()
