"""方法特征白名单、哈希校验与统一加载的合成验收测试。"""
from __future__ import annotations

import copy
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from common.joint import (  # noqa: E402
    METHOD_IDS,
    atomic_json,
    atomic_jsonl,
    atomic_npz,
    candidate_order_hash,
    config,
    query_keys_hash,
    read_json,
    save_feature_bundle,
)
from policy import joint_features as JF  # noqa: E402
from policy.joint_history import HISTORY_COLUMNS, HISTORY_GATE_COLUMNS, MEMORY_COLUMNS  # noqa: E402


def make_cfg():
    cfg = copy.deepcopy(config())
    cfg['domains'] = ['biology']
    cfg['bright_domains'] = ['biology']
    cfg['other_domains'] = []
    cfg['candidate']['pool_size'] = 3
    return cfg


def qrow(split, conv, turn, depth, query, history):
    return {
        'split': split, 'domain': 'biology', 'conversation': conv,
        'turn': turn, 'topic': f'{conv}_turn_{turn}', 'depth': depth,
        'query': query, 'history': history,
    }


def crow(topic, rank, doc, bge_rank=1, tokens=100):
    return {
        'schema': 'joint-candidates-v1', 'topic': topic, 'doc_id': doc,
        'merged_rank': rank, 'bge_rank': bge_rank, 'bge_doc_tokens': tokens,
    }


def write_split(root: Path, split: str, queries, buckets, cfg):
    base = root / 'shared' / split / 'biology'
    base.mkdir(parents=True, exist_ok=True)
    atomic_json(base / 'queries.json', queries)
    doc_ids = [[c['doc_id'] for c in sorted(b, key=lambda x: x['merged_rank'])]
               for b in buckets]
    atomic_jsonl(base / 'candidates.jsonl', [
        c for b in buckets for c in sorted(b, key=lambda x: x['merged_rank'])])
    qhash = query_keys_hash(queries)
    chash = candidate_order_hash([q['topic'] for q in queries], doc_ids)
    atomic_json(base / 'candidates.meta.json', {
        'schema': 'joint-candidates-v1', 'split': split, 'domain': 'biology',
        'query_hash': qhash, 'candidate_hash': chash,
        'counts': {'queries': len(queries), 'candidates_per_query': 3},
    })
    return qhash, chash


def build_fixture(tmp: Path):
    root = tmp / 'root'
    cfg = make_cfg()
    train_queries = [
        qrow('train', 'convA', 1, 0, 'What is AlphaBeta?', ''),
        qrow('train', 'convA', 2, 1, 'Tell me about Gamma?',
             'Q: What is AlphaBeta?\nA: alpha beta answer Gamma.'),
    ]
    train_buckets = [
        [crow('convA_turn_1', 1, 'd1', 1, 100), crow('convA_turn_1', 2, 'd2', 2, 200),
         crow('convA_turn_1', 3, 'd3', 3, 300)],
        [crow('convA_turn_2', 1, 'd2', 2, 200), crow('convA_turn_2', 2, 'd3', 1, 300),
         crow('convA_turn_2', 3, 'd1', 3, 100)],
    ]
    dev_queries = [qrow('dev', 'convD', 1, 0, 'Dev question?', '')]
    dev_buckets = [[crow('convD_turn_1', 1, 'd1', 1, 100),
                    crow('convD_turn_1', 2, 'd2', 2, 200),
                    crow('convD_turn_1', 3, 'd3', 3, 300)]]
    tqh, tch = write_split(root, 'train', train_queries, train_buckets, cfg)
    dqh, dch = write_split(root, 'dev', dev_queries, dev_buckets, cfg)
    N, K = len(train_queries), 3
    Fb = len(JF.BASE_FEATURE_COLUMNS) + 1  # 含一个额外安全基础列
    base_cols = list(JF.BASE_FEATURE_COLUMNS) + ['extra_safe_feature']
    rng = np.random.default_rng(7)
    base_feat = rng.normal(size=(N, K, Fb)).astype(np.float32)
    base_mask = np.ones((N, K, Fb), dtype=bool)
    loo_idx = base_cols.index('loo_center_cos')
    base_mask[0, 0, loo_idx] = False
    base_feat[0, 0, loo_idx] = 999.0  # 无效处哨兵值，必须被替换为 NaN
    for split, qhash, chash in (('train', tqh, tch), ('dev', dqh, dch)):
        base = root / 'shared' / split / 'biology'
        if split == 'dev':
            # Dev 使用同一布局的一行
            feat = base_feat[:1].copy()
            mask = base_mask[:1].copy()
        else:
            feat, mask = base_feat, base_mask
        save_feature_bundle(base / 'base_features.npz', feat, mask, {
            'schema': 'joint-base-features-v1', 'columns': base_cols,
            'query_hash': qhash, 'candidate_hash': chash,
            'masked_columns': ['loo_center_cos'],
        })
    # context
    G = len(JF.ANCHOR_GATE_COLUMNS)
    ctx_cols = list(JF.ANCHOR_GATE_COLUMNS) + ['extra_context']
    ctx = rng.normal(size=(N, G + 1)).astype(np.float32)
    ctx_mask = np.ones((N, G + 1), dtype=bool)
    ctx_mask[0, JF.ANCHOR_GATE_COLUMNS.index('bge_full_gap_top1_top2')] = False
    ctx[0, JF.ANCHOR_GATE_COLUMNS.index('bge_full_gap_top1_top2')] = 123.0
    dev_ctx = ctx[:1].copy()
    dev_ctx_mask = ctx_mask[:1].copy()
    for split, qhash, chash, c, cm in (
            ('train', tqh, tch, ctx, ctx_mask), ('dev', dqh, dch, dev_ctx, dev_ctx_mask)):
        base = root / 'shared' / split / 'biology'
        atomic_npz(base / 'context.npz', context=c, context_mask=cm)
        atomic_json(base / 'context.meta.json', {
            'schema': 'joint-context-v1', 'columns': ctx_cols,
            'query_hash': qhash, 'candidate_hash': chash,
        })
    # LightOn features
    lo_cols = list(JF.LIGHTON_COLUMNS)
    lo = rng.normal(size=(N, K, 5)).astype(np.float32) + 3.0
    lo_mask = np.ones((N, K, 5), dtype=bool)
    lz = lo_cols.index('lighton_z')
    lo_mask[0, 2, lz] = False
    lo[0, 2, lz] = 777.0
    for split, qhash, chash in (('train', tqh, tch), ('dev', dqh, dch)):
        base = root / 'shared' / split / 'biology'
        f, m = (lo, lo_mask) if split == 'train' else (lo[:1], lo_mask[:1])
        save_feature_bundle(base / 'features_lighton.npz', f, m, {
            'schema': 'joint-lighton-features-v1', 'columns': lo_cols,
            'query_hash': qhash, 'candidate_hash': chash,
            'masked_columns': ['lighton_z'], 'prompt_sha': 'p' * 64,
        })
    # Prior features
    for fold in range(5):
        vals = (0.1 * fold + np.arange(N * K, dtype=np.float32).reshape(N, K, 1) * 0.01)
        save_feature_bundle(
            root / 'shared/train/biology' / f'prior_fold{fold}.npz',
            vals.astype(np.float32), np.ones(vals.shape, bool), {
                'schema': 'joint-prior-features-v1', 'kind': 'fold', 'fold': fold,
                'split': 'train', 'domain': 'biology',
                'columns': ['prior_cond_logit_delta'], 'masked_columns': [],
                'query_hash': tqh, 'candidate_hash': tch,
            })
    dev_prior = (np.arange(K, dtype=np.float32).reshape(1, K, 1) * 0.05)
    save_feature_bundle(
        root / 'shared/dev/biology/prior_dev.npz', dev_prior,
        np.ones(dev_prior.shape, bool), {
            'schema': 'joint-prior-features-v1', 'kind': 'dev', 'fold': None,
            'split': 'dev', 'domain': 'biology',
            'columns': ['prior_cond_logit_delta'], 'masked_columns': [],
            'query_hash': dqh, 'candidate_hash': dch,
        })
    # History features / gate
    hcols = list(HISTORY_COLUMNS)
    hfeat = rng.normal(size=(N, K, len(hcols))).astype(np.float32)
    hmask = np.ones((N, K, len(hcols)), dtype=bool)
    for name in ('hist_mem_prev_max_cos', 'hist_ans_last_bm25_raw'):
        idx = hcols.index(name)
        hmask[0, :, idx] = False
        hfeat[0, :, idx] = np.nan
    gate = rng.normal(size=(N, len(HISTORY_GATE_COLUMNS))).astype(np.float32)
    gate_mask = np.ones(gate.shape, dtype=bool)
    gi = HISTORY_GATE_COLUMNS.index('qh_entity_overlap')
    gate_mask[0, gi] = False
    gate[0, gi] = np.nan
    for split, qhash, chash in (('train', tqh, tch), ('dev', dqh, dch)):
        base = root / 'shared' / split / 'biology'
        f, m = (hfeat, hmask) if split == 'train' else (hfeat[:1], hmask[:1])
        g, gm = (gate, gate_mask) if split == 'train' else (gate[:1], gate_mask[:1])
        save_feature_bundle(base / 'history_features.npz', f, m, {
            'schema': 'joint-history-features-v1', 'columns': hcols,
            'query_hash': qhash, 'candidate_hash': chash,
            'masked_columns': ['hist_mem_prev_max_cos'], 'domain': 'biology',
            'split': split,
        })
        atomic_npz(base / 'history_gate.npz', gate=g, gate_mask=gm)
        atomic_json(base / 'history_gate.meta.json', {
            'schema': 'joint-history-gate-v1', 'columns': list(HISTORY_GATE_COLUMNS),
            'query_hash': qhash, 'candidate_hash': chash,
            'masked_columns': ['qh_entity_overlap'], 'domain': 'biology', 'split': split,
        })
    return {
        'root': root, 'cfg': cfg, 'base_cols': base_cols, 'base_feat': base_feat,
        'base_mask': base_mask, 'ctx_cols': ctx_cols, 'ctx': ctx, 'ctx_mask': ctx_mask,
        'lo': lo, 'lo_mask': lo_mask, 'lo_cols': lo_cols, 'hfeat': hfeat,
        'hmask': hmask, 'gate': gate, 'gate_mask': gate_mask,
        'tqh': tqh, 'tch': tch, 'dqh': dqh, 'dch': dch,
    }


class WhitelistTest(unittest.TestCase):
    def test_method_columns_and_rejections(self):
        base = list(JF.BASE_FEATURE_COLUMNS)
        c1 = JF.columns_for_method('hybrid_retrieval', base)
        c2 = JF.columns_for_method('full_pool_rerank', base)
        c3 = JF.columns_for_method('adaptive_prior', base)
        c4 = JF.columns_for_method('history_evidence', base)
        self.assertEqual(c1, base)
        self.assertEqual(c2, base + JF.LIGHTON_COLUMNS)
        self.assertEqual(c3, base + JF.LIGHTON_COLUMNS + ['prior_cond_logit_delta'])
        self.assertEqual(c4, base + JF.LIGHTON_COLUMNS + ['prior_cond_logit_delta']
                         + list(HISTORY_COLUMNS))
        for method in METHOD_IDS:
            cols = JF.columns_for_method(method, base)
            JF.assert_columns(method, cols, base)
        bad_cases = [
            ('hybrid_retrieval', ['lighton_z']),
            ('hybrid_retrieval', ['prior_cond_logit_delta']),
            ('hybrid_retrieval', ['hist_mem_count']),
            ('full_pool_rerank', ['prior_cond_logit_delta']),
            ('full_pool_rerank', ['hist_mem_count']),
            ('adaptive_prior', ['hist_mem_count']),
            ('adaptive_prior', ['unknown_feature']),
            ('history_evidence', ['dashscope_score']),
            ('joint_rerank', ['gold_label_flag']),
            ('ndcg_gain', ['ideal_dcg10']),
        ]
        for method, cols in bad_cases:
            with self.assertRaises(ValueError, msg=(method, cols)):
                JF.assert_columns(method, cols, base)
        # 方法 3 允许 lighton+prior，但仍拒绝历史
        JF.assert_columns('adaptive_prior', ['lighton_z', 'prior_cond_logit_delta'], base)
        # 基础列混入后续模块/云端列必须拒绝
        with self.assertRaises(ValueError):
            JF.columns_for_method('hybrid_retrieval', base + ['lighton_raw_diff'])
        with self.assertRaises(ValueError):
            JF.columns_for_method('hybrid_retrieval', base + ['dashscope_feature'])
        with self.assertRaises(ValueError):
            JF.columns_for_method('hybrid_retrieval', base[:-1])


class LoaderTest(unittest.TestCase):
    def test_all_methods_and_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fx = build_fixture(tmp)
            root, cfg = fx['root'], fx['cfg']
            base_cols = fx['base_cols']
            # ---- 方法 1 不依赖 LightOn/prior/history：删除它们后仍可加载
            isolated = tmp / 'isolated'
            shutil.copytree(root, isolated)
            for split in ('train', 'dev'):
                b = isolated / 'shared' / split / 'biology'
                for name in ('features_lighton.npz', 'features_lighton.meta.json',
                             'history_features.npz', 'history_features.meta.json',
                             'history_gate.npz', 'history_gate.meta.json'):
                    if (b / name).exists():
                        (b / name).unlink()
                for p in b.glob('prior_*.npz'):
                    p.unlink()
                for p in b.glob('prior_*.meta.json'):
                    p.unlink()
            b1 = JF.load_method_features(isolated, 'train', 'biology', 'hybrid_retrieval',
                                         cfg=cfg)
            self.assertEqual(b1['columns'], base_cols)
            self.assertEqual(b1['features'].shape, (2, 3, len(base_cols)))
            self.assertEqual(b1['anchor_allowed_sources'], [True, False, False, False])
            self.assertFalse(b1['anchor_mask'][:, :, 1:].any())
            self.assertTrue(b1['anchor_mask'][:, :, 0].all())
            bm25_i = base_cols.index('bm25_b1_z')
            np.testing.assert_allclose(b1['anchor_sources'][:, :, 0],
                                       fx['base_feat'][:, :, bm25_i], atol=1e-6)
            self.assertEqual(b1['memory_columns'], [])
            self.assertEqual(b1['history_gate'].shape, (2, 0))
            # 无效处哨兵值被替换为 NaN 且 mask=False
            loo_j = base_cols.index('loo_center_cos')
            self.assertFalse(b1['mask'][0, 0, loo_j])
            self.assertTrue(np.isnan(b1['features'][0, 0, loo_j]))
            self.assertTrue(np.isfinite(b1['features'][0, 1, loo_j]))
            # 方法 2 在隔离根缺 LightOn 必须报错
            with self.assertRaises(FileNotFoundError):
                JF.load_method_features(isolated, 'train', 'biology',
                                        'full_pool_rerank', cfg=cfg)

            # ---- 方法 2：加入 LightOn，但锚点仍固定 BM25 源
            b2 = JF.load_method_features(root, 'train', 'biology', 'full_pool_rerank', cfg=cfg)
            self.assertEqual(b2['columns'],
                             base_cols + list(JF.LIGHTON_COLUMNS))
            self.assertEqual(b2['anchor_allowed_sources'], [True, False, False, False])
            self.assertFalse(b2['anchor_mask'][:, :, 1:].any())
            lo_start = len(base_cols)
            lo_z = JF.LIGHTON_COLUMNS.index('lighton_z')
            self.assertFalse(b2['mask'][0, 2, lo_start + lo_z])
            self.assertTrue(np.isnan(b2['features'][0, 2, lo_start + lo_z]))
            self.assertEqual(b2['history_gate'].shape, (2, 0))
            # 方法 2 不得加载 prior/history：删掉它们也能工作
            only2 = tmp / 'only2'
            shutil.copytree(root, only2)
            for split in ('train', 'dev'):
                b = only2 / 'shared' / split / 'biology'
                for name in ('history_features.npz', 'history_features.meta.json',
                             'history_gate.npz', 'history_gate.meta.json'):
                    if (b / name).exists():
                        (b / name).unlink()
                for p in b.glob('prior_*.npz'):
                    p.unlink()
                for p in b.glob('prior_*.meta.json'):
                    p.unlink()
            JF.load_method_features(only2, 'train', 'biology', 'full_pool_rerank', cfg=cfg)

            # ---- 方法 3：需要 fold、使用 prior；四个锚点源可用且掩码正确
            with self.assertRaises(ValueError):
                JF.load_method_features(root, 'train', 'biology', 'adaptive_prior', cfg=cfg)
            b3 = JF.load_method_features(root, 'train', 'biology', 'adaptive_prior', fold=0,
                                         cfg=cfg)
            self.assertEqual(b3['anchor_allowed_sources'], [True, True, True, True])
            self.assertTrue(b3['anchor_mask'][:, :, 0].all())
            self.assertTrue(b3['anchor_mask'][:, :, 1].all())
            self.assertTrue(b3['anchor_mask'][:, :, 2].all())
            # lighton_z 掩码传播到锚点源 3
            self.assertFalse(b3['anchor_mask'][0, 2, 3])
            self.assertTrue(np.isnan(b3['anchor_sources'][0, 2, 3]))
            self.assertTrue(b3['anchor_mask'][0, 0, 3])
            bge_i = base_cols.index('bge_full_z')
            rrf_i = base_cols.index('rrf_score_z')
            np.testing.assert_allclose(b3['anchor_sources'][:, :, 1],
                                       fx['base_feat'][:, :, bge_i], atol=1e-6)
            np.testing.assert_allclose(b3['anchor_sources'][:, :, 2],
                                       fx['base_feat'][:, :, rrf_i], atol=1e-6)
            expected_lo_anchor = np.where(fx['lo_mask'][:, :, lo_z],
                                          fx['lo'][:, :, lo_z], np.nan)
            np.testing.assert_allclose(b3['anchor_sources'][:, :, 3],
                                       expected_lo_anchor, atol=1e-6, equal_nan=True)
            prior_col = b3['columns'].index('prior_cond_logit_delta')
            expected_p0 = 0.1 * 0 + np.arange(6, dtype=np.float32).reshape(2, 3) * 0.01
            np.testing.assert_allclose(b3['features'][:, :, prior_col], expected_p0, atol=1e-6)
            b3f2 = JF.load_method_features(root, 'train', 'biology', 'adaptive_prior',
                                           fold=2, cfg=cfg)
            expected_p2 = 0.1 * 2 + np.arange(6, dtype=np.float32).reshape(2, 3) * 0.01
            np.testing.assert_allclose(b3f2['features'][:, :, prior_col], expected_p2, atol=1e-6)
            # 方法 3 不加载历史：删历史文件仍可加载
            nohist = tmp / 'nohist'
            shutil.copytree(root, nohist)
            for split in ('train', 'dev'):
                b = nohist / 'shared' / split / 'biology'
                for name in ('history_features.npz', 'history_features.meta.json',
                             'history_gate.npz', 'history_gate.meta.json'):
                    if (b / name).exists():
                        (b / name).unlink()
            JF.load_method_features(nohist, 'train', 'biology', 'adaptive_prior', fold=0,
                                    cfg=cfg)
            # Dev 用 prior_dev 且 fold 不需要
            b3dev = JF.load_method_features(root, 'dev', 'biology', 'adaptive_prior', cfg=cfg)
            exp_dev = np.arange(3, dtype=np.float32) * 0.05
            np.testing.assert_allclose(
                b3dev['features'][0, :, prior_col], exp_dev, atol=1e-6)

            # ---- 方法 4/5/6：历史特征 + 门控
            for mid in ('history_evidence', 'ndcg_gain', 'joint_rerank'):
                b4 = JF.load_method_features(root, 'train', 'biology', mid, fold=1, cfg=cfg)
                self.assertEqual(b4['columns'][-len(HISTORY_COLUMNS):], HISTORY_COLUMNS)
                self.assertEqual(b4['memory_columns'], MEMORY_COLUMNS)
                self.assertEqual(b4['history_gate_columns'], HISTORY_GATE_COLUMNS)
                np.testing.assert_allclose(b4['history_gate'], fx['gate'], atol=1e-6,
                                           equal_nan=True)
                np.testing.assert_array_equal(b4['history_gate_mask'], fx['gate_mask'])
                hist_start = len(b4['columns']) - len(HISTORY_COLUMNS)
                m_idx = HISTORY_COLUMNS.index('hist_mem_prev_max_cos')
                self.assertFalse(b4['mask'][0, :, hist_start + m_idx].any())
                self.assertTrue(np.isnan(b4['features'][0, :, hist_start + m_idx]).all())
                self.assertTrue(b4['mask'][1, :, hist_start + m_idx].all())
            # 方法 4 缺历史文件必须报错
            with self.assertRaises(FileNotFoundError):
                JF.load_method_features(nohist, 'train', 'biology', 'history_evidence',
                                        fold=0, cfg=cfg)
            # 方法 3 缺 prior 文件必须报错
            noprior = tmp / 'noprior'
            shutil.copytree(root, noprior)
            (noprior / 'shared/train/biology/prior_fold1.npz').unlink()
            with self.assertRaises(FileNotFoundError):
                JF.load_method_features(noprior, 'train', 'biology', 'adaptive_prior',
                                        fold=1, cfg=cfg)
            # 白名单哈希稳定且方法间不同
            h1 = JF.load_method_features(root, 'train', 'biology', 'hybrid_retrieval',
                                         cfg=cfg)['feature_whitelist_sha']
            h1b = JF.load_method_features(root, 'train', 'biology', 'hybrid_retrieval',
                                          cfg=cfg)['feature_whitelist_sha']
            h2 = b2['feature_whitelist_sha']
            h3 = b3['feature_whitelist_sha']
            h4 = JF.load_method_features(root, 'train', 'biology', 'history_evidence',
                                         fold=1, cfg=cfg)['feature_whitelist_sha']
            self.assertEqual(h1, h1b)
            self.assertEqual(len({h1, h2, h3, h4}), 4)

    def test_context_values_and_masks(self):
        with tempfile.TemporaryDirectory() as td:
            fx = build_fixture(Path(td))
            b = JF.load_method_features(fx['root'], 'train', 'biology',
                                        'hybrid_retrieval', cfg=fx['cfg'])
            self.assertEqual(b['context_columns'], list(JF.ANCHOR_GATE_COLUMNS))
            idx = JF.ANCHOR_GATE_COLUMNS.index('bge_full_gap_top1_top2')
            self.assertFalse(b['context_mask'][0, idx])
            self.assertTrue(np.isnan(b['context'][0, idx]))
            self.assertTrue(b['context_mask'][1, idx])
            valid = b['context_mask']
            self.assertTrue(np.isfinite(b['context'][valid]).all())

    def test_hash_column_and_shape_failures(self):
        with tempfile.TemporaryDirectory() as td:
            fx = build_fixture(Path(td))
            cfg = fx['cfg']
            root = fx['root']
            base = root / 'shared/train/biology'

            def fresh(name):
                dest = Path(td) / name
                shutil.copytree(root, dest)
                return dest

            # 篡改 base meta query_hash
            r = fresh('bad_qhash')
            mp = r / 'shared/train/biology/base_features.meta.json'
            meta = read_json(mp)
            meta['query_hash'] = 'f' * 64
            atomic_json(mp, meta)
            with self.assertRaises(ValueError):
                JF.load_method_features(r, 'train', 'biology', 'hybrid_retrieval', cfg=cfg)
            # 篡改 candidate meta candidate_hash
            r = fresh('bad_chash')
            mp = r / 'shared/train/biology/candidates.meta.json'
            meta = read_json(mp)
            meta['candidate_hash'] = '0' * 64
            atomic_json(mp, meta)
            with self.assertRaises(ValueError):
                JF.load_method_features(r, 'train', 'biology', 'hybrid_retrieval', cfg=cfg)
            # 缺失必需基础列
            r = fresh('missing_col')
            b = r / 'shared/train/biology'
            data = np.load(b / 'base_features.npz')
            cols = list(fx['base_cols'])
            keep = [i for i, c in enumerate(cols) if c != 'loo_center_cos']
            save_feature_bundle(
                b / 'base_features.npz', data['features'][:, :, keep],
                data['mask'][:, :, keep],
                {'schema': 'joint-base-features-v1',
                 'columns': [cols[i] for i in keep],
                 'query_hash': fx['tqh'], 'candidate_hash': fx['tch']})
            with self.assertRaises(ValueError):
                JF.load_method_features(r, 'train', 'biology', 'hybrid_retrieval', cfg=cfg)
            # context 缺少门控必需列
            r = fresh('missing_ctx_col')
            b = r / 'shared/train/biology'
            data = np.load(b / 'context.npz')
            cols = list(fx['ctx_cols'])
            keep = [i for i, c in enumerate(cols) if c != 'rrf_gap_top1_top2']
            atomic_npz(b / 'context.npz', context=data['context'][:, keep],
                       context_mask=data['context_mask'][:, keep])
            atomic_json(b / 'context.meta.json', {
                'schema': 'joint-context-v1', 'columns': [cols[i] for i in keep],
                'query_hash': fx['tqh'], 'candidate_hash': fx['tch']})
            with self.assertRaises(ValueError):
                JF.load_method_features(r, 'train', 'biology', 'hybrid_retrieval', cfg=cfg)
            # LightOn 缺列
            r = fresh('missing_lo_col')
            b = r / 'shared/train/biology'
            data = np.load(b / 'features_lighton.npz')
            cols = list(JF.LIGHTON_COLUMNS)
            keep = [i for i, c in enumerate(cols) if c != 'lighton_z']
            save_feature_bundle(
                b / 'features_lighton.npz', data['features'][:, :, keep],
                data['mask'][:, :, keep],
                {'schema': 'joint-lighton-features-v1',
                 'columns': [cols[i] for i in keep],
                 'query_hash': fx['tqh'], 'candidate_hash': fx['tch']})
            with self.assertRaises(ValueError):
                JF.load_method_features(r, 'train', 'biology', 'full_pool_rerank', cfg=cfg)
            # 有效掩码处非有限值
            r = fresh('nonfinite')
            b = r / 'shared/train/biology'
            feat = fx['base_feat'].copy()
            feat[1, 1, 0] = np.nan
            save_feature_bundle(b / 'base_features.npz', feat, fx['base_mask'], {
                'schema': 'joint-base-features-v1', 'columns': fx['base_cols'],
                'query_hash': fx['tqh'], 'candidate_hash': fx['tch']})
            with self.assertRaises(ValueError):
                JF.load_method_features(r, 'train', 'biology', 'hybrid_retrieval', cfg=cfg)
            # 行数不匹配
            r = fresh('bad_rows')
            b = r / 'shared/train/biology'
            save_feature_bundle(b / 'base_features.npz', fx['base_feat'][:1],
                                fx['base_mask'][:1], {
                                    'schema': 'joint-base-features-v1',
                                    'columns': fx['base_cols'],
                                    'query_hash': fx['tqh'],
                                    'candidate_hash': fx['tch']})
            with self.assertRaises(ValueError):
                JF.load_method_features(r, 'train', 'biology', 'hybrid_retrieval', cfg=cfg)

    def test_candidate_reorder_restores_identical_result(self):
        with tempfile.TemporaryDirectory() as td:
            fx = build_fixture(Path(td))
            root, cfg = fx['root'], fx['cfg']
            orig = JF.load_method_features(root, 'train', 'biology', 'history_evidence',
                                           fold=0, cfg=cfg)
            other = Path(td) / 'shuffled'
            shutil.copytree(root, other)
            for split in ('train', 'dev'):
                b = other / 'shared' / split / 'biology'
                lines = [json.loads(x) for x in
                         (b / 'candidates.jsonl').read_text().splitlines()]
                lines = list(reversed(lines))
                # 故意打乱同一轮内的书写顺序（merged_rank 仍为 1..3）
                atomic_jsonl(b / 'candidates.jsonl', lines)
            got = JF.load_method_features(other, 'train', 'biology', 'history_evidence',
                                          fold=0, cfg=cfg)
            self.assertEqual(orig['query_hash'], got['query_hash'])
            self.assertEqual(orig['candidate_hash'], got['candidate_hash'])
            np.testing.assert_array_equal(orig['features'], got['features'])
            np.testing.assert_array_equal(orig['mask'], got['mask'])
            np.testing.assert_array_equal(orig['anchor_sources'], got['anchor_sources'])
            np.testing.assert_array_equal(orig['anchor_mask'], got['anchor_mask'])
            np.testing.assert_array_equal(orig['history_gate'], got['history_gate'])
            # 重复 merged_rank / 重复 doc_id / 少候选都失败
            b = other / 'shared/train/biology'
            base_lines = [json.loads(x) for x in (b / 'candidates.jsonl').read_text().splitlines()]
            for mutate in ('dup_rank', 'dup_doc', 'missing'):
                lines = copy.deepcopy(base_lines)
                if mutate == 'dup_rank':
                    lines[1]['merged_rank'] = lines[0]['merged_rank']
                elif mutate == 'dup_doc':
                    lines[1]['doc_id'] = lines[0]['doc_id']
                else:
                    lines = lines[:-1]
                atomic_jsonl(b / 'candidates.jsonl', lines)
                with self.assertRaises(ValueError, msg=mutate):
                    JF.load_method_features(other, 'train', 'biology', 'hybrid_retrieval',
                                            cfg=cfg)


if __name__ == '__main__':
    unittest.main()
