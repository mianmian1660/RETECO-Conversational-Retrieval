"""合成测试：M 组排序器消融变换、A 标签视图、树复用与五折合并。

本地未安装 torch 时，模型前向/训练测试自动跳过；纯 numpy 测试始终运行。
所有夹具均为临时目录或小型合成数组，不读取真实语料、Dev 标签或服务器文件。
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from common import joint as common  # noqa: E402
from common import top100_ablation as TAB  # noqa: E402
from methods import joint_setrank as JS  # noqa: E402
from methods import top100_ablation_ranker as R  # noqa: E402
from policy import joint_features as JF  # noqa: E402
from policy import joint_history as JH  # noqa: E402
from policy import joint_prior as JP  # noqa: E402

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

HAS_TORCH = torch is not None


def _full_columns() -> list[str]:
    return JF.columns_for_method('ndcg_gain', JF.BASE_FEATURE_COLUMNS)


def make_bundle(n: int = 3, k: int = 150, *, seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    columns = _full_columns()
    features = rng.normal(size=(n, k, len(columns))).astype(np.float32)
    mask = np.ones(features.shape, dtype=bool)
    features[0, 5, 0] = np.nan
    mask[0, 5, 0] = False
    gate_cols = list(JH.HISTORY_GATE_COLUMNS)
    gate = rng.normal(size=(n, len(gate_cols))).astype(np.float32)
    gate_mask = np.ones(gate.shape, dtype=bool)
    gate_mask[1, 1] = False
    gate[1, 1] = np.nan
    context_cols = list(JF.ANCHOR_GATE_COLUMNS)
    context = rng.normal(size=(n, len(context_cols))).astype(np.float32)
    context_mask = np.ones(context.shape, dtype=bool)
    context_mask[2, 0] = False
    context[2, 0] = np.nan
    anchors = rng.normal(size=(n, k, 4)).astype(np.float32)
    anchor_mask = np.ones((n, k, 4), dtype=bool)
    anchor_mask[1, :, 3] = False
    anchor_mask[0, 7, :] = False  # 某候选全来源缺失
    anchors[~anchor_mask] = np.nan
    topics = [f'conv{i}_turn_1' for i in range(n)]
    domains = ['biology', 'biology', 'drones'][:n]
    if n > 3:
        domains += ['drones'] * (n - 3)
    return {
        'features': features,
        'mask': mask,
        'columns': columns,
        'context': context,
        'context_mask': context_mask,
        'context_columns': context_cols,
        'history_gate': gate,
        'history_gate_mask': gate_mask,
        'history_gate_columns': gate_cols,
        'memory_columns': list(JH.MEMORY_COLUMNS),
        'anchors': anchors,
        'anchor_sources': anchors,
        'anchor_mask': anchor_mask,
        'topics': topics,
        'domains': domains,
        'query_hash': 'synthetic-query-hash',
        'candidate_hash': 'synthetic-candidate-hash',
        'feature_hash': 'synthetic-source-feature-hash',
    }


class TestApplyRankerAblation(unittest.TestCase):
    def setUp(self):
        self.bundle = make_bundle()
        self.mode_cfg = {}

    def test_block_drops_history_and_gate(self):
        out = R.apply_ranker_ablation(self.bundle, 'block', self.mode_cfg)
        audit = out['audit']
        expected_cols = [c for c in _full_columns()
                         if c not in set(JH.HISTORY_COLUMNS)]
        self.assertEqual(out['columns'], expected_cols)
        self.assertEqual(len(out['columns']), 66)
        self.assertEqual(out['features'].shape, (3, 150, 66))
        self.assertEqual(out['mask'].shape, out['features'].shape)
        self.assertEqual(audit['removed_column_count'], 18)
        self.assertEqual(set(audit['removed_columns']), set(JH.HISTORY_COLUMNS))
        self.assertEqual(audit['history_gate_columns_after'], [])
        self.assertEqual(out['history_gate'].shape, (3, 0))
        self.assertEqual(out['history_gate_mask'].shape, (3, 0))
        self.assertEqual(audit['history_gate_input_dim_before'], 10)
        self.assertEqual(audit['history_gate_input_dim_after'], 0)
        self.assertEqual(audit['memory_indices_after'], [])
        self.assertEqual(out['memory_columns'], [])
        self.assertTrue(audit['tree_changed'])
        self.assertTrue(out['tree_changed'])
        self.assertEqual(out['gate_mode'], 'original')
        self.assertEqual(out['anchor_mode'], 'original')
        self.assertFalse(out['history_gate_enabled'])
        self.assertTrue(audit['residual_check']['ok'])
        self.assertEqual(audit['residual_check']['residual_columns'], [])
        self.assertEqual(audit['residual_check']['residual_mask_channels'], [])
        # 原始对象未被修改。
        self.assertEqual(len(self.bundle['columns']), 84)
        self.assertEqual(self.bundle['history_gate'].shape, (3, 5))

    def test_gate_keeps_all_columns_and_flags_const_one(self):
        out = R.apply_ranker_ablation(self.bundle, 'gate', self.mode_cfg)
        audit = out['audit']
        self.assertEqual(out['columns'], _full_columns())
        self.assertEqual(audit['removed_column_count'], 0)
        self.assertTrue(np.array_equal(out['features'], self.bundle['features'],
                                       equal_nan=True))
        self.assertTrue(np.array_equal(out['mask'], self.bundle['mask']))
        self.assertEqual(out['history_gate_columns'], JH.HISTORY_GATE_COLUMNS)
        self.assertTrue(np.array_equal(out['history_gate'], self.bundle['history_gate'],
                                       equal_nan=True))
        self.assertEqual(audit['history_gate_input_dim_before'], 10)
        self.assertEqual(audit['history_gate_input_dim_after'], 10)
        self.assertEqual(audit['memory_indices_before'], audit['memory_indices_after'])
        self.assertEqual(len(audit['memory_indices_after']), 7)
        self.assertEqual(out['gate_mode'], 'const_one')
        self.assertEqual(audit['gate_mode_after'], 'const_one')
        self.assertEqual(out['anchor_mode'], 'original')
        self.assertFalse(audit['tree_changed'])
        self.assertFalse(out['tree_changed'])
        self.assertTrue(audit['residual_check']['ok'])

    def test_memory_drops_memory_and_prev_overlap_and_gate(self):
        out = R.apply_ranker_ablation(self.bundle, 'memory', self.mode_cfg)
        audit = out['audit']
        dropped = set(JH.MEMORY_COLUMNS) | {'hist_prev_top5_overlap_bge_lighton'}
        expected_cols = [c for c in _full_columns() if c not in dropped]
        self.assertEqual(out['columns'], expected_cols)
        self.assertEqual(len(out['columns']), 76)
        self.assertEqual(set(audit['removed_columns']), dropped)
        self.assertEqual(audit['removed_column_count'], 8)
        remaining_hist = [c for c in out['columns'] if c in set(JH.HISTORY_COLUMNS)]
        expected_remain = sorted(set(JH.HISTORY_COLUMNS) - dropped)
        self.assertEqual(set(remaining_hist), set(expected_remain))
        self.assertEqual(len(remaining_hist), 10)
        self.assertNotIn('hist_prev_top5_overlap_bge_lighton', out['columns'])
        self.assertEqual(out['history_gate'].shape, (3, 0))
        self.assertEqual(out['history_gate_columns'], [])
        self.assertEqual(audit['history_gate_input_dim_after'], 0)
        self.assertEqual(out['memory_columns'], [])
        self.assertEqual(audit['memory_indices_after'], [])
        self.assertTrue(out['tree_changed'])
        self.assertTrue(audit['residual_check']['ok'])
        self.assertFalse(out['history_gate_enabled'])
        self.assertNotIn('has_history', out['history_gate_columns'])

    def test_answer_drops_ans_columns_and_gate_context_channel(self):
        out = R.apply_ranker_ablation(self.bundle, 'answer', self.mode_cfg)
        audit = out['audit']
        dropped = set(R.HISTORY_ANSWER_COLUMNS)
        self.assertEqual(len(dropped), 7)
        expected_cols = [c for c in _full_columns() if c not in dropped]
        self.assertEqual(out['columns'], expected_cols)
        self.assertEqual(len(out['columns']), 77)
        self.assertEqual(set(audit['removed_columns']), dropped)
        self.assertEqual(audit['removed_column_count'], 7)
        self.assertNotIn('hist_ans_present', out['columns'])
        self.assertNotIn('hist_ans_present', out['history_gate_columns'])
        self.assertEqual(out['history_gate_columns'],
                         [c for c in JH.HISTORY_GATE_COLUMNS if c != 'hist_ans_present'])
        self.assertEqual(out['history_gate'].shape, (3, 4))
        self.assertEqual(out['history_gate_mask'].shape, (3, 4))
        self.assertEqual(audit['history_gate_input_dim_before'], 10)
        self.assertEqual(audit['history_gate_input_dim_after'], 8)
        self.assertEqual(audit['removed_gate_columns'], ['hist_ans_present'])
        self.assertEqual(audit['removed_gate_mask_channels'], ['hist_ans_present__mask'])
        self.assertEqual(audit['memory_indices_before'], audit['memory_indices_after'])
        self.assertEqual(out['memory_columns'], list(JH.MEMORY_COLUMNS))
        self.assertTrue(out['history_gate_enabled'])
        self.assertTrue(out['tree_changed'])
        self.assertTrue(audit['residual_check']['ok'])
        self.assertEqual(audit['residual_check']['residual_gate_columns'], [])
        self.assertFalse(np.isin(out['history_gate_columns'], 'hist_ans_present').any())

    def test_prior_drops_only_prior_column(self):
        out = R.apply_ranker_ablation(self.bundle, 'prior', self.mode_cfg)
        audit = out['audit']
        self.assertEqual(audit['removed_columns'], ['prior_cond_logit_delta'])
        self.assertEqual(out['columns'],
                         [c for c in _full_columns() if c != 'prior_cond_logit_delta'])
        self.assertEqual(len(out['columns']), 83)
        self.assertNotIn('prior_cond_logit_delta', out['columns'])
        self.assertEqual(audit['history_gate_input_dim_after'], 10)
        self.assertEqual(out['history_gate_columns'], JH.HISTORY_GATE_COLUMNS)
        self.assertTrue(out['history_gate_enabled'])
        self.assertTrue(out['tree_changed'])
        # 删去 prior 列后 memory 列下标前移 1。
        self.assertEqual(audit['memory_indices_after'],
                         [i - 1 for i in audit['memory_indices_before']])
        self.assertTrue(audit['residual_check']['ok'])
        self.assertFalse(np.isin(out['columns'], 'prior_cond_logit_delta').any())

    def test_anchor_no_feature_change_equal_weight_flag(self):
        out = R.apply_ranker_ablation(self.bundle, 'anchor', self.mode_cfg)
        audit = out['audit']
        self.assertEqual(out['columns'], _full_columns())
        self.assertEqual(audit['removed_column_count'], 0)
        self.assertTrue(np.array_equal(out['features'], self.bundle['features'],
                                       equal_nan=True))
        self.assertTrue(np.array_equal(out['anchor_mask'], self.bundle['anchor_mask']))
        self.assertEqual(out['anchor_mode'], 'equal_weight')
        self.assertEqual(audit['anchor_mode_after'], 'equal_weight')
        self.assertEqual(out['gate_mode'], 'original')
        self.assertEqual(audit['history_gate_input_dim_after'], 10)
        self.assertEqual(audit['memory_indices_after'],
                         audit['memory_indices_before'])
        self.assertFalse(out['tree_changed'])
        self.assertFalse(audit['tree_changed'])
        self.assertTrue(audit['residual_check']['ok'])

    def test_errors_on_unknown_mode_missing_columns_and_bad_shapes(self):
        with self.assertRaises(ValueError):
            R.apply_ranker_ablation(self.bundle, 'unknown', {})
        # 已在别处删过列，再消融必须失败而不是静默保留掩码。
        stripped = copy.deepcopy(self.bundle)
        keep = [i for i, c in enumerate(stripped['columns'])
                if not c.startswith('hist_')]
        stripped['features'] = stripped['features'][:, :, keep]
        stripped['mask'] = stripped['mask'][:, :, keep]
        stripped['columns'] = [stripped['columns'][i] for i in keep]
        stripped['memory_columns'] = []
        stripped['history_gate'] = np.zeros((3, 0), dtype=np.float32)
        stripped['history_gate_mask'] = np.zeros((3, 0), dtype=bool)
        stripped['history_gate_columns'] = []
        with self.assertRaises(ValueError):
            R.apply_ranker_ablation(stripped, 'block', {})
        with self.assertRaises(ValueError):
            R.apply_ranker_ablation(stripped, 'memory', {})
        with self.assertRaises(ValueError):
            R.apply_ranker_ablation(stripped, 'answer', {})
        bad = copy.deepcopy(self.bundle)
        bad['mask'] = bad['mask'][:, :, :-1]
        with self.assertRaises(ValueError):
            R.apply_ranker_ablation(bad, 'gate', {})
        bad_anchor = copy.deepcopy(self.bundle)
        del bad_anchor['anchors']
        del bad_anchor['anchor_sources']
        with self.assertRaises(ValueError):
            R.apply_ranker_ablation(bad_anchor, 'anchor', {})
        bad_gate = copy.deepcopy(self.bundle)
        bad_gate['history_gate_columns'] = [
            c for c in bad_gate['history_gate_columns'] if c != 'hist_ans_present']
        bad_gate['history_gate'] = np.zeros((3, 4), dtype=np.float32)
        bad_gate['history_gate_mask'] = np.ones((3, 4), dtype=bool)
        with self.assertRaises(ValueError):
            R.apply_ranker_ablation(bad_gate, 'answer', {})

    def test_input_bundle_not_mutated(self):
        before_cols = list(self.bundle['columns'])
        before_shape = self.bundle['features'].shape
        before_gate = self.bundle['history_gate'].shape
        for mode in R.MODES:
            R.apply_ranker_ablation(self.bundle, mode, {})
        self.assertEqual(self.bundle['columns'], before_cols)
        self.assertEqual(self.bundle['features'].shape, before_shape)
        self.assertEqual(self.bundle['history_gate'].shape, before_gate)
        self.assertEqual(len(self.bundle['columns']), 84)


class TestTreeSignatureAndReuse(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.source = self.base / 'source'
        self.r_root = self.base / 'R'
        self.source.mkdir(parents=True)
        self.r_root.mkdir(parents=True)
        self.cfg = {
            'domains': ['biology', 'drones'],
            'source': {
                'S': {'root': str(self.source)},
                'R': {'root': str(self.r_root)},
            },
        }

    def tearDown(self):
        self.tmp.cleanup()

    def test_tree_signature_and_source_meta_verification(self):
        gate_bundle = R.apply_ranker_ablation(make_bundle(), 'gate', {})
        anchor_bundle = R.apply_ranker_ablation(make_bundle(), 'anchor', {})
        block_bundle = R.apply_ranker_ablation(make_bundle(), 'block', {})
        orig_sig = R.tree_feature_signature(make_bundle())
        self.assertEqual(R.tree_feature_signature(gate_bundle)['feature_hash'],
                         orig_sig['feature_hash'])
        self.assertEqual(R.tree_feature_signature(anchor_bundle)['feature_hash'],
                         orig_sig['feature_hash'])
        self.assertNotEqual(R.tree_feature_signature(block_bundle)['feature_hash'],
                            orig_sig['feature_hash'])
        self.assertEqual(len(block_bundle['columns']), 66)
        # 写一个与 gate 输入完全相同的源 LGBM meta。
        meta_dir = (self.source / 'models/oof/joint_rerank/fold0/lgbm')
        meta_dir.mkdir(parents=True)
        meta = {
            'schema': 'joint-lgbm-lambdarank-v1',
            'method_id': 'joint_rerank',
            'seeds': [42, 43, 44],
            'raw_columns': gate_bundle['columns'],
            'feature_names': gate_bundle['columns'] + [
                f'{c}__valid' for c in gate_bundle['columns']],
            'feature_hash': R.tree_feature_signature(gate_bundle)['feature_hash'],
        }
        meta_path = meta_dir / 'lgbm_joint_rerank_meta.json'
        meta_path.write_text(json.dumps(meta), encoding='utf-8')
        info = R.verify_tree_signature_against_source(
            gate_bundle, self.source, self.cfg, 0)
        self.assertTrue(info['raw_columns_match'])
        self.assertTrue(info['feature_hash_match'])
        self.assertEqual(Path(info['meta_path']).resolve(), meta_path.resolve())
        # 列变化的 block bundle 不得复用。
        with self.assertRaises(ValueError):
            R.verify_tree_signature_against_source(
                block_bundle, self.source, self.cfg, 0)
        # 篡改源哈希必须失败。
        meta['feature_hash'] = '0' * 64
        meta_path.write_text(json.dumps(meta), encoding='utf-8')
        with self.assertRaises(ValueError):
            R.verify_tree_signature_against_source(
                gate_bundle, self.source, self.cfg, 0)

    def test_load_reused_lgbm_scores_alignment_and_validation(self):
        bundle = make_bundle(n=4)
        bundle['domains'] = ['biology', 'biology', 'drones', 'drones']
        topics = bundle['topics']
        cache_root = self.r_root / 'cache/lgbm_replay/train/fold0'
        cache_root.mkdir(parents=True)
        expected = {}
        for domain, rows in (('biology', [0, 1]), ('drones', [2, 3])):
            dom_topics = [topics[i] for i in rows]
            # 缓存话题逆序，验证按 topic 对齐。
            cache_topics = list(reversed(dom_topics))
            lg = np.zeros((3, len(cache_topics), 150), dtype=np.float32)
            for si in range(3):
                for ci, topic in enumerate(cache_topics):
                    lg[si, ci, :] = float(si * 100 + topics.index(topic) + 1)
            np.savez(cache_root / f'{domain}.npz',
                     topics=np.asarray(cache_topics, dtype=np.str_),
                     lgbm_seed_scores=lg,
                     fused=np.zeros((len(cache_topics), 150), dtype=np.float32))
            for i in rows:
                expected[i] = [float(si * 100 + i + 1) for si in range(3)]
        scores, audit = R.load_reused_lgbm_scores(
            self.cfg, 0, bundle, ['biology', 'drones'], [42, 43, 44])
        self.assertEqual(scores.shape, (3, 4, 150))
        self.assertTrue(audit['tree_reused'])
        for i in range(4):
            for si in range(3):
                self.assertTrue(np.allclose(scores[si, i], expected[i][si]))
        # 重新排列 seeds 顺序。
        scores2, _ = R.load_reused_lgbm_scores(
            self.cfg, 0, bundle, ['biology', 'drones'], [44, 42])
        self.assertTrue(np.allclose(scores2[0], scores[2]))
        self.assertTrue(np.allclose(scores2[1], scores[0]))
        with self.assertRaises(ValueError):
            R.load_reused_lgbm_scores(self.cfg, 0, bundle, ['biology', 'drones'], [45])
        # 缺域缓存必须失败。
        (cache_root / 'drones.npz').unlink()
        with self.assertRaises(FileNotFoundError):
            R.load_reused_lgbm_scores(self.cfg, 0, bundle, ['biology', 'drones'],
                                      [42, 43, 44])


class TestBuildAblationBundle(unittest.TestCase):
    def test_build_uses_full_feature_dataset_and_applies_mode(self):
        cfg = copy.deepcopy(TAB.load_config())
        synthetic = make_bundle()
        synthetic['feature_hash'] = 'source-hash-xyz'
        synthetic['source_file_hashes'] = [{'domain': 'biology', 'files': {}}]
        with mock.patch('pipeline.joint_ranking._full_feature_dataset',
                        return_value=synthetic) as patched:
            out = R.build_ablation_bundle(
                REPO / 'runs/local-only-joint-ranking-20261221-2f5c3c2',
                cfg, fold=2, domains=['biology', 'drones'], mode='block')
        patched.assert_called_once()
        args = patched.call_args[0]
        self.assertEqual(args[2:], ('train', ['biology', 'drones'], 'ndcg_gain', 2))
        self.assertEqual(Path(args[0]), (REPO / 'runs/local-only-joint-ranking-20261221-2f5c3c2').resolve())
        # 传给旧加载器的配置去掉了私有路径键，保留旧字段。
        self.assertNotIn('_config_path', args[1])
        self.assertIn('candidate', args[1])
        self.assertEqual(out['columns'],
                         [c for c in _full_columns() if c not in set(JH.HISTORY_COLUMNS)])
        self.assertTrue(out['tree_changed'])
        self.assertIn('audit', out)
        self.assertEqual(out['audit']['source_feature_hash'], 'source-hash-xyz')
        self.assertEqual(out['source_feature_hash'], 'source-hash-xyz')
        self.assertIn('input_feature_hash', out)
        self.assertEqual(out['feature_hash'], out['input_feature_hash'])
        self.assertIn('tree_feature_hash', out)

    def test_build_rejects_unknown_mode(self):
        with self.assertRaises(ValueError):
            R.build_ablation_bundle(REPO, TAB.load_config(), 0, ['biology'], 'bogus')


def _make_source_fixture(base: Path, n_folds: int = 2) -> tuple[Path, dict]:
    """构造只含 Train 两域的小型只读来源（queries/labels/folds）。"""
    source = base / 'source'
    domains = ['biology', 'drones']
    folds = {
        'schema': 'joint-folds-v1', 'seed': 42, 'n_folds': n_folds,
        'group_key': ['domain', 'conversation'],
        'folds': [{'fold': f, 'conversations': {}, 'topics': {}, 'turns': {}}
                  for f in range(n_folds)],
        'per_domain': {},
    }
    for domain in domains:
        rows = []
        topics = []
        conv_to_fold = {f'c{i}': i % n_folds for i in range(2 * n_folds)}
        for conv, fold in conv_to_fold.items():
            topic = f'{conv}_turn_1'
            rows.append({
                'split': 'train', 'domain': domain, 'conversation': conv,
                'turn': 1, 'topic': topic, 'depth': 0, 'query': f'q {conv}',
                'history': '',
            })
            topics.append(topic)
            folds['folds'][fold]['conversations'].setdefault(domain, []).append(conv)
            folds['folds'][fold]['topics'].setdefault(domain, []).append(topic)
        qdir = source / 'shared/train' / domain
        qdir.mkdir(parents=True, exist_ok=True)
        (qdir / 'queries.json').write_text(
            json.dumps(rows, ensure_ascii=False), encoding='utf-8')
        ldir = source / 'labels/train'
        ldir.mkdir(parents=True, exist_ok=True)
        n = len(rows)
        y = np.zeros((n, 150), dtype=np.uint8)
        for i in range(n):
            y[i, i % 150] = 1
        Rarr = np.full(n, 3, dtype=np.int32)
        Harr = y.sum(axis=1).astype(np.int32)
        np.savez(ldir / f'{domain}.npz',
                 topics=np.asarray(topics, dtype=np.str_),
                 y=y, R=Rarr, H=Harr)
    folds['hash'] = common.fingerprint(
        {k: v for k, v in folds.items() if k != 'hash'})
    fdir = source / 'folds'
    fdir.mkdir(parents=True, exist_ok=True)
    (fdir / 'folds.json').write_text(json.dumps(folds), encoding='utf-8')
    cfg = {
        'domains': domains,
        'folds': {'n': n_folds},
        'source': {
            'S': {'root': str(source)},
            'R': {'root': str(base / 'R')},
        },
    }
    return source, cfg


class TestALabelViews(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.source, self.cfg = _make_source_fixture(self.base, n_folds=2)
        self.root = self.base / 'run'
        self.domains = ['biology', 'drones']

    def tearDown(self):
        self.tmp.cleanup()

    def test_write_and_load_a_only_views(self):
        summary = R.write_a_label_views(
            self.source, self.root, self.cfg, fold=0, domains=self.domains)
        self.assertTrue(summary['a_only'])
        for d in self.domains:
            self.assertTrue((self.root / 'labels_A/fold0' / f'{d}.npz').is_file())
            self.assertTrue((self.root / 'labels_A/fold0' / f'{d}.meta.json').is_file())
        view = R.load_a_label_view(self.root, self.cfg, 0, self.domains)
        self.assertTrue(view['a_only'])
        self.assertTrue(view['verified_against_source'])
        self.assertEqual(view['domains'], self.domains)
        # fold0 的 A 为 fold1 的对话 c1/c3（2 行/域）。
        for d in self.domains:
            dom = view['by_domain'][d]
            self.assertEqual(dom['topics'], [f'c1_turn_1', f'c3_turn_1'])
            self.assertEqual(set(dom['topics']), {'c1_turn_1', 'c3_turn_1'})
            self.assertNotIn('c0_turn_1', dom['topics'])
            self.assertEqual(dom['y'].shape, (2, 150))
            self.assertTrue((dom['row_fold'] == 0).sum() == 0)
        self.assertEqual(view['total_rows'], 4)
        # 内存构建与之等价且不含 B 行。
        built = R.load_a_labels_for_fold(
            self.source, self.cfg, 0, self.domains)
        self.assertTrue(built['a_only'])
        self.assertEqual(set(built['by_domain']['biology']['topics']),
                         {'c1_turn_1', 'c3_turn_1'})
        # 指定 root 且视图存在时直接读取。
        via_root = R.load_a_labels_for_fold(
            self.source, self.cfg, 0, self.domains, root=self.root)
        self.assertTrue(via_root['verified_against_source'])
        # fold1 的 A 为 c0/c2。
        R.write_a_label_views(self.source, self.root, self.cfg, fold=1,
                              domains=self.domains)
        view1 = R.load_a_label_view(self.root, self.cfg, 1, self.domains)
        self.assertEqual(set(view1['by_domain']['biology']['topics']),
                         {'c0_turn_1', 'c2_turn_1'})

    def test_pipeline_style_label_view_accepted(self):
        """兼容 pipeline `_ensure_a_label_views` 写出的精简格式（无 a_only 键）。"""
        R.write_a_label_views(self.source, self.root, self.cfg, 0, self.domains)
        src_npz = self.root / 'labels_A/fold0/biology.npz'
        with np.load(src_npz, allow_pickle=False) as z:
            topics = z['topics']
            y = z['y']
            Rarr = z['R']
            H = z['H']
        pipe_root = self.base / 'pipeline_run'
        d = pipe_root / 'labels_A/fold0'
        d.mkdir(parents=True)
        np.savez(d / 'biology.npz', topics=topics, y=y, R=Rarr, H=H)
        meta = {
            'schema': 'top100-ablation-a-label-view-v1',
            'domain': 'biology', 'fold': 0,
            'turns_A': int(len(topics)),
            'conversations_A': 2,
            'source_label_sha256': 'abc',
            'digest': 'xyz',
            'npz_sha256': common.sha256_file(d / 'biology.npz'),
            'created_utc': '2026-12-25T00:00:00Z',
            'note': '仅含 A 侧（fold != f）Train 标签行',
        }
        (d / 'biology.meta.json').write_text(json.dumps(meta), encoding='utf-8')
        view = R.load_a_label_view(pipe_root, self.cfg, 0, ['biology'])
        self.assertTrue(view['verified_against_source'])
        self.assertEqual(view['by_domain']['biology']['topics'],
                         [str(t) for t in topics.tolist()])
        # 无来源时也接受完整 pipeline 标记（且不混入 B）。
        view2 = R.load_a_label_view(pipe_root, {}, 0, ['biology'])
        self.assertFalse(view2['verified_against_source'])
        self.assertTrue(view2['a_only'])
        # 若同样格式混入 B topic，有来源时必须拒绝。
        y2 = np.vstack([y, np.zeros((1, 150), dtype=np.uint8)])
        R2 = np.append(Rarr, 3)
        H2 = np.append(H, 0)
        topics2 = np.append(topics, 'c0_turn_1')
        bad_root = self.base / 'pipeline_bad'
        bd = bad_root / 'labels_A/fold0'
        bd.mkdir(parents=True)
        np.savez(bd / 'biology.npz', topics=topics2, y=y2, R=R2, H=H2)
        meta_bad = dict(meta)
        meta_bad['turns_A'] = int(len(topics2))
        meta_bad['npz_sha256'] = common.sha256_file(bd / 'biology.npz')
        (bd / 'biology.meta.json').write_text(json.dumps(meta_bad), encoding='utf-8')
        with self.assertRaises(ValueError):
            R.load_a_label_view(bad_root, self.cfg, 0, ['biology'])

    def test_missing_view_raises_clear_error(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            R.load_a_label_view(self.root, self.cfg, 0, self.domains)
        self.assertIn('labels_A', str(ctx.exception))

    def test_view_rejects_b_row_leak_and_incomplete_a(self):
        R.write_a_label_views(self.source, self.root, self.cfg, 0, self.domains)
        # 1) row_fold 直接标出 B 行 -> 拒绝。
        path = self.root / 'labels_A/fold0/biology.npz'
        with np.load(path, allow_pickle=False) as z:
            data = {k: np.asarray(z[k]) for k in z.files}
        data['row_fold'] = np.asarray([0, 1], dtype=np.int32)
        bad_root = self.base / 'bad1'
        bad_dir = bad_root / 'labels_A/fold0'
        bad_dir.mkdir(parents=True)
        np.savez(bad_dir / 'biology.npz', **data)
        with self.assertRaises(ValueError):
            R.load_a_label_view(bad_root, self.cfg, 0, ['biology'])
        # 2) 伪造 row_fold 但混入 B topic -> 来源校验发现。
        with np.load(path, allow_pickle=False) as z:
            data = {k: np.asarray(z[k]) for k in z.files}
        data['topics'] = np.asarray(['c1_turn_1', 'c3_turn_1', 'c0_turn_1'],
                                    dtype=np.str_)
        data['y'] = np.vstack([data['y'], np.zeros((1, 150), dtype=np.uint8)])
        data['R'] = np.append(data['R'], 3)
        data['H'] = np.append(data['H'], 0)
        data['row_fold'] = np.asarray([1, 1, 1], dtype=np.int32)
        data['topics_hash'] = np.asarray(common.fingerprint(
            ['c1_turn_1', 'c3_turn_1', 'c0_turn_1']))
        bad_root2 = self.base / 'bad2'
        bad_dir2 = bad_root2 / 'labels_A/fold0'
        bad_dir2.mkdir(parents=True)
        np.savez(bad_dir2 / 'biology.npz', **data)
        with self.assertRaises(ValueError) as ctx:
            R.load_a_label_view(bad_root2, self.cfg, 0, ['biology'])
        self.assertIn('B', str(ctx.exception))
        # 3) 缺一个 A topic -> 不完整拒绝。
        with np.load(path, allow_pickle=False) as z:
            data = {k: np.asarray(z[k]) for k in z.files}
        data['topics'] = np.asarray(['c1_turn_1'], dtype=np.str_)
        data['y'] = data['y'][:1]
        data['R'] = data['R'][:1]
        data['H'] = data['H'][:1]
        data['row_fold'] = np.asarray([1], dtype=np.int32)
        data['topics_hash'] = np.asarray(common.fingerprint(['c1_turn_1']))
        bad_root3 = self.base / 'bad3'
        bad_dir3 = bad_root3 / 'labels_A/fold0'
        bad_dir3.mkdir(parents=True)
        np.savez(bad_dir3 / 'biology.npz', **data)
        with self.assertRaises(ValueError):
            R.load_a_label_view(bad_root3, self.cfg, 0, ['biology'])


class TestMergeRankerScores(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.source, self.cfg = _make_source_fixture(self.base, n_folds=2)
        self.root = self.base / 'run'
        self.domains = ['biology', 'drones']
        self.topics_by_domain = {}
        for d in self.domains:
            self.topics_by_domain[d] = [
                f'c{i}_turn_1' for i in range(4)]  # fold assignment c0,c2->0? n_folds=2
        # 与 fixture 一致：c_i -> i % 2。
        self.fold_by_domain = {d: {f'c{i}_turn_1': i % 2 for i in range(4)}
                               for d in self.domains}

    def tearDown(self):
        self.tmp.cleanup()

    def _write_folds(self):
        for d in self.domains:
            for f in range(2):
                topics = [t for t in self.topics_by_domain[d]
                          if self.fold_by_domain[d][t] == f]
                # 故意逆序写入，合并按 baseline 顺序对齐。
                topics = list(reversed(topics))
                n = len(topics)
                x = np.zeros((n, 150), dtype=np.float32)
                g = np.zeros((n, 150), dtype=np.float32)
                sr_b = np.zeros((3, n, 150), dtype=np.float32)
                sr_d = np.zeros((3, n, 150), dtype=np.float32)
                lg = np.zeros((3, n, 150), dtype=np.float32)
                for j, t in enumerate(topics):
                    base_val = float(self.topics_by_domain[d].index(t) + 1)
                    x[j] = base_val
                    g[j] = base_val + 10.0
                    for si in range(3):
                        sr_b[si, j] = base_val + si
                        sr_d[si, j] = base_val + si + 100
                        lg[si, j] = base_val + si + 200
                path = (self.root / 'scores/M-block/ranker' /
                        f'fold{f}' / f'{d}.npz')
                path.parent.mkdir(parents=True, exist_ok=True)
                meta = {'schema': R.SCHEMA_SCORE_FOLD, 'row_id': 'M-block',
                        'mode': 'block', 'fold': f, 'domain': d}
                np.savez(path,
                         topics=np.asarray(topics, dtype=np.str_),
                         domains=np.asarray([d] * n, dtype=np.str_),
                         fold=np.full(n, f, dtype=np.int32),
                         x150=x, g150=g,
                         setrank_seed_scores_B=sr_b,
                         setrank_seed_scores_D=sr_d,
                         lgbm_seed_scores=lg,
                         fused_B=x, fused_D=g,
                         feature_hash=np.asarray(f'fh-fold{f}'),
                         tree_reused=np.asarray(False),
                         meta=np.asarray(json.dumps(meta)))

    def test_merge_aligns_and_validates(self):
        self._write_folds()
        out = R.merge_ranker_scores(self.root, self.cfg, 'M-block', self.domains)
        self.assertEqual(out['status'], 'ok')
        self.assertEqual(out['total_rows'], 8)
        for d in self.domains:
            path = self.root / 'scores/M-block/ranker' / f'{d}.npz'
            self.assertTrue(path.is_file())
            self.assertTrue(path.with_suffix('.meta.json').is_file())
            with np.load(path, allow_pickle=False) as z:
                topics = [str(t) for t in z['topics'].tolist()]
                self.assertEqual(topics, self.topics_by_domain[d])
                fold = np.asarray(z['fold'])
                expected_fold = np.asarray(
                    [self.fold_by_domain[d][t] for t in topics], dtype=np.int32)
                self.assertTrue(np.array_equal(fold, expected_fold))
                for i, t in enumerate(topics):
                    base_val = float(self.topics_by_domain[d].index(t) + 1)
                    self.assertTrue(np.allclose(z['x150'][i], base_val))
                    self.assertTrue(np.allclose(z['g150'][i], base_val + 10.0))
                    for si in range(3):
                        self.assertAlmostEqual(float(z['setrank_seed_scores_B'][si, i, 0]),
                                               base_val + si, places=6)
                        self.assertAlmostEqual(float(z['setrank_seed_scores_D'][si, i, 0]),
                                               base_val + si + 100, places=6)
                        self.assertAlmostEqual(float(z['lgbm_seed_scores'][si, i, 0]),
                                               base_val + si + 200, places=6)
                self.assertEqual(z['feature_hash'].shape, (4,))
                self.assertEqual(set(z['feature_hash'].tolist()),
                                 {'fh-fold0', 'fh-fold1'})
                self.assertFalse(bool(np.asarray(z['tree_reused']).reshape(-1)[0]))

    def test_merge_rejects_missing_fold_duplicate_and_fold_mismatch(self):
        self._write_folds()
        path = self.root / 'scores/M-block/ranker/fold1/biology.npz'
        backup = path.read_bytes()
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            R.merge_ranker_scores(self.root, self.cfg, 'M-block', ['biology'])
        path.write_bytes(backup)
        # 篡改 fold 值。
        with np.load(path, allow_pickle=False) as z:
            data = {k: np.asarray(z[k]) for k in z.files}
        data['fold'] = np.zeros(len(data['topics']), dtype=np.int32)
        np.savez(path, **data)
        with self.assertRaises(ValueError):
            R.merge_ranker_scores(self.root, self.cfg, 'M-block', ['biology'])
        path.write_bytes(backup)
        # 跨折重复 topic。
        with np.load(path, allow_pickle=False) as z:
            data = {k: np.asarray(z[k]) for k in z.files}
        data['topics'] = np.asarray(['c0_turn_1', 'c2_turn_1'], dtype=np.str_)
        np.savez(path, **data)
        with self.assertRaises(ValueError):
            R.merge_ranker_scores(self.root, self.cfg, 'M-block', ['biology'])


@unittest.skipUnless(HAS_TORCH, '本地未安装 torch，跳过模型前向/训练测试')
class TestAblationSetRankModel(unittest.TestCase):
    def _tiny_inputs(self, n: int = 2, k: int = 5):
        g = torch.Generator().manual_seed(3)
        x = torch.randn(n, k, 4, generator=g)
        anchors = torch.randn(n, k, 4, generator=g)
        amask = torch.ones(n, k, 4, dtype=torch.bool)
        amask[1, :, 3] = False
        amask[0, 2, :] = False  # 该候选无可用来源
        actx = torch.randn(n, 4, generator=g)
        hctx = torch.randn(n, 4, generator=g)
        return x, anchors, amask, actx, hctx

    def _make_pair(self, **kwargs):
        base_kwargs = dict(
            input_dim=4, d_model=8, n_heads=2, n_layers=1, dropout=0.0,
            dynamic_anchor=True, history_gate=True, anchor_gate_dim=4,
            history_gate_dim=4, memory_indices=[0, 1], gate_hidden=4)
        base_kwargs.update(kwargs)
        torch.manual_seed(9)
        parent = JS.SetRankMLP(**{k: v for k, v in base_kwargs.items()
                                  if k not in ('gate_mode', 'anchor_mode')})
        with torch.no_grad():
            # 原实现 out_head 零初始化会让初始输出恒等于 anchor，无法观察门控/锚点差异；
            # 测试中给一个确定性非零输出头，确保前向差异可检验。
            gen = torch.Generator().manual_seed(11)
            parent.out_head.weight.copy_(torch.randn(parent.out_head.weight.shape, generator=gen) * 0.2)
            parent.out_head.bias.copy_(torch.randn(parent.out_head.bias.shape, generator=gen) * 0.1)
        torch.manual_seed(9)
        sub = R.AblationSetRankMLP(**base_kwargs)
        sub.load_state_dict(parent.state_dict())
        parent.eval()
        sub.eval()
        return parent, sub

    def _manual_forward(self, model, x, anchors, amask, actx, hctx,
                        gate_override=None):
        if model.history_gate_enabled:
            if gate_override is None:
                gate = torch.sigmoid(model.history_gate_net(hctx))
            else:
                gate = gate_override
            idx = torch.tensor(model.memory_indices, dtype=torch.long)
            mem = x.index_select(-1, idx)
            x = x.index_copy(-1, idx, mem * gate.unsqueeze(-1))
        if model.dynamic_anchor:
            anchor = model._dynamic_anchor(anchors, amask, actx)
        else:
            anchor = anchors[:, :, 0] * amask[:, :, 0].to(anchors.dtype)
        h = model.in_proj(x)
        h = model.encoder(h)
        delta = model.out_head(model.out_norm(h)).squeeze(-1)
        return anchor + delta

    def test_original_matches_parent_forward(self):
        parent, sub = self._make_pair()
        x, anchors, amask, actx, hctx = self._tiny_inputs()
        with torch.no_grad():
            p = parent(x, anchors=anchors, anchor_mask=amask,
                       anchor_gate_ctx=actx, history_gate_ctx=hctx)
            s = sub(x, anchors=anchors, anchor_mask=amask,
                    anchor_gate_ctx=actx, history_gate_ctx=hctx)
        self.assertTrue(torch.allclose(p, s, atol=1e-6))

    def test_gate_const_one_matches_manual_ones(self):
        _, const = self._make_pair(gate_mode='const_one')
        _, orig = self._make_pair(gate_mode='original')
        x, anchors, amask, actx, hctx = self._tiny_inputs()
        with torch.no_grad():
            out = const(x, anchors=anchors, anchor_mask=amask,
                        anchor_gate_ctx=actx, history_gate_ctx=hctx)
            expected = self._manual_forward(
                orig, x, anchors, amask, actx, hctx,
                gate_override=torch.ones(x.shape[0], 1, dtype=x.dtype))
            orig_out = orig(x, anchors=anchors, anchor_mask=amask,
                            anchor_gate_ctx=actx, history_gate_ctx=hctx)
        self.assertTrue(torch.allclose(out, expected, atol=1e-6))
        self.assertFalse(torch.allclose(out, orig_out, atol=1e-6))
        # 即使 history_gate_ctx 缺失也不应调用门控网络。
        with torch.no_grad():
            out_none = const(x, anchors=anchors, anchor_mask=amask,
                             anchor_gate_ctx=actx, history_gate_ctx=None)
        self.assertTrue(torch.allclose(out, out_none, atol=1e-6))
        self.assertEqual(const.arch_meta['gate_mode'], 'const_one')
        self.assertTrue(const.arch_meta['history_gate_const_one'])

    def test_anchor_equal_weight_semantics_and_forward(self):
        _, eq = self._make_pair(anchor_mode='equal_weight', history_gate=False)
        _, dyn = self._make_pair(anchor_mode='original', history_gate=False)
        x, anchors, amask, actx, hctx = self._tiny_inputs()
        with torch.no_grad():
            got = eq._dynamic_anchor(anchors, amask, actx)
            mask_f = amask.to(anchors.dtype)
            expected = (anchors * mask_f).sum(-1) / mask_f.sum(-1).clamp_min(1.0)
            expected = torch.where(amask.any(-1), expected,
                                   torch.zeros_like(expected))
        self.assertTrue(torch.allclose(got, expected, atol=1e-6))
        self.assertTrue(torch.allclose(got[0, 2], torch.zeros_like(got[0, 2])))
        with torch.no_grad():
            out = eq(x, anchors=anchors, anchor_mask=amask,
                     anchor_gate_ctx=actx, history_gate_ctx=hctx)
            expected_out = self._manual_forward(
                eq, x, anchors, amask, actx, hctx)
            dyn_out = dyn(x, anchors=anchors, anchor_mask=amask,
                          anchor_gate_ctx=actx, history_gate_ctx=hctx)
        self.assertTrue(torch.allclose(out, expected_out, atol=1e-6))
        self.assertFalse(torch.allclose(out, dyn_out, atol=1e-6))
        self.assertEqual(eq.arch_meta['anchor_mode'], 'equal_weight')
        self.assertTrue(eq.arch_meta['anchor_equal_weight'])

    def test_invalid_mode_combinations_raise(self):
        with self.assertRaises(ValueError):
            R.AblationSetRankMLP(
                input_dim=4, d_model=8, n_heads=2, n_layers=1, dropout=0.0,
                dynamic_anchor=True, history_gate=False, anchor_gate_dim=4,
                history_gate_dim=4, memory_indices=[0], gate_mode='const_one')
        with self.assertRaises(ValueError):
            R.AblationSetRankMLP(
                input_dim=4, d_model=8, n_heads=2, n_layers=1, dropout=0.0,
                dynamic_anchor=False, history_gate=False, anchor_gate_dim=4,
                history_gate_dim=4, memory_indices=[0], anchor_mode='equal_weight')

    def _tiny_training_bundle(self, n: int = 2, k: int = 4):
        rng = np.random.default_rng(5)
        columns = ['feat0', 'feat1', 'hist_mem_x', 'depth_norm']
        features = rng.normal(size=(n, k, 4)).astype(np.float32)
        mask = np.ones(features.shape, dtype=bool)
        context_cols = list(JF.ANCHOR_GATE_COLUMNS)
        context = rng.normal(size=(n, len(context_cols))).astype(np.float32)
        context_mask = np.ones(context.shape, dtype=bool)
        gate_cols = list(JH.HISTORY_GATE_COLUMNS)
        gate = np.zeros((n, len(gate_cols)), dtype=np.float32)
        gate[:, 0] = 1.0  # has_history
        gate_mask = np.ones(gate.shape, dtype=bool)
        anchors = rng.normal(size=(n, k, 4)).astype(np.float32)
        anchor_mask = np.ones((n, k, 4), dtype=bool)
        y = np.zeros((n, k), dtype=np.uint8)
        y[0, 0] = 1
        y[1, 1] = 1
        return {
            'features': features, 'mask': mask, 'columns': columns,
            'context': context, 'context_mask': context_mask,
            'context_columns': context_cols,
            'history_gate': gate, 'history_gate_mask': gate_mask,
            'history_gate_columns': gate_cols,
            'memory_columns': ['hist_mem_x'],
            'anchors': anchors, 'anchor_sources': anchors,
            'anchor_mask': anchor_mask,
            'y': y, 'R': np.ones(n, dtype=np.int32),
            'H': y.sum(axis=1).astype(np.int32),
            'domains': ['biology'] * n,
            'topics': [f't{i}' for i in range(n)],
            'query_hash': 'q', 'candidate_hash': 'c',
            'feature_hash': 'fh', 'source_feature_hash': 'sfh',
            'input_feature_hash': 'fh', 'tree_feature_hash': 'tfh',
            'tree_changed': False, 'ablation_mode': 'gate',
            'gate_mode': 'const_one', 'anchor_mode': 'original',
            'history_gate_enabled': True,
        }

    def test_train_predict_and_checkpoint_gate_and_anchor(self):
        cfg = copy.deepcopy(common.config())
        cfg['train'].update({'hidden_dim': 8, 'heads': 2, 'layers': 1,
                             'dropout': 0.0, 'epochs': 1, 'batch_queries': 2})
        cfg['dynamic_anchor']['gate_hidden'] = 4
        bundle = self._tiny_training_bundle()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            model, meta = R._train_ablation_setrank(
                bundle, cfg, seed=42, device='cpu', save_dir=td_p / 'gate',
                loss_mode='ndcg_gain', method_label=None,
                gate_mode='const_one', anchor_mode='original')
            self.assertEqual(meta['steps'], meta['optimizer_steps'])
            self.assertGreaterEqual(meta['steps'], 1)
            self.assertIn('sigs', meta)
            self.assertTrue(Path(meta['paths']['checkpoint']).is_file())
            self.assertTrue(Path(meta['paths']['training_log']).is_file())
            preds = R.predict_ablation_setrank(
                model, bundle, cfg, device='cpu', loss_mode='ndcg_gain')
            self.assertEqual(preds.shape, (2, 4))
            self.assertTrue(np.isfinite(preds).all())
            loaded, lmeta = R.load_ablation_setrank_checkpoint(
                meta['paths']['checkpoint'])
            preds2 = R.predict_ablation_setrank(
                loaded, bundle, cfg, device='cpu', loss_mode='ndcg_gain')
            self.assertTrue(np.allclose(preds, preds2, atol=1e-6))
            self.assertEqual(lmeta['arch']['gate_mode'], 'const_one')
            # discount_pair 分支 + 等权锚点。
            bundle_d = copy.deepcopy(bundle)
            bundle_d['gate_mode'] = 'original'
            bundle_d['anchor_mode'] = 'equal_weight'
            model_d, meta_d = R._train_ablation_setrank(
                bundle_d, cfg, seed=42, device='cpu', save_dir=td_p / 'disc',
                loss_mode='discount_pair',
                loss_weights={'base': 0.7, 'aux': 0.3},
                method_label='discount_pair_ablation',
                gate_mode='original', anchor_mode='equal_weight')
            self.assertEqual(meta_d['loss_mode'], 'discount_pair')
            self.assertEqual(meta_d['loss_weights'], {'base': 0.7, 'aux': 0.3})
            self.assertEqual(meta_d['method_label'], 'discount_pair_ablation')
            preds_d = R.predict_ablation_setrank(
                model_d, bundle_d, cfg, device='cpu', loss_mode='discount_pair')
            self.assertEqual(preds_d.shape, (2, 4))
            self.assertTrue(np.isfinite(preds_d).all())


class TestTrainPredictFoldOrchestration(unittest.TestCase):
    """用 mock 替换 torch/LightGBM 训练，验证切片、标签隔离、打分落盘、复用与 resume。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.source, self.cfg = _make_source_fixture(self.base, n_folds=2)
        self.root = self.base / 'run'
        self.domains = ['biology', 'drones']
        R.write_a_label_views(self.source, self.root, self.cfg, 0, self.domains)
        bundle = make_bundle(n=8, seed=21)
        bundle['topics'] = [f'c{i}_turn_1' for i in range(4) for _ in range(2)]
        # 重新整理为域优先：biology c0..c3, drones c0..c3。
        topics = [f'c{i}_turn_1' for i in range(4)]
        bundle['topics'] = topics + topics
        bundle['domains'] = ['biology'] * 4 + ['drones'] * 4
        bundle['fold'] = np.asarray([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int32)
        self.full_bundle = R.apply_ranker_ablation(bundle, 'block', {})
        self.source_root = self.source

    def tearDown(self):
        self.tmp.cleanup()

    def _fake_train(self, calls, captured):
        def fake_train(bundle, cfg, seed, device='cpu', save_dir=None,
                       loss_mode='ndcg_gain', loss_weights=None,
                       method_label=None, gate_mode='original',
                       anchor_mode='original', method_id='ndcg_gain',
                       epochs=None):
            self.assertIn('y', bundle)
            self.assertIn('R', bundle)
            self.assertGreaterEqual(int(bundle['y'].shape[0]), 1)
            calls.append({'bundle': bundle, 'seed': seed,
                          'loss_mode': loss_mode, 'loss_weights': loss_weights,
                          'method_label': method_label})
            label = method_label or method_id
            out = Path(save_dir)
            out.mkdir(parents=True, exist_ok=True)
            ckpt = out / f'setrank_{label}_seed{seed}.pt'
            log = out / f'training_log_{label}_seed{seed}.json'
            ckpt.write_bytes(b'fake-model')
            log.write_text(json.dumps({'loss_mode': loss_mode}), encoding='utf-8')
            return object(), {
                'paths': {'checkpoint': str(ckpt),
                          'checkpoint_sha256': common.sha256_file(ckpt),
                          'training_log': str(log),
                          'training_log_sha256': common.sha256_file(log)},
                'steps': 2, 'batches': 2, 'seconds': 0.05, 'peak_gpu_gb': 0.0,
                'valid_positive_turns': int(bundle['y'].shape[0]),
                'loss_mode': loss_mode, 'loss_weights': loss_weights,
                'method_label': method_label,
            }
        return fake_train

    def _fake_predict(self, captured):
        def fake_predict(model, bundle, cfg, device='cpu', batch_queries=64,
                         loss_mode='ndcg_gain'):
            self.assertNotIn('y', bundle)
            self.assertNotIn('R', bundle)
            self.assertNotIn('H', bundle)
            captured.append({'topics': list(bundle['topics']),
                             'loss_mode': loss_mode})
            n = len(bundle['topics'])
            base = np.arange(n, dtype=np.float32)[:, None]
            val = float(len(captured))
            return (base + np.arange(150, dtype=np.float32)[None, :] * 0.01
                    + val * 10.0).astype(np.float32)
        return fake_predict

    def _fake_lgbm_train(self, calls):
        def fake_train(bundle, cfg, method_id='joint_rerank', seeds=None,
                       save_dir=None, num_threads=None):
            self.assertIn('y', bundle)
            out = Path(save_dir)
            out.mkdir(parents=True, exist_ok=True)
            models = []
            for s in (seeds or [42]):
                (out / f'lgbm_joint_rerank_seed{s}.txt').write_text('fake', encoding='utf-8')
                models.append(object())
            (out / 'lgbm_joint_rerank_meta.json').write_text(
                json.dumps({'seeds': list(seeds or [42])}), encoding='utf-8')
            calls.append({'save_dir': str(out), 'seeds': list(seeds or [42])})
            return models
        return fake_train

    def _fake_lgbm_predict(self, models, bundle):
        n = len(bundle['topics'])
        return [(np.arange(n, dtype=np.float32)[:, None] +
                 np.arange(150, dtype=np.float32)[None, :] * 0.02).astype(np.float32)
                for _ in models]

    def test_block_fold_writes_scores_and_resume_skips(self):
        train_calls, captured, lgbm_calls = [], [], []
        with mock.patch.object(R, 'build_ablation_bundle',
                               return_value=self.full_bundle), \
                mock.patch.object(R, '_train_ablation_setrank',
                                  self._fake_train(train_calls, captured)), \
                mock.patch.object(R, 'predict_ablation_setrank',
                                  self._fake_predict(captured)), \
                mock.patch.object(R.GBM, 'train_lgbm',
                                  self._fake_lgbm_train(lgbm_calls)), \
                mock.patch.object(R.GBM, 'predict_lgbm', self._fake_lgbm_predict):
            out = R.train_predict_fold(
                self.root, self.cfg, self.source_root, 'M-block', 'block', 0,
                self.domains, device='cpu', seeds=(42, 43, 44), resume=True)
        self.assertEqual(out['status'], 'ok')
        self.assertFalse(out['resumed'])
        self.assertTrue(out['tree_changed'])
        self.assertFalse(out['tree_reused'])
        self.assertEqual(len(train_calls), 6)  # 3 seeds x (B + D)
        self.assertEqual(len(lgbm_calls), 3)
        self.assertEqual(out['rows'], {'A': 4, 'B': 4})
        # 验证 B 支/D 支损失与权重。
        by_loss = {}
        for cap in train_calls:
            by_loss.setdefault(cap['loss_mode'], []).append(cap)
        self.assertEqual(len(by_loss['ndcg_gain']), 3)
        self.assertEqual(len(by_loss['discount_pair']), 3)
        for cap in by_loss['discount_pair']:
            self.assertEqual(cap['loss_weights'], {'base': 0.7, 'aux': 0.3})
            self.assertEqual(cap['method_label'], 'discount_pair_ablation')
        # 训练 bundle 只含 A 行 topic。
        for cap in train_calls:
            self.assertEqual(sorted(cap['bundle']['topics']),
                             ['c1_turn_1', 'c1_turn_1',
                              'c3_turn_1', 'c3_turn_1'])
        for cap in captured:
            if 'topics' in cap:
                self.assertTrue(all(t in ('c0_turn_1', 'c2_turn_1')
                                    for t in cap['topics']))
        # 分数文件结构与每域行数。
        for d in self.domains:
            path = self.root / 'scores/M-block/ranker/fold0' / f'{d}.npz'
            self.assertTrue(path.is_file())
            self.assertTrue(path.with_suffix('.meta.json').is_file())
            with np.load(path, allow_pickle=False) as z:
                self.assertEqual(sorted(z['topics'].tolist()),
                                 ['c0_turn_1', 'c2_turn_1'])
                self.assertEqual(z['x150'].shape, (2, 150))
                self.assertEqual(z['g150'].shape, (2, 150))
                self.assertEqual(z['setrank_seed_scores_B'].shape, (3, 2, 150))
                self.assertEqual(z['setrank_seed_scores_D'].shape, (3, 2, 150))
                self.assertEqual(z['lgbm_seed_scores'].shape, (3, 2, 150))
                self.assertTrue(np.isfinite(z['fused_B']).all())
                self.assertTrue(np.isfinite(z['fused_D']).all())
                self.assertFalse(bool(np.asarray(z['tree_reused']).reshape(-1)[0]))
        # resume 命中后不再调用训练。
        train_calls2, captured2, lgbm_calls2 = [], [], []
        with mock.patch.object(R, 'build_ablation_bundle',
                               return_value=self.full_bundle), \
                mock.patch.object(R, '_train_ablation_setrank',
                                  self._fake_train(train_calls2, captured2)), \
                mock.patch.object(R, 'predict_ablation_setrank',
                                  self._fake_predict(captured2)), \
                mock.patch.object(R.GBM, 'train_lgbm',
                                  self._fake_lgbm_train(lgbm_calls2)), \
                mock.patch.object(R.GBM, 'predict_lgbm', self._fake_lgbm_predict):
            out2 = R.train_predict_fold(
                self.root, self.cfg, self.source_root, 'M-block', 'block', 0,
                self.domains, device='cpu', seeds=(42, 43, 44), resume=True)
        self.assertEqual(out2['status'], 'skipped_resumed')
        self.assertTrue(out2['resumed'])
        self.assertEqual(len(train_calls2), 0)
        self.assertEqual(len(lgbm_calls2), 0)
        # 篡改产物必须导致重跑。
        (self.root / 'scores/M-block/ranker/fold0/biology.npz').write_bytes(b'bad')
        train_calls3, captured3, lgbm_calls3 = [], [], []
        with mock.patch.object(R, 'build_ablation_bundle',
                               return_value=self.full_bundle), \
                mock.patch.object(R, '_train_ablation_setrank',
                                  self._fake_train(train_calls3, captured3)), \
                mock.patch.object(R, 'predict_ablation_setrank',
                                  self._fake_predict(captured3)), \
                mock.patch.object(R.GBM, 'train_lgbm',
                                  self._fake_lgbm_train(lgbm_calls3)), \
                mock.patch.object(R.GBM, 'predict_lgbm', self._fake_lgbm_predict):
            out3 = R.train_predict_fold(
                self.root, self.cfg, self.source_root, 'M-block', 'block', 0,
                self.domains, device='cpu', seeds=(42, 43, 44), resume=True)
        self.assertEqual(out3['status'], 'ok')
        self.assertEqual(len(train_calls3), 6)

    def test_gate_reuses_lgbm_and_fuses_reused_scores(self):
        gate_bundle = R.apply_ranker_ablation(
            {k: (copy.deepcopy(v) if k not in ('features', 'mask', 'anchors',
                                               'anchor_sources') else v)
             for k, v in make_bundle(n=8, seed=21).items()}, 'gate', {})
        # 与 fixture 对齐的 topic/domain/fold。
        topics = [f'c{i}_turn_1' for i in range(4)]
        gate_bundle['topics'] = topics + topics
        gate_bundle['domains'] = ['biology'] * 4 + ['drones'] * 4
        gate_bundle['fold'] = np.asarray([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int32)
        train_calls, captured, lgbm_calls = [], [], []
        reused = np.ones((3, 4, 150), dtype=np.float32) * 77.0
        verify_calls = []

        def fake_verify(bundle, source_root, cfg, fold):
            verify_calls.append({'fold': fold, 'columns': list(bundle['columns'])})
            return {'meta_path': 'fake', 'raw_columns': list(bundle['columns']),
                    'feature_hash': 'fakehash', 'raw_columns_match': True,
                    'feature_hash_match': True}

        def fake_reuse(cfg, fold, b_bundle, domains, seeds):
            self.assertEqual(domains, self.domains)
            return reused, {'tree_reused': True, 'files': {}}

        with mock.patch.object(R, 'build_ablation_bundle',
                               return_value=gate_bundle), \
                mock.patch.object(R, '_train_ablation_setrank',
                                  self._fake_train(train_calls, captured)), \
                mock.patch.object(R, 'predict_ablation_setrank',
                                  self._fake_predict(captured)), \
                mock.patch.object(R, 'verify_tree_signature_against_source',
                                  fake_verify), \
                mock.patch.object(R, 'load_reused_lgbm_scores', fake_reuse), \
                mock.patch.object(R.GBM, 'train_lgbm',
                                  self._fake_lgbm_train(lgbm_calls)):
            out = R.train_predict_fold(
                self.root, self.cfg, self.source_root, 'M-gate', 'gate', 0,
                self.domains, device='cpu', seeds=(42, 43, 44), resume=False)
        self.assertEqual(out['status'], 'ok')
        self.assertFalse(out['tree_changed'])
        self.assertTrue(out['tree_reused'])
        self.assertEqual(len(lgbm_calls), 0)
        self.assertEqual(len(verify_calls), 1)
        for d in self.domains:
            path = self.root / 'scores/M-gate/ranker/fold0' / f'{d}.npz'
            with np.load(path, allow_pickle=False) as z:
                self.assertTrue(bool(np.asarray(z['tree_reused']).reshape(-1)[0]))
                # B_f 行来自全 4 行张量的 0,2（biology）或 4,6（drones）行。
                if d == 'biology':
                    expected_lg = reused[:, [0, 1], :]
                else:
                    expected_lg = reused[:, [2, 3], :]
                self.assertTrue(np.array_equal(z['lgbm_seed_scores'], expected_lg))


if __name__ == '__main__':
    unittest.main()
