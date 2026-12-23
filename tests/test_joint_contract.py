"""多源证据融合与历史感知重排：合成合同/防泄漏/数值不变量测试（纯本地）。

运行（仓库根目录）：
    python -m unittest tests/test_joint_contract.py -v

约束：
- 全部使用临时目录与合成小样，不读取/修改服务器数据与产物；
- 需要 torch 或尚未落盘的模块测试用 skip 标注，不弱化断言；
- 覆盖计划 §6 的可合成验收检查：查询白名单与修改不变性、五折互斥覆盖、
  条件先验公式与留对话/外折隔离、候选顺序哈希、特征白名单与拒绝路径、
  LightOn 特征定义、IDCG/列表损失、首轮记忆/留一中心、选择性交换。
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import common.joint as J  # noqa: E402


# --------------------------------------------------------------------------- 合成数据工具

def _base_cfg(data_root: str, domains=('toy',)) -> dict:
    cfg = copy.deepcopy(J.config())
    cfg['data_root'] = data_root
    cfg['domains'] = list(domains)
    cfg['bright_domains'] = [d for d in domains]
    cfg['other_domains'] = []
    return cfg


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')


def _conversation(conv_id: str, n_turns: int, task: str = 'toy') -> dict:
    turns = []
    history_lines = []
    for t in range(1, n_turns + 1):
        history = '\n'.join(history_lines) if history_lines else 'No previous conversation.'
        turns.append({
            'turn_id': t,
            'query': f'question {conv_id} turn {t}',
            'answer': f'answer {conv_id} turn {t}',
            'gold_doc_ids': [f'doc_{conv_id}_{t}'],
            'subquestion_reasoning': f'reasoning {conv_id} turn {t}',
            'subquestion_reasoning_metadata': {'target_information': 'private reasoning'},
            'conversation_history': history,
        })
        history_lines.append(f'Q: question {conv_id} turn {t}')
        history_lines.append(f'A: answer {conv_id} turn {t}')
    return {
        'id': conv_id,
        'task': task,
        'original_query': f'original query {conv_id}',
        'original_answer': f'original answer {conv_id}',
        'metadata': {'num_turns': n_turns, 'gold_doc_count': n_turns},
        'turns': turns,
    }


def _write_benchmark(root: Path, domain: str, split: str, conversations) -> None:
    _write_json(root / domain / f'benchmark_{split}.json', conversations)


# --------------------------------------------------------------------------- 五折

class ContractFoldsTest(unittest.TestCase):
    def test_folds_disjoint_cover_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / 'data'
            convs = [_conversation(f'c{i}', 2) for i in range(7)]
            _write_benchmark(raw, 'toy', 'train', convs)
            cfg = _base_cfg(str(raw), domains=('toy',))
            folds = J.build_folds(cfg)
            self.assertEqual(folds['schema'], 'joint-folds-v1')
            self.assertEqual(folds['n_folds'], 5)
            self.assertIn('hash', folds)
            cfg['folds'] = {'n': 5, 'seed': 42, 'group_key': ['domain', 'conversation']}
            J.validate_folds(folds, cfg)

            seen_convs: dict[str, int] = {}
            seen_topics: set[str] = set()
            for f, block in enumerate(folds['folds']):
                dom_convs = block['conversations']['toy']
                dom_topics = block['topics']['toy']
                self.assertEqual(block['turns']['toy'], len(dom_topics))
                for c in dom_convs:
                    self.assertNotIn(c, seen_convs, '同一对话不得出现在两折')
                    seen_convs[c] = f
                for topic in dom_topics:
                    self.assertNotIn(topic, seen_topics)
                    seen_topics.add(topic)
            all_convs = {c['id'] for c in convs}
            all_topics = {r['topic'] for r in J.queries('toy', 'train', cfg)}
            self.assertEqual(set(seen_convs), all_convs)
            self.assertEqual(seen_topics, all_topics)

            # 每轮的折号必须等于其所属整段对话的折号。
            mapping = J.fold_assignment(folds, 'toy')
            for row in J.queries('toy', 'train', cfg):
                self.assertEqual(mapping[row['conversation']], seen_convs[row['conversation']])
                # 该轮必须出现在对应折的 topics 中
                self.assertIn(row['topic'], folds['folds'][mapping[row['conversation']]]['topics']['toy'])

            # 固定种子可复现，且各折轮数大致轮转均衡。
            self.assertEqual(folds['hash'], J.build_folds(cfg)['hash'])
            turns_per_fold = folds['per_domain']['toy']['fold_turns']
            self.assertEqual(sum(turns_per_fold), sum(len(c['turns']) for c in convs))
            self.assertLessEqual(max(turns_per_fold) - min(turns_per_fold), 2)

            # 篡改：跨折重复对话 / 缺失对话 都必须被拒绝。
            bad = copy.deepcopy(folds)
            moved = bad['folds'][0]['conversations']['toy'][0]
            bad['folds'][1]['conversations']['toy'].append(moved)
            with self.assertRaises(ValueError):
                J.validate_folds(bad, cfg)

            bad2 = copy.deepcopy(folds)
            bad2['folds'][0]['topics']['toy'].pop(0)
            with self.assertRaises(ValueError):
                J.validate_folds(bad2, cfg)

            # save/load 哈希校验
            J.save_folds(Path(tmp) / 'run', folds)
            self.assertEqual(J.load_folds(Path(tmp) / 'run')['hash'], folds['hash'])
            tampered = copy.deepcopy(folds)
            tampered['folds'][0]['turns']['toy'] += 1
            _write_json(Path(tmp) / 'run/folds/folds.json', tampered)
            with self.assertRaises(ValueError):
                J.load_folds(Path(tmp) / 'run')

    def test_real_train_folds_if_data_present(self):
        cfg = J.config()
        if not (J.data_root(cfg) / 'biology' / 'benchmark_train.json').exists():
            self.skipTest('本机无官方数据；在实验服务器上运行本测试以核对真实 Train 五折')
        folds = J.build_folds(cfg)
        J.validate_folds(folds, cfg)
        total_turns = sum(sum(v['fold_turns']) for v in folds['per_domain'].values())
        total_convs = sum(v['conversations'] for v in folds['per_domain'].values())
        self.assertEqual(total_turns, 2113)
        self.assertEqual(total_convs, 496)
        self.assertEqual(len(folds['per_domain']), 11)


# --------------------------------------------------------------------------- 数据白名单 / 修改不变性

class ContractWhitelistTest(unittest.TestCase):
    KEYS = {'split', 'domain', 'conversation', 'turn', 'topic', 'depth', 'query', 'history'}

    def test_queries_whitelist_and_modification_invariance(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            base = [_conversation('a', 3), _conversation('b', 2)]
            _write_benchmark(raw, 'toy', 'train', base)
            cfg = _base_cfg(str(raw), domains=('toy',))
            rows1 = J.queries('toy', 'train', cfg)
            # 只暴露白名单字段，不泄露答案/推理/gold/原始记录
            for row in rows1:
                self.assertEqual(set(row), self.KEYS)
            self.assertEqual(rows1[0]['history'], '')
            self.assertIn('Q: question a turn 1', rows1[1]['history'])
            self.assertEqual(rows1[1]['depth'], 1)
            self.assertEqual(rows1[1]['topic'], 'a_turn_2')
            self.assertEqual(rows1[0]['depth'], 0)

            # 修改当前答案、推理、gold、原问题/原答案、总轮数元数据：
            # 所有轮次的输入（query/history）一律不变。
            mutated = copy.deepcopy(base)
            for conv in mutated:
                conv['original_query'] = 'LEAK original query'
                conv['original_answer'] = 'LEAK original answer'
                conv['metadata']['num_turns'] = 999
                for turn in conv['turns']:
                    turn['answer'] = 'LEAK current answer'
                    turn['gold_doc_ids'] = ['LEAK doc']
                    turn['subquestion_reasoning'] = 'LEAK reasoning'
                    turn['subquestion_reasoning_metadata'] = {'target_information': 'LEAK'}
            _write_benchmark(raw, 'toy', 'train', mutated)
            rows2 = J.queries('toy', 'train', cfg)
            self.assertEqual(rows1, rows2)
            self.assertEqual(J.query_keys_hash(rows1), J.query_keys_hash(rows2))
            self.assertNotIn('LEAK', json.dumps(rows2))

            # 修改未来轮次的 query（第 3 轮）：更早轮次（1、2）输入指纹保持不变。
            future = copy.deepcopy(base)
            for conv in future:
                if len(conv['turns']) >= 3:
                    conv['turns'][2]['query'] = 'LEAK future question'
            _write_benchmark(raw, 'toy', 'train', future)
            rows_future = J.queries('toy', 'train', cfg)
            before = [r for r in rows1 if not (r['conversation'] == 'a' and r['turn'] == 3)]
            after = [r for r in rows_future if not (r['conversation'] == 'a' and r['turn'] == 3)]
            self.assertEqual(before, after)
            # 第 1 轮（首轮）在所有修改后仍与原始输入完全一致
            self.assertEqual([r for r in rows1 if r['turn'] == 1],
                             [r for r in rows_future if r['turn'] == 1])

            # 修改当前轮 history 只影响该轮自己的输入，不影响其他轮。
            mutated2 = copy.deepcopy(base)
            mutated2[0]['turns'][1]['conversation_history'] = 'Q: changed history\nA: changed answer'
            _write_benchmark(raw, 'toy', 'train', mutated2)
            rows3 = J.queries('toy', 'train', cfg)
            for r1, r3 in zip(rows1, rows3):
                if r1['conversation'] == 'a' and r1['turn'] == 2:
                    self.assertEqual(r3['history'], 'Q: changed history\nA: changed answer')
                else:
                    self.assertEqual(r1, r3)

    def test_queries_reject_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            conv = _conversation('dup', 2)
            conv['turns'][1]['turn_id'] = 1
            _write_benchmark(raw, 'toy', 'train', [conv])
            cfg = _base_cfg(str(raw), domains=('toy',))
            with self.assertRaises(ValueError):
                J.queries('toy', 'train', cfg)

    def test_candidate_order_hash_and_key_restore(self):
        topics = ['a_turn_1', 'a_turn_2', 'b_turn_1']
        docs = [['d1', 'd2'], ['d3', 'd4'], ['d5', 'd6']]
        h1 = J.candidate_order_hash(topics, docs)
        self.assertEqual(h1, J.candidate_order_hash(topics, docs))
        # 文档顺序不同 → 哈希不同；topic 顺序不同 → 哈希不同
        self.assertNotEqual(h1, J.candidate_order_hash(topics, [list(reversed(d)) for d in docs]))
        self.assertNotEqual(h1, J.candidate_order_hash(list(reversed(topics)), list(reversed(docs))))
        rows = [
            {'split': 'train', 'domain': 'biology', 'conversation': '2', 'turn': 1, 'topic': '2_turn_1'},
            {'split': 'train', 'domain': 'biology', 'conversation': '1', 'turn': 2, 'topic': '1_turn_2'},
            {'split': 'train', 'domain': 'drones', 'conversation': '1', 'turn': 1, 'topic': '1_turn_1'},
            {'split': 'train', 'domain': 'biology', 'conversation': '1', 'turn': 1, 'topic': '1_turn_1'},
        ]
        restored = J.key_sort(random.Random(7).sample(rows, len(rows)))
        self.assertEqual([J.query_key(r) for r in restored],
                         [('train', 'biology', '1', 1), ('train', 'biology', '1', 2),
                          ('train', 'biology', '2', 1), ('train', 'drones', '1', 1)])
        self.assertEqual(J.query_keys_hash(J.key_sort(rows)), J.query_keys_hash(restored))

    def test_feature_bundle_roundtrip_and_column_whitelist(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'feat.npz'
            feats = np.random.default_rng(0).normal(size=(2, 150, 3)).astype(np.float32)
            mask = np.ones_like(feats, dtype=bool)
            mask[0, 3, 1] = False
            feats[0, 3, 1] = np.nan
            meta = {'schema': 'test-feature-v1', 'columns': ['a', 'b', 'c'],
                    'query_hash': 'qh', 'candidate_hash': 'ch'}
            J.save_feature_bundle(path, feats, mask, meta)
            got, got_mask, got_meta = J.load_feature_bundle(path)
            np.testing.assert_allclose(got, feats, equal_nan=True)
            self.assertTrue(np.array_equal(got_mask, mask))
            self.assertEqual(got_meta['columns'], ['a', 'b', 'c'])

            # 缺 meta / 列数不匹配必须失败
            bad_meta = dict(meta)
            bad_meta['columns'] = ['a', 'b']
            J.atomic_json(path.with_suffix('.meta.json'), bad_meta)
            with self.assertRaises(ValueError):
                J.load_feature_bundle(path)

            J.validate_feature_columns(['a', 'b'], ['a', 'b', 'c'])
            with self.assertRaises(ValueError):
                J.validate_feature_columns(['a', 'x'], ['a', 'b'])
            with self.assertRaises(ValueError):
                J.validate_feature_columns(['a', 'cloud_feature'], ['a', 'cloud_feature'],
                                           forbidden=['cloud'])

    def test_policy_feature_whitelist_rejects_forward_leakage(self):
        try:
            from policy import joint_features as JF
        except Exception as error:  # 模块由并行代理实现，未落盘时跳过
            self.skipTest(f'policy.joint_features 尚未实现/不可导入: {error}')
        if not hasattr(JF, 'assert_columns'):
            self.skipTest('policy.joint_features 未暴露 assert_columns')
        if hasattr(JF, 'allowed_columns'):
            allowed_fn = JF.allowed_columns
        elif hasattr(JF, 'columns_for_method'):
            allowed_fn = JF.columns_for_method
        else:
            self.skipTest('policy.joint_features 未暴露 allowed_columns/columns_for_method')

        allowed = set(allowed_fn('hybrid_retrieval'))
        self.assertTrue(allowed, '方法1白名单不能为空')
        self.assertFalse(any('lighton' in c for c in allowed), '方法1不得包含 LightOn 列')
        self.assertFalse(any('prior' in c for c in allowed), '方法1不得包含先验列')
        self.assertFalse(any(c.startswith('hist_') for c in allowed), '方法1不得包含历史证据列')

        # 第一组不能读取后续模块的派生特征
        for col in ('lighton_raw_diff', 'prior_cond_logit_delta', 'hist_mem_prev_max_cos',
                    'hist_ans_last_bm25_raw'):
            with self.assertRaises((ValueError, KeyError, AssertionError)):
                JF.assert_columns('hybrid_retrieval', ['bm25_b1_z', col])
        # 每组允许列表应逐级包含（除仅损失变化的第 5 组外）
        self.assertIn('lighton_raw_diff', set(allowed_fn('full_pool_rerank')))
        self.assertIn('prior_cond_logit_delta', set(allowed_fn('adaptive_prior')))
        hist_cols = set(allowed_fn('history_evidence'))
        self.assertTrue(any(c.startswith('hist_') for c in hist_cols))
        self.assertEqual(set(allowed_fn('history_evidence')),
                         set(allowed_fn('ndcg_gain')))
        self.assertEqual(set(allowed_fn('ndcg_gain')),
                         set(allowed_fn('joint_rerank')))
        with self.assertRaises((ValueError, KeyError, AssertionError)):
            JF.assert_columns('hybrid_retrieval', ['totally_unknown_column'])

    def test_forbidden_cloud_references_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            J.atomic_json(root / 'ok.json', {'schema': 'local', 'backend': 'local'})
            self.assertEqual(J.find_forbidden_references(root), [])
            (root / 'bad.json').write_text(json.dumps({'x': 'DASHSCOPE_API_KEY used'}), encoding='utf-8')
            hits = J.find_forbidden_references(root)
            self.assertTrue(any(h['path'] == 'bad.json' for h in hits))
            # 二进制 TREQ 类文件不扫描文本
            (root / 'x.trec').write_text('dashscope', encoding='utf-8')
            self.assertFalse(any(h['path'] == 'x.trec' for h in J.find_forbidden_references(root)))
            # 离线环境变量强制
            with mock.patch.dict('os.environ', {}, clear=True):
                J.enforce_offline_env()
                import os
                self.assertEqual(os.environ['HF_HUB_OFFLINE'], '1')
                self.assertEqual(os.environ['TRANSFORMERS_OFFLINE'], '1')


# --------------------------------------------------------------------------- 条件先验

class ContractPriorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from policy import joint_prior as JP
        except Exception as error:
            raise unittest.SkipTest(f'policy.joint_prior 不可导入: {error}')
        cls.JP = JP

    def test_prior_formula_hand_calculated(self):
        JP = self.JP
        # 父桶 P=2,N=4 -> p=(2+1)/(4+2)=1/2
        # 子桶 Pc=2,Nc=2 -> p'=(2+50*0.5)/(2+50)=27/52
        parent_P, parent_N, child_P, child_N = 2, 4, 2, 2
        p = (parent_P + 1.0) / (parent_N + 2.0)
        p_child = (child_P + 50.0 * p) / (child_N + 50.0)
        expected = math.log(p_child / (1 - p_child)) - math.log(p / (1 - p))
        got = JP.prior_logit_delta(parent_P, parent_N, child_P, child_N, 1.0, 50.0)
        self.assertAlmostEqual(got, expected, places=12)
        self.assertAlmostEqual(p, 0.5)
        self.assertAlmostEqual(p_child, 27 / 52)

        # 子桶为空 -> p'=p -> 增量精确为 0；父桶为空 -> 0
        self.assertEqual(JP.prior_logit_delta(2, 5, 0, 0), 0.0)
        self.assertEqual(JP.prior_logit_delta(0, 0, 0, 0), 0.0)
        # 非法计数拒绝
        with self.assertRaises(ValueError):
            JP.prior_logit_delta(3, 2, 1, 1)
        with self.assertRaises(ValueError):
            JP.prior_logit_delta(2, 4, 3, 4)
        with self.assertRaises(ValueError):
            JP.logit(0.0)
        with self.assertRaises(ValueError):
            JP.logit(1.0)

        # 分档边界
        self.assertEqual([JP.length_bin(v) for v in (0, 128, 129, 256, 257, 512, 513)],
                         [0, 0, 1, 1, 2, 2, 3])
        self.assertEqual([JP.rank_band(v) for v in (1, 3, 4, 10, 11, 30, 31, 100, 101, 150, None)],
                         [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4])
        with self.assertRaises(ValueError):
            JP.rank_band(0)

    def test_prior_leave_conversation_and_outer_fold_invariance(self):
        JP = self.JP
        # 构造两段对话 A/B 在若干桶的贡献（group=0，使用较小桶集合）
        # 行 0：band0 length0 正例；行 1：band0 length1 负例 -> conv A
        # 行 2：band0 length0 负例；行 3：band1 length1 正例 -> conv B
        a_bands = np.array([0, 0]); a_lengths = np.array([0, 1]); a_pos = np.array([1, 0])
        b_bands = np.array([0, 1]); b_lengths = np.array([0, 1]); b_pos = np.array([0, 1])
        contrib_a = JP.row_contribution(0, a_bands, a_lengths, a_pos)
        contrib_b = JP.row_contribution(0, b_bands, b_lengths, b_pos)
        total = JP.add_counts(contrib_a, contrib_b)

        # 对话 A 自身的留对话计数 = total - contrib_a
        a_loo_before = JP.subtract_counts(total, contrib_a)
        # 修改对话 A 的正例标签（负例改成正例）
        contrib_a_new = JP.row_contribution(0, a_bands, a_lengths, np.array([0, 1]))
        total_new = JP.add_counts(contrib_a_new, contrib_b)
        a_loo_after = JP.subtract_counts(total_new, contrib_a_new)
        self.assertEqual(JP.counts_digest(a_loo_before), JP.counts_digest(a_loo_after),
                         '修改某拟合对话的标签后，该对话自身的留对话先验计数必须不变')
        feat_before = JP.apply_counts_to_row(a_loo_before, 0, a_bands, a_lengths)
        feat_after = JP.apply_counts_to_row(a_loo_after, 0, a_bands, a_lengths)
        np.testing.assert_array_equal(feat_before, feat_after)

        # 修改外层留出 B 的标签：A 的计数（以及用 A 计数给 B 行算的先验）保持不变
        contrib_b_new = JP.row_contribution(0, b_bands, b_lengths, np.array([1, 0]))
        b_feat_before = JP.apply_counts_to_row(JP.subtract_counts(total, contrib_b), 0, b_bands, b_lengths)
        # 外层留出 B 行只用 A 全部计数 = total - contrib_b == substraction with modified B unchanged
        # 修改 B 标签只改变 total/contrib_b，而 (total' - contrib_b') 等于原 A 计数
        total_b_new = JP.add_counts(contrib_a, contrib_b_new)
        a_counts_from_new_total = JP.subtract_counts(total_b_new, contrib_b_new)
        self.assertEqual(JP.counts_digest(contrib_a), JP.counts_digest(a_counts_from_new_total))
        # B 行使用 A 计数（不含 B 标签）时先验相同
        b_feat_after = JP.apply_counts_to_row(a_counts_from_new_total, 0, b_bands, b_lengths)
        np.testing.assert_array_equal(b_feat_before, b_feat_after)

        # 直接验证若 A 计数含 B 标签则先验会变化（说明上述隔离是必要的）
        leaky = JP.add_counts(JP.add_counts(contrib_a, contrib_b), contrib_b_new)
        # leaky 仅用于演示；不应与隔离结果相同（构造上额外增加 B 贡献）
        self.assertNotEqual(JP.counts_digest(leaky), JP.counts_digest(contrib_a))

    def test_candidate_loader_restores_order_and_rejects_corruption(self):
        JP = self.JP
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / 'shared/train/biology'
            base.mkdir(parents=True)
            rows = [
                {'split': 'train', 'domain': 'biology', 'conversation': '1', 'turn': 1,
                 'topic': '1_turn_1', 'depth': 0, 'query': 'q1', 'history': ''},
                {'split': 'train', 'domain': 'biology', 'conversation': '1', 'turn': 2,
                 'topic': '1_turn_2', 'depth': 1, 'query': 'q2',
                 'history': 'Q: q1\nA: a1'},
            ]
            J.atomic_json(base / 'queries.json', rows)
            topics = [r['topic'] for r in rows]
            doc_ids = [[f't{t}_d{i}' for i in range(150)] for t in range(2)]
            items = []
            for ti, topic in enumerate(topics):
                for rank, doc in enumerate(doc_ids[ti], 1):
                    items.append({'topic': topic, 'doc_id': doc, 'merged_rank': rank,
                                  'bge_doc_tokens': 100 + rank, 'bge_rank': rank})
            rng = random.Random(11)
            rng.shuffle(items)
            J.atomic_jsonl(base / 'candidates.jsonl', items)
            J.atomic_json(base / 'candidates.meta.json', {
                'query_hash': J.query_keys_hash(rows),
                'candidate_hash': J.candidate_order_hash(topics, doc_ids),
            })
            table = JP.load_domain_candidates(root, 'train', 'biology')
            self.assertEqual(table['doc_ids'], doc_ids)
            self.assertEqual(table['query_hash'], J.query_keys_hash(rows))
            self.assertEqual(table['candidate_hash'], J.candidate_order_hash(topics, doc_ids))

            # 跨域错位（未知 topic）必须失败
            bad_items = copy.deepcopy(items)
            bad_items[0]['topic'] = 'other_turn_1'
            J.atomic_jsonl(base / 'candidates.jsonl', bad_items)
            with self.assertRaises(ValueError):
                JP.load_domain_candidates(root, 'train', 'biology')
            # 重复 merged_rank 必须失败
            bad_items = copy.deepcopy(items)
            for item in bad_items:
                if item['topic'] == topics[0] and item['merged_rank'] == 2:
                    item['merged_rank'] = 1
                    break
            J.atomic_jsonl(base / 'candidates.jsonl', bad_items)
            with self.assertRaises(ValueError):
                JP.load_domain_candidates(root, 'train', 'biology')
            # 重复 doc_id 必须失败
            bad_items = copy.deepcopy(items)
            for item in bad_items:
                if item['topic'] == topics[0] and item['merged_rank'] == 2:
                    item['doc_id'] = doc_ids[0][0]
                    break
            J.atomic_jsonl(base / 'candidates.jsonl', bad_items)
            with self.assertRaises(ValueError):
                JP.load_domain_candidates(root, 'train', 'biology')
            # 候选数不足必须失败
            J.atomic_jsonl(base / 'candidates.jsonl', items[:-1])
            with self.assertRaises(ValueError):
                JP.load_domain_candidates(root, 'train', 'biology')
            # meta 哈希不一致必须失败
            J.atomic_jsonl(base / 'candidates.jsonl', items)
            J.atomic_json(base / 'candidates.meta.json', {
                'query_hash': J.query_keys_hash(rows),
                'candidate_hash': 'wrong',
            })
            with self.assertRaises(ValueError):
                JP.load_domain_candidates(root, 'train', 'biology')

    def test_outer_fold_label_change_does_not_affect_training_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            (raw / 'toy').mkdir(parents=True)
            (raw / 'toy' / 'documents.jsonl').write_text(
                '\n'.join(json.dumps({'doc_id': f'd{i}', 'content': f'text {i}'}) for i in range(4)) + '\n',
                encoding='utf-8')
            qrels = (
                'a_turn_1\t0\td0\t1\n'
                'a_turn_2\t0\td1\t1\n'
                'b_turn_1\t0\td2\t1\n'
                'b_turn_2\t0\td3\t1\n'
            )
            (raw / 'toy' / 'qrels_train.txt').write_text(qrels, encoding='utf-8')
            cfg = _base_cfg(str(raw), domains=('toy',))
            a_topics = ['a_turn_1', 'a_turn_2']
            docs = [['d0', 'd1'], ['d1', 'd2'], ['d2', 'd3'], ['d3', 'd0']]
            y_before, R_before, H_before = J.label_matrix('toy', 'train', a_topics, docs[:2], cfg)
            # 修改外层留出对话 B 的标签
            (raw / 'toy' / 'qrels_train.txt').write_text(
                'a_turn_1\t0\td0\t1\n'
                'a_turn_2\t0\td1\t1\n'
                'b_turn_1\t0\td3\t1\n'
                'b_turn_2\t0\td0\t1\n',
                encoding='utf-8')
            y_after, R_after, H_after = J.label_matrix('toy', 'train', a_topics, docs[:2], cfg)
            np.testing.assert_array_equal(y_before, y_after)
            np.testing.assert_array_equal(R_before, R_after)
            np.testing.assert_array_equal(H_before, H_after)


# --------------------------------------------------------------------------- LightOn 特征与历史定义

class ContractLightonHistoryTest(unittest.TestCase):
    def test_lighton_feature_definitions(self):
        try:
            from methods import joint_lighton as JL
        except Exception as error:
            self.skipTest(f'methods.joint_lighton 不可导入: {error}')
        if not hasattr(JL, 'compute_lighton_features'):
            self.skipTest('joint_lighton 未暴露 compute_lighton_features')
        raw = np.array([[3.0, 1.0, 2.0], [5.0, 5.0, 5.0]], dtype=np.float64)
        bge = np.array([[2.0, np.nan, 1.0], [1.0, 2.0, 3.0]], dtype=np.float64)
        feats, mask = JL.compute_lighton_features(raw, bge)
        self.assertEqual(feats.shape, (2, 3, 5))
        # 第一行：均值 2，总体标准差 sqrt(2/3)
        sd = math.sqrt(2 / 3)
        np.testing.assert_allclose(feats[0, :, 0], raw[0], rtol=1e-6)
        np.testing.assert_allclose(feats[0, :, 1], (raw[0] - 2.0) / sd, rtol=1e-5)
        np.testing.assert_allclose(feats[0, :, 2], [1.0, 0.0, 0.5], atol=1e-7)
        np.testing.assert_allclose(feats[0, :, 3], [0.0, 2.0, 1.0], atol=1e-7)
        self.assertAlmostEqual(float(feats[0, 0, 4]), -1.0)  # lighton_rank 1 - bge_rank 2
        self.assertTrue(np.isnan(feats[0, 1, 4]))
        self.assertAlmostEqual(float(feats[0, 2, 4]), 1.0)   # lighton_rank 2 - bge_rank 1
        self.assertTrue(mask[0, 1, 4] == False)  # noqa: E712
        self.assertTrue(bool(mask[0, 0, 4]) and bool(mask[0, 2, 4]))
        # 零方差行 z 全部为 0
        np.testing.assert_array_equal(feats[1, :, 1], np.zeros(3))
        # 非有限原始分失败退出
        with self.assertRaises(ValueError):
            JL.compute_lighton_features(np.array([[1.0, np.nan]]), np.array([[1.0, 2.0]]))

    def test_first_turn_memory_empty_and_loo_center_excludes_self(self):
        # 记忆聚合权重：首轮/无历史为空；跨轮严格衰减 0.7^Δ，倒数名次归一；不允许同轮/未来轮。
        try:
            from policy import joint_history as JH
        except Exception:
            JH = None
        if JH is not None and hasattr(JH, 'memory_weights_for_entries'):
            fn = JH.memory_weights_for_entries
            self.assertEqual(fn([], 0), {})
            self.assertEqual(fn([], 1), {})
            entries = [{'depth': 0, 'top_docs': ['d0', 'd1', 'd2', 'd3', 'd4', 'd5']}]
            weights = fn(entries, current_depth=2, decay=0.7, top_k=5)
            self.assertEqual(set(weights), {'d0', 'd1', 'd2', 'd3', 'd4'})
            raw = np.array([1.0, 0.5, 1 / 3, 0.25, 0.2])
            norm = raw / raw.sum()
            for i, doc in enumerate(['d0', 'd1', 'd2', 'd3', 'd4']):
                self.assertAlmostEqual(weights[doc], float(norm[i] * 0.7 ** 2), places=10)
            self.assertAlmostEqual(sum(weights.values()), 0.49, places=10)
            # 上一轮更深：0.7^1；同轮/未来轮必须报错
            w1 = fn(entries, current_depth=1, decay=0.7, top_k=5)
            self.assertAlmostEqual(sum(w1.values()), 0.7, places=10)
            with self.assertRaises(ValueError):
                fn(entries, current_depth=0, decay=0.7, top_k=5)
            with self.assertRaises(ValueError):
                fn([{'depth': 2, 'top_docs': ['x']}], current_depth=1, decay=0.7, top_k=5)

        # 留一语义中心：候选自身必须从中心中排除再归一。
        v = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        topk = np.array([0, 1, 2])
        rank_weights = 1.0 / np.arange(1, 4)
        expected_cos = {0: 0.8320502943378437, 1: 0.9486832980505138, 2: 0.0}
        for self_idx in topk.tolist():
            use = [i for i in topk.tolist() if i != self_idx]
            w_use = rank_weights[use]
            center = np.average(v[use], axis=0, weights=w_use)
            norm = np.linalg.norm(center)
            self.assertGreater(norm, 0.0)
            center = center / norm
            cos = float(v[self_idx] @ center)
            self.assertAlmostEqual(cos, expected_cos[self_idx], places=6)
        # 若中心包含自身（错误实现）self=2 的余弦会大于 0，证明排除自身必要
        include = np.average(v, axis=0, weights=rank_weights)
        include = include / np.linalg.norm(include)
        self.assertGreater(float(v[2] @ include), 0.0)

    def test_history_answer_parser_uses_given_history_only(self):
        try:
            from policy import joint_history as JH  # type: ignore
        except Exception:
            self.skipTest('policy.joint_history 尚未实现')
        candidate_names = [n for n in ('parse_history_answers', 'parse_answers', 'extract_history_answers')
                           if hasattr(JH, n)]
        if not candidate_names:
            self.skipTest('joint_history 未暴露回答解析函数；待主代理适配')
        parser = getattr(JH, candidate_names[0])
        parsed = parser('Q: first question\nA: first answer\nQ: second question\nA: second answer')
        self.assertIsInstance(parsed, dict)
        self.assertTrue(parsed.get('reliable'))
        self.assertEqual(len(parsed.get('pairs', [])), 2)
        self.assertEqual(parsed.get('last_answer'), 'second answer')
        self.assertEqual(parsed.get('all_answers'), ['first answer', 'second answer'])
        empty = parser('No previous conversation.')
        self.assertFalse(empty.get('reliable'))
        self.assertEqual(empty.get('pairs'), [])
        self.assertIsNone(empty.get('last_answer'))
        # 没有可靠问答边界时不得编造答案
        unreliable = parser('Q: only question without answer')
        self.assertFalse(unreliable.get('reliable'))
        self.assertEqual(unreliable.get('pairs'), [])
        # 只解析传入文本：改写传入 history 即改变结果，不读取其他字段
        self.assertEqual(parser('Q: q\nA: a')['last_answer'], 'a')


# --------------------------------------------------------------------------- IDCG / 列表损失 / 交换

class ContractLossTest(unittest.TestCase):
    def test_idcg_hand_values(self):
        self.assertAlmostEqual(J.dcg_at_k(0), 0.0)
        self.assertAlmostEqual(J.dcg_at_k(1), 1.0)
        self.assertAlmostEqual(J.dcg_at_k(2), 1.0 + 1.0 / math.log2(3))
        ten = sum(1.0 / math.log2(i + 1) for i in range(1, 11))
        self.assertAlmostEqual(J.dcg_at_k(10), ten)
        self.assertAlmostEqual(J.dcg_at_k(12), ten, '超过十篇正例时 IDCG 截断在前十')
        vals = J.idcg10([0, 1, 2, 10, 12])
        np.testing.assert_allclose(vals, [0.0, 1.0, 1.0 + 1 / math.log2(3), ten, ten])

    def test_listwise_loss_hand_calculated(self):
        try:
            import torch
            from methods import joint_setrank as JS
        except Exception as error:
            self.skipTest(f'torch 或 joint_setrank 不可导入: {error}')
        if not hasattr(JS, 'per_query_losses') or not hasattr(JS, 'listwise_loss'):
            self.skipTest('joint_setrank 未暴露列表损失函数')
        # 单正例：均匀 logits，y=[1,0,0], R=1 -> loss=log(3)
        scores = torch.zeros(1, 3)
        y = torch.tensor([[1, 0, 0]], dtype=torch.float32)
        R = torch.tensor([1], dtype=torch.long)
        ce = JS.per_query_losses(scores, y, R, 'ce')
        self.assertAlmostEqual(float(ce[0]), math.log(3), places=6)
        nd = JS.per_query_losses(scores, y, R, 'ndcg_gain')
        self.assertAlmostEqual(float(nd[0]), math.log(3), places=6)  # D(1)=1

        # 多正例：y=[1,1,0], R=3 -> ce=log(3), H=2;
        # ndcg_gain=2*log(3)/D(3), 等价 ce * H / D(R)
        y2 = torch.tensor([[1, 1, 0]], dtype=torch.float32)
        R2 = torch.tensor([3], dtype=torch.long)
        D3 = 1.0 + 1.0 / math.log2(3) + 1.0 / math.log2(4)
        ce2 = JS.per_query_losses(scores, y2, R2, 'ce')
        nd2 = JS.per_query_losses(scores, y2, R2, 'ndcg_gain')
        self.assertAlmostEqual(float(ce2[0]), math.log(3), places=6)
        self.assertAlmostEqual(float(nd2[0]), 2 * math.log(3) / D3, places=6)
        self.assertAlmostEqual(float(nd2[0]), float(ce2[0]) * 2.0 / D3, places=6)

        # 漏召回 / 前十零命中：R>0 但 H=0 -> 损失为 0，不得除零
        y3 = torch.zeros(1, 3)
        R3 = torch.tensor([2], dtype=torch.long)
        self.assertEqual(float(JS.per_query_losses(scores, y3, R3, 'ce')[0]), 0.0)
        self.assertEqual(float(JS.per_query_losses(scores, y3, R3, 'ndcg_gain')[0]), 0.0)

        # R=0 审计拒绝
        with self.assertRaises(ValueError):
            JS.per_query_losses(scores, y3, torch.zeros(1, dtype=torch.long), 'ce')

        # 逐域权重聚合：两域，各样本权重 = 1/该域样本数；H=0 行不进分母
        scores_b = torch.tensor([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        y_b = torch.tensor([[1, 0, 0], [1, 0, 0], [1, 0, 0]], dtype=torch.float32)
        R_b = torch.tensor([1, 1, 1], dtype=torch.long)
        domains = ['d1', 'd1', 'd2']
        per = JS.per_query_losses(scores_b, y_b, R_b, 'ce')
        w = J.inverse_domain_turn_weights(domains)
        manual = float((per * torch.as_tensor(w)).sum() / torch.as_tensor(w).sum())
        self.assertAlmostEqual(float(JS.listwise_loss(scores_b, y_b, R_b, domains=domains)), manual, places=6)

    def test_swap_selection_hand_calculated(self):
        try:
            from policy import joint_gbm as JG
        except Exception as error:
            self.skipTest(f'policy.joint_gbm 尚未实现: {error}')
        if not hasattr(JG, 'select_swaps'):
            self.skipTest('joint_gbm 未暴露 select_swaps')
        K = 12
        order = list(range(K))  # 位置 i 上是候选 i
        mu = np.zeros((3, K), dtype=np.float64)
        mu[:, 9] = 0.9  # 原本第 10 名，应换入前十
        mu[:, 0] = 0.1  # 原本第 1 名，应被换下
        cfg = J.config()['fusion']
        swaps = JG.select_swaps(order, [mu[s] for s in range(3)], cfg)
        self.assertIsInstance(swaps, list)
        self.assertEqual(len(swaps), 1, '应选中收益最大的一对 (0,9)')
        sw = swaps[0]
        self.assertEqual((sw['pos_a'], sw['pos_b']), (0, 9))
        self.assertEqual((sw['candidate_index_a'], sw['candidate_index_b']), (0, 9))
        w0 = 1.0 / math.log2(2)
        w9 = 1.0 / math.log2(11)
        expected_gain = (w0 - w9) * (0.9 - 0.1)
        self.assertAlmostEqual(sw['estimated_gain'], expected_gain, places=9)
        self.assertEqual(len(sw['seed_gains']), 3)
        for g in sw['seed_gains']:
            self.assertAlmostEqual(g, expected_gain, places=9)
        if hasattr(JG, 'apply_swaps'):
            new_order = JG.apply_swaps(order, swaps).tolist()
            self.assertEqual(new_order[0], 9)
            self.assertEqual(new_order[9], 0)
            self.assertEqual(sorted(new_order), list(range(K)))

        # 无正收益 / 三种子方向不一致时必须完全不动
        zero = JG.select_swaps(order, [np.zeros(K) for _ in range(3)], cfg)
        self.assertEqual(zero, [])
        divergent = np.zeros((3, K), dtype=np.float64)
        divergent[0, 9] = 0.9
        divergent[0, 0] = 0.1
        divergent[1, 9] = -0.9
        divergent[1, 0] = 0.1
        divergent[2, 9] = -0.9
        divergent[2, 0] = 0.1
        self.assertEqual(JG.select_swaps(order, [divergent[s] for s in range(3)], cfg), [])

        # 至多两对互不相交：两组互不冲突的高收益对同时出现
        mu2 = np.zeros((3, K), dtype=np.float64)
        mu2[:, 0] = 0.0
        mu2[:, 1] = 0.0
        mu2[:, 9] = 0.9
        mu2[:, 10] = 0.9
        mu2[:, 11] = 0.0
        two = JG.select_swaps(order, [mu2[s] for s in range(3)], cfg)
        self.assertLessEqual(len(two), 2)
        used_pos = set()
        for item in two:
            pair = {item['pos_a'], item['pos_b']}
            self.assertEqual(len(pair), 2)
            self.assertFalse(pair & used_pos, '两对交换不得共享位置')
            used_pos |= pair
            self.assertGreater(item['estimated_gain'], 0.0)
        # 构造两个候选都远好于两个低分头位，验证能选两对且不冲突
        mu3 = np.zeros((3, K), dtype=np.float64)
        mu3[:, 0] = 0.0
        mu3[:, 1] = 0.0
        mu3[:, 8] = 1.0
        mu3[:, 9] = 1.0
        mu3[:, 10] = 1.0
        mu3[:, 11] = 1.0
        best = JG.select_swaps(order, [mu3[s] for s in range(3)], cfg)
        self.assertEqual(len(best), 2, '应选出两对不相交交换')
        used_pos = set()
        for item in best:
            pair = {item['pos_a'], item['pos_b']}
            self.assertFalse(pair & used_pos)
            used_pos |= pair


if __name__ == '__main__':
    unittest.main(verbosity=2)
