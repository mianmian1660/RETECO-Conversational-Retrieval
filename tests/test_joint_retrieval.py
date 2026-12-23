"""本地 BGE/混合检索合成单元测试（不加载 8B 权重、不联网、不读真实 qrels）。

覆盖：
- 分词特殊符号与 512/128 等价分块边界、查询预算（当前问题优先/current 忽略历史）；
- 小索引建库/哈希核验/断点续跑、文档均值向量；
- RRF60 首轮/追问权重、BGE 前百锁定、补位来源记录、缺失视图标缺失；
- rescore 回写真实名次/最佳块/文本 SHA，以及候选换序后按主键还原一致；
- 基础特征装配、留一语义中心排除自身、mask/NaN 约束与列白名单。
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from common import joint  # noqa: E402
from common import joint_bge_tokens  # noqa: E402
from retrieval import joint_bge  # noqa: E402
from retrieval import joint_hybrid  # noqa: E402


SPECIAL_ID = 999999


class FakeTokenizer:
    """字符级假分词器：特殊符号 1 个，decode 可逆，用于验证边界而不加载模型。"""

    truncation_side = 'right'
    backend_tokenizer = None
    pad_token_id = None

    def num_special_tokens_to_add(self, pair=False):
        return 1

    def build_inputs_with_special_tokens(self, ids):
        return list(ids) + [SPECIAL_ID]

    def encode(self, text, add_special_tokens=False):
        if add_special_tokens:
            return self.build_inputs_with_special_tokens([ord(c) for c in str(text)])
        return [ord(c) for c in str(text)]

    def decode(self, ids, skip_special_tokens=False):
        return ''.join(
            chr(int(i)) for i in ids
            if not (skip_special_tokens and int(i) == SPECIAL_ID) and int(i) != SPECIAL_ID
        )

    def __call__(self, text, truncation=True, max_length=512):
        tokens = self.encode(text, add_special_tokens=False)
        capacity = int(max_length) - self.num_special_tokens_to_add(False)
        return {'input_ids': self.build_inputs_with_special_tokens(tokens[:capacity])}


class MockBgeModel:
    """确定性的小维度编码器，代替 8B 权重。"""

    def __init__(self, dim=4):
        self.tokenizer = FakeTokenizer()
        self.dim = dim
        self.torch = None
        self.device = 'cpu'
        self.batch_size = 8
        self.meta = {
            'key': 'bge_0928',
            'repo': 'mock/reason-embed',
            'revision': 'mock-rev',
            'license': 'apache-2.0',
            'precision': 'bfloat16',
            'config_sha256': 'mock-config',
            'tokenizer_sha256': 'mock-tokenizer',
            'tokenizer_template': None,
            'encoding_spec': {
                'query_prefix': 'Instruct: test\nQuery: ',
                'history_separator': '\n\nConversation History:\n',
                'query_tokens': 64,
            },
        }

    def encode(self, sequences):
        out = []
        for seq in sequences:
            if not seq:
                raise ValueError('empty sequence')
            vec = np.zeros(self.dim, dtype=np.float32)
            for pos, tok in enumerate(seq):
                vec[int(tok) % self.dim] += 1.0 + ((int(tok) + pos) % 5) * 0.01
            norm = float(np.linalg.norm(vec))
            if norm <= 1e-12:
                vec[0] = 1.0
            else:
                vec = vec / norm
            out.append(vec)
        return np.stack(out, axis=0).astype(np.float32)

    def encode_query(self, row, view):
        ids, stats = joint_bge.query_ids(
            self.tokenizer, row, view, self.meta['encoding_spec']
        )
        return self.encode([ids])[0], stats

    def close(self):
        pass


class FakeLexical:
    """简化词法索引：词项重叠计数，模拟官方 BM25 的接口与正分过滤。"""

    def __init__(self, ids, texts):
        self.ids = list(ids)
        self.lookup = {d: i for i, d in enumerate(self.ids)}
        self.doc_terms = [set(joint_hybrid.C.tokenize(t)) for t in texts]

    def scores(self, query):
        terms = set(joint_hybrid.C.tokenize(query))
        arr = np.zeros(len(self.ids), dtype=np.float32)
        for i, dt in enumerate(self.doc_terms):
            # 简单加权：共享词计数 + 文档长度稳定项，确保有正分与可排序差异
            shared = terms & dt
            if shared:
                arr[i] = float(len(shared)) + 0.001 * len(dt)
        return arr


def make_synthetic(root: Path, cfg: dict) -> dict:
    data = root / 'data'
    domain = 'biology'
    ddir = data / domain
    ddir.mkdir(parents=True, exist_ok=True)
    docs = []
    words = ['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta', 'eta', 'theta',
             'iota', 'kappa', 'lambda', 'mu', 'nu', 'xi', 'omicron', 'pi']
    for i in range(16):
        content = f'doc{i} ' + ' '.join(
            words[(i + j) % len(words)] for j in range(3 + (i % 4))
        )
        docs.append({'doc_id': f'd{i}', 'content': content})
    with (ddir / 'documents.jsonl').open('w', encoding='utf-8') as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + '\n')

    def conv(cid, turns):
        return {
            'id': str(cid),
            'task': domain,
            'original_query': 'SECRET_ORIGINAL_QUERY',
            'original_answer': 'SECRET_ORIGINAL_ANSWER',
            'turns': turns,
        }

    train = [
        conv(0, [
            {'turn_id': 1, 'query': 'alpha beta', 'answer': 'SECRET_ANSWER_1',
             'gold_doc_ids': ['d0'], 'subquestion_reasoning': 'SECRET_REASONING',
             'conversation_history': 'No previous conversation.'},
            {'turn_id': 2, 'query': 'gamma delta', 'answer': 'SECRET_ANSWER_2',
             'gold_doc_ids': ['d1'], 'subquestion_reasoning': 'SECRET_REASONING',
             'conversation_history': 'Q: alpha beta\nA: SECRET_ANSWER_1'},
            {'turn_id': 3, 'query': 'epsilon zeta', 'answer': 'SECRET_ANSWER_3',
             'gold_doc_ids': ['d2'], 'subquestion_reasoning': 'SECRET_REASONING',
             'conversation_history': 'Q: alpha beta\nA: SECRET_ANSWER_1\nQ: gamma delta\nA: SECRET_ANSWER_2'},
        ]),
        conv(1, [
            {'turn_id': 1, 'query': 'eta theta', 'answer': 'SECRET_ANSWER_4',
             'gold_doc_ids': ['d3'], 'subquestion_reasoning': 'SECRET_REASONING',
             'conversation_history': 'No previous conversation.'},
            {'turn_id': 2, 'query': 'iota kappa', 'answer': 'SECRET_ANSWER_5',
             'gold_doc_ids': ['d4'], 'subquestion_reasoning': 'SECRET_REASONING',
             'conversation_history': 'Q: eta theta\nA: SECRET_ANSWER_4'},
        ]),
    ]
    dev = [
        conv(2, [
            {'turn_id': 1, 'query': 'lambda mu', 'answer': 'SECRET_ANSWER_6',
             'gold_doc_ids': ['d5'], 'subquestion_reasoning': 'SECRET_REASONING',
             'conversation_history': 'No previous conversation.'},
            {'turn_id': 2, 'query': 'nu xi', 'answer': 'SECRET_ANSWER_7',
             'gold_doc_ids': ['d6'], 'subquestion_reasoning': 'SECRET_REASONING',
             'conversation_history': 'Q: lambda mu\nA: SECRET_ANSWER_6'},
        ]),
    ]
    (ddir / 'benchmark_train.json').write_text(json.dumps(train, ensure_ascii=False), encoding='utf-8')
    (ddir / 'benchmark_dev.json').write_text(json.dumps(dev, ensure_ascii=False), encoding='utf-8')
    (ddir / 'qrels_train.txt').write_text('', encoding='utf-8')
    (ddir / 'qrels_dev.txt').write_text('', encoding='utf-8')
    return {'data_root': str(data), 'domain': domain, 'doc_ids': [d['doc_id'] for d in docs],
            'docs': docs}


def synthetic_cfg(base_cfg: dict, tmp: Path, data_root: str) -> dict:
    cfg = copy.deepcopy(base_cfg)
    cfg['data_root'] = data_root
    cfg['domains'] = ['biology']
    cfg['bright_domains'] = ['biology']
    cfg['other_domains'] = []
    cfg['bge']['dir'] = str(tmp / 'models/bge_mock')
    cfg['bge']['chunk_tokens'] = 8
    cfg['bge']['chunk_overlap'] = 2
    cfg['bge']['query_tokens'] = 64
    cfg['bge']['query_prefix'] = 'Instruct: test\nQuery: '
    cfg['bge']['history_separator'] = '\n\nConversation History:\n'
    cfg['candidate'] = {'pool_size': 6, 'locked_bge': 3, 'hybrid_supplement': 3, 'depth': 16}
    cfg['hybrid']['depth'] = 16
    cfg['hybrid']['lexical_index_root'] = str(tmp / 'lexical_mock')
    cfg['hybrid']['rrf_k'] = 60.0
    cfg['hybrid']['weights_first_turn'] = {'b1': 1.0, 'df': 1.5}
    cfg['hybrid']['weights_follow_up'] = {'b1': 0.8, 'b0': 0.4, 'bl': 0.4, 'df': 1.5, 'dc': 0.7}
    cfg['hybrid']['primary_pool_depth'] = 4
    cfg['lighton']['dir'] = str(tmp / 'models/lighton_mock')
    return cfg


class TestBgePrimitives(unittest.TestCase):
    def setUp(self):
        self.tokenizer = FakeTokenizer()

    def test_chunk_boundaries_and_recovery(self):
        text = 'abcdefghijklmnopqrst'  # 20 content tokens
        parsed = joint_bge.chunk_document(
            self.tokenizer, text, chunk_tokens=8, overlap=2
        )
        # capacity = 8 - 1 = 7, stride = 5
        self.assertEqual(parsed['chunk_count'], 4)
        self.assertEqual(parsed['spans'], [(0, 7), (5, 12), (10, 17), (15, 20)])
        self.assertEqual(parsed['token_count'], 20)
        self.assertEqual(parsed['content_capacity'], 7)
        for seq in parsed['sequences']:
            self.assertEqual(seq[-1], SPECIAL_ID)
        native = self.tokenizer(text, truncation=True, max_length=8)['input_ids']
        self.assertEqual(parsed['sequences'][0], native)
        recovered = joint_bge.recover_chunk_text(
            self.tokenizer, text, 5, 12, parsed['chunk_count']
        )
        self.assertEqual(recovered, text[5:12])
        short = joint_bge.chunk_document(self.tokenizer, 'abc', chunk_tokens=8, overlap=2)
        self.assertEqual(short['chunk_count'], 1)
        self.assertEqual(
            joint_bge.recover_chunk_text(self.tokenizer, 'abc', 0, 3, 1), 'abc'
        )

    def test_query_ids_budget_and_views(self):
        spec = {
            'query_prefix': 'Instruct: test\nQuery: ',
            'history_separator': '\n\nConversation History:\n',
            'query_tokens': 100,
        }
        row = {'query': 'current question', 'history': 'Q: old\nA: answer\nQ: recent\nA: reply'}
        full_ids, full_stats = joint_bge.query_ids(self.tokenizer, row, 'full', spec)
        cur_ids, cur_stats = joint_bge.query_ids(self.tokenizer, row, 'current', spec)
        self.assertLessEqual(len(full_ids), 100)
        self.assertLessEqual(len(cur_ids), 100)
        self.assertIn('current question', self.tokenizer.decode(full_ids))
        self.assertIn('recent', self.tokenizer.decode(full_ids))
        self.assertIn('current question', self.tokenizer.decode(cur_ids))
        self.assertNotIn('recent', self.tokenizer.decode(cur_ids))
        self.assertTrue(cur_stats['history_truncated'] is False)
        row_empty = {'query': 'current question', 'history': ''}
        a, _ = joint_bge.query_ids(self.tokenizer, row_empty, 'full', spec)
        b, _ = joint_bge.query_ids(self.tokenizer, row_empty, 'current', spec)
        self.assertEqual(a, b)
        long_row = {'query': 'q', 'history': 'x' * 200}
        ids, stats = joint_bge.query_ids(self.tokenizer, long_row, 'full', spec)
        self.assertLessEqual(len(ids), 100)
        self.assertTrue(stats['history_truncated'])


class TestJointRetrievalPipeline(unittest.TestCase):
    def setUp(self):
        self.tmp_obj = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmp_obj.name)
        self.base_cfg = joint.config()
        self.data = make_synthetic(self.tmp, self.base_cfg)
        self.cfg = synthetic_cfg(self.base_cfg, self.tmp, self.data['data_root'])
        self.root = self.tmp / 'run'
        self.model = MockBgeModel(dim=4)

    def tearDown(self):
        self.tmp_obj.cleanup()

    def test_index_build_verify_and_mean_vectors(self):
        rec = joint_bge.build_index(
            'biology', self.root, self.cfg, model=self.model, doc_batch=5,
            device='cpu', batch_size=4,
        )
        self.assertEqual(rec['documents'], 16)
        self.assertGreater(rec['chunks'], 16)
        verified = joint_bge.verify_index(self.root / 'indexes/bge/biology', verify_sha=True)
        self.assertEqual(verified['fingerprint'], rec['fingerprint'])
        # 断点续跑：已完成索引直接返回且不重算
        rec2 = joint_bge.build_index(
            'biology', self.root, self.cfg, model=self.model, doc_batch=5,
            device='cpu', batch_size=4,
        )
        self.assertEqual(rec2['fingerprint'], rec['fingerprint'])
        # 文档均值向量 L2 归一，且单块文档等于该块向量
        vecs = joint_bge.doc_mean_vectors(
            self.root / 'indexes/bge/biology', ['d0', 'd1', 'd2']
        )
        self.assertEqual(vecs.shape, (3, 4))
        norms = np.linalg.norm(vecs, axis=1)
        self.assertTrue(np.allclose(norms, 1.0, atol=1e-5))
        docs = joint_bge.read_json(self.root / 'indexes/bge/biology/documents.json')
        if docs['chunk_counts'][0] == 1:
            raw = np.load(self.root / 'indexes/bge/biology/vectors.npy', mmap_mode='r')
            self.assertTrue(np.allclose(raw[0].astype(np.float32), vecs[0], atol=1e-3))

    def test_search_merge_rescore_features_end_to_end(self):
        joint_bge.build_index(
            'biology', self.root, self.cfg, model=self.model, doc_batch=16,
            device='cpu', batch_size=4,
        )
        rankings = joint_bge.search_domain(
            'biology', 'train', self.root, self.cfg, model=self.model, depth=16,
            device='cpu', batch_size=4,
        )
        self.assertEqual(rankings['schema'], joint_bge.SCHEMA_RANKINGS)
        rows = joint.queries('biology', 'train', self.cfg)
        self.assertEqual(len(rankings['views']['full']), len(rows))
        # 首轮 full/current 向量相同
        first_topic = rows[0]['topic']
        self.assertEqual(
            rankings['views']['full'][first_topic]['doc_ids'],
            rankings['views']['current'][first_topic]['doc_ids'],
        )
        # 查询表中不能出现答案/gold/推理
        for r in rows:
            for forbidden in ('answer', 'gold_doc_ids', 'subquestion_reasoning',
                              'original_query', 'original_answer'):
                self.assertNotIn(forbidden, r)

        orig_make = joint_hybrid._make_lexical_index
        joint_hybrid._make_lexical_index = lambda domain, cfg, ids, texts: FakeLexical(ids, texts)
        try:
            meta = joint_hybrid.merge_domain('biology', 'train', self.root, self.cfg)
            self.assertEqual(meta['pool_size'], 6)
            self.assertTrue(meta['bge_provisional'])
            cand_path = self.root / 'shared/train/biology/candidates.jsonl'
            rows_cand = joint.read_jsonl(cand_path)
            self.assertEqual(len(rows_cand), len(rows) * 6)
            # 每轮 merged_rank 连续且前 3 篇为 BGE full 前 3，来源标记正确
            by_topic = {}
            for r in rows_cand:
                by_topic.setdefault(r['topic'], []).append(r)
            for topic in [r['topic'] for r in rows]:
                items = sorted(by_topic[topic], key=lambda x: x['merged_rank'])
                self.assertEqual([x['merged_rank'] for x in items], list(range(1, 7)))
                locked = rankings['views']['full'][topic]['doc_ids'][:3]
                self.assertEqual([x['doc_id'] for x in items[:3]], locked)
                self.assertTrue(all(x['supplement_source'] == 'bge_top100' for x in items[:3]))
                for x in items:
                    self.assertEqual(set(x['views']), {'b1', 'b0', 'bl', 'df', 'dc'})
                    # 缺失视图 rank 必须是 None，而不是并集位置
                    for name, v in x['views'].items():
                        if not v['present']:
                            self.assertIsNone(v['rank'])
                            self.assertIsNone(v['score'])
                    self.assertEqual(len(x['text_preview']) <= 200, True)

            # rescore（用假 tokenizer 计算块文本 SHA）
            sc_meta = joint_bge.rescore_candidates(
                'biology', 'train', self.root, self.cfg, tokenizer=self.model.tokenizer,
                device='cpu',
            )
            self.assertEqual(sc_meta['schema'], joint_bge.SCHEMA_CANDIDATE_SCORES)
            rows_cand2 = joint.read_jsonl(cand_path)
            for r in rows_cand2:
                self.assertIsInstance(r['bge_rank'], int)
                self.assertTrue(1 <= r['bge_rank'] <= 16)
                self.assertTrue(math.isfinite(r['bge_score']))
                self.assertIsInstance(r['bge_best_chunk'], int)
                self.assertGreaterEqual(r['bge_best_chunk'], 0)
                self.assertEqual(len(r['bge_text_sha']), 64)
                self.assertIsNotNone(r['bge_current_rank'])
            # 每轮全库第 1 名的候选必须在 bge_rank==1
            for topic in [r['topic'] for r in rows]:
                items = sorted(by_topic[topic], key=lambda x: x['merged_rank'])
                # 用 rescore 后的行重新取
                items = [x for x in rows_cand2 if x['topic'] == topic]
                self.assertEqual(min(x['bge_rank'] for x in items), 1)

            fmeta = joint_hybrid.features_domain('biology', 'train', self.root, self.cfg)
            self.assertEqual(fmeta['columns'], joint_hybrid.BASE_FEATURE_COLUMNS)
            data = np.load(self.root / 'shared/train/biology/base_features.npz')
            feats = data['features']
            mask = data['mask']
            self.assertEqual(feats.shape, (len(rows), 6, len(joint_hybrid.BASE_FEATURE_COLUMNS)))
            self.assertEqual(mask.shape, feats.shape)
            # 无效位置必须 NaN 且 mask False；有效位置有限
            self.assertTrue(np.all(np.isnan(feats[~mask])))
            self.assertTrue(np.isfinite(feats[mask]).all())
            # 第一组白名单不含 LightOn/先验/历史特征
            for bad in ('lighton', 'prior', 'hist_', 'memory', 'answer'):
                joint.validate_feature_columns(
                    joint_hybrid.BASE_FEATURE_COLUMNS,
                    allowed=joint_hybrid.BASE_FEATURE_COLUMNS,
                    forbidden=(bad,),
                )
            # 上下文形状
            ctx = np.load(self.root / 'shared/train/biology/context.npz')
            self.assertEqual(ctx['context'].shape, (len(rows), len(joint_hybrid.CONTEXT_COLUMNS)))
            self.assertEqual(ctx['context_mask'].shape, ctx['context'].shape)
            # 首轮 is_first_turn=1 且 has_history=0
            for qi, r in enumerate(rows):
                if r['depth'] == 0:
                    self.assertEqual(ctx['context'][qi, 0], 1.0)
                    self.assertEqual(ctx['context'][qi, 1], 0.0)
                else:
                    self.assertEqual(ctx['context'][qi, 0], 0.0)
                    self.assertEqual(ctx['context'][qi, 1], 1.0)

            # 留一语义中心：top1 文档的 LOO 中心应排除自身
            state = joint.read_json(self.root / 'cache/hybrid/train/biology.json')
            topic0 = rows[0]['topic']
            top5 = state['rrf_top5'][topic0]
            if len(top5) >= 2:
                index_dir = self.root / 'indexes/bge/biology'
                unique_docs = list(dict.fromkeys(
                    top5 + [x['doc_id'] for x in rows_cand2 if x['topic'] == topic0]
                ))
                doc_vecs = joint_bge.doc_mean_vectors(index_dir, unique_docs)
                vec_map = {d: doc_vecs[i] for i, d in enumerate(unique_docs)}
                # 手工计算排除自身后的加权中心与余弦
                w = np.asarray([1.0 / (j + 1) for j in range(len(top5))], dtype=np.float32)
                w = w / w.sum()
                total = sum(w[j] * vec_map[d] for j, d in enumerate(top5))
                target = top5[0]
                loo_center = total - w[0] * vec_map[target]
                loo_center = loo_center / np.linalg.norm(loo_center)
                expected_cos = float(np.dot(vec_map[target], loo_center))
                cand0 = [x for x in rows_cand2 if x['topic'] == topic0]
                ci = [x['doc_id'] for x in cand0].index(target) if target in [x['doc_id'] for x in cand0] else None
                if ci is not None:
                    loo_col = joint_hybrid.BASE_FEATURE_COLUMNS.index('loo_center_cos')
                    got = float(feats[0, ci, loo_col])
                    self.assertAlmostEqual(got, expected_cos, places=5)
        finally:
            joint_hybrid._make_lexical_index = orig_make

    def test_rrf_first_turn_weights_and_supplement_fallback(self):
        # 首轮仅 b1/df 加权：只出现在 b0/bl/dc 的文档不能进入 RRF
        view_b1 = (np.asarray([0, 1], dtype=np.int32), np.asarray([3.0, 2.0], dtype=np.float32))
        view_b0 = (np.asarray([3, 4], dtype=np.int32), np.asarray([5.0, 4.0], dtype=np.float32))
        view_bl = (np.asarray([5], dtype=np.int32), np.asarray([1.0], dtype=np.float32))
        view_df = (np.asarray([0, 1], dtype=np.int32), np.asarray([0.9, 0.8], dtype=np.float32))
        view_dc = (np.asarray([6], dtype=np.int32), np.asarray([0.5], dtype=np.float32))
        views = {'b1': view_b1, 'b0': view_b0, 'bl': view_bl, 'df': view_df, 'dc': view_dc}
        # bge_full 提供更深的 BGE 排名（2,3 仅通过兜底路径进入）
        bge_full_deep = (np.asarray([0, 1, 2, 3], dtype=np.int32),
                         np.asarray([0.9, 0.8, 0.7, 0.6], dtype=np.float32))
        out = joint_hybrid.select_candidate_pool(
            views, bge_full=bge_full_deep, depth_turn=0,
            weights_t1={'b1': 1.0, 'df': 1.5},
            weights_t2={'b1': 0.8, 'b0': 0.4, 'bl': 0.4, 'df': 1.5, 'dc': 0.7},
            rrf_k=60.0, pool_size=4, locked_bge=2, supplement_count=2,
            primary_pool_depth=2, retrieval_depth=16,
        )
        selected = out['selected']
        # 锁定 BGE 前 2：doc 0,1；RRF 主池/扩展只有已锁定文档 -> 必须从 BGE 第 101 名起（此处为第 3、4 名）兜底
        self.assertEqual([s['doc_idx'] for s in selected[:2]], [0, 1])
        self.assertEqual([s['supplement_source'] for s in selected[:2]], ['bge_top100', 'bge_top100'])
        self.assertEqual([s['doc_idx'] for s in selected[2:]], [2, 3])
        self.assertEqual([s['supplement_source'] for s in selected[2:]], ['bge_101_plus', 'bge_101_plus'])
        self.assertNotIn(4, out['rrf_map'])
        self.assertNotIn(5, out['rrf_map'])
        self.assertNotIn(6, out['rrf_map'])
        # BGE 排名与 RRF 合计候选不足 pool_size 时必须报错
        with self.assertRaises(ValueError):
            joint_hybrid.select_candidate_pool(
                views, bge_full=bge_full_deep, depth_turn=0,
                weights_t1={'b1': 1.0, 'df': 1.5},
                weights_t2={'b1': 0.8, 'b0': 0.4, 'bl': 0.4, 'df': 1.5, 'dc': 0.7},
                rrf_k=60.0, pool_size=5, locked_bge=2, supplement_count=3,
                primary_pool_depth=2, retrieval_depth=16,
            )

    def test_rrf_follow_up_and_extended_views(self):
        # 追问：五视图均参与；主池 2 篇后可从扩展 RRF 列表补位
        view_b1 = (np.asarray([0, 1], dtype=np.int32), np.asarray([3.0, 2.0], dtype=np.float32))
        view_b0 = (np.asarray([1, 2], dtype=np.int32), np.asarray([4.0, 3.0], dtype=np.float32))
        view_bl = (np.asarray([2, 3], dtype=np.int32), np.asarray([2.0, 1.0], dtype=np.float32))
        view_df = (np.asarray([4, 0], dtype=np.int32), np.asarray([0.9, 0.8], dtype=np.float32))
        view_dc = (np.asarray([5, 1], dtype=np.int32), np.asarray([0.7, 0.6], dtype=np.float32))
        views = {'b1': view_b1, 'b0': view_b0, 'bl': view_bl, 'df': view_df, 'dc': view_dc}
        out = joint_hybrid.select_candidate_pool(
            views, bge_full=view_df, depth_turn=1,
            weights_t1={'b1': 1.0, 'df': 1.5},
            weights_t2={'b1': 0.8, 'b0': 0.4, 'bl': 0.4, 'df': 1.5, 'dc': 0.7},
            rrf_k=60.0, pool_size=6, locked_bge=2, supplement_count=4,
            primary_pool_depth=2, retrieval_depth=16,
        )
        selected = out['selected']
        self.assertEqual([s['doc_idx'] for s in selected[:2]], [4, 0])
        sources = [s['supplement_source'] for s in selected]
        self.assertIn('hunter_rrf', sources)
        self.assertIn('hunter_extended_views', sources)
        self.assertEqual(len(selected), 6)
        # 追问时 b0/bl/dc 的文档进入 RRF
        for d in (2, 3, 5):
            self.assertIn(d, out['rrf_map'])
        # 每个文档在五个视图里都有真实 rank 或缺失 None
        for name in joint_hybrid.VIEWS:
            self.assertIn(name, out['rank_maps'])

    def test_candidate_shuffle_restores_by_key(self):
        joint_bge.build_index(
            'biology', self.root, self.cfg, model=self.model, doc_batch=16,
            device='cpu', batch_size=4,
        )
        joint_bge.search_domain(
            'biology', 'train', self.root, self.cfg, model=self.model, depth=16,
            device='cpu', batch_size=4,
        )
        orig_make = joint_hybrid._make_lexical_index
        joint_hybrid._make_lexical_index = lambda domain, cfg, ids, texts: FakeLexical(ids, texts)
        try:
            joint_hybrid.merge_domain('biology', 'train', self.root, self.cfg)
            cand_path = self.root / 'shared/train/biology/candidates.jsonl'
            lines = cand_path.read_text(encoding='utf-8').splitlines()
            random.Random(7).shuffle(lines)
            cand_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
            joint_bge.rescore_candidates(
                'biology', 'train', self.root, self.cfg, tokenizer=self.model.tokenizer,
                device='cpu',
            )
            joint_hybrid.features_domain('biology', 'train', self.root, self.cfg)
            feats_shuffled = np.load(self.root / 'shared/train/biology/base_features.npz')['features']
            # 在新根中用原始顺序重跑一遍
            root2 = self.tmp / 'run2'
            cfg2 = copy.deepcopy(self.cfg)
            # 重新生成原始顺序 merge（同搜索/候选，仅候选文件未打乱）
            joint_bge.build_index('biology', root2, cfg2, model=self.model, doc_batch=16,
                                  device='cpu', batch_size=4)
            joint_bge.search_domain('biology', 'train', root2, cfg2, model=self.model,
                                    depth=16, device='cpu', batch_size=4)
            joint_hybrid.merge_domain('biology', 'train', root2, cfg2)
            joint_bge.rescore_candidates('biology', 'train', root2, cfg2,
                                         tokenizer=self.model.tokenizer, device='cpu')
            joint_hybrid.features_domain('biology', 'train', root2, cfg2)
            feats_ordered = np.load(root2 / 'shared/train/biology/base_features.npz')['features']
            self.assertTrue(np.allclose(feats_shuffled, feats_ordered, equal_nan=True, atol=1e-6))
        finally:
            joint_hybrid._make_lexical_index = orig_make

    def test_duplicate_candidate_doc_fails(self):
        joint_bge.build_index(
            'biology', self.root, self.cfg, model=self.model, doc_batch=16,
            device='cpu', batch_size=4,
        )
        joint_bge.search_domain(
            'biology', 'train', self.root, self.cfg, model=self.model, depth=16,
            device='cpu', batch_size=4,
        )
        orig_make = joint_hybrid._make_lexical_index
        joint_hybrid._make_lexical_index = lambda domain, cfg, ids, texts: FakeLexical(ids, texts)
        try:
            joint_hybrid.merge_domain('biology', 'train', self.root, self.cfg)
            cand_path = self.root / 'shared/train/biology/candidates.jsonl'
            rows = joint.read_jsonl(cand_path)
            # 把第一行的 doc_id 改成第二行相同 -> 重复键必须失败
            rows[1]['doc_id'] = rows[0]['doc_id']
            joint.atomic_jsonl(cand_path, rows)
            with self.assertRaises(ValueError):
                joint_bge.rescore_candidates(
                    'biology', 'train', self.root, self.cfg,
                    tokenizer=self.model.tokenizer, device='cpu',
                )
        finally:
            joint_hybrid._make_lexical_index = orig_make


if __name__ == '__main__':
    unittest.main()
