"""严格因果历史证据特征的合成验收测试（不依赖服务器数据/模型）。"""
from __future__ import annotations

import copy
import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from common.base import STOP, tokenize  # noqa: E402
from common.joint import (  # noqa: E402
    atomic_json,
    atomic_jsonl,
    atomic_npz,
    candidate_order_hash,
    config,
    query_keys_hash,
    read_json,
)
from policy import joint_history as H  # noqa: E402


DOC_TEXTS = {
    'd1': 'alpha beta',
    'd2': 'alpha gamma',
    'd3': 'gamma delta',
    'd4': 'rare beta',
    'd5': 'beta gamma',
    'd6': 'delta epsilon',
    'd7': 'alpha rare epsilon',
}
CHUNK_VECTORS = {
    'd1': [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    'd2': [[0.0, 1.0, 0.0]],
    'd3': [[0.0, 0.0, 1.0]],
    'd4': [[1.0, 1.0, 0.0]],
    'd5': [[1.0, 0.0, 1.0]],
    'd6': [[0.0, 1.0, 1.0]],
    'd7': [[1.0, 1.0, 1.0]],
}


class FakeLexical:
    """确定性 BM25 替身：按共享词表 IDF 对匹配内容词求和。"""

    def __init__(self, doc_texts):
        self.ids = list(doc_texts)
        self.lookup = {d: i for i, d in enumerate(self.ids)}
        self.doc_tokens = {d: {t for t in tokenize(t) if t not in STOP}
                           for d, t in doc_texts.items()}
        vocab = sorted({t for s in self.doc_tokens.values() for t in s})
        self.token2id = {t: i for i, t in enumerate(vocab)}
        dfs = {}
        for t, i in self.token2id.items():
            dfs[i] = sum(1 for s in self.doc_tokens.values() if t in s)
        self.dictionary = SimpleNamespace(dfs=dfs, token2id=self.token2id)
        self.dfs = dfs

    def idf(self, token):
        idx = self.token2id.get(token)
        df = self.dfs.get(idx, 0) if idx is not None else 0
        return math.log((len(self.ids) + 1.0) / (df + 1.0)) + 1.0

    def scores(self, text):
        terms = {t for t in tokenize(text or '') if t not in STOP}
        out = np.zeros(len(self.ids), dtype=np.float32)
        for i, d in enumerate(self.ids):
            out[i] = sum(self.idf(t) for t in terms if t in self.doc_tokens[d])
        return out


def make_cfg():
    cfg = copy.deepcopy(config())
    cfg['domains'] = ['biology']
    cfg['bright_domains'] = ['biology']
    cfg['other_domains'] = []
    cfg['candidate']['pool_size'] = 3
    return cfg


def qrow(conv, turn, depth, query, history):
    return {
        'split': 'train', 'domain': 'biology', 'conversation': conv,
        'turn': turn, 'topic': f'{conv}_turn_{turn}', 'depth': depth,
        'query': query, 'history': history,
    }


def crow(topic, rank, doc, bge_rank):
    return {
        'schema': 'joint-candidates-v1', 'topic': topic, 'doc_id': doc,
        'merged_rank': rank, 'bge_rank': bge_rank, 'bge_doc_tokens': 100,
    }


def build_fixture(tmp: Path):
    root = tmp / 'root'
    cfg = make_cfg()
    hist_a2 = 'Q: What is AlphaBeta?\nA: alpha beta answer Gamma.'
    hist_a3 = hist_a2 + '\n\nQ: Tell me about delta?\nA: rare beta delta epsilon.'
    queries = [
        qrow('convA', 1, 0, 'What is AlphaBeta?', ''),
        qrow('convA', 2, 1, 'Tell me about delta?', hist_a2),
        qrow('convA', 3, 2, 'Is Gamma beta rare?', hist_a3),
        qrow('convB', 1, 0, 'Find epsilon', ''),
        qrow('convB', 2, 1, 'What about AlphaBeta?',
             'Q: Find epsilon\nA: delta epsilon answer.'),
    ]
    cands = [
        [crow('convA_turn_1', 1, 'd1', 1), crow('convA_turn_1', 2, 'd2', 2),
         crow('convA_turn_1', 3, 'd3', 3)],
        [crow('convA_turn_2', 1, 'd1', 3), crow('convA_turn_2', 2, 'd4', 1),
         crow('convA_turn_2', 3, 'd5', 2)],
        [crow('convA_turn_3', 1, 'd2', 2), crow('convA_turn_3', 2, 'd4', 3),
         crow('convA_turn_3', 3, 'd6', 1)],
        [crow('convB_turn_1', 1, 'd6', 1), crow('convB_turn_1', 2, 'd7', 2),
         crow('convB_turn_1', 3, 'd1', 3)],
        [crow('convB_turn_2', 1, 'd2', 3), crow('convB_turn_2', 2, 'd3', 1),
         crow('convB_turn_2', 3, 'd5', 2)],
    ]
    base = root / 'shared/train/biology'
    base.mkdir(parents=True)
    atomic_json(base / 'queries.json', queries)
    doc_ids = [[c['doc_id'] for c in bucket] for bucket in cands]
    atomic_jsonl(base / 'candidates.jsonl', [c for bucket in cands for c in bucket])
    atomic_json(base / 'candidates.meta.json', {
        'schema': 'joint-candidates-v1', 'split': 'train', 'domain': 'biology',
        'query_hash': query_keys_hash(queries),
        'candidate_hash': candidate_order_hash([q['topic'] for q in queries], doc_ids),
    })
    raw = np.asarray([
        [1.0, 2.0, 3.0],
        [5.0, 1.0, 0.0],
        [0.0, 4.0, 2.0],
        [0.5, 2.0, 1.0],
        [3.0, 1.0, 2.0],
    ], dtype=np.float32)
    atomic_npz(base / 'features_lighton.npz', raw_diff=raw,
               features=np.zeros((5, 3, 5), np.float32),
               mask=np.ones((5, 3, 5), bool))
    qhash_fix = query_keys_hash(queries)
    chash_fix = candidate_order_hash([q['topic'] for q in queries], doc_ids)
    atomic_json(base / 'features_lighton.meta.json', {
        'schema': 'joint-lighton-features-v1',
        'columns': ['lighton_raw_diff', 'lighton_z', 'lighton_rank_pct',
                    'lighton_gap_max', 'lighton_minus_bge_rank'],
        'query_hash': qhash_fix, 'candidate_hash': chash_fix,
    })
    # BGE 索引
    idx_dir = root / 'indexes/bge/biology'
    idx_dir.mkdir(parents=True)
    ids = list(DOC_TEXTS)
    vecs, parents, counts = [], [], []
    for p, doc in enumerate(ids):
        chunks = CHUNK_VECTORS[doc]
        counts.append(len(chunks))
        for chunk in chunks:
            arr = np.asarray(chunk, dtype=np.float32)
            arr = arr / np.linalg.norm(arr)
            vecs.append(arr.astype(np.float16))
            parents.append(p)
    np.save(idx_dir / 'vectors.npy', np.asarray(vecs, dtype=np.float16))
    np.save(idx_dir / 'parents.npy', np.asarray(parents, dtype=np.int32))
    atomic_json(idx_dir / 'documents.json', {
        'schema': 'joint-bge-index-v1', 'ids': ids, 'chunk_counts': counts,
    })
    # BGE 排名
    def ids10(seq):
        out = list(seq)
        extras = ['x1', 'x2', 'x3', 'x4', 'x5', 'x6', 'x7', 'x8', 'x9', 'x10']
        while len(out) < 10:
            out.append(extras[len(out) - len(seq)])
        return out[:10]
    full_topics = {
        'convA_turn_1': ids10(['d3', 'd2', 'd1']),
        'convA_turn_2': ['d1', 'd4', 'd2', 'd3', 'x1', 'd6', 'd7', 'x2', 'x3', 'x4'],
        'convA_turn_3': ids10(['d2', 'd4', 'd6']),
        'convB_turn_1': ids10(['d6', 'd7', 'd1']),
        'convB_turn_2': ids10(['d2', 'd3', 'd5']),
    }
    current_topics = {
        'convA_turn_1': ids10(['d3', 'd2', 'd1']),
        'convA_turn_2': ['d1', 'd2', 'd3', 'd4', 'd5', 'd6', 'd7', 'x1', 'x2', 'x3'],
        'convA_turn_3': ids10(['d4', 'd2', 'd6']),
        'convB_turn_1': ids10(['d6', 'd7', 'd1']),
        'convB_turn_2': ids10(['d2', 'd5', 'd3']),
    }
    atomic_json(base / 'bge_rankings.json', {
        'schema': 'joint-bge-rankings-v1', 'domain': 'biology', 'split': 'train',
        'queries_hash': qhash_fix,
        'views': {
            'full': {t: {'doc_ids': v} for t, v in full_topics.items()},
            'current': {t: {'doc_ids': v} for t, v in current_topics.items()},
        },
    })
    lex = FakeLexical(DOC_TEXTS)
    return root, cfg, queries, cands, raw, lex


def doc_reps(ids):
    out = {}
    for d in ids:
        arr = np.asarray(CHUNK_VECTORS[d], dtype=np.float32)
        arr = arr / np.linalg.norm(arr, axis=1, keepdims=True)
        v = arr.mean(axis=0)
        out[d] = v / np.linalg.norm(v)
    return out


def manual_rare_terms(text, lex, quantile=0.5):
    words = sorted({t for t in tokenize(text) if t not in STOP})
    if not words:
        return set()
    vals = np.asarray([lex.idf(w) for w in words])
    q = float(np.quantile(vals, quantile))
    return {w for w, v in zip(words, vals) if v >= q - 1e-12}


class HistoryParseTest(unittest.TestCase):
    def test_parse_boundaries(self):
        self.assertFalse(H.parse_history_answers('')['has_history'])
        one = H.parse_history_answers('Q: hi there?\nA: hello answer')
        self.assertTrue(one['reliable'])
        self.assertEqual(one['last_answer'], 'hello answer')
        two = H.parse_history_answers(
            'Q: q1\nA: a1\n\nQ: q2\nA: a2 line1\nline2')
        self.assertTrue(two['reliable'])
        self.assertEqual(two['pairs'], [('q1', 'a1'), ('q2', 'a2 line1\nline2')])
        self.assertEqual(two['last_answer'], 'a2 line1\nline2')
        self.assertEqual(two['all_answers'], ['a1', 'a2 line1\nline2'])
        bad = H.parse_history_answers('Q: q1\nA: a1\n\nQ: q2')
        self.assertFalse(bad['reliable'])
        bad2 = H.parse_history_answers('Q: q1\nA: a1\nA: duplicate')
        self.assertFalse(bad2['reliable'])
        bad3 = H.parse_history_answers('free text without roles')
        self.assertFalse(bad3['reliable'])

    def test_doc_vector_store_validates(self):
        with tempfile.TemporaryDirectory() as td:
            root, cfg, *_ = build_fixture(Path(td))
            store = H.DocVectorStore(root / 'indexes/bge/biology')
            v = store.vectors_for(['d1', 'd2'])
            self.assertEqual(v.shape, (2, 3))
            np.testing.assert_allclose(np.linalg.norm(v, axis=1), [1.0, 1.0], atol=1e-6)
            with self.assertRaises(KeyError):
                store.vectors_for(['missing'])
            # 损坏 parents 必须报错
            parents = np.load(root / 'indexes/bge/biology/parents.npy')
            np.save(root / 'indexes/bge/biology/parents.npy', parents[::-1].copy())
            with self.assertRaises(ValueError):
                H.DocVectorStore(root / 'indexes/bge/biology')


class HistoryFeatureTest(unittest.TestCase):
    def _build(self, root, cfg, lex):
        return H.build_history_files(
            root, cfg=cfg, domains=['biology'], split='train',
            lexical_provider=lambda domain, c: lex,
            corpus_provider=lambda domain, c: (list(DOC_TEXTS), list(DOC_TEXTS.values())))

    def test_memory_answer_overlap_and_masks(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            root, cfg, queries, cands, raw, lex = build_fixture(tmp)
            self._build(root, cfg, lex)
            bundle = H.load_history_bundle(root, 'train', 'biology')
            F, M, G, GM = bundle['features'], bundle['mask'], bundle['gate'], bundle['gate_mask']
            self.assertEqual(F.shape, (5, 3, len(H.HISTORY_COLUMNS)))
            self.assertEqual(G.shape, (5, len(H.HISTORY_GATE_COLUMNS)))
            C = H.COL
            GC = H.GCOL
            reps = doc_reps(list(DOC_TEXTS))

            # --- 首轮（行 0 与行 3）：空记忆、显式无历史标记
            for i in (0, 3):
                for name in ('hist_mem_prev_max_cos', 'hist_mem_prev_wmean_cos',
                             'hist_mem_all_max_cos', 'hist_mem_all_wmean_cos',
                             'hist_mem_last_dist', 'hist_ans_last_bm25_raw',
                             'hist_qh_entity_overlap',
                             'hist_top10_overlap_bge_curr_full',
                             'hist_prev_top5_overlap_bge_lighton'):
                    self.assertFalse(M[i, :, C[name]].any(), (i, name))
                    self.assertTrue(np.isnan(F[i, :, C[name]]).all())
                self.assertTrue(M[i, :, C['hist_mem_count']].all())
                self.assertTrue(M[i, :, C['hist_mem_present']].all())
                np.testing.assert_array_equal(F[i, :, C['hist_mem_count']], 0.0)
                np.testing.assert_array_equal(F[i, :, C['hist_mem_present']], 0.0)
                self.assertTrue(M[i, :, C['hist_ans_present']].all())
                np.testing.assert_array_equal(F[i, :, C['hist_ans_present']], 0.0)
                self.assertEqual(G[i, GC['has_history']], 0.0)
                self.assertTrue(GM[i, GC['has_history']])
                self.assertFalse(GM[i, GC['qh_entity_overlap']])

            # --- 行 1（A2）：记忆来自行 0 LightOn 前五（K=3 取 3 篇）
            # 行 0 LightOn 排序 [d3,d2,d1]，倒数名次权重归一 [6/11,3/11,2/11]。
            w = np.asarray([6 / 11, 3 / 11, 2 / 11])
            prev_docs = ['d3', 'd2', 'd1']
            cands1 = ['d1', 'd4', 'd5']
            cos = np.asarray([[float(reps[c] @ reps[m]) for m in prev_docs] for c in cands1])
            exp_prev_max = cos.max(axis=1)
            exp_prev_wmean = cos @ w
            np.testing.assert_allclose(F[1, :, C['hist_mem_prev_max_cos']], exp_prev_max, atol=1e-5)
            np.testing.assert_allclose(F[1, :, C['hist_mem_prev_wmean_cos']], exp_prev_wmean, atol=1e-5)
            # 只有一轮历史时，all 权重按 0.7^1 等比例缩放，加权平均与 max 与 prev 相同。
            np.testing.assert_allclose(F[1, :, C['hist_mem_all_max_cos']], exp_prev_max, atol=1e-5)
            np.testing.assert_allclose(F[1, :, C['hist_mem_all_wmean_cos']], exp_prev_wmean, atol=1e-5)
            self.assertTrue(M[1, :, C['hist_mem_prev_max_cos']].all())
            np.testing.assert_array_equal(F[1, :, C['hist_mem_present']], 1.0)
            np.testing.assert_array_equal(F[1, :, C['hist_mem_count']], [1.0, 0.0, 0.0])
            self.assertTrue(M[1, 0, C['hist_mem_last_dist']])
            self.assertEqual(F[1, 0, C['hist_mem_last_dist']], 1.0)
            self.assertFalse(M[1, 1, C['hist_mem_last_dist']])
            self.assertFalse(M[1, 2, C['hist_mem_last_dist']])
            self.assertTrue(M[1, :, C['hist_mem_present']].all())

            # --- 行 2（A3）：两轮历史，跨轮衰减 0.7^2 与 0.7^1
            prev_docs2 = ['d1', 'd4', 'd5']  # 行 1 LightOn 前五
            all_w = {'d3': 0.49 * 6 / 11, 'd2': 0.49 * 3 / 11,
                     'd1': 0.49 * 2 / 11 + 0.7 * 6 / 11,
                     'd4': 0.7 * 3 / 11, 'd5': 0.7 * 2 / 11}
            total = sum(all_w.values())
            all_docs = list(all_w)
            cands2 = ['d2', 'd4', 'd6']
            cos_prev = np.asarray([[float(reps[c] @ reps[m]) for m in prev_docs2]
                                   for c in cands2])
            cos_all = np.asarray([[float(reps[c] @ reps[m]) for m in all_docs]
                                  for c in cands2])
            np.testing.assert_allclose(F[2, :, C['hist_mem_prev_max_cos']],
                                       cos_prev.max(axis=1), atol=1e-5)
            np.testing.assert_allclose(F[2, :, C['hist_mem_prev_wmean_cos']],
                                       cos_prev @ w, atol=1e-5)
            np.testing.assert_allclose(F[2, :, C['hist_mem_all_max_cos']],
                                       cos_all.max(axis=1), atol=1e-5)
            w_all = np.asarray([all_w[d] / total for d in all_docs])
            np.testing.assert_allclose(F[2, :, C['hist_mem_all_wmean_cos']],
                                       cos_all @ w_all, atol=1e-5)
            np.testing.assert_array_equal(F[2, :, C['hist_mem_count']], [1.0, 1.0, 0.0])
            self.assertEqual(F[2, 0, C['hist_mem_last_dist']], 2.0)  # d2 只在第一轮
            self.assertEqual(F[2, 1, C['hist_mem_last_dist']], 1.0)  # d4 在上一轮
            self.assertFalse(M[2, 2, C['hist_mem_last_dist']])
            self.assertTrue(M[2, :, C['hist_mem_count']].all())

            # --- 回答证据（行 1：上一条回答；行 2：两条回答）与稀有词覆盖
            def expected_answer(text_last, text_all, docs):
                s_last = lex.scores(text_last)
                s_all = lex.scores(text_all)
                idxs = [lex.lookup[d] for d in docs]
                r_last = s_last[idxs]
                r_all = s_all[idxs]
                z_last = H.query_wise_z(r_last)
                z_all = H.query_wise_z(r_all)
                rare_l = manual_rare_terms(text_last, lex)
                rare_a = manual_rare_terms(text_all, lex)
                cov_l = [len(rare_l & lex.doc_tokens[d]) / len(rare_l)
                         for d in docs] if rare_l else [0.0] * len(docs)
                cov_a = [len(rare_a & lex.doc_tokens[d]) / len(rare_a)
                         for d in docs] if rare_a else [0.0] * len(docs)
                return r_last, z_last, r_all, z_all, np.asarray(cov_l), np.asarray(cov_a)

            docs1 = ['d1', 'd4', 'd5']
            rl, zl, ra, za, cl, ca = expected_answer(
                'alpha beta answer Gamma.', 'alpha beta answer Gamma.', docs1)
            for name, exp in [('hist_ans_last_bm25_raw', rl), ('hist_ans_last_bm25_z', zl),
                              ('hist_ans_all_bm25_raw', ra), ('hist_ans_all_bm25_z', za),
                              ('hist_ans_last_rare_cover', cl),
                              ('hist_ans_all_rare_cover', ca)]:
                np.testing.assert_allclose(F[1, :, C[name]], exp, atol=1e-5, err_msg=name)
                self.assertTrue(M[1, :, C[name]].all())
            self.assertEqual(F[1, 0, C['hist_ans_present']], 1.0)

            docs2 = ['d2', 'd4', 'd6']
            all_ans2 = 'alpha beta answer Gamma. rare beta delta epsilon.'
            rl2, zl2, ra2, za2, cl2, ca2 = expected_answer(
                'rare beta delta epsilon.', all_ans2, docs2)
            for name, exp in [('hist_ans_last_bm25_raw', rl2), ('hist_ans_last_bm25_z', zl2),
                              ('hist_ans_all_bm25_raw', ra2), ('hist_ans_all_bm25_z', za2),
                              ('hist_ans_last_rare_cover', cl2),
                              ('hist_ans_all_rare_cover', ca2)]:
                np.testing.assert_allclose(F[2, :, C[name]], exp, atol=1e-5, err_msg=name)

            # --- 查询级重合
            # 行 1 A2：BGE current vs full 交集 9/10；BM25 当前 vs 完整历史前十
            q = queries[1]
            full_text = q['query'] + "\n\nConversation History:\n" + q['history']
            curr_top = [lex.ids[j] for j in np.argsort(-lex.scores(q['query']), kind='stable')[:10]]
            full_top = [lex.ids[j] for j in np.argsort(-lex.scores(full_text), kind='stable')[:10]]
            exp_bm25 = len(set(curr_top) & set(full_top)) / 10.0
            self.assertAlmostEqual(float(F[1, 0, C['hist_top10_overlap_bm25_curr_full']]),
                                   exp_bm25, places=6)
            self.assertAlmostEqual(float(F[1, 0, C['hist_top10_overlap_bge_curr_full']]),
                                   9.0 / 10.0, places=6)
            self.assertTrue(M[1, :, C['hist_top10_overlap_bge_curr_full']].all())
            # 行 2 A3：上一轮 BGE full 前五 vs 上一轮 LightOn 前五 [d1,d4,d5]
            self.assertAlmostEqual(float(F[2, 0, C['hist_prev_top5_overlap_bge_lighton']]),
                                   2.0 / 5.0, places=6)
            # qh 实体重合：A3 查询含 Gamma，历史回答含 Gamma -> 1.0；A2 为 0.0。
            self.assertAlmostEqual(float(F[2, 0, C['hist_qh_entity_overlap']]), 1.0, places=6)
            self.assertAlmostEqual(float(F[1, 0, C['hist_qh_entity_overlap']]), 0.0, places=6)
            self.assertTrue(M[2, 0, C['hist_qh_entity_overlap']])

            # --- 行 4 B2：有历史但只有部分问答；实体不重合
            self.assertTrue(M[4, 0, C['hist_ans_present']])
            self.assertEqual(F[4, 0, C['hist_ans_present']], 1.0)
            self.assertAlmostEqual(float(F[4, 0, C['hist_qh_entity_overlap']]), 0.0, places=6)

            # --- 门控输入与特征一致
            np.testing.assert_array_equal(G[:, GC['has_history']], [0, 1, 1, 0, 1])
            np.testing.assert_allclose(G[2, GC['qh_entity_overlap']], 1.0, atol=1e-6)
            np.testing.assert_allclose(G[1, GC['top10_overlap_bge_curr_full']], 0.9, atol=1e-6)
            np.testing.assert_allclose(G[2, GC['prev_top5_overlap_bge_lighton']], 0.4, atol=1e-6)
            self.assertFalse(GM[0, GC['prev_top5_overlap_bge_lighton']])
            self.assertTrue(GM[2, GC['prev_top5_overlap_bge_lighton']])

    def test_no_future_input_leakage_and_missing_assets(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            root, cfg, queries, cands, raw, lex = build_fixture(tmp)
            self._build(root, cfg, lex)
            bundle = H.load_history_bundle(root, 'train', 'biology')
            # 修改后续轮（A3）历史文本，此前各行（0/1）特征与门控必须逐位一致。
            q2 = copy.deepcopy(queries)
            q2[2]['history'] = 'Q: completely different?\nA: unrelated text here.'
            qpath = root / 'shared/train/biology/queries.json'
            atomic_json(qpath, q2)
            # 候选 meta 的 query_hash 需要同步（否则 loader 会按设计拒绝）。
            meta = read_json((root / 'shared/train/biology/candidates.meta.json'))
            meta['query_hash'] = query_keys_hash(q2)
            atomic_json(root / 'shared/train/biology/candidates.meta.json', meta)
            H.build_history_files(
                root, cfg=cfg, domains=['biology'], split='train',
                lexical_provider=lambda d, c: lex,
                corpus_provider=lambda d, c: (list(DOC_TEXTS), list(DOC_TEXTS.values())))
            bundle2 = H.load_history_bundle(root, 'train', 'biology')
            for i in (0, 1):
                np.testing.assert_array_equal(bundle['features'][i], bundle2['features'][i])
                np.testing.assert_array_equal(bundle['mask'][i], bundle2['mask'][i])
                np.testing.assert_array_equal(bundle['gate'][i], bundle2['gate'][i])
                np.testing.assert_array_equal(bundle['gate_mask'][i], bundle2['gate_mask'][i])
            # 行 2 因当前历史被改而改变（答案证据/实体等）
            self.assertFalse(np.array_equal(bundle['features'][2], bundle2['features'][2]))

            # 缺 LightOn 特征或 BGE 排名必须报错
            (root / 'shared/train/biology/features_lighton.npz').unlink()
            with self.assertRaises(FileNotFoundError):
                self._build(root, cfg, lex)
            root2, cfg2, q3, c3, raw3, lex3 = build_fixture(tmp / 'second')
            (root2 / 'shared/train/biology/bge_rankings.json').unlink()
            with self.assertRaises(FileNotFoundError):
                self._build(root2, cfg2, lex3)

    def test_unreliable_answer_boundary_marked_missing(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            root, cfg, queries, cands, raw, lex = build_fixture(tmp)
            # 行 1 历史缺少 A: 边界
            q2 = copy.deepcopy(queries)
            q2[1]['history'] = 'Q: What is AlphaBeta?'
            atomic_json(root / 'shared/train/biology/queries.json', q2)
            meta = read_json(root / 'shared/train/biology/candidates.meta.json')
            meta['query_hash'] = query_keys_hash(q2)
            atomic_json(root / 'shared/train/biology/candidates.meta.json', meta)
            self._build(root, cfg, lex)
            bundle = H.load_history_bundle(root, 'train', 'biology')
            F, M = bundle['features'], bundle['mask']
            C = H.COL
            for name in ('hist_ans_last_bm25_raw', 'hist_ans_last_bm25_z',
                         'hist_ans_all_bm25_raw', 'hist_ans_all_bm25_z',
                         'hist_ans_last_rare_cover', 'hist_ans_all_rare_cover'):
                self.assertFalse(M[1, :, C[name]].any(), name)
                self.assertTrue(np.isnan(F[1, :, C[name]]).all())
            # 无可靠边界显式标记 ans_present=0；记忆仍来自上一轮无监督 LightOn。
            self.assertTrue(M[1, :, C['hist_ans_present']].all())
            np.testing.assert_array_equal(F[1, :, C['hist_ans_present']], 0.0)
            self.assertTrue(M[1, :, C['hist_mem_prev_max_cos']].all())


if __name__ == '__main__':
    unittest.main()
