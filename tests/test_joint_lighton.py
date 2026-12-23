"""joint_lighton.py 合成不变量测试（无需 GPU/真实权重）。

覆盖：特征公式、签名敏感性、分片稳定性、BGE 分块原文回取（短文/多块/
缺块/坏边界）、候选表校验与换序还原、缓存断点续跑、两卡分片合并、
旧协议缓存拒绝、标签边界/非有限失败不产生伪交付。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from common import joint as common
from methods import joint_lighton as jl


def word_tokenizer():
    class WordTokenizer:
        def encode(self, text, add_special_tokens=False):
            out = []
            for word in str(text).split():
                if word.startswith('w') and word[1:].isdigit():
                    out.append(int(word[1:]))
                else:
                    out.append(100 + sum(map(ord, word)) % 500)
            return out

        def decode(self, tokens, skip_special_tokens=True):
            return ' '.join(f'w{int(t)}' if int(t) < 100 else f't{int(t)}'
                            for t in tokens)

    return WordTokenizer()


def _fake_model_dir(root: Path):
    model_dir = root / 'model_lighton'
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / 'weights.bin').write_bytes(b'abc')
    record = {
        'schema': 'round3-model-verified-v1',
        'key': 'lighton-pw-4b',
        'repo': 'lightonai/LightOn-rerank-PW-4B',
        'revision': '8f0e0c2d506734bf61ff67ab3c4553efebddba39',
        'license': 'apache-2.0',
        'files': [{'file': 'weights.bin', 'bytes': 3, 'sha256': 'x'}],
    }
    (model_dir / 'verified.json').write_text(json.dumps(record), encoding='utf-8')
    return model_dir


class FakeScorer:
    """不使用 torch 的确定性打分桩；接口与 LightOnScorer 对齐。"""

    def __init__(self, max_tokens=4096, template='native', fail=None):
        self.batch_size = 8
        self.max_tokens = int(max_tokens)
        self.template = template
        self.oom_events = []
        self.batch_fallback = False
        self.consistency = None
        self.calls = 0
        self.prompts_seen = []
        self.fail = fail

    def build_pair_prompt(self, query_row, passage):
        history = str(query_row.get('history', '') or '')
        text = (f"SYSTEM|<conversation_history>\n{history}\n</conversation_history>|"
                f"<current_question>\n{query_row['query']}\n</current_question>|"
                f"<passage>\n{passage}\n</passage>")
        flags = {'history_truncated': False, 'passage_truncated': False,
                 'query_truncated': False, 'max_input_tokens': self.max_tokens,
                 'untruncated_tokens': len(text)}
        if len(text) > self.max_tokens:
            if history:
                # 去掉历史后仍可能超限：标记并缩短
                text2 = (f"SYSTEM|<current_question>\n{query_row['query']}\n"
                         f"</current_question>|<passage>\n{passage}\n</passage>")
                flags['history_truncated'] = True
                text = text2
            if len(text) > self.max_tokens:
                text = text[:self.max_tokens]
                flags['passage_truncated'] = True
        ids = [ord(ch) % 211 + 1 for ch in text][:self.max_tokens]
        prompt = {'text': text, 'input_ids': ids, 'messages': [],
                  'thinking': False, 'template': self.template,
                  'prompt_sha': jl.prompt_sha_for(self.template)}
        return prompt, flags

    def consistency_check(self, prompts):
        self.consistency = {'checked': len(prompts), 'max_abs_diff': 0.0,
                            'atol': 0.25, 'within_tolerance': True,
                            'same_sign': True}
        return self.consistency

    def score_prompts(self, prompts):
        if self.fail == 'boundary':
            raise ValueError('答案起点标签 token 边界无法验证')
        if self.fail == 'nan':
            return [float('nan') for _ in prompts], {}
        self.calls += len(prompts)
        self.prompts_seen.extend(p['text'] for p in prompts)
        values = []
        for prompt in prompts:
            total = sum(ord(ch) for ch in prompt['text'])
            # 负值也允许，验证后续排序/z 分不假设非负
            values.append(float((total % 997) - 500) / 37.0)
        return values, {'yes_tokens': [1], 'no_tokens': [2]}

    def peak_gpu_gb(self):
        return 0.0


class Fixture:
    """在临时目录构造一个可运行的合成运行根与配置。"""

    def __init__(self, tmp: Path, n_queries=2, k=3, max_tokens=4096):
        tmp.mkdir(parents=True, exist_ok=True)
        self.root = tmp / 'root'
        self.data = tmp / 'data'
        self.cfg_path = tmp / 'config.json'
        self.cfg = json.loads((REPO / 'configs/joint_ranking.json').read_text(encoding='utf-8'))
        self.cfg['domains'] = ['biology']
        self.cfg['data_root'] = str(self.data)
        self.cfg['candidate']['pool_size'] = int(k)
        self.cfg['lighton']['dir'] = str(_fake_model_dir(tmp))
        self.cfg['lighton']['max_input_tokens'] = int(max_tokens)
        self.cfg_path.write_text(json.dumps(self.cfg, ensure_ascii=False), encoding='utf-8')
        self.domain = 'biology'
        self.split = 'train'
        self.n_queries = n_queries
        self.k = k
        self.docs = []
        self._write_data()
        self._write_index()
        self._write_queries_and_candidates()

    def _write_data(self):
        domain_dir = self.data / self.domain
        domain_dir.mkdir(parents=True, exist_ok=True)
        # 偶数索引文档 1 块（短文直接正文），奇数索引 2 块（回取边界）
        for idx in range(8):
            content = ' '.join(f'w{idx * 10 + j}' for j in range(4 + idx % 3))
            self.docs.append({'doc_id': f'doc{idx}', 'content': content})
        with (domain_dir / 'documents.jsonl').open('w', encoding='utf-8') as f:
            for row in self.docs:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')

    def _write_index(self):
        index_dir = self.root / 'indexes' / 'bge' / self.domain
        index_dir.mkdir(parents=True, exist_ok=True)
        ids = [d['doc_id'] for d in self.docs]
        counts, begins, ends, token_counts = [], [], [], []
        for idx, doc in enumerate(self.docs):
            words = doc['content'].split()
            token_counts.append(len(words))
            if idx % 2 == 0:
                counts.append(1)
                begins.append(0)
                ends.append(len(words))
            else:
                counts.append(2)
                cut = max(2, len(words) // 2 + 1)
                begins.extend([0, max(0, cut - 1)])
                ends.extend([min(len(words), cut + 1), len(words)])
        (index_dir / 'documents.json').write_text(json.dumps({
            'schema': 'joint-bge-index-v1',
            'ids': ids,
            'chunk_counts': counts,
            'token_counts': token_counts,
            'model_repo': self.cfg['bge']['repo'],
            'model_revision': self.cfg['bge']['revision'],
            'chunk_tokens': 512,
            'overlap': 128,
        }, ensure_ascii=False), encoding='utf-8')
        np.save(index_dir / 'chunk_begin.npy', np.asarray(begins, dtype=np.int32))
        np.save(index_dir / 'chunk_end.npy', np.asarray(ends, dtype=np.int32))
        parents, orders = [], []
        for idx, count in enumerate(counts):
            parents.extend([idx] * count)
            orders.extend(range(count))
        np.save(index_dir / 'parents.npy', np.asarray(parents, dtype=np.int32))
        np.save(index_dir / 'orders.npy', np.asarray(orders, dtype=np.int32))

    def _write_queries_and_candidates(self):
        queries = []
        rows = []
        self.queries = queries
        for qi in range(self.n_queries):
            history = '' if qi % 3 == 0 else f"Q: old q {qi}\nA: old answer {qi}"
            q = {
                'split': self.split, 'domain': self.domain,
                'conversation': f'conv{qi // 2}', 'turn': qi % 2 + 1,
                'topic': f'conv{qi // 2}_turn_{qi % 2 + 1}',
                'depth': qi % 2, 'query': f'query {qi} w{qi}',
                'history': history,
            }
            queries.append(q)
            chosen = [(qi * 3 + j) % len(self.docs) for j in range(self.k)]
            for j, doc_idx in enumerate(chosen):
                doc = self.docs[doc_idx]
                count = 1 if doc_idx % 2 == 0 else 2
                best_chunk = 1 if (count == 2 and j % 2 == 1) else 0
                rows.append({
                    'schema': 'joint-candidates-v1',
                    'split': self.split, 'domain': self.domain,
                    'conversation': q['conversation'], 'turn': q['turn'],
                    'topic': q['topic'], 'doc_id': doc['doc_id'],
                    'merged_rank': j + 1,
                    'bge_rank': (doc_idx + 1) if doc_idx % 4 != 3 else None,
                    'bge_score': float(10 - j),
                    'bge_best_chunk': best_chunk,
                    'bge_chunk_count': count,
                    'bge_doc_tokens': len(doc['content'].split()),
                    'rrf_rank': j + 1, 'rrf_score': 1.0 / (60 + j + 1),
                    'supplement_source': 'bge_top100',
                    'views': {},
                    'text_preview': doc['content'][:40],
                })
        self.rows = rows
        shared = self.root / 'shared' / self.split / self.domain
        shared.mkdir(parents=True, exist_ok=True)
        common.atomic_json(shared / 'queries.json', queries)
        common.atomic_jsonl(shared / 'candidates.jsonl', rows)
        docs = [[str(r['doc_id']) for r in rows if r['topic'] == q['topic']]
                for q in queries]
        common.atomic_json(shared / 'candidates.meta.json', {
            'schema': 'joint-candidates-v1',
            'split': self.split, 'domain': self.domain,
            'query_hash': common.query_keys_hash(queries),
            'candidate_hash': common.candidate_order_hash(
                [q['topic'] for q in queries], docs),
            'counts': {'queries': len(queries), 'candidates': len(rows)},
        })

    def resolver_factory(self, tokenizer=None):
        tok = tokenizer or word_tokenizer()
        return lambda reader, ids, texts: jl.ChunkTextResolver(
            reader, ids, texts, tokenizer_getter=lambda: tok)

    def scorer_factory(self, fail=None, max_tokens=None):
        def factory(cfg, batch_size, max_input_tokens, template):
            return FakeScorer(max_tokens=max_tokens or max_input_tokens,
                              template=template, fail=fail)
        return factory

    def model_info(self):
        return jl.model_identity(self.cfg)

    def features_paths(self):
        base = self.root / 'shared' / self.split / self.domain
        return (base / 'features_lighton.npz',
                base / 'features_lighton.meta.json',
                base / 'lighton_pairs.meta.json')


class FeatureTests(unittest.TestCase):
    def test_compute_features_formula_and_mask(self):
        raw = np.asarray([[2.0, 1.0, 0.0, -1.0], [5.0, 5.0, 5.0, 5.0]])
        bge = np.asarray([[1.0, np.nan, 3.0, 2.0], [2.0, 1.0, np.nan, 4.0]])
        features, mask = jl.compute_lighton_features(raw, bge)
        self.assertEqual(features.shape, (2, 4, 5))
        self.assertEqual(mask.shape, (2, 4, 5))
        self.assertEqual(features.dtype, np.float32)
        self.assertEqual(mask.dtype, bool)
        np.testing.assert_allclose(features[0, :, 0], raw[0], atol=1e-6)
        np.testing.assert_allclose(features[0, :, 1],
                                   (raw[0] - raw[0].mean()) / raw[0].std(), atol=1e-6)
        np.testing.assert_allclose(features[1, :, 1], np.zeros(4), atol=0)
        np.testing.assert_allclose(features[0, :, 2], [1.0, 2 / 3, 1 / 3, 0.0], atol=1e-6)
        np.testing.assert_allclose(features[0, :, 3], [0.0, 1.0, 2.0, 3.0], atol=1e-6)
        # row0 minus: ranks 1..4 minus bge [1, -, 3, 2] -> [0, nan, 0, 2]
        self.assertAlmostEqual(float(features[0, 0, 4]), 0.0, places=6)
        self.assertTrue(np.isnan(features[0, 1, 4]))
        self.assertAlmostEqual(float(features[0, 2, 4]), 0.0, places=6)
        self.assertAlmostEqual(float(features[0, 3, 4]), 2.0, places=6)
        # row1 同分按原顺序排名，稳定名次 1..4 minus [2,1,-,4]
        self.assertAlmostEqual(float(features[1, 0, 4]), -1.0, places=6)
        self.assertAlmostEqual(float(features[1, 1, 4]), 1.0, places=6)
        self.assertTrue(np.isnan(features[1, 2, 4]))
        self.assertAlmostEqual(float(features[1, 3, 4]), 0.0, places=6)
        expected_mask = np.ones((2, 4, 5), dtype=bool)
        expected_mask[0, 1, 4] = False
        expected_mask[1, 2, 4] = False
        np.testing.assert_array_equal(mask, expected_mask)

    def test_compute_features_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            jl.compute_lighton_features(np.asarray([[1.0, np.nan]]), np.asarray([[1.0, 2.0]]))
        with self.assertRaises(ValueError):
            jl.compute_lighton_features(np.asarray([[1.0, 2.0]]), np.asarray([1.0, 2.0]))
        with self.assertRaises(ValueError):
            jl.compute_lighton_features(np.zeros((0, 3)), np.zeros((0, 3)))

    def test_single_candidate_rank_pct(self):
        features, mask = jl.compute_lighton_features(
            np.asarray([[1.25]]), np.asarray([[3.0]]))
        self.assertEqual(float(features[0, 0, 2]), 1.0)
        self.assertEqual(float(features[0, 0, 1]), 0.0)
        self.assertAlmostEqual(float(features[0, 0, 4]), 1.0 - 3.0)
        self.assertTrue(mask.all())

    def test_pair_signature_sensitivity(self):
        info = {'repo': 'r', 'revision': 'v1', 'model_sha': 'm1'}
        row = {'split': 'train', 'domain': 'biology', 'conversation': 'c1',
               'turn': 1, 'topic': 'c1_turn_1', 'query': 'q', 'history': 'h'}
        base = jl.pair_signature(info, 'native', 'p', 4096, row, 'd1', 0, 'a' * 64)
        self.assertEqual(base, jl.pair_signature(dict(info), 'native', 'p', 4096,
                                                 dict(row), 'd1', 0, 'a' * 64))
        variants = [
            (dict(info, revision='v2'), 'native', 'p', 4096, row, 'd1', 0, 'a' * 64),
            (dict(info, model_sha='m2'), 'native', 'p', 4096, row, 'd1', 0, 'a' * 64),
            (info, 'author', 'p', 4096, row, 'd1', 0, 'a' * 64),
            (info, 'native', 'p2', 4096, row, 'd1', 0, 'a' * 64),
            (info, 'native', 'p', 2048, row, 'd1', 0, 'a' * 64),
            (info, 'native', 'p', 4096, dict(row, query='q2'), 'd1', 0, 'a' * 64),
            (info, 'native', 'p', 4096, row, 'd2', 0, 'a' * 64),
            (info, 'native', 'p', 4096, row, 'd1', 1, 'a' * 64),
            (info, 'native', 'p', 4096, row, 'd1', 0, 'b' * 64),
            (info, 'native', 'p', 4096, dict(row, topic='c2_turn_1'), 'd1', 0, 'a' * 64),
        ]
        for variant in variants:
            sig = jl.pair_signature(*variant)
            self.assertNotEqual(base, sig)

    def test_shard_spec_and_assignment(self):
        self.assertEqual(jl.parse_shard_spec('1/3'), (1, 3))
        self.assertEqual(jl.parse_shard_spec(2, 4), (2, 4))
        with self.assertRaises(ValueError):
            jl.parse_shard_spec('3/3')
        with self.assertRaises(ValueError):
            jl.parse_shard_spec('x/y')
        with self.assertRaises(ValueError):
            jl.parse_shard_spec(1)
        for n in (1, 2, 3, 5):
            for topic in [f'c{i}_turn_1' for i in range(25)]:
                hits = [s for s in range(n) if jl.shard_for('biology', topic, s, n)]
                self.assertEqual(len(hits), 1)
                self.assertEqual(hits, [s for s in range(n)
                                        if jl.shard_for('biology', topic, s, n)])
        self.assertTrue(jl.shard_for('biology', 'any', 0, 1))


class ChunkResolverTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='joint-lighton-test-'))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.index = self.tmp / 'index'
        self.index.mkdir()
        self.ids = ['doc_single', 'doc_multi']
        self.texts = ['w0 w1 w2 w3', 'w10 w11 w12 w13 w14 w15']
        (self.index / 'documents.json').write_text(json.dumps({
            'schema': 'joint-bge-index-v1',
            'ids': self.ids,
            'chunk_counts': [1, 2],
            'token_counts': [4, 6],
        }), encoding='utf-8')
        np.save(self.index / 'chunk_begin.npy', np.asarray([0, 0, 3], dtype=np.int32))
        np.save(self.index / 'chunk_end.npy', np.asarray([4, 4, 6], dtype=np.int32))
        self.tok = word_tokenizer()

    def test_short_and_long_chunk_extraction(self):
        reader = jl.BgeIndexReader(self.index)
        resolver = jl.ChunkTextResolver(reader, self.ids, self.texts,
                                        tokenizer_getter=lambda: self.tok)
        self.assertEqual(resolver.resolve('doc_single', 0),
                         ('w0 w1 w2 w3', 'full_text_single_chunk'))
        self.assertEqual(resolver.resolve('doc_multi', 0),
                         ('w10 w11 w12 w13', 'bge_chunk_boundary_decode'))
        self.assertEqual(resolver.resolve('doc_multi', 1),
                         ('w13 w14 w15', 'bge_chunk_boundary_decode'))
        with self.assertRaises(jl.MissingBestChunkError):
            resolver.resolve('doc_single', 1)
        with self.assertRaises(jl.MissingBestChunkError):
            resolver.resolve('doc_multi', 2)
        with self.assertRaises(jl.MissingBestChunkError):
            resolver.resolve('doc_multi', None)
        with self.assertRaises(jl.MissingBestChunkError):
            resolver.resolve('missing_doc', 0)

    def test_bad_boundary_and_missing_bounds_fail(self):
        reader = jl.BgeIndexReader(self.index)
        np.save(self.index / 'chunk_end.npy', np.asarray([4, 4, 99], dtype=np.int32))
        reader_bad = jl.BgeIndexReader(self.index)
        resolver = jl.ChunkTextResolver(reader_bad, self.ids, self.texts,
                                        tokenizer_getter=lambda: self.tok)
        with self.assertRaises(jl.MissingBestChunkError):
            resolver.resolve('doc_multi', 1)
        self.assertEqual(reader.meta['ids'], self.ids)
        # 缺块边界文件：构造 reader 即失败
        empty = self.tmp / 'empty_index'
        empty.mkdir()
        (empty / 'documents.json').write_text(json.dumps({
            'schema': 'joint-bge-index-v1', 'ids': self.ids,
            'chunk_counts': [1, 2]}), encoding='utf-8')
        with self.assertRaises(jl.MissingBestChunkError):
            jl.BgeIndexReader(empty)

    def test_index_corpus_order_mismatch_fails(self):
        reader = jl.BgeIndexReader(self.index)
        with self.assertRaises(ValueError):
            jl.ChunkTextResolver(reader, list(reversed(self.ids)),
                                 list(reversed(self.texts)),
                                 tokenizer_getter=lambda: self.tok)

    def test_chunk_spans_fallback(self):
        alt = self.tmp / 'alt'
        alt.mkdir()
        (alt / 'documents.json').write_text(json.dumps({
            'schema': 'joint-bge-index-v1', 'ids': self.ids,
            'chunk_counts': [1, 2]}), encoding='utf-8')
        np.save(alt / 'chunk_spans.npy',
                np.asarray([[0, 4], [0, 4], [3, 6]], dtype=np.int32))
        reader = jl.BgeIndexReader(alt)
        self.assertEqual(int(reader.chunk_begin[2]), 3)
        self.assertEqual(int(reader.chunk_end[2]), 6)


class CandidateValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='joint-lighton-test-'))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.fx = Fixture(self.tmp, n_queries=2, k=3)

    def test_reorder_candidates_restores_by_primary_key(self):
        queries = jl.load_query_table(self.fx.root, 'train', 'biology')
        cands, meta = jl.load_candidate_table(self.fx.root, 'train', 'biology',
                                              queries, self.fx.cfg)
        before = [[r['doc_id'] for r in items] for items in cands]
        # 打乱候选行顺序后按主键还原
        shared = self.fx.root / 'shared/train/biology'
        rows = common.read_jsonl(shared / 'candidates.jsonl')
        shuffled = list(reversed(rows))
        common.atomic_jsonl(shared / 'candidates.jsonl', shuffled)
        cands2, _ = jl.load_candidate_table(self.fx.root, 'train', 'biology',
                                             queries, self.fx.cfg)
        after = [[r['doc_id'] for r in items] for items in cands2]
        self.assertEqual(before, after)
        self.assertEqual([r['merged_rank'] for r in cands2[0]],
                         [1, 2, 3])

    def test_duplicate_doc_bad_rank_and_hash_mismatch_fail(self):
        shared = self.fx.root / 'shared/train/biology'
        queries = jl.load_query_table(self.fx.root, 'train', 'biology')
        rows = common.read_jsonl(shared / 'candidates.jsonl')
        # 重复 doc
        bad = [dict(r) for r in rows]
        bad[1]['doc_id'] = bad[0]['doc_id']
        common.atomic_jsonl(shared / 'candidates.jsonl', bad)
        with self.assertRaises(ValueError):
            jl.load_candidate_table(self.fx.root, 'train', 'biology', queries, self.fx.cfg)
        # 错误名次
        bad2 = [dict(r) for r in rows]
        bad2[1]['merged_rank'] = 9
        common.atomic_jsonl(shared / 'candidates.jsonl', bad2)
        with self.assertRaises(ValueError):
            jl.load_candidate_table(self.fx.root, 'train', 'biology', queries, self.fx.cfg)
        # 恢复后篡改 meta hash
        common.atomic_jsonl(shared / 'candidates.jsonl', rows)
        meta = common.read_json(shared / 'candidates.meta.json')
        meta['candidate_hash'] = '0' * 64
        common.atomic_json(shared / 'candidates.meta.json', meta)
        with self.assertRaises(jl.CacheProtocolError):
            jl.load_candidate_table(self.fx.root, 'train', 'biology', queries, self.fx.cfg)


class ProcessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='joint-lighton-test-'))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))

    def _run(self, fx, shard=0, n_shards=1, scorer_factory=None, **kwargs):
        return jl.process_domain(
            fx.root, fx.cfg, fx.cfg_path, fx.split, fx.domain, shard, n_shards,
            scorer_factory=scorer_factory or fx.scorer_factory(),
            resolver_factory=fx.resolver_factory(),
            model_info=fx.model_info(), **kwargs)

    def test_single_shard_outputs_and_resume(self):
        fx = Fixture(self.tmp, n_queries=2, k=3)
        result = self._run(fx)
        self.assertEqual(result['status'], 'merged')
        fpath, mpath, pair_meta = fx.features_paths()
        self.assertTrue(fpath.exists() and mpath.exists() and pair_meta.exists())
        with np.load(fpath, allow_pickle=False) as data:
            self.assertEqual(set(data.files), {'features', 'mask', 'raw_diff', 'best_chunk'})
            self.assertEqual(data['features'].shape, (2, 3, 5))
            self.assertEqual(data['mask'].shape, (2, 3, 5))
            self.assertEqual(data['raw_diff'].shape, (2, 3))
            self.assertEqual(data['best_chunk'].shape, (2, 3))
            self.assertTrue(np.isfinite(data['raw_diff']).all())
            self.assertTrue(np.isfinite(data['features'][..., :4]).all())
            self.assertEqual(data['best_chunk'].dtype, np.int32)
        meta = common.read_json(mpath)
        for field in ('query_hash', 'candidate_hash', 'columns', 'prompt_sha',
                      'model_sha', 'template', 'pair_signature_hash', 'cache_hits',
                      'computed_pairs', 'truncated_pairs', 'truncation_counts',
                      'failed' if False else 'failures', 'extraction',
                      'candidate_text_sha', 'legacy_round3_reuse',
                      'max_input_tokens', 'config_sha'):
            self.assertIn(field, meta)
        self.assertEqual(meta['columns'], jl.COLUMNS)
        self.assertEqual(meta['computed_pairs'], 6)
        self.assertEqual(meta['cache_hits'], 0)
        self.assertEqual(meta['total_pairs'], 6)
        self.assertEqual(meta['failures'], 0)
        self.assertEqual(meta['legacy_round3_reuse']['hits'], 0)
        self.assertEqual(meta['extraction']['full_text_single_chunk'] +
                         meta['extraction']['bge_chunk_boundary_decode'], 6)
        # bge_rank 缺失的列在 mask 中为 False
        with np.load(fpath, allow_pickle=False) as data:
            mask = data['mask']
            queries = common.read_json(fx.root / 'shared/train/biology/queries.json')
            rows = common.read_jsonl(fx.root / 'shared/train/biology/candidates.jsonl')
            for qi, q in enumerate(queries):
                items = sorted([r for r in rows if r['topic'] == q['topic']],
                               key=lambda r: r['merged_rank'])
                for j, r in enumerate(items):
                    if r['bge_rank'] is None:
                        self.assertFalse(mask[qi, j, 4])
                        self.assertTrue(np.isnan(data['features'][qi, j, 4]))
                    else:
                        self.assertTrue(mask[qi, j, 4])
        # 第二次运行必须直接跳过，不构造打分器
        result2 = self._run(fx, scorer_factory=lambda *a, **k: (_ for _ in ()).throw(
            AssertionError('resume 不应加载 scorer')))
        self.assertEqual(result2['status'], 'resumed')

    def test_expected_raw_scores_match_fake_scorer(self):
        fx = Fixture(self.tmp, n_queries=2, k=3)
        result = self._run(fx)
        self.assertEqual(result['status'], 'merged')
        # 独立重算每篇期望分
        queries = jl.load_query_table(fx.root, 'train', 'biology')
        cands, _ = jl.load_candidate_table(fx.root, 'train', 'biology',
                                            queries, fx.cfg)
        reader = jl.BgeIndexReader(fx.root / 'indexes/bge/biology')
        ids, texts = common.corpus('biology', fx.cfg)
        resolver = jl.ChunkTextResolver(reader, ids, texts,
                                        tokenizer_getter=word_tokenizer)
        scorer = FakeScorer(max_tokens=fx.cfg['lighton']['max_input_tokens'])
        expected = np.zeros((len(queries), 3), dtype=np.float64)
        for i, (q, items) in enumerate(zip(queries, cands)):
            for j, cand in enumerate(items):
                passage, _ = resolver.resolve(cand['doc_id'], cand['bge_best_chunk'])
                prompt, _flags = scorer.build_pair_prompt(q, passage)
                expected[i, j] = scorer.score_prompts([prompt])[0][0]
        with np.load(fx.features_paths()[0], allow_pickle=False) as data:
            np.testing.assert_allclose(data['raw_diff'], expected, atol=1e-5)

    def test_sharding_parallel_merge_matches_single(self):
        fx_single = Fixture(self.tmp / 'single', n_queries=4, k=2)
        self.assertEqual(self._run(fx_single)['status'], 'merged')
        fx = Fixture(self.tmp / 'sharded', n_queries=4, k=2)
        r0 = self._run(fx, shard=0, n_shards=2)
        self.assertIn(r0['status'], ('shard_complete', 'merged'))
        if r0['status'] == 'shard_complete':
            self.assertFalse(fx.features_paths()[0].exists())
        r1 = self._run(fx, shard=1, n_shards=2)
        self.assertIn(r1['status'], ('merged', 'shard_complete'))
        if not fx.features_paths()[0].exists():
            r0b = self._run(fx, shard=0, n_shards=2,
                            scorer_factory=lambda *a, **k: (_ for _ in ()).throw(
                                AssertionError('不应重新打分')))
            self.assertIn(r0b['status'], ('merged', 'shard_complete'))
        self.assertTrue(fx.features_paths()[0].exists())
        with np.load(fx_single.features_paths()[0], allow_pickle=False) as a, \
                np.load(fx.features_paths()[0], allow_pickle=False) as b:
            np.testing.assert_allclose(a['raw_diff'], b['raw_diff'], atol=1e-6)
            np.testing.assert_array_equal(a['best_chunk'], b['best_chunk'])
            np.testing.assert_allclose(a['features'], b['features'], equal_nan=True, atol=1e-6)
            np.testing.assert_array_equal(a['mask'], b['mask'])
        # 两个分片 queries_done 互斥且覆盖全部话题
        seen = []
        for shard in range(2):
            npz, meta_path = jl._shard_paths(fx.root, 'train', 'biology', shard, 2)
            meta = common.read_json(meta_path)
            self.assertTrue(meta['complete'])
            seen.extend(meta['queries_done'])
        queries = common.read_json(fx.root / 'shared/train/biology/queries.json')
        self.assertEqual(sorted(seen), sorted(q['topic'] for q in queries))

    def test_merge_only_after_partial_shards(self):
        fx = Fixture(self.tmp, n_queries=4, k=2)
        self._run(fx, shard=0, n_shards=2)
        self._run(fx, shard=1, n_shards=2)
        # 保留分片，删除最终缓存与特征后由 merge 重建
        fpath, mpath, pair_meta = fx.features_paths()
        fpath.unlink(); mpath.unlink(); pair_meta.unlink()
        cnpz, cmeta = jl._final_cache_paths(fx.root, 'train', 'biology')
        if cnpz.exists():
            cnpz.unlink()
        if cmeta.exists():
            cmeta.unlink()
        out = jl.merge_only(fx.root, fx.cfg, fx.cfg_path, 'train', 'biology', 2)
        self.assertEqual(out['status'], 'merged')
        self.assertTrue(fpath.exists())
        self.assertEqual(common.read_json(mpath)['computed_pairs'], 8)

    def test_truncation_flags_recorded(self):
        fx = Fixture(self.tmp, n_queries=4, k=2, max_tokens=40)
        result = self._run(fx)
        self.assertEqual(result['status'], 'merged')
        meta = common.read_json(fx.features_paths()[1])
        self.assertGreater(meta['truncated_pairs'], 0)
        self.assertGreaterEqual(meta['truncation_counts']['history'] +
                                meta['truncation_counts']['passage'] +
                                meta['truncation_counts']['query'], 1)

    def test_missing_best_chunk_fails_without_outputs(self):
        fx = Fixture(self.tmp, n_queries=2, k=3)
        shared = fx.root / 'shared/train/biology'
        rows = common.read_jsonl(shared / 'candidates.jsonl')
        rows[0]['bge_best_chunk'] = 99
        common.atomic_jsonl(shared / 'candidates.jsonl', rows)
        # 更新 meta hash 保持候选表本身合法
        queries = common.read_json(shared / 'queries.json')
        docs = [[str(r['doc_id']) for r in sorted(
            [x for x in rows if x['topic'] == q['topic']],
            key=lambda r: r['merged_rank'])] for q in queries]
        meta = common.read_json(shared / 'candidates.meta.json')
        meta['candidate_hash'] = common.candidate_order_hash(
            [q['topic'] for q in queries], docs)
        common.atomic_json(shared / 'candidates.meta.json', meta)
        with self.assertRaises(jl.MissingBestChunkError):
            self._run(fx)
        self.assertFalse(fx.features_paths()[0].exists())

    def test_label_boundary_and_nan_fail_and_no_features(self):
        for mode in ('boundary', 'nan'):
            tmp = self.tmp / mode
            fx = Fixture(tmp, n_queries=2, k=2)
            with self.assertRaises(RuntimeError):
                self._run(fx, scorer_factory=fx.scorer_factory(fail=mode))
            self.assertFalse(fx.features_paths()[0].exists())

    def test_stale_shard_cache_fails(self):
        fx = Fixture(self.tmp, n_queries=4, k=2)
        self._run(fx, shard=0, n_shards=2)
        _, meta_path = jl._shard_paths(fx.root, 'train', 'biology', 0, 2)
        meta = common.read_json(meta_path)
        meta['model_revision'] = 'old-revision'
        common.atomic_json(meta_path, meta)
        with self.assertRaises(jl.CacheProtocolError):
            self._run(fx, shard=0, n_shards=2)

    def test_stale_features_and_corrupt_entries_fail(self):
        fx = Fixture(self.tmp, n_queries=2, k=2)
        self._run(fx)
        _, mpath, _ = fx.features_paths()
        meta = common.read_json(mpath)
        meta['template'] = 'author'
        common.atomic_json(mpath, meta)
        with self.assertRaises(jl.CacheProtocolError):
            self._run(fx)
        # 损坏签名的缓存条目
        info = fx.model_info()
        queries = jl.load_query_table(fx.root, 'train', 'biology')
        qmap = {q['topic']: q for q in queries}
        entry = {
            'signature': 'bad', 'score': 1.0, 'prompt_tokens': 10, 'trunc_flags': 0,
            'prompt_input_sha': 'x', 'text_sha': 'a' * 64,
            'topic': queries[0]['topic'], 'doc_id': 'doc0', 'best_chunk': 0,
        }
        with self.assertRaises(jl.CacheProtocolError):
            jl.validate_entries({'bad': entry}, info, info['template'],
                                info['prompt_sha'], 4096, qmap)

    def test_rebuild_from_final_cache_without_scorer(self):
        fx = Fixture(self.tmp, n_queries=2, k=2)
        self._run(fx)
        fpath, mpath, pair_meta = fx.features_paths()
        fpath.unlink(); mpath.unlink(); pair_meta.unlink()
        # 最终缓存仍完整；重建特征不得调用打分器
        out = jl.process_domain(
            fx.root, fx.cfg, fx.cfg_path, fx.split, fx.domain, 0, 1,
            scorer_factory=lambda *a, **k: (_ for _ in ()).throw(
                AssertionError('重建缓存不应加载 scorer')),
            resolver_factory=fx.resolver_factory(), model_info=fx.model_info())
        self.assertEqual(out['status'], 'rebuilt')
        self.assertTrue(fpath.exists())
        self.assertEqual(common.read_json(mpath)['total_pairs'], 4)


if __name__ == '__main__':
    unittest.main()
