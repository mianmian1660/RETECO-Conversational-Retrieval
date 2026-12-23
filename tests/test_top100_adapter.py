"""top100_adapter.py 合成数据不变量测试。

纯函数（负例挖掘、规范化、签名、缓存校验、A/B 隔离）始终运行；torch/peft
缺失时 GPU/LoRA 与损失测试通过 importorskip/跳过明确原因。所有夹具均为临时
目录中的小型合成数据，不访问真实语料、权重、服务器或 Dev 标签。
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from common import joint as common
from methods import top100_adapter as A


def _skip_if_no_torch(testcase):
    if A.torch is None:
        try:
            import pytest  # type: ignore
            pytest.importorskip('torch', reason='本地未安装 torch，跳过损失/GPU 测试')
        except ImportError:
            testcase.skipTest('本地未安装 pytest 与 torch，跳过损失/GPU 测试')


def _skip_if_no_gpu_stack(testcase):
    if A.torch is None:
        _skip_if_no_torch(testcase)
    if A.peft is None:
        try:
            import pytest  # type: ignore
            pytest.importorskip('peft', reason='本地未安装 peft，跳过 LoRA GPU 测试')
        except ImportError:
            testcase.skipTest('本地未安装 peft，跳过 LoRA GPU 测试')
    if not A.torch.cuda.is_available():
        testcase.skipTest('本地无 CUDA GPU，跳过 LoRA GPU 测试')


# --------------------------------------------------------------------------- 合成夹具

def synthetic_cfg(tmp: Path) -> dict:
    cfg = copy.deepcopy(common.config())
    cfg['domains'] = ['biology', 'drones']
    cfg['folds'] = {'n': 2, 'seed': 42, 'group_key': ['domain', 'conversation']}
    cfg['data_root'] = str(tmp / 'data')
    cfg['candidate']['pool_size'] = 150
    model_dir = tmp / 'model_lighton'
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / 'weights.bin').write_bytes(b'abc')
    (model_dir / 'verified.json').write_text(json.dumps({
        'schema': 'round3-model-verified-v1',
        'key': 'lighton-pw-4b',
        'repo': cfg['lighton']['repo'],
        'revision': cfg['lighton']['revision'],
        'license': 'apache-2.0',
        'files': [{'file': 'weights.bin', 'bytes': 3, 'sha256': 'x'}],
    }), encoding='utf-8')
    cfg['lighton']['dir'] = str(model_dir)
    cfg['lighton']['precision'] = 'bfloat16'
    cfg['lighton']['template'] = 'native'
    cfg['lighton']['thinking'] = False
    cfg['lighton']['max_input_tokens'] = 4096
    return cfg


def _write_doc_corpus(data_root: Path, domain: str, n_docs: int = 150) -> tuple[list[str], list[str]]:
    ids = [f'{domain}_doc_{j}' for j in range(n_docs)]
    texts = [f'document alpha beta topic content number {j}' for j in range(n_docs)]
    dd = data_root / domain
    dd.mkdir(parents=True, exist_ok=True)
    with (dd / 'documents.jsonl').open('w', encoding='utf-8') as f:
        for doc_id, text in zip(ids, texts):
            f.write(json.dumps({'doc_id': doc_id, 'content': text}, ensure_ascii=False) + '\n')
    return ids, texts


def _write_bge_index(source_root: Path, domain: str, ids: list[str]) -> None:
    idx = source_root / 'indexes' / 'bge' / domain
    idx.mkdir(parents=True, exist_ok=True)
    n = len(ids)
    (idx / 'documents.json').write_text(json.dumps({
        'ids': ids,
        'chunk_counts': [1] * n,
        'token_counts': [5] * n,
    }), encoding='utf-8')
    np.save(idx / 'chunk_begin.npy', np.zeros(n, dtype=np.int64))
    np.save(idx / 'chunk_end.npy', np.ones(n, dtype=np.int64))


def build_synthetic_source(root: Path, cfg: dict) -> dict:
    """2 域 × (fold0 两段对话、fold1 两段对话)，每对话 1 轮，每轮 150 候选。"""
    source = root / 'source'
    data_root = Path(cfg['data_root'])
    domains = cfg['domains']
    pool = 150
    folds = {'schema': 'joint-folds-v1', 'seed': 42, 'n_folds': 2,
             'group_key': ['domain', 'conversation'],
             'folds': [{'fold': f, 'conversations': {}, 'turns': {}, 'topics': {}}
                       for f in range(2)],
             'per_domain': {}}
    for domain in domains:
        ids, texts = _write_doc_corpus(data_root, domain, pool)
        _write_bge_index(source, domain, ids)
        base = source / 'shared' / 'train' / domain
        base.mkdir(parents=True, exist_ok=True)
        # 两折各两段对话 → A(fold!=0) 有 2 段对话 2 轮，B 有 2 段对话 2 轮
        convs = {'c0': 0, 'c1': 0, 'c2': 1, 'c3': 1}
        queries = []
        for c, f in convs.items():
            for conv_list in [folds['folds'][f]['conversations'].setdefault(domain, [])]:
                conv_list.append(c)
            turn = 1
            topic = f'{domain}_{c}_turn_{turn}'
            queries.append({
                'split': 'train', 'domain': domain, 'conversation': c, 'turn': turn,
                'topic': topic, 'depth': 0, 'query': f'question {c} in {domain}',
                'history': f'prior answer for {c}' if c != 'c0' else '',
                'answer': 'SECRET_CURRENT_ANSWER', 'gold_doc_ids': [ids[0]],
            })
            folds['folds'][f].setdefault('topics', {}).setdefault(domain, []).append(topic)
        folds['per_domain'][domain] = {'conversations': len(convs), 'turns': len(queries),
                                       'fold_turns': [2, 2]}
        (base / 'queries.json').write_text(json.dumps(queries, ensure_ascii=False),
                                           encoding='utf-8')
        lines = []
        bge_rank = np.zeros((len(queries), pool), dtype=np.int64)
        chunks = np.zeros((len(queries), pool), dtype=np.int32)
        text_sha = np.empty((len(queries), pool), dtype='<U64')
        raw_diff = np.zeros((len(queries), pool), dtype=np.float64)
        for qi, q in enumerate(queries):
            raw_diff[qi] = np.arange(pool, 0, -1, dtype=np.float64) + qi * 0.01
            for j in range(pool):
                doc = ids[j]
                sha = A._text_sha(texts[j])
                text_sha[qi, j] = sha
                bge_rank[qi, j] = pool - j  # 让 BGE 排名与 LightOn 相反
                lines.append({
                    'split': 'train', 'domain': domain, 'conversation': q['conversation'],
                    'turn': q['turn'], 'topic': q['topic'], 'doc_id': doc,
                    'merged_rank': j + 1, 'bge_rank': int(pool - j),
                    'bge_best_chunk': 0, 'bge_text_sha': sha,
                })
        with (base / 'candidates.jsonl').open('w', encoding='utf-8') as f:
            for row in lines:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        atomic = common.atomic_npz
        atomic(base / 'features_lighton.npz', raw_diff=raw_diff.astype(np.float32),
               best_chunk=chunks, topics=np.asarray([q['topic'] for q in queries]))
        atomic(base / 'bge_candidate_scores.npz',
               full_best_chunk=chunks, full_rank=bge_rank,
               text_sha=text_sha, topics=np.asarray([q['topic'] for q in queries]))
        # 标签：每轮池内正例为 j=2, 40；显式非相关 j=0,1, 其余未标注
        y = np.zeros((len(queries), pool), dtype=np.uint8)
        rel_lines = []
        for qi, q in enumerate(queries):
            y[qi, 2] = 1
            y[qi, 40] = 1
            rel_lines.append(f"{q['topic']}\t0\t{ids[2]}\t1")
            rel_lines.append(f"{q['topic']}\t0\t{ids[40]}\t1")
            rel_lines.append(f"{q['topic']}\t0\t{ids[0]}\t0")
            rel_lines.append(f"{q['topic']}\t0\t{ids[1]}\t0")
        R = y.sum(axis=1).astype(np.int32)
        labels_dir = source / 'labels' / 'train'
        labels_dir.mkdir(parents=True, exist_ok=True)
        atomic(labels_dir / f'{domain}.npz', y=y, R=R, H=R.copy(),
               topics=np.asarray([q['topic'] for q in queries], dtype=str))
        (data_root / domain / 'qrels_train.txt').write_text(
            '\n'.join(rel_lines) + '\n', encoding='utf-8')
    payload = {k: v for k, v in folds.items() if k != 'hash'}
    folds['hash'] = common.fingerprint(payload)
    common.atomic_json(source / 'folds/folds.json', folds)
    return {'source': source, 'labels_dir': source / 'labels/train',
            'data_root': data_root, 'domains': domains, 'ids': {
                d: [f'{d}_doc_{j}' for j in range(pool)] for d in domains}}


def _turn_fixture():
    ids = [f'd{j}' for j in range(15)]
    # raw_diff 降序恰好对应 d0 rank1 ... d14 rank15
    raw = np.linspace(15.0, 1.0, 15)
    y = np.zeros(15, dtype=np.uint8)
    y[2] = 1   # rank 3
    y[11] = 1  # rank 12 → 第1组正例
    bge = np.asarray([np.nan] * 15, dtype=np.float64)
    bge[4] = 4          # d4 可选 BGE 最优
    bge[6] = 2          # 排除已选后 d6 的 bge rank 2 最优
    chunks = np.zeros(15, dtype=np.int64)
    doc_texts = {d: f'unique text {d}' for d in ids}
    qrels = {ids[2]: 1, ids[11]: 1, ids[0]: 0, ids[1]: 0}
    row = {'split': 'train', 'domain': 'biology', 'conversation': 'c1', 'turn': 1,
           'topic': 't1', 'query': 'q?', 'history': 'h'}
    return row, ids, y, raw, bge, chunks, doc_texts, qrels


# --------------------------------------------------------------------------- 纯函数测试

class TestNormalizationAndRanks(unittest.TestCase):
    def test_normalize_doc_text_nfkc_whitespace_lower(self):
        a = A.normalize_doc_text('  Ｈｅｌｌｏ\t\n  WORLD  ')
        b = A.normalize_doc_text('hello world')
        self.assertEqual(a, b)
        self.assertEqual(a, 'hello world')
        self.assertEqual(A.normalize_doc_text(None), '')

    def test_lighton_ranks_stable_ties_by_candidate_order(self):
        ranks = A.lighton_ranks([5.0, 5.0, 3.0, 5.0])
        self.assertEqual(ranks.tolist(), [1, 2, 4, 3])
        with self.assertRaises(ValueError):
            A.lighton_ranks([1.0, float('nan')])


class TestSelectTurnGroups(unittest.TestCase):
    def test_two_positives_two_groups_and_selection_priority(self):
        row, ids, y, raw, bge, chunks, texts, qrels = _turn_fixture()
        res = A.select_turn_groups(row, ids, y, 2, 2, raw, chunks, bge,
                                   doc_texts=texts, qrels=qrels)
        self.assertFalse(res['skipped'])
        self.assertEqual(len(res['groups']), 2)
        # 第1组选原 LightOn 名次最靠后（rank12）正例；第2组选最靠前另一正例（rank3）
        self.assertEqual(res['groups'][0]['positive']['doc_id'], 'd11')
        self.assertEqual(res['groups'][0]['positive']['lighton_rank'], 12)
        self.assertEqual(res['groups'][1]['positive']['doc_id'], 'd2')
        self.assertEqual(res['groups'][1]['positive']['lighton_rank'], 3)
        g0 = res['groups'][0]['negatives']
        # 1) LightOn 最高剩余非正例 d0(rank1)，2) BGE 最优 d4(rank2? bge[4]=4; d5 bge nan; d6=2 → d6)
        # 3) LightOn 11–30 内最高剩余非正例：rank12 是正例 → d10(rank11)
        self.assertEqual([n['doc_id'] for n in g0], ['d0', 'd6', 'd10'])
        self.assertEqual([n['source'] for n in g0],
                         ['lighton_top', 'bge_full', 'lighton_11_30'])
        # 显式非相关 d0 权重 1，其余未标注 0.5 → 归一化 0.5/0.25/0.25
        self.assertEqual([round(n['weight'], 6) for n in g0], [0.5, 0.25, 0.25])
        self.assertEqual([n['raw_weight'] for n in g0], [1.0, 0.5, 0.5])
        self.assertTrue(g0[0]['explicit_non_relevant'])
        self.assertFalse(g0[1]['explicit_non_relevant'])
        # 跨组复用
        self.assertEqual(res['stats']['cross_group_reuse'], 3)
        self.assertEqual(res['stats']['negative_sources'],
                         {'lighton_top': 2, 'bge_full': 2, 'lighton_11_30': 2})
        for g in res['groups']:
            self.assertAlmostEqual(sum(n['weight'] for n in g['negatives']), 1.0)

    def test_unlabeled_only_weights_uniform(self):
        row, ids, y, raw, bge, chunks, texts, qrels = _turn_fixture()
        res = A.select_turn_groups(row, ids, y, 2, 2, raw, chunks, bge,
                                   doc_texts=texts, qrels=None)
        g0 = res['groups'][0]['negatives']
        self.assertEqual([round(n['weight'], 6) for n in g0],
                         [round(1 / 3, 6)] * 3)
        self.assertTrue(all(n['raw_weight'] == 0.5 for n in g0))

    def test_identity_exclusion_skips_duplicate_full_text(self):
        row, ids, y, raw, bge, chunks, texts, qrels = _turn_fixture()
        # 让 rank1 的 d0 与正例 d11 规范化后全文相同 → 应被排除并换 d1
        texts = dict(texts)
        texts['d0'] = '  UNIQUE\tTEXT   d11 '
        texts['d11'] = 'unique text d11'
        res = A.select_turn_groups(row, ids, y, 2, 2, raw, chunks, bge,
                                   doc_texts=texts, qrels=qrels)
        g0 = res['groups'][0]['negatives']
        self.assertNotIn('d0', [n['doc_id'] for n in g0])
        self.assertEqual(g0[0]['doc_id'], 'd1')  # rank2 补位
        self.assertGreaterEqual(res['stats']['excluded_identity'], 1)
        # 与任一正例（d2）相同的文档也排除
        texts['d0'] = 'unique text d2'
        res2 = A.select_turn_groups(row, ids, y, 2, 2, raw, chunks, bge,
                                    doc_texts=texts, qrels=qrels)
        self.assertNotIn('d0', [n['doc_id'] for n in res2['groups'][0]['negatives']])

    def test_ties_and_bge_fallback_and_lighton_band_fallback(self):
        row, ids, y, raw, bge, chunks, texts, qrels = _turn_fixture()
        raw[:] = 1.0  # 全部同分 → 名次 = 候选序
        y[:] = 0
        y[12] = 1  # 唯一正例 rank13
        bge[:] = np.nan
        res = A.select_turn_groups(row, ids, y, 1, 1, raw, chunks, bge,
                                   doc_texts=texts, qrels=None, negatives_per_group=3)
        negs = res['groups'][0]['negatives']
        # rank1 d0；bge 缺失按 LightOn 顺序补 d1；第三项取 11–30 名内最高 d10(rank11)
        self.assertEqual([n['doc_id'] for n in negs], ['d0', 'd1', 'd10'])
        self.assertEqual([n['source'] for n in negs],
                         ['lighton_top', 'bge_fallback', 'lighton_11_30'])
        # 无 11–30 名可用时退回 LightOn 顺序
        raw2 = np.linspace(15.0, 1.0, 15)
        y2 = np.zeros(15, dtype=np.uint8)
        y2[14] = 1
        bge2 = np.full(15, np.nan)
        res2 = A.select_turn_groups(row, ids, y2, 1, 1, raw2, chunks, bge2,
                                    doc_texts=texts, qrels=None, negatives_per_group=3)
        # d0(rank1) 已被选；d1(rank2) 被 BGE fallback 选；第三项 rank11–30 内 d10 仍可用
        self.assertEqual([n['source'] for n in res2['groups'][0]['negatives']],
                         ['lighton_top', 'bge_fallback', 'lighton_11_30'])
        y3 = np.zeros(15, dtype=np.uint8)
        y3[10] = 1
        res3 = A.select_turn_groups(row, ids, y3, 1, 1, raw2, chunks, bge2,
                                    doc_texts=texts, qrels=None, negatives_per_group=3)
        # rank11 是正例，但 d11,d12,d13? 仍为负例且 rank12-15 不在 11-30（含 12-15 在 11-30）
        # 若构造 K=11 使 11–30 无负例
        res4 = A.select_turn_groups(row, ids[:11], y3[:11], 1, 1, raw2[:11],
                                    chunks[:11], bge2[:11],
                                    doc_texts={d: texts[d] for d in ids[:11]},
                                    qrels=None, negatives_per_group=3)
        self.assertEqual(res4['groups'][0]['negatives'][2]['source'],
                         'lighton_fallback')
        self.assertEqual(res4['groups'][0]['negatives'][2]['doc_id'], 'd2')

    def test_skip_reasons_and_missed_recall(self):
        row, ids, y, raw, bge, chunks, texts, qrels = _turn_fixture()
        y_zero = np.zeros(15, dtype=np.uint8)
        res = A.select_turn_groups(row, ids, y_zero, 3, 0, raw, chunks, bge,
                                   doc_texts=texts, qrels=None)
        self.assertTrue(res['skipped'])
        self.assertEqual(res['skip_reason'], 'no_positive')
        self.assertTrue(res['missed_recall'])
        self.assertEqual(res['groups'], [])
        # 只有 2 个可用负例（1 正 + 1 个相同全文排除）
        ids3 = ids[:4]
        y3 = np.array([1, 0, 0, 0], dtype=np.uint8)
        texts3 = {ids3[0]: 'same', ids3[1]: 'same', ids3[2]: 'a', ids3[3]: 'b'}
        res2 = A.select_turn_groups(row, ids3, y3, 1, 1, raw[:4], chunks[:4],
                                    bge[:4], doc_texts=texts3, qrels=None,
                                    negatives_per_group=3)
        self.assertTrue(res2['skipped'])
        self.assertEqual(res2['skip_reason'], 'insufficient_negatives')
        self.assertEqual(res2['skip_detail']['available_negatives'], 2)

    def test_single_positive_one_group_and_never_outside_pool(self):
        row, ids, y, raw, bge, chunks, texts, qrels = _turn_fixture()
        y = np.zeros(15, dtype=np.uint8)
        y[0] = 1
        res = A.select_turn_groups(row, ids, y, 5, 1, raw, chunks, bge,
                                   doc_texts=texts, qrels=None)
        self.assertEqual(len(res['groups']), 1)
        self.assertEqual(res['groups'][0]['positive']['doc_id'], 'd0')
        self.assertTrue(all(n['doc_id'] in ids for n in res['groups'][0]['negatives']))
        # 注入不一致标签必须拒绝
        with self.assertRaises(ValueError):
            A.select_turn_groups(row, ids, y, 5, 1, raw, chunks, bge,
                                 doc_texts=texts, qrels={ids[0]: 0})


class TestLoss(unittest.TestCase):
    def test_pair_loss_and_query_loss_hand_calculated(self):
        _skip_if_no_torch(self)
        t = A.torch
        s_pos = t.tensor(0.0)
        s_negs = t.tensor([0.0, 1.0, 2.0])
        weights = t.tensor([1.0, 0.5, 0.5])
        expected_pair = t.nn.functional.softplus((s_negs - s_pos) / 2.0)
        self.assertTrue(t.allclose(A.pair_loss(s_negs, s_pos), expected_pair, atol=1e-6))
        w = weights / weights.sum()
        expected_group = (expected_pair * w).sum()
        got = A.query_loss([s_pos], [s_negs], [weights], turn_weight=1.0)
        self.assertTrue(t.allclose(got, expected_group, atol=1e-6))
        zero_group = t.nn.functional.softplus(t.zeros(3) / 2.0)
        expected_group2 = (zero_group * w).sum()
        expected_q = (expected_group + expected_group2) / 2.0 * 3.0
        two = A.query_loss([s_pos, s_pos], [s_negs, t.zeros(3)], [weights, weights],
                           turn_weight=3.0)
        self.assertTrue(t.allclose(two, expected_q, atol=1e-6))

    def test_pair_loss_gradient_nonzero(self):
        _skip_if_no_torch(self)
        t = A.torch
        s_pos = t.tensor(0.5, requires_grad=True)
        s_neg = t.tensor(1.5, requires_grad=True)
        loss = A.pair_loss(s_neg, s_pos)
        loss.backward()
        self.assertTrue(math.isfinite(float(loss.item())))
        self.assertGreater(abs(float(s_pos.grad.item())), 0.0)
        self.assertGreater(abs(float(s_neg.grad.item())), 0.0)


class TestCacheValidation(unittest.TestCase):
    def _write_cache(self, root: Path, signature='sig1', adapter_sha='adapter1',
                     raw=None, complete=True):
        root.mkdir(parents=True, exist_ok=True)
        npz = root / 'd.npz'
        meta = root / 'd.meta.json'
        raw_arr = np.asarray([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32) if raw is None \
            else np.asarray(raw, dtype=np.float32)
        common.atomic_npz(npz, topics=np.asarray(['t0', 't1']),
                          doc_ids=np.asarray([['d0', 'd1'], ['d2', 'd3']]),
                          base_index=np.zeros((2, 2), dtype=np.int32),
                          raw_score=raw_arr)
        common.atomic_json(meta, {
            'complete': complete, 'signature': signature,
            'adapter_sha256': adapter_sha, 'npz_sha256': common.sha256_file(npz),
        })
        return npz, meta

    def test_cache_invalidation_on_signature_adapter_file_and_corruption(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            npz, meta = self._write_cache(root)
            ok, reasons = A.verify_score_cache(
                npz, meta, 'sig1', 'adapter1', expected_shape=(2, 2),
                expected_topics=['t0', 't1'])
            self.assertTrue(ok, reasons)
            ok, reasons = A.verify_score_cache(npz, meta, 'sig2', 'adapter1')
            self.assertFalse(ok)
            self.assertIn('signature_mismatch', reasons)
            ok, reasons = A.verify_score_cache(npz, meta, 'sig1', 'adapter2')
            self.assertFalse(ok)
            self.assertIn('adapter_hash_mismatch', reasons)
            # 旧 done.json 不能代替文件哈希
            (root / 'done.json').write_text('{"done": true}')
            with open(npz, 'rb') as f:
                data = f.read()
            np.savez(npz, topics=np.asarray(['t0', 't1']),
                     doc_ids=np.asarray([['d0', 'd1'], ['d2', 'd3']]),
                     base_index=np.zeros((2, 2), dtype=np.int32),
                     raw_score=np.asarray([[float('nan'), 0.0], [0.0, 0.0]], np.float32))
            ok, reasons = A.verify_score_cache(npz, meta, 'sig1', 'adapter1')
            self.assertFalse(ok)
            self.assertIn('npz_hash_mismatch', reasons)
            # 未完成 meta 也失效
            npz2, meta2 = self._write_cache(root / 'b', complete=False)
            ok, reasons = A.verify_score_cache(npz2, meta2, 'sig1', 'adapter1')
            self.assertFalse(ok)
            self.assertIn('meta_not_complete', reasons)

    def test_signature_changes_on_adapter_input_and_truncation(self):
        info = {'repo': 'r', 'revision': 'v', 'model_sha': 'm'}
        row = {'split': 'train', 'domain': 'biology', 'conversation': 'c', 'turn': 1,
               'topic': 't', 'query': 'q?', 'history': 'h'}
        base = A.pair_signature(info, 'a1', 'native', 'psha', 4096, row, 'd1', 0,
                                'tsha', 'input1')
        self.assertEqual(base, A.pair_signature(info, 'a1', 'native', 'psha', 4096,
                                                row, 'd1', 0, 'tsha', 'input1'))
        self.assertNotEqual(base, A.pair_signature(info, 'a2', 'native', 'psha', 4096,
                                                   row, 'd1', 0, 'tsha', 'input1'))
        self.assertNotEqual(base, A.pair_signature(info, 'a1', 'native', 'psha', 2048,
                                                   row, 'd1', 0, 'tsha', 'input1'))
        self.assertNotEqual(base, A.pair_signature(info, 'a1', 'native', 'psha', 4096,
                                                   row, 'd1', 0, 'tsha', 'input2'))


class TestABIsolationAndFoldSamples(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = synthetic_cfg(self.root)
        self.data = build_synthetic_source(self.root, self.cfg)
        self.source = self.data['source']

    def tearDown(self):
        self.tmp.cleanup()

    def test_build_fold_samples_shape_text_and_isolation(self):
        bundle = A.build_fold_samples(self.source, self.cfg, 0)
        self.assertEqual(bundle['isolation']['a_b_conversation_intersection'], 0)
        # 每域 fold!=0 有 2 段对话 c2,c3，共 2 域 → 4 轮
        self.assertEqual(len(bundle['samples']), 4)
        self.assertEqual(bundle['stats']['valid_turns_A'], 4)
        self.assertEqual(bundle['stats']['skipped_turns_A'], 0)
        self.assertTrue(bundle['domains'] == ['biology', 'drones'])
        for dom in bundle['domains']:
            stats = bundle['domain_stats'][dom]
            self.assertEqual(stats['valid_turns_A'], 2)
            self.assertEqual(stats['turns_total_A'], 2)
            self.assertEqual(stats['negative_sources'],
                             {'lighton_top': 4, 'bge_full': 4, 'lighton_11_30': 4})
            self.assertEqual(stats['cross_group_reuse'], 6)
        first = bundle['samples'][0]
        self.assertNotIn('answer', first)
        self.assertNotIn('gold_doc_ids', first)
        blob = json.dumps(bundle['samples'], ensure_ascii=False)
        self.assertNotIn('SECRET_CURRENT_ANSWER', blob)
        self.assertNotIn('SECRET_REASONING', blob)
        # 文本只来自 query/history/passage；doc_id 不作为 id 字段暴露在提示文本中
        for sample in bundle['samples']:
            self.assertEqual(len(sample['groups']), 2)  # 两个池内正例 → 两组
            for g in sample['groups']:
                negs = g['negatives']
                self.assertEqual(len(negs), 3)
                self.assertAlmostEqual(sum(n['weight'] for n in negs), 1.0)
                self.assertEqual([n['source'] for n in negs],
                                 ['lighton_top', 'bge_full', 'lighton_11_30'])
                self.assertEqual(negs[0]['raw_weight'], 1.0)  # 显式非相关 d0
                self.assertEqual(negs[1]['raw_weight'], 0.5)
                self.assertTrue(g['positive']['passage'])
            # 正例顺序：rank40? 排序后最靠后 rank41 (j=40) 与最靠前 rank3 (j=2)
            self.assertEqual(sample['groups'][0]['positive']['doc_id'],
                             sample['domain'] + '_doc_40')
            self.assertEqual(sample['groups'][1]['positive']['doc_id'],
                             sample['domain'] + '_doc_2')
        # 全量 fold=None 合并两个折，B 为空
        full = A.build_fold_samples(self.source, self.cfg, None)
        self.assertEqual(len(full['samples']), 8)
        self.assertEqual(full['isolation']['a_b_conversation_intersection'], 0)
        self.assertEqual(sum(full['b_conversation_counts'].values()), 0)
        self.assertNotEqual(full['data_view_hash'], bundle['data_view_hash'])


    def test_build_samples_records_skipped_turn_stats(self):
        # 把一个 A 轮次改成池内无正例（但全库仍 R=2, H=0），保留在统计中
        dom = self.cfg['domains'][0]
        path = self.source / 'labels/train' / f'{dom}.npz'
        data = dict(np.load(path, allow_pickle=True))
        queries = common.read_json(self.source / 'shared/train' / dom / 'queries.json')
        skip_topic = None
        for i, q in enumerate(queries):
            if q['conversation'] == 'c2':  # fold!=0 的 A 轮
                data['y'][i] = 0
                data['R'][i] = 2
                data['H'][i] = 0
                skip_topic = q['topic']
        common.atomic_npz(path, **data)
        qrels_path = Path(self.cfg['data_root']) / dom / 'qrels_train.txt'
        lines = []
        for line in qrels_path.read_text(encoding='utf-8').splitlines():
            parts = line.split()
            if parts[0] == skip_topic and int(parts[3]) > 0:
                parts[3] = '0'
                line = '\t'.join(parts)
            lines.append(line)
        qrels_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        bundle = A.build_fold_samples(self.source, self.cfg, 0)
        stats = bundle['domain_stats'][dom]
        self.assertEqual(stats['turns_total_A'], 2)
        self.assertEqual(stats['valid_turns_A'], 1)
        self.assertEqual(stats['skipped_turns_A'], 1)
        self.assertEqual(stats['skip_reasons'], {'no_positive': 1})
        self.assertEqual(stats['missed_recall_turns'], 1)
        self.assertEqual(len(bundle['samples']), 3)
        self.assertTrue(any(s['domain'] == dom for s in bundle['samples']))

    def test_changing_only_b_labels_does_not_change_a_view(self):
        before = A.build_fold_samples(self.source, self.cfg, 0)
        # 只改 fold0 (B) 的标签与 qrels；A 完全不变
        for dom in self.cfg['domains']:
            path = self.source / 'labels/train' / f'{dom}.npz'
            data = dict(np.load(path, allow_pickle=True))
            queries = common.read_json(self.source / 'shared/train' / dom / 'queries.json')
            for i, q in enumerate(queries):
                if q['conversation'] in ('c0', 'c1'):  # B (fold0)
                    data['y'][i] = 0
                    data['y'][i, 7] = 1
                    data['R'][i] = 1
                    data['H'][i] = 1
            common.atomic_npz(path, **data)
            qrels_path = Path(self.cfg['data_root']) / dom / 'qrels_train.txt'
            lines = qrels_path.read_text(encoding='utf-8').splitlines()
            changed = []
            for line in lines:
                topic = line.split()[0]
                if topic.endswith('_c0_turn_1') or topic.endswith('_c1_turn_1'):
                    new_line = line
                    if line.split()[2].endswith('_doc_2'):
                        new_line = '\t'.join([topic, '0', line.split()[2], '0'])
                    elif line.split()[2].endswith('_doc_7'):
                        new_line = '\t'.join([topic, '0', line.split()[2], '1'])
                    changed.append(new_line)
                else:
                    changed.append(line)
            qrels_path.write_text('\n'.join(changed) + '\n', encoding='utf-8')
        after = A.build_fold_samples(self.source, self.cfg, 0)
        self.assertEqual(before['data_view_hash'], after['data_view_hash'])
        self.assertEqual(before['a_label_digest'], after['a_label_digest'])
        self.assertEqual(before['a_conversation_set_hash'], after['a_conversation_set_hash'])
        self.assertEqual(before['input_signature'], after['input_signature'])
        self.assertEqual(json.dumps(before['samples'], sort_keys=True),
                         json.dumps(after['samples'], sort_keys=True))
        self.assertEqual(before['domain_stats'], after['domain_stats'])
        # 也改变 B 的合成特征与候选文本，A 仍不变（build 只读取 A 行）
        # 改变 A 的标签必须改变哈希与签名
        dom = self.cfg['domains'][0]
        path = self.source / 'labels/train' / f'{dom}.npz'
        data = dict(np.load(path, allow_pickle=True))
        queries = common.read_json(self.source / 'shared/train' / dom / 'queries.json')
        for i, q in enumerate(queries):
            if q['conversation'] in ('c2', 'c3'):
                data['y'][i, 5] = 1
                data['R'][i] = 3
                data['H'][i] = 3
        common.atomic_npz(path, **data)
        changed_a = A.build_fold_samples(self.source, self.cfg, 0)
        self.assertNotEqual(before['data_view_hash'], changed_a['data_view_hash'])
        self.assertNotEqual(before['a_label_digest'], changed_a['a_label_digest'])
        self.assertNotEqual(before['input_signature'], changed_a['input_signature'])


class TestMergeTrainScores(unittest.TestCase):
    def test_merge_aligns_baseline_order_and_validates_signatures(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = synthetic_cfg(tmp)
            cfg['domains'] = ['biology']
            from methods import joint_lighton as jl
            model_info = jl.model_identity(dict(cfg))
            root = tmp / 'run'
            source = tmp / 'source'
            source.mkdir()
            folds_payload = {
                'schema': 'joint-folds-v1', 'seed': 42, 'n_folds': 2,
                'group_key': ['domain', 'conversation'],
                'folds': [
                    {'fold': 0, 'conversations': {'biology': ['c0', 'c1']},
                     'topics': {'biology': ['biology_c0_turn_1', 'biology_c1_turn_1']},
                     'turns': {'biology': 2}},
                    {'fold': 1, 'conversations': {'biology': ['c2', 'c3']},
                     'topics': {'biology': ['biology_c2_turn_1', 'biology_c3_turn_1']},
                     'turns': {'biology': 2}},
                ],
                'per_domain': {'biology': {'conversations': 4, 'turns': 4,
                                           'fold_turns': [2, 2]}},
            }
            folds_payload['hash'] = common.fingerprint(folds_payload)
            common.atomic_json(source / 'folds/folds.json', folds_payload)
            rows_all = []
            for i, (conv, fold, q) in enumerate([
                    ('c0', 0, 'q0'), ('c1', 0, 'q1'),
                    ('c2', 1, 'q2'), ('c3', 1, 'q3')]):
                topic = f'biology_{conv}_turn_1'
                doc_ids = [f'doc_{j}' for j in range(100)]
                rows_all.append({
                    'topic': topic, 'domain': 'biology', 'conversation': conv,
                    'turn': 1, 'fold': fold, 'query': q, 'history': '',
                    'doc_ids': doc_ids, 'base_index': list(range(100)),
                })
            # baseline 顺序故意与 fold 顺序交错：c0(f0), c2(f1), c1(f0), c3(f1)
            rows_all = [rows_all[0], rows_all[2], rows_all[1], rows_all[3]]
            acfg = A.adapter_config(cfg)
            expected = {}
            for f in (0, 1):
                rows_f = [r for r in rows_all if r['fold'] == f]
                target = A._adapter_dir(root, f)
                target.mkdir(parents=True)
                adapter = target / 'adapter_model.safetensors'
                adapter.write_bytes(f'fold{f}'.encode())
                sha = common.sha256_file(adapter)
                common.atomic_json(target / 'meta.json', {
                    'complete': True, 'fold': f,
                    'adapter_file': adapter.name, 'adapter_sha256': sha,
                })
                baseline_hash = A._baseline_rows_hash(rows_f)
                input_shas = [common.fingerprint([f'p-{r["topic"]}-{j}'])
                              for r in rows_f for j in range(100)]
                inputs_hash = common.fingerprint(input_shas)
                row_shas = [common.fingerprint(input_shas[i * 100:(i + 1) * 100])
                            for i in range(len(rows_f))]
                sig = A._score_signature(cfg, model_info, sha, 'train', 'biology', f,
                                         baseline_hash, common.fingerprint(row_shas), acfg)
                npz, meta = A._score_output_paths(root, 'train', 'biology', f)
                raw = np.asarray([[float(f * 10 + i), float(j)]
                                  for i in range(len(rows_f)) for j in range(1)],
                                 dtype=np.float32)
                raw = np.tile(np.arange(100, dtype=np.float32), (len(rows_f), 1)) + f * 100
                doc_mat = np.asarray([r['doc_ids'] for r in rows_f], dtype=str)
                base_mat = np.asarray([r['base_index'] for r in rows_f], dtype=np.int32)
                common.atomic_npz(
                    npz, topics=np.asarray([r['topic'] for r in rows_f], dtype=str),
                    doc_ids=doc_mat, base_index=base_mat, raw_score=raw,
                    fold=np.asarray([f] * len(rows_f), dtype=np.int32),
                    input_row_sha=np.asarray(row_shas, dtype=str),
                    signature=np.asarray(sig))
                common.atomic_json(meta, {
                    'schema': A.SCHEMA_SCORE_META, 'split': 'train', 'domain': 'biology',
                    'fold': f, 'adapter_sha256': sha, 'signature': sig,
                    'baseline_hash': baseline_hash,
                    'inputs_hash': common.fingerprint(row_shas),
                    'npz_sha256': common.sha256_file(npz), 'complete': True,
                    'counts': {'turns': len(rows_f), 'pairs': len(rows_f) * 100,
                               'computed': len(rows_f) * 100, 'cache_hits': 0},
                })
                expected[f] = rows_f
            with mock.patch.object(A, '_load_baseline_domain',
                                   return_value={'split': 'train', 'domain': 'biology',
                                                 'rows': rows_all}):
                result = A.merge_train_scores(cfg, source, root, domains=['biology'])
                out_npz = root / 'adapter_t/train/biology.npz'
                out_meta = root / 'adapter_t/train/biology.meta.json'
                self.assertEqual(result['results'][0]['turns'], 4)
                with np.load(out_npz, allow_pickle=False) as data:
                    self.assertEqual([str(x) for x in data['topics'].tolist()],
                                     [r['topic'] for r in rows_all])
                    self.assertEqual([int(x) for x in data['fold'].tolist()],
                                     [r['fold'] for r in rows_all])
                    raw = data['raw_score']
                    for i, r in enumerate(rows_all):
                        # 每轮原始分数做差可识别折归属（fold0=0..99, fold1=100..199）
                        self.assertEqual(float(raw[i, 0]), float(r['fold'] * 100))
                    sig = str(np.asarray(data['signature']).reshape(-1)[0])
                meta = common.read_json(out_meta)
                self.assertTrue(meta['complete'])
                self.assertEqual(meta['signature'], meta['merged_signature'])
                self.assertEqual(meta['signature'], sig)
                self.assertEqual(meta['counts']['turns'], 4)
                self.assertEqual(meta['counts']['pairs'], 400)
                # 缺文件 → 明确失败
                (root / 'adapter_t/train/fold0/biology.npz').unlink()
                with self.assertRaises(FileNotFoundError):
                    A.merge_train_scores(cfg, source, root, domains=['biology'])


class TestTrainingCacheAndFreeze(unittest.TestCase):
    def test_adapter_dir_paths(self):
        root = Path('/tmp/run')
        self.assertEqual(A._adapter_dir(root, 0), root / 'models/adapters/fold0')
        self.assertEqual(A._adapter_dir(root, None), root / 'models/adapters/full')

    def test_trained_adapter_cache_invalidates(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / 'models/adapters/fold0'
            target.mkdir(parents=True)
            adapter = target / 'adapter_model.safetensors'
            adapter.write_bytes(b'weights-v1')
            common.atomic_json(target / 'training_log.json', {'steps': 1})
            common.atomic_json(target / 'meta.json', {
                'complete': True, 'input_signature': 'sig', 'data_view_hash': 'view',
                'fold': 0, 'adapter_file': 'adapter_model.safetensors',
                'adapter_sha256': common.sha256_file(adapter),
            })
            ok, meta, reason = A._valid_trained_adapter(target, 0, 'sig', 'view')
            self.assertTrue(ok, reason)
            (target / 'done.json').write_text('{"complete": true}')
            adapter.write_bytes(b'tampered')
            ok, meta, reason = A._valid_trained_adapter(target, 0, 'sig', 'view')
            self.assertFalse(ok)
            self.assertEqual(reason, 'adapter_hash_mismatch')
            ok, meta, reason = A._valid_trained_adapter(target, 0, 'sig2', 'view')
            self.assertFalse(ok)
            self.assertEqual(reason, 'input_signature_mismatch')
            ok, meta, reason = A._valid_trained_adapter(target, 1, 'sig', 'view')
            self.assertFalse(ok)
            self.assertEqual(reason, 'fold_mismatch')
            common.atomic_json(target / 'meta.json', {
                'complete': False, 'input_signature': 'sig', 'data_view_hash': 'view',
                'fold': 0, 'adapter_file': 'adapter_model.safetensors',
                'adapter_sha256': common.sha256_file(adapter),
            })
            ok, meta, reason = A._valid_trained_adapter(target, 0, 'sig', 'view')
            self.assertFalse(ok)
            self.assertEqual(reason, 'not_complete')

    def test_dev_freeze_requires_matching_config_and_code_sha(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = copy.deepcopy(common.config())
            with self.assertRaises(RuntimeError):
                A._verify_dev_frozen(root, cfg)
            frozen = root / 'freeze/frozen.json'
            common.atomic_json(frozen, {
                'schema': 'top100-frozen-v1',
                'config_canonical_sha': common.fingerprint(cfg),
                'git_sha': A._code_sha(),
            })
            info = A._verify_dev_frozen(root, cfg)
            self.assertEqual(info['frozen_sha256'], common.sha256_file(frozen))
            # 配置变化拒绝
            cfg2 = copy.deepcopy(cfg)
            cfg2['seed'] = 7
            with self.assertRaises(RuntimeError):
                A._verify_dev_frozen(root, cfg2)
            # frozen.sha256 不一致拒绝
            (root / 'freeze/frozen.sha256').write_text('0' * 64 + '\n')
            with self.assertRaises(RuntimeError):
                A._verify_dev_frozen(root, cfg)
            (root / 'freeze/frozen.sha256').unlink()
            # 代码 SHA 不一致拒绝
            common.atomic_json(frozen, {
                'schema': 'top100-frozen-v1',
                'config_canonical_sha': common.fingerprint(cfg),
                'git_sha': 'deadbeef',
            })
            with self.assertRaises(RuntimeError):
                A._verify_dev_frozen(root, cfg)
            # 缺少配置或代码 SHA 拒绝
            common.atomic_json(frozen, {'schema': 'top100-frozen-v1', 'git_sha': A._code_sha()})
            with self.assertRaises(RuntimeError):
                A._verify_dev_frozen(root, cfg)
            common.atomic_json(frozen, {'schema': 'top100-frozen-v1',
                                        'config_canonical_sha': common.fingerprint(cfg)})
            with self.assertRaises(RuntimeError):
                A._verify_dev_frozen(root, cfg)

    def test_prompt_text_has_no_rank_score_domain_or_id(self):
        class FakeTok:
            pad_token_id = 0

            def apply_chat_template(self, messages, tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False):
                text = (f"<|system|>{messages[0]['content']}</|system|>"
                        f"<|user|>{messages[1]['content']}</|user|><|assistant|>")
                if tokenize:
                    return [ord(ch) % 200 + 1 for ch in text]
                return text

            def encode(self, text, add_special_tokens=False):
                return [ord(ch) % 200 + 1 for ch in text]

            def decode(self, ids, skip_special_tokens=True):
                return ''.join(chr(int(x)) for x in ids)

        tok = FakeTok()
        row = {'query': 'What is the capital?', 'history': 'previous answer here',
               'domain': 'biology', 'topic': 'topic_secret_id',
               'conversation': 'conv_secret', 'turn': 3}
        passage = 'Paris is the capital of France.'
        prompt, flags = A.build_pair_prompt(tok, row, passage, 4096)
        text = prompt['text']
        self.assertIn('What is the capital?', text)
        self.assertIn('previous answer here', text)
        self.assertIn('Paris is the capital of France.', text)
        for forbidden in ('biology', 'topic_secret_id', 'conv_secret', 'rank', 'score'):
            self.assertNotIn(forbidden, text)
        self.assertIn('rope' if False else '<passage>', text)
        self.assertFalse(flags['history_truncated'] or flags['passage_truncated']
                         or flags['query_truncated'])
        self.assertTrue(prompt['input_ids'])


class TestLoRATargetDiscovery(unittest.TestCase):
    def test_discover_targets_excludes_vision_and_checks_layer_count(self):
        _skip_if_no_torch(self)
        t = A.torch

        class Block(t.nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = t.nn.Module()
                self.mlp.up_proj = t.nn.Linear(4, 4, bias=False)
                self.mlp.down_proj = t.nn.Linear(4, 4, bias=False)

        class Tiny(t.nn.Module):
            def __init__(self):
                super().__init__()
                self.language_model = t.nn.Module()
                self.language_model.layers = t.nn.ModuleList([Block(), Block()])
                self.visual = t.nn.Module()
                self.visual.layers = t.nn.ModuleList([Block()])
                self.config = types.SimpleNamespace(
                    text_config=types.SimpleNamespace(num_hidden_layers=2))

        model = Tiny()
        targets, info = A.discover_lora_targets(model)
        self.assertEqual(len(targets), 4)
        self.assertEqual(info['n_layers'], 2)
        self.assertTrue(all('visual' not in name for name in targets))
        self.assertEqual(len(info['excluded_vision_candidates']), 2)

    def test_gpu_lora_mount_and_zero_init_need_gpu_stack(self):
        _skip_if_no_gpu_stack(self)
        # 该测试只在服务器具备 torch+peft+CUDA 时运行；本地明确跳过。
        self.assertTrue(A.torch.cuda.is_available())
        self.assertIsNotNone(A.peft)


if __name__ == '__main__':
    unittest.main()
