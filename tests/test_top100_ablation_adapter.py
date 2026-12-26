"""top100_ablation_adapter.py 合成数据不变量测试。

所有夹具均为临时目录中的小型合成数据，不访问真实语料、权重、服务器或 Dev 标签；
不放松旧 `top100_adapter.adapter_config`。torch/peft 缺失时 GPU 训练/打分路径跳过，
纯函数采样、A 标签视图、A/B 隔离、签名、合并与 hard-42 复核仍完整运行。
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from common import joint as common  # noqa: E402
from methods import top100_adapter as TA  # noqa: E402
from methods import top100_ablation_adapter as AA  # noqa: E402


def _skip_if_no_torch(testcase):
    if TA.torch is None:
        try:
            import pytest  # type: ignore
            pytest.importorskip('torch', reason='本地未安装 torch，跳过 GPU 训练/打分')
        except ImportError:
            testcase.skipTest('本地未安装 torch，跳过 GPU 训练/打分')


# --------------------------------------------------------------------------- 合成夹具

def synthetic_cfg(tmp: Path) -> dict:
    cfg = copy.deepcopy(json.loads(
        (REPO / 'configs/top100_ablation.json').read_text(encoding='utf-8')))
    cfg.pop('_config_path', None)
    cfg['domains'] = ['biology', 'drones']
    cfg['folds'] = {'n': 2, 'seed': 42, 'group_key': ['domain', 'conversation']}
    cfg['data_root'] = str(tmp / 'data')
    cfg['candidate']['pool_size'] = 150
    cfg['negative_control_folds'] = []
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
        'ids': ids, 'chunk_counts': [1] * n, 'token_counts': [5] * n,
    }), encoding='utf-8')
    np.save(idx / 'chunk_begin.npy', np.zeros(n, dtype=np.int64))
    np.save(idx / 'chunk_end.npy', np.ones(n, dtype=np.int64))


def build_synthetic_source(root: Path, cfg: dict) -> dict:
    """2 域 × 2 折（每折 2 段对话、每对话 1 轮、150 候选），标签与 qrels 仅训练侧。"""
    source = root / 'source'
    data_root = Path(cfg['data_root'])
    domains = cfg['domains']
    pool = 150
    folds = {
        'schema': 'joint-folds-v1', 'seed': 42, 'n_folds': 2,
        'group_key': ['domain', 'conversation'],
        'folds': [{'fold': f, 'conversations': {}, 'turns': {}, 'topics': {}}
                  for f in range(2)],
        'per_domain': {},
    }
    for domain in domains:
        ids, texts = _write_doc_corpus(data_root, domain, pool)
        _write_bge_index(source, domain, ids)
        base = source / 'shared' / 'train' / domain
        base.mkdir(parents=True, exist_ok=True)
        convs = {'c0': 0, 'c1': 0, 'c2': 1, 'c3': 1}
        queries = []
        for c, f in convs.items():
            folds['folds'][f]['conversations'].setdefault(domain, []).append(c)
            turn = 1
            topic = f'{domain}_{c}_turn_{turn}'
            queries.append({
                'split': 'train', 'domain': domain, 'conversation': c, 'turn': turn,
                'topic': topic, 'depth': 0, 'query': f'question {c} in {domain}',
                'history': f'prior answer for {c}' if c != 'c0' else '',
                'answer': 'SECRET_CURRENT_ANSWER', 'gold_doc_ids': [ids[0]],
            })
            folds['folds'][f].setdefault('topics', {}).setdefault(domain, []).append(topic)
        folds['per_domain'][domain] = {
            'conversations': len(convs), 'turns': len(queries), 'fold_turns': [2, 2],
        }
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
                sha = TA._text_sha(texts[j])
                text_sha[qi, j] = sha
                bge_rank[qi, j] = pool - j
                lines.append({
                    'split': 'train', 'domain': domain,
                    'conversation': q['conversation'], 'turn': q['turn'],
                    'topic': q['topic'], 'doc_id': doc, 'merged_rank': j + 1,
                    'bge_rank': int(pool - j), 'bge_best_chunk': 0,
                    'bge_text_sha': sha,
                })
        with (base / 'candidates.jsonl').open('w', encoding='utf-8') as f:
            for row in lines:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        common.atomic_npz(
            base / 'features_lighton.npz', raw_diff=raw_diff.astype(np.float32),
            best_chunk=chunks, topics=np.asarray([q['topic'] for q in queries]))
        common.atomic_npz(
            base / 'bge_candidate_scores.npz', full_best_chunk=chunks,
            full_rank=bge_rank, text_sha=text_sha,
            topics=np.asarray([q['topic'] for q in queries]))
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
        common.atomic_npz(labels_dir / f'{domain}.npz', y=y, R=R, H=R.copy(),
                          topics=np.asarray([q['topic'] for q in queries], dtype=str))
        (data_root / domain / 'qrels_train.txt').write_text(
            '\n'.join(rel_lines) + '\n', encoding='utf-8')
    payload = {k: v for k, v in folds.items() if k != 'hash'}
    folds['hash'] = common.fingerprint(payload)
    common.atomic_json(source / 'folds/folds.json', folds)
    return {
        'source': source,
        'labels_dir': source / 'labels/train',
        'data_root': data_root,
        'domains': domains,
        'ids': {d: [f'{d}_doc_{j}' for j in range(pool)] for d in domains},
    }


def _turn_fixture():
    ids = [f'd{j}' for j in range(15)]
    raw = np.linspace(15.0, 1.0, 15)
    y = np.zeros(15, dtype=np.uint8)
    y[2] = 1
    y[11] = 1
    bge = np.asarray([np.nan] * 15, dtype=np.float64)
    bge[4] = 4
    bge[6] = 2
    chunks = np.zeros(15, dtype=np.int64)
    doc_texts = {d: f'unique text {d}' for d in ids}
    qrels = {ids[2]: 1, ids[11]: 1, ids[0]: 0, ids[1]: 0}
    row = {'split': 'train', 'domain': 'biology', 'conversation': 'c1', 'turn': 1,
           'topic': 't1', 'query': 'q?', 'history': 'h'}
    return row, ids, y, raw, bge, chunks, doc_texts, qrels


def _call_fixture(policy, ids=None, y=None, raw=None, bge=None, chunks=None,
                  texts=None, qrels=None, **overrides):
    row, f_ids, f_y, f_raw, f_bge, f_chunks, f_texts, f_qrels = _turn_fixture()
    ids = f_ids if ids is None else ids
    y = f_y if y is None else y
    raw = f_raw if raw is None else raw
    bge = f_bge if bge is None else bge
    chunks = f_chunks if chunks is None else chunks
    texts = f_texts if texts is None else texts
    qrels = f_qrels if qrels is None else qrels
    kwargs = {
        'policy': policy, 'sample_seed': 42, 'fold': 0,
        'domain': 'biology', 'conversation': 'c1', 'turn': 1, 'topic': 't1',
    }
    kwargs.update(overrides)
    return AA.select_turn_groups_policy(
        row, ids, y, int(y.sum()), int(y.sum()), raw, chunks, bge, texts,
        qrels=qrels, **kwargs)


# --------------------------------------------------------------------------- RNG 与策略

class TestSamplingRNG(unittest.TestCase):
    def test_seed_contract_exact_compact_json_big_endian(self):
        key = AA.sampling_key('random', 43, 2, 'biology', 'conv-1', 3, 'topic-α', 0)
        self.assertEqual(key, ['random', 43, 2, 'biology', 'conv-1', 3, 'topic-α', 0])
        payload = json.dumps(
            ['random', 43, 2, 'biology', 'conv-1', 3, 'topic-α', 0],
            ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        expected = int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big')
        self.assertEqual(AA.sampling_seed_u64(key), expected)
        rng = AA.sampling_rng('random', 43, 2, 'biology', 'conv-1', 3, 'topic-α', 0)
        exp = np.random.default_rng(expected)
        self.assertEqual(rng.permutation(20).tolist(), exp.permutation(20).tolist())

    def test_changes_any_component_changes_seed(self):
        base = AA.sampling_key('random', 42, 0, 'biology', 'c1', 1, 't1', 0)
        base_seed = AA.sampling_seed_u64(base)
        variants = [
            AA.sampling_key('band', 42, 0, 'biology', 'c1', 1, 't1', 0),
            AA.sampling_key('random', 43, 0, 'biology', 'c1', 1, 't1', 0),
            AA.sampling_key('random', 42, 1, 'biology', 'c1', 1, 't1', 0),
            AA.sampling_key('random', 42, 0, 'drones', 'c1', 1, 't1', 0),
            AA.sampling_key('random', 42, 0, 'biology', 'c2', 1, 't1', 0),
            AA.sampling_key('random', 42, 0, 'biology', 'c1', 2, 't1', 0),
            AA.sampling_key('random', 42, 0, 'biology', 'c1', 1, 't2', 0),
            AA.sampling_key('random', 42, 0, 'biology', 'c1', 1, 't1', 1),
        ]
        for key in variants:
            self.assertNotEqual(AA.sampling_seed_u64(key), base_seed)
            rng = np.random.default_rng(AA.sampling_seed_u64(key))
            self.assertNotEqual(rng.permutation(50).tolist(),
                                np.random.default_rng(base_seed).permutation(50).tolist())


class TestSelectPolicies(unittest.TestCase):
    def test_hard_exactly_matches_old_helper_and_audit_fields(self):
        row, ids, y, raw, bge, chunks, texts, qrels = _turn_fixture()
        old = TA.select_turn_groups(row, ids, y, 2, 2, raw, chunks, bge,
                                    doc_texts=texts, qrels=qrels)
        new = AA.select_turn_groups_policy(
            row, ids, y, 2, 2, raw, chunks, bge, texts, qrels=qrels,
            policy='hard', sample_seed=42, fold=0, domain='biology',
            conversation='c1', turn=1, topic='t1')
        self.assertEqual(new['groups'], old['groups'])
        for key, val in old['stats'].items():
            self.assertEqual(new['stats'][key], val)
        st = new['stats']
        for field in ('policy', 'sample_seed', 'negative_sources', 'eligible_negatives',
                      'negative_occurrences', 'cross_group_reuse', 'fallback_count',
                      'fallback_rate', 'distinct_negatives', 'triples',
                      'triple_candidate_indices', 'slot_sources', 'shared_groups',
                      'rng_used'):
            self.assertIn(field, st)
        self.assertEqual(st['policy'], 'hard')
        self.assertEqual(st['triples'], [['d0', 'd6', 'd10'], ['d0', 'd6', 'd10']])
        self.assertEqual(st['distinct_negatives'], 3)
        self.assertEqual(st['cross_group_reuse'], 3)
        self.assertFalse(st['rng_used'])

    def test_random_two_shared_groups_eligible_only_and_deterministic(self):
        r42 = _call_fixture('random')
        r42b = _call_fixture('random')
        r43 = _call_fixture('random', sample_seed=43)
        self.assertFalse(r42['skipped'])
        self.assertEqual(r42['groups'], r42b['groups'])
        self.assertNotEqual(r42['stats']['triples'], r43['stats']['triples'])
        eligible = set(range(15)) - {2, 11}
        for g in r42['groups']:
            ids = [n['candidate_index'] for n in g['negatives']]
            self.assertEqual(len(ids), 3)
            self.assertEqual(len(set(ids)), 3)
            self.assertTrue(set(ids).issubset(eligible))
            self.assertAlmostEqual(sum(n['weight'] for n in g['negatives']), 1.0)
        # 两组原三元组相同 → 同轮只抽一次并复用，保留重复结构
        self.assertEqual(r42['stats']['triples'][0], r42['stats']['triples'][1])
        self.assertEqual(r42['stats']['cross_group_reuse'], 3)
        self.assertEqual(r42['stats']['distinct_negatives'], 3)
        self.assertTrue(r42['stats']['shared_groups'])
        self.assertEqual(r42['stats']['sampling_blocks'], [0, 0])
        self.assertTrue(r42['stats']['rng_used'])
        self.assertEqual(r42['stats']['negative_sources'], {'random': 6})
        seed_u64 = AA.sampling_seed_u64(
            AA.sampling_key('random', 42, 0, 'biology', 'c1', 1, 't1', 0))
        expected = np.random.default_rng(seed_u64).choice(
            np.asarray(sorted(eligible), dtype=np.int64), size=3, replace=False)
        self.assertEqual(r42['stats']['triple_candidate_indices'][0],
                         [int(x) for x in expected.tolist()])

    def test_band_uses_uniform_band_and_records_fallback(self):
        # 15 候选：band=1..30 覆盖全部负例 → 无回退
        r = _call_fixture('band')
        self.assertEqual(r['stats']['fallback_count'], 0)
        self.assertEqual(r['stats']['band_available'], 13)
        self.assertEqual(r['stats']['negative_sources'], {'band': 6})
        self.assertEqual(r['stats']['sampling_blocks'], [0, 0])
        # 35 候选，前 29 个为正例 → band 仅 rank30 一个合格，每组回退 2
        ids = [f'x{j}' for j in range(35)]
        raw = np.linspace(35.0, 1.0, 35)
        y = np.zeros(35, dtype=np.uint8)
        y[:29] = 1
        bge = np.full(35, np.nan)
        chunks = np.zeros(35, dtype=np.int64)
        texts = {d: f'text {d}' for d in ids}
        r2 = AA.select_turn_groups_policy(
            {'split': 'train', 'domain': 'biology', 'conversation': 'c1', 'turn': 1,
             'topic': 't1', 'query': 'q', 'history': ''},
            ids, y, 29, 29, raw, chunks, bge, texts, qrels=None,
            policy='band', sample_seed=42, fold=0, domain='biology',
            conversation='c1', turn=1, topic='t1')
        self.assertEqual(r2['stats']['band_available'], 1)
        self.assertEqual(r2['stats']['band_fallback_count'], 4)
        self.assertEqual(r2['stats']['fallback_count'], 4)
        self.assertAlmostEqual(r2['stats']['fallback_rate'], 4 / 6)
        self.assertEqual(r2['stats']['negative_sources'],
                         {'band': 2, 'band_fallback': 4})
        for g in r2['groups']:
            srcs = [n['source'] for n in g['negatives']]
            self.assertEqual(srcs, ['band', 'band_fallback', 'band_fallback'])
            self.assertTrue(all(29 <= n['candidate_index'] <= 34
                                for n in g['negatives']))

    def test_tail_rank_range_and_fallback(self):
        # 15 候选均不在 31..150 → 全部回退
        r = _call_fixture('tail')
        self.assertEqual(r['stats']['tail_available'], 0)
        self.assertEqual(r['stats']['tail_fallback_count'], 6)
        self.assertEqual(r['stats']['negative_sources'], {'tail_fallback': 6})
        self.assertTrue(all(n['source'] == 'tail_fallback'
                            for g in r['groups'] for n in g['negatives']))
        # 32 候选：正例 rank4..31，合格负例 rank1,2,3,32 → tail 仅 1 个，回退 2/组
        ids = [f'y{j}' for j in range(32)]
        raw = np.linspace(32.0, 1.0, 32)
        y = np.zeros(32, dtype=np.uint8)
        y[3:31] = 1
        bge = np.full(32, np.nan)
        chunks = np.zeros(32, dtype=np.int64)
        texts = {d: f'text {d}' for d in ids}
        r2 = AA.select_turn_groups_policy(
            {'split': 'train', 'domain': 'biology', 'conversation': 'c1', 'turn': 1,
             'topic': 't1', 'query': 'q', 'history': ''},
            ids, y, 28, 28, raw, chunks, bge, texts, qrels=None,
            policy='tail', sample_seed=42, fold=0, domain='biology',
            conversation='c1', turn=1, topic='t1')
        self.assertEqual(r2['stats']['tail_available'], 1)
        self.assertEqual(r2['stats']['tail_fallback_count'], 4)
        self.assertEqual(r2['stats']['negative_sources'],
                         {'tail': 2, 'tail_fallback': 4})
        for g in r2['groups']:
            self.assertEqual([n['candidate_index'] for n in g['negatives']][0], 31)
            self.assertEqual([n['source'] for n in g['negatives']],
                             ['tail', 'tail_fallback', 'tail_fallback'])

    def test_no_slot_policies_lock_other_positions_and_replace_only_target(self):
        anchor = _call_fixture('hard')
        orig = [n['candidate_index'] for n in anchor['groups'][0]['negatives']]
        self.assertEqual(orig, [0, 6, 10])
        eligible = set(range(15)) - {2, 11}
        expected_slot = {'noL': 0, 'noB': 1, 'noM': 2}
        for policy, slot in expected_slot.items():
            res = _call_fixture(policy, sample_seed=42)
            self.assertFalse(res['skipped'])
            self.assertEqual(res['stats']['slot_kept_count'], 0)
            for g in res['groups']:
                got = [n['candidate_index'] for n in g['negatives']]
                self.assertEqual(len(got), 3)
                self.assertEqual(len(set(got)), 3)
                for i in range(3):
                    if i == slot:
                        self.assertNotIn(got[i], orig)
                        self.assertNotIn(got[i], {2, 11})
                        self.assertIn(got[i], eligible)
                        self.assertEqual(g['negatives'][i]['source'], policy)
                        self.assertEqual(g['negatives'][i]['replacement_status'],
                                         'replaced')
                        self.assertEqual(g['negatives'][i]['original_candidate_index'],
                                         orig[i])
                    else:
                        self.assertEqual(got[i], orig[i])
                        self.assertEqual(g['negatives'][i]['replacement_status'], 'locked')
                        self.assertNotEqual(g['negatives'][i]['source'], policy)
                self.assertAlmostEqual(
                    sum(n['weight'] for n in g['negatives']), 1.0)
            self.assertEqual(res['stats']['triples'][0], res['stats']['triples'][1])

    def test_no_slot_policy_keeps_original_slot_when_no_replacement(self):
        ids = [f's{j}' for j in range(4)]
        raw = np.linspace(4.0, 1.0, 4)
        y = np.zeros(4, dtype=np.uint8)
        y[0] = 1
        bge = np.full(4, np.nan)
        chunks = np.zeros(4, dtype=np.int64)
        texts = {d: f'text {d}' for d in ids}
        base = AA.select_turn_groups_policy(
            {'split': 'train', 'domain': 'biology', 'conversation': 'c1', 'turn': 1,
             'topic': 't1', 'query': 'q', 'history': ''},
            ids, y, 1, 1, raw, chunks, bge, texts, qrels=None,
            policy='hard', sample_seed=42, fold=0, domain='biology',
            conversation='c1', turn=1, topic='t1')
        orig = [n['candidate_index'] for n in base['groups'][0]['negatives']]
        self.assertEqual(orig, [1, 2, 3])
        for policy, slot in (('noL', 0), ('noB', 1), ('noM', 2)):
            res = AA.select_turn_groups_policy(
                {'split': 'train', 'domain': 'biology', 'conversation': 'c1',
                 'turn': 1, 'topic': 't1', 'query': 'q', 'history': ''},
                ids, y, 1, 1, raw, chunks, bge, texts, qrels=None,
                policy=policy, sample_seed=42, fold=0, domain='biology',
                conversation='c1', turn=1, topic='t1')
            self.assertEqual(len(res['groups']), 1)
            negs = res['groups'][0]['negatives']
            self.assertEqual(len(negs), 3)
            self.assertEqual([n['candidate_index'] for n in negs], orig)
            kept = negs[slot]
            self.assertEqual(kept['source'],
                             base['groups'][0]['negatives'][slot]['source'])
            self.assertEqual(kept['replacement_status'], 'kept_original')
            self.assertTrue(kept['slot_kept'])
            self.assertTrue(kept['fallback'])
            self.assertEqual(res['stats']['slot_kept_count'], 1)
            self.assertEqual(res['stats']['fallback_count'], 1)

    def test_light_and_bge_deterministic_and_fallback_order(self):
        light = _call_fixture('light')
        # 合格负例 LightOn 名次：d0 rank1, d1 rank2, d4 rank4 ...（d2/d11 为正例）
        for g in light['groups']:
            self.assertEqual([n['doc_id'] for n in g['negatives']], ['d0', 'd1', 'd3'])
            self.assertEqual([n['source'] for n in g['negatives']], ['light'] * 3)
        self.assertFalse(light['stats']['rng_used'])
        bge = _call_fixture('bge')
        for g in bge['groups']:
            self.assertEqual([n['doc_id'] for n in g['negatives']],
                             ['d6', 'd4', 'd0'])
            self.assertEqual([n['source'] for n in g['negatives']],
                             ['bge_full', 'bge_full', 'bge_lighton_fallback'])
        self.assertEqual(bge['stats']['bge_fallback_count'], 2)
        self.assertEqual(bge['stats']['fallback_count'], 2)
        # BGE 全缺失 → 全部按 LightOn 名次补
        bge_nan = np.full(15, np.nan)
        r2 = _call_fixture('bge', bge=bge_nan)
        for g in r2['groups']:
            self.assertEqual([n['doc_id'] for n in g['negatives']],
                             ['d0', 'd1', 'd3'])
            self.assertEqual([n['source'] for n in g['negatives']],
                             ['bge_lighton_fallback'] * 3)
        self.assertEqual(r2['stats']['bge_fallback_count'], 6)
        # 非正/非有限 BGE 值不算有效
        bge_bad = np.asarray([0.0, -1.0, np.inf] + [np.nan] * 12)
        bge_bad[5] = 3.0
        r3 = _call_fixture('bge', bge=bge_bad)
        for g in r3['groups']:
            self.assertEqual(g['negatives'][0]['doc_id'], 'd5')
            self.assertEqual(g['negatives'][0]['source'], 'bge_full')
            self.assertEqual([n['source'] for n in g['negatives'][1:]],
                             ['bge_lighton_fallback'] * 2)

    def test_identity_duplicate_positive_excluded_for_all_policies(self):
        row, ids, y, raw, bge, chunks, texts, qrels = _turn_fixture()
        texts = dict(texts)
        texts['d0'] = '  UNIQUE\tTEXT   d11 '
        texts['d11'] = 'unique text d11'
        old = TA.select_turn_groups(row, ids, y, 2, 2, raw, chunks, bge,
                                    doc_texts=texts, qrels=qrels)
        self.assertNotIn('d0', [n['doc_id'] for g in old['groups']
                                for n in g['negatives']])
        for policy in AA.POLICIES:
            res = AA.select_turn_groups_policy(
                row, ids, y, 2, 2, raw, chunks, bge, texts, qrels=qrels,
                policy=policy, sample_seed=42, fold=0, domain='biology',
                conversation='c1', turn=1, topic='t1')
            self.assertFalse(res['skipped'], policy)
            self.assertEqual(res['stats']['excluded_identity'], 1)
            for g in res['groups']:
                self.assertNotIn('d0', [n['doc_id'] for n in g['negatives']])
                self.assertNotIn('d2', [n['doc_id'] for n in g['negatives']])
                self.assertNotIn('d11', [n['doc_id'] for n in g['negatives']])

    def test_degenerate_no_positive_insufficient_negatives_and_duplicate_ids(self):
        row, ids, y, raw, bge, chunks, texts, qrels = _turn_fixture()
        y_zero = np.zeros(15, dtype=np.uint8)
        for policy in AA.POLICIES:
            res = AA.select_turn_groups_policy(
                row, ids, y_zero, 3, 0, raw, chunks, bge, texts, qrels=None,
                policy=policy, sample_seed=42, fold=0, domain='biology',
                conversation='c1', turn=1, topic='t1')
            self.assertTrue(res['skipped'])
            self.assertEqual(res['skip_reason'], 'no_positive')
            self.assertEqual(res['groups'], [])
            self.assertEqual(res['stats']['policy'], policy)
            self.assertEqual(res['stats']['sample_seed'], 42)
            self.assertEqual(res['stats']['negative_occurrences'], 0)
            self.assertEqual(res['stats']['triples'], [])
        # 仅 2 个合格负例：1 正例 + 1 个规范化全文重复排除
        ids3 = ids[:4]
        y3 = np.asarray([1, 0, 0, 0], dtype=np.uint8)
        texts3 = {ids3[0]: 'same', ids3[1]: 'same', ids3[2]: 'a', ids3[3]: 'b'}
        for policy in AA.POLICIES:
            res = AA.select_turn_groups_policy(
                row, ids3, y3, 1, 1, raw[:4], chunks[:4], bge[:4], texts3,
                qrels=None, policy=policy, sample_seed=42, fold=0,
                domain='biology', conversation='c1', turn=1, topic='t1')
            self.assertTrue(res['skipped'], policy)
            self.assertEqual(res['skip_reason'], 'insufficient_negatives')
            self.assertEqual(res['stats']['policy'], policy)
        # 候选 doc_id 重复直接失败
        bad_ids = list(ids)
        bad_ids[1] = bad_ids[0]
        with self.assertRaises(ValueError):
            AA.select_turn_groups_policy(
                row, bad_ids, y, 2, 2, raw, chunks, bge, texts, qrels=qrels,
                policy='random', sample_seed=42, fold=0, domain='biology',
                conversation='c1', turn=1, topic='t1')
        # y 与显式 qrels 冲突直接失败
        with self.assertRaises(ValueError):
            AA.select_turn_groups_policy(
                row, ids, y, 2, 2, raw, chunks, bge, texts,
                qrels={**qrels, ids[2]: 0}, policy='random', sample_seed=42,
                fold=0, domain='biology', conversation='c1', turn=1, topic='t1')

    def test_single_positive_one_group_and_max_groups(self):
        row, ids, y, raw, bge, chunks, texts, qrels = _turn_fixture()
        y = np.zeros(15, dtype=np.uint8)
        y[0] = 1
        for policy in AA.POLICIES:
            res = AA.select_turn_groups_policy(
                row, ids, y, 5, 1, raw, chunks, bge, texts, qrels=None,
                policy=policy, sample_seed=42, fold=0, domain='biology',
                conversation='c1', turn=1, topic='t1')
            self.assertEqual(len(res['groups']), 1)
            self.assertEqual(res['groups'][0]['positive']['doc_id'], 'd0')
            self.assertEqual(res['stats']['sampling_blocks'], [0])
            self.assertEqual(res['stats']['triples'][0],
                             [n['doc_id'] for n in res['groups'][0]['negatives']])
            self.assertFalse(res['stats']['shared_groups'])
        res1 = _call_fixture('random', max_groups=1)
        self.assertEqual(len(res1['groups']), 1)


# --------------------------------------------------------------------------- A 标签视图与样本

class TestABLabelsAndSamples(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = synthetic_cfg(self.root)
        self.data = build_synthetic_source(self.root, self.cfg)
        self.source = self.data['source']

    def tearDown(self):
        self.tmp.cleanup()

    def test_hard_samples_match_old_builder_and_hashes(self):
        old = TA.build_fold_samples(self.source, self.cfg, 0)
        new = AA.build_fold_samples_ablation(
            self.source, self.cfg, 0, policy='hard', sample_seed=42)
        self.assertEqual(new['policy'], 'hard')
        self.assertEqual(new['sample_seed'], 42)
        self.assertEqual(len(new['samples']), len(old['samples']))
        self.assertEqual(new['samples'], old['samples'])
        self.assertEqual(new['a_label_digest'], old['a_label_digest'])
        self.assertEqual(AA.hash_positive_samples(new['samples']),
                         AA.hash_positive_samples(old['samples']))
        self.assertEqual(AA.hash_negative_samples(new['samples']),
                         AA.hash_negative_samples(old['samples']))
        self.assertEqual(AA.hash_samples(new['samples']),
                         AA.hash_samples(old['samples']))
        for key in ('turns_total_A', 'valid_turns_A', 'skipped_turns_A', 'groups',
                    'negative_occurrences', 'negative_sources'):
            self.assertEqual(new['stats'][key], old['stats'][key], key)
        self.assertNotEqual(new['data_view_hash'], old['data_view_hash'])
        self.assertNotEqual(new['input_signature'], old['input_signature'])
        self.assertEqual(new['isolation']['a_b_conversation_intersection'], 0)
        self.assertTrue(new['isolation']['a_only_retained'])
        self.assertFalse(new['isolation']['b_labels_retained'])
        blob = json.dumps(new['samples'], ensure_ascii=False)
        self.assertNotIn('SECRET_CURRENT_ANSWER', blob)
        self.assertNotIn('gold_doc_ids', blob)
        for field in ('policy', 'sample_seed', 'negative_sources',
                      'eligible_negatives', 'negative_occurrences',
                      'cross_group_reuse', 'fallback_count', 'fallback_rate',
                      'distinct_negatives'):
            self.assertIn(field, new['stats'])

    def test_a_view_only_a_rows_digest_and_tamper_rejection(self):
        out_dir = self.root / 'labels_A'
        info = AA.write_a_label_views(self.source, self.cfg, 0, out_dir,
                                      ['biology'])
        view_path = Path(info['files']['biology']['path'])
        self.assertEqual(view_path, out_dir / 'fold0' / 'biology.npz')
        with np.load(view_path, allow_pickle=False) as data:
            topics = [str(x) for x in data['topics'].tolist()]
            self.assertEqual(len(topics), 2)
            self.assertTrue(all('_c2_' in t or '_c3_' in t for t in topics))
            self.assertFalse(any('_c0_' in t or '_c1_' in t for t in topics))
            self.assertEqual(int(np.asarray(data['fold']).reshape(-1)[0]), 0)
        meta = common.read_json(view_path.with_suffix('.meta.json'))
        self.assertTrue(meta['a_only'])
        self.assertEqual(meta['b_rows_included'], 0)
        self.assertEqual(meta['row_count'], 2)
        # 与旧 builder A 行保持一致
        old = TA.build_fold_samples(self.source, self.cfg, 0, ['biology'])
        self.assertEqual(meta['a_label_digest'],
                         old['domain_label_digests']['biology'])
        self.assertEqual(info['a_label_digest'], old['a_label_digest'])
        # 从视图构建与从源切片构建哈希一致
        default = AA._build_fold_samples_ablation(
            self.source, self.cfg, 0, policy='hard', sample_seed=42,
            domains=['biology'], strict=True, a_label_dir=None)
        from_view = AA._build_fold_samples_ablation(
            self.source, self.cfg, 0, policy='hard', sample_seed=42,
            domains=['biology'], strict=True, a_label_dir=out_dir)
        self.assertEqual(default['data_view_hash'], from_view['data_view_hash'])
        self.assertEqual(default['input_signature'], from_view['input_signature'])
        self.assertEqual(default['samples'], from_view['samples'])
        self.assertEqual(from_view['isolation']['labels_source'], 'a_view')
        self.assertEqual(default['isolation']['labels_source'], 'source_sliced')
        # 视图缺域 / 混入 B topic 必须失败
        with self.assertRaises(FileNotFoundError):
            AA._build_fold_samples_ablation(
                self.source, self.cfg, 0, policy='hard', sample_seed=42,
                domains=['biology'], a_label_dir=self.root / 'missing_views')
        expected = [t for t in topics]
        y = np.zeros((2, 150), dtype=np.uint8)
        R = np.zeros(2, dtype=np.int32)
        H = np.zeros(2, dtype=np.int32)
        bad_topics = [expected[0].replace('_c2_', '_c0_'), expected[1]]
        common.atomic_npz(
            view_path, topics=np.asarray(bad_topics, dtype=str), y=y, R=R, H=H,
            fold=np.asarray(0, dtype=np.int32), domain=np.asarray('biology'),
            a_label_digest=np.asarray(meta['a_label_digest']),
            source_sha256=np.asarray(meta['source_sha256']))
        with self.assertRaises(ValueError):
            AA._build_fold_samples_ablation(
                self.source, self.cfg, 0, policy='hard', sample_seed=42,
                domains=['biology'], strict=True, a_label_dir=out_dir)

    def test_changing_only_b_labels_does_not_change_a_view(self):
        before = AA.build_fold_samples_ablation(
            self.source, self.cfg, 0, policy='hard', sample_seed=42)
        for dom in self.cfg['domains']:
            path = self.source / 'labels/train' / f'{dom}.npz'
            data = dict(np.load(path, allow_pickle=True))
            queries = common.read_json(self.source / 'shared/train' / dom / 'queries.json')
            for i, q in enumerate(queries):
                if q['conversation'] in ('c0', 'c1'):  # fold0 = B
                    data['y'][i] = 0
                    data['y'][i, 7] = 1
                    data['R'][i] = 1
                    data['H'][i] = 1
            common.atomic_npz(path, **data)
            qrels_path = Path(self.cfg['data_root']) / dom / 'qrels_train.txt'
            lines = []
            for line in qrels_path.read_text(encoding='utf-8').splitlines():
                parts = line.split()
                if parts[0].endswith('_c0_turn_1') or parts[0].endswith('_c1_turn_1'):
                    if parts[2].endswith('_doc_2'):
                        parts[3] = '0'
                    elif parts[2].endswith('_doc_7'):
                        parts[3] = '1'
                    line = '\t'.join(parts)
                lines.append(line)
            qrels_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        after = AA.build_fold_samples_ablation(
            self.source, self.cfg, 0, policy='hard', sample_seed=42)
        self.assertEqual(before['data_view_hash'], after['data_view_hash'])
        self.assertEqual(before['a_label_digest'], after['a_label_digest'])
        self.assertEqual(before['input_signature'], after['input_signature'])
        self.assertEqual(before['samples'], after['samples'])
        # 改变 A 标签必须改变摘要/签名/样本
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
        changed = AA.build_fold_samples_ablation(
            self.source, self.cfg, 0, policy='hard', sample_seed=42)
        self.assertNotEqual(before['data_view_hash'], changed['data_view_hash'])
        self.assertNotEqual(before['a_label_digest'], changed['a_label_digest'])
        self.assertNotEqual(before['input_signature'], changed['input_signature'])

    def test_policy_and_seed_change_hashes_and_signatures(self):
        hard42 = AA.build_fold_samples_ablation(
            self.source, self.cfg, 0, policy='hard', sample_seed=42,
            domains=['biology'])
        hard43 = AA.build_fold_samples_ablation(
            self.source, self.cfg, 0, policy='hard', sample_seed=43,
            domains=['biology'])
        random42 = AA.build_fold_samples_ablation(
            self.source, self.cfg, 0, policy='random', sample_seed=42,
            domains=['biology'])
        random43 = AA.build_fold_samples_ablation(
            self.source, self.cfg, 0, policy='random', sample_seed=43,
            domains=['biology'])
        self.assertEqual(hard42['positive_hash'], random42['positive_hash'])
        self.assertNotEqual(hard42['negative_hash'], random42['negative_hash'])
        self.assertNotEqual(hard42['data_view_hash'], random42['data_view_hash'])
        self.assertNotEqual(random42['data_view_hash'], random43['data_view_hash'])
        self.assertNotEqual(hard42['data_view_hash'], hard43['data_view_hash'])
        self.assertEqual(hard42['negative_hash'], hard43['negative_hash'])
        self.assertNotEqual(hard42['input_signature'], random42['input_signature'])
        self.assertEqual(hard42['stats']['policy'], 'hard')
        self.assertEqual(random42['stats']['policy'], 'random')
        self.assertEqual(len(hard42['samples']), len(random42['samples']))
        # 训练签名包含 policy/sample_seed/model_seed/row_id
        info = AA._model_info(self.cfg)
        acfg = AA._acfg(self.cfg)
        base = AA.train_input_signature_ablation(
            hard42, self.cfg, model_info=info, adapter_cfg=acfg,
            row_id='N-random', model_seed=42)
        self.assertNotEqual(base, AA.train_input_signature_ablation(
            hard42, self.cfg, model_info=info, adapter_cfg=acfg,
            row_id='N-random', model_seed=43))
        self.assertNotEqual(base, AA.train_input_signature_ablation(
            hard42, self.cfg, model_info=info, adapter_cfg=acfg,
            row_id='S-hard43', model_seed=42))
        self.assertNotEqual(base, AA.train_input_signature_ablation(
            random42, self.cfg, model_info=info, adapter_cfg=acfg,
            row_id='N-random', model_seed=42))
        self.assertNotEqual(base, AA.train_input_signature_ablation(
            hard43, self.cfg, model_info=info, adapter_cfg=acfg,
            row_id='N-random', model_seed=42))
        # 旧 adapter_config 固定协议不放宽：即使 cfg 改动 seed 也必须被旧入口拒绝
        bad_cfg = copy.deepcopy(self.cfg)
        bad_cfg.setdefault('adapter', {})['train'] = {'seed': 43}
        with self.assertRaises(ValueError):
            TA.adapter_config(bad_cfg)

    def test_pipeline_a_label_view_format_is_accepted_and_digest_checked(self):
        # 模拟 pipeline._ensure_a_label_views 写出的 A 视图（仅四数组+digest meta）
        root = self.root / 'pipe_run'
        fold_dir = root / 'labels_A' / 'fold0'
        fold_dir.mkdir(parents=True)
        domain = 'biology'
        queries = common.read_json(self.source / 'shared/train' / domain / 'queries.json')
        fold_map = {'c0': 0, 'c1': 0, 'c2': 1, 'c3': 1}
        a_idx = [i for i, q in enumerate(queries) if fold_map[q['conversation']] != 0]
        topics_a = [queries[i]['topic'] for i in a_idx]
        with np.load(self.source / 'labels/train' / f'{domain}.npz',
                     allow_pickle=False) as z:
            y_a = np.asarray(z['y'], dtype=np.uint8)[a_idx]
            R_a = np.asarray(z['R'], dtype=np.int32)[a_idx]
            H_a = np.asarray(z['H'], dtype=np.int32)[a_idx]
        digest = common.fingerprint({
            'domain': domain, 'fold': 0, 'topics': topics_a,
            'y_sha': hashlib.sha256(y_a.tobytes()).hexdigest(),
            'R_sha': hashlib.sha256(R_a.tobytes()).hexdigest(),
            'H_sha': hashlib.sha256(H_a.tobytes()).hexdigest(),
        })
        path = fold_dir / f'{domain}.npz'
        common.atomic_npz(path, topics=np.asarray(topics_a, dtype=str),
                          y=y_a, R=R_a, H=H_a)
        meta_path = fold_dir / f'{domain}.meta.json'
        common.atomic_json(meta_path, {
            'schema': 'top100-ablation-a-label-view-v1', 'domain': domain,
            'fold': 0, 'turns_A': len(topics_a), 'conversations_A': 2,
            'source_label_sha256': 'x', 'digest': digest,
            'npz_sha256': common.sha256_file(path),
            'created_utc': '2026-12-25T00:00:00+00:00', 'note': 'A only',
        })
        default = AA._build_fold_samples_ablation(
            self.source, self.cfg, 0, policy='hard', sample_seed=42,
            domains=[domain], strict=True, a_label_dir=None)
        pipe = AA._build_fold_samples_ablation(
            self.source, self.cfg, 0, policy='hard', sample_seed=42,
            domains=[domain], strict=True, a_label_dir=root / 'labels_A')
        self.assertEqual(pipe['data_view_hash'], default['data_view_hash'])
        self.assertEqual(pipe['samples'], default['samples'])
        self.assertEqual(pipe['a_label_digest'], default['a_label_digest'])
        self.assertEqual(pipe['isolation']['labels_source'], 'a_view')
        # digest 与数组内容不一致必须拒绝
        meta = common.read_json(meta_path)
        meta['digest'] = '0' * 64
        common.atomic_json(meta_path, meta)
        with self.assertRaises(ValueError):
            AA._build_fold_samples_ablation(
                self.source, self.cfg, 0, policy='hard', sample_seed=42,
                domains=[domain], strict=True, a_label_dir=root / 'labels_A')

    def test_train_resume_requires_exact_signature_and_adapter_hash(self):
        row_id = 'N-random'
        root = self.root / 'run'
        a_view_base = root / 'labels_A'
        AA.write_a_label_views(self.source, self.cfg, 0, a_view_base, ['biology'])
        bundle = AA._build_fold_samples_ablation(
            self.source, self.cfg, 0, policy='hard', sample_seed=42,
            domains=['biology'], strict=True, a_label_dir=a_view_base)
        acfg = AA._acfg(self.cfg)
        model_info = AA._model_info(self.cfg)
        sig = AA.train_input_signature_ablation(
            bundle, self.cfg, model_info=model_info, adapter_cfg=acfg,
            row_id=row_id, model_seed=42)
        target = root / 'models' / row_id / 'fold0'
        target.mkdir(parents=True)
        (target / 'adapter_model.safetensors').write_bytes(b'fake-weights')
        (target / 'adapter_config.json').write_text('{}', encoding='utf-8')
        manifest = {'schema': AA.SCHEMA_MANIFEST, 'fake': True}
        common.atomic_json(target / 'samples_manifest.json', manifest)
        common.atomic_json(target / 'training_log.json', {
            'schema': AA.SCHEMA_TRAIN_LOG_ABLATION, 'steps': 1,
            'validation': {'ok': True},
        })
        meta = {
            'schema': AA.SCHEMA_TRAIN_META_ABLATION, 'complete': True,
            'fold': 0, 'row_id': row_id, 'policy': 'hard',
            'sample_seed': 42, 'model_seed': 42,
            'input_signature': sig,
            'data_view_hash': bundle['data_view_hash'],
            'adapter_file': 'adapter_model.safetensors',
            'adapter_sha256': common.sha256_file(target / 'adapter_model.safetensors'),
            'samples_manifest_file': 'samples_manifest.json',
            'samples_manifest_sha256': common.sha256_file(
                target / 'samples_manifest.json'),
            'training_log_file': 'training_log.json',
            'effective_queries': 2, 'counts': {'turns': 2}, 'steps': 1,
            'validation_summary': {'ok': True},
        }
        common.atomic_json(target / 'meta.json', meta)
        result = AA.train_adapter_ablation(
            self.cfg, self.source, root, row_id=row_id, policy='hard',
            sample_seed=42, model_seed=42, fold=0, domains=['biology'],
            device='cpu', resume=True)
        self.assertEqual(result['status'], 'resumed')
        self.assertTrue(result['resumed'])
        self.assertEqual(result['adapter_sha256'], meta['adapter_sha256'])
        self.assertEqual(result['input_signature'], sig)
        self.assertEqual(result['validation_summary'], {'ok': True})
        # A 视图确实写出且只含 A 行
        with np.load(a_view_base / 'fold0' / 'biology.npz', allow_pickle=False) as z:
            topics = [str(x) for x in z['topics'].tolist()]
            self.assertTrue(all('_c2_' in t or '_c3_' in t for t in topics))
        # 各种篡改都必须使续跑失效并给出原因
        ok, _, reason = AA._valid_trained_adapter_ablation(
            target, 0, sig, bundle['data_view_hash'], row_id=row_id,
            policy='hard', sample_seed=42, model_seed=42)
        self.assertTrue(ok, reason)
        cases = [
            ('input_signature', 'bad', 'input_signature_mismatch'),
            ('data_view_hash', 'bad', 'data_view_hash_mismatch'),
            ('fold', 1, 'fold_mismatch'),
            ('row_id', 'other', 'row_id_mismatch'),
            ('policy', 'random', 'policy_mismatch'),
            ('sample_seed', 43, 'sample_seed_mismatch'),
            ('model_seed', 43, 'model_seed_mismatch'),
            ('complete', False, 'not_complete'),
        ]
        for key, value, expected_reason in cases:
            bad = dict(meta)
            bad[key] = value
            common.atomic_json(target / 'meta.json', bad)
            ok, _, reason = AA._valid_trained_adapter_ablation(
                target, 0, sig, bundle['data_view_hash'], row_id=row_id,
                policy='hard', sample_seed=42, model_seed=42)
            self.assertFalse(ok, key)
            self.assertEqual(reason, expected_reason, key)
        common.atomic_json(target / 'meta.json', meta)
        (target / 'adapter_model.safetensors').write_bytes(b'tampered')
        ok, _, reason = AA._valid_trained_adapter_ablation(
            target, 0, sig, bundle['data_view_hash'], row_id=row_id,
            policy='hard', sample_seed=42, model_seed=42)
        self.assertFalse(ok)
        self.assertEqual(reason, 'adapter_hash_mismatch')
        (target / 'adapter_model.safetensors').write_bytes(b'fake-weights')
        (target / 'samples_manifest.json').write_text('{"changed": 1}\n',
                                                       encoding='utf-8')
        ok, _, reason = AA._valid_trained_adapter_ablation(
            target, 0, sig, bundle['data_view_hash'], row_id=row_id,
            policy='hard', sample_seed=42, model_seed=42)
        self.assertFalse(ok)
        self.assertEqual(reason, 'samples_manifest_hash_mismatch')


# --------------------------------------------------------------------------- B_f 打分准备（无 GPU）

class _FakeTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True,
                            enable_thinking=False):
        text = (f"<|system|>{messages[0]['content']}</|system|>"
                f"<|user|>{messages[1]['content']}</|user|><|assistant|>")
        if tokenize:
            return [ord(ch) % 200 + 1 for ch in text]
        return text

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) % 200 + 1 for ch in text]

    def decode(self, ids, skip_special_tokens=True):
        return ''.join(chr(int(x)) for x in ids)


class TestScorePreparation(unittest.TestCase):
    def test_prepare_score_rows_signature_and_history_variants(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = synthetic_cfg(tmp)
            data = build_synthetic_source(tmp, cfg)
            source = data['source']
            cfg['source']['S']['root'] = str(source)
            domain = 'biology'
            qrows = common.read_json(source / 'shared/train' / domain / 'queries.json')
            q_by_conv = {q['conversation']: q for q in qrows}
            ids = [f'{domain}_doc_{j}' for j in range(100)]
            fold_map = {'c0': 0, 'c1': 0, 'c2': 1, 'c3': 1}
            histories = {'c0': '', 'c1': 'Q: q2\nA: a2 line1\nline2'}
            rows = []
            for q in qrows:
                conv = q['conversation']
                rows.append({
                    'topic': q['topic'], 'domain': domain, 'conversation': conv,
                    'turn': 1, 'fold': fold_map[conv], 'query': q['query'],
                    'history': histories.get(conv, ''), 'doc_ids': ids,
                    'base_index': list(range(100)),
                })
            info = {
                'domain': domain, 'topics': [r['topic'] for r in rows],
                'conversation': [r['conversation'] for r in rows],
                'turn': [r['turn'] for r in rows], 'fold': [r['fold'] for r in rows],
                'rows_all': rows, 'n_folds': 2,
                'full_best_chunk': np.zeros((4, 100), dtype=np.int32),
                'baseline_hash_all': TA._baseline_rows_hash(rows),
                'source_baseline_hash': 'src-baseline',
            }
            cfg2 = copy.deepcopy(cfg)
            model_info = AA._model_info(cfg2)
            acfg = AA._acfg(cfg2)
            tok = _FakeTokenizer()
            with mock.patch.object(AA, '_load_baseline_for_ablation', return_value=info):
                full = AA._prepare_score_domain_ablation(
                    cfg2, source, domain, 0, tok, 'adapter-sha', model_info, acfg,
                    row_id='N-random', policy='random', sample_seed=42,
                    model_seed=42, history_variant='full', history_cache=None)
                none = AA._prepare_score_domain_ablation(
                    cfg2, source, domain, 0, tok, 'adapter-sha', model_info, acfg,
                    row_id='N-random', policy='random', sample_seed=42,
                    model_seed=42, history_variant='none', history_cache=None)
                last = AA._prepare_score_domain_ablation(
                    cfg2, source, domain, 0, tok, 'adapter-sha', model_info, acfg,
                    row_id='N-random', policy='random', sample_seed=42,
                    model_seed=42, history_variant='last', history_cache=None)
            self.assertEqual(full['topics'], [r['topic'] for r in rows if r['fold'] == 0])
            self.assertEqual(len(full['rows']), 2)
            for row in full['rows']:
                self.assertEqual(len(row['prompts']), 100)
                self.assertEqual(row['fold'], 0)
                self.assertEqual(row['doc_ids'], ids)
                for p in row['prompts']:
                    self.assertTrue(p['input_ids'])
                    self.assertLessEqual(len(p['input_ids']), 4096)
            self.assertEqual(full['truncated_pairs'], 0)
            self.assertEqual(full['prompt_tokens_total'],
                             sum(len(p['input_ids']) for r in full['rows']
                                 for p in r['prompts']))
            self.assertEqual(full['rows'][0]['history'], '')
            self.assertEqual(full['rows'][1]['history'],
                             'Q: q2\nA: a2 line1\nline2')
            self.assertEqual(none['rows'][1]['history'], '')
            self.assertEqual(last['rows'][1]['history'],
                             'Q: q2\nA: a2 line1\nline2')
            self.assertNotEqual(full['inputs_hash'], none['inputs_hash'])
            self.assertEqual(full['inputs_hash'], last['inputs_hash'])
            self.assertNotEqual(full['signature'], none['signature'])
            # 相同有效历史 → 输入哈希相同；签名仍按 variant 区分以防跨变体缓存混用
            self.assertEqual(full['rows'][1]['prompts'][0]['input_ids'],
                             last['rows'][1]['prompts'][0]['input_ids'])
            self.assertNotEqual(full['signature'], last['signature'])
            expected_sig = AA._score_signature_ablation(
                cfg2, model_info, 'adapter-sha', 'train', domain, 0,
                full['baseline_hash'], full['inputs_hash'], acfg,
                row_id='N-random', policy='random', sample_seed=42,
                model_seed=42, history_variant='full',
                history_scores_sha256=None,
                source_baseline_hash='src-baseline')
            self.assertEqual(full['signature'], expected_sig)
            self.assertEqual(full['history_scores_sha256'], None)
            # 写出标准 score 缓存并校验签名/适配器/历史变体/内容
            root = tmp / 'run'
            npz_path, meta_path = AA._score_output_paths_ablation(
                root, 'N-random', 0, domain)
            self.assertEqual(
                npz_path,
                root / 'scores' / 'N-random' / 'adapter_t' / 'fold0' / f'{domain}.npz')
            rows_p = full['rows']
            raw = np.zeros((len(rows_p), 100), dtype=np.float32)
            common.atomic_npz(
                npz_path,
                topics=np.asarray([r['topic'] for r in rows_p], dtype=str),
                conversation=np.asarray([r['conversation'] for r in rows_p], dtype=str),
                turn=np.asarray([int(r['turn']) for r in rows_p], dtype=np.int32),
                fold=np.asarray([int(r['fold']) for r in rows_p], dtype=np.int32),
                doc_ids=np.asarray([r['doc_ids'] for r in rows_p], dtype=str),
                base_index=np.asarray([r['base_index'] for r in rows_p],
                                      dtype=np.int32),
                raw_score=raw,
                input_row_sha=np.asarray(full['input_row_shas'], dtype=str),
                signature=np.asarray(full['signature']))
            meta = {
                'schema': AA.SCHEMA_SCORE_META_ABLATION, 'split': 'train',
                'domain': domain, 'fold': 0, 'row_id': 'N-random',
                'policy': 'random', 'sample_seed': 42, 'model_seed': 42,
                'adapter_sha256': 'adapter-sha', 'signature': full['signature'],
                'baseline_hash': full['baseline_hash'],
                'source_baseline_hash': full['source_baseline_hash'],
                'inputs_hash': full['inputs_hash'],
                'history_variant': 'full', 'history_scores_sha256': None,
                'npz_sha256': common.sha256_file(npz_path),
                'complete': True, 'counts': {'turns': 2, 'pairs': 200},
            }
            common.atomic_json(meta_path, meta)
            ok, reasons, got_meta = AA._verify_score_cache_ablation(
                npz_path, meta_path, full['signature'], 'adapter-sha', full,
                row_id='N-random', policy='random', sample_seed=42,
                model_seed=42, history_variant='full',
                history_scores_sha256=None)
            self.assertTrue(ok, reasons)
            self.assertEqual(got_meta['row_id'], 'N-random')
            # 策略/种子/适配器/历史变体任一不符都不得命中
            ok, reasons, _ = AA._verify_score_cache_ablation(
                npz_path, meta_path, full['signature'], 'other-adapter', full,
                row_id='N-random', policy='random', sample_seed=42,
                model_seed=42, history_variant='full',
                history_scores_sha256=None)
            self.assertFalse(ok)
            ok, reasons, _ = AA._verify_score_cache_ablation(
                npz_path, meta_path, full['signature'], 'adapter-sha', full,
                row_id='N-random', policy='random', sample_seed=42,
                model_seed=42, history_variant='none',
                history_scores_sha256=None)
            self.assertFalse(ok)
            # 篡改 npz 数组（fold 列）引发签名/校验失败
            with np.load(npz_path, allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
            arrays['fold'] = np.ones_like(arrays['fold'])
            common.atomic_npz(npz_path, **arrays)
            meta['npz_sha256'] = common.sha256_file(npz_path)
            common.atomic_json(meta_path, meta)
            ok, reasons, _ = AA._verify_score_cache_ablation(
                npz_path, meta_path, full['signature'], 'adapter-sha', full,
                row_id='N-random', policy='random', sample_seed=42,
                model_seed=42, history_variant='full',
                history_scores_sha256=None)
            self.assertFalse(ok)
            self.assertIn('fold_mismatch', reasons)


# --------------------------------------------------------------------------- 合并

class TestMergeAdapterScores(unittest.TestCase):
    def _fixture(self, tmp: Path):
        cfg = synthetic_cfg(tmp)
        cfg['domains'] = ['biology']
        root = tmp / 'run'
        row_id = 'N-random'
        rows = [
            {'topic': 'biology_c0_turn_1', 'domain': 'biology', 'conversation': 'c0',
             'turn': 1, 'fold': 0, 'query': 'q0', 'history': '',
             'doc_ids': [f'doc_{j}' for j in range(100)],
             'base_index': list(range(100))},
            {'topic': 'biology_c2_turn_1', 'domain': 'biology', 'conversation': 'c2',
             'turn': 1, 'fold': 1, 'query': 'q2', 'history': 'h2',
             'doc_ids': [f'doc_{j}' for j in range(100)],
             'base_index': list(range(100))},
            {'topic': 'biology_c1_turn_1', 'domain': 'biology', 'conversation': 'c1',
             'turn': 1, 'fold': 0, 'query': 'q1', 'history': 'h1',
             'doc_ids': [f'doc_{j}' for j in range(100)],
             'base_index': list(range(100))},
            {'topic': 'biology_c3_turn_1', 'domain': 'biology', 'conversation': 'c3',
             'turn': 1, 'fold': 1, 'query': 'q3', 'history': 'h3',
             'doc_ids': [f'doc_{j}' for j in range(100)],
             'base_index': list(range(100))},
        ]
        info = {
            'domain': 'biology', 'topics': [r['topic'] for r in rows],
            'conversation': [r['conversation'] for r in rows],
            'turn': [r['turn'] for r in rows], 'fold': [r['fold'] for r in rows],
            'rows_all': rows, 'n_folds': 2,
            'baseline_hash_all': TA._baseline_rows_hash(rows),
            'source_baseline_hash': 'source-baseline-h',
        }
        model_info = AA._model_info(cfg)
        acfg = AA._acfg(cfg)
        adapter_sha = common.sha256_file(
            self._write_bytes(tmp / 'adapter.bin', b'fold-adapter'))
        for f in (0, 1):
            rows_f = [r for r in rows if r['fold'] == f]
            baseline_hash = TA._baseline_rows_hash(rows_f)
            row_shas = [common.fingerprint([f'p-{r["topic"]}-{j}' for j in range(100)])
                        for r in rows_f]
            inputs_hash = common.fingerprint(row_shas)
            sig = AA._score_signature_ablation(
                cfg, model_info, adapter_sha, 'train', 'biology', f,
                baseline_hash, inputs_hash, acfg, row_id=row_id, policy='random',
                sample_seed=42, model_seed=42, history_variant='full',
                history_scores_sha256=None,
                source_baseline_hash=info['source_baseline_hash'])
            npz, meta_path = AA._score_output_paths_ablation(root, row_id, f, 'biology')
            raw = np.tile(np.arange(100, dtype=np.float32), (len(rows_f), 1)) + f * 100
            doc_mat = np.asarray([r['doc_ids'] for r in rows_f], dtype=str)
            base_mat = np.asarray([r['base_index'] for r in rows_f], dtype=np.int32)
            common.atomic_npz(
                npz,
                topics=np.asarray([r['topic'] for r in rows_f], dtype=str),
                conversation=np.asarray([r['conversation'] for r in rows_f], dtype=str),
                turn=np.asarray([r['turn'] for r in rows_f], dtype=np.int32),
                fold=np.asarray([f] * len(rows_f), dtype=np.int32),
                doc_ids=doc_mat, base_index=base_mat, raw_score=raw,
                input_row_sha=np.asarray(row_shas, dtype=str),
                signature=np.asarray(sig))
            common.atomic_json(meta_path, {
                'schema': AA.SCHEMA_SCORE_META_ABLATION, 'split': 'train',
                'domain': 'biology', 'fold': f, 'row_id': row_id,
                'policy': 'random', 'sample_seed': 42, 'model_seed': 42,
                'adapter_sha256': adapter_sha, 'history_variant': 'full',
                'history_scores_sha256': None, 'signature': sig,
                'baseline_hash': baseline_hash,
                'source_baseline_hash': info['source_baseline_hash'],
                'inputs_hash': inputs_hash,
                'npz_sha256': common.sha256_file(npz),
                'counts': {'turns': len(rows_f), 'pairs': len(rows_f) * 100},
                'complete': True,
            })
        return cfg, root, row_id, rows, info

    @staticmethod
    def _write_bytes(path: Path, data: bytes) -> Path:
        path.write_bytes(data)
        return path

    def test_merge_orders_by_baseline_and_records_per_fold(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg, root, row_id, rows, info = self._fixture(tmp)
            with mock.patch.object(AA, '_load_baseline_for_ablation',
                                   return_value=info):
                result = AA.merge_adapter_scores_ablation(
                    root, cfg, row_id, domains=['biology'])
            out_npz = root / 'scores' / row_id / 'adapter_t' / 'biology.npz'
            out_meta = root / 'scores' / row_id / 'adapter_t' / 'biology.meta.json'
            self.assertEqual(result['results'][0]['turns'], 4)
            with np.load(out_npz, allow_pickle=False) as data:
                self.assertEqual([str(x) for x in data['topics'].tolist()],
                                 [r['topic'] for r in rows])
                self.assertEqual([int(x) for x in data['fold'].tolist()],
                                 [r['fold'] for r in rows])
                raw = data['raw_score']
                self.assertEqual(raw.dtype, np.dtype('float32'))
                self.assertEqual(raw.shape, (4, 100))
                for i, r in enumerate(rows):
                    self.assertEqual(float(raw[i, 0]), float(r['fold'] * 100))
                sig = str(np.asarray(data['signature']).reshape(-1)[0])
            meta = common.read_json(out_meta)
            self.assertTrue(meta['complete'])
            self.assertEqual(meta['signature'], meta['merged_signature'])
            self.assertEqual(meta['signature'], sig)
            self.assertEqual(meta['counts']['turns'], 4)
            self.assertEqual(meta['counts']['pairs'], 400)
            self.assertEqual(set(meta['folds']), {'0', '1'})
            for f in ('0', '1'):
                self.assertIn('npz_sha256', meta['folds'][f])
                self.assertIn('adapter_sha256', meta['folds'][f])
                self.assertIn('inputs_hash', meta['folds'][f])

    def test_merge_rejects_missing_tampered_and_inconsistent_folds(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg, root, row_id, rows, info = self._fixture(tmp)
            npz0, meta0 = AA._score_output_paths_ablation(root, row_id, 0, 'biology')
            npz1, meta1 = AA._score_output_paths_ablation(root, row_id, 1, 'biology')
            # 缺 fold 文件
            moved = npz0.with_suffix('.npz.bak')
            npz0.rename(moved)
            with mock.patch.object(AA, '_load_baseline_for_ablation',
                                   return_value=info):
                with self.assertRaises(FileNotFoundError):
                    AA.merge_adapter_scores_ablation(root, cfg, row_id, ['biology'])
            moved.rename(npz0)
            # NPZ 哈希与 meta 不一致
            original_npz0 = npz0.read_bytes()
            np.savez(npz0, topics=np.asarray(['x']))
            with mock.patch.object(AA, '_load_baseline_for_ablation',
                                   return_value=info):
                with self.assertRaises(RuntimeError):
                    AA.merge_adapter_scores_ablation(root, cfg, row_id, ['biology'])
            npz0.write_bytes(original_npz0)
            # 五折来源不一致（policy）
            m0 = common.read_json(meta0)
            m1 = common.read_json(meta1)
            bad1 = dict(m1)
            bad1['policy'] = 'hard'
            common.atomic_json(meta1, bad1)
            with mock.patch.object(AA, '_load_baseline_for_ablation',
                                   return_value=info):
                with self.assertRaises(RuntimeError):
                    AA.merge_adapter_scores_ablation(root, cfg, row_id, ['biology'])
            common.atomic_json(meta1, m1)
            # 行序错位（fold0 topics 顺序交换）
            with np.load(npz0, allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
            arrays['topics'] = arrays['topics'][::-1]
            common.atomic_npz(npz0, **arrays)
            with mock.patch.object(AA, '_load_baseline_for_ablation',
                                   return_value=info):
                with self.assertRaises(RuntimeError):
                    AA.merge_adapter_scores_ablation(root, cfg, row_id, ['biology'])
            # 恢复后 meta incomplete 拒绝
            arrays['topics'] = arrays['topics'][::-1]
            common.atomic_npz(npz0, **arrays)
            # 因为 npz 改了字节，重写原两份分数文件的正确状态
            cfg2, root2, row_id2, rows2, info2 = self._fixture(tmp / 'again')
            npz0b, meta0b = AA._score_output_paths_ablation(root2, row_id2, 0, 'biology')
            m0b = common.read_json(meta0b)
            m0b['complete'] = False
            common.atomic_json(meta0b, m0b)
            with mock.patch.object(AA, '_load_baseline_for_ablation',
                                   return_value=info2):
                with self.assertRaises(RuntimeError):
                    AA.merge_adapter_scores_ablation(root2, cfg2, row_id2, ['biology'])


# --------------------------------------------------------------------------- H 历史与 CLI

class TestHistoryVariant(unittest.TestCase):
    def test_full_none_last_and_unreliable(self):
        hist = 'Q: q1\nA: a1\n\nQ: q2\nA: a2 line1\nline2'
        self.assertEqual(AA._history_for_variant(hist, 'full'), hist)
        self.assertEqual(AA._history_for_variant(hist, 'none'), '')
        self.assertEqual(AA._history_for_variant(hist, 'last'),
                         'Q: q2\nA: a2 line1\nline2')
        self.assertEqual(AA._history_for_variant('', 'last'), '')
        with self.assertRaises(ValueError):
            AA._history_for_variant('free text without roles', 'last')
        with self.assertRaises(ValueError):
            AA._history_for_variant(hist, 'bogus')
        # history_scores 缓存覆盖并参与查找
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'hist.json'
            p.write_text(json.dumps({'biology\x00t1': hist}), encoding='utf-8')
            cache = AA._load_history_scores_cache(p)
            self.assertEqual(cache['sha256'], common.sha256_file(p))
            self.assertEqual(
                AA._resolve_row_history('orig', 'none', 'biology', 't1', cache), hist)
            with self.assertRaises(KeyError):
                AA._resolve_row_history('orig', 'none', 'biology', 't2', cache)
            with self.assertRaises(FileNotFoundError):
                AA._load_history_scores_cache(Path(td) / 'missing.json')


class TestCLI(unittest.TestCase):
    def test_cli_dispatch_args_and_offline_env(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg_path = tmp / 'cfg.json'
            cfg_path.write_text('{}', encoding='utf-8')
            calls = []

            def fake_train(*args, **kwargs):
                calls.append(('train', args, kwargs))
                return {'status': 'trained', 'training_log': {
                    'steps': 1, 'effective_queries': 2, 'loss_mean': 0.1,
                    'loss_final': 0.1, 'seconds': 0.5, 'peak_gpu_gb': 0.0,
                    'oom': False, 'fallback': {}, 'counts': {'groups': 2}}}

            def fake_score(*args, **kwargs):
                calls.append(('score', args, kwargs))
                return {'action': 'score-fold', 'results': []}

            def fake_merge(*args, **kwargs):
                calls.append(('merge', args, kwargs))
                return {'action': 'merge', 'results': []}

            with mock.patch.object(AA, 'train_adapter_ablation', side_effect=fake_train), \
                    mock.patch.object(AA, 'score_adapter_ablation', side_effect=fake_score), \
                    mock.patch.object(AA, 'merge_adapter_scores_ablation', side_effect=fake_merge):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    rc = AA.cli_main([
                        '--config', str(cfg_path), '--source-root', '/tmp/src',
                        '--root', '/tmp/run', '--row-id', 'N-random',
                        '--fold', '0', '--action', 'train', '--policy', 'random',
                        '--sample-seed', '42', '--model-seed', '42',
                        '--domains', 'biology', 'drones', '--device', 'cuda',
                        '--resume'])
                self.assertEqual(rc, 0)
                printed = json.loads(out.getvalue())
                self.assertEqual(printed['status'], 'trained')
                self.assertEqual(calls[0][0], 'train')
                self.assertEqual(calls[0][1][0]['_config_path'], str(cfg_path))
                kwargs = calls[0][2]
                self.assertEqual(kwargs['row_id'], 'N-random')
                self.assertEqual(kwargs['policy'], 'random')
                self.assertEqual(kwargs['sample_seed'], 42)
                self.assertEqual(kwargs['model_seed'], 42)
                self.assertEqual(kwargs['fold'], 0)
                self.assertEqual(kwargs['domains'], ['biology', 'drones'])
                self.assertTrue(kwargs['resume'])
                self.assertTrue(os.environ.get('HF_HUB_OFFLINE') in (None, '1'))
                # score 与 merge 分派（merge 不要求 source-root/fold）
                with contextlib.redirect_stdout(io.StringIO()):
                    AA.cli_main(['--config', str(cfg_path), '--source-root', '/tmp/src',
                                 '--root', '/tmp/run', '--row-id', 'S-hard43',
                                 '--fold', '1', '--action', 'score', '--policy', 'hard',
                                 '--sample-seed', '43', '--model-seed', '43'])
                self.assertEqual(calls[1][0], 'score')
                self.assertEqual(calls[1][2]['model_seed'], 43)
                with contextlib.redirect_stdout(io.StringIO()):
                    AA.cli_main(['--config', str(cfg_path), '--root', '/tmp/run',
                                 '--row-id', 'N-random', '--action', 'merge'])
                self.assertEqual(calls[2][0], 'merge')
                self.assertIsNone(calls[2][2]['domains'])
                # 缺少必要参数必须退出
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        AA.cli_main(['--config', str(cfg_path), '--root', '/tmp/run',
                                     '--row-id', 'N-random', '--action', 'train'])


# --------------------------------------------------------------------------- hard-42 复核

class TestVerifyHardReproduction(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.cfg = synthetic_cfg(self.tmp_path)
        self.data = build_synthetic_source(self.tmp_path, self.cfg)
        self.source = self.data['source']
        self.old_R = self.tmp_path / 'old_R'
        self.cfg['source']['R']['root'] = str(self.old_R)
        self.cfg['source']['S']['root'] = str(self.source)
        anchors = []
        for f in range(2):
            bundle = AA.build_fold_samples_ablation(
                self.source, self.cfg, f, policy='hard', sample_seed=42,
                domains=['biology', 'drones'])
            plan = AA._plan_from_bundle(bundle, self.cfg, seed=42)
            target = self.old_R / 'models' / 'adapters' / f'fold{f}'
            target.mkdir(parents=True, exist_ok=True)
            old_log = {
                'schema': TA.SCHEMA_TRAIN_META,
                'fold': f, 'seed': 42,
                'steps': plan['steps'], 'warmup_steps': plan['warmup_steps'],
                'effective_queries': plan['counts']['effective_queries'],
                'total_queries': plan['counts']['valid_turns_A'],
                'positives': plan['counts']['positives'],
                'negatives': plan['counts']['negatives'],
                'negative_sources': plan['counts']['negative_sources'],
                'counts': plan['counts'],
                'learning_rates': plan['learning_rates'],
                'turn_weights': plan['turn_weights'],
                'order_hash': plan['order_hash'],
                'a_label_digest': plan['a_label_digest'],
            }
            old_meta = {
                'schema': TA.SCHEMA_TRAIN_META, 'fold': f, 'complete': True,
                'a_label_digest': plan['a_label_digest'],
                'input_signature': 'synthetic',
                'validation_summary': {'ok': True},
            }
            common.atomic_json(target / 'training_log.json', old_log)
            common.atomic_json(target / 'meta.json', old_meta)
            anchors.append({
                'fold': f, 'turns': plan['counts']['turns_total_A'],
                'valid': plan['counts']['valid_turns_A'],
                'groups': plan['counts']['groups'],
                'negs': plan['counts']['negatives'],
                'steps': plan['steps'], 'warmup': plan['warmup_steps'],
                'order_hash_prefix': plan['order_hash'][:12],
            })
        self.cfg['negative_control_folds'] = anchors
        self.root = self.tmp_path / 'run'

    def tearDown(self):
        self.tmp.cleanup()

    def test_verify_reports_matches_and_anchor_mismatch_diffs(self):
        checks = self.tmp_path / 'checks'
        report = AA.verify_hard_reproduction(
            self.source, self.cfg, self.root, checks, domains=['biology', 'drones'])
        self.assertTrue((checks / 'hard_reproduction.json').is_file())
        self.assertEqual(report['schema'], AA.SCHEMA_HARD_REPRO)
        self.assertEqual(len(report['folds']), 2)
        for fold in report['folds']:
            self.assertTrue(fold['old_log_present'])
            self.assertTrue(fold['positive_hash_match']['match_old_bundle'])
            self.assertTrue(fold['negative_hash_match']['match_old_bundle'])
            self.assertEqual(fold['diffs'], [])
        self.assertTrue(report['all_ok'])
        self.assertEqual(report['diff_count'], 0)
        # 篡改一个锚点：必须报告差异而不是伪造通过
        bad_cfg = copy.deepcopy(self.cfg)
        bad_cfg['negative_control_folds'][0]['turns'] += 1
        report2 = AA.verify_hard_reproduction(
            self.source, bad_cfg, self.root, self.tmp_path / 'checks_bad',
            domains=['biology', 'drones'])
        self.assertFalse(report2['all_ok'])
        self.assertTrue(any(d.get('source') == 'config_anchor'
                            for d in report2['diffs']))
        self.assertTrue(all(d.get('source') == 'config_anchor'
                            for d in report2['diffs']))

    def test_verify_missing_old_log_kept_in_diffs(self):
        (self.old_R / 'models' / 'adapters' / 'fold1' / 'training_log.json').unlink()
        report = AA.verify_hard_reproduction(
            self.source, self.cfg, self.root, self.tmp_path / 'checks2',
            domains=['biology', 'drones'])
        fold1 = report['folds'][1]
        self.assertFalse(fold1['old_log_present'])
        self.assertTrue(any(d.get('field') == 'old_training_log' and
                            d.get('kind') == 'missing' for d in fold1['diffs']))
        self.assertFalse(fold1['ok'])
        self.assertFalse(report['all_ok'])


if __name__ == '__main__':
    unittest.main()
