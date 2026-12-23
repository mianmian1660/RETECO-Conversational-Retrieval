"""折内条件长度先验与共享候选读取的合成验收测试（不依赖服务器数据）。"""
from __future__ import annotations

import copy
import json
import math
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
    atomic_json,
    atomic_jsonl,
    candidate_order_hash,
    config,
    fingerprint,
    query_keys_hash,
    read_json,
)
from policy import joint_prior as P  # noqa: E402


def make_cfg(domains=('biology', 'drones'), pool=2):
    cfg = copy.deepcopy(config())
    cfg['domains'] = list(domains)
    cfg['bright_domains'] = [d for d in domains if d in cfg['bright_domains']]
    cfg['other_domains'] = [d for d in domains if d in cfg['other_domains']]
    cfg['candidate']['pool_size'] = pool
    return cfg


def write_shared(root: Path, split: str, domain: str, rows: list[dict],
                 buckets: list[list[dict]]) -> dict:
    base = root / 'shared' / split / domain
    base.mkdir(parents=True, exist_ok=True)
    atomic_json(base / 'queries.json', rows)
    doc_ids = []
    lines = []
    for bucket in buckets:
        docs = []
        for item in sorted(bucket, key=lambda x: x['merged_rank']):
            lines.append(dict(item))
            docs.append(str(item['doc_id']))
        doc_ids.append(docs)
    atomic_jsonl(base / 'candidates.jsonl', lines)
    qhash = query_keys_hash(rows)
    chash = candidate_order_hash([str(r['topic']) for r in rows], doc_ids)
    meta = {
        'schema': 'joint-candidates-v1', 'split': split, 'domain': domain,
        'query_hash': qhash, 'candidate_hash': chash,
        'counts': {'queries': len(rows), 'candidates_per_query': len(buckets[0])},
    }
    atomic_json(base / 'candidates.meta.json', meta)
    return meta


def row(split, domain, conv, turn, depth=0, query='q', history=''):
    return {
        'split': split, 'domain': domain, 'conversation': str(conv), 'turn': int(turn),
        'topic': f'{conv}_turn_{turn}', 'depth': int(depth), 'query': query,
        'history': history,
    }


def cand(doc, rank, bge_rank, tokens, topic):
    return {
        'schema': 'joint-candidates-v1', 'topic': topic, 'doc_id': doc,
        'merged_rank': int(rank), 'bge_rank': bge_rank, 'bge_doc_tokens': int(tokens),
    }


# 独立的手工计数实现（不调用生产代码的计数与公式辅助函数）。
def _manual_length_bin(tokens):
    if tokens <= 128:
        return 0
    if tokens <= 256:
        return 1
    if tokens <= 512:
        return 2
    return 3


def _manual_rank_band(rank):
    if rank is None or rank > 100:
        return 4
    if rank <= 3:
        return 0
    if rank <= 10:
        return 1
    if rank <= 30:
        return 2
    return 3


def _manual_counts(entries):
    """entries: list of (group, rank, tokens, positives[list[int]])."""
    parent = {}
    child = {}
    for group, rank, tokens, positives in entries:
        b = _manual_rank_band(rank)
        l = _manual_length_bin(tokens)
        key = (group, b)
        ckey = (group, b, l)
        p = int(positives)
        pn, pp = parent.get(key, (0, 0))
        parent[key] = (pn + 1, pp + p)
        cn, cp = child.get(ckey, (0, 0))
        child[ckey] = (cn + 1, cp + p)
    return parent, child


def _manual_feature(group, rank, tokens, positives, parent, child):
    b = _manual_rank_band(rank)
    l = _manual_length_bin(tokens)
    N, P = parent.get((group, b), (0, 0))
    Nc, Pc = child.get((group, b, l), (0, 0))
    if N == 0 or Nc == 0:
        return 0.0
    p = (P + 1.0) / (N + 2.0)
    pc = (Pc + 50.0 * p) / (Nc + 50.0)
    return (math.log(pc / (1.0 - pc)) - math.log(p / (1.0 - p)))


class PriorFormulaTest(unittest.TestCase):
    def test_bins_and_bands(self):
        self.assertEqual([P.length_bin(t) for t in (0, 128, 129, 256, 257, 512, 513)],
                         [0, 0, 1, 1, 2, 2, 3])
        self.assertEqual([P.rank_band(r) for r in (1, 3, 4, 10, 11, 30, 31, 100, 101, 500, None)],
                         [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4])
        with self.assertRaises(ValueError):
            P.rank_band(0)
        with self.assertRaises(ValueError):
            P.rank_band(-3)
        with self.assertRaises(ValueError):
            P.length_bin(-1)
        with self.assertRaises(ValueError):
            P.length_bin(None)

    def test_delta_hand_calculation(self):
        # p=(4+1)/(10+2)=5/12; p'=(3+50*p)/(4+50)
        p = 5.0 / 12.0
        pc = (3.0 + 50.0 * p) / (4.0 + 50.0)
        expected = math.log(pc / (1 - pc)) - math.log(p / (1 - p))
        got = P.prior_logit_delta(4, 10, 3, 4, 1.0, 50.0)
        self.assertAlmostEqual(got, expected, places=12)
        self.assertEqual(P.prior_logit_delta(0, 0, 0, 0), 0.0)
        self.assertEqual(P.prior_logit_delta(5, 10, 0, 0), 0.0)
        with self.assertRaises(ValueError):
            P.prior_logit_delta(1, 2, 3, 2)  # 子桶超过父桶
        with self.assertRaises(ValueError):
            P.prior_logit_delta(3, 2, 1, 1)  # P>N

    def test_counts_accumulate_and_subtract(self):
        counts = P.empty_counts()
        P.accumulate_counts(counts, [0, 0, 1], [0, 1, 4], [1, 2, 3], [1, 0, 1])
        self.assertEqual(int(counts['parent_N'][0, 0]), 1)
        self.assertEqual(int(counts['parent_P'][0, 0]), 1)
        self.assertEqual(int(counts['parent_N'][0, 1]), 1)
        self.assertEqual(int(counts['parent_P'][1, 4]), 1)
        sub = P.row_contribution(0, np.array([0]), np.array([1]), np.array([1]))
        rest = P.subtract_counts(counts, sub)
        self.assertEqual(int(rest['parent_N'][0, 0]), 0)
        self.assertEqual(int(rest['parent_N'][0, 1]), 1)


class PriorFoldLeakageTest(unittest.TestCase):
    def _fixture(self, tmp: Path):
        cfg = make_cfg()
        root = tmp / 'root'
        domains = ['biology', 'drones']
        rows_by = {}
        buckets_by = {}
        positives = {}  # (domain, topic) -> set of positive docs
        convs_by_domain = {}
        for d_idx, domain in enumerate(domains):
            rows, buckets, convs = [], [], []
            for i in range(5):
                conv = f'{domain}_c{i}'
                convs.append(conv)
                topic = f'{conv}_turn_1'
                ranks0 = [1, 4, 15, 50, 120][i]
                ranks1 = [None, 8, 31, 101, 2][i]
                tok0 = [50, 200, 400, 800, 129][i]
                tok1 = [100, 260, 513, 128, 257][i]
                r = row('train', domain, conv, 1)
                r['topic'] = topic
                rows.append(r)
                d0, d1 = f'{domain}_{i}_d0', f'{domain}_{i}_d1'
                buckets.append([
                    cand(d0, 1, ranks0, tok0, topic),
                    cand(d1, 2, ranks1, tok1, topic),
                ])
                # 正例分布覆盖正/负/空标签
                if i == 0:
                    positives[(domain, topic)] = {d0, d1}
                elif i == 1:
                    positives[(domain, topic)] = {d0}
                elif i == 3:
                    positives[(domain, topic)] = {d1}
                else:
                    positives[(domain, topic)] = set()
            rows_by[domain] = rows
            buckets_by[domain] = buckets
            convs_by_domain[domain] = convs
            write_shared(root, 'train', domain, rows, buckets)
            # Dev 一域一轮，候选数固定 2
            dev_rows = [row('dev', domain, f'{domain}_dev0', 1)]
            dev_rows[0]['topic'] = f'{domain}_dev0_turn_1'
            dev_cands = [
                cand(f'{domain}_dev_d0', 1, 2, 64, dev_rows[0]['topic']),
                cand(f'{domain}_dev_d1', 2, 55, 700, dev_rows[0]['topic']),
            ]
            write_shared(root, 'dev', domain, dev_rows, [dev_cands])
        # 固定五折：每域 c_i -> fold i
        folds = []
        for f in range(5):
            folds.append({
                'fold': f,
                'conversations': {d: [f'{d}_c{f}'] for d in domains},
                'turns': {d: 1 for d in domains},
                'topics': {d: [f'{d}_c{f}_turn_1'] for d in domains},
            })
        fobj = {'schema': 'joint-folds-v1', 'seed': 42, 'n_folds': 5,
                'group_key': ['domain', 'conversation'], 'folds': folds}
        fobj['hash'] = fingerprint(fobj)
        atomic_json(root / 'folds/folds.json', fobj)
        return root, cfg, rows_by, buckets_by, positives, fobj

    def _make_provider(self, positives):
        calls = {'train': 0, 'dev': 0}

        def provider(domain, split, topics, cfg):
            calls[split] += 1
            if split == 'dev':
                raise AssertionError('先验绝不允许读取 Dev 标签')
            out = {}
            for t in topics:
                p = positives.get((domain, str(t)), set())
                if p:
                    out[str(t)] = {d: 1 for d in p}
            return out
        return provider, calls

    def _expected_fold_features(self, domain, rows, buckets, positives, fold, all_rows_by, all_buckets_by):
        domains = list(all_rows_by)
        bright = set(config()['bright_domains'])
        # A = 除 fold 之外全部对话
        entries_all = []  # (domain, conv, topic, group, list of (rank, tokens, pos))
        for dd in domains:
            group = 0 if dd in bright else 1
            for r, bucket in zip(all_rows_by[dd], all_buckets_by[dd]):
                conv = str(r['conversation'])
                conv_idx = int(conv.rsplit('_c', 1)[1])
                if conv_idx == fold:
                    continue
                pos = positives.get((dd, str(r['topic'])), set())
                for item in bucket:
                    entries_all.append((dd, conv, str(item['doc_id']), group,
                                        item['bge_rank'], item['bge_doc_tokens'],
                                        1 if str(item['doc_id']) in pos else 0))
        # 按域输出
        out = {}
        for dd in domains:
            group = 0 if dd in bright else 1
            feats = []
            for r, bucket in zip(all_rows_by[dd], all_buckets_by[dd]):
                conv = str(r['conversation'])
                conv_idx = int(conv.rsplit('_c', 1)[1])
                if conv_idx == fold:
                    scope = entries_all  # B 行用 A 全部
                else:
                    scope = [e for e in entries_all if not (e[0] == dd and e[1] == conv)]
                parent, child = _manual_counts([
                    (e[3], e[4], e[5], e[6]) for e in scope])
                row_vals = []
                for item in bucket:
                    p = 1 if str(item['doc_id']) in positives.get((dd, str(r['topic'])), set()) else 0
                    row_vals.append(_manual_feature(group, item['bge_rank'],
                                                    item['bge_doc_tokens'], p, parent, child))
                feats.append(row_vals)
            out[dd] = np.asarray(feats, dtype=np.float32)
        return out

    def test_fold_features_hand_checked(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            root, cfg, rows_by, buckets_by, positives, folds = self._fixture(tmp)
            provider, calls = self._make_provider(positives)
            P.build_prior_files(root, cfg=cfg, labels_provider=provider)
            self.assertEqual(calls['dev'], 0, '先验不得读取 Dev 标签')
            self.assertGreater(calls['train'], 0)
            domains = ['biology', 'drones']
            bright = set(config()['bright_domains'])
            # 逐折核对手工计算
            for f in range(5):
                expected = self._expected_fold_features(
                    None, None, None, positives, f, rows_by, buckets_by)
                for d in domains:
                    path = root / 'shared/train' / d / f'prior_fold{f}.npz'
                    data = np.load(path)
                    meta = read_json(path.with_suffix('.meta.json'))
                    feats = np.asarray(data['features'])
                    self.assertEqual(feats.shape, (5, 2, 1))
                    self.assertEqual(meta['columns'], ['prior_cond_logit_delta'])
                    self.assertEqual(meta['fit_scope'], 'fold_A')
                    np.testing.assert_allclose(feats[:, :, 0], expected[d], rtol=1e-6, atol=1e-6)
            # 全 Train 留对话出：每行排除自身整段对话
            entries = []
            for dd in domains:
                group = 0 if dd in bright else 1
                for r, bucket in zip(rows_by[dd], buckets_by[dd]):
                    pos = positives.get((dd, str(r['topic'])), set())
                    for item in bucket:
                        entries.append((dd, str(r['conversation']), group, item['bge_rank'],
                                        item['bge_doc_tokens'],
                                        1 if str(item['doc_id']) in pos else 0))
            for d in domains:
                group = 0 if d in bright else 1
                expected_rows = []
                for r, bucket in zip(rows_by[d], buckets_by[d]):
                    conv = str(r['conversation'])
                    scope = [e for e in entries if not (e[0] == d and e[1] == conv)]
                    parent, child = _manual_counts([(e[2], e[3], e[4], e[5]) for e in scope])
                    expected_rows.append([
                        _manual_feature(group, it['bge_rank'], it['bge_doc_tokens'],
                                        1 if str(it['doc_id']) in positives.get((d, str(r['topic'])), set()) else 0,
                                        parent, child)
                        for it in bucket])
                got = np.load(root / 'shared/train' / d / 'prior_full_train_loo.npz')['features']
                np.testing.assert_allclose(got[:, :, 0], np.asarray(expected_rows, np.float32),
                                           rtol=1e-6, atol=1e-6)
            # Dev：完整 Train 计数（不读 Dev 标签）
            full_parent, full_child = _manual_counts([
                (e[2], e[3], e[4], e[5]) for e in entries])
            for d in domains:
                group = 0 if d in bright else 1
                dev_meta = read_json(root / 'shared/dev' / d / 'candidates.meta.json')
                dev_lines = [json.loads(x) for x in
                             (root / 'shared/dev' / d / 'candidates.jsonl').read_text().splitlines()]
                expected = []
                for it in sorted(dev_lines, key=lambda x: x['merged_rank']):
                    expected.append(_manual_feature(group, it['bge_rank'], it['bge_doc_tokens'],
                                                    0, full_parent, full_child))
                got = np.load(root / 'shared/dev' / d / 'prior_dev.npz')
                meta = read_json((root / 'shared/dev' / d / 'prior_dev.npz').with_suffix('.meta.json'))
                np.testing.assert_allclose(got['features'][:, :, 0],
                                           np.asarray([expected], np.float32)[:, :2],
                                           rtol=1e-6, atol=1e-6)
                self.assertEqual(meta['split'], 'dev')
                self.assertEqual(meta['label_source'],
                                 'Train qrels only; Dev labels never read')

    def test_holdout_and_self_conversation_label_invariance(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            root, cfg, rows_by, buckets_by, positives, folds = self._fixture(tmp)
            prov1, _ = self._make_provider(positives)
            P.build_prior_files(root, cfg=cfg, labels_provider=prov1)

            # 1) 修改外层留出 B（fold 0 的两个对话）的标签，prior_fold0 必须完全不变。
            changed_b = copy.deepcopy(positives)
            for d in ('biology', 'drones'):
                topic = f'{d}_c0_turn_1'
                changed_b[(d, topic)] = set() if changed_b[(d, topic)] else {
                    f'{d}_0_d0', f'{d}_0_d1'}
            prov2, _ = self._make_provider(changed_b)
            root2 = tmp / 'root2'
            shutil.copytree(root / 'shared', root2 / 'shared')
            shutil.copytree(root / 'folds', root2 / 'folds')
            P.build_prior_files(root2, cfg=cfg, labels_provider=prov2)
            for d in ('biology', 'drones'):
                a = np.load(root / 'shared/train' / d / 'prior_fold0.npz')['features']
                b = np.load(root2 / 'shared/train' / d / 'prior_fold0.npz')['features']
                np.testing.assert_array_equal(a, b)

            # 2) 修改某个拟合对话（biology c2，属于 fold2，在 fold0 是 A）的标签：
            #    该对话自身在 fold0 的留对话先验必须不变；其他 A 对话可能变化。
            changed_self = copy.deepcopy(positives)
            t1 = 'biology_c2_turn_1'
            changed_self[('biology', t1)] = {'biology_2_d0', 'biology_2_d1'}
            prov3, _ = self._make_provider(changed_self)
            root3 = tmp / 'root3'
            shutil.copytree(root / 'shared', root3 / 'shared')
            shutil.copytree(root / 'folds', root3 / 'folds')
            P.build_prior_files(root3, cfg=cfg, labels_provider=prov3)
            a = np.load(root / 'shared/train/biology/prior_fold0.npz')['features']
            b = np.load(root3 / 'shared/train/biology/prior_fold0.npz')['features']
            np.testing.assert_array_equal(a[2], b[2])  # c2 自身不变
            # c2 作为 B 行所在的 prior_fold2 也应整体不依赖 c2 标签（fold2 的 A 不含进入 B 的标签）
            a2 = np.load(root / 'shared/train/biology/prior_fold2.npz')['features']
            b2 = np.load(root3 / 'shared/train/biology/prior_fold2.npz')['features']
            np.testing.assert_array_equal(a2, b2)
            # 另一个 A 对话 c3 的父桶计数变化，特征应改变
            self.assertFalse(np.array_equal(a[3], b[3]))

    def test_candidate_reorder_and_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            root, cfg, rows_by, buckets_by, positives, folds = self._fixture(tmp)
            prov, _ = self._make_provider(positives)
            P.build_prior_files(root, cfg=cfg, labels_provider=prov)
            # 打乱候选文件行序并反转每轮候选书写顺序，按主键/merged_rank 还原后结果一致。
            root2 = tmp / 'shuffled'
            shutil.copytree(root / 'folds', root2 / 'folds')
            for d in ('biology', 'drones'):
                src = root / 'shared/train' / d
                dst = root2 / 'shared/train' / d
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copy(src / 'queries.json', dst / 'queries.json')
                shutil.copy(src / 'candidates.meta.json', dst / 'candidates.meta.json')
                lines = [json.loads(x) for x in (src / 'candidates.jsonl').read_text().splitlines()]
                lines = list(reversed(lines))
                atomic_jsonl(dst / 'candidates.jsonl', lines)
                for name in ('queries.json', 'candidates.meta.json'):
                    pass
            # Dev 文件也复制（build 会生成 prior_dev）
            shutil.copytree(root / 'shared/dev', root2 / 'shared/dev')
            prov2, _ = self._make_provider(positives)
            P.build_prior_files(root2, cfg=cfg, labels_provider=prov2)
            for d in ('biology', 'drones'):
                for f in range(5):
                    a = np.load(root / 'shared/train' / d / f'prior_fold{f}.npz')['features']
                    b = np.load(root2 / 'shared/train' / d / f'prior_fold{f}.npz')['features']
                    np.testing.assert_array_equal(a, b)
                ma = read_json(root / 'shared/train' / d / 'prior_fold0.meta.json')
                mb = read_json(root2 / 'shared/train' / d / 'prior_fold0.meta.json')
                self.assertEqual(ma['candidate_hash'], mb['candidate_hash'])
                self.assertEqual(ma['query_hash'], mb['query_hash'])

            # 重复 merged_rank / 重复 doc_id / 数量错误 / 哈希错误必须失败。
            base = root / 'shared/train/biology'
            rows = read_json(base / 'queries.json')
            lines = [json.loads(x) for x in (base / 'candidates.jsonl').read_text().splitlines()]
            # 重复 doc_id
            bad = copy.deepcopy(lines)
            bad[1]['doc_id'] = bad[0]['doc_id']
            atomic_jsonl(base / 'candidates.jsonl', bad)
            with self.assertRaises(ValueError):
                P.load_domain_candidates(root, 'train', 'biology', cfg)
            # 重复 merged_rank
            bad = copy.deepcopy(lines)
            bad[1]['merged_rank'] = bad[0]['merged_rank']
            atomic_jsonl(base / 'candidates.jsonl', bad)
            with self.assertRaises(ValueError):
                P.load_domain_candidates(root, 'train', 'biology', cfg)
            # 少一行候选
            atomic_jsonl(base / 'candidates.jsonl', lines[:-1])
            with self.assertRaises(ValueError):
                P.load_domain_candidates(root, 'train', 'biology', cfg)
            # 恢复文件但篡改 meta 哈希
            atomic_jsonl(base / 'candidates.jsonl', lines)
            meta = read_json(base / 'candidates.meta.json')
            meta['candidate_hash'] = 'deadbeef'
            atomic_json(base / 'candidates.meta.json', meta)
            with self.assertRaises(ValueError):
                P.load_domain_candidates(root, 'train', 'biology', cfg)

    def test_missing_file_raises(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            root, cfg, rows_by, buckets_by, positives, folds = self._fixture(tmp)
            prov, _ = self._make_provider(positives)
            P.build_prior_files(root, cfg=cfg, labels_provider=prov)
            (root / 'shared/dev/biology/prior_dev.npz').unlink()
            with self.assertRaises(FileNotFoundError):
                P.load_prior_feature(root, 'dev', 'biology', None, cfg)
            with self.assertRaises(ValueError):
                P.load_prior_feature(root, 'train', 'biology', None, cfg)


if __name__ == '__main__':
    unittest.main()
