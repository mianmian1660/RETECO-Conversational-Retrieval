"""top100 公共输入层：合成数据合同、哈希、稳定排序与只读冻结测试。

运行（仓库根目录）：
    python3 -m unittest tests/test_top100_common.py -v
或：
    python3 -m pytest tests/test_top100_common.py -q

约束：
- 全部使用临时目录与合成小样，不访问服务器、数据集或旧运行目录；
- 不修改 configs/ 与任何非本任务文件。
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import common.joint as J  # noqa: E402
import common.top100 as T  # noqa: E402


# --------------------------------------------------------------------------- 合成数据

def _sha_text(topic: str, doc_id: str) -> str:
    return hashlib.sha256(f'{topic}|{doc_id}'.encode('utf-8')).hexdigest()


def _toy_rows(domain: str = 'toy'):
    rows = []
    specs = [('c0', 2), ('c1', 1), ('c2', 1), ('c3', 1), ('c4', 1)]
    for conv, n_turns in specs:
        for turn in range(1, n_turns + 1):
            topic = f'{conv}_turn_{turn}'
            rows.append({
                'split': 'train',
                'domain': domain,
                'conversation': conv,
                'turn': turn,
                'topic': topic,
                'depth': turn - 1,
                'query': f'question {topic}',
                'history': '' if turn == 1 else f'previous {conv}',
            })
    return rows


def _write_split(root: Path, split: str, domain: str, rows: list[dict],
                 seed: int = 7) -> dict:
    base = root / 'shared' / split / domain
    base.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n = len(rows)
    topics = [r['topic'] for r in rows]
    for r in rows:
        r['split'] = split
        r['domain'] = domain
    T.atomic_json(base / 'queries.json', rows)
    qhash = J.query_keys_hash(rows)
    docs = [[f'{topic}_d{k}' for k in range(T.POOL_SIZE)] for topic in topics]
    chash = J.candidate_order_hash(topics, docs)
    raw_diff = np.round(rng.normal(0.0, 2.0, size=(n, T.POOL_SIZE)), 4).astype(np.float32)
    chunk_count = rng.integers(1, 4, size=(n, T.POOL_SIZE)).astype(np.int32)
    best_chunk = np.zeros((n, T.POOL_SIZE), dtype=np.int32)
    current_best = np.zeros((n, T.POOL_SIZE), dtype=np.int32)
    text_sha_rows = []
    candidate_rows = []
    bge_rank_rows = []
    for i, topic in enumerate(topics):
        sha_row = []
        for j, doc_id in enumerate(docs[i]):
            cc = int(chunk_count[i, j])
            bc = int(rng.integers(0, cc))
            cbc = int(rng.integers(0, cc))
            best_chunk[i, j] = bc
            current_best[i, j] = cbc
            sha = _sha_text(topic, doc_id)
            sha_row.append(sha)
            bge_rank = 1 + int(rng.integers(0, 150))
            bge_rank_rows.append(bge_rank)
            candidate_rows.append({
                'schema': 'joint-candidates-v1',
                'split': split,
                'domain': domain,
                'conversation': rows[i]['conversation'],
                'turn': rows[i]['turn'],
                'topic': topic,
                'doc_id': doc_id,
                'merged_rank': j + 1,
                'bge_rank': bge_rank,
                'bge_best_chunk': bc,
                'bge_chunk_count': cc,
                'bge_text_sha': sha,
            })
        text_sha_rows.append(sha_row)
    text_sha = np.asarray(text_sha_rows, dtype=str)
    # 候选文件行序打乱，验证按 queries.json 顺序 + merged_rank 还原。
    shuffled = [candidate_rows[k] for k in rng.permutation(len(candidate_rows))]
    T.atomic_json(base / 'candidates.meta.json', {
        'schema': 'joint-candidates-meta-v1',
        'split': split,
        'domain': domain,
        'query_hash': qhash,
        'candidate_hash': chash,
        'pool_size': T.POOL_SIZE,
        'local_only': True,
    })
    with (base / 'candidates.jsonl').open('w', encoding='utf-8') as f:
        for item in shuffled:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    T.atomic_npz(base / 'features_lighton.npz',
                 features=np.zeros((n, T.POOL_SIZE, 1), dtype=np.float32),
                 mask=np.ones((n, T.POOL_SIZE, 1), dtype=bool),
                 raw_diff=raw_diff,
                 best_chunk=best_chunk)
    T.atomic_json(base / 'features_lighton.meta.json', {
        'schema': 'joint-lighton-features-v1',
        'query_hash': qhash,
        'candidate_hash': chash,
    })
    T.atomic_npz(base / 'bge_candidate_scores.npz',
                 full_best_chunk=best_chunk,
                 current_best_chunk=current_best,
                 chunk_count=chunk_count,
                 text_sha=text_sha,
                 topics=np.asarray(topics, dtype=str))
    T.atomic_json(base / 'bge_candidate_scores.meta.json', {
        'query_hash': qhash,
        'candidate_hash': chash,
    })
    return {
        'rows': rows, 'topics': topics, 'docs': docs,
        'query_hash': qhash, 'candidate_hash': chash,
        'raw_diff': raw_diff, 'best_chunk': best_chunk,
        'current_best_chunk': current_best, 'chunk_count': chunk_count,
        'text_sha': text_sha, 'candidate_rows': candidate_rows,
        'bge_rank': np.asarray(bge_rank_rows, dtype=np.float64).reshape(n, T.POOL_SIZE),
    }


def _make_folds(rows: list[dict], domain: str, n_folds: int = 5) -> dict:
    convs = sorted({r['conversation'] for r in rows})
    assignment = {conv: i % n_folds for i, conv in enumerate(convs)}
    folds = [{'fold': f, 'conversations': {}, 'topics': {}, 'turns': {}}
             for f in range(n_folds)]
    for f in range(n_folds):
        fold_convs = sorted([c for c, ff in assignment.items() if ff == f])
        fold_topics = [r['topic'] for r in rows if r['conversation'] in set(fold_convs)]
        folds[f]['conversations'][domain] = fold_convs
        folds[f]['topics'][domain] = fold_topics
        folds[f]['turns'][domain] = len(fold_topics)
    payload = {
        'schema': 'joint-folds-v1',
        'seed': 42,
        'n_folds': n_folds,
        'group_key': ['domain', 'conversation'],
        'folds': folds,
        'per_domain': {domain: {
            'conversations': len(convs), 'turns': len(rows),
            'fold_turns': [folds[f]['turns'][domain] for f in range(n_folds)]}},
    }
    payload['hash'] = J.fingerprint(payload)
    return payload


def _base_scores(n: int, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    scores = (100.0 - np.arange(T.POOL_SIZE, dtype=np.float32))[None, :]
    scores = np.repeat(scores, n, axis=0).astype(np.float32)
    # 每行扰动并制造同分，检验稳定排序。
    jitter = rng.integers(-2, 3, size=(n, T.POOL_SIZE)).astype(np.float32)
    scores = scores + jitter * 0.5
    scores[:, 1] = scores[:, 0]  # 顶部同分：原列 0 应排在 1 前
    scores[:, 60] = scores[:, 59]
    return scores


def make_source(root: Path, domain: str = 'toy') -> dict:
    rows = _toy_rows(domain)
    info = _write_split(root, 'train', domain, rows, seed=7)
    folds = _make_folds(rows, domain)
    J.atomic_json(root / 'folds' / 'folds.json', folds)
    n = len(rows)
    topics = [r['topic'] for r in rows]
    fold_of_conv = {}
    for f in range(5):
        for c in folds['folds'][f]['conversations'][domain]:
            fold_of_conv[c] = f
    fold_arr = np.asarray([fold_of_conv[r['conversation']] for r in rows], dtype=np.int64)
    scores = _base_scores(n)
    R = np.asarray([3 + (i % 4) for i in range(n)], dtype=np.int32)
    y = np.zeros((n, T.POOL_SIZE), dtype=np.uint8)
    for i in range(n):
        y[i, 10 + i] = 1
        if i % 2 == 0:
            y[i, 20 + i] = 1
    H = y.sum(axis=1, dtype=np.int32)
    R = np.maximum(R, H)
    digest = hashlib.sha256(y.tobytes() + R.tobytes() + H.tobytes()).hexdigest()
    T.atomic_npz(root / 'labels' / 'train' / f'{domain}.npz',
                 y=y, R=R, H=H,
                 topics=np.asarray(topics, dtype=object),
                 label_sha=np.asarray([digest], dtype=object))
    # 旧 order 故意写成反向错误顺序，确保新基线不读取它。
    bogus_order = np.tile(np.arange(T.POOL_SIZE - 1, -1, -1, dtype=np.int64), (n, 1))
    T.atomic_npz(root / 'oof' / 'joint_rerank' / f'{domain}.npz',
                 scores=scores, order=bogus_order,
                 topics=np.asarray(topics, dtype=str), fold=fold_arr)

    # Dev 划分 + 封印
    dev_rows = [
        {'split': 'dev', 'domain': domain, 'conversation': 'd0', 'turn': 1,
         'topic': 'd0_turn_1', 'depth': 0, 'query': 'dev q0', 'history': ''},
        {'split': 'dev', 'domain': domain, 'conversation': 'd0', 'turn': 2,
         'topic': 'd0_turn_2', 'depth': 1, 'query': 'dev q1', 'history': 'q0'},
    ]
    dev_info = _write_split(root, 'dev', domain, dev_rows, seed=17)
    dev_scores = _base_scores(len(dev_rows), seed=19)
    dev_topics = dev_info['topics']
    dev_npz = root / 'predictions' / 'joint_rerank' / f'{domain}.npz'
    T.atomic_npz(dev_npz, scores=dev_scores,
                 order=np.tile(np.arange(T.POOL_SIZE - 1, -1, -1, dtype=np.int64),
                               (len(dev_rows), 1)),
                 topics=np.asarray(dev_topics, dtype=str))
    sealed = {
        'schema': 'joint-sealed-predictions-v1',
        'methods': list(J.METHOD_IDS),
        'files': {
            'joint_rerank': {
                f'{domain}.npz': {
                    'path': dev_npz.relative_to(root).as_posix(),
                    'bytes': dev_npz.stat().st_size,
                    'sha256': J.sha256_file(dev_npz),
                }
            }
        },
    }
    T.atomic_json(root / 'predictions' / 'sealed.json', sealed)

    # 旧冻结清单（只读审计用）
    base = root / 'shared' / 'train' / domain
    feature_names = [
        'queries.json', 'candidates.jsonl', 'candidates.meta.json',
        'features_lighton.npz', 'features_lighton.meta.json',
        'bge_candidate_scores.npz', 'bge_candidate_scores.meta.json',
    ]
    feature_records = {
        name: {'bytes': (base / name).stat().st_size,
               'sha256': J.sha256_file(base / name)}
        for name in feature_names
    }
    feat_files = {domain: feature_records}
    oof_path = root / 'oof' / 'joint_rerank' / f'{domain}.npz'
    oof_hashes = {'joint_rerank': {domain: {
        'bytes': oof_path.stat().st_size, 'sha256': J.sha256_file(oof_path)}}}
    label_path = root / 'labels' / 'train' / f'{domain}.npz'
    label_files = {domain: {'bytes': label_path.stat().st_size,
                            'sha256': J.sha256_file(label_path)}}
    sel_path = root / 'oof' / 'selection.json'
    T.atomic_json(sel_path, {'recommended': 'joint_rerank',
                             'rule': 'synthetic-fixture'})
    frozen = {
        'schema': 'joint-frozen-v1',
        'created_utc': '2026-12-21T00:00:00Z',
        'git_sha': 'abc123',
        'config_sha': 'cfgsha',
        'recommended_method': 'joint_rerank',
        'selection': {'path': 'oof/selection.json',
                      'sha256': J.sha256_file(sel_path)},
        'feature_artifacts': {'files': feat_files,
                              'digest': J.fingerprint(feat_files)},
        'oof_hashes': oof_hashes,
        'train_fit_scope': {
            'folds_hash': folds['hash'],
            'label_files': label_files,
            'label_digest': J.fingerprint(label_files),
        },
    }
    frozen_path = root / 'freeze' / 'frozen.json'
    T.atomic_json(frozen_path, frozen)
    (root / 'freeze' / 'frozen.sha256').write_text(
        J.sha256_file(frozen_path) + '\n', encoding='utf-8')
    cfg = {
        'domains': [domain],
        'candidate': {'pool_size': T.POOL_SIZE},
        'folds': {'n': 5, 'seed': 42},
        'source': {'frozen_git_sha': 'abc123', 'config_sha': 'cfgsha'},
    }
    return {
        'cfg': cfg, 'rows': rows, 'info': info, 'dev_info': dev_info,
        'folds': folds, 'scores': scores, 'fold': fold_arr, 'topics': topics,
        'dev_scores': dev_scores, 'dev_topics': dev_topics, 'domain': domain,
        'y': y, 'R': R, 'H': H,
    }


class Top100CommonTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.fixture = make_source(self.root)
        self.cfg = self.fixture['cfg']
        self.domain = self.fixture['domain']

    def tearDown(self):
        self._tmp.cleanup()

    # ---- 常量与名称
    def test_method_ids_and_names(self):
        self.assertEqual(T.METHOD_IDS, (
            'discount_pair', 'first_hit', 'query_only', 'current_chunk',
            'author_prompt', 'qwen_check', 'evidence_mean', 'hard_negative',
            'hard_negative_head', 'joint_evidence'))
        self.assertEqual(T.CONTROL_ID, 'direct_fusion')
        for mid in T.METHOD_IDS:
            self.assertIn(mid, T.METHOD_NAMES_ZH)
        self.assertEqual(T.METHOD_NAMES_ZH['joint_evidence'], '联合证据重排')
        self.assertEqual(T.METHOD_ORDER['discount_pair'], 0)
        self.assertEqual(T.TEXT_VIEW_IDS,
                         ('query_only', 'current_chunk', 'author_prompt', 'qwen_check'))
        self.assertEqual(T.POOL_SIZE, 150)
        self.assertEqual(T.BASE_DEPTH, 100)
        self.assertEqual(T.HEAD_DEPTH, 30)

    # ---- 候选表与特征
    def test_load_candidate_table_and_hash_checks(self):
        rows, docs150, qhash, chash = T.load_candidate_table(
            self.root, 'train', self.domain, self.cfg)
        self.assertEqual([r['topic'] for r in rows], self.fixture['topics'])
        self.assertEqual(docs150.shape, (len(rows), T.POOL_SIZE))
        self.assertEqual(docs150.dtype.kind, 'U')
        self.assertEqual(docs150.tolist(), self.fixture['info']['docs'])
        self.assertEqual(qhash, self.fixture['info']['query_hash'])
        self.assertEqual(chash, self.fixture['info']['candidate_hash'])
        # 篡改 candidate_hash
        meta_path = self.root / 'shared' / 'train' / self.domain / 'candidates.meta.json'
        meta = J.read_json(meta_path)
        meta['candidate_hash'] = '0' * 64
        T.atomic_json(meta_path, meta)
        with self.assertRaises(ValueError):
            T.load_candidate_table(self.root, 'train', self.domain, self.cfg)

    def test_load_candidate_table_rejects_bad_rank(self):
        base = self.root / 'shared' / 'train' / self.domain
        lines = [json.loads(line) for line in
                 (base / 'candidates.jsonl').read_text(encoding='utf-8').splitlines() if line]
        # 将某个 topic 的一个 merged_rank 改成重复值
        target = lines[0]['topic']
        changed = False
        for item in lines:
            if item['topic'] == target and item['merged_rank'] == 2:
                item['merged_rank'] = 1
                changed = True
                break
        self.assertTrue(changed)
        with (base / 'candidates.jsonl').open('w', encoding='utf-8') as f:
            for item in lines:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        with self.assertRaises(ValueError):
            T.load_candidate_table(self.root, 'train', self.domain, self.cfg)

    def test_load_source_features_alignment_and_checks(self):
        feats = T.load_source_features(self.root, 'train', self.domain, self.cfg)
        n = len(self.fixture['rows'])
        self.assertEqual(feats['raw_diff'].shape, (n, T.POOL_SIZE))
        self.assertEqual(feats['full_best_chunk'].shape, (n, T.POOL_SIZE))
        np.testing.assert_array_equal(feats['full_best_chunk'], feats['best_chunk'])
        np.testing.assert_array_equal(feats['current_best_chunk'],
                                      self.fixture['info']['current_best_chunk'])
        np.testing.assert_array_equal(feats['bge_rank'], self.fixture['info']['bge_rank'])
        # best_chunk != full_best_chunk
        base = self.root / 'shared' / 'train' / self.domain
        with np.load(base / 'features_lighton.npz') as data:
            raw = np.asarray(data['raw_diff'])
            best = np.asarray(data['best_chunk']).copy()
        multi = np.argwhere(feats['chunk_count'] > 1)
        self.assertGreater(len(multi), 0)
        ii, jj = int(multi[0][0]), int(multi[0][1])
        best[ii, jj] = (best[ii, jj] + 1) % int(feats['chunk_count'][ii, jj])
        T.atomic_npz(base / 'features_lighton.npz', raw_diff=raw, best_chunk=best)
        with self.assertRaises(ValueError):
            T.load_source_features(self.root, 'train', self.domain, self.cfg)

    def test_load_source_features_hash_mismatch(self):
        meta_path = self.root / 'shared' / 'train' / self.domain / 'features_lighton.meta.json'
        meta = J.read_json(meta_path)
        meta['candidate_hash'] = 'bad'
        T.atomic_json(meta_path, meta)
        with self.assertRaises(ValueError):
            T.load_source_features(self.root, 'train', self.domain, self.cfg)

    def test_load_queries_source_whitelists_fields(self):
        qpath = self.root / 'shared' / 'train' / self.domain / 'queries.json'
        rows = J.read_json(qpath)
        rows[0]['answer'] = 'secret answer'
        rows[0]['gold_doc_ids'] = ['leak']
        T.atomic_json(qpath, rows)
        # 修改后 query_keys_hash 不变，但字段必须被白名单丢弃
        loaded = T.load_queries_source(self.root, 'train', self.domain, self.cfg)
        self.assertNotIn('answer', loaded[0])
        self.assertNotIn('gold_doc_ids', loaded[0])
        for field in ('split', 'domain', 'conversation', 'turn', 'topic', 'depth',
                      'query', 'history'):
            self.assertIn(field, loaded[0])

    # ---- 基线
    def test_load_baseline_uses_scores_stable_top100_not_old_order(self):
        base = T.load_baseline(self.root, 'train', self.domain, self.cfg)
        n = len(self.fixture['rows'])
        scores = self.fixture['scores'].astype(np.float64)
        expected_index = np.argsort(-scores, axis=1, kind='stable')[:, :100]
        np.testing.assert_array_equal(base['base_index'], expected_index)
        # 问题同分：原列 0 必须排在原列 1 前（稳定排序）
        row0 = base['base_index'][0].tolist()
        self.assertEqual(row0.index(0), 0)
        self.assertEqual(row0.index(1), 1)
        # 旧 order 是故意写反的，不能影响前百
        self.assertNotEqual(row0, list(range(100)))
        row_idx = np.arange(n)[:, None]
        docs150 = self.fixture['info']['docs']
        expected_docs = np.asarray(docs150, dtype=str)[row_idx, expected_index]
        np.testing.assert_array_equal(base['doc_ids'], expected_docs)
        np.testing.assert_allclose(base['base_score'],
                                   self.fixture['scores'][row_idx, expected_index], atol=1e-6)
        p_full = self.fixture['info']['raw_diff']
        np.testing.assert_allclose(base['p'], p_full[row_idx, expected_index], atol=1e-6)
        np.testing.assert_array_equal(base['p_full'], p_full)
        np.testing.assert_array_equal(base['base_order_local'],
                                      np.tile(np.arange(100), (n, 1)))
        np.testing.assert_array_equal(base['fold'], self.fixture['fold'])
        self.assertEqual(base['query_hash'], self.fixture['info']['query_hash'])
        self.assertEqual(base['candidate_hash'], self.fixture['info']['candidate_hash'])
        self.assertEqual(base['base_index'].dtype, np.int64)
        expected_hash = J.fingerprint({
            'query_hash': self.fixture['info']['query_hash'],
            'candidate_hash': self.fixture['info']['candidate_hash'],
            'file_sha256': J.sha256_file(
                self.root / 'oof' / 'joint_rerank' / f'{self.domain}.npz'),
        })
        self.assertEqual(base['baseline_hash'], expected_hash)
        self.assertIsNone(base['seal'])
        # 每行前百文档唯一
        for row in base['doc_ids']:
            self.assertEqual(len(set(row.tolist())), 100)

    def test_load_baseline_rejects_nonfinite_scores(self):
        path = self.root / 'oof' / 'joint_rerank' / f'{self.domain}.npz'
        T.atomic_npz(path, scores=np.where(np.arange(900).reshape(6, 150) == 0,
                                          np.nan, self.fixture['scores']).astype(np.float32),
                     topics=np.asarray(self.fixture['topics'], dtype=str),
                     fold=self.fixture['fold'])
        with self.assertRaises(ValueError):
            T.load_baseline(self.root, 'train', self.domain, self.cfg)

    def test_load_baseline_dev_requires_sealed_hash(self):
        base = T.load_baseline(self.root, 'dev', self.domain, self.cfg)
        self.assertTrue((base['fold'] == -1).all())
        expected = np.argsort(-self.fixture['dev_scores'].astype(np.float64),
                              axis=1, kind='stable')[:, :100]
        np.testing.assert_array_equal(base['base_index'], expected)
        self.assertIsNotNone(base['seal'])
        self.assertEqual(base['doc_ids'].shape, (2, 100))
        for row in base['doc_ids']:
            self.assertEqual(len(set(row.tolist())), 100)
        # 篡改 sealed 中哈希
        seal_path = self.root / 'predictions' / 'sealed.json'
        seal = J.read_json(seal_path)
        seal['files']['joint_rerank'][f'{self.domain}.npz']['sha256'] = 'deadbeef'
        T.atomic_json(seal_path, seal)
        with self.assertRaises(ValueError):
            T.load_baseline(self.root, 'dev', self.domain, self.cfg)

    def test_load_baseline_dev_rejects_changed_prediction(self):
        # 修改预测文件但不更新 sealed -> 哈希不符
        path = self.root / 'predictions' / 'joint_rerank' / f'{self.domain}.npz'
        T.atomic_npz(path, scores=self.fixture['dev_scores'] * 1.01,
                     topics=np.asarray(self.fixture['dev_topics'], dtype=str))
        with self.assertRaises(ValueError):
            T.load_baseline(self.root, 'dev', self.domain, self.cfg)

    def test_load_baseline_dev_requires_seal_file(self):
        (self.root / 'predictions' / 'sealed.json').unlink()
        with self.assertRaises(FileNotFoundError):
            T.load_baseline(self.root, 'dev', self.domain, self.cfg)

    # ---- 标签
    def test_load_train_labels_and_validation(self):
        lab = T.load_train_labels(self.root, self.cfg, self.domain)
        np.testing.assert_array_equal(lab['y'], self.fixture['y'])
        np.testing.assert_array_equal(lab['R'], self.fixture['R'])
        np.testing.assert_array_equal(lab['H'], self.fixture['H'])
        self.assertEqual(lab['topics'], self.fixture['topics'])
        # 篡改 H
        path = self.root / 'labels' / 'train' / f'{self.domain}.npz'
        T.atomic_npz(path, y=self.fixture['y'], R=self.fixture['R'],
                     H=self.fixture['H'] + 1,
                     topics=np.asarray(self.fixture['topics'], dtype=object))
        with self.assertRaises(ValueError):
            T.load_train_labels(self.root, self.cfg, self.domain)

    def test_load_train_labels_rejects_topic_order(self):
        path = self.root / 'labels' / 'train' / f'{self.domain}.npz'
        topics = list(self.fixture['topics'])
        topics[0], topics[1] = topics[1], topics[0]
        T.atomic_npz(path, y=self.fixture['y'], R=self.fixture['R'],
                     H=self.fixture['H'], topics=np.asarray(topics, dtype=object))
        with self.assertRaises(ValueError):
            T.load_train_labels(self.root, self.cfg, self.domain)

    # ---- 旧冻结只读审计
    def test_validate_source_root_audits_freeze(self):
        audit = T.validate_source_root(self.root, self.cfg)
        self.assertTrue(audit['verified'])
        self.assertEqual(audit['frozen_schema'], 'joint-frozen-v1')
        self.assertEqual(audit['git_sha'], 'abc123')
        self.assertEqual(audit['config_sha'], 'cfgsha')
        self.assertEqual(audit['oof_files_checked'], 1)
        self.assertGreaterEqual(audit['feature_files_checked'], 6)
        self.assertEqual(audit['label_files_checked'], 1)
        self.assertTrue(audit['frozen_sha256_match'])
        self.assertIsNotNone(audit['folds_hash'])
        # 不要求 HEAD 等于旧冻结 SHA；仅比较 cfg['source'] 提供的值
        audit_no_cfg = T.validate_source_root(self.root, None)
        self.assertTrue(audit_no_cfg['verified'])

    def test_validate_source_root_rejects_bad_hashes_and_missing_files(self):
        # frozen.sha256 不符
        (self.root / 'freeze' / 'frozen.sha256').write_text('0' * 64, encoding='utf-8')
        with self.assertRaises(ValueError):
            T.validate_source_root(self.root, self.cfg)
        # 还原后测试 git_sha 不符
        frozen_path = self.root / 'freeze' / 'frozen.json'
        (self.root / 'freeze' / 'frozen.sha256').write_text(
            J.sha256_file(frozen_path) + '\n', encoding='utf-8')
        bad_cfg = copy.deepcopy(self.cfg)
        bad_cfg['source']['frozen_git_sha'] = 'other'
        with self.assertRaises(ValueError):
            T.validate_source_root(self.root, bad_cfg)
        # 删除 feature_artifacts 中的一个文件
        (self.root / 'shared' / 'train' / self.domain /
         'features_lighton.meta.json').unlink()
        with self.assertRaises(FileNotFoundError):
            T.validate_source_root(self.root, self.cfg)

    def test_validate_source_root_rejects_tampered_oof_and_folds(self):
        oof_path = self.root / 'oof' / 'joint_rerank' / f'{self.domain}.npz'
        oof_path.write_bytes(oof_path.read_bytes() + b'x')
        with self.assertRaises(ValueError):
            T.validate_source_root(self.root, self.cfg)

    def test_validate_source_root_rejects_bad_fold_hash(self):
        folds_path = self.root / 'folds' / 'folds.json'
        folds = J.read_json(folds_path)
        folds['seed'] = 999
        T.atomic_json(folds_path, folds)
        with self.assertRaises(ValueError):
            T.validate_source_root(self.root, self.cfg)

    def test_validate_source_root_rejects_missing_labels(self):
        (self.root / 'labels' / 'train' / f'{self.domain}.npz').unlink()
        with self.assertRaises(FileNotFoundError):
            T.validate_source_root(self.root, self.cfg)

    # ---- 稳定排序与预测数组
    def test_stable_order_ties_and_validation(self):
        scores = np.asarray([[1.0, 2.0, 1.0], [5.0, 5.0, 5.0]], dtype=np.float64)
        order = T.stable_order(scores)
        np.testing.assert_array_equal(order, [[1, 0, 2], [0, 1, 2]])
        np.testing.assert_array_equal(T.stable_order(np.asarray([2.0, 2.0, 1.0])), [0, 1, 2])
        with self.assertRaises(ValueError):
            T.stable_order(np.asarray([[np.nan, 1.0]]))
        with self.assertRaises(ValueError):
            T.stable_order(np.zeros((2, 2, 2)))

    def _valid_inputs(self, n: int = 3):
        rng = np.random.default_rng(3)
        base_index = np.stack([rng.permutation(150)[:100] for _ in range(n)]).astype(np.int64)
        head_order = np.tile(np.arange(100, dtype=np.int64), (n, 1))
        return base_index, head_order

    def test_validate_prediction_arrays_accepts_identity_and_head_perm(self):
        base_index, identity = self._valid_inputs()
        res = T.validate_prediction_arrays(identity, base_index, 100,
                                           base_order_local=identity)
        self.assertTrue(res['valid'])
        head = np.empty_like(identity)
        head[:, :30] = np.argsort(-np.arange(30, dtype=np.int64))[None, :]
        head[:, 30:] = np.arange(30, 100)
        T.validate_prediction_arrays(head, base_index, 30, base_order_local=identity)

    def test_validate_prediction_arrays_rejects_bad_shapes_and_orders(self):
        base_index, identity = self._valid_inputs()
        with self.assertRaises(ValueError):
            T.validate_prediction_arrays(identity[:, :99], base_index, 100)
        with self.assertRaises(ValueError):
            T.validate_prediction_arrays(identity, base_index, 50)
        bad = identity.copy()
        bad[0, 0] = bad[0, 1]  # 重复 -> 非排列
        with self.assertRaises(ValueError):
            T.validate_prediction_arrays(bad, base_index, 100)
        tail_bad = identity.copy()
        tail_bad[0, 30] = 31
        tail_bad[0, 31] = 30
        with self.assertRaises(ValueError):
            T.validate_prediction_arrays(tail_bad, base_index, 30)
        base_dup = base_index.copy()
        base_dup[0, 1] = base_dup[0, 0]
        with self.assertRaises(ValueError):
            T.validate_prediction_arrays(identity, base_dup, 100)
        base_neg = base_index.copy()
        base_neg[0, 0] = -1
        with self.assertRaises(ValueError):
            T.validate_prediction_arrays(identity, base_neg, 100)
        with self.assertRaises(ValueError):
            T.validate_prediction_arrays(identity.astype(float), base_index, 100)
        # base_order_local 后 70 位不一致
        shifted = identity.copy()
        shifted[0, 30] = 31
        shifted[0, 31] = 30
        head = identity.copy()
        with self.assertRaises(ValueError):
            T.validate_prediction_arrays(head, base_index, 30, base_order_local=shifted)

    # ---- 折分隔离
    def test_fold_isolation_audit(self):
        report = T.check_fold_isolation(self.root, self.cfg)
        self.assertEqual(report['schema'], 'top100-fold-isolation-v1')
        self.assertEqual(len(report['per_fold']), 5)
        for row in report['per_fold']:
            self.assertEqual(row['conversation_intersection'], 0)
            self.assertEqual(row['turns_train'] + row['turns_eval'], 6)
        self.assertEqual(report['domains'][self.domain]['conversations'], 5)
        self.assertEqual(report['domains'][self.domain]['turns'], 6)
        self.assertTrue(report['domains'][self.domain]['oof_checked'])
        self.assertEqual(report['report_hash'],
                         J.fingerprint({k: v for k, v in report.items()
                                        if k != 'report_hash'}))
        # split_conversation_keys / conversation_intersection
        a, b = T.split_conversation_keys(self.fixture['folds'], self.domain, 0)
        self.assertEqual(len(a) + len(b), 5)
        self.assertEqual(len(b), 1)
        self.assertEqual(T.conversation_intersection(a, b), set())

    def test_fold_isolation_rejects_cross_fold_conversation(self):
        folds_path = self.root / 'folds' / 'folds.json'
        folds = J.read_json(folds_path)
        # 把 fold0 的对话复制进 fold1
        conv = folds['folds'][0]['conversations'][self.domain][0]
        folds['folds'][1]['conversations'][self.domain].append(conv)
        payload = {k: v for k, v in folds.items() if k != 'hash'}
        folds['hash'] = J.fingerprint(payload)
        T.atomic_json(folds_path, folds)
        with self.assertRaises(ValueError):
            T.check_fold_isolation(self.root, self.cfg)

    def test_fold_isolation_rejects_wrong_oof_fold(self):
        path = self.root / 'oof' / 'joint_rerank' / f'{self.domain}.npz'
        fold = (self.fixture['fold'] + 1) % 5
        T.atomic_npz(path, scores=self.fixture['scores'],
                     topics=np.asarray(self.fixture['topics'], dtype=str), fold=fold)
        with self.assertRaises(ValueError):
            T.check_fold_isolation(self.root, self.cfg)

    def test_load_baseline_rejects_wrong_fold_assignment(self):
        path = self.root / 'oof' / 'joint_rerank' / f'{self.domain}.npz'
        fold = (self.fixture['fold'] + 1) % 5
        T.atomic_npz(path, scores=self.fixture['scores'],
                     topics=np.asarray(self.fixture['topics'], dtype=str), fold=fold)
        with self.assertRaises(ValueError):
            T.load_baseline(self.root, 'train', self.domain, self.cfg)


if __name__ == '__main__':
    unittest.main()
