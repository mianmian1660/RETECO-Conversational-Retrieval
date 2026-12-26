"""P-dense / P-rrf 换池完整重跑模块的合成单元测试。

覆盖：
- 候选池构建（BGE dense 前 150 与加权 RRF 前 150，不做 BGE 锁定/补位）；
- candidates.jsonl 的 merged_rank、顺序、诚实来源与 candidate_order_hash；
- 旧 150/新 100 文档 ID 映射、按文档 ID 现算标签与旧标签重映射拒绝；
- OOF x150 float64 稳定排序选新百篇（含边界并列）；
- 不规则新池的 pre-BGE 词法/RRF/上下文重算；
- 阶段依赖 gating、失败记录与签名/哈希续跑；
- OOF/TREC 写出与独立校验器格式兼容；
- 模块源码无留出划分路径/读取调用。
"""
from __future__ import annotations

import ast
import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / 'src'))

import common.joint as J  # noqa: E402
import common.top100_ablation as C  # noqa: E402
from pipeline import top100_ablation_full as M  # noqa: E402


class FullModuleTests(unittest.TestCase):
    def test_pool_order_builders(self):
        topics = ['t1', 't2']
        rankings = {
            'schema': 'joint-bge-rankings-v1', 'domain': 'd', 'split': 'train',
            'depth': 200, 'queries_hash': 'qh',
            'views': {
                'full': {
                    t: {'doc_ids': [f'{t}-d{i}' for i in range(160)],
                        'scores': [float(160 - i) for i in range(160)]}
                    for t in topics
                },
                'current': {t: {'doc_ids': [], 'scores': []} for t in topics},
            },
        }
        docs = M.dense_pool_docs_from_rankings(rankings, topics, cap=150)
        self.assertEqual(len(docs), 2)
        self.assertEqual(docs[0][0], 't1-d0')
        self.assertEqual(docs[0][-1], 't1-d149')
        self.assertEqual(docs[1][0], 't2-d0')
        bad = copy.deepcopy(rankings)
        bad['views']['full']['t1']['doc_ids'][1] = bad['views']['full']['t1']['doc_ids'][0]
        with self.assertRaises(ValueError):
            M.dense_pool_docs_from_rankings(bad, topics)
        short = copy.deepcopy(rankings)
        short['views']['full']['t1']['doc_ids'] = short['views']['full']['t1']['doc_ids'][:100]
        short['views']['full']['t1']['scores'] = short['views']['full']['t1']['scores'][:100]
        with self.assertRaises(ValueError):
            M.dense_pool_docs_from_rankings(short, topics)

        # 加权 RRF：严格按 (-Σw/(60+rank), 语料下标) 排序取前 150，无 BGE 锁定
        idxs = np.arange(180, dtype=np.int64)
        scores = np.arange(180, 0, -1, dtype=np.float32)
        views = {
            'b1': (idxs[::-1].copy(), scores[::-1].copy()),
            'df': (idxs.copy(), scores.copy()),
            'b0': (idxs.copy(), scores.copy()),
        }
        weights = {'b1': 1.0, 'df': 1.5}
        res = M.weighted_rrf_pool_from_views(views, weights, rrf_k=60.0, pool_size=150)
        exp_map = {}
        for name, w in weights.items():
            for rank, doc in enumerate(views[name][0].tolist(), 1):
                exp_map[doc] = exp_map.get(doc, 0.0) + w / (60.0 + rank)
        exp = sorted(exp_map.items(), key=lambda x: (-x[1], x[0]))[:150]
        self.assertEqual(res['doc_indices'].tolist(), [d for d, _ in exp])
        np.testing.assert_allclose(res['scores'], [s for _, s in exp], rtol=0, atol=1e-12)
        self.assertEqual(len(set(res['doc_indices'].tolist())), 150)
        # 不足 150 直接失败
        with self.assertRaises(ValueError):
            M.weighted_rrf_pool_from_views({'b1': (np.array([0, 1]), np.array([2.0, 1.0]))},
                                           {'b1': 1.0}, pool_size=150)

    def test_candidate_rows_merged_rank_and_hash(self):
        rows = [
            {'topic': 't1', 'domain': 'bio', 'split': 'train',
             'conversation': 'c1', 'turn': 0, 'depth': 0, 'query': 'q1', 'history': ''},
            {'topic': 't2', 'domain': 'bio', 'split': 'train',
             'conversation': 'c1', 'turn': 1, 'depth': 1, 'query': 'q2', 'history': 'h'},
        ]
        docs = np.asarray([[f'd{i}' for i in range(150)],
                           [f'e{i}' for i in range(150)]], dtype=str)
        cand = M.candidate_rows_for_pool(
            'bio', rows, docs, 'P-dense',
            supplement_label='bge_full_top150', pool_source='dense_full_150')
        self.assertEqual(len(cand), 300)
        by_topic = {t: [] for t in ('t1', 't2')}
        for item in cand:
            by_topic[item['topic']].append(item)
        for topic, expected_docs in (('t1', docs[0].tolist()), ('t2', docs[1].tolist())):
            items = by_topic[topic]
            self.assertEqual([int(x['merged_rank']) for x in items], list(range(1, 151)))
            self.assertEqual([x['doc_id'] for x in items], expected_docs)
            self.assertTrue(all(x['supplement_source'] == 'bge_full_top150' for x in items))
            self.assertFalse(any('bge_top100' == x['supplement_source'] for x in items))
        self.assertEqual(
            J.candidate_order_hash(['t1', 't2'], docs.tolist()),
            J.candidate_order_hash(
                ['t1', 't2'],
                [[x['doc_id'] for x in by_topic['t1']],
                 [x['doc_id'] for x in by_topic['t2']]]))
        # 伪造锁定来源应被拒绝
        with self.assertRaises(M.ProtocolError):
            M.candidate_rows_for_pool('bio', rows, docs, 'P-dense',
                                      supplement_label='bge_top100',
                                      pool_source='dense_full_150')
        dup = docs.copy()
        dup[0, 1] = dup[0, 0]
        with self.assertRaises(ValueError):
            M.candidate_rows_for_pool('bio', rows, dup, 'P-dense',
                                      supplement_label='bge_full_top150',
                                      pool_source='dense_full_150')

    def test_doc_id_label_remap_and_rejections(self):
        topics = ['t1', 't2']
        old = np.asarray([[f'd{i}' for i in range(150)],
                          [f'e{i}' for i in range(150)]], dtype=str)
        new = np.asarray([[f'd{i}' for i in range(50, 200)],
                          [f'e{i}' for i in range(150)]], dtype=str)
        mp = M.map_old_to_new_pool(topics, old, new, allow_missing=True)
        self.assertEqual(mp['old_to_new'][0, 0], -1)
        self.assertEqual(mp['old_to_new'][0, 50], 0)
        self.assertEqual(mp['old_to_new'][1, 0], 0)
        self.assertEqual(mp['new_to_old'][0, 0], 50)

        qrels = {'t1': {'d0': 1, 'd149': 1, 'd999': 1}, 't2': {'e10': 0}}
        y, R, H = M.build_labels_from_qrels('bio', topics, old, qrels)
        self.assertEqual(R.tolist(), [3, 0])
        self.assertEqual(H.tolist(), [2, 0])
        self.assertEqual(y[0, 0], 1)
        self.assertEqual(y[0, 149], 1)
        # 同一批文档换序后标签必须跟文档 ID 走，不跟旧位置走
        perm = np.asarray([old[0][::-1], old[1][::-1]], dtype=str)
        y2, R2, H2 = M.build_labels_from_qrels('bio', topics, perm, qrels)
        self.assertEqual(y2[0, 0], 1)       # d149
        self.assertEqual(y2[0, 149], 1)     # d0
        self.assertEqual(y2[0, 1], 0)
        np.testing.assert_array_equal(R, R2)
        np.testing.assert_array_equal(H, H2)

        # 旧标签重映射：可对完全已知的换序池按文档 ID 对齐
        remapped = M.remap_labels_by_doc_ids(
            topics, topics, old, perm, y, R, H)
        self.assertEqual(remapped['y'][0, 0], 1)
        self.assertEqual(remapped['y'][0, 149], 1)
        self.assertEqual(remapped['y'][0, 1], 0)
        # 新池含旧池不存在的文档时必须拒绝，不能按位置搬旧标签
        with self.assertRaises(M.LabelRemapError):
            M.remap_labels_by_doc_ids(topics, topics, old, new, y, R, H)
        # topic 顺序不一致 / 重复文档 / 不一致高度均拒绝
        with self.assertRaises(M.LabelRemapError):
            M.remap_labels_by_doc_ids(['t2', 't1'], topics, old, perm, y, R, H)
        dup = perm.copy()
        dup[0, 1] = dup[0, 0]
        with self.assertRaises(ValueError):
            M.remap_labels_by_doc_ids(topics, topics, old, dup, y, R, H)
        bad_H = H.copy()
        bad_H[0] += 1
        with self.assertRaises(ValueError):
            M.validate_label_arrays(topics, y, R, bad_H)
        # qrels 中未入池正例计入 R 但不进入 y/H
        self.assertEqual(int(R[0]), 3)
        self.assertEqual(int(H[0]), 2)

    def test_select_new_baseline_stable_float64_tie(self):
        x = np.zeros((1, 150), dtype=np.float32)
        x[0, :99] = np.asarray([1000.0 - i for i in range(99)], dtype=np.float32)
        # 第 100 名边界：位置 99 与 100 精确并列，位置 101 更小；稳定排序应取 99
        x[0, 99] = 50.0
        x[0, 100] = 50.0
        x[0, 101] = 49.0
        x[0, 102:] = 0.0
        g = (x + 1000.0).astype(np.float32)
        p = (x + 2000.0).astype(np.float32)
        docs = np.asarray([[f'doc{i}' for i in range(150)]], dtype=str)
        sel = M.select_new_baseline_from_x(x, g, p, docs)
        self.assertEqual(sel['base_index'].shape, (1, 100))
        self.assertEqual(int(sel['base_index'][0, 99]), 99)
        self.assertEqual(int(sel['base_index'][0, 98]), 98)
        self.assertEqual(sel['doc_ids'][0, 99], 'doc99')
        self.assertEqual(sel['doc_ids'][0, 0], 'doc0')
        self.assertTrue(np.all(np.diff(sel['x'][0].astype(np.float64)) <= 0))
        np.testing.assert_allclose(sel['g'][0, 0], g[0, 0])
        np.testing.assert_allclose(sel['p'][0, 99], p[0, 99])
        # x/g/p 非有限值拒绝
        bad = x.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            M.select_new_baseline_from_x(bad, g, p, docs)

    def test_pre_bge_bundle_recomputed_for_new_pool(self):
        corpus_ids = [f'd{i}' for i in range(320)]
        corpus_texts = [('apple banana ' if i % 2 == 0 else 'cherry date ') + f'doc{i}'
                        for i in range(320)]
        rows = [
            {'split': 'train', 'domain': 'dom', 'conversation': 'c1', 'turn': 0,
             'topic': 't1', 'depth': 0, 'query': 'apple', 'history': ''},
            {'split': 'train', 'domain': 'dom', 'conversation': 'c1', 'turn': 1,
             'topic': 't2', 'depth': 1, 'query': 'cherry',
             'history': 'Q: apple\nA: banana'},
        ]
        bge_docs = corpus_ids[:300]
        views_full, views_cur = {}, {}
        for r in rows:
            t = r['topic']
            views_full[t] = {'doc_ids': list(bge_docs),
                             'scores': [float(300 - i) for i in range(300)]}
            views_cur[t] = {'doc_ids': list(reversed(bge_docs)),
                            'scores': [float(i + 1) for i in range(300)]}
        rankings = {
            'schema': 'joint-bge-rankings-v1', 'domain': 'dom', 'split': 'train',
            'depth': 300, 'queries_hash': J.query_keys_hash(rows),
            'views': {'full': views_full, 'current': views_cur},
        }

        class FakeLexical:
            def __init__(self, ids):
                self.ids = list(ids)
                self.lookup = {d: i for i, d in enumerate(ids)}

            def scores(self, text):
                arr = np.zeros(len(self.ids), dtype=np.float32)
                if 'apple' in str(text):
                    for i in range(100):
                        arr[i] = float(100 - i)
                if 'cherry' in str(text):
                    for i in range(50, 150):
                        arr[i] = float(100 - (i - 50))
                return arr

        cfg = {
            'hybrid': {
                'depth': 300, 'rrf_k': 60.0, 'primary_pool_depth': 100,
                'weights_first_turn': {'b1': 1.0, 'df': 1.5},
                'weights_follow_up': {'b1': 0.8, 'b0': 0.4, 'bl': 0.4,
                                      'df': 1.5, 'dc': 0.7},
            },
            'candidate': {'pool_size': 150, 'locked_bge': 100, 'hybrid_supplement': 50},
        }
        docs150 = np.asarray([[f'd{(i * 100 + j) % 320}' for j in range(150)]
                              for i in range(2)], dtype=str)
        b = M.build_pre_bge_bundle(
            domain='dom', rows=rows, docs150=docs150, corpus_ids=corpus_ids,
            corpus_texts=corpus_texts, rankings=rankings,
            lexical=FakeLexical(corpus_ids), cfg=cfg)
        from retrieval import joint_hybrid as H
        self.assertEqual(b['features'].shape, (2, 150, len(H.PRE_BGE_COLUMNS)))
        self.assertEqual(b['context'].shape, (2, len(H.CONTEXT_COLUMNS)))
        self.assertTrue(np.isfinite(b['features'][b['mask']]).all())
        self.assertTrue(np.isnan(b['features'][~b['mask']]).all())
        self.assertTrue(np.isfinite(b['context']).all())
        self.assertEqual(len(b['rrf_top5']['t1']), 5)
        # 特征行顺序必须与输入池 docs150 一致（不能按旧 150 索引）
        self.assertEqual(b['rrf_top5']['t1'][0], 'd0')

    def test_stage_gating_resume_and_no_fake_outputs(self):
        cfg = C.load_config()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # features 依赖 bge 阶段元数据，缺依赖必须明确失败并留下状态，不生成伪造产物
            with self.assertRaises(M.StageExecutionError) as cm:
                M.stage_features(root, cfg, 'P-dense', domains=['biology'])
            self.assertIn('biology', cm.exception.failures)
            status_p = root / 'full' / 'P-dense' / 'status.json'
            self.assertTrue(status_p.is_file())
            status = J.read_json(status_p)
            rec = status['stages']['features']['domains']['biology']
            self.assertEqual(rec['status'], 'failed')
            self.assertIn('MissingDependencyError', rec['error'])
            self.assertFalse((root / 'oof' / 'P-dense' / 'biology.npz').exists())
            self.assertTrue((root / 'jobs' / 'ledger.jsonl').is_file())
            self.assertTrue(any((root / 'tasks').glob('full__P-dense__features__biology.json')))

            # 签名/哈希续跑：匹配才复用；签名或文件变化必须拒绝静默覆盖
            work = M.work_dir(root, 'P-dense')
            work.mkdir(parents=True, exist_ok=True)
            f1 = work / 'probe.txt'
            f1.write_text('ok', encoding='utf-8')
            meta_p = M.stage_meta_path(work, 'probe', 'x')
            sig = 'sig-1'
            M._write_stage_meta(meta_p, sig, root, [f1], {'stage': 'probe'})
            hit = M._check_resume(meta_p, sig, root, resume=True)
            self.assertIsNotNone(hit)
            self.assertEqual(hit['signature'], sig)
            with self.assertRaises(RuntimeError):
                M._check_resume(meta_p, 'sig-2', root, resume=True)
            f1.write_text('corrupted', encoding='utf-8')
            with self.assertRaises(RuntimeError):
                M._check_resume(meta_p, sig, root, resume=True)

            # CLI plan --dry-run 只读
            before = sorted(p.relative_to(root).as_posix() for p in root.rglob('*'))
            plan = M.run_cli(['--root', str(root), '--id', 'P-dense',
                              '--stage', 'plan', '--dry-run'])
            after = sorted(p.relative_to(root).as_posix() for p in root.rglob('*'))
            self.assertEqual(before, after)
            self.assertEqual(plan['pool_condition'], 'R-dense')
            self.assertTrue(plan['no_heldout_split_access'])

    def test_oof_writer_validator_and_rebuild_pool_compat(self):
        cfg = C.load_config()
        row = C.row_by_id(cfg, 'P-dense')
        params = C.resolve_params(cfg, row)
        topics = ['t1', 't2']
        docs = np.asarray([[f'd{i}' for i in range(150)],
                           [f'e{i}' for i in range(150)]], dtype=str)
        base_index = np.asarray([list(range(100)), [150 - 100 + i for i in range(100)]],
                                dtype=np.int64)
        doc_ids = np.asarray([[docs[i, base_index[i, j]] for j in range(100)]
                              for i in range(2)], dtype=str)
        base_score = np.asarray([np.linspace(10.0, 1.0, 100, dtype=np.float32),
                                 np.linspace(9.0, 0.0, 100, dtype=np.float32)])
        rng = np.random.default_rng(0)
        final_score = rng.normal(size=(2, 100)).astype(np.float32)
        order_local = np.argsort(-final_score.astype(np.float64), axis=1, kind='stable')
        # 用与保存 float32 一致的顺序避免测试自身引入并列翻转
        order_local = np.argsort(-final_score, axis=1, kind='stable')
        final_score_saved = final_score.copy()
        for i in range(2):
            final_score_saved[i] = final_score_saved[i, order_local[i]]
        # 上面重排不是写接口语义；恢复为标准有序矩阵：J 在基线位置上，order 指向它
        final_score = final_score_saved
        order_local = np.argsort(-final_score, axis=1, kind='stable')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.object(M.C, 'row_signature', return_value='rowsig'):
                written = M._write_final_oof_domain(
                    root, cfg, row, 'P-dense', 'biology', topics=topics,
                    conversation=['c1', 'c1'], turn=[0, 1], fold=[0, 1],
                    base_index=base_index, doc_ids=doc_ids,
                    base_score=base_score, final_score=final_score,
                    order_local=order_local, params=params,
                    counts={'rows': 2, 'order_mode': 'full'},
                    query_hash='qh', candidate_hash='ch', source_meta={'test': True})
                # rebuild pool 映射文件（评测模块读取格式）
                rb = root / 'shared' / 'rebuild' / 'P-dense' / 'biology'
                rb.mkdir(parents=True, exist_ok=True)
                rows = []
                for i, topic in enumerate(topics):
                    for j, d in enumerate(docs[i].tolist()):
                        rows.append({'topic': topic, 'doc_id': d,
                                     'merged_rank': j + 1, 'supplement_source': 'bge_full_top150'})
                J.atomic_jsonl(rb / 'candidates.jsonl', rows)
                val = M._load_and_validate_oof_domain(root, cfg, row, 'P-dense', 'biology')
                self.assertEqual(val['rows'], 2)
                import evaluation.top100_ablation as E
                pool, src = E._load_rebuild_pool(
                    root, 'P-dense', 'biology', topics, 150,
                    {'candidate_pool_path': 'shared/rebuild/P-dense/biology/candidates.jsonl'})
                self.assertIsNotNone(pool)
                self.assertEqual(Path(src).resolve(), (
                    root / 'shared/rebuild/P-dense/biology/candidates.jsonl').resolve())
                for i, topic in enumerate(topics):
                    want = [pool[topic][int(bi)] for bi in base_index[i].tolist()]
                    self.assertEqual([str(x) for x in doc_ids[i].tolist()], want)
                # TREC 行数与内容已由独立校验器接受
                trec_lines = written['trec'].read_text(encoding='utf-8').splitlines()
                self.assertEqual(len(trec_lines), 200)

    def test_compose_domain_synthetic_end_to_end(self):
        cfg = C.load_config()
        row = C.row_by_id(cfg, 'P-dense')
        params = C.resolve_params(cfg, row)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = M.work_dir(root, 'P-dense')
            M._ensure_dirs(work)
            domain, n = 'dom', 2
            topics = ['t1', 't2']
            queries = [
                {'split': 'train', 'domain': domain, 'conversation': 'c1',
                 'turn': 0, 'topic': 't1', 'depth': 0, 'query': 'q1', 'history': ''},
                {'split': 'train', 'domain': domain, 'conversation': 'c1',
                 'turn': 1, 'topic': 't2', 'depth': 1, 'query': 'q2',
                 'history': 'Q: q1\nA: a1'},
            ]
            ddir = M.domain_dir(work, domain)
            ddir.mkdir(parents=True, exist_ok=True)
            J.atomic_json(ddir / 'queries.json', queries)
            docs150 = np.asarray([[f'd{i}' for i in range(150)],
                                  [f'e{i}' for i in range(150)]], dtype=str)
            rows = []
            for i, q in enumerate(queries):
                for j, doc in enumerate(docs150[i].tolist()):
                    rows.append({
                        'schema': 'joint-candidate-v1', 'split': 'train',
                        'domain': domain, 'conversation': 'c1', 'turn': q['turn'],
                        'topic': q['topic'], 'doc_id': doc, 'merged_rank': j + 1,
                        'supplement_source': 'bge_full_top150'})
            J.atomic_jsonl(ddir / 'candidates.jsonl', rows)
            qh = J.query_keys_hash(queries)
            ch = J.candidate_order_hash(topics, docs150.tolist())
            J.atomic_json(ddir / 'candidates.meta.json', {
                'schema': 'joint-candidates-meta-v1', 'split': 'train',
                'domain': domain, 'query_hash': qh, 'candidate_hash': ch,
                'n_queries': n, 'pool_size': 150})
            folds_payload = {
                'schema': 'joint-folds-v1', 'seed': 42, 'n_folds': 5,
                'group_key': ['domain', 'conversation'],
                'folds': [
                    {'fold': f,
                     'conversations': {domain: ['c1'] if f == 0 else []},
                     'topics': {domain: topics if f == 0 else []},
                     'turns': {domain: 2 if f == 0 else 0}}
                    for f in range(5)],
                'per_domain': {domain: {'conversations': 1, 'turns': 2,
                                        'fold_turns': [2, 0, 0, 0, 0]}},
            }
            folds_payload['hash'] = J.fingerprint(folds_payload)
            J.atomic_json(work / 'folds' / 'folds.json', folds_payload)
            x150 = np.tile(np.linspace(100, 0, 150, dtype=np.float32), (n, 1))
            g150 = (x150 - 1.0).astype(np.float32)
            p150 = (x150 + 5.0).astype(np.float32)
            J.atomic_npz(ddir / 'features_lighton.npz',
                         raw_diff=p150, features=np.zeros((n, 150, 5), np.float32),
                         mask=np.ones((n, 150, 5), bool),
                         best_chunk=np.zeros((n, 150), np.int32))
            J.atomic_json(ddir / 'features_lighton.meta.json',
                          {'query_hash': qh, 'candidate_hash': ch})
            oof_p = work / 'oof' / 'joint_rerank' / f'{domain}.npz'
            J.atomic_npz(oof_p, topics=np.asarray(topics), scores=x150,
                         x150=x150, g150=g150, fold=np.zeros(n, np.int32))
            J.atomic_json(oof_p.with_suffix('.meta.json'),
                          {'npz_sha256': J.sha256_file(oof_p)})
            I = np.tile(np.arange(100, dtype=np.int64), (n, 1))
            new_docs = docs150[:, :100]
            ad = work / 'scores' / 'P-dense' / 'adapter_t'
            ad.mkdir(parents=True, exist_ok=True)
            t = np.random.default_rng(0).normal(size=(n, 100)).astype(np.float32)
            J.atomic_npz(ad / f'{domain}.npz', topics=np.asarray(topics),
                         doc_ids=new_docs, base_index=I, raw_score=t)
            J.atomic_json(ad / f'{domain}.meta.json',
                          {'npz_sha256': J.sha256_file(ad / f'{domain}.npz')})
            for vid in M.VIEW_IDS:
                vd = work / 'views' / 'train' / vid
                vd.mkdir(parents=True, exist_ok=True)
                vp = vd / f'{domain}.npz'
                J.atomic_npz(vp, topics=np.asarray(topics),
                             raw_score=np.random.default_rng(1).normal(size=(n, 30)).astype(np.float32),
                             base_index=I[:, :30], doc_ids=new_docs[:, :30])
                J.atomic_json(vp.with_suffix('.meta.json'), {'truncated_pairs': 0})
            old_docs = np.asarray([[f'x{i}' for i in range(150)],
                                   [f'y{i}' for i in range(150)]], dtype=str)
            mp = M.map_old_to_new_pool(topics, old_docs, docs150)
            J.atomic_npz(work / 'mapping' / 'pool' / f'{domain}.npz',
                         topics=np.asarray(topics), old_doc_ids=old_docs,
                         new_doc_ids=docs150, old_to_new=mp['old_to_new'],
                         new_to_old=mp['new_to_old'])
            with mock.patch.object(M.C, 'row_signature', return_value='rowsig'):
                res = M._compose_domain(work, root, cfg, 'P-dense', row, params, domain)
                val = M._load_and_validate_oof_domain(
                    root, cfg, row, 'P-dense', domain)
            self.assertEqual(val['rows'], 2)
            self.assertEqual(res['turns'], 2)
            mp_out = work / 'mapping' / f'{domain}.npz'
            self.assertTrue(mp_out.is_file())
            with np.load(mp_out, allow_pickle=False) as z:
                self.assertEqual(z['old_to_new100_pos'].shape, (2, 150))
                self.assertEqual(z['base_index'].shape, (2, 100))
            rb = root / 'shared' / 'rebuild' / 'P-dense' / domain / 'candidates.jsonl'
            self.assertTrue(rb.is_file())
            # 协议参数被改动必须拒绝
            bad_params = dict(params)
            bad_params['wT'] = 0.3
            with self.assertRaises(M.ProtocolError):
                M._validate_canonical_pool_params(bad_params, 'P-dense')

    def test_no_heldout_split_paths_or_calls(self):
        path = ROOT / 'src' / 'pipeline' / 'top100_ablation_full.py'
        source = path.read_text(encoding='utf-8')
        tree = ast.parse(source)
        forbidden_literals = (
            'predictions/', 'labels/dev', 'shared/dev', 'qrels_dev',
            'benchmark_dev', 'labels_dev', '/dev/', 'dev/predictions',
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                text = node.value
                self.assertNotEqual(text.strip(), 'dev')
                self.assertFalse(text.endswith('/dev'))
                for token in forbidden_literals:
                    self.assertNotIn(token, text)
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == 'split' and isinstance(kw.value, ast.Constant):
                        self.assertEqual(kw.value.value, 'train')
                    if kw.arg == 'include_dev' and isinstance(kw.value, ast.Constant):
                        self.assertIs(kw.value.value, False)
        # 只允许显式 include_dev=False 的形式出现，不允许任何读取留出标签的路径
        self.assertNotIn("split='dev'", source)
        self.assertNotIn('split="dev"', source)


if __name__ == '__main__':
    unittest.main()
