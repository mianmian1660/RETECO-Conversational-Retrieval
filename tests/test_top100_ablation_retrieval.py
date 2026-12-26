"""R 覆盖诊断（top100_ablation_retrieval）合成单元测试。

约束：
- 全部使用临时目录、合成语料/qrels/旧 S 布局与假词法评分；不连接服务器、
  不读取真实数据集、不加载 BGE/LightOn 模型；
- 不修改仓库配置或其他文件；
- 覆盖 RRF/零分补位纯函数、R-base 与旧函数重放、五项覆盖条件、指标上限与
  补位披露、A000/A111 补位跟踪、resume 签名/哈希、无 Dev 路径与 CLI。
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import common.base as C  # noqa: E402
import common.joint as J  # noqa: E402
import common.top100 as T  # noqa: E402
from retrieval import joint_hybrid as H  # noqa: E402
from retrieval import top100_ablation_retrieval as R  # noqa: E402


class FakeLexical:
    """只对前 n_positive 篇文档给正分的确定性词法索引替身。"""

    def __init__(self, ids, texts=None, n_positive=100):
        self.ids = list(ids)
        self.lookup = {d: i for i, d in enumerate(self.ids)}
        self.n_positive = int(n_positive)
        self.calls = 0

    def scores(self, query):
        self.calls += 1
        arr = np.zeros(len(self.ids), dtype=np.float32)
        if not str(query or '').strip():
            return arr
        k = min(self.n_positive, len(self.ids))
        if k > 0:
            arr[:k] = np.linspace(3.0, 1.0, k, dtype=np.float32)
        return arr


def _cfg(data_root: Path, domains: list[str]) -> dict:
    cfg = {
        'domains': list(domains),
        'data_root': str(data_root),
        'candidate': {
            'pool_size': 150, 'locked_bge': 100,
            'hybrid_supplement': 50, 'depth': 300,
        },
        'hybrid': {
            'rrf_k': 60,
            'depth': 300,
            'weights_first_turn': {'b1': 1.0, 'df': 1.5},
            'weights_follow_up': {'b1': 0.8, 'b0': 0.4, 'bl': 0.4,
                                  'df': 1.5, 'dc': 0.7},
            'views': ['b1', 'b0', 'bl', 'df', 'dc'],
            'lexical_index_root': 'runs/method-sweep-20261202',
            'supplement_order': ['hunter_rrf', 'hunter_extended_views', 'bge_101_plus'],
        },
        'ablation': {
            'coverage': {'lex_zero_padding': R.DEFAULT_LEX_PADDING_POLICY},
        },
        'coverage_only': [copy.deepcopy(r) for r in R.DEFAULT_COVERAGE_ROWS],
    }
    return cfg


def _queries_rows(domain: str, n_turns: int = 2) -> list[dict]:
    rows = []
    for turn_idx in range(n_turns):
        turn = turn_idx + 1
        history = '' if turn_idx == 0 else f'User: prior {turn_idx}\nAssistant: answer {turn_idx}'
        rows.append({
            'split': 'train', 'domain': domain, 'conversation': 'c1',
            'turn': turn, 'topic': f'c1_turn_{turn}', 'depth': turn_idx,
            'query': f'what is {domain} topic {turn}',
            'history': history,
        })
    return rows


def _bge_payload(domain: str, rows: list[dict], ids: list[str]) -> dict:
    full_docs = [ids[i] for i in range(300)]
    current_docs = [ids[(i + 20) % len(ids)] for i in range(300)]
    scores = [300.0 - i for i in range(300)]
    views = {'full': {}, 'current': {}}
    for row in rows:
        t = row['topic']
        views['full'][t] = {
            'doc_ids': list(full_docs), 'scores': list(scores),
            'best_chunk': [0] * 300, 'chunk_counts': [1] * 300,
        }
        views['current'][t] = {
            'doc_ids': list(current_docs), 'scores': list(scores),
            'best_chunk': [0] * 300, 'chunk_counts': [1] * 300,
        }
    return {
        'schema': 'joint-bge-rankings-v1',
        'domain': domain, 'split': 'train',
        'queries_hash': J.query_keys_hash(rows),
        'depth': 300, 'views': views,
    }


def _select_old_candidates(cfg: dict, rows: list[dict], ids: list[str],
                           rankings: dict, lexical: FakeLexical):
    """用旧 joint_hybrid.select_candidate_pool 生成 R-base 候选表（测试夹具）。"""
    idx_map = {d: i for i, d in enumerate(ids)}
    cand_rows = []
    docs150 = []
    sources = []
    for row in rows:
        t = row['topic']
        fs = H._lexical_scores_safe(lexical, C.full_query(dict(row)), len(ids))
        qs = H._lexical_scores_safe(lexical, str(row['query']), len(ids))
        last = H.extract_last_turn(str(row.get('history') or ''))
        qls = (H._lexical_scores_safe(lexical, H.query_with_last_turn(row), len(ids))
               if last else qs)
        df_entry = rankings['views']['full'][t]
        dc_entry = rankings['views']['current'][t]
        df_idx = np.asarray([idx_map[d] for d in df_entry['doc_ids']], dtype=np.int32)
        df_sc = np.asarray(df_entry['scores'], dtype=np.float32)
        dc_idx = np.asarray([idx_map[d] for d in dc_entry['doc_ids']], dtype=np.int32)
        dc_sc = np.asarray(dc_entry['scores'], dtype=np.float32)
        views_topk = {
            'b1': H._topk_1d(fs, 300, positive_only=True),
            'b0': H._topk_1d(qs, 300, positive_only=True),
            'bl': H._topk_1d(qls, 300, positive_only=True),
            'df': (df_idx, df_sc), 'dc': (dc_idx, dc_sc),
        }
        fusion = H.select_candidate_pool(
            views_topk=views_topk, bge_full=(df_idx, df_sc),
            depth_turn=int(row['depth']),
            weights_t1=cfg['hybrid']['weights_first_turn'],
            weights_t2=cfg['hybrid']['weights_follow_up'],
            rrf_k=60.0, pool_size=150, locked_bge=100,
            supplement_count=50, primary_pool_depth=100,
            retrieval_depth=300,
        )
        selected = fusion['selected']
        row_docs, row_srcs = [], []
        for rank, sel in enumerate(selected, 1):
            doc_id = ids[int(sel['doc_idx'])]
            source = str(sel['supplement_source'])
            cand_rows.append({
                'schema': 'joint-candidate-v1', 'split': 'train',
                'domain': row['domain'], 'conversation': row['conversation'],
                'turn': row['turn'], 'topic': t, 'doc_id': doc_id,
                'merged_rank': rank, 'supplement_source': source,
            })
            row_docs.append(doc_id)
            row_srcs.append(source)
        docs150.append(row_docs)
        sources.append(row_srcs)
    return cand_rows, docs150, sources


def make_domain(tmp: Path, cfg: dict, domain: str, *, n_turns: int = 2,
                n_docs: int = 320) -> dict:
    """构造一个合成域：语料、Train qrels、旧 S 查询/候选/BGE 排名/Train 标签。"""
    data_root = Path(cfg['data_root'])
    S = tmp / 'S'
    ddir = data_root / domain
    sdir = S / 'shared' / 'train' / domain
    ldir = S / 'labels' / 'train'
    for p in (ddir, sdir, ldir):
        p.mkdir(parents=True, exist_ok=True)

    ids = [f'{domain}_d{i}' for i in range(n_docs)]
    texts = [f'{domain} document {i} alpha beta gamma' for i in range(n_docs)]
    with (ddir / 'documents.jsonl').open('w', encoding='utf-8') as f:
        for doc_id, text in zip(ids, texts):
            f.write(json.dumps({'doc_id': doc_id, 'content': text}, ensure_ascii=False) + '\n')

    rows = _queries_rows(domain, n_turns=n_turns)
    topics = [r['topic'] for r in rows]
    J.atomic_json(sdir / 'queries.json', rows)
    rankings = _bge_payload(domain, rows, ids)
    J.atomic_json(sdir / 'bge_rankings.json', rankings)

    lexical = FakeLexical(ids, texts, n_positive=100)
    cand_rows, docs150, sources = _select_old_candidates(cfg, rows, ids, rankings, lexical)
    J.atomic_jsonl(sdir / 'candidates.jsonl', cand_rows)
    J.atomic_json(sdir / 'candidates.meta.json', {
        'schema': 'joint-candidates-meta-v1',
        'domain': domain, 'split': 'train',
        'query_hash': J.query_keys_hash(rows),
        'candidate_hash': J.candidate_order_hash(topics, docs150),
        'pool_size': 150,
    })

    # 正例：ids[0]（锁定文档）、ids[120]/ids[121]（R-base 补位且位于 R-lex 补位尾部）、
    # ids[310]（池外正例，用于检验 R 分母与上限）。第 1 轮及以后留 R=0。
    positives = []
    qrels_lines = []
    id_to_idx = {d: i for i, d in enumerate(ids)}
    for ti, topic in enumerate(topics):
        if ti == 0:
            pos = {ids[0], ids[120], ids[121], ids[310]}
        else:
            pos = set()
        positives.append(frozenset(pos))
        for d in sorted(pos):
            qrels_lines.append(f'{topic} 0 {d} 1')
    (ddir / 'qrels_train.txt').write_text('\n'.join(qrels_lines) + '\n', encoding='utf-8')
    # 故意放置一个含哨兵的 dev qrels；正确实现不得读取它。
    (ddir / 'qrels_dev.txt').write_text(
        '\n'.join(f'{t} 0 {ids[5]} 1' for t in topics) + '\n', encoding='utf-8')

    y = np.zeros((len(topics), 150), dtype=np.uint8)
    Rv = np.zeros(len(topics), dtype=np.int32)
    for i, (topic, pos) in enumerate(zip(topics, positives)):
        Rv[i] = len(pos)
        for j, d in enumerate(docs150[i]):
            y[i, j] = 1 if d in pos else 0
    Hv = y.sum(axis=1, dtype=np.int32)
    label_sha = J.fingerprint({
        'domain': domain, 'topics': topics,
        'y': y.tolist(), 'R': Rv.tolist(), 'H': Hv.tolist(),
    })
    J.atomic_npz(
        ldir / f'{domain}.npz',
        topics=np.asarray(topics, dtype=str),
        y=y, R=Rv, H=Hv,
        label_sha=np.asarray([label_sha], dtype=str),
    )
    return {
        'domain': domain, 'ids': ids, 'texts': texts, 'rows': rows,
        'topics': topics, 'docs150': docs150, 'sources': sources,
        'positives': positives, 'S': S, 'data_root': data_root,
        'lexical': lexical, 'rankings': rankings,
    }


def _write_config(cfg: dict, path: Path) -> dict:
    J.atomic_json(path, cfg)
    out = J.read_json(path)
    out['_config_path'] = str(path)
    return out


def _make_pools(fixture: dict, cfg: dict) -> dict:
    S = fixture['S']
    domain = fixture['domain']
    inputs = R.load_domain_inputs(cfg, S, domain)
    picked = {}
    lexical = FakeLexical(fixture['ids'], fixture['texts'], n_positive=100)
    for cid in R.CONDITION_IDS:
        picked[cid] = R.pool_for_condition(
            cid, inputs, cfg, lexical=lexical,
            cache_dir=None)
    return picked


def _write_oof_prediction(pred_root: Path, condition_id: str, domain: str,
                          top_docs_per_turn: list[list[str]]) -> Path:
    n = len(top_docs_per_turn)
    # 每轮 100 篇唯一文档；order_local=identity；doc_ids 即最终顺序。
    doc_mat = np.asarray([row[:100] for row in top_docs_per_turn], dtype=str)
    if doc_mat.shape != (n, 100):
        raise ValueError('每轮需要 100 篇文档')
    path = pred_root / 'oof' / condition_id / f'{domain}.npz'
    path.parent.mkdir(parents=True, exist_ok=True)
    J.atomic_npz(
        path,
        topics=np.asarray([f'c1_turn_{i + 1}' for i in range(n)], dtype=str),
        doc_ids=doc_mat,
        order_local=np.tile(np.arange(100, dtype=np.int64), (n, 1)),
    )
    return path


class PureHelperTests(unittest.TestCase):
    def test_rrf_matches_select_candidate_pool_and_ties(self):
        rng = np.random.default_rng(7)
        n_docs = 220
        views = {}
        for name in ('b1', 'b0', 'bl', 'df', 'dc'):
            docs = rng.permutation(n_docs)[:200].astype(np.int32)
            scores = rng.normal(size=200).astype(np.float32)
            views[name] = (docs, scores)
        weights_t2 = {'b1': 0.8, 'b0': 0.4, 'bl': 0.4, 'df': 1.5, 'dc': 0.7}
        res = R.rrf_top150(views, weights_t2, rrf_k=60.0, depth=150)
        fusion = H.select_candidate_pool(
            views_topk={k: views[k] for k in ('b1', 'b0', 'bl', 'df', 'dc')},
            bge_full=views['df'], depth_turn=1,
            weights_t1={'b1': 1.0, 'df': 1.5},
            weights_t2=weights_t2, rrf_k=60.0,
            pool_size=150, locked_bge=100, supplement_count=50,
        )
        expected = fusion['rrf_ranked'][:150]
        self.assertEqual([int(x) for x in res['doc_indices'].tolist()],
                         [int(d) for d, _ in expected])
        self.assertTrue(np.allclose(res['scores'],
                                    np.asarray([s for _, s in expected], dtype=np.float64),
                                    rtol=0, atol=1e-15))
        # 同分并列：较小语料下标在前。
        tie_views = {
            'b1': (np.asarray([5, 2, 9], dtype=np.int32),
                   np.asarray([1.0, 1.0, 1.0], dtype=np.float32)),
        }
        tie = R.rrf_top150(tie_views, {'b1': 1.0}, rrf_k=60.0, depth=3)
        self.assertEqual(tie['doc_indices'].tolist(), [5, 2, 9])
        tie2 = R.rrf_top150({
            'b1': (np.asarray([4], dtype=np.int32), np.asarray([1.0], dtype=np.float32)),
            'df': (np.asarray([2], dtype=np.int32), np.asarray([1.0], dtype=np.float32)),
        }, {'b1': 1.0, 'df': 1.0}, rrf_k=60.0, depth=2)
        self.assertEqual(tie2['doc_indices'].tolist(), [2, 4])

    def test_bm25_top150_padded_order_and_errors(self):
        scores = np.asarray([0.0, 2.0, 2.0, 1.0, 0.0, 0.0], dtype=np.float32)
        ids = ['a', 'b', 'c', 'd', 'e', 'f']
        out = R.bm25_top150_padded(scores, ids, docs=None, limit=5)
        self.assertEqual(out['docs'], ['b', 'c', 'd', 'a', 'e'])
        self.assertEqual(out['unpadded_docs'], ['b', 'c', 'd'])
        self.assertEqual(out['padded_docs'], ['a', 'e'])
        self.assertEqual(out['padded_count'], 2)
        self.assertEqual(out['unpadded_len'], 3)
        self.assertEqual(out['positive_total'], 3)
        # 正分足够时零补位。
        out2 = R.bm25_top150_padded(scores, ids, docs=None, limit=3)
        self.assertEqual(out2['docs'], ['b', 'c', 'd'])
        self.assertEqual(out2['padded_count'], 0)
        # 给定已排序 docs 时只补位，不改正分列表顺序。
        out3 = R.bm25_top150_padded(scores, ids, docs=['d', 'b'], limit=4)
        self.assertEqual(out3['docs'], ['d', 'b', 'a', 'e'])
        # 零分候选不足 -> 显式报错；负分拒绝。
        with self.assertRaises(ValueError):
            R.bm25_top150_padded(scores, ids, docs=None, limit=7)
        with self.assertRaises(ValueError):
            R.bm25_top150_padded(np.asarray([0.0, -1.0]), ['a', 'b'], None, limit=2)
        with self.assertRaises(ValueError):
            R.bm25_top150_padded(scores, ids[:5], docs=None, limit=5)


class FixtureTests(unittest.TestCase):
    def setUp(self):
        self.tmp_obj = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmp_obj.name)
        self.domain = 'toy'
        self.cfg = _cfg(self.tmp / 'data', [self.domain])
        self.cfg = _write_config(self.cfg, self.tmp / 'config.json')
        self.fx = make_domain(self.tmp, self.cfg, self.domain, n_turns=2)

    def tearDown(self):
        self.tmp_obj.cleanup()

    def test_load_domain_inputs_validations_and_alignment(self):
        fx = self.fx
        inputs = R.load_domain_inputs(self.cfg, fx['S'], self.domain)
        self.assertEqual(inputs['topics'], fx['topics'])
        self.assertEqual(inputs['corpus_ids'], fx['ids'])
        self.assertEqual(len(inputs['bge_views']['full'][fx['topics'][0]]['doc_ids']), 300)
        self.assertTrue(all(d in inputs['doc_index'] for d in fx['ids']))
        labels = inputs['labels']
        self.assertEqual(labels['R'].tolist(), [4, 0])
        self.assertEqual(labels['H'].tolist(), [3, 0])  # ids[310] 不在池内
        self.assertEqual(len(inputs['positives'][0]), 4)
        self.assertEqual(inputs['positives'][1], frozenset())
        self.assertEqual(inputs['candidates']['candidate_hash'],
                         J.candidate_order_hash(fx['topics'], fx['docs150']))
        # 标签 y/R/H 与 qrels 对齐：向 labels train npz 注入错误应失败。
        bad_S = self.tmp / 'bad_S'
        bad_S.mkdir()
        # 复制共享目录与标签，然后改 R；用 shutil 避免复杂重新构造。
        import shutil
        shutil.copytree(fx['S'] / 'shared', bad_S / 'shared')
        (bad_S / 'labels' / 'train').mkdir(parents=True)
        with np.load(fx['S'] / 'labels' / 'train' / f'{self.domain}.npz', allow_pickle=True) as z:
            arrays = {k: z[k] for k in z.files}
        arrays['R'] = arrays['R'].copy()
        arrays['R'][0] = 9
        J.atomic_npz(bad_S / 'labels' / 'train' / f'{self.domain}.npz', **arrays)
        with self.assertRaises(ValueError):
            R.load_domain_inputs(self.cfg, bad_S, self.domain)

    def test_pools_all_conditions_and_rbase_replay_checks(self):
        fx = self.fx
        inputs = R.load_domain_inputs(self.cfg, fx['S'], self.domain)
        pools = _make_pools(fx, self.cfg)
        for cid, pool in pools.items():
            self.assertEqual(pool['doc_ids'].shape, (2, 150), cid)
            self.assertEqual(pool['topics'], fx['topics'], cid)
            for i in range(2):
                self.assertEqual(len(set(pool['doc_ids'][i].tolist())), 150, cid)
        self.assertEqual(pools['R-base']['supplement_source'].shape, (2, 150))
        self.assertEqual(
            [str(x) for x in pools['R-base']['doc_ids'][0].tolist()],
            fx['docs150'][0])
        self.assertTrue(pools['R-base']['candidate_hash_checks']['candidate_hash_match'])
        self.assertTrue(pools['R-base']['candidate_hash_checks']['doc_order_match'])
        self.assertTrue(pools['R-base']['candidate_hash_checks']['supplement_sources_match'])
        # R-dense/R-current 为 BGE 对应视图前 150。
        dense_docs = fx['rankings']['views']['full'][fx['topics'][0]]['doc_ids'][:150]
        current_docs = fx['rankings']['views']['current'][fx['topics'][0]]['doc_ids'][:150]
        self.assertEqual(pools['R-dense']['doc_ids'][0].tolist(), dense_docs)
        self.assertEqual(pools['R-current']['doc_ids'][0].tolist(), current_docs)
        # R-lex 正分 100 篇 + 零分补位 50；不补位长度 100。
        self.assertEqual(pools['R-lex']['padded_count'].tolist(), [50, 50])
        self.assertEqual(pools['R-lex']['unpadded_len'].tolist(), [100, 100])
        self.assertEqual(pools['R-lex']['padded'].tolist(), [1, 1])
        self.assertEqual(pools['R-lex']['doc_ids'][0, :100].tolist(), fx['ids'][:100])
        self.assertEqual(pools['R-lex']['doc_ids'][0, 100:].tolist(), fx['ids'][100:150])
        # R-rrf 至少包含来自五视图的候选且不锁定 BGE 前百。
        self.assertEqual(pools['R-rrf']['lock_applied'], False)
        # 篡改旧候选表顺序后 R-base 必须失败。
        bad_inputs = copy.deepcopy(inputs)
        bad_inputs['candidates']['docs150'] = bad_inputs['candidates']['docs150'].copy()
        row = bad_inputs['candidates']['docs150'][0].tolist()
        row[0], row[1] = row[1], row[0]
        bad_inputs['candidates']['docs150'][0] = row
        with self.assertRaises(ValueError):
            R.pool_for_condition('R-base', bad_inputs, self.cfg,
                                 lexical=FakeLexical(fx['ids'], n_positive=100))

    def test_coverage_metrics_ceiling_r0_padding_and_supplement(self):
        fx = self.fx
        cfg = self.cfg
        S = fx['S']
        pools = _make_pools(fx, cfg)
        # 预测文件：A000 百篇含 ids[120]（相关补位文档）；A111 前十含 120/121，首位 121。
        pred_root = self.tmp / 'pred_root'
        base_fill = [d for d in fx['ids'][200:299] if d not in (fx['ids'][120], fx['ids'][121])]
        self.assertEqual(len(base_fill), 99)
        a000_row = [fx['ids'][120]] + base_fill
        a111_row = [fx['ids'][121], fx['ids'][120]] + base_fill[:98]
        _write_oof_prediction(pred_root, 'A000', self.domain, [a000_row, a000_row])
        _write_oof_prediction(pred_root, 'A111', self.domain, [a111_row, a111_row])
        res = R.coverage_metrics(cfg, S, self.domain, pools, predictions_root=pred_root)
        self.assertEqual(res['turns'], 2)
        rbase = res['conditions']['R-base']
        m = rbase['metrics']
        # 逐轮：第 0 轮 R=4，R-base 池内正例 ids[0],120,121=3；第 1 轮 R=0。
        self.assertEqual(rbase['arrays']['R'].tolist(), [4, 0])
        self.assertEqual(rbase['arrays']['h_pool'].tolist(), [3, 0])
        self.assertEqual(rbase['arrays']['recall150'].tolist(), [0.75, 0.0])
        # 上限：h=3 且 R=4 -> (1 + 1/log2(3) + 1/log2(4)) / D(4)
        expected_ceil0 = sum(1.0 / np.log2(i + 1) for i in range(1, 4)) / sum(
            1.0 / np.log2(i + 1) for i in range(1, 5))
        self.assertAlmostEqual(float(rbase['arrays']['ceiling10'][0]), expected_ceil0, places=12)
        self.assertAlmostEqual(float(rbase['arrays']['ceiling10'][1]), 0.0, places=12)
        self.assertAlmostEqual(m['recall150'], float(np.mean([0.75, 0.0])), places=12)
        self.assertAlmostEqual(m['ceiling10'],
                               float(np.mean([expected_ceil0, 0.0])), places=12)
        self.assertEqual(m['no_positive_turns'], 1)
        self.assertEqual(m['R_zero_turns'], 1)
        self.assertTrue(rbase['vs_base']['status'] == 'ok')
        self.assertEqual(rbase['vs_base']['lost_positives_total'], 0)
        self.assertEqual(rbase['vs_base']['gained_positives_total'], 0)
        self.assertEqual(rbase['vs_base']['turns_equal'], 2)
        # R-current 相对 R-base 与 R-dense 比较均可计算。
        rcur = res['conditions']['R-current']
        self.assertEqual(rcur['vs_base']['status'], 'ok')
        self.assertEqual(rcur['vs_reference']['status'], 'ok')
        self.assertEqual(rcur['vs_reference']['reference_condition'], 'R-dense')
        # R-lex 补位披露与不补位指标：ids[120],ids[121] 位于补位尾部，
        # 不补位池只有 ids[0] 一个正例。
        rlex = res['conditions']['R-lex']
        self.assertEqual(rlex['arrays']['padded_count'].tolist(), [50, 50])
        self.assertEqual(rlex['arrays']['h_pool'].tolist(), [3, 0])
        self.assertEqual(rlex['arrays']['unpadded_h_pool'].tolist(), [1, 0])
        self.assertAlmostEqual(float(rlex['arrays']['unpadded_recall150'][0]), 0.25)
        disc = res['padding_disclosure']['R-lex']
        self.assertEqual(disc['turns_with_padding'], 2)
        self.assertEqual(disc['padded_docs_total'], 100)
        self.assertIn('zero-score', disc['policy'])
        # 补位跟踪：相关补位文档 ids[120],ids[121]；A000 百篇命中 1；A111 前十命中 2，首位命中 1。
        supp = res['supplement_tracking']
        self.assertEqual(supp['status'], 'ok')
        self.assertEqual(supp['supplement_relevant_total'], 2)
        self.assertEqual(supp['a000_top100']['status'], 'ok')
        self.assertEqual(supp['a000_top100']['hits_relevant_total'], 1)
        self.assertEqual(supp['a111_top10']['hits_relevant_total'], 2)
        self.assertEqual(supp['a111_top1']['hits_relevant_total'], 1)
        # 无预测根/缺文件时记录 not_available 而非报错。
        res_no_pred = R.coverage_metrics(cfg, S, self.domain, pools, predictions_root=None)
        self.assertEqual(res_no_pred['supplement_tracking']['a000_top100']['status'],
                         'not_available')
        res_missing = R.coverage_metrics(cfg, S, self.domain, pools, predictions_root=self.tmp)
        self.assertEqual(res_missing['supplement_tracking']['a111_top10']['status'],
                         'not_available')

    def test_coverage_metrics_rejects_non_rlex_padding_and_duplicate_docs(self):
        pools = _make_pools(self.fx, self.cfg)
        bad = copy.deepcopy(pools)
        bad['R-dense']['padded_count'] = np.asarray([1, 0], dtype=np.int32)
        bad['R-dense']['padded'] = np.asarray([1, 0], dtype=np.uint8)
        with self.assertRaises(ValueError):
            R.coverage_metrics(self.cfg, self.fx['S'], self.domain, bad, None)
        bad2 = copy.deepcopy(pools)
        row = bad2['R-dense']['doc_ids'][0].tolist()
        row[1] = row[0]
        bad2['R-dense']['doc_ids'][0] = np.asarray(row, dtype=str)
        with self.assertRaises(ValueError):
            R.coverage_metrics(self.cfg, self.fx['S'], self.domain, bad2, None)

    def test_macro_equal_domain_weighting(self):
        # 直接验证宏平均是域等权，而不是按轮数合并。
        dom = [
            {'metrics': {'recall150': 0.5, 'turns': 2, 'no_positive_turns': 1}},
            {'metrics': {'recall150': 1.0, 'turns': 5, 'no_positive_turns': 2}},
        ]
        macro, totals = R._aggregate_macro_totals(
            [x['metrics'] for x in dom], R._METRIC_COUNT_FIELDS)
        self.assertAlmostEqual(macro['recall150'], 0.75)
        self.assertEqual(totals['turns'], 7)
        self.assertEqual(totals['no_positive_turns'], 3)

    def test_build_coverage_outputs_resume_and_tamper(self):
        cfg = self.cfg
        out_root = self.tmp / 'new_root'
        loader_calls = {'n': 0}

        def fake_loader(inputs, cfg_arg):
            loader_calls['n'] += 1
            return FakeLexical(inputs['corpus_ids'], inputs['corpus_texts'], n_positive=100)

        with mock.patch.object(R, '_load_readonly_lexical', side_effect=fake_loader):
            cov = R.build_coverage(
                out_root, cfg, source_root=self.fx['S'],
                domains=[self.domain], resume=True, workers=1)
        self.assertEqual(cov['schema'], R.SCHEMA_COVERAGE)
        self.assertEqual(cov['status'], 'complete')
        self.assertEqual(cov['domains_completed'], [self.domain])
        self.assertTrue(cov['complete_requested_domains'])
        self.assertEqual(set(cov['conditions']), set(R.CONDITION_IDS))
        # 必需 NPZ 键。
        for cid in R.CONDITION_IDS:
            npz_p = out_root / 'coverage' / cid / f'{self.domain}.npz'
            meta_p = out_root / 'coverage' / cid / f'{self.domain}.meta.json'
            self.assertTrue(npz_p.is_file(), cid)
            self.assertTrue(meta_p.is_file(), cid)
            with np.load(npz_p, allow_pickle=False) as z:
                for key in R.REQUIRED_NPZ_KEYS:
                    self.assertIn(key, z.files, f'{cid}:{key}')
                if cid == 'R-base':
                    self.assertIn('supplement_source', z.files)
                    self.assertEqual(z['doc_ids'].shape, (2, 150))
                    self.assertEqual(z['topics'].dtype.kind, 'U')
            meta = J.read_json(meta_p)
            self.assertEqual(len(str(meta['signature'])), 64, cid)
            self.assertEqual(meta['signature'], cov['conditions'][cid]['domains'][self.domain]
                             ['artifact']['signature'])
            self.assertEqual(meta['npz_sha256'], J.sha256_file(npz_p))
        # 全局文件与报告原始副本。
        cov_p = out_root / 'coverage' / 'coverage.json'
        raw_p = out_root / 'reports' / 'coverage_raw.json'
        self.assertTrue(cov_p.is_file())
        self.assertTrue(raw_p.is_file())
        self.assertEqual(J.read_json(cov_p), J.read_json(raw_p))
        self.assertTrue(cov['candidate_hash_checks']['all_match'])
        self.assertEqual(cov['padding_disclosure']['R-lex']['totals']['padded_docs_total'], 100)
        self.assertEqual(cov['supplement_tracking']['targets']['a000_top100']['status'],
                         'not_available')
        self.assertTrue((out_root / 'coverage' / 'R-base' / 'meta.json').is_file())
        self.assertTrue((out_root / 'coverage' / 'cache' / 'bm25' / f'{self.domain}.npz').is_file())
        # 独立从落盘 NPZ 重算指标（report/复核路径）应与 coverage.json 一致。
        npz_pools = {
            cid: out_root / 'coverage' / cid / f'{self.domain}.npz'
            for cid in R.CONDITION_IDS
        }
        met_from_npz = R.coverage_metrics(self.cfg, self.fx['S'], self.domain,
                                          npz_pools, predictions_root=None)
        for cid in R.CONDITION_IDS:
            self.assertAlmostEqual(
                met_from_npz['conditions'][cid]['metrics']['recall150'],
                cov['conditions'][cid]['macro']['recall150'], places=12)
        self.assertTrue(met_from_npz['candidate_hash_checks']['candidate_hash_match'])
        # 配置签名改变后 resume 必须拒绝，且不覆盖已写 NPZ。
        cfg_alt = copy.deepcopy(cfg)
        cfg_alt['ablation']['coverage']['lex_zero_padding'] = 'changed-policy'
        cov_bad = R.build_coverage(
            out_root, cfg_alt, source_root=self.fx['S'],
            domains=[self.domain], resume=True, workers=1)
        self.assertEqual(cov_bad['status'], 'partial')
        self.assertIn('签名与当前配置/S 来源不一致',
                      cov_bad['errors'][self.domain]['error'])
        # 记录文件时间，验证 resume 命中且不重算 BM25。
        hashes_before = {
            cid: J.sha256_file(out_root / 'coverage' / cid / f'{self.domain}.npz')
            for cid in R.CONDITION_IDS
        }
        mtimes_before = {
            cid: (out_root / 'coverage' / cid / f'{self.domain}.npz').stat().st_mtime_ns
            for cid in R.CONDITION_IDS
        }
        calls_before = loader_calls['n']
        with mock.patch.object(R, '_load_readonly_lexical',
                               side_effect=AssertionError('resume 不应重算 BM25')):
            cov2 = R.build_coverage(
                out_root, cfg, source_root=self.fx['S'],
                domains=[self.domain], resume=True, workers=1)
        self.assertEqual(cov2['status'], 'complete')
        self.assertEqual(loader_calls['n'], calls_before)
        for cid in R.CONDITION_IDS:
            self.assertEqual(cov2['cache_status'][self.domain][cid], 'hit')
            self.assertEqual(
                J.sha256_file(out_root / 'coverage' / cid / f'{self.domain}.npz'),
                hashes_before[cid])
            self.assertEqual(
                (out_root / 'coverage' / cid / f'{self.domain}.npz').stat().st_mtime_ns,
                mtimes_before[cid])
        # 篡改 NPZ 后 resume 必须报错记录 partial，且不覆盖证据。
        tampered = out_root / 'coverage' / 'R-dense' / f'{self.domain}.npz'
        orig_bytes = tampered.read_bytes()
        tampered.write_bytes(orig_bytes + b'X')
        cov3 = R.build_coverage(
            out_root, cfg, source_root=self.fx['S'],
            domains=[self.domain], resume=True, workers=1)
        self.assertEqual(cov3['status'], 'partial')
        self.assertIn(self.domain, cov3['domains_failed'])
        self.assertIn('哈希不一致', cov3['errors'][self.domain]['error'])
        self.assertEqual(tampered.read_bytes(), orig_bytes + b'X')

    def test_build_coverage_supplement_tracking_with_root_oof(self):
        out_root = self.tmp / 'supp_out'

        def fake_loader(inputs, cfg_arg):
            return FakeLexical(inputs['corpus_ids'], inputs['corpus_texts'], n_positive=100)

        with mock.patch.object(R, '_load_readonly_lexical', side_effect=fake_loader):
            cov1 = R.build_coverage(
                out_root, self.cfg, source_root=self.fx['S'],
                domains=[self.domain], resume=True, workers=1)
        self.assertEqual(cov1['supplement_tracking']['targets']['a000_top100']['status'],
                         'not_available')
        npz_sha = J.sha256_file(out_root / 'coverage' / 'R-base' / f'{self.domain}.npz')
        # 在输出根写入 A000/A111 预测（与 pipeline write_oof_domain 布局一致）。
        fill = [d for d in self.fx['ids'][200:299] if d not in (self.fx['ids'][120], self.fx['ids'][121])]
        a000_row = [self.fx['ids'][120]] + fill[:99]
        a111_row = [self.fx['ids'][121], self.fx['ids'][120]] + fill[:98]
        _write_oof_prediction(out_root, 'A000', self.domain, [a000_row, a000_row])
        _write_oof_prediction(out_root, 'A111', self.domain, [a111_row, a111_row])
        # resume 命中旧池，但补位跟踪按当前输出根重新统计。
        with mock.patch.object(R, '_load_readonly_lexical',
                               side_effect=AssertionError('resume 不应重读 BM25')):
            cov2 = R.build_coverage(
                out_root, self.cfg, source_root=self.fx['S'],
                domains=[self.domain], resume=True, workers=1)
        self.assertEqual(cov2['status'], 'complete')
        self.assertEqual(J.sha256_file(out_root / 'coverage' / 'R-base' / f'{self.domain}.npz'),
                         npz_sha)
        targets = cov2['supplement_tracking']['targets']
        self.assertEqual(targets['a000_top100']['status'], 'ok')
        self.assertEqual(targets['a000_top100']['hits_relevant_total'], 1)
        self.assertEqual(targets['a111_top10']['status'], 'ok')
        self.assertEqual(targets['a111_top10']['hits_relevant_total'], 2)
        self.assertEqual(targets['a111_top1']['status'], 'ok')
        self.assertEqual(targets['a111_top1']['hits_relevant_total'], 1)
        self.assertEqual(cov2['supplement_tracking']['totals']['a000_top100']
                         ['hits_relevant_total'], 1)
        self.assertEqual(cov2['supplement_tracking']['totals']['supplement_relevant_total'], 2)
        self.assertEqual(cov2['conditions']['R-base']['supplement_to_A000_top100'], 1)
        self.assertEqual(cov2['conditions']['R-base']['supplement_to_A111_top10'], 2)
        self.assertEqual(cov2['conditions']['R-base']['supplement_to_A111_top1'], 1)
        self.assertTrue(cov2['conditions']['R-lex']['zero_padding_disclosed'])
        self.assertEqual(cov2['conditions']['R-lex']['zero_padding_count'], 100)

    def test_no_dev_paths_and_cli(self):
        # 模块源码不得包含读取 Dev 标签/预测/benchmark 的路径。
        src = (ROOT / 'src' / 'retrieval' / 'top100_ablation_retrieval.py').read_text(
            encoding='utf-8')
        for forbidden in ('labels/dev', 'qrels_dev', 'benchmark_dev', 'predictions/'):
            self.assertNotIn(forbidden, src)
        # 夹具中的 qrels_dev.txt 含哨兵；正例仍来自 Train qrels（load 已校验）。
        inputs = R.load_domain_inputs(self.cfg, self.fx['S'], self.domain)
        self.assertEqual(len(inputs['positives'][0]), 4)
        self.assertNotIn(self.fx['ids'][5], inputs['positives'][0])
        # 输出根位于只读来源 S 内必须拒绝。
        with self.assertRaises(ValueError):
            R.build_coverage(self.fx['S'] / 'bad_out', self.cfg,
                             source_root=self.fx['S'], domains=[self.domain],
                             resume=True, workers=1)
        # CLI：--root/--config/--domains/--resume/--workers。
        out_root = self.tmp / 'cli_root'

        def fake_loader(inputs, cfg_arg):
            return FakeLexical(inputs['corpus_ids'], inputs['corpus_texts'], n_positive=100)

        with mock.patch.object(R, '_load_readonly_lexical', side_effect=fake_loader):
            result = R.cli_main([
                '--root', str(out_root), '--config', str(self.tmp / 'config.json'),
                '--source-root', str(self.fx['S']), '--domains', self.domain,
                '--resume', '--workers', '1',
            ])
        self.assertEqual(result['schema'], R.SCHEMA_COVERAGE)
        self.assertEqual(result['status'], 'complete')
        self.assertTrue((out_root / 'coverage' / 'coverage.json').is_file())
        self.assertTrue((out_root / 'reports' / 'coverage_raw.json').is_file())


class MultiDomainTests(unittest.TestCase):
    def test_macro_uses_equal_domain_weights_across_two_domains(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = _cfg(tmp / 'data', ['d1', 'd2'])
            cfg = _write_config(cfg, tmp / 'config.json')
            f1 = make_domain(tmp, cfg, 'd1', n_turns=1)
            f2 = make_domain(tmp, cfg, 'd2', n_turns=2)
            # 让 d2 的正例数与 d1 不同（d2 第 0 轮同样 4 个正例，第 1 轮 0）；
            # 再给 d2 的第 1 轮加一个正例以改变域内均值。
            S = f2['S']
            domain = 'd2'
            inputs = R.load_domain_inputs(cfg, S, domain)
            # 修改 Train qrels & labels 以改变 d2 第二轮 R=1（保持一致性）。
            # 直接重建标签：在第 2 轮加入 ids[0] 正例。
            rows = inputs['rows']
            topics = inputs['topics']
            docs150 = inputs['candidates']['docs150']
            positives = [
                set(inputs['positives'][0]),
                {inputs['corpus_ids'][0]},
            ]
            qrel_lines = []
            for topic, pos in zip(topics, positives):
                for d in sorted(pos):
                    qrel_lines.append(f'{topic} 0 {d} 1')
            (tmp / 'data' / domain / 'qrels_train.txt').write_text(
                '\n'.join(qrel_lines) + '\n', encoding='utf-8')
            y = np.zeros((len(topics), 150), dtype=np.uint8)
            Rv = np.zeros(len(topics), dtype=np.int32)
            for i, pos in enumerate(positives):
                Rv[i] = len(pos)
                for j, d in enumerate(docs150[i].tolist()):
                    y[i, j] = 1 if d in pos else 0
            J.atomic_npz(
                S / 'labels' / 'train' / f'{domain}.npz',
                topics=np.asarray(topics, dtype=str), y=y, R=Rv,
                H=y.sum(axis=1, dtype=np.int32),
                label_sha=np.asarray(['changed'], dtype=str),
            )
            out_root = tmp / 'out'

            def fake_loader(inputs_arg, cfg_arg):
                return FakeLexical(inputs_arg['corpus_ids'], inputs_arg['corpus_texts'],
                                   n_positive=100)

            with mock.patch.object(R, '_load_readonly_lexical', side_effect=fake_loader):
                cov = R.build_coverage(
                    out_root, cfg, source_root=f1['S'],
                    domains=['d1', 'd2'], resume=True, workers=1)
            self.assertEqual(cov['status'], 'complete')
            dm = cov['conditions']['R-base']['domains']
            r1 = dm['d1']['metrics']['recall150']
            r2 = dm['d2']['metrics']['recall150']
            macro = cov['conditions']['R-base']['macro']['recall150']
            self.assertAlmostEqual(macro, (r1 + r2) / 2.0, places=12)
            # 域内逐轮平均 -> d2 两轮 [3/4, 1/1] => 0.875
            self.assertAlmostEqual(r2, (0.75 + 1.0) / 2.0, places=12)


if __name__ == '__main__':
    unittest.main()
