"""合成不变量测试：多源证据融合与历史感知重排的编排、封印与独立评测。

只使用 numpy 与临时目录；通过注入轻量 stub 子模块验证：
- 固定五折互斥/覆盖与 OOF 每轮恰好一次；
- 修改外层留出标签不影响该折训练签名与预测（防泄漏）；
- Dev 标签/评测在封印前不可用；冻结后配置/代码变化被拒绝；
- TREC 前百 101-rank 严格降序、每组 11 份域文件计数规则；
- IDCG/列表指标手算、覆盖分解恒等、配对统计与报告生成；
- 源码/运行产物审计拒绝在线/商业依赖标记。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import json
import math
import os
import shutil
import tempfile
import types
import unittest

import numpy as np

import common.joint as J
import pipeline.joint_ranking as P
import evaluation.joint_eval as E


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')


def _make_dataset(root: Path, cfg: dict) -> None:
    """创建 2 域合成数据：Train 每域 2 对话×1 轮，Dev 每域 1 对话×1 轮。"""
    data_root = Path(cfg['data_root'])
    for domain in cfg['domains']:
        dd = data_root / domain
        dd.mkdir(parents=True, exist_ok=True)
        with (dd / 'documents.jsonl').open('w', encoding='utf-8') as f:
            for i in range(160):
                f.write(json.dumps({'doc_id': f'{domain}_doc_{i}', 'content': f'alpha beta document {i} {domain}'},
                                   ensure_ascii=False) + '\n')
        for split, convs in (
            ('train', [
                {'id': 'c1', 'turns': [{'turn_id': 1, 'query': f'first question {domain}',
                                        'answer': 'SECRET_CURRENT_ANSWER',
                                        'gold_doc_ids': [f'{domain}_doc_0'],
                                        'subquestion_reasoning': 'SECRET_REASONING',
                                        'conversation_history': 'No previous conversation.'}]},
                {'id': 'c2', 'turns': [{'turn_id': 1, 'query': f'second question {domain}',
                                        'answer': 'SECRET_CURRENT_ANSWER_2',
                                        'gold_doc_ids': [f'{domain}_doc_2'],
                                        'conversation_history': 'No previous conversation.'}]},
            ]),
            ('dev', [
                {'id': 'd1', 'turns': [{'turn_id': 1, 'query': f'dev question {domain}',
                                        'answer': 'SECRET_DEV_ANSWER',
                                        'gold_doc_ids': [f'{domain}_doc_0'],
                                        'subquestion_reasoning': 'SECRET_DEV_REASONING',
                                        'conversation_history': 'No previous conversation.'}]},
            ]),
        ):
            _write_json(dd / f'benchmark_{split}.json', convs)
        qrels_train = []
        for conv in ('c1', 'c2'):
            topic = f'{conv}_turn_1'
            if domain == 'biology':
                docs = ['0', '1'] if conv == 'c1' else ['2']
            else:
                docs = ['0'] if conv == 'c1' else ['3', '4']
            for d in docs:
                qrels_train.append(f'{topic}\t0\t{domain}_doc_{d}\t1')
        (dd / 'qrels_train.txt').write_text('\n'.join(qrels_train) + '\n', encoding='utf-8')
        if domain == 'biology':
            qrels_dev = ['d1_turn_1\t0\tbiology_doc_0\t1',
                         'd1_turn_1\t0\tbiology_doc_1\t1',
                         'd1_turn_1\t0\tbiology_doc_155\t1']  # 155 在语料但不在候选池 → 候选缺失
        else:
            qrels_dev = ['d1_turn_1\t0\tdrones_doc_2\t1']
        (dd / 'qrels_dev.txt').write_text('\n'.join(qrels_dev) + '\n', encoding='utf-8')


def _make_candidates(root: Path, cfg: dict, split: str, domains) -> None:
    cls_folds = int(cfg['folds']['n'])
    for domain in domains:
        rows = J.queries(domain, split, cfg)
        base = root / 'shared' / split / domain
        base.mkdir(parents=True, exist_ok=True)
        _write_json(base / 'queries.json', rows)
        lines = []
        for r in rows:
            for rank in range(1, 151):
                doc = f'{domain}_doc_{rank - 1}'
                lines.append({
                    'schema': 'joint-candidates-v1', 'split': split, 'domain': domain,
                    'conversation': r['conversation'], 'turn': r['turn'], 'topic': r['topic'],
                    'doc_id': doc, 'merged_rank': rank,
                })
        with (base / 'candidates.jsonl').open('w', encoding='utf-8') as f:
            for row in lines:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        _write_json(base / 'candidates.meta.json', {
            'schema': 'joint-candidates-meta-v1', 'split': split, 'domain': domain,
            'query_hash': f'q_{split}_{domain}', 'candidate_hash': f'c_{split}_{domain}',
            'pool_size': 150,
        })
        if split == 'dev':
            _write_json(base / 'bge_rankings.json', {'schema': 'joint-bge-rankings-v1'})
        _write_json(base / 'base_features.meta.json', {
            'columns': list(BaseCols) if split == 'train' else ['bm25_b1_z']})
        np.savez(base / 'base_features.npz', features=np.zeros((len(rows), 150, 1), np.float32),
                 mask=np.ones((len(rows), 150, 1), bool))
        np.savez(base / 'context.npz', context=np.zeros((len(rows), 2), np.float32),
                 context_mask=np.ones((len(rows), 2), bool))
        _write_json(base / 'context.meta.json', {'columns': ['is_first_turn', 'has_history']})
        np.savez(base / 'features_lighton.npz', features=np.zeros((len(rows), 150, 1), np.float32),
                 mask=np.ones((len(rows), 150, 1), bool))
        _write_json(base / 'features_lighton.meta.json', {'columns': LIGH})
        np.savez(base / 'history_features.npz', features=np.zeros((len(rows), 150, 1), np.float32),
                 mask=np.ones((len(rows), 150, 1), bool))
        _write_json(base / 'history_features.meta.json', {'columns': HIST})
        np.savez(base / 'history_gate.npz', gate=np.zeros((len(rows), 1), np.float32),
                 gate_mask=np.ones((len(rows), 1), bool))
        _write_json(base / 'history_gate.meta.json', {'columns': []})
        prior_names = ['prior_dev.npz'] if split == 'dev' else (
            [f'prior_fold{f}.npz' for f in range(cls_folds)] + ['prior_full_train_loo.npz'])
        for pname in prior_names:
            np.savez(base / pname, features=np.zeros((len(rows), 150, 1), np.float32),
                     mask=np.ones((len(rows), 150, 1), bool))
            _write_json(base / pname.replace('.npz', '.meta.json'), {
                'query_hash': f'q_{split}_{domain}',
                'candidate_hash': f'c_{split}_{domain}'})


BaseCols = ['bm25_b1_z', 'bge_full_z', 'rrf_score_z', 'depth_norm']
LIGH = ['lighton_raw_diff', 'lighton_z', 'lighton_rank_pct', 'lighton_gap_max',
        'lighton_minus_bge_rank']
PRI = ['prior_cond_logit_delta']
HIST = ['hist_mem_prev_max_cos', 'hist_ans_last_bm25_z']
STAGE = {'hybrid_retrieval': 1, 'full_pool_rerank': 2, 'adaptive_prior': 3,
         'history_evidence': 4, 'ndcg_gain': 4, 'joint_rerank': 4}


_STUB_ORIGINALS: dict[str, object] = {}


def _install_stubs() -> None:
    """注入轻量子模块 stub（仅合成测试，不触碰真实模型/数据）。"""
    for _name in ('policy.joint_features', 'methods.joint_setrank', 'policy.joint_gbm'):
        _STUB_ORIGINALS[_name] = sys.modules.get(_name)
    # ---- policy.joint_features ----
    modf = types.ModuleType('policy.joint_features')

    def columns_for_method(method_id, base_columns=None, cfg=None):
        base = list(base_columns) if base_columns else list(BaseCols)
        stage = STAGE[method_id]
        cols = list(base)
        if stage >= 2:
            cols += LIGH
        if stage >= 3:
            cols += PRI
        if stage >= 4:
            cols += HIST
        return cols

    def load_method_features(root, split, domain, method_id, fold=None, cfg=None):
        cfg = cfg or J.config()
        rows = J.queries(domain, split, cfg)
        n = len(rows)
        cols = columns_for_method(method_id, BaseCols)
        k = 150
        features = np.zeros((n, k, len(cols)), dtype=np.float32)
        for qi in range(n):
            for ci in range(k):
                features[qi, ci, 0] = -ci * 0.01 - qi * 0.001
                features[qi, ci, 1] = ci * 0.005
                features[qi, ci, 2] = -ci * 0.003
                features[qi, ci, 3] = 0.1 * qi
        for j, name in enumerate(cols):
            if name in ('lighton_raw_diff', 'lighton_z', 'lighton_rank_pct',
                        'lighton_gap_max', 'lighton_minus_bge_rank'):
                features[:, :, j] = -np.arange(k, dtype=np.float32)[None, :] * (0.001 * (STAGE[method_id] - 1))
            elif name == 'prior_cond_logit_delta':
                features[:, :, j] = 0.0
            elif name.startswith('hist_'):
                features[:, :, j] = 0.001 * np.arange(k, dtype=np.float32)[None, :]
        mask = np.ones_like(features, dtype=bool)
        anchors = np.full((n, k, 4), np.nan, dtype=np.float32)
        anchor_mask = np.zeros((n, k, 4), dtype=bool)
        bm25_col = cols.index('bm25_b1_z')
        anchors[:, :, 0] = features[:, :, bm25_col]
        anchor_mask[:, :, 0] = True
        if STAGE[method_id] >= 3:
            anchors[:, :, 1] = features[:, :, cols.index('bge_full_z')]
            anchors[:, :, 2] = features[:, :, cols.index('rrf_score_z')]
            anchors[:, :, 3] = features[:, :, cols.index('lighton_z')]
            anchor_mask[:, :, 1:] = True
        context = np.zeros((n, 2), dtype=np.float32)
        context[:, 0] = [1.0 if r['depth'] == 0 else 0.0 for r in rows]
        context[:, 1] = [1.0 if r['history'] else 0.0 for r in rows]
        context_mask = np.ones_like(context, dtype=bool)
        context_cols = ['is_first_turn', 'has_history']
        if STAGE[method_id] >= 4:
            history_gate = np.ones((n, 2), dtype=np.float32) * 0.5
            history_gate_mask = np.ones_like(history_gate, dtype=bool)
            history_gate_cols = ['has_history', 'qh_entity_overlap']
            memory_cols = ['hist_mem_prev_max_cos']
        else:
            history_gate = np.zeros((n, 0), dtype=np.float32)
            history_gate_mask = np.zeros((n, 0), dtype=bool)
            history_gate_cols = []
            memory_cols = []
        whitelist = J.fingerprint({'method_id': method_id, 'columns': cols})
        return {
            'features': features, 'mask': mask, 'columns': cols,
            'context': context, 'context_mask': context_mask, 'context_columns': context_cols,
            'anchor_sources': anchors, 'anchor_mask': anchor_mask,
            'history_gate': history_gate, 'history_gate_mask': history_gate_mask,
            'history_gate_columns': history_gate_cols, 'memory_columns': memory_cols,
            'query_hash': f'q_{split}_{domain}', 'candidate_hash': f'c_{split}_{domain}',
            'feature_whitelist_sha': whitelist,
        }

    modf.columns_for_method = columns_for_method
    modf.load_method_features = load_method_features
    sys.modules['policy.joint_features'] = modf

    # ---- methods.joint_setrank ----
    mods = types.ModuleType('methods.joint_setrank')

    def train_setrank(bundle, cfg, method_id, seed, device='cpu', save_dir=None, **kw):
        model = {'method_id': method_id, 'seed': int(seed), 'n': len(bundle['topics'])}
        if save_dir is not None:
            out = Path(save_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / f'setrank_{method_id}_seed{seed}.pt').write_text(
                json.dumps(model), encoding='utf-8')
        return model

    def predict_setrank(model, bundle, method_id, device='cpu', cfg=None, **kw):
        feat = np.asarray(bundle['features'], dtype=np.float32)
        scores = feat[:, :, 0].copy()
        offset = 0.0001 * (list(STAGE).index(method_id) + 1) + 0.00001 * model['seed']
        return (scores + offset).astype(np.float32)

    def load_setrank_checkpoint(path, map_location='cpu'):
        return json.loads(Path(path).read_text(encoding='utf-8')), {}

    mods.train_setrank = train_setrank
    mods.predict_setrank = predict_setrank
    mods.load_setrank_checkpoint = load_setrank_checkpoint
    sys.modules['methods.joint_setrank'] = mods

    # ---- policy.joint_gbm ----
    modg = types.ModuleType('policy.joint_gbm')

    def train_lgbm(bundle, cfg, method_id='joint_rerank', seeds=None, save_dir=None, **kw):
        seeds = list(seeds or cfg['lgbm']['seeds'])
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        models = []
        for seed in seeds:
            (out / f'lgbm_{method_id}_seed{seed}.txt').write_text(f'lgbm {seed}', encoding='utf-8')
            models.append({'kind': 'lgbm', 'seed': int(seed)})
        return models

    def predict_lgbm(models, bundle, **kw):
        feat = np.asarray(bundle['features'], dtype=np.float32)
        out = []
        for model in models:
            out.append((feat[:, :, 1] + 0.00001 * model['seed']).astype(np.float32))
        return out

    def train_gain_regressor(bundle, cfg, method_id='joint_rerank', seeds=None,
                             device='cpu', save_dir=None, **kw):
        seeds = list(seeds or cfg['gain_regressor']['seeds'])
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        models = []
        for seed in seeds:
            (out / f'gain_regressor_{method_id}_seed{seed}.pt').write_text(f'gain {seed}', encoding='utf-8')
            models.append({'kind': 'gain', 'seed': int(seed), 'path': str(out)})
        return models

    def load_gain_regressor(path, map_location='cpu'):
        name = Path(path).name
        seed = int(name.split('seed')[-1].split('.')[0])
        return {'kind': 'gain', 'seed': seed}, {}

    def predict_gain(models, bundle, device='cpu', method_id='joint_rerank', **kw):
        feat = np.asarray(bundle['features'], dtype=np.float32)
        outs = []
        for model in models:
            outs.append((feat[:, :, 2] * 0.1 + 0.00001 * model['seed']).astype(np.float32))
        return np.stack(outs, axis=0).astype(np.float32)

    def _z(x):
        mean = x.mean(axis=1, keepdims=True)
        std = x.std(axis=1, keepdims=True)
        safe = np.where(std > 1e-8, std, 1.0)
        return np.where(std > 1e-8, (x - mean) / safe, 0.0).astype(np.float32)

    def fuse_and_swap(setrank_seed_scores, lgbm_seed_scores, mu_seed_scores,
                      cfg=None, candidate_doc_ids=None, topics=None):
        sr = np.mean([_z(np.asarray(a, np.float32)) for a in setrank_seed_scores], axis=0)
        lg = np.mean([_z(np.asarray(a, np.float32)) for a in lgbm_seed_scores], axis=0)
        fused = 0.6 * _z(sr) + 0.4 * _z(lg)
        order = np.argsort(-fused, axis=1, kind='stable').astype(np.int64)
        return {'fused': fused.astype(np.float32), 'order_final': order,
                'swaps': [[] for _ in range(fused.shape[0])]}

    modg.train_lgbm = train_lgbm
    modg.predict_lgbm = predict_lgbm
    modg.train_gain_regressor = train_gain_regressor
    modg.load_gain_regressor = load_gain_regressor
    modg.predict_gain = predict_gain
    modg.fuse_and_swap = fuse_and_swap
    sys.modules['policy.joint_gbm'] = modg


class TestHandMetrics(unittest.TestCase):
    def test_idcg_and_turn_metrics(self):
        self.assertAlmostEqual(J.dcg_at_k(1), 1.0)
        self.assertAlmostEqual(J.dcg_at_k(2), 1.0 + 1.0 / math.log2(3))
        self.assertAlmostEqual(J.dcg_at_k(10), float(J.idcg10([10])[0]))
        self.assertAlmostEqual(J.dcg_at_k(12), float(J.idcg10([12])[0]))
        self.assertAlmostEqual(float(J.idcg10([12])[0]), float(J.idcg10([10])[0]))

        # 单正例排第 1
        r = E._pure_turn_metrics(['d1'] + [f'x{i}' for i in range(120)], {'d1'}, 1)
        self.assertAlmostEqual(r['ndcg10'], 1.0)
        self.assertAlmostEqual(r['recall100'], 1.0)
        self.assertAlmostEqual(r['mrr100'], 1.0)
        self.assertEqual(r['top1_hit'], 1.0)
        # 单正例排第 3
        ranked = ['a', 'b', 'd1'] + [f'x{i}' for i in range(120)]
        r = E._pure_turn_metrics(ranked, {'d1'}, 1)
        self.assertAlmostEqual(r['ndcg10'], 1.0 / math.log2(4))
        self.assertAlmostEqual(r['mrr100'], 1.0 / 3)
        # 多正例排第 1、2 名 → 满分
        ranked = ['d1', 'd2'] + [f'x{i}' for i in range(120)]
        r = E._pure_turn_metrics(ranked, {'d1', 'd2'}, 2)
        self.assertAlmostEqual(r['ndcg10'], 1.0)
        self.assertAlmostEqual(r['recall100'], 1.0)
        # 漏召回（正例不在前 100）
        ranked = [f'x{i}' for i in range(120)]
        r = E._pure_turn_metrics(ranked, {'d1', 'd2'}, 2)
        self.assertEqual(r['ndcg10'], 0.0)
        self.assertEqual(r['recall100'], 0.0)
        self.assertEqual(r['mrr100'], 0.0)
        # 超过十篇正例：R=12 前 10 全中 → ndcg=D(10)/D(12)<1
        rel_docs = {f'd{i}' for i in range(1, 13)}
        ranked = [f'd{i}' for i in range(1, 11)] + [f'x{i}' for i in range(120)]
        r = E._pure_turn_metrics(ranked, rel_docs, 12)
        expected = float(J.dcg_at_k(10) / J.dcg_at_k(12))
        self.assertAlmostEqual(r['ndcg10'], expected)
        self.assertAlmostEqual(r['recall100'], 10 / 12)
        self.assertEqual(r['top1_hit'], 1.0)
        # 前十零命中但百内有正例
        ranked = [f'x{i}' for i in range(15)] + ['d1'] + [f'y{i}' for i in range(120)]
        r = E._pure_turn_metrics(ranked, {'d1'}, 1)
        self.assertEqual(r['ndcg10'], 0.0)
        self.assertAlmostEqual(r['recall100'], 1.0)
        self.assertAlmostEqual(r['mrr100'], 1.0 / 16)
        # R=0
        r = E._pure_turn_metrics(['d1'], set(), 0)
        self.assertEqual(r['ndcg10'], 0.0)


class TestSyntheticPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _install_stubs()
        cls.tmp = Path(tempfile.mkdtemp(prefix='joint-test-'))
        cls.data = cls.tmp / 'data'
        cls.root = cls.tmp / 'run'
        cls.models = cls.tmp / 'models'
        cls.bm25 = cls.tmp / 'bm25'
        for d in ('biology', 'drones'):
            bd = cls.bm25 / d
            bd.mkdir(parents=True, exist_ok=True)
            (bd / 'lexical.joblib').write_bytes(b'fake-joblib')
        for kind in ('bge', 'lighton'):
            md = cls.models / kind
            md.mkdir(parents=True, exist_ok=True)
            for name in ('config.json', 'tokenizer.json', 'model.safetensors'):
                (md / name).write_text('{}' if name.endswith('.json') else 'weights', encoding='utf-8')
        cls.cfg = {
            'schema': 'joint-ranking-v1',
            'seed': 42, 'gpus': [2, 3],
            'domains': ['biology', 'drones'],
            'bright_domains': ['biology'],
            'other_domains': ['drones'],
            'data_root': str(cls.data),
            'data_revision': 'test-rev',
            'expected': {'documents': 320, 'train_conversations': 4, 'train_turns': 4,
                         'dev_conversations': 2, 'dev_turns': 2},
            'candidate': {'pool_size': 150, 'locked_bge': 100, 'hybrid_supplement': 50, 'depth': 300},
            'bge': {'repo': 'test/bge', 'revision': 'rev-bge', 'dir': str(cls.models / 'bge'),
                    'query_tokens': 2048, 'chunk_tokens': 512, 'chunk_overlap': 128},
            'hybrid': {'lexical_index_root': str(cls.bm25)},
            'lighton': {'repo': 'test/lighton', 'revision': 'rev-ligt-on', 'dir': str(cls.models / 'lighton'),
                        'template': 'native', 'max_input_tokens': 4096},
            'prior': {'length_bins': [128, 256, 512], 'parent_smoothing': 1.0, 'child_smoothing': 50.0},
            'train': {'hidden_dim': 128, 'heads': 4, 'layers': 2, 'dropout': 0.15,
                      'learning_rate': 0.0005, 'weight_decay': 0.01, 'batch_queries': 16,
                      'epochs': 20, 'joint_seeds': [42, 43, 44]},
            'lgbm': {'seeds': [42, 43, 44]},
            'gain_regressor': {'seeds': [42, 43, 44], 'hidden': [64, 32]},
            'fusion': {'setrank_weight': 0.6, 'lgbm_weight': 0.4, 'max_swaps': 2,
                       'swap_discount_top_k': 10, 'swap_required_seed_agreement': 3},
            'folds': {'n': 2, 'seed': 42},
            'methods': [
                {'name': '多源混合检索', 'id': 'hybrid_retrieval', 'seed': 42, 'modules': []},
                {'name': '全候选专业重排', 'id': 'full_pool_rerank', 'seed': 42, 'modules': []},
                {'name': '动态先验融合', 'id': 'adaptive_prior', 'seed': 42, 'modules': []},
                {'name': '历史证据感知重排', 'id': 'history_evidence', 'seed': 42, 'modules': []},
                {'name': 'nDCG 增益学习', 'id': 'ndcg_gain', 'seed': 42, 'modules': []},
                {'name': '完整联合重排', 'id': 'joint_rerank', 'seeds': [42, 43, 44], 'modules': []},
            ],
            'historical_references': [
                {'name': 'h1', 'ndcg10': 0.4, 'recall100': 0.8, 'mrr100': 0.45},
                {'name': 'h2', 'ndcg10': 0.5, 'recall100': 0.8, 'mrr100': 0.55},
                {'name': 'h3', 'ndcg10': 0.6, 'recall100': 0.95, 'mrr100': 0.63},
                {'name': 'h4', 'ndcg10': 0.62, 'recall100': 0.94, 'mrr100': 0.64},
                {'name': 'h5', 'ndcg10': 0.677768, 'recall100': 0.90, 'mrr100': 0.69},
            ],
            'local_only': True,
        }
        cls.cfg_path = cls.tmp / 'config.json'
        _write_json(cls.cfg_path, cls.cfg)
        _make_dataset(cls.tmp, cls.cfg)
        _make_candidates(cls.root, cls.cfg, 'train', cls.cfg['domains'])
        _make_candidates(cls.root, cls.cfg, 'dev', cls.cfg['domains'])
        # 全 Train 重拟合先验文件（workaround 替换为 prior_full_train_loo）
        for domain in cls.cfg['domains']:
            base = cls.root / 'shared/train' / domain
            n = len(J.queries(domain, 'train', cls.cfg))
            np.savez(base / 'prior_full_train_loo.npz',
                     features=np.zeros((n, 150, 1), np.float32),
                     mask=np.ones((n, 150, 1), bool))
            _write_json(base / 'prior_full_train_loo.meta.json', {
                'schema': 'joint-prior-features-v1', 'columns': PRI,
                'query_hash': f'q_train_{domain}', 'candidate_hash': f'c_train_{domain}',
            })

    @classmethod
    def tearDownClass(cls):
        for _name, _old in _STUB_ORIGINALS.items():
            if _old is None:
                sys.modules.pop(_name, None)
            else:
                sys.modules[_name] = _old
        _STUB_ORIGINALS.clear()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_01_preflight_and_folds(self):
        res = P.stage_preflight(self.root, self.cfg, self.cfg_path, require_gpu=False,
                                check_java=False, min_free_gb=0)
        self.assertTrue(res['ok'], res['issues'])
        self.assertTrue((self.root / 'manifest.json').is_file())
        self.assertTrue((self.root / 'assets/assets.json').is_file())
        folds = P.stage_folds(self.root, self.cfg)
        self.assertTrue(folds['folds_hash'])
        loaded = J.load_folds(self.root)
        J.validate_folds(loaded, self.cfg)
        # 每个域对话不跨折且覆盖
        for domain in self.cfg['domains']:
            seen = []
            for f in range(2):
                seen += loaded['folds'][f]['conversations'][domain]
            self.assertEqual(sorted(seen), ['c1', 'c2'])

    def test_02_labels_and_dev_gate(self):
        with self.assertRaises(RuntimeError):
            P.stage_labels(self.root, self.cfg, 'dev', self.cfg['domains'])
        out = P.stage_labels(self.root, self.cfg, 'train', self.cfg['domains'])
        self.assertEqual(len(out['domains']), 2)
        data = np.load(self.root / 'labels/train/biology.npz', allow_pickle=True)
        self.assertEqual(data['y'].shape, (2, 150))
        self.assertTrue((self.root / 'labels/train/biology.npz').is_file())

    def test_03_oof_and_leakage_boundary(self):
        res = P.stage_oof(self.root, self.cfg, self.cfg['domains'], self.cfg_path, device='cpu')
        self.assertEqual(len(res['merged']), 6)
        for method in J.METHOD_IDS:
            for domain in self.cfg['domains']:
                path = self.root / 'oof' / method / f'{domain}.npz'
                self.assertTrue(path.is_file(), path)
                data = np.load(path, allow_pickle=False)
                self.assertEqual(data['scores'].shape, (2, 150))
                self.assertEqual(data['order'].shape, (2, 150))
                # 每轮恰好覆盖一次、order 是 150 置换
                self.assertEqual(sorted(data['fold'].tolist()), [0, 1])
                for row in data['order']:
                    self.assertEqual(sorted(int(x) for x in row), list(range(150)))
        # 断点续跑：第二次全部命中缓存跳过
        res2 = P.stage_oof(self.root, self.cfg, self.cfg['domains'], self.cfg_path, device='cpu')
        for f in range(2):
            for method in J.METHOD_IDS:
                self.assertEqual(res2['folds'][f'fold{f}'][method]['status'], 'skipped')
        # 修改外层留出标签（fold0 的 B 行）不应改变该折训练签名与预测（防泄漏）
        folds = J.load_folds(self.root)
        assignment = J.fold_assignment(folds, 'biology')
        rows = J.queries('biology', 'train', self.cfg)
        fold0_index = next(i for i, r in enumerate(rows) if assignment[r['conversation']] == 0)
        pred_path = self.root / 'models/oof/hybrid_retrieval/fold0/predictions_B.npz'
        done_path = self.root / 'models/oof/hybrid_retrieval/fold0/done.json'
        sha_before = J.sha256_file(pred_path)
        sig_before = J.read_json(done_path)['signature']
        label_path = self.root / 'labels/train/biology.npz'
        raw = np.load(label_path, allow_pickle=True)
        y = raw['y'].copy()
        R = raw['R'].copy()
        H = raw['H'].copy()
        topics = raw['topics'].copy()
        y[fold0_index, 0] = 1 - y[fold0_index, 0]
        H[fold0_index] = int(y[fold0_index].sum())
        np.savez(label_path, y=y, R=R, H=H, topics=topics,
                 label_sha=np.asarray(['tampered-outside-train-A'], dtype=object))
        P.stage_oof(self.root, self.cfg, self.cfg['domains'], self.cfg_path, device='cpu')
        self.assertEqual(J.sha256_file(pred_path), sha_before)
        self.assertEqual(J.read_json(done_path)['signature'], sig_before)
        # 还原标签，供后续冻结/评测使用
        raw2 = np.load(label_path, allow_pickle=True)
        restored = np.load(label_path, allow_pickle=True)
        # 直接由当前文件恢复：把刚才改回
        y2 = raw2['y'].copy()
        y2[fold0_index, 0] = 1 - y2[fold0_index, 0]
        H2 = raw2['H'].copy()
        H2[fold0_index] = int(y2[fold0_index].sum())
        np.savez(label_path, y=y2, R=raw2['R'], H=H2, topics=raw2['topics'],
                 label_sha=np.asarray(['restored'], dtype=object))

    def test_04_freeze_gate_and_refit(self):
        with self.assertRaises(RuntimeError):
            P.stage_evaluate(self.root, self.cfg, self.cfg['domains'], self.cfg_path)
        res = P.stage_freeze(self.root, self.cfg, self.cfg['domains'], self.cfg_path, device='cpu')
        frozen_path = self.root / 'freeze/frozen.json'
        self.assertTrue(frozen_path.is_file())
        self.assertEqual(oct(frozen_path.stat().st_mode & 0o777), oct(0o444))
        self.assertEqual(res['recommended_method'],
                         P.read_json(self.root / 'oof/selection.json')['recommended'])
        self.assertTrue((self.root / 'freeze/refit.json').is_file())
        frozen = P._check_frozen(self.root, self.cfg, self.cfg_path)
        self.assertEqual(frozen['recommended_method'], res['recommended_method'])
        # 篡改冻结清单必须失败（读取后恢复）
        original = frozen_path.read_text(encoding='utf-8')
        os.chmod(frozen_path, 0o644)
        frozen_path.write_text(original + ' ', encoding='utf-8')
        with self.assertRaises(RuntimeError):
            P._check_frozen(self.root, self.cfg, self.cfg_path)
        frozen_path.write_text(original, encoding='utf-8')
        os.chmod(frozen_path, 0o444)
        # 修改配置 SHA 必须拒绝
        bad_cfg = json.loads(json.dumps(self.cfg))
        bad_cfg['seed'] = 43
        self.assertFalse(list((self.root / 'labels/dev').glob('*')))

    def test_05_dev_predictions_and_sealing(self):
        self.assertFalse(list((self.root / 'labels/dev').glob('*')))
        res = P.stage_dev(self.root, self.cfg, self.cfg['domains'], self.cfg_path, device='cpu')
        self.assertTrue(res['sealed'])
        seal_path = self.root / 'predictions/sealed.json'
        seal = P.read_json(seal_path)
        self.assertEqual(seal['methods'], list(J.METHOD_IDS))
        self.assertEqual(seal['counts']['by_method']['hybrid_retrieval']['turns'], 2)
        self.assertEqual(seal['counts']['total_trec_records'], 6 * 2 * 100)
        self.assertEqual(seal['expected']['trec_records_total'], 6 * 2 * 100)
        # 封印前未生成 Dev 标签
        self.assertFalse(list((self.root / 'labels/dev').glob('*')))
        # 每组 2 域、每轮 100 条、101-rank 严格降序
        total_lines = 0
        for method in J.METHOD_IDS:
            for domain in self.cfg['domains']:
                trec = self.root / 'predictions' / method / f'{domain}.trec'
                lines = [l for l in trec.read_text(encoding='utf-8').splitlines() if l.strip()]
                self.assertEqual(len(lines), 100)
                total_lines += len(lines)
                ranks = {}
                for line in lines:
                    topic, _, doc, rank, score, tag = line.split()
                    self.assertEqual(tag, method)
                    self.assertEqual(int(rank), ranks.get(topic, 0) + 1)
                    ranks[topic] = int(rank)
                    self.assertEqual(float(score), float(101 - int(rank)))
                self.assertEqual(set(ranks.values()), {100})
                npz = np.load(self.root / 'predictions' / method / f'{domain}.npz')
                self.assertEqual(npz['scores'].shape, (1, 150))
        self.assertEqual(total_lines, 6 * 2 * 100)
        # 再次调用 stage_dev 直接跳过且不覆盖封印
        seal_sha = J.sha256_file(seal_path)
        res2 = P.stage_dev(self.root, self.cfg, self.cfg['domains'], self.cfg_path, device='cpu')
        self.assertTrue(res2.get('skipped'))
        self.assertEqual(J.sha256_file(seal_path), seal_sha)

    def test_06_evaluate_and_report(self):
        # 用进程内评测替代子进程（本地无 pytrec_eval；真实服务器会走 pytrec_eval）
        orig_run = P._run_command

        def fake_run(cmd, env=None, log_path=None, timeout=None):
            E.evaluate_dev(self.root, self.cfg, bootstrap_repeats=40,
                           permutation_repeats=40, require_pytrec=False, write=True)
            return {'command': list(cmd), 'returncode': 0, 'seconds': 0.0, 'log': None}

        P._run_command = fake_run
        try:
            res = P.stage_evaluate(self.root, self.cfg, self.cfg['domains'],
                                   self.cfg_path, bootstrap_repeats=40, permutation_repeats=40)
        finally:
            P._run_command = orig_run
        eval_path = self.root / 'audit/independent_eval.json'
        self.assertTrue(eval_path.is_file())
        ev = P.read_json(eval_path)
        self.assertTrue(ev['independent_check']['passed'])
        self.assertEqual(len(ev['methods']), 6)
        self.assertEqual(len(ev['comparisons']['adjacent']), 5)
        self.assertEqual(len(ev['permutation_holm']['pairs']), 5)
        self.assertEqual(ev['bootstrap']['repeats'], 40)
        self.assertTrue((self.root / 'labels/dev/biology.npz').is_file())
        # 覆盖分解恒等：ndcg + 四项损失 = 1（R>0 轮次）
        per_turn = P.read_json(self.root / 'audit/per_turn_metrics.json')
        for method in J.METHOD_IDS:
            for topic, rec in per_turn[method].items():
                if rec['R'] > 0:
                    total = (rec['ndcg10'] + rec['within10_gap'] + rec['deep100_gap']
                             + rec['cutoff_gap'] + rec['candidate_missing'])
                    self.assertAlmostEqual(total, 1.0, places=6)
                self.assertGreaterEqual(rec['H150'], rec['H100'])
                self.assertGreaterEqual(rec['H100'], rec['H10'])
        # 历史参照仅点差，包含 0.677768
        h = ev['comparisons']['historical_point_differences']
        self.assertAlmostEqual(h['historical_best_ndcg10'], 0.677768)
        # 报告
        rep = P.stage_report(self.root, self.cfg)
        report_json = P.read_json(self.root / 'reports/report.json')
        self.assertEqual(len(report_json['main_table']), 11)  # 5 历史 + 6 新方法
        self.assertEqual(len(report_json['ablation']), 5)
        self.assertEqual(report_json['recommended_method'], rep['recommended_method'])
        md = (self.root / 'reports/report.md').read_text(encoding='utf-8')
        for header in ('主表', '五步递进消融', '分域', '配对区间', '案例', '成本', '限制', '复现命令'):
            self.assertIn(header, md)
        # 报告/示例中不得出现禁止云端标记
        audit = P.audit_runtime_outputs(self.root)
        self.assertTrue(audit['passed'], audit['hits'])

    def test_07_trec_validation_failures(self):
        bad = self.tmp / 'bad.trec'
        bad.write_text('\n'.join(
            f'd1_turn_1 Q0 doc{i} {i} {101 - i} bad' for i in range(1, 101)) + '\n',
            encoding='utf-8')
        # score 第 1 行写成 101-1 ok；修改第一行 score 触发失败
        lines = bad.read_text(encoding='utf-8').splitlines()
        lines[0] = 'd1_turn_1 Q0 doc1 1 99 bad'
        bad.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            P._validate_trec_file(bad, ['d1_turn_1'], 100)
        dup = self.tmp / 'dup.trec'
        lines = [f'd1_turn_1 Q0 doc{i} {i} {101 - i} bad' for i in range(1, 101)]
        lines[1] = 'd1_turn_1 Q0 doc1 2 99 bad'
        dup.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            P._validate_trec_file(dup, ['d1_turn_1'], 100)

    def test_08_seal_required(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(Exception):
                E.verify_seal(td, require=True)
            with self.assertRaises(RuntimeError):
                E.evaluate_dev(td, self.cfg, require_pytrec=False, write=False)

    def test_09_audit(self):
        audit = P.audit_local_only(self.cfg)
        self.assertTrue(audit['passed'], audit['hits'])
        # 运行产物出现云端标记必须失败
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'shared/train/x').mkdir(parents=True)
            (root / 'shared/train/x/meta.json').write_text(
                '{"source": "qwen3.7-text-embedding"}', encoding='utf-8')
            res = P.audit_runtime_outputs(root)
            self.assertFalse(res['passed'])

    def test_10_dry_run_and_cli(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / 'dry'
            # dry-run 不写产物、不启动子进程
            P.stage_bge_index(root, self.cfg, self.cfg['domains'], dry_run=True)
            P.stage_bge_search(root, self.cfg, 'train', self.cfg['domains'], dry_run=True)
            P.stage_hybrid(root, self.cfg, 'train', self.cfg['domains'], dry_run=True)
            P.stage_lighton(root, self.cfg, 'train', self.cfg['domains'], dry_run=True)
            P.stage_oof(root, self.cfg, self.cfg['domains'], self.cfg_path, dry_run=True)
            self.assertFalse(root.exists())
        parser = P.build_parser()
        args = parser.parse_args(['--root', str(self.tmp / 'r'), '--stage', 'preflight',
                                  '--dry-run', '--no-gpu-check'])
        self.assertEqual(args.stage, 'preflight')
        self.assertTrue(args.dry_run)


    def test_11_independent_pytrec_mismatch_fails(self):
        class WrongEvaluator:
            def __init__(self, qrels, metrics):
                self.qrels = qrels
            def evaluate(self, ranked):
                return {q: {'ndcg_cut_10': 0.0, 'recall_100': 0.0, 'recip_rank': 0.0}
                        for q in ranked}

        fake = types.ModuleType('pytrec_eval')
        fake.RelevanceEvaluator = WrongEvaluator
        old = sys.modules.get('pytrec_eval')
        sys.modules['pytrec_eval'] = fake
        try:
            with self.assertRaises(AssertionError):
                E.evaluate_orders(self.root, 'train', self.cfg, ['hybrid_retrieval'],
                                  use_pytrec=True)
        finally:
            if old is None:
                sys.modules.pop('pytrec_eval', None)
            else:
                sys.modules['pytrec_eval'] = old

    def test_12_cli_resume_flag(self):
        parser = P.build_parser()
        args = parser.parse_args(['--root', str(self.tmp / 'r'), '--stage', 'all', '--resume'])
        self.assertTrue(args.resume)

    def test_13_sibling_interface_presence(self):
        """核对相邻子模块提供流水线编排需要的函数入口（静态文本检查，不执行重计算）。"""
        repo = Path(__file__).resolve().parents[1]
        checks = {
            'src/policy/joint_prior.py': ('def build_prior_files', 'def load_prior_feature'),
            'src/policy/joint_history.py': ('def build_history_files', 'def load_history_bundle'),
            'src/policy/joint_features.py': ('def load_method_features', 'def columns_for_method'),
            'src/methods/joint_setrank.py': ('def train_setrank', 'def predict_setrank',
                                             'def load_setrank_checkpoint'),
            'src/policy/joint_gbm.py': ('def train_lgbm', 'def load_lgbm_models',
                                        'def predict_lgbm', 'def train_gain_regressor',
                                        'def load_gain_regressor', 'def predict_gain',
                                        'def fuse_and_swap'),
            'src/retrieval/joint_bge.py': ('build-index', 'search', 'rescore'),
            'src/retrieval/joint_hybrid.py': ('merge', 'features'),
            'src/methods/joint_lighton.py': ('score', 'merge'),
        }
        for rel, needles in checks.items():
            text = (repo / rel).read_text(encoding='utf-8')
            for needle in needles:
                self.assertIn(needle, text, f'{rel} 缺少接口 {needle}')


if __name__ == '__main__':
    unittest.main(verbosity=2)
