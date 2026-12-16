"""Unit and end-to-end synthetic tests for src/mlp/.

Verifies:
1. Query-wise normalization: zero-variance columns (e.g. turn-0 history) produce no NaN,
   turn-level context features are preserved (not zeroed), gap-to-max <= 0 with max 0.
2. BM25 residual zero-initialization: both ResidualMLP and GatedDualMLP reproduce exact
   BM25 ranking at epoch 0.
3. Listwise Softmax loss: safely handles zero-positive queries and improves ranking.
4. End-to-end pipeline: prepare_domain (starter backend) -> train_single (concat / dual /
   gated) -> exported TREC files pass evaluation.audit.read_checked and match B1 candidates.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from common.base import run_path
from evaluation.audit import read_checked
from mlp.dataset import (
    FEATURE_SETS,
    branch_slices,
    conversation_fold_mask,
    query_wise_anchor,
    transform_features,
)
from mlp.losses import compute_loss, listwise_softmax_loss
from mlp.model import build_model
from mlp.prepare import (
    FEATURE_NAMES,
    TURN_LEVEL_FEATURES,
    DocPassageCache,
    content_bigrams,
    cross_term_proximity,
    min_distinct_term_proximity,
    prepare_domain,
)
from mlp.run import (
    WeightAverager,
    build_lr_scheduler,
    ndcg_at_10_from_scores,
    train_cv,
    train_single,
)


class MlpCoreTests(unittest.TestCase):
    def test_query_wise_norm_safety_and_turn_context_preservation(self):
        rng = np.random.default_rng(7)
        raw = rng.uniform(0.0, 5.0, size=(4, 100, len(FEATURE_NAMES))).astype(np.float32)
        # Simulate turn-0 query where all history features are identically zero
        for i, name in enumerate(FEATURE_NAMES):
            if 'history' in name or 'last_turn' in name:
                raw[0, :, i] = 0.0
        # Set constant turn-level features per query
        depth_idx = FEATURE_NAMES.index('depth_norm')
        pron_idx = FEATURE_NAMES.index('has_pronoun')
        raw[1, :, depth_idx] = 0.5
        raw[1, :, pron_idx] = 1.0

        x, names, _ = transform_features(raw, FEATURE_SETS['dual'], norm='query', add_gap_to_max=True)
        self.assertTrue(np.isfinite(x).all(), 'Query-wise normalization produced NaN/Inf')

        # Turn-level context features must NOT be zeroed out by per-query centering
        self.assertAlmostEqual(float(x[1, 0, names.index('depth_norm')]), 0.5, places=6)
        self.assertAlmostEqual(float(x[1, 0, names.index('has_pronoun')]), 1.0, places=6)

        # Gap-to-max columns must be <= 0 with max == 0 for every query
        for j, name in enumerate(names):
            if name.endswith('_gap'):
                self.assertTrue((x[:, :, j] <= 1e-6).all())
                self.assertTrue(np.allclose(x[:, :, j].max(axis=1), 0.0, atol=1e-6))

    def test_residual_zero_init_matches_exact_bm25_order(self):
        rng = np.random.default_rng(123)
        raw = rng.uniform(0.1, 10.0, size=(6, 100, len(FEATURE_NAMES))).astype(np.float32)
        bm25 = rng.uniform(0.0, 20.0, size=(6, 100)).astype(np.float32)
        x, names, _ = transform_features(raw, FEATURE_SETS['dual'], norm='query', add_gap_to_max=True)
        anchor = query_wise_anchor(bm25)

        xt = torch.as_tensor(x, dtype=torch.float32)
        at = torch.as_tensor(anchor, dtype=torch.float32)

        for arch in ('mlp', 'gated'):
            slices = branch_slices(names) if arch == 'gated' else None
            model = build_model(arch=arch, input_dim=len(names), slices=slices, residual=True)
            model.eval()
            with torch.no_grad():
                scores = model(xt, at).numpy()
            for q in range(6):
                bm25_order = np.argsort(-bm25[q], kind='stable')
                pred_order = np.argsort(-scores[q], kind='stable')
                np.testing.assert_array_equal(pred_order, bm25_order)

    def test_listwise_loss_handles_zero_positive_queries_and_optimizes(self):
        # All-zero labels batch must return finite zero loss
        s = torch.randn(4, 100, requires_grad=True)
        y_empty = torch.zeros(4, 100)
        loss_empty = listwise_softmax_loss(s, y_empty)
        self.assertTrue(torch.isfinite(loss_empty))
        self.assertEqual(float(loss_empty.item()), 0.0)

        # Mixed batch with one zero-positive query and one positive query
        y = torch.zeros(2, 10)
        y[1, 3] = 1.0
        s2 = torch.zeros(2, 10, requires_grad=True)
        opt = torch.optim.SGD([s2], lr=0.5)
        init_loss = float(compute_loss('listwise', s2, y).item())
        for _ in range(20):
            opt.zero_grad()
            loss = compute_loss('listwise', s2, y)
            loss.backward()
            opt.step()
        final_loss = float(compute_loss('listwise', s2, y).item())
        self.assertLess(final_loss, init_loss)
        self.assertEqual(int(s2[1].argmax().item()), 3)

    def test_maxp_bigram_and_proximity_signals(self):
        # Doc 0: query terms ("clear", "password") and history term ("router") appear adjacent inside one passage
        filler = ['filler'] * 400
        doc_close = filler + ['reset', 'router', 'clear', 'password'] + filler
        # Doc 1: same exact words, but scattered 400 words apart across the long doc
        doc_far = ['router'] + filler + ['clear'] + filler + ['password']
        cache = DocPassageCache([doc_close, doc_far], window_size=150, stride=75)
        e_close, e_far = cache.get(0), cache.get(1)
        idf = {'router': 3.0, 'reset': 2.5, 'clear': 3.0, 'password': 3.5}

        # #5 Bigram: ("clear", "password") present in close doc, absent in far doc
        q_bg = content_bigrams(['clear', 'password'])
        self.assertGreater(len(q_bg & e_close['bigrams']), len(q_bg & e_far['bigrams']))

        # #5 Proximity: close doc >> far doc
        p_close = min_distinct_term_proximity({'clear', 'password'}, e_close['pos'], idf)
        p_far = min_distinct_term_proximity({'clear', 'password'}, e_far['pos'], idf)
        self.assertGreater(p_close, p_far * 3.0)

        # #5 Cross-branch proximity (q vs h)
        cp_close = cross_term_proximity({'clear', 'password'}, {'router'}, e_close['pos'], idf)
        cp_far = cross_term_proximity({'clear', 'password'}, {'router'}, e_far['pos'], idf)
        self.assertGreater(cp_close, cp_far * 3.0)

        # #4 MaxP: best 150-token window in close doc hits BOTH q and h simultaneously, far doc does not
        max_joint_close = max(
            (len({'clear', 'password'} & ws) / 2.0) * (len({'router'} & ws) / 1.0)
            for ws, _ in e_close['windows']
        )
        max_joint_far = max(
            (len({'clear', 'password'} & ws) / 2.0) * (len({'router'} & ws) / 1.0)
            for ws, _ in e_far['windows']
        )
        self.assertEqual(max_joint_close, 1.0)
        self.assertEqual(max_joint_far, 0.0)

    def test_hard_gate_completely_silences_history_branch_on_turn_zero(self):
        rng = np.random.default_rng(99)
        raw = rng.uniform(0.1, 5.0, size=(2, 100, len(FEATURE_NAMES))).astype(np.float32)
        depth_idx = FEATURE_NAMES.index('depth_norm')
        raw[0, :, depth_idx] = 0.0   # Turn 0: no history
        raw[1, :, depth_idx] = 0.25  # Turn 2: has history

        x, names, _ = transform_features(raw, FEATURE_SETS['dual'], norm='query', add_gap_to_max=True)
        slices = branch_slices(names)
        model = build_model(arch='gated', input_dim=len(names), slices=slices, residual=False, hard_gate=True)
        model.eval()

        # Perturb all history features arbitrarily on turn 0 -> output must be bit-identical
        x_pert = x.copy()
        x_pert[0, :, slices['h']] = 999.0

        with torch.no_grad():
            s1, g1 = model.forward_with_gate(torch.as_tensor(x))
            s2, g2 = model.forward_with_gate(torch.as_tensor(x_pert))

        # Turn 0 gate must be identically zero and immune to history perturbation
        self.assertTrue(torch.all(g1[0] == 0.0))
        self.assertTrue(torch.allclose(s1[0], s2[0], atol=0.0))
        # Turn > 0 gate must be strictly in (0, 1)
        self.assertTrue(torch.all((g1[1] > 0.0) & (g1[1] < 1.0)))

    def test_end_to_end_prepare_train_and_audit_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / 'data'
            root = tmp_path / 'run'
            dom_dir = data_dir / 'synth'
            dom_dir.mkdir(parents=True)

            # Build 120 synthetic documents
            docs = []
            topics_vocab = ['router', 'password', 'wpa3', 'enzyme', 'catalysis', 'battery', 'solar', 'torque']
            for i in range(120):
                kw = topics_vocab[i % len(topics_vocab)]
                kw2 = topics_vocab[(i * 3) % len(topics_vocab)]
                docs.append({
                    'doc_id': f'doc_{i:03d}',
                    'content': f'Document {i} about {kw} and {kw2} system configuration details version {i % 7}.',
                })
            (dom_dir / 'documents.jsonl').write_text(
                '\n'.join(json.dumps(d) for d in docs) + '\n', encoding='utf-8'
            )

            # Build 6 multi-turn conversations (so 80/20 split has both fit and valid)
            convs = []
            qrel_lines = []
            for c in range(6):
                kw_a = topics_vocab[c % len(topics_vocab)]
                kw_b = topics_vocab[(c + 1) % len(topics_vocab)]
                turns = [
                    {
                        'turn_id': 1,
                        'query': f'How does {kw_a} work?',
                        'conversation_history': 'No previous conversation.',
                    },
                    {
                        'turn_id': 2,
                        'query': f'Does it affect {kw_b}?',
                        'conversation_history': f'User: How does {kw_a} work?\nAssistant: {kw_a} controls the setup.',
                    },
                ]
                convs.append({'id': f'conv_{c}', 'turns': turns})
                # Mark a matching doc as relevant for each turn
                qrel_lines.append(f'conv_{c}_turn_1 0 doc_{c % len(topics_vocab):03d} 1')
                qrel_lines.append(f'conv_{c}_turn_2 0 doc_{(c + 1) % len(topics_vocab):03d} 1')

            (dom_dir / 'benchmark_train.json').write_text(json.dumps(convs), encoding='utf-8')
            (dom_dir / 'qrels_train.txt').write_text('\n'.join(qrel_lines) + '\n', encoding='utf-8')

            prepare_domain(data_dir, root, 'synth', ['train'], backend='starter', depth=100)
            self.assertTrue((root / 'mlp_data/synth/train.npz').exists())
            self.assertTrue((root / 'synth/valid/b1.trec').exists())

            for cfg in [
                dict(name='03_mlp_concat_res', arch='mlp', feature_set='concat'),
                dict(name='03_mlp_dual_res', arch='mlp', feature_set='dual'),
                dict(name='03_mlp_gated_res', arch='gated', feature_set='dual'),
            ]:
                summary = train_single(
                    root=root, domains=['synth'], epochs=3, batch_size=4,
                    device_str='cpu', seed=42, **cfg,
                )
                self.assertIsNotNone(summary['best_valid_ndcg10'])
                out_trec = run_path(root, 'synth', 'valid', cfg['name'])
                self.assertTrue(out_trec.exists())

                doc_set = {d['doc_id'] for d in docs}
                b1_run, _ = read_checked(run_path(root, 'synth', 'valid', 'b1'), doc_set,
                                         {ln.split()[0] for ln in qrel_lines}, allow_missing=True)
                mlp_run, _ = read_checked(out_trec, doc_set, set(b1_run.keys()), allow_missing=False)
                # Candidate set invariant: reranking must keep exact same top-100 set as B1
                for q in b1_run:
                    self.assertEqual({d for d, _ in mlp_run[q]}, {d for d, _ in b1_run[q]})

            # Verify train.npz stores exact ideal_dcg10
            tr_npz = dict(np.load(root / 'mlp_data/synth/train.npz'))
            self.assertIn('ideal_dcg10', tr_npz)
            self.assertEqual(tr_npz['ideal_dcg10'].shape[0], tr_npz['labels'].shape[0])

            # Build synthetic dev split and verify dev.npz has NO labels/ideal_dcg10 and CV ensemble passes audit
            (dom_dir / 'benchmark_dev.json').write_text(json.dumps(convs[:3]), encoding='utf-8')
            prepare_domain(data_dir, root, 'synth', ['dev'], backend='starter', depth=100)
            dev_npz = dict(np.load(root / 'mlp_data/synth/dev.npz'))
            self.assertNotIn('labels', dev_npz)
            self.assertNotIn('ideal_dcg10', dev_npz)

            cv_sum = train_cv(
                root=root, domains=['synth'], name='03_mlp_cv_test',
                arch='gated', feature_set='dual', hard_gate=True, add_gate_context=True,
                epochs=4, batch_size=4, n_folds=3, seeds=[42], device_str='cpu',
                lr_schedule='cosine', weight_avg='ema', export_dev=True,
            )
            self.assertTrue(cv_sum['exact_idcg'])
            self.assertEqual(cv_sum['ensemble_size'], 3)
            dev_trec = run_path(root, 'synth', 'dev', '03_mlp_cv_test')
            self.assertTrue(dev_trec.exists())
            b1_dev, _ = read_checked(
                run_path(root, 'synth', 'dev', 'b1'), doc_set,
                {f'conv_{c}_turn_{t}' for c in range(3) for t in (1, 2)},
                allow_missing=False,
            )
            cv_dev, _ = read_checked(dev_trec, doc_set, set(b1_dev.keys()), allow_missing=False)
            for q in b1_dev:
                self.assertEqual({d for d, _ in cv_dev[q]}, {d for d, _ in b1_dev[q]})

    def test_warmup_cosine_scheduler_ema_swa_exact_idcg_and_kfolds(self):
        # 1) Warmup + Cosine schedule shape
        param = torch.nn.Parameter(torch.zeros(2))
        opt = torch.optim.AdamW([param], lr=1e-3)
        sched = build_lr_scheduler(opt, total_steps=100, schedule='cosine', warmup_ratio=0.1, min_lr_ratio=0.01)
        lrs = []
        for _ in range(100):
            lrs.append(opt.param_groups[0]['lr'])
            opt.step()
            sched.step()
        self.assertAlmostEqual(lrs[0], 1e-4, places=7)
        self.assertAlmostEqual(lrs[9], 1e-3, places=7)
        self.assertLess(lrs[-1], 2e-5)
        self.assertGreater(lrs[-1], 9e-6)

        # 2) EMA and SWA weight averaging
        lin = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            lin.weight.fill_(1.0)
        ema = WeightAverager(lin, mode='ema', ema_decay=0.5)
        with torch.no_grad():
            lin.weight.fill_(3.0)
        ema.update_step(lin)
        with ema.apply_for_eval(lin):
            self.assertGreater(float(lin.weight.mean().item()), 1.0)
            self.assertLess(float(lin.weight.mean().item()), 3.0)
        self.assertAlmostEqual(float(lin.weight.mean().item()), 3.0, places=6)

        swa = WeightAverager(lin, mode='swa', swa_start_epoch=2)
        with torch.no_grad():
            lin.weight.fill_(2.0)
        swa.update_epoch(lin, epoch=1)
        self.assertFalse(swa.has_average())
        swa.update_epoch(lin, epoch=2)
        with torch.no_grad():
            lin.weight.fill_(4.0)
        swa.update_epoch(lin, epoch=3)
        with swa.apply_for_eval(lin):
            self.assertAlmostEqual(float(lin.weight.mean().item()), 3.0, places=6)

        # 3) Exact full-qrels IDCG vs within-pool IDCG
        scores = np.array([10.0, 5.0, 1.0], dtype=np.float32)
        labels = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        pool_ndcg = ndcg_at_10_from_scores(scores, labels)
        exact_ndcg = ndcg_at_10_from_scores(scores, labels, ideal_dcg10=1.0 + 1.0 / np.log2(3.0))
        self.assertAlmostEqual(pool_ndcg, 1.0, places=6)
        self.assertLess(exact_ndcg, 0.65)

        # 4) Conversation-level K-fold partition has zero leakage and full coverage
        rows = [{'conversation': f'c{c}', 'topic': f'c{c}_t{t}'} for c in range(10) for t in range(3)]
        seen = np.zeros(len(rows), dtype=int)
        for f in range(5):
            mask = conversation_fold_mask(rows, fold_idx=f, n_folds=5, fold_seed=42)
            seen += mask.astype(int)
            val_convs = {rows[i]['conversation'] for i in range(len(rows)) if mask[i]}
            fit_convs = {rows[i]['conversation'] for i in range(len(rows)) if not mask[i]}
            self.assertFalse(val_convs & fit_convs)
        self.assertTrue(np.all(seen == 1))


if __name__ == '__main__':
    unittest.main()
