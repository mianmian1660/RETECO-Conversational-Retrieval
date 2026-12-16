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
from mlp.batch_fullcorpus_emb import (
    download_and_merge_completed_domains,
    make_custom_id,
    parse_custom_id,
    poll_batches,
    prepare_batch_shards,
    submit_pending_shards,
)
from mlp.build_v3_local import (
    V3_LOCAL_SCHEMA,
    V3_Q37_SESSION_SCHEMA,
    compute_local_session_carryover,
    compute_q37_session_features,
    extract_last_assistant,
    within_query_rank_pct,
)
from mlp.dataset import (
    FEATURE_SETS,
    branch_slices,
    conversation_fold_mask,
    load_split_dataset,
    query_wise_anchor,
    transform_features,
)
from mlp.lgbm_fuse import _flatten_bundles_for_lgbm, _simplex_grid
from mlp.losses import compute_loss, lambdarank_ndcg10_loss, listwise_softmax_loss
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
from mlp.extract_bailian_emb import (
    DashScopeEmbeddingClient,
    QUERY_VIEWS,
    _ContentFilterError,
    _MalformedResponseError,
    _parse_embeddings_response,
    build_query_views,
    build_sidecar_schema,
    chunk_document,
    compute_14_features,
    compute_candidates_hash,
    encode_texts_batched,
    extract_assistant_history,
    extract_domain,
    extract_first_question,
    l2_normalize,
)
from mlp.extract_bailian_rerank import (
    DashScopeRerankClient,
    _parse_rerank_response,
    build_rerank_features,
    build_rerank_query_text,
    build_rerank_sidecar_schema,
    enforce_request_token_budget,
    estimate_rerank_tokens,
    extract_domain_rerank,
    select_funnel_topk,
    truncate_document_for_rerank,
)
from mlp.run import (
    WeightAverager,
    build_lr_scheduler,
    concat_tensors,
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


class _FakeEmbeddingClient:
    """Deterministic offline embedding mock for unit testing Bailian extraction."""

    def __init__(self, dimension: int = 16, fail_on_call: int = None):
        self.dimension = dimension
        self.fail_on_call = fail_on_call
        self.calls = []
        self.total_tokens = 0
        self.total_requests = 0

    def embed_batch(self, texts: list, text_type: str = 'document', instruct: str = '') -> np.ndarray:
        call_idx = len(self.calls)
        self.calls.append((list(texts), text_type, instruct))
        if self.fail_on_call is not None and call_idx == self.fail_on_call:
            raise RuntimeError('Simulated transient API failure')
        vecs = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i, t in enumerate(texts):
            seed = int.from_bytes(t.encode('utf-8')[:8].ljust(8, b'\0'), 'little') ^ (len(t) * 131)
            rng = np.random.default_rng(seed & 0xFFFFFFFF)
            vecs[i] = rng.standard_normal(self.dimension).astype(np.float32)
        self.total_tokens += sum(max(1, len(t) // 3) for t in texts)
        self.total_requests += 1
        return l2_normalize(vecs)


class BailianEmbeddingTests(unittest.TestCase):
    def test_query_views_parsing_and_document_chunking(self):
        # T1 (empty history)
        t1 = build_query_views({'query': 'What is photosynthesis?', 'history': 'No previous conversation.'})
        self.assertEqual(t1['full'], 'What is photosynthesis?')
        self.assertEqual(t1['curr'], 'What is photosynthesis?')
        for k in ('hist', 'last', 'first', 'uhist', 'ahist'):
            self.assertEqual(t1[k], '')

        # Multi-turn Q:/A: history
        hist = (
            'Q: What is photosynthesis?\n'
            'A: Plants convert light energy into chemical energy.\n'
            'Q: Does it happen in chloroplasts?\n'
            'A: Yes, chlorophyll absorbs sunlight inside thylakoids.'
        )
        t3 = build_query_views({'query': 'Can it run at night?', 'history': hist})
        self.assertEqual(extract_first_question(hist), 'What is photosynthesis?')
        self.assertIn('Plants convert light energy', extract_assistant_history(hist))
        self.assertIn('chlorophyll absorbs sunlight', extract_assistant_history(hist))
        self.assertNotIn('What is photosynthesis?', extract_assistant_history(hist))
        self.assertIn('Does it happen in chloroplasts?', t3['last'])
        self.assertIn('What is photosynthesis?', t3['uhist'])
        self.assertIn('Does it happen in chloroplasts?', t3['uhist'])
        self.assertNotIn('chlorophyll', t3['uhist'])

        # Chunking: short -> 1 chunk, medium-long -> 2 chunks with overlap, very long -> head + tail
        self.assertEqual(chunk_document('   '), [])
        self.assertEqual(len(chunk_document('a' * 500, max_chunk_chars=6000)), 1)
        ch_med = chunk_document('a' * 4000 + 'b' * 3000, max_chunk_chars=6000, overlap_chars=500, max_chunks=2)
        self.assertEqual(len(ch_med), 2)
        self.assertEqual(len(ch_med[0]), 6000)
        self.assertEqual(len(ch_med[1]), 1500)
        ch_long = chunk_document('x' * 7000 + 'm' * 5000 + 'z' * 7000, max_chunk_chars=6000, overlap_chars=500, max_chunks=2)
        self.assertEqual(len(ch_long), 2)
        self.assertTrue(ch_long[0].startswith('xxxx'))
        self.assertTrue(ch_long[1].endswith('zzzz'))

    def test_compute_14_features_masking_and_values(self):
        # 4 docs: doc 0 has 2 chunks, docs 1..3 have 1 chunk each; dim = 4
        doc_corpus_idx = np.array([10, 20, 30, 40], dtype=np.int32)
        doc_offsets = np.array([0, 2, 3, 4, 5], dtype=np.int32)
        doc_vecs = np.array([
            [1.0, 0.0, 0.0, 0.0],  # doc 0 chunk 0
            [0.0, 1.0, 0.0, 0.0],  # doc 0 chunk 1
            [0.0, 1.0, 0.0, 0.0],  # doc 1
            [0.0, 0.0, 1.0, 0.0],  # doc 2
            [0.0, 0.0, 0.0, 1.0],  # doc 3
        ], dtype=np.float16)

        # 2 queries: Q0 is T1 (depth=0), Q1 is T2 (depth=1)
        candidates = np.array([[10, 20, 30, 40], [10, 20, 30, 40]], dtype=np.int32)
        depths = np.array([0, 1], dtype=np.int32)
        q_vecs = np.zeros((2, len(QUERY_VIEWS), 4), dtype=np.float16)
        q_valid = np.zeros((2, len(QUERY_VIEWS)), dtype=bool)

        # Q0 (T1): only full and curr valid
        q_vecs[0, 0] = [1.0, 0.0, 0.0, 0.0]
        q_vecs[0, 1] = [1.0, 0.0, 0.0, 0.0]
        q_valid[0, 0] = True
        q_valid[0, 1] = True

        # Q1 (T2): full/curr/hist/last valid
        q_vecs[1, 0] = l2_normalize(np.array([[0.8, 0.6, 0.0, 0.0]]))[0].astype(np.float16)
        q_vecs[1, 1] = [1.0, 0.0, 0.0, 0.0]
        q_vecs[1, 2] = [0.0, 1.0, 0.0, 0.0]
        q_vecs[1, 3] = l2_normalize(np.array([[0.6, 0.8, 0.0, 0.0]]))[0].astype(np.float16)
        q_valid[1, :4] = True

        feats = compute_14_features(
            candidates, depths, doc_corpus_idx, doc_offsets, doc_vecs, q_vecs, q_valid
        )
        self.assertEqual(feats.shape, (2, 4, 14))
        self.assertTrue(np.isfinite(feats).all())

        # T1 checks: history views, sem_q_minus_h, joint_chunk, topic_sim_* all zero
        self.assertTrue(np.allclose(feats[0, :, 2:7], 0.0))
        self.assertTrue(np.allclose(feats[0, :, 9], 0.0))
        self.assertTrue(np.allclose(feats[0, :, 10], 0.0))
        self.assertTrue(np.allclose(feats[0, :, 12:14], 0.0))
        # Doc 0 has 2 chunks ([1,0,0,0] and [0,1,0,0]) -> full_maxp=1.0, full_meanp=0.5, full_top2_meanp=0.5
        self.assertAlmostEqual(float(feats[0, 0, 0]), 1.0, places=3)
        self.assertAlmostEqual(float(feats[0, 0, 7]), 0.5, places=3)
        self.assertAlmostEqual(float(feats[0, 0, 8]), 0.5, places=3)

        # T2 checks: sem_q_minus_h = curr_maxp - hist_maxp; doc 0 matches curr on chunk 0 (1.0) & hist on chunk 1 (1.0)
        self.assertAlmostEqual(float(feats[1, 0, 9]), 0.0, places=3)
        # Joint chunk on doc 0 is 0 because chunk 0 has (1*0) and chunk 1 has (0*1)
        self.assertAlmostEqual(float(feats[1, 0, 10]), 0.0, places=3)
        # Topic drift is constant across candidates and equals dot(curr, hist)=0.0, dot(curr, last)=0.6
        self.assertTrue(np.allclose(feats[1, :, 12], 0.0, atol=1e-3))
        self.assertTrue(np.allclose(feats[1, :, 13], 0.6, atol=1e-2))

    def test_extract_domain_dedup_save_raw_resume_and_recompute(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / 'data'
            mlp_data = tmp_path / 'mlp_data'
            out_dir = tmp_path / 'extra'
            dom = 'tiny'
            (data_dir / dom).mkdir(parents=True)
            (mlp_data / dom).mkdir(parents=True)

            # 12 docs; train uses docs 0..7, dev uses docs 4..11 -> 12 union (4 shared!)
            doc_ids = [f'd{i}' for i in range(12)]
            with (data_dir / dom / 'documents.jsonl').open('w', encoding='utf-8') as f:
                for i, did in enumerate(doc_ids):
                    f.write(json.dumps({'doc_id': did, 'content': f'Document {i} about drones and battery {i}.'}) + '\n')

            train_convs = [{
                'id': 'c1',
                'turns': [
                    {'turn_id': '1', 'query': 'What is LiPo battery?', 'conversation_history': 'No previous conversation.'},
                    {'turn_id': '2', 'query': 'How to charge it safely?',
                     'conversation_history': 'Q: What is LiPo battery?\nA: A lithium polymer battery for drones.'},
                ],
            }]
            dev_convs = [{
                'id': 'c2',
                'turns': [
                    {'turn_id': '1', 'query': 'What is ESC?', 'conversation_history': 'No previous conversation.'},
                ],
            }]
            (data_dir / dom / 'benchmark_train.json').write_text(json.dumps(train_convs), encoding='utf-8')
            (data_dir / dom / 'benchmark_dev.json').write_text(json.dumps(dev_convs), encoding='utf-8')

            (mlp_data / dom / 'document_ids.json').write_text(json.dumps(doc_ids), encoding='utf-8')
            tr_cands = np.array([[0, 1, 2, 3, 4, 5], [2, 3, 4, 5, 6, 7]], dtype=np.int32)
            dv_cands = np.array([[4, 5, 6, 7, 8, 9]], dtype=np.int32)
            np.savez(mlp_data / dom / 'train.npz', candidates=tr_cands, depths=np.array([0, 1], dtype=np.int32))
            np.savez(mlp_data / dom / 'dev.npz', candidates=dv_cands, depths=np.array([0], dtype=np.int32))
            (mlp_data / dom / 'train.rows.json').write_text(json.dumps([
                {'topic': 'c1_turn_1', 'conversation': 'c1', 'depth': 0, 'domain': dom},
                {'topic': 'c1_turn_2', 'conversation': 'c1', 'depth': 1, 'domain': dom},
            ]), encoding='utf-8')
            (mlp_data / dom / 'dev.rows.json').write_text(json.dumps([
                {'topic': 'c2_turn_1', 'conversation': 'c2', 'depth': 0, 'domain': dom},
            ]), encoding='utf-8')

            client = _FakeEmbeddingClient(dimension=16)
            stat1 = extract_domain(
                domain=dom, mlp_data_root=mlp_data, data_dir=data_dir, out_dir=out_dir,
                splits=['train', 'dev'], client=client, model='qwen3.7-text-embedding-flash',
                dimension=16, instruct='test instruct', prefix='q37f', batch_size=5, workers=2,
                save_raw=True,
            )
            # Only docs 0..9 (10 unique docs, NOT 12, NOT 8+6=14) were encoded
            self.assertEqual(stat1['unique_docs'], 10)
            self.assertFalse(stat1['skipped'])
            tr_npz = np.load(out_dir / dom / 'train.npz')
            dv_npz = np.load(out_dir / dom / 'dev.npz')
            self.assertEqual(tr_npz['features'].shape, (2, 6, 14))
            self.assertEqual(dv_npz['features'].shape, (1, 6, 14))
            self.assertEqual(str(dv_npz['candidates_hash']), compute_candidates_hash(dv_cands))
            self.assertNotIn('labels', tr_npz.files)
            self.assertNotIn('labels', dv_npz.files)
            # Raw float16 vectors persisted
            raw_docs = np.load(out_dir / dom / 'raw_embeddings' / 'docs.npz')
            self.assertEqual(raw_docs['chunk_vectors'].dtype, np.float16)
            self.assertEqual(raw_docs['chunk_vectors'].shape, (10, 16))

            # Second run must skip cleanly with zero API requests
            req_before = client.total_requests
            stat2 = extract_domain(
                domain=dom, mlp_data_root=mlp_data, data_dir=data_dir, out_dir=out_dir,
                splits=['train', 'dev'], client=client, model='qwen3.7-text-embedding-flash',
                dimension=16, instruct='test instruct', prefix='q37f', batch_size=5, workers=2,
                save_raw=True,
            )
            self.assertTrue(stat2['skipped'])
            self.assertEqual(client.total_requests, req_before)

            # Offline recompute from raw_embeddings with client=None matches bit-for-bit
            orig_tr = tr_npz['features'].copy()
            extract_domain(
                domain=dom, mlp_data_root=mlp_data, data_dir=data_dir, out_dir=out_dir,
                splits=['train', 'dev'], client=None, model='qwen3.7-text-embedding-flash',
                dimension=16, instruct='test instruct', prefix='q37f',
                save_raw=True, recompute_features_only=True,
            )
            recomp_tr = np.load(out_dir / dom / 'train.npz')['features']
            np.testing.assert_array_equal(orig_tr, recomp_tr)

            # Mid-run checkpoint/resume in encode_texts_batched
            ckpt = tmp_path / 'mid.ckpt.npz'
            texts = [f'text item {i}' for i in range(9)]
            failing_client = _FakeEmbeddingClient(dimension=16, fail_on_call=2)
            with self.assertRaises(RuntimeError):
                encode_texts_batched(
                    failing_client, texts, text_type='document', batch_size=3, workers=1,
                    checkpoint_path=ckpt, checkpoint_every_batches=1, label='test',
                )
            self.assertTrue(ckpt.exists())
            ok_client = _FakeEmbeddingClient(dimension=16)
            resumed = encode_texts_batched(
                ok_client, texts, text_type='document', batch_size=3, workers=1,
                checkpoint_path=ckpt, checkpoint_every_batches=1, label='test',
            )
            self.assertFalse(ckpt.exists())
            self.assertEqual(resumed.shape, (9, 16))
            # Only the 1 remaining batch (items 6..8) should have been requested after resume
            self.assertEqual(ok_client.total_requests, 1)

            # Schema check
            schema = build_sidecar_schema('q37f')
            self.assertEqual(len(schema['feature_names']), 14)
            self.assertEqual(set(schema['branch_map'].keys()), set(schema['feature_names']))

    def test_dashscope_response_parsing_and_bisection_fallback(self):
        # 1) Positional fallback when `text_index` is absent but embeddings are valid
        raw_no_idx = json.dumps({
            'output': {'embeddings': [{'embedding': [3.0, 4.0]}, {'embedding': [0.0, 5.0]}]},
            'usage': {'total_tokens': 12},
        })
        vecs, used = _parse_embeddings_response(raw_no_idx, n_texts=2, dimension=2)
        self.assertEqual(used, 12)
        np.testing.assert_allclose(vecs[0], [0.6, 0.8], atol=1e-5)
        np.testing.assert_allclose(vecs[1], [0.0, 1.0], atol=1e-5)

        # 2) Partial/malformed entry raises _MalformedResponseError (not raw KeyError)
        raw_bad_item = json.dumps({
            'output': {'embeddings': [{'text_index': 0, 'embedding': [1.0, 0.0]}, {'code': 'Error'}]},
        })
        with self.assertRaises(_MalformedResponseError):
            _parse_embeddings_response(raw_bad_item, n_texts=2, dimension=2)

        # 3) Batch bisection isolates single bad item while preserving all valid items
        client = DashScopeEmbeddingClient(api_key='dummy', dimension=4, max_retries=0)

        def fake_call(texts, text_type, instruct):
            if 'BAD_ITEM' in texts:
                raise _ContentFilterError('DataInspectionFailed')
            out = np.ones((len(texts), 4), dtype=np.float32)
            return l2_normalize(out)

        client._call_once_with_retries = fake_call
        res = client.embed_batch(['ok1', 'BAD_ITEM', 'ok2', 'ok3'], text_type='document')
        self.assertEqual(res.shape, (4, 4))
        self.assertEqual(client.skipped_items, 1)
        np.testing.assert_allclose(np.linalg.norm(res[0]), 1.0, atol=1e-5)
        np.testing.assert_allclose(res[1], np.zeros(4, dtype=np.float32), atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(res[2]), 1.0, atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(res[3]), 1.0, atol=1e-5)


class _FakeRerankClient:
    """Deterministic offline rerank mock with optional mid-run failure simulation."""

    def __init__(self, fail_on_call: int = None):
        self.fail_on_call = fail_on_call
        self.calls = []
        self.total_tokens = 0
        self.total_requests = 0
        self.skipped_docs = 0

    def rerank(self, query: str, documents: list, instruct: str = '') -> tuple:
        call_idx = len(self.calls)
        self.calls.append((query, len(documents)))
        if self.fail_on_call is not None and call_idx == self.fail_on_call:
            raise RuntimeError('Simulated mid-run network drop')
        scores = np.zeros(len(documents), dtype=np.float32)
        q_words = set(query.lower().split())
        for i, d in enumerate(documents):
            d_words = set(d.lower().split())
            overlap = len(q_words & d_words)
            scores[i] = float(np.clip(0.15 + 0.12 * overlap + 0.003 * (len(documents) - i), 0.01, 0.99))
        self.total_tokens += estimate_rerank_tokens(query, documents, instruct)
        self.total_requests += 1
        return scores, np.ones(len(documents), dtype=bool)


class BailianRerankTests(unittest.TestCase):
    def test_truncation_budget_parsing_and_bisection(self):
        # 1) Document truncation & request token budget guard
        huge = ' '.join(['word'] * 3000)
        trunc = truncate_document_for_rerank(huge, max_words=1200, max_chars=5500)
        self.assertLessEqual(len(trunc), 5500)
        self.assertLessEqual(len(trunc.split()), 1200)
        self.assertEqual(truncate_document_for_rerank('   '), '.')

        docs = ['a' * 5000 for _ in range(40)]
        guarded = enforce_request_token_budget('short query', docs, instruct='rank docs', max_request_tokens=10_000)
        self.assertLessEqual(estimate_rerank_tokens('short query', guarded, 'rank docs'), 10_500)

        # 2) Query builder
        q_t1 = build_rerank_query_text({'query': 'What is ESC?', 'history': 'No previous conversation.'}, 'full')
        q_c1 = build_rerank_query_text({'query': 'What is ESC?', 'history': 'No previous conversation.'}, 'curr')
        self.assertEqual(q_t1, q_c1)

        # 3) Response parsing (native + flat + malformed)
        raw_native = json.dumps({
            'output': {'results': [{'index': 1, 'relevance_score': 0.9}, {'index': 0, 'relevance_score': 0.2}]},
            'usage': {'total_tokens': 55},
        })
        sc, tok = _parse_rerank_response(raw_native, n_docs=2)
        self.assertEqual(tok, 55)
        np.testing.assert_allclose(sc, [0.2, 0.9], atol=1e-6)

        raw_bad = json.dumps({'output': {'results': [{'index': 0}]}})
        with self.assertRaises(_MalformedResponseError):
            _parse_rerank_response(raw_bad, n_docs=1)

        # 4) Bisection isolates a single blocked doc while scoring the remaining docs
        client = DashScopeRerankClient(api_key='dummy', max_retries=0)

        def fake_call(query, docs_in, instruct):
            if 'BLOCKED_DOC' in docs_in:
                raise _ContentFilterError('DataInspectionFailed')
            return np.full(len(docs_in), 0.75, dtype=np.float32)

        client._call_once_with_retries = fake_call
        scores, valid = client.rerank('q', ['good1', 'BLOCKED_DOC', 'good2', 'good3'])
        self.assertEqual(client.skipped_docs, 1)
        np.testing.assert_array_equal(valid, [True, False, True, True])
        np.testing.assert_allclose(scores[valid], [0.75, 0.75, 0.75], atol=1e-6)

    def test_rerank_funnel_t1_reuse_interrupt_resume_and_recompute(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / 'data'
            mlp_data = tmp_path / 'mlp_data'
            emb_dir = tmp_path / 'emb'
            out_dir = tmp_path / 'rerank_out'
            dom = 'tiny'
            (data_dir / dom).mkdir(parents=True)
            (mlp_data / dom).mkdir(parents=True)
            (emb_dir / dom).mkdir(parents=True)

            doc_ids = [f'd{i}' for i in range(10)]
            with (data_dir / dom / 'documents.jsonl').open('w', encoding='utf-8') as f:
                for i, did in enumerate(doc_ids):
                    f.write(json.dumps({'doc_id': did, 'content': f'Passage {i} about drone lipo battery motor {i}.'}) + '\n')

            # train: 3 queries (1 T1 + 2 T2+); dev: 2 queries (1 T1 + 1 T2+)
            train_convs = [{
                'id': 'c1',
                'turns': [
                    {'turn_id': '1', 'query': 'What is lipo battery?', 'conversation_history': 'No previous conversation.'},
                    {'turn_id': '2', 'query': 'How fast can it charge?',
                     'conversation_history': 'Q: What is lipo battery?\nA: Drone power pack.'},
                    {'turn_id': '3', 'query': 'What motor matches it?',
                     'conversation_history': 'Q: What is lipo battery?\nA: Drone power pack.\nQ: How fast?\nA: 1C rate.'},
                ],
            }]
            dev_convs = [{
                'id': 'c2',
                'turns': [
                    {'turn_id': '1', 'query': 'What is motor KV?', 'conversation_history': 'No previous conversation.'},
                    {'turn_id': '2', 'query': 'Does higher KV draw more current?',
                     'conversation_history': 'Q: What is motor KV?\nA: RPM per volt.'},
                ],
            }]
            (data_dir / dom / 'benchmark_train.json').write_text(json.dumps(train_convs), encoding='utf-8')
            (data_dir / dom / 'benchmark_dev.json').write_text(json.dumps(dev_convs), encoding='utf-8')
            (mlp_data / dom / 'document_ids.json').write_text(json.dumps(doc_ids), encoding='utf-8')

            tr_cands = np.tile(np.arange(10, dtype=np.int32), (3, 1))
            dv_cands = np.tile(np.arange(10, dtype=np.int32), (2, 1))
            tr_bm25 = np.linspace(10.0, 1.0, 10, dtype=np.float32)[None, :].repeat(3, axis=0)
            dv_bm25 = np.linspace(10.0, 1.0, 10, dtype=np.float32)[None, :].repeat(2, axis=0)
            tr_depths = np.array([0, 1, 2], dtype=np.int32)
            dv_depths = np.array([0, 1], dtype=np.int32)
            np.savez(mlp_data / dom / 'train.npz', candidates=tr_cands, bm25_raw=tr_bm25, depths=tr_depths)
            np.savez(mlp_data / dom / 'dev.npz', candidates=dv_cands, bm25_raw=dv_bm25, depths=dv_depths)

            tr_rows = [
                {'topic': 'c1_turn_1', 'conversation': 'c1', 'depth': 0, 'domain': dom},
                {'topic': 'c1_turn_2', 'conversation': 'c1', 'depth': 1, 'domain': dom},
                {'topic': 'c1_turn_3', 'conversation': 'c1', 'depth': 2, 'domain': dom},
            ]
            dv_rows = [
                {'topic': 'c2_turn_1', 'conversation': 'c2', 'depth': 0, 'domain': dom},
                {'topic': 'c2_turn_2', 'conversation': 'c2', 'depth': 1, 'domain': dom},
            ]
            (mlp_data / dom / 'train.rows.json').write_text(json.dumps(tr_rows), encoding='utf-8')
            (mlp_data / dom / 'dev.rows.json').write_text(json.dumps(dv_rows), encoding='utf-8')

            # Embedding sidecar: reverse preference so hybrid funnel picks mix of B1 + emb
            tr_emb = np.zeros((3, 10, 14), dtype=np.float32)
            tr_emb[:, :, 0] = np.linspace(0.1, 0.9, 10, dtype=np.float32)
            dv_emb = np.zeros((2, 10, 14), dtype=np.float32)
            dv_emb[:, :, 0] = np.linspace(0.1, 0.9, 10, dtype=np.float32)
            np.savez(
                emb_dir / dom / 'train.npz', features=tr_emb,
                topics=np.asarray([r['topic'] for r in tr_rows]),
                candidates_hash=np.asarray(compute_candidates_hash(tr_cands)),
            )
            np.savez(
                emb_dir / dom / 'dev.npz', features=dv_emb,
                topics=np.asarray([r['topic'] for r in dv_rows]),
                candidates_hash=np.asarray(compute_candidates_hash(dv_cands)),
            )

            # 1) Simulate interruption mid-way through train:curr (after 3 train:full + 1 train:curr = call #4 fails!)
            # Note: train has 3 full calls + 2 curr T2+ calls (T1 reused!). So call index 4 is the 2nd curr call!
            failing_client = _FakeRerankClient(fail_on_call=4)
            with self.assertRaises(RuntimeError):
                extract_domain_rerank(
                    domain=dom, mlp_data_root=mlp_data, emb_dir=emb_dir, data_dir=data_dir,
                    out_dir=out_dir, splits=['train', 'dev'], views=['full', 'curr'],
                    client=failing_client, model='qwen3.7-text-rerank', instruct='test',
                    top_k=4, workers=1, checkpoint_every=1,
                )
            # train_full.npz MUST already be committed, and .train_curr_ckpt.npz MUST exist with 2/3 done (T1 + 1st T2+)
            self.assertTrue((out_dir / dom / 'raw_rerank' / 'train_full.npz').exists())
            ckpt_path = out_dir / dom / 'raw_rerank' / '.train_curr_ckpt.npz'
            self.assertTrue(ckpt_path.exists())
            ck = np.load(ckpt_path)
            self.assertEqual(int(ck['done'].sum()), 2)

            # 2) Resume with healthy client: MUST NOT re-run train_full (0 calls) nor first 2 queries of train_curr!
            # Remaining calls expected: 1 (train:curr q2) + 2 (dev:full q0,q1) + 1 (dev:curr q1; q0 T1 reused!) = 4 calls!
            resume_client = _FakeRerankClient()
            stat = extract_domain_rerank(
                domain=dom, mlp_data_root=mlp_data, emb_dir=emb_dir, data_dir=data_dir,
                out_dir=out_dir, splits=['train', 'dev'], views=['full', 'curr'],
                client=resume_client, model='qwen3.7-text-rerank', instruct='test',
                top_k=4, workers=1, checkpoint_every=1,
            )
            self.assertFalse(stat['skipped'])
            self.assertFalse(ckpt_path.exists())
            self.assertEqual(resume_client.total_requests, 4)

            # 3) Verify outputs: 6 dims, no NaN, no labels, T1 full==curr and q_minus_f==0, exactly 4 in_top4
            tr_out = np.load(out_dir / dom / 'train.npz')
            dv_out = np.load(out_dir / dom / 'dev.npz')
            self.assertEqual(tr_out['features'].shape, (3, 10, 6))
            self.assertEqual(dv_out['features'].shape, (2, 10, 6))
            self.assertNotIn('labels', tr_out.files)
            self.assertNotIn('labels', dv_out.files)
            self.assertTrue(np.isfinite(tr_out['features']).all())
            self.assertTrue(np.isfinite(dv_out['features']).all())
            # in_top4 column (index 2) has exactly 4 ones per query
            np.testing.assert_allclose(tr_out['features'][:, :, 2].sum(axis=1), [4.0, 4.0, 4.0])
            # T1 (row 0): curr_score == full_score and q_minus_f == 0
            np.testing.assert_allclose(tr_out['features'][0, :, 0], tr_out['features'][0, :, 3])
            np.testing.assert_allclose(tr_out['features'][0, :, 5], 0.0)

            # 4) Re-running complete domain skips cleanly with 0 API calls
            req_before = resume_client.total_requests
            stat2 = extract_domain_rerank(
                domain=dom, mlp_data_root=mlp_data, emb_dir=emb_dir, data_dir=data_dir,
                out_dir=out_dir, splits=['train', 'dev'], views=['full', 'curr'],
                client=resume_client, model='qwen3.7-text-rerank', instruct='test',
                top_k=4, workers=1,
            )
            self.assertTrue(stat2['skipped'])
            self.assertEqual(resume_client.total_requests, req_before)

            # 5) Offline recompute reproduces exact features with client=None
            orig_feats = tr_out['features'].copy()
            extract_domain_rerank(
                domain=dom, mlp_data_root=mlp_data, emb_dir=emb_dir, data_dir=data_dir,
                out_dir=out_dir, splits=['train', 'dev'], views=['full', 'curr'],
                client=None, model='qwen3.7-text-rerank', instruct='test',
                top_k=4, recompute_features_only=True,
            )
            np.testing.assert_array_equal(orig_feats, np.load(out_dir / dom / 'train.npz')['features'])

            # 6) Schema check
            sch = build_rerank_sidecar_schema(['full', 'curr'], prefix='q37r', top_k=40)
            self.assertEqual(len(sch['feature_names']), 6)
            self.assertEqual(set(sch['branch_map'].keys()), set(sch['feature_names']))

    def test_phase0a_sidecar_loading_gated_fixes_and_lambdarank(self):
        # 1) GatedDualMLP: mask_cross_history + gated_interaction + vector_gate + dual_head
        rng = np.random.default_rng(2026)
        raw = rng.uniform(0.1, 5.0, size=(3, 20, len(FEATURE_NAMES))).astype(np.float32)
        bm25 = rng.uniform(0.1, 10.0, size=(3, 20)).astype(np.float32)
        depth_idx = FEATURE_NAMES.index('depth_norm')
        raw[0, :, depth_idx] = 0.0   # T1
        raw[1, :, depth_idx] = 0.25  # T2
        raw[2, :, depth_idx] = 0.5   # T3

        x, names, _ = transform_features(raw, FEATURE_SETS['dual'], norm='query', add_gap_to_max=True)
        slices = branch_slices(names)
        self.assertGreater(len(slices['cross_hist_local']), 0)
        model = build_model(
            arch='gated', input_dim=len(names), slices=slices,
            hidden_dims=(16, 16), residual=True, hard_gate=True,
            gated_interaction=True, vector_gate=True, mask_cross_history=True, dual_head=True,
        )
        model.eval()
        anchor = query_wise_anchor(bm25)

        # Zero-init still reproduces exact BM25 order on T1 and T2+
        with torch.no_grad():
            s0 = model(torch.as_tensor(x), torch.as_tensor(anchor)).numpy()
        for q in range(3):
            np.testing.assert_array_equal(np.argsort(-s0[q], kind='stable'), np.argsort(-bm25[q], kind='stable'))

        # Non-zero weights: perturbing BOTH h_idx AND history-only cross columns on T1 must NOT change T1 output
        with torch.no_grad():
            model.out.weight.fill_(0.25)
            model.out_t1.weight.fill_(-0.35)
        x_pert = x.copy()
        x_pert[0, :, slices['h']] = 777.0
        for loc in slices['cross_hist_local']:
            x_pert[0, :, slices['cross'][loc]] = -888.0
        with torch.no_grad():
            sa, ga = model.forward_with_gate(torch.as_tensor(x), torch.as_tensor(anchor))
            sb, _ = model.forward_with_gate(torch.as_tensor(x_pert), torch.as_tensor(anchor))
        self.assertTrue(torch.all(ga[0] == 0.0))
        self.assertTrue(torch.allclose(sa[0], sb[0], atol=1e-6))

        # Dual head isolation: modifying out_t1 does not change T2+ (rows 1, 2)
        with torch.no_grad():
            model.out_t1.bias.fill_(99.0)
            sc = model(torch.as_tensor(x), torch.as_tensor(anchor))
        self.assertTrue(torch.allclose(sa[1:], sc[1:], atol=1e-6))
        self.assertFalse(torch.allclose(sa[0], sc[0], atol=1e-3))

        # 2) LambdaRank + listwise_lambda + sample_weights
        y = torch.zeros(3, 12)
        y[0, 5] = 1.0
        y[2, 2] = 1.0
        s_param = torch.zeros(3, 12, requires_grad=True)
        w = torch.tensor([2.0, 1.0, 0.5])
        opt = torch.optim.SGD([s_param], lr=0.5)
        loss0 = float(compute_loss('listwise_lambda', s_param, y, temperature=0.7, sample_weights=w).item())
        for _ in range(25):
            opt.zero_grad()
            loss = compute_loss('listwise_lambda', s_param, y, temperature=0.7, sample_weights=w)
            loss.backward()
            opt.step()
        loss1 = float(compute_loss('listwise_lambda', s_param, y, temperature=0.7, sample_weights=w).item())
        self.assertLess(loss1, loss0)
        self.assertEqual(int(s_param[0].argmax().item()), 5)
        self.assertEqual(int(s_param[2].argmax().item()), 2)
        self.assertEqual(float(lambdarank_ndcg10_loss(s_param.detach(), torch.zeros(3, 12)).item()), 0.0)

        # 3) Sidecar loading + alignment check + domain_balance weights
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for dom, n_q in (('dom_a', 6), ('dom_b', 2)):
                ddir = root / 'mlp_data' / dom
                ddir.mkdir(parents=True)
                cands = np.tile(np.arange(10, dtype=np.int32), (n_q, 1))
                feats = rng.uniform(0.0, 2.0, size=(n_q, 10, len(FEATURE_NAMES))).astype(np.float32)
                bm = rng.uniform(0.0, 5.0, size=(n_q, 10)).astype(np.float32)
                depths = np.arange(n_q, dtype=np.int32)
                labels = np.zeros((n_q, 10), dtype=np.float32)
                labels[:, 0] = 1.0
                np.savez(
                    ddir / 'train.npz', features=feats, bm25_raw=bm, candidates=cands,
                    depths=depths, labels=labels, is_valid=np.zeros(n_q, dtype=bool),
                )
                rows = [{'topic': f'{dom}_t{i}', 'conversation': f'{dom}_c{i}', 'depth': i, 'domain': dom} for i in range(n_q)]
                (ddir / 'train.rows.json').write_text(json.dumps(rows), encoding='utf-8')
                (ddir / 'document_ids.json').write_text(json.dumps([f'doc{j}' for j in range(10)]), encoding='utf-8')

                # Write sidecar tag `ext1` with 1 turn-level feature + 1 score-gap feature + 1 hist-cross feature
                edir = root / 'extra_features' / 'ext1' / dom
                edir.mkdir(parents=True)
                ef = np.zeros((n_q, 10, 3), dtype=np.float32)
                ef[:, :, 0] = 0.77  # turn-level constant
                ef[:, :, 1] = rng.uniform(0.0, 1.0, size=(n_q, 10))
                ef[:, :, 2] = rng.uniform(-1.0, 1.0, size=(n_q, 10))
                np.savez(
                    edir / 'train.npz',
                    features=ef,
                    topics=np.asarray([r['topic'] for r in rows]),
                    candidates_hash=np.asarray(compute_candidates_hash(cands)),
                )

            (root / 'extra_features' / 'ext1' / 'meta.json').write_text(json.dumps({
                'feature_names': ['ext_turn_sig', 'ext_score', 'ext_hist_diff'],
                'branch_map': {'ext_turn_sig': 'context', 'ext_score': 'current', 'ext_hist_diff': 'cross'},
                'turn_level_features': ['ext_turn_sig'],
                'score_gap_features': ['ext_score'],
                'history_only_cross_features': ['ext_hist_diff'],
            }), encoding='utf-8')

            ds = load_split_dataset(root, ['dom_a', 'dom_b'], 'train', extra_features=['ext1'], add_gate_context=True)
            fnames = ds['feature_names']
            self.assertIn('ext_turn_sig', fnames)
            self.assertIn('ext_score_gap', fnames)
            # Turn-level extra feature preserved (not centered to 0)
            t_idx = fnames.index('ext_turn_sig')
            self.assertAlmostEqual(float(ds['bundles'][0]['x'][0, 0, t_idx]), 0.77, places=5)
            # Branch routing & history-only cross mask
            sl = branch_slices(fnames, extra_meta=ds['extra_meta'])
            self.assertIn(t_idx, sl['ctx'])
            self.assertIn(fnames.index('ext_score'), sl['q'])
            self.assertIn(fnames.index('ext_hist_diff'), [sl['cross'][loc] for loc in sl['cross_hist_local']])
            # Domain balance gives dom_a (6q) and dom_b (2q) equal total weight
            _, _, _, _, weights = concat_tensors(ds, domain_balance=True)
            self.assertAlmostEqual(float(weights[:6].sum()), float(weights[6:].sum()), places=5)

    def test_v3_session_carryover_strict_causality_and_depth_ordering(self):
        # Deliberately pass turns out of order (depth 10 before depth 2 and depth 0)
        rows = [
            {'topic': 'c1_turn_11', 'conversation': 'c1', 'depth': 10},
            {'topic': 'c1_turn_3', 'conversation': 'c1', 'depth': 2},
            {'topic': 'c1_turn_1', 'conversation': 'c1', 'depth': 0},
        ]
        cands = np.array([
            [5, 6, 7, 8],
            [5, 6, 7, 8],
            [5, 6, 7, 8],
        ], dtype=np.int32)
        bm25 = np.array([
            [1.0, 2.0, 3.0, 10.0],  # depth 10 (row 0)
            [2.0, 9.0, 1.0, 0.5],   # depth 2  (row 1): doc 6 is rank 1
            [8.0, 3.0, 2.0, 1.0],   # depth 0  (row 2): doc 5 is rank 1
        ], dtype=np.float32)
        sem = np.array([
            [0.1, 0.2, 0.3, 0.9],
            [0.2, 0.8, 0.1, 0.1],
            [0.7, 0.3, 0.2, 0.1],
        ], dtype=np.float32)

        out1 = compute_local_session_carryover(rows, cands, bm25, sem)
        # Depth 0 (row 2) MUST be exact 0.0
        self.assertTrue(np.allclose(out1[2], 0.0))
        # Depth 2 (row 1): prev1 is depth 0 (row 2), where doc 5 had rank 0 -> rr=1.0, sem=0.7
        self.assertAlmostEqual(float(out1[1, 0, 0]), 1.0, places=6)
        self.assertAlmostEqual(float(out1[1, 0, 5]), 0.7, places=6)
        # Depth 10 (row 0): prev1 is depth 2 (row 1) where doc 6 had rank 0 -> rr=1.0, t1 is depth 0 where doc 5 had rr=1.0
        self.assertAlmostEqual(float(out1[0, 1, 0]), 1.0, places=6)
        self.assertAlmostEqual(float(out1[0, 0, 2]), 1.0, places=6)

        # Strict causality: perturbing depth 10 (future) and depth 2 (current) must NOT alter depth 2's carryover!
        bm25_pert = bm25.copy()
        sem_pert = sem.copy()
        bm25_pert[0] = 999.0
        bm25_pert[1] = -999.0
        sem_pert[0] = 0.99
        sem_pert[1] = 0.99
        out2 = compute_local_session_carryover(rows, cands, bm25_pert, sem_pert)
        np.testing.assert_array_equal(out1[1], out2[1])
        np.testing.assert_array_equal(out1[2], out2[2])

        # Same strict causality check for Qwen3.7 session carryover (cols 0..7)
        q37f = sem.copy()
        q37r = np.array([
            [0.1, 0.2, 0.3, 0.95],
            [0.2, 0.85, 0.1, 0.05],
            [0.9, 0.4, 0.2, 0.1],
        ], dtype=np.float32)
        in40 = np.ones_like(q37r)
        q_out1 = compute_q37_session_features(rows, cands, q37f, q37r, in40)
        self.assertTrue(np.allclose(q_out1[2, :, :8], 0.0))
        self.assertAlmostEqual(float(q_out1[1, 0, 3]), 0.9, places=6)   # prev1 q37r score from T1
        self.assertAlmostEqual(float(q_out1[0, 1, 3]), 0.85, places=6)  # prev1 q37r score from depth 2
        self.assertAlmostEqual(float(q_out1[0, 0, 5]), 0.9, places=6)   # t1 q37r score from T1

        q37r_pert = q37r.copy()
        q37r_pert[0] = 0.01
        q37r_pert[1] = 0.01
        q_out2 = compute_q37_session_features(rows, cands, q37f, q37r_pert, in40)
        np.testing.assert_array_equal(q_out1[1, :, :8], q_out2[1, :, :8])

        # Assistant extraction & rank percentile sanity
        h = 'Q: q1\nA: first answer\nQ: q2\nA: second answer line 1\nsecond answer line 2'
        self.assertEqual(extract_last_assistant(h), 'second answer line 1\nsecond answer line 2')
        rp = within_query_rank_pct(np.array([[10.0, 5.0, 1.0]]))
        np.testing.assert_allclose(rp[0], [1.0, 0.5, 0.0], atol=1e-6)
        self.assertEqual(len(V3_LOCAL_SCHEMA['feature_names']), 18)
        self.assertEqual(len(V3_Q37_SESSION_SCHEMA['feature_names']), 10)

    def test_lgbm_flatten_and_simplex_grid(self):
        ds = {
            'bundles': [
                {
                    'x': np.zeros((4, 5, 3), dtype=np.float32),
                    'labels': np.ones((4, 5), dtype=np.float32),
                },
                {
                    'x': np.ones((2, 5, 3), dtype=np.float32),
                    'labels': np.zeros((2, 5), dtype=np.float32),
                },
            ]
        }
        xf, yf, groups, wf = _flatten_bundles_for_lgbm(ds, domain_balance=True)
        self.assertEqual(xf.shape, (30, 3))
        self.assertEqual(yf.shape, (30,))
        self.assertEqual(groups, [5, 5, 5, 5, 5, 5])
        # Total weight of domain 0 (4*5 rows) equals total weight of domain 1 (2*5 rows)
        self.assertAlmostEqual(float(wf[:20].sum()), float(wf[20:].sum()), places=5)
        grid = list(_simplex_grid(3, step=0.25))
        self.assertTrue(len(grid) > 0)
        for w in grid:
            self.assertAlmostEqual(sum(w), 1.0, places=6)

    def test_batch_fullcorpus_prepare_idempotent_submit_and_merge(self):
        class _FakeBatchClient:
            def __init__(self, dim=8):
                self.dim = dim
                self.uploads = 0
                self.batches_created = 0
                self._files = {}
                self._outputs = {}

            def upload_file(self, jsonl_path: Path) -> str:
                self.uploads += 1
                fid = f'file-{self.uploads}'
                self._files[fid] = jsonl_path.read_text(encoding='utf-8')
                return fid

            def create_batch(self, input_file_id: str, completion_window: str = '24h') -> dict:
                self.batches_created += 1
                bid = f'batch-{self.batches_created}'
                out_fid = f'out-{self.batches_created}'
                out_lines = []
                for ln in self._files[input_file_id].splitlines():
                    req = json.loads(ln)
                    cid = req['custom_id']
                    _, _, cidx, ch_i = parse_custom_id(cid)
                    rng = np.random.default_rng(1000 + cidx * 10 + ch_i)
                    vec = l2_normalize(rng.standard_normal((1, self.dim)).astype(np.float32))[0]
                    out_lines.append(json.dumps({
                        'custom_id': cid,
                        'response': {
                            'status_code': 200,
                            'body': {
                                'data': [{'index': 0, 'embedding': vec.tolist()}],
                                'usage': {'total_tokens': 25},
                            },
                        },
                    }))
                self._outputs[out_fid] = '\n'.join(out_lines) + '\n'
                return {'id': bid, 'status': 'in_progress', 'output_file_id': out_fid, 'request_counts': {'total': len(out_lines), 'completed': 0}}

            def get_batch(self, batch_id: str) -> dict:
                idx = int(batch_id.split('-')[1])
                out_fid = f'out-{idx}'
                n_ln = len(self._outputs[out_fid].splitlines())
                return {'id': batch_id, 'status': 'completed', 'output_file_id': out_fid, 'request_counts': {'total': n_ln, 'completed': n_ln}}

            def download_file_content(self, file_id: str, dest_path: Path):
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                dest_path.write_text(self._outputs[file_id], encoding='utf-8')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / 'data'
            emb_dir = root / 'extra_features' / 'q37_emb_flash'
            work_dir = root / 'full_corpus_emb'
            dom = 'tiny'
            (data_dir / dom).mkdir(parents=True)
            (emb_dir / dom / 'raw_embeddings').mkdir(parents=True)

            # 6 total corpus docs; docs 0, 1 are already cached in q37_emb_flash!
            with (data_dir / dom / 'documents.jsonl').open('w', encoding='utf-8') as f:
                for i in range(6):
                    f.write(json.dumps({'doc_id': f'doc_{i}', 'content': f'Corpus passage number {i} about drones.'}) + '\n')

            cached_vecs = []
            for i in (0, 1):
                rng = np.random.default_rng(1000 + i * 10 + 0)
                cached_vecs.append(l2_normalize(rng.standard_normal((1, 8)).astype(np.float32))[0])
            np.savez(
                emb_dir / dom / 'raw_embeddings' / 'docs.npz',
                corpus_indices=np.array([0, 1], dtype=np.int32),
                doc_ids=np.array(['doc_0', 'doc_1']),
                chunk_offsets=np.array([0, 1, 2], dtype=np.int32),
                chunk_vectors=np.stack(cached_vecs, axis=0).astype(np.float16),
            )

            # 1) Prepare: must reuse docs 0, 1 and emit 4 new docs + 1 verify overlap doc = 5 lines across 2 shards (max 3/shard)
            state = prepare_batch_shards(
                root=root, data_dir=data_dir, domains=[dom], emb_dir=emb_dir,
                work_dir=work_dir, dimension=8, max_lines_per_shard=3, verify_overlap_docs=1,
            )
            self.assertEqual(state['totals']['reused_docs'], 2)
            self.assertEqual(state['totals']['new_docs'], 4)
            self.assertEqual(len(state['shards']), 2)

            # 2) Submit idempotently: calling submit twice must NOT double-upload or double-create batches
            client = _FakeBatchClient(dim=8)
            n1 = submit_pending_shards(client, work_dir, state, max_active_batches=5)
            n2 = submit_pending_shards(client, work_dir, state, max_active_batches=5)
            self.assertEqual(n1, 2)
            self.assertEqual(n2, 0)
            self.assertEqual(client.uploads, 2)
            self.assertEqual(client.batches_created, 2)

            # 3) Poll + download + merge (including Batch == Native overlap equivalence check!)
            counts = poll_batches(client, work_dir, state)
            self.assertEqual(counts['completed'], 2)
            merged = download_and_merge_completed_domains(client, work_dir, state, cleanup_jsonl=True)
            self.assertEqual(merged, [dom])
            self.assertAlmostEqual(state['domains'][dom]['verify_min_cos'], 1.0, places=3)

            idx_npz = np.load(work_dir / 'index' / dom / 'full_docs.npz')
            self.assertEqual(idx_npz['doc_ids'].tolist(), [f'doc_{i}' for i in range(6)])
            self.assertEqual(idx_npz['chunk_vectors'].shape, (6, 8))
            self.assertEqual(idx_npz['chunk_vectors'].dtype, np.float16)
            self.assertTrue(np.all(idx_npz['valid_mask']))
            self.assertEqual(make_custom_id('drones', 7, 1), 'd:drones:7:1')

    def test_build_hybrid_pool_end_to_end_and_sidecar_alignment(self):
        from mlp.build_hybrid_pool import (
            V4_Q37_EMB_SESSION_SCHEMA,
            V4_RET_SCHEMA,
            build_domain_hybrid,
            compute_v4_q37_emb_session_features,
            write_sidecar_meta,
        )
        from mlp.extract_bailian_emb import build_sidecar_schema as build_q37_emb_schema

        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            data_dir = base / 'data'
            dom = 'tiny'
            (data_dir / dom).mkdir(parents=True)
            root = base / 'mlp-v4-hybrid'
            full_idx_dir = base / 'full_index'
            q_emb_dir = base / 'q_emb'
            (full_idx_dir / dom).mkdir(parents=True)
            (q_emb_dir / dom / 'raw_embeddings').mkdir(parents=True)

            # 12 docs; only doc_0..doc_3 match BM25, while doc_9 matches dense query strongly with 0 lexical overlap
            docs = []
            for i in range(12):
                txt = f'alpha topic document {i} with shared terms' if i < 4 else f'unrelated filler {i}'
                if i == 9:
                    txt = 'semantic match without exact lexical overlap'
                docs.append({'doc_id': f'doc_{i}', 'content': txt})
            (data_dir / dom / 'documents.jsonl').write_text(
                '\n'.join(json.dumps(d) for d in docs) + '\n', encoding='utf-8'
            )

            train_convs = [{
                'id': 'c1',
                'turns': [
                    {'turn_id': 1, 'query': 'alpha topic', 'conversation_history': ''},
                    {'turn_id': 2, 'query': 'more details', 'conversation_history': 'User: alpha topic\nAssistant: info'},
                ],
            }]
            dev_convs = [{
                'id': 'c2',
                'turns': [
                    {'turn_id': 1, 'query': 'alpha topic', 'conversation_history': ''},
                ],
            }]
            (data_dir / dom / 'benchmark_train.json').write_text(json.dumps(train_convs), encoding='utf-8')
            (data_dir / dom / 'benchmark_dev.json').write_text(json.dumps(dev_convs), encoding='utf-8')
            (data_dir / dom / 'qrels_train.txt').write_text(
                'c1_turn_1 0 doc_9 2\nc1_turn_2 0 doc_0 1\n', encoding='utf-8'
            )

            # Create full_docs.npz (unit vectors, dim=8; doc_9 aligns with e0)
            vecs = rng.normal(size=(12, 8)).astype(np.float32)
            vecs[9] = np.array([10.0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
            np.savez(
                full_idx_dir / dom / 'full_docs.npz',
                doc_ids=np.asarray([f'doc_{i}' for i in range(12)], dtype=str),
                chunk_offsets=np.arange(13, dtype=np.int32),
                chunk_vectors=vecs.astype(np.float16),
                valid_mask=np.ones(12, dtype=bool),
            )

            # Query embeddings pointing strongly to e0 (doc_9)
            q_tr = np.zeros((2, 7, 8), dtype=np.float32)
            q_tr[:, :, 0] = 1.0
            q_tr_mask = np.ones((2, 7), dtype=bool)
            q_tr_mask[0, 2:] = False
            np.savez(
                q_emb_dir / dom / 'raw_embeddings/train_queries.npz',
                topics=np.asarray(['c1_turn_1', 'c1_turn_2'], dtype=str),
                vectors=q_tr.astype(np.float16),
                valid_mask=q_tr_mask,
            )
            q_dv = np.zeros((1, 7, 8), dtype=np.float32)
            q_dv[:, :, 0] = 1.0
            q_dv_mask = np.ones((1, 7), dtype=bool)
            q_dv_mask[0, 2:] = False
            np.savez(
                q_emb_dir / dom / 'raw_embeddings/dev_queries.npz',
                topics=np.asarray(['c2_turn_1'], dtype=str),
                vectors=q_dv.astype(np.float16),
                valid_mask=q_dv_mask,
            )

            write_sidecar_meta(root, 'q37_emb_flash', build_q37_emb_schema('q37f'))
            write_sidecar_meta(root, 'v4_ret', V4_RET_SCHEMA)
            write_sidecar_meta(root, 'v4_q37_emb_session', V4_Q37_EMB_SESSION_SCHEMA)

            build_domain_hybrid(
                data_dir=data_dir, root=root, domain=dom, splits=['train', 'dev'],
                full_index_dir=full_idx_dir, query_emb_dir=q_emb_dir,
                lexical_cache=base / 'lex', backend='starter', depth=6,
                retrieval_depth=12, device=torch.device('cpu'), semantic_encoder=None,
            )

            # Verify dense-only doc_9 enters the hybrid top-6 pool even with 0 lexical overlap!
            with np.load(root / 'mlp_data' / dom / 'train.npz') as tr_npz:
                self.assertIn(9, tr_npz['candidates'][0].tolist())
            with np.load(root / 'mlp_data' / dom / 'dev.npz') as dv_npz:
                self.assertNotIn('labels', dv_npz.files)
                self.assertNotIn('ideal_dcg10', dv_npz.files)

            # Verify sidecar loading via dataset.py succeeds with strict hash/topic alignment
            ds_tr = load_split_dataset(
                root, [dom], 'train',
                extra_features=['q37_emb_flash', 'v4_ret', 'v4_q37_emb_session'],
                add_gate_context=True,
            )
            ds_dv = load_split_dataset(
                root, [dom], 'dev',
                extra_features=['q37_emb_flash', 'v4_ret', 'v4_q37_emb_session'],
                add_gate_context=True,
            )
            self.assertEqual(len(ds_tr['feature_names']), len(ds_dv['feature_names']))
            self.assertIn('ret_rrf_score', ds_tr['feature_names'])
            self.assertIn('q37f_full_maxp', ds_tr['feature_names'])
            self.assertIn('sess_prev1_q37f_sim', ds_tr['feature_names'])

            # Verify strict causality of v4_q37_emb_session (T1 = 0, T2 sees T1)
            sess_tr = np.load(root / 'extra_features/v4_q37_emb_session' / dom / 'train.npz')['features']
            self.assertTrue(np.allclose(sess_tr[0, :, :3], 0.0))
            self.assertGreater(float(sess_tr[1, :, 0].max()), 0.5)

    def test_incremental_rerank_reuse_and_scores_blend_funnel(self):
        from mlp.extract_bailian_rerank import (
            DEFAULT_RERANK_INSTRUCT,
            DEFAULT_RERANK_MODEL,
            extract_domain_rerank,
        )

        class _CountingRerankClient:
            def __init__(self):
                self.total_tokens = 0
                self.total_requests = 0
                self.skipped_docs = 0
                self.calls = []  # list of (query, docs)

            def rerank(self, query: str, documents: list, instruct: str = ''):
                self.total_requests += 1
                self.total_tokens += 50 * len(documents)
                self.calls.append((query, list(documents)))
                # Return deterministic score 0.77 for newly scored docs
                return np.full(len(documents), 0.77, dtype=np.float32), np.ones(len(documents), dtype=bool)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            dom = 'tiny'
            data_dir = base / 'data'
            (data_dir / dom).mkdir(parents=True)

            docs = [{'doc_id': f'd{i}', 'content': f'content for document {i}'} for i in range(6)]
            (data_dir / dom / 'documents.jsonl').write_text(
                '\n'.join(json.dumps(d) for d in docs) + '\n', encoding='utf-8'
            )
            convs = [{
                'id': 'c1',
                'turns': [
                    {'turn_id': 1, 'query': 'first q', 'conversation_history': ''},
                    {'turn_id': 2, 'query': 'second q', 'conversation_history': 'User: first q'},
                ],
            }]
            (data_dir / dom / 'benchmark_train.json').write_text(json.dumps(convs), encoding='utf-8')
            (data_dir / dom / 'benchmark_dev.json').write_text(json.dumps(convs[:1]), encoding='utf-8')

            # Old v2 root: candidates are [0,1,2,3], top-3 scored are [0,1,2] with known scores
            v2_root = base / 'v2'
            v2_mlp = v2_root / 'mlp_data' / dom
            v2_mlp.mkdir(parents=True)
            v2_rr = v2_root / 'extra_features/q37_rerank_top3' / dom / 'raw_rerank'
            v2_rr.mkdir(parents=True)
            (v2_mlp / 'document_ids.json').write_text(json.dumps([f'd{i}' for i in range(6)]), encoding='utf-8')
            old_cands = np.array([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=np.int32)
            np.savez(
                v2_mlp / 'train.npz',
                candidates=old_cands,
                bm25_raw=np.ones((2, 4), dtype=np.float32),
                depths=np.array([0, 1], dtype=np.int32),
            )
            np.savez(
                v2_rr / 'train_full.npz',
                topics=np.asarray(['c1_turn_1', 'c1_turn_2']),
                top_positions=np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int32),
                scores=np.array([[0.91, 0.82, 0.73], [0.61, 0.52, 0.43]], dtype=np.float32),
                valid_mask=np.ones((2, 3), dtype=bool),
                model=np.asarray(DEFAULT_RERANK_MODEL),
                instruct=np.asarray(DEFAULT_RERANK_INSTRUCT),
            )
            np.savez(
                v2_rr / 'train_curr.npz',
                topics=np.asarray(['c1_turn_1', 'c1_turn_2']),
                top_positions=np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int32),
                scores=np.array([[0.91, 0.82, 0.73], [0.55, 0.44, 0.33]], dtype=np.float32),
                valid_mask=np.ones((2, 3), dtype=bool),
                model=np.asarray(DEFAULT_RERANK_MODEL),
                instruct=np.asarray(DEFAULT_RERANK_INSTRUCT),
            )

            # New v4 hybrid root:
            # Query 0 (T1): candidates [0, 1, 5, 4]; funnel selects [0, 1, 5] -> d0 & d1 reused, ONLY d5 sent!
            # Query 1 (T2): candidates [0, 1, 2, 5]; funnel selects [0, 1, 2] -> ALL 3 reused, 0 API calls!
            v4_root = base / 'v4'
            v4_mlp = v4_root / 'mlp_data' / dom
            v4_mlp.mkdir(parents=True)
            (v4_mlp / 'document_ids.json').write_text(json.dumps([f'd{i}' for i in range(6)]), encoding='utf-8')
            new_cands = np.array([[0, 1, 5, 4], [0, 1, 2, 5]], dtype=np.int32)
            np.savez(
                v4_mlp / 'train.npz',
                candidates=new_cands,
                bm25_raw=np.ones((2, 4), dtype=np.float32),
                depths=np.array([0, 1], dtype=np.int32),
            )
            rows_meta = [
                {'topic': 'c1_turn_1', 'conversation': 'c1', 'depth': 0, 'domain': dom},
                {'topic': 'c1_turn_2', 'conversation': 'c1', 'depth': 1, 'domain': dom},
            ]
            (v4_mlp / 'train.rows.json').write_text(json.dumps(rows_meta), encoding='utf-8')
            (v4_root / dom / 'train').mkdir(parents=True)
            (v4_root / dom / 'train/m1_oof.scores.json').write_text(json.dumps({
                'c1_turn_1': {'d0': 4.0, 'd1': 3.0, 'd5': 2.0, 'd4': 1.0},
                'c1_turn_2': {'d0': 4.0, 'd1': 3.0, 'd2': 2.0, 'd5': 1.0},
            }), encoding='utf-8')

            client = _CountingRerankClient()
            out_dir = v4_root / 'extra_features/q37_rerank_top3'
            extract_domain_rerank(
                domain=dom,
                mlp_data_root=v4_mlp.parent,
                emb_dir=v4_root / 'extra_features/q37_emb_flash',
                data_dir=data_dir,
                out_dir=out_dir,
                splits=['train'],
                views=['full', 'curr'],
                client=client,
                model=DEFAULT_RERANK_MODEL,
                instruct=DEFAULT_RERANK_INSTRUCT,
                top_k=3,
                funnel_mode='scores_blend',
                funnel_methods=['m1'],
                funnel_weights=[1.0],
                reuse_rerank_dir=v2_root / 'extra_features/q37_rerank_top3',
                reuse_base_root=v2_root,
                workers=1,
            )

            # Only 1 single API call total (Query 0 full view, ONLY 1 delta doc 'content for document 5')!
            # Query 1 full/curr had 100% reuse (0 calls), Query 0 curr reused T1 from full (0 calls)!
            self.assertEqual(client.total_requests, 1)
            self.assertEqual(len(client.calls[0][1]), 1)
            self.assertEqual(client.calls[0][1][0], 'content for document 5')

            with np.load(out_dir / dom / 'raw_rerank/train_full.npz') as rf:
                np.testing.assert_allclose(rf['scores'][0], [0.91, 0.82, 0.77], atol=1e-5)
                np.testing.assert_allclose(rf['scores'][1], [0.61, 0.52, 0.43], atol=1e-5)
            with np.load(out_dir / dom / 'raw_rerank/train_curr.npz') as rc:
                np.testing.assert_allclose(rc['scores'][0], [0.91, 0.82, 0.77], atol=1e-5)
                np.testing.assert_allclose(rc['scores'][1], [0.55, 0.44, 0.33], atol=1e-5)

    def test_v4_rich_loo_prf_causality_and_setrank_equivariance(self):
        from mlp.build_v4_rich import compute_v4_rich_features
        from mlp.model import build_model

        rng = np.random.default_rng(7)
        # 6 docs with distinct unit vectors; doc 0 & 1 share direction e0, doc 2 is e1
        vecs = np.eye(6, dtype=np.float32)
        vecs[1] = np.array([0.8, 0.6, 0, 0, 0, 0], dtype=np.float32)
        offsets = np.arange(7, dtype=np.int32)
        rows = [
            {'topic': 'c1_t2', 'conversation': 'c1', 'depth': 1},  # out of order on purpose!
            {'topic': 'c1_t1', 'conversation': 'c1', 'depth': 0},
        ]
        cands = np.array([[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]], dtype=np.int32)
        depths = np.array([1, 0], dtype=np.int32)
        rr_feats = np.zeros((2, 5, 6), dtype=np.float32)
        # T1 (row 1): doc 0 is #1 Rerank (score 0.95), doc 1 is #2 (score 0.80), doc 2 is #3 (score 0.40)
        rr_feats[1, :3, 0] = [0.95, 0.80, 0.40]
        rr_feats[1, :3, 1] = [2.94, 1.39, -0.41]
        rr_feats[1, :3, 2] = 1.0
        rr_feats[1, :3, 3] = [0.95, 0.80, 0.40]
        rr_feats[1, :3, 4] = [2.94, 1.39, -0.41]
        # T2 (row 0): doc 2 is #1
        rr_feats[0, :3, 0] = [0.30, 0.50, 0.90]
        rr_feats[0, :3, 1] = [-0.85, 0.0, 2.20]
        rr_feats[0, :3, 2] = 1.0
        rr_feats[0, :3, 3] = [0.30, 0.50, 0.90]
        rr_feats[0, :3, 4] = [-0.85, 0.0, 2.20]

        ret_mm = np.ones((2, 5), dtype=np.float32) * 0.5
        w_cnt = np.array([500, 2400, 100, 100, 100, 100], dtype=np.int32)
        c_cnt = np.array([2000, 9000, 500, 500, 500, 500], dtype=np.int32)

        rich = compute_v4_rich_features(rows, cands, depths, rr_feats, ret_mm, w_cnt, c_cnt, offsets, vecs)
        self.assertEqual(rich.shape, (2, 5, 24))
        self.assertTrue(np.isfinite(rich).all())
        # Strict LOO: on T1 (row 1), doc 0 (#1) must compare to doc 1 (#2, cos=0.8), NOT itself (1.0)!
        self.assertAlmostEqual(float(rich[1, 0, 13]), 0.8, places=5)
        # Truncation ratio: doc 1 (2400 words) -> 1200/2400 = 0.5 and was_truncated = 1.0
        self.assertAlmostEqual(float(rich[1, 1, 10]), 0.5, places=5)
        self.assertEqual(float(rich[1, 1, 11]), 1.0)
        # Strict causality: T1 (row 1) has exact 0.0 for cross-turn cols 17..19; T2 (row 0) sees T1's #1 doc (doc 0, e0)
        self.assertTrue(np.allclose(rich[1, :, 17:20], 0.0))
        self.assertAlmostEqual(float(rich[0, 0, 17]), 1.0, places=5)  # doc 0 == T1 top1
        self.assertAlmostEqual(float(rich[0, 1, 17]), 0.8, places=5)  # doc 1 cos with e0 = 0.8

        # SetRankMLP permutation equivariance: permuting candidate order permutes scores identically
        model = build_model('setrank', input_dim=16, hidden_dims=(32, 32), dropout=0.0, residual=False)
        model.eval()
        x = torch.as_tensor(rng.normal(size=(2, 8, 16)).astype(np.float32))
        perm = torch.tensor([3, 0, 7, 1, 5, 2, 6, 4])
        with torch.no_grad():
            s1 = model(x)
            s2 = model(x[:, perm, :])
        self.assertTrue(torch.allclose(s1[:, perm], s2, atol=1e-5))


if __name__ == '__main__':
    unittest.main()
