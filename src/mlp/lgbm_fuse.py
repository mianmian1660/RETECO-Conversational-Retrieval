#!/usr/bin/env python3
"""5-fold Conversation-Level LightGBM LambdaRank & OOF-Optimized Heterogeneous Fusion for src/mlp/.

Trains LightGBM `lambdarank` on the exact same Query-wise normalized feature matrix
and conversation-level K-fold partition as `src/mlp/run.py cv`, exports standalone
OOF (`train`) and 5-fold ensemble (`dev`) TREC runs, and provides a zero-leakage
OOF weight-search fusion command combining MLP(s) and LightGBM.

Usage (from repo root):
    # 1) Train 5-fold LightGBM LambdaRank and export OOF + dev
    OMP_NUM_THREADS=4 .venv-mlp/bin/python src/mlp/lgbm_fuse.py train \
        --root runs/mlp-v2 --name 03_mlp_v3_lgbm_q37 \
        --extra-features v3_local q37_emb_flash q37_rerank_top40 v3_q37_session \
        --gate-context --domain-balance --seeds 42 43 44 --export-oof --export-dev

    # 2) Search optimal Z-score blend weights strictly on train OOF and export fused dev
    .venv-mlp/bin/python src/mlp/lgbm_fuse.py fuse \
        --root runs/mlp-v2 --name 03_mlp_v3_q37_fuse \
        --methods 03_mlp_v3_q37_gated 03_mlp_v3_q37_flat 03_mlp_v3_lgbm_q37
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import time
import numpy as np

import common.base as C
from mlp.dataset import FEATURE_SETS, load_split_dataset
from mlp.run import _normalize_query_scores, evaluate_scores_ndcg, ndcg_at_10_from_scores


def _flatten_bundles_for_lgbm(dataset: dict, domain_balance: bool = False):
    """Flatten (N_q, K, D) bundles into 2D matrix + LightGBM query group sizes & weights."""
    x_parts, y_parts, groups, w_parts = [], [], [], []
    counts = [len(b['x']) for b in dataset['bundles'] if len(b['x']) > 0]
    mean_n = float(np.mean(counts)) if counts else 1.0

    for b in dataset['bundles']:
        x = b['x']
        n_q, k_c, d = x.shape
        x_parts.append(x.reshape(n_q * k_c, d))
        groups.extend([k_c] * n_q)
        if b.get('labels') is not None:
            y_parts.append(b['labels'].reshape(n_q * k_c).astype(np.int32))
        if domain_balance:
            w = mean_n / max(n_q, 1)
            w_parts.append(np.full(n_q * k_c, w, dtype=np.float32))

    x_flat = np.concatenate(x_parts, axis=0)
    y_flat = np.concatenate(y_parts, axis=0) if y_parts else None
    w_flat = np.concatenate(w_parts, axis=0) if w_parts else None
    return x_flat, y_flat, groups, w_flat


def train_lgbm_cv(
    root: Path,
    domains: list,
    name: str,
    feature_set: str = 'dual',
    extra_features: list = None,
    norm: str = 'query',
    add_gap: bool = True,
    add_gate_context: bool = True,
    domain_balance: bool = True,
    n_folds: int = 5,
    fold_seed: int = 42,
    seeds: list = (42, 43, 44),
    num_leaves: int = 15,
    min_child_samples: int = 40,
    learning_rate: float = 0.03,
    n_estimators: int = 800,
    early_stopping_rounds: int = 60,
    subsample: float = 0.8,
    colsample_bytree: float = 0.7,
    reg_alpha: float = 1.0,
    reg_lambda: float = 5.0,
    extra_trees: bool = False,
    truncation_level: int = 15,
    num_threads: int = 4,
    ensemble_mode: str = 'zscore',
    export_oof: bool = False,
    export_dev: bool = False,
) -> dict:
    import lightgbm as lgb

    t0 = time.perf_counter()
    full_train_ds = load_split_dataset(
        root, domains, 'train',
        feature_set=feature_set, norm=norm, add_gap_to_max=add_gap,
        add_gate_context=add_gate_context, extra_features=extra_features,
    )
    feature_names = full_train_ds['feature_names']

    topic_pos = {}
    oof_score_sum = {}
    oof_counts = {}
    for b in full_train_ds['bundles']:
        dom = b['domain']
        topic_pos[dom] = {r['topic']: idx for idx, r in enumerate(b['rows'])}
        oof_score_sum[dom] = np.zeros((len(b['rows']), b['x'].shape[1]), dtype=np.float64)
        oof_counts[dom] = np.zeros(len(b['rows']), dtype=np.int32)

    dev_ds = None
    dev_score_sum = {}
    if export_dev:
        dev_ds = load_split_dataset(
            root, domains, 'dev',
            feature_set=feature_set, norm=norm, add_gap_to_max=add_gap,
            add_gate_context=add_gate_context, extra_features=extra_features,
        )
        for b in dev_ds['bundles']:
            dev_score_sum[b['domain']] = np.zeros((len(b['rows']), b['x'].shape[1]), dtype=np.float64)

    fold_records = []
    n_models = 0
    gain_importance = np.zeros(len(feature_names), dtype=np.float64)

    for seed in seeds:
        for fold_idx in range(n_folds):
            ft0 = time.perf_counter()
            fit_ds = load_split_dataset(
                root, domains, 'fit',
                feature_set=feature_set, norm=norm, add_gap_to_max=add_gap,
                add_gate_context=add_gate_context, extra_features=extra_features,
                fold_idx=fold_idx, n_folds=n_folds, fold_seed=fold_seed,
            )
            val_ds = load_split_dataset(
                root, domains, 'valid',
                feature_set=feature_set, norm=norm, add_gap_to_max=add_gap,
                add_gate_context=add_gate_context, extra_features=extra_features,
                global_stats=fit_ds['global_stats'],
                fold_idx=fold_idx, n_folds=n_folds, fold_seed=fold_seed,
            )

            x_fit, y_fit, g_fit, w_fit = _flatten_bundles_for_lgbm(fit_ds, domain_balance=domain_balance)
            x_val, y_val, g_val, w_val = _flatten_bundles_for_lgbm(val_ds, domain_balance=domain_balance)

            dtrain = lgb.Dataset(x_fit, label=y_fit, group=g_fit, weight=w_fit, feature_name=feature_names, free_raw_data=False)
            dval = lgb.Dataset(x_val, label=y_val, group=g_val, weight=w_val, reference=dtrain, feature_name=feature_names, free_raw_data=False)

            params = {
                'objective': 'lambdarank',
                'metric': 'ndcg',
                'ndcg_eval_at': [10],
                'lambdarank_truncation_level': truncation_level,
                'label_gain': [0, 1, 2, 3, 4, 5],
                'learning_rate': learning_rate,
                'num_leaves': num_leaves,
                'min_child_samples': min_child_samples,
                'subsample': subsample,
                'subsample_freq': 1,
                'colsample_bytree': colsample_bytree,
                'reg_alpha': reg_alpha,
                'reg_lambda': reg_lambda,
                'extra_trees': bool(extra_trees),
                'num_threads': num_threads,
                'seed': seed * 100 + fold_idx,
                'feature_fraction_seed': seed * 100 + fold_idx + 7,
                'bagging_seed': seed * 100 + fold_idx + 13,
                'verbose': -1,
            }
            booster = lgb.train(
                params,
                dtrain,
                num_boost_round=n_estimators,
                valid_sets=[dval],
                callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
            )
            best_iter = int(booster.best_iteration or n_estimators)
            gain_importance += booster.feature_importance(importance_type='gain')

            # Predict OOF fold
            val_scores_by_dom = {}
            for b in val_ds['bundles']:
                dom = b['domain']
                n_q, k_c, d = b['x'].shape
                preds = booster.predict(b['x'].reshape(n_q * k_c, d), num_iteration=best_iter).reshape(n_q, k_c)
                val_scores_by_dom[dom] = preds
                norm_preds = _normalize_query_scores(preds, mode=ensemble_mode)
                for qi, row in enumerate(b['rows']):
                    pos = topic_pos[dom][row['topic']]
                    oof_score_sum[dom][pos] += norm_preds[qi]
                    oof_counts[dom][pos] += 1

            fold_ndcg, _ = evaluate_scores_ndcg(val_scores_by_dom, val_ds)
            fold_records.append({
                'seed': seed,
                'fold': fold_idx,
                'best_iteration': best_iter,
                'valid_macro_ndcg10': fold_ndcg,
                'seconds': round(time.perf_counter() - ft0, 2),
            })
            print(
                f'[{name} s{seed} f{fold_idx}/{n_folds}] valid={fold_ndcg:.5f} '
                f'(best_iter={best_iter}, {fold_records[-1]["seconds"]:.1f}s)',
                flush=True,
            )

            if export_dev and dev_ds is not None:
                for b in dev_ds['bundles']:
                    dom = b['domain']
                    n_q, k_c, d = b['x'].shape
                    preds = booster.predict(b['x'].reshape(n_q * k_c, d), num_iteration=best_iter).reshape(n_q, k_c)
                    dev_score_sum[dom] += _normalize_query_scores(preds, mode=ensemble_mode)
            n_models += 1

    oof_scores = {}
    for dom in oof_score_sum:
        assert np.all(oof_counts[dom] == len(seeds))
        oof_scores[dom] = (oof_score_sum[dom] / float(len(seeds))).astype(np.float32)

    oof_macro, oof_per_domain = evaluate_scores_ndcg(oof_scores, full_train_ds)
    t1_vals, t2_vals = [], []
    for b in full_train_ds['bundles']:
        dom = b['domain']
        depths, labels, ideals = b['arrays']['depths'], b['labels'], b.get('ideal_dcg10')
        for qi in range(len(labels)):
            sc = ndcg_at_10_from_scores(
                oof_scores[dom][qi], labels[qi],
                ideal_dcg10=(None if ideals is None else float(ideals[qi])),
            )
            (t1_vals if int(depths[qi]) == 0 else t2_vals).append(sc)
    oof_t1 = float(np.mean(t1_vals)) if t1_vals else 0.0
    oof_t2 = float(np.mean(t2_vals)) if t2_vals else 0.0

    gain_importance /= max(n_models, 1)
    top_feats = sorted(zip(feature_names, gain_importance.tolist()), key=lambda x: -x[1])[:25]

    save_dir = root / 'mlp_models' / name
    save_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        'name': name,
        'model': 'lightgbm_lambdarank',
        'feature_set': feature_set,
        'extra_features': list(extra_features or []),
        'n_folds': n_folds,
        'fold_seed': fold_seed,
        'seeds': list(seeds),
        'domain_balance': domain_balance,
        'num_leaves': num_leaves,
        'min_child_samples': min_child_samples,
        'learning_rate': learning_rate,
        'oof_macro_ndcg10': oof_macro,
        'oof_t1_ndcg10': oof_t1,
        'oof_t2_ndcg10': oof_t2,
        'oof_per_domain': oof_per_domain,
        'folds': fold_records,
        'top25_feature_gain': [{'feature': f, 'gain': round(g, 2)} for f, g in top_feats],
        'total_seconds': round(time.perf_counter() - t0, 2),
    }
    C.dump(save_dir / 'cv_summary.json', summary)

    if export_oof:
        oof_method = f'{name}_oof'
        for b in full_train_ds['bundles']:
            dom, rows, doc_ids, cands = b['domain'], b['rows'], b['doc_ids'], b['arrays']['candidates']
            if len(cands[0]) != 100:
                continue
            run = {}
            for qi, row in enumerate(rows):
                docs = [doc_ids[int(di)] for di in cands[qi]]
                run[row['topic']] = C.ranked(oof_scores[dom][qi], docs, depth=len(docs))
            C.write_run(C.run_path(root, dom, 'train', oof_method), run)

    if export_dev and dev_ds is not None:
        for b in dev_ds['bundles']:
            dom, rows, doc_ids, cands = b['domain'], b['rows'], b['doc_ids'], b['arrays']['candidates']
            if len(cands[0]) != 100:
                continue
            avg_scores = (dev_score_sum[dom] / float(n_models)).astype(np.float32)
            run = {}
            for qi, row in enumerate(rows):
                docs = [doc_ids[int(di)] for di in cands[qi]]
                run[row['topic']] = C.ranked(avg_scores[qi], docs, depth=len(docs))
            C.write_run(C.run_path(root, dom, 'dev', name), run)

    print(
        f'[{name}] LGBM {n_folds}-fold CV ({len(seeds)} seeds): '
        f'OOF={oof_macro:.5f} (T1={oof_t1:.5f}, T2+={oof_t2:.5f}, {summary["total_seconds"]:.1f}s)'
        + (' -> exported dev' if export_dev else ''),
        flush=True,
    )
    return summary


def _load_aligned_run_scores(root: Path, dataset: dict, split: str, method_name: str) -> dict:
    """Load `<domain>/<split>/<method>.scores.json` aligned to each bundle's `(rows, candidates)`."""
    out = {}
    for b in dataset['bundles']:
        dom = b['domain']
        rows = b['rows']
        doc_ids = b['doc_ids']
        cands = b['arrays']['candidates']
        path = C.run_path(root, dom, split, method_name).with_suffix('.scores.json')
        if not path.exists():
            raise FileNotFoundError(f'Missing scores.json for fusion: {path}')
        raw = json.loads(path.read_text(encoding='utf-8'))
        mat = np.zeros(cands.shape, dtype=np.float64)
        for qi, r in enumerate(rows):
            topic = r['topic']
            pairs = raw[topic]
            dmap = {did: float(sc) for did, sc in pairs}
            for ci, cid in enumerate(cands[qi].tolist()):
                mat[qi, ci] = dmap[doc_ids[int(cid)]]
        out[dom] = _normalize_query_scores(mat, mode='zscore')
    return out


def _simplex_grid(n_models: int, step: float = 0.05):
    """Generate non-negative weight tuples summing to 1.0 on a grid."""
    steps = int(round(1.0 / step))
    if n_models == 1:
        yield (1.0,)
        return
    if n_models == 2:
        for i in range(steps + 1):
            w0 = i / float(steps)
            yield (w0, 1.0 - w0)
        return
    if n_models == 3:
        for i in range(steps + 1):
            for j in range(steps + 1 - i):
                k = steps - i - j
                yield (i / float(steps), j / float(steps), k / float(steps))
        return
    # Fallback Dirichlet + pairwise search for >= 4 models
    rng = np.random.default_rng(42)
    for m in range(n_models):
        w = np.zeros(n_models)
        w[m] = 1.0
        yield tuple(w.tolist())
    yield tuple([1.0 / n_models] * n_models)
    for i in range(n_models):
        for j in range(i + 1, n_models):
            for alpha in (0.2, 0.35, 0.5, 0.65, 0.8):
                w = np.zeros(n_models)
                w[i] = alpha
                w[j] = 1.0 - alpha
                yield tuple(w.tolist())
    for _ in range(1200):
        w = rng.dirichlet(np.ones(n_models))
        yield tuple(w.tolist())


def fuse_models_oof(
    root: Path,
    domains: list,
    name: str,
    methods: list,
    step: float = 0.05,
    export_dev: bool = True,
) -> dict:
    """Find optimal Z-score linear blend weights strictly on `train` exact-IDCG OOF, then export `dev`."""
    assert len(methods) >= 2, 'Fusion requires at least 2 methods'
    train_ds = load_split_dataset(root, domains, 'train', feature_set='dual')
    oof_mats = [_load_aligned_run_scores(root, train_ds, 'train', f'{m}_oof') for m in methods]

    indiv = {}
    for m, mat in zip(methods, oof_mats):
        sc, _ = evaluate_scores_ndcg(mat, train_ds)
        indiv[m] = sc
        print(f'  [indiv OOF] {m:36s}: {sc:.5f}', flush=True)

    best_w = None
    best_oof = -1.0
    best_per_dom = None
    for w in _simplex_grid(len(methods), step=step):
        blended = {}
        for b in train_ds['bundles']:
            dom = b['domain']
            acc = np.zeros_like(oof_mats[0][dom])
            for wm, mat in zip(w, oof_mats):
                if wm > 0.0:
                    acc += wm * mat[dom]
            blended[dom] = acc
        sc, per_dom = evaluate_scores_ndcg(blended, train_ds)
        if sc > best_oof:
            best_oof = sc
            best_w = w
            best_per_dom = per_dom

    # Compute T1 / T2+ OOF for best blend
    best_blend = {}
    t1_vals, t2_vals = [], []
    for b in train_ds['bundles']:
        dom = b['domain']
        acc = sum(wm * mat[dom] for wm, mat in zip(best_w, oof_mats))
        best_blend[dom] = acc
        depths, labels, ideals = b['arrays']['depths'], b['labels'], b.get('ideal_dcg10')
        for qi in range(len(labels)):
            sc = ndcg_at_10_from_scores(
                acc[qi], labels[qi],
                ideal_dcg10=(None if ideals is None else float(ideals[qi])),
            )
            (t1_vals if int(depths[qi]) == 0 else t2_vals).append(sc)
    oof_t1 = float(np.mean(t1_vals)) if t1_vals else 0.0
    oof_t2 = float(np.mean(t2_vals)) if t2_vals else 0.0

    weights_dict = {m: round(float(wm), 4) for m, wm in zip(methods, best_w)}
    print(
        f'[{name}] Fused OOF={best_oof:.5f} (T1={oof_t1:.5f}, T2+={oof_t2:.5f}) | weights={weights_dict}',
        flush=True,
    )

    if export_dev:
        dev_ds = load_split_dataset(root, domains, 'dev', feature_set='dual')
        dev_mats = [_load_aligned_run_scores(root, dev_ds, 'dev', m) for m in methods]
        for b in dev_ds['bundles']:
            dom, rows, doc_ids, cands = b['domain'], b['rows'], b['doc_ids'], b['arrays']['candidates']
            acc = sum(wm * mat[dom] for wm, mat in zip(best_w, dev_mats))
            run = {}
            for qi, row in enumerate(rows):
                docs = [doc_ids[int(di)] for di in cands[qi]]
                run[row['topic']] = C.ranked(acc[qi], docs, depth=len(docs))
            C.write_run(C.run_path(root, dom, 'dev', name), run)
        print(f'[{name}] exported fused dev TREC runs for {len(domains)} domains', flush=True)

    save_dir = root / 'mlp_models' / name
    save_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        'name': name,
        'methods': list(methods),
        'weights': weights_dict,
        'individual_oof_ndcg10': indiv,
        'fused_oof_ndcg10': best_oof,
        'fused_oof_t1_ndcg10': oof_t1,
        'fused_oof_t2_ndcg10': oof_t2,
        'fused_oof_per_domain': best_per_dom,
    }
    C.dump(save_dir / 'fuse_summary.json', summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)

    pt = sub.add_parser('train', help='Train 5-fold LightGBM LambdaRank and export OOF/dev')
    pt.add_argument('--root', type=Path, default=Path('runs/mlp-v2'))
    pt.add_argument('--domains', nargs='+', default=C.config()['domains'])
    pt.add_argument('--name', required=True)
    pt.add_argument('--feature-set', choices=sorted(FEATURE_SETS.keys()), default='dual')
    pt.add_argument('--extra-features', nargs='+', default=None)
    pt.add_argument('--norm', choices=['query', 'global', 'none'], default='query')
    pt.add_argument('--no-gap', action='store_true')
    pt.add_argument('--gate-context', action='store_true')
    pt.add_argument('--domain-balance', action='store_true')
    pt.add_argument('--n-folds', type=int, default=5)
    pt.add_argument('--fold-seed', type=int, default=42)
    pt.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    pt.add_argument('--num-leaves', type=int, default=15)
    pt.add_argument('--min-child-samples', type=int, default=40)
    pt.add_argument('--lr', type=float, default=0.03)
    pt.add_argument('--n-estimators', type=int, default=800)
    pt.add_argument('--early-stopping', type=int, default=60)
    pt.add_argument('--subsample', type=float, default=0.8)
    pt.add_argument('--colsample-bytree', type=float, default=0.7)
    pt.add_argument('--reg-alpha', type=float, default=1.0)
    pt.add_argument('--reg-lambda', type=float, default=5.0)
    pt.add_argument('--extra-trees', action='store_true')
    pt.add_argument('--truncation-level', type=int, default=15)
    pt.add_argument('--threads', type=int, default=4)
    pt.add_argument('--export-oof', action='store_true')
    pt.add_argument('--export-dev', action='store_true')

    pf = sub.add_parser('fuse', help='Search optimal OOF blend weights and export fused dev')
    pf.add_argument('--root', type=Path, default=Path('runs/mlp-v2'))
    pf.add_argument('--domains', nargs='+', default=C.config()['domains'])
    pf.add_argument('--name', required=True)
    pf.add_argument('--methods', nargs='+', required=True)
    pf.add_argument('--step', type=float, default=0.05)
    pf.add_argument('--no-export-dev', action='store_true')

    args = p.parse_args()
    if args.cmd == 'train':
        train_lgbm_cv(
            root=args.root,
            domains=args.domains,
            name=args.name,
            feature_set=args.feature_set,
            extra_features=args.extra_features,
            norm=args.norm,
            add_gap=not args.no_gap,
            add_gate_context=args.gate_context,
            domain_balance=args.domain_balance,
            n_folds=args.n_folds,
            fold_seed=args.fold_seed,
            seeds=args.seeds,
            num_leaves=args.num_leaves,
            min_child_samples=args.min_child_samples,
            learning_rate=args.lr,
            n_estimators=args.n_estimators,
            early_stopping_rounds=args.early_stopping,
            subsample=args.subsample,
            colsample_bytree=args.colsample_bytree,
            reg_alpha=args.reg_alpha,
            reg_lambda=args.reg_lambda,
            extra_trees=args.extra_trees,
            truncation_level=args.truncation_level,
            num_threads=args.threads,
            export_oof=args.export_oof,
            export_dev=args.export_dev,
        )
    elif args.cmd == 'fuse':
        fuse_models_oof(
            root=args.root,
            domains=args.domains,
            name=args.name,
            methods=args.methods,
            step=args.step,
            export_dev=not args.no_export_dev,
        )


if __name__ == '__main__':
    main()
