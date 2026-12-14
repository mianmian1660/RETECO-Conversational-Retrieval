#!/usr/bin/env python3
"""Train, ablate, refit, and predict with Residual Listwise Query-wise MLP rerankers.

Outputs standard TREC runs compatible with `src/evaluation/audit.py --stage evaluate`.
Device-agnostic (CPU or any available CUDA GPU), no legacy 18-method freeze lock.

Examples (from repo root):
    # Train and evaluate on internal valid split
    python src/mlp/run.py train --root runs/mlp-exp --name 03_mlp_dual_res

    # Run full ablation matrix on valid split
    python src/mlp/run.py ablation --root runs/mlp-exp

    # Refit on all official train with 3 seeds and predict dev
    python src/mlp/run.py refit --root runs/mlp-exp --name 03_mlp_dual_res --epochs 15 --seeds 42 43 44
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import math
import random
import time
import numpy as np
import torch

import common.base as C
from mlp.dataset import FEATURE_SETS, branch_slices, load_split_dataset
from mlp.losses import compute_loss
from mlp.model import build_model


def resolve_device(requested: str) -> torch.device:
    if requested == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(requested)


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ndcg_at_10_from_scores(scores: np.ndarray, labels: np.ndarray) -> float:
    """Fast exact trec_eval linear-gain nDCG@10 over a single query's candidates."""
    order = np.argsort(-scores, kind='stable')[:10]
    gains = np.maximum(labels[order], 0.0)
    discounts = 1.0 / np.log2(np.arange(2, len(gains) + 2, dtype=np.float64))
    dcg = float(np.sum(gains * discounts))
    ideal = np.sort(np.maximum(labels, 0.0))[::-1][:10]
    idcg = float(np.sum(ideal * discounts[:len(ideal)]))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_dataset_ndcg(model, dataset: dict, device: torch.device) -> tuple:
    """Evaluate macro nDCG@10 and per-domain nDCG@10 on a split with labels."""
    model.eval()
    per_domain = {}
    with torch.no_grad():
        for b in dataset['bundles']:
            x = torch.as_tensor(b['x'], dtype=torch.float32, device=device)
            anchor = torch.as_tensor(b['anchor'], dtype=torch.float32, device=device)
            scores = model(x, anchor).cpu().numpy()
            labels = b['labels']
            q_scores = [ndcg_at_10_from_scores(scores[i], labels[i]) for i in range(len(labels))]
            per_domain[b['domain']] = float(np.mean(q_scores)) if q_scores else 0.0
    macro = float(np.mean(list(per_domain.values()))) if per_domain else 0.0
    return macro, per_domain


def predict_and_export(
    model,
    dataset: dict,
    root: Path,
    split: str,
    method_name: str,
    device: torch.device,
    export_gates: bool = False,
):
    """Run inference, time per-query scoring, and export TREC runs compatible with audit.py."""
    model.eval()
    timings = []
    gate_records = {}
    has_gate = hasattr(model, 'forward_with_gate')

    with torch.no_grad():
        for b in dataset['bundles']:
            domain = b['domain']
            rows = b['rows']
            doc_ids = b['doc_ids']
            cands = b['arrays']['candidates']
            run = {}
            domain_gates = []

            for qi, row in enumerate(rows):
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                x = torch.as_tensor(b['x'][qi:qi + 1], dtype=torch.float32, device=device)
                anchor = torch.as_tensor(b['anchor'][qi:qi + 1], dtype=torch.float32, device=device)
                if has_gate and export_gates:
                    s_t, g_t = model.forward_with_gate(x, anchor)
                    scores = s_t[0].cpu().numpy()
                    domain_gates.append({
                        'topic': row['topic'],
                        'depth': row['depth'],
                        'gate': float(g_t[0].mean().item()),
                    })
                else:
                    scores = model(x, anchor)[0].cpu().numpy()
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0

                docs = [doc_ids[int(di)] for di in cands[qi]]
                run[row['topic']] = C.ranked(scores, docs, depth=len(docs))
                timings.append({'domain': domain, 'topic': row['topic'], 'seconds': elapsed})

            if len(cands[0]) == 100:
                C.write_run(C.run_path(root, domain, split, method_name), run)
            if domain_gates:
                gate_records[domain] = domain_gates

    out_dir = root / 'mlp_models' / method_name
    out_dir.mkdir(parents=True, exist_ok=True)
    C.dump(out_dir / f'{split}.timing.json', {
        'method': method_name,
        'split': split,
        'device': str(device),
        'mean_seconds': float(np.mean([t['seconds'] for t in timings])) if timings else 0.0,
        'queries': timings,
    })
    if gate_records:
        C.dump(out_dir / f'{split}.gates.json', gate_records)
    return timings


def concat_tensors(dataset: dict):
    xs = np.concatenate([b['x'] for b in dataset['bundles']], axis=0)
    anchors = np.concatenate([b['anchor'] for b in dataset['bundles']], axis=0)
    labels = np.concatenate([b['labels'] for b in dataset['bundles']], axis=0)
    return xs, anchors, labels


def train_single(
    root: Path,
    domains: list,
    name: str,
    arch: str = 'mlp',
    feature_set: str = 'dual',
    norm: str = 'query',
    add_gap: bool = True,
    loss_name: str = 'listwise',
    temperature: float = 1.0,
    residual: bool = True,
    learn_scale: bool = True,
    hidden_dims: tuple = (64, 32),
    dropout: float = 0.1,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 32,
    epochs: int = 25,
    seed: int = 42,
    device_str: str = 'auto',
    refit: bool = False,
    export_split: str = None,
    hard_gate: bool = False,
    add_gate_context: bool = False,
):
    device = resolve_device(device_str)
    seed_all(seed)

    train_split = 'train' if refit else 'fit'
    train_ds = load_split_dataset(
        root, domains, train_split,
        feature_set=feature_set, norm=norm, add_gap_to_max=add_gap,
        add_gate_context=add_gate_context,
    )
    valid_ds = None if refit else load_split_dataset(
        root, domains, 'valid',
        feature_set=feature_set, norm=norm, add_gap_to_max=add_gap,
        global_stats=train_ds['global_stats'],
        add_gate_context=add_gate_context,
    )

    feature_names = train_ds['feature_names']
    slices = branch_slices(feature_names) if arch == 'gated' else None
    model = build_model(
        arch=arch,
        input_dim=len(feature_names),
        slices=slices,
        hidden_dims=hidden_dims,
        dropout=dropout,
        residual=residual,
        learn_anchor_scale=learn_scale,
        hard_gate=hard_gate,
    ).to(device)

    xs, anchors, labels = concat_tensors(train_ds)
    n_queries = len(xs)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng(seed)

    history = []
    best_ndcg = -1.0
    best_epoch = 0
    best_state = None

    # Epoch 0 sanity check (for residual=True, must equal B1 exact nDCG@10)
    if valid_ds is not None:
        v0, _ = evaluate_dataset_ndcg(model, valid_ds, device)
        history.append({'epoch': 0, 'train_loss': None, 'valid_macro_ndcg10': v0})
        best_ndcg, best_epoch = v0, 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(n_queries)
        loss_total, batches = 0.0, 0
        for start in range(0, n_queries, batch_size):
            idx = order[start:start + batch_size]
            bx = torch.as_tensor(xs[idx], dtype=torch.float32, device=device)
            ba = torch.as_tensor(anchors[idx], dtype=torch.float32, device=device)
            by = torch.as_tensor(labels[idx], dtype=torch.float32, device=device)

            optimizer.zero_grad(set_to_none=True)
            scores = model(bx, ba)
            loss = compute_loss(loss_name, scores, by, temperature=temperature)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_total += float(loss.item())
            batches += 1

        avg_loss = loss_total / max(batches, 1)
        record = {'epoch': epoch, 'train_loss': avg_loss}
        if valid_ds is not None:
            v_score, _ = evaluate_dataset_ndcg(model, valid_ds, device)
            record['valid_macro_ndcg10'] = v_score
            if v_score > best_ndcg:
                best_ndcg = v_score
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(record)

    train_seconds = time.perf_counter() - started
    if best_state is not None and not refit:
        model.load_state_dict(best_state)
    else:
        best_epoch = epochs

    save_dir = root / 'mlp_models' / name
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = save_dir / f'{"refit" if refit else "valid"}_s{seed}.pt'
    torch.save(
        {
            'state_dict': model.state_dict(),
            'config': {
                'name': name, 'arch': arch, 'feature_set': feature_set, 'norm': norm,
                'add_gap': add_gap, 'loss': loss_name, 'temperature': temperature,
                'residual': residual, 'learn_scale': learn_scale,
                'hard_gate': hard_gate, 'add_gate_context': add_gate_context,
                'hidden_dims': list(hidden_dims), 'dropout': dropout,
                'lr': lr, 'weight_decay': weight_decay, 'batch_size': batch_size,
                'epochs': best_epoch, 'max_epochs': epochs, 'seed': seed,
                'feature_names': feature_names, 'slices': slices,
            },
            'global_stats': train_ds['global_stats'],
            'best_epoch': best_epoch,
            'best_valid_ndcg10': best_ndcg if valid_ds is not None else None,
        },
        ckpt_path,
    )

    summary = {
        'name': name,
        'refit': refit,
        'seed': seed,
        'device': str(device),
        'arch': arch,
        'feature_set': feature_set,
        'norm': norm,
        'add_gap': add_gap,
        'loss': loss_name,
        'residual': residual,
        'hard_gate': hard_gate,
        'add_gate_context': add_gate_context,
        'best_epoch': best_epoch,
        'epoch0_valid_ndcg10': history[0]['valid_macro_ndcg10'] if valid_ds is not None else None,
        'best_valid_ndcg10': best_ndcg if valid_ds is not None else None,
        'anchor_scale': float(model.anchor_scale.item()) if residual else None,
        'train_seconds': train_seconds,
        'history': history,
    }
    C.dump(save_dir / f'{"refit" if refit else "valid"}_s{seed}.summary.json', summary)

    target_split = export_split or ('dev' if refit else 'valid')
    export_ds = valid_ds if (target_split == 'valid' and valid_ds is not None) else load_split_dataset(
        root, domains, target_split,
        feature_set=feature_set, norm=norm, add_gap_to_max=add_gap,
        global_stats=train_ds['global_stats'],
        add_gate_context=add_gate_context,
    )
    run_method = name if (seed == 42 or not refit) else f'{name}_s{seed}'
    predict_and_export(model, export_ds, root, target_split, run_method, device, export_gates=(arch == 'gated'))

    if valid_ds is not None:
        print(
            f'[{name}] epoch0={summary["epoch0_valid_ndcg10"]:.5f} -> '
            f'best={best_ndcg:.5f} (epoch {best_epoch}/{epochs}, {train_seconds:.1f}s)',
            flush=True,
        )
    else:
        print(f'[{run_method}] refit {epochs} epochs on all train ({train_seconds:.1f}s) -> exported {target_split}', flush=True)
    return summary


ABLATION_PRESETS = [
    # --- v1 training-method ablations (using v1 28 features) ---
    {'name': '03_mlp_bce_global', 'arch': 'mlp', 'feature_set': 'v1_dual', 'norm': 'global', 'add_gap': False, 'loss_name': 'bce', 'residual': False},
    {'name': '03_mlp_bce_qnorm', 'arch': 'mlp', 'feature_set': 'v1_dual', 'norm': 'query', 'add_gap': True, 'loss_name': 'bce', 'residual': False},
    {'name': '03_mlp_listwise_qnorm', 'arch': 'mlp', 'feature_set': 'v1_dual', 'norm': 'query', 'add_gap': True, 'loss_name': 'listwise', 'residual': False},
    {'name': '03_mlp_v1_dual_res', 'arch': 'mlp', 'feature_set': 'v1_dual', 'norm': 'query', 'add_gap': True, 'loss_name': 'listwise', 'residual': True},
    # --- v2 feature upgrade ablations (#4 MaxP, #5 Bigram/Prox, #7 Semantic) ---
    {'name': '03_mlp_v2_maxp', 'arch': 'mlp', 'feature_set': 'dual_maxp', 'norm': 'query', 'add_gap': True, 'loss_name': 'listwise', 'residual': True},
    {'name': '03_mlp_v2_prox', 'arch': 'mlp', 'feature_set': 'dual_prox', 'norm': 'query', 'add_gap': True, 'loss_name': 'listwise', 'residual': True},
    {'name': '03_mlp_v2_lex', 'arch': 'mlp', 'feature_set': 'dual_lex', 'norm': 'query', 'add_gap': True, 'loss_name': 'listwise', 'residual': True},
    {'name': '03_mlp_v2_sem_only', 'arch': 'mlp', 'feature_set': 'dual_sem_only', 'norm': 'query', 'add_gap': True, 'loss_name': 'listwise', 'residual': True},
    {'name': '03_mlp_v2_full', 'arch': 'mlp', 'feature_set': 'dual', 'norm': 'query', 'add_gap': True, 'loss_name': 'listwise', 'residual': True},
    {'name': '03_mlp_v2_gated_lex', 'arch': 'gated', 'feature_set': 'dual_lex', 'norm': 'query', 'add_gap': True, 'loss_name': 'listwise', 'residual': True},
    {'name': '03_mlp_v2_gated_full', 'arch': 'gated', 'feature_set': 'dual', 'norm': 'query', 'add_gap': True, 'loss_name': 'listwise', 'residual': True},
    # --- #6 Hard-masked no-history gate + b0_b1_top10_overlap context ---
    {'name': '03_mlp_v2_hardgate_lex', 'arch': 'gated', 'feature_set': 'dual_lex', 'norm': 'query', 'add_gap': True, 'loss_name': 'listwise', 'residual': True, 'hard_gate': True, 'add_gate_context': True},
    {'name': '03_mlp_v2_hardgate_full', 'arch': 'gated', 'feature_set': 'dual', 'norm': 'query', 'add_gap': True, 'loss_name': 'listwise', 'residual': True, 'hard_gate': True, 'add_gate_context': True},
    # --- Controlled Concat baselines (v2 pure lexical vs v2 + semantic) ---
    {'name': '03_mlp_v2_concat_lex', 'arch': 'mlp', 'feature_set': 'concat', 'norm': 'query', 'add_gap': True, 'loss_name': 'listwise', 'residual': True},
    {'name': '03_mlp_v2_concat_full', 'arch': 'mlp', 'feature_set': 'concat_sem', 'norm': 'query', 'add_gap': True, 'loss_name': 'listwise', 'residual': True},
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)

    def add_common(sp):
        sp.add_argument('--root', type=Path, default=C.REPO / 'runs/mlp-exp')
        sp.add_argument('--domains', nargs='+', default=C.config()['domains'])
        sp.add_argument('--device', default='auto')
        sp.add_argument('--epochs', type=int, default=25)
        sp.add_argument('--batch-size', type=int, default=32)
        sp.add_argument('--lr', type=float, default=1e-3)
        sp.add_argument('--weight-decay', type=float, default=1e-4)
        sp.add_argument('--dropout', type=float, default=0.1)
        sp.add_argument('--hidden', type=int, nargs='+', default=[64, 32])
        sp.add_argument('--temperature', type=float, default=1.0)
        sp.add_argument('--seed', type=int, default=42)

    p_train = sub.add_parser('train', help='Train one MLP variant on fit and evaluate on valid')
    add_common(p_train)
    p_train.add_argument('--name', required=True, help='Method name (prefix with 03_mlp_ for audit.py invariant check)')
    p_train.add_argument('--arch', choices=['mlp', 'gated'], default='mlp')
    p_train.add_argument('--feature-set', choices=sorted(FEATURE_SETS.keys()), default='dual')
    p_train.add_argument('--norm', choices=['query', 'global', 'none'], default='query')
    p_train.add_argument('--no-gap', action='store_true')
    p_train.add_argument('--loss', choices=['listwise', 'pairwise', 'bce'], default='listwise')
    p_train.add_argument('--no-residual', action='store_true')
    p_train.add_argument('--hard-gate', action='store_true')
    p_train.add_argument('--gate-context', action='store_true')

    p_ab = sub.add_parser('ablation', help='Run the full controlled ablation suite on valid')
    add_common(p_ab)
    p_ab.add_argument('--only', nargs='+', help='Subset of preset names to run')

    p_refit = sub.add_parser('refit', help='Refit on all official train with fixed epochs and export dev')
    add_common(p_refit)
    p_refit.add_argument('--name', required=True)
    p_refit.add_argument('--arch', choices=['mlp', 'gated'], default='mlp')
    p_refit.add_argument('--feature-set', choices=sorted(FEATURE_SETS.keys()), default='dual')
    p_refit.add_argument('--norm', choices=['query', 'global', 'none'], default='query')
    p_refit.add_argument('--no-gap', action='store_true')
    p_refit.add_argument('--loss', choices=['listwise', 'pairwise', 'bce'], default='listwise')
    p_refit.add_argument('--no-residual', action='store_true')
    p_refit.add_argument('--hard-gate', action='store_true')
    p_refit.add_argument('--gate-context', action='store_true')
    p_refit.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    p_refit.add_argument('--export-split', choices=['dev', 'train'], default='dev')

    return p.parse_args()


def main():
    args = parse_args()
    if args.cmd == 'train':
        train_single(
            root=args.root, domains=args.domains, name=args.name,
            arch=args.arch, feature_set=args.feature_set, norm=args.norm,
            add_gap=not args.no_gap, loss_name=args.loss, temperature=args.temperature,
            residual=not args.no_residual, hidden_dims=tuple(args.hidden),
            dropout=args.dropout, lr=args.lr, weight_decay=args.weight_decay,
            batch_size=args.batch_size, epochs=args.epochs, seed=args.seed,
            device_str=args.device, refit=False,
            hard_gate=args.hard_gate, add_gate_context=args.gate_context,
        )
    elif args.cmd == 'ablation':
        results = []
        presets = [p for p in ABLATION_PRESETS if not args.only or p['name'] in args.only]
        for cfg in presets:
            res = train_single(
                root=args.root, domains=args.domains,
                hidden_dims=tuple(args.hidden), dropout=args.dropout,
                lr=args.lr, weight_decay=args.weight_decay, batch_size=args.batch_size,
                epochs=args.epochs, temperature=args.temperature, seed=args.seed,
                device_str=args.device, refit=False, **cfg,
            )
            results.append(res)
        print('\n=== Valid Ablation Summary (Macro nDCG@10) ===')
        for r in results:
            print(
                f"  {r['name']:24s}  valid={r['best_valid_ndcg10']:.5f}  "
                f"(ep0={r['epoch0_valid_ndcg10']:.5f}, best_ep={r['best_epoch']:2d})"
            )
        C.dump(args.root / 'mlp_models/ablation_valid_summary.json', results)
    elif args.cmd == 'refit':
        for seed in args.seeds:
            train_single(
                root=args.root, domains=args.domains, name=args.name,
                arch=args.arch, feature_set=args.feature_set, norm=args.norm,
                add_gap=not args.no_gap, loss_name=args.loss, temperature=args.temperature,
                residual=not args.no_residual, hidden_dims=tuple(args.hidden),
                dropout=args.dropout, lr=args.lr, weight_decay=args.weight_decay,
                batch_size=args.batch_size, epochs=args.epochs, seed=seed,
                device_str=args.device, refit=True, export_split=args.export_split,
                hard_gate=args.hard_gate, add_gate_context=args.gate_context,
            )


if __name__ == '__main__':
    main()
