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
from contextlib import contextmanager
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


def ndcg_at_10_from_scores(scores: np.ndarray, labels: np.ndarray, ideal_dcg10: float = None) -> float:
    """Fast exact trec_eval linear-gain nDCG@10 over a single query's candidates.

    When ideal_dcg10 (computed from full filtered qrels) is provided, matches
    audit.py / pytrec_eval exactly; otherwise falls back to within-pool IDCG.
    """
    order = np.argsort(-scores, kind='stable')[:10]
    gains = np.maximum(labels[order], 0.0)
    discounts = 1.0 / np.log2(np.arange(2, len(gains) + 2, dtype=np.float64))
    dcg = float(np.sum(gains * discounts))
    if ideal_dcg10 is not None:
        idcg = float(ideal_dcg10)
    else:
        ideal = np.sort(np.maximum(labels, 0.0))[::-1][:10]
        idcg = float(np.sum(ideal * discounts[:len(ideal)]))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_scores_ndcg(scores_by_domain: dict, dataset: dict) -> tuple:
    """Evaluate macro nDCG@10 and per-domain nDCG@10 from precomputed score arrays."""
    per_domain = {}
    for b in dataset['bundles']:
        dom = b['domain']
        scores = scores_by_domain[dom]
        labels = b['labels']
        ideals = b.get('ideal_dcg10')
        q_scores = [
            ndcg_at_10_from_scores(
                scores[i],
                labels[i],
                ideal_dcg10=(None if ideals is None else float(ideals[i])),
            )
            for i in range(len(labels))
        ]
        per_domain[dom] = float(np.mean(q_scores)) if q_scores else 0.0
    macro = float(np.mean(list(per_domain.values()))) if per_domain else 0.0
    return macro, per_domain


def evaluate_dataset_ndcg(model, dataset: dict, device: torch.device) -> tuple:
    """Evaluate macro nDCG@10 and per-domain nDCG@10 on a split with labels."""
    model.eval()
    scores_by_domain = {}
    with torch.no_grad():
        for b in dataset['bundles']:
            x = torch.as_tensor(b['x'], dtype=torch.float32, device=device)
            anchor = torch.as_tensor(b['anchor'], dtype=torch.float32, device=device)
            scores_by_domain[b['domain']] = model(x, anchor).cpu().numpy()
    return evaluate_scores_ndcg(scores_by_domain, dataset)


def build_lr_scheduler(
    optimizer,
    total_steps: int,
    schedule: str = 'none',
    warmup_ratio: float = 0.1,
    min_lr_ratio: float = 0.01,
):
    """Build step-level LR scheduler ('none' or 'cosine' with linear warmup)."""
    if schedule == 'none' or total_steps <= 0:
        return None
    if schedule != 'cosine':
        raise ValueError(f'Unknown lr_schedule: {schedule}')

    warmup_steps = int(round(max(0.0, warmup_ratio) * total_steps))
    warmup_steps = min(warmup_steps, max(total_steps - 1, 0))
    decay_steps = max(total_steps - warmup_steps, 1)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


class WeightAverager:
    """EMA (step-wise) or SWA (late-epoch equal average) parameter tracker."""

    def __init__(
        self,
        model: torch.nn.Module,
        mode: str = 'none',
        ema_decay: float = 0.99,
        swa_start_epoch: int = 1,
    ):
        self.mode = mode
        self.ema_decay = ema_decay
        self.swa_start_epoch = swa_start_epoch
        self.step = 0
        self.swa_count = 0
        self.shadow = None
        if mode in ('ema', 'swa'):
            self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif mode != 'none':
            raise ValueError(f'Unknown weight_avg mode: {mode}')

    def update_step(self, model: torch.nn.Module):
        if self.mode != 'ema':
            return
        self.step += 1
        # Warm up decay early so initial zero-init weights don't overly lag
        decay = min(self.ema_decay, float(1 + self.step) / float(10 + self.step))
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    self.shadow[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
                else:
                    self.shadow[k].copy_(v.detach())

    def update_epoch(self, model: torch.nn.Module, epoch: int):
        if self.mode != 'swa' or epoch < self.swa_start_epoch:
            return
        self.swa_count += 1
        with torch.no_grad():
            if self.swa_count == 1:
                for k, v in model.state_dict().items():
                    self.shadow[k].copy_(v.detach())
            else:
                inv_n = 1.0 / float(self.swa_count)
                for k, v in model.state_dict().items():
                    if v.is_floating_point():
                        self.shadow[k].mul_(1.0 - inv_n).add_(v.detach(), alpha=inv_n)
                    else:
                        self.shadow[k].copy_(v.detach())

    def has_average(self) -> bool:
        if self.mode == 'ema':
            return self.step > 0
        if self.mode == 'swa':
            return self.swa_count > 0
        return False

    def active_state_cpu(self, model: torch.nn.Module) -> dict:
        src = self.shadow if self.has_average() else model.state_dict()
        return {k: v.detach().cpu().clone() for k, v in src.items()}

    @contextmanager
    def apply_for_eval(self, model: torch.nn.Module):
        if not self.has_average():
            yield
            return
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)
        try:
            yield
        finally:
            model.load_state_dict(backup)


def _normalize_query_scores(scores: np.ndarray, mode: str = 'zscore') -> np.ndarray:
    """Normalize per-query candidate scores (N, K) before ensembling."""
    arr = np.asarray(scores, dtype=np.float64)
    if mode == 'raw':
        return arr
    if mode == 'zscore':
        mean = arr.mean(axis=-1, keepdims=True)
        std = arr.std(axis=-1, keepdims=True)
        safe_std = np.where(std < 1e-8, 1.0, std)
        return np.where(std < 1e-8, 0.0, (arr - mean) / safe_std)
    raise ValueError(f'Unknown ensemble_mode: {mode}')


def predict_and_export_ensemble(
    models: list,
    datasets: list,
    root: Path,
    split: str,
    method_name: str,
    device: torch.device,
    ensemble_mode: str = 'zscore',
    export_gates: bool = False,
):
    """Run inference with an ensemble of models, average scores, and export TREC runs."""
    assert len(models) == len(datasets) and len(models) > 0
    for m in models:
        m.eval()

    timings = []
    gate_records = {}
    ref_ds = datasets[0]
    has_gate = all(hasattr(m, 'forward_with_gate') for m in models)

    with torch.no_grad():
        for bi, ref_b in enumerate(ref_ds['bundles']):
            domain = ref_b['domain']
            rows = ref_b['rows']
            doc_ids = ref_b['doc_ids']
            cands = ref_b['arrays']['candidates']
            run = {}
            domain_gates = []

            for qi, row in enumerate(rows):
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                t0 = time.perf_counter()

                score_sum = np.zeros(len(cands[qi]), dtype=np.float64)
                gate_sum = 0.0
                for m, ds in zip(models, datasets):
                    b = ds['bundles'][bi]
                    x = torch.as_tensor(b['x'][qi:qi + 1], dtype=torch.float32, device=device)
                    anchor = torch.as_tensor(b['anchor'][qi:qi + 1], dtype=torch.float32, device=device)
                    if has_gate and export_gates:
                        s_t, g_t = m.forward_with_gate(x, anchor)
                        s = s_t[0].cpu().numpy()
                        gate_sum += float(g_t[0].mean().item())
                    else:
                        s = m(x, anchor)[0].cpu().numpy()
                    score_sum += _normalize_query_scores(s, mode=ensemble_mode)

                scores = (score_sum / float(len(models))).astype(np.float32)
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0

                docs = [doc_ids[int(di)] for di in cands[qi]]
                run[row['topic']] = C.ranked(scores, docs, depth=len(docs))
                timings.append({'domain': domain, 'topic': row['topic'], 'seconds': elapsed})
                if has_gate and export_gates:
                    domain_gates.append({
                        'topic': row['topic'],
                        'depth': row['depth'],
                        'gate': gate_sum / float(len(models)),
                    })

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
        'ensemble_size': len(models),
        'ensemble_mode': ensemble_mode,
        'mean_seconds': float(np.mean([t['seconds'] for t in timings])) if timings else 0.0,
        'queries': timings,
    })
    if gate_records:
        C.dump(out_dir / f'{split}.gates.json', gate_records)
    return timings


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


def concat_tensors(dataset: dict, domain_balance: bool = False):
    xs = np.concatenate([b['x'] for b in dataset['bundles']], axis=0)
    anchors = np.concatenate([b['anchor'] for b in dataset['bundles']], axis=0)
    labels = np.concatenate([b['labels'] for b in dataset['bundles']], axis=0)

    if all(b.get('ideal_dcg10') is not None for b in dataset['bundles']):
        ideals = np.concatenate([b['ideal_dcg10'] for b in dataset['bundles']], axis=0).astype(np.float32)
    else:
        ideals = None

    if domain_balance:
        counts = [len(b['x']) for b in dataset['bundles'] if len(b['x']) > 0]
        mean_n = float(np.mean(counts)) if counts else 1.0
        weights = np.concatenate(
            [np.full(len(b['x']), mean_n / max(len(b['x']), 1), dtype=np.float32) for b in dataset['bundles']],
            axis=0,
        )
    else:
        weights = None
    return xs, anchors, labels, ideals, weights


def _fit_model_loop(
    model: torch.nn.Module,
    train_ds: dict,
    valid_ds: dict,
    device: torch.device,
    loss_name: str,
    temperature: float,
    lr: float,
    weight_decay: float,
    batch_size: int,
    epochs: int,
    seed: int,
    lr_schedule: str = 'none',
    warmup_ratio: float = 0.1,
    min_lr_ratio: float = 0.01,
    weight_avg: str = 'none',
    ema_decay: float = 0.99,
    swa_start_ratio: float = 0.7,
    select_mode: str = 'best',
    domain_balance: bool = False,
    lambda_weight: float = 1.0,
):
    """Run training epochs with optional Warmup+Cosine LR, EMA/SWA, and domain balancing."""
    xs, anchors, labels, ideals, weights = concat_tensors(train_ds, domain_balance=domain_balance)
    n_queries = len(xs)
    steps_per_epoch = max(1, math.ceil(n_queries / batch_size))
    total_steps = epochs * steps_per_epoch

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = build_lr_scheduler(
        optimizer,
        total_steps=total_steps,
        schedule=lr_schedule,
        warmup_ratio=warmup_ratio,
        min_lr_ratio=min_lr_ratio,
    )
    swa_start_epoch = max(1, int(math.ceil(epochs * swa_start_ratio)))
    averager = WeightAverager(
        model,
        mode=weight_avg,
        ema_decay=ema_decay,
        swa_start_epoch=swa_start_epoch,
    )
    rng = np.random.default_rng(seed)

    history = []
    best_ndcg = -1.0
    best_epoch = 0
    best_state = None
    last_ndcg = None

    # Epoch 0 sanity check (for residual=True, must equal B1 exact nDCG@10)
    if valid_ds is not None:
        v0, _ = evaluate_dataset_ndcg(model, valid_ds, device)
        history.append({'epoch': 0, 'train_loss': None, 'lr': lr, 'valid_macro_ndcg10': v0})
        best_ndcg, best_epoch = v0, 0
        last_ndcg = v0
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
            bidcg = None if ideals is None else torch.as_tensor(ideals[idx], dtype=torch.float32, device=device)
            bw = None if weights is None else torch.as_tensor(weights[idx], dtype=torch.float32, device=device)

            optimizer.zero_grad(set_to_none=True)
            scores = model(bx, ba)
            loss = compute_loss(
                loss_name,
                scores,
                by,
                temperature=temperature,
                ideal_dcg10=bidcg,
                sample_weights=bw,
                lambda_weight=lambda_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            averager.update_step(model)
            if scheduler is not None:
                scheduler.step()
            loss_total += float(loss.item())
            batches += 1

        averager.update_epoch(model, epoch)
        avg_loss = loss_total / max(batches, 1)
        cur_lr = float(optimizer.param_groups[0]['lr'])
        record = {'epoch': epoch, 'train_loss': avg_loss, 'lr': cur_lr}

        if valid_ds is not None:
            if averager.has_average():
                raw_score, _ = evaluate_dataset_ndcg(model, valid_ds, device)
                with averager.apply_for_eval(model):
                    v_score, _ = evaluate_dataset_ndcg(model, valid_ds, device)
                record['raw_valid_macro_ndcg10'] = raw_score
            else:
                v_score, _ = evaluate_dataset_ndcg(model, valid_ds, device)
            record['valid_macro_ndcg10'] = v_score
            last_ndcg = v_score
            if v_score > best_ndcg:
                best_ndcg = v_score
                best_epoch = epoch
                best_state = averager.active_state_cpu(model)
        history.append(record)

    train_seconds = time.perf_counter() - started
    if valid_ds is not None and select_mode == 'best' and best_state is not None:
        model.load_state_dict(best_state)
        selected_epoch = best_epoch
    else:
        if averager.has_average():
            model.load_state_dict(averager.active_state_cpu(model))
        selected_epoch = epochs

    return {
        'history': history,
        'best_epoch': best_epoch,
        'selected_epoch': selected_epoch,
        'best_valid_ndcg10': best_ndcg if valid_ds is not None else None,
        'last_valid_ndcg10': last_ndcg,
        'train_seconds': train_seconds,
    }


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
    lr_schedule: str = 'none',
    warmup_ratio: float = 0.1,
    min_lr_ratio: float = 0.01,
    weight_avg: str = 'none',
    ema_decay: float = 0.99,
    swa_start_ratio: float = 0.7,
    select_mode: str = 'best',
    extra_features: list = None,
    gated_interaction: bool = False,
    vector_gate: bool = False,
    mask_cross_history: bool = False,
    dual_head: bool = False,
    domain_balance: bool = False,
    lambda_weight: float = 1.0,
):
    device = resolve_device(device_str)
    seed_all(seed)

    train_split = 'train' if refit else 'fit'
    train_ds = load_split_dataset(
        root, domains, train_split,
        feature_set=feature_set, norm=norm, add_gap_to_max=add_gap,
        add_gate_context=add_gate_context,
        extra_features=extra_features,
    )
    valid_ds = None if refit else load_split_dataset(
        root, domains, 'valid',
        feature_set=feature_set, norm=norm, add_gap_to_max=add_gap,
        global_stats=train_ds['global_stats'],
        add_gate_context=add_gate_context,
        extra_features=extra_features,
    )

    feature_names = train_ds['feature_names']
    slices = branch_slices(feature_names, extra_meta=train_ds.get('extra_meta')) if arch == 'gated' else None
    model = build_model(
        arch=arch,
        input_dim=len(feature_names),
        slices=slices,
        hidden_dims=hidden_dims,
        dropout=dropout,
        residual=residual,
        learn_anchor_scale=learn_scale,
        hard_gate=hard_gate,
        gated_interaction=gated_interaction,
        vector_gate=vector_gate,
        mask_cross_history=mask_cross_history,
        dual_head=dual_head,
    ).to(device)

    loop_res = _fit_model_loop(
        model=model,
        train_ds=train_ds,
        valid_ds=valid_ds,
        device=device,
        loss_name=loss_name,
        temperature=temperature,
        lr=lr,
        weight_decay=weight_decay,
        batch_size=batch_size,
        epochs=epochs,
        seed=seed,
        lr_schedule=lr_schedule,
        warmup_ratio=warmup_ratio,
        min_lr_ratio=min_lr_ratio,
        weight_avg=weight_avg,
        ema_decay=ema_decay,
        swa_start_ratio=swa_start_ratio,
        select_mode=('last' if refit else select_mode),
        domain_balance=domain_balance,
        lambda_weight=lambda_weight,
    )
    history = loop_res['history']
    best_epoch = loop_res['best_epoch'] if not refit else epochs
    best_ndcg = loop_res['best_valid_ndcg10']
    last_ndcg = loop_res['last_valid_ndcg10']
    train_seconds = loop_res['train_seconds']
    exact_idcg_used = bool(valid_ds is not None and all(b.get('ideal_dcg10') is not None for b in valid_ds['bundles']))

    save_dir = root / 'mlp_models' / name
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = save_dir / f'{"refit" if refit else "valid"}_s{seed}.pt'
    torch.save(
        {
            'state_dict': model.state_dict(),
            'config': {
                'name': name, 'arch': arch, 'feature_set': feature_set, 'extra_features': list(extra_features or []),
                'norm': norm, 'add_gap': add_gap, 'loss': loss_name, 'temperature': temperature,
                'lambda_weight': lambda_weight, 'domain_balance': domain_balance,
                'residual': residual, 'learn_scale': learn_scale,
                'hard_gate': hard_gate, 'add_gate_context': add_gate_context,
                'gated_interaction': gated_interaction, 'vector_gate': vector_gate,
                'mask_cross_history': mask_cross_history, 'dual_head': dual_head,
                'lr_schedule': lr_schedule, 'warmup_ratio': warmup_ratio, 'min_lr_ratio': min_lr_ratio,
                'weight_avg': weight_avg, 'ema_decay': ema_decay, 'swa_start_ratio': swa_start_ratio,
                'select_mode': ('last' if refit else select_mode),
                'hidden_dims': list(hidden_dims), 'dropout': dropout,
                'lr': lr, 'weight_decay': weight_decay, 'batch_size': batch_size,
                'epochs': loop_res['selected_epoch'], 'max_epochs': epochs, 'seed': seed,
                'feature_names': feature_names, 'slices': slices,
            },
            'global_stats': train_ds['global_stats'],
            'best_epoch': best_epoch,
            'best_valid_ndcg10': best_ndcg,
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
        'extra_features': list(extra_features or []),
        'norm': norm,
        'add_gap': add_gap,
        'loss': loss_name,
        'temperature': temperature,
        'lambda_weight': lambda_weight,
        'domain_balance': domain_balance,
        'residual': residual,
        'hard_gate': hard_gate,
        'add_gate_context': add_gate_context,
        'gated_interaction': gated_interaction,
        'vector_gate': vector_gate,
        'mask_cross_history': mask_cross_history,
        'dual_head': dual_head,
        'lr_schedule': lr_schedule,
        'warmup_ratio': warmup_ratio,
        'min_lr_ratio': min_lr_ratio,
        'weight_avg': weight_avg,
        'ema_decay': ema_decay,
        'swa_start_ratio': swa_start_ratio,
        'select_mode': ('last' if refit else select_mode),
        'exact_idcg': exact_idcg_used,
        'best_epoch': best_epoch,
        'selected_epoch': loop_res['selected_epoch'],
        'epoch0_valid_ndcg10': history[0]['valid_macro_ndcg10'] if valid_ds is not None else None,
        'best_valid_ndcg10': best_ndcg,
        'last_valid_ndcg10': last_ndcg,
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
        extra_features=extra_features,
    )
    run_method = name if (seed == 42 or not refit) else f'{name}_s{seed}'
    predict_and_export(model, export_ds, root, target_split, run_method, device, export_gates=(arch == 'gated'))

    if valid_ds is not None:
        idcg_tag = 'exact-IDCG' if exact_idcg_used else 'pool-IDCG'
        print(
            f'[{name}] ({idcg_tag}, {lr_schedule}/{weight_avg}) '
            f'ep0={summary["epoch0_valid_ndcg10"]:.5f} -> best={best_ndcg:.5f} '
            f'(ep {best_epoch}/{epochs}, last={last_ndcg:.5f}, {train_seconds:.1f}s)',
            flush=True,
        )
    else:
        print(
            f'[{run_method}] refit {epochs} epochs ({lr_schedule}/{weight_avg}, {train_seconds:.1f}s) '
            f'-> exported {target_split}',
            flush=True,
        )
    return summary


def train_cv(
    root: Path,
    domains: list,
    name: str,
    arch: str = 'gated',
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
    epochs: int = 30,
    seeds: list = (42,),
    n_folds: int = 5,
    fold_seed: int = 42,
    device_str: str = 'auto',
    hard_gate: bool = False,
    add_gate_context: bool = False,
    lr_schedule: str = 'cosine',
    warmup_ratio: float = 0.1,
    min_lr_ratio: float = 0.01,
    weight_avg: str = 'ema',
    ema_decay: float = 0.99,
    swa_start_ratio: float = 0.7,
    select_mode: str = 'best',
    ensemble_mode: str = 'zscore',
    export_dev: bool = False,
    export_oof: bool = False,
    extra_features: list = None,
    gated_interaction: bool = False,
    vector_gate: bool = False,
    mask_cross_history: bool = False,
    dual_head: bool = False,
    domain_balance: bool = False,
    lambda_weight: float = 1.0,
):
    """Run conversation-level K-fold CV on official train, compute exact OOF nDCG@10,
    and optionally ensemble all fold models to predict dev.
    """
    device = resolve_device(device_str)
    full_train_ds = load_split_dataset(
        root, domains, 'train',
        feature_set=feature_set, norm=norm, add_gap_to_max=add_gap,
        add_gate_context=add_gate_context,
        extra_features=extra_features,
    )
    exact_idcg_used = all(b.get('ideal_dcg10') is not None for b in full_train_ds['bundles'])

    # Map (domain, topic) -> index in full_train_ds for exact OOF aggregation
    topic_pos = {}
    oof_score_sum = {}
    oof_counts = {}
    for b in full_train_ds['bundles']:
        dom = b['domain']
        topic_pos[dom] = {r['topic']: idx for idx, r in enumerate(b['rows'])}
        oof_score_sum[dom] = np.zeros((len(b['rows']), b['x'].shape[1]), dtype=np.float64)
        oof_counts[dom] = np.zeros(len(b['rows']), dtype=np.int32)

    save_dir = root / 'mlp_models' / name
    save_dir.mkdir(parents=True, exist_ok=True)

    trained_models = []
    trained_global_stats = []
    fold_records = []
    epoch_curve = {ep: [] for ep in range(epochs + 1)}

    total_started = time.perf_counter()
    for seed in seeds:
        for fold_idx in range(n_folds):
            seed_all(seed * 100 + fold_idx)
            fit_ds = load_split_dataset(
                root, domains, 'fit',
                feature_set=feature_set, norm=norm, add_gap_to_max=add_gap,
                add_gate_context=add_gate_context,
                fold_idx=fold_idx, n_folds=n_folds, fold_seed=fold_seed,
                extra_features=extra_features,
            )
            val_ds = load_split_dataset(
                root, domains, 'valid',
                feature_set=feature_set, norm=norm, add_gap_to_max=add_gap,
                global_stats=fit_ds['global_stats'],
                add_gate_context=add_gate_context,
                fold_idx=fold_idx, n_folds=n_folds, fold_seed=fold_seed,
                extra_features=extra_features,
            )
            feature_names = fit_ds['feature_names']
            slices = branch_slices(feature_names, extra_meta=fit_ds.get('extra_meta')) if arch == 'gated' else None
            model = build_model(
                arch=arch,
                input_dim=len(feature_names),
                slices=slices,
                hidden_dims=hidden_dims,
                dropout=dropout,
                residual=residual,
                learn_anchor_scale=learn_scale,
                hard_gate=hard_gate,
                gated_interaction=gated_interaction,
                vector_gate=vector_gate,
                mask_cross_history=mask_cross_history,
                dual_head=dual_head,
            ).to(device)

            loop_res = _fit_model_loop(
                model=model,
                train_ds=fit_ds,
                valid_ds=val_ds,
                device=device,
                loss_name=loss_name,
                temperature=temperature,
                lr=lr,
                weight_decay=weight_decay,
                batch_size=batch_size,
                epochs=epochs,
                seed=seed * 100 + fold_idx,
                lr_schedule=lr_schedule,
                warmup_ratio=warmup_ratio,
                min_lr_ratio=min_lr_ratio,
                weight_avg=weight_avg,
                ema_decay=ema_decay,
                swa_start_ratio=swa_start_ratio,
                select_mode=select_mode,
                domain_balance=domain_balance,
                lambda_weight=lambda_weight,
            )

            for rec in loop_res['history']:
                if rec.get('valid_macro_ndcg10') is not None:
                    epoch_curve[rec['epoch']].append(rec['valid_macro_ndcg10'])

            # Collect OOF predictions using the selected fold model
            model.eval()
            with torch.no_grad():
                for b in val_ds['bundles']:
                    dom = b['domain']
                    x = torch.as_tensor(b['x'], dtype=torch.float32, device=device)
                    anchor = torch.as_tensor(b['anchor'], dtype=torch.float32, device=device)
                    preds = model(x, anchor).cpu().numpy()
                    norm_preds = _normalize_query_scores(preds, mode=ensemble_mode)
                    for qi, row in enumerate(b['rows']):
                        pos = topic_pos[dom][row['topic']]
                        oof_score_sum[dom][pos] += norm_preds[qi]
                        oof_counts[dom][pos] += 1

            ckpt_path = save_dir / f'cv_f{fold_idx}_s{seed}.pt'
            torch.save(
                {
                    'state_dict': model.state_dict(),
                    'config': {
                        'name': name, 'arch': arch, 'feature_set': feature_set,
                        'extra_features': list(extra_features or []),
                        'norm': norm, 'add_gap': add_gap, 'loss': loss_name, 'temperature': temperature,
                        'lambda_weight': lambda_weight, 'domain_balance': domain_balance,
                        'residual': residual, 'learn_scale': learn_scale,
                        'hard_gate': hard_gate, 'add_gate_context': add_gate_context,
                        'gated_interaction': gated_interaction, 'vector_gate': vector_gate,
                        'mask_cross_history': mask_cross_history, 'dual_head': dual_head,
                        'lr_schedule': lr_schedule, 'warmup_ratio': warmup_ratio, 'min_lr_ratio': min_lr_ratio,
                        'weight_avg': weight_avg, 'ema_decay': ema_decay, 'swa_start_ratio': swa_start_ratio,
                        'select_mode': select_mode, 'ensemble_mode': ensemble_mode,
                        'hidden_dims': list(hidden_dims), 'dropout': dropout,
                        'lr': lr, 'weight_decay': weight_decay, 'batch_size': batch_size,
                        'epochs': loop_res['selected_epoch'], 'max_epochs': epochs,
                        'seed': seed, 'fold_idx': fold_idx, 'n_folds': n_folds, 'fold_seed': fold_seed,
                        'feature_names': feature_names, 'slices': slices,
                    },
                    'global_stats': fit_ds['global_stats'],
                    'best_epoch': loop_res['best_epoch'],
                    'selected_epoch': loop_res['selected_epoch'],
                    'best_valid_ndcg10': loop_res['best_valid_ndcg10'],
                    'last_valid_ndcg10': loop_res['last_valid_ndcg10'],
                },
                ckpt_path,
            )

            fold_records.append({
                'seed': seed,
                'fold': fold_idx,
                'epoch0_valid_ndcg10': loop_res['history'][0]['valid_macro_ndcg10'],
                'best_epoch': loop_res['best_epoch'],
                'selected_epoch': loop_res['selected_epoch'],
                'best_valid_ndcg10': loop_res['best_valid_ndcg10'],
                'last_valid_ndcg10': loop_res['last_valid_ndcg10'],
                'anchor_scale': float(model.anchor_scale.item()) if residual else None,
                'train_seconds': loop_res['train_seconds'],
            })
            print(
                f'[{name} s{seed} f{fold_idx}/{n_folds}] '
                f'ep0={loop_res["history"][0]["valid_macro_ndcg10"]:.5f} -> '
                f'best={loop_res["best_valid_ndcg10"]:.5f} (ep {loop_res["best_epoch"]}), '
                f'last={loop_res["last_valid_ndcg10"]:.5f} ({loop_res["train_seconds"]:.1f}s)',
                flush=True,
            )
            trained_models.append(model)
            trained_global_stats.append(fit_ds['global_stats'])

    # Finalize OOF scores and compute exact OOF macro nDCG@10 across all train queries
    oof_scores = {}
    for dom in oof_score_sum:
        assert np.all(oof_counts[dom] == len(seeds)), f'{dom}: OOF coverage mismatch'
        oof_scores[dom] = (oof_score_sum[dom] / float(len(seeds))).astype(np.float32)

    oof_macro, oof_per_domain = evaluate_scores_ndcg(oof_scores, full_train_ds)
    oof_t1_vals, oof_t2_vals = [], []
    for b in full_train_ds['bundles']:
        dom = b['domain']
        depths = b['arrays']['depths']
        labels = b['labels']
        ideals = b.get('ideal_dcg10')
        for qi in range(len(labels)):
            sc = ndcg_at_10_from_scores(
                oof_scores[dom][qi], labels[qi],
                ideal_dcg10=(None if ideals is None else float(ideals[qi])),
            )
            if int(depths[qi]) == 0:
                oof_t1_vals.append(sc)
            else:
                oof_t2_vals.append(sc)
    oof_t1_mean = float(np.mean(oof_t1_vals)) if oof_t1_vals else 0.0
    oof_t2_mean = float(np.mean(oof_t2_vals)) if oof_t2_vals else 0.0
    # Also compute epoch-0 (B1) exact macro nDCG@10 on full train for reference
    b1_scores = {b['domain']: b['anchor'] for b in full_train_ds['bundles']}
    b1_macro, _ = evaluate_scores_ndcg(b1_scores, full_train_ds)

    mean_epoch_curve = {
        str(ep): float(np.mean(vals)) for ep, vals in epoch_curve.items() if vals
    }
    best_cv_epoch = max(
        (int(ep) for ep in mean_epoch_curve if int(ep) > 0),
        key=lambda ep: mean_epoch_curve[str(ep)],
        default=epochs,
    )
    fold_selected_vals = [
        r['best_valid_ndcg10'] if select_mode == 'best' else r['last_valid_ndcg10']
        for r in fold_records
    ]

    summary = {
        'name': name,
        'n_folds': n_folds,
        'fold_seed': fold_seed,
        'seeds': list(seeds),
        'ensemble_size': len(trained_models),
        'ensemble_mode': ensemble_mode,
        'select_mode': select_mode,
        'arch': arch,
        'feature_set': feature_set,
        'extra_features': list(extra_features or []),
        'norm': norm,
        'add_gap': add_gap,
        'loss': loss_name,
        'temperature': temperature,
        'lambda_weight': lambda_weight,
        'domain_balance': domain_balance,
        'residual': residual,
        'hard_gate': hard_gate,
        'add_gate_context': add_gate_context,
        'gated_interaction': gated_interaction,
        'vector_gate': vector_gate,
        'mask_cross_history': mask_cross_history,
        'dual_head': dual_head,
        'lr_schedule': lr_schedule,
        'warmup_ratio': warmup_ratio,
        'min_lr_ratio': min_lr_ratio,
        'weight_avg': weight_avg,
        'ema_decay': ema_decay,
        'swa_start_ratio': swa_start_ratio,
        'exact_idcg': exact_idcg_used,
        'b1_train_macro_ndcg10': b1_macro,
        'oof_macro_ndcg10': oof_macro,
        'oof_t1_ndcg10': oof_t1_mean,
        'oof_t2_ndcg10': oof_t2_mean,
        'oof_per_domain': oof_per_domain,
        'fold_mean_ndcg10': float(np.mean(fold_selected_vals)),
        'fold_std_ndcg10': float(np.std(fold_selected_vals)),
        'best_cv_epoch': best_cv_epoch,
        'best_cv_epoch_ndcg10': mean_epoch_curve[str(best_cv_epoch)],
        'last_cv_epoch_ndcg10': mean_epoch_curve[str(epochs)],
        'mean_epoch_curve': mean_epoch_curve,
        'folds': fold_records,
        'total_seconds': time.perf_counter() - total_started,
    }
    C.dump(save_dir / 'cv_summary.json', summary)

    if export_oof:
        oof_method = f'{name}_oof'
        for b in full_train_ds['bundles']:
            dom = b['domain']
            rows = b['rows']
            doc_ids = b['doc_ids']
            cands = b['arrays']['candidates']
            if len(cands[0]) != 100:
                continue
            run = {}
            for qi, row in enumerate(rows):
                docs = [doc_ids[int(di)] for di in cands[qi]]
                run[row['topic']] = C.ranked(oof_scores[dom][qi], docs, depth=len(docs))
            C.write_run(C.run_path(root, dom, 'train', oof_method), run)

    if export_dev:
        if norm == 'global':
            dev_datasets = [
                load_split_dataset(
                    root, domains, 'dev',
                    feature_set=feature_set, norm=norm, add_gap_to_max=add_gap,
                    global_stats=gs,
                    add_gate_context=add_gate_context,
                    extra_features=extra_features,
                )
                for gs in trained_global_stats
            ]
        else:
            dev_ds = load_split_dataset(
                root, domains, 'dev',
                feature_set=feature_set, norm=norm, add_gap_to_max=add_gap,
                add_gate_context=add_gate_context,
                extra_features=extra_features,
            )
            dev_datasets = [dev_ds] * len(trained_models)

        predict_and_export_ensemble(
            models=trained_models,
            datasets=dev_datasets,
            root=root,
            split='dev',
            method_name=name,
            device=device,
            ensemble_mode=ensemble_mode,
            export_gates=(arch == 'gated'),
        )

    idcg_tag = 'exact-IDCG' if exact_idcg_used else 'pool-IDCG'
    print(
        f'[{name}] {n_folds}-fold CV ({len(seeds)} seed(s), {idcg_tag}, {lr_schedule}/{weight_avg}/{select_mode}): '
        f'B1={b1_macro:.5f} -> OOF={oof_macro:.5f} (T1={oof_t1_mean:.5f}, T2+={oof_t2_mean:.5f}, '
        f'fold_mean={summary["fold_mean_ndcg10"]:.5f} ± {summary["fold_std_ndcg10"]:.5f}, '
        f'best_cv_ep={best_cv_epoch}: {summary["best_cv_epoch_ndcg10"]:.5f}, '
        f'last_cv_ep={epochs}: {summary["last_cv_epoch_ndcg10"]:.5f})'
        + (' -> exported dev ensemble' if export_dev else ''),
        flush=True,
    )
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
        sp.add_argument('--lr-schedule', choices=['none', 'cosine'], default='none')
        sp.add_argument('--warmup-ratio', type=float, default=0.1)
        sp.add_argument('--min-lr-ratio', type=float, default=0.01)
        sp.add_argument('--weight-avg', choices=['none', 'ema', 'swa'], default='none')
        sp.add_argument('--ema-decay', type=float, default=0.99)
        sp.add_argument('--swa-start-ratio', type=float, default=0.7)

    def add_model_flags(sp):
        sp.add_argument('--name', required=True, help='Method name (prefix with 03_mlp_ for audit.py invariant check)')
        sp.add_argument('--arch', choices=['mlp', 'gated', 'setrank'], default='mlp')
        sp.add_argument('--feature-set', choices=sorted(FEATURE_SETS.keys()), default='dual')
        sp.add_argument('--extra-features', nargs='+', default=None, help='Sidecar tags under <root>/extra_features/')
        sp.add_argument('--norm', choices=['query', 'global', 'none'], default='query')
        sp.add_argument('--no-gap', action='store_true')
        sp.add_argument('--loss', choices=['listwise', 'pairwise', 'bce', 'lambdarank', 'listwise_lambda'], default='listwise')
        sp.add_argument('--lambda-weight', type=float, default=1.0, help='Weight on LambdaRank term in listwise_lambda')
        sp.add_argument('--domain-balance', action='store_true', help='Weight each query by 1/N_domain for equal 11-domain macro balance')
        sp.add_argument('--no-residual', action='store_true')
        sp.add_argument('--hard-gate', action='store_true')
        sp.add_argument('--gate-context', action='store_true')
        sp.add_argument('--gated-interaction', action='store_true', help='Modulate hq*hh interaction by gate (closes ungated bypass)')
        sp.add_argument('--vector-gate', action='store_true', help='Use channel-wise vector gate instead of scalar gate')
        sp.add_argument('--mask-cross-history', action='store_true', help='Zero out history-only x_cross features on T1 (has_history==0)')
        sp.add_argument('--dual-head', action='store_true', help='Separate residual output heads for T1 vs T2+')

    p_train = sub.add_parser('train', help='Train one MLP variant on fit and evaluate on valid')
    add_common(p_train)
    add_model_flags(p_train)
    p_train.add_argument('--select-mode', choices=['best', 'last'], default='best')

    p_ab = sub.add_parser('ablation', help='Run the full controlled ablation suite on valid')
    add_common(p_ab)
    p_ab.add_argument('--only', nargs='+', help='Subset of preset names to run')

    p_refit = sub.add_parser('refit', help='Refit on all official train with fixed epochs and export dev')
    add_common(p_refit)
    add_model_flags(p_refit)
    p_refit.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    p_refit.add_argument('--export-split', choices=['dev', 'train'], default='dev')

    p_cv = sub.add_parser('cv', help='Conversation-level K-fold CV with optional dev ensemble export')
    add_common(p_cv)
    add_model_flags(p_cv)
    p_cv.add_argument('--n-folds', type=int, default=5)
    p_cv.add_argument('--fold-seed', type=int, default=42)
    p_cv.add_argument('--seeds', type=int, nargs='+', default=[42])
    p_cv.add_argument('--select-mode', choices=['best', 'last'], default='best')
    p_cv.add_argument('--ensemble-mode', choices=['zscore', 'raw'], default='zscore')
    p_cv.add_argument('--export-dev', action='store_true')
    p_cv.add_argument('--export-oof', action='store_true')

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
            lr_schedule=args.lr_schedule, warmup_ratio=args.warmup_ratio,
            min_lr_ratio=args.min_lr_ratio, weight_avg=args.weight_avg,
            ema_decay=args.ema_decay, swa_start_ratio=args.swa_start_ratio,
            select_mode=args.select_mode,
            extra_features=args.extra_features,
            gated_interaction=args.gated_interaction,
            vector_gate=args.vector_gate,
            mask_cross_history=args.mask_cross_history,
            dual_head=args.dual_head,
            domain_balance=args.domain_balance,
            lambda_weight=args.lambda_weight,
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
                device_str=args.device, refit=False,
                lr_schedule=args.lr_schedule, warmup_ratio=args.warmup_ratio,
                min_lr_ratio=args.min_lr_ratio, weight_avg=args.weight_avg,
                ema_decay=args.ema_decay, swa_start_ratio=args.swa_start_ratio,
                **cfg,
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
                lr_schedule=args.lr_schedule, warmup_ratio=args.warmup_ratio,
                min_lr_ratio=args.min_lr_ratio, weight_avg=args.weight_avg,
                ema_decay=args.ema_decay, swa_start_ratio=args.swa_start_ratio,
                extra_features=args.extra_features,
                gated_interaction=args.gated_interaction,
                vector_gate=args.vector_gate,
                mask_cross_history=args.mask_cross_history,
                dual_head=args.dual_head,
                domain_balance=args.domain_balance,
                lambda_weight=args.lambda_weight,
            )
    elif args.cmd == 'cv':
        train_cv(
            root=args.root, domains=args.domains, name=args.name,
            arch=args.arch, feature_set=args.feature_set, norm=args.norm,
            add_gap=not args.no_gap, loss_name=args.loss, temperature=args.temperature,
            residual=not args.no_residual, hidden_dims=tuple(args.hidden),
            dropout=args.dropout, lr=args.lr, weight_decay=args.weight_decay,
            batch_size=args.batch_size, epochs=args.epochs, seeds=args.seeds,
            n_folds=args.n_folds, fold_seed=args.fold_seed, device_str=args.device,
            hard_gate=args.hard_gate, add_gate_context=args.gate_context,
            lr_schedule=args.lr_schedule, warmup_ratio=args.warmup_ratio,
            min_lr_ratio=args.min_lr_ratio, weight_avg=args.weight_avg,
            ema_decay=args.ema_decay, swa_start_ratio=args.swa_start_ratio,
            select_mode=args.select_mode, ensemble_mode=args.ensemble_mode,
            export_dev=args.export_dev, export_oof=args.export_oof,
            extra_features=args.extra_features,
            gated_interaction=args.gated_interaction,
            vector_gate=args.vector_gate,
            mask_cross_history=args.mask_cross_history,
            dual_head=args.dual_head,
            domain_balance=args.domain_balance,
            lambda_weight=args.lambda_weight,
        )


if __name__ == '__main__':
    main()
