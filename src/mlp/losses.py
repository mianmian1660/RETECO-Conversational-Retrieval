"""Ranking and classification loss functions for src/mlp/."""

import torch
import torch.nn.functional as F


def _weighted_mean(per_query: torch.Tensor, sample_weights: torch.Tensor = None) -> torch.Tensor:
    if sample_weights is None:
        return per_query.mean()
    w = sample_weights.to(dtype=per_query.dtype, device=per_query.device)
    denom = w.sum().clamp(min=1e-8)
    return (per_query * w).sum() / denom


def listwise_softmax_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 1.0,
    sample_weights: torch.Tensor = None,
) -> torch.Tensor:
    """ListNet / Listwise Softmax Cross-Entropy over all candidates of each query.

    Args:
        scores: (B, K) predicted relevance scores.
        labels: (B, K) non-negative relevance labels (>= 0).
        temperature: softmax temperature (> 0).
        sample_weights: optional (B,) per-query weights (e.g. domain balancing).

    Queries with zero positive candidates in top-K are masked out cleanly.
    """
    pos_sum = labels.sum(dim=1)
    valid = pos_sum > 0
    if not torch.any(valid):
        return scores.sum() * 0.0

    valid_scores = scores[valid] / temperature
    valid_labels = labels[valid]
    target_probs = valid_labels / pos_sum[valid].unsqueeze(1)
    log_probs = F.log_softmax(valid_scores, dim=1)
    per_q = -(target_probs * log_probs).sum(dim=1)
    w = None if sample_weights is None else sample_weights[valid]
    return _weighted_mean(per_q, w)


def pairwise_ranknet_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    sample_weights: torch.Tensor = None,
) -> torch.Tensor:
    """Within-query Pairwise RankNet loss over all (pos, neg) pairs."""
    diff_labels = labels.unsqueeze(2) - labels.unsqueeze(1)  # (B, K, K)
    pair_mask = diff_labels > 0
    if not torch.any(pair_mask):
        return scores.sum() * 0.0

    diff_scores = scores.unsqueeze(2) - scores.unsqueeze(1)
    losses = F.softplus(-diff_scores) * pair_mask
    per_query_count = pair_mask.sum(dim=(1, 2))
    valid = per_query_count > 0
    per_q = losses.sum(dim=(1, 2))[valid] / per_query_count[valid].float()
    w = None if sample_weights is None else sample_weights[valid]
    return _weighted_mean(per_q, w)


def lambdarank_ndcg10_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    sigma: float = 1.0,
    ideal_dcg10: torch.Tensor = None,
    sample_weights: torch.Tensor = None,
    tail_discount_scale: float = 0.05,
) -> torch.Tensor:
    """Top-10 focused LambdaRank loss weighted by linear-gain |Delta nDCG@10|.

    Matches RETECO's linear-gain nDCG@10 metric: swapping a positive and negative
    candidate receives weight proportional to |gain_i - gain_j| * |D(r_i) - D(r_j)| / IDCG@10,
    where D(r) = 1/log2(r+2) for r < 10 and a small smooth tail for r >= 10.
    """
    diff_labels = labels.unsqueeze(2) - labels.unsqueeze(1)  # (B, K, K)
    pair_mask = diff_labels > 0
    if not torch.any(pair_mask):
        return scores.sum() * 0.0

    b_size, k_size = scores.shape
    device = scores.device
    dtype = scores.dtype

    with torch.no_grad():
        order = torch.argsort(scores.detach(), dim=1, descending=True)
        ranks = torch.empty_like(order)
        arange_k = torch.arange(k_size, device=device).unsqueeze(0).expand(b_size, k_size)
        ranks.scatter_(1, order, arange_k)

        base_disc = 1.0 / torch.log2(ranks.to(dtype=dtype) + 2.0)
        disc = torch.where(ranks < 10, base_disc, base_disc * tail_discount_scale)

        if ideal_dcg10 is not None:
            idcg = ideal_dcg10.to(dtype=dtype, device=device).clamp(min=1e-8)
        else:
            top_rels = torch.sort(labels.clamp(min=0.0), dim=1, descending=True).values[:, :min(10, k_size)]
            top_disc = 1.0 / torch.log2(torch.arange(2, top_rels.shape[1] + 2, device=device, dtype=dtype))
            idcg = (top_rels * top_disc.unsqueeze(0)).sum(dim=1).clamp(min=1e-8)

        delta_disc = torch.abs(disc.unsqueeze(2) - disc.unsqueeze(1))  # (B, K, K)
        delta_ndcg = (diff_labels.clamp(min=0.0) * delta_disc) / idcg.view(b_size, 1, 1)

    diff_scores = scores.unsqueeze(2) - scores.unsqueeze(1)
    pair_loss = F.softplus(-sigma * diff_scores) * delta_ndcg * pair_mask
    valid = pair_mask.any(dim=(1, 2))
    per_q = pair_loss.sum(dim=(1, 2))[valid]
    w = None if sample_weights is None else sample_weights[valid]
    return _weighted_mean(per_q, w)


def pointwise_bce_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    pos_weight: float = None,
    sample_weights: torch.Tensor = None,
) -> torch.Tensor:
    """Standard Pointwise BCEWithLogitsLoss (for ablation against Listwise)."""
    binary = (labels > 0).float()
    if pos_weight is None:
        pos = binary.sum().clamp(min=1.0)
        neg = (binary.numel() - pos).clamp(min=1.0)
        pw = neg / pos
    else:
        pw = torch.tensor(pos_weight, dtype=scores.dtype, device=scores.device)
    elem = F.binary_cross_entropy_with_logits(scores, binary, pos_weight=pw, reduction='none')
    per_q = elem.mean(dim=1)
    return _weighted_mean(per_q, sample_weights)


def compute_loss(
    loss_name: str,
    scores: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 1.0,
    ideal_dcg10: torch.Tensor = None,
    sample_weights: torch.Tensor = None,
    lambda_weight: float = 1.0,
) -> torch.Tensor:
    if loss_name == 'listwise':
        return listwise_softmax_loss(scores, labels, temperature=temperature, sample_weights=sample_weights)
    if loss_name == 'pairwise':
        return pairwise_ranknet_loss(scores, labels, sample_weights=sample_weights)
    if loss_name == 'bce':
        return pointwise_bce_loss(scores, labels, sample_weights=sample_weights)
    if loss_name == 'lambdarank':
        return lambdarank_ndcg10_loss(
            scores, labels, ideal_dcg10=ideal_dcg10, sample_weights=sample_weights,
        )
    if loss_name == 'listwise_lambda':
        lw = listwise_softmax_loss(scores, labels, temperature=temperature, sample_weights=sample_weights)
        lr = lambdarank_ndcg10_loss(
            scores, labels, ideal_dcg10=ideal_dcg10, sample_weights=sample_weights,
        )
        return lw + lambda_weight * lr
    raise ValueError(f'Unknown loss: {loss_name}')
