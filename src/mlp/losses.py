"""Ranking and classification loss functions for src/mlp/."""

import torch
import torch.nn.functional as F


def listwise_softmax_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """ListNet / Listwise Softmax Cross-Entropy over all candidates of each query.

    Args:
        scores: (B, K) predicted relevance scores.
        labels: (B, K) non-negative relevance labels (>= 0).
        temperature: softmax temperature (> 0).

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
    return -(target_probs * log_probs).sum(dim=1).mean()


def pairwise_ranknet_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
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
    return (losses.sum(dim=(1, 2))[valid] / per_query_count[valid].float()).mean()


def pointwise_bce_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    pos_weight: float = None,
) -> torch.Tensor:
    """Standard Pointwise BCEWithLogitsLoss (for ablation against Listwise)."""
    binary = (labels > 0).float()
    if pos_weight is None:
        pos = binary.sum().clamp(min=1.0)
        neg = (binary.numel() - pos).clamp(min=1.0)
        pw = neg / pos
    else:
        pw = torch.tensor(pos_weight, dtype=scores.dtype, device=scores.device)
    return F.binary_cross_entropy_with_logits(scores, binary, pos_weight=pw)


def compute_loss(
    loss_name: str,
    scores: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    if loss_name == 'listwise':
        return listwise_softmax_loss(scores, labels, temperature=temperature)
    if loss_name == 'pairwise':
        return pairwise_ranknet_loss(scores, labels)
    if loss_name == 'bce':
        return pointwise_bce_loss(scores, labels)
    raise ValueError(f'Unknown loss: {loss_name}')
