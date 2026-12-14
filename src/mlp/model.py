"""Residual & History-Gated MLP architectures for multi-turn conversational reranking."""

import math
import torch
from torch import nn
import torch.nn.functional as F


class ResidualMLP(nn.Module):
    """MLP reranker with optional zero-initialized BM25 residual anchor.

    When residual=True:
        final_score = anchor_scale * anchor + delta(x)
    and the final linear layer of delta(x) is initialized to exact zeros so that
    at step 0 the model reproduces the exact BM25 ranking without degradation.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple = (64, 32),
        dropout: float = 0.1,
        residual: bool = True,
        learn_anchor_scale: bool = True,
        init_anchor_scale: float = 1.0,
    ):
        super().__init__()
        self.residual = residual
        self.learn_anchor_scale = learn_anchor_scale

        layers = []
        in_d = input_dim
        for h_d in hidden_dims:
            layers.append(nn.Linear(in_d, h_d))
            layers.append(nn.LayerNorm(h_d))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_d = h_d
        self.backbone = nn.Sequential(*layers)
        self.out = nn.Linear(in_d, 1)

        if residual:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
            raw_init = math.log(math.expm1(max(init_anchor_scale, 1e-4)))
            if learn_anchor_scale:
                self.raw_anchor_scale = nn.Parameter(torch.tensor(raw_init, dtype=torch.float32))
            else:
                self.register_buffer('raw_anchor_scale', torch.tensor(raw_init, dtype=torch.float32))

    @property
    def anchor_scale(self) -> torch.Tensor:
        return F.softplus(self.raw_anchor_scale)

    def forward(self, x: torch.Tensor, anchor: torch.Tensor = None) -> torch.Tensor:
        delta = self.out(self.backbone(x)).squeeze(-1)
        if self.residual:
            assert anchor is not None, 'ResidualMLP with residual=True requires BM25 anchor'
            return self.anchor_scale * anchor + delta
        return delta


class GatedDualMLP(nn.Module):
    """History-aware Dual-Branch MLP with context-driven history gate and BM25 residual anchor.

    Branches:
      - q_branch: encodes current-query matching features x_q -> h_q
      - h_branch: encodes conversation-history matching features x_h -> h_h
      - gate_net: encodes turn-level context x_ctx (depth, query length, pronoun, q-h overlap)
                  -> scalar gate g in (0, 1) controlling history contribution
      - fuse_net: combines [h_q, g * h_h, h_q * h_h, x_cross] -> residual delta
    """

    def __init__(
        self,
        slices: dict,
        branch_dim: int = 32,
        fuse_dim: int = 32,
        dropout: float = 0.1,
        residual: bool = True,
        learn_anchor_scale: bool = True,
        init_anchor_scale: float = 1.0,
        hard_gate: bool = False,
    ):
        super().__init__()
        self.q_idx = list(slices['q'])
        self.h_idx = list(slices['h'])
        self.ctx_idx = list(slices['ctx'])
        self.cross_idx = list(slices['cross'])
        self.has_history_idx = slices.get('has_history')
        self.hard_gate = hard_gate
        assert self.q_idx and self.h_idx, 'GatedDualMLP requires both current (q) and history (h) features'
        if hard_gate:
            assert self.has_history_idx is not None, 'hard_gate=True requires has_history or depth_norm in features'

        self.residual = residual
        self.q_branch = nn.Sequential(
            nn.Linear(len(self.q_idx), branch_dim),
            nn.LayerNorm(branch_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.h_branch = nn.Sequential(
            nn.Linear(len(self.h_idx), branch_dim),
            nn.LayerNorm(branch_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        ctx_in = max(len(self.ctx_idx), 1)
        self.gate_net = nn.Sequential(
            nn.Linear(ctx_in, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

        fuse_in = branch_dim * 3 + len(self.cross_idx)
        self.fuse_hidden = nn.Sequential(
            nn.Linear(fuse_in, fuse_dim),
            nn.LayerNorm(fuse_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.out = nn.Linear(fuse_dim, 1)

        if residual:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
            raw_init = math.log(math.expm1(max(init_anchor_scale, 1e-4)))
            if learn_anchor_scale:
                self.raw_anchor_scale = nn.Parameter(torch.tensor(raw_init, dtype=torch.float32))
            else:
                self.register_buffer('raw_anchor_scale', torch.tensor(raw_init, dtype=torch.float32))

    @property
    def anchor_scale(self) -> torch.Tensor:
        return F.softplus(self.raw_anchor_scale)

    def forward_with_gate(self, x: torch.Tensor, anchor: torch.Tensor = None):
        xq = x[..., self.q_idx]
        xh = x[..., self.h_idx]
        hq = self.q_branch(xq)
        hh = self.h_branch(xh)

        if self.ctx_idx:
            xctx = x[..., self.ctx_idx]
            gate = torch.sigmoid(self.gate_net(xctx))  # (..., 1)
        else:
            gate = torch.full((*x.shape[:-1], 1), 0.5, dtype=x.dtype, device=x.device)

        if self.hard_gate:
            hist_mask = (x[..., self.has_history_idx:self.has_history_idx + 1] > 0.0).to(x.dtype)
            gate = gate * hist_mask
            interaction = (hq * hh) * hist_mask
        else:
            interaction = hq * hh

        parts = [hq, gate * hh, interaction]
        if self.cross_idx:
            parts.append(x[..., self.cross_idx])
        delta = self.out(self.fuse_hidden(torch.cat(parts, dim=-1))).squeeze(-1)

        if self.residual:
            assert anchor is not None, 'GatedDualMLP with residual=True requires BM25 anchor'
            scores = self.anchor_scale * anchor + delta
        else:
            scores = delta
        return scores, gate.squeeze(-1)

    def forward(self, x: torch.Tensor, anchor: torch.Tensor = None) -> torch.Tensor:
        scores, _ = self.forward_with_gate(x, anchor)
        return scores


def build_model(
    arch: str,
    input_dim: int,
    slices: dict = None,
    hidden_dims: tuple = (64, 32),
    dropout: float = 0.1,
    residual: bool = True,
    learn_anchor_scale: bool = True,
    hard_gate: bool = False,
) -> nn.Module:
    if arch == 'mlp':
        return ResidualMLP(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
            residual=residual,
            learn_anchor_scale=learn_anchor_scale,
        )
    if arch == 'gated':
        assert slices is not None, 'GatedDualMLP requires branch slices'
        return GatedDualMLP(
            slices=slices,
            branch_dim=hidden_dims[0] if hidden_dims else 32,
            fuse_dim=hidden_dims[-1] if hidden_dims else 32,
            dropout=dropout,
            residual=residual,
            learn_anchor_scale=learn_anchor_scale,
            hard_gate=hard_gate,
        )
    raise ValueError(f'Unknown arch: {arch}')
