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
        gated_interaction: bool = False,
        vector_gate: bool = False,
        mask_cross_history: bool = False,
        dual_head: bool = False,
    ):
        super().__init__()
        self.q_idx = list(slices['q'])
        self.h_idx = list(slices['h'])
        self.ctx_idx = list(slices['ctx'])
        self.cross_idx = list(slices['cross'])
        self.has_history_idx = slices.get('has_history')
        self.hard_gate = hard_gate
        self.gated_interaction = gated_interaction
        self.vector_gate = vector_gate
        self.mask_cross_history = mask_cross_history
        self.dual_head = dual_head
        assert self.q_idx and self.h_idx, 'GatedDualMLP requires both current (q) and history (h) features'
        if hard_gate or mask_cross_history or dual_head:
            assert self.has_history_idx is not None, (
                'hard_gate/mask_cross_history/dual_head requires has_history or depth_norm in features'
            )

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
        gate_out = branch_dim if vector_gate else 1
        self.gate_net = nn.Sequential(
            nn.Linear(ctx_in, 16),
            nn.ReLU(),
            nn.Linear(16, gate_out),
        )

        cross_hist_mask = torch.zeros(len(self.cross_idx), dtype=torch.float32)
        for loc in slices.get('cross_hist_local', []):
            if 0 <= int(loc) < len(self.cross_idx):
                cross_hist_mask[int(loc)] = 1.0
        self.register_buffer('cross_hist_mask', cross_hist_mask)

        fuse_in = branch_dim * 3 + len(self.cross_idx)
        self.fuse_hidden = nn.Sequential(
            nn.Linear(fuse_in, fuse_dim),
            nn.LayerNorm(fuse_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.out = nn.Linear(fuse_dim, 1)
        self.out_t1 = nn.Linear(fuse_dim, 1) if dual_head else None

        if residual:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
            if self.out_t1 is not None:
                nn.init.zeros_(self.out_t1.weight)
                nn.init.zeros_(self.out_t1.bias)
            raw_init = math.log(math.expm1(max(init_anchor_scale, 1e-4)))
            if learn_anchor_scale:
                self.raw_anchor_scale = nn.Parameter(torch.tensor(raw_init, dtype=torch.float32))
                if dual_head:
                    self.raw_anchor_scale_t1 = nn.Parameter(torch.tensor(raw_init, dtype=torch.float32))
                else:
                    self.raw_anchor_scale_t1 = None
            else:
                self.register_buffer('raw_anchor_scale', torch.tensor(raw_init, dtype=torch.float32))
                if dual_head:
                    self.register_buffer('raw_anchor_scale_t1', torch.tensor(raw_init, dtype=torch.float32))
                else:
                    self.raw_anchor_scale_t1 = None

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
            gate = torch.sigmoid(self.gate_net(xctx))  # (..., 1) or (..., branch_dim)
        else:
            gate_dim = hq.shape[-1] if self.vector_gate else 1
            gate = torch.full((*x.shape[:-1], gate_dim), 0.5, dtype=x.dtype, device=x.device)

        hist_mask = None
        if self.hard_gate or self.mask_cross_history or self.dual_head:
            hist_mask = (x[..., self.has_history_idx:self.has_history_idx + 1] > 0.0).to(x.dtype)

        if self.hard_gate:
            gate = gate * hist_mask

        gated_hh = gate * hh
        if self.gated_interaction:
            interaction = hq * gated_hh
        elif self.hard_gate:
            interaction = (hq * hh) * hist_mask
        else:
            interaction = hq * hh

        parts = [hq, gated_hh, interaction]
        if self.cross_idx:
            xcross = x[..., self.cross_idx]
            if self.mask_cross_history and hist_mask is not None and self.cross_hist_mask.numel() > 0:
                keep = 1.0 - self.cross_hist_mask.to(dtype=x.dtype) * (1.0 - hist_mask)
                xcross = xcross * keep
            parts.append(xcross)

        fused = self.fuse_hidden(torch.cat(parts, dim=-1))
        if self.dual_head and self.out_t1 is not None:
            hm = hist_mask.squeeze(-1)
            delta = hm * self.out(fused).squeeze(-1) + (1.0 - hm) * self.out_t1(fused).squeeze(-1)
        else:
            delta = self.out(fused).squeeze(-1)

        if self.residual:
            assert anchor is not None, 'GatedDualMLP with residual=True requires BM25 anchor'
            if self.dual_head and self.raw_anchor_scale_t1 is not None:
                hm = hist_mask.squeeze(-1)
                scale = hm * self.anchor_scale + (1.0 - hm) * F.softplus(self.raw_anchor_scale_t1)
                scores = scale * anchor + delta
            else:
                scores = self.anchor_scale * anchor + delta
        else:
            scores = delta
        gate_summary = gate.mean(dim=-1) if self.vector_gate else gate.squeeze(-1)
        return scores, gate_summary

    def forward(self, x: torch.Tensor, anchor: torch.Tensor = None) -> torch.Tensor:
        scores, _ = self.forward_with_gate(x, anchor)
        return scores


class SetRankMLP(nn.Module):
    """Listwise Cross-Candidate Self-Attention Reranker (SetRank) over all K candidates.

    Unlike pointwise MLPs/GBDTs that score each candidate independently, SetRank applies
    pre-norm Multi-Head Self-Attention across the K=100 candidate list so every document
    directly compares itself against competing candidates in the same query.
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.25,
        residual: bool = False,
        learn_anchor_scale: bool = True,
    ):
        super().__init__()
        self.residual = residual
        self.d_model = int(d_model)
        eff_heads = max(1, min(int(n_heads), self.d_model))
        while self.d_model % eff_heads != 0 and eff_heads > 1:
            eff_heads -= 1

        self.in_proj = nn.Sequential(
            nn.Linear(input_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=eff_heads,
            dim_feedforward=self.d_model * 2,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=max(1, int(n_layers)),
            enable_nested_tensor=False,
        )
        self.out_norm = nn.LayerNorm(self.d_model)
        self.out_head = nn.Linear(self.d_model, 1)

        if residual:
            nn.init.zeros_(self.out_head.weight)
            nn.init.zeros_(self.out_head.bias)
            if learn_anchor_scale:
                self.raw_anchor_scale = nn.Parameter(torch.tensor(0.54132485))
            else:
                self.register_buffer('raw_anchor_scale', torch.tensor(0.54132485))
            self.learn_anchor_scale = learn_anchor_scale
        else:
            self.raw_anchor_scale = None
            self.learn_anchor_scale = False

    @property
    def anchor_scale(self) -> torch.Tensor:
        if not self.residual:
            return torch.tensor(0.0)
        return F.softplus(self.raw_anchor_scale) if self.learn_anchor_scale else torch.ones_like(self.raw_anchor_scale)

    def forward(self, x: torch.Tensor, anchor: torch.Tensor = None) -> torch.Tensor:
        h = self.in_proj(x)  # (B, K, d_model)
        h = self.encoder(h)  # (B, K, d_model)
        delta = self.out_head(self.out_norm(h)).squeeze(-1)  # (B, K)
        if self.residual:
            assert anchor is not None, 'SetRankMLP with residual=True requires anchor'
            return self.anchor_scale * anchor + delta
        return delta


def build_model(
    arch: str,
    input_dim: int,
    slices: dict = None,
    hidden_dims: tuple = (64, 32),
    dropout: float = 0.1,
    residual: bool = True,
    learn_anchor_scale: bool = True,
    hard_gate: bool = False,
    gated_interaction: bool = False,
    vector_gate: bool = False,
    mask_cross_history: bool = False,
    dual_head: bool = False,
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
            gated_interaction=gated_interaction,
            vector_gate=vector_gate,
            mask_cross_history=mask_cross_history,
            dual_head=dual_head,
        )
    if arch == 'setrank':
        d_model = hidden_dims[0] if hidden_dims else 64
        n_layers = len(hidden_dims) if hidden_dims else 2
        return SetRankMLP(
            input_dim=input_dim,
            d_model=d_model,
            n_heads=4,
            n_layers=n_layers,
            dropout=dropout,
            residual=residual,
            learn_anchor_scale=learn_anchor_scale,
        )
    raise ValueError(f'Unknown arch: {arch}')
