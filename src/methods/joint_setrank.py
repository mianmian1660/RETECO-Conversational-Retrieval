"""多源证据融合与历史感知重排：150 篇全候选 SetRank 模型、列表损失与动态残差。

做什么：
- 实现 SetRankMLP（Pre-Norm Transformer 编码器，默认 128 维 / 4 头 / 2 层 / Dropout 0.15）；
- 查询内标准化与缺失掩码输入（不按 100 篇截断，训练/预测内部始终保留 150 篇）；
- 方法 1/2：固定完整历史 BM25 z 分残差锚点；方法 3+：查询级门控对 4 个 z 分源
  做 softmax 加权动态锚点；方法 4+：sigmoid 门控缩放历史记忆特征列；
- 列表损失：普通列表交叉熵与完整 IDCG 加权列表损失（nDCG 增益学习）；
- 确定性训练循环（AdamW、固定 20 轮取末轮）、checkpoint 保存/恢复与推理。

输入输出：
- 输入为 `joint_features.load_method_features` 组装的 bundle（纯特征与无标签数组）；
- 输出为分数矩阵 (N, 150) 与本地 checkpoint；训练损失只在此处读取 bundle 中的 y/R/H。

关键约束：
- 禁止任何商业 API、在线推理或云端特征；
- R/H/D 只存在于训练损失和评测，绝不写入特征或推理输出；
- H=0 的轮次不产生列表梯度但保留在评测分母；R=0 必须报错供审计。
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.joint import (atomic_json, config, fingerprint, idcg10,
                          inverse_domain_turn_weights)

try:  # 本机无 torch 时仍允许导入纯 numpy 预处理/测试；真实训练需要服务器环境。
    import torch
    from torch import nn
    import torch.nn.functional as F
except Exception:  # pragma: no cover - 取决于运行环境
    torch = None
    nn = None
    F = None

_NNModule = nn.Module if nn is not None else object

SCHEMA_MODEL = 'joint-setrank-v1'
SCHEMA_CHECKPOINT = 'joint-setrank-checkpoint-v1'

ADAPTIVE_METHODS = ('adaptive_prior', 'history_evidence', 'ndcg_gain', 'joint_rerank')
HISTORY_GATE_METHODS = ('history_evidence', 'ndcg_gain', 'joint_rerank')
NDCG_LOSS_METHODS = ('ndcg_gain', 'joint_rerank')
TURN_LEVEL_COLUMNS = ('depth_norm', 'query_len_log', 'has_pronoun')

LOSS_MODES = ('ce', 'ndcg_gain', 'discount_pair', 'first_hit')
NEW_LOSS_MODES = ('discount_pair', 'first_hit')
# 两个新损失每轮 = base * L0 + aux * 辅助项；默认固定为 0.7 / 0.3。
DEFAULT_LOSS_WEIGHTS = {'base': 0.7, 'aux': 0.3}

# 动态锚点门控输入只允许来自查询级无监督上下文，且不越出计划规定类别：
# 是否首轮、历史长度、原始检索分差、各路前十重合度。
ANCHOR_GATE_COLUMN_PREFERENCES = (
    'is_first_turn',
    'has_history',
    'history_len_log',
    'bge_full_gap_top1_top2',
    'rrf_gap_top1_top2',
    'bm25_b1_gap_top1_top10',
    'top10_overlap_bge_full_rrf',
    'top10_overlap_bge_full_bm25_b1',
    'top10_overlap_rrf_bm25_b1',
)
HISTORY_GATE_COLUMN_PREFERENCES = (
    'has_history',
    'qh_entity_overlap',
    'hist_ans_present',
    'top10_overlap_bge_curr_full',
    'prev_top5_overlap_bge_lighton',
)


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError('需要安装 torch 才能运行 SetRank 训练/推理')


def _validate_loss_mode(loss_mode: str) -> str:
    mode = str(loss_mode)
    if mode not in LOSS_MODES:
        raise ValueError(f'未知列表损失模式: {loss_mode}')
    return mode


def normalize_loss_weights(loss_weights: Mapping[str, Any] | None = None) -> dict:
    """规范化新损失的 base/aux 权重；默认固定 0.7/0.3，可显式覆盖。"""
    weights = dict(DEFAULT_LOSS_WEIGHTS)
    if loss_weights is not None:
        if not isinstance(loss_weights, Mapping):
            raise ValueError('loss_weights 必须为映射')
        unknown = set(loss_weights) - set(DEFAULT_LOSS_WEIGHTS)
        if unknown:
            raise ValueError(f'loss_weights 含未知键: {sorted(unknown)}')
        for key, value in loss_weights.items():
            try:
                fval = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f'loss_weights[{key}] 非数值: {value!r}') from exc
            if not math.isfinite(fval) or fval < 0:
                raise ValueError(f'loss_weights[{key}] 必须为有限非负数: {value!r}')
            weights[key] = fval
    if weights['base'] + weights['aux'] <= 0:
        raise ValueError('loss_weights 的 base 与 aux 之和必须大于 0')
    return {'base': float(weights['base']), 'aux': float(weights['aux'])}


def loss_target_function(loss_mode: str, loss_weights: Mapping[str, Any] | None = None) -> str:
    """返回记录到训练日志/checkpoint 的目标函数字符串。"""
    mode = _validate_loss_mode(loss_mode)
    if mode == 'ce':
        return 'listwise_ce'
    if mode == 'ndcg_gain':
        return 'idcg_weighted_listwise'
    w = normalize_loss_weights(loss_weights)
    base = f"{w['base']:.6g}"
    aux = f"{w['aux']:.6g}"
    if mode == 'discount_pair':
        return f'{base}*idcg_weighted_listwise+{aux}*discount_weighted_pairwise_softplus'
    return f'{base}*idcg_weighted_listwise+{aux}*first_hit_logsumexp'


def stable_ranks_desc_np(scores: Any) -> np.ndarray:
    """纯 numpy 参照：按分数稳定降序求 1-based 名次，同分按候选序。"""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f'scores 必须为 (B,K)，收到 {arr.shape}')
    order = np.argsort(-arr, axis=1, kind='stable')
    return (np.argsort(order, axis=1, kind='stable') + 1).astype(np.int64)


def discount_by_rank_np(ranks: Any) -> np.ndarray:
    """d(r)=1/log2(r+1) 当 r<=10，否则 0。"""
    rr = np.asarray(ranks, dtype=np.int64)
    out = np.zeros(rr.shape, dtype=np.float64)
    mask = (rr >= 1) & (rr <= 10)
    if mask.any():
        out[mask] = 1.0 / np.log2(rr[mask].astype(np.float64) + 1.0)
    return out


def discount_pair_weight_matrix_np(scores: Any, y: Any, R: Any) -> np.ndarray:
    """纯 numpy 参照：返回 (B,K,K) 权重 w_ij=|d(r_i)-d(r_j)|/D(R)，i 正例 j 非正例。"""
    s = np.asarray(scores, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    rr = np.asarray(R, dtype=np.int64)
    if s.ndim != 2 or yy.shape != s.shape or rr.shape != (s.shape[0],):
        raise ValueError('scores/y/R 形状不一致')
    if np.any(rr <= 0):
        raise ValueError('R=0 审计失败')
    ranks = stable_ranks_desc_np(s)
    discounts = discount_by_rank_np(ranks)  # (B,K)
    D = np.asarray(idcg10(rr), dtype=np.float64)
    pos = (yy > 0).astype(np.float64)
    nonpos = (yy == 0).astype(np.float64)
    diff = np.abs(discounts[:, :, None] - discounts[:, None, :])
    mask = pos[:, :, None] * nonpos[:, None, :]
    return diff * mask / D[:, None, None]


def discount_pair_aux_np(scores: Any, y: Any, R: Any) -> np.ndarray:
    """纯 numpy 参照：折扣加权成对辅助项，H=0 行返回 0。"""
    s = np.asarray(scores, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    weights = discount_pair_weight_matrix_np(s, yy, R)
    gaps = s[:, None, :] - s[:, :, None]  # [b,i,j] = s_j - s_i
    softplus_gaps = np.log1p(np.exp(-np.abs(gaps))) + np.maximum(gaps, 0.0)
    num = (weights * softplus_gaps).sum(axis=(1, 2))
    denom = np.maximum(1.0, weights.sum(axis=(1, 2)))
    H = yy.sum(axis=1)
    return np.where(H > 0, num / denom, 0.0)


def first_hit_aux_np(scores: Any, y: Any) -> np.ndarray:
    """纯 numpy 参照：logsumexp(全部) - logsumexp(正例)，H=0 行返回 0。"""
    s = np.asarray(scores, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    if s.ndim != 2 or yy.shape != s.shape:
        raise ValueError('scores/y 形状不一致')
    H = yy.sum(axis=1)
    out = np.zeros(s.shape[0], dtype=np.float64)
    valid = H > 0
    if not bool(valid.any()):
        return out
    sv = s[valid]

    def _lse(x: np.ndarray) -> np.ndarray:
        m = np.max(x, axis=1, keepdims=True)
        return m[:, 0] + np.log(np.exp(x - m).sum(axis=1))

    lse_all = _lse(sv)
    masked = np.where(yy[valid] > 0, sv, -np.inf)
    lse_pos = _lse(masked)
    out[valid] = lse_all - lse_pos
    return out


def method_architecture(method_id: str, cfg: Mapping[str, Any] | None = None) -> dict:
    """返回方法对应的架构开关与损失模式（不随种子变化）。"""
    cfg = cfg or config()
    ids = {m['id'] for m in cfg.get('methods', [])}
    if ids and method_id not in ids:
        raise ValueError(f'未知方法: {method_id}')
    return {
        'dynamic_anchor': method_id in ADAPTIVE_METHODS,
        'history_gate': method_id in HISTORY_GATE_METHODS,
        'loss_mode': 'ndcg_gain' if method_id in NDCG_LOSS_METHODS else 'ce',
    }


def _query_norm_valid(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """对 (N, K) 单列在每轮有效候选内做 z-score；零方差或全缺失时返回 0。

    values 中的无效位置（valid=False）会先置 0，输出无效位置保持 0。
    """
    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    out = np.zeros_like(values, dtype=np.float32)
    n = values.shape[0]
    for i in range(n):
        m = valid[i]
        if not m.any():
            continue
        v = values[i, m]
        mean = float(v.mean())
        std = float(v.std())
        if std < 1e-6:
            out[i, m] = 0.0
        else:
            out[i, m] = ((v - mean) / std).astype(np.float32)
    return out


def prepare_inputs(bundle: Mapping[str, Any], method_id: str,
                   cfg: Mapping[str, Any] | None = None,
                   loss_mode: str | None = None,
                   loss_weights: Mapping[str, Any] | None = None) -> dict:
    """把特征/上下文/锚点 bundle 预处理为模型输入（纯 numpy，无标签依赖）。

    bundle 必要键：
      features (N,K,F), mask (N,K,F) bool 或 None, columns list[str]；
      方法 3+ 需要 context (N,G), context_mask (N,G), context_columns；
      方法 4+ 需要 history_gate (N,Gh), history_gate_mask (N,Gh),
      history_gate_columns, memory_columns；所有方法需要 anchor_sources (N,K,4)
      与 anchor_mask (N,K,4)。

    规则：
    - 特征非 turn-level 列在每轮有效候选内 z-score；turn-level 常量列保持原值；
    - 无效位置（mask False 或 NaN）填 0，并在末尾为每一列附加 1=有效 的掩码通道；
    - 若 mask 标 True 但数值非有限，直接报错，禁止静默补零掩盖损坏数据；
    - 锚点 4 个源各自在轮内有效候选做 z-score；历史门控在查询内标准化之后缩放
      memory_columns 对应列（写入 arch meta）。
    """
    _require_torch()
    cfg = cfg or config()
    arch = method_architecture(method_id, cfg)
    actual_loss_mode = _validate_loss_mode(
        loss_mode if loss_mode is not None else arch['loss_mode'])
    normalized_weights = (normalize_loss_weights(loss_weights)
                          if actual_loss_mode in NEW_LOSS_MODES else None)
    columns = [str(c) for c in bundle['columns']]
    features = np.asarray(bundle['features'], dtype=np.float32)
    if features.ndim != 3:
        raise ValueError(f'features 必须为 (N,K,F)，收到 {features.shape}')
    n, k, f_dim = features.shape
    if len(columns) != f_dim:
        raise ValueError(f'columns 数 {len(columns)} != 特征维 {f_dim}')

    finite = np.isfinite(features)
    if np.isinf(features).any():
        raise ValueError('特征矩阵包含 inf，拒绝继续')
    raw_mask = bundle.get('mask')
    if raw_mask is None:
        mask = finite
    else:
        mask = np.asarray(raw_mask, dtype=bool)
        if mask.shape != features.shape:
            raise ValueError(f'mask 形状 {mask.shape} != features {features.shape}')
        bad = mask & ~finite
        if bad.any():
            raise ValueError(f'缺口掩码标记有效但数值非有限: {int(bad.sum())} 处')

    norm = np.zeros_like(features, dtype=np.float32)
    turn_level_columns = [c for c in TURN_LEVEL_COLUMNS if c in columns]
    turn_set = set(turn_level_columns)
    for j, name in enumerate(columns):
        x = features[:, :, j]
        m = mask[:, :, j]
        if name in turn_set:
            filled = np.where(m, x, 0.0).astype(np.float32)
            norm[:, :, j] = filled
        else:
            norm[:, :, j] = _query_norm_valid(x, m)
    # 每列附加 1=有效掩码通道（特征列在前，掩码通道在后）
    x_in = np.concatenate([norm, mask.astype(np.float32)], axis=-1).astype(np.float32)
    if not np.isfinite(x_in).all():
        raise ValueError('预处理后特征仍含非有限值')

    # 锚点 4 源查询内 z 分
    anchors = np.asarray(bundle['anchor_sources'], dtype=np.float32)
    if anchors.ndim != 3 or anchors.shape[:2] != (n, k) or anchors.shape[2] != 4:
        raise ValueError(f'anchor_sources 形状错误: {anchors.shape}')
    amask = bundle.get('anchor_mask')
    if amask is None:
        # 未显式给掩码时逐源判断非有限
        amask = np.isfinite(anchors).copy()
    else:
        amask = np.asarray(amask, dtype=bool)
        if amask.shape != anchors.shape:
            raise ValueError(f'anchor_mask 形状 {amask.shape} != anchor_sources {anchors.shape}')
    if np.isinf(anchors).any():
        raise ValueError('anchor_sources 包含 inf')
    bad_a = amask & ~np.isfinite(anchors)
    if bad_a.any():
        raise ValueError('anchor_mask 标记有效但锚点非有限')
    anchors_norm = np.zeros_like(anchors, dtype=np.float32)
    for s in range(4):
        anchors_norm[:, :, s] = _query_norm_valid(anchors[:, :, s], amask[:, :, s])

    # 锚点门控上下文（方法 3+）
    anchor_gate_columns: list[str] = []
    anchor_gate_ctx = np.zeros((n, 0), dtype=np.float32)
    if arch['dynamic_anchor']:
        ctx_columns = [str(c) for c in bundle.get('context_columns', [])]
        ctx = np.asarray(bundle.get('context', np.zeros((n, 0), dtype=np.float32)),
                         dtype=np.float32)
        if ctx.ndim != 2 or ctx.shape[0] != n or ctx.shape[1] != len(ctx_columns):
            raise ValueError('context 或 context_columns 形状不一致')
        cmask = bundle.get('context_mask')
        if cmask is None:
            cmask = np.isfinite(ctx)
        else:
            cmask = np.asarray(cmask, dtype=bool)
            if cmask.shape != ctx.shape:
                raise ValueError('context_mask 形状不一致')
        if np.isinf(ctx).any() or (cmask & ~np.isfinite(ctx)).any():
            raise ValueError('context 含非法数值')
        col_index = {c: i for i, c in enumerate(ctx_columns)}
        anchor_gate_columns = [c for c in ANCHOR_GATE_COLUMN_PREFERENCES if c in col_index]
        if not anchor_gate_columns:
            raise ValueError('方法 3+ 需要锚点门控上下文列；context_columns 未提供约定列')
        parts, mparts = [], []
        for c in anchor_gate_columns:
            j = col_index[c]
            parts.append(np.where(cmask[:, j], ctx[:, j], 0.0).astype(np.float32))
            mparts.append(cmask[:, j].astype(np.float32))
        anchor_gate_ctx = np.stack(parts + mparts, axis=1).astype(np.float32)
        if not np.isfinite(anchor_gate_ctx).all():
            raise ValueError('锚点门控输入含非有限值')

    # 历史门控上下文（方法 4+）
    history_gate_columns: list[str] = []
    history_gate_ctx = np.zeros((n, 0), dtype=np.float32)
    memory_columns = [str(c) for c in (bundle.get('memory_columns') or [])]
    memory_indices: list[int] = []
    if arch['history_gate']:
        hg_columns = [str(c) for c in bundle.get('history_gate_columns', [])]
        hg = np.asarray(bundle.get('history_gate', np.zeros((n, 0), dtype=np.float32)),
                        dtype=np.float32)
        if hg.ndim != 2 or hg.shape[0] != n or hg.shape[1] != len(hg_columns):
            raise ValueError('history_gate 或 history_gate_columns 形状不一致')
        hgmask = bundle.get('history_gate_mask')
        if hgmask is None:
            hgmask = np.isfinite(hg)
        else:
            hgmask = np.asarray(hgmask, dtype=bool)
            if hgmask.shape != hg.shape:
                raise ValueError('history_gate_mask 形状不一致')
        if np.isinf(hg).any() or (hgmask & ~np.isfinite(hg)).any():
            raise ValueError('history_gate 含非法数值')
        hg_index = {c: i for i, c in enumerate(hg_columns)}
        history_gate_columns = [c for c in HISTORY_GATE_COLUMN_PREFERENCES if c in hg_index]
        if 'has_history' not in history_gate_columns:
            raise ValueError('方法 4+ 历史门控缺少 has_history 列')
        parts, mparts = [], []
        for c in history_gate_columns:
            j = hg_index[c]
            parts.append(np.where(hgmask[:, j], hg[:, j], 0.0).astype(np.float32))
            mparts.append(hgmask[:, j].astype(np.float32))
        history_gate_ctx = np.stack(parts + mparts, axis=1).astype(np.float32)
        if not np.isfinite(history_gate_ctx).all():
            raise ValueError('历史门控输入含非有限值')
        if not memory_columns:
            raise ValueError('方法 4+ 需要显式 memory_columns 列表')
        for c in memory_columns:
            if c not in columns:
                raise ValueError(f'memory_columns 中的列不在特征列中: {c}')
        memory_indices = [columns.index(c) for c in memory_columns]

    result = {
        'x': x_in,
        'anchors': anchors_norm,
        'anchor_mask': amask,
        'anchor_gate': anchor_gate_ctx,
        'history_gate': history_gate_ctx,
        'columns': columns,
        'turn_level_columns': turn_level_columns,
        'anchor_gate_columns': anchor_gate_columns,
        'history_gate_columns': history_gate_columns,
        'memory_columns': memory_columns,
        'memory_indices': memory_indices,
        'n_queries': n,
        'n_candidates': k,
        'input_dim': int(x_in.shape[-1]),
        'anchor_gate_dim': int(anchor_gate_ctx.shape[1]),
        'history_gate_dim': int(history_gate_ctx.shape[1]),
        'query_hash': bundle.get('query_hash'),
        'candidate_hash': bundle.get('candidate_hash'),
        'feature_whitelist_sha': bundle.get('feature_whitelist_sha'),
        'dynamic_anchor': arch['dynamic_anchor'],
        'history_gate_enabled': arch['history_gate'],
        'loss_mode': actual_loss_mode,
        'history_gate_position': 'after_query_normalization',
        'mask_channel_value': 1.0,
    }
    if normalized_weights is not None:
        result['loss_weights'] = dict(normalized_weights)
    return result


class SetRankMLP(_NNModule):
    """150 篇候选上的列表级自注意力重排器，支持固定/动态残差与历史门控。"""

    def __init__(self, input_dim: int, d_model: int = 128, n_heads: int = 4,
                 n_layers: int = 2, dropout: float = 0.15,
                 dynamic_anchor: bool = False, history_gate: bool = False,
                 anchor_gate_dim: int = 0, history_gate_dim: int = 0,
                 memory_indices: Sequence[int] | None = None,
                 gate_hidden: int = 16, arch_meta: Mapping[str, Any] | None = None):
        _require_torch()
        super().__init__()
        self.input_dim = int(input_dim)
        self.d_model = int(d_model)
        self.dynamic_anchor = bool(dynamic_anchor)
        self.history_gate_enabled = bool(history_gate)
        eff_heads = max(1, min(int(n_heads), self.d_model))
        while self.d_model % eff_heads != 0 and eff_heads > 1:
            eff_heads -= 1
        self.n_heads = eff_heads
        self.n_layers = max(1, int(n_layers))
        self.dropout = float(dropout)
        self.gate_hidden = int(gate_hidden)
        self.memory_indices = [int(i) for i in (memory_indices or [])]

        self.in_proj = nn.Sequential(
            nn.Linear(self.input_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            dim_feedforward=self.d_model * 2,
            dropout=self.dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.n_layers,
            enable_nested_tensor=False,
        )
        self.out_norm = nn.LayerNorm(self.d_model)
        self.out_head = nn.Linear(self.d_model, 1)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

        self.anchor_gate_net = None
        self.anchor_gate_dim = int(anchor_gate_dim)
        if self.dynamic_anchor:
            if self.anchor_gate_dim <= 0:
                raise ValueError('动态锚点需要 anchor_gate_dim > 0')
            self.anchor_gate_net = nn.Sequential(
                nn.Linear(self.anchor_gate_dim, self.gate_hidden),
                nn.ReLU(),
                nn.Linear(self.gate_hidden, 4),
            )

        self.history_gate_net = None
        self.history_gate_dim = int(history_gate_dim)
        if self.history_gate_enabled:
            if self.history_gate_dim <= 0:
                raise ValueError('历史门控需要 history_gate_dim > 0')
            if not self.memory_indices:
                raise ValueError('历史门控需要非空 memory_indices')
            self.history_gate_net = nn.Sequential(
                nn.Linear(self.history_gate_dim, self.gate_hidden),
                nn.ReLU(),
                nn.Linear(self.gate_hidden, 1),
            )

        self.arch_meta = dict(arch_meta or {})
        self.arch_meta.update({
            'schema': SCHEMA_MODEL,
            'input_dim': self.input_dim,
            'd_model': self.d_model,
            'n_heads': self.n_heads,
            'n_layers': self.n_layers,
            'dropout': self.dropout,
            'dynamic_anchor': self.dynamic_anchor,
            'history_gate': self.history_gate_enabled,
            'anchor_gate_dim': self.anchor_gate_dim,
            'history_gate_dim': self.history_gate_dim,
            'memory_indices': list(self.memory_indices),
            'gate_hidden': self.gate_hidden,
            'anchor_scale_mode': 'fixed_1',
            'output_init': 'zero',
            'history_gate_position': 'after_query_normalization',
        })

    def _dynamic_anchor(self, anchors: Any, anchor_mask: Any,
                        anchor_gate_ctx: Any) -> Any:
        if anchors is None or anchor_mask is None or anchor_gate_ctx is None:
            raise ValueError('动态锚点需要 anchors、anchor_mask 与 anchor_gate_ctx')
        b, k, _ = anchors.shape
        logits = self.anchor_gate_net(anchor_gate_ctx)  # (B, 4)
        # 源级存在性再与逐候选 mask 结合：先做源级屏蔽，再按候选屏蔽后重归一。
        present = anchor_mask.any(dim=1)  # (B, 4)
        dtype = logits.dtype
        logits = logits.masked_fill(~present, torch.finfo(dtype).min)
        expanded = logits.unsqueeze(1).expand(b, k, 4)
        masked = expanded.masked_fill(~anchor_mask, torch.finfo(dtype).min)
        weights = torch.softmax(masked, dim=-1)
        weights = torch.where(anchor_mask, weights, torch.zeros_like(weights))
        denom = weights.sum(dim=-1, keepdim=True)
        weights = torch.where(denom > 1e-8, weights / denom.clamp_min(1e-8),
                              torch.zeros_like(weights))
        safe_anchors = torch.where(anchor_mask, anchors, torch.zeros_like(anchors))
        return (weights * safe_anchors).sum(dim=-1)

    def forward(self, x: Any, anchors: Any = None, anchor_mask: Any = None,
                anchor_gate_ctx: Any = None, history_gate_ctx: Any = None) -> Any:
        if x.ndim != 3:
            raise ValueError(f'输入必须为 (B,K,D)，收到 {tuple(x.shape)}')
        if self.history_gate_enabled:
            if history_gate_ctx is None:
                raise ValueError('历史门控模型缺少 history_gate_ctx')
            gate = torch.sigmoid(self.history_gate_net(history_gate_ctx))  # (B, 1)
            idx = torch.tensor(self.memory_indices, dtype=torch.long, device=x.device)
            mem = x.index_select(-1, idx)
            x = x.index_copy(-1, idx, mem * gate.unsqueeze(-1))

        if self.dynamic_anchor:
            anchor = self._dynamic_anchor(anchors, anchor_mask, anchor_gate_ctx)
        else:
            if anchors is None or anchor_mask is None:
                raise ValueError('固定残差锚点模型需要 anchors 与 anchor_mask')
            a0 = anchors[:, :, 0]
            m0 = anchor_mask[:, :, 0].to(a0.dtype)
            anchor = a0 * m0

        h = self.in_proj(x)
        h = self.encoder(h)
        delta = self.out_head(self.out_norm(h)).squeeze(-1)
        return anchor + delta


# --------------------------------------------------------------------------- 列表损失

def _idcg_tensor(R: Any) -> Any:
    """按 D(R)=Σ_{i=1..min(R,10)}1/log2(i+1) 计算张量。"""
    R = R.to(dtype=torch.long)
    out = torch.zeros_like(R, dtype=torch.float32)
    for i in range(1, 11):
        out = out + torch.where(R >= i, 1.0 / math.log2(i + 1), torch.zeros_like(out))
    return out


def _discount_pair_aux_torch(scores_v: Any, y_v: Any, D: Any) -> Any:
    """折扣加权成对辅助项；名次从 scores.detach() 稳定降序求得（1-based）。"""
    _, k = scores_v.shape
    order = torch.argsort(scores_v.detach(), dim=-1, descending=True, stable=True)
    ranks = torch.argsort(order, dim=-1) + 1
    positions = torch.arange(1, k + 1, dtype=scores_v.dtype, device=scores_v.device)
    disc_table = torch.where(
        positions <= 10,
        1.0 / torch.log2(positions + 1.0),
        torch.zeros_like(positions),
    )
    discounts = disc_table[ranks - 1]
    pos = (y_v > 0).to(dtype=scores_v.dtype)
    nonpos = (y_v == 0).to(dtype=scores_v.dtype)
    pair_mask = pos.unsqueeze(2) * nonpos.unsqueeze(1)  # (B,K,K): i 正例, j 非正例
    diff = (discounts.unsqueeze(2) - discounts.unsqueeze(1)).abs()
    w = diff * pair_mask / D.unsqueeze(1).unsqueeze(2)
    # [b,i,j] = s_j - s_i（把正例 i 排到非正例 j 之前）
    gaps = scores_v.unsqueeze(1) - scores_v.unsqueeze(2)
    pair = F.softplus(gaps)
    num = (w * pair).sum(dim=(1, 2))
    denom = w.sum(dim=(1, 2)).clamp_min(1.0)
    return num / denom


def _first_hit_aux_torch(scores_v: Any, y_v: Any) -> Any:
    """首位优先辅助项：logsumexp(全部) - logsumexp(正例)。"""
    lse_all = torch.logsumexp(scores_v, dim=1)
    pos_mask = y_v > 0
    masked = scores_v.masked_fill(~pos_mask, float('-inf'))
    lse_pos = torch.logsumexp(masked, dim=1)
    return lse_all - lse_pos


def per_query_losses(scores: Any, y: Any, R: Any, loss_mode: str = 'ce',
                     loss_weights: Mapping[str, Any] | None = None) -> Any:
    """返回 (B,) 每轮列表损失；H=0 轮损失为 0 且不产生梯度。

    ce: -Σ y_i log p_i / H
    ndcg_gain: -Σ y_i log p_i / D(R)，等价于 ce * H / D(R)
    discount_pair: base * L0 + aux * 折扣加权成对辅助项
    first_hit: base * L0 + aux * [logsumexp(s) - logsumexp(s_pos)]
    """
    _require_torch()
    if scores.ndim != 2:
        raise ValueError(f'scores 必须为 (B,K)，收到 {tuple(scores.shape)}')
    y = y.to(dtype=scores.dtype)
    R = R.to(dtype=torch.long)
    if y.shape != scores.shape:
        raise ValueError('y 与 scores 形状不一致')
    if R.shape[0] != scores.shape[0]:
        raise ValueError('R 与 scores 样本数不一致')
    if bool((R <= 0).any()):
        bad = int((R <= 0).sum())
        raise ValueError(f'R=0 审计失败：{bad} 个训练轮次没有本域正例，拒绝继续')
    loss_mode = _validate_loss_mode(loss_mode)
    new_weights = (normalize_loss_weights(loss_weights)
                   if loss_mode in NEW_LOSS_MODES else None)
    H = y.sum(dim=1)
    valid = H > 0
    zero = scores.sum(dim=1) * 0.0
    if not bool(valid.any()):
        return zero
    logp = F.log_softmax(scores[valid], dim=-1)
    sum_y_logp = (y[valid] * logp).sum(dim=1)
    if loss_mode == 'ce':
        per = -sum_y_logp / H[valid]
    elif loss_mode == 'ndcg_gain':
        D = _idcg_tensor(R[valid]).to(dtype=scores.dtype)
        per = -sum_y_logp / D
    elif loss_mode == 'discount_pair':
        D = _idcg_tensor(R[valid]).to(dtype=scores.dtype)
        l0 = -sum_y_logp / D
        aux = _discount_pair_aux_torch(scores[valid], y[valid], D)
        per = new_weights['base'] * l0 + new_weights['aux'] * aux
    else:  # first_hit
        D = _idcg_tensor(R[valid]).to(dtype=scores.dtype)
        l0 = -sum_y_logp / D
        aux = _first_hit_aux_torch(scores[valid], y[valid])
        per = new_weights['base'] * l0 + new_weights['aux'] * aux
    # 通过 scatter 构造保留 H=0 轮次的零损失，避免原地修改破坏计算图。
    valid_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    return zero.scatter(0, valid_idx, per)


def listwise_loss(scores: Any, y: Any, R: Any,
                  domains: Sequence[str] | None = None,
                  loss_mode: str = 'ce',
                  sample_weights: Any = None,
                  loss_weights: Mapping[str, Any] | None = None) -> Any:
    """按域权重汇总的列表损失。

    先对每一轮完成 CE 或 IDCG 加权（新损失在逐轮内一次性合并 base/aux），
    再按样本权重加权平均一次；H=0 轮次的 0 损失不参与分母。
    """
    _require_torch()
    per = per_query_losses(scores, y, R, loss_mode=loss_mode,
                           loss_weights=loss_weights)
    H = y.to(dtype=scores.dtype).sum(dim=1)
    valid = H > 0
    if not bool(valid.any()):
        return scores.sum() * 0.0
    if sample_weights is None and domains is not None:
        w_np = inverse_domain_turn_weights(domains)
        w = torch.as_tensor(w_np, dtype=scores.dtype, device=scores.device)
    elif sample_weights is not None:
        w = torch.as_tensor(sample_weights, dtype=scores.dtype, device=scores.device)
        if w.ndim != 1 or w.shape[0] != scores.shape[0]:
            raise ValueError('sample_weights 形状必须为 (B,)')
    else:
        w = torch.ones(scores.shape[0], dtype=scores.dtype, device=scores.device)
    w_valid = w[valid]
    denom = w_valid.sum().clamp_min(1e-8)
    return (per[valid] * w_valid).sum() / denom


# --------------------------------------------------------------------------- 训练与推理

def _feature_hash(bundle: Mapping[str, Any], prepared: Mapping[str, Any]) -> str:
    return fingerprint({
        'query_hash': prepared.get('query_hash', bundle.get('query_hash')),
        'candidate_hash': prepared.get('candidate_hash', bundle.get('candidate_hash')),
        'columns': prepared['columns'],
        'memory_columns': prepared['memory_columns'],
        'feature_whitelist_sha': prepared.get('feature_whitelist_sha',
                                              bundle.get('feature_whitelist_sha')),
    })


def _resolve_device(device: Any) -> Any:
    _require_torch()
    dev = torch.device(device if device is not None else 'cpu')
    if dev.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('请求 CUDA 但当前环境不可用')
    return dev


def _build_model(prepared: Mapping[str, Any], method_id: str,
                 cfg: Mapping[str, Any], arch_meta_extra: Mapping[str, Any] | None = None) -> SetRankMLP:
    tr = cfg['train']
    arch_meta = {
        'method_id': method_id,
        'columns': list(prepared['columns']),
        'turn_level_columns': list(prepared['turn_level_columns']),
        'anchor_gate_columns': list(prepared['anchor_gate_columns']),
        'history_gate_columns': list(prepared['history_gate_columns']),
        'memory_columns': list(prepared['memory_columns']),
        'loss_mode': prepared['loss_mode'],
        'history_gate_position': 'after_query_normalization',
        'mask_channel_value': 1.0,
    }
    if prepared.get('loss_weights') is not None:
        arch_meta['loss_weights'] = dict(prepared['loss_weights'])
    if arch_meta_extra:
        arch_meta.update(dict(arch_meta_extra))
    model = SetRankMLP(
        input_dim=prepared['input_dim'],
        d_model=int(tr['hidden_dim']),
        n_heads=int(tr['heads']),
        n_layers=int(tr['layers']),
        dropout=float(tr['dropout']),
        dynamic_anchor=bool(prepared['dynamic_anchor']),
        history_gate=bool(prepared['history_gate_enabled']),
        anchor_gate_dim=int(prepared['anchor_gate_dim']),
        history_gate_dim=int(prepared['history_gate_dim']),
        memory_indices=prepared['memory_indices'],
        gate_hidden=int(cfg.get('dynamic_anchor', {}).get('gate_hidden', 16)),
        arch_meta=arch_meta,
    )
    return model


def save_setrank_checkpoint(model: SetRankMLP, path: Path | str, meta: Mapping[str, Any]) -> Path:
    _require_torch()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp.{os.getpid()}')
    payload = {
        'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
        'meta': dict(meta),
    }
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def load_setrank_checkpoint(path: Path | str, map_location: Any = 'cpu') -> tuple[SetRankMLP, dict]:
    _require_torch()
    path = Path(path)
    try:
        payload = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # 旧 torch 无 weights_only 参数
        payload = torch.load(path, map_location=map_location)
    meta = payload['meta']
    arch = meta['arch']
    model = SetRankMLP(
        input_dim=int(arch['input_dim']),
        d_model=int(arch['d_model']),
        n_heads=int(arch['n_heads']),
        n_layers=int(arch['n_layers']),
        dropout=float(arch['dropout']),
        dynamic_anchor=bool(arch['dynamic_anchor']),
        history_gate=bool(arch['history_gate']),
        anchor_gate_dim=int(arch['anchor_gate_dim']),
        history_gate_dim=int(arch['history_gate_dim']),
        memory_indices=arch.get('memory_indices') or [],
        gate_hidden=int(arch.get('gate_hidden', 16)),
        arch_meta=arch,
    )
    model.load_state_dict(payload['state_dict'])
    model.eval()
    return model, meta


def _tensorize_batch(prepared: Mapping[str, Any], idx: np.ndarray,
                     device: Any) -> dict:
    x = torch.as_tensor(prepared['x'][idx], dtype=torch.float32, device=device)
    anchors = torch.as_tensor(prepared['anchors'][idx], dtype=torch.float32, device=device)
    amask = torch.as_tensor(prepared['anchor_mask'][idx], dtype=torch.bool, device=device)
    agate = torch.as_tensor(prepared['anchor_gate'][idx], dtype=torch.float32,
                            device=device)
    hgate = torch.as_tensor(prepared['history_gate'][idx], dtype=torch.float32,
                            device=device)
    return {'x': x, 'anchors': anchors, 'anchor_mask': amask,
            'anchor_gate': agate if agate.shape[-1] > 0 else None,
            'history_gate': hgate if hgate.shape[-1] > 0 else None}


def train_setrank(bundle: Mapping[str, Any], cfg: Mapping[str, Any], method_id: str,
                  seed: int, device: Any = 'cpu', save_dir: Path | str | None = None,
                  init_state: Mapping[str, Any] | None = None,
                  epochs: int | None = None,
                  loss_mode: str | None = None,
                  loss_weights: Mapping[str, Any] | None = None,
                  method_label: str | None = None) -> SetRankMLP:
    """固定超参数训练集内 SetRank（固定轮数取末轮，无验证集选轮）。

    loss_mode 缺省沿用 method_architecture(method_id) 的默认损失；
    显式传入 discount_pair / first_hit 时允许 method_id 仍为 ndcg_gain
    （复用其动态锚点与历史门控架构/特征），method_label 可选用于产物命名。
    """
    _require_torch()
    cfg = cfg or config()
    dev = _resolve_device(device)
    arch = method_architecture(method_id, cfg)
    actual_loss_mode = _validate_loss_mode(
        loss_mode if loss_mode is not None else arch['loss_mode'])
    is_new_loss = actual_loss_mode in NEW_LOSS_MODES
    normalized_weights = (normalize_loss_weights(loss_weights)
                          if is_new_loss else None)
    prepared = prepare_inputs(bundle, method_id, cfg, loss_mode=actual_loss_mode,
                              loss_weights=normalized_weights)

    y = np.asarray(bundle['y'], dtype=np.float32)
    R = np.asarray(bundle['R'], dtype=np.int64)
    n, k = prepared['n_queries'], prepared['n_candidates']
    if y.shape != (n, k):
        raise ValueError(f'y 形状 {y.shape} != {(n, k)}')
    if R.shape != (n,):
        raise ValueError(f'R 形状 {R.shape} != {(n,)}')
    if np.any(R <= 0):
        raise ValueError('R=0 审计失败：存在没有本域正例的训练轮次')
    valid_positive_turns = int((y.sum(axis=1) > 0).sum())
    domains = bundle.get('domains')
    if domains is not None and len(domains) != n:
        raise ValueError('domains 长度与查询数不一致')
    if bundle.get('query_weights') is not None:
        weights = np.asarray(bundle['query_weights'], dtype=np.float32)
        if weights.shape != (n,):
            raise ValueError('query_weights 形状错误')
    elif domains is not None:
        weights = inverse_domain_turn_weights(domains)
    else:
        weights = np.ones(n, dtype=np.float32)

    torch.manual_seed(int(seed))
    if dev.type == 'cuda':
        torch.cuda.manual_seed_all(int(seed))
    rng = np.random.default_rng(int(seed))

    arch_extra: dict[str, Any] = {}
    target_function = None
    if is_new_loss:
        target_function = loss_target_function(actual_loss_mode, normalized_weights)
        arch_extra.update({
            'loss_mode': actual_loss_mode,
            'loss_weights': dict(normalized_weights),
            'target_function': target_function,
            'valid_positive_turns': valid_positive_turns,
        })
    if method_label is not None:
        arch_extra['method_label'] = method_label
    model = _build_model(prepared, method_id, cfg,
                         arch_meta_extra=arch_extra or None).to(dev)
    if init_state is not None:
        model.load_state_dict(init_state)

    tr = cfg['train']
    n_epochs = int(epochs if epochs is not None else tr['epochs'])
    batch_queries = int(tr['batch_queries'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tr['learning_rate']),
                                  weight_decay=float(tr['weight_decay']))
    loss_mode = actual_loss_mode
    history = []
    started = time.perf_counter()
    for epoch in range(1, n_epochs + 1):
        model.train()
        order = rng.permutation(n)
        loss_total, batches, seen = 0.0, 0, 0
        for start in range(0, n, batch_queries):
            idx = order[start:start + batch_queries]
            tensors = _tensorize_batch(prepared, idx, dev)
            bx = tensors['x']
            by = torch.as_tensor(y[idx], dtype=torch.float32, device=dev)
            bR = torch.as_tensor(R[idx], dtype=torch.int64, device=dev)
            bw = torch.as_tensor(weights[idx], dtype=torch.float32, device=dev)
            optimizer.zero_grad(set_to_none=True)
            scores = model(
                bx,
                anchors=tensors['anchors'],
                anchor_mask=tensors['anchor_mask'],
                anchor_gate_ctx=tensors['anchor_gate'],
                history_gate_ctx=tensors['history_gate'],
            )
            loss = listwise_loss(scores, by, bR, loss_mode=loss_mode,
                                 sample_weights=bw,
                                 loss_weights=normalized_weights)
            if loss.requires_grad and float(loss.detach().item()) != 0.0:
                loss.backward()
                optimizer.step()
            loss_total += float(loss.detach().item()) * len(idx)
            batches += 1
            seen += len(idx)
        history.append({
            'epoch': epoch,
            'train_loss': loss_total / max(seen, 1),
            'queries': int(seen),
            'batches': batches,
        })
    train_seconds = time.perf_counter() - started
    model.eval()
    model.arch_meta['trained_epochs'] = n_epochs
    if save_dir is not None:
        meta = {
            'schema': SCHEMA_CHECKPOINT,
            'method_id': method_id,
            'seed': int(seed),
            'arch': dict(model.arch_meta),
            'feature_hash': _feature_hash(bundle, prepared),
            'query_hash': prepared.get('query_hash', bundle.get('query_hash')),
            'candidate_hash': prepared.get('candidate_hash', bundle.get('candidate_hash')),
            'epochs': n_epochs,
            'history': history,
            'train_seconds': train_seconds,
            'loss_mode': loss_mode,
            'python': sys.version,
        }
        if is_new_loss:
            meta.update({
                'loss_weights': dict(normalized_weights),
                'target_function': target_function,
                'valid_positive_turns': valid_positive_turns,
            })
        if method_label is not None:
            meta['method_label'] = method_label
        save_dir_p = Path(save_dir)
        label = method_label if method_label is not None else method_id
        save_setrank_checkpoint(model, save_dir_p / f'setrank_{label}_seed{seed}.pt', meta)
        atomic_json(save_dir_p / f'training_log_{label}_seed{seed}.json', meta)
    return model


def predict_setrank(model: SetRankMLP, bundle: Mapping[str, Any], method_id: str,
                    device: Any = 'cpu', batch_queries: int = 64,
                    cfg: Mapping[str, Any] | None = None) -> np.ndarray:
    """对同一 bundle 内所有查询预测 150 篇连续分 (N, K) float32。"""
    _require_torch()
    cfg = cfg or config()
    dev = _resolve_device(device)
    prepared = prepare_inputs(bundle, method_id, cfg)
    model = model.to(dev)
    model.eval()
    n, k = prepared['n_queries'], prepared['n_candidates']
    out = np.zeros((n, k), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n, batch_queries):
            idx = np.arange(start, min(start + batch_queries, n))
            tensors = _tensorize_batch(prepared, idx, dev)
            scores = model(
                tensors['x'],
                anchors=tensors['anchors'],
                anchor_mask=tensors['anchor_mask'],
                anchor_gate_ctx=tensors['anchor_gate'],
                history_gate_ctx=tensors['history_gate'],
            )
            out[idx] = scores.detach().cpu().numpy().astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError('SetRank 预测出现非有限分数')
    return out
