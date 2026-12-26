"""RETECO 2a 最佳方案消融：M 组排序器/树模型重拟合实现。

做什么：
- 对固定 150 候选、原百篇 I、p、t、E 的 `ndcg_gain` 特征 bundle 施加 M 组六种
  精确特征/门控/锚点消融：
    block  : 删除 18 个显式历史特征列、其掩码通道和整个历史门控；重训树。
    gate   : 保留全部 84 列与历史门控输入，仅让 SetRank 历史门输出恒为 1；复用树。
    memory : 删除 7 个 hist_mem_*、hist_prev_top5_overlap_bge_lighton 及掩码，
             移除记忆门控，保留 10 个回答/重合历史列；重训树。
    answer : 删除 7 个 hist_ans_* 及掩码，并从历史门控上下文同步删除
             hist_ans_present 的值与掩码（门控输入 10 -> 8 维）；重训树。
    prior  : 删除 prior_cond_logit_delta 及掩码；重训树。
    anchor : 保留全部输入，动态锚点改为按 anchor_mask 在可用来源上等权平均。
- 逐折按原始协议只读 Train 的 A_f 标签视图（`<root>/labels_A/fold<f>/*.npz`），
  重训 B 支 SetRank（nDCG 增益 L0 损失）与 D 支 SetRank（discount_pair 0.7/0.3），
  每折种子 42/43/44；仅在树输入列或掩码变化时重训 LightGBM，否则核验旧的
  R 缓存与源 LightGBM meta 的列/特征哈希后复用；在 150 列上按 0.6/0.4 融合。
- 提供独立评测可直接读取的每折逐域 150 列分数与五折合并接口。

关键约束：
- 只读 source_root/R 旧缓存；所有新写文件都在新 `root` 下，使用原子替换；
- 禁止读取 Dev、qrels_dev、labels_dev 或修改旧封存；标签视图只含 A_f 行；
- 删除特征必须同时删除列与掩码通道，禁止用零填充保留掩码伪装成消融；
- 最近/可用种子、损失权重、融合权重和优化协议固定，不按效果调参。
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

# 文件头自举：从 src/ 根出发的绝对导入（见 AGENTS.md）。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.joint import (  # noqa: E402
    REPO,
    atomic_json,
    atomic_npz,
    enforce_offline_env,
    fingerprint,
    load_folds,
    fold_assignment,
    read_json,
    sha256_file,
)
from methods import joint_setrank as JS  # noqa: E402
from policy import joint_gbm as GBM  # noqa: E402
from policy import joint_history as JH  # noqa: E402
from policy import joint_prior as JPRIOR  # noqa: E402
from policy import joint_features as JF  # noqa: E402

try:  # torch 只在实际训练/前向时需要；本地纯 numpy 测试可导入本模块。
    import torch
except Exception:  # pragma: no cover - 取决于运行环境
    torch = None

try:  # LightGBM 只在树重训/预测时需要。
    import lightgbm  # type: ignore  # noqa: F401
except Exception:  # pragma: no cover
    lightgbm = None

SCHEMA_RANKER = 'top100-ablation-ranker-v1'
SCHEMA_MODEL = 'top100-ablation-setrank-v1'
SCHEMA_SCORE_FOLD = 'top100-ablation-ranker-score-fold-v1'
SCHEMA_SCORE_MERGED = 'top100-ablation-ranker-score-merged-v1'
SCHEMA_FOLD_SUMMARY = 'top100-ablation-ranker-fold-summary-v1'
SCHEMA_LABEL_VIEW = 'top100-ablation-a-labels-v1'
SCHEMA_LABEL_META = 'top100-ablation-a-labels-meta-v1'
SCHEMA_MERGE_META = 'top100-ablation-ranker-merge-meta-v1'
SCHEMA_RUN_META = 'top100-ablation-ranker-meta-v1'

MODES = ('block', 'gate', 'memory', 'answer', 'prior', 'anchor')
TREE_CHANGED_MODES = frozenset(('block', 'memory', 'answer', 'prior'))
POOL_SIZE = 150
BASE_DEPTH = 100
DEFAULT_SEEDS = (42, 43, 44)
FUSION_WEIGHTS = {'setrank_weight': 0.6, 'lgbm_weight': 0.4}
DISCOUNT_LOSS_WEIGHTS = {'base': 0.7, 'aux': 0.3}
BASE_FEATURE_COUNT = len(JF.BASE_FEATURE_COLUMNS)          # 60
LIGHTON_FEATURE_COUNT = len(JF.LIGHTON_COLUMNS)            # 5
HISTORY_COLUMNS = list(JH.HISTORY_COLUMNS)                 # 18
HISTORY_MEMORY_COLUMNS = list(JH.MEMORY_COLUMNS)           # 7
HISTORY_ANSWER_COLUMNS = [c for c in HISTORY_COLUMNS if c.startswith('hist_ans_')]
HISTORY_PRIOR_COLUMNS = list(JPRIOR.COLUMNS)               # 1
HISTORY_GATE_COLUMNS = list(JH.HISTORY_GATE_COLUMNS)       # 5
HISTORY_GATE_PREFERENCES = list(JS.HISTORY_GATE_COLUMN_PREFERENCES)
ANCHOR_GATE_COLUMNS = list(JF.ANCHOR_GATE_COLUMNS)
PREV_TOP5_OVERLAP = 'hist_prev_top5_overlap_bge_lighton'
MEMORY_DROP_EXTRA = [PREV_TOP5_OVERLAP]
MEMORY_DROP_COLUMNS = HISTORY_MEMORY_COLUMNS + MEMORY_DROP_EXTRA   # 8
ANSWER_DROP_COLUMNS = HISTORY_ANSWER_COLUMNS                       # 7
BLOCK_DROP_COLUMNS = HISTORY_COLUMNS                               # 18
PRIOR_DROP_COLUMNS = HISTORY_PRIOR_COLUMNS                         # 1
ANSWER_GATE_DROP = 'hist_ans_present'


# --------------------------------------------------------------------------- 基础工具

def utc_now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def _strip_private(cfg: Mapping[str, Any]) -> dict:
    return {str(k): v for k, v in dict(cfg).items() if not str(k).startswith('_')}


def cfg_canonical_sha(cfg: Mapping[str, Any]) -> str:
    return fingerprint(_strip_private(cfg))


def legacy_config(cfg: Mapping[str, Any]) -> dict:
    """旧 joint_* 加载器可读的配置视图：去掉以下划线开头的私有路径键。"""
    out = copy.deepcopy(_strip_private(cfg))
    return out


def git_sha() -> Optional[str]:
    try:
        return subprocess.check_output(
            ['git', '-C', str(REPO), 'rev-parse', 'HEAD'],
            text=True, timeout=20, stderr=subprocess.DEVNULL).strip() or None
    except Exception:  # noqa: BLE001
        return None


def _resolve_path(value: Path | str) -> Path:
    p = Path(str(value)).expanduser()
    if not p.is_absolute():
        p = REPO / p
    return p.resolve()


def _cfg_source_root(cfg: Mapping[str, Any], key: str) -> Path:
    src = cfg.get('source')
    if not isinstance(src, Mapping):
        raise ValueError('配置缺少 source（无法定位只读来源根）')
    node = src.get(key)
    if not isinstance(node, Mapping) or not node.get('root'):
        raise ValueError(f'配置 source.{key}.root 缺失')
    return _resolve_path(node['root'])


def _json_loads_or_str(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            value = value.item()
        elif value.size == 1:
            value = value.reshape(-1)[0].item()
    if isinstance(value, bytes):
        value = value.decode('utf-8')
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:  # noqa: BLE001
            return value
    return value


# --------------------------------------------------------------------------- 六种消融变换

def _validate_core_bundle(bundle: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if not isinstance(bundle, Mapping):
        raise ValueError('bundle 必须为映射')
    for key in ('features', 'mask', 'columns'):
        if key not in bundle:
            raise ValueError(f'bundle 缺少必需键: {key}')
    features = np.asarray(bundle['features'], dtype=np.float32)
    mask = np.asarray(bundle['mask'], dtype=bool)
    columns = [str(c) for c in bundle['columns']]
    if features.ndim != 3:
        raise ValueError(f'features 必须为 (N,K,F)，收到 {features.shape}')
    if mask.shape != features.shape:
        raise ValueError(f'mask 形状 {mask.shape} != features {features.shape}')
    if features.shape[1] != POOL_SIZE:
        raise ValueError(f'候选池必须为 {POOL_SIZE}，收到 {features.shape[1]}')
    if features.shape[2] != len(columns):
        raise ValueError(f'columns 数 {len(columns)} != 特征维 {features.shape[2]}')
    if len(columns) != len(set(columns)):
        raise ValueError('columns 存在重复')
    if np.isinf(features).any():
        raise ValueError('features 含 inf')
    if not np.isfinite(features[mask]).all():
        raise ValueError('features 在有效掩码处含非有限值')
    return features, mask, columns


def _validate_gate(bundle: Mapping[str, Any], n: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    gate = np.asarray(bundle.get('history_gate', np.zeros((n, 0), dtype=np.float32)),
                      dtype=np.float32)
    gate_mask = bundle.get('history_gate_mask')
    if gate_mask is None:
        gate_mask = np.isfinite(gate)
    gate_mask = np.asarray(gate_mask, dtype=bool)
    gate_cols = [str(c) for c in (bundle.get('history_gate_columns') or [])]
    if gate.ndim != 2 or gate.shape[0] != n or gate.shape[1] != len(gate_cols):
        raise ValueError(
            f'history_gate 形状 {gate.shape} 与 history_gate_columns '
            f'{len(gate_cols)} 不一致（行数应为 {n}）')
    if gate_mask.shape != gate.shape:
        raise ValueError(f'history_gate_mask 形状 {gate_mask.shape} != {gate.shape}')
    if len(gate_cols) != len(set(gate_cols)):
        raise ValueError('history_gate_columns 存在重复')
    if np.isinf(gate).any() or (gate_mask & ~np.isfinite(gate)).any():
        raise ValueError('history_gate 在有效掩码处含非有限值')
    return gate, gate_mask, gate_cols


def _gate_input_dim(gate_cols: Sequence[str], enabled: bool) -> int:
    if not enabled:
        return 0
    present = [c for c in HISTORY_GATE_PREFERENCES if c in set(gate_cols)]
    return 2 * len(present)


def _memory_indices(columns: Sequence[str], memory_columns: Sequence[str]) -> list[int]:
    idx_map = {c: i for i, c in enumerate(columns)}
    missing = [c for c in memory_columns if c not in idx_map]
    if missing:
        raise ValueError(f'memory_columns 不在特征列中: {missing}')
    return [int(idx_map[c]) for c in memory_columns]


def _drop_feature_columns(bundle: dict, drop_names: Sequence[str]) -> dict:
    features, mask, columns = _validate_core_bundle(bundle)
    drop_set = set(str(c) for c in drop_names)
    missing = [c for c in drop_names if c not in set(columns)]
    if missing:
        raise ValueError(f'期望删除的特征列不存在: {missing}')
    drop_set = set(drop_names)
    keep_idx = [i for i, c in enumerate(columns) if c not in drop_set]
    removed = [c for c in columns if c in drop_set]
    new_features = np.ascontiguousarray(features[..., keep_idx], dtype=np.float32)
    new_mask = np.ascontiguousarray(mask[..., keep_idx], dtype=bool)
    new_columns = [c for c in columns if c not in drop_set]
    if not np.isfinite(new_features[new_mask]).all():
        raise ValueError('删列后有效掩码处含非有限值')
    bundle['features'] = new_features
    bundle['mask'] = new_mask
    bundle['columns'] = new_columns
    return {'removed_columns': removed, 'keep_column_indices': keep_idx}


def _drop_gate_columns(bundle: dict, drop_names: Sequence[str]) -> dict:
    n = int(np.asarray(bundle['features']).shape[0])
    gate, gate_mask, gate_cols = _validate_gate(bundle, n)
    drop_set = set(str(c) for c in drop_names)
    missing = [c for c in drop_names if c not in set(gate_cols)]
    if missing:
        raise ValueError(f'期望删除的历史门控列不存在: {missing}')
    keep_idx = [i for i, c in enumerate(gate_cols) if c not in drop_set]
    removed = [c for c in gate_cols if c in drop_set]
    bundle['history_gate'] = np.ascontiguousarray(gate[:, keep_idx], dtype=np.float32)
    bundle['history_gate_mask'] = np.ascontiguousarray(gate_mask[:, keep_idx], dtype=bool)
    bundle['history_gate_columns'] = [c for c in gate_cols if c not in drop_set]
    return {'removed_gate_columns': removed, 'removed_gate_mask_channels':
            [f'{c}__mask' for c in removed]}


def _clear_gate(bundle: dict) -> None:
    n = int(np.asarray(bundle['features']).shape[0])
    bundle['history_gate'] = np.zeros((n, 0), dtype=np.float32)
    bundle['history_gate_mask'] = np.zeros((n, 0), dtype=bool)
    bundle['history_gate_columns'] = []


def _validate_anchors(bundle: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    n = int(np.asarray(bundle['features']).shape[0])
    src = bundle.get('anchor_sources', bundle.get('anchors'))
    if src is None:
        raise ValueError('bundle 缺少 anchor_sources/anchors')
    anchors = np.asarray(src, dtype=np.float32)
    if anchors.shape != (n, POOL_SIZE, 4):
        raise ValueError(f'anchor_sources 形状 {anchors.shape} != {(n, POOL_SIZE, 4)}')
    amask = bundle.get('anchor_mask')
    if amask is None:
        raise ValueError('bundle 缺少 anchor_mask')
    amask = np.asarray(amask, dtype=bool)
    if amask.shape != anchors.shape:
        raise ValueError(f'anchor_mask 形状 {amask.shape} != {anchors.shape}')
    if np.isinf(anchors).any() or (amask & ~np.isfinite(anchors)).any():
        raise ValueError('anchor_sources 在有效掩码处含非有限值')
    # 保持两个别名一致。
    if 'anchors' in bundle and 'anchor_sources' in bundle:
        other = np.asarray(bundle['anchors'], dtype=np.float32)
        if other.shape != anchors.shape or not np.array_equal(other[amask], anchors[amask]):
            raise ValueError('anchors 与 anchor_sources 不一致')
    bundle['anchor_sources'] = anchors
    bundle['anchors'] = anchors
    bundle['anchor_mask'] = amask
    return anchors, amask


def _residual_check(bundle: Mapping[str, Any], removed_columns: Sequence[str],
                    removed_gate_columns: Sequence[str] = ()) -> dict:
    columns = [str(c) for c in bundle['columns']]
    features = np.asarray(bundle['features'], dtype=np.float32)
    mask = np.asarray(bundle['mask'], dtype=bool)
    removed = set(str(c) for c in removed_columns)
    residual_cols = [c for c in columns if c in removed]
    # 历史门控等显式删列后不应再出现对应前缀列（除任务明确保留的类别）。
    gate_cols = [str(c) for c in (bundle.get('history_gate_columns') or [])]
    residual_gate = [c for c in removed_gate_columns if c in set(gate_cols)]
    removed_masks = [f'{c}__valid' for c in removed_columns]
    residual_masks = [c for c in columns if c in set(removed_masks)]
    return {
        'residual_columns': residual_cols,
        'residual_mask_channels': residual_masks,
        'residual_gate_columns': residual_gate,
        'mask_width_matches': bool(mask.shape == features.shape),
        'columns_width_matches': bool(features.shape[2] == len(columns)),
        'finite_on_valid_mask': bool(np.isfinite(features[mask]).all()),
        'ok': bool(not residual_cols and not residual_masks and not residual_gate
                   and mask.shape == features.shape
                   and features.shape[2] == len(columns)
                   and np.isfinite(features[mask]).all()),
    }


def _tree_columns(bundle: Mapping[str, Any]) -> list[str]:
    return [str(c) for c in bundle['columns']]


def tree_feature_signature(bundle: Mapping[str, Any]) -> dict:
    """复现 `joint_gbm.train_lgbm` 写入 meta 的列与特征哈希。"""
    columns = _tree_columns(bundle)
    feature_hash = fingerprint({
        'query_hash': bundle.get('query_hash'),
        'candidate_hash': bundle.get('candidate_hash'),
        'columns': columns,
    })
    return {
        'raw_columns': list(columns),
        'feature_names': list(columns) + [f'{c}__valid' for c in columns],
        'feature_hash': feature_hash,
    }


def _model_input_hash(bundle: Mapping[str, Any], *, source_feature_hash: Optional[str],
                      gate_mode: str, anchor_mode: str,
                      history_gate_enabled: bool,
                      memory_columns: Sequence[str],
                      gate_columns: Sequence[str],
                      memory_indices: Sequence[int]) -> str:
    return fingerprint({
        'schema': 'top100-ablation-ranker-input-v1',
        'source_feature_hash': source_feature_hash,
        'query_hash': bundle.get('query_hash'),
        'candidate_hash': bundle.get('candidate_hash'),
        'columns': [str(c) for c in bundle['columns']],
        'context_columns': [str(c) for c in (bundle.get('context_columns') or [])],
        'history_gate_enabled': bool(history_gate_enabled),
        'history_gate_columns': [str(c) for c in gate_columns],
        'history_gate_input_dim': _gate_input_dim(gate_columns, history_gate_enabled),
        'memory_columns': [str(c) for c in memory_columns],
        'memory_indices': [int(i) for i in memory_indices],
        'gate_mode': gate_mode,
        'anchor_mode': anchor_mode,
        'anchor_sources_shape': list(np.asarray(
            bundle.get('anchor_sources', bundle.get('anchors'))).shape),
    })


def apply_ranker_ablation(bundle: Mapping[str, Any], mode: str,
                          cfg: Mapping[str, Any] | None = None) -> dict:
    """无文件 IO 地施加六种 M 组消融之一，返回新 bundle（含 `audit`）。"""
    mode = str(mode)
    if mode not in MODES:
        raise ValueError(f'未知 ranker_ablation: {mode!r}（允许 {MODES}）')
    if not isinstance(bundle, Mapping):
        raise ValueError('bundle 必须为映射')
    out = dict(bundle)  # 浅拷贝容器；仅在被改变时替换数组，不修改输入对象。
    features, mask, columns_before = _validate_core_bundle(out)
    n = int(features.shape[0])
    columns_before = list(columns_before)
    # 先核验并统一必需的结构键。
    anchors, anchor_mask = _validate_anchors(out)
    gate, gate_mask, gate_cols_before = _validate_gate(out, n)
    gate_enabled_before = len(gate_cols_before) > 0
    memory_cols_before = [str(c) for c in (out.get('memory_columns') or [])]
    # 原始 bundle 的 memory_columns 必须都能在列中找到。
    _memory_indices(columns_before, memory_cols_before)
    context = np.asarray(out.get('context', np.zeros((n, 0), dtype=np.float32)), dtype=np.float32)
    context_mask = out.get('context_mask')
    if context_mask is None:
        context_mask = np.isfinite(context)
    context_mask = np.asarray(context_mask, dtype=bool)
    context_cols = [str(c) for c in (out.get('context_columns') or [])]
    if context.ndim != 2 or context.shape[0] != n or context.shape[1] != len(context_cols):
        raise ValueError(
            f'context 形状 {context.shape} 与 context_columns {len(context_cols)} 不一致')
    if context_mask.shape != context.shape:
        raise ValueError('context_mask 形状与 context 不一致')
    if np.isinf(context).any() or (context_mask & ~np.isfinite(context)).any():
        raise ValueError('context 在有效掩码处含非有限值')

    source_feature_hash = (out.get('source_feature_hash')
                           if out.get('source_feature_hash') is not None
                           else out.get('feature_hash'))
    out['source_feature_hash'] = source_feature_hash

    removed_columns: list[str] = []
    removed_gate_columns: list[str] = []
    gate_mode = 'original'
    anchor_mode = 'original'
    history_gate_enabled = len(gate_cols_before) > 0
    memory_cols_after = list(memory_cols_before)

    if mode == 'block':
        info = _drop_feature_columns(out, BLOCK_DROP_COLUMNS)
        removed_columns = list(info['removed_columns'])
        _clear_gate(out)
        removed_gate_columns = list(gate_cols_before)
        out['history_gate_enabled'] = False
        history_gate_enabled = False
        memory_cols_after = []
        out['memory_columns'] = []
    elif mode == 'memory':
        info = _drop_feature_columns(out, MEMORY_DROP_COLUMNS)
        removed_columns = list(info['removed_columns'])
        _clear_gate(out)
        removed_gate_columns = list(gate_cols_before)
        out['history_gate_enabled'] = False
        history_gate_enabled = False
        memory_cols_after = []
        out['memory_columns'] = []
        # 保留的显式历史列必须是 7 个回答列 + 3 个重合列。
        remain = [c for c in HISTORY_COLUMNS if c not in set(MEMORY_DROP_COLUMNS)]
        got = [c for c in out['columns'] if c in set(HISTORY_COLUMNS)]
        if got != remain or len(got) != 10:
            raise RuntimeError(f'M-memory 历史列残留审计失败: {got}')
    elif mode == 'answer':
        info = _drop_feature_columns(out, ANSWER_DROP_COLUMNS)
        removed_columns = list(info['removed_columns'])
        ginfo = _drop_gate_columns(out, [ANSWER_GATE_DROP])
        removed_gate_columns = list(ginfo['removed_gate_columns'])
        out['history_gate_enabled'] = True
        history_gate_enabled = True
    elif mode == 'prior':
        info = _drop_feature_columns(out, PRIOR_DROP_COLUMNS)
        removed_columns = list(info['removed_columns'])
        out['history_gate_enabled'] = len(out.get('history_gate_columns') or []) > 0
        history_gate_enabled = bool(out['history_gate_enabled'])
    elif mode == 'gate':
        out['history_gate_enabled'] = True
        history_gate_enabled = True
        gate_mode = 'const_one'
    elif mode == 'anchor':
        out['history_gate_enabled'] = len(out.get('history_gate_columns') or []) > 0
        history_gate_enabled = bool(out['history_gate_enabled'])
        anchor_mode = 'equal_weight'

    columns_after = [str(c) for c in out['columns']]
    gate_cols_after = [str(c) for c in (out.get('history_gate_columns') or [])]
    memory_indices_before = _memory_indices(columns_before, memory_cols_before)
    memory_indices_after = _memory_indices(columns_after, memory_cols_after)
    # 删除列后不应存在残留掩码通道；SetRank 与 LightGBM 的掩码通道按列派生。
    residual = _residual_check(out, removed_columns, removed_gate_columns)
    if not residual['ok']:
        raise RuntimeError(f'M-{mode} 残留审计失败: {residual}')

    # 消融元数据写回 bundle，供后续模型构造/审计使用。
    out['ablation_mode'] = mode
    out['ranker_ablation'] = mode
    out['gate_mode'] = gate_mode
    out['anchor_mode'] = anchor_mode
    out['history_gate_enabled'] = bool(history_gate_enabled)
    out['tree_changed'] = mode in TREE_CHANGED_MODES
    input_hash = _model_input_hash(
        out, source_feature_hash=source_feature_hash, gate_mode=gate_mode,
        anchor_mode=anchor_mode, history_gate_enabled=history_gate_enabled,
        memory_columns=memory_cols_after, gate_columns=gate_cols_after,
        memory_indices=memory_indices_after)
    tree_sig = tree_feature_signature(out)
    audit = {
        'schema': SCHEMA_RANKER,
        'mode': mode,
        'tree_changed': mode in TREE_CHANGED_MODES,
        'columns_before': columns_before,
        'columns_after': columns_after,
        'n_columns_before': len(columns_before),
        'n_columns_after': len(columns_after),
        'removed_columns': removed_columns,
        'removed_column_count': len(removed_columns),
        'removed_mask_channels': [f'{c}__valid' for c in removed_columns],
        'removed_mask_channel_count': len(removed_columns),
        'history_gate_columns_before': gate_cols_before,
        'history_gate_columns_after': gate_cols_after,
        'history_gate_input_columns_before': [
            c for c in HISTORY_GATE_PREFERENCES if c in set(gate_cols_before)],
        'history_gate_input_columns_after': [
            c for c in HISTORY_GATE_PREFERENCES if c in set(gate_cols_after)],
        'history_gate_input_dim_before': _gate_input_dim(
            gate_cols_before, gate_enabled_before),
        'history_gate_input_dim_after': _gate_input_dim(
            gate_cols_after, history_gate_enabled),
        'history_gate_dim_before': _gate_input_dim(gate_cols_before, gate_enabled_before),
        'history_gate_dim_after': _gate_input_dim(gate_cols_after, history_gate_enabled),
        'history_gate_enabled_before': gate_enabled_before,
        'history_gate_enabled_after': bool(history_gate_enabled),
        'removed_gate_columns': removed_gate_columns,
        'removed_gate_mask_channels': [f'{c}__mask' for c in removed_gate_columns],
        'memory_columns_before': memory_cols_before,
        'memory_columns_after': memory_cols_after,
        'memory_indices_before': memory_indices_before,
        'memory_indices_after': memory_indices_after,
        'gate_mode_before': 'original',
        'gate_mode_after': gate_mode,
        'anchor_mode_before': 'original',
        'anchor_mode_after': anchor_mode,
        'anchor_sources_count': int(anchors.shape[-1]),
        'anchor_mask_shape': list(anchor_mask.shape),
        'context_columns': context_cols,
        'context_dim': int(context.shape[-1]),
        'residual_check': residual,
        'source_feature_hash': source_feature_hash,
        'input_feature_hash': input_hash,
        'tree_feature_hash': tree_sig['feature_hash'],
        'tree_raw_columns': tree_sig['raw_columns'],
        'applied_to_bundle': True,
        'no_file_io': True,
        # 供下游直接读取的当前状态别名（均等价于上述 *_after 字段）。
        'columns': columns_after,
        'gate_mode': gate_mode,
        'anchor_mode': anchor_mode,
        'history_gate_enabled': bool(history_gate_enabled),
        'history_gate_input_columns': [
            c for c in HISTORY_GATE_PREFERENCES if c in set(gate_cols_after)],
        'history_gate_input_dim': _gate_input_dim(
            gate_cols_after, history_gate_enabled),
        'memory_indices': memory_indices_after,
        'memory_columns': memory_cols_after,
    }
    out['feature_hash'] = input_hash
    out['input_feature_hash'] = input_hash
    out['tree_feature_hash'] = tree_sig['feature_hash']
    out['tree_raw_columns'] = tree_sig['raw_columns']
    out['audit'] = audit
    out['ablation_audit'] = audit
    return out


def build_ablation_bundle(source_root: Path | str, cfg: Mapping[str, Any],
                          fold: int, domains: Sequence[str], mode: str) -> dict:
    """从只读 source_root 构建本折全部 Train 特征并施加指定 M 组消融。"""
    from pipeline import joint_ranking as JP  # 延迟导入避免与编排层循环依赖

    mode = str(mode)
    if mode not in MODES:
        raise ValueError(f'未知 ranker_ablation: {mode!r}')
    fold = int(fold)
    domains = [str(d) for d in domains]
    if not domains:
        raise ValueError('domains 不能为空')
    legacy = legacy_config(cfg)
    data = JP._full_feature_dataset(
        _resolve_path(source_root), legacy, 'train', domains, 'ndcg_gain', fold)
    data = dict(data)
    source_fh = data.get('feature_hash')
    data['source_feature_hash'] = source_fh
    result = apply_ranker_ablation(data, mode, legacy)
    result['source_root'] = str(_resolve_path(source_root))
    result['build_fold'] = fold
    result['build_domains'] = list(domains)
    if result.get('audit') is not None:
        result['audit']['source_feature_hash'] = source_fh
        result['audit']['input_feature_hash'] = result.get('feature_hash')
        result['audit']['tree_feature_hash'] = result.get('tree_feature_hash')
    return result


# --------------------------------------------------------------------------- A 侧标签视图

def _load_train_queries(source_root: Path | str, cfg: Mapping[str, Any],
                        domain: str) -> list[dict]:
    from common import top100 as T
    legacy = legacy_config(cfg)
    rows = T.load_queries_source(_resolve_path(source_root), 'train', str(domain), legacy)
    if not rows:
        raise ValueError(f'{domain}: Train 查询表为空')
    return rows


def _load_source_train_labels(source_root: Path | str, cfg: Mapping[str, Any],
                              domain: str) -> dict:
    """读取只读来源的完整 Train 标签文件（构造 A 视图时按行筛选，B 行绝不入视图）。"""
    root = _resolve_path(source_root)
    path = root / 'labels' / 'train' / f'{domain}.npz'
    if not path.is_file():
        raise FileNotFoundError(f'缺少 Train 标签: {path}')
    rows = _load_train_queries(root, cfg, domain)
    topics = [str(r['topic']) for r in rows]
    with np.load(path, allow_pickle=False) as data:
        for key in ('topics', 'y', 'R', 'H'):
            if key not in data.files:
                raise ValueError(f'{path}: 缺少数组 {key}')
        stored = [str(t) for t in np.asarray(data['topics']).tolist()]
        y = np.asarray(data['y'], dtype=np.uint8)
        R = np.asarray(data['R'], dtype=np.int32)
        H = np.asarray(data['H'], dtype=np.int32)
    if stored != topics:
        raise ValueError(f'{path}: 标签 topics 顺序与 Train 查询表不一致')
    n = len(topics)
    if y.shape != (n, POOL_SIZE):
        raise ValueError(f'{path}: y 形状 {y.shape} != {(n, POOL_SIZE)}')
    if ((y != 0) & (y != 1)).any():
        raise ValueError(f'{path}: y 含 0/1 之外的值')
    if R.shape != (n,) or H.shape != (n,):
        raise ValueError(f'{path}: R/H 形状错误')
    if (R < 0).any() or (H < 0).any():
        raise ValueError(f'{path}: R/H 含负值')
    if not np.array_equal(H, y.sum(axis=1, dtype=np.int32)):
        raise ValueError(f'{path}: H 与 y.sum 不一致')
    if (H > R).any():
        raise ValueError(f'{path}: 池内正例 H 超过全库正例 R')
    return {
        'root': root, 'domain': domain, 'path': path, 'rows': rows,
        'topics': topics, 'y': y, 'R': R, 'H': H,
        'sha256': sha256_file(path),
    }


def _folds_per_row(source_root: Path | str, cfg: Mapping[str, Any], domain: str,
                   rows: Sequence[Mapping[str, Any]]) -> tuple[list[int], dict, str]:
    root = _resolve_path(source_root)
    folds = load_folds(root)
    n_cfg = (cfg.get('folds') or {}).get('n') if isinstance(cfg, Mapping) else None
    if n_cfg is not None and int(folds.get('n_folds', int(n_cfg))) != int(n_cfg):
        raise ValueError(f'folds 折数与配置不符: {folds.get("n_folds")} != {n_cfg}')
    assignment = fold_assignment(folds, str(domain))
    fold_vals = []
    for r in rows:
        conv = str(r['conversation'])
        if conv not in assignment:
            raise ValueError(f'{domain}: folds 缺少对话 {conv!r}')
        fold_vals.append(int(assignment[conv]))
    folds_sha = sha256_file(root / 'folds' / 'folds.json')
    return fold_vals, folds, folds_sha


def _build_a_domain_view(source_root: Path | str, cfg: Mapping[str, Any],
                         fold: int, domain: str) -> dict:
    fold = int(fold)
    labels = _load_source_train_labels(source_root, cfg, domain)
    rows = labels['rows']
    fold_vals, _folds, folds_sha = _folds_per_row(source_root, cfg, domain, rows)
    a_idx = [i for i, f in enumerate(fold_vals) if f != fold]
    b_idx = [i for i, f in enumerate(fold_vals) if f == fold]
    a_topics = [labels['topics'][i] for i in a_idx]
    b_topics = [labels['topics'][i] for i in b_idx]
    if set(a_topics) & set(b_topics):
        raise RuntimeError(f'{domain}: A/B 标签话题交集非空')
    y = np.ascontiguousarray(labels['y'][a_idx], dtype=np.uint8)
    R = np.ascontiguousarray(labels['R'][a_idx], dtype=np.int32)
    H = np.ascontiguousarray(labels['H'][a_idx], dtype=np.int32)
    row_fold = np.asarray([fold_vals[i] for i in a_idx], dtype=np.int32)
    a_fold = np.asarray(fold, dtype=np.int32)
    if (row_fold == fold).any():
        raise RuntimeError(f'{domain}: A 视图混入本折 B 行')
    if len(a_topics) and not np.isfinite(y.astype(np.float64)).all():
        raise ValueError('A 标签含非有限值')
    meta = {
        'schema': SCHEMA_LABEL_META,
        'label_view_schema': SCHEMA_LABEL_VIEW,
        'domain': str(domain),
        'fold': fold,
        'split': 'train',
        'a_only': True,
        'scope': f'A_fold{fold}',
        'a_count': int(len(a_idx)),
        'excluded_b_count': int(len(b_idx)),
        'source_rows': int(len(rows)),
        'topics_hash': fingerprint(a_topics),
        'b_topics_hash': fingerprint(b_topics),
        'source_label_path': str(labels['path']),
        'source_label_sha256': labels['sha256'],
        'folds_sha256': folds_sha,
        'config_canonical_sha256': cfg_canonical_sha(cfg),
        'created_utc': utc_now(),
    }
    return {
        'domain': str(domain), 'fold': fold, 'topics': a_topics,
        'domains': [str(domain)] * len(a_topics),
        'y': y, 'R': R, 'H': H,
        'row_fold': row_fold, 'a_fold': a_fold,
        'source_local_index': np.asarray(a_idx, dtype=np.int64),
        'topics_hash': meta['topics_hash'],
        'label_sha256': labels['sha256'],
        'folds_sha256': folds_sha,
        'meta': meta,
        'b_topics': b_topics,
    }


def write_a_label_views(source_root: Path | str, root: Path | str,
                        cfg: Mapping[str, Any], fold: int,
                        domains: Sequence[str]) -> dict:
    """把只读 Train 标签按折筛成 A-only 视图写入新运行根。"""
    src = _resolve_path(source_root)
    out_root = Path(root)
    fold = int(fold)
    domains = [str(d) for d in domains]
    if not domains:
        raise ValueError('domains 不能为空')
    out_dir = out_root / 'labels_A' / f'fold{fold}'
    files = {}
    for domain in domains:
        v = _build_a_domain_view(src, cfg, fold, domain)
        npz_path = out_dir / f'{domain}.npz'
        meta_path = out_dir / f'{domain}.meta.json'
        atomic_npz(
            npz_path,
            topics=np.asarray(v['topics'], dtype=np.str_),
            domains=np.asarray(v['domains'], dtype=np.str_),
            y=np.asarray(v['y'], dtype=np.uint8),
            R=np.asarray(v['R'], dtype=np.int32),
            H=np.asarray(v['H'], dtype=np.int32),
            a_only=np.asarray(True),
            a_fold=np.asarray(fold, dtype=np.int32),
            fold=np.asarray(fold, dtype=np.int32),
            domain=np.asarray(str(domain)),
            row_fold=np.asarray(v['row_fold'], dtype=np.int32),
            source_local_index=np.asarray(v['source_local_index'], dtype=np.int64),
            topics_hash=np.asarray(v['topics_hash']),
            label_sha256=np.asarray(v['label_sha256']),
            folds_sha256=np.asarray(v['folds_sha256']),
            schema=np.asarray(SCHEMA_LABEL_VIEW),
        )
        meta = dict(v['meta'])
        meta['npz_sha256'] = sha256_file(npz_path)
        atomic_json(meta_path, meta)
        files[domain] = {
            'npz': str(npz_path), 'meta': str(meta_path),
            'rows': int(len(v['topics'])), 'topics_hash': v['topics_hash'],
            'label_sha256': v['label_sha256'],
        }
    summary_meta = {
        'schema': SCHEMA_LABEL_META,
        'label_view_schema': SCHEMA_LABEL_VIEW,
        'fold': fold, 'domains': domains, 'scope': f'A_fold{fold}',
        'a_only': True,
        'files': files,
        'source_root': str(src),
        'created_utc': utc_now(),
    }
    atomic_json(out_dir / f'fold{fold}.meta.json', summary_meta)
    return summary_meta


def _label_view_dir(root: Path | str, fold: int) -> Path:
    return Path(root) / 'labels_A' / f'fold{int(fold)}'


def _expected_source_a_topics(cfg: Mapping[str, Any], fold: int,
                              domains: Sequence[str]) -> Optional[dict]:
    """若配置中的只读来源可用，返回每域期望 A topics 与 fold 映射，供读者强校验。"""
    candidates = []
    if cfg.get('_label_source_root'):
        candidates.append(_resolve_path(cfg['_label_source_root']))
    try:
        candidates.append(_cfg_source_root(cfg, 'S'))
    except Exception:  # noqa: BLE001
        pass
    try:
        candidates.append(_cfg_source_root(cfg, 'R'))
    except Exception:  # noqa: BLE001
        pass
    for root in candidates:
        if not (root / 'folds' / 'folds.json').is_file():
            continue
        if not all((root / 'shared' / 'train' / d / 'queries.json').is_file()
                   for d in domains):
            continue
        out = {}
        try:
            for d in domains:
                rows = _load_train_queries(root, cfg, d)
                fold_vals, _folds, _sha = _folds_per_row(root, cfg, d, rows)
                a_topics = [str(r['topic']) for r, f in zip(rows, fold_vals)
                            if int(f) != int(fold)]
                b_topics = [str(r['topic']) for r, f in zip(rows, fold_vals)
                            if int(f) == int(fold)]
                out[d] = {'a_topics': a_topics, 'a_set': set(a_topics),
                          'b_set': set(b_topics), 'n_a': len(a_topics)}
            return {'root': str(root), 'domains': out}
        except Exception:
            continue
    return None


def _validate_label_arrays(topics: list[str], y: np.ndarray, R: np.ndarray,
                           H: np.ndarray, where: str) -> None:
    if len(set(topics)) != len(topics):
        raise ValueError(f'{where}: topics 存在重复')
    n = len(topics)
    if y.ndim != 2 or y.shape != (n, POOL_SIZE):
        raise ValueError(f'{where}: y 形状 {y.shape} != {(n, POOL_SIZE)}')
    if ((y != 0) & (y != 1)).any():
        raise ValueError(f'{where}: y 含 0/1 之外的值')
    if R.shape != (n,) or H.shape != (n,):
        raise ValueError(f'{where}: R/H 形状错误')
    if (R < 0).any() or (H < 0).any():
        raise ValueError(f'{where}: R/H 含负值')
    if not np.array_equal(H, y.sum(axis=1, dtype=np.int32)):
        raise ValueError(f'{where}: H 与 y.sum 不一致')
    if (H > R).any():
        raise ValueError(f'{where}: 池内正例 H 超过全库正例 R')


def _read_a_domain_view(path: Path, meta_path: Path, cfg: Mapping[str, Any],
                        fold: int, domain: str,
                        expected: Optional[dict]) -> dict:
    if not path.is_file():
        raise FileNotFoundError(
            f'缺少 A-only 标签视图: {path}；请先运行 pipeline 的 labels 准备'
            f'（write_a_label_views(source_root, root, cfg, {int(fold)}, domains)）')
    meta = read_json(meta_path) if meta_path.is_file() else {}
    allowed_schemas = (None, SCHEMA_LABEL_META, SCHEMA_LABEL_VIEW,
                       'top100-ablation-a-label-view-v1',
                       'top100-ablation-a-labels-v1')
    if meta:
        if meta.get('schema') not in allowed_schemas:
            raise ValueError(f'{meta_path}: schema 错误 {meta.get("schema")!r}')
        if meta.get('domain') not in (None, str(domain)):
            raise ValueError(f'{meta_path}: domain={meta.get("domain")!r} != {domain!r}')
        if meta.get('fold') is not None and int(meta['fold']) != int(fold):
            raise ValueError(f'{meta_path}: fold={meta.get("fold")} != {int(fold)}')
        schema = meta.get('schema')
        if meta.get('a_only') is False or meta.get('b_rows_included', 0) not in (0, None):
            raise ValueError(f'{meta_path}: 缺少 A-only 证据（含 B 行标记）')
        if meta.get('a_only') is not True and schema not in (
                SCHEMA_LABEL_META, SCHEMA_LABEL_VIEW,
                'top100-ablation-a-label-view-v1',
                'top100-ablation-a-labels-v1'):
            raise ValueError(f'{meta_path}: 缺少 a_only=true 证据')
    with np.load(path, allow_pickle=False) as data:
        for key in ('topics', 'y', 'R', 'H'):
            if key not in data.files:
                raise ValueError(f'{path}: 缺少数组 {key}')
        topics = [str(t) for t in np.asarray(data['topics']).tolist()]
        y = np.asarray(data['y'], dtype=np.uint8)
        R = np.asarray(data['R'], dtype=np.int32)
        H = np.asarray(data['H'], dtype=np.int32)
        has_a_only = 'a_only' in data.files
        a_only = None
        if has_a_only:
            a_only = bool(np.asarray(data['a_only']).reshape(-1)[0])
        a_fold_val = None
        if 'a_fold' in data.files:
            a_fold_val = int(np.asarray(data['a_fold']).reshape(-1)[0])
        fold_arr = (np.asarray(data['fold'], dtype=np.int32)
                    if 'fold' in data.files else None)
        row_fold = (np.asarray(data['row_fold'], dtype=np.int32)
                    if 'row_fold' in data.files else None)
        domain_val = (_json_loads_or_str(data['domain'])
                      if 'domain' in data.files else None)
        digest_val = (_json_loads_or_str(data['a_label_digest'])
                      if 'a_label_digest' in data.files else None)
        stored_topics_hash = (str(_json_loads_or_str(data['topics_hash']))
                              if 'topics_hash' in data.files else None)
        stored_label_sha = None
        for sha_key in ('label_sha256', 'source_label_sha256', 'source_sha256'):
            if sha_key in data.files:
                stored_label_sha = str(_json_loads_or_str(data[sha_key]))
                break
    _validate_label_arrays(topics, y, R, H, str(path))
    # A-only 元数据核验。
    if has_a_only and a_only is not True:
        raise ValueError(f'{path}: a_only 非真')
    if a_fold_val is not None and a_fold_val != int(fold):
        raise ValueError(f'{path}: a_fold={a_fold_val} != {int(fold)}')
    if fold_arr is not None:
        flat_folds = [int(x) for x in fold_arr.reshape(-1).tolist()]
        if flat_folds and any(x != int(fold) for x in flat_folds):
            raise ValueError(f'{path}: 视图 fold 值不全为 {int(fold)}')
        if len(flat_folds) not in (0, len(topics), 1):
            raise ValueError(f'{path}: 视图 fold 长度与 topics 不一致')
    if domain_val is not None and str(domain_val) != str(domain):
        raise ValueError(f'{path}: 视图 domain={domain_val!r} != {domain!r}')
    if row_fold is not None:
        if row_fold.shape != (len(topics),):
            raise ValueError(f'{path}: row_fold 形状错误')
        if bool((row_fold == int(fold)).any()):
            raise ValueError(f'{path}: 混入本折 B 行标签（row_fold=={int(fold)}）')
    if stored_topics_hash is not None and stored_topics_hash != fingerprint(topics):
        raise ValueError(f'{path}: topics_hash 与 topics 不一致')
    if meta.get('topics_hash') is not None and meta['topics_hash'] != fingerprint(topics):
        raise ValueError(f'{meta_path}: topics_hash 与 topics 不一致')
    for count_key in ('a_count', 'turns_A', 'row_count'):
        if meta.get(count_key) is not None and int(meta[count_key]) != len(topics):
            raise ValueError(f'{meta_path}: {count_key} 与 topics 数不一致')
    if meta.get('a_label_digest') is not None and digest_val is not None \
            and str(meta['a_label_digest']) != str(digest_val):
        raise ValueError(f'{meta_path}: a_label_digest 与 npz 不一致')
    meta_source_sha = (meta.get('source_label_sha256')
                       if meta.get('source_label_sha256') is not None
                       else meta.get('source_sha256'))
    if stored_label_sha is not None and meta_source_sha is not None \
            and stored_label_sha != str(meta_source_sha):
        raise ValueError(f'{path}: source label sha 与 meta 不一致')
    verified_source = False
    source_root = None
    if expected is not None:
        source_root = expected.get('root')
        exp = expected['domains'][str(domain)]
        got = set(topics)
        leak = sorted(got & exp['b_set'])
        if leak:
            raise ValueError(f'{path}: 发现 {len(leak)} 个本折 B 行标签（如 {leak[:3]}）')
        extra = sorted(got - exp['a_set'])
        missing = sorted(exp['a_set'] - got)
        if extra or missing:
            raise ValueError(
                f'{path}: A-only 话题集合不完整/越界 extra={extra[:3]} '
                f'missing={missing[:3]}')
        verified_source = True
    else:
        schema = meta.get('schema') if meta else None
        evidence = ((has_a_only and a_only is True)
                    or (meta.get('a_only') is True
                        and meta.get('b_rows_included', 0) in (0, None))
                    or (meta.get('a_only') is True
                        and meta.get('scope') == f'A_fold{int(fold)}')
                    or (schema in ('top100-ablation-a-label-view-v1',
                                   'top100-ablation-a-labels-v1',
                                   SCHEMA_LABEL_META, SCHEMA_LABEL_VIEW)
                        and meta.get('fold') is not None
                        and int(meta['fold']) == int(fold)))
        if not evidence:
            raise ValueError(
                f'{path}: 既无法用只读来源核验，也缺少 a_only/A_fold 标记；拒绝加载')
    return {
        'domain': str(domain), 'fold': int(fold),
        'topics': topics, 'topic_to_row': {t: i for i, t in enumerate(topics)},
        'y': y, 'R': R, 'H': H, 'row_fold': row_fold,
        'meta': meta, 'path': str(path),
        'sha256': sha256_file(path),
        'topics_hash': fingerprint(topics),
        'label_sha256': stored_label_sha or meta_source_sha,
        'a_label_digest': digest_val,
        'a_only': True,
    }


def load_a_label_view(root: Path | str, cfg: Mapping[str, Any], fold: int,
                      domains: Sequence[str]) -> dict:
    """读取 pipeline 写入的 A-only 标签视图；缺失或混入 B 行直接失败。"""
    fold = int(fold)
    domains = [str(d) for d in domains]
    base = _label_view_dir(root, fold)
    expected = _expected_source_a_topics(cfg, fold, domains)
    by_domain = {}
    missing_files = []
    for d in domains:
        npz_path = base / f'{d}.npz'
        if not npz_path.is_file():
            missing_files.append(str(npz_path))
            continue
        meta_path = base / f'{d}.meta.json'
        by_domain[d] = _read_a_domain_view(
            npz_path, meta_path, cfg, fold, d,
            expected if expected is not None else None)
    if missing_files:
        raise FileNotFoundError(
            f'缺少 A-only 标签视图（fold{fold}）: {missing_files[:3]}'
            f'{" ..." if len(missing_files) > 3 else ""}；请先运行 pipeline 创建 '
            f'{base}/<domain>.npz')
    digest_payload = {
        d: {
            'topics_hash': v['topics_hash'],
            'y_sha': fingerprint(np.asarray(v['y']).tolist()),
            'R_sha': fingerprint(np.asarray(v['R']).tolist()),
            'H_sha': fingerprint(np.asarray(v['H']).tolist()),
        }
        for d, v in by_domain.items()
    }
    total = sum(len(v['topics']) for v in by_domain.values())
    out = {
        'schema': SCHEMA_LABEL_VIEW,
        'fold': fold,
        'domains': domains,
        'by_domain': by_domain,
        'total_rows': int(total),
        'a_only': True,
        'verified_against_source': bool(expected is not None),
        'source_root': expected.get('root') if expected is not None else None,
        'label_view_sha256': fingerprint(digest_payload),
        'view_root': str(base),
    }
    return out


def load_a_labels_for_fold(source_root: Path | str, cfg: Mapping[str, Any],
                           fold: int, domains: Sequence[str],
                           root: Optional[Path | str] = None,
                           write: bool = False) -> dict:
    """兼容入口：优先读取已有 A-only 视图，否则只在内存构建 A 行（绝不含 B 行）。"""
    fold = int(fold)
    domains = [str(d) for d in domains]
    if root is not None:
        base = _label_view_dir(root, fold)
        if all((base / f'{d}.npz').is_file() for d in domains):
            return load_a_label_view(root, cfg, fold, domains)
        if write:
            write_a_label_views(source_root, root, cfg, fold, domains)
            return load_a_label_view(root, cfg, fold, domains)
    src = _resolve_path(source_root)
    by_domain = {}
    for d in domains:
        v = _build_a_domain_view(src, cfg, fold, d)
        by_domain[d] = {
            'domain': d, 'fold': fold, 'topics': v['topics'],
            'topic_to_row': {t: i for i, t in enumerate(v['topics'])},
            'y': v['y'], 'R': v['R'], 'H': v['H'],
            'row_fold': v['row_fold'], 'meta': v['meta'],
            'topics_hash': v['topics_hash'],
            'label_sha256': v['label_sha256'],
            'a_only': True, 'path': None, 'sha256': None,
        }
    digest_payload = {
        d: {
            'topics_hash': v['topics_hash'],
            'y_sha': fingerprint(np.asarray(v['y']).tolist()),
            'R_sha': fingerprint(np.asarray(v['R']).tolist()),
            'H_sha': fingerprint(np.asarray(v['H']).tolist()),
        }
        for d, v in by_domain.items()
    }
    return {
        'schema': SCHEMA_LABEL_VIEW,
        'fold': fold,
        'domains': domains,
        'by_domain': by_domain,
        'total_rows': int(sum(len(v['topics']) for v in by_domain.values())),
        'a_only': True,
        'verified_against_source': True,
        'source_root': str(src),
        'label_view_sha256': fingerprint(digest_payload),
        'view_root': None,
        'built_in_memory': True,
    }


# --------------------------------------------------------------------------- 消融 SetRank 模型

def _normalize_gate_mode(value: Any) -> str:
    mode = str(value or 'original')
    if mode in ('original', 'net', 'default'):
        return 'original'
    if mode in ('const_one', 'one', 'const1'):
        return 'const_one'
    raise ValueError(f'未知 gate_mode: {value!r}')


def _normalize_anchor_mode(value: Any) -> str:
    mode = str(value or 'original')
    if mode in ('original', 'dynamic', 'default'):
        return 'original'
    if mode in ('equal_weight', 'equal', 'mean'):
        return 'equal_weight'
    raise ValueError(f'未知 anchor_mode: {value!r}')


class AblationSetRankMLP(JS.SetRankMLP):
    """支持历史门恒为 1 与锚点等权平均的 SetRank 模型子类。

    架构、参数形状、优化与普通 SetRankMLP 完全一致；仅按 `gate_mode` /
    `anchor_mode` 改写前向中的门控值或 `_dynamic_anchor` 计算。
    """

    def __init__(self, input_dim: int, d_model: int = 128, n_heads: int = 4,
                 n_layers: int = 2, dropout: float = 0.15,
                 dynamic_anchor: bool = False, history_gate: bool = False,
                 anchor_gate_dim: int = 0, history_gate_dim: int = 0,
                 memory_indices: Sequence[int] | None = None,
                 gate_hidden: int = 16,
                 arch_meta: Mapping[str, Any] | None = None,
                 gate_mode: str = 'original',
                 anchor_mode: str = 'original'):
        gate_mode_n = _normalize_gate_mode(gate_mode)
        anchor_mode_n = _normalize_anchor_mode(anchor_mode)
        if gate_mode_n == 'const_one' and not bool(history_gate):
            raise ValueError('gate_mode=const_one 需要 history_gate=True')
        if anchor_mode_n == 'equal_weight' and not bool(dynamic_anchor):
            raise ValueError('anchor_mode=equal_weight 需要 dynamic_anchor=True')
        super().__init__(
            input_dim=input_dim, d_model=d_model, n_heads=n_heads,
            n_layers=n_layers, dropout=dropout,
            dynamic_anchor=dynamic_anchor, history_gate=history_gate,
            anchor_gate_dim=anchor_gate_dim,
            history_gate_dim=history_gate_dim,
            memory_indices=memory_indices, gate_hidden=gate_hidden,
            arch_meta=arch_meta,
        )
        self.gate_mode = gate_mode_n
        self.anchor_mode = anchor_mode_n
        self.arch_meta.update({
            'ranker_schema': SCHEMA_MODEL,
            'ablation_ranker': True,
            'gate_mode': self.gate_mode,
            'anchor_mode': self.anchor_mode,
            'history_gate_const_one': bool(self.gate_mode == 'const_one'),
            'anchor_equal_weight': bool(self.anchor_mode == 'equal_weight'),
        })

    def _dynamic_anchor(self, anchors: Any, anchor_mask: Any,
                        anchor_gate_ctx: Any) -> Any:
        if self.anchor_mode == 'equal_weight':
            if anchors is None or anchor_mask is None:
                raise ValueError('等权锚点需要 anchors 与 anchor_mask')
            mask = anchor_mask.to(dtype=torch.bool)
            if anchors.shape != mask.shape:
                raise ValueError('等权锚点要求 anchors 与 anchor_mask 形状一致')
            safe = torch.where(mask, anchors, torch.zeros_like(anchors))
            counts = mask.sum(dim=-1).to(dtype=anchors.dtype)
            sums = safe.sum(dim=-1)
            out = sums / counts.clamp_min(1.0)
            return torch.where(counts > 0, out, torch.zeros_like(out))
        return super()._dynamic_anchor(anchors, anchor_mask, anchor_gate_ctx)

    def _gate_values(self, x: Any, history_gate_ctx: Any) -> Any:
        if self.gate_mode == 'const_one':
            return torch.ones((x.shape[0], 1), dtype=x.dtype, device=x.device)
        if history_gate_ctx is None:
            raise ValueError('历史门控模型缺少 history_gate_ctx')
        return torch.sigmoid(self.history_gate_net(history_gate_ctx))

    def forward(self, x: Any, anchors: Any = None, anchor_mask: Any = None,
                anchor_gate_ctx: Any = None, history_gate_ctx: Any = None) -> Any:
        JS._require_torch()
        if x.ndim != 3:
            raise ValueError(f'输入必须为 (B,K,D)，收到 {tuple(x.shape)}')
        if self.history_gate_enabled:
            gate = self._gate_values(x, history_gate_ctx)  # (B, 1)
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


def prepare_ablation_prepared(bundle: Mapping[str, Any], cfg: Mapping[str, Any],
                              *, loss_mode: Optional[str] = None,
                              loss_weights: Mapping[str, Any] | None = None) -> dict:
    """按消融后的门控状态预处理输入；关闭门控时与 adaptive_prior 架构对齐。"""
    gate_cols = [str(c) for c in (bundle.get('history_gate_columns') or [])]
    gate_enabled = bundle.get('history_gate_enabled')
    if gate_enabled is None:
        gate_enabled = len(gate_cols) > 0
    gate_enabled = bool(gate_enabled)
    if gate_enabled and not gate_cols:
        raise ValueError('history_gate_enabled=True 但 history_gate_columns 为空')
    if gate_enabled and not [str(c) for c in (bundle.get('memory_columns') or [])]:
        raise ValueError('history_gate_enabled=True 但 memory_columns 为空')
    prep_method = 'ndcg_gain' if gate_enabled else 'adaptive_prior'
    actual_loss = str(loss_mode) if loss_mode is not None else 'ndcg_gain'
    prepared = JS.prepare_inputs(
        bundle, prep_method, legacy_config(cfg),
        loss_mode=actual_loss, loss_weights=loss_weights)
    prepared['ablation_gate_enabled'] = bool(gate_enabled)
    prepared['ablation_prep_method'] = prep_method
    return prepared


def build_ablation_setrank_model(prepared: Mapping[str, Any], cfg: Mapping[str, Any],
                                 *, gate_mode: str = 'original',
                                 anchor_mode: str = 'original',
                                 method_id: str = 'ndcg_gain',
                                 arch_meta_extra: Mapping[str, Any] | None = None
                                 ) -> AblationSetRankMLP:
    gate_mode_n = _normalize_gate_mode(gate_mode)
    anchor_mode_n = _normalize_anchor_mode(anchor_mode)
    tr = cfg['train']
    arch_meta: dict[str, Any] = {
        'method_id': str(method_id),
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
    model = AblationSetRankMLP(
        input_dim=int(prepared['input_dim']),
        d_model=int(tr['hidden_dim']),
        n_heads=int(tr['heads']),
        n_layers=int(tr['layers']),
        dropout=float(tr['dropout']),
        dynamic_anchor=bool(prepared['dynamic_anchor']),
        history_gate=bool(prepared['history_gate_enabled']),
        anchor_gate_dim=int(prepared['anchor_gate_dim']),
        history_gate_dim=int(prepared['history_gate_dim']),
        memory_indices=list(prepared['memory_indices']),
        gate_hidden=int(cfg.get('dynamic_anchor', {}).get('gate_hidden', 16)),
        arch_meta=arch_meta,
        gate_mode=gate_mode_n,
        anchor_mode=anchor_mode_n,
    )
    return model


def _peak_gpu_gb(device: Any) -> float:
    try:
        if torch is not None and torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated()) / 1e9
    except Exception:  # noqa: BLE001
        pass
    return 0.0


def _reset_peak_gpu(device: Any) -> None:
    try:
        if torch is not None and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:  # noqa: BLE001
        pass


def _train_ablation_setrank(bundle: Mapping[str, Any], cfg: Mapping[str, Any],
                            seed: int, device: Any = 'cpu',
                            save_dir: Path | str | None = None,
                            loss_mode: str = 'ndcg_gain',
                            loss_weights: Mapping[str, Any] | None = None,
                            method_label: str | None = None,
                            gate_mode: str = 'original',
                            anchor_mode: str = 'original',
                            method_id: str = 'ndcg_gain',
                            epochs: int | None = None) -> tuple[AblationSetRankMLP, dict]:
    """固定协议的 SetRank 训练循环，模型为 AblationSetRankMLP。"""
    JS._require_torch()
    legacy = legacy_config(cfg)
    dev = JS._resolve_device(device)
    actual_loss_mode = JS._validate_loss_mode(str(loss_mode))
    is_new_loss = actual_loss_mode in JS.NEW_LOSS_MODES
    normalized_weights = (JS.normalize_loss_weights(loss_weights)
                          if is_new_loss else None)
    prepared = prepare_ablation_prepared(
        bundle, legacy, loss_mode=actual_loss_mode,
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
        weights = JS.inverse_domain_turn_weights(domains)
    else:
        weights = np.ones(n, dtype=np.float32)

    torch.manual_seed(int(seed))
    if dev.type == 'cuda':
        torch.cuda.manual_seed_all(int(seed))
    rng = np.random.default_rng(int(seed))

    target_function = (JS.loss_target_function(actual_loss_mode, normalized_weights)
                       if is_new_loss else
                       JS.loss_target_function(actual_loss_mode))
    arch_extra: dict[str, Any] = {
        'method_id': str(method_id),
        'target_function': target_function,
        'valid_positive_turns': valid_positive_turns,
        'ranker_ablation': bundle.get('ablation_mode'),
        'gate_mode': _normalize_gate_mode(gate_mode),
        'anchor_mode': _normalize_anchor_mode(anchor_mode),
        'ablation_feature_hash': bundle.get('feature_hash'),
        'input_feature_hash': bundle.get('input_feature_hash', bundle.get('feature_hash')),
        'source_feature_hash': bundle.get('source_feature_hash'),
        'tree_feature_hash': bundle.get('tree_feature_hash'),
        'tree_changed': bool(bundle.get('tree_changed', False)),
        'label_view_sha256': bundle.get('label_view_sha256'),
        'label_topics_hash': bundle.get('label_topics_hash'),
    }
    if is_new_loss:
        arch_extra.update({
            'loss_mode': actual_loss_mode,
            'loss_weights': dict(normalized_weights),
            'target_function': target_function,
        })
    if method_label is not None:
        arch_extra['method_label'] = str(method_label)
    model = build_ablation_setrank_model(
        prepared, legacy, gate_mode=gate_mode, anchor_mode=anchor_mode,
        method_id=method_id, arch_meta_extra=arch_extra).to(dev)

    tr = legacy['train']
    n_epochs = int(epochs if epochs is not None else tr['epochs'])
    batch_queries = int(tr['batch_queries'])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(tr['learning_rate']),
        weight_decay=float(tr['weight_decay']))
    history: list[dict[str, Any]] = []
    optimizer_steps = 0
    total_batches = 0
    _reset_peak_gpu(dev)
    started = time.perf_counter()
    for epoch in range(1, n_epochs + 1):
        model.train()
        order = rng.permutation(n)
        loss_total, batches, seen = 0.0, 0, 0
        for start in range(0, n, batch_queries):
            idx = order[start:start + batch_queries]
            tensors = JS._tensorize_batch(prepared, idx, dev)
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
            loss = JS.listwise_loss(
                scores, by, bR, loss_mode=actual_loss_mode,
                sample_weights=bw, loss_weights=normalized_weights)
            if loss.requires_grad and float(loss.detach().item()) != 0.0:
                loss.backward()
                optimizer.step()
                optimizer_steps += 1
            loss_total += float(loss.detach().item()) * len(idx)
            batches += 1
            total_batches += 1
            seen += len(idx)
        history.append({
            'epoch': epoch,
            'train_loss': loss_total / max(seen, 1),
            'queries': int(seen),
            'batches': batches,
        })
    train_seconds = time.perf_counter() - started
    peak_gpu = _peak_gpu_gb(dev)
    model.eval()
    model.arch_meta['trained_epochs'] = n_epochs
    model.arch_meta['optimizer_steps'] = optimizer_steps
    model.arch_meta['steps'] = optimizer_steps

    label = str(method_label) if method_label is not None else str(method_id)
    sigs = {
        'query_hash': prepared.get('query_hash', bundle.get('query_hash')),
        'candidate_hash': prepared.get('candidate_hash', bundle.get('candidate_hash')),
        'feature_hash': JS._feature_hash(bundle, prepared),
        'input_feature_hash': bundle.get('input_feature_hash', bundle.get('feature_hash')),
        'source_feature_hash': bundle.get('source_feature_hash'),
        'tree_feature_hash': bundle.get('tree_feature_hash'),
        'config_canonical_sha': cfg_canonical_sha(legacy),
        'label_view_sha256': bundle.get('label_view_sha256'),
        'git_sha': git_sha(),
    }
    meta: dict[str, Any] = {
        'schema': JS.SCHEMA_CHECKPOINT,
        'ablation_schema': SCHEMA_MODEL,
        'method_id': str(method_id),
        'method_label': label,
        'seed': int(seed),
        'arch': dict(model.arch_meta),
        'feature_hash': sigs['feature_hash'],
        'query_hash': sigs['query_hash'],
        'candidate_hash': sigs['candidate_hash'],
        'epochs': n_epochs,
        'history': history,
        'train_seconds': train_seconds,
        'seconds': train_seconds,
        'peak_gpu_gb': peak_gpu,
        'peak_memory_gb': peak_gpu,
        'optimizer_steps': optimizer_steps,
        'steps': optimizer_steps,
        'batches': total_batches,
        'loss_mode': actual_loss_mode,
        'target_function': target_function,
        'valid_positive_turns': valid_positive_turns,
        'ranker_ablation': bundle.get('ablation_mode'),
        'gate_mode': _normalize_gate_mode(gate_mode),
        'anchor_mode': _normalize_anchor_mode(anchor_mode),
        'python': sys.version,
        'sigs': sigs,
        'created_utc': utc_now(),
    }
    if is_new_loss:
        meta['loss_weights'] = dict(normalized_weights)
    if method_label is not None:
        meta['method_label'] = str(method_label)
    out_paths: dict[str, Any] = {}
    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        ckpt = JS.save_setrank_checkpoint(
            model, out / f'setrank_{label}_seed{int(seed)}.pt', meta)
        log_path = atomic_json(
            out / f'training_log_{label}_seed{int(seed)}.json', meta)
        out_paths = {
            'save_dir': str(out),
            'checkpoint': str(ckpt),
            'checkpoint_sha256': sha256_file(ckpt),
            'training_log': str(log_path),
            'training_log_sha256': sha256_file(log_path),
        }
    meta = dict(meta)
    meta['paths'] = out_paths
    return model, meta


def predict_ablation_setrank(model: Any, bundle: Mapping[str, Any],
                             cfg: Mapping[str, Any], device: Any = 'cpu',
                             batch_queries: int = 64,
                             loss_mode: str = 'ndcg_gain') -> np.ndarray:
    JS._require_torch()
    legacy = legacy_config(cfg)
    dev = JS._resolve_device(device)
    prepared = prepare_ablation_prepared(bundle, legacy, loss_mode=loss_mode)
    model = model.to(dev)
    model.eval()
    n, k = prepared['n_queries'], prepared['n_candidates']
    out = np.zeros((n, k), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n, batch_queries):
            idx = np.arange(start, min(start + batch_queries, n))
            tensors = JS._tensorize_batch(prepared, idx, dev)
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


def load_ablation_setrank_checkpoint(path: Path | str,
                                     map_location: Any = 'cpu'
                                     ) -> tuple[AblationSetRankMLP, dict]:
    JS._require_torch()
    try:
        payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    except TypeError:  # 旧 torch 无 weights_only 参数
        payload = torch.load(Path(path), map_location=map_location)
    meta = payload['meta']
    arch = meta['arch']
    model = AblationSetRankMLP(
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
        gate_mode=str(arch.get('gate_mode', 'original')),
        anchor_mode=str(arch.get('anchor_mode', 'original')),
    )
    model.load_state_dict(payload['state_dict'])
    model.eval()
    return model, meta


# --------------------------------------------------------------------------- 旧 LightGBM 缓存与复用校验

def _try_cfg_source_root(cfg: Mapping[str, Any], key: str) -> Optional[Path]:
    try:
        return _cfg_source_root(cfg, key)
    except Exception:  # noqa: BLE001
        return None


def find_source_lgbm_meta(source_root: Path | str, cfg: Mapping[str, Any],
                          fold: int) -> Path:
    candidates = []
    if source_root is not None:
        candidates.append(_resolve_path(source_root) / 'models' / 'oof' / 'joint_rerank'
                          / f'fold{int(fold)}' / 'lgbm')
    for key in ('S', 'R'):
        r = _try_cfg_source_root(cfg, key)
        if r is not None:
            candidates.append(r / 'models' / 'oof' / 'joint_rerank'
                              / f'fold{int(fold)}' / 'lgbm')
    seen = set()
    for d in candidates:
        if str(d) in seen:
            continue
        seen.add(str(d))
        p = d / 'lgbm_joint_rerank_meta.json'
        if p.is_file():
            return p
    raise FileNotFoundError(
        f'缺少源 LightGBM meta（fold{int(fold)}），已查: {[str(c) for c in candidates]}')


def verify_tree_signature_against_source(bundle: Mapping[str, Any],
                                         source_root: Path | str,
                                         cfg: Mapping[str, Any],
                                         fold: int) -> dict:
    """核验待复用树模型的列、掩码通道与特征哈希与源 meta 完全一致。"""
    meta_path = find_source_lgbm_meta(source_root, cfg, fold)
    meta = read_json(meta_path)
    if meta.get('schema') not in (None, 'joint-lgbm-lambdarank-v1'):
        raise ValueError(f'{meta_path}: schema 错误 {meta.get("schema")!r}')
    sig = tree_feature_signature(bundle)
    raw_columns = meta.get('raw_columns')
    if raw_columns is None:
        raw_columns = meta.get('columns')
    if list(raw_columns or []) != sig['raw_columns']:
        raise ValueError(
            f'{meta_path}: raw_columns 与当前树输入不一致');
    if 'feature_names' in meta and list(meta['feature_names']) != sig['feature_names']:
        raise ValueError(f'{meta_path}: feature_names 与当前树输入掩码通道不一致')
    if str(meta.get('feature_hash')) != sig['feature_hash']:
        raise ValueError(
            f'{meta_path}: feature_hash {meta.get("feature_hash")} != {sig["feature_hash"]}')
    meta_seeds = meta.get('seeds')
    if meta_seeds is not None and list(meta_seeds) != [42, 43, 44]:
        raise ValueError(f'{meta_path}: 源 LGBM seeds {meta_seeds} != [42,43,44]')
    return {
        'meta_path': str(meta_path),
        'meta_sha256': sha256_file(meta_path),
        'raw_columns_match': True,
        'feature_names_match': True,
        'feature_hash_match': True,
        'feature_hash': sig['feature_hash'],
        'raw_columns': sig['raw_columns'],
        'seeds': list(meta_seeds) if meta_seeds is not None else [42, 43, 44],
        'checked': True,
    }


def load_reused_lgbm_scores(cfg: Mapping[str, Any], fold: int,
                            b_bundle: Mapping[str, Any], domains: Sequence[str],
                            seeds: Sequence[int]) -> tuple[np.ndarray, dict]:
    """从只读 R 缓存读取旧 LGBM 种子分数，按 B 行域/话题对齐并核验结构。"""
    r_root = _cfg_source_root(cfg, 'R')
    seeds = [int(s) for s in seeds]
    seed_to_axis = {42: 0, 43: 1, 44: 2}
    for s in seeds:
        if s not in seed_to_axis:
            raise ValueError(f'旧 LGBM 缓存仅支持种子 42/43/44，收到 {s}')
    topics_b = [str(t) for t in b_bundle['topics']]
    domains_b = [str(d) for d in b_bundle['domains']]
    n_b = len(topics_b)
    if len(domains_b) != n_b:
        raise ValueError('b_bundle topics/domains 长度不一致')
    out = np.full((len(seeds), n_b, POOL_SIZE), np.nan, dtype=np.float32)
    filled = np.zeros(n_b, dtype=bool)
    cache_audit: dict[str, dict] = {}
    for domain in domains:
        rows = [i for i, d in enumerate(domains_b) if d == str(domain)]
        if not rows:
            cache_audit[str(domain)] = {'rows': 0, 'skipped': True}
            continue
        path = (r_root / 'cache' / 'lgbm_replay' / 'train'
                / f'fold{int(fold)}' / f'{domain}.npz')
        if not path.is_file():
            raise FileNotFoundError(f'缺少旧 LGBM 重放缓存: {path}')
        with np.load(path, allow_pickle=False) as z:
            for key in ('topics', 'lgbm_seed_scores'):
                if key not in z.files:
                    raise ValueError(f'{path}: 缺少数组 {key}')
            cache_topics = [str(t) for t in np.asarray(z['topics']).tolist()]
            lg = np.asarray(z['lgbm_seed_scores'], dtype=np.float32)
            if 'fused' in z.files:
                fused = np.asarray(z['fused'], dtype=np.float32)
                if fused.shape != (len(cache_topics), POOL_SIZE) or not np.isfinite(fused).all():
                    raise ValueError(f'{path}: fused 形状/数值错误')
        if len(cache_topics) != len(set(cache_topics)):
            raise ValueError(f'{path}: cache topics 重复')
        expected_topics = [topics_b[i] for i in rows]
        if len(cache_topics) != len(expected_topics) or set(cache_topics) != set(expected_topics):
            missing = sorted(set(expected_topics) - set(cache_topics))[:3]
            extra = sorted(set(cache_topics) - set(expected_topics))[:3]
            raise ValueError(
                f'{path}: B 话题集合与缓存不一致 missing={missing} extra={extra}')
        if lg.shape != (3, len(cache_topics), POOL_SIZE):
            raise ValueError(f'{path}: lgbm_seed_scores 形状 {lg.shape} 错误')
        if not np.isfinite(lg).all():
            raise ValueError(f'{path}: lgbm_seed_scores 含非有限值')
        cache_index = {t: i for i, t in enumerate(cache_topics)}
        for out_axis, seed in enumerate(seeds):
            src_axis = seed_to_axis[seed]
            for row_i in rows:
                topic = topics_b[row_i]
                out[out_axis, row_i, :] = lg[src_axis, cache_index[topic], :]
                filled[row_i] = True
        cache_audit[str(domain)] = {
            'path': str(path), 'sha256': sha256_file(path),
            'rows': len(rows), 'cache_rows': len(cache_topics),
            'topics_hash': fingerprint(expected_topics),
            'seeds_axis': [42, 43, 44],
        }
    if not filled.all():
        missing = [topics_b[i] for i in range(n_b) if not filled[i]][:5]
        raise ValueError(f'旧 LGBM 缓存未覆盖全部 B 行，如 {missing}')
    if not np.isfinite(out).all():
        raise ValueError('对齐后的旧 LGBM 种子分数含非有限值')
    return out, {
        'tree_reused': True,
        'cache_root': str(r_root / 'cache' / 'lgbm_replay' / 'train'
                          / f'fold{int(fold)}'),
        'seeds': seeds,
        'files': cache_audit,
        'rows_B': int(n_b),
    }


# --------------------------------------------------------------------------- 折内训练/预测

def _fold_model_dir(root: Path | str, row_id: str, fold: int) -> Path:
    return Path(root) / 'models' / str(row_id) / f'fold{int(fold)}'


def _score_fold_dir(root: Path | str, row_id: str, fold: int) -> Path:
    return Path(root) / 'scores' / str(row_id) / 'ranker' / f'fold{int(fold)}'


def _score_merged_dir(root: Path | str, row_id: str) -> Path:
    return Path(root) / 'scores' / str(row_id) / 'ranker'


def _align_a_labels(label_view: Mapping[str, Any], data: Mapping[str, Any],
                    idx_a: np.ndarray, idx_b: np.ndarray, fold: int) -> dict:
    """按 data 顺序为 A 行装配标签；B 行绝不进入返回对象。"""
    by_domain = label_view['by_domain']
    y_list, R_list, H_list = [], [], []
    rows_by_domain: dict[str, int] = {}
    for gi in idx_a.tolist():
        d = str(data['domains'][int(gi)])
        topic = str(data['topics'][int(gi)])
        if d not in by_domain:
            raise ValueError(f'A 标签视图缺少域 {d}')
        dom = by_domain[d]
        pos = dom['topic_to_row'].get(topic)
        if pos is None:
            raise ValueError(f'{d}/{topic}: A 行缺少 A 标签（视图不完整或混入 B）')
        y_list.append(dom['y'][pos])
        R_list.append(int(dom['R'][pos]))
        H_list.append(int(dom['H'][pos]))
        rows_by_domain[d] = rows_by_domain.get(d, 0) + 1
    # 反向核验：本折 B 行（按 domain+topic 主键）不得进入 A 标签装配。
    a_keys = {(str(data['domains'][int(i)]), str(data['topics'][int(i)]))
              for i in idx_a.tolist()}
    b_keys = {(str(data['domains'][int(i)]), str(data['topics'][int(i)]))
              for i in idx_b.tolist()}
    if a_keys & b_keys:
        raise RuntimeError('A/B 数据行 (domain, topic) 交集非空')
    b_topics_by_domain: dict[str, set[str]] = {}
    for d, t in b_keys:
        b_topics_by_domain.setdefault(d, set()).add(t)
    for d, dom in by_domain.items():
        leak = sorted(set(dom['topics']) & b_topics_by_domain.get(str(d), set()))
        if leak:
            raise ValueError(f'{d}: A 标签视图含本折 B 行 topic（如 {leak[:3]}）')
    labels = {
        'y': np.asarray(y_list, dtype=np.uint8),
        'R': np.asarray(R_list, dtype=np.int32),
        'H': np.asarray(H_list, dtype=np.int32),
    }
    if labels['y'].shape[0] != len(idx_a):
        raise RuntimeError('对齐后的 A 标签行数与 A 索引不一致')
    return {
        'labels': labels,
        'rows_by_domain': rows_by_domain,
        'label_view_sha256': label_view.get('label_view_sha256'),
        'label_topics_hash': fingerprint([
            [str(data['domains'][int(i)]), str(data['topics'][int(i)])]
            for i in idx_a.tolist()]),
        'a_rows': int(len(idx_a)),
        'b_rows': int(len(idx_b)),
    }


def _fold_signature(root: Path, cfg: Mapping[str, Any], source_root: Path | str,
                    row_id: str, mode: str, fold: int, domains: Sequence[str],
                    seeds: Sequence[int], full_bundle: Mapping[str, Any],
                    label_view: Mapping[str, Any]) -> str:
    s_root = _resolve_path(source_root)
    s_frozen = s_root / 'freeze' / 'frozen.json'
    r_root = _try_cfg_source_root(cfg, 'R')
    r_frozen = (r_root / 'freeze' / 'frozen.json') if r_root is not None else None
    payload = {
        'schema': 'top100-ablation-ranker-fold-sig-v1',
        'row_id': str(row_id),
        'mode': str(mode),
        'fold': int(fold),
        'domains': [str(d) for d in domains],
        'seeds': [int(s) for s in seeds],
        'source_root': str(s_root),
        'source_frozen_sha256': sha256_file(s_frozen) if s_frozen.is_file() else None,
        'R_root': str(r_root) if r_root is not None else None,
        'R_frozen_sha256': (sha256_file(r_frozen)
                            if r_frozen is not None and r_frozen.is_file() else None),
        'source_feature_hash': full_bundle.get('source_feature_hash'),
        'input_feature_hash': full_bundle.get('input_feature_hash',
                                              full_bundle.get('feature_hash')),
        'tree_feature_hash': full_bundle.get('tree_feature_hash'),
        'tree_changed': bool(full_bundle.get('tree_changed')),
        'label_view_sha256': label_view.get('label_view_sha256'),
        'config_canonical_sha': cfg_canonical_sha(cfg),
        'git_sha': git_sha(),
    }
    return fingerprint(payload)


def _artifact_record(root: Path, path: Path | str) -> dict:
    p = Path(path)
    if not p.is_absolute():
        if not p.is_file() and (root / p).is_file():
            p = root / p
    if not p.is_file():
        raise FileNotFoundError(f'产物缺失: {p}')
    try:
        rel = p.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel = str(p.resolve())
    return {'path': rel, 'bytes': p.stat().st_size, 'sha256': sha256_file(p)}


def _artifacts_valid(root: Path, artifacts: Sequence[Mapping[str, Any]]) -> bool:
    if not artifacts:
        return False
    for rec in artifacts:
        p = Path(str(rec.get('path', '')))
        if not p.is_absolute():
            if (root / p).is_file():
                p = root / p
            elif not p.is_file():
                return False
        if not p.is_file():
            return False
        if p.stat().st_size != int(rec.get('bytes', -1)):
            return False
        if sha256_file(p) != str(rec.get('sha256')):
            return False
    return True


def _write_score_domain(path: Path, *, topics: Sequence[str], domains: Sequence[str],
                        fold: int, fused_b: np.ndarray, fused_d: np.ndarray,
                        sr_b: np.ndarray, sr_d: np.ndarray, lgbm: np.ndarray,
                        seeds: Sequence[int], feature_hash: str,
                        source_feature_hash: Optional[str],
                        tree_feature_hash: Optional[str],
                        tree_reused: bool, meta: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(topics)
    meta_text = json.dumps(meta, ensure_ascii=False, sort_keys=True)
    atomic_npz(
        path,
        topics=np.asarray(list(topics), dtype=np.str_),
        domains=np.asarray(list(domains), dtype=np.str_),
        fold=np.full(n, int(fold), dtype=np.int32),
        x150=np.asarray(fused_b, dtype=np.float32),
        g150=np.asarray(fused_d, dtype=np.float32),
        setrank_seed_scores_B=np.asarray(sr_b, dtype=np.float32),
        setrank_seed_scores_D=np.asarray(sr_d, dtype=np.float32),
        lgbm_seed_scores=np.asarray(lgbm, dtype=np.float32),
        fused_B=np.asarray(fused_b, dtype=np.float32),
        fused_D=np.asarray(fused_d, dtype=np.float32),
        feature_hash=np.asarray(str(feature_hash)),
        input_feature_hash=np.asarray(str(feature_hash)),
        source_feature_hash=np.asarray(str(source_feature_hash or '')),
        tree_feature_hash=np.asarray(str(tree_feature_hash or '')),
        tree_reused=np.asarray(bool(tree_reused)),
        seeds=np.asarray([int(s) for s in seeds], dtype=np.int64),
        meta=np.asarray(meta_text),
    )
    meta_path = path.with_suffix('.meta.json')
    side = dict(meta)
    side['npz_sha256'] = sha256_file(path)
    atomic_json(meta_path, side)
    return {
        'npz': str(path), 'npz_sha256': side['npz_sha256'],
        'meta': str(meta_path), 'meta_sha256': sha256_file(meta_path),
        'rows': int(n),
    }


def train_predict_fold(root: Path | str, cfg: Mapping[str, Any],
                       source_root: Path | str, row_id: str, mode: str,
                       fold: int, domains: Sequence[str],
                       device: Any = 'cuda',
                       seeds: Sequence[int] = DEFAULT_SEEDS,
                       resume: bool = True) -> dict:
    """训练/打分一个 M 组消融条件的一个外折；仅读取 A_f 标签。"""
    enforce_offline_env()
    root = Path(root)
    fold = int(fold)
    mode = str(mode)
    if mode not in MODES:
        raise ValueError(f'未知 ranker_ablation: {mode!r}')
    domains = [str(d) for d in domains]
    if not domains:
        raise ValueError('domains 不能为空')
    seeds = [int(s) for s in seeds]
    if not seeds:
        raise ValueError('seeds 不能为空')
    if len(set(seeds)) != len(seeds):
        raise ValueError(f'seeds 存在重复: {seeds}')
    n_folds = int((cfg.get('folds') or {}).get('n', 5))
    if fold < 0 or fold >= n_folds:
        raise ValueError(f'fold 越界: {fold} not in [0,{n_folds})')
    from pipeline import joint_ranking as JP

    legacy = legacy_config(cfg)
    full_bundle = build_ablation_bundle(source_root, cfg, fold, domains, mode)
    audit = dict(full_bundle.get('audit') or {})
    tree_changed = bool(full_bundle.get('tree_changed'))
    idx_a = JP._select_indices(full_bundle, 'A', fold)
    idx_b = JP._select_indices(full_bundle, 'B', fold)
    if len(idx_a) + len(idx_b) != len(full_bundle['topics']):
        raise RuntimeError('A/B 行数未覆盖全部 Train 行')
    if len(set(idx_a.tolist()) & set(idx_b.tolist())) != 0:
        raise RuntimeError('A/B 索引存在交集')
    label_view = load_a_label_view(root, cfg, fold, domains)
    lab = _align_a_labels(label_view, full_bundle, idx_a, idx_b, fold)
    a_bundle = JP._slice_bundle(full_bundle, idx_a, labels=lab['labels'])
    b_bundle = JP._slice_bundle(full_bundle, idx_b, labels=None)
    if any(k in b_bundle for k in ('y', 'R', 'H')):
        raise RuntimeError('B bundle 不得携带标签')
    # 把消融元数据带到切片后的 bundle。
    for bundle in (a_bundle, b_bundle):
        for key in ('ablation_mode', 'ranker_ablation', 'gate_mode', 'anchor_mode',
                    'history_gate_enabled', 'tree_changed', 'source_feature_hash',
                    'input_feature_hash', 'tree_feature_hash', 'tree_raw_columns',
                    'label_view_sha256'):
            if key in full_bundle:
                bundle[key] = full_bundle[key]
        bundle['feature_hash'] = full_bundle.get('feature_hash')
        bundle['audit'] = audit
    a_bundle['label_view_sha256'] = label_view.get('label_view_sha256')
    a_bundle['label_topics_hash'] = lab['label_topics_hash']
    b_bundle['label_view_sha256'] = label_view.get('label_view_sha256')

    sig = _fold_signature(root, cfg, source_root, row_id, mode, fold, domains,
                          seeds, full_bundle, label_view)
    fold_dir = _fold_model_dir(root, row_id, fold)
    summary_path = fold_dir / 'summary.json'
    if resume and summary_path.is_file():
        try:
            prev = read_json(summary_path)
        except Exception:  # noqa: BLE001
            prev = None
        if (isinstance(prev, dict) and prev.get('signature') == sig
                and prev.get('status') in ('ok', 'skipped_resumed')
                and _artifacts_valid(root, prev.get('artifacts') or [])):
            out = dict(prev)
            out['status'] = 'skipped_resumed'
            out['resumed'] = True
            return out

    started_all = time.perf_counter()
    gate_mode = str(full_bundle.get('gate_mode', 'original'))
    anchor_mode = str(full_bundle.get('anchor_mode', 'original'))
    # 1) SetRank B / D 支逐种子训练与 B 行预测。
    sr_b_list: list[np.ndarray] = []
    sr_d_list: list[np.ndarray] = []
    model_records: dict[str, dict] = {}
    n_b = len(idx_b)
    for seed in seeds:
        seed_dir = fold_dir / f'seed{seed}'
        seed_dir.mkdir(parents=True, exist_ok=True)
        # B 支：ndcg_gain L0 损失。
        model_b, info_b = _train_ablation_setrank(
            a_bundle, legacy, seed, device=device, save_dir=seed_dir,
            loss_mode='ndcg_gain', loss_weights=None, method_label=None,
            gate_mode=gate_mode, anchor_mode=anchor_mode,
            method_id='ndcg_gain')
        scores_b = predict_ablation_setrank(model_b, b_bundle, legacy,
                                            device=device, loss_mode='ndcg_gain')
        del model_b
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        if scores_b.shape != (n_b, POOL_SIZE):
            raise RuntimeError(f'B 支预测形状错误: {scores_b.shape} != {(n_b, POOL_SIZE)}')
        sr_b_list.append(np.asarray(scores_b, dtype=np.float32))
        # D 支：discount_pair 0.7/0.3。
        model_d, info_d = _train_ablation_setrank(
            a_bundle, legacy, seed, device=device, save_dir=seed_dir,
            loss_mode='discount_pair', loss_weights=dict(DISCOUNT_LOSS_WEIGHTS),
            method_label='discount_pair_ablation',
            gate_mode=gate_mode, anchor_mode=anchor_mode,
            method_id='ndcg_gain')
        scores_d = predict_ablation_setrank(model_d, b_bundle, legacy,
                                            device=device, loss_mode='discount_pair')
        del model_d
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        if scores_d.shape != (n_b, POOL_SIZE):
            raise RuntimeError(f'D 支预测形状错误: {scores_d.shape} != {(n_b, POOL_SIZE)}')
        sr_d_list.append(np.asarray(scores_d, dtype=np.float32))
        model_records[f'seed{seed}'] = {
            'seed': int(seed),
            'B': {
                'loss_mode': 'ndcg_gain',
                'checkpoint': info_b['paths'].get('checkpoint'),
                'checkpoint_sha256': info_b['paths'].get('checkpoint_sha256'),
                'training_log': info_b['paths'].get('training_log'),
                'training_log_sha256': info_b['paths'].get('training_log_sha256'),
                'steps': int(info_b.get('steps', 0)),
                'batches': int(info_b.get('batches', 0)),
                'seconds': float(info_b.get('seconds', 0.0)),
                'peak_gpu_gb': float(info_b.get('peak_gpu_gb', 0.0)),
                'peak_memory_gb': float(info_b.get('peak_memory_gb',
                                                   info_b.get('peak_gpu_gb', 0.0))),
                'valid_positive_turns': int(info_b.get('valid_positive_turns', 0)),
            },
            'D': {
                'loss_mode': 'discount_pair',
                'loss_weights': dict(DISCOUNT_LOSS_WEIGHTS),
                'method_label': 'discount_pair_ablation',
                'checkpoint': info_d['paths'].get('checkpoint'),
                'checkpoint_sha256': info_d['paths'].get('checkpoint_sha256'),
                'training_log': info_d['paths'].get('training_log'),
                'training_log_sha256': info_d['paths'].get('training_log_sha256'),
                'steps': int(info_d.get('steps', 0)),
                'batches': int(info_d.get('batches', 0)),
                'seconds': float(info_d.get('seconds', 0.0)),
                'peak_gpu_gb': float(info_d.get('peak_gpu_gb', 0.0)),
                'peak_memory_gb': float(info_d.get('peak_memory_gb',
                                                   info_d.get('peak_gpu_gb', 0.0))),
                'valid_positive_turns': int(info_d.get('valid_positive_turns', 0)),
            },
        }
    sr_b = np.stack(sr_b_list, axis=0).astype(np.float32)
    sr_d = np.stack(sr_d_list, axis=0).astype(np.float32)

    # 2) LightGBM：列/掩码变化时重训，否则核验后复用旧 R 缓存。
    lgbm_records: dict[str, Any] = {'tree_changed': tree_changed}
    if tree_changed:
        lgbm_scores_list = []
        for seed in seeds:
            seed_dir = fold_dir / f'seed{seed}'
            lgbm_save = seed_dir / 'lgbm'
            lgbm_save.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            lgbm_models = GBM.train_lgbm(
                a_bundle, legacy, method_id='joint_rerank', seeds=[int(seed)],
                save_dir=lgbm_save)
            train_sec = time.perf_counter() - t0
            t1 = time.perf_counter()
            preds = GBM.predict_lgbm(lgbm_models, b_bundle)
            pred_sec = time.perf_counter() - t1
            if len(preds) != 1 or np.asarray(preds[0]).shape != (n_b, POOL_SIZE):
                raise RuntimeError(
                    f'LightGBM 预测形状错误: {[np.asarray(p).shape for p in preds]}')
            lgbm_scores_list.append(np.asarray(preds[0], dtype=np.float32))
            meta_file = lgbm_save / 'lgbm_joint_rerank_meta.json'
            ckpt_file = lgbm_save / f'lgbm_joint_rerank_seed{int(seed)}.txt'
            lgbm_records[f'seed{seed}'] = {
                'seed': int(seed), 'retrained': True,
                'train_seconds': train_sec, 'predict_seconds': pred_sec,
                'model': str(ckpt_file),
                'model_sha256': sha256_file(ckpt_file) if ckpt_file.is_file() else None,
                'meta': str(meta_file),
                'meta_sha256': sha256_file(meta_file) if meta_file.is_file() else None,
                'tree_feature_hash': tree_feature_signature(a_bundle)['feature_hash'],
            }
        lgbm_scores = np.stack(lgbm_scores_list, axis=0).astype(np.float32)
        tree_reused = False
        lgbm_records['tree_signature'] = tree_feature_signature(a_bundle)
    else:
        verify = verify_tree_signature_against_source(
            b_bundle, source_root, cfg, fold)
        lgbm_records['source_verify'] = verify
        lgbm_scores, reuse_audit = load_reused_lgbm_scores(
            cfg, fold, b_bundle, domains, seeds)
        if not np.array_equal(
                [str(c) for c in b_bundle['columns']],
                [str(c) for c in verify['raw_columns']]):
            raise RuntimeError('复用树输入列与源 meta 不一致')
        lgbm_records['reuse'] = reuse_audit
        tree_reused = True
    if lgbm_scores.shape != (len(seeds), n_b, POOL_SIZE):
        raise RuntimeError(f'LGBM 种子分数形状错误: {lgbm_scores.shape}')
    if not np.isfinite(lgbm_scores).all():
        raise RuntimeError('LGBM 种子分数含非有限值')

    # 3) 150 列上按 0.6/0.4 融合两支。
    fusion_cfg = dict(legacy)
    fusion_cfg['fusion'] = dict(fusion_cfg.get('fusion') or {})
    fusion_cfg['fusion'].update(FUSION_WEIGHTS)
    comp_b = GBM.fuse_components(
        [sr_b[i] for i in range(len(seeds))],
        [lgbm_scores[i] for i in range(len(seeds))], fusion_cfg)
    comp_d = GBM.fuse_components(
        [sr_d[i] for i in range(len(seeds))],
        [lgbm_scores[i] for i in range(len(seeds))], fusion_cfg)
    fused_b = np.asarray(comp_b['fused'], dtype=np.float32)
    fused_d = np.asarray(comp_d['fused'], dtype=np.float32)
    if not (np.isfinite(fused_b).all() and np.isfinite(fused_d).all()):
        raise RuntimeError('融合分数含非有限值')

    # 4) 写每折逐域 150 列分数。
    topics_b = [str(t) for t in b_bundle['topics']]
    domains_b = [str(d) for d in b_bundle['domains']]
    score_records: dict[str, dict] = {}
    score_paths: list[Path] = []
    for domain in domains:
        rows = [i for i, d in enumerate(domains_b) if d == domain]
        topics_d = [topics_b[i] for i in rows]
        doms_d = [domain] * len(rows)
        meta = {
            'schema': SCHEMA_SCORE_FOLD,
            'row_id': str(row_id), 'mode': mode, 'fold': int(fold),
            'domain': domain,
            'rows': int(len(rows)),
            'seeds': seeds,
            'tree_changed': tree_changed,
            'tree_reused': tree_reused,
            'fusion_weights': dict(FUSION_WEIGHTS),
            'loss_weight_D': dict(DISCOUNT_LOSS_WEIGHTS),
            'feature_hash': full_bundle.get('feature_hash'),
            'input_feature_hash': full_bundle.get('input_feature_hash'),
            'source_feature_hash': full_bundle.get('source_feature_hash'),
            'tree_feature_hash': full_bundle.get('tree_feature_hash'),
            'query_hash': full_bundle.get('query_hash'),
            'candidate_hash': full_bundle.get('candidate_hash'),
            'label_view_sha256': label_view.get('label_view_sha256'),
            'ablation_audit': audit,
            'config_canonical_sha': cfg_canonical_sha(cfg),
            'git_sha': git_sha(),
            'created_utc': utc_now(),
        }
        path = _score_fold_dir(root, row_id, fold) / f'{domain}.npz'
        rec = _write_score_domain(
            path, topics=topics_d, domains=doms_d, fold=fold,
            fused_b=fused_b[rows], fused_d=fused_d[rows],
            sr_b=sr_b[:, rows, :], sr_d=sr_d[:, rows, :],
            lgbm=lgbm_scores[:, rows, :], seeds=seeds,
            feature_hash=str(full_bundle.get('feature_hash')),
            source_feature_hash=full_bundle.get('source_feature_hash'),
            tree_feature_hash=full_bundle.get('tree_feature_hash'),
            tree_reused=tree_reused, meta=meta)
        score_records[domain] = rec
        score_paths += [Path(rec['npz']), Path(rec['meta'])]

    # 5) 汇总、签名与原子写。
    total_seconds = time.perf_counter() - started_all
    artifact_candidates: list[Path] = list(score_paths)
    for rec in model_records.values():
        for arm in ('B', 'D'):
            for key in ('checkpoint', 'training_log'):
                if rec[arm].get(key):
                    artifact_candidates.append(Path(rec[arm][key]))
    for rec in lgbm_records.values():
        if isinstance(rec, dict):
            for key in ('model', 'meta'):
                if rec.get(key):
                    artifact_candidates.append(Path(rec[key]))
    artifacts = [_artifact_record(root, p) for p in artifact_candidates]
    summary = {
        'schema': SCHEMA_FOLD_SUMMARY,
        'status': 'ok',
        'resumed': False,
        'row_id': str(row_id),
        'mode': mode,
        'fold': int(fold),
        'domains': domains,
        'seeds': seeds,
        'source_root': str(_resolve_path(source_root)),
        'signature': sig,
        'rows': {'A': int(len(idx_a)), 'B': int(n_b)},
        'label_alignment': {
            'a_rows': lab['a_rows'], 'b_rows': lab['b_rows'],
            'rows_by_domain': lab['rows_by_domain'],
            'label_view_sha256': label_view.get('label_view_sha256'),
            'label_topics_hash': lab['label_topics_hash'],
        },
        'tree_changed': tree_changed,
        'tree_reused': tree_reused,
        'ablation_audit': audit,
        'models': model_records,
        'lgbm': lgbm_records,
        'scores': score_records,
        'seconds': total_seconds,
        'config_canonical_sha': cfg_canonical_sha(cfg),
        'git_sha': git_sha(),
        'artifacts': artifacts,
        'created_utc': utc_now(),
    }
    fold_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(summary_path, summary)
    return summary


# --------------------------------------------------------------------------- 五折合并

def _baseline_topics_and_fold(cfg: Mapping[str, Any], domain: str) -> dict:
    from common import top100 as T
    legacy = legacy_config(cfg)
    S = _cfg_source_root(cfg, 'S')
    rows = T.load_queries_source(S, 'train', str(domain), legacy)
    topics = [str(r['topic']) for r in rows]
    convs = [str(r['conversation']) for r in rows]
    n_cfg = (cfg.get('folds') or {}).get('n', 5)
    fold_vals: Optional[list[int]] = None
    folds_path = S / 'folds' / 'folds.json'
    if folds_path.is_file():
        folds = load_folds(S)
        if int(folds.get('n_folds', int(n_cfg))) != int(n_cfg):
            raise ValueError(f'{folds_path}: n_folds 与配置不一致')
        assign = fold_assignment(folds, str(domain))
        missing = [c for c in convs if c not in assign]
        if missing:
            raise ValueError(f'{domain}: folds 缺少对话 {missing[:3]}')
        fold_vals = [int(assign[c]) for c in convs]
    oof_path = S / 'oof' / 'joint_rerank' / f'{domain}.npz'
    if oof_path.is_file():
        with np.load(oof_path, allow_pickle=False) as z:
            if 'topics' in z.files and 'fold' in z.files:
                stored_topics = [str(t) for t in np.asarray(z['topics']).tolist()]
                stored_fold = np.asarray(z['fold'], dtype=np.int32)
                if len(stored_topics) != len(set(stored_topics)):
                    raise ValueError(f'{oof_path}: topics 重复')
                if set(stored_topics) != set(topics):
                    raise ValueError(f'{oof_path}: topics 集合与 Train 查询表不一致')
                idx = {t: i for i, t in enumerate(stored_topics)}
                oof_fold = np.asarray([stored_fold[idx[t]] for t in topics],
                                      dtype=np.int32)
                if fold_vals is None:
                    fold_vals = oof_fold.tolist()
                elif not np.array_equal(np.asarray(fold_vals, dtype=np.int32), oof_fold):
                    raise ValueError(f'{oof_path}: fold 与 folds.json 不一致')
    if fold_vals is None:
        raise FileNotFoundError(
            f'缺少 Train 折分配来源（{folds_path} 或 {oof_path}）')
    fold_arr = np.asarray(fold_vals, dtype=np.int32)
    if ((fold_arr < 0) | (fold_arr >= int(n_cfg))).any():
        raise ValueError(f'{domain}: baseline fold 越界')
    return {
        'domain': str(domain), 'topics': topics, 'fold': fold_arr,
        'n_rows': len(topics), 'source_root': str(S),
        'n_folds': int(n_cfg),
    }


def _merge_domain(root: Path, cfg: Mapping[str, Any], row_id: str, domain: str) -> dict:
    base = _baseline_topics_and_fold(cfg, domain)
    expected_topics = base['topics']
    baseline_fold = base['fold']
    topic_to_base = {t: i for i, t in enumerate(expected_topics)}
    n_rows = len(expected_topics)
    n_folds = base['n_folds']
    collected: dict[str, dict[str, np.ndarray]] = {}
    fold_records: dict[str, dict] = {}
    meta_sources: dict[str, dict] = {}
    n_seeds: Optional[int] = None
    for f in range(n_folds):
        path = _score_fold_dir(root, row_id, f) / f'{domain}.npz'
        if not path.is_file():
            raise FileNotFoundError(
                f'缺少折内排序分数（{domain} fold{f}）: {path}')
        with np.load(path, allow_pickle=False) as z:
            for key in ('topics', 'domains', 'fold', 'x150', 'g150',
                        'setrank_seed_scores_B', 'setrank_seed_scores_D',
                        'lgbm_seed_scores', 'fused_B', 'fused_D',
                        'feature_hash', 'tree_reused', 'meta'):
                if key not in z.files:
                    raise ValueError(f'{path}: 缺少数组 {key}')
            topics = [str(t) for t in np.asarray(z['topics']).tolist()]
            doms = [str(d) for d in np.asarray(z['domains']).tolist()]
            fold_raw = np.asarray(z['fold'])
            if fold_raw.ndim == 0 or fold_raw.size == 1:
                if int(fold_raw.reshape(-1)[0]) != int(f):
                    raise ValueError(f'{path}: fold={int(fold_raw.reshape(-1)[0])} != {f}')
                fold_vals = [int(f)] * len(topics)
            else:
                fold_vals = [int(x) for x in fold_raw.reshape(-1).tolist()]
                if len(fold_vals) != len(topics):
                    raise ValueError(f'{path}: fold 长度与 topics 不一致')
                if any(int(x) != int(f) for x in fold_vals):
                    raise ValueError(f'{path}: 文件内 fold 值不全为 {f}')
            if len(topics) != len(set(topics)):
                raise ValueError(f'{path}: topics 存在重复')
            if len(doms) != len(topics):
                raise ValueError(f'{path}: domains 长度与 topics 不一致')
            if any(d != str(domain) for d in doms):
                raise ValueError(f'{path}: domains 含非 {domain} 行')
            x150 = np.asarray(z['x150'], dtype=np.float32)
            g150 = np.asarray(z['g150'], dtype=np.float32)
            fused_b = np.asarray(z['fused_B'], dtype=np.float32)
            fused_d = np.asarray(z['fused_D'], dtype=np.float32)
            sr_b = np.asarray(z['setrank_seed_scores_B'], dtype=np.float32)
            sr_d = np.asarray(z['setrank_seed_scores_D'], dtype=np.float32)
            lgbm = np.asarray(z['lgbm_seed_scores'], dtype=np.float32)
            feature_hash = np.asarray(z['feature_hash'])
            tree_reused = bool(np.asarray(z['tree_reused']).reshape(-1)[0])
            meta_plain = _json_loads_or_str(z['meta'])
            meta = meta_plain if isinstance(meta_plain, dict) else {}
        n = len(topics)
        for name, arr, shape in (
                ('x150', x150, (n, POOL_SIZE)),
                ('g150', g150, (n, POOL_SIZE)),
                ('fused_B', fused_b, (n, POOL_SIZE)),
                ('fused_D', fused_d, (n, POOL_SIZE))):
            if arr.shape != shape:
                raise ValueError(f'{path}: {name} 形状 {arr.shape} != {shape}')
            if not np.isfinite(arr).all():
                raise ValueError(f'{path}: {name} 含非有限值')
        if not (np.array_equal(x150, fused_b) and np.array_equal(g150, fused_d)):
            raise ValueError(f'{path}: x150/g150 与 fused_B/fused_D 不一致')
        if sr_b.ndim != 3 or sr_b.shape[1:] != (n, POOL_SIZE):
            raise ValueError(f'{path}: setrank_seed_scores_B 形状错误 {sr_b.shape}')
        if sr_d.shape != sr_b.shape or lgbm.shape != sr_b.shape:
            raise ValueError(f'{path}: 三组种子分数形状不一致')
        if not (np.isfinite(sr_b).all() and np.isfinite(sr_d).all()
                and np.isfinite(lgbm).all()):
            raise ValueError(f'{path}: 种子分数含非有限值')
        if n_seeds is None:
            n_seeds = int(sr_b.shape[0])
        elif int(sr_b.shape[0]) != n_seeds:
            raise ValueError(f'{path}: 种子数与其它折不一致')
        file_hash = (str(_json_loads_or_str(feature_hash))
                     if feature_hash.size in (0, 1) or feature_hash.ndim == 0
                     else None)
        if feature_hash.ndim == 0 or feature_hash.size == 1:
            file_hash = str(_json_loads_or_str(feature_hash))
        else:
            fh_arr = [str(_json_loads_or_str(x)) for x in feature_hash.tolist()]
            if len(fh_arr) != n:
                raise ValueError(f'{path}: feature_hash 长度错误')
            file_hash = fh_arr
        for j, topic in enumerate(topics):
            if topic not in topic_to_base:
                raise ValueError(f'{path}: 未知 topic {topic!r}')
            if topic in collected:
                raise ValueError(f'{path}: topic 重复 {topic!r}（跨折重复）')
            bi = topic_to_base[topic]
            if int(baseline_fold[bi]) != int(f):
                raise ValueError(
                    f'{path}: {topic} 基线 fold={int(baseline_fold[bi])} != 文件 fold={f}')
            fh_j = file_hash if isinstance(file_hash, str) else file_hash[j]
            collected[topic] = {
                'x150': x150[j], 'g150': g150[j],
                'fused_B': fused_b[j], 'fused_D': fused_d[j],
                'sr_b': sr_b[:, j, :], 'sr_d': sr_d[:, j, :],
                'lgbm': lgbm[:, j, :],
                'fold': int(f), 'feature_hash': fh_j,
                'tree_reused': tree_reused,
            }
        fold_records[str(f)] = {
            'path': str(path), 'sha256': sha256_file(path),
            'rows': n, 'topics': topics, 'tree_reused': tree_reused,
            'feature_hash': (file_hash if isinstance(file_hash, str)
                             else sorted(set(file_hash))),
        }
        if meta:
            meta_sources[str(f)] = meta
    if len(collected) != n_rows:
        missing = sorted(set(expected_topics) - set(collected))[:5]
        raise ValueError(f'{domain}: 五折合并缺 {n_rows - len(collected)} 行，如 {missing}')
    # 按 baseline topics 顺序重排。
    order = [collected[t] for t in expected_topics]
    merged_x150 = np.stack([r['x150'] for r in order], axis=0).astype(np.float32)
    merged_g150 = np.stack([r['g150'] for r in order], axis=0).astype(np.float32)
    merged_fused_b = np.stack([r['fused_B'] for r in order], axis=0).astype(np.float32)
    merged_fused_d = np.stack([r['fused_D'] for r in order], axis=0).astype(np.float32)
    merged_sr_b = np.stack([r['sr_b'] for r in order], axis=1).astype(np.float32)
    merged_sr_d = np.stack([r['sr_d'] for r in order], axis=1).astype(np.float32)
    merged_lgbm = np.stack([r['lgbm'] for r in order], axis=1).astype(np.float32)
    feature_hashes = [str(r['feature_hash']) for r in order]
    tree_reused_arr = np.asarray([bool(r['tree_reused']) for r in order], dtype=bool)
    unique_fh = sorted(set(feature_hashes))
    merged_feature_hash = (unique_fh[0] if len(unique_fh) == 1
                           else np.asarray(feature_hashes, dtype=np.str_))
    unique_tr = sorted(set(tree_reused_arr.tolist()))
    merged_tree_reused = bool(unique_tr[0]) if len(unique_tr) == 1 else tree_reused_arr
    meta = {
        'schema': SCHEMA_MERGE_META,
        'row_id': str(row_id), 'domain': str(domain),
        'rows': int(n_rows), 'folds': n_folds, 'seeds': n_seeds,
        'baseline_source_root': base['source_root'],
        'topics_hash': fingerprint(expected_topics),
        'baseline_fold_hash': fingerprint(baseline_fold.tolist()),
        'fold_sources': fold_records,
        'fold_meta': meta_sources,
        'created_utc': utc_now(),
    }
    merged_path = _score_merged_dir(root, row_id) / f'{domain}.npz'
    meta_path = merged_path.with_suffix('.meta.json')
    meta_text = json.dumps(meta, ensure_ascii=False, sort_keys=True)
    # 若 feature_hash 为每行数组，逐行保留到 npz；标量时仍写标量。
    atomic_npz(
        merged_path,
        topics=np.asarray(expected_topics, dtype=np.str_),
        domains=np.full(n_rows, str(domain), dtype=np.str_),
        fold=baseline_fold.astype(np.int32),
        x150=merged_x150,
        g150=merged_g150,
        fused_B=merged_fused_b,
        fused_D=merged_fused_d,
        setrank_seed_scores_B=merged_sr_b,
        setrank_seed_scores_D=merged_sr_d,
        lgbm_seed_scores=merged_lgbm,
        feature_hash=(np.asarray(merged_feature_hash)
                      if isinstance(merged_feature_hash, str)
                      else np.asarray(merged_feature_hash, dtype=np.str_)),
        tree_reused=np.asarray(merged_tree_reused),
        meta=np.asarray(meta_text),
    )
    meta['npz_sha256'] = sha256_file(merged_path)
    atomic_json(meta_path, meta)
    return {
        'npz': str(merged_path), 'sha256': meta['npz_sha256'],
        'meta': str(meta_path), 'meta_sha256': sha256_file(meta_path),
        'rows': int(n_rows), 'folds': n_folds, 'seeds': n_seeds,
        'topics_hash': meta['topics_hash'],
    }


def merge_ranker_scores(root: Path | str, cfg: Mapping[str, Any], row_id: str,
                        domains: Sequence[str] | None = None) -> dict:
    """合并五折逐域 150 列分数，对齐到基线 Train 行并校验完整覆盖。"""
    enforce_offline_env()
    root = Path(root)
    domains = [str(d) for d in (domains if domains is not None else cfg['domains'])]
    if not domains:
        raise ValueError('domains 不能为空')
    files = {}
    for domain in domains:
        files[domain] = _merge_domain(root, cfg, str(row_id), domain)
    total_rows = int(sum(v['rows'] for v in files.values()))
    summary = {
        'schema': SCHEMA_SCORE_MERGED,
        'status': 'ok',
        'row_id': str(row_id),
        'domains': domains,
        'files': files,
        'total_rows': total_rows,
        'created_utc': utc_now(),
    }
    out_dir = _score_merged_dir(root, row_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(out_dir / 'merge_summary.json', summary)
    return summary


# --------------------------------------------------------------------------- CLI

def _parse_domains(values: Sequence[str] | None) -> Optional[list[str]]:
    if not values:
        return None
    out: list[str] = []
    for item in values:
        for tok in str(item).replace(' ', ',').split(','):
            if tok.strip():
                out.append(tok.strip())
    return out or None


def cli_main(argv: Optional[Sequence[str]] = None) -> int:
    enforce_offline_env()
    parser = argparse.ArgumentParser(
        description='RETECO 2a M 组排序器消融：只读 Train A 标签的重拟合与五折合并')
    parser.add_argument('--config', type=Path,
                        default=REPO / 'configs/top100_ablation.json')
    parser.add_argument('--source-root', type=Path, default=None,
                        help='只读来源根（默认取配置 source.S.root）')
    parser.add_argument('--root', type=Path, required=True, help='新运行根')
    parser.add_argument('--row-id', required=True, help='消融条件 ID，如 M-block')
    parser.add_argument('--mode', choices=list(MODES), default=None)
    parser.add_argument('--fold', type=int, default=None)
    parser.add_argument('--domains', nargs='+', default=None)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--action', choices=['fit', 'merge'], default='fit')
    args = parser.parse_args(argv)

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO / cfg_path
    if not cfg_path.is_file():
        raise FileNotFoundError(f'缺少配置文件: {cfg_path}')
    cfg = read_json(cfg_path)
    cfg['_config_path'] = str(cfg_path)
    domains = _parse_domains(args.domains) or list(cfg.get('domains') or [])
    if args.action == 'merge':
        if not domains:
            raise ValueError('merge 需要 domains（配置或 --domains）')
        out = merge_ranker_scores(args.root, cfg, args.row_id, domains)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    if not args.mode:
        raise ValueError('fit 需要 --mode')
    if args.fold is None:
        raise ValueError('fit 需要 --fold')
    if args.source_root is not None:
        source_root = args.source_root
    else:
        source_root = _cfg_source_root(cfg, 'S')
    out = train_predict_fold(
        args.root, cfg, source_root, args.row_id, args.mode, int(args.fold),
        domains, device=args.device, resume=bool(args.resume))
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(cli_main())


__all__ = [
    'SCHEMA_RANKER', 'SCHEMA_MODEL', 'SCHEMA_SCORE_FOLD', 'SCHEMA_SCORE_MERGED',
    'SCHEMA_FOLD_SUMMARY', 'SCHEMA_LABEL_VIEW', 'SCHEMA_LABEL_META',
    'SCHEMA_MERGE_META', 'SCHEMA_RUN_META', 'MODES', 'TREE_CHANGED_MODES',
    'POOL_SIZE', 'BASE_DEPTH', 'DEFAULT_SEEDS', 'FUSION_WEIGHTS',
    'DISCOUNT_LOSS_WEIGHTS', 'HISTORY_COLUMNS', 'HISTORY_MEMORY_COLUMNS',
    'HISTORY_ANSWER_COLUMNS', 'HISTORY_PRIOR_COLUMNS', 'HISTORY_GATE_COLUMNS',
    'ANCHOR_GATE_COLUMNS', 'utc_now', 'cfg_canonical_sha', 'legacy_config',
    'git_sha', 'tree_feature_signature', 'apply_ranker_ablation', 'build_ablation_bundle',
    'write_a_label_views', 'load_a_label_view', 'load_a_labels_for_fold',
    'AblationSetRankMLP', 'prepare_ablation_prepared',
    'build_ablation_setrank_model', 'predict_ablation_setrank',
    'load_ablation_setrank_checkpoint', 'find_source_lgbm_meta',
    'verify_tree_signature_against_source', 'load_reused_lgbm_scores',
    'train_predict_fold', 'merge_ranker_scores', 'cli_main',
]
