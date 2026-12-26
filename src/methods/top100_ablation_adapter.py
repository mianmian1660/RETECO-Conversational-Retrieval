"""RETECO 2a 最佳方案消融：独立负例策略 LoRA 训练、折外打分与合并。

做什么：
- 按 `configs/top100_ablation.json` 实现 N / S 行所需的新协议：
  hard 复现、random / band / tail / noL / noB / noM / light / bge 负例采样；
- 只用 A_f（fold != f）的标签构建训练样本，B_f 只在独立打分阶段使用原基线前百；
  训练可用 `a_label_dir` 读取带折号和哈希的 A 侧标签视图，或由本入口先落盘 A 视图；
- 训练固定协议与旧 `top100_adapter.py` 完全一致（LoRA r=8/alpha=16/dropout=0.05，
  仅语言层 up_proj/down_proj，LightOn-PW-4B bf16 native 禁思考 4096 token，
  AdamW lr=5e-5 wd=0.01 warmup=5% clip=1.0 每步有效 16 轮，1 epoch，
  梯度检查点，禁 KV cache，无早停，微批/累积/损失/顺序语义逐项沿用旧实现）；
- 有效模型初始化/顺序种子来自 `model_seed`（N 组 42，S 组 43/44），并在加载模型
  与挂载 LoRA 之前设置；负例采样使用独立 SHA-256 随机流（policy, sample_seed,
  fold, domain, conversation, turn, topic, block），不触碰全局 RNG；
- 折外适配器保存于 `<root>/models/<row_id>/fold<f>/`，B_f 打分写入
  `<root>/scores/<row_id>/adapter_t/fold<f>/<domain>.npz`，合并写入
  `<root>/scores/<row_id>/adapter_t/<domain>.npz`；所有缓存按新签名与文件哈希校验；
- 提供 `cli_main` 供 fit-score worker 调用，以及 `verify_hard_reproduction`
  只读核对 hard/seed42 与旧 R 运行日志的全部五折锚点，差异如实列出。

关键约束：
- 旧 `top100_adapter.adapter_config` 的固定种子校验保持原样，不放宽、不改旧入口；
- 全程离线，不读取 Dev 路径/标签，不调用商业 API/在线缓存；
- 标签、模型、索引、分数均留在调用方给定路径；不伪造哈希或结果。
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.joint import (  # noqa: E402
    REPO,
    atomic_json,
    atomic_npz,
    enforce_offline_env,
    fingerprint,
    fold_assignment,
    load_folds,
    read_json,
    sha256_file,
)
from common import top100_ablation as CTA  # noqa: E402
from methods import round3_prompts as r3p  # noqa: E402
from methods import top100_adapter as TA  # noqa: E402

SCHEMA_SAMPLES_ABLATION = 'top100-ablation-adapter-samples-v1'
SCHEMA_TRAIN_META_ABLATION = 'top100-ablation-adapter-train-v1'
SCHEMA_TRAIN_LOG_ABLATION = 'top100-ablation-adapter-training-log-v1'
SCHEMA_SCORE_META_ABLATION = 'top100-ablation-adapter-score-v1'
SCHEMA_MERGE_META_ABLATION = 'top100-ablation-adapter-merge-v1'
SCHEMA_A_LABELS = 'top100-ablation-a-labels-v1'
SCHEMA_MANIFEST = 'top100-ablation-samples-manifest-v1'
SCHEMA_HARD_REPRO = 'top100-ablation-hard-reproduction-v1'

POLICIES = ('hard', 'random', 'band', 'tail', 'noL', 'noB', 'noM', 'light', 'bge')
DETERMINISTIC_POLICIES = ('hard', 'light', 'bge')
SLOT_REPLACEMENT_POLICIES = ('noL', 'noB', 'noM')
BAND_RANGE = (1, 30)
TAIL_RANGE = (31, 150)
SLOT_NAME_BY_POLICY = {'noL': 0, 'noB': 1, 'noM': 2}
HISTORY_VARIANTS = ('full', 'none', 'last')
N_DOMAINS = int(getattr(TA, 'N_DOMAINS', 11))

# 旧样本内 turn_stats 的字段集合；新采样审计放到 bundle/domain 级，hard 样本保持旧结构。
_OLD_TURN_STATS_KEYS = (
    'negative_sources', 'cross_group_reuse', 'negative_occurrences',
    'eligible_negatives', 'excluded_identity', 'groups',
)

# 计划第 5.3 节列出的五折锚点（数据表；config 的 negative_control_folds 也有一份）。
PLAN_ANCHORS = {
    0: {'turns': 1669, 'valid': 1653, 'groups': 2382, 'negs': 7146,
        'steps': 104, 'warmup': 5, 'order_hash_prefix': '9ff59a6a3569'},
    1: {'turns': 1670, 'valid': 1650, 'groups': 2384, 'negs': 7152,
        'steps': 104, 'warmup': 5, 'order_hash_prefix': 'f6eb2f2267ad'},
    2: {'turns': 1701, 'valid': 1687, 'groups': 2449, 'negs': 7347,
        'steps': 106, 'warmup': 5, 'order_hash_prefix': 'd878374548dc'},
    3: {'turns': 1694, 'valid': 1674, 'groups': 2421, 'negs': 7263,
        'steps': 105, 'warmup': 5, 'order_hash_prefix': '5f93821d5180'},
    4: {'turns': 1718, 'valid': 1700, 'groups': 2420, 'negs': 7260,
        'steps': 107, 'warmup': 5, 'order_hash_prefix': '1d75fe81236f'},
}

_HIST_Q_RE = re.compile(r'^\s*(?:Q|Question|User)\s*:\s*(.*)$', re.I)


# --------------------------------------------------------------------------- 基础工具

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _ablation_source_sha() -> str:
    try:
        return sha256_file(Path(__file__).resolve())
    except OSError:  # pragma: no cover
        return ''


def _config_fingerprint(cfg: Mapping[str, Any]) -> str:
    return CTA.config_canonical_sha(cfg)


def _config_file_sha(cfg: Mapping[str, Any]) -> str | None:
    raw = cfg.get('_config_path') or cfg.get('config_path')
    if not raw:
        return None
    p = Path(str(raw))
    return sha256_file(p) if p.is_file() else None


def _validate_policy(policy: Any) -> str:
    value = str(policy)
    if value not in POLICIES:
        raise ValueError(f'未知负例策略: {policy!r}（允许 {POLICIES}）')
    return value


def _validate_int_seed(name: str, value: Any, *, minimum: int = 0, maximum: int = 2 ** 63 - 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f'{name} 必须是整数，收到 {value!r}')
    out = int(value)
    if out < minimum or out > maximum:
        raise ValueError(f'{name} 超出范围 {minimum}..{maximum}: {value!r}')
    return out


def _validate_fold_value(fold: Any, *, allow_none: bool = False) -> int | None:
    if fold is None:
        if allow_none:
            return None
        raise ValueError('fold 不能为空')
    if isinstance(fold, (bool, np.bool_)) or not isinstance(fold, (int, np.integer)):
        raise ValueError(f'fold 必须是整数或 None，收到 {fold!r}')
    return int(fold)


def _validate_row_id(row_id: Any) -> str:
    rid = str(row_id)
    if not rid or rid in ('.', '..') or Path(rid).name != rid:
        raise ValueError(f'非法 row_id: {row_id!r}')
    return rid


def _seed_all(seed: int) -> None:
    """模型初始化/dropout/顺序使用的独立随机种子；不用于负例采样流。"""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    if TA.torch is not None:
        TA.torch.manual_seed(seed)
        if TA.torch.cuda.is_available():
            TA.torch.cuda.manual_seed_all(seed)


def _config_domains(cfg: Mapping[str, Any], domains: Sequence[str] | None) -> list[str]:
    return TA._cfg_domains(cfg, domains)


def _acfg(cfg: Mapping[str, Any]) -> dict:
    """沿用旧固定协议校验（不放宽 seed=42 等约束）。"""
    return TA.adapter_config(cfg)


def _model_info(cfg: Mapping[str, Any]) -> dict:
    from methods import joint_lighton as jl
    return jl.model_identity(dict(cfg))


def _selected_model_info(info: Mapping[str, Any]) -> dict:
    return {k: info.get(k) for k in
            ('key', 'repo', 'revision', 'model_sha', 'precision', 'template',
             'prompt_sha', 'prompt_version')}


# --------------------------------------------------------------------------- 负例采样

def sampling_key(policy: str, sample_seed: int, fold: int, domain: str, conversation: str,
                 turn: int, topic: str, block: int = 0) -> list:
    """固定独立随机流键：`[policy, sample_seed, fold, domain, conversation, turn, topic, block]`。"""
    return [str(policy), int(sample_seed), int(fold), str(domain), str(conversation),
            int(turn), str(topic), int(block)]


def sampling_seed_u64(key: Sequence[Any]) -> int:
    """SHA-256(compact JSON UTF-8) 前 8 字节大端无符号整数。"""
    payload = json.dumps(list(key), ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], 'big')


def sampling_rng(policy: str, sample_seed: int, fold: int, domain: str, conversation: str,
                 turn: int, topic: str, block: int = 0) -> np.random.Generator:
    key = sampling_key(policy, sample_seed, fold, domain, conversation, turn, topic, block)
    return np.random.default_rng(sampling_seed_u64(key))


def _canonical_bge(bge_full_rank: Any, k: int) -> np.ndarray:
    if bge_full_rank is None:
        return np.full(k, np.nan, dtype=np.float64)
    arr = np.asarray(bge_full_rank, dtype=np.float64)
    if arr.shape != (k,):
        raise ValueError(f'bge_full_rank 长度 {arr.shape} != 候选数 {k}')
    return arr


def _canonical_chunks(full_best_chunk: Any, k: int) -> np.ndarray | None:
    if full_best_chunk is None:
        return None
    return TA._validate_vector('full_best_chunk', full_best_chunk, k)


def _eligibility_details(doc_list: Sequence[str], y_pool: Any,
                         doc_texts: Mapping[str, str] | None) -> dict:
    """按旧规则计算正例、资格负例与身份重复排除（候选下标递增）。"""
    k = len(doc_list)
    y_arr = np.asarray(y_pool)
    if y_arr.shape != (k,):
        raise ValueError(f'y_pool 长度 {y_arr.shape} != 候选数 {k}')
    if y_arr.dtype == bool:
        positives_mask = y_arr
    else:
        positives_mask = y_arr > 0
    positives = [int(j) for j in np.flatnonzero(positives_mask)]
    texts = doc_texts or {}
    norm_texts: list[str | None] = []
    for doc in doc_list:
        text = texts.get(doc)
        norm_texts.append(TA.normalize_doc_text(text) if isinstance(text, str) else None)
    positive_norm = {norm_texts[j] for j in positives if norm_texts[j] is not None}
    positive_set = set(positives)
    eligible: list[int] = []
    excluded: list[int] = []
    for j in range(k):
        if j in positive_set:
            continue
        nt = norm_texts[j]
        if nt is not None and nt in positive_norm:
            excluded.append(j)
            continue
        eligible.append(j)
    return {'positives': positives, 'eligible': eligible, 'excluded': excluded}


def _draw_without_replacement(rng: np.random.Generator, candidates: Sequence[int],
                              k: int) -> list[int]:
    if k <= 0:
        return []
    arr = np.asarray([int(x) for x in candidates], dtype=np.int64)
    if arr.size < k:
        raise RuntimeError(f'候选不足: {arr.size} < {k}')
    chosen = rng.choice(arr, size=k, replace=False)
    return [int(x) for x in np.asarray(chosen, dtype=np.int64).reshape(-1).tolist()]


def _sample_band_or_tail(rng: np.random.Generator, eligible: Sequence[int],
                         ranks: np.ndarray, lo: int, hi: int, k: int,
                         primary_source: str, fallback_source: str) -> dict:
    band = [int(j) for j in eligible if lo <= int(ranks[j]) <= hi]
    take = min(k, len(band))
    selected = _draw_without_replacement(rng, band, take) if take else []
    fallback = k - len(selected)
    if fallback > 0:
        chosen = set(selected)
        remaining = [int(j) for j in eligible if j not in chosen]
        selected += _draw_without_replacement(rng, remaining, fallback)
    sources = [primary_source] * take + [fallback_source] * fallback
    return {'indices': selected, 'sources': sources, 'fallback_count': fallback,
            'available': len(band)}


def _sample_group_for_policy(policy: str, rng: np.random.Generator | None,
                             eligible: Sequence[int], ranks: np.ndarray,
                             bge: np.ndarray, k: int,
                             anchor_negatives: Sequence[Mapping[str, Any]] | None = None) -> dict:
    """按策略生成单组负例（返回 indices/sources/元数据）；不负责权重。"""
    if k < 1:
        raise ValueError(f'negatives_per_group 必须为正: {k}')
    if len(eligible) < k:
        raise ValueError(f'合格负例不足: {len(eligible)} < {k}')
    if policy == 'random':
        assert rng is not None
        idxs = _draw_without_replacement(rng, eligible, k)
        return {'indices': idxs, 'sources': ['random'] * k, 'fallback_count': 0,
                'band_available': 0, 'tail_available': 0, 'slot_kept_count': 0,
                'per_slot': [{'source': 'random', 'fallback': False} for _ in range(k)]}
    if policy in ('band', 'tail'):
        assert rng is not None
        lo, hi = BAND_RANGE if policy == 'band' else TAIL_RANGE
        primary = policy
        fallback = f'{policy}_fallback'
        res = _sample_band_or_tail(rng, eligible, ranks, lo, hi, k, primary, fallback)
        per_slot = []
        for idx, src in zip(res['indices'], res['sources']):
            per_slot.append({'source': src, 'fallback': src == fallback})
        return {'indices': res['indices'], 'sources': res['sources'],
                'fallback_count': int(res['fallback_count']),
                'band_available': int(res['available']) if policy == 'band' else 0,
                'tail_available': int(res['available']) if policy == 'tail' else 0,
                'slot_kept_count': 0, 'per_slot': per_slot}
    if policy in SLOT_REPLACEMENT_POLICIES:
        if k < 3:
            raise ValueError(f'{policy} 需要 3 个负例槽，收到 negatives_per_group={k}')
        if anchor_negatives is None or len(anchor_negatives) < k:
            raise RuntimeError(f'{policy} 需要先有完整 hard 三元组')
        slot = SLOT_NAME_BY_POLICY[policy]
        anchor_idx = [int(n['candidate_index']) for n in anchor_negatives[:k]]
        anchor_src = [str(n['source']) for n in anchor_negatives[:k]]
        original = set(anchor_idx)
        pool = [int(j) for j in eligible if int(j) not in original]
        replaced_idx: int | None = None
        if pool:
            assert rng is not None
            pool_arr = np.asarray(pool, dtype=np.int64)
            replaced_idx = int(rng.choice(pool_arr))
        indices = list(anchor_idx)
        sources = list(anchor_src)
        per_slot: list[dict] = []
        for i in range(k):
            meta = {'source': anchor_src[i], 'fallback': False,
                    'replacement_status': 'locked',
                    'original_candidate_index': anchor_idx[i],
                    'original_source': anchor_src[i]}
            if i == slot:
                if replaced_idx is None:
                    meta = {'source': anchor_src[i], 'fallback': True,
                            'replacement_status': 'kept_original',
                            'original_candidate_index': anchor_idx[i],
                            'original_source': anchor_src[i],
                            'slot_kept': True}
                else:
                    indices[i] = replaced_idx
                    sources[i] = policy
                    meta = {'source': policy, 'fallback': False,
                            'replacement_status': 'replaced',
                            'original_candidate_index': anchor_idx[i],
                            'original_source': anchor_src[i],
                            'slot_kept': False}
            per_slot.append(meta)
        kept = sum(1 for m in per_slot if m.get('slot_kept'))
        return {'indices': indices, 'sources': sources, 'fallback_count': int(kept),
                'band_available': 0, 'tail_available': 0,
                'slot_kept_count': int(kept), 'per_slot': per_slot}
    if policy == 'light':
        order = sorted([int(j) for j in eligible], key=lambda x: (int(ranks[x]), x))[:k]
        return {'indices': order, 'sources': ['light'] * k, 'fallback_count': 0,
                'band_available': 0, 'tail_available': 0, 'slot_kept_count': 0,
                'per_slot': [{'source': 'light', 'fallback': False} for _ in range(k)]}
    if policy == 'bge':
        valid = [int(j) for j in eligible
                 if math.isfinite(float(bge[j])) and float(bge[j]) > 0]
        valid.sort(key=lambda x: (float(bge[x]), x))
        chosen = valid[:k]
        remaining = [int(j) for j in eligible if j not in set(chosen)]
        remaining.sort(key=lambda x: (int(ranks[x]), x))
        fallback_n = max(0, k - len(chosen))
        chosen += remaining[:fallback_n]
        sources = ['bge_full'] * min(k, len(valid)) + ['bge_lighton_fallback'] * fallback_n
        per_slot = []
        for i, (idx, src) in enumerate(zip(chosen, sources)):
            per_slot.append({'source': src, 'fallback': src == 'bge_lighton_fallback',
                             'bge_valid': i < min(k, len(valid))})
        return {'indices': chosen, 'sources': sources, 'fallback_count': int(fallback_n),
                'band_available': 0, 'tail_available': 0, 'slot_kept_count': 0,
                'per_slot': per_slot}
    raise ValueError(f'未知策略: {policy!r}')


def _pick_policy_groups(policy: str, anchor: Mapping[str, Any],
                        eligible: Sequence[int], ranks: np.ndarray, bge: np.ndarray,
                        k: int, *, sample_seed: int, fold: int, domain: str,
                        conversation: str, turn: int, topic: str) -> dict:
    """执行共享组规则并返回每组 picks 与审计信息。"""
    anchor_groups = list(anchor.get('groups') or [])
    n_groups = len(anchor_groups)
    if n_groups == 0:
        return {'group_picks': [], 'shared_groups': False,
                'non_shared_group_exception': False, 'sampling_blocks': [],
                'rng_used': False, 'seed_u64': None, 'sampling_keys': [],
                'sample_once': True}
    anchor_triples = [[int(n['candidate_index']) for n in g['negatives']]
                      for g in anchor_groups]
    shared = n_groups >= 2 and all(t == anchor_triples[0] for t in anchor_triples)
    rng_used = policy not in DETERMINISTIC_POLICIES
    if rng_used and shared:
        key = sampling_key(policy, sample_seed, fold, domain, conversation, turn, topic, 0)
        seed_u64 = sampling_seed_u64(key)
        rng = np.random.default_rng(seed_u64)
        first = _sample_group_for_policy(
            policy, rng, eligible, ranks, bge, k,
            anchor_negatives=anchor_groups[0]['negatives'])
        group_picks = [copy.deepcopy(first) for _ in range(n_groups)]
        return {'group_picks': group_picks, 'shared_groups': True,
                'non_shared_group_exception': False,
                'sampling_blocks': [0] * n_groups, 'rng_used': True,
                'seed_u64': seed_u64, 'sampling_keys': [key],
                'sample_once': True}
    if rng_used:
        # 理论不可达（旧 hard 两组三元组恒相同）；若出现不一致，按组独立 block 并审计。
        picks = []
        blocks = []
        keys = []
        seeds = []
        for g in range(n_groups):
            key = sampling_key(policy, sample_seed, fold, domain, conversation, turn,
                               topic, g)
            seed_u64 = sampling_seed_u64(key)
            rng = np.random.default_rng(seed_u64)
            picks.append(_sample_group_for_policy(
                policy, rng, eligible, ranks, bge, k,
                anchor_negatives=anchor_groups[g]['negatives']))
            blocks.append(g)
            keys.append(key)
            seeds.append(seed_u64)
        return {'group_picks': picks, 'shared_groups': False,
                'non_shared_group_exception': n_groups >= 2,
                'sampling_blocks': blocks, 'rng_used': True,
                'seed_u64': seeds[0] if len(seeds) == 1 else seeds,
                'sampling_keys': keys, 'sample_once': False}
    # 确定性策略：无 RNG；同样按共享规则计算一次并复用（结果与逐组相同）。
    first = _sample_group_for_policy(
        policy, None, eligible, ranks, bge, k,
        anchor_negatives=anchor_groups[0]['negatives'])
    group_picks = [copy.deepcopy(first) for _ in range(n_groups)]
    return {'group_picks': group_picks, 'shared_groups': bool(shared),
            'non_shared_group_exception': bool(n_groups >= 2 and not shared),
            'sampling_blocks': [0] * n_groups, 'rng_used': False,
            'seed_u64': None, 'sampling_keys': [], 'sample_once': True}


def _build_policy_groups(anchor: Mapping[str, Any], pick_info: Mapping[str, Any],
                         doc_list: Sequence[str], ranks: np.ndarray, bge: np.ndarray,
                         chunks: np.ndarray | None, rels: Sequence[int | None],
                         *, policy: str, weight_explicit: float,
                         weight_unlabeled: float) -> tuple[list[dict], dict]:
    """由采样 picks 构建与旧 schema 一致的组条目，并统计源/复用/回退等。"""
    anchor_groups = list(anchor.get('groups') or [])
    group_picks = pick_info['group_picks']
    groups: list[dict] = []
    source_counts: dict[str, int] = {}
    seen_docs: set[int] = set()
    cross_group_reuse = 0
    negative_occurrences = 0
    fallback_count = 0
    band_available = 0
    tail_available = 0
    slot_kept_count = 0
    band_fallback_count = 0
    tail_fallback_count = 0
    bge_fallback_count = 0
    for g_idx, (anchor_group, picks) in enumerate(zip(anchor_groups, group_picks)):
        pos = copy.deepcopy(anchor_group['positive'])
        idxs = [int(x) for x in picks['indices']]
        sources = [str(x) for x in picks['sources']]
        per_slot = list(picks.get('per_slot') or [{} for _ in idxs])
        if len(idxs) != len(set(idxs)):
            raise RuntimeError(f'{policy}: 组内负例重复 {idxs}')
        negs: list[dict] = []
        for slot, (idx, source, slot_meta) in enumerate(zip(idxs, sources, per_slot)):
            raw_rel = rels[idx]
            explicit = raw_rel is not None and raw_rel == 0
            raw_weight = weight_explicit if explicit else weight_unlabeled
            is_fallback = bool(slot_meta.get('fallback', False))
            entry = {
                'candidate_index': int(idx),
                'doc_id': str(doc_list[idx]),
                'lighton_rank': int(ranks[idx]),
                'bge_full_rank': (float(bge[idx]) if math.isfinite(float(bge[idx])) else None),
                'best_chunk': (int(chunks[idx]) if chunks is not None else None),
                'source': str(source),
                'explicit_non_relevant': bool(explicit),
                'rel': raw_rel,
                'raw_weight': float(raw_weight),
                'weight': 0.0,
                'policy_slot': f'slot{slot}',
                'fallback': is_fallback,
            }
            if policy in SLOT_REPLACEMENT_POLICIES:
                entry['replacement_status'] = slot_meta.get('replacement_status', 'locked')
                if 'original_candidate_index' in slot_meta:
                    orig_idx = int(slot_meta['original_candidate_index'])
                    entry['original_candidate_index'] = orig_idx
                    entry['original_doc_id'] = str(doc_list[orig_idx])
                    entry['original_source'] = str(slot_meta.get('original_source', ''))
                entry['slot_kept'] = bool(slot_meta.get('slot_kept', False))
            if policy == 'bge':
                entry['bge_valid'] = bool(slot_meta.get('bge_valid', False))
            negs.append(entry)
            source_counts[source] = source_counts.get(source, 0) + 1
            negative_occurrences += 1
            if idx in seen_docs:
                cross_group_reuse += 1
            if is_fallback:
                fallback_count += 1
                if policy == 'band':
                    band_fallback_count += 1
                elif policy == 'tail':
                    tail_fallback_count += 1
                elif policy == 'bge':
                    bge_fallback_count += 1
            if policy in SLOT_REPLACEMENT_POLICIES and slot_meta.get('slot_kept'):
                slot_kept_count += 1
        weight_sum = sum(n['raw_weight'] for n in negs)
        if weight_sum <= 0:
            raise RuntimeError('负例权重和必须为正')
        for n in negs:
            n['weight'] = float(n['raw_weight'] / weight_sum)
            seen_docs.add(int(n['candidate_index']))
        groups.append({
            'group_index': int(g_idx),
            'positive': pos,
            'negatives': negs,
            'weight_sum': float(weight_sum),
        })
        band_available = max(band_available, int(picks.get('band_available', 0)))
        tail_available = max(tail_available, int(picks.get('tail_available', 0)))
    audit = {
        'negative_sources': source_counts,
        'cross_group_reuse': int(cross_group_reuse),
        'negative_occurrences': int(negative_occurrences),
        'distinct_negatives': len(seen_docs),
        'fallback_count': int(fallback_count),
        'fallback_rate': (float(fallback_count) / float(negative_occurrences)
                          if negative_occurrences else 0.0),
        'slot_kept_count': int(slot_kept_count),
        'band_available': int(band_available),
        'tail_available': int(tail_available),
        'band_fallback_count': int(band_fallback_count),
        'tail_fallback_count': int(tail_fallback_count),
        'bge_fallback_count': int(bge_fallback_count),
        'triples': [[str(n['doc_id']) for n in g['negatives']] for g in groups],
        'triple_candidate_indices': [[int(n['candidate_index']) for n in g['negatives']]
                                     for g in groups],
        'slot_sources': [[str(n['source']) for n in g['negatives']] for g in groups],
    }
    return groups, audit


def _augment_stats(base_stats: Mapping[str, Any], audit: Mapping[str, Any],
                   policy: str, sample_seed: int, eligible_negatives: int,
                   excluded_identity: int, n_groups: int,
                   pick_info: Mapping[str, Any]) -> dict:
    stats = dict(base_stats)
    stats.update({
        'policy': policy,
        'sample_seed': int(sample_seed),
        'negative_sources': dict(audit.get('negative_sources', {})),
        'eligible_negatives': int(eligible_negatives),
        'negative_occurrences': int(audit.get('negative_occurrences', 0)),
        'cross_group_reuse': int(audit.get('cross_group_reuse', 0)),
        'distinct_negatives': int(audit.get('distinct_negatives', 0)),
        'fallback_count': int(audit.get('fallback_count', 0)),
        'fallback_rate': float(audit.get('fallback_rate', 0.0)),
        'slot_kept_count': int(audit.get('slot_kept_count', 0)),
        'band_available': int(audit.get('band_available', 0)),
        'tail_available': int(audit.get('tail_available', 0)),
        'band_fallback_count': int(audit.get('band_fallback_count', 0)),
        'tail_fallback_count': int(audit.get('tail_fallback_count', 0)),
        'bge_fallback_count': int(audit.get('bge_fallback_count', 0)),
        'excluded_identity': int(excluded_identity),
        'groups': int(n_groups),
        'triples': audit.get('triples', []),
        'triple_candidate_indices': audit.get('triple_candidate_indices', []),
        'slot_sources': audit.get('slot_sources', []),
        'shared_groups': bool(pick_info.get('shared_groups', False)),
        'non_shared_group_exception': bool(pick_info.get('non_shared_group_exception', False)),
        'sampling_blocks': list(pick_info.get('sampling_blocks', [])),
        'sample_once': bool(pick_info.get('sample_once', True)),
        'rng_used': bool(pick_info.get('rng_used', False)),
        'seed_u64': pick_info.get('seed_u64'),
        'sampling_keys': pick_info.get('sampling_keys', []),
    })
    return stats


def select_turn_groups_policy(query_row: Mapping[str, Any], doc_ids: Sequence[str],
                              y_pool: Sequence[Any], R: int | None, H: int | None,
                              raw_diff: Sequence[float], full_best_chunk: Sequence[Any] | None,
                              bge_full_rank: Sequence[Any] | None,
                              doc_texts: Mapping[str, str],
                              qrels: Mapping[str, Any] | None = None,
                              rel: Sequence[Any] | None = None,
                              *, policy: str = 'hard', sample_seed: int = 42,
                              fold: int = 0, domain: str = '', conversation: str = '',
                              turn: int = 0, topic: str = '', max_groups: int = 2,
                              negatives_per_group: int = 3,
                              weight_explicit: float = 1.0,
                              weight_unlabeled: float = 0.5) -> dict:
    """按固定策略选本轮正负例组；输出 schema 沿用旧 `select_turn_groups`。

    hard 直接复用旧三槽策略；其余策略在相同合格负例集合上按契约采样。
    随机流只依赖 `[policy, sample_seed, fold, domain, conversation, turn, topic, block]`。
    """
    policy = _validate_policy(policy)
    sample_seed = _validate_int_seed('sample_seed', sample_seed)
    fold_i = _validate_fold_value(fold)
    turn_i = _validate_int_seed('turn', turn, minimum=0, maximum=2 ** 31 - 1)
    k = int(negatives_per_group)
    if k < 1:
        raise ValueError(f'negatives_per_group 必须为正: {negatives_per_group!r}')
    # 旧函数完成全部输入/标签/qrels 校验，并提供 hard 语义与正例选择。
    anchor = TA.select_turn_groups(
        query_row, doc_ids, y_pool, R, H, raw_diff, full_best_chunk, bge_full_rank,
        doc_texts=doc_texts, qrels=qrels, rel=rel, max_groups=int(max_groups),
        negatives_per_group=k, weight_explicit=float(weight_explicit),
        weight_unlabeled=float(weight_unlabeled))
    doc_list = [str(d) for d in doc_ids]
    n_cand = len(doc_list)
    raw = TA._validate_vector('raw_diff', raw_diff, n_cand)
    ranks = TA.lighton_ranks(raw)
    bge = _canonical_bge(bge_full_rank, n_cand)
    chunks = _canonical_chunks(full_best_chunk, n_cand)
    elig = _eligibility_details(doc_list, y_pool, doc_texts)
    eligible = elig['eligible']
    positives = elig['positives']
    excluded = elig['excluded']
    # 校验重算资格集合与旧函数一致（跳过 no_positive 时旧统计的 eligible_negatives=0）
    if not (anchor['skipped'] and anchor.get('skip_reason') == 'no_positive'):
        old_elig = int(anchor['stats'].get('eligible_negatives', -1))
        if old_elig != len(eligible):
            raise RuntimeError(f'资格负例数不一致: {len(eligible)} != {old_elig}')

    if anchor['skipped']:
        stats = _augment_stats(
            anchor['stats'], {
                'negative_sources': {}, 'negative_occurrences': 0,
                'cross_group_reuse': 0, 'distinct_negatives': 0,
                'fallback_count': 0, 'fallback_rate': 0.0, 'slot_kept_count': 0,
                'band_available': 0, 'tail_available': 0,
                'band_fallback_count': 0, 'tail_fallback_count': 0,
                'bge_fallback_count': 0, 'triples': [],
                'triple_candidate_indices': [], 'slot_sources': [],
            }, policy, sample_seed,
            len(eligible),
            int(anchor['stats'].get('excluded_identity', len(excluded))),
            0, {'shared_groups': False, 'non_shared_group_exception': False,
                'sampling_blocks': [], 'sample_once': True, 'rng_used': False,
                'seed_u64': None, 'sampling_keys': []})
        stats['eligible_negatives_computed'] = len(eligible)
        stats['legacy_eligible_negatives'] = int(
            anchor['stats'].get('eligible_negatives', 0))
        out = dict(anchor)
        out['stats'] = stats
        return out

    if policy == 'hard':
        groups = copy.deepcopy(anchor['groups'])
        old_stats = anchor['stats']
        source_counts = dict(old_stats.get('negative_sources', {}))
        neg_occ = int(old_stats.get('negative_occurrences', 0))
        x = int(old_stats.get('cross_group_reuse', 0))
        seen: set[int] = set()
        repl = 0
        for g in groups:
            for n in g['negatives']:
                idx = int(n['candidate_index'])
                if idx in seen:
                    repl += 1
                seen.add(idx)
        if repl != x:
            raise RuntimeError('hard 跨组复用统计与旧函数不一致')
        fallback = int(source_counts.get('bge_fallback', 0)) + \
            int(source_counts.get('lighton_fallback', 0))
        fallback += int(source_counts.get('band_fallback', 0)) + \
            int(source_counts.get('tail_fallback', 0)) + \
            int(source_counts.get('bge_lighton_fallback', 0))
        audit = {
            'negative_sources': source_counts,
            'cross_group_reuse': x,
            'negative_occurrences': neg_occ,
            'distinct_negatives': len(seen),
            'fallback_count': fallback,
            'fallback_rate': float(fallback) / float(neg_occ) if neg_occ else 0.0,
            'slot_kept_count': 0,
            'band_available': 0,
            'tail_available': 0,
            'band_fallback_count': int(source_counts.get('band_fallback', 0)),
            'tail_fallback_count': int(source_counts.get('tail_fallback', 0)),
            'bge_fallback_count': int(source_counts.get('bge_fallback', 0)),
            'triples': [[str(n['doc_id']) for n in g['negatives']] for g in groups],
            'triple_candidate_indices': [[int(n['candidate_index'])
                                          for n in g['negatives']] for g in groups],
            'slot_sources': [[str(n['source']) for n in g['negatives']] for g in groups],
        }
        pick_info = {
            'shared_groups': (len(groups) >= 2 and
                              audit['triple_candidate_indices'][0] ==
                              audit['triple_candidate_indices'][1]),
            'non_shared_group_exception': False,
            'sampling_blocks': [0] * len(groups), 'sample_once': True,
            'rng_used': False, 'seed_u64': None, 'sampling_keys': [],
        }
        stats = _augment_stats(
            anchor['stats'], audit, policy, sample_seed,
            len(eligible), len(excluded), len(groups), pick_info)
        stats['eligible_negatives_computed'] = len(eligible)
        # 硬策略下若两组三元组不同，如实标记但不算随机例外。
        pick_info['shared_groups'] = (len(groups) >= 2 and
                                      audit['triple_candidate_indices'][0] ==
                                      audit['triple_candidate_indices'][1])
        out = dict(anchor)
        out['groups'] = groups
        out['stats'] = stats
        return out

    pick_info = _pick_policy_groups(
        policy, anchor, eligible, ranks, bge, k, sample_seed=sample_seed,
        fold=int(fold_i), domain=str(domain), conversation=str(conversation),
        turn=int(turn_i), topic=str(topic))
    rels = TA._normalize_qrels(qrels, rel, doc_list, n_cand)
    groups, audit = _build_policy_groups(
        anchor, pick_info, doc_list, ranks, bge, chunks, rels,
        policy=policy, weight_explicit=float(weight_explicit),
        weight_unlabeled=float(weight_unlabeled))
    stats = _augment_stats(
        anchor['stats'], audit, policy, sample_seed,
        len(eligible), len(excluded), len(groups), pick_info)
    stats['eligible_negatives_computed'] = len(eligible)
    out = {
        'topic': str(anchor.get('topic', '')),
        'domain': str(anchor.get('domain', '')),
        'conversation': str(anchor.get('conversation', '')),
        'turn': int(anchor.get('turn', 0)),
        'R': anchor.get('R'), 'H': anchor.get('H'),
        'missed_recall': bool(anchor.get('missed_recall', False)),
        'n_positives_pool': int(anchor.get('n_positives_pool', len(positives))),
        'n_candidates': int(anchor.get('n_candidates', n_cand)),
        'doc_ids': doc_list,
        'groups': groups,
        'skipped': False,
        'skip_reason': None,
        'skip_detail': {},
        'stats': stats,
    }
    return out
# --------------------------------------------------------------------------- A 标签视图与样本构建

def _a_view_fold_dir(a_label_dir: Path | str, fold: int | None) -> Path:
    base = Path(a_label_dir)
    return base / (f'fold{int(fold)}' if fold is not None else 'full')


def _scalar_str(value: Any) -> str:
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode('utf-8')
    arr = np.asarray(value)
    flat = arr.reshape(-1)
    if flat.size != 1:
        raise ValueError(f'期望标量，收到形状 {arr.shape}')
    item = flat[0]
    if isinstance(item, (bytes, bytearray)):
        return bytes(item).decode('utf-8')
    return str(item)


def _a_row_indices_for_fold(queries_all: Sequence[Mapping[str, Any]],
                            conv_fold: Mapping[str, int],
                            fold: int | None) -> tuple[list[int], list[str], list[str]]:
    all_convs = sorted({str(q['conversation']) for q in queries_all})
    missing = [c for c in all_convs if c not in conv_fold]
    if missing:
        raise ValueError(f'折分缺少对话 {missing[:3]}')
    if fold is None:
        a_convs = set(all_convs)
        b_convs: set[str] = set()
        a_indices = list(range(len(queries_all)))
    else:
        f = int(fold)
        a_convs = {c for c in all_convs if int(conv_fold[c]) != f}
        b_convs = {c for c in all_convs if int(conv_fold[c]) == f}
        inter = a_convs & b_convs
        if inter:
            raise RuntimeError(f'A/B 对话交集非零: {sorted(inter)[:3]}')
        a_indices = [i for i, q in enumerate(queries_all)
                     if str(q['conversation']) in a_convs]
    if not a_indices:
        raise ValueError(f'fold={fold} 的 A 没有任何轮次')
    return a_indices, sorted(a_convs), sorted(b_convs)


def write_a_label_views(source_root: Path | str, cfg: Mapping[str, Any],
                        fold: int | None, out_dir: Path | str,
                        domains: Sequence[str] | None = None) -> dict:
    """把每域 Train 标签按 A 侧切出并原子写入 `<out_dir>/fold<f>/<domain>.npz`。

    视图只保留 A 行（及 A topics/qrels 派生摘要），不带任何 B 行标签；供训练进程
    通过 `a_label_dir` 读取，避免训练阶段直接打开完整标签矩阵。
    """
    enforce_offline_env()
    source_root = Path(source_root)
    fold_i = _validate_fold_value(fold, allow_none=True)
    domain_list = _config_domains(cfg, domains)
    acfg = _acfg(cfg)
    pool_size = int((cfg.get('candidate') or {}).get('pool_size', 150))
    if pool_size <= 0:
        raise ValueError('candidate.pool_size 必须为正')
    folds = load_folds(source_root)
    n_folds = int(folds['n_folds'])
    if fold_i is not None and not (0 <= fold_i < n_folds):
        raise ValueError(f'fold 超出范围 0..{n_folds - 1}: {fold_i}')
    fold_dir = _a_view_fold_dir(Path(out_dir), fold_i)
    files: dict[str, dict] = {}
    domain_digests: dict[str, str] = {}
    domain_convs: dict[str, list[str]] = {}
    for domain in domain_list:
        queries_all = TA._load_queries_table(source_root, 'train', domain)
        conv_fold = fold_assignment(folds, domain)
        a_indices, a_convs, _b_convs = _a_row_indices_for_fold(
            queries_all, conv_fold, fold_i)
        a_topics = [str(queries_all[i]['topic']) for i in a_indices]
        cands_all, docs_all = TA._load_candidates_domain(
            source_root, 'train', domain, queries_all, pool_size)
        labels = TA._load_labels_domain(source_root, domain, queries_all, pool_size)
        qrels = TA._load_qrels_for_topics(domain, 'train', cfg, set(a_topics))
        idx = np.asarray(a_indices, dtype=np.int64)
        y_a = np.asarray(labels['y'][idx], dtype=np.uint8)
        R_a = np.asarray(labels['R'][idx], dtype=np.int32)
        H_a = np.asarray(labels['H'][idx], dtype=np.int32)
        if len(y_a) != len(a_indices):
            raise RuntimeError(f'{domain}: A 标签行数 {len(y_a)} != {len(a_indices)}')
        digest = hashlib.sha256()
        for pos, qi in enumerate(a_indices):
            q = queries_all[qi]
            docs = docs_all[qi]
            qrels_topic = qrels.get(str(q['topic']), {})
            rels = [qrels_topic.get(d) for d in docs]
            TA._a_label_digest_update(
                digest, str(q['topic']), np.asarray(y_a[pos], dtype=np.uint8),
                int(R_a[pos]), int(H_a[pos]), rels, docs)
        digest_hex = digest.hexdigest()
        domain_digests[domain] = digest_hex
        domain_convs[domain] = a_convs
        source_path = Path(str(labels['path']))
        source_sha = sha256_file(source_path)
        fold_dir.mkdir(parents=True, exist_ok=True)
        npz_path = fold_dir / f'{domain}.npz'
        atomic_npz(
            npz_path,
            topics=np.asarray(a_topics, dtype=str),
            y=y_a, R=R_a, H=H_a,
            fold=np.asarray(-1 if fold_i is None else fold_i, dtype=np.int32),
            domain=np.asarray(domain),
            a_label_digest=np.asarray(digest_hex),
            source_sha256=np.asarray(source_sha),
        )
        npz_sha = sha256_file(npz_path)
        meta = {
            'schema': SCHEMA_A_LABELS,
            'domain': domain,
            'fold': fold_i,
            'a_only': True,
            'b_rows_included': 0,
            'row_count': int(len(a_indices)),
            'topics_hash': fingerprint(a_topics),
            'a_label_digest': digest_hex,
            'source_path': str(source_path),
            'source_sha256': source_sha,
            'npz_sha256': npz_sha,
            'a_conversation_count': len(a_convs),
            'a_conversation_set_hash': fingerprint(a_convs),
            'created_utc': _utc_now(),
            'code_sha': TA._code_sha(),
            'config_sha': _config_fingerprint(cfg),
        }
        meta_path = npz_path.with_suffix('.meta.json')
        atomic_json(meta_path, meta)
        files[domain] = {
            'path': str(npz_path), 'meta_path': str(meta_path),
            'sha256': npz_sha, 'meta_sha256': sha256_file(meta_path),
            'rows': int(len(a_indices)), 'topics_hash': fingerprint(a_topics),
            'a_label_digest': digest_hex,
        }
    overall_digest = fingerprint(domain_digests)
    manifest = {
        'schema': SCHEMA_A_LABELS,
        'fold': fold_i,
        'domains': domain_list,
        'a_only': True,
        'b_rows_included': 0,
        'files': files,
        'domain_label_digests': domain_digests,
        'a_label_digest': overall_digest,
        'a_conversation_set_hash': fingerprint(
            {d: domain_convs[d] for d in domain_list}),
        'a_conversation_counts': {d: len(domain_convs[d]) for d in domain_list},
        'created_utc': _utc_now(),
        'code_sha': TA._code_sha(),
        'ablation_source_sha': _ablation_source_sha(),
        'config_sha': _config_fingerprint(cfg),
    }
    manifest_path = fold_dir / 'manifest.json'
    atomic_json(manifest_path, manifest)
    return {
        'dir': str(out_dir), 'fold_dir': str(fold_dir), 'fold': fold_i,
        'domains': domain_list, 'files': files,
        'manifest_path': str(manifest_path),
        'manifest_sha256': sha256_file(manifest_path),
        'domain_label_digests': domain_digests,
        'a_label_digest': overall_digest,
        'a_conversation_set_hash': manifest['a_conversation_set_hash'],
        'a_conversation_counts': manifest['a_conversation_counts'],
    }


def _load_a_label_view_domain(a_label_dir: Path | str, domain: str,
                              fold: int | None, expected_topics: Sequence[str],
                              pool_size: int) -> dict:
    base = Path(a_label_dir)
    candidates = [_a_view_fold_dir(base, fold) / f'{domain}.npz', base / f'{domain}.npz']
    npz_path = next((p for p in candidates if p.is_file()), None)
    if npz_path is None:
        raise FileNotFoundError(
            f'缺少 A 侧标签视图 {domain}: 尝试 {[str(p) for p in candidates]}')
    meta_path = npz_path.with_suffix('.meta.json')
    meta: dict | None = None
    if meta_path.is_file():
        meta = read_json(meta_path)
        # 兼容本模块 writer 与 pipeline `_ensure_a_label_views` 写出的 A 侧视图。
        if meta.get('schema') not in (SCHEMA_A_LABELS,
                                      'top100-ablation-a-label-view-v1'):
            raise ValueError(f'{meta_path}: schema 错误 {meta.get("schema")!r}')
        if 'a_only' in meta and meta.get('a_only') is not True:
            raise ValueError(f'{meta_path}: A 视图标记错误（禁止包含 B 标签）')
        if int(meta.get('b_rows_included', 0)) != 0:
            raise ValueError(f'{meta_path}: A 视图声明包含 B 标签')
        if meta.get('domain') is not None and str(meta.get('domain')) != str(domain):
            raise ValueError(f'{meta_path}: domain 不一致')
        if fold is not None and meta.get('fold') is not None and int(meta['fold']) != int(fold):
            raise ValueError(f'{meta_path}: fold={meta.get("fold")} 与请求 {fold} 不一致')
        if meta.get('npz_sha256') is not None and \
                str(meta['npz_sha256']) != sha256_file(npz_path):
            raise ValueError(f'{meta_path}: npz 文件哈希不一致')
    with np.load(npz_path, allow_pickle=False) as data:
        for key in ('topics', 'y', 'R', 'H'):
            if key not in data.files:
                raise ValueError(f'{npz_path}: 缺少数组 {key}')
        topics = [str(x) for x in np.asarray(data['topics']).tolist()]
        y = np.asarray(data['y'], dtype=np.uint8)
        R = np.asarray(data['R'], dtype=np.int32)
        H = np.asarray(data['H'], dtype=np.int32)
        fold_val = (int(np.asarray(data['fold']).reshape(-1)[0])
                    if 'fold' in data.files else None)
        domain_val = (_scalar_str(data['domain']) if 'domain' in data.files else None)
        digest_val = (_scalar_str(data['a_label_digest'])
                      if 'a_label_digest' in data.files else None)
        source_sha = (_scalar_str(data['source_sha256'])
                      if 'source_sha256' in data.files else None)
    exp = [str(t) for t in expected_topics]
    stored_topics = topics
    n = len(topics)
    if y.shape != (n, pool_size) or R.shape != (n,) or H.shape != (n,):
        raise ValueError(f'{npz_path}: A 视图数组形状错误 {y.shape}/{R.shape}/{H.shape}')
    if ((y != 0) & (y != 1)).any():
        raise ValueError(f'{npz_path}: y 含 0/1 之外的值')
    if not np.array_equal(H, y.sum(axis=1, dtype=np.int32)):
        raise ValueError(f'{npz_path}: H 与 y.sum 不一致')
    if meta is not None and meta.get('digest') and \
            meta.get('schema') == 'top100-ablation-a-label-view-v1':
        recomputed = fingerprint({
            'domain': str(domain), 'fold': int(fold) if fold is not None else None,
            'topics': stored_topics,
            'y_sha': hashlib.sha256(y.tobytes()).hexdigest(),
            'R_sha': hashlib.sha256(R.tobytes()).hexdigest(),
            'H_sha': hashlib.sha256(H.tobytes()).hexdigest(),
        })
        if recomputed != str(meta['digest']):
            raise ValueError(f'{meta_path}: A 视图 digest 与 npz 内容不一致')
    if len(topics) != len(set(topics)) or set(topics) != set(exp) or len(topics) != len(exp):
        raise ValueError(f'{npz_path}: A 视图 topics 与请求 A 轮次不一致（可能混入 B 行）')
    if topics != exp:
        order = {t: i for i, t in enumerate(topics)}
        idx = np.asarray([order[t] for t in exp], dtype=np.int64)
        y, R, H = y[idx], R[idx], H[idx]
        topics = exp
    if fold is not None and fold_val is not None and int(fold_val) != int(fold):
        raise ValueError(f'{npz_path}: fold 数组 {fold_val} 与请求 {fold} 不一致')
    if domain_val is not None and domain_val != str(domain):
        raise ValueError(f'{npz_path}: domain 数组 {domain_val!r} 与请求不一致')
    if meta is not None and meta.get('a_label_digest') and digest_val:
        if str(meta['a_label_digest']) != digest_val:
            raise ValueError(f'{meta_path}: a_label_digest 与 npz 不一致')
    return {
        'topics': topics, 'y': y, 'R': R, 'H': H,
        'path': str(npz_path), 'sha256': sha256_file(npz_path),
        'meta': meta, 'a_label_digest': digest_val, 'source_sha256': source_sha,
        'labels_source': 'a_view',
    }


def _load_a_labels_source(source_root: Path, domain: str,
                          queries_all: Sequence[Mapping[str, Any]],
                          a_indices: Sequence[int], pool_size: int) -> dict:
    full = TA._load_labels_domain(source_root, domain, queries_all, pool_size)
    idx = np.asarray(list(a_indices), dtype=np.int64)
    topics = [str(queries_all[i]['topic']) for i in a_indices]
    path = Path(str(full['path']))
    return {
        'topics': topics,
        'y': np.asarray(full['y'][idx], dtype=np.uint8),
        'R': np.asarray(full['R'][idx], dtype=np.int32),
        'H': np.asarray(full['H'][idx], dtype=np.int32),
        'path': str(path), 'sha256': sha256_file(path), 'meta': None,
        'a_label_digest': None, 'source_sha256': sha256_file(path),
        'labels_source': 'source_sliced',
    }


def _sample_sort_key(sample: Mapping[str, Any]) -> tuple:
    return (str(sample.get('domain', '')), str(sample.get('conversation', '')),
            int(sample.get('turn', 0)), str(sample.get('topic', '')))


def _canonical_samples_view(samples: Sequence[Mapping[str, Any]]) -> list[dict]:
    """用于 data_view_hash/样本哈希的规范样本视图；只含 A 训练所需字段。"""
    out: list[dict] = []
    for s in sorted(samples, key=_sample_sort_key):
        groups_out = []
        for g in s.get('groups', []):
            pos = g.get('positive', {})
            negs = []
            for n in g.get('negatives', []):
                negs.append({
                    'doc_id': str(n.get('doc_id')),
                    'candidate_index': int(n.get('candidate_index')),
                    'lighton_rank': int(n.get('lighton_rank')),
                    'bge_full_rank': n.get('bge_full_rank'),
                    'best_chunk': n.get('best_chunk'),
                    'source': str(n.get('source')),
                    'explicit_non_relevant': bool(n.get('explicit_non_relevant')),
                    'rel': n.get('rel'),
                    'raw_weight': float(n.get('raw_weight')),
                    'weight': float(n.get('weight')),
                    'text_sha': str(n.get('text_sha', '')),
                })
            groups_out.append({
                'group_index': int(g.get('group_index', 0)),
                'positive': {
                    'doc_id': str(pos.get('doc_id')),
                    'candidate_index': int(pos.get('candidate_index')),
                    'lighton_rank': int(pos.get('lighton_rank')),
                    'bge_full_rank': pos.get('bge_full_rank'),
                    'best_chunk': pos.get('best_chunk'),
                    'rel': pos.get('rel'),
                    'weight': float(pos.get('weight', 1.0)),
                    'text_sha': str(pos.get('text_sha', '')),
                },
                'negatives': negs,
            })
        out.append({
            'topic': str(s.get('topic', '')),
            'domain': str(s.get('domain', '')),
            'conversation': str(s.get('conversation', '')),
            'turn': int(s.get('turn', 0)),
            'query_sha': TA._text_sha(str(s.get('query', ''))),
            'history_sha': TA._text_sha(str(s.get('history', '') or '')),
            'R': s.get('R'), 'H': s.get('H'),
            'n_positives_pool': int(s.get('n_positives_pool', 0)),
            'missed_recall': bool(s.get('missed_recall', False)),
            'groups': groups_out,
        })
    return out


def hash_positive_samples(samples: Sequence[Mapping[str, Any]]) -> str:
    """正例选择/顺序哈希（不含负例策略与模型种子）。"""
    payload = []
    for s in sorted(samples, key=_sample_sort_key):
        groups = [{
            'group_index': int(g.get('group_index', 0)),
            'positive': {
                'doc_id': str(g.get('positive', {}).get('doc_id')),
                'candidate_index': int(g.get('positive', {}).get('candidate_index')),
                'lighton_rank': int(g.get('positive', {}).get('lighton_rank')),
                'best_chunk': g.get('positive', {}).get('best_chunk'),
                'rel': g.get('positive', {}).get('rel'),
            },
        } for g in s.get('groups', [])]
        payload.append({
            'key': [str(s.get('domain', '')), str(s.get('conversation', '')),
                    int(s.get('turn', 0)), str(s.get('topic', ''))],
            'R': s.get('R'), 'H': s.get('H'),
            'n_positives_pool': int(s.get('n_positives_pool', 0)),
            'groups': groups,
        })
    return fingerprint(payload)


def hash_negative_samples(samples: Sequence[Mapping[str, Any]]) -> str:
    """负例 ID/顺序/权重/文本哈希（不含正例之外的新增审计字段）。"""
    payload = []
    for s in sorted(samples, key=_sample_sort_key):
        groups = []
        for g in s.get('groups', []):
            negs = [{
                'doc_id': str(n.get('doc_id')),
                'candidate_index': int(n.get('candidate_index')),
                'source': str(n.get('source')),
                'explicit_non_relevant': bool(n.get('explicit_non_relevant')),
                'rel': n.get('rel'),
                'raw_weight': float(n.get('raw_weight')),
                'weight': float(n.get('weight')),
                'lighton_rank': int(n.get('lighton_rank')),
                'bge_full_rank': n.get('bge_full_rank'),
                'best_chunk': n.get('best_chunk'),
                'text_sha': str(n.get('text_sha', '')),
            } for n in g.get('negatives', [])]
            groups.append({'group_index': int(g.get('group_index', 0)),
                           'negatives': negs})
        payload.append({
            'key': [str(s.get('domain', '')), str(s.get('conversation', '')),
                    int(s.get('turn', 0)), str(s.get('topic', ''))],
            'groups': groups,
        })
    return fingerprint(payload)


def hash_samples(samples: Sequence[Mapping[str, Any]]) -> str:
    """完整样本结构哈希（正例+负例+输入文本摘要，不含新增审计字段）。"""
    payload = []
    for s in sorted(samples, key=_sample_sort_key):
        groups = []
        for g in s.get('groups', []):
            pos = g.get('positive', {})
            groups.append({
                'group_index': int(g.get('group_index', 0)),
                'positive': {
                    'doc_id': str(pos.get('doc_id')),
                    'candidate_index': int(pos.get('candidate_index')),
                    'lighton_rank': int(pos.get('lighton_rank')),
                    'best_chunk': pos.get('best_chunk'),
                    'rel': pos.get('rel'),
                    'weight': float(pos.get('weight', 1.0)),
                    'text_sha': str(pos.get('text_sha', '')),
                },
                'negatives': [{
                    'doc_id': str(n.get('doc_id')),
                    'candidate_index': int(n.get('candidate_index')),
                    'source': str(n.get('source')),
                    'explicit_non_relevant': bool(n.get('explicit_non_relevant')),
                    'rel': n.get('rel'),
                    'raw_weight': float(n.get('raw_weight')),
                    'weight': float(n.get('weight')),
                    'lighton_rank': int(n.get('lighton_rank')),
                    'bge_full_rank': n.get('bge_full_rank'),
                    'best_chunk': n.get('best_chunk'),
                    'text_sha': str(n.get('text_sha', '')),
                } for n in g.get('negatives', [])],
            })
        payload.append({
            'key': [str(s.get('domain', '')), str(s.get('conversation', '')),
                    int(s.get('turn', 0)), str(s.get('topic', ''))],
            'query_sha': TA._text_sha(str(s.get('query', ''))),
            'history_sha': TA._text_sha(str(s.get('history', '') or '')),
            'R': s.get('R'), 'H': s.get('H'),
            'n_positives_pool': int(s.get('n_positives_pool', 0)),
            'groups': groups,
        })
    return fingerprint(payload)


def data_view_hash_ablation(bundle: Mapping[str, Any]) -> str:
    """A 数据视图哈希：与旧 canonical view 相同结构，但显式包含 policy/sample_seed。"""
    payload = {
        'schema': SCHEMA_SAMPLES_ABLATION,
        'fold': bundle.get('fold'),
        'domains': list(bundle.get('domains', [])),
        'policy': str(bundle.get('policy')),
        'sample_seed': int(bundle.get('sample_seed')),
        'a_label_digest': bundle.get('a_label_digest'),
        'a_conversation_set_hash': bundle.get('a_conversation_set_hash'),
        'a_turn_keys_hash': bundle.get('a_turn_keys_hash'),
        'samples': _canonical_samples_view(bundle.get('samples', [])),
    }
    return fingerprint(payload)


def train_input_signature_ablation(bundle: Mapping[str, Any], cfg: Mapping[str, Any],
                                   model_info: Mapping[str, Any] | None = None,
                                   adapter_cfg: Mapping[str, Any] | None = None,
                                   *, row_id: str | None = None,
                                   model_seed: int | None = None) -> str:
    """训练输入签名：A 视图 + 策略/采样种子 + 有效模型种子 + 固定协议/代码。"""
    acfg = dict(adapter_cfg or _acfg(cfg))
    if model_info is None:
        model_info = _model_info(cfg)
    return fingerprint({
        'schema': SCHEMA_TRAIN_META_ABLATION,
        'data_view_hash': data_view_hash_ablation(bundle),
        'policy': str(bundle.get('policy')),
        'sample_seed': int(bundle.get('sample_seed')),
        'row_id': row_id,
        'model_seed': model_seed,
        'a_label_digest': bundle.get('a_label_digest'),
        'a_conversation_set_hash': bundle.get('a_conversation_set_hash'),
        'a_turn_keys_hash': bundle.get('a_turn_keys_hash'),
        'positive_hash': bundle.get('positive_hash'),
        'negative_hash': bundle.get('negative_hash'),
        'samples_hash': bundle.get('samples_hash'),
        'fold': bundle.get('fold'),
        'model_key': model_info.get('key'),
        'model_repo': model_info.get('repo'),
        'model_revision': model_info.get('revision'),
        'model_sha': model_info.get('model_sha'),
        'template': acfg['template'],
        'prompt_sha': r3p.prompt_sha(acfg['template']),
        'prompt_version': r3p.PROMPT_VERSION,
        'thinking': TA.THINKING,
        'max_input_tokens': acfg['max_input_tokens'],
        'adapter_cfg': acfg,
        'adapter_protocol_seed': acfg['train']['seed'],
        'config_sha': _config_fingerprint(cfg),
        'code_sha': TA._code_sha(),
        'adapter_source_sha': TA._source_sha(),
        'ablation_source_sha': _ablation_source_sha(),
    })


def _build_fold_samples_ablation(source_root: Path | str, cfg: Mapping[str, Any],
                                 fold: int | None, *, policy: str = 'hard',
                                 sample_seed: int = 42,
                                 domains: Sequence[str] | None = None,
                                 strict: bool = True,
                                 a_label_dir: Path | str | None = None) -> dict:
    """内部样本构建入口；`a_label_dir` 存在时只读 A 视图。"""
    enforce_offline_env()
    source_root = Path(source_root)
    policy = _validate_policy(policy)
    sample_seed = _validate_int_seed('sample_seed', sample_seed)
    fold_i = _validate_fold_value(fold, allow_none=True)
    acfg = _acfg(cfg)
    domain_list = _config_domains(cfg, domains)
    folds_path = source_root / 'folds/folds.json'
    if not folds_path.is_file():
        raise FileNotFoundError(f'缺少折分文件: {folds_path}')
    folds = load_folds(source_root)
    n_folds = int(folds['n_folds'])
    if fold_i is not None and not (0 <= fold_i < n_folds):
        raise ValueError(f'fold 超出范围 0..{n_folds - 1}: {fold_i}')
    pool_size = int((cfg.get('candidate') or {}).get('pool_size', 150))
    if pool_size <= 0:
        raise ValueError('candidate.pool_size 必须为正')

    all_samples: list[dict] = []
    domain_stats: dict[str, dict] = {}
    a_convs_by_domain: dict[str, list[str]] = {}
    b_convs_by_domain: dict[str, list[str]] = {}
    domain_label_digests: dict[str, str] = {}
    isolation_intersections: dict[str, int] = {}
    a_label_view_info: dict[str, dict] = {}
    a_view_files: dict[str, dict] = {}
    all_turn_keys: list[str] = []
    stream_fold = -1 if fold_i is None else int(fold_i)

    for domain in domain_list:
        queries_all = TA._load_queries_table(source_root, 'train', domain)
        conv_fold = fold_assignment(folds, domain)
        a_indices, a_convs, b_convs = _a_row_indices_for_fold(
            queries_all, conv_fold, fold_i)
        all_convs = sorted({str(q['conversation']) for q in queries_all})
        missing_conv = [c for c in all_convs if c not in conv_fold]
        if missing_conv:
            raise ValueError(f'{domain}: 折分缺少对话 {missing_conv[:3]}')
        isolation_intersections[domain] = 0  # 已由 _a_row_indices_for_fold 断言
        a_convs_set = set(a_convs)
        a_convs_by_domain[domain] = sorted(a_convs_set)
        b_convs_by_domain[domain] = sorted(b_convs)
        a_topics = {str(queries_all[i]['topic']) for i in a_indices}

        cands_all, docs_all = TA._load_candidates_domain(
            source_root, 'train', domain, queries_all, pool_size)
        features = TA._load_features_lighton(source_root, 'train', domain, queries_all,
                                              pool_size, docs_all)
        bge = TA._load_bge_arrays(source_root, 'train', domain, queries_all, pool_size,
                                  cands_all, docs_all)
        if features['best_chunk'] is not None:
            if not np.array_equal(features['best_chunk'], bge['full_best_chunk']):
                raise ValueError(f'{domain}: features_lighton.best_chunk 与 '
                                 f'bge_candidate_scores.full_best_chunk 不一致')
        expected_topics = [str(queries_all[i]['topic']) for i in a_indices]
        if a_label_dir is not None:
            labels = _load_a_label_view_domain(
                a_label_dir, domain, fold_i, expected_topics, pool_size)
            if not set(expected_topics).issubset(set(labels['topics'])):
                raise ValueError(f'{domain}: A 视图未覆盖全部 A 轮次')
            if set(labels['topics']) & {str(queries_all[i]['topic'])
                                        for i in range(len(queries_all))
                                        if i not in set(a_indices)}:
                raise ValueError(f'{domain}: A 视图混入 B 轮次')
            a_view_files[domain] = {
                'path': labels['path'], 'sha256': labels['sha256'],
                'rows': len(labels['topics']),
            }
        else:
            labels = _load_a_labels_source(
                source_root, domain, queries_all, a_indices, pool_size)
        qrels = TA._load_qrels_for_topics(domain, 'train', cfg, a_topics)
        corpus_ids, corpus_texts, resolver = TA._load_corpus_and_resolver(
            source_root, domain, cfg)
        text_by_id = {str(d): t for d, t in zip(corpus_ids, corpus_texts)}
        if len(labels['y']) != len(a_indices):
            raise RuntimeError(f'{domain}: A 标签行数 {len(labels["y"])} != {len(a_indices)}')

        stats = TA._empty_domain_stats()
        stats.update({
            'fallback_count': 0, 'band_fallback_count': 0,
            'tail_fallback_count': 0, 'bge_fallback_count': 0,
            'slot_kept_count': 0, 'distinct_negatives': 0,
        })
        label_digest = hashlib.sha256()
        for pos, qi in enumerate(a_indices):
            q = queries_all[qi]
            docs = docs_all[qi]
            missing_docs = [d for d in docs if d not in text_by_id]
            if missing_docs:
                raise ValueError(f'{domain}/{q["topic"]}: 候选文档不在语料: {missing_docs[:3]}')
            y_row = np.asarray(labels['y'][pos], dtype=np.uint8)
            R = int(labels['R'][pos])
            H = int(labels['H'][pos])
            qrels_topic = qrels.get(str(q['topic']), {})
            rels = [qrels_topic.get(d) for d in docs]
            TA._a_label_digest_update(
                label_digest, str(q['topic']), y_row, R, H, rels, docs)
            doc_texts = {d: text_by_id[d] for d in docs}
            result = select_turn_groups_policy(
                q, docs, y_row, R, H, features['raw_diff'][qi],
                bge['full_best_chunk'][qi], bge['bge_rank'][qi],
                doc_texts=doc_texts, qrels=qrels_topic,
                policy=policy, sample_seed=sample_seed,
                fold=stream_fold, domain=str(domain),
                conversation=str(q['conversation']), turn=int(q['turn']),
                topic=str(q['topic']),
                max_groups=acfg['train']['max_groups'],
                negatives_per_group=acfg['train']['negatives_per_group'],
                weight_explicit=acfg['weights']['explicit_non_relevant'],
                weight_unlabeled=acfg['weights']['unlabeled'])
            stats['turns_total_A'] += 1
            if int(H) > 0:
                stats['turns_with_positive'] += 1
            if R > 0:
                stats['turns_with_R_positive'] += 1
            stats['sum_R'] += max(0, R)
            stats['sum_H'] += max(0, H)
            if result['missed_recall']:
                stats['missed_recall_turns'] += 1
            turn_key = f'{domain}' + chr(0) + f'{q["conversation"]}' + chr(0) + \
                f'{q["turn"]}' + chr(0) + f'{q["topic"]}'
            all_turn_keys.append(turn_key)
            if result['skipped']:
                stats['skipped_turns_A'] += 1
                reason = str(result['skip_reason'])
                stats['skip_reasons'][reason] = stats['skip_reasons'].get(reason, 0) + 1
                if len(stats['skipped_examples']) < 5:
                    stats['skipped_examples'].append({
                        'topic': q['topic'], 'conversation': q['conversation'],
                        'turn': q['turn'], 'reason': reason,
                        'detail': result.get('skip_detail', {})})
                continue
            stats['valid_turns_A'] += 1
            s_stats = result['stats']
            stats['groups'] += int(s_stats.get('groups', 0))
            stats['positives_selected'] += len(result['groups'])
            stats['negative_occurrences'] += int(s_stats.get('negative_occurrences', 0))
            stats['cross_group_reuse'] += int(s_stats.get('cross_group_reuse', 0))
            stats['eligible_negatives'] += int(s_stats.get('eligible_negatives', 0))
            stats['excluded_identity'] += int(s_stats.get('excluded_identity', 0))
            stats['fallback_count'] += int(s_stats.get('fallback_count', 0))
            stats['band_fallback_count'] += int(s_stats.get('band_fallback_count', 0))
            stats['tail_fallback_count'] += int(s_stats.get('tail_fallback_count', 0))
            stats['bge_fallback_count'] += int(s_stats.get('bge_fallback_count', 0))
            stats['slot_kept_count'] += int(s_stats.get('slot_kept_count', 0))
            stats['distinct_negatives'] += int(s_stats.get('distinct_negatives', 0))
            for source, count in (s_stats.get('negative_sources') or {}).items():
                stats['negative_sources'][source] = \
                    stats['negative_sources'].get(source, 0) + int(count)

            sample_groups = []
            for g in result['groups']:
                pos_entry = g['positive']
                pos_idx = int(pos_entry['candidate_index'])
                pos_doc = str(pos_entry['doc_id'])
                pos_chunk = int(bge['full_best_chunk'][qi, pos_idx])
                supplied = (bge['text_sha'][qi][pos_idx]
                            if bge['text_sha'] is not None else None)
                pos_text = TA._resolve_passage(resolver, pos_doc, pos_chunk, supplied)
                pos = {
                    'doc_id': pos_doc, 'candidate_index': pos_idx,
                    'lighton_rank': int(pos_entry['lighton_rank']),
                    'bge_full_rank': pos_entry.get('bge_full_rank'),
                    'best_chunk': pos_chunk, 'rel': pos_entry.get('rel'),
                    'weight': 1.0, **pos_text,
                }
                neg_entries = []
                for n in g['negatives']:
                    neg_idx = int(n['candidate_index'])
                    neg_doc = str(n['doc_id'])
                    neg_chunk = int(bge['full_best_chunk'][qi, neg_idx])
                    supplied = (bge['text_sha'][qi][neg_idx]
                                if bge['text_sha'] is not None else None)
                    neg_text = TA._resolve_passage(resolver, neg_doc, neg_chunk, supplied)
                    neg_entries.append({
                        'doc_id': neg_doc, 'candidate_index': neg_idx,
                        'lighton_rank': int(n['lighton_rank']),
                        'bge_full_rank': n.get('bge_full_rank'),
                        'best_chunk': neg_chunk, 'source': n['source'],
                        'explicit_non_relevant': bool(n['explicit_non_relevant']),
                        'rel': n.get('rel'), 'raw_weight': float(n['raw_weight']),
                        'weight': float(n['weight']), **neg_text,
                    })
                sample_groups.append({
                    'group_index': int(g['group_index']),
                    'positive': pos, 'negatives': neg_entries,
                })
            sample_fold = int(conv_fold[str(q['conversation'])])
            turn_stats_old = {k: s_stats[k] for k in _OLD_TURN_STATS_KEYS if k in s_stats}
            sample = {
                'split': 'train', 'domain': domain,
                'conversation': str(q['conversation']),
                'turn': int(q['turn']), 'topic': str(q['topic']),
                'fold': sample_fold,
                'query': q['query'], 'history': q['history'],
                'R': R, 'H': H,
                'n_positives_pool': int(result['n_positives_pool']),
                'missed_recall': bool(result['missed_recall']),
                'groups': sample_groups, 'turn_stats': turn_stats_old,
            }
            if policy != 'hard':
                sample['sampling_audit'] = {
                    'policy': policy, 'sample_seed': sample_seed,
                    'eligible_negatives': int(s_stats.get('eligible_negatives', 0)),
                    'distinct_negatives': int(s_stats.get('distinct_negatives', 0)),
                    'fallback_count': int(s_stats.get('fallback_count', 0)),
                    'fallback_rate': float(s_stats.get('fallback_rate', 0.0)),
                    'slot_kept_count': int(s_stats.get('slot_kept_count', 0)),
                    'shared_groups': bool(s_stats.get('shared_groups', False)),
                    'non_shared_group_exception': bool(
                        s_stats.get('non_shared_group_exception', False)),
                    'triples': s_stats.get('triples', []),
                    'triple_candidate_indices': s_stats.get(
                        'triple_candidate_indices', []),
                    'slot_sources': s_stats.get('slot_sources', []),
                    'sampling_blocks': s_stats.get('sampling_blocks', []),
                    'rng_used': bool(s_stats.get('rng_used', False)),
                }
            all_samples.append(sample)
        digest_hex = label_digest.hexdigest()
        if labels.get('a_label_digest'):
            if str(labels['a_label_digest']) != digest_hex:
                raise ValueError(
                    f'{domain}: A 视图摘要 {labels["a_label_digest"]} 与重算 {digest_hex} 不一致')
        domain_label_digests[domain] = digest_hex
        a_label_view_info[domain] = {
            'labels_source': labels['labels_source'],
            'path': labels['path'], 'sha256': labels['sha256'],
            'a_only_retained': True, 'b_labels_retained': False,
            'b_labels_read_from_file': labels['labels_source'] == 'source_sliced',
        }
        n_total = stats['turns_total_A']
        n_valid = stats['valid_turns_A']
        stats['positive_coverage_turns'] = (stats['turns_with_positive'] / n_total
                                            if n_total else 0.0)
        stats['positive_coverage_pool_ratio'] = (
            stats['sum_H'] / stats['sum_R'] if stats['sum_R'] > 0 else 0.0)
        stats['cross_group_reuse_rate'] = (
            stats['cross_group_reuse'] / stats['negative_occurrences']
            if stats['negative_occurrences'] else 0.0)
        stats['negative_repeat_rate'] = stats['cross_group_reuse_rate']
        stats['positive_selection_ratio'] = (
            stats['positives_selected'] / stats['sum_H'] if stats['sum_H'] > 0 else 0.0)
        stats['fallback_rate'] = (
            stats['fallback_count'] / stats['negative_occurrences']
            if stats['negative_occurrences'] else 0.0)
        stats['sampling_policy'] = policy
        stats['sample_seed'] = int(sample_seed)
        domain_stats[domain] = stats
        if strict and n_valid == 0:
            raise ValueError(f'{domain}: fold={fold} 的 A 没有任何有效训练轮次；停止核验')
        del text_by_id, corpus_ids, corpus_texts, resolver, cands_all, docs_all
        del features, bge, labels

    a_label_digest = fingerprint(domain_label_digests)
    a_conversation_set_hash = fingerprint({d: a_convs_by_domain[d] for d in domain_list})
    b_conversation_set_hash = fingerprint({d: b_convs_by_domain[d] for d in domain_list})
    a_turn_keys_hash = fingerprint(sorted(all_turn_keys))
    aggregate = {
        'domains': len(domain_list),
        'turns_total_A': sum(s['turns_total_A'] for s in domain_stats.values()),
        'valid_turns_A': sum(s['valid_turns_A'] for s in domain_stats.values()),
        'skipped_turns_A': sum(s['skipped_turns_A'] for s in domain_stats.values()),
        'missed_recall_turns': sum(s['missed_recall_turns'] for s in domain_stats.values()),
        'negative_occurrences': sum(s['negative_occurrences'] for s in domain_stats.values()),
        'groups': sum(s['groups'] for s in domain_stats.values()),
        'positives_selected': sum(s['positives_selected'] for s in domain_stats.values()),
        'eligible_negatives': sum(s['eligible_negatives'] for s in domain_stats.values()),
        'excluded_identity': sum(s['excluded_identity'] for s in domain_stats.values()),
        'cross_group_reuse': sum(s['cross_group_reuse'] for s in domain_stats.values()),
        'distinct_negatives': sum(int(s.get('distinct_negatives', 0))
                                  for s in domain_stats.values()),
        'fallback_count': sum(int(s.get('fallback_count', 0)) for s in domain_stats.values()),
        'band_fallback_count': sum(int(s.get('band_fallback_count', 0))
                                   for s in domain_stats.values()),
        'tail_fallback_count': sum(int(s.get('tail_fallback_count', 0))
                                   for s in domain_stats.values()),
        'bge_fallback_count': sum(int(s.get('bge_fallback_count', 0))
                                  for s in domain_stats.values()),
        'slot_kept_count': sum(int(s.get('slot_kept_count', 0)) for s in domain_stats.values()),
        'negative_sources': {},
        'policy': policy,
        'sample_seed': int(sample_seed),
    }
    for s in domain_stats.values():
        for k, v in (s.get('negative_sources') or {}).items():
            aggregate['negative_sources'][k] = aggregate['negative_sources'].get(k, 0) + int(v)
    agg_neg = int(aggregate['negative_occurrences'])
    aggregate['fallback_rate'] = (float(aggregate['fallback_count']) / float(agg_neg)
                                  if agg_neg else 0.0)
    aggregate['cross_group_reuse_rate'] = (
        float(aggregate['cross_group_reuse']) / float(agg_neg) if agg_neg else 0.0)
    positive_hash = hash_positive_samples(all_samples)
    negative_hash = hash_negative_samples(all_samples)
    samples_hash = hash_samples(all_samples)
    isolation = {
        'a_b_conversation_intersection': int(sum(isolation_intersections.values())),
        'per_domain_intersection': isolation_intersections,
        'b_labels_read': False,
        'o2_used_for_mining': False,
        'a_only_retained': True,
        'b_labels_retained': False,
        'labels_source': ('a_view' if a_label_dir is not None else 'source_sliced'),
        'a_label_view': {
            'dir': str(a_label_dir) if a_label_dir is not None else None,
            'files': a_view_files,
        },
    }
    bundle = {
        'schema': SCHEMA_SAMPLES_ABLATION,
        'fold': fold_i,
        'policy': policy,
        'sample_seed': int(sample_seed),
        'domains': domain_list,
        'samples': all_samples,
        'domain_stats': domain_stats,
        'stats': aggregate,
        'sampling_stats': {
            'policy': policy, 'sample_seed': int(sample_seed),
            'negative_sources': dict(aggregate['negative_sources']),
            'negative_occurrences': agg_neg,
            'fallback_count': int(aggregate['fallback_count']),
            'fallback_rate': float(aggregate['fallback_rate']),
            'slot_kept_count': int(aggregate['slot_kept_count']),
            'band_fallback_count': int(aggregate['band_fallback_count']),
            'tail_fallback_count': int(aggregate['tail_fallback_count']),
            'bge_fallback_count': int(aggregate['bge_fallback_count']),
        },
        'a_label_digest': a_label_digest,
        'domain_label_digests': domain_label_digests,
        'a_conversation_set_hash': a_conversation_set_hash,
        'a_conversation_counts': {d: len(a_convs_by_domain[d]) for d in domain_list},
        'b_conversation_set_hash': b_conversation_set_hash,
        'b_conversation_counts': {d: len(b_convs_by_domain[d]) for d in domain_list},
        'a_turn_keys_hash': a_turn_keys_hash,
        'isolation': isolation,
        'a_label_view_info': a_label_view_info,
        'positive_hash': positive_hash,
        'negative_hash': negative_hash,
        'samples_hash': samples_hash,
        'template': acfg['template'],
        'prompt_sha': r3p.prompt_sha(acfg['template']),
        'max_input_tokens': acfg['max_input_tokens'],
        'prompt_version': r3p.PROMPT_VERSION,
        'thinking': TA.THINKING,
    }
    bundle['data_view_hash'] = data_view_hash_ablation(bundle)
    bundle['input_signature'] = train_input_signature_ablation(bundle, cfg, adapter_cfg=acfg)
    return bundle


def build_fold_samples_ablation(source_root: Path | str, cfg: Mapping[str, Any],
                                fold: int | None, *, policy: str = 'hard',
                                sample_seed: int = 42,
                                domains: Sequence[str] | None = None,
                                strict: bool = True) -> dict:
    """构建折内 A 侧训练样本组（物理分离 A/B，只保留 A 标签）。

    返回 bundle 中的 `data_view_hash`/`input_signature` 显式包含 policy/sample_seed；
    `samples` 结构沿用旧 `build_fold_samples`（hard 策略字段与旧逐项一致）。
    """
    return _build_fold_samples_ablation(
        source_root, cfg, fold, policy=policy, sample_seed=sample_seed,
        domains=domains, strict=strict, a_label_dir=None)
# --------------------------------------------------------------------------- 适配器训练

def _adapter_dir_ablation(root: Path | str, row_id: str, fold: int) -> Path:
    return Path(root) / 'models' / str(row_id) / f'fold{int(fold)}'


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=False) + '\n').encode('utf-8')


def _compact_manifest_samples(samples: Sequence[Mapping[str, Any]]) -> list[dict]:
    out = []
    for s in sorted(samples, key=_sample_sort_key):
        groups = []
        for g in s.get('groups', []):
            pos = g.get('positive', {})
            negs = []
            for n in g.get('negatives', []):
                negs.append({
                    'doc_id': str(n.get('doc_id')),
                    'candidate_index': int(n.get('candidate_index')),
                    'lighton_rank': int(n.get('lighton_rank')),
                    'bge_full_rank': n.get('bge_full_rank'),
                    'best_chunk': n.get('best_chunk'),
                    'source': str(n.get('source')),
                    'explicit_non_relevant': bool(n.get('explicit_non_relevant')),
                    'rel': n.get('rel'), 'raw_weight': float(n.get('raw_weight')),
                    'weight': float(n.get('weight')),
                    'text_sha': str(n.get('text_sha', '')),
                })
            groups.append({
                'group_index': int(g.get('group_index', 0)),
                'positive': {
                    'doc_id': str(pos.get('doc_id')),
                    'candidate_index': int(pos.get('candidate_index')),
                    'lighton_rank': int(pos.get('lighton_rank')),
                    'bge_full_rank': pos.get('bge_full_rank'),
                    'best_chunk': pos.get('best_chunk'), 'rel': pos.get('rel'),
                    'weight': float(pos.get('weight', 1.0)),
                    'text_sha': str(pos.get('text_sha', '')),
                },
                'negatives': negs,
            })
        out.append({
            'topic': str(s.get('topic', '')),
            'domain': str(s.get('domain', '')),
            'conversation': str(s.get('conversation', '')),
            'turn': int(s.get('turn', 0)), 'fold': int(s.get('fold', -1)),
            'R': s.get('R'), 'H': s.get('H'),
            'n_positives_pool': int(s.get('n_positives_pool', 0)),
            'missed_recall': bool(s.get('missed_recall', False)),
            'query_sha': TA._text_sha(str(s.get('query', ''))),
            'history_sha': TA._text_sha(str(s.get('history', '') or '')),
            'groups': groups,
        })
    return out


def _build_samples_manifest(bundle: Mapping[str, Any], ordered_samples: Sequence[Mapping[str, Any]],
                            order_hash: str, input_sig: str, *, row_id: str, policy: str,
                            sample_seed: int, model_seed: int, counts: Mapping[str, Any]) -> dict:
    return {
        'schema': SCHEMA_MANIFEST,
        'fold': bundle.get('fold'),
        'row_id': row_id,
        'policy': policy,
        'sample_seed': int(sample_seed),
        'model_seed': int(model_seed),
        'input_signature': input_sig,
        'bundle_input_signature': bundle.get('input_signature'),
        'data_view_hash': bundle.get('data_view_hash'),
        'a_label_digest': bundle.get('a_label_digest'),
        'a_conversation_set_hash': bundle.get('a_conversation_set_hash'),
        'a_turn_keys_hash': bundle.get('a_turn_keys_hash'),
        'positive_hash': bundle.get('positive_hash'),
        'negative_hash': bundle.get('negative_hash'),
        'samples_hash': bundle.get('samples_hash'),
        'order_hash': order_hash,
        'counts': dict(counts),
        'ordered_turn_keys': [
            [str(s['domain']), str(s['conversation']), int(s['turn']), str(s['topic'])]
            for s in ordered_samples
        ],
        'samples': _compact_manifest_samples(bundle.get('samples', [])),
        'a_only_retained': True,
        'b_labels_retained': False,
        'written_at_utc': _utc_now(),
    }


def _write_adapter_package_ablation(target_dir: Path, peft_model, meta: dict,
                                    log: dict, manifest: dict,
                                    manifest_sha256: str) -> str:
    target_dir = Path(target_dir)
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = target_dir.with_name(f'.{target_dir.name}.tmp.{os.getpid()}')
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(tmp))
    adapter_file = tmp / 'adapter_model.safetensors'
    if not adapter_file.is_file():
        candidates = sorted(tmp.glob('adapter_model.*'))
        if not candidates:
            raise RuntimeError('Peft save_pretrained 未写出 adapter_model 文件')
        adapter_file = candidates[0]
    if not (tmp / 'adapter_config.json').is_file():
        raise RuntimeError('Peft save_pretrained 未写出 adapter_config.json')
    adapter_sha = sha256_file(adapter_file)
    atomic_json(tmp / 'samples_manifest.json', manifest)
    actual_manifest_sha = sha256_file(tmp / 'samples_manifest.json')
    if actual_manifest_sha != manifest_sha256:
        raise RuntimeError('samples_manifest 哈希与预计算不一致')
    meta = dict(meta)
    meta['adapter_file'] = adapter_file.name
    meta['adapter_sha256'] = adapter_sha
    meta['adapter_config_file'] = 'adapter_config.json'
    meta['adapter_config_sha256'] = sha256_file(tmp / 'adapter_config.json')
    meta['samples_manifest_file'] = 'samples_manifest.json'
    meta['samples_manifest_sha256'] = actual_manifest_sha
    meta['training_log_file'] = 'training_log.json'
    meta['complete'] = True
    meta['written_at_utc'] = _utc_now()
    log = dict(log)
    log['adapter_sha256'] = adapter_sha
    log['samples_manifest_sha256'] = actual_manifest_sha
    atomic_json(tmp / 'meta.json', meta)
    atomic_json(tmp / 'training_log.json', log)
    if target_dir.exists():
        backup = target_dir.with_name(f'.{target_dir.name}.old.{os.getpid()}')
        if backup.exists():
            shutil.rmtree(backup)
        os.replace(target_dir, backup)
        os.replace(tmp, target_dir)
        shutil.rmtree(backup)
    else:
        os.replace(tmp, target_dir)
    return adapter_sha


def _valid_trained_adapter_ablation(target_dir: Path, fold: int, input_signature: str,
                                    data_view_digest: str, *, row_id: str, policy: str,
                                    sample_seed: int, model_seed: int) -> tuple[bool, dict | None, str]:
    meta_path = target_dir / 'meta.json'
    if not meta_path.is_file():
        return False, None, 'missing_meta'
    try:
        meta = read_json(meta_path)
    except Exception as error:  # pragma: no cover - 损坏文件
        return False, None, f'meta_unreadable:{error!r}'
    if not meta.get('complete'):
        return False, meta, 'not_complete'
    if meta.get('schema') != SCHEMA_TRAIN_META_ABLATION:
        return False, meta, 'schema_mismatch'
    if meta.get('input_signature') != input_signature:
        return False, meta, 'input_signature_mismatch'
    if meta.get('data_view_hash') != data_view_digest:
        return False, meta, 'data_view_hash_mismatch'
    if meta.get('fold') != fold:
        return False, meta, 'fold_mismatch'
    if str(meta.get('row_id')) != str(row_id):
        return False, meta, 'row_id_mismatch'
    if str(meta.get('policy')) != str(policy):
        return False, meta, 'policy_mismatch'
    if meta.get('sample_seed') != sample_seed:
        return False, meta, 'sample_seed_mismatch'
    if meta.get('model_seed') != model_seed:
        return False, meta, 'model_seed_mismatch'
    adapter_file = target_dir / str(meta.get('adapter_file', ''))
    if not adapter_file.is_file():
        return False, meta, 'missing_adapter_file'
    if sha256_file(adapter_file) != meta.get('adapter_sha256'):
        return False, meta, 'adapter_hash_mismatch'
    manifest_path = target_dir / str(meta.get('samples_manifest_file', 'samples_manifest.json'))
    if not manifest_path.is_file():
        return False, meta, 'missing_samples_manifest'
    if meta.get('samples_manifest_sha256') is not None and \
            sha256_file(manifest_path) != meta.get('samples_manifest_sha256'):
        return False, meta, 'samples_manifest_hash_mismatch'
    if not (target_dir / str(meta.get('training_log_file', 'training_log.json'))).is_file():
        return False, meta, 'missing_training_log'
    return True, meta, 'ok'


def train_adapter_ablation(cfg: Mapping[str, Any], source_root: Path | str, root: Path | str,
                           *, row_id: str, policy: str, sample_seed: int, model_seed: int,
                           fold: int, device: str = 'cuda', resume: bool = True,
                           domains: Sequence[str] | None = None,
                           a_label_dir: Path | str | None = None) -> dict:
    """训练单折负例策略适配器；A=fold!=f，写 `<root>/models/<row_id>/fold<f>/`。

    训练路径复用旧固定协议与训练循环（旧 `_load_base_model`、`_validate_and_mount`、
    `_training_batch_with_fallback` 等），仅把模型初始化与顺序种子改为 `model_seed`，
    负例采样交给独立 SHA-256 随机流。模型种子在加载底模与挂载 LoRA 之前设置。
    """
    enforce_offline_env()
    acfg = _acfg(cfg)
    row_id = _validate_row_id(row_id)
    policy = _validate_policy(policy)
    sample_seed = _validate_int_seed('sample_seed', sample_seed)
    model_seed = _validate_int_seed('model_seed', model_seed)
    fold_i = _validate_fold_value(fold)
    root = Path(root)
    source_root = Path(source_root)
    domain_list = _config_domains(cfg, domains)

    if a_label_dir is None:
        label_view_base = root / 'labels_A'
        a_view_info = write_a_label_views(source_root, cfg, fold_i, label_view_base,
                                          domain_list)
        a_view_info['written'] = True
        use_label_dir: Path | None = label_view_base
    else:
        use_label_dir = Path(a_label_dir)
        a_view_info = {'dir': str(use_label_dir), 'provided': True, 'written': False}
    bundle = _build_fold_samples_ablation(
        source_root, cfg, fold_i, policy=policy, sample_seed=sample_seed,
        domains=domain_list, strict=True, a_label_dir=use_label_dir)
    domain_stats = bundle['domain_stats']
    for domain in bundle['domains']:
        if int(domain_stats[domain]['valid_turns_A']) <= 0:
            raise ValueError(f'{domain}: A 无有效训练轮次，停止训练')
    marginals = {domain: int(domain_stats[domain]['valid_turns_A'])
                 for domain in bundle['domains']}
    if marginals and max(marginals.values()) <= 0:
        raise ValueError('A 无有效训练轮次')
    model_info = _model_info(cfg)
    input_sig = train_input_signature_ablation(
        bundle, cfg, model_info=model_info, adapter_cfg=acfg,
        row_id=row_id, model_seed=model_seed)
    target_dir = _adapter_dir_ablation(root, row_id, fold_i)
    if resume:
        valid, old_meta, reason = _valid_trained_adapter_ablation(
            target_dir, fold_i, input_sig, bundle['data_view_hash'],
            row_id=row_id, policy=policy, sample_seed=sample_seed,
            model_seed=model_seed)
        if valid and old_meta is not None:
            log_path = target_dir / str(old_meta.get('training_log_file', 'training_log.json'))
            log = read_json(log_path) if log_path.is_file() else None
            manifest_path = target_dir / str(
                old_meta.get('samples_manifest_file', 'samples_manifest.json'))
            return {
                'schema': SCHEMA_TRAIN_META_ABLATION, 'fold': fold_i,
                'row_id': row_id, 'policy': policy,
                'sample_seed': sample_seed, 'model_seed': model_seed,
                'status': 'resumed', 'adapter_dir': str(target_dir),
                'adapter_sha256': old_meta.get('adapter_sha256'),
                'input_signature': input_sig,
                'bundle_input_signature': bundle.get('input_signature'),
                'data_view_hash': bundle['data_view_hash'],
                'a_label_digest': bundle['a_label_digest'],
                'a_conversation_set_hash': bundle['a_conversation_set_hash'],
                'a_turn_keys_hash': bundle['a_turn_keys_hash'],
                'positive_hash': bundle['positive_hash'],
                'negative_hash': bundle['negative_hash'],
                'samples_hash': bundle['samples_hash'],
                'effective_queries': old_meta.get('effective_queries'),
                'counts': old_meta.get('counts'),
                'steps': old_meta.get('steps'),
                'warmup_steps': old_meta.get('warmup_steps'),
                'order_hash': old_meta.get('order_hash'),
                'groups': old_meta.get('groups'),
                'negatives': old_meta.get('negatives'),
                'training_log': log,
                'validation_summary': old_meta.get('validation_summary'),
                'samples_manifest_path': str(manifest_path),
                'samples_manifest_sha256': old_meta.get('samples_manifest_sha256'),
                'a_label_view': a_view_info,
                'peak_gpu_gb': old_meta.get('peak_gpu_gb'),
                'seconds': old_meta.get('seconds'),
                'resumed': True,
            }

    t = TA._require_torch()
    started = time.perf_counter()
    # 模型初始化/挂载前设置有效种子（S 配对共享初始化；N 组为 42）。
    _seed_all(model_seed)
    tokenizer, model, loaded_info = TA._load_base_model(cfg, device)
    if t.cuda.is_available():
        t.cuda.reset_peak_memory_stats()
    samples = list(bundle['samples'])
    if not samples:
        raise ValueError('A 没有可训练样本')
    _seed_all(model_seed)  # 在 LoRA 挂载前再次固定种子（不受底模加载内部 RNG 影响）
    sorted_samples = sorted(samples, key=lambda s: (
        str(s['domain']), str(s['conversation']), int(s['turn']), str(s['topic'])))
    order_rng = np.random.default_rng(model_seed)
    permutation = order_rng.permutation(len(sorted_samples)).tolist()
    ordered_samples = [sorted_samples[i] for i in permutation]
    order_hash = fingerprint([
        str(s['domain']) + chr(0) + str(s['conversation']) + chr(0) +
        str(int(s['turn'])) + chr(0) + str(s['topic']) for s in ordered_samples
    ])
    total_queries = len(ordered_samples)
    n_total_valid = sum(marginals.values())
    if n_total_valid != len(samples):
        raise RuntimeError(f'有效轮统计 {n_total_valid} != 样本轮数 {len(samples)}')
    turn_weights = {
        d: float(n_total_valid) / float(N_DOMAINS * int(marginals[d]))
        for d in bundle['domains']
    }
    first_sample = ordered_samples[0]
    peft_model, validation, mount_info = TA._validate_and_mount(
        cfg, model, tokenizer, first_sample, device, acfg)
    _seed_all(model_seed)  # 旧 _validate_and_mount 末尾重置为 42；按本实验 model_seed 重设

    trainable = TA.trainable_parameters(peft_model)
    optimizer = t.optim.AdamW(trainable, lr=acfg['optimizer']['lr'],
                              weight_decay=acfg['optimizer']['weight_decay'])
    batch_queries = acfg['train']['batch_queries']
    total_optimizer_steps = int(math.ceil(total_queries / float(batch_queries))) if total_queries else 0
    if total_optimizer_steps <= 0:
        raise ValueError('A 没有有效训练样本（0 步）')
    warmup_steps = max(1, int(math.floor(total_optimizer_steps * acfg['optimizer']['warmup_fraction'])))
    warmup_steps = min(warmup_steps, total_optimizer_steps)

    def _lr_lambda(step: int):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        remaining = total_optimizer_steps - step
        return float(max(0, remaining)) / float(max(1, total_optimizer_steps - warmup_steps))

    scheduler = t.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    peft_model.train()
    prompts_cache: dict[int, list[dict]] = {}
    oom_events: list[dict] = []
    step_losses: list[float] = []
    lrs: list[float] = []
    micro_final = int(acfg['train_micro_batch'])
    per_pair_used = False
    current_micro = micro_final
    current_per_pair = False
    if t.cuda.is_available():
        t.cuda.reset_peak_memory_stats()
    train_started = time.perf_counter()
    for step_index, start in enumerate(range(0, total_queries, batch_queries)):
        batch = ordered_samples[start:start + batch_queries]
        step_loss, micro_final, per_pair = TA._training_batch_with_fallback(
            peft_model, tokenizer, optimizer, batch, prompts_cache, turn_weights,
            device, oom_events, acfg, micro_start=current_micro,
            per_pair_start=current_per_pair)
        current_micro = micro_final
        current_per_pair = per_pair
        per_pair_used = per_pair_used or per_pair
        lrs.append(float(optimizer.param_groups[0]['lr']))
        t.nn.utils.clip_grad_norm_(trainable, acfg['optimizer']['grad_clip'])
        optimizer.step()
        scheduler.step()
        TA._move_optimizer_state_none(trainable)
        step_losses.append(float(step_loss))
        if step_index % 10 == 0 or start + batch_queries >= total_queries:
            print(f'TRAIN row={row_id} policy={policy} seed={model_seed} fold={fold_i} '
                  f'step {step_index + 1}/{total_optimizer_steps} '
                  f'loss={step_loss:.6f} queries={min(start + batch_queries, total_queries)}/'
                  f'{total_queries}', flush=True)
    train_seconds = time.perf_counter() - train_started
    peak_gpu_gb = (float(t.cuda.max_memory_allocated()) / 1e9
                   if t.cuda.is_available() else 0.0)
    elapsed = time.perf_counter() - started
    peft_model.eval()
    _seed_all(model_seed)

    per_domain_counts = {}
    for domain, stats in domain_stats.items():
        per_domain_counts[domain] = {
            'turns_total_A': int(stats['turns_total_A']),
            'valid_turns_A': int(stats['valid_turns_A']),
            'skipped_turns_A': int(stats['skipped_turns_A']),
            'missed_recall_turns': int(stats['missed_recall_turns']),
            'positive_coverage_turns': float(stats['positive_coverage_turns']),
            'positive_coverage_pool_ratio': float(stats['positive_coverage_pool_ratio']),
            'skip_reasons': stats.get('skip_reasons', {}),
            'negative_sources': stats.get('negative_sources', {}),
            'cross_group_reuse_rate': float(stats.get('cross_group_reuse_rate', 0.0)),
            'groups': int(stats['groups']),
            'fallback_count': int(stats.get('fallback_count', 0)),
            'slot_kept_count': int(stats.get('slot_kept_count', 0)),
        }
    total_groups = sum(len(s['groups']) for s in samples)
    total_negatives = sum(len(g['negatives']) for s in samples for g in s['groups'])
    total_positives = total_groups
    source_counts: dict[str, int] = {}
    for s in samples:
        for g in s['groups']:
            for n in g['negatives']:
                src = str(n.get('source'))
                source_counts[src] = source_counts.get(src, 0) + 1
    counts = {
        'effective_queries': int(n_total_valid),
        'turns_total_A': int(bundle['stats'].get('turns_total_A', 0)),
        'valid_turns_A': int(bundle['stats'].get('valid_turns_A', 0)),
        'skipped_turns_A': int(bundle['stats'].get('skipped_turns_A', 0)),
        'groups': int(total_groups),
        'positives': int(total_positives),
        'negatives': int(total_negatives),
        'negative_occurrences': int(total_negatives),
        'negative_sources': source_counts,
        'domain_valid_turns': marginals,
        'per_domain': per_domain_counts,
        'policy': policy, 'sample_seed': int(sample_seed), 'model_seed': int(model_seed),
        'fallback_count': int(bundle['stats'].get('fallback_count', 0)),
        'fallback_rate': float(bundle['stats'].get('fallback_rate', 0.0)),
        'slot_kept_count': int(bundle['stats'].get('slot_kept_count', 0)),
        'band_fallback_count': int(bundle['stats'].get('band_fallback_count', 0)),
        'tail_fallback_count': int(bundle['stats'].get('tail_fallback_count', 0)),
        'bge_fallback_count': int(bundle['stats'].get('bge_fallback_count', 0)),
        'positive_hash': bundle['positive_hash'],
        'negative_hash': bundle['negative_hash'],
        'samples_hash': bundle['samples_hash'],
    }
    manifest = _build_samples_manifest(
        bundle, ordered_samples, order_hash, input_sig,
        row_id=row_id, policy=policy, sample_seed=sample_seed,
        model_seed=model_seed, counts=counts)
    manifest_sha = hashlib.sha256(_json_bytes(manifest)).hexdigest()
    training_log = {
        'schema': SCHEMA_TRAIN_LOG_ABLATION,
        'fold': fold_i,
        'row_id': row_id,
        'policy': policy,
        'sample_seed': int(sample_seed),
        'model_seed': int(model_seed),
        'seed': int(model_seed),
        'protocol_seed': int(acfg['train']['seed']),
        'device': device,
        'steps': int(total_optimizer_steps),
        'batches': int(total_optimizer_steps),
        'batch_queries': int(batch_queries),
        'warmup_steps': int(warmup_steps),
        'total_queries': int(total_queries),
        'effective_queries': int(n_total_valid),
        'epochs': acfg['train']['epochs'],
        'losses': step_losses,
        'loss_mean': float(np.mean(step_losses)) if step_losses else 0.0,
        'loss_final': float(step_losses[-1]) if step_losses else 0.0,
        'learning_rates': lrs,
        'positives': int(total_positives),
        'negatives': int(total_negatives),
        'negative_sources': source_counts,
        'counts': counts,
        'order_policy': 'deterministic_shuffle',
        'order_seed': int(model_seed),
        'order_hash': order_hash,
        'turn_weights': turn_weights,
        'seconds': float(elapsed),
        'train_seconds': float(train_seconds),
        'peak_gpu_gb': float(peak_gpu_gb),
        'oom': bool(oom_events),
        'oom_events': oom_events,
        'fallback': {
            'used': bool(oom_events),
            'micro_batch_initial': int(acfg['train_micro_batch']),
            'micro_batch_final': int(micro_final),
            'per_pair_backward_used': bool(per_pair_used),
        },
        'gpu': TA.gpu_snapshot(),
        'code_sha': TA._code_sha(),
        'source_sha': TA._source_sha(),
        'ablation_source_sha': _ablation_source_sha(),
        'config_sha': _config_fingerprint(cfg),
        'config_file_sha256': _config_file_sha(cfg),
        'a_label_digest': bundle['a_label_digest'],
        'a_conversation_set_hash': bundle['a_conversation_set_hash'],
        'a_turn_keys_hash': bundle['a_turn_keys_hash'],
        'positive_hash': bundle['positive_hash'],
        'negative_hash': bundle['negative_hash'],
        'samples_hash': bundle['samples_hash'],
        'input_signature': input_sig,
        'bundle_input_signature': bundle.get('input_signature'),
        'data_view_hash': bundle['data_view_hash'],
        'a_label_view': a_view_info,
        'samples_manifest_sha256': manifest_sha,
        'validation': validation,
        'lora_mount': mount_info,
        'peft_version': getattr(TA.peft, '__version__', None),
        'deps_dir': acfg['deps_dir'],
        'model_loaded': loaded_info,
        'samples_stats': bundle['stats'],
        'sampling_stats': bundle.get('sampling_stats'),
        'domain_stats': domain_stats,
        'history_protocol': 'full',
    }
    validation_summary = {
        'ok': validation['ok'],
        'zero_vs_base_batch_max_abs_diff': validation['zero_vs_base_batch_max_abs_diff'],
        'batch_single_max_abs_diff': validation['batch_single_max_abs_diff'],
        'left_right_max_abs_diff': validation['left_right_max_abs_diff'],
        'nonzero_grad_params': validation['gradient_step']['nonzero_grad_params'],
        'base_unchanged': validation['gradient_step']['base_unchanged'],
        'adapter_restored': validation['gradient_step']['adapter_restored'],
    }
    meta = {
        'schema': SCHEMA_TRAIN_META_ABLATION,
        'fold': fold_i,
        'row_id': row_id,
        'policy': policy,
        'sample_seed': int(sample_seed),
        'model_seed': int(model_seed),
        'protocol_seed': int(acfg['train']['seed']),
        'adapter_dir': str(target_dir),
        'adapter_sha256': None,
        'adapter_file': None,
        'complete': False,
        'input_signature': input_sig,
        'bundle_input_signature': bundle.get('input_signature'),
        'data_view_hash': bundle['data_view_hash'],
        'a_label_digest': bundle['a_label_digest'],
        'a_conversation_set_hash': bundle['a_conversation_set_hash'],
        'a_turn_keys_hash': bundle['a_turn_keys_hash'],
        'positive_hash': bundle['positive_hash'],
        'negative_hash': bundle['negative_hash'],
        'samples_hash': bundle['samples_hash'],
        'samples_manifest_file': 'samples_manifest.json',
        'samples_manifest_sha256': manifest_sha,
        'effective_queries': int(n_total_valid),
        'counts': counts,
        'steps': int(total_optimizer_steps),
        'warmup_steps': int(warmup_steps),
        'order_hash': order_hash,
        'groups': int(total_groups),
        'negatives': int(total_negatives),
        'positives': int(total_positives),
        'learning_rates': lrs,
        'turn_weights': turn_weights,
        'seconds': float(elapsed),
        'peak_gpu_gb': float(peak_gpu_gb),
        'device': device,
        'gpu': TA.gpu_snapshot(),
        'code_sha': TA._code_sha(),
        'source_sha': TA._source_sha(),
        'ablation_source_sha': _ablation_source_sha(),
        'config_sha': _config_fingerprint(cfg),
        'config_file_sha256': _config_file_sha(cfg),
        'model': _selected_model_info(model_info),
        'template': acfg['template'],
        'prompt_sha': r3p.prompt_sha(acfg['template']),
        'prompt_version': r3p.PROMPT_VERSION,
        'thinking': TA.THINKING,
        'max_input_tokens': acfg['max_input_tokens'],
        'adapter_cfg': acfg,
        'lora_mount': mount_info,
        'a_label_view': a_view_info,
        'sampling_stats': bundle.get('sampling_stats'),
        'validation_summary': validation_summary,
        'history_protocol': 'full',
        'written_at_utc': _utc_now(),
    }
    adapter_sha = _write_adapter_package_ablation(
        target_dir, peft_model, meta, training_log, manifest, manifest_sha)
    try:
        del peft_model, model, tokenizer
        gc.collect()
        if t.cuda.is_available():
            t.cuda.empty_cache()
    except Exception:  # pragma: no cover - 清理不影响已落盘产物
        pass
    return {
        'schema': SCHEMA_TRAIN_META_ABLATION, 'fold': fold_i,
        'row_id': row_id, 'policy': policy,
        'sample_seed': int(sample_seed), 'model_seed': int(model_seed),
        'status': 'trained', 'adapter_dir': str(target_dir),
        'adapter_sha256': adapter_sha,
        'input_signature': input_sig,
        'bundle_input_signature': bundle.get('input_signature'),
        'data_view_hash': bundle['data_view_hash'],
        'a_label_digest': bundle['a_label_digest'],
        'a_conversation_set_hash': bundle['a_conversation_set_hash'],
        'a_turn_keys_hash': bundle['a_turn_keys_hash'],
        'positive_hash': bundle['positive_hash'],
        'negative_hash': bundle['negative_hash'],
        'samples_hash': bundle['samples_hash'],
        'effective_queries': int(n_total_valid),
        'counts': counts,
        'steps': int(total_optimizer_steps),
        'warmup_steps': int(warmup_steps),
        'order_hash': order_hash,
        'groups': int(total_groups),
        'negatives': int(total_negatives),
        'seconds': float(elapsed),
        'peak_gpu_gb': float(peak_gpu_gb),
        'resumed': False,
        'a_label_view': a_view_info,
        'samples_manifest_path': str(target_dir / 'samples_manifest.json'),
        'samples_manifest_sha256': manifest_sha,
        'validation_summary': validation_summary,
        'training_log': training_log,
    }
# --------------------------------------------------------------------------- 历史变体与 B_f 打分

def _history_for_variant(history: Any, variant: str) -> str:
    """按 H 协议变换给定历史；full/none/last（last 取原始最后完整问答段）。"""
    if variant not in HISTORY_VARIANTS:
        raise ValueError(f'未知 history_variant: {variant!r}')
    text = history if isinstance(history, str) else ''
    if variant == 'full':
        return text
    if variant == 'none':
        return ''
    if not text.strip():
        return ''
    from policy import joint_history as H
    parsed = H.parse_history_answers(text)
    if not parsed.get('reliable') or not parsed.get('pairs'):
        raise ValueError('history 无法可靠解析上一轮完整问答，拒绝 last 变体')
    last_pair = tuple(parsed['pairs'][-1])
    lines = text.splitlines(keepends=True)
    starts = [i for i, line in enumerate(lines) if _HIST_Q_RE.match(line)]
    for start in reversed(starts):
        candidate = ''.join(lines[start:]).strip()
        got = H.parse_history_answers(candidate)
        if (got.get('reliable') and len(got.get('pairs', [])) == 1
                and tuple(got['pairs'][0]) == last_pair):
            return candidate
    raise ValueError('无法从原始 history 提取上一轮完整问答段')


def _load_history_scores_cache(history_scores: Path | str | None) -> dict | None:
    if history_scores is None:
        return None
    path = Path(history_scores)
    if not path.is_file():
        raise FileNotFoundError(f'缺少 history_scores 缓存: {path}')
    data = read_json(path)
    if not isinstance(data, Mapping):
        raise ValueError(f'{path}: history_scores 必须是 JSON 对象')
    mapping = {str(k): ('' if v is None else str(v)) for k, v in data.items()}
    return {'path': str(path), 'sha256': sha256_file(path), 'map': mapping}


def _resolve_row_history(original: str, variant: str, domain: str, topic: str,
                         cache: Mapping[str, Any] | None) -> str:
    if cache is not None:
        m = cache['map']
        for key in (f'{domain}' + chr(0) + f'{topic}', f'{domain}/{topic}', f'{topic}'):
            if key in m:
                return m[key]
        raise KeyError(f'history_scores 未覆盖 ({domain}, {topic})')
    return _history_for_variant(original, variant)


def _load_baseline_for_ablation(cfg: Mapping[str, Any], domain: str) -> dict:
    """只读加载 Train 基线前百（与 common.top100_ablation.load_train_baseline 相同）。"""
    domain = str(domain)
    baseline = CTA.load_train_baseline(cfg, domain)
    topics = [str(t) for t in np.asarray(baseline['topics']).tolist()]
    n = len(topics)
    if n == 0 or len(set(topics)) != n:
        raise ValueError(f'{domain}: 基线 topics 为空或重复')
    conversation = [str(x) for x in np.asarray(baseline['conversation']).tolist()]
    turn = [int(x) for x in np.asarray(baseline['turn']).tolist()]
    fold = [int(x) for x in np.asarray(baseline['fold']).tolist()]
    if len(conversation) != n or len(turn) != n or len(fold) != n:
        raise ValueError(f'{domain}: 基线 conversation/turn/fold 长度不一致')
    doc_ids = TA._as_str_matrix(baseline['doc_ids'], n, 100, 'doc_ids')
    base_index = TA._as_int_matrix(baseline['base_index'], n, 100, 'base_index')
    if (base_index < 0).any() or (base_index >= 150).any():
        raise ValueError(f'{domain}: 基线 base_index 越界')
    for i in range(n):
        if len(set(base_index[i].tolist())) != 100:
            raise ValueError(f'{domain}/{topics[i]}: 基线 base_index 重复')
        if len(set(doc_ids[i])) != 100:
            raise ValueError(f'{domain}/{topics[i]}: 基线 doc_ids 重复')
    qrows = list(baseline.get('query_rows') or [])
    if len(qrows) != n:
        raise ValueError(f'{domain}: 基线 query_rows 长度不一致')
    for i, q in enumerate(qrows):
        if str(q.get('topic')) != topics[i] or \
                str(q.get('conversation')) != conversation[i] or \
                int(q.get('turn')) != turn[i]:
            raise ValueError(f'{domain}/{topics[i]}: 基线查询主键错位')
    full_chunk = TA._as_int_matrix(baseline['full_best_chunk'], n, 100, 'full_best_chunk')
    if np.any(full_chunk < 0):
        raise ValueError(f'{domain}: 基线 full_best_chunk 含负值')
    S_root = CTA.source_roots(cfg)[0]
    folds = load_folds(S_root)
    n_folds = int(folds['n_folds'])
    assignment = fold_assignment(folds, domain)
    for i in range(n):
        conv = conversation[i]
        if conv not in assignment:
            raise ValueError(f'{domain}: 基线对话不在 folds.json: {conv}')
        if int(fold[i]) != int(assignment[conv]):
            raise ValueError(f'{domain}/{topics[i]}: 基线 fold 与 folds.json 不一致')
        if not (0 <= int(fold[i]) < n_folds):
            raise ValueError(f'{domain}/{topics[i]}: 基线 fold 越界')
    rows_all = []
    for i in range(n):
        rows_all.append({
            'topic': topics[i], 'domain': domain,
            'conversation': conversation[i], 'turn': turn[i],
            'fold': fold[i],
            'query': str(qrows[i].get('query', '') or ''),
            'history': str(qrows[i].get('history', '') or ''),
            'doc_ids': [str(x) for x in doc_ids[i]],
            'base_index': [int(x) for x in base_index[i]],
        })
    source_baseline_hash = baseline.get('baseline_hash') or fingerprint({
        'query_hash': baseline.get('query_hash'),
        'candidate_hash': baseline.get('candidate_hash'),
        'score_file_sha256': baseline.get('score_file_sha256'),
    })
    return {
        'domain': domain, 'topics': topics, 'conversation': conversation,
        'turn': turn, 'fold': fold, 'doc_ids': doc_ids, 'base_index': base_index,
        'query_rows': qrows, 'full_best_chunk': full_chunk,
        'rows_all': rows_all,
        'baseline_hash_all': TA._baseline_rows_hash(rows_all),
        'source_baseline_hash': source_baseline_hash,
        'n_folds': n_folds, 'folds': folds, 'baseline': baseline,
    }


def _load_bge_text_sha(source_root: Path, domain: str,
                       expected_topics: Sequence[str]) -> np.ndarray | None:
    path = source_root / 'shared' / 'train' / domain / 'bge_candidate_scores.npz'
    if not path.is_file():
        return None
    meta_path = path.with_suffix('.meta.json')
    if meta_path.is_file():
        meta = read_json(meta_path)
        if meta.get('scores_sha256') is not None and \
                str(meta['scores_sha256']) != sha256_file(path):
            raise ValueError(f'{path}: 缓存文件哈希与 meta 不一致')
    with np.load(path, allow_pickle=False) as data:
        if 'text_sha' not in data.files:
            return None
        arr = np.asarray(data['text_sha'], dtype=str)
        if arr.ndim != 2 or arr.shape[1] != 150:
            raise ValueError(f'{path}: text_sha 形状错误 {arr.shape}')
        if 'topics' in data.files:
            stored = [str(x) for x in np.asarray(data['topics']).tolist()]
            if stored != list(expected_topics):
                if len(stored) != len(set(stored)) or set(stored) != set(expected_topics):
                    raise ValueError(f'{path}: topics 与基线不一致')
                idx = {t: i for i, t in enumerate(stored)}
                arr = arr[[idx[str(t)] for t in expected_topics]]
        else:
            if arr.shape[0] != len(expected_topics):
                raise ValueError(f'{path}: text_sha 行数不一致')
    return arr


def _score_signature_ablation(cfg: Mapping[str, Any], model_info: Mapping[str, Any],
                              adapter_sha256: str, split: str, domain: str, fold: int,
                              baseline_hash: str, inputs_hash: str,
                              acfg: Mapping[str, Any], *, row_id: str, policy: str,
                              sample_seed: int, model_seed: int,
                              history_variant: str, history_scores_sha256: str | None,
                              source_baseline_hash: str | None = None) -> str:
    if split != 'train':
        raise ValueError('消融适配器打分只允许 Train 折外行')
    return fingerprint({
        'schema': SCHEMA_SCORE_META_ABLATION,
        'split': split, 'domain': domain, 'fold': int(fold),
        'row_id': row_id, 'policy': policy,
        'sample_seed': int(sample_seed), 'model_seed': int(model_seed),
        'baseline_hash': baseline_hash,
        'source_baseline_hash': source_baseline_hash,
        'inputs_hash': inputs_hash,
        'adapter_sha256': adapter_sha256,
        'model_key': model_info.get('key'),
        'model_repo': model_info.get('repo'),
        'model_revision': model_info.get('revision'),
        'model_sha': model_info.get('model_sha'),
        'template': TA.TEMPLATE,
        'prompt_sha': r3p.prompt_sha(TA.TEMPLATE),
        'prompt_version': r3p.PROMPT_VERSION,
        'thinking': TA.THINKING,
        'max_input_tokens': acfg['max_input_tokens'],
        'history_variant': history_variant,
        'history_scores_sha256': history_scores_sha256,
        'config_sha': _config_fingerprint(cfg),
        'code_sha': TA._code_sha(),
        'adapter_source_sha': TA._source_sha(),
        'ablation_source_sha': _ablation_source_sha(),
    })


def _prepare_score_domain_ablation(cfg: Mapping[str, Any], source_root: Path,
                                   domain: str, fold: int, tokenizer,
                                   adapter_sha: str, model_info: Mapping[str, Any],
                                   acfg: Mapping[str, Any], *, row_id: str,
                                   policy: str, sample_seed: int, model_seed: int,
                                   history_variant: str,
                                   history_cache: Mapping[str, Any] | None) -> dict:
    domain = str(domain)
    S_root = CTA.source_roots(cfg)[0]
    if Path(source_root).resolve() != Path(S_root).resolve():
        raise ValueError(
            f'source_root 与配置 S 来源不一致: {source_root} != {S_root}')
    info = _load_baseline_for_ablation(cfg, domain)
    n_all = len(info['topics'])
    f = int(fold)
    if not (0 <= f < int(info['n_folds'])):
        raise ValueError(f'fold 超出范围 0..{info["n_folds"] - 1}: {fold}')
    idx_f = [i for i in range(n_all) if int(info['fold'][i]) == f]
    if not idx_f:
        raise ValueError(f'{domain}: fold={fold} 没有 B 留出行')
    rows_f = [info['rows_all'][i] for i in idx_f]
    baseline_hash = TA._baseline_rows_hash(rows_f)
    source_baseline_hash = info['source_baseline_hash']
    text_sha = _load_bge_text_sha(source_root, domain, info['topics'])
    corpus_ids, corpus_texts, resolver = TA._load_corpus_and_resolver(
        source_root, domain, dict(cfg))
    text_by_id = {str(d): t for d, t in zip(corpus_ids, corpus_texts)}
    max_tokens = acfg['max_input_tokens']
    passage_cache: dict[tuple[str, int], tuple[str, str]] = {}
    prepared_rows = []
    prompt_tokens_total = 0
    truncated_pairs = 0
    trunc_counts = {'history': 0, 'passage': 0, 'query': 0}
    input_row_shas: list[str] = []
    for i in idx_f:
        row = info['rows_all'][i]
        used_history = _resolve_row_history(
            row['history'], history_variant, domain, row['topic'], history_cache)
        qrow = {'query': row['query'], 'history': used_history}
        prompts = []
        prompt_input_shas = []
        doc_ids_i = row['doc_ids']
        base_index_i = row['base_index']
        chunks_i = [int(x) for x in info['full_best_chunk'][i].tolist()]
        for j, doc_id in enumerate(doc_ids_i):
            chunk = chunks_i[j]
            supplied_sha = None
            if text_sha is not None:
                supplied_sha = str(text_sha[i, base_index_i[j]])
            key = (str(doc_id), int(chunk))
            cached = passage_cache.get(key)
            if cached is None:
                if doc_id not in text_by_id:
                    raise ValueError(
                        f'{domain}/train/{row["topic"]}: 文档不在语料 {doc_id}')
                passage, source = resolver.resolve(doc_id, int(chunk))
                sha = TA._text_sha(passage)
                if supplied_sha and supplied_sha != sha:
                    raise ValueError(f'{doc_id}: 候选 bge_text_sha 与回取片段哈希不一致')
                passage_cache[key] = (passage, sha)
            else:
                passage, sha = cached
            prompt, flags = TA.build_pair_prompt(tokenizer, qrow, passage, max_tokens)
            if len(prompt['input_ids']) > max_tokens:
                raise RuntimeError('提示 token 数超过上限但未被截断')
            p_sha = fingerprint([int(x) for x in prompt['input_ids']])
            prompt_input_shas.append(p_sha)
            prompt_tokens_total += len(prompt['input_ids'])
            flag_int = TA._flags_to_int(flags)
            if flag_int:
                truncated_pairs += 1
                for k, name in (('history', 'history_truncated'),
                                ('passage', 'passage_truncated'),
                                ('query', 'query_truncated')):
                    if flags.get(name):
                        trunc_counts[k] += 1
            prompts.append({
                'input_ids': [int(x) for x in prompt['input_ids']],
                'text': prompt.get('text', ''),
                'input_sha': p_sha, 'trunc_flags': flag_int,
                'doc_id': str(doc_id), 'best_chunk': int(chunk),
                'text_sha': sha,
            })
        row_input_sha = fingerprint(prompt_input_shas)
        input_row_shas.append(row_input_sha)
        prepared_rows.append({
            'topic': row['topic'], 'conversation': row['conversation'],
            'turn': int(row['turn']), 'fold': int(row['fold']),
            'doc_ids': list(doc_ids_i), 'base_index': list(base_index_i),
            'prompts': prompts, 'input_row_sha': row_input_sha,
            'query': row['query'], 'history': used_history,
            'history_variant': history_variant,
        })
    inputs_hash = fingerprint(input_row_shas)
    signature = _score_signature_ablation(
        cfg, model_info, adapter_sha, 'train', domain, f,
        baseline_hash, inputs_hash, acfg, row_id=row_id, policy=policy,
        sample_seed=sample_seed, model_seed=model_seed,
        history_variant=history_variant,
        history_scores_sha256=(history_cache or {}).get('sha256'),
        source_baseline_hash=source_baseline_hash)
    return {
        'domain': domain, 'fold': f, 'rows': prepared_rows,
        'baseline_hash': baseline_hash,
        'source_baseline_hash': source_baseline_hash,
        'inputs_hash': inputs_hash, 'signature': signature,
        'topics': [r['topic'] for r in prepared_rows],
        'prompt_tokens_total': prompt_tokens_total,
        'truncated_pairs': truncated_pairs, 'trunc_counts': trunc_counts,
        'input_row_shas': input_row_shas,
        'history_variant': history_variant,
        'history_scores_sha256': (history_cache or {}).get('sha256'),
    }


def _score_output_paths_ablation(root: Path | str, row_id: str, fold: int,
                                 domain: str) -> tuple[Path, Path]:
    base = Path(root) / 'scores' / str(row_id) / 'adapter_t' / f'fold{int(fold)}'
    return base / f'{domain}.npz', base / f'{domain}.meta.json'


def _merged_output_paths_ablation(root: Path | str, row_id: str,
                                  domain: str) -> tuple[Path, Path]:
    base = Path(root) / 'scores' / str(row_id) / 'adapter_t'
    return base / f'{domain}.npz', base / f'{domain}.meta.json'


def _adapter_meta_and_sha_ablation(target_dir: Path, fold: int, *, row_id: str,
                                   policy: str, sample_seed: int,
                                   model_seed: int) -> tuple[dict, str, dict]:
    meta_path = Path(target_dir) / 'meta.json'
    if not meta_path.is_file():
        raise FileNotFoundError(f'缺少适配器 meta（先训练）: {meta_path}')
    meta = read_json(meta_path)
    if not meta.get('complete'):
        raise RuntimeError(f'适配器训练未完成: {target_dir}')
    if meta.get('fold') != fold:
        raise RuntimeError(f'适配器 fold={meta.get("fold")} 与请求 fold={fold} 不一致')
    legacy_missing = []
    expected = {'row_id': row_id, 'policy': policy,
                'sample_seed': sample_seed, 'model_seed': model_seed}
    legacy_ok = (policy == 'hard' and sample_seed == 42 and model_seed == 42)
    for key, want in expected.items():
        if key in meta:
            if meta[key] != want:
                raise RuntimeError(
                    f'适配器 meta {key}={meta[key]!r} 与请求 {want!r} 不一致')
        elif legacy_ok:
            legacy_missing.append(key)
        else:
            raise RuntimeError(f'适配器 meta 缺少消融字段 {key}')
    if meta.get('schema') not in (SCHEMA_TRAIN_META_ABLATION,
                                  TA.SCHEMA_TRAIN_META):
        raise RuntimeError(f'适配器 meta schema 非法: {meta.get("schema")!r}')
    adapter_file = Path(target_dir) / str(meta.get('adapter_file', ''))
    if not adapter_file.is_file():
        raise FileNotFoundError(f'适配器文件缺失: {adapter_file}')
    sha = sha256_file(adapter_file)
    if sha != meta.get('adapter_sha256'):
        raise RuntimeError('适配器文件哈希与 meta 不一致')
    provenance = {'legacy_meta': bool(legacy_missing),
                  'legacy_missing_fields': legacy_missing}
    return meta, sha, provenance


def _verify_score_cache_ablation(npz_path: Path, meta_path: Path,
                                 expected_signature: str, expected_adapter_sha256: str,
                                 prepared: Mapping[str, Any], *, row_id: str,
                                 policy: str, sample_seed: int, model_seed: int,
                                 history_variant: str,
                                 history_scores_sha256: str | None) -> tuple[bool, list[str], dict | None]:
    expected_shape = (len(prepared['rows']), 100)
    ok, reasons = TA.verify_score_cache(
        npz_path, meta_path, expected_signature, expected_adapter_sha256,
        expected_shape=expected_shape, expected_topics=prepared['topics'],
        require_complete=True)
    if not ok:
        return False, list(reasons), None
    meta = read_json(meta_path)
    required = {
        'schema': SCHEMA_SCORE_META_ABLATION, 'split': 'train',
        'domain': prepared['domain'], 'fold': prepared['fold'],
        'row_id': row_id, 'policy': policy,
        'sample_seed': sample_seed, 'model_seed': model_seed,
        'history_variant': history_variant,
        'history_scores_sha256': history_scores_sha256,
        'signature': expected_signature,
        'adapter_sha256': expected_adapter_sha256,
        'baseline_hash': prepared['baseline_hash'],
        'source_baseline_hash': prepared['source_baseline_hash'],
        'inputs_hash': prepared['inputs_hash'],
    }
    for key, want in required.items():
        if meta.get(key) != want:
            reasons.append(f'meta_{key}_mismatch')
    if meta.get('npz_sha256') != sha256_file(npz_path):
        reasons.append('npz_sha256_mismatch')
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            for key in ('topics', 'conversation', 'turn', 'fold', 'doc_ids',
                        'base_index', 'raw_score', 'input_row_sha', 'signature'):
                if key not in data.files:
                    reasons.append(f'missing_array:{key}')
            if any(r.startswith('missing_array:') for r in reasons):
                return False, reasons, meta
            topics = [str(x) for x in np.asarray(data['topics']).tolist()]
            conversation = [str(x) for x in np.asarray(data['conversation']).tolist()]
            turn = [int(x) for x in np.asarray(data['turn']).tolist()]
            fold_arr = [int(x) for x in np.asarray(data['fold']).tolist()]
            doc_ids = TA._as_str_matrix(data['doc_ids'], len(topics), 100, 'doc_ids')
            base_index = TA._as_int_matrix(data['base_index'], len(topics), 100,
                                            'base_index')
            input_row_sha = [str(x) for x in
                             np.asarray(data['input_row_sha']).tolist()]
            sig_arr = np.asarray(data['signature']).reshape(-1)
            if sig_arr.size != 1 or str(sig_arr[0]) != expected_signature:
                reasons.append('npz_signature_mismatch')
            if topics != prepared['topics']:
                reasons.append('topics_order_mismatch')
            rows = prepared['rows']
            if conversation != [str(r['conversation']) for r in rows]:
                reasons.append('conversation_mismatch')
            if turn != [int(r['turn']) for r in rows]:
                reasons.append('turn_mismatch')
            if fold_arr != [int(prepared['fold'])] * len(rows):
                reasons.append('fold_mismatch')
            if doc_ids != [list(r['doc_ids']) for r in rows]:
                reasons.append('doc_ids_mismatch')
            if base_index.tolist() != [list(r['base_index']) for r in rows]:
                reasons.append('base_index_mismatch')
            if input_row_sha != list(prepared['input_row_shas']):
                reasons.append('input_row_sha_mismatch')
    except Exception as error:  # pragma: no cover - 损坏缓存
        reasons.append(f'npz_unreadable:{error!r}')
    return (not reasons), reasons, meta


def score_adapter_ablation(cfg: Mapping[str, Any], source_root: Path | str,
                           root: Path | str, *, row_id: str, policy: str,
                           sample_seed: int, model_seed: int, fold: int,
                           domains: Sequence[str] | None = None,
                           device: str = 'cuda', resume: bool = True,
                           history_variant: str = 'full',
                           history_scores: Path | str | None = None) -> dict:
    """折外适配器对 B_f（fold==f）原基线前百打分，写新根 scores 缓存。

    只读 Train 基线、语料、BGE 索引与适配器；不读取 Dev 路径/标签。支持
    history_variant/full|none|last 与可选 history_scores 缓存（H 复用接口）。
    """
    enforce_offline_env()
    acfg = _acfg(cfg)
    row_id = _validate_row_id(row_id)
    policy = _validate_policy(policy)
    sample_seed = _validate_int_seed('sample_seed', sample_seed)
    model_seed = _validate_int_seed('model_seed', model_seed)
    fold_i = _validate_fold_value(fold)
    if history_variant not in HISTORY_VARIANTS:
        raise ValueError(f'未知 history_variant: {history_variant!r}')
    root = Path(root)
    source_root = Path(source_root)
    domain_list = _config_domains(cfg, domains)
    target_dir = _adapter_dir_ablation(root, row_id, fold_i)
    adapter_meta, adapter_sha, provenance = _adapter_meta_and_sha_ablation(
        target_dir, fold_i, row_id=row_id, policy=policy,
        sample_seed=sample_seed, model_seed=model_seed)
    history_cache = _load_history_scores_cache(history_scores)
    TA._require_torch()
    model_info = _model_info(cfg)
    tokenizer = TA._load_tokenizer_only(cfg)
    model_holder: dict[str, Any] = {}

    def get_model():
        if 'model' not in model_holder:
            _tok, model = TA._load_inference_model(
                cfg, target_dir, adapter_meta, device, tokenizer=tokenizer)
            model_holder['model'] = model
        return model_holder['model']

    results = []
    for domain in domain_list:
        started = time.perf_counter()
        prepared = _prepare_score_domain_ablation(
            cfg, source_root, domain, fold_i, tokenizer, adapter_sha, model_info,
            acfg, row_id=row_id, policy=policy, sample_seed=sample_seed,
            model_seed=model_seed, history_variant=history_variant,
            history_cache=history_cache)
        npz_path, meta_path = _score_output_paths_ablation(
            root, row_id, fold_i, domain)
        if resume:
            ok, reasons, old_meta = _verify_score_cache_ablation(
                npz_path, meta_path, prepared['signature'], adapter_sha, prepared,
                row_id=row_id, policy=policy, sample_seed=sample_seed,
                model_seed=model_seed, history_variant=history_variant,
                history_scores_sha256=(history_cache or {}).get('sha256'))
            if ok and old_meta is not None:
                results.append({
                    'domain': domain, 'split': 'train', 'fold': fold_i,
                    'status': 'resumed', 'npz': str(npz_path),
                    'meta': str(meta_path), 'turns': len(prepared['rows']),
                    'signature': prepared['signature'],
                    'adapter_sha256': adapter_sha,
                    'seconds': 0.0, 'peak_gpu_gb': 0.0,
                    'cache_hits': old_meta.get('cache_hits', 0),
                    'resumed': True, 'legacy_meta': provenance['legacy_meta'],
                })
                continue
        model = get_model()
        t = TA._require_torch()
        if t.cuda.is_available():
            t.cuda.reset_peak_memory_stats()
        scored = TA._score_prepared_domain(
            prepared, model, tokenizer, device, adapter_sha, acfg)
        peak_gpu_gb = (float(t.cuda.max_memory_allocated()) / 1e9
                       if t.cuda.is_available() else 0.0)
        rows = prepared['rows']
        n = len(rows)
        atomic_npz(
            npz_path,
            topics=np.asarray([r['topic'] for r in rows], dtype=str),
            conversation=np.asarray([r['conversation'] for r in rows], dtype=str),
            turn=np.asarray([int(r['turn']) for r in rows], dtype=np.int32),
            fold=np.asarray([int(r['fold']) for r in rows], dtype=np.int32),
            doc_ids=np.asarray([r['doc_ids'] for r in rows], dtype=str),
            base_index=np.asarray([r['base_index'] for r in rows], dtype=np.int32),
            raw_score=np.asarray(scored['raw_score'], dtype=np.float32),
            input_row_sha=np.asarray(prepared['input_row_shas'], dtype=str),
            signature=np.asarray(prepared['signature']),
        )
        npz_sha = sha256_file(npz_path)
        seconds = time.perf_counter() - started
        meta = {
            'schema': SCHEMA_SCORE_META_ABLATION,
            'split': 'train', 'domain': domain, 'fold': fold_i,
            'row_id': row_id, 'policy': policy,
            'sample_seed': sample_seed, 'model_seed': model_seed,
            'adapter_dir': str(target_dir),
            'adapter_sha256': adapter_sha,
            'signature': prepared['signature'],
            'baseline_hash': prepared['baseline_hash'],
            'source_baseline_hash': prepared['source_baseline_hash'],
            'inputs_hash': prepared['inputs_hash'],
            'topics_hash': fingerprint(prepared['topics']),
            'counts': {
                'turns': int(n), 'pairs': int(n * 100),
                'computed': int(scored['computed_pairs']),
                'cache_hits': int(scored['cache_hits']),
                'computed_pairs': int(scored['computed_pairs']),
                'prompt_tokens_total': int(prepared['prompt_tokens_total']),
                'truncated_pairs': int(prepared['truncated_pairs']),
            },
            'truncation_counts': prepared['trunc_counts'],
            'cache_hits': int(scored['cache_hits']),
            'computed_pairs': int(scored['computed_pairs']),
            'seconds': float(seconds),
            'peak_gpu_gb': float(peak_gpu_gb),
            'oom_events': scored['oom_events'],
            'batch_fallback': bool(scored['batch_fallback']),
            'batch_sizes_used': scored['batch_sizes_used'],
            'device': device,
            'gpu': TA.gpu_snapshot(),
            'code_sha': TA._code_sha(),
            'source_sha': TA._source_sha(),
            'ablation_source_sha': _ablation_source_sha(),
            'config_sha': _config_fingerprint(cfg),
            'config_file_sha256': _config_file_sha(cfg),
            'model': _selected_model_info(model_info),
            'template': TA.TEMPLATE,
            'prompt_sha': r3p.prompt_sha(TA.TEMPLATE),
            'thinking': TA.THINKING,
            'max_input_tokens': acfg['max_input_tokens'],
            'shape': [int(n), 100],
            'npz_sha256': npz_sha,
            'history_variant': history_variant,
            'history_scores_sha256': (history_cache or {}).get('sha256'),
            'history_scores_path': (history_cache or {}).get('path'),
            'legacy_adapter_meta': bool(provenance['legacy_meta']),
            'source_root': str(source_root),
            'complete': True,
            'written_at_utc': _utc_now(),
        }
        atomic_json(meta_path, meta)
        results.append({
            'domain': domain, 'split': 'train', 'fold': fold_i,
            'status': 'scored', 'npz': str(npz_path), 'meta': str(meta_path),
            'turns': int(n), 'signature': prepared['signature'],
            'adapter_sha256': adapter_sha, 'seconds': float(seconds),
            'peak_gpu_gb': float(peak_gpu_gb),
            'cache_hits': int(scored['cache_hits']), 'resumed': False,
            'counts': meta['counts'],
            'legacy_adapter_meta': bool(provenance['legacy_meta']),
        })
    if 'model' in model_holder:
        del model_holder['model']
        gc.collect()
        if TA.torch is not None and TA.torch.cuda.is_available():
            TA.torch.cuda.empty_cache()
    return {
        'action': 'score-fold', 'split': 'train', 'fold': fold_i,
        'row_id': row_id, 'policy': policy,
        'sample_seed': sample_seed, 'model_seed': model_seed,
        'adapter_sha256': adapter_sha, 'domains': domain_list,
        'history_variant': history_variant,
        'history_scores_sha256': (history_cache or {}).get('sha256'),
        'legacy_adapter_meta': bool(provenance['legacy_meta']),
        'results': results,
    }


# --------------------------------------------------------------------------- 合并五折 Train 分数

def merge_adapter_scores_ablation(root: Path | str, cfg: Mapping[str, Any],
                                   row_id: str, domains: Sequence[str] | None = None) -> dict:
    """合并五折 B_f 分数为 `<root>/scores/<row_id>/adapter_t/<domain>.npz`。"""
    enforce_offline_env()
    row_id = _validate_row_id(row_id)
    root = Path(root)
    domain_list = _config_domains(cfg, domains)
    acfg = _acfg(cfg)
    model_info = _model_info(cfg)
    all_results = []
    for domain in domain_list:
        started = time.perf_counter()
        info = _load_baseline_for_ablation(cfg, domain)
        rows_all = info['rows_all']
        n_total = len(rows_all)
        if n_total == 0:
            raise ValueError(f'{domain}: 基线 Train 为空')
        n_folds = int(info['n_folds'])
        present_folds = {int(r['fold']) for r in rows_all}
        if present_folds != set(range(n_folds)):
            raise ValueError(f'{domain}: 基线折集合 {sorted(present_folds)} != 0..{n_folds - 1}')
        by_topic: dict[str, tuple] = {}
        fold_meta_summary: dict[str, dict] = {}
        provenance_values = None
        for f in range(n_folds):
            rows_f = [r for r in rows_all if int(r['fold']) == f]
            if not rows_f:
                raise ValueError(f'{domain}: fold{f} 无基线行')
            npz_path, meta_path = _score_output_paths_ablation(root, row_id, f, domain)
            if not npz_path.is_file() or not meta_path.is_file():
                raise FileNotFoundError(
                    f'{domain}: 缺少 fold{f} 适配器打分文件: {npz_path} / {meta_path}')
            smeta = read_json(meta_path)
            if smeta.get('schema') != SCHEMA_SCORE_META_ABLATION:
                raise RuntimeError(f'{meta_path}: schema 错误 {smeta.get("schema")!r}')
            if smeta.get('split') != 'train' or smeta.get('domain') != domain or \
                    int(smeta.get('fold', -1)) != f:
                raise RuntimeError(f'{meta_path}: split/domain/fold 不匹配')
            if not smeta.get('complete'):
                raise RuntimeError(f'{meta_path}: 缓存未完成')
            if str(smeta.get('row_id')) != row_id:
                raise RuntimeError(f'{meta_path}: row_id 不一致')
            for key in ('policy', 'sample_seed', 'model_seed', 'history_variant',
                        'history_scores_sha256', 'adapter_sha256'):
                if key not in smeta:
                    raise RuntimeError(f'{meta_path}: 缺少字段 {key}')
            prov = (smeta['policy'], smeta['sample_seed'], smeta['model_seed'],
                    smeta['history_variant'], smeta.get('history_scores_sha256'))
            if provenance_values is None:
                provenance_values = prov
            elif prov != provenance_values:
                raise RuntimeError(f'{meta_path}: 五折来源/策略/种子不一致 {prov} != {provenance_values}')
            adapter_sha = str(smeta['adapter_sha256'])
            if smeta.get('npz_sha256') != sha256_file(npz_path):
                raise RuntimeError(f'{meta_path}: npz 文件哈希不一致（缓存损坏或被改写）')
            expected_baseline_hash = TA._baseline_rows_hash(rows_f)
            if smeta.get('baseline_hash') != expected_baseline_hash:
                raise RuntimeError(f'{meta_path}: baseline_hash 不一致')
            if smeta.get('source_baseline_hash') != info['source_baseline_hash']:
                raise RuntimeError(f'{meta_path}: source_baseline_hash 不一致')
            with np.load(npz_path, allow_pickle=False) as data:
                for key in ('topics', 'conversation', 'turn', 'fold', 'doc_ids',
                            'base_index', 'raw_score', 'input_row_sha', 'signature'):
                    if key not in data.files:
                        raise RuntimeError(f'{npz_path}: 缺少数组 {key}')
                topics = [str(x) for x in np.asarray(data['topics']).tolist()]
                conv = [str(x) for x in np.asarray(data['conversation']).tolist()]
                turn = [int(x) for x in np.asarray(data['turn']).tolist()]
                fold_arr = [int(x) for x in np.asarray(data['fold']).tolist()]
                doc_ids = TA._as_str_matrix(data['doc_ids'], len(topics), 100, 'doc_ids')
                base_index = TA._as_int_matrix(data['base_index'], len(topics), 100,
                                                'base_index')
                raw_score = np.asarray(data['raw_score'], dtype=np.float64)
                input_row_sha = [str(x) for x in
                                 np.asarray(data['input_row_sha']).tolist()]
                sig_arr = np.asarray(data['signature']).reshape(-1)
                npz_sig = str(sig_arr[0]) if sig_arr.size == 1 else None
            if topics != [r['topic'] for r in rows_f]:
                raise RuntimeError(f'{npz_path}: topics 顺序与基线折内行序不一致')
            if len(topics) != len(set(topics)):
                raise RuntimeError(f'{npz_path}: topics 重复')
            if raw_score.shape != (len(rows_f), 100):
                raise RuntimeError(f'{npz_path}: raw_score 形状错误 {raw_score.shape}')
            if not np.isfinite(raw_score).all():
                raise RuntimeError(f'{npz_path}: raw_score 含非有限值')
            if doc_ids != [r['doc_ids'] for r in rows_f]:
                raise RuntimeError(f'{npz_path}: doc_ids 与基线不一致')
            if base_index.tolist() != [r['base_index'] for r in rows_f]:
                raise RuntimeError(f'{npz_path}: base_index 与基线不一致')
            if conv != [r['conversation'] for r in rows_f]:
                raise RuntimeError(f'{npz_path}: conversation 与基线不一致')
            if turn != [int(r['turn']) for r in rows_f]:
                raise RuntimeError(f'{npz_path}: turn 与基线不一致')
            if fold_arr != [f] * len(rows_f):
                raise RuntimeError(f'{npz_path}: fold 数组与请求折不一致')
            if len(input_row_sha) != len(rows_f):
                raise RuntimeError(f'{npz_path}: input_row_sha 长度错误')
            inputs_hash = fingerprint(input_row_sha)
            if smeta.get('inputs_hash') != inputs_hash:
                raise RuntimeError(f'{meta_path}: inputs_hash 与 NPZ 不一致')
            if npz_sig != smeta.get('signature'):
                raise RuntimeError(f'{npz_path}: signature 数组与 meta 不一致')
            expected_sig = _score_signature_ablation(
                cfg, model_info, adapter_sha, 'train', domain, f,
                expected_baseline_hash, inputs_hash, acfg, row_id=row_id,
                policy=str(smeta['policy']), sample_seed=int(smeta['sample_seed']),
                model_seed=int(smeta['model_seed']),
                history_variant=str(smeta['history_variant']),
                history_scores_sha256=smeta.get('history_scores_sha256'),
                source_baseline_hash=info['source_baseline_hash'])
            if smeta.get('signature') != expected_sig:
                raise RuntimeError(f'{meta_path}: 打分签名与当前协议/输入不一致')
            for i, row in enumerate(rows_f):
                top = row['topic']
                if top in by_topic:
                    raise RuntimeError(f'{domain}: 跨折/折内 topic 重复: {top}')
                by_topic[top] = (
                    doc_ids[i], base_index[i], raw_score[i].astype(np.float32),
                    input_row_sha[i],
                )
            fold_meta_summary[str(f)] = {
                'adapter_sha256': adapter_sha,
                'signature': expected_sig,
                'baseline_hash': expected_baseline_hash,
                'source_baseline_hash': info['source_baseline_hash'],
                'inputs_hash': inputs_hash,
                'turns': len(rows_f),
                'npz_sha256': smeta.get('npz_sha256'),
                'meta_sha256': sha256_file(meta_path),
                'policy': smeta['policy'],
                'sample_seed': smeta['sample_seed'],
                'model_seed': smeta['model_seed'],
                'history_variant': smeta['history_variant'],
                'history_scores_sha256': smeta.get('history_scores_sha256'),
            }
        missing = [r['topic'] for r in rows_all if r['topic'] not in by_topic]
        if missing:
            raise RuntimeError(f'{domain}: 合并缺行 {len(missing)} 个: {missing[:3]}')
        if len(by_topic) != n_total:
            raise RuntimeError(f'{domain}: 合并 topic 数 {len(by_topic)} != {n_total}')
        merged_doc_ids = np.empty((n_total, 100), dtype=object)
        merged_base_index = np.zeros((n_total, 100), dtype=np.int32)
        merged_raw = np.zeros((n_total, 100), dtype=np.float32)
        merged_input_sha = np.empty((n_total,), dtype=object)
        merged_fold = np.zeros((n_total,), dtype=np.int32)
        merged_conv = np.empty((n_total,), dtype=object)
        merged_turn = np.zeros((n_total,), dtype=np.int32)
        for i, row in enumerate(rows_all):
            entry = by_topic.get(row['topic'])
            if entry is None:
                raise RuntimeError(f'{domain}: 合并行缺失或重复: {row["topic"]}')
            docs_i, bi_i, scores_i, in_sha = entry
            if [str(d) for d in docs_i] != [str(d) for d in row['doc_ids']]:
                raise RuntimeError(f'{domain}/{row["topic"]}: 合并 doc_ids 不一致')
            if [int(x) for x in bi_i.tolist()] != [int(x) for x in row['base_index']]:
                raise RuntimeError(f'{domain}/{row["topic"]}: 合并 base_index 不一致')
            merged_doc_ids[i] = docs_i
            merged_base_index[i] = bi_i.astype(np.int32)
            merged_raw[i] = scores_i.astype(np.float32)
            merged_input_sha[i] = in_sha
            merged_fold[i] = int(row['fold'])
            merged_conv[i] = str(row['conversation'])
            merged_turn[i] = int(row['turn'])
        merged_doc_ids = merged_doc_ids.astype(str)
        merged_input_sha = merged_input_sha.astype(str)
        merged_conv = merged_conv.astype(str)
        topics_arr = np.asarray([r['topic'] for r in rows_all], dtype=str)
        baseline_hash = info['baseline_hash_all']
        array_hash = fingerprint({
            'topics': topics_arr.tolist(),
            'doc_ids': merged_doc_ids.tolist(),
            'base_index': merged_base_index.astype(int).tolist(),
            'raw_score': [round(float(x), 6) for x in merged_raw.reshape(-1).tolist()],
            'fold': merged_fold.astype(int).tolist(),
            'input_row_sha': merged_input_sha.tolist(),
        })
        policy, sample_seed, model_seed, history_variant, history_scores_sha = \
            provenance_values  # type: ignore[misc]
        merged_signature = fingerprint({
            'schema': SCHEMA_MERGE_META_ABLATION,
            'split': 'train', 'domain': domain, 'row_id': row_id,
            'policy': policy, 'sample_seed': sample_seed,
            'model_seed': model_seed, 'history_variant': history_variant,
            'history_scores_sha256': history_scores_sha,
            'baseline_hash': baseline_hash,
            'source_baseline_hash': info['source_baseline_hash'],
            'folds': fold_meta_summary, 'array_hash': array_hash,
        })
        out_npz, out_meta = _merged_output_paths_ablation(root, row_id, domain)
        atomic_npz(
            out_npz,
            topics=topics_arr,
            conversation=merged_conv,
            turn=merged_turn,
            fold=merged_fold,
            doc_ids=merged_doc_ids,
            base_index=merged_base_index,
            raw_score=merged_raw,
            input_row_sha=merged_input_sha,
            signature=np.asarray(merged_signature),
        )
        merged_npz_sha = sha256_file(out_npz)
        meta = {
            'schema': SCHEMA_MERGE_META_ABLATION,
            'split': 'train', 'domain': domain, 'row_id': row_id,
            'policy': policy, 'sample_seed': sample_seed,
            'model_seed': model_seed, 'history_variant': history_variant,
            'history_scores_sha256': history_scores_sha,
            'signature': merged_signature,
            'merged_signature': merged_signature,
            'counts': {'turns': int(n_total), 'pairs': int(n_total * 100),
                       'folds': int(n_folds), 'computed': int(n_total * 100),
                       'cache_hits': 0},
            'shape': [int(n_total), 100],
            'baseline_hash': baseline_hash,
            'source_baseline_hash': info['source_baseline_hash'],
            'array_hash': array_hash,
            'folds': fold_meta_summary,
            'topics_hash': fingerprint(topics_arr.tolist()),
            'npz_sha256': merged_npz_sha,
            'seconds': float(time.perf_counter() - started),
            'code_sha': TA._code_sha(),
            'source_sha': TA._source_sha(),
            'ablation_source_sha': _ablation_source_sha(),
            'config_sha': _config_fingerprint(cfg),
            'config_file_sha256': _config_file_sha(cfg),
            'model': _selected_model_info(model_info),
            'template': TA.TEMPLATE,
            'prompt_sha': r3p.prompt_sha(TA.TEMPLATE),
            'thinking': TA.THINKING,
            'max_input_tokens': acfg['max_input_tokens'],
            'complete': True,
            'written_at_utc': _utc_now(),
        }
        atomic_json(out_meta, meta)
        all_results.append({
            'domain': domain, 'status': 'merged', 'npz': str(out_npz),
            'meta': str(out_meta), 'turns': int(n_total),
            'shape': [int(n_total), 100], 'merged_signature': merged_signature,
            'signature': merged_signature, 'npz_sha256': merged_npz_sha,
        })
    return {'action': 'merge', 'split': 'train', 'row_id': row_id,
            'domains': domain_list, 'results': all_results}


# --------------------------------------------------------------------------- CLI

def cli_main(argv: Sequence[str] | None = None) -> int:
    """fit-score worker CLI：`--action train|score|merge`。"""
    parser = argparse.ArgumentParser(description='RETECO 2a 最佳方案消融适配器（Train OOF）')
    parser.add_argument('--config', type=Path, default=None)
    parser.add_argument('--source-root', type=Path, default=None)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--row-id', required=True)
    parser.add_argument('--fold', type=int, default=None)
    parser.add_argument('--action', required=True, choices=['train', 'score', 'merge'])
    parser.add_argument('--policy', default='hard', choices=list(POLICIES))
    parser.add_argument('--sample-seed', type=int, default=42)
    parser.add_argument('--model-seed', type=int, default=42)
    parser.add_argument('--domains', nargs='+', default=None)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--resume', action='store_true', default=False)
    args = parser.parse_args(argv)
    enforce_offline_env()
    if args.config is None:
        candidate = REPO / 'configs/top100_ablation.json'
        cfg_path = candidate if candidate.is_file() else REPO / 'configs/top100_ranking.json'
    else:
        cfg_path = Path(args.config)
    if not cfg_path.is_file():
        raise FileNotFoundError(f'缺少配置: {cfg_path}')
    cfg = read_json(cfg_path)
    cfg['_config_path'] = str(cfg_path)
    if args.action in ('train', 'score'):
        if args.source_root is None:
            raise SystemExit(f'--action {args.action} 需要 --source-root')
        if args.fold is None:
            raise SystemExit(f'--action {args.action} 需要 --fold')
    if args.action == 'train':
        result = train_adapter_ablation(
            cfg, args.source_root, args.root, row_id=args.row_id,
            policy=args.policy, sample_seed=args.sample_seed,
            model_seed=args.model_seed, fold=args.fold, device=args.device,
            resume=bool(args.resume), domains=args.domains)
    elif args.action == 'score':
        result = score_adapter_ablation(
            cfg, args.source_root, args.root, row_id=args.row_id,
            policy=args.policy, sample_seed=args.sample_seed,
            model_seed=args.model_seed, fold=args.fold, domains=args.domains,
            device=args.device, resume=bool(args.resume))
    else:
        result = merge_adapter_scores_ablation(
            args.root, cfg, args.row_id, domains=args.domains)
    summary = result
    if isinstance(result, dict) and isinstance(result.get('training_log'), dict):
        log = result['training_log']
        summary = dict(result)
        summary['training_log'] = {
            k: log.get(k) for k in
            ('steps', 'effective_queries', 'loss_mean', 'loss_final', 'seconds',
             'peak_gpu_gb', 'oom', 'fallback', 'warmup_steps', 'order_hash')
        }
        summary['training_log']['counts'] = log.get('counts')
        summary.pop('validation', None)
    print(json.dumps(summary, ensure_ascii=False, default=str))
    return 0


# --------------------------------------------------------------------------- hard-42 复核

def _order_hash_for_samples(samples: Sequence[Mapping[str, Any]], seed: int = 42) -> str:
    sorted_samples = sorted(samples, key=lambda s: (
        str(s['domain']), str(s['conversation']), int(s['turn']), str(s['topic'])))
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(sorted_samples)).tolist()
    ordered = [sorted_samples[i] for i in perm]
    return fingerprint([
        str(s['domain']) + chr(0) + str(s['conversation']) + chr(0) +
        str(int(s['turn'])) + chr(0) + str(s['topic']) for s in ordered
    ])


def _plan_from_bundle(bundle: Mapping[str, Any], cfg: Mapping[str, Any],
                      seed: int = 42) -> dict:
    acfg = _acfg(cfg)
    samples = list(bundle.get('samples') or [])
    margins = {d: int(bundle['domain_stats'][d]['valid_turns_A'])
               for d in bundle['domains']}
    n_valid = sum(margins.values())
    if n_valid != len(samples):
        raise RuntimeError(f'有效轮统计 {n_valid} != 样本轮数 {len(samples)}')
    turn_weights = {
        d: float(n_valid) / float(N_DOMAINS * int(margins[d]))
        for d in bundle['domains']
    }
    total_queries = len(samples)
    batch_queries = int(acfg['train']['batch_queries'])
    steps = int(math.ceil(total_queries / float(batch_queries))) if total_queries else 0
    warmup = min(steps, max(1, int(math.floor(
        steps * acfg['optimizer']['warmup_fraction'])))) if steps else 0
    lr_base = float(acfg['optimizer']['lr'])
    lrs = []
    for step in range(steps):
        if step < warmup:
            lam = float(step + 1) / float(warmup)
        else:
            lam = float(max(0, steps - step)) / float(max(1, steps - warmup))
        lrs.append(float(lam * lr_base))
    total_groups = sum(len(s['groups']) for s in samples)
    total_negatives = sum(len(g['negatives']) for s in samples for g in s['groups'])
    source_counts: dict[str, int] = {}
    for s in samples:
        for g in s['groups']:
            for n in g['negatives']:
                src = str(n.get('source'))
                source_counts[src] = source_counts.get(src, 0) + 1
    stats = bundle['stats']
    counts = {
        'effective_queries': int(n_valid),
        'turns_total_A': int(stats.get('turns_total_A', 0)),
        'valid_turns_A': int(stats.get('valid_turns_A', 0)),
        'skipped_turns_A': int(stats.get('skipped_turns_A', 0)),
        'groups': int(total_groups),
        'positives': int(total_groups),
        'negatives': int(total_negatives),
        'negative_occurrences': int(total_negatives),
        'negative_sources': source_counts,
        'domain_valid_turns': margins,
        'positive_hash': hash_positive_samples(samples),
        'negative_hash': hash_negative_samples(samples),
        'samples_hash': hash_samples(samples),
    }
    return {
        'counts': counts,
        'steps': int(steps),
        'warmup_steps': int(warmup),
        'order_hash': _order_hash_for_samples(samples, seed),
        'turn_weights': turn_weights,
        'learning_rates': lrs,
        'positive_hash': counts['positive_hash'],
        'negative_hash': counts['negative_hash'],
        'samples_hash': counts['samples_hash'],
        'a_label_digest': bundle.get('a_label_digest'),
    }


def _lookup_log_value(log: Mapping[str, Any], meta: Mapping[str, Any] | None,
                      key: str) -> Any:
    meta = meta or {}
    if key in log:
        return log[key]
    if isinstance(log.get('counts'), Mapping) and key in log['counts']:
        return log['counts'][key]
    if key in meta:
        return meta[key]
    if isinstance(meta.get('counts'), Mapping) and key in meta['counts']:
        return meta['counts'][key]
    return None


def _number_close(a: Any, b: Any, tol: float = 1e-9) -> bool:
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return False


def _first_list_mismatch(new_list: Sequence[Any], old_list: Sequence[Any],
                         tol: float = 1e-9) -> dict:
    if len(new_list) != len(old_list):
        return {'length_new': len(new_list), 'length_old': len(old_list)}
    max_diff = 0.0
    first = None
    for i, (a, b) in enumerate(zip(new_list, old_list)):
        diff = abs(float(a) - float(b))
        max_diff = max(max_diff, diff)
        if first is None and diff > tol:
            first = {'index': i, 'new': a, 'old': b, 'diff': diff}
    return {'length_new': len(new_list), 'length_old': len(old_list),
            'max_abs_diff': max_diff, 'first_mismatch': first}


def verify_hard_reproduction(source_root: Path | str, cfg: Mapping[str, Any],
                             root: Path | str, resources_dir: Path | str | None,
                             domains: Sequence[str] | None = None) -> dict:
    """开发辅助：核对 hard/seed42 新采样与旧 R 五折日志/锚点，如实报告全部差异。"""
    enforce_offline_env()
    source_root = Path(source_root)
    root = Path(root)
    res_dir = Path(resources_dir) if resources_dir is not None else (root / 'checks')
    R_cfg = CTA.source_roots(cfg)[1]
    if (res_dir / 'models' / 'adapters').is_dir():
        R_root = res_dir
        report_dir = root / 'checks'
    else:
        R_root = R_cfg
        report_dir = res_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    domain_list = _config_domains(cfg, domains)
    folds = load_folds(source_root)
    n_folds = int(folds['n_folds'])
    cfg_anchor_map = {}
    for item in cfg.get('negative_control_folds') or []:
        if isinstance(item, Mapping) and 'fold' in item:
            cfg_anchor_map[int(item['fold'])] = dict(item)
    diffs: list[dict] = []
    fold_results = []
    for f in range(n_folds):
        fold_diffs: list[dict] = []
        new_bundle = build_fold_samples_ablation(
            source_root, cfg, f, policy='hard', sample_seed=42,
            domains=domain_list, strict=True)
        new_plan = _plan_from_bundle(new_bundle, cfg, seed=42)
        old_log_path = R_root / 'models' / 'adapters' / f'fold{f}' / 'training_log.json'
        old_meta_path = R_root / 'models' / 'adapters' / f'fold{f}' / 'meta.json'
        old_log = read_json(old_log_path) if old_log_path.is_file() else None
        old_meta = read_json(old_meta_path) if old_meta_path.is_file() else None
        if old_log is None:
            fold_diffs.append({'fold': f, 'field': 'old_training_log',
                               'kind': 'missing', 'path': str(old_log_path)})
        if old_meta is None:
            fold_diffs.append({'fold': f, 'field': 'old_meta',
                               'kind': 'missing', 'path': str(old_meta_path)})

        old_bundle_summary = None
        old_bundle_error = None
        old_bundle_plan = None
        try:
            old_bundle = TA.build_fold_samples(source_root, cfg, f, domain_list)
            old_samples = list(old_bundle['samples'])
            old_bundle_plan = {
                'counts': {
                    'turns_total_A': int(old_bundle['stats'].get('turns_total_A', 0)),
                    'valid_turns_A': int(old_bundle['stats'].get('valid_turns_A', 0)),
                    'skipped_turns_A': int(old_bundle['stats'].get('skipped_turns_A', 0)),
                    'groups': sum(len(s['groups']) for s in old_samples),
                    'negatives': sum(len(g['negatives']) for s in old_samples
                                     for g in s['groups']),
                    'positive_hash': hash_positive_samples(old_samples),
                    'negative_hash': hash_negative_samples(old_samples),
                    'samples_hash': hash_samples(old_samples),
                    'a_label_digest': old_bundle.get('a_label_digest'),
                },
                'order_hash': _order_hash_for_samples(old_samples, 42),
            }
            old_bundle_summary = old_bundle_plan
        except Exception as error:  # noqa: BLE001 - 只读对照失败要如实记录
            old_bundle_error = f'{type(error).__name__}: {error}'
            fold_diffs.append({'fold': f, 'field': 'old_bundle_build',
                               'kind': 'error', 'detail': old_bundle_error})

        # 1) 新样本哈希对比：旧日志字段（若有）与重算旧构建器（核心正/负例哈希）
        for hkey in ('positive_hash', 'negative_hash', 'samples_hash',
                     'a_label_digest'):
            new_val = new_plan.get(hkey)
            old_log_val = (_lookup_log_value(old_log, old_meta, hkey)
                           if old_log is not None else None)
            if old_log_val is not None:
                if str(new_val) != str(old_log_val) and not (
                        isinstance(new_val, str) and new_val == old_log_val):
                    fold_diffs.append({
                        'fold': f, 'field': hkey, 'source': 'old_log',
                        'new': new_val, 'old': old_log_val, 'kind': 'mismatch'})
            elif old_bundle_plan is not None:
                ob_val = old_bundle_plan['counts'].get(hkey) \
                    if hkey in old_bundle_plan['counts'] else old_bundle_plan.get(hkey)
                if str(new_val) != str(ob_val):
                    fold_diffs.append({
                        'fold': f, 'field': hkey, 'source': 'old_bundle_recomputed',
                        'new': new_val, 'old': ob_val, 'kind': 'mismatch'})
            else:
                fold_diffs.append({
                    'fold': f, 'field': hkey, 'source': 'unavailable',
                    'new': new_val, 'kind': 'missing_old_reference'})

        # 2) 数值/结构字段对比旧日志
        if old_log is not None:
            field_map = [
                ('turns_total_A', new_plan['counts']['turns_total_A']),
                ('valid_turns_A', new_plan['counts']['valid_turns_A']),
                ('skipped_turns_A', new_plan['counts']['skipped_turns_A']),
                ('groups', new_plan['counts']['groups']),
                ('negatives', new_plan['counts']['negatives']),
                ('positives', new_plan['counts']['positives']),
                ('effective_queries', new_plan['counts']['effective_queries']),
                ('steps', new_plan['steps']),
                ('warmup_steps', new_plan['warmup_steps']),
                ('order_hash', new_plan['order_hash']),
            ]
            for field, new_val in field_map:
                old_val = _lookup_log_value(old_log, old_meta, field)
                if old_val is None:
                    fold_diffs.append({'fold': f, 'field': field, 'source': 'old_log',
                                       'new': new_val, 'kind': 'old_field_missing'})
                elif field == 'order_hash':
                    if str(new_val) != str(old_val):
                        fold_diffs.append({'fold': f, 'field': field,
                                           'source': 'old_log', 'new': new_val,
                                           'old': old_val, 'kind': 'mismatch'})
                elif int(new_val) != int(old_val):
                    fold_diffs.append({'fold': f, 'field': field, 'source': 'old_log',
                                       'new': int(new_val), 'old': int(old_val),
                                       'kind': 'mismatch'})
            # negative_sources
            old_sources = _lookup_log_value(old_log, old_meta, 'negative_sources')
            if old_sources is None:
                fold_diffs.append({'fold': f, 'field': 'negative_sources',
                                   'source': 'old_log', 'kind': 'old_field_missing'})
            elif dict(old_sources) != dict(new_plan['counts']['negative_sources']):
                fold_diffs.append({'fold': f, 'field': 'negative_sources',
                                   'source': 'old_log',
                                   'new': new_plan['counts']['negative_sources'],
                                   'old': dict(old_sources), 'kind': 'mismatch'})
            # domain_valid_turns / turn_weights
            old_marg = _lookup_log_value(old_log, old_meta, 'domain_valid_turns')
            if old_marg is not None and dict(old_marg) != new_plan['counts']['domain_valid_turns']:
                fold_diffs.append({'fold': f, 'field': 'domain_valid_turns',
                                   'source': 'old_log', 'new': new_plan['counts']['domain_valid_turns'],
                                   'old': dict(old_marg), 'kind': 'mismatch'})
            old_tw = _lookup_log_value(old_log, old_meta, 'turn_weights')
            if old_tw is not None:
                for dom, new_v in new_plan['turn_weights'].items():
                    if dom not in old_tw or not _number_close(new_v, old_tw[dom]):
                        fold_diffs.append({'fold': f, 'field': f'turn_weights.{dom}',
                                           'source': 'old_log', 'new': new_v,
                                           'old': old_tw.get(dom), 'kind': 'mismatch'})
            else:
                fold_diffs.append({'fold': f, 'field': 'turn_weights',
                                   'source': 'old_log', 'kind': 'old_field_missing'})
            old_lrs = _lookup_log_value(old_log, old_meta, 'learning_rates')
            if old_lrs is None:
                fold_diffs.append({'fold': f, 'field': 'learning_rates',
                                   'source': 'old_log', 'kind': 'old_field_missing'})
            else:
                cmp = _first_list_mismatch(new_plan['learning_rates'], old_lrs)
                if cmp.get('length_new') != cmp.get('length_old') or \
                        cmp.get('first_mismatch') is not None:
                    fold_diffs.append({'fold': f, 'field': 'learning_rates',
                                       'source': 'old_log', **cmp})

        # 3) 新构建器 vs 旧构建器（同 source 重算）
        if old_bundle_plan is not None:
            for field in ('turns_total_A', 'valid_turns_A', 'skipped_turns_A',
                          'groups', 'negatives'):
                nv = new_plan['counts'][field]
                ov = old_bundle_plan['counts'][field]
                if int(nv) != int(ov):
                    fold_diffs.append({'fold': f, 'field': field,
                                       'source': 'old_bundle_recomputed',
                                       'new': int(nv), 'old': int(ov), 'kind': 'mismatch'})
            if new_plan['order_hash'] != old_bundle_plan['order_hash']:
                fold_diffs.append({'fold': f, 'field': 'order_hash',
                                   'source': 'old_bundle_recomputed',
                                   'new': new_plan['order_hash'],
                                   'old': old_bundle_plan['order_hash'],
                                   'kind': 'mismatch'})
            if old_bundle_plan['counts']['a_label_digest'] != new_plan['a_label_digest']:
                fold_diffs.append({'fold': f, 'field': 'a_label_digest',
                                   'source': 'old_bundle_recomputed',
                                   'new': new_plan['a_label_digest'],
                                   'old': old_bundle_plan['counts']['a_label_digest'],
                                   'kind': 'mismatch'})

        # 4) 锚点核对：配置给出的五折锚点优先；无配置时退回计划 §5.3 常量。
        anchors = {}
        if f in cfg_anchor_map:
            anchors['config'] = cfg_anchor_map[f]
        elif f in PLAN_ANCHORS:
            anchors['plan'] = PLAN_ANCHORS[f]
        anchor_checks = []
        for source_name, anchor in anchors.items():
            checks = {
                'turns': new_plan['counts']['turns_total_A'],
                'valid': new_plan['counts']['valid_turns_A'],
                'groups': new_plan['counts']['groups'],
                'negs': new_plan['counts']['negatives'],
                'steps': new_plan['steps'],
                'warmup': new_plan['warmup_steps'],
                'order_hash_prefix': new_plan['order_hash'][:12],
            }
            for akey, aval in anchor.items():
                if akey in ('fold', 'turns', 'valid', 'groups', 'negs', 'steps', 'warmup'):
                    continue
                if akey == 'order_hash_prefix':
                    got = checks['order_hash_prefix']
                    ok = str(got) == str(aval)
                    anchor_checks.append({'source': source_name, 'field': akey,
                                          'new': got, 'anchor': aval, 'ok': ok})
                    if not ok:
                        fold_diffs.append({'fold': f, 'field': f'{source_name}.{akey}',
                                           'source': f'{source_name}_anchor',
                                           'new': got, 'anchor': aval, 'kind': 'mismatch'})
            for akey, ckey in (('turns', 'turns'), ('valid', 'valid'),
                               ('groups', 'groups'), ('negs', 'negs'),
                               ('steps', 'steps'), ('warmup', 'warmup')):
                if akey in anchor:
                    got = checks[ckey]
                    ok = int(got) == int(anchor[akey])
                    anchor_checks.append({'source': source_name, 'field': ckey,
                                          'new': got, 'anchor': int(anchor[akey]),
                                          'ok': ok})
                    if not ok:
                        fold_diffs.append({'fold': f, 'field': f'{source_name}.{akey}',
                                           'source': f'{source_name}_anchor',
                                           'new': int(got), 'anchor': int(anchor[akey]),
                                           'kind': 'mismatch'})
        # 正/负哈希匹配结论（用于摘要，不替换差异清单）
        positive_hash_match = {
            'new': new_plan['positive_hash'],
            'old_bundle': (old_bundle_plan['counts']['positive_hash']
                           if old_bundle_plan else None),
            'old_log': (_lookup_log_value(old_log, old_meta, 'positive_hash')
                        if old_log is not None else None),
        }
        positive_hash_match['match_old_bundle'] = (
            positive_hash_match['old_bundle'] is not None and
            positive_hash_match['new'] == positive_hash_match['old_bundle'])
        negative_hash_match = {
            'new': new_plan['negative_hash'],
            'old_bundle': (old_bundle_plan['counts']['negative_hash']
                           if old_bundle_plan else None),
            'old_log': (_lookup_log_value(old_log, old_meta, 'negative_hash')
                        if old_log is not None else None),
        }
        negative_hash_match['match_old_bundle'] = (
            negative_hash_match['old_bundle'] is not None and
            negative_hash_match['new'] == negative_hash_match['old_bundle'])
        fold_result = {
            'fold': f,
            'new': {
                'counts': new_plan['counts'],
                'steps': new_plan['steps'],
                'warmup_steps': new_plan['warmup_steps'],
                'order_hash': new_plan['order_hash'],
                'turn_weights': new_plan['turn_weights'],
                'learning_rates': new_plan['learning_rates'],
                'positive_hash': new_plan['positive_hash'],
                'negative_hash': new_plan['negative_hash'],
                'samples_hash': new_plan['samples_hash'],
                'a_label_digest': new_plan['a_label_digest'],
            },
            'old_log_path': str(old_log_path),
            'old_meta_path': str(old_meta_path),
            'old_log_present': old_log is not None,
            'old_meta_present': old_meta is not None,
            'old_bundle': old_bundle_summary,
            'old_bundle_error': old_bundle_error,
            'positive_hash_match': positive_hash_match,
            'negative_hash_match': negative_hash_match,
            'anchor_checks': anchor_checks,
            'diffs': fold_diffs,
            'ok': not fold_diffs,
        }
        fold_results.append(fold_result)
        diffs.extend(fold_diffs)
    report = {
        'schema': SCHEMA_HARD_REPRO,
        'checked_utc': _utc_now(),
        'source_root': str(source_root),
        'root': str(root),
        'old_R_root': str(R_root),
        'resources_dir': str(res_dir),
        'domains': domain_list,
        'folds': fold_results,
        'all_ok': not diffs,
        'diff_count': len(diffs),
        'diffs': diffs,
        'config_anchors': {str(k): v for k, v in cfg_anchor_map.items()},
        'plan_anchors': {str(k): v for k, v in PLAN_ANCHORS.items()},
        'notes': [
            '新实现按 model_seed=42 在加载底模/LoRA 前设置种子，并复用旧训练循环/损失/微批语义。',
            '旧适配器初始化未显式设置挂载前种子；此处核对样本、正负例哈希、顺序、步数、权重与学习率表。',
            '旧日志缺少 positive_hash/negative_hash 字段时，以旧 build_fold_samples 同源重算对照并在 diffs 中标注来源。',
            '任何缺失或不等均保留在 diffs，all_ok 仅在 diffs 为空时为真。',
        ],
    }
    report_path = report_dir / 'hard_reproduction.json'
    atomic_json(report_path, report)
    report['report_path'] = str(report_path)
    return report


__all__ = [
    'SCHEMA_SAMPLES_ABLATION', 'SCHEMA_TRAIN_META_ABLATION', 'SCHEMA_TRAIN_LOG_ABLATION',
    'SCHEMA_SCORE_META_ABLATION', 'SCHEMA_MERGE_META_ABLATION', 'SCHEMA_A_LABELS',
    'SCHEMA_MANIFEST', 'SCHEMA_HARD_REPRO', 'POLICIES', 'HISTORY_VARIANTS',
    'PLAN_ANCHORS', 'sampling_key', 'sampling_seed_u64', 'sampling_rng',
    'select_turn_groups_policy', 'write_a_label_views', 'build_fold_samples_ablation',
    'train_adapter_ablation', 'score_adapter_ablation', 'merge_adapter_scores_ablation',
    'cli_main', 'verify_hard_reproduction', 'data_view_hash_ablation',
    'train_input_signature_ablation', 'hash_positive_samples',
    'hash_negative_samples', 'hash_samples',
]


if __name__ == '__main__':
    raise SystemExit(cli_main())
