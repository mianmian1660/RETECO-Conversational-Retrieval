"""百篇候选难负例微调：Hard-Example LoRA 适配器（LightOn-PW-4B，本地）。

做什么：
- 纯函数负例挖掘：每轮最多两组、每组一正三负，只用 A（本折训练部分）
  的官方标注、LightOn 原始分差与冻结 BGE 全文排名；显式非相关权重 1、
  未标注权重 0.5 并在组内归一；
- 物理分离 A/B 数据视图：训练只读取 A 的 queries/candidates/features/labels，
  断言 A/B 对话交集为零；禁止使用全局 OOF 名次或 B 标签挖负例；
- 模型训练：本地 BF16 LightOn-PW-4B，冻结底模与视觉模块，仅在语言模型各层
  MLP 的 up_proj/down_proj 挂 LoRA（r=8, alpha=16, dropout=0.05），BF16
  4096 token、关闭 thinking；保留梯度的 Yes/No 条件对数概率差打分；
- 推理打分：挂载适配器后在 eval/no_grad 下给指定查询×固定基线前 100 篇
  文档打分，按折写原子缓存，签名/文件哈希/适配器哈希全部匹配才复用；
- 全量重拟合与 Dev 打分：A=全部 Train，先核验 freeze/frozen.json 的配置与
  代码 SHA，再训练并只给 Dev 的无标签基线前 100 篇打分。

关键约束：
- 全程离线：`HF_HUB_OFFLINE=1`、`local_files_only=True`，禁止商业 API/云端缓存；
- PEFT 依赖放在独立目录 `cfg['adapter']['deps_dir']`，在 import peft 前把它
  插入 sys.path，绝不修改旧环境；
- 固定协议（LoRA 参数、lr、warmup、wd、clip、seed、单轮遍历、批量 16）不
  根据效果调整；不挑 checkpoint，只保存最终适配器；
- 标签边界、非有限值、缺域、缓存签名不符必须失败，不伪造分数。
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.joint import (REPO, atomic_json, atomic_npz, candidate_order_hash, config as load_cfg,
                          corpus, data_root, enforce_offline_env, fingerprint, fold_assignment,
                          load_folds, query_keys_hash, read_json, read_jsonl, sha256_file)
from methods import round3_prompts as r3p

try:  # 本地纯函数测试不需要 torch
    import torch
except Exception:  # pragma: no cover - 依赖环境
    torch = None

try:  # 仅在训练/推理路径使用；缺失时 GPU 测试跳过
    import peft  # type: ignore
except Exception:  # pragma: no cover - 依赖环境
    peft = None

SCHEMA_SAMPLES = 'top100-adapter-samples-v1'
SCHEMA_TRAIN_META = 'top100-adapter-train-v1'
SCHEMA_SCORE_META = 'top100-adapter-score-v1'
SCHEMA_MERGE_META = 'top100-adapter-merge-v1'
TEMPLATE = 'native'
THINKING = False
N_DOMAINS = 11

# 固定协议常量（配置缺省值；若配置显式给出则必须与之一致，禁止调参）
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
TARGET_SUFFIXES = ('up_proj', 'down_proj')
LR = 5e-5
WEIGHT_DECAY = 0.01
WARMUP_FRACTION = 0.05
GRAD_CLIP = 1.0
SEED = 42
BATCH_QUERIES = 16
EPOCHS = 1
MAX_INPUT_TOKENS = 4096
MAX_GROUPS = 2
NEG_PER_GROUP = 3
WEIGHT_EXPLICIT_NEG = 1.0
WEIGHT_UNLABELED = 0.5
DEFAULT_DEPS_DIR = '~/projects/NLP_project/.venv-round3-peft/lib/python3.10/site-packages'

_VISION_TOKENS = ('visual', 'vision', 'multi_modal', 'multimodal', 'image_newline',
                  'merger', 'projector', 'aligner', 'image_tower', 'vit')
_TARGET_LAYER_RE = re.compile(r'(?:^|\.)layers\.(\d+)\.mlp\.(up_proj|down_proj)$')


# --------------------------------------------------------------------------- 基础工具

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _code_sha() -> str | None:
    try:
        return subprocess.check_output(
            ['git', '-C', str(REPO), 'rev-parse', 'HEAD'],
            text=True, timeout=20, stderr=subprocess.DEVNULL).strip() or None
    except Exception:  # pragma: no cover - 诊断字段
        return None


def _source_sha() -> str:
    try:
        return sha256_file(Path(__file__).resolve())
    except OSError:  # pragma: no cover
        return ''


def gpu_snapshot() -> dict:
    try:
        text = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used,uuid',
             '--format=csv,noheader'], text=True, timeout=20)
    except Exception as error:  # pragma: no cover - 诊断字段
        text = f'unavailable: {error}'
    return {'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'nvidia_smi': text}


def adapter_config(cfg: Mapping[str, Any]) -> dict:
    """读取并校验固定适配器协议配置；不允许与预设不同的超参数。"""
    raw = dict(cfg.get('adapter') or {})
    lora = dict(raw.get('lora') or {})
    opt = dict(raw.get('optimizer') or raw.get('optim') or {})
    train = dict(raw.get('train') or {})
    weights = dict(raw.get('weights') or {})
    deps_raw = str(raw.get('deps_dir') or DEFAULT_DEPS_DIR)
    deps_path = Path(deps_raw).expanduser()
    if not deps_path.is_absolute():
        deps_path = REPO / deps_path
    cfg_out = {
        'deps_dir': str(deps_path),
        'template': str(raw.get('template') or TEMPLATE),
        'max_input_tokens': int(raw.get('max_input_tokens') or
                                (cfg.get('lighton') or {}).get('max_input_tokens') or
                                MAX_INPUT_TOKENS),
        'lora': {
            'r': int(lora.get('r', LORA_R)),
            'alpha': int(lora.get('lora_alpha', lora.get('alpha', LORA_ALPHA))),
            'dropout': float(lora.get('lora_dropout', lora.get('dropout', LORA_DROPOUT))),
            'target_modules': list(lora.get('target_modules', TARGET_SUFFIXES)),
        },
        'optimizer': {
            'lr': float(opt.get('lr', opt.get('learning_rate', LR))),
            'weight_decay': float(opt.get('weight_decay', WEIGHT_DECAY)),
            'warmup_fraction': float(opt.get('warmup_fraction', WARMUP_FRACTION)),
            'grad_clip': float(opt.get('grad_clip', opt.get('grad_clip_norm', GRAD_CLIP))),
        },
        'train': {
            'seed': int(train.get('seed', raw.get('seed', SEED))),
            'epochs': int(train.get('epochs', raw.get('epochs', EPOCHS))),
            'batch_queries': int(train.get('batch_queries', raw.get('queries_per_update',
                                                                     BATCH_QUERIES))),
            'max_groups': int(raw.get('max_groups', raw.get('max_groups_per_turn',
                                                             MAX_GROUPS))),
            'negatives_per_group': int(raw.get('negatives_per_group', NEG_PER_GROUP)),
        },
        'weights': {
            'explicit_non_relevant': float(weights.get(
                'explicit_non_relevant', raw.get('explicit_negative_weight',
                                                 WEIGHT_EXPLICIT_NEG))),
            'unlabeled': float(weights.get(
                'unlabeled', raw.get('weak_negative_weight', WEIGHT_UNLABELED))),
        },
        'score_batch_size': int(raw.get('score_batch_size', 8)),
        'train_micro_batch': int(raw.get('train_micro_batch', 2)),
    }
    # 固定协议不可改；任何偏差直接失败，避免隐式调参。
    expected = {
        ('template',): TEMPLATE,
        ('max_input_tokens',): MAX_INPUT_TOKENS,
        ('lora', 'r'): LORA_R,
        ('lora', 'alpha'): LORA_ALPHA,
        ('lora', 'dropout'): LORA_DROPOUT,
        ('lora', 'target_modules'): list(TARGET_SUFFIXES),
        ('optimizer', 'lr'): LR,
        ('optimizer', 'weight_decay'): WEIGHT_DECAY,
        ('optimizer', 'warmup_fraction'): WARMUP_FRACTION,
        ('optimizer', 'grad_clip'): GRAD_CLIP,
        ('train', 'seed'): SEED,
        ('train', 'epochs'): EPOCHS,
        ('train', 'batch_queries'): BATCH_QUERIES,
        ('train', 'max_groups'): MAX_GROUPS,
        ('train', 'negatives_per_group'): NEG_PER_GROUP,
        ('weights', 'explicit_non_relevant'): WEIGHT_EXPLICIT_NEG,
        ('weights', 'unlabeled'): WEIGHT_UNLABELED,
    }
    for path, want in expected.items():
        got: Any = cfg_out
        for key in path:
            got = got[key]
        if got != want:
            raise ValueError(f'适配器配置偏离固定协议 {path}: {got!r} != {want!r}')
    if cfg_out['score_batch_size'] <= 0 or cfg_out['train_micro_batch'] <= 0:
        raise ValueError('score_batch_size 与 train_micro_batch 必须为正')
    return cfg_out


def config_hashes(cfg: Mapping[str, Any]) -> dict:
    """规范化配置哈希；若字典带配置路径则另记原始文件 SHA。"""
    out = {'config_sha': fingerprint(cfg)}
    path = cfg.get('_config_path') or cfg.get('config_path')
    if path:
        p = Path(str(path))
        if p.is_file():
            out['config_file_sha256'] = sha256_file(p)
    return out


def normalize_doc_text(text: Any) -> str:
    """文档全文规范化：Unicode NFKC + 折叠连续空白为单空格 + 小写。

    用于排除与任一正例全文完全相同的候选文档（视为同一文档的不同编号）。
    非字符串按空串处理；首尾空白也一并折叠去除。
    """
    if not isinstance(text, str):
        return ''
    return ' '.join(unicodedata.normalize('NFKC', text).split()).lower()


def lighton_ranks(raw_diff: Sequence[float] | np.ndarray) -> np.ndarray:
    """原 LightOn 名次：raw_diff 稳定降序得 1..K；同分按固定候选序（下标小在前）。"""
    raw = np.asarray(raw_diff, dtype=np.float64)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError(f'raw_diff 必须是非空一维，收到 {raw.shape}')
    if not np.isfinite(raw).all():
        raise ValueError('raw_diff 包含非有限值')
    order = np.argsort(-raw, kind='stable')
    ranks = np.empty(raw.size, dtype=np.int64)
    ranks[order] = np.arange(1, raw.size + 1, dtype=np.int64)
    return ranks


def _normalize_qrels(qrels: Mapping[str, Any] | None,
                     rel: Sequence[Any] | None, doc_ids: Sequence[str],
                     k: int) -> list[int | None]:
    """返回每个候选的显式相关度：>0 相关、0 显式非相关、None 未标注。"""
    out: list[int | None] = []
    for j, doc in enumerate(doc_ids):
        value: Any = None
        if rel is not None:
            value = rel[j]
        elif qrels is not None:
            value = qrels.get(str(doc))
        if value is None or value == '':
            out.append(None)
            continue
        if isinstance(value, bool):
            value = int(value)
        try:
            number = int(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f'相关度值非法: {value!r}') from error
        out.append(number if number >= 0 else None)
    return out


# --------------------------------------------------------------------------- 负例挖掘（纯函数）

def _validate_vector(name: str, values: Any, k: int) -> np.ndarray:
    arr = np.asarray(values)
    if arr.shape != (k,):
        raise ValueError(f'{name} 长度 {arr.shape} != 候选数 {k}')
    return arr.astype(np.float64)


def select_turn_groups(query_row: Mapping[str, Any], doc_ids: Sequence[str],
                       y_pool: Sequence[Any], R: int | None, H: int | None,
                       raw_diff: Sequence[float], full_best_chunk: Sequence[Any] | None,
                       bge_full_rank: Sequence[Any] | None,
                       doc_texts: Mapping[str, str] | None = None,
                       qrels: Mapping[str, Any] | None = None,
                       rel: Sequence[Any] | None = None,
                       *, max_groups: int = MAX_GROUPS,
                       negatives_per_group: int = NEG_PER_GROUP,
                       weight_explicit: float = WEIGHT_EXPLICIT_NEG,
                       weight_unlabeled: float = WEIGHT_UNLABELED) -> dict:
    """单轮负例组选择（纯函数，仅依赖传入的 A 轮数据）。

    返回 {'groups': [...], 'skipped': bool, 'skip_reason': str|None, ...}。
    正例只取池内 y_pool>0；第 1 组选原 LightOn 名次最靠后（rank 最大）正例，
    第 2 组选名次最靠前的另一正例。负例按以下顺序各取 1 个（组内去重）：
      1) 原 LightOn 最高分剩余非正例（lighton_top）；
      2) BGE 全文排名最靠前剩余非正例，缺失则按 LightOn 顺序补（bge_full/bge_fallback）；
      3) 原 LightOn 第 11–30 名内分数最高剩余非正例，否则按 LightOn 顺序补
         （lighton_11_30/lighton_fallback）。
    排除与任一池内正例规范化全文相同的文档；不足 3 个不同负例整轮跳过。
    显式非相关(rel==0)原始权重 1，未标注(不在 qrels 或 rel<0)原始权重 0.5，
    组内对负例权重归一化；正例固定权重 1。跨组可复用负例。
    """
    doc_list = [str(d) for d in doc_ids]
    k = len(doc_list)
    if k == 0:
        raise ValueError('候选列表为空')
    if len(set(doc_list)) != k:
        raise ValueError('候选 doc_id 重复')
    if full_best_chunk is not None:
        chunks = _validate_vector('full_best_chunk', full_best_chunk, k)
    else:
        chunks = None
    raw = _validate_vector('raw_diff', raw_diff, k)
    if not np.isfinite(raw).all():
        raise ValueError('raw_diff 含非有限值')
    ranks_lighton = lighton_ranks(raw)
    y_arr = np.asarray(y_pool)
    if y_arr.shape != (k,):
        raise ValueError(f'y_pool 长度 {y_arr.shape} != 候选数 {k}')
    if y_arr.dtype == bool:
        positives_mask = y_arr
    else:
        if not np.isfinite(y_arr.astype(np.float64)).all():
            raise ValueError('y_pool 含非有限值')
        positives_mask = y_arr > 0
    rels = _normalize_qrels(qrels, rel, doc_list, k)
    # 校验池内二值标签与显式 qrels 一致（qrels 明确为 0 但同时 y>0 属数据错误）
    for j in range(k):
        if positives_mask[j] and rels[j] is not None and rels[j] == 0:
            raise ValueError(f'{doc_list[j]}: y>0 但显式 qrels rel==0')
        if rels[j] is not None and rels[j] > 0 and not positives_mask[j]:
            raise ValueError(f'{doc_list[j]}: 显式 qrels rel>0 但 y_pool==0')
    positives = [int(j) for j in np.flatnonzero(positives_mask)]
    pos_count = len(positives)
    h_val = int(H) if H is not None else pos_count
    r_val = int(R) if R is not None else None
    missed_recall = bool(r_val is not None and r_val > 0 and h_val == 0)

    bge: list[float] = []
    if bge_full_rank is not None:
        arr = np.asarray(bge_full_rank, dtype=np.float64)
        if arr.shape != (k,):
            raise ValueError(f'bge_full_rank 长度 {arr.shape} != 候选数 {k}')
        bge = arr.tolist()
    else:
        bge = [float('nan')] * k

    base_info = {
        'topic': str(query_row.get('topic', '')),
        'domain': str(query_row.get('domain', '')),
        'conversation': str(query_row.get('conversation', '')),
        'turn': int(query_row.get('turn', 0)),
        'R': r_val,
        'H': h_val,
        'missed_recall': missed_recall,
        'n_positives_pool': pos_count,
        'n_candidates': k,
        'doc_ids': doc_list,
    }
    if pos_count == 0:
        return {**base_info, 'groups': [], 'skipped': True,
                'skip_reason': 'no_positive', 'skip_detail': {'positives': 0},
                'stats': {'negative_sources': {}, 'cross_group_reuse': 0,
                          'negative_occurrences': 0, 'eligible_negatives': 0,
                          'groups': 0}}

    # 同一性排除：任一正例的规范化全文集合
    texts = doc_texts or {}
    norm_texts: list[str | None] = []
    for doc in doc_list:
        text = texts.get(doc)
        norm_texts.append(normalize_doc_text(text) if isinstance(text, str) else None)
    positive_norm = {norm_texts[j] for j in positives if norm_texts[j] is not None}
    excluded_identity = set()
    eligible: list[int] = []
    positive_set = set(positives)
    for j in range(k):
        if j in positive_set:
            continue
        nt = norm_texts[j]
        if nt is not None and nt in positive_norm:
            excluded_identity.add(j)
            continue
        eligible.append(j)

    # 正例顺序：第 1 组原 LightOn 名次最靠后（rank 最大），第 2 组最靠前（rank 最小）
    ordered_pos = sorted(positives, key=lambda j: (-int(ranks_lighton[j]), j))
    chosen_positives: list[int] = []
    if ordered_pos:
        chosen_positives.append(ordered_pos[0])
    if len(ordered_pos) >= 2 and max_groups >= 2:
        rest = [j for j in ordered_pos if j != ordered_pos[0]]
        chosen_positives.append(min(rest, key=lambda j: (int(ranks_lighton[j]), j)))
    chosen_positives = chosen_positives[:max_groups]

    if len(eligible) < negatives_per_group:
        return {**base_info, 'groups': [], 'skipped': True,
                'skip_reason': 'insufficient_negatives',
                'skip_detail': {'available_negatives': len(eligible),
                                'excluded_identity': len(excluded_identity),
                                'positives': pos_count},
                'stats': {'negative_sources': {}, 'cross_group_reuse': 0,
                          'negative_occurrences': 0,
                          'eligible_negatives': len(eligible), 'groups': 0}}

    def _pick_lighton_top(remaining: set[int]) -> tuple[int, str]:
        j = min(remaining, key=lambda x: (int(ranks_lighton[x]), x))
        return j, 'lighton_top'

    def _pick_bge_top(remaining: set[int]) -> tuple[int, str]:
        valid = [x for x in remaining if math.isfinite(bge[x]) and bge[x] > 0]
        if valid:
            j = min(valid, key=lambda x: (bge[x], x))
            return j, 'bge_full'
        # BGE 缺失或候选不足：按原 LightOn 顺序补
        j = min(remaining, key=lambda x: (int(ranks_lighton[x]), x))
        return j, 'bge_fallback'

    def _pick_lighton_11_30(remaining: set[int]) -> tuple[int, str]:
        band = [x for x in remaining if 11 <= int(ranks_lighton[x]) <= 30]
        if band:
            j = min(band, key=lambda x: (int(ranks_lighton[x]), x))
            return j, 'lighton_11_30'
        j = min(remaining, key=lambda x: (int(ranks_lighton[x]), x))
        return j, 'lighton_fallback'

    groups: list[dict] = []
    source_counts: dict[str, int] = {}
    negative_occurrences = 0
    cross_group_reuse = 0
    seen_negative_docs: set[int] = set()
    for group_index, pos_idx in enumerate(chosen_positives):
        remaining = set(eligible)
        negs: list[dict] = []
        programs = [_pick_lighton_top, _pick_bge_top, _pick_lighton_11_30]
        for picker in programs[:negatives_per_group]:
            if not remaining:
                break
            neg_idx, source = picker(remaining)
            remaining.discard(neg_idx)
            if neg_idx in seen_negative_docs:
                cross_group_reuse += 1
            raw_rel = rels[neg_idx]
            explicit = raw_rel is not None and raw_rel == 0
            raw_weight = weight_explicit if explicit else weight_unlabeled
            negs.append({
                'candidate_index': int(neg_idx),
                'doc_id': doc_list[neg_idx],
                'lighton_rank': int(ranks_lighton[neg_idx]),
                'bge_full_rank': (bge[neg_idx] if math.isfinite(bge[neg_idx]) else None),
                'best_chunk': (int(chunks[neg_idx]) if chunks is not None else None),
                'source': source,
                'explicit_non_relevant': bool(explicit),
                'rel': raw_rel,
                'raw_weight': float(raw_weight),
            })
            source_counts[source] = source_counts.get(source, 0) + 1
            negative_occurrences += 1
        if len(negs) < negatives_per_group:
            # 理论上 eligible 已校验，保险起见整轮跳过
            return {**base_info, 'groups': [], 'skipped': True,
                    'skip_reason': 'insufficient_negatives',
                    'skip_detail': {'available_negatives': len(eligible),
                                    'positives': pos_count},
                    'stats': {'negative_sources': {}, 'cross_group_reuse': 0,
                              'negative_occurrences': 0,
                              'eligible_negatives': len(eligible), 'groups': 0}}
        weight_sum = sum(n['raw_weight'] for n in negs)
        if weight_sum <= 0:
            raise RuntimeError('负例权重和必须为正')
        for neg in negs:
            neg['weight'] = float(neg['raw_weight'] / weight_sum)
            seen_negative_docs.add(int(neg['candidate_index']))
        groups.append({
            'group_index': int(group_index),
            'positive': {
                'candidate_index': int(pos_idx),
                'doc_id': doc_list[pos_idx],
                'lighton_rank': int(ranks_lighton[pos_idx]),
                'bge_full_rank': (bge[pos_idx] if math.isfinite(bge[pos_idx]) else None),
                'best_chunk': (int(chunks[pos_idx]) if chunks is not None else None),
                'rel': rels[pos_idx],
                'weight': 1.0,
            },
            'negatives': negs,
            'weight_sum': float(weight_sum),
        })
    return {
        **base_info,
        'groups': groups,
        'skipped': False,
        'skip_reason': None,
        'skip_detail': {},
        'stats': {
            'negative_sources': source_counts,
            'cross_group_reuse': int(cross_group_reuse),
            'negative_occurrences': int(negative_occurrences),
            'eligible_negatives': len(eligible),
            'excluded_identity': len(excluded_identity),
            'groups': len(groups),
        },
    }


# --------------------------------------------------------------------------- A 视图数据加载

def _text_sha(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _cfg_domains(cfg: Mapping[str, Any], domains: Sequence[str] | None) -> list[str]:
    all_domains = [str(d) for d in cfg.get('domains', [])]
    if not all_domains:
        raise ValueError('配置缺少 domains')
    if domains is None:
        return all_domains
    out = [str(d) for d in domains]
    unknown = [d for d in out if d not in all_domains]
    if unknown:
        raise ValueError(f'未知领域: {unknown}')
    if len(set(out)) != len(out):
        raise ValueError(f'domains 重复: {out}')
    return out


def _load_queries_table(source_root: Path, split: str, domain: str) -> list[dict]:
    """读取 shared/<split>/<domain>/queries.json；只保留白名单字段。"""
    path = source_root / 'shared' / split / domain / 'queries.json'
    if not path.is_file():
        raise FileNotFoundError(f'缺少查询表: {path}')
    rows = read_json(path)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f'查询表为空或格式错误: {path}')
    out, seen_topics, seen_keys = [], set(), set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f'查询表行不是对象: {path}')
        for field in ('split', 'domain', 'conversation', 'turn', 'topic', 'query'):
            if field not in row:
                raise ValueError(f'查询表缺字段 {field}: {path}')
        if str(row['split']) != split or str(row['domain']) != domain:
            raise ValueError(f'查询表 split/domain 与路径不一致: {path}')
        topic = str(row['topic'])
        conv = str(row['conversation'])
        turn = int(row['turn'])
        if topic in seen_topics or (conv, turn) in seen_keys:
            raise ValueError(f'查询主键重复: {domain}/{split}/{topic}')
        seen_topics.add(topic)
        seen_keys.add((conv, turn))
        out.append({
            'split': split, 'domain': domain, 'conversation': conv, 'turn': turn,
            'topic': topic, 'depth': int(row.get('depth', 0)),
            'query': str(row.get('query', '')),
            'history': str(row.get('history', '') or ''),
        })
    return out


def _load_candidates_domain(source_root: Path, split: str, domain: str,
                            queries: Sequence[Mapping[str, Any]],
                            pool_size: int) -> tuple[list[list[dict]], list[list[str]]]:
    """按 queries 顺序读取 candidates.jsonl，并按 merged_rank 还原 1..pool_size。"""
    path = source_root / 'shared' / split / domain / 'candidates.jsonl'
    if not path.is_file():
        raise FileNotFoundError(f'缺少候选表: {path}')
    topic_to_index = {str(q['topic']): i for i, q in enumerate(queries)}
    buckets: list[list[dict]] = [[] for _ in queries]
    for line_no, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        topic = str(item.get('topic', ''))
        if topic not in topic_to_index:
            raise ValueError(f'{path}:{line_no} 未知 topic: {topic!r}')
        qi = topic_to_index[topic]
        q = queries[qi]
        for field, expected in (('split', split), ('domain', domain),
                                ('conversation', q['conversation']), ('turn', q['turn'])):
            if field in item and str(item[field]) != str(expected):
                raise ValueError(f'{path}:{line_no} {field} 与查询表不一致')
        buckets[qi].append(dict(item))
    cands_per_turn: list[list[dict]] = []
    docs_per_turn: list[list[str]] = []
    for qi, q in enumerate(queries):
        bucket = buckets[qi]
        if len(bucket) != pool_size:
            raise ValueError(f'{domain}/{split}/{q["topic"]}: 候选数 {len(bucket)} != {pool_size}')
        ranked = sorted(bucket, key=lambda r: int(r.get('merged_rank', -1)))
        ranks = [int(r.get('merged_rank', -1)) for r in ranked]
        if ranks != list(range(1, pool_size + 1)):
            raise ValueError(f'{domain}/{split}/{q["topic"]}: merged_rank 不是 1..{pool_size}')
        docs = [str(r.get('doc_id', '')) for r in ranked]
        if any(not d for d in docs) or len(set(docs)) != pool_size:
            raise ValueError(f'{domain}/{split}/{q["topic"]}: doc_id 缺失或重复')
        cands_per_turn.append(ranked)
        docs_per_turn.append(docs)
    return cands_per_turn, docs_per_turn


def _align_topics(data: Mapping[str, Any], queries: Sequence[Mapping[str, Any]],
                  what: str) -> list[int]:
    """按 topic 把文件行映射到 queries 顺序，返回 queries 行对应的文件行下标。"""
    if 'topics' not in data:
        return list(range(len(queries)))
    stored = [str(t) for t in np.asarray(data['topics']).tolist()]
    if stored == [str(q['topic']) for q in queries]:
        return list(range(len(queries)))
    if len(stored) != len(set(stored)) or set(stored) != {str(q['topic']) for q in queries}:
        raise ValueError(f'{what}: topics 集合与查询表不一致')
    mapping = {t: i for i, t in enumerate(stored)}
    return [mapping[str(q['topic'])] for q in queries]


def _load_features_lighton(source_root: Path, split: str, domain: str,
                           queries: Sequence[Mapping[str, Any]], pool_size: int,
                           docs_per_turn: Sequence[Sequence[str]]) -> dict:
    path = source_root / 'shared' / split / domain / 'features_lighton.npz'
    if not path.is_file():
        raise FileNotFoundError(f'缺少 features_lighton: {path}')
    with np.load(path, allow_pickle=False) as data:
        if 'raw_diff' not in data.files:
            raise ValueError(f'{path}: 缺少 raw_diff')
        order = _align_topics({k: data[k] for k in data.files if k == 'topics'}, queries, str(path))
        raw = np.asarray(data['raw_diff'], dtype=np.float64)[order]
        best_chunk = (np.asarray(data['best_chunk'])[order]
                      if 'best_chunk' in data.files else None)
    n = len(queries)
    if raw.shape != (n, pool_size):
        raise ValueError(f'{path}: raw_diff 形状 {raw.shape} != {(n, pool_size)}')
    if not np.isfinite(raw).all():
        raise ValueError(f'{path}: raw_diff 含非有限值')
    if best_chunk is not None:
        best_chunk = best_chunk.astype(np.int64)
        if best_chunk.shape != (n, pool_size):
            raise ValueError(f'{path}: best_chunk 形状错误')
    return {'raw_diff': raw, 'best_chunk': best_chunk, 'path': str(path)}


def _load_bge_arrays(source_root: Path, split: str, domain: str,
                     queries: Sequence[Mapping[str, Any]], pool_size: int,
                     cands_per_turn: Sequence[Sequence[Mapping[str, Any]]],
                     docs_per_turn: Sequence[Sequence[str]]) -> dict:
    """返回 full_best_chunk、bge_rank、text_sha（可能为 None）及来源。"""
    n = len(queries)
    path = source_root / 'shared' / split / domain / 'bge_candidate_scores.npz'
    meta_path = path.with_suffix('.meta.json')
    full_chunk = np.full((n, pool_size), -1, dtype=np.int64)
    bge_rank = np.full((n, pool_size), np.nan, dtype=np.float64)
    text_sha: list[list[str]] | None = None
    source = 'candidates'
    if path.is_file():
        if meta_path.is_file():
            meta = read_json(meta_path)
            if 'scores_sha256' in meta and meta['scores_sha256'] != sha256_file(path):
                raise ValueError(f'{path}: 缓存文件哈希与 meta 不一致')
        with np.load(path, allow_pickle=False) as data:
            order = _align_topics({k: data[k] for k in data.files if k == 'topics'},
                                  queries, str(path))
            if 'full_best_chunk' not in data.files or 'full_rank' not in data.files:
                raise ValueError(f'{path}: 缺少 full_best_chunk/full_rank')
            full_chunk = np.asarray(data['full_best_chunk'], dtype=np.int64)[order]
            bge_rank = np.asarray(data['full_rank'], dtype=np.float64)[order]
            if 'text_sha' in data.files:
                raw_sha = np.asarray(data['text_sha'])[order]
                text_sha = [[str(raw_sha[i, j]) for j in range(pool_size)] for i in range(n)]
        source = 'bge_candidate_scores'
        if full_chunk.shape != (n, pool_size) or bge_rank.shape != (n, pool_size):
            raise ValueError(f'{path}: full_best_chunk/full_rank 形状错误')
        # 若 bge_candidate_scores 未写 text_sha（空格），用 candidates 的回写字段补齐
        for i, cands in enumerate(cands_per_turn):
            for j, cand in enumerate(cands):
                cand_sha = cand.get('bge_text_sha')
                current = text_sha[i][j] if text_sha is not None else ''
                if cand_sha:
                    if not current:
                        if text_sha is None:
                            text_sha = [['' for _ in range(pool_size)] for _ in range(n)]
                        text_sha[i][j] = str(cand_sha)
                    elif text_sha is not None and str(current) != str(cand_sha):
                        raise ValueError(f'{domain}/{split}/{docs_per_turn[i][j]}: '
                                         f'bge_candidate_scores 与 candidates 的 text_sha 不一致')
    else:
        # 回退到 candidates.jsonl 内字段
        full_chunk = np.full((n, pool_size), -1, dtype=np.int64)
        for i, cands in enumerate(cands_per_turn):
            for j, cand in enumerate(cands):
                raw_chunk = cand.get('bge_best_chunk', cand.get('best_chunk'))
                if raw_chunk is None:
                    raise ValueError(f'{domain}/{split}/{queries[i]["topic"]}/'
                                     f'{docs_per_turn[i][j]}: 缺 bge_best_chunk')
                full_chunk[i, j] = int(raw_chunk)
                raw_rank = cand.get('bge_rank')
                if raw_rank is not None and raw_rank != '':
                    bge_rank[i, j] = float(raw_rank)
                sha = cand.get('bge_text_sha')
                if sha is not None:
                    if text_sha is None:
                        text_sha = [['' for _ in range(pool_size)] for _ in range(n)]
                    text_sha[i][j] = str(sha)
    # 与 candidates 表核对（两者同时存在时必须一致）
    for i, cands in enumerate(cands_per_turn):
        for j, cand in enumerate(cands):
            c_chunk = cand.get('bge_best_chunk', cand.get('best_chunk'))
            if c_chunk is not None and int(c_chunk) != int(full_chunk[i, j]):
                raise ValueError(f'{domain}/{split}/{docs_per_turn[i][j]}: '
                                 f'candidates 与 bge_candidate_scores 的 best_chunk 不一致')
            c_rank = cand.get('bge_rank')
            if c_rank is not None and c_rank != '' and math.isfinite(bge_rank[i, j]):
                if int(c_rank) != int(bge_rank[i, j]):
                    raise ValueError(f'{domain}/{split}/{docs_per_turn[i][j]}: '
                                     f'candidates 与 bge_candidate_scores 的 bge_rank 不一致')
    if np.any(full_chunk < 0):
        raise ValueError(f'{domain}/{split}: full_best_chunk 缺失')
    return {'full_best_chunk': full_chunk, 'bge_rank': bge_rank,
            'text_sha': text_sha, 'source': source}


def _load_labels_domain(source_root: Path, domain: str,
                        queries: Sequence[Mapping[str, Any]], pool_size: int) -> dict:
    path = source_root / 'labels/train' / f'{domain}.npz'
    if not path.is_file():
        raise FileNotFoundError(f'缺少 Train 标签: {path}')
    with np.load(path, allow_pickle=True) as data:
        for key in ('y', 'R', 'H'):
            if key not in data.files:
                raise ValueError(f'{path}: 缺少 {key}')
        if 'topics' in data.files:
            stored = [str(t) for t in data['topics'].tolist()]
            if stored != [str(q['topic']) for q in queries]:
                if len(stored) != len(set(stored)) or \
                        set(stored) != {str(q['topic']) for q in queries}:
                    raise ValueError(f'{path}: topics 与查询表不一致')
                mapping = {t: i for i, t in enumerate(stored)}
                order = np.asarray([mapping[str(q['topic'])] for q in queries], dtype=np.int64)
            else:
                order = np.arange(len(queries), dtype=np.int64)
        else:
            order = np.arange(len(queries), dtype=np.int64)
        y = np.asarray(data['y'], dtype=np.uint8)[order]
        R = np.asarray(data['R'], dtype=np.int32)[order]
        H = np.asarray(data['H'], dtype=np.int32)[order]
    n = len(queries)
    if y.shape != (n, pool_size) or R.shape != (n,) or H.shape != (n,):
        raise ValueError(f'{path}: 标签形状错误 {y.shape}/{R.shape}/{H.shape}')
    if not np.array_equal(H, y.sum(axis=1).astype(np.int32)):
        raise ValueError(f'{path}: H 与 y.sum 不一致')
    return {'y': y, 'R': R, 'H': H, 'path': str(path)}


def _load_qrels_for_topics(domain: str, split: str, cfg: Mapping[str, Any],
                           topics: set[str]) -> dict[str, dict[str, int]]:
    """只保留指定 A topics 的显式 qrels；未出现文档视为未标注。"""
    path = data_root(cfg) / domain / f'qrels_{split}.txt'
    if not path.is_file():
        raise FileNotFoundError(f'缺少官方 qrels: {path}')
    out: dict[str, dict[str, int]] = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) < 4:
            raise ValueError(f'{path}: qrels 行格式错误: {line!r}')
        topic, _, doc, rel = parts[0], parts[1], parts[2], parts[3]
        if topic not in topics:
            continue
        out.setdefault(topic, {})[str(doc)] = int(rel)
    return out


def _load_corpus_and_resolver(source_root: Path, domain: str, cfg: Mapping[str, Any]):
    """加载本域语料（全文用于同一性排除）与 BGE 最佳块原文回取器。"""
    from methods import joint_lighton as jl
    ids, texts = corpus(domain, dict(cfg))
    reader = jl.BgeIndexReader(source_root / 'indexes/bge' / domain)
    if list(reader.ids) != [str(x) for x in ids]:
        raise ValueError(f'{domain}: BGE 索引文档顺序与官方语料不一致')
    resolver = jl.ChunkTextResolver(
        reader, ids, texts, tokenizer_getter=lambda: jl.load_bge_tokenizer(dict(cfg)))
    return ids, texts, resolver


# --------------------------------------------------------------------------- 样本构建与哈希

def _resolve_passage(resolver, doc_id: str, best_chunk: int,
                     supplied_sha: str | None) -> dict:
    passage, source = resolver.resolve(doc_id, int(best_chunk))
    sha = _text_sha(passage)
    if supplied_sha:
        if str(supplied_sha) != sha:
            raise ValueError(f'{doc_id}: 候选 bge_text_sha 与回取片段原文哈希不一致')
    return {'passage': passage, 'text_sha': sha, 'extraction': source,
            'best_chunk': int(best_chunk)}


def _empty_domain_stats() -> dict:
    return {
        'turns_total_A': 0, 'valid_turns_A': 0, 'skipped_turns_A': 0,
        'skip_reasons': {}, 'skipped_examples': [],
        'missed_recall_turns': 0, 'turns_with_positive': 0,
        'turns_with_R_positive': 0, 'sum_R': 0, 'sum_H': 0,
        'positive_coverage_turns': 0.0, 'positive_coverage_pool_ratio': 0.0,
        'groups': 0, 'positives_selected': 0, 'negative_occurrences': 0,
        'negative_sources': {}, 'cross_group_reuse': 0,
        'cross_group_reuse_rate': 0.0, 'negative_repeat_rate': 0.0,
        'eligible_negatives': 0, 'excluded_identity': 0,
    }


def _a_label_digest_update(digest, topic: str, y_row: np.ndarray, r: int, h: int,
                           rels: Sequence[int | None], docs: Sequence[str]) -> None:
    digest.update(topic.encode('utf-8'))
    digest.update(b'\x00')
    digest.update(np.ascontiguousarray(y_row, dtype=np.uint8).tobytes())
    digest.update(np.asarray([int(r), int(h)], dtype=np.int64).tobytes())
    rel_arr = np.asarray([-1 if x is None else int(x) for x in rels], dtype=np.int16)
    digest.update(rel_arr.tobytes())
    digest.update(('\x1f'.join(docs)).encode('utf-8'))


def _canonical_view(bundle: Mapping[str, Any]) -> dict:
    samples = sorted(bundle.get('samples', []), key=lambda s: (
        str(s.get('domain')), str(s.get('conversation')), int(s.get('turn', 0)),
        str(s.get('topic'))))
    canonical = []
    for s in samples:
        groups = []
        for g in s.get('groups', []):
            pos = g.get('positive', {})
            negs = []
            for n in g.get('negatives', []):
                negs.append({
                    'doc_id': str(n.get('doc_id')), 'candidate_index': int(n.get('candidate_index')),
                    'source': str(n.get('source')), 'weight': float(n.get('weight')),
                    'raw_weight': float(n.get('raw_weight')),
                    'explicit_non_relevant': bool(n.get('explicit_non_relevant')),
                    'lighton_rank': int(n.get('lighton_rank')),
                    'text_sha': str(n.get('text_sha')),
                })
            groups.append({
                'group_index': int(g.get('group_index')),
                'positive': {
                    'doc_id': str(pos.get('doc_id')),
                    'candidate_index': int(pos.get('candidate_index')),
                    'lighton_rank': int(pos.get('lighton_rank')),
                    'text_sha': str(pos.get('text_sha')),
                    'rel': pos.get('rel'),
                },
                'negatives': negs,
            })
        canonical.append({
            'topic': str(s.get('topic')), 'domain': str(s.get('domain')),
            'conversation': str(s.get('conversation')), 'turn': int(s.get('turn', 0)),
            'query_sha': _text_sha(str(s.get('query', ''))),
            'history_sha': _text_sha(str(s.get('history', ''))),
            'R': s.get('R'), 'H': s.get('H'),
            'n_positives_pool': int(s.get('n_positives_pool', 0)),
            'groups': groups,
        })
    return {
        'schema': SCHEMA_SAMPLES,
        'fold': bundle.get('fold'),
        'domains': list(bundle.get('domains', [])),
        'a_label_digest': bundle.get('a_label_digest'),
        'a_conversation_set_hash': bundle.get('a_conversation_set_hash'),
        'a_turn_keys_hash': bundle.get('a_turn_keys_hash'),
        'samples': canonical,
    }


def data_view_hash(bundle: Mapping[str, Any], cfg: Mapping[str, Any] | None = None) -> str:
    """A 数据视图哈希（等价于输入签名的一部分）；仅依赖 A 样本、标签摘要与对话集合。

    传入 build_fold_samples 的返回字典（或只含 samples/fold/domains 的字典）。
    不包含 B 标签或路径/时间，固定 A 下改变 B 标签不会改变此哈希。
    """
    if not isinstance(bundle, Mapping):
        raise TypeError('data_view_hash 需要 build_fold_samples 返回的字典')
    return fingerprint(_canonical_view(bundle))


def train_input_signature(bundle: Mapping[str, Any], cfg: Mapping[str, Any],
                          model_info: Mapping[str, Any] | None = None,
                          adapter_cfg: Mapping[str, Any] | None = None) -> str:
    """训练输入签名：A 视图 + 模型/模板/截断/配置/代码/适配器协议。"""
    acfg = dict(adapter_cfg or adapter_config(cfg))
    if model_info is None:
        from methods import joint_lighton as jl
        model_info = jl.model_identity(dict(cfg))
    return fingerprint({
        'schema': SCHEMA_TRAIN_META,
        'data_view_hash': data_view_hash(bundle),
        'a_label_digest': bundle.get('a_label_digest'),
        'a_conversation_set_hash': bundle.get('a_conversation_set_hash'),
        'a_turn_keys_hash': bundle.get('a_turn_keys_hash'),
        'fold': bundle.get('fold'),
        'model_key': model_info.get('key'),
        'model_repo': model_info.get('repo'),
        'model_revision': model_info.get('revision'),
        'model_sha': model_info.get('model_sha'),
        'template': acfg['template'],
        'prompt_sha': r3p.prompt_sha(acfg['template']),
        'prompt_version': r3p.PROMPT_VERSION,
        'thinking': THINKING,
        'max_input_tokens': acfg['max_input_tokens'],
        'adapter_cfg': acfg,
        'config_sha': config_hashes(cfg)['config_sha'],
        'code_sha': _code_sha(),
        'source_sha': _source_sha(),
    })


def build_fold_samples(source_root: Path | str, cfg: Mapping[str, Any], fold: int | None,
                       domains: Sequence[str] | None = None, *,
                       strict: bool = True) -> dict:
    """构建折内训练 A 的样本组（物理分离 A/B）。

    fold 为留出折编号时，A = folds != fold；fold=None 表示全 Train（全量重拟合）。
    加载全域 Train 数组，仅对 A 构造训练样本；
    对话分组来自 folds.json，断言 A/B 对话交集为 0；不含 B 标签/特征行。
    """
    source_root = Path(source_root)
    domain_list = _cfg_domains(cfg, domains)
    acfg = adapter_config(cfg)
    folds_path = source_root / 'folds/folds.json'
    if not folds_path.is_file():
        raise FileNotFoundError(f'缺少折分文件: {folds_path}')
    folds = load_folds(source_root)
    n_folds = int(folds['n_folds'])
    if fold is not None:
        fold = int(fold)
        if not (0 <= fold < n_folds):
            raise ValueError(f'fold 超出范围 0..{n_folds - 1}: {fold}')
    pool_size = int((cfg.get('candidate') or {}).get('pool_size', 150))
    if pool_size <= 0:
        raise ValueError('candidate.pool_size 必须为正')

    all_samples: list[dict] = []
    domain_stats: dict[str, dict] = {}
    a_convs_by_domain: dict[str, list[str]] = {}
    b_convs_by_domain: dict[str, list[str]] = {}
    domain_label_digests: dict[str, str] = {}
    isolation_intersections: dict[str, int] = {}
    all_turn_keys: list[str] = []

    for domain in domain_list:
        queries_all = _load_queries_table(source_root, 'train', domain)
        conv_fold = fold_assignment(folds, domain)
        all_convs = sorted({q['conversation'] for q in queries_all})
        missing_conv = [c for c in all_convs if c not in conv_fold]
        if missing_conv:
            raise ValueError(f'{domain}: 折分缺少对话 {missing_conv[:3]}')
        if fold is None:
            a_convs = set(all_convs)
            b_convs: set[str] = set()
            a_indices = list(range(len(queries_all)))
        else:
            a_convs = {c for c in all_convs if conv_fold[c] != fold}
            b_convs = {c for c in all_convs if conv_fold[c] == fold}
            intersection = a_convs & b_convs
            if intersection:
                raise RuntimeError(f'{domain}: A/B 对话交集非零: {sorted(intersection)[:3]}')
            a_indices = [i for i, q in enumerate(queries_all) if q['conversation'] in a_convs]
        isolation_intersections[domain] = len(a_convs & b_convs)
        if not a_indices:
            raise ValueError(f'{domain}: fold={fold} 的 A 没有任何轮次')
        a_convs_by_domain[domain] = sorted(a_convs)
        b_convs_by_domain[domain] = sorted(b_convs)

        cands_all, docs_all = _load_candidates_domain(source_root, 'train', domain,
                                                      queries_all, pool_size)
        features = _load_features_lighton(source_root, 'train', domain, queries_all,
                                          pool_size, docs_all)
        bge = _load_bge_arrays(source_root, 'train', domain, queries_all, pool_size,
                               cands_all, docs_all)
        labels = _load_labels_domain(source_root, domain, queries_all, pool_size)
        if features['best_chunk'] is not None:
            if not np.array_equal(features['best_chunk'], bge['full_best_chunk']):
                raise ValueError(f'{domain}: features_lighton.best_chunk 与 '
                                 f'bge_candidate_scores.full_best_chunk 不一致')
        a_topics = {queries_all[i]['topic'] for i in a_indices}
        qrels = _load_qrels_for_topics(domain, 'train', cfg, a_topics)
        corpus_ids, corpus_texts, resolver = _load_corpus_and_resolver(
            source_root, domain, cfg)
        text_by_id = {str(d): t for d, t in zip(corpus_ids, corpus_texts)}

        stats = _empty_domain_stats()
        label_digest = hashlib.sha256()
        for qi in a_indices:
            q = queries_all[qi]
            docs = docs_all[qi]
            missing_docs = [d for d in docs if d not in text_by_id]
            if missing_docs:
                raise ValueError(f'{domain}/{q["topic"]}: 候选文档不在语料: {missing_docs[:3]}')
            y_row = labels['y'][qi]
            R = int(labels['R'][qi])
            H = int(labels['H'][qi])
            qrels_topic = qrels.get(q['topic'], {})
            rels = [qrels_topic.get(d) for d in docs]
            _a_label_digest_update(label_digest, q['topic'], y_row, R, H, rels, docs)
            doc_texts = {d: text_by_id[d] for d in docs}
            result = select_turn_groups(
                q, docs, y_row, R, H, features['raw_diff'][qi],
                bge['full_best_chunk'][qi], bge['bge_rank'][qi],
                doc_texts=doc_texts, qrels=qrels_topic,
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
            turn_key = f'{domain}\x00{q["conversation"]}\x00{q["turn"]}\x00{q["topic"]}'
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
            for source, count in (s_stats.get('negative_sources') or {}).items():
                stats['negative_sources'][source] = \
                    stats['negative_sources'].get(source, 0) + int(count)

            sample_groups = []
            for g in result['groups']:
                pos = g['positive']
                pos_idx = int(pos['candidate_index'])
                pos_doc = str(pos['doc_id'])
                pos_chunk = int(bge['full_best_chunk'][qi, pos_idx])
                supplied = None
                if bge['text_sha'] is not None:
                    supplied = bge['text_sha'][qi][pos_idx]
                pos_text = _resolve_passage(resolver, pos_doc, pos_chunk, supplied)
                pos_entry = {
                    'doc_id': pos_doc, 'candidate_index': pos_idx,
                    'lighton_rank': int(pos['lighton_rank']),
                    'bge_full_rank': pos.get('bge_full_rank'),
                    'best_chunk': pos_chunk, 'rel': pos.get('rel'),
                    'weight': 1.0, **pos_text,
                }
                neg_entries = []
                for n in g['negatives']:
                    neg_idx = int(n['candidate_index'])
                    neg_doc = str(n['doc_id'])
                    neg_chunk = int(bge['full_best_chunk'][qi, neg_idx])
                    supplied = None
                    if bge['text_sha'] is not None:
                        supplied = bge['text_sha'][qi][neg_idx]
                    neg_text = _resolve_passage(resolver, neg_doc, neg_chunk, supplied)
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
                    'positive': pos_entry, 'negatives': neg_entries,
                })
            all_samples.append({
                'split': 'train', 'domain': domain, 'conversation': q['conversation'],
                'turn': int(q['turn']), 'topic': q['topic'],
                'fold': (int(conv_fold[q['conversation']]) if fold is not None
                         else int(conv_fold[q['conversation']])),
                'query': q['query'], 'history': q['history'],
                'R': R, 'H': H, 'n_positives_pool': int(result['n_positives_pool']),
                'missed_recall': bool(result['missed_recall']),
                'groups': sample_groups, 'turn_stats': s_stats,
            })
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
        domain_stats[domain] = stats
        domain_label_digests[domain] = label_digest.hexdigest()
        if strict and n_valid == 0:
            raise ValueError(f'{domain}: fold={fold} 的 A 没有任何有效训练轮次；停止核验')
        # 释放本域大对象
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
        'negative_sources': {},
    }
    for s in domain_stats.values():
        for k, v in (s.get('negative_sources') or {}).items():
            aggregate['negative_sources'][k] = aggregate['negative_sources'].get(k, 0) + int(v)
    bundle = {
        'schema': SCHEMA_SAMPLES,
        'fold': fold,
        'domains': domain_list,
        'samples': all_samples,
        'domain_stats': domain_stats,
        'stats': aggregate,
        'a_label_digest': a_label_digest,
        'domain_label_digests': domain_label_digests,
        'a_conversation_set_hash': a_conversation_set_hash,
        'a_conversation_counts': {d: len(a_convs_by_domain[d]) for d in domain_list},
        'b_conversation_set_hash': b_conversation_set_hash,
        'b_conversation_counts': {d: len(b_convs_by_domain[d]) for d in domain_list},
        'a_turn_keys_hash': a_turn_keys_hash,
        'isolation': {
            'a_b_conversation_intersection': int(sum(isolation_intersections.values())),
            'per_domain_intersection': isolation_intersections,
            'train_label_load_scope': 'full_domain',
            'b_labels_used_for_training': False,
            'o2_used_for_mining': False,
        },
        'template': acfg['template'],
        'prompt_sha': r3p.prompt_sha(acfg['template']),
        'max_input_tokens': acfg['max_input_tokens'],
    }
    bundle['data_view_hash'] = data_view_hash(bundle)
    bundle['input_signature'] = train_input_signature(bundle, cfg, adapter_cfg=acfg)
    return bundle


# --------------------------------------------------------------------------- 缓存校验（纯函数）

def verify_score_cache(npz_path: Path | str, meta_path: Path | str,
                       expected_signature: str, expected_adapter_sha256: str,
                       expected_shape: tuple[int, int] | None = None,
                       expected_topics: Sequence[str] | None = None,
                       require_complete: bool = True) -> tuple[bool, list[str]]:
    """校验打分缓存：签名、适配器哈希、NPZ 文件哈希、数组形状/有限值。

    只返回 (是否有效, 原因列表)；不把旧 done.json 或目录存在当作有效。
    """
    reasons: list[str] = []
    npz_path, meta_path = Path(npz_path), Path(meta_path)
    if not npz_path.is_file() or not meta_path.is_file():
        return False, ['missing_npz_or_meta']
    try:
        meta = read_json(meta_path)
    except Exception as error:
        return False, [f'meta_unreadable:{error!r}']
    if require_complete and not meta.get('complete', False):
        reasons.append('meta_not_complete')
    if meta.get('signature') != expected_signature:
        reasons.append('signature_mismatch')
    if meta.get('adapter_sha256') != expected_adapter_sha256:
        reasons.append('adapter_hash_mismatch')
    file_sha = sha256_file(npz_path)
    if meta.get('npz_sha256') != file_sha:
        reasons.append('npz_hash_mismatch')
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            for key in ('topics', 'doc_ids', 'base_index', 'raw_score'):
                if key not in data.files:
                    reasons.append(f'missing_array:{key}')
            if any(r.startswith('missing_array:') for r in reasons):
                return False, reasons
            topics = [str(x) for x in np.asarray(data['topics']).tolist()]
            doc_ids = np.asarray(data['doc_ids'])
            base_index = np.asarray(data['base_index'])
            raw_score = np.asarray(data['raw_score'], dtype=np.float64)
            if expected_shape is not None and raw_score.shape != expected_shape:
                reasons.append(f'shape_mismatch:{raw_score.shape}')
            if doc_ids.shape != raw_score.shape or base_index.shape != raw_score.shape:
                reasons.append('array_shape_mismatch')
            if len(topics) != raw_score.shape[0]:
                reasons.append('topics_len_mismatch')
            if not np.isfinite(raw_score).all():
                reasons.append('non_finite_scores')
            if expected_topics is not None and topics != [str(t) for t in expected_topics]:
                reasons.append('topics_mismatch')
    except Exception as error:
        reasons.append(f'npz_unreadable:{error!r}')
    return (not reasons), reasons


# --------------------------------------------------------------------------- 损失函数（torch，保留梯度）

def _require_torch():
    if torch is None:
        raise RuntimeError('需要安装 torch 才能运行适配器损失/训练/推理打分')
    return torch


def _as_float_tensor(value: Any, reference=None):
    t = _require_torch()
    if t.is_tensor(value):
        out = value
    else:
        out = t.as_tensor(value, dtype=t.float32)
    if out.dtype not in (t.float32, t.float64):
        out = out.float()
    if reference is not None:
        out = out.to(device=reference.device, dtype=reference.dtype)
    return out


def pair_loss(s_neg, s_pos):
    """单对难负例损失 softplus((s_neg - s_pos) / 2)，保留梯度。

    返回与广播后输入同形状的张量；标量输入返回标量张量。
    """
    t = _require_torch()
    s_neg_t = _as_float_tensor(s_neg)
    s_pos_t = _as_float_tensor(s_pos, reference=s_neg_t)
    return t.nn.functional.softplus((s_neg_t - s_pos_t) / 2.0)


def query_loss(s_pos_groups, s_neg_groups, neg_weights=None, turn_weight: float = 1.0):
    """一轮查询的损失 L_q × turn_weight。

    参数：
      s_pos_groups: 长度 G 的正例分数序列（或 G 维张量），每组 1 个正例；
      s_neg_groups: 长度 G 的序列，每组为 3 个负例分数序列（或 (G,N) 张量）；
      neg_weights: 与负例同形状的未归一化权重（每组内部按和归一化）；
                   缺省时组内均匀；
      turn_weight: 每轮权重 N/(11*N_domain)。
    组内为加权平均，同轮多组再平均；正例固定权重 1。
    """
    t = _require_torch()
    if t.is_tensor(s_pos_groups):
        pos_list = [s_pos_groups[g] for g in range(s_pos_groups.shape[0])]
    else:
        pos_list = list(s_pos_groups)
    if t.is_tensor(s_neg_groups):
        if s_neg_groups.ndim == 2:
            neg_list = [s_neg_groups[g] for g in range(s_neg_groups.shape[0])]
        else:
            neg_list = list(s_neg_groups)
    else:
        neg_list = list(s_neg_groups)
    if not pos_list:
        raise ValueError('query_loss 至少需要一组')
    if len(neg_list) != len(pos_list):
        raise ValueError('正例组数与负例组数不一致')
    if neg_weights is None:
        weight_list = [None] * len(neg_list)
    elif t.is_tensor(neg_weights):
        weight_list = [neg_weights[g] for g in range(neg_weights.shape[0])]
    else:
        weight_list = list(neg_weights)
        if len(weight_list) != len(neg_list):
            raise ValueError('权重组数与负例组数不一致')
    group_losses = []
    for pos, negs, weights in zip(pos_list, neg_list, weight_list):
        pos_t = _as_float_tensor(pos)
        if t.is_tensor(negs):
            neg_t = negs.to(device=pos_t.device, dtype=t.float32)
        else:
            neg_t = t.stack([_as_float_tensor(x, reference=pos_t).reshape(())
                             for x in list(negs)])
        loss = pair_loss(neg_t, pos_t.reshape(()))
        if loss.ndim == 0:
            loss = loss.reshape(1)
        if weights is None:
            w = t.ones_like(loss)
        else:
            if t.is_tensor(weights):
                w = weights.to(device=loss.device, dtype=loss.dtype)
            else:
                w = t.stack([_as_float_tensor(x, reference=loss).reshape(())
                             for x in list(weights)])
            if w.shape != loss.shape:
                raise ValueError(f'权重形状 {tuple(w.shape)} != 损失形状 {tuple(loss.shape)}')
        w_sum = w.sum()
        if float(w_sum.detach()) <= 0:
            raise ValueError('组内负例权重和必须为正')
        group_losses.append((loss * (w / w_sum)).sum())
    out = t.stack(group_losses).mean()
    tw = turn_weight
    if not t.is_tensor(tw):
        tw = t.as_tensor(float(tw), dtype=out.dtype, device=out.device)
    return out * tw


# --------------------------------------------------------------------------- 模型加载与 LoRA 挂载

def _lighton_dir(cfg: Mapping[str, Any]) -> Path:
    spec = cfg.get('lighton') or {}
    directory = spec.get('dir')
    if not directory:
        raise ValueError('配置缺少 lighton.dir')
    path = Path(str(directory)).expanduser()
    if not path.exists():
        raise FileNotFoundError(f'LightOn 模型目录不存在: {path}')
    return path


def _add_deps_dir(cfg: Mapping[str, Any]) -> None:
    acfg = adapter_config(cfg)
    deps = Path(str(acfg['deps_dir'])).expanduser()
    if deps.exists() and deps.is_dir():
        entry = str(deps)
        if entry not in sys.path:
            sys.path.insert(0, entry)


def _require_peft(cfg: Mapping[str, Any]):
    global peft
    _add_deps_dir(cfg)
    if peft is None:
        try:
            import importlib
            peft = importlib.import_module('peft')
        except Exception as error:  # pragma: no cover - 依赖环境
            raise RuntimeError(
                f'需要安装 peft 到独立目录 {adapter_config(cfg)["deps_dir"]}（不修改旧环境）'
            ) from error
    return peft


def _load_tokenizer_only(cfg: Mapping[str, Any]):
    enforce_offline_env()
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    import transformers
    directory = _lighton_dir(cfg)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(directory), local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _load_base_model(cfg: Mapping[str, Any], device: str):
    """本地加载 BF16 LightOn-PW-4B；禁止联网与在线回退。"""
    t = _require_torch()
    enforce_offline_env()
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    if str(device).startswith('cuda') and not t.cuda.is_available():
        raise RuntimeError('适配器训练/推理需要 CUDA GPU；请在服务器分配卡上运行')
    from methods import joint_lighton as jl
    info = jl.model_identity(dict(cfg))
    spec = dict(cfg['lighton'])
    model_root = Path(info['dir'])
    tokenizer, model, meta = None, None, None
    fallback_error = None
    loaded = False
    try:
        from data import round3_models  # type: ignore
        entry = round3_models.meta(spec.get('key', 'lighton-pw-4b'))
        if Path(entry['dir']).resolve() == model_root.resolve():
            _t2, tokenizer, model, meta = round3_models.load(
                spec.get('key', 'lighton-pw-4b'), device=device, verify_sizes=True,
                trust_remote_code=False)
            loaded = True
    except Exception as error:  # 回退到直接本地加载同一目录，不联网
        fallback_error = repr(error)
    if not loaded:
        import transformers
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            str(model_root), local_files_only=True, trust_remote_code=False)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        errors = []
        for name in ('AutoModelForImageTextToText', 'AutoModelForMultimodalLM',
                     'AutoModelForCausalLM'):
            loader = getattr(transformers, name, None)
            if loader is None:
                continue
            try:
                model = loader.from_pretrained(
                    str(model_root), local_files_only=True, trust_remote_code=False,
                    dtype=t.bfloat16, attn_implementation='sdpa',
                    device_map={'': device})
                break
            except Exception as error:
                errors.append(f'{name}: {error}')
        if model is None:
            raise RuntimeError('无法本地加载 LightOn 模型:\n' + '\n'.join(errors))
        meta = {k: info[k] for k in ('repo', 'revision', 'license', 'precision')}
        meta['fallback_reason'] = fallback_error
    if meta.get('repo') not in (None, spec['repo']) or \
            meta.get('revision') not in (None, spec['revision']):
        raise ValueError('已加载 LightOn 权重与配置版本不一致')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    model = model.eval()
    _set_use_cache_false(model)
    return tokenizer, model, {**info, **{k: v for k, v in meta.items()
                                         if k in ('load', 'dtype', 'class')}}


def _config_layer_count(cfg_obj: Any) -> int | None:
    def get(obj, key):
        if isinstance(obj, Mapping):
            return obj.get(key)
        return getattr(obj, key, None)

    sub_candidates = []
    for name in ('text_config', 'language_config', 'llm_config'):
        val = get(cfg_obj, name)
        if val is not None:
            sub_candidates.append(val)
    for sub in sub_candidates:
        val = get(sub, 'num_hidden_layers')
        if isinstance(val, int) and val > 0:
            return val
    val = get(cfg_obj, 'num_hidden_layers')
    if isinstance(val, int) and val > 0:
        return val
    val = get(cfg_obj, 'num_layers')
    if isinstance(val, int) and val > 0:
        return val
    return None


def discover_lora_targets(model) -> tuple[list[str], dict]:
    """精确遍历 named_modules 找语言模型各层 MLP 的 up_proj/down_proj。

    排除视觉模块（名称含 visual/vision/projector/merger 等）；核对层号连续、
    每层两类目标齐全、数量等于 2×语言层数。
    """
    named = list(model.named_modules())
    found: dict[int, dict[str, str]] = {}
    excluded: list[str] = []
    for name, module in named:
        match = _TARGET_LAYER_RE.search(name)
        if not match:
            continue
        low = name.lower()
        if any(tok in low for tok in _VISION_TOKENS):
            excluded.append(name)
            continue
        kind = match.group(2)
        layer = int(match.group(1))
        if not hasattr(module, 'weight'):
            continue
        found.setdefault(layer, {})[kind] = name
    if not found:
        raise RuntimeError('未在语言模型中发现 layers.*.mlp.up_proj/down_proj')
    layers = sorted(found)
    if layers != list(range(len(layers))):
        raise RuntimeError(f'语言模型 MLP 层号不连续: {layers[:5]}...{layers[-5:]}')
    expected_layers = _config_layer_count(getattr(model, 'config', None))
    if expected_layers is not None and expected_layers != len(layers):
        raise RuntimeError(f'语言模型层数不一致: 发现 {len(layers)} 层，配置 {expected_layers} 层')
    targets: list[str] = []
    per_layer: dict[str, list[str]] = {}
    for layer in layers:
        kinds = found[layer]
        if set(kinds) != set(TARGET_SUFFIXES):
            raise RuntimeError(f'第 {layer} 层 MLP 目标不完整: {sorted(kinds)}')
        names = [kinds[k] for k in TARGET_SUFFIXES]
        targets.extend(names)
        per_layer[str(layer)] = names
    if len(targets) != 2 * len(layers):
        raise RuntimeError('目标模块数量不等于 2×层数')
    info = {
        'n_layers': len(layers),
        'expected_targets': 2 * len(layers),
        'found_targets': len(targets),
        'target_names': targets,
        'per_layer': per_layer,
        'excluded_vision_candidates': excluded,
        'config_layer_count': expected_layers,
    }
    return targets, info


def _mounted_lora_modules(model) -> dict[str, str]:
    """返回 {实际挂载模块名: 归一化原始名}；仅统计含 lora_A/lora_B 的模块。"""
    out: dict[str, str] = {}
    for name, module in model.named_modules():
        if hasattr(module, 'lora_A') and hasattr(module, 'lora_B'):
            normalized = name
            while normalized.startswith('base_model.model.'):
                normalized = normalized[len('base_model.model.'):]
            normalized = normalized.replace('.base_layer.', '.')
            out[name] = normalized
    return out


def _set_use_cache_false(model) -> None:
    def visit(obj, depth=0):
        if depth > 3 or obj is None:
            return
        if hasattr(obj, 'use_cache'):
            try:
                obj.use_cache = False
            except Exception:
                pass
        if isinstance(obj, Mapping):
            for value in obj.values():
                if not isinstance(value, (str, int, float, bool, type(None))):
                    visit(value, depth + 1)
        else:
            for attr in ('text_config', 'language_config', 'llm_config'):
                if hasattr(obj, attr):
                    visit(getattr(obj, attr), depth + 1)
    cfg_obj = getattr(model, 'config', None)
    visit(cfg_obj)
    if hasattr(cfg_obj, 'to_dict'):
        visit(cfg_obj.to_dict())


def _freeze_base_params(model, allowed_names: set[str] | None = None) -> None:
    for name, param in model.named_parameters():
        if allowed_names is not None and name in allowed_names:
            param.requires_grad = True
        elif allowed_names is not None and 'lora_' in name:
            param.requires_grad = True
        else:
            param.requires_grad = False


def mount_lora(model, cfg: Mapping[str, Any]) -> tuple[Any, dict, list]:
    """冻结底模/视觉模块并挂载 LoRA；挂载前后逐层核对并记录。"""
    acfg = adapter_config(cfg)
    # 先冻结全部底模参数与视觉模块
    for name, param in model.named_parameters():
        param.requires_grad = False
    targets, pre_info = discover_lora_targets(model)
    peft_mod = _require_peft(cfg)
    lora_kwargs = {
        'r': acfg['lora']['r'],
        'lora_alpha': acfg['lora']['alpha'],
        'lora_dropout': acfg['lora']['dropout'],
        'target_modules': targets,
        'bias': 'none',
    }
    lora_cfg = peft_mod.LoraConfig(**lora_kwargs)
    peft_model = peft_mod.get_peft_model(model, lora_cfg)
    mounted = _mounted_lora_modules(peft_model)
    target_set = set(targets)
    matched: dict[str, str] = {}
    extras: list[str] = []
    for actual, normalized in mounted.items():
        if normalized in target_set:
            matched[normalized] = actual
        elif any(normalized.endswith('.' + t) or normalized == t for t in target_set):
            orig = next(t for t in targets if normalized.endswith('.' + t) or normalized == t)
            matched[orig] = actual
        else:
            extras.append(actual)
    missing = sorted(target_set - set(matched))
    if missing or extras or len(mounted) != len(targets):
        raise RuntimeError(
            f'LoRA 挂载核对失败: target={len(targets)} mounted={len(mounted)} '
            f'missing={missing[:5]} extras={extras[:5]}')
    post_per_layer: dict[str, list[str]] = {}
    for layer_idx in range(pre_info['n_layers']):
        names = []
        for suffix in TARGET_SUFFIXES:
            orig = next(t for t in targets
                        if re.search(rf'(?:^|\.)layers\.{layer_idx}\.mlp\.{suffix}$', t))
            names.append(matched[orig])
        post_per_layer[str(layer_idx)] = names
    # 只有 lora_ 参数可训练；底模与视觉模块全部冻结
    trainable, frozen = [], []
    for name, param in peft_model.named_parameters():
        if name in matched:
            raise RuntimeError('内部错误：匹配到了模块名而非参数名')
        if 'lora_' in name:
            param.requires_grad = True
            trainable.append(name)
        else:
            param.requires_grad = False
            frozen.append(name)
    if not trainable:
        raise RuntimeError('LoRA 挂载后没有可训练参数')
    bad_trainable = [n for n, p in peft_model.named_parameters()
                     if p.requires_grad and 'lora_' not in n]
    if bad_trainable:
        raise RuntimeError(f'存在非 LoRA 可训练参数: {bad_trainable[:5]}')
    # 关闭 KV cache，开启梯度检查点
    _set_use_cache_false(peft_model)
    gck_ok = False
    for obj in (peft_model, peft_model.get_base_model() if hasattr(peft_model, 'get_base_model')
                else None):
        if obj is not None and hasattr(obj, 'gradient_checkpointing_enable'):
            try:
                obj.gradient_checkpointing_enable()
                gck_ok = True
                break
            except Exception:
                pass
    if not gck_ok:
        raise RuntimeError('无法开启梯度检查点')
    for obj in (peft_model, peft_model.get_base_model() if hasattr(peft_model, 'get_base_model')
                else None):
        if obj is not None and hasattr(obj, 'enable_input_require_grads'):
            try:
                obj.enable_input_require_grads()
            except Exception:
                pass
    peft_cfg = getattr(peft_model, 'peft_config', {})
    cfg_values = list(peft_cfg.values()) if isinstance(peft_cfg, Mapping) else []
    actual_r = None
    actual_alpha = None
    if cfg_values:
        first = cfg_values[0]
        actual_r = getattr(first, 'r', None)
        actual_alpha = getattr(first, 'lora_alpha', None)
    if actual_r is not None and int(actual_r) != acfg['lora']['r']:
        raise RuntimeError(f'挂载后 LoRA rank 不一致: {actual_r}')
    if actual_alpha is not None and int(actual_alpha) != acfg['lora']['alpha']:
        raise RuntimeError(f'挂载后 LoRA alpha 不一致: {actual_alpha}')
    mount_info = {
        'pre': pre_info,
        'post': {
            'mounted_count': len(mounted),
            'per_layer': post_per_layer,
            'matched_pairs': matched,
            'mounted_names': sorted(mounted.keys()),
            'extra_modules': extras,
            'expected_targets': len(targets),
            'trainable_param_count': len(trainable),
            'frozen_param_count': len(frozen),
            'r': actual_r if actual_r is not None else acfg['lora']['r'],
            'lora_alpha': actual_alpha if actual_alpha is not None else acfg['lora']['alpha'],
            'lora_dropout': acfg['lora']['dropout'],
            'gradient_checkpointing': gck_ok,
        },
    }
    return peft_model, mount_info, targets


def _normalized_param_name(name: str) -> str:
    out = name
    while out.startswith('base_model.model.'):
        out = out[len('base_model.model.'):]
    return out.replace('.base_layer.', '.')


def base_value_fingerprint(model) -> str:
    """对冻结底模参数做稀疏值指纹，用于核对训练步未更新底模。"""
    t = _require_torch()
    records = []
    with t.no_grad():
        for name, param in model.named_parameters():
            if param.requires_grad:
                continue
            flat = param.detach().reshape(-1)
            total = flat.numel()
            take = min(64, total)
            if take <= 0:
                records.append([_normalized_param_name(name), list(param.shape), []])
                continue
            first = flat[:take].float().cpu().tolist()
            last = flat[total - take:].double().sum().item() if total > take else 0.0
            records.append([_normalized_param_name(name), list(param.shape),
                            [round(float(x), 6) for x in first], round(float(last), 4)])
    records.sort(key=lambda r: r[0])
    return fingerprint(records)


def trainable_parameters(model) -> list:
    return [p for p in model.parameters() if p.requires_grad]


def _move_optimizer_state_none(params) -> None:
    for p in params:
        p.grad = None


# --------------------------------------------------------------------------- 保留梯度的前向与打分

def _forward_logits_tensor(model, tokenizer, token_lists: Sequence[Sequence[int]],
                           device: str, padding_side: str = 'right'):
    t = _require_torch()
    prev = getattr(tokenizer, 'padding_side', 'right')
    tokenizer.padding_side = padding_side
    try:
        batch = tokenizer.pad(
            {'input_ids': [list(map(int, ids)) for ids in token_lists]},
            padding=True, return_tensors='pt')
    finally:
        tokenizer.padding_side = prev
    batch = {k: v.to(device) for k, v in batch.items()}
    mask = batch['attention_mask']
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    batch['position_ids'] = positions.masked_fill(mask == 0, 0)
    try:
        outputs = model(**batch)
    except TypeError:
        batch.pop('position_ids', None)
        outputs = model(**batch)
    return outputs.logits, mask


_LABEL_TOKEN_CACHE: dict[tuple, tuple] = {}


def _label_tokens(tokenizer, first_prompt: Mapping[str, Any]):
    key = (id(tokenizer), getattr(tokenizer, 'name_or_path', None),
           getattr(tokenizer, 'vocab_size', None),
           str(first_prompt.get('template', TEMPLATE)),
           str(first_prompt.get('prompt_sha', r3p.prompt_sha(TEMPLATE))))
    cached = _LABEL_TOKEN_CACHE.get(key)
    if cached is not None:
        yes_ids, no_ids, info = cached
        return yes_ids, no_ids, dict(info)
    forms = [r3p.label_continuations(tokenizer, first_prompt, label)
             for label in r3p.LABELS]
    if not all(form[2] for form in forms):
        raise ValueError('答案起点标签 token 边界无法验证: ' +
                         ', '.join(f'{label}={form[0]}'
                                   for label, form in zip(r3p.LABELS, forms)))
    yes_ids, no_ids = forms[0][1], forms[1][1]
    info = {
        'yes_form': forms[0][0], 'no_form': forms[1][0],
        'yes_tokens': [int(x) for x in yes_ids], 'no_tokens': [int(x) for x in no_ids],
        'yes_tokens_n': len(yes_ids), 'no_tokens_n': len(no_ids),
    }
    _LABEL_TOKEN_CACHE[key] = (yes_ids, no_ids, info)
    return yes_ids, no_ids, dict(info)


def _conditional_logprob_tensor(model, tokenizer, token_lists, starts, device,
                                padding_side='right'):
    """完整条件 logprob 之和（保留计算图）；token_lists 已追加标签 token。"""
    t = _require_torch()
    logits, mask = _forward_logits_tensor(model, tokenizer, token_lists, device,
                                          padding_side=padding_side)
    values = []
    mask_cpu = mask.detach().cpu()
    for row, (ids, start) in enumerate(zip(token_lists, starts)):
        row_mask = mask_cpu[row].tolist()
        first_real = 0
        for idx, value in enumerate(row_mask):
            if value:
                first_real = idx
                break
        begin = int(first_real) + int(start)
        if begin < 1:
            raise ValueError('标签起点必须晚于第一个 token')
        targets = t.as_tensor(list(ids[start:]), device=logits.device, dtype=t.long)
        n_targets = int(targets.numel())
        if n_targets <= 0:
            raise ValueError('标签 token 为空')
        positions = logits[row, begin - 1:begin - 1 + n_targets, :].float()
        if positions.shape[0] != n_targets:
            raise ValueError('条件 logprob 位置数不足')
        logp = t.log_softmax(positions, dim=-1)
        picked = logp[t.arange(n_targets, device=logp.device), targets]
        values.append(picked.sum())
    return t.stack(values)


def _score_prompts_tensor(model, tokenizer, prompts: Sequence[Mapping[str, Any]],
                          device: str, *, padding_side: str = 'right'):
    """对提示列表计算 s = logP(Yes) - logP(No) 张量（保留计算图）。

    按 token 长度排序后前向以减少右 padding，再用逆置换恢复原顺序，梯度连通。
    """
    t = _require_torch()
    if not prompts:
        return t.zeros(0, device=device)
    token_lists = [list(map(int, p['input_ids'])) for p in prompts]
    for ids in token_lists:
        if not ids:
            raise ValueError('空提示词，无法打分')
    yes_ids, no_ids, label_info = _label_tokens(tokenizer, prompts[0])
    n = len(prompts)
    order = sorted(range(n), key=lambda i: (len(token_lists[i]), i))
    sorted_prompts = [prompts[i] for i in order]
    sorted_ids = [token_lists[i] for i in order]
    if len(yes_ids) == 1 and len(no_ids) == 1:
        logits, mask = _forward_logits_tensor(model, tokenizer, sorted_ids, device,
                                              padding_side=padding_side)
        width = logits.shape[1]
        ar = t.arange(width, device=logits.device).unsqueeze(0).expand_as(mask)
        last_idx = t.where(mask.bool(), ar, t.full_like(ar, -1)).max(dim=1).values
        rows = t.arange(logits.shape[0], device=logits.device)
        vals = logits[rows, last_idx, :].float()
        logp = t.log_softmax(vals, dim=-1)
        scores_sorted = logp[:, yes_ids[0]] - logp[:, no_ids[0]]
    else:
        starts = [len(ids) for ids in sorted_ids]
        yes_lists = [ids + list(yes_ids) for ids in sorted_ids]
        no_lists = [ids + list(no_ids) for ids in sorted_ids]
        yes_logp = _conditional_logprob_tensor(model, tokenizer, yes_lists, starts,
                                               device, padding_side=padding_side)
        no_logp = _conditional_logprob_tensor(model, tokenizer, no_lists, starts,
                                              device, padding_side=padding_side)
        scores_sorted = yes_logp - no_logp
    if order == list(range(n)):
        return scores_sorted
    inverse = [0] * n
    for pos, orig in enumerate(order):
        inverse[orig] = pos
    inv_t = t.as_tensor(inverse, dtype=t.long, device=scores_sorted.device)
    return scores_sorted[inv_t]


def build_pair_prompt(tokenizer, query_row: Mapping[str, Any], passage: str,
                      max_tokens: int) -> tuple[dict, dict]:
    """native 模板、当前问题、仅官方给定历史、BGE best_chunk 原文；无 ID/分数/排名。"""
    row = {'query': str(query_row.get('query', '')),
           'history': str(query_row.get('history', '') or '')}
    prompt, flags = r3p.fit_prompt(
        tokenizer, row, passage or '', thinking=THINKING, template=TEMPLATE,
        max_tokens=int(max_tokens))
    if not prompt.get('input_ids'):
        raise RuntimeError('空提示词，无法构建训练/推理输入')
    return prompt, flags


def _flags_to_int(flags: Mapping[str, Any]) -> int:
    value = 0
    if flags.get('history_truncated'):
        value |= 1
    if flags.get('passage_truncated'):
        value |= 2
    if flags.get('query_truncated'):
        value |= 4
    return value


def pair_signature(model_info: Mapping[str, Any], adapter_sha: str | None,
                   template: str, prompt_sha_value: str, max_input_tokens: int,
                   query_row: Mapping[str, Any], doc_id: str, best_chunk: int,
                   text_sha: str, prompt_input_sha: str | None = None) -> str:
    """逐对输入签名（模型/适配器/模板/截断/输入 token/文本任一变化都会改变）。"""
    payload = {
        'schema': 'top100-adapter-pair-v1',
        'model_repo': model_info.get('repo'),
        'model_revision': model_info.get('revision'),
        'model_sha': model_info.get('model_sha'),
        'adapter_sha': adapter_sha,
        'template': template,
        'prompt_sha': prompt_sha_value,
        'thinking': THINKING,
        'max_input_tokens': int(max_input_tokens),
        'split': str(query_row.get('split', '')),
        'domain': str(query_row.get('domain', '')),
        'conversation': str(query_row.get('conversation', '')),
        'turn': int(query_row.get('turn', 0)),
        'topic': str(query_row.get('topic', '')),
        'query': str(query_row.get('query', '')),
        'history': str(query_row.get('history', '') or ''),
        'doc_id': str(doc_id),
        'best_chunk': int(best_chunk),
        'text_sha': str(text_sha),
        'prompt_input_sha': prompt_input_sha,
    }
    return fingerprint(payload)


def _is_oom(error: BaseException) -> bool:
    if torch is not None:
        cuda_oom = getattr(torch.cuda, 'OutOfMemoryError', None)
        if cuda_oom is not None and isinstance(error, cuda_oom):
            return True
    return 'out of memory' in str(error).lower()


# --------------------------------------------------------------------------- 训练

def _adapter_dir(root: Path | str, fold: int | None) -> Path:
    root = Path(root)
    return root / 'models' / 'adapters' / ('full' if fold is None else f'fold{int(fold)}')


def _build_groups_prompts(tokenizer, sample: Mapping[str, Any], max_tokens: int) -> list[dict]:
    qrow = {'query': sample.get('query', ''), 'history': sample.get('history', '')}
    groups_out = []
    for g in sample['groups']:
        pos = g['positive']
        pos_prompt, pos_flags = build_pair_prompt(tokenizer, qrow, pos['passage'], max_tokens)
        negs_out = []
        for n in g['negatives']:
            neg_prompt, neg_flags = build_pair_prompt(tokenizer, qrow, n['passage'], max_tokens)
            negs_out.append({
                'doc_id': n['doc_id'], 'best_chunk': int(n['best_chunk']),
                'text_sha': n['text_sha'], 'prompt': neg_prompt, 'flags': neg_flags,
                'weight': float(n['weight']),
                'raw_weight': float(n.get('raw_weight', n['weight'])),
                'source': n.get('source'),
            })
        groups_out.append({
            'group_index': int(g.get('group_index', len(groups_out))),
            'positive': {'doc_id': pos['doc_id'], 'best_chunk': int(pos['best_chunk']),
                         'text_sha': pos['text_sha'], 'prompt': pos_prompt,
                         'flags': pos_flags, 'weight': 1.0},
            'negatives': negs_out,
        })
    return groups_out


def _flatten_group_prompts(sample: Mapping[str, Any], groups_prompts: Sequence[Mapping[str, Any]]):
    prompts, meta = [], []
    for group in groups_prompts:
        prompts.append(group['positive']['prompt'])
        meta.append({'role': 'pos', 'group': group, 'entry': group['positive'],
                     'sample': sample})
        for neg in group['negatives']:
            prompts.append(neg['prompt'])
            meta.append({'role': 'neg', 'group': group, 'entry': neg,
                         'sample': sample})
    return prompts, meta


def _query_loss_from_scores(scores, sample, groups_prompts):
    """由扁平分数张量与组元数据组装一组/多组的 L_q（未乘 turn_weight）。"""
    t = _require_torch()
    pos_list, neg_list, weight_list = [], [], []
    offset = 0
    for group in groups_prompts:
        n_neg = len(group['negatives'])
        pos_s = scores[offset]
        neg_s = scores[offset + 1:offset + 1 + n_neg]
        pos_list.append(pos_s)
        neg_list.append(neg_s)
        weight_list.append(t.as_tensor([float(n['weight']) for n in group['negatives']],
                                       dtype=t.float32, device=scores.device))
        offset += 1 + n_neg
    if offset != scores.shape[0]:
        raise RuntimeError('分数数量与提示数量不一致')
    return query_loss(pos_list, neg_list, weight_list, turn_weight=1.0)


def _validate_and_mount(cfg: Mapping[str, Any], model, tokenizer,
                        sample: Mapping[str, Any], device: str,
                        acfg: Mapping[str, Any]) -> tuple[Any, dict, dict]:
    """零初始化一致性 + 左右填充/单条批量/截断/签名 + 一次训练步验证，然后重置。"""
    t = _require_torch()
    from methods import joint_lighton as jl
    model_info = jl.model_identity(dict(cfg))
    max_tokens = acfg['max_input_tokens']
    all_groups_prompts = _build_groups_prompts(tokenizer, sample, max_tokens)
    if not all_groups_prompts:
        raise ValueError('验证样本没有负例组')
    groups_prompts = all_groups_prompts[:1]
    prompts, meta = _flatten_group_prompts(sample, groups_prompts)
    p0 = prompts[0]
    flags_all = [m['entry']['flags'] for m in meta]
    trunc_count = sum(1 for f in flags_all if _flags_to_int(f) != 0)
    for p in prompts:
        if len(p['input_ids']) > max_tokens:
            raise RuntimeError('提示 token 数超过上限但未被截断')
    # 签名（底模 / 零初始化适配器）
    def _sig_hash(adapter_sha):
        sigs = []
        for m, prompt in zip(meta, prompts):
            s = m['sample']
            qrow = {'split': s.get('split', 'train'), 'domain': s.get('domain', ''),
                    'conversation': s.get('conversation', ''), 'turn': s.get('turn', 0),
                    'topic': s.get('topic', ''), 'query': s.get('query', ''),
                    'history': s.get('history', '')}
            entry = m['entry']
            prompt_sha = fingerprint([int(x) for x in prompt['input_ids']])
            sigs.append(pair_signature(
                model_info, adapter_sha, TEMPLATE, r3p.prompt_sha(TEMPLATE), max_tokens,
                qrow, entry['doc_id'], entry['best_chunk'], entry['text_sha'], prompt_sha))
        return fingerprint(sigs), sigs

    model.eval()
    with t.no_grad():
        base_batch = _score_prompts_tensor(model, tokenizer, prompts, device, padding_side='right')
        base_single = t.stack([
            _score_prompts_tensor(model, tokenizer, [p], device, padding_side='right')[0]
            for p in prompts])
        base_left = _score_prompts_tensor(model, tokenizer, prompts, device, padding_side='left')
    base_sig_hash, base_sigs = _sig_hash(None)
    base_batch_list = [float(x) for x in base_batch.detach().cpu().tolist()]
    base_single_list = [float(x) for x in base_single.detach().cpu().tolist()]
    base_left_list = [float(x) for x in base_left.detach().cpu().tolist()]

    peft_model, mount_info, targets = mount_lora(model, cfg)
    peft_model.eval()
    with t.no_grad():
        zero_batch = _score_prompts_tensor(peft_model, tokenizer, prompts, device,
                                           padding_side='right')
        zero_single = t.stack([
            _score_prompts_tensor(peft_model, tokenizer, [p], device,
                                  padding_side='right')[0] for p in prompts])
        zero_left = _score_prompts_tensor(peft_model, tokenizer, prompts, device,
                                          padding_side='left')
    zero_batch_list = [float(x) for x in zero_batch.detach().cpu().tolist()]
    zero_single_list = [float(x) for x in zero_single.detach().cpu().tolist()]
    zero_left_list = [float(x) for x in zero_left.detach().cpu().tolist()]
    zero_sig_hash, zero_sigs = _sig_hash('zero-init')

    def _maxdiff(a, b):
        return max((abs(x - y) for x, y in zip(a, b)), default=0.0)

    batch_diff = _maxdiff(base_batch_list, zero_batch_list)
    single_diff = _maxdiff(base_single_list, zero_single_list)
    left_right_diff = _maxdiff(zero_batch_list, zero_left_list)
    single_batch_zero_diff = _maxdiff(zero_batch_list, zero_single_list)
    base_single_batch_diff = _maxdiff(base_batch_list, base_single_list)
    # BF16 容差：零初始化数学上应无差分，允许少量数值误差
    atol_zero = 5e-2
    atol_consistency = 0.25
    if batch_diff > atol_zero or single_diff > atol_zero:
        raise RuntimeError(f'零初始化适配器与原模型打分不一致: batch={batch_diff} single={single_diff}')
    if base_single_batch_diff > atol_consistency or single_batch_zero_diff > atol_consistency:
        raise RuntimeError('单条/批量打分不一致超过容差')
    if left_right_diff > atol_consistency:
        raise RuntimeError(f'左/右填充打分不一致超过容差: {left_right_diff}')

    # 一次训练步验证：可训练参数有有限非零梯度、底模未更新
    initial_trainables = {name: p.detach().clone()
                          for name, p in peft_model.named_parameters() if p.requires_grad}
    base_before = base_value_fingerprint(peft_model)
    peft_model.train()
    _move_optimizer_state_none(trainable_parameters(peft_model))
    all_prompts, all_meta = prompts, meta
    scores = _score_prompts_tensor(peft_model, tokenizer, all_prompts, device,
                                   padding_side='right')
    loss = _query_loss_from_scores(scores, sample, groups_prompts)
    loss.backward()
    trainable = [(n, p) for n, p in peft_model.named_parameters() if p.requires_grad]
    nonzero, finite_count, total_grad_params = 0, 0, 0
    nonfinite_names = []
    for name, param in trainable:
        if param.grad is None:
            continue
        total_grad_params += 1
        grad_norm = float(param.grad.detach().float().abs().sum().item())
        if math.isfinite(grad_norm):
            finite_count += 1
            if grad_norm > 0:
                nonzero += 1
        else:
            nonfinite_names.append(name)
    base_with_grad = [n for n, p in peft_model.named_parameters()
                      if not p.requires_grad and p.grad is not None]
    if nonfinite_names:
        raise RuntimeError(f'存在非有限梯度的可训练参数: {nonfinite_names[:5]}')
    if nonzero < 1:
        raise RuntimeError('一次训练步后没有任何可训练参数得到有限非零梯度')
    if base_with_grad:
        raise RuntimeError(f'底模参数出现梯度: {base_with_grad[:5]}')
    lr = acfg['optimizer']['lr']
    wd = acfg['optimizer']['weight_decay']
    optim = t.optim.AdamW([p for _, p in trainable], lr=lr, weight_decay=wd)
    torch.nn.utils.clip_grad_norm_([p for _, p in trainable], acfg['optimizer']['grad_clip'])
    optim.step()
    base_after = base_value_fingerprint(peft_model)
    if base_before != base_after:
        raise RuntimeError('验证训练步后底模参数发生变化')
    # 重新初始化适配器并重置随机状态
    with t.no_grad():
        for name, p in peft_model.named_parameters():
            if name in initial_trainables:
                p.copy_(initial_trainables[name])
    _move_optimizer_state_none(trainable_parameters(peft_model))
    seed = acfg['train']['seed']
    random.seed(seed)
    np.random.seed(seed)
    t.manual_seed(seed)
    if t.cuda.is_available():
        t.cuda.manual_seed_all(seed)
    peft_model.train()
    validation = {
        'ok': True,
        'label_info': _label_tokens(tokenizer, p0)[2],
        'base_scores_batch': base_batch_list,
        'base_scores_single': base_single_list,
        'base_scores_left': base_left_list,
        'zero_adapter_scores_batch': zero_batch_list,
        'zero_adapter_scores_single': zero_single_list,
        'zero_adapter_scores_left': zero_left_list,
        'batch_single_max_abs_diff': float(base_single_batch_diff),
        'zero_vs_base_batch_max_abs_diff': float(batch_diff),
        'zero_vs_base_single_max_abs_diff': float(single_diff),
        'left_right_max_abs_diff': float(left_right_diff),
        'atol_zero': atol_zero, 'atol_consistency': atol_consistency,
        'same_sign_zero_vs_base': all((a > 0) == (b > 0)
                                      for a, b in zip(base_batch_list, zero_batch_list)),
        'truncated_prompts': int(trunc_count),
        'prompt_count': len(prompts),
        'max_prompt_tokens': max(len(x['input_ids']) for x in prompts),
        'signature_base_hash': base_sig_hash,
        'signature_zero_adapter_hash': zero_sig_hash,
        'signature_sample': base_sigs[0],
        'signature_zero_sample': zero_sigs[0],
        'gradient_step': {
            'loss': float(loss.detach().float().item()),
            'trainable_param_count': len(trainable),
            'grad_present_params': total_grad_params,
            'finite_grad_params': finite_count,
            'nonzero_grad_params': nonzero,
            'base_with_grad': 0,
            'base_value_fingerprint_before': base_before,
            'base_value_fingerprint_after': base_after,
            'base_unchanged': base_before == base_after,
            'adapter_restored': True,
        },
        'lora_targets_pre': targets,
        'lora_mount': mount_info,
    }
    return peft_model, validation, mount_info


def _accumulate_batch(peft_model, tokenizer, optimizer, batch: Sequence[Mapping[str, Any]],
                      prompts_cache: dict, turn_weights: dict, device: str,
                      micro_size: int, per_pair: bool, acfg: Mapping[str, Any]) -> float:
    """对一个优化器批次反向传播；损失=批内查询损失平均，保留有效批量。"""
    t = _require_torch()
    q_count = len(batch)
    if q_count <= 0:
        return 0.0
    _move_optimizer_state_none(trainable_parameters(peft_model))
    total_loss_value = 0.0
    if not per_pair:
        for start in range(0, q_count, micro_size):
            chunk = batch[start:start + micro_size]
            prompts: list[dict] = []
            chunk_groups: list[list[dict]] = []
            spans: list[tuple[int, int]] = []
            for sample in chunk:
                key = id(sample)
                groups_prompts = prompts_cache.get(key)
                if groups_prompts is None:
                    groups_prompts = _build_groups_prompts(
                        tokenizer, sample, acfg['max_input_tokens'])
                    prompts_cache[key] = groups_prompts
                chunk_groups.append(groups_prompts)
                begin = len(prompts)
                for group in groups_prompts:
                    prompts.append(group['positive']['prompt'])
                    for neg in group['negatives']:
                        prompts.append(neg['prompt'])
                spans.append((begin, len(prompts)))
            if not prompts:
                continue
            scores = _score_prompts_tensor(peft_model, tokenizer, prompts, device,
                                           padding_side='right')
            subtotal = None
            for sample, groups_prompts, (begin, end) in zip(chunk, chunk_groups, spans):
                q_loss = _query_loss_from_scores(scores[begin:end], sample, groups_prompts)
                term = q_loss * float(turn_weights[sample['domain']])
                subtotal = term if subtotal is None else subtotal + term
            if subtotal is None:
                continue
            loss = subtotal / float(q_count)
            loss.backward()
            total_loss_value += float(loss.detach().float().item())
    else:
        for sample in batch:
            key = id(sample)
            groups_prompts = prompts_cache.get(key)
            if groups_prompts is None:
                groups_prompts = _build_groups_prompts(
                    tokenizer, sample, acfg['max_input_tokens'])
                prompts_cache[key] = groups_prompts
            g_count = len(groups_prompts)
            if g_count == 0:
                continue
            tw = float(turn_weights[sample['domain']])
            for group in groups_prompts:
                pos_prompt = group['positive']['prompt']
                negs = group['negatives']
                raw_weights = [float(n.get('weight', 0.0)) for n in negs]
                w_sum = sum(raw_weights)
                if w_sum <= 0:
                    raise ValueError('组内负例权重和必须为正')
                for neg, w in zip(negs, raw_weights):
                    scores = _score_prompts_tensor(
                        peft_model, tokenizer, [pos_prompt, neg['prompt']], device,
                        padding_side='right')
                    base = pair_loss(scores[1], scores[0])
                    contrib = base * (w / w_sum) / float(g_count) / float(q_count) * tw
                    contrib.backward()
                    total_loss_value += float(contrib.detach().float().item())
    return total_loss_value


def _training_batch_with_fallback(peft_model, tokenizer, optimizer, batch, prompts_cache,
                                  turn_weights, device, oom_events: list[dict],
                                  acfg: Mapping[str, Any],
                                  micro_start: int | None = None,
                                  per_pair_start: bool = False) -> tuple[float, int, bool]:
    micro = int(acfg['train_micro_batch']) if micro_start is None else int(micro_start)
    per_pair = bool(per_pair_start)
    attempt = 0
    while True:
        try:
            loss = _accumulate_batch(peft_model, tokenizer, optimizer, batch, prompts_cache,
                                     turn_weights, device, micro, per_pair, acfg)
            return loss, micro, per_pair
        except Exception as error:
            if not _is_oom(error):
                raise
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            _move_optimizer_state_none(trainable_parameters(peft_model))
            event = {'attempt': attempt, 'batch_queries': len(batch),
                     'micro_size': micro, 'per_pair': per_pair,
                     'error': str(error)[:200]}
            if micro > 1:
                micro = max(1, micro // 2)
                event['action'] = 'halve_micro'
                event['new_micro_size'] = micro
            elif not per_pair:
                per_pair = True
                event['action'] = 'per_pair'
            else:
                event['action'] = 'fail'
                oom_events.append(event)
                raise
            oom_events.append(event)
            attempt += 1


def _write_adapter_package(target_dir: Path, peft_model, meta: dict, log: dict) -> str:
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
    adapter_sha = sha256_file(adapter_file)
    meta = dict(meta)
    meta['adapter_file'] = adapter_file.name
    meta['adapter_sha256'] = adapter_sha
    meta['complete'] = True
    meta['written_at_utc'] = _utc_now()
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


def _valid_trained_adapter(target_dir: Path, fold: int | None, input_signature: str,
                           data_view_digest: str) -> tuple[bool, dict | None, str]:
    meta_path = target_dir / 'meta.json'
    if not meta_path.is_file():
        return False, None, 'missing_meta'
    try:
        meta = read_json(meta_path)
    except Exception as error:
        return False, None, f'meta_unreadable:{error!r}'
    if not meta.get('complete'):
        return False, meta, 'not_complete'
    if meta.get('input_signature') != input_signature:
        return False, meta, 'input_signature_mismatch'
    if meta.get('data_view_hash') != data_view_digest:
        return False, meta, 'data_view_hash_mismatch'
    if meta.get('fold') != fold:
        return False, meta, 'fold_mismatch'
    adapter_file = target_dir / str(meta.get('adapter_file', ''))
    if not adapter_file.is_file():
        return False, meta, 'missing_adapter_file'
    if sha256_file(adapter_file) != meta.get('adapter_sha256'):
        return False, meta, 'adapter_hash_mismatch'
    if not (target_dir / 'training_log.json').is_file():
        return False, meta, 'missing_training_log'
    return True, meta, 'ok'


def train_adapter(cfg: Mapping[str, Any], source_root: Path | str, root: Path | str,
                  fold: int | None, device: str = 'cuda', resume: bool = True,
                  domains: Sequence[str] | None = None, *,
                  max_steps: int | None = None) -> dict:
    """训练单个外折（或 fold=None 全 Train）的 Hard-Example LoRA 适配器。

    A 只包含 fold != fold（fold=None 为全部 Train）；不读取 B 标签/特征。
    返回摘要字典；产物写在 <root>/adapter/fold{f}/ 或 <root>/adapter/full/。
    """
    t = _require_torch()
    enforce_offline_env()
    acfg = adapter_config(cfg)
    root = Path(root)
    source_root = Path(source_root)
    target_dir = _adapter_dir(root, fold)
    bundle = build_fold_samples(source_root, cfg, fold, domains)
    domain_stats = bundle['domain_stats']
    for domain in bundle['domains']:
        if int(domain_stats[domain]['valid_turns_A']) <= 0:
            raise ValueError(f'{domain}: A 无有效训练轮次，停止训练')
    marginals = {domain: int(domain_stats[domain]['valid_turns_A'])
                 for domain in bundle['domains']}
    if marginals and max(marginals.values()) <= 0:
        raise ValueError('A 无有效训练轮次')
    from methods import joint_lighton as jl
    model_info = jl.model_identity(dict(cfg))
    input_sig = train_input_signature(bundle, cfg, model_info=model_info, adapter_cfg=acfg)
    if bundle.get('input_signature') != input_sig:
        raise RuntimeError('build_fold_samples 输入签名不一致')
    if resume:
        valid, old_meta, reason = _valid_trained_adapter(
            target_dir, fold, input_sig, bundle['data_view_hash'])
        if valid and old_meta is not None:
            log_path = target_dir / 'training_log.json'
            return {
                'schema': SCHEMA_TRAIN_META, 'fold': fold, 'status': 'resumed',
                'adapter_dir': str(target_dir),
                'adapter_sha256': old_meta['adapter_sha256'],
                'input_signature': input_sig,
                'data_view_hash': bundle['data_view_hash'],
                'a_label_digest': bundle['a_label_digest'],
                'a_conversation_set_hash': bundle['a_conversation_set_hash'],
                'effective_queries': old_meta.get('effective_queries'),
                'counts': old_meta.get('counts'),
                'training_log': read_json(log_path) if log_path.is_file() else None,
                'peak_gpu_gb': old_meta.get('peak_gpu_gb'),
                'seconds': old_meta.get('seconds'),
                'resumed': True,
            }

    started = time.perf_counter()
    tokenizer, model, loaded_info = _load_base_model(cfg, device)
    if t.cuda.is_available():
        t.cuda.reset_peak_memory_stats()
    samples = list(bundle['samples'])
    if not samples:
        raise ValueError('A 没有可训练样本')
    # 确定性打乱（单轮遍历）
    seed = acfg['train']['seed']
    sorted_samples = sorted(samples, key=lambda s: (
        str(s['domain']), str(s['conversation']), int(s['turn']), str(s['topic'])))
    order_rng = np.random.default_rng(seed)
    permutation = order_rng.permutation(len(sorted_samples)).tolist()
    ordered_samples = [sorted_samples[i] for i in permutation]
    order_hash = fingerprint([f"{s['domain']}\x00{s['conversation']}\x00{s['turn']}\x00"
                              f"{s['topic']}" for s in ordered_samples])
    if max_steps is not None:
        ordered_samples = ordered_samples[:max(0, int(max_steps) * acfg['train']['batch_queries'])]
    total_queries = len(ordered_samples)
    n_total_valid = sum(marginals.values())
    if n_total_valid != len(samples):
        raise RuntimeError(f'有效轮统计 {n_total_valid} != 样本轮数 {len(samples)}')
    turn_weights = {
        d: float(n_total_valid) / float(N_DOMAINS * int(marginals[d]))
        for d in bundle['domains']
    }
    first_sample = ordered_samples[0]
    peft_model, validation, mount_info = _validate_and_mount(
        cfg, model, tokenizer, first_sample, device, acfg)
    # 正式训练
    trainable = trainable_parameters(peft_model)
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
        step_loss, micro_final, per_pair = _training_batch_with_fallback(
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
        _move_optimizer_state_none(trainable)
        step_losses.append(float(step_loss))
        if step_index % 10 == 0 or start + batch_queries >= total_queries:
            print(f'TRAIN fold={fold} step {step_index + 1}/{total_optimizer_steps} '
                  f'loss={step_loss:.6f} queries={min(start + batch_queries, total_queries)}/'
                  f'{total_queries}', flush=True)
    train_seconds = time.perf_counter() - train_started
    peak_gpu_gb = (float(t.cuda.max_memory_allocated()) / 1e9
                   if t.cuda.is_available() else 0.0)
    elapsed = time.perf_counter() - started
    peft_model.eval()
    seed = acfg['train']['seed']
    random.seed(seed)
    np.random.seed(seed)
    t.manual_seed(seed)
    if t.cuda.is_available():
        t.cuda.manual_seed_all(seed)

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
        }
    total_groups = sum(len(s['groups']) for s in samples)
    total_negatives = sum(len(g['negatives']) for s in samples for g in s['groups'])
    total_positives = total_groups
    source_counts = {}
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
        'negative_sources': source_counts,
        'domain_valid_turns': marginals,
        'per_domain': per_domain_counts,
    }
    training_log = {
        'schema': 'top100-adapter-training-log-v1',
        'fold': fold,
        'seed': seed,
        'device': device,
        'steps': int(total_optimizer_steps),
        'batches': int(total_optimizer_steps),
        'batch_queries': int(batch_queries),
        'warmup_steps': int(warmup_steps),
        'total_queries': int(n_total_valid),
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
        'order_seed': seed,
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
        'device': device,
        'gpu': gpu_snapshot(),
        'code_sha': _code_sha(),
        'source_sha': _source_sha(),
        'config_sha': config_hashes(cfg)['config_sha'],
        'config_file_sha256': config_hashes(cfg).get('config_file_sha256'),
        'a_label_digest': bundle['a_label_digest'],
        'a_conversation_set_hash': bundle['a_conversation_set_hash'],
        'a_turn_keys_hash': bundle['a_turn_keys_hash'],
        'input_signature': input_sig,
        'data_view_hash': bundle['data_view_hash'],
        'validation': validation,
        'lora_mount': mount_info,
        'peft_version': getattr(peft, '__version__', None),
        'deps_dir': acfg['deps_dir'],
        'model_loaded': loaded_info,
        'samples_stats': bundle['stats'],
        'domain_stats': domain_stats,
    }
    meta = {
        'schema': SCHEMA_TRAIN_META,
        'fold': fold,
        'adapter_dir': str(target_dir),
        'adapter_sha256': None,  # 由 save 后回填
        'adapter_file': None,
        'complete': False,
        'input_signature': input_sig,
        'data_view_hash': bundle['data_view_hash'],
        'a_label_digest': bundle['a_label_digest'],
        'a_conversation_set_hash': bundle['a_conversation_set_hash'],
        'a_turn_keys_hash': bundle['a_turn_keys_hash'],
        'effective_queries': int(n_total_valid),
        'counts': counts,
        'seconds': float(elapsed),
        'peak_gpu_gb': float(peak_gpu_gb),
        'device': device,
        'gpu': gpu_snapshot(),
        'code_sha': _code_sha(),
        'source_sha': _source_sha(),
        'config_sha': config_hashes(cfg)['config_sha'],
        'config_file_sha256': config_hashes(cfg).get('config_file_sha256'),
        'model': {k: model_info.get(k) for k in
                  ('key', 'repo', 'revision', 'model_sha', 'precision', 'template',
                   'prompt_sha', 'prompt_version')},
        'template': TEMPLATE,
        'prompt_sha': r3p.prompt_sha(TEMPLATE),
        'thinking': THINKING,
        'max_input_tokens': acfg['max_input_tokens'],
        'adapter_cfg': acfg,
        'lora_mount': mount_info,
        'validation_summary': {
            'ok': validation['ok'],
            'zero_vs_base_batch_max_abs_diff': validation['zero_vs_base_batch_max_abs_diff'],
            'batch_single_max_abs_diff': validation['batch_single_max_abs_diff'],
            'left_right_max_abs_diff': validation['left_right_max_abs_diff'],
            'nonzero_grad_params': validation['gradient_step']['nonzero_grad_params'],
            'base_unchanged': validation['gradient_step']['base_unchanged'],
            'adapter_restored': validation['gradient_step']['adapter_restored'],
        },
    }
    adapter_sha = _write_adapter_package(target_dir, peft_model, meta, training_log)
    return {
        'schema': SCHEMA_TRAIN_META, 'fold': fold, 'status': 'trained',
        'adapter_dir': str(target_dir), 'adapter_sha256': adapter_sha,
        'input_signature': input_sig, 'data_view_hash': bundle['data_view_hash'],
        'a_label_digest': bundle['a_label_digest'],
        'a_conversation_set_hash': bundle['a_conversation_set_hash'],
        'effective_queries': int(n_total_valid), 'counts': counts,
        'steps': int(total_optimizer_steps), 'seconds': float(elapsed),
        'peak_gpu_gb': float(peak_gpu_gb), 'resumed': False,
        'training_log': training_log,
    }


# --------------------------------------------------------------------------- 推理打分

def _import_top100():
    try:
        import common.top100 as top100  # type: ignore
    except Exception as error:  # pragma: no cover - 由另一模块提供
        raise RuntimeError('需要 common.top100.load_baseline 才能读取基线前百') from error
    if not hasattr(top100, 'load_baseline'):
        raise RuntimeError('common.top100 缺少 load_baseline')
    return top100


def _as_str_matrix(value: Any, n: int, width: int, name: str) -> list[list[str]]:
    arr = np.asarray(value, dtype=object)
    if arr.shape != (n, width):
        raise ValueError(f'{name} 形状 {arr.shape} != {(n, width)}')
    return [[str(x) for x in row] for row in arr.tolist()]


def _as_int_matrix(value: Any, n: int, width: int, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.shape != (n, width):
        raise ValueError(f'{name} 形状 {arr.shape} != {(n, width)}')
    if not np.issubdtype(arr.dtype, np.integer):
        if not np.equal(arr, np.floor(arr)).all():
            raise ValueError(f'{name} 不是整数')
        arr = arr.astype(np.int64)
    else:
        arr = arr.astype(np.int64)
    return arr


def _load_baseline_domain(source_root: Path | str, split: str, domain: str,
                          cfg: Mapping[str, Any]) -> dict:
    """读取基线前百（懒加载 common.top100.load_baseline）并映射到本域候选/查询。"""
    source_root = Path(source_root)
    top100 = _import_top100()
    rec = top100.load_baseline(source_root, split, domain, dict(cfg))
    if not isinstance(rec, Mapping):
        raise TypeError('load_baseline 返回值必须是字典')
    queries_all = _load_queries_table(source_root, split, domain)
    pool_size = int((cfg.get('candidate') or {}).get('pool_size', 150))
    cands_all, docs_all = _load_candidates_domain(source_root, split, domain,
                                                  queries_all, pool_size)
    topics = [str(t) for t in _listify(rec.get('topics'))]
    n = len(topics)
    if n == 0 or len(set(topics)) != n:
        raise ValueError(f'{domain}/{split}: 基线 topics 为空或重复')
    q_by_topic = {q['topic']: q for q in queries_all}
    if set(topics) != set(q_by_topic):
        raise ValueError(f'{domain}/{split}: 基线 topics 与查询表不一致')
    base_index = _as_int_matrix(rec.get('base_index'), n, 100, 'base_index')
    if np.any(base_index < 0) or np.any(base_index >= pool_size):
        raise ValueError(f'{domain}/{split}: base_index 越界')
    for i in range(n):
        if len(set(base_index[i].tolist())) != 100:
            raise ValueError(f'{domain}/{split}/{topics[i]}: base_index 有重复')
    q_index = {q['topic']: i for i, q in enumerate(queries_all)}
    # 候选列顺序核对（候选表可能按 queries 顺序）
    if rec.get('docs150') is not None:
        docs150 = _as_str_matrix(rec['docs150'], n, pool_size, 'docs150')
        for i, t in enumerate(topics):
            if docs150[i] != docs_all[q_index[t]]:
                raise ValueError(f'{domain}/{split}/{t}: docs150 与候选表顺序不一致')
    doc_ids_rec = rec.get('doc_ids')
    if doc_ids_rec is not None:
        doc_ids = _as_str_matrix(doc_ids_rec, n, 100, 'doc_ids')
    else:
        doc_ids = []
    rec_conversation = listify_or_none(rec.get('conversation'))
    rec_turn = listify_or_none(rec.get('turn'))
    rec_fold = listify_or_none(rec.get('fold'))
    if rec_conversation is not None and len(rec_conversation) != n:
        raise ValueError('基线 conversation 长度不一致')
    if rec_turn is not None and len(rec_turn) != n:
        raise ValueError('基线 turn 长度不一致')
    if rec_fold is not None and len(rec_fold) != n:
        raise ValueError('基线 fold 长度不一致')
    conversation, turn, fold = [], [], []
    for i, t in enumerate(topics):
        q = q_by_topic[t]
        conv = str(rec_conversation[i]) if rec_conversation is not None else q['conversation']
        tn = int(rec_turn[i]) if rec_turn is not None else int(q['turn'])
        if conv != q['conversation'] or tn != int(q['turn']):
            raise ValueError(f'{domain}/{split}/{t}: 基线 conversation/turn 与查询表不一致')
        if rec_fold is not None and rec_fold[i] is not None and \
                not (isinstance(rec_fold[i], float) and math.isnan(rec_fold[i])):
            fv = int(rec_fold[i])
        elif split == 'train':
            fv = None
        else:
            fv = -1
        conversation.append(conv)
        turn.append(tn)
        fold.append(fv)
    if split == 'train':
        folds_path = source_root / 'folds/folds.json'
        if folds_path.is_file():
            folds = load_folds(source_root)
            assignment = fold_assignment(folds, domain)
            computed_folds = []
            for conv in conversation:
                if conv not in assignment:
                    raise ValueError(f'{domain}: 基线对话不在折分中: {conv}')
                computed_folds.append(int(assignment[conv]))
            if rec_fold is not None and any(f is not None for f in fold):
                for got, want in zip(fold, computed_folds):
                    if got != want:
                        raise ValueError(f'{domain}: 基线 fold 与 folds.json 不一致')
            fold = computed_folds
        else:
            if any(f is None for f in fold):
                raise FileNotFoundError(f'缺少折分文件: {folds_path}')
    rows = []
    for i, t in enumerate(topics):
        qi = q_index[t]
        q = q_by_topic[t]
        docs_i = docs_all[qi]
        bi = base_index[i].tolist()
        expected_docs = [docs_i[j] for j in bi]
        if doc_ids_rec is not None:
            if doc_ids[i] != expected_docs:
                raise ValueError(f'{domain}/{split}/{t}: 基线 doc_ids 与 docs150/base_index 不一致')
        rows.append({
            'topic': t, 'domain': domain, 'conversation': conversation[i],
            'turn': turn[i], 'fold': fold[i], 'query': q['query'],
            'history': q['history'], 'doc_ids': expected_docs,
            'base_index': list(bi), 'query_index': qi,
        })
    # 读取 BGE best chunk / 排名并核对 features_lighton
    bge = _load_bge_arrays(source_root, split, domain, queries_all, pool_size,
                           cands_all, docs_all)
    feats_path = source_root / 'shared' / split / domain / 'features_lighton.npz'
    if feats_path.is_file():
        features = _load_features_lighton(source_root, split, domain, queries_all,
                                          pool_size, docs_all)
        if features['best_chunk'] is not None and \
                not np.array_equal(features['best_chunk'], bge['full_best_chunk']):
            raise ValueError(f'{domain}/{split}: features_lighton.best_chunk 与 '
                             f'bge_candidate_scores.full_best_chunk 不一致')
    for i, row in enumerate(rows):
        qi = row['query_index']
        bi = row['base_index']
        chunks = bge['full_best_chunk'][qi, bi]
        if bge['text_sha'] is not None:
            shas = [bge['text_sha'][qi][j] for j in bi]
        else:
            shas = [None] * 100
        row['chunks'] = [int(x) for x in chunks.tolist()]
        row['text_shas'] = shas
    return {'split': split, 'domain': domain, 'rows': rows}


def _listify(value: Any) -> list:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    raise ValueError(f'需要数组/列表，收到 {type(value)}')


def listify_or_none(value: Any) -> list | None:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    raise ValueError(f'需要数组/列表，收到 {type(value)}')


def _baseline_rows_hash(rows: Sequence[Mapping[str, Any]]) -> str:
    payload = []
    for r in rows:
        payload.append({
            'topic': str(r['topic']), 'domain': str(r['domain']),
            'conversation': str(r['conversation']), 'turn': int(r['turn']),
            'query': str(r['query']), 'history': str(r.get('history', '') or ''),
            'doc_ids': [str(d) for d in r['doc_ids']],
            'base_index': [int(x) for x in r['base_index']],
        })
    return fingerprint(payload)


def _load_inference_model(cfg: Mapping[str, Any], target_dir: Path, meta: Mapping[str, Any],
                          device: str, tokenizer=None):
    """加载底模并挂载已保存 LoRA（eval、冻结、离线）。"""
    t = _require_torch()
    peft_mod = _require_peft(cfg)
    if tokenizer is None:
        tokenizer = _load_tokenizer_only(cfg)
    _tok2, base_model, _loaded = _load_base_model(cfg, device)
    _set_use_cache_false(base_model)
    for _name, param in base_model.named_parameters():
        param.requires_grad = False
    adapter_file = target_dir / str(meta.get('adapter_file', ''))
    if not adapter_file.is_file():
        raise FileNotFoundError(f'适配器文件缺失: {adapter_file}')
    if sha256_file(adapter_file) != meta.get('adapter_sha256'):
        raise RuntimeError('适配器文件哈希与 meta 不一致')
    try:
        model = peft_mod.PeftModel.from_pretrained(
            base_model, str(target_dir), is_trainable=False, local_files_only=True)
    except TypeError:
        # 兼容不接受 local_files_only 关键字的 PEFT 版本；仍是离线环境
        model = peft_mod.PeftModel.from_pretrained(
            base_model, str(target_dir), is_trainable=False)
    model.eval()
    for _name, param in model.named_parameters():
        param.requires_grad = False
    _set_use_cache_false(model)
    mounted = _mounted_lora_modules(model)
    expected = meta.get('lora_mount', {}).get('post', {}).get('mounted_count')
    if expected is not None and len(mounted) != int(expected):
        raise RuntimeError(f'推理挂载 LoRA 数量 {len(mounted)} != 记录 {expected}')
    return tokenizer, model


def _score_signature(cfg: Mapping[str, Any], model_info: Mapping[str, Any],
                     adapter_sha256: str, split: str, domain: str, fold: int | None,
                     baseline_hash: str, inputs_hash: str,
                     acfg: Mapping[str, Any] | None = None) -> str:
    acfg = dict(acfg or adapter_config(cfg))
    hashes = config_hashes(cfg)
    return fingerprint({
        'schema': SCHEMA_SCORE_META,
        'split': split, 'domain': domain, 'fold': fold,
        'baseline_hash': baseline_hash, 'inputs_hash': inputs_hash,
        'adapter_sha256': adapter_sha256,
        'model_key': model_info.get('key'), 'model_repo': model_info.get('repo'),
        'model_revision': model_info.get('revision'), 'model_sha': model_info.get('model_sha'),
        'template': TEMPLATE, 'prompt_sha': r3p.prompt_sha(TEMPLATE),
        'prompt_version': r3p.PROMPT_VERSION, 'thinking': THINKING,
        'max_input_tokens': acfg['max_input_tokens'],
        'config_sha': hashes['config_sha'],
        'code_sha': _code_sha(), 'source_sha': _source_sha(),
    })


def _prepare_score_domain(cfg: Mapping[str, Any], source_root: Path, domain: str,
                          split: str, fold: int | None, tokenizer,
                          adapter_sha: str, model_info: Mapping[str, Any],
                          acfg: Mapping[str, Any]) -> dict:
    baseline = _load_baseline_domain(source_root, split, domain, cfg)
    rows = baseline['rows']
    if split == 'train' and fold is not None:
        rows = [r for r in rows if int(r['fold']) == int(fold)]
        if not rows:
            raise ValueError(f'{domain}: fold={fold} 没有 B 留出行')
    elif fold is not None:
        raise ValueError('Dev 评分不应传 fold')
    corpus_ids, corpus_texts, resolver = _load_corpus_and_resolver(
        source_root, domain, dict(cfg))
    text_by_id = {str(d): t for d, t in zip(corpus_ids, corpus_texts)}
    max_tokens = acfg['max_input_tokens']
    passage_cache: dict[tuple[str, int], tuple[str, str]] = {}
    prepared_rows = []
    prompt_tokens_total = 0
    truncated_pairs = 0
    trunc_counts = {'history': 0, 'passage': 0, 'query': 0}
    input_row_shas = []
    for row in rows:
        prompts = []
        prompt_input_shas = []
        for doc_id, chunk, supplied_sha in zip(row['doc_ids'], row['chunks'],
                                               row['text_shas']):
            key = (doc_id, int(chunk))
            cached = passage_cache.get(key)
            if cached is None:
                if doc_id not in text_by_id:
                    raise ValueError(f'{domain}/{split}/{row["topic"]}: 文档不在语料 {doc_id}')
                passage, source = resolver.resolve(doc_id, int(chunk))
                sha = _text_sha(passage)
                if supplied_sha and str(supplied_sha) != sha:
                    raise ValueError(f'{doc_id}: 候选 bge_text_sha 与回取片段哈希不一致')
                passage_cache[key] = (passage, sha)
            else:
                passage, sha = cached
            prompt, flags = build_pair_prompt(tokenizer, {
                'query': row['query'], 'history': row['history']}, passage, max_tokens)
            p_sha = fingerprint([int(x) for x in prompt['input_ids']])
            prompt_input_shas.append(p_sha)
            prompt_tokens_total += len(prompt['input_ids'])
            flag_int = _flags_to_int(flags)
            if flag_int:
                truncated_pairs += 1
                flags_for_counts = {
                    'history': flags.get('history_truncated'),
                    'passage': flags.get('passage_truncated'),
                    'query': flags.get('query_truncated'),
                }
                for k, v in flags_for_counts.items():
                    if v:
                        trunc_counts[k] += 1
            prompts.append({
                'input_ids': [int(x) for x in prompt['input_ids']],
                'text': prompt.get('text', ''),
                'input_sha': p_sha, 'trunc_flags': flag_int,
                'doc_id': doc_id, 'best_chunk': int(chunk), 'text_sha': sha,
            })
        row_input_sha = fingerprint(prompt_input_shas)
        input_row_shas.append(row_input_sha)
        prepared_rows.append({
            'topic': row['topic'], 'conversation': row['conversation'],
            'turn': int(row['turn']), 'fold': row['fold'],
            'doc_ids': list(row['doc_ids']), 'base_index': list(row['base_index']),
            'prompts': prompts, 'input_row_sha': row_input_sha,
            'query': row['query'], 'history': row['history'],
        })
    baseline_hash = _baseline_rows_hash(rows)
    inputs_hash = fingerprint(input_row_shas)
    signature = _score_signature(cfg, model_info, adapter_sha, split, domain, fold,
                                 baseline_hash, inputs_hash, acfg)
    return {
        'rows': prepared_rows, 'baseline_hash': baseline_hash,
        'inputs_hash': inputs_hash, 'signature': signature,
        'topics': [r['topic'] for r in prepared_rows],
        'prompt_tokens_total': prompt_tokens_total,
        'truncated_pairs': truncated_pairs, 'trunc_counts': trunc_counts,
        'input_row_shas': input_row_shas,
    }


def _score_prepared_domain(prepared: Mapping[str, Any], model, tokenizer, device: str,
                           adapter_sha: str, acfg: Mapping[str, Any]) -> dict:
    """eval/no_grad 下对行内 100 篇打分；OOM 自动减半 batch。"""
    t = _require_torch()
    if model is not None:
        model.eval()
    rows = prepared['rows']
    n_rows = len(rows)
    raw_scores = np.zeros((n_rows, 100), dtype=np.float32)
    batch_size = int(acfg['score_batch_size'])
    current_batch = max(1, batch_size)
    oom_events: list[dict] = []
    cache: dict[str, float] = {}
    cache_hits = 0
    computed_pairs = 0
    batch_sizes_used = []
    batch_fallback = False
    with t.no_grad():
        for row_index, row in enumerate(rows):
            prompts = row['prompts']
            scores = [None] * 100
            pending: list[tuple[int, dict]] = []
            for doc_index, prompt in enumerate(prompts):
                key = prompt['input_sha']
                if key in cache:
                    scores[doc_index] = cache[key]
                    cache_hits += 1
                else:
                    pending.append((doc_index, prompt))
            pos = 0
            while pos < len(pending):
                chunk = pending[pos:pos + current_batch]
                chunk_prompts = [p for _, p in chunk]
                try:
                    vals = _score_prompts_tensor(model, tokenizer, chunk_prompts, device,
                                                 padding_side='right')
                except Exception as error:
                    if not _is_oom(error):
                        raise
                    if current_batch == 1:
                        raise
                    if t.cuda.is_available():
                        t.cuda.empty_cache()
                    gc.collect()
                    oom_events.append({'row': row_index, 'batch': current_batch,
                                       'action': 'halve', 'error': str(error)[:200]})
                    current_batch = max(1, current_batch // 2)
                    batch_fallback = True
                    continue
                batch_sizes_used.append(len(chunk))
                vals_list = [float(x) for x in vals.detach().float().cpu().tolist()]
                if not all(math.isfinite(x) for x in vals_list):
                    raise RuntimeError('推理输出非有限分数')
                for (doc_index, prompt), value in zip(chunk, vals_list):
                    cache[prompt['input_sha']] = value
                    scores[doc_index] = value
                computed_pairs += len(chunk)
                pos += len(chunk)
            if any(x is None for x in scores):
                raise RuntimeError('内部错误：存在未打分文档')
            raw_scores[row_index] = np.asarray(scores, dtype=np.float32)
    if not np.isfinite(raw_scores).all():
        raise RuntimeError('raw_score 含非有限值')
    return {
        'raw_score': raw_scores, 'cache_hits': int(cache_hits),
        'computed_pairs': int(computed_pairs), 'oom_events': oom_events,
        'batch_fallback': bool(batch_fallback),
        'batch_sizes_used': sorted(set(batch_sizes_used)),
    }


def _score_output_paths(root: Path, split: str, domain: str,
                        fold: int | None) -> tuple[Path, Path]:
    root = Path(root)
    if split == 'train':
        if fold is None:
            raise ValueError('Train 打分需要 fold')
        base = root / 'adapter_t' / 'train' / f'fold{int(fold)}'
    else:
        base = root / 'adapter_t' / 'dev'
    return base / f'{domain}.npz', base / f'{domain}.meta.json'


def _adapter_meta_and_sha(target_dir: Path, fold: int | None) -> tuple[dict, str]:
    meta_path = target_dir / 'meta.json'
    if not meta_path.is_file():
        raise FileNotFoundError(f'缺少适配器 meta（先训练）: {meta_path}')
    meta = read_json(meta_path)
    if not meta.get('complete'):
        raise RuntimeError(f'适配器训练未完成: {target_dir}')
    if meta.get('fold') != fold:
        raise RuntimeError(f'适配器 fold={meta.get("fold")} 与请求 fold={fold} 不一致')
    adapter_file = target_dir / str(meta.get('adapter_file', ''))
    if not adapter_file.is_file():
        raise FileNotFoundError(f'适配器文件缺失: {adapter_file}')
    sha = sha256_file(adapter_file)
    if sha != meta.get('adapter_sha256'):
        raise RuntimeError('适配器文件哈希与 meta 不一致')
    return meta, sha


def _score_domain_with_adapter(cfg: Mapping[str, Any], source_root: Path, root: Path,
                               domain: str, split: str, fold: int | None,
                               target_dir: Path, adapter_meta: Mapping[str, Any],
                               adapter_sha: str, tokenizer, device: str,
                               resume: bool, get_model,
                               extra_meta: Mapping[str, Any] | None = None) -> dict:
    acfg = adapter_config(cfg)
    from methods import joint_lighton as jl
    model_info = jl.model_identity(dict(cfg))
    started = time.perf_counter()
    prepared = _prepare_score_domain(cfg, source_root, domain, split, fold, tokenizer,
                                     adapter_sha, model_info, acfg)
    npz_path, meta_path = _score_output_paths(root, split, domain, fold)
    if resume:
        valid, reasons = verify_score_cache(
            npz_path, meta_path, prepared['signature'], adapter_sha,
            expected_shape=(len(prepared['rows']), 100),
            expected_topics=prepared['topics'], require_complete=True)
        if valid:
            old_meta = read_json(meta_path)
            return {
                'domain': domain, 'split': split, 'fold': fold,
                'status': 'resumed', 'npz': str(npz_path), 'meta': str(meta_path),
                'turns': len(prepared['rows']),
                'signature': prepared['signature'],
                'adapter_sha256': adapter_sha,
                'seconds': 0.0, 'peak_gpu_gb': 0.0, 'cache_hits': old_meta.get('cache_hits', 0),
                'resumed': True,
            }
    model = get_model()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    scored = _score_prepared_domain(prepared, model, tokenizer, device, adapter_sha, acfg)
    peak_gpu_gb = (float(torch.cuda.max_memory_allocated()) / 1e9
                   if torch is not None and torch.cuda.is_available() else 0.0)
    rows = prepared['rows']
    n = len(rows)
    topics = np.asarray([r['topic'] for r in rows], dtype=str)
    conversations = np.asarray([r['conversation'] for r in rows], dtype=str)
    turns = np.asarray([r['turn'] for r in rows], dtype=np.int32)
    folds = np.asarray([int(r['fold']) if r['fold'] is not None else -1
                        for r in rows], dtype=np.int32)
    doc_ids = np.asarray([r['doc_ids'] for r in rows], dtype=str)
    base_index = np.asarray([r['base_index'] for r in rows], dtype=np.int32)
    input_row_sha = np.asarray(prepared['input_row_shas'], dtype=str)
    raw_score = scored['raw_score'].astype(np.float32)
    atomic_npz(
        npz_path,
        topics=topics, conversation=conversations, turn=turns, fold=folds,
        doc_ids=doc_ids, base_index=base_index, raw_score=raw_score,
        input_row_sha=input_row_sha,
        signature=np.asarray(prepared['signature']),
    )
    npz_sha = sha256_file(npz_path)
    seconds = time.perf_counter() - started
    meta = {
        'schema': SCHEMA_SCORE_META,
        'split': split, 'domain': domain, 'fold': fold,
        'adapter_dir': str(target_dir),
        'adapter_sha256': adapter_sha,
        'signature': prepared['signature'],
        'baseline_hash': prepared['baseline_hash'],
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
        'gpu': gpu_snapshot(),
        'code_sha': _code_sha(),
        'source_sha': _source_sha(),
        'config_sha': config_hashes(cfg)['config_sha'],
        'model': {k: model_info.get(k) for k in
                  ('key', 'repo', 'revision', 'model_sha', 'precision', 'template',
                   'prompt_sha', 'prompt_version')},
        'template': TEMPLATE,
        'prompt_sha': r3p.prompt_sha(TEMPLATE),
        'thinking': THINKING,
        'max_input_tokens': acfg['max_input_tokens'],
        'shape': [int(n), 100],
        'npz_sha256': npz_sha,
        'complete': True,
        'written_at_utc': _utc_now(),
    }
    if extra_meta:
        meta.update(dict(extra_meta))
    atomic_json(meta_path, meta)
    return {
        'domain': domain, 'split': split, 'fold': fold, 'status': 'scored',
        'npz': str(npz_path), 'meta': str(meta_path), 'turns': int(n),
        'signature': prepared['signature'], 'adapter_sha256': adapter_sha,
        'seconds': float(seconds), 'peak_gpu_gb': float(peak_gpu_gb),
        'cache_hits': int(scored['cache_hits']), 'resumed': False,
        'counts': meta['counts'],
    }


def score_fold_train(cfg: Mapping[str, Any], source_root: Path | str, root: Path | str,
                     fold: int, device: str = 'cuda', domains: Sequence[str] | None = None,
                     resume: bool = True) -> dict:
    """只对 B(fold==f) 每轮基线前 100 篇打分，写 <root>/adapter_t/train/fold{f}/<domain>.npz。"""
    _require_torch()
    enforce_offline_env()
    root = Path(root)
    source_root = Path(source_root)
    fold = int(fold)
    domain_list = _cfg_domains(cfg, domains)
    target_dir = _adapter_dir(root, fold)
    adapter_meta, adapter_sha = _adapter_meta_and_sha(target_dir, fold)
    tokenizer = _load_tokenizer_only(cfg)
    model_holder: dict[str, Any] = {}

    def get_model():
        if 'model' not in model_holder:
            _tok, model = _load_inference_model(cfg, target_dir, adapter_meta, device,
                                                tokenizer=tokenizer)
            model_holder['model'] = model
        return model_holder['model']

    results = []
    for domain in domain_list:
        results.append(_score_domain_with_adapter(
            cfg, source_root, root, domain, 'train', fold, target_dir, adapter_meta,
            adapter_sha, tokenizer, device, resume, get_model))
    if 'model' in model_holder:
        del model_holder['model']
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {
        'action': 'score-fold', 'split': 'train', 'fold': fold,
        'adapter_sha256': adapter_sha, 'domains': domain_list,
        'results': results,
    }


# --------------------------------------------------------------------------- 合并五折 Train 分数

def merge_train_scores(cfg: Mapping[str, Any], source_root: Path | str, root: Path | str,
                       domains: Sequence[str] | None = None) -> dict:
    """合并五折 Train 适配器分数为 <root>/adapter_t/train/<domain>.npz（N×100）。

    校验每折覆盖、重复/缺失、基线行序、签名、适配器哈希与 NPZ 文件哈希；
    任何不一致直接报错，不静默补零。
    """
    enforce_offline_env()
    from methods import joint_lighton as jl
    root = Path(root)
    source_root = Path(source_root)
    domain_list = _cfg_domains(cfg, domains)
    acfg = adapter_config(cfg)
    model_info = jl.model_identity(dict(cfg))
    folds_path = source_root / 'folds/folds.json'
    if not folds_path.is_file():
        raise FileNotFoundError(f'缺少折分文件: {folds_path}')
    folds = load_folds(source_root)
    n_folds = int(folds['n_folds'])
    all_results = []
    for domain in domain_list:
        started = time.perf_counter()
        baseline = _load_baseline_domain(source_root, 'train', domain, cfg)
        rows_all = baseline['rows']
        n_total = len(rows_all)
        if n_total == 0:
            raise ValueError(f'{domain}: 基线 Train 为空')
        assignment = fold_assignment(folds, domain)
        for r in rows_all:
            conv = str(r['conversation'])
            if conv not in assignment:
                raise ValueError(f'{domain}: 对话不在折分中: {conv}')
            want = int(assignment[conv])
            if r['fold'] is not None and int(r['fold']) != want:
                raise ValueError(f'{domain}/{r["topic"]}: 基线 fold 与 folds.json 不一致')
        by_topic: dict[str, tuple] = {}
        fold_meta_summary = {}
        for f in range(n_folds):
            rows_f = [r for r in rows_all if int(assignment[str(r['conversation'])]) == f]
            target_dir = _adapter_dir(root, f)
            adapter_meta, adapter_sha = _adapter_meta_and_sha(target_dir, f)
            npz_path, meta_path = _score_output_paths(root, 'train', domain, f)
            if not npz_path.is_file() or not meta_path.is_file():
                raise FileNotFoundError(
                    f'{domain}: 缺少 fold{f} 适配器打分文件: {npz_path}')
            smeta = read_json(meta_path)
            if smeta.get('schema') != SCHEMA_SCORE_META:
                raise RuntimeError(f'{meta_path}: schema 错误')
            if smeta.get('split') != 'train' or smeta.get('domain') != domain or \
                    smeta.get('fold') != f:
                raise RuntimeError(f'{meta_path}: split/domain/fold 不匹配')
            if not smeta.get('complete'):
                raise RuntimeError(f'{meta_path}: 缓存未完成')
            if smeta.get('adapter_sha256') != adapter_sha:
                raise RuntimeError(f'{meta_path}: adapter_sha256 与当前适配器不一致')
            if smeta.get('npz_sha256') != sha256_file(npz_path):
                raise RuntimeError(f'{meta_path}: npz 文件哈希不一致（缓存损坏或被改写）')
            expected_baseline_hash = _baseline_rows_hash(rows_f)
            if smeta.get('baseline_hash') != expected_baseline_hash:
                raise RuntimeError(f'{meta_path}: baseline_hash 不一致（折分/基线变化）')
            with np.load(npz_path, allow_pickle=False) as data:
                for key in ('topics', 'doc_ids', 'base_index', 'raw_score'):
                    if key not in data.files:
                        raise RuntimeError(f'{npz_path}: 缺少数组 {key}')
                topics = [str(x) for x in np.asarray(data['topics']).tolist()]
                doc_ids = _as_str_matrix(data['doc_ids'], len(topics), 100, 'doc_ids')
                base_index = _as_int_matrix(data['base_index'], len(topics), 100,
                                            'base_index')
                raw_score = np.asarray(data['raw_score'], dtype=np.float64)
                if raw_score.shape != (len(topics), 100):
                    raise RuntimeError(f'{npz_path}: raw_score 形状错误')
                if not np.isfinite(raw_score).all():
                    raise RuntimeError(f'{npz_path}: raw_score 含非有限值')
                if 'input_row_sha' not in data.files:
                    raise RuntimeError(f'{npz_path}: 缺少 input_row_sha')
                input_row_sha = [str(x) for x in
                                 np.asarray(data['input_row_sha']).tolist()]
                if 'signature' in data.files:
                    npz_sig = str(np.asarray(data['signature']).reshape(-1)[0])
                    if npz_sig != smeta.get('signature'):
                        raise RuntimeError(f'{npz_path}: signature 数组与 meta 不一致')
            if len(topics) != len(rows_f):
                raise RuntimeError(f'{npz_path}: 行数 {len(topics)} != 折内行数 {len(rows_f)}')
            expected_topics = [r['topic'] for r in rows_f]
            if topics != expected_topics:
                raise RuntimeError(f'{npz_path}: topics 顺序与基线折内行序不一致')
            inputs_hash = fingerprint(input_row_sha)
            if smeta.get('inputs_hash') != inputs_hash:
                raise RuntimeError(f'{meta_path}: inputs_hash 与 NPZ 不一致')
            expected_sig = _score_signature(
                cfg, model_info, adapter_sha, 'train', domain, f,
                expected_baseline_hash, inputs_hash, acfg)
            if smeta.get('signature') != expected_sig:
                raise RuntimeError(f'{meta_path}: 打分签名与当前协议/输入不一致')
            for i, row in enumerate(rows_f):
                top = row['topic']
                if top in by_topic:
                    raise RuntimeError(f'{domain}: 跨折 topic 重复: {top}')
                if doc_ids[i] != list(row['doc_ids']):
                    raise RuntimeError(f'{domain}/{top}: doc_ids 与基线不一致')
                if base_index[i].tolist() != [int(x) for x in row['base_index']]:
                    raise RuntimeError(f'{domain}/{top}: base_index 与基线不一致')
                if expected_topics[i] != top:
                    raise RuntimeError(f'{domain}: topics 行序错位')
                by_topic[top] = (doc_ids[i], base_index[i].tolist(),
                                 raw_score[i].tolist(), input_row_sha[i])
            fold_meta_summary[str(f)] = {
                'adapter_sha256': adapter_sha,
                'signature': expected_sig,
                'baseline_hash': expected_baseline_hash,
                'inputs_hash': inputs_hash,
                'turns': len(rows_f),
                'npz_sha256': smeta.get('npz_sha256'),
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
            if not isinstance(entry, tuple):
                raise RuntimeError(f'{domain}: 合并行缺失或重复: {row["topic"]}')
            docs_i, bi, scores_i, in_sha = entry
            merged_doc_ids[i] = docs_i
            merged_base_index[i] = np.asarray(bi, dtype=np.int32)
            merged_raw[i] = np.asarray(scores_i, dtype=np.float32)
            merged_input_sha[i] = in_sha
            merged_fold[i] = int(row['fold'])
            merged_conv[i] = str(row['conversation'])
            merged_turn[i] = int(row['turn'])
            if [str(d) for d in docs_i] != [str(d) for d in row['doc_ids']]:
                raise RuntimeError(f'{domain}/{row["topic"]}: 合并 doc_ids 不一致')
        merged_doc_ids = merged_doc_ids.astype(str)
        merged_input_sha = merged_input_sha.astype(str)
        merged_conv = merged_conv.astype(str)
        topics_arr = np.asarray([r['topic'] for r in rows_all], dtype=str)
        baseline_hash = _baseline_rows_hash(rows_all)
        array_hash = fingerprint({
            'topics': topics_arr.tolist(),
            'doc_ids': merged_doc_ids.tolist(),
            'base_index': merged_base_index.astype(int).tolist(),
            'raw_score': [round(float(x), 6) for x in merged_raw.reshape(-1).tolist()],
            'fold': merged_fold.astype(int).tolist(),
            'input_row_sha': merged_input_sha.tolist(),
        })
        merged_signature = fingerprint({
            'schema': SCHEMA_MERGE_META, 'split': 'train', 'domain': domain,
            'baseline_hash': baseline_hash, 'folds': fold_meta_summary,
            'array_hash': array_hash,
        })
        out_npz = root / 'adapter_t' / 'train' / f'{domain}.npz'
        out_meta = root / 'adapter_t' / 'train' / f'{domain}.meta.json'
        atomic_npz(
            out_npz,
            topics=topics_arr, conversation=merged_conv, turn=merged_turn,
            fold=merged_fold, doc_ids=merged_doc_ids,
            base_index=merged_base_index, raw_score=merged_raw,
            input_row_sha=merged_input_sha,
            signature=np.asarray(merged_signature),
        )
        merged_npz_sha = sha256_file(out_npz)
        meta = {
            'schema': SCHEMA_MERGE_META,
            'split': 'train', 'domain': domain,
            'signature': merged_signature,
            'merged_signature': merged_signature,
            'counts': {'turns': int(n_total), 'pairs': int(n_total * 100),
                       'folds': n_folds, 'computed': int(n_total * 100),
                       'cache_hits': 0},
            'shape': [int(n_total), 100],
            'baseline_hash': baseline_hash,
            'array_hash': array_hash,
            'folds': fold_meta_summary,
            'topics_hash': fingerprint(topics_arr.tolist()),
            'npz_sha256': merged_npz_sha,
            'seconds': float(time.perf_counter() - started),
            'code_sha': _code_sha(),
            'source_sha': _source_sha(),
            'config_sha': config_hashes(cfg)['config_sha'],
            'model': {k: model_info.get(k) for k in
                      ('key', 'repo', 'revision', 'model_sha', 'precision', 'template',
                       'prompt_sha', 'prompt_version')},
            'template': TEMPLATE,
            'prompt_sha': r3p.prompt_sha(TEMPLATE),
            'thinking': THINKING,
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
    return {'action': 'merge', 'split': 'train', 'domains': domain_list,
            'results': all_results}


# --------------------------------------------------------------------------- Dev 冻结与重拟合打分

def _collect_hash_values(obj: Any, key_predictor: Callable[[str], bool],
                         out: list[str], depth: int = 0) -> None:
    if depth > 6:
        return
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            k = str(key).lower()
            if key_predictor(k) and isinstance(value, str):
                out.append(value)
            elif isinstance(value, (Mapping, list, tuple)):
                _collect_hash_values(value, key_predictor, out, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            if isinstance(item, (Mapping, list, tuple)):
                _collect_hash_values(item, key_predictor, out, depth + 1)


def _verify_dev_frozen(root: Path | str, cfg: Mapping[str, Any]) -> dict:
    """Dev 前核验 freeze/frozen.json 存在且配置/代码 SHA 与当前一致。"""
    root = Path(root)
    frozen_path = root / 'freeze/frozen.json'
    if not frozen_path.is_file():
        raise RuntimeError('尚未冻结：缺少 freeze/frozen.json，禁止 Dev 打分')
    sidecar = root / 'freeze/frozen.sha256'
    if sidecar.is_file():
        want = sidecar.read_text(encoding='utf-8').strip()
        if sha256_file(frozen_path) != want:
            raise RuntimeError('frozen.json 哈希与 freeze/frozen.sha256 不一致')
    frozen = read_json(frozen_path)
    if not isinstance(frozen, Mapping):
        raise RuntimeError('freeze/frozen.json 格式错误')
    config_values: list[str] = []
    code_values: list[str] = []
    _collect_hash_values(
        frozen,
        lambda k: k in ('config_sha', 'config_sha256', 'config_fingerprint',
                        'config_canonical_sha', 'config_hash', 'config_file_sha256'),
        config_values)
    _collect_hash_values(
        frozen,
        lambda k: k in ('code_sha', 'code_sha256', 'git_sha', 'git_commit',
                        'commit_sha', 'git_head', 'head', 'source_sha'),
        code_values)
    current_config = set(config_hashes(cfg).values())
    current_config.add(fingerprint(cfg))
    config_ok = any(v in current_config for v in config_values)
    if not config_values:
        if isinstance(frozen.get('config'), Mapping):
            config_ok = fingerprint(frozen['config']) == fingerprint(cfg)
        if not config_ok:
            raise RuntimeError('冻结清单缺少配置 SHA，无法校验配置一致性，拒绝 Dev')
    elif not config_ok:
        raise RuntimeError('冻结后配置发生变化：config SHA 不一致，拒绝 Dev')
    current_code = {x for x in (_code_sha(), _source_sha()) if x}
    if not code_values:
        raise RuntimeError('冻结清单缺少代码 SHA，无法校验代码一致性，拒绝 Dev')
    if not any(v in current_code for v in code_values):
        raise RuntimeError('冻结后代码发生变化：code SHA 不一致，拒绝 Dev')
    return {'frozen': dict(frozen), 'frozen_sha256': sha256_file(frozen_path),
            'frozen_path': str(frozen_path)}


def score_dev(cfg: Mapping[str, Any], source_root: Path | str, root: Path | str,
              device: str = 'cuda', domains: Sequence[str] | None = None,
              resume: bool = True, require_frozen: bool = True) -> dict:
    """用全 Train 适配器对 Dev 每轮基线前 100 篇打分，写 <root>/adapter_t/dev/<domain>.npz。

    只使用已存在的 root/models/adapters/full 权重，不在此处训练。
    """
    _require_torch()
    enforce_offline_env()
    root = Path(root)
    source_root = Path(source_root)
    frozen_info = _verify_dev_frozen(root, cfg) if require_frozen else None
    domain_list = _cfg_domains(cfg, domains)
    target_dir = _adapter_dir(root, None)
    adapter_meta, adapter_sha = _adapter_meta_and_sha(target_dir, None)
    tokenizer = _load_tokenizer_only(cfg)
    model_holder: dict[str, Any] = {}

    def get_model():
        if 'model' not in model_holder:
            _tok, model = _load_inference_model(cfg, target_dir, adapter_meta, device,
                                                tokenizer=tokenizer)
            model_holder['model'] = model
        return model_holder['model']

    extra = {'require_frozen': bool(require_frozen)}
    if frozen_info is not None:
        extra['frozen_sha256'] = frozen_info['frozen_sha256']
    results = []
    for domain in domain_list:
        results.append(_score_domain_with_adapter(
            cfg, source_root, root, domain, 'dev', None, target_dir, adapter_meta,
            adapter_sha, tokenizer, device, resume, get_model, extra_meta=extra))
    if 'model' in model_holder:
        del model_holder['model']
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {
        'action': 'score-dev', 'split': 'dev', 'adapter_sha256': adapter_sha,
        'domains': domain_list, 'frozen': frozen_info,
        'require_frozen': bool(require_frozen), 'results': results,
    }


def train_and_score_dev(cfg: Mapping[str, Any], source_root: Path | str, root: Path | str,
                        device: str = 'cuda', domains: Sequence[str] | None = None,
                        resume: bool = True, require_frozen: bool = True) -> dict:
    """A=全部 Train 重拟合一次并给 Dev 打分；默认要求已冻结并核验配置/代码 SHA。"""
    enforce_offline_env()
    frozen_info = _verify_dev_frozen(root, cfg) if require_frozen else None
    train_result = train_adapter(cfg, source_root, root, None, device=device,
                                 resume=resume, domains=domains)
    dev_result = score_dev(cfg, source_root, root, device=device, domains=domains,
                           resume=resume, require_frozen=require_frozen)
    return {'action': 'train-and-score-dev', 'train': train_result, 'dev': dev_result,
            'frozen': frozen_info}


# --------------------------------------------------------------------------- Smoke 与 CLI

def smoke(cfg: Mapping[str, Any], source_root: Path | str, root: Path | str,
          fold: int | None = 0, device: str = 'cuda',
          domains: Sequence[str] | None = None) -> dict:
    """小样检查：加载模型、挂载 LoRA、零初始化一致性、一次训练步梯度，不写正式适配器。"""
    t = _require_torch()
    enforce_offline_env()
    acfg = adapter_config(cfg)
    root = Path(root)
    source_root = Path(source_root)
    started = time.perf_counter()
    smoke_domains = list(domains) if domains else [str(cfg['domains'][0])]
    bundle = build_fold_samples(source_root, cfg, fold, smoke_domains)
    sample = bundle['samples'][0]
    from methods import joint_lighton as jl
    model_info = jl.model_identity(dict(cfg))
    tokenizer, model, loaded_info = _load_base_model(cfg, device)
    peft_model, validation, mount_info = _validate_and_mount(
        cfg, model, tokenizer, sample, device, acfg)
    report = {
        'schema': 'top100-adapter-smoke-v1',
        'fold': fold,
        'sample_topic': sample['topic'],
        'validation': validation,
        'lora_mount': mount_info,
        'model': {k: model_info.get(k) for k in
                  ('key', 'repo', 'revision', 'model_sha', 'precision', 'template',
                   'prompt_sha', 'prompt_version')},
        'model_loaded': loaded_info,
        'code_sha': _code_sha(),
        'source_sha': _source_sha(),
        'config_sha': config_hashes(cfg)['config_sha'],
        'gpu': gpu_snapshot(),
        'device': device,
        'seconds': float(time.perf_counter() - started),
        'written_at_utc': _utc_now(),
    }
    path = root / 'models' / 'adapters' / 'smoke.json'
    atomic_json(path, report)
    del peft_model
    gc.collect()
    if t.cuda.is_available():
        t.cuda.empty_cache()
    return {'action': 'smoke', 'report': str(path), 'validation_ok': validation['ok'],
            'nonzero_grad_params': validation['gradient_step']['nonzero_grad_params'],
            'lora_targets': mount_info['pre']['found_targets'],
            'n_layers': mount_info['pre']['n_layers']}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='百篇候选难负例 LoRA 适配器（本地）')
    parser.add_argument('--config', type=Path, default=None)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--action', required=True,
                        choices=['train-fold', 'score-fold', 'merge', 'train-full',
                                 'score-dev', 'smoke'])
    parser.add_argument('--fold', type=int, default=None)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--domains', nargs='+', default=None)
    parser.add_argument('--resume', action='store_true', default=False)
    args = parser.parse_args(argv)
    if args.config is None:
        candidate = REPO / 'configs/top100_ranking.json'
        cfg_path = candidate if candidate.is_file() else REPO / 'configs/joint_ranking.json'
    else:
        cfg_path = args.config
    cfg = load_cfg(cfg_path)
    enforce_offline_env()
    resume = bool(args.resume)
    if args.action == 'train-fold':
        if args.fold is None:
            raise SystemExit('--action train-fold 需要 --fold')
        result = train_adapter(cfg, args.source_root, args.root, args.fold,
                               device=args.device, resume=resume, domains=args.domains)
    elif args.action == 'score-fold':
        if args.fold is None:
            raise SystemExit('--action score-fold 需要 --fold')
        result = score_fold_train(cfg, args.source_root, args.root, args.fold,
                                  device=args.device, domains=args.domains, resume=resume)
    elif args.action == 'merge':
        result = merge_train_scores(cfg, args.source_root, args.root, domains=args.domains)
    elif args.action == 'train-full':
        result = train_adapter(cfg, args.source_root, args.root, None,
                               device=args.device, resume=resume, domains=args.domains)
    elif args.action == 'score-dev':
        result = score_dev(cfg, args.source_root, args.root, device=args.device,
                           domains=args.domains, resume=resume, require_frozen=True)
    elif args.action == 'smoke':
        fold = args.fold if args.fold is not None else 0
        result = smoke(cfg, args.source_root, args.root, fold=fold, device=args.device,
                       domains=args.domains)
    else:  # pragma: no cover
        raise SystemExit(f'未知 action: {args.action}')
    summary = result
    if isinstance(result, dict) and isinstance(result.get('training_log'), dict):
        log = result['training_log']
        summary = dict(result)
        summary['training_log'] = {
            k: log.get(k) for k in
            ('steps', 'effective_queries', 'loss_mean', 'loss_final', 'seconds',
             'peak_gpu_gb', 'oom', 'fallback')
        }
        summary['training_log']['counts'] = log.get('counts')
    print(json.dumps(summary, ensure_ascii=False, default=str))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
