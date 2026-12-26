"""RETECO 2a 最佳方案消融：P0 缓存条件真实计时与成本测量协议。

做什么：
- 固定抽样：按配置域顺序、每域最多 N 段完整 Train 对话（种子 42），同域
  取全部轮次；所有条件共用同一子集，记录精确样本键哈希与逐域轮数/对话数。
- 同步计时协议：对每个条件分别测量三种情形：
    cold_start   模型冷启动（模型未加载，计时包含加载与本次前向）
    warm_nocache 模型常驻且禁用预测缓存（每次前向都重新计算）
    cache_hit    命中预测缓存（无模型前向，只查缓存并计数）
  固定 10 轮热身，随后 3 次重复；模式次序按确定性交错（拉丁方轮换）安排。
  每次测量前后执行 CUDA 同步并记录墙钟、单请求延迟 p50/p95、固定 batch
  吞吐、调用次数、实际前向对数、token 数、峰值显存、训练/推理时间。
- 计时边界：仅测重排阶段的模型前向与预测缓存命中；输入从已有百篇候选与
  冻结共享分数开始。检索、语料/索引读取、提示分词构造、冻结 LightOn/BGE
  共享打分、树模型输出与最终融合均不计入计时（在结果中显式声明）。
- K 条件核验：对 K-local / K-view 用真实截短输入得到的预测与 S/R 只读缓存
  切片逐项比对（common/policy 数组与容差），并重算统一融合式，确认与 P0
  缓存融合结果一致；缺少真实预测时只记 not_run，绝不估算或伪造。
- 产物：`<root>/bench/bench.json`（schema `top100-ablation-bench-v1`）与
  `<root>/reports/costs_raw.json`（可供 top100_ablation_report 读取）。
  未测/失败/未请求的条件显式写 NA 与原因，不填估算值。
- CLI：`python -m evaluation.top100_ablation_bench --root ... --config ...`
  （也提供 `cli_main`）。默认使用本模块的 `ProjectBenchRunner` 调用项目只读
  模型与提示构造工具；测试通过注入 runner 与合成缓存，不加载任何模型。

关键约束：
- 只读 Train 查询表、S/R 缓存与本地模型；绝不读取 Dev 查询、标签或预测；
- 强制执行离线环境变量；不联网、不调用商业 API；
- 仅写 `<root>/bench` 与 `<root>/reports` 内本模块自己的文件，先写临时文件
  再原子替换；resume 仅复用签名完全一致的已测条件；
- 所有未测项保留 null/NA 与原因，绝不估计或补造测量值。
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import joint as J  # noqa: E402
from common import top100_ablation as C  # noqa: E402
from policy import top100_ablation as F  # noqa: E402

SCHEMA_BENCH = 'top100-ablation-bench-v1'
SCHEMA_COSTS_RAW = 'top100-ablation-costs-raw-v1'
SCHEMA_SAMPLE = 'top100-ablation-bench-sample-v1'
SCHEMA_WORK_SPEC = 'top100-ablation-bench-work-spec-v1'

MODES = ('cold_start', 'warm_nocache', 'cache_hit')
MODE_LABELS_ZH = {
    'cold_start': '模型冷启动',
    'warm_nocache': '模型常驻且禁用预测缓存',
    'cache_hit': '命中预测缓存',
}
MODE_NOTES = {
    'cold_start': '模型未加载；计时包含模型加载/初始化与本次前向，不读预测缓存。',
    'warm_nocache': '模型常驻；禁用预测缓存读取，每对文档均执行真实前向。',
    'cache_hit': '从已填充的预测缓存取值，不执行模型前向；记录命中数。',
}
SCOPE = 'rerank_from_existing_100_candidates_only'
EXCLUDED_STAGES = (
    'retrieval_and_candidate_generation',
    'corpus_index_loading',
    'prompt_tokenization_and_construction',
    'frozen_shared_scoring_p_and_g',
    'tree_model_and_final_fusion_cpu',
    'training',
)
BENCH_BASE_DEPTH = 100
BENCH_VIEW_DEPTH = 30
BENCH_POOL_SIZE = 150
DEFAULT_RAW_ATOL = 1e-3
DEFAULT_FUSION_ATOL = 1e-5
COST_FIELD_NAMES = (
    'train_seconds', 'inference_seconds', 'gpu_hours', 'scored_pairs',
    'peak_memory_mb', 'light_calls', 'cache_hits',
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _compact_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':')).encode('utf-8')


def _seed_u64(parts: Any) -> int:
    """按项目采样约定：紧凑 JSON UTF-8 的 SHA-256 前 8 字节大端无符号整数。"""
    digest = hashlib.sha256(_compact_json(parts)).digest()
    return int.from_bytes(digest[:8], 'big')


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _finite_float(value: Any, name: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f'{name} 必须为数值，收到 {value!r}')
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} 必须为数值，收到 {value!r}') from exc
    if not math.isfinite(out):
        raise ValueError(f'{name} 非有限值: {value!r}')
    if minimum is not None and out < minimum:
        raise ValueError(f'{name}={out} < {minimum}')
    return out


def _as_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or value is None:
        raise ValueError(f'{name} 必须为整数，收到 {value!r}')
    if isinstance(value, (int, np.integer)):
        out = int(value)
    elif isinstance(value, (float, np.floating)) and float(value).is_integer():
        out = int(value)
    elif isinstance(value, str) and value.strip().lstrip('-').isdigit():
        out = int(value.strip())
    else:
        raise ValueError(f'{name} 必须为整数，收到 {value!r}')
    if minimum is not None and out < minimum:
        raise ValueError(f'{name}={out} < {minimum}')
    return out


# --------------------------------------------------------------------------- 样本选择

_WHITELIST_FIELDS = (
    'split', 'domain', 'conversation', 'turn', 'depth', 'topic', 'query', 'history',
)


def _sanitize_query_rows(domain: str, rows: Sequence[Mapping[str, Any]]) -> list[dict]:
    if not rows:
        raise ValueError(f'{domain}: Train 查询表为空，无法抽样')
    out: list[dict] = []
    seen_topics: set[str] = set()
    seen_keys: set[tuple[str, int]] = set()
    for idx, raw in enumerate(rows):
        if not isinstance(raw, Mapping):
            raise ValueError(f'{domain}: 查询行 #{idx} 不是对象')
        split = str(raw.get('split', 'train'))
        if split != 'train':
            raise ValueError(f'{domain}: 查询行 #{idx} split={split!r}，仅允许 train')
        row_domain = str(raw.get('domain', domain))
        if row_domain != domain:
            raise ValueError(f'{domain}: 查询行 #{idx} domain={row_domain!r} 不一致')
        conv = str(raw.get('conversation', ''))
        if not conv:
            raise ValueError(f'{domain}: 查询行 #{idx} conversation 为空')
        turn = _as_int(raw.get('turn'), f'{domain}#{idx}.turn', minimum=0)
        topic = str(raw.get('topic', '') or f'{conv}_turn_{turn}')
        if topic in seen_topics:
            raise ValueError(f'{domain}: 查询 topic 重复: {topic}')
        if (conv, turn) in seen_keys:
            raise ValueError(f'{domain}: 查询 (conversation, turn) 重复: {(conv, turn)}')
        seen_topics.add(topic)
        seen_keys.add((conv, turn))
        depth = _as_int(raw.get('depth', len(out)), f'{domain}#{idx}.depth')
        out.append({
            'split': 'train',
            'domain': domain,
            'conversation': conv,
            'turn': turn,
            'depth': depth,
            'topic': topic,
            'query': str(raw.get('query', '') or ''),
            'history': str(raw.get('history', '') or ''),
        })
    return out


def select_benchmark_sample(cfg: Mapping[str, Any],
                            query_rows_by_domain: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
                            *, max_conversations: int | None = None,
                            seed: int | None = None,
                            query_loader: Callable[[str], Sequence[Mapping[str, Any]]] | None = None
                            ) -> dict:
    """按配置选固定计时样本：每域最多 N 段完整对话（种子 42），保留全部轮次。

    返回对象含 `rows_by_domain`（仅内部使用）与可序列化清单字段；`sample_manifest`
    会剥离逐轮 query/history 原文。样本键哈希仅由 (split, domain, conversation, turn)
    决定，域内对话选择用哈希派生的独立 RNG，不依赖行序与 Python 内置 hash。
    """
    domains = [str(d) for d in (cfg.get('domains') or [])]
    if not domains or len(domains) != len(set(domains)):
        raise ValueError('配置 domains 为空或重复')
    bench = dict(cfg.get('benchmark') or {})
    cfg_max = _as_int(bench.get('conversation_per_domain_max', 10),
                      'benchmark.conversation_per_domain_max', minimum=1)
    if max_conversations is not None:
        override = _as_int(max_conversations, 'max_conversations', minimum=1)
        effective_max = min(override, cfg_max)
    else:
        override = None
        effective_max = cfg_max
    seed_val = _as_int(bench.get('sample_seed', 42) if seed is None else seed,
                       'sample_seed', minimum=0)
    legacy = C.legacy_config(cfg) if hasattr(C, 'legacy_config') else dict(cfg)
    loader = query_loader
    if query_rows_by_domain is None and loader is None:
        def loader(domain: str) -> list[dict]:  # type: ignore[no-redef]
            return J.queries(domain, 'train', legacy)
    rows_by_domain: dict[str, list[dict]] = {}
    conversations_by_domain: dict[str, list[str]] = {}
    turns_by_domain: dict[str, int] = {}
    topics_by_domain: dict[str, list[str]] = {}
    keys: list[dict] = []
    for domain in domains:
        if query_rows_by_domain is not None:
            if domain not in query_rows_by_domain:
                raise ValueError(f'{domain}: 缺少查询表')
            raw_rows = list(query_rows_by_domain[domain])
        else:
            assert loader is not None
            raw_rows = list(loader(domain))
        rows = _sanitize_query_rows(domain, raw_rows)
        grouped: dict[str, list[dict]] = {}
        for row in rows:
            grouped.setdefault(row['conversation'], []).append(row)
        conv_ids = sorted(grouped)
        rng_seed = _seed_u64(['top100-ablation-bench-sample-v1', seed_val, domain])
        rng = np.random.default_rng(rng_seed)
        order = rng.permutation(len(conv_ids))
        chosen = sorted(conv_ids[int(i)] for i in order[:effective_max])
        domain_rows: list[dict] = []
        domain_keys: list[dict] = []
        for conv in chosen:
            conv_rows = sorted(grouped[conv], key=lambda r: (r['turn'], r['topic']))
            domain_rows.extend(conv_rows)
            for row in conv_rows:
                domain_keys.append({
                    'split': 'train', 'domain': domain,
                    'conversation': row['conversation'], 'turn': row['turn'],
                    'topic': row['topic'],
                })
        rows_by_domain[domain] = domain_rows
        conversations_by_domain[domain] = chosen
        turns_by_domain[domain] = len(domain_rows)
        topics_by_domain[domain] = [r['topic'] for r in domain_rows]
        keys.extend(domain_keys)
    key_tuples = [[k['split'], k['domain'], k['conversation'], k['turn']] for k in keys]
    sample_key_hash = J.fingerprint({
        'schema': SCHEMA_SAMPLE,
        'key_fields': ['split', 'domain', 'conversation', 'turn'],
        'keys': key_tuples,
    })
    return {
        'schema': SCHEMA_SAMPLE,
        'split': 'train',
        'seed': seed_val,
        'max_conversations_per_domain': {
            'config': cfg_max, 'requested_override': override,
            'effective': effective_max,
        },
        'domains': domains,
        'domains_count': len(domains),
        'conversations_total': sum(len(v) for v in conversations_by_domain.values()),
        'turns_total': len(keys),
        'conversations_by_domain': conversations_by_domain,
        'turns_by_domain': turns_by_domain,
        'topics_by_domain': topics_by_domain,
        'keys': keys,
        'sample_keys_hash': sample_key_hash,
        'sample_keys_sha256': sample_key_hash,
        'sample_hash': sample_key_hash,
        'rows_by_domain': rows_by_domain,
    }


def sample_manifest(sample: Mapping[str, Any]) -> dict:
    """剥离逐轮 query/history 原文，保留可审计样本清单。"""
    out = {k: v for k, v in sample.items() if k != 'rows_by_domain'}
    out['scope'] = 'train_complete_conversations_only'
    out['no_dev'] = True
    return out


# --------------------------------------------------------------------------- 调度与统计


def build_mode_schedule(seed: int | str, repeats: int,
                        modes: Sequence[str] = MODES) -> list[dict]:
    """确定性交错调度：每轮每模式各出现一次，按轮换拉丁方平衡位置。"""
    repeat_count = _as_int(repeats, 'repeats', minimum=1)
    mode_list = [str(m) for m in modes]
    if not mode_list or len(mode_list) != len(set(mode_list)):
        raise ValueError(f'modes 为空或重复: {mode_list}')
    rng_seed = _seed_u64(['top100-ablation-bench-schedule-v1', seed, repeat_count, mode_list])
    rng = np.random.default_rng(rng_seed)
    base = [mode_list[int(i)] for i in rng.permutation(len(mode_list))]
    schedule: list[dict] = []
    for r in range(repeat_count):
        order = [base[(r + pos) % len(base)] for pos in range(len(base))]
        schedule.append({'repeat': r, 'order': order})
    return schedule


def percentile(values: Sequence[float], q: float) -> float:
    """线性插值百分位（与 numpy.percentile 默认 method='linear' 一致）。"""
    arr = [_finite_float(v, 'values') for v in values]
    if not arr:
        raise ValueError('percentile 需要非空数值序列')
    qv = _finite_float(q, 'q')
    if not (0.0 <= qv <= 100.0):
        raise ValueError(f'q 必须在 0..100，收到 {q}')
    ordered = sorted(arr)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * qv / 100.0
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def summarize_latencies(latencies: Sequence[float]) -> dict:
    """单请求延迟汇总；空序列视为未测量并报错。"""
    arr = [_finite_float(v, 'latency_seconds', minimum=0.0) for v in latencies]
    if not arr:
        raise ValueError('latencies_seconds 为空，无法汇总')
    return {
        'count': len(arr),
        'sum_s': float(sum(arr)),
        'mean_s': float(sum(arr) / len(arr)),
        'min_s': float(min(arr)),
        'max_s': float(max(arr)),
        'p50_s': percentile(arr, 50.0),
        'p95_s': percentile(arr, 95.0),
    }


def _series_stats(values: Sequence[float]) -> dict:
    arr = [float(v) for v in values]
    if not arr:
        return {'count': 0, 'min': None, 'max': None, 'mean': None, 'median': None}
    ordered = sorted(arr)
    return {
        'count': len(ordered),
        'min': float(ordered[0]),
        'max': float(ordered[-1]),
        'mean': float(sum(ordered) / len(ordered)),
        'median': percentile(ordered, 50.0),
    }


def _consistent_int(values: Sequence[Any], name: str) -> dict:
    vals: list[int | None] = []
    for v in values:
        if v is None:
            vals.append(None)
        else:
            vals.append(_as_int(v, name, minimum=0))
    present = [v for v in vals if v is not None]
    if not present:
        return {'value': None, 'consistent': True, 'values': vals, 'missing': True}
    consistent = all(v == present[0] for v in present) and len(present) == len(vals)
    return {
        'value': present[0] if consistent else None,
        'consistent': bool(consistent),
        'values': vals,
        'missing': False,
    }


# --------------------------------------------------------------------------- 工作定义与缓存账本


def condition_work_spec(cfg: Mapping[str, Any], row: Mapping[str, Any]) -> dict:
    """推导一个条件的真实前向工作量：适配器打分深度与各视角打分深度。

    `adapter_norm` 决定 T 端实际读取的 t/p 列数（K-local=k；K-mask 的 norm 仍 100），
    `view_norm` 决定四视角各读取的 v/p 列数（K-view=k）。wT=0 不跑适配器；wE=0
    不跑视角。冻结 x/g/p 与检索/融合均为共享缓存输入，不计入模型前向。
    """
    params = C.resolve_params(cfg, row)
    w_t = float(params['wT'])
    w_e = float(params['wE'])
    adapter_active = w_t != 0.0
    adapter_depth = int(params['adapter_norm']) if adapter_active else 0
    adapter_support = int(params['adapter_support']) if adapter_active else 0
    views = [str(v) for v in params['views']] if w_e != 0.0 else []
    view_depth = int(params['view_norm']) if views else 0
    view_support = int(params['view_support']) if views else 0
    if adapter_active and adapter_support > adapter_depth:
        raise ValueError(f'{row.get("id")}: adapter_support>{adapter_norm} 非法')
    if views and view_support > view_depth:
        raise ValueError(f'{row.get("id")}: view_support>{view_norm} 非法')
    per_turn = adapter_depth + len(views) * view_depth
    return {
        'schema': SCHEMA_WORK_SPEC,
        'scope': SCOPE,
        'adapter': {
            'active': bool(adapter_active),
            'depth_read': int(adapter_depth),
            'support': int(adapter_support),
            'norm': int(params['adapter_norm']) if adapter_active else 0,
        },
        'views': {
            'active': bool(views),
            'keys': views,
            'view_ids': [C.DEFAULT_VIEW_IDS.get(k, k) for k in views],
            'count': len(views),
            'depth_read': int(view_depth),
            'support': int(view_support),
            'norm': int(params['view_norm']) if views else 0,
        },
        'pairs_per_turn': int(per_turn),
        'formula': 'adapter_norm_if_wT_nonzero + selected_views * view_norm_if_wE_nonzero',
        'shared_cached_not_counted': ['x', 'p', 'g', 'candidate_pool', 'frozen_stages'],
    }


def expected_pairs_for_turns(work_spec: Mapping[str, Any], turns: int) -> int:
    n = _as_int(turns, 'turns', minimum=0)
    per_turn = _as_int(work_spec.get('pairs_per_turn'), 'pairs_per_turn', minimum=0)
    return int(n * per_turn)


def check_cache_accounting(mode: str, expected_pairs: int, forward_pairs: Any,
                           cache_hits: Any) -> dict:
    """核对单次测量的缓存/前向账本，防止把缓存命中或估算混入真实前向。"""
    if mode not in MODES:
        raise ValueError(f'未知 mode: {mode}')
    exp_pairs = _as_int(expected_pairs, 'expected_pairs', minimum=0)
    errors: list[str] = []
    if mode in ('cold_start', 'warm_nocache'):
        exp_forward, exp_hits = exp_pairs, 0
    else:
        exp_forward, exp_hits = 0, exp_pairs
    fwd: int | None = None
    if forward_pairs is None:
        errors.append('missing_forward_pairs')
    else:
        try:
            fwd = _as_int(forward_pairs, 'forward_pairs', minimum=0)
        except ValueError as exc:
            errors.append(f'invalid_forward_pairs:{exc}')
        else:
            if fwd != exp_forward:
                errors.append(f'forward_pairs_mismatch:{fwd}!={exp_forward}')
    hits: int | None = None
    if cache_hits is None:
        if mode == 'cache_hit':
            errors.append('missing_cache_hits')
    else:
        try:
            hits = _as_int(cache_hits, 'cache_hits', minimum=0)
        except ValueError as exc:
            errors.append(f'invalid_cache_hits:{exc}')
        else:
            if hits != exp_hits:
                errors.append(f'cache_hits_mismatch:{hits}!={exp_hits}')
    return {
        'mode': mode,
        'ok': not errors,
        'expected_pairs': exp_pairs,
        'expected_forward_pairs': exp_forward,
        'expected_cache_hits': exp_hits,
        'actual_forward_pairs': fwd,
        'actual_cache_hits': hits,
        'errors': errors,
    }


# --------------------------------------------------------------------------- 签名


def protocol_descriptor(cfg: Mapping[str, Any], sample_hash: str,
                        conditions: Sequence[str] | None = None) -> dict:
    bench = dict(cfg.get('benchmark') or {})
    return {
        'schema': SCHEMA_BENCH,
        'scope': SCOPE,
        'config_canonical_sha256': C.config_canonical_sha(cfg),
        'source_folds_sha256': ((cfg.get('source') or {}).get('S') or {}).get('folds_sha256'),
        'sample_hash': str(sample_hash),
        'modes': list(MODES),
        'warmup_rounds': _as_int(bench.get('warmup_rounds', 10), 'warmup_rounds', minimum=0),
        'repeats': _as_int(bench.get('repeats', 3), 'repeats', minimum=1),
        'sample_seed': _as_int(bench.get('sample_seed', 42), 'sample_seed', minimum=0),
        'conversation_per_domain_max': _as_int(
            bench.get('conversation_per_domain_max', 10),
            'conversation_per_domain_max', minimum=1),
        'tolerances': {
            'raw_score_atol': DEFAULT_RAW_ATOL,
            'fusion_score_atol': DEFAULT_FUSION_ATOL,
        },
        'conditions': list(conditions) if conditions is not None else None,
    }


def condition_signature(cfg: Mapping[str, Any], row: Mapping[str, Any],
                        sample_hash: str, *, device: str = 'cuda',
                        code_sha: str | None = None,
                        protocol: Mapping[str, Any] | None = None) -> str:
    rid = str(row['id'])
    proto = dict(protocol or protocol_descriptor(cfg, sample_hash))
    proto.pop('conditions', None)
    params = C.resolve_params(cfg, row)
    work = condition_work_spec(cfg, row)
    return J.fingerprint({
        'schema': 'top100-ablation-bench-condition-signature-v1',
        'protocol': proto,
        'id': rid,
        'priority': row.get('priority'),
        'compute': row.get('compute'),
        'pool': row.get('pool'),
        'params': params,
        'work_spec': work,
        'device': str(device),
        'code_sha': code_sha,
    })


def benchmark_signature(cfg: Mapping[str, Any], sample_hash: str,
                        conditions: Sequence[str] | None = None, *,
                        device: str = 'cuda', code_sha: str | None = None) -> str:
    if conditions is None:
        ids = [str(x) for x in (cfg.get('benchmark') or {}).get('conditions', [])]
    else:
        ids = [str(x) for x in conditions]
    rows = [C.row_by_id(cfg, rid) for rid in ids]
    proto = protocol_descriptor(cfg, sample_hash, conditions=ids)
    return J.fingerprint({
        'schema': 'top100-ablation-bench-signature-v1',
        'protocol': proto,
        'condition_signatures': {
            str(row['id']): condition_signature(cfg, row, sample_hash,
                                                device=device, code_sha=code_sha,
                                                protocol=proto)
            for row in rows
        },
        'device': str(device),
        'code_sha': code_sha,
    })


# --------------------------------------------------------------------------- K 条件核验


def k_verification_spec(cfg: Mapping[str, Any], row: Mapping[str, Any]) -> dict:
    """识别需要截短核验的 K 条件：K-local 与 K-view。"""
    params = C.resolve_params(cfg, row)
    adapter_local = None
    view_local = None
    if float(params['wT']) != 0.0 and int(params['adapter_norm']) < BENCH_BASE_DEPTH:
        adapter_local = int(params['adapter_norm'])
        if int(params['adapter_support']) != adapter_local:
            raise ValueError(f'{row.get("id")}: 截短核验要求 adapter_support==adapter_norm')
    views = [str(v) for v in params['views']] if float(params['wE']) != 0.0 else []
    if views and int(params['view_norm']) < BENCH_VIEW_DEPTH:
        view_local = int(params['view_norm'])
        if int(params['view_support']) != view_local:
            raise ValueError(f'{row.get("id")}: 截短核验要求 view_support==view_norm')
    if adapter_local is not None and view_local is not None:
        kind = 'adapter_and_views_local'
    elif adapter_local is not None:
        kind = 'adapter_local'
    elif view_local is not None:
        kind = 'views_local'
    else:
        kind = None
    return {
        'required': kind is not None,
        'kind': kind,
        'adapter_depth': adapter_local,
        'view_depth': view_local,
        'views': views if view_local is not None else [],
    }


def _sample_topics_by_domain(sample: Mapping[str, Any]) -> dict[str, list[str]]:
    if 'topics_by_domain' in sample:
        return {str(d): [str(t) for t in ts]
                for d, ts in (sample['topics_by_domain'] or {}).items()}
    out: dict[str, list[str]] = {}
    for key in sample.get('keys') or []:
        if isinstance(key, Mapping):
            d = str(key.get('domain'))
            topic = str(key.get('topic') or f"{key.get('conversation')}_turn_{key.get('turn')}")
            out.setdefault(d, []).append(topic)
    if not out:
        raise ValueError('样本缺少 topics_by_domain/keys，无法核验')
    return out


def _cached_sample_slice(inputs: Mapping[str, Any], topics: Sequence[str],
                         domain: str) -> tuple[dict, list[int]]:
    baseline = inputs.get('baseline') if isinstance(inputs, Mapping) else None
    if not isinstance(baseline, Mapping):
        raise ValueError(f'{domain}: 缓存输入缺少 baseline')
    base_topics = [str(t) for t in np.asarray(baseline['topics']).tolist()]
    if len(base_topics) != len(set(base_topics)):
        raise ValueError(f'{domain}: baseline topics 重复')
    index_of = {t: i for i, t in enumerate(base_topics)}
    missing = [t for t in topics if t not in index_of]
    if missing:
        raise ValueError(f'{domain}: 样本 topic 不在 baseline: {missing[:3]}')
    idx = [index_of[t] for t in topics]
    def take(name: str, width: int | None = None) -> np.ndarray:
        arr = np.asarray(inputs[name], dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != len(base_topics):
            raise ValueError(f'{domain}: {name} 形状 {arr.shape} 与 baseline 行数不符')
        if width is not None and arr.shape[1] != width:
            raise ValueError(f'{domain}: {name} 宽度 {arr.shape[1]} != {width}')
        return arr[np.asarray(idx, dtype=np.int64)]
    baseline_slice = {
        'topics': np.asarray(topics, dtype=str),
        'conversation': np.asarray(baseline['conversation'], dtype=str)[idx],
        'turn': np.asarray(baseline['turn'], dtype=np.int64)[idx],
        'fold': np.asarray(baseline['fold'], dtype=np.int64)[idx],
        'base_index': np.asarray(baseline['base_index'], dtype=np.int64)[idx],
        'doc_ids': np.asarray(baseline['doc_ids'], dtype=str)[idx],
        'base_score': np.asarray(baseline['base_score'], dtype=np.float64)[idx],
    }
    arrays = {
        'baseline': baseline_slice,
        'x': take('x', BENCH_BASE_DEPTH),
        'p': take('p', BENCH_BASE_DEPTH),
        't': take('t', BENCH_BASE_DEPTH),
        'g': take('g', BENCH_BASE_DEPTH),
        'views': {
            str(k): np.asarray(v, dtype=np.float64)[np.asarray(idx, dtype=np.int64)]
            for k, v in (inputs.get('views') or {}).items()
        },
    }
    for k, v in arrays['views'].items():
        if v.ndim != 2 or v.shape[0] != len(topics) or v.shape[1] != BENCH_VIEW_DEPTH:
            raise ValueError(f'{domain}: view[{k}] 切片形状错误 {v.shape}')
    return arrays, idx


def _prediction_matrix(pred_domain: Mapping[str, Any], name: str,
                       expected_topics: Sequence[str], depth: int,
                       required: bool = True) -> tuple[np.ndarray | None, list[str]]:
    errors: list[str] = []
    if name not in pred_domain and name.split(':')[0] == 'views':
        # views:<view>
        _, view = name.split(':', 1)
        views = pred_domain.get('views') or {}
        raw = views.get(view)
    else:
        raw = pred_domain.get(name)
    if raw is None:
        if required:
            errors.append(f'missing_prediction:{name}')
        return None, errors
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != len(expected_topics) or arr.shape[1] < depth:
        errors.append(
            f'prediction_shape:{name}:{list(arr.shape)}!=({len(expected_topics)},{depth})')
        return None, errors
    if not np.isfinite(arr).all():
        errors.append(f'prediction_nonfinite:{name}')
        return None, errors
    pred_topics = pred_domain.get('topics')
    if pred_topics is not None:
        topics_list = [str(t) for t in list(pred_topics)]
        if topics_list != list(expected_topics):
            errors.append(f'prediction_topics_mismatch:{name}')
            return None, errors
    return arr[:, :depth], errors


def verify_k_condition(*, cfg: Mapping[str, Any], row: Mapping[str, Any],
                       sample: Mapping[str, Any],
                       cached_by_domain: Mapping[str, Mapping[str, Any]],
                       predictions_by_domain: Mapping[str, Mapping[str, Any]] | None = None,
                       cached_oof_by_domain: Mapping[str, Mapping[str, Any]] | None = None,
                       raw_atol: float = DEFAULT_RAW_ATOL,
                       fusion_atol: float = DEFAULT_FUSION_ATOL) -> dict:
    """纯核验：真实截短预测 vs 缓存切片 + P0 缓存融合一致性。"""
    spec = k_verification_spec(cfg, row)
    rid = str(row['id'])
    if not spec['required']:
        return {'required': False, 'status': 'not_applicable', 'kind': None,
                'row_id': rid, 'tolerances': {'raw_score_atol': raw_atol,
                                              'fusion_score_atol': fusion_atol}}
    topics_by_domain = _sample_topics_by_domain(sample)
    if predictions_by_domain is None:
        return {'required': True, 'status': 'not_run', 'kind': spec['kind'],
                'row_id': rid, 'spec': spec,
                'reason': 'no_predictions_from_runner',
                'tolerances': {'raw_score_atol': raw_atol,
                               'fusion_score_atol': fusion_atol}}
    max_raw_diff = 0.0
    max_fusion_diff = 0.0
    order_matches = True
    errors: list[str] = []
    domains_checked: list[str] = []
    turns_checked = 0
    p0_oof_compared: list[str] = []
    raw_details: list[dict] = []
    for domain, topics in topics_by_domain.items():
        if not topics:
            continue
        if domain not in cached_by_domain:
            errors.append(f'missing_cached_inputs:{domain}')
            continue
        pred = predictions_by_domain.get(domain)
        if not isinstance(pred, Mapping):
            errors.append(f'missing_predictions_domain:{domain}')
            continue
        try:
            arrays, _ = _cached_sample_slice(cached_by_domain[domain], topics, domain)
        except Exception as exc:  # noqa: BLE001
            errors.append(f'cached_slice_error:{domain}:{exc!r}')
            continue
        n = len(topics)
        actual_arrays = {
            'baseline': arrays['baseline'], 'x': arrays['x'], 'p': arrays['p'],
            't': arrays['t'].copy(), 'g': arrays['g'],
            'views': {k: v.copy() for k, v in arrays['views'].items()},
        }
        if spec['adapter_depth'] is not None:
            k = int(spec['adapter_depth'])
            actual, errs = _prediction_matrix(pred, 'adapter_t', topics, k)
            errors.extend(f'{domain}:{e}' for e in errs)
            if actual is not None:
                diff = np.abs(actual - arrays['t'][:, :k])
                md = float(diff.max()) if diff.size else 0.0
                max_raw_diff = max(max_raw_diff, md)
                raw_details.append({'domain': domain, 'component': 'adapter_t',
                                    'max_abs_diff': md, 'pairs': int(diff.size)})
                if md > raw_atol:
                    errors.append(f'{domain}:adapter_raw_diff:{md}>{raw_atol}')
                actual_arrays['t'][:, :k] = actual
        if spec['view_depth'] is not None:
            k = int(spec['view_depth'])
            for view in spec['views']:
                actual, errs = _prediction_matrix(pred, f'views:{view}', topics, k)
                errors.extend(f'{domain}:{e}' for e in errs)
                if actual is None:
                    continue
                if view not in arrays['views']:
                    errors.append(f'{domain}:missing_cached_view:{view}')
                    continue
                cached_view = arrays['views'][view]
                diff = np.abs(actual - cached_view[:, :k])
                md = float(diff.max()) if diff.size else 0.0
                max_raw_diff = max(max_raw_diff, md)
                raw_details.append({'domain': domain, 'component': f'view_{view}',
                                    'max_abs_diff': md, 'pairs': int(diff.size)})
                if md > raw_atol:
                    errors.append(f'{domain}:view_{view}_raw_diff:{md}>{raw_atol}')
                actual_arrays['views'][view][:, :k] = actual
        params = C.resolve_params(cfg, row)
        try:
            cached_fused = F.compose_condition(cfg, row, arrays, params=params)
            actual_fused = F.compose_condition(cfg, row, actual_arrays, params=params)
        except Exception as exc:  # noqa: BLE001
            errors.append(f'compose_error:{domain}:{exc!r}')
            continue
        fdiff = np.abs(np.asarray(actual_fused['final_score'], dtype=np.float64)
                       - np.asarray(cached_fused['final_score'], dtype=np.float64))
        fmax = float(fdiff.max()) if fdiff.size else 0.0
        max_fusion_diff = max(max_fusion_diff, fmax)
        if fmax > fusion_atol:
            errors.append(f'{domain}:fusion_score_diff:{fmax}>{fusion_atol}')
        same_order = bool(np.array_equal(
            np.asarray(actual_fused['order_local'], dtype=np.int64),
            np.asarray(cached_fused['order_local'], dtype=np.int64)))
        order_matches = order_matches and same_order
        if not same_order:
            errors.append(f'{domain}:fusion_order_mismatch')
        if cached_oof_by_domain is not None and domain in cached_oof_by_domain:
            oof = cached_oof_by_domain[domain]
            try:
                oof_scores = np.asarray(oof['final_score'], dtype=np.float64)
                oof_order = np.asarray(oof['order_local'], dtype=np.int64)
                oof_topics = [str(t) for t in oof.get('topics', topics)]
                if oof_scores.shape != ((n,) + oof_scores.shape[1:]) or oof_scores.ndim != 2 \
                        or oof_scores.shape[1] != BENCH_BASE_DEPTH:
                    errors.append(f'{domain}:oof_shape_mismatch')
                elif oof_topics != list(topics):
                    errors.append(f'{domain}:oof_topics_mismatch')
                else:
                    odiff = np.abs(oof_scores - np.asarray(
                        cached_fused['final_score'], dtype=np.float64))
                    omax = float(odiff.max()) if odiff.size else 0.0
                    max_fusion_diff = max(max_fusion_diff, omax)
                    if omax > fusion_atol:
                        errors.append(f'{domain}:oof_fusion_score_diff:{omax}>{fusion_atol}')
                    if not np.array_equal(oof_order, np.asarray(
                            cached_fused['order_local'], dtype=np.int64)):
                        order_matches = False
                        errors.append(f'{domain}:oof_fusion_order_mismatch')
                    p0_oof_compared.append(domain)
            except Exception as exc:  # noqa: BLE001
                errors.append(f'oof_compare_error:{domain}:{exc!r}')
        domains_checked.append(domain)
        turns_checked += n
    if not errors and predictions_by_domain is not None and turns_checked == 0:
        errors.append('no_turns_checked')
    status = 'passed' if not errors else 'failed'
    return {
        'required': True,
        'status': status,
        'kind': spec['kind'],
        'row_id': rid,
        'spec': spec,
        'domains_checked': domains_checked,
        'turns_checked': int(turns_checked),
        'max_raw_abs_diff': float(max_raw_diff),
        'max_fusion_abs_diff': float(max_fusion_diff),
        'order_matches': bool(order_matches),
        'p0_oof_compared_domains': p0_oof_compared,
        'tolerances': {'raw_score_atol': float(raw_atol),
                       'fusion_score_atol': float(fusion_atol)},
        'raw_details': raw_details,
        'errors': errors[:50],
        'reason': '' if status == 'passed' else ';'.join(errors[:5]),
    }


# --------------------------------------------------------------------------- 计时记录与汇总


def _peak_memory_mb_from(raw: Mapping[str, Any]) -> float | None:
    for key, scale in (('peak_memory_mb', 1.0), ('peak_memory_mib', 1.0),
                       ('gpu_peak_mib', 1.0), ('peak_memory_gb', 1024.0),
                       ('peak_memory_gib', 1024.0), ('peak_vram_gb', 1024.0),
                       ('peak_memory', None)):
        if key in raw and raw[key] is not None:
            val = _finite_float(raw[key], f'raw.{key}', minimum=0.0)
            if scale is None:
                # 'peak_memory' 按项目默认 MB 处理，但允许显式单位
                unit = str(raw.get('peak_memory_unit', 'MB')).lower()
                if 'gib' in unit or 'gb' in unit:
                    return val * 1024.0
                if 'byte' in unit:
                    return val / (1024.0 * 1024.0)
                return val
            return val * scale
    return None


def normalize_round_output(raw: Mapping[str, Any], *, condition_id: str, mode: str,
                           repeat: int, wall_s: float) -> dict:
    """规范化依赖注入 runner 单次返回；保留内部 raw 延迟并验证必需字段。"""
    if mode not in MODES:
        raise ValueError(f'未知 mode: {mode}')
    if not isinstance(raw, Mapping):
        raise ValueError(f'{condition_id}: runner 返回必须为对象')
    lat_raw = None
    for key in ('latencies_seconds', 'latencies', 'request_latencies_seconds'):
        if key in raw:
            lat_raw = raw[key]
            break
    if lat_raw is None:
        raise ValueError(f'{condition_id}: runner 缺少 latencies_seconds')
    latencies = [_finite_float(v, 'latency_seconds', minimum=0.0) for v in lat_raw]
    if not latencies:
        raise ValueError(f'{condition_id}: latencies_seconds 为空')
    latency_summary = summarize_latencies(latencies)
    calls_raw = raw.get('calls', raw.get('calls_count', len(latencies)))
    calls = _as_int(calls_raw, 'calls', minimum=0)
    fwd_raw = raw.get('forward_pairs', raw.get('forward_pairs_count'))
    if fwd_raw is None:
        fwd = None
    else:
        fwd = _as_int(fwd_raw, 'forward_pairs', minimum=0)
    hits_raw = raw.get('cache_hits', raw.get('prediction_cache_hits'))
    hits = None if hits_raw is None else _as_int(hits_raw, 'cache_hits', minimum=0)
    tokens_raw = raw.get('prompt_tokens', raw.get('tokens'))
    tokens = None if tokens_raw is None else _as_int(tokens_raw, 'prompt_tokens', minimum=0)
    train_s = 0.0
    if raw.get('train_seconds') is not None:
        train_s = _finite_float(raw['train_seconds'], 'train_seconds', minimum=0.0)
    load_s = None
    for key in ('model_load_s', 'cold_start_seconds', 'model_load_seconds'):
        if raw.get(key) is not None:
            load_s = _finite_float(raw[key], key, minimum=0.0)
            break
    elapsed_s = _finite_float(wall_s, 'wall_s', minimum=0.0)
    runner_elapsed = None
    if raw.get('elapsed_s') is not None:
        runner_elapsed = _finite_float(raw['elapsed_s'], 'elapsed_s', minimum=0.0)
    record = {
        'repeat': int(repeat),
        'mode': mode,
        'wall_s': elapsed_s,
        'runner_elapsed_s': runner_elapsed,
        'latency_summary': latency_summary,
        'calls_count': calls,
        'forward_pairs_count': fwd,
        'prediction_cache_hits': hits,
        'prompt_tokens': tokens,
        'gpu_peak_mib': _peak_memory_mb_from(raw),
        'model_load_s': load_s,
        'train_seconds': train_s,
        '_latencies_seconds': latencies,
        '_predictions': raw.get('predictions'),
        '_notes': raw.get('notes'),
    }
    return record


def aggregate_mode_repeats(mode: str, records: Sequence[Mapping[str, Any]],
                           *, expected_repeats: int,
                           expected_pairs: int) -> dict:
    """汇总一个模式 3 次重复；返回可 JSON 序列化结果与一致性/账本错误。"""
    if mode not in MODES:
        raise ValueError(f'未知 mode: {mode}')
    n = _as_int(expected_repeats, 'expected_repeats', minimum=1)
    if len(records) != n:
        raise ValueError(f'{mode}: 重复数 {len(records)} != {n}')
    ordered = sorted(records, key=lambda r: int(r['repeat']))
    repeats = [int(r['repeat']) for r in ordered]
    if repeats != list(range(n)):
        raise ValueError(f'{mode}: repeat 编号不连续 {repeats}')
    public_repeats: list[dict] = []
    latency_lists: list[list[float]] = []
    error_list: list[str] = []
    for rec in ordered:
        lat = [_finite_float(v, 'latency', minimum=0.0)
               for v in (rec.get('_latencies_seconds') or [])]
        if not lat:
            raise ValueError(f'{mode}: repeat {rec["repeat"]} 延迟为空')
        latency_lists.append(lat)
        public_repeats.append({
            'repeat': int(rec['repeat']),
            'wall_s': float(rec['wall_s']),
            'runner_elapsed_s': rec.get('runner_elapsed_s'),
            'latency_summary': dict(rec['latency_summary']),
            'calls_count': rec.get('calls_count'),
            'forward_pairs_count': rec.get('forward_pairs_count'),
            'prediction_cache_hits': rec.get('prediction_cache_hits'),
            'prompt_tokens': rec.get('prompt_tokens'),
            'gpu_peak_mib': rec.get('gpu_peak_mib'),
            'model_load_s': rec.get('model_load_s'),
            'train_s': rec.get('train_seconds'),
        })
    walls = [float(r['wall_s']) for r in ordered]
    per_p50 = [float(r['latency_summary']['p50_s']) for r in ordered]
    per_p95 = [float(r['latency_summary']['p95_s']) for r in ordered]
    pooled_lat = [v for lat in latency_lists for v in lat]
    calls = _consistent_int([r.get('calls_count') for r in ordered], 'calls')
    fwd = _consistent_int([r.get('forward_pairs_count') for r in ordered], 'forward_pairs')
    hits = _consistent_int([r.get('prediction_cache_hits') for r in ordered], 'cache_hits')
    tokens = _consistent_int([r.get('prompt_tokens') for r in ordered], 'prompt_tokens')
    for name, info in (('calls', calls), ('forward_pairs', fwd),
                       ('prompt_tokens', tokens), ('cache_hits', hits)):
        if not info['consistent']:
            error_list.append(f'{mode}:{name}_inconsistent:{info["values"]}')
    if fwd['missing']:
        error_list.append(f'{mode}:forward_pairs_missing')
    peaks = [float(r['gpu_peak_mib']) for r in ordered
             if r.get('gpu_peak_mib') is not None]
    loads = [float(r['model_load_s']) for r in ordered
             if r.get('model_load_s') is not None]
    trains = [float(r.get('train_seconds', 0.0)) for r in ordered]
    accounting = [
        check_cache_accounting(mode, expected_pairs,
                               r.get('forward_pairs_count'),
                               r.get('prediction_cache_hits'))
        for r in ordered
    ]
    for i, acct in enumerate(accounting):
        for err in acct['errors']:
            error_list.append(f'{mode}:repeat{i}:{err}')
    aggregate = {
        'repeat_count': n,
        'repeats': public_repeats,
        'elapsed_s': _series_stats(walls),
        'latency_p50_s': {
            'per_repeat': per_p50,
            'median_of_repeats': percentile(per_p50, 50.0),
            'pooled': percentile(pooled_lat, 50.0),
        },
        'latency_p95_s': {
            'per_repeat': per_p95,
            'median_of_repeats': percentile(per_p95, 50.0),
            'pooled': percentile(pooled_lat, 95.0),
        },
        'counts': {
            'requests_per_repeat': [len(x) for x in latency_lists],
            'total_requests': int(sum(len(x) for x in latency_lists)),
            'calls_count': calls,
            'forward_pairs_count': fwd,
            'prompt_tokens': tokens,
            'prediction_cache_hits': hits,
            'gpu_peak_mib_max': max(peaks) if peaks else None,
            'model_load_s': _series_stats(loads) if loads else None,
            'train_seconds_sum': float(sum(trains)),
        },
        'accounting': accounting,
        'accounting_ok': all(a['ok'] for a in accounting),
        'consistency_ok': (calls['consistent'] and fwd['consistent']
                           and tokens['consistent'] and hits['consistent']
                           and not fwd['missing']),
        'errors': error_list,
    }
    return aggregate


def derive_cost_fields(mode_aggregates: Mapping[str, Mapping[str, Any]],
                       *, status: str, verification_status: str) -> dict:
    """从汇总生成 costs_raw 字段；非完整/未通过核验一律 NA，不估算。"""
    result = {name: None for name in COST_FIELD_NAMES}
    if status != 'measured':
        return result
    if verification_status not in ('not_applicable', 'passed'):
        return result
    warm = mode_aggregates.get('warm_nocache')
    if not isinstance(warm, Mapping):
        return result
    if not warm.get('accounting_ok') or not warm.get('consistency_ok'):
        return result
    elapsed = warm.get('elapsed_s') or {}
    inference = elapsed.get('median')
    if inference is None:
        return result
    counts = warm.get('counts') or {}
    fwd_info = counts.get('forward_pairs_count') or {}
    calls_info = counts.get('calls_count') or {}
    hits_info = counts.get('prediction_cache_hits') or {}
    tokens_info = counts.get('prompt_tokens') or {}
    if fwd_info.get('value') is None:
        return result
    train_seconds = float((warm.get('counts') or {}).get('train_seconds_sum', 0.0) or 0.0)
    if train_seconds < 0:
        train_seconds = 0.0
    peaks = [float(m['counts']['gpu_peak_mib_max'])
             for m in mode_aggregates.values()
             if isinstance(m, Mapping) and (m.get('counts') or {}).get('gpu_peak_mib_max') is not None]
    result.update({
        'train_seconds': float(train_seconds),
        'inference_seconds': float(inference),
        'gpu_hours': float((train_seconds + float(inference)) / 3600.0),
        'scored_pairs': int(fwd_info['value']),
        'peak_memory_mb': float(max(peaks)) if peaks else None,
        'light_calls': int(calls_info['value']) if calls_info.get('value') is not None else None,
        'cache_hits': int(hits_info['value']) if hits_info.get('value') is not None else None,
    })
    _ = tokens_info
    return result


def build_cost_record(row_id: str, row: Mapping[str, Any], status: str,
                      reason: str, cost_fields: Mapping[str, Any],
                      sample: Mapping[str, Any] | None) -> dict:
    """生成 costs_raw 单行；report 通过字段别名读取。"""
    sample_info = {}
    if sample is not None:
        sample_info = {
            'sample_turns': int(sample.get('turns_total', 0)),
            'sample_conversations': int(sample.get('conversations_total', 0)),
            'sample_domains': int(sample.get('domains_count', 0)),
            'sample_hash': sample.get('sample_hash'),
        }
    out = {
        'id': row_id,
        'status': status,
        'priority': row.get('priority'),
        'group': row.get('group'),
        'compute': row.get('compute'),
        'pool': row.get('pool'),
        'scope': SCOPE,
        'device_scope_note': (
            '仅重排阶段模型前向/预测缓存命中；从已有百篇候选与冻结共享分数开始；'
            '不含检索、索引、分词构造、冻结共享打分、树模型与最终融合 CPU 时间'),
        **sample_info,
        **{name: cost_fields.get(name) for name in COST_FIELD_NAMES},
        'peak_memory_unit': 'MB',
        'reason': reason,
    }
    return out


# --------------------------------------------------------------------------- 依赖注入 runner 接口


class BenchRunner:
    """计时执行器接口；测试/外部可注入自有实现，不在此加载模型。"""

    def prepare(self, condition_id: str, mode: str, *, sample: Mapping[str, Any],
                cfg: Mapping[str, Any], root: Path, device: str) -> None:
        """非计时准备：准备提示/加载或卸载模型；cold 模式不得预先加载模型。"""
        return None

    def run_round(self, condition_id: str, mode: str, *, phase: str, repeat: int,
                  sample: Mapping[str, Any], cfg: Mapping[str, Any],
                  root: Path, device: str) -> Mapping[str, Any]:
        """执行一轮（固定样本的一次完整请求遍历），返回原始计时字段。"""
        raise NotImplementedError

    def measure_fixed_batch(self, condition_id: str, *, sample: Mapping[str, Any],
                            cfg: Mapping[str, Any], root: Path, device: str,
                            batch_size: int = 8) -> Mapping[str, Any]:
        return {'status': 'not_run', 'reason': 'runner_no_fixed_batch_hook'}


def load_bench_inputs(cfg: Mapping[str, Any], domain: str) -> dict:
    """只读加载一个域的固定池缓存数组（Train only，不含标签/Dev）。"""
    S, R = C.source_roots(cfg)
    baseline = C.load_train_baseline(cfg, domain)
    t = C.load_adapter_t(R, cfg, domain, baseline)
    views = {k: C.load_view_scores(R, cfg, domain, baseline, k)
             for k in C.VIEW_KEYS}
    x = np.asarray(baseline['base_score'], dtype=np.float32)
    p = np.asarray(baseline['p'], dtype=np.float32)
    g_cache = C.load_loss_fused_cache(R, cfg, 'discount_pair', domain, baseline)
    return {
        'domain': domain,
        'baseline': baseline,
        'x': x,
        'p': p,
        't': t,
        'g': g_cache['g'],
        'views': views,
    }


def _default_sync(device: str) -> Callable[[], None]:
    def sync() -> None:
        if not str(device).startswith('cuda'):
            return
        try:
            import torch  # type: ignore
        except Exception:
            return
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:
            return
    return sync


def _run_timed(call: Callable[[], Any], *, sync: Callable[[], None],
               clock: Callable[[], float]) -> tuple[Any, float]:
    sync()
    started = clock()
    out = call()
    sync()
    elapsed = max(0.0, float(clock() - started))
    return out, elapsed


class ProjectBenchRunner(BenchRunner):
    """默认真实执行器：用项目只读缓存与本地模型辅助函数在固定样本上计时。

    计时范围内只包含条件相关的模型前向（适配器分支与选中的四视角）或预测
    缓存查表；提示构造/分词与模型权重加载在 prepare 阶段完成（cold_start 的
    权重加载例外：在计时以内执行并单列）。不读取 Dev 与标签。
    """

    def __init__(self, root: Path, cfg: Mapping[str, Any], device: str = 'cuda', *,
                 input_loader: Callable[[Mapping[str, Any], str], dict] | None = None,
                 batch_size: int | None = None,
                 sync: Callable[[], None] | None = None,
                 clock: Callable[[], float] | None = None,
                 raw_atol: float = DEFAULT_RAW_ATOL):
        self.root = Path(root)
        self.cfg = cfg
        self.device = str(device)
        self.input_loader = input_loader or load_bench_inputs
        views_bs = ((cfg.get('views') or {}).get('batch_size') or 8)
        self.batch_size = int(batch_size or views_bs)
        if self.batch_size <= 0:
            raise ValueError('batch_size 必须为正')
        self.sync = sync or _default_sync(self.device)
        self.clock = clock or time.perf_counter
        self.raw_atol = float(raw_atol)
        self._domain_inputs: dict[str, dict] = {}
        self._tokenizers: dict[str, Any] = {}
        self._prompt_cache: dict[tuple, dict] = {}
        self._models: dict[str, Any] = {}
        self._model_contexts: dict[str, Any] = {}
        self._pred_cache: dict[str, float] = {}
        self._condition_specs: dict[str, dict] = {}
        self._last_predictions: dict[str, Any] = {}
        self._active_condition: str | None = None

    # ---- 基础工具
    def _work_spec(self, condition_id: str) -> dict:
        if condition_id not in self._condition_specs:
            row = C.row_by_id(self.cfg, condition_id)
            self._condition_specs[condition_id] = {
                'row': row,
                'params': C.resolve_params(self.cfg, row),
                'work': condition_work_spec(self.cfg, row),
                'k_spec': k_verification_spec(self.cfg, row),
            }
        return self._condition_specs[condition_id]

    def _get_torch(self):
        import torch  # type: ignore
        return torch

    def _domain_inputs_for(self, domain: str) -> dict:
        if domain not in self._domain_inputs:
            self._domain_inputs[domain] = self.input_loader(self.cfg, domain)
        return self._domain_inputs[domain]

    def _tokenizer(self, kind: str):
        if kind in self._tokenizers:
            return self._tokenizers[kind]
        if kind == 'lighton':
            from methods import top100_adapter as TA
            tok = TA._load_tokenizer_only(self.cfg)
        elif kind == 'qwen':
            from methods import top100_views as VW
            tok = VW.load_prompt_tokenizer('qwen_check', self.cfg)
        else:
            raise ValueError(f'未知 tokenizer: {kind}')
        self._tokenizers[kind] = tok
        return tok

    # ---- 提示准备（不计时）
    def _adapter_prompt_bundle(self, domain: str, sample: Mapping[str, Any]) -> dict:
        key = ('adapter_prompts', domain)
        if key in self._prompt_cache:
            return self._prompt_cache[key]
        from methods import top100_ablation_adapter as AA
        from methods import top100_adapter as TA
        S, _ = C.source_roots(self.cfg)
        tokenizer = self._tokenizer('lighton')
        acfg = AA._acfg(self.cfg)
        max_tokens = int(acfg['max_input_tokens'])
        info = AA._load_baseline_for_ablation(self.cfg, domain)
        topics_all = list(info['topics'])
        topic_index = {str(t): i for i, t in enumerate(topics_all)}
        sample_rows = list((sample.get('rows_by_domain') or {}).get(domain, []))
        sample_topics = [str(r['topic']) for r in sample_rows]
        missing = [t for t in sample_topics if t not in topic_index]
        if missing:
            raise ValueError(f'{domain}: 样本 topic 不在基线: {missing[:3]}')
        text_sha = AA._load_bge_text_sha(S, domain, topics_all)
        _ids, _texts, resolver = TA._load_corpus_and_resolver(S, domain, dict(self.cfg))
        passage_cache: dict[tuple[str, int], tuple[str, str]] = {}
        rows: list[dict] = []
        for topic in sample_topics:
            i = topic_index[topic]
            row_info = info['rows_all'][i]
            qrow = {'query': row_info['query'], 'history': row_info['history']}
            doc_ids = [str(x) for x in row_info['doc_ids']]
            chunks = [int(x) for x in info['full_best_chunk'][i].tolist()]
            base_index = [int(x) for x in row_info['base_index']]
            prompts: list[dict] = []
            for j, doc_id in enumerate(doc_ids):
                chunk = chunks[j]
                ck = (doc_id, chunk)
                if ck not in passage_cache:
                    passage, source = resolver.resolve(doc_id, chunk)
                    sha = TA._text_sha(passage)
                    if text_sha is not None:
                        supplied = str(text_sha[i, base_index[j]])
                        if supplied != sha:
                            raise ValueError(f'{doc_id}: bge_text_sha 与回取片段不一致')
                    passage_cache[ck] = (passage, sha)
                passage, _sha = passage_cache[ck]
                prompt, flags = TA.build_pair_prompt(tokenizer, qrow, passage, max_tokens)
                n_tokens = len(prompt['input_ids'])
                if n_tokens > max_tokens:
                    raise RuntimeError('适配器提示 token 超过上限但未截断')
                flag_bits = TA._flags_to_int(flags)
                prompts.append({
                    'input_ids': [int(x) for x in prompt['input_ids']],
                    'text': str(prompt.get('text', '')),
                    'template': str(prompt.get('template', 'native')),
                    'prompt_sha': str(prompt.get('prompt_sha', '')),
                    'input_sha': J.fingerprint([int(x) for x in prompt['input_ids']]),
                    'tokens': int(n_tokens),
                    'trunc_flags': int(flag_bits),
                    'doc_id': doc_id,
                })
            if len(prompts) != BENCH_BASE_DEPTH:
                raise ValueError(f'{domain}/{topic}: 适配器提示数 {len(prompts)} != 100')
            rows.append({
                'topic': topic,
                'conversation': str(row_info['conversation']),
                'turn': int(row_info['turn']),
                'fold': int(row_info['fold']),
                'base_index': base_index,
                'doc_ids': doc_ids,
                'prompts': prompts,
            })
        bundle = {'domain': domain, 'rows': rows, 'topics': sample_topics}
        self._prompt_cache[key] = bundle
        return bundle

    def _view_prompt_bundle(self, domain: str, view_key: str, depth: int,
                            sample: Mapping[str, Any]) -> dict:
        from methods import top100_views as VW
        view_id = C.DEFAULT_VIEW_IDS.get(view_key, view_key)
        key = ('view_prompts', domain, view_id, int(depth))
        if key in self._prompt_cache:
            return self._prompt_cache[key]
        spec = VW.VIEW_SPECS[view_id]
        tokenizer = self._tokenizer('qwen' if view_id == 'qwen_check' else 'lighton')
        S, _ = C.source_roots(self.cfg)
        ctx = self._domain_inputs_for(domain)
        baseline = ctx['baseline']
        src = VW._load_source_data(S, self.cfg, 'train', domain)
        norm = VW._normalize_baseline(baseline, src, self.cfg, 'train', domain)
        resolved = VW._resolve_passages(S, self.cfg, domain, norm, view_id)
        topics_all = list(norm['topics'])
        topic_index = {str(t): i for i, t in enumerate(topics_all)}
        sample_rows = list((sample.get('rows_by_domain') or {}).get(domain, []))
        sample_topics = [str(r['topic']) for r in sample_rows]
        missing = [t for t in sample_topics if t not in topic_index]
        if missing:
            raise ValueError(f'{domain}: 样本 topic 不在视角基线: {missing[:3]}')
        rows: list[dict] = []
        for topic in sample_topics:
            i = topic_index[topic]
            row = norm['query_rows'][i]
            prompts: list[dict] = []
            for j in range(int(depth)):
                if spec['passage'] == 'current':
                    passage = resolved['current_texts'][i][j]
                    passage_sha = resolved['current_shas'][i][j]
                else:
                    passage = resolved['full_texts'][i][j]
                    passage_sha = resolved['full_shas'][i][j]
                prompt, flags = VW.build_view_prompt(
                    tokenizer, row, passage, view_id, VW.MAX_INPUT_TOKENS)
                if VW._is_truncated(flags):
                    raise VW.TruncationProtocolError(
                        f'{view_id}/{domain}/{topic}: 提示发生截断，违反固定协议')
                ids = [int(x) for x in prompt['input_ids']]
                if len(ids) > VW.MAX_INPUT_TOKENS:
                    raise VW.TruncationProtocolError('视角提示 token 超过上限')
                prompts.append({
                    'input_ids': ids,
                    'text': str(prompt.get('text', '')),
                    'template': str(prompt.get('template', spec['template'])),
                    'prompt_sha': str(prompt.get('prompt_sha', '')),
                    'input_sha': J.fingerprint(ids),
                    'tokens': len(ids),
                    'doc_id': str(baseline['doc_ids'][i, j]),
                    'text_sha': str(passage_sha),
                })
            rows.append({
                'topic': topic,
                'prompts': prompts,
                'doc_ids': [str(x) for x in baseline['doc_ids'][i, :int(depth)]],
            })
        bundle = {'domain': domain, 'view_key': view_key, 'view_id': view_id,
                  'depth': int(depth), 'rows': rows, 'topics': sample_topics}
        self._prompt_cache[key] = bundle
        return bundle

    # ---- 模型加载/卸载
    def _unload_models(self) -> None:
        if not self._models:
            return
        self._models.clear()
        self._model_contexts.clear()
        gc.collect()
        try:
            torch = self._get_torch()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except Exception:
            pass

    def _ensure_models(self, condition_id: str, sample: Mapping[str, Any]) -> None:
        info = self._work_spec(condition_id)
        work = info['work']
        need_adapter = bool(work['adapter']['active'])
        view_keys = list(work['views']['keys'])
        need_lighton_views = any(k in ('U', 'C', 'A') for k in view_keys)
        need_qwen = 'Q' in view_keys
        torch = self._get_torch()
        if need_adapter or need_lighton_views:
            if 'lighton_model' not in self._models:
                if need_adapter:
                    from methods import top100_adapter as TA
                    R_root = C.source_roots(self.cfg)[1]
                    # 样本涉及的五折适配器（只读旧 R 适配器）
                    folds: set[int] = set()
                    for d in (sample.get('domains') or []):
                        ctx = self._domain_inputs_for(str(d))
                        baseline = ctx['baseline']
                        topic_index = {str(t): i for i, t in enumerate(
                            np.asarray(baseline['topics']).tolist())}
                        for row in (sample.get('rows_by_domain') or {}).get(str(d), []):
                            i = topic_index[str(row['topic'])]
                            folds.add(int(np.asarray(baseline['fold'])[i]))
                    if not folds:
                        raise RuntimeError('样本没有可用的折号，无法加载适配器')
                    tokenizer, base_model, _loaded = TA._load_base_model(
                        self.cfg, self.device)
                    peft = TA._require_peft(self.cfg)
                    ordered_folds = sorted(folds)
                    adapter_dirs: dict[int, Path] = {}
                    for f in ordered_folds:
                        adir = R_root / 'models' / 'adapters' / f'fold{f}'
                        TA._adapter_meta_and_sha(adir, f)
                        adapter_dirs[f] = adir
                    first = ordered_folds[0]
                    try:
                        model = peft.PeftModel.from_pretrained(
                            base_model, str(adapter_dirs[first]),
                            adapter_name=f'fold{first}', is_trainable=False,
                            local_files_only=True)
                    except TypeError:
                        model = peft.PeftModel.from_pretrained(
                            base_model, str(adapter_dirs[first]),
                            adapter_name=f'fold{first}', is_trainable=False)
                    for f in ordered_folds[1:]:
                        model.load_adapter(
                            str(adapter_dirs[f]), adapter_name=f'fold{f}',
                            is_trainable=False)
                    model.eval()
                    TA._set_use_cache_false(model)
                    for _n, p in model.named_parameters():
                        p.requires_grad = False
                    self._models['lighton_model'] = model
                    self._models['lighton_tokenizer'] = tokenizer
                    self._model_contexts['adapter_names'] = {
                        f: f'fold{f}' for f in ordered_folds}
                    self._model_contexts['adapter_loaded'] = True
                else:
                    from methods import joint_lighton as jl
                    scorer = jl.load_lighton_scorer(
                        self.cfg, batch_size=self.batch_size,
                        max_input_tokens=4096, template='native',
                        device=self.device)
                    self._models['lighton_model'] = scorer.model
                    self._models['lighton_tokenizer'] = scorer.tokenizer
                    self._models['lighton_scorer'] = scorer
                    self._model_contexts['adapter_loaded'] = False
            if need_lighton_views and need_adapter \
                    and not self._model_contexts.get('disable_adapter_supported'):
                # 仅记录能力标记；实际调用时在 disable_adapter 上下文中执行
                model = self._models.get('lighton_model')
                if model is not None and not hasattr(model, 'disable_adapter'):
                    raise RuntimeError(
                        'warm 模式复用适配器底座打分冻结视角需要 PEFT disable_adapter')
        if need_qwen and 'qwen_scorer' not in self._models:
            from methods import top100_views as VW
            scorer = VW.load_qwen_scorer(
                self.cfg, batch_size=self.batch_size, max_input_tokens=4096,
                template='native', device=self.device)
            self._models['qwen_scorer'] = scorer
            self._models['qwen_tokenizer'] = scorer.tokenizer

    def _disable_adapter_ctx(self):
        model = self._models.get('lighton_model')
        if model is None or not self._model_contexts.get('adapter_loaded'):
            import contextlib
            return contextlib.nullcontext()
        if not hasattr(model, 'disable_adapter'):
            raise RuntimeError('当前 PEFT 模型不支持 disable_adapter，无法在常驻模式复用底座')
        ctx = model.disable_adapter()
        if ctx is None or not hasattr(ctx, '__enter__'):
            raise RuntimeError(
                'PEFT disable_adapter 不是上下文管理器，拒绝在适配器启用状态下打分冻结视角')
        return ctx

    # ---- 准备阶段
    def prepare(self, condition_id: str, mode: str, *, sample: Mapping[str, Any],
                cfg: Mapping[str, Any], root: Path, device: str) -> None:
        if mode not in MODES:
            raise ValueError(f'未知 mode: {mode}')
        if self._active_condition != condition_id:
            # 预测缓存只在本条件的真实热身/前向中填充，避免跨条件命中
            self._pred_cache.clear()
            self._active_condition = condition_id
        info = self._work_spec(condition_id)
        work = info['work']
        for domain in (sample.get('domains') or []):
            if not (sample.get('turns_by_domain') or {}).get(domain):
                continue
            # 固定输入数组在 prepare 阶段读好；冷启动计时只含模型加载与前向
            self._domain_inputs_for(domain)
            if work['adapter']['active']:
                self._adapter_prompt_bundle(domain, sample)
            if work['views']['active']:
                for key in work['views']['keys']:
                    self._view_prompt_bundle(domain, key, int(work['views']['depth_read']),
                                             sample)
        if mode == 'cold_start':
            self._unload_models()
            # 冷启动必须在计时内加载模型
            return
        if mode == 'warm_nocache':
            self._ensure_models(condition_id, sample)
            return
        if mode == 'cache_hit':
            self._unload_models()
            return

    # ---- 打分辅助
    def _score_lighton_prompts(self, prompts: Sequence[Mapping[str, Any]],
                               *, frozen: bool) -> tuple[list[float], int, int]:
        from methods import top100_adapter as TA
        model = self._models['lighton_model']
        tokenizer = self._models['lighton_tokenizer']
        torch = self._get_torch()
        values: list[float] = []
        calls = 0
        tokens = sum(int(p['tokens']) for p in prompts)
        if frozen and self._model_contexts.get('adapter_loaded'):
            ctx = self._disable_adapter_ctx()
        else:
            import contextlib
            ctx = contextlib.nullcontext()
        with torch.no_grad():
            with ctx:
                for start in range(0, len(prompts), self.batch_size):
                    chunk = list(prompts[start:start + self.batch_size])
                    if not chunk:
                        continue
                    vals = TA._score_prompts_tensor(
                        model, tokenizer, chunk, self.device, padding_side='right')
                    values.extend(float(x) for x in vals.detach().float().cpu().tolist())
                    calls += 1
        return values, calls, tokens

    def _score_qwen_prompts(self, prompts: Sequence[Mapping[str, Any]]
                            ) -> tuple[list[float], int, int]:
        scorer = self._models['qwen_scorer']
        values_raw, _label = scorer.score_prompts(list(prompts))
        values = [float(v) for v in values_raw]
        calls = int(math.ceil(len(prompts) / float(self.batch_size))) if prompts else 0
        tokens = sum(int(p['tokens']) for p in prompts)
        return values, calls, tokens

    def _cache_key(self, kind: str, ident: str, input_sha: str) -> str:
        return f'{kind}|{ident}|{input_sha}'

    # ---- 一轮测量
    def run_round(self, condition_id: str, mode: str, *, phase: str, repeat: int,
                  sample: Mapping[str, Any], cfg: Mapping[str, Any],
                  root: Path, device: str) -> Mapping[str, Any]:
        info = self._work_spec(condition_id)
        work = info['work']
        params = info['params']
        kspec = info['k_spec']
        if mode not in MODES:
            raise ValueError(f'未知 mode: {mode}')
        if mode in ('cold_start', 'warm_nocache'):
            if 'lighton_model' not in self._models and (
                    work['adapter']['active']
                    or any(k in ('U', 'C', 'A') for k in work['views']['keys'])):
                self._ensure_models(condition_id, sample)
            if 'Q' in work['views']['keys'] and 'qwen_scorer' not in self._models:
                self._ensure_models(condition_id, sample)
        torch = self._get_torch()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        adapter_active = bool(work['adapter']['active'])
        adapter_depth = int(work['adapter']['depth_read'])
        view_keys = list(work['views']['keys'])
        view_depth = int(work['views']['depth_read'])
        domains = [str(d) for d in (sample.get('domains') or [])]
        latencies: list[float] = []
        calls_total = 0
        forward_pairs_total = 0
        tokens_total = 0
        cache_hits_total = 0
        model_load_s: float | None = 0.0 if mode == 'cold_start' else None
        pred_need = bool(kspec['required']) and mode in ('cold_start', 'warm_nocache')
        predictions: dict[str, dict[str, Any]] = {
            d: {'topics': list((sample.get('topics_by_domain') or {}).get(d, [])),
                'adapter_t': (np.full((len((sample.get('topics_by_domain') or {}).get(d, [])),
                                       adapter_depth), np.nan, dtype=np.float64)
                              if pred_need and adapter_depth else None),
                'views': {k: np.full((len((sample.get('topics_by_domain') or {}).get(d, [])),
                                      view_depth), np.nan, dtype=np.float64)
                          for k in view_keys} if pred_need and view_keys else {}}
            for d in domains
        }
        # 冷启动：在计时内加载模型
        if mode == 'cold_start':
            self._unload_models()
            sync_t0 = self.clock()
            self.sync()
            self._ensure_models(condition_id, sample)
            self.sync()
            model_load_s = max(0.0, float(self.clock() - sync_t0))

        for domain in domains:
            sample_rows = list((sample.get('rows_by_domain') or {}).get(domain, []))
            if not sample_rows:
                continue
            ctx = self._domain_inputs_for(domain)
            if adapter_active:
                adapter_bundle = self._adapter_prompt_bundle(domain, sample)
                adapter_rows = {r['topic']: r for r in adapter_bundle['rows']}
            else:
                adapter_rows = {}
            view_bundles: dict[str, dict[str, dict]] = {}
            for key in view_keys:
                vb = self._view_prompt_bundle(domain, key, view_depth, sample)
                view_bundles[key] = {r['topic']: r for r in vb['rows']}
            for row_i, row in enumerate(sample_rows):
                topic = str(row['topic'])
                self.sync()
                t0 = self.clock()
                if adapter_active:
                    arow = adapter_rows.get(topic)
                    if arow is None:
                        raise RuntimeError(f'{domain}/{topic}: 缺少适配器提示')
                    prompts = arow['prompts'][:adapter_depth]
                    if mode == 'cache_hit':
                        for p in prompts:
                            key = self._cache_key('adapter', f'fold{arow["fold"]}',
                                                  p['input_sha'])
                            if key not in self._pred_cache:
                                raise RuntimeError(
                                    f'cache_hit 缺少适配器预测缓存: {domain}/{topic}')
                            cache_hits_total += 1
                        values = [
                            self._pred_cache[self._cache_key(
                                'adapter', f'fold{arow["fold"]}', p['input_sha'])]
                            for p in prompts]
                    else:
                        model = self._models['lighton_model']
                        adapter_names = self._model_contexts.get('adapter_names') or {}
                        fold = int(arow['fold'])
                        if self._model_contexts.get('adapter_loaded'):
                            if fold not in adapter_names:
                                raise RuntimeError(f'适配器折 {fold} 未加载')
                            model.set_adapter(adapter_names[fold])
                        values, calls, tokens = self._score_lighton_prompts(
                            prompts, frozen=False)
                        calls_total += calls
                        tokens_total += tokens
                        forward_pairs_total += len(prompts)
                        for p, val in zip(prompts, values):
                            self._pred_cache[self._cache_key(
                                'adapter', f'fold{fold}', p['input_sha'])] = float(val)
                    if pred_need:
                        predictions[domain]['adapter_t'][row_i, :len(values)] = np.asarray(
                            values, dtype=np.float64)
                for key in view_keys:
                    vrow = view_bundles[key].get(topic)
                    if vrow is None:
                        raise RuntimeError(f'{domain}/{topic}: 缺少视角 {key} 提示')
                    prompts = vrow['prompts'][:view_depth]
                    view_id = C.DEFAULT_VIEW_IDS.get(key, key)
                    if mode == 'cache_hit':
                        for p in prompts:
                            ck = self._cache_key('view', view_id, p['input_sha'])
                            if ck not in self._pred_cache:
                                raise RuntimeError(
                                    f'cache_hit 缺少视角预测缓存: {domain}/{topic}/{view_id}')
                            cache_hits_total += 1
                        values = [
                            self._pred_cache[self._cache_key('view', view_id,
                                                             p['input_sha'])]
                            for p in prompts]
                    else:
                        if view_id == 'qwen_check':
                            values, calls, tokens = self._score_qwen_prompts(prompts)
                        else:
                            values, calls, tokens = self._score_lighton_prompts(
                                prompts, frozen=True)
                        calls_total += calls
                        tokens_total += tokens
                        forward_pairs_total += len(prompts)
                        for p, val in zip(prompts, values):
                            self._pred_cache[self._cache_key(
                                'view', view_id, p['input_sha'])] = float(val)
                    if pred_need:
                        predictions[domain]['views'][key][row_i, :len(values)] = np.asarray(
                            values, dtype=np.float64)
                self.sync()
                latencies.append(max(0.0, float(self.clock() - t0)))
        peak_mb = None
        if torch.cuda.is_available():
            peak_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        out = {
            'latencies_seconds': latencies,
            'calls': int(calls_total),
            'forward_pairs': int(forward_pairs_total),
            'cache_hits': int(cache_hits_total),
            'prompt_tokens': int(tokens_total),
            'peak_memory_mb': peak_mb,
            'model_load_s': model_load_s,
            'train_seconds': 0.0,
            'notes': (f'mode={mode}; timed_scoring_only; tokenization_and_loading_excluded'
                      if mode != 'cold_start' else
                      'mode=cold_start; includes model load/init inside timing'),
        }
        if pred_need:
            # 未触及的域/行填充会保留 NaN；核验只接受完整数值
            out['predictions'] = predictions
        return out

    # ---- 固定 batch 吞吐
    def measure_fixed_batch(self, condition_id: str, *, sample: Mapping[str, Any],
                            cfg: Mapping[str, Any], root: Path, device: str,
                            batch_size: int = 8) -> Mapping[str, Any]:
        info = self._work_spec(condition_id)
        work = info['work']
        bs = int(batch_size or self.batch_size)
        if bs <= 0:
            raise ValueError('batch_size 必须为正')
        if self._models.get('lighton_model') is None and self._models.get('qwen_scorer') is None:
            self._ensure_models(condition_id, sample)
        domains = [str(d) for d in (sample.get('domains') or [])]
        component = None
        prompts: list[dict] = []
        kind = None
        view_id = None
        fold_for_prompts = None
        if work['adapter']['active']:
            component = 'adapter_t'
            kind = 'adapter'
            depth = int(work['adapter']['depth_read'])
            for d in domains:
                if not (sample.get('turns_by_domain') or {}).get(d):
                    continue
                bundle = self._adapter_prompt_bundle(d, sample)
                for row in bundle['rows']:
                    prompts.extend(row['prompts'][:depth])
                    if fold_for_prompts is None:
                        fold_for_prompts = int(row['fold'])
                    if len(prompts) >= bs:
                        break
                if len(prompts) >= bs:
                    break
        elif work['views']['active']:
            key = work['views']['keys'][0]
            view_id = C.DEFAULT_VIEW_IDS.get(key, key)
            component = f'view_{key}'
            kind = 'qwen' if view_id == 'qwen_check' else 'view'
            depth = int(work['views']['depth_read'])
            for d in domains:
                if not (sample.get('turns_by_domain') or {}).get(d):
                    continue
                bundle = self._view_prompt_bundle(d, key, depth, sample)
                for row in bundle['rows']:
                    prompts.extend(row['prompts'][:depth])
                    if len(prompts) >= bs:
                        break
                if len(prompts) >= bs:
                    break
        if not prompts:
            return {'status': 'not_run', 'reason': 'no_prompts_for_condition'}
        total = len(prompts)
        batch_prompts = (prompts * ((bs + total - 1) // total))[:bs] if total < bs else prompts[:bs]
        batches = 3
        calls = batches
        tokens = sum(int(p['tokens']) for p in batch_prompts) * batches
        self.sync()
        t0 = self.clock()
        if kind == 'adapter':
            model = self._models['lighton_model']
            if self._model_contexts.get('adapter_loaded') and fold_for_prompts is not None:
                model.set_adapter(self._model_contexts['adapter_names'][fold_for_prompts])
            for _ in range(batches):
                self._score_lighton_prompts(batch_prompts, frozen=False)
        elif kind == 'qwen':
            for _ in range(batches):
                self._score_qwen_prompts(batch_prompts)
        else:
            for _ in range(batches):
                self._score_lighton_prompts(batch_prompts, frozen=True)
        self.sync()
        seconds = max(0.0, float(self.clock() - t0))
        pairs = int(bs * batches)
        return {
            'status': 'measured',
            'component': component,
            'batch_size': int(bs),
            'batches': int(batches),
            'pairs': int(pairs),
            'seconds': float(seconds),
            'pairs_per_second': (float(pairs) / seconds) if seconds > 0 else None,
            'tokens': int(tokens),
            'prompts_total': int(total),
            'notes': 'fixed batch forward only; tokenization excluded',
        }


# --------------------------------------------------------------------------- 编排


def _parse_condition_ids(conditions: Sequence[str] | str | None) -> list[str] | None:
    if conditions is None:
        return None
    tokens: list[str] = []
    if isinstance(conditions, str):
        parts: Sequence[Any] = [conditions]
    else:
        parts = conditions
    for part in parts:
        for token in str(part).replace(' ', ',').split(','):
            if token.strip():
                tokens.append(token.strip())
    if not tokens:
        raise ValueError('conditions 为空')
    dedup: list[str] = []
    for token in tokens:
        if token not in dedup:
            dedup.append(token)
    return dedup


def _resolve_conditions(cfg: Mapping[str, Any],
                        conditions: Sequence[str] | str | None) -> tuple[list[str], list[str]]:
    bench = dict(cfg.get('benchmark') or {})
    default_ids = [str(x) for x in (bench.get('conditions') or [])]
    if not default_ids:
        raise ValueError('配置 benchmark.conditions 为空')
    valid = C.row_index(cfg)
    for rid in default_ids:
        if rid not in valid:
            raise ValueError(f'benchmark.conditions 含未知条件: {rid}')
    requested = _parse_condition_ids(conditions)
    if requested is None:
        requested = list(default_ids)
    for rid in requested:
        if rid not in valid:
            raise KeyError(f'未知条件 ID: {rid}')
        row = valid[rid]
        if row.get('pool') != C.FIXED_POOL or row.get('compute') != 'cached':
            raise ValueError(
                f'{rid}: bench 仅支持固定百篇池的 cached 条件；收到 pool={row.get("pool")!r} '
                f'compute={row.get("compute")!r}')
    all_ids = list(default_ids) + [rid for rid in requested if rid not in default_ids]
    return all_ids, requested


def _load_cached_oof_by_domain(root: Path, row_id: str, domain: str,
                               sample_topics: Sequence[str],
                               baseline: Mapping[str, Any]) -> dict | None:
    path = Path(root) / 'oof' / str(row_id) / f'{domain}.npz'
    if not path.is_file():
        return None
    base_topics = [str(t) for t in np.asarray(baseline['topics']).tolist()]
    idx_of = {t: i for i, t in enumerate(base_topics)}
    missing = [t for t in sample_topics if t not in idx_of]
    if missing:
        raise ValueError(f'{path}: 样本 topic 不在 OOF baseline: {missing[:3]}')
    idx = np.asarray([idx_of[str(t)] for t in sample_topics], dtype=np.int64)
    with np.load(path, allow_pickle=False) as z:
        for k in ('topics', 'order_local', 'final_score'):
            if k not in z.files:
                raise ValueError(f'{path}: 缺少数组 {k}')
        topics = [str(t) for t in np.asarray(z['topics']).tolist()]
        if topics != base_topics:
            raise ValueError(f'{path}: topics 顺序与 baseline 不一致')
        order = np.asarray(z['order_local'], dtype=np.int64)[idx]
        scores = np.asarray(z['final_score'], dtype=np.float32)[idx]
    return {'topics': list(sample_topics), 'order_local': order, 'final_score': scores}


def _na_condition_result(*, rid: str, row: Mapping[str, Any], cfg: Mapping[str, Any],
                         status: str, reason: str, sample_hash: str | None,
                         signature: str | None, device: str) -> dict:
    work = condition_work_spec(cfg, row)
    params = C.resolve_params(cfg, row)
    out = {
        'id': rid,
        'status': status,
        'priority': row.get('priority'),
        'group': row.get('group'),
        'pool': row.get('pool'),
        'compute': row.get('compute'),
        'params': params,
        'work_spec': work,
        'sample_hash': sample_hash,
        'signature': signature,
        'device': device,
        'reason': reason,
        'errors': [],
        'timing': {
            'scope': SCOPE,
            'excluded_stages': list(EXCLUDED_STAGES),
            'status': status,
            'reason': reason,
        },
        'verification': {'required': bool(k_verification_spec(cfg, row)['required']),
                         'status': 'not_run', 'reason': reason},
        'accounting': {'ok': False, 'reason': reason},
        'notes': [],
    }
    out.update({name: None for name in COST_FIELD_NAMES})
    return out


def _existing_cost_fields(entry: Mapping[str, Any]) -> dict:
    return {name: entry.get(name) for name in COST_FIELD_NAMES}


def _strip_internal(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _strip_internal(v) for k, v in value.items()
                if not str(k).startswith('_')}
    if isinstance(value, list):
        return [_strip_internal(v) for v in value]
    if isinstance(value, tuple):
        return [_strip_internal(v) for v in value]
    if isinstance(value, np.ndarray):
        return None
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _public_condition_record(record: Mapping[str, Any]) -> dict:
    """确保写入 bench.json 的记录不含内部 numpy 预测键。"""
    return _strip_internal(dict(record))


def _summarize_warmup(outputs: Sequence[tuple[Mapping[str, Any], float]],
                      errors: Sequence[str]) -> dict:
    latencies: list[float] = []
    calls = 0
    fwd = 0
    hits = 0
    tokens = 0
    wall = 0.0
    for raw, elapsed in outputs:
        wall += float(elapsed)
        for key in ('latencies_seconds', 'latencies'):
            if isinstance(raw.get(key), list):
                latencies.extend(float(v) for v in raw[key] if isinstance(v, (int, float)))
                break
        calls += int(raw.get('calls', 0) or 0)
        fwd += int(raw.get('forward_pairs', raw.get('forward_pairs_count', 0)) or 0)
        hits += int(raw.get('cache_hits', raw.get('prediction_cache_hits', 0)) or 0)
        tokens += int(raw.get('prompt_tokens', raw.get('tokens', 0)) or 0)
    return {
        'rounds': len(outputs),
        'total_wall_s': float(wall),
        'requests': len(latencies),
        'calls_count': int(calls),
        'forward_pairs_count': int(fwd),
        'prediction_cache_hits': int(hits),
        'prompt_tokens': int(tokens),
        'errors': list(errors)[:10],
    }


def _normalize_throughput(value: Any) -> dict:
    if not isinstance(value, Mapping):
        return {'status': 'failed', 'reason': f'invalid_throughput_return:{type(value).__name__}'}
    status = str(value.get('status', 'measured'))
    out: dict[str, Any] = {
        'status': status,
        'component': value.get('component'),
        'batch_size': (None if value.get('batch_size') is None else
                       _as_int(value.get('batch_size'), 'batch_size', minimum=1)),
        'batches': (None if value.get('batches') is None else
                    _as_int(value.get('batches'), 'batches', minimum=0)),
        'pairs': (None if value.get('pairs') is None else
                  _as_int(value.get('pairs'), 'pairs', minimum=0)),
        'seconds': (None if value.get('seconds') is None else
                    _finite_float(value.get('seconds'), 'seconds', minimum=0.0)),
        'pairs_per_second': (None if value.get('pairs_per_second') is None else
                             _finite_float(value.get('pairs_per_second'),
                                           'pairs_per_second', minimum=0.0)),
        'tokens': (None if value.get('tokens') is None else
                   _as_int(value.get('tokens'), 'tokens', minimum=0)),
        'prompts_total': (None if value.get('prompts_total') is None else
                          _as_int(value.get('prompts_total'), 'prompts_total', minimum=0)),
        'reason': str(value.get('reason') or ''),
        'notes': str(value.get('notes') or ''),
    }
    if status == 'measured':
        if out['batch_size'] is None or out['batches'] is None or out['pairs'] is None \
                or out['seconds'] is None:
            out['status'] = 'failed'
            out['reason'] = 'throughput_missing_fields'
        elif out['pairs_per_second'] is None and out['seconds'] > 0:
            out['pairs_per_second'] = float(out['pairs']) / float(out['seconds'])
    return out


def _runner_prepare(runner: Any, rid: str, mode: str, *, sample: Mapping[str, Any],
                    cfg: Mapping[str, Any], root: Path, device: str) -> None:
    fn = getattr(runner, 'prepare', None)
    if callable(fn):
        fn(rid, mode, sample=sample, cfg=cfg, root=root, device=device)


def _run_one_condition(*, rid: str, row: Mapping[str, Any], cfg: Mapping[str, Any],
                       sample: Mapping[str, Any], sample_hash: str,
                       signature: str, protocol: Mapping[str, Any],
                       root: Path, device: str, runner: Any,
                       sync: Callable[[], None], clock: Callable[[], float],
                       fixed_inputs_loader: Callable[[Mapping[str, Any], str], dict],
                       raw_atol: float, fusion_atol: float) -> dict:
    warmup_rounds = _as_int(protocol.get('warmup_rounds', 10), 'warmup_rounds', minimum=0)
    repeats = _as_int(protocol.get('repeats', 3), 'repeats', minimum=1)
    work = condition_work_spec(cfg, row)
    kspec = k_verification_spec(cfg, row)
    expected_pairs = expected_pairs_for_turns(work, int(sample['turns_total']))
    fatal_errors: list[str] = []
    warnings: list[str] = []
    total_wall = 0.0
    warmup_summary: dict[str, dict] = {}
    throughput: dict[str, Any] = {'status': 'not_run',
                                   'reason': 'fixed_batch_not_attempted'}
    mode_records: dict[str, list[dict]] = {m: [] for m in MODES}
    predictions_by_domain: dict[str, Any] | None = None
    cached_by_domain: dict[str, dict] | None = None
    cached_load_error: str | None = None
    if kspec['required']:
        try:
            cached_by_domain = {}
            for domain in sample.get('domains') or []:
                if not (sample.get('turns_by_domain') or {}).get(domain):
                    continue
                cached = fixed_inputs_loader(cfg, str(domain))
                if not isinstance(cached, Mapping):
                    raise ValueError(f'{domain}: fixed_inputs_loader 返回非对象')
                cached_by_domain[str(domain)] = dict(cached)
        except Exception as exc:  # noqa: BLE001
            cached_load_error = repr(exc)
            cached_by_domain = None

    # 热身：warm_nocache 先填充预测缓存，随后 cache_hit 热身
    for wm in ('warm_nocache', 'cache_hit'):
        try:
            _runner_prepare(runner, rid, wm, sample=sample, cfg=cfg,
                            root=root, device=device)
        except Exception as exc:  # noqa: BLE001
            fatal_errors.append(f'prepare_warmup_{wm}:{exc!r}')
            warmup_summary[wm] = {'rounds': 0, 'errors': [repr(exc)]}
            continue
        outs: list[tuple[Mapping[str, Any], float]] = []
        w_errs: list[str] = []
        for wi in range(warmup_rounds):
            try:
                raw, elapsed = _run_timed(
                    lambda wm=wm, wi=wi: runner.run_round(
                        rid, wm, phase='warmup', repeat=wi, sample=sample,
                        cfg=cfg, root=root, device=device),
                    sync=sync, clock=clock)
                total_wall += elapsed
                if isinstance(raw, Mapping):
                    outs.append((raw, elapsed))
                else:
                    w_errs.append(f'warmup_{wm}_round{wi}:non_mapping_return')
                if wm == 'warm_nocache' and predictions_by_domain is None \
                        and isinstance(raw, Mapping) and isinstance(raw.get('predictions'), Mapping):
                    # 仅用于核验的真实前向预测；热身结果同样来自真实前向
                    predictions_by_domain = raw['predictions']
            except Exception as exc:  # noqa: BLE001
                w_errs.append(f'warmup_{wm}_round{wi}:{exc!r}')
                fatal_errors.append(f'warmup_{wm}_round{wi}:{exc!r}')
        if w_errs and wm == 'warm_nocache':
            warmup_summary[wm] = _summarize_warmup(outs, w_errs)
        else:
            warmup_summary[wm] = _summarize_warmup(outs, w_errs)

    # 固定 batch 吞吐：在 warm 模型已加载后尝试，独立于主计时
    try:
        _runner_prepare(runner, rid, 'warm_nocache', sample=sample, cfg=cfg,
                        root=root, device=device)
        if hasattr(runner, 'measure_fixed_batch'):
            raw_tp = runner.measure_fixed_batch(
                rid, sample=sample, cfg=cfg, root=root, device=device,
                batch_size=8)
            throughput = _normalize_throughput(raw_tp)
        else:
            throughput = {'status': 'not_run', 'reason': 'runner_no_fixed_batch_hook'}
    except Exception as exc:  # noqa: BLE001
        throughput = {'status': 'failed', 'reason': f'throughput_error:{exc!r}'}

    schedule = build_mode_schedule(signature, repeats, MODES)
    schedule_errors: list[str] = []
    for block in schedule:
        for mode in block['order']:
            try:
                _runner_prepare(runner, rid, mode, sample=sample, cfg=cfg,
                                root=root, device=device)
            except Exception as exc:  # noqa: BLE001
                schedule_errors.append(
                    f'repeat{block["repeat"]}:{mode}:prepare:{exc!r}')
                continue
            try:
                raw, elapsed = _run_timed(
                    lambda mode=mode, block=block: runner.run_round(
                        rid, mode, phase='measure', repeat=int(block['repeat']),
                        sample=sample, cfg=cfg, root=root, device=device),
                    sync=sync, clock=clock)
                total_wall += elapsed
                record = normalize_round_output(
                    raw, condition_id=rid, mode=mode,
                    repeat=int(block['repeat']), wall_s=elapsed)
            except Exception as exc:  # noqa: BLE001
                schedule_errors.append(
                    f'repeat{block["repeat"]}:{mode}:run:{exc!r}')
                continue
            if mode in ('cold_start', 'warm_nocache') and predictions_by_domain is None \
                    and isinstance(raw, Mapping) and isinstance(raw.get('predictions'), Mapping):
                predictions_by_domain = raw['predictions']
            mode_records[mode].append(record)

    if schedule_errors:
        fatal_errors.extend(schedule_errors)
    mode_aggregates: dict[str, dict] = {}
    for mode in MODES:
        recs = mode_records[mode]
        try:
            agg = aggregate_mode_repeats(
                mode, recs, expected_repeats=repeats,
                expected_pairs=expected_pairs)
            mode_aggregates[mode] = agg
            if not agg['accounting_ok']:
                fatal_errors.append(f'{mode}:accounting_errors:{agg["errors"][:5]}')
            if not agg['consistency_ok']:
                fatal_errors.append(f'{mode}:repeat_count_inconsistent:{agg["errors"][:5]}')
        except Exception as exc:  # noqa: BLE001
            fatal_errors.append(f'{mode}:aggregate_error:{exc!r}')
            mode_aggregates[mode] = {
                'status': 'failed', 'reason': repr(exc),
                'accounting_ok': False, 'consistency_ok': False,
            }

    verification: dict
    if kspec['required']:
        if cached_load_error is not None or cached_by_domain is None:
            verification = {
                'required': True, 'status': 'not_run', 'kind': kspec['kind'],
                'row_id': rid, 'spec': kspec,
                'reason': f'cached_inputs_unavailable:{cached_load_error}',
                'errors': [],
                'tolerances': {'raw_score_atol': raw_atol,
                               'fusion_score_atol': fusion_atol},
            }
        else:
            cached_oof: dict[str, dict] = {}
            oof_errors: list[str] = []
            try:
                for domain, cached in cached_by_domain.items():
                    sample_topics = list(
                        (sample.get('topics_by_domain') or {}).get(domain, []))
                    if not sample_topics:
                        continue
                    oof = _load_cached_oof_by_domain(
                        root, rid, domain, sample_topics, cached['baseline'])
                    if oof is not None:
                        cached_oof[domain] = oof
            except Exception as exc:  # noqa: BLE001
                oof_errors.append(f'cached_oof_load_error:{exc!r}')
            try:
                verification = verify_k_condition(
                    cfg=cfg, row=row, sample=sample,
                    cached_by_domain=cached_by_domain,
                    predictions_by_domain=predictions_by_domain,
                    cached_oof_by_domain=cached_oof if not oof_errors else None,
                    raw_atol=raw_atol, fusion_atol=fusion_atol)
                if oof_errors:
                    verification['status'] = 'failed'
                    verification.setdefault('errors', []).extend(oof_errors)
                    verification['reason'] = ';'.join(verification['errors'][:5])
            except Exception as exc:  # noqa: BLE001
                verification = {
                    'required': True, 'status': 'not_run', 'kind': kspec['kind'],
                    'row_id': rid, 'spec': kspec,
                    'reason': f'verification_exception:{exc!r}',
                    'errors': [repr(exc)],
                    'tolerances': {'raw_score_atol': raw_atol,
                                   'fusion_score_atol': fusion_atol},
                }
    else:
        verification = {'required': False, 'status': 'not_applicable',
                        'kind': None, 'row_id': rid}

    timing_complete = all(
        isinstance(mode_aggregates.get(m), Mapping)
        and 'elapsed_s' in mode_aggregates[m]
        and mode_aggregates[m].get('accounting_ok')
        and mode_aggregates[m].get('consistency_ok')
        for m in MODES)
    if fatal_errors:
        status = 'failed'
        reason = ';'.join(fatal_errors[:5])
    elif not timing_complete:
        status = 'failed'
        reason = 'timing_incomplete'
    elif kspec['required'] and verification.get('status') == 'failed':
        status = 'verification_failed'
        reason = str(verification.get('reason') or 'k_verification_failed')
    elif kspec['required'] and verification.get('status') != 'passed':
        status = 'measured_unverified'
        reason = f"k_verification_{verification.get('status')}:{verification.get('reason')}"
    else:
        status = 'measured'
        reason = ''
    verif_status = str(verification.get('status') or 'not_run')
    cost_fields = derive_cost_fields(
        mode_aggregates, status=status, verification_status=verif_status)
    timing_modes: dict[str, Any] = {}
    for mode in MODES:
        agg = mode_aggregates.get(mode)
        if isinstance(agg, Mapping) and 'elapsed_s' in agg:
            timing_modes[mode] = agg
        else:
            timing_modes[mode] = {'status': 'failed',
                                  'reason': str((agg or {}).get('reason', 'missing'))}
    result = {
        'id': rid,
        'status': status,
        'priority': row.get('priority'),
        'group': row.get('group'),
        'pool': row.get('pool'),
        'compute': row.get('compute'),
        'params': C.resolve_params(cfg, row),
        'work_spec': work,
        'sample_hash': sample_hash,
        'signature': signature,
        'device': device,
        'timing': {
            'scope': SCOPE,
            'excluded_stages': list(EXCLUDED_STAGES),
            'warmup_rounds': warmup_rounds,
            'repeats': repeats,
            'schedule': schedule,
            'warmup': warmup_summary,
            'modes': timing_modes,
            'fixed_batch_throughput': throughput,
            'protocol_wall_s': float(total_wall),
            'timing_note': (
                'CUDA 同步包围每轮与每请求计时；单请求延迟按请求/轮次记录；'
                'p50/p95 同时给重复中位数与合并值；计时边界见 scope'),
        },
        'accounting': {
            'expected_pairs': int(expected_pairs),
            'expected_pairs_per_turn': int(work['pairs_per_turn']),
            'work_spec': work,
            'ok': bool(timing_complete and not fatal_errors),
            'errors': list(fatal_errors)[:20],
        },
        'verification': verification,
        'errors': list(fatal_errors)[:50],
        'notes': list(warnings)[:20],
        'reason': reason,
        'measured_at_utc': utc_now(),
        **{name: cost_fields.get(name) for name in COST_FIELD_NAMES},
    }
    return result


def run_benchmark(root: str | Path, cfg: Mapping[str, Any] | None = None,
                  conditions: Sequence[str] | str | None = None,
                  device: str = 'cuda', resume: bool = True, *,
                  dry_run: bool = False,
                  max_conversations: int | None = None,
                  runner: Any | None = None,
                  query_loader: Callable[[str], Sequence[Mapping[str, Any]]] | None = None,
                  fixed_inputs_loader: Callable[[Mapping[str, Any], str], dict] | None = None,
                  sync_fn: Callable[[], None] | None = None,
                  clock: Callable[[], float] | None = None,
                  code_sha: str | None = None) -> dict:
    """执行固定样本计时协议，写 bench.json 与 reports/costs_raw.json。

    `runner` 可注入符合 `BenchRunner` 接口的执行器（测试不加载模型）；默认使用
    `ProjectBenchRunner`。`dry_run=True` 只返回计划，不写文件、不加载模型。
    """
    J.enforce_offline_env()
    cfg_obj = dict(cfg) if cfg is not None else C.load_config()
    if not cfg_obj.get('_config_path'):
        cfg_obj['_config_path'] = str(C.DEFAULT_CONFIG)
    C.validate_config(cfg_obj)
    root_path = Path(root)
    all_ids, requested_ids = _resolve_conditions(cfg_obj, conditions)
    bench_cfg = dict(cfg_obj.get('benchmark') or {})
    warmup_rounds = _as_int(bench_cfg.get('warmup_rounds', 10), 'warmup_rounds', minimum=0)
    repeats = _as_int(bench_cfg.get('repeats', 3), 'repeats', minimum=1)

    sample: dict | None = None
    sample_error: str | None = None
    if dry_run:
        try:
            sample = select_benchmark_sample(
                cfg_obj, max_conversations=max_conversations,
                query_loader=query_loader)
        except Exception as exc:  # noqa: BLE001
            sample_error = repr(exc)
        plan_conditions = []
        for rid in requested_ids:
            row = C.row_by_id(cfg_obj, rid)
            schedule_seed = _seed_u64(['top100-ablation-bench-plan', rid, str(
                (sample or {}).get('sample_hash', 'unloaded'))])
            plan_conditions.append({
                'id': rid,
                'status': 'planned',
                'priority': row.get('priority'),
                'group': row.get('group'),
                'pool': row.get('pool'),
                'compute': row.get('compute'),
                'params': C.resolve_params(cfg_obj, row),
                'work_spec': condition_work_spec(cfg_obj, row),
                'verification_spec': k_verification_spec(cfg_obj, row),
                'planned_schedule': build_mode_schedule(
                    schedule_seed, repeats, MODES),
                'pairs_per_pass': (
                    expected_pairs_for_turns(condition_work_spec(cfg_obj, row),
                                             int(sample['turns_total']))
                    if sample is not None else None),
            })
        return {
            'stage': 'bench',
            'dry_run': True,
            'schema': SCHEMA_BENCH,
            'root': str(root_path),
            'config_canonical_sha256': C.config_canonical_sha(cfg_obj),
            'conditions': plan_conditions,
            'protocol': {
                'modes': list(MODES),
                'mode_labels_zh': dict(MODE_LABELS_ZH),
                'mode_notes': dict(MODE_NOTES),
                'warmup_rounds': warmup_rounds,
                'repeats': repeats,
                'scope': SCOPE,
                'excluded_stages': list(EXCLUDED_STAGES),
                'sample_seed': bench_cfg.get('sample_seed', 42),
                'conversation_per_domain_max': bench_cfg.get(
                    'conversation_per_domain_max', 10),
                'max_conversations_override': max_conversations,
                'sample_manifest': sample_manifest(sample) if sample is not None else None,
                'sample_error': sample_error,
            },
            'planned_outputs': {
                'bench': str(root_path / 'bench' / 'bench.json'),
                'costs_raw': str(root_path / 'reports' / 'costs_raw.json'),
            },
        }

    sample = select_benchmark_sample(
        cfg_obj, max_conversations=max_conversations, query_loader=query_loader)
    sample_hash = str(sample['sample_hash'])
    code = code_sha if code_sha is not None else C.code_sha()
    protocol = protocol_descriptor(cfg_obj, sample_hash, conditions=all_ids)
    overall_sig = benchmark_signature(
        cfg_obj, sample_hash, all_ids, device=device, code_sha=code)
    sync = sync_fn or _default_sync(device)
    now_clock = clock or time.perf_counter
    root_path.mkdir(parents=True, exist_ok=True)
    bench_dir = root_path / 'bench'
    reports_dir = root_path / 'reports'
    bench_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    bench_path = bench_dir / 'bench.json'
    costs_path = reports_dir / 'costs_raw.json'

    existing_by_id: dict[str, dict] = {}
    existing_created = None
    if bench_path.is_file():
        try:
            existing = J.read_json(bench_path)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f'{bench_path}: 现有 bench.json 无法解析: {exc!r}') from exc
        if not isinstance(existing, Mapping) or existing.get('schema') != SCHEMA_BENCH:
            raise ValueError(
                f'{bench_path}: 现有文件 schema={existing.get("schema") if isinstance(existing, Mapping) else None!r} '
                f'与 {SCHEMA_BENCH} 不一致，拒绝覆盖')
        existing_created = existing.get('created_utc')
        for ent in existing.get('conditions') or []:
            if isinstance(ent, Mapping) and ent.get('id') is not None:
                existing_by_id[str(ent['id'])] = dict(ent)

    input_loader = fixed_inputs_loader or load_bench_inputs
    if runner is None:
        runner = ProjectBenchRunner(
            root_path, cfg_obj, device, input_loader=input_loader,
            sync=sync, clock=now_clock)
    requested_set = set(requested_ids)
    final_conditions: dict[str, dict] = {}
    for rid in all_ids:
        row = C.row_by_id(cfg_obj, rid)
        sig = condition_signature(
            cfg_obj, row, sample_hash, device=device, code_sha=code,
            protocol=protocol)
        old = existing_by_id.get(rid)
        if rid not in requested_set:
            if resume and old is not None and old.get('signature') == sig:
                final_conditions[rid] = _public_condition_record(old)
            else:
                final_conditions[rid] = _na_condition_result(
                    rid=rid, row=row, cfg=cfg_obj, status='not_run',
                    reason='not_requested', sample_hash=sample_hash,
                    signature=sig, device=device)
            continue
        if resume and old is not None and old.get('signature') == sig \
                and old.get('status') == 'measured':
            kept = _public_condition_record(old)
            kept['resumed'] = True
            final_conditions[rid] = kept
            continue
        try:
            result = _run_one_condition(
                rid=rid, row=row, cfg=cfg_obj, sample=sample,
                sample_hash=sample_hash, signature=sig, protocol=protocol,
                root=root_path, device=device, runner=runner, sync=sync,
                clock=now_clock, fixed_inputs_loader=input_loader,
                raw_atol=DEFAULT_RAW_ATOL, fusion_atol=DEFAULT_FUSION_ATOL)
            final_conditions[rid] = _public_condition_record(result)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            res = _na_condition_result(
                rid=rid, row=row, cfg=cfg_obj, status='failed',
                reason=f'condition_exception:{exc!r}', sample_hash=sample_hash,
                signature=sig, device=device)
            res['errors'] = [repr(exc)]
            final_conditions[rid] = res

    ordered_conditions = [final_conditions[rid] for rid in all_ids]
    cost_rows: list[dict] = []
    for rid in all_ids:
        row = C.row_by_id(cfg_obj, rid)
        res = final_conditions[rid]
        cost_fields = _existing_cost_fields(res)
        # 仅 measured 且核验通过（或无需核验）保留实测字段
        verif = res.get('verification') or {}
        verif_status = str(verif.get('status') or 'not_run')
        if res.get('status') != 'measured' or verif_status not in (
                'not_applicable', 'passed'):
            cost_fields = {name: None for name in COST_FIELD_NAMES}
        reason = str(res.get('reason') or '')
        cost_rows.append(build_cost_record(
            rid, row, str(res.get('status')), reason, cost_fields, sample))
    config_raw = None
    try:
        config_raw = C.config_raw_sha(cfg=cfg_obj)
    except Exception:
        config_raw = None
    bench = {
        'schema': SCHEMA_BENCH,
        'created_utc': existing_created or utc_now(),
        'updated_utc': utc_now(),
        'root': str(root_path),
        'git_sha': code,
        'config_path': cfg_obj.get('_config_path'),
        'config_raw_sha256': config_raw,
        'config_canonical_sha256': C.config_canonical_sha(cfg_obj),
        'protocol': {
            **dict(protocol),
            'signature': overall_sig,
            'sample_manifest': sample_manifest(sample),
            'mode_labels_zh': dict(MODE_LABELS_ZH),
            'mode_notes': dict(MODE_NOTES),
            'timing_note': (
                '每轮计时前后执行 CUDA 同步；延迟为每请求（每轮/每段对话内单turn）秒数；'
                'p50/p95 同时记录三次重复中位数与合并值；固定 batch=8 吞吐单列。'),
            'warmup_policy': (
                'warm_nocache 与 cache_hit 各热身 10 轮；cold_start 不做热身（会破坏冷启动定义）；'
                '随后 3 次重复，模式次序按种子确定性拉丁方轮换交错。'),
        },
        'runner': {
            'type': type(runner).__name__,
            'device': str(device),
            'resume': bool(resume),
        },
        'conditions': ordered_conditions,
        'not_run_ids': [
            rid for rid in all_ids
            if str(final_conditions[rid].get('status')) != 'measured'],
        'notes': [
            '仅 Train OOF 固定百篇候选；未读取 Dev 标签、Dev 预测或 Dev 查询。',
            '未测/失败/未通过核验的条件写 NA 与原因，不填估算值。',
        ],
    }
    costs = {
        'schema': SCHEMA_COSTS_RAW,
        'created_utc': utc_now(),
        'updated_utc': utc_now(),
        'root': str(root_path),
        'scope': SCOPE,
        'sample': sample_manifest(sample),
        'config_canonical_sha256': C.config_canonical_sha(cfg_obj),
        'rows': cost_rows,
    }
    J.atomic_json(bench_path, bench)
    J.atomic_json(costs_path, costs)
    summary_conditions = {}
    for rid in all_ids:
        res = final_conditions[rid]
        summary_conditions[rid] = {
            'status': res.get('status'),
            'reason': res.get('reason'),
            'verification_status': (res.get('verification') or {}).get('status'),
            'inference_seconds': res.get('inference_seconds'),
            'scored_pairs': res.get('scored_pairs'),
            'peak_memory_mb': res.get('peak_memory_mb'),
        }
    return {
        'stage': 'bench',
        'schema': SCHEMA_BENCH,
        'dry_run': False,
        'root': str(root_path),
        'bench_path': str(bench_path),
        'costs_raw_path': str(costs_path),
        'sample_hash': sample_hash,
        'sample': {
            'domains': int(sample['domains_count']),
            'conversations': int(sample['conversations_total']),
            'turns': int(sample['turns_total']),
            'seed': int(sample['seed']),
            'max_conversations_per_domain': sample['max_conversations_per_domain'],
        },
        'signature': overall_sig,
        'conditions': summary_conditions,
        'not_run_ids': list(bench['not_run_ids']),
    }


def stage_bench(root: str | Path, cfg: Mapping[str, Any] | None = None,
                cfg_path: str | Path | None = None, *, conditions: Sequence[str] | str | None = None,
                device: str = 'cuda', dry_run: bool = False, resume: bool = True,
                max_conversations: int | None = None, **kwargs: Any) -> dict:
    """主流水线 `stage_bench` 的薄适配入口。"""
    if cfg is None:
        cfg = C.load_config(cfg_path)
    elif cfg_path is not None and not cfg.get('_config_path'):
        cfg = dict(cfg)
        cfg['_config_path'] = str(cfg_path)
    return run_benchmark(
        root, cfg, conditions=conditions, device=device, resume=resume,
        dry_run=dry_run, max_conversations=max_conversations, **kwargs)


# --------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='RETECO 2a 消融成本计时协议（Train OOF 固定样本，禁止 Dev）')
    p.add_argument('--root', required=True, help='运行根目录（仅写 bench/ 与 reports/）')
    p.add_argument('--config', default=str(C.DEFAULT_CONFIG), help='消融配置文件')
    p.add_argument('--conditions', nargs='+', default=None,
                   help='条件 ID 列表（可用逗号分隔）；默认读取配置 benchmark.conditions')
    p.add_argument('--device', default='cuda', help='CUDA 设备字符串，如 cuda 或 cuda:0')
    p.add_argument('--resume', action='store_true', help='复用签名一致的已测条件')
    p.add_argument('--dry-run', action='store_true', help='只输出计划，不写文件/不加载模型')
    p.add_argument('--max-conversations', type=int, default=None,
                   help='每域最多对话数覆盖（上限受配置约束）')
    return p


def cli_main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = C.load_config(args.config)
    root = Path(args.root)
    if not root.is_absolute():
        root = (Path.cwd() / root).resolve()
    out = run_benchmark(
        root, cfg, conditions=args.conditions, device=args.device,
        resume=bool(args.resume), dry_run=bool(args.dry_run),
        max_conversations=args.max_conversations)
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return 0


__all__ = [
    'SCHEMA_BENCH', 'SCHEMA_COSTS_RAW', 'SCHEMA_SAMPLE', 'SCHEMA_WORK_SPEC',
    'MODES', 'MODE_LABELS_ZH', 'MODE_NOTES', 'SCOPE', 'EXCLUDED_STAGES',
    'COST_FIELD_NAMES', 'DEFAULT_RAW_ATOL', 'DEFAULT_FUSION_ATOL',
    'utc_now', 'select_benchmark_sample', 'sample_manifest', 'build_mode_schedule',
    'percentile', 'summarize_latencies', 'condition_work_spec',
    'expected_pairs_for_turns', 'check_cache_accounting', 'protocol_descriptor',
    'condition_signature', 'benchmark_signature', 'k_verification_spec',
    'verify_k_condition', 'normalize_round_output', 'aggregate_mode_repeats',
    'derive_cost_fields', 'build_cost_record', 'BenchRunner', 'load_bench_inputs',
    'ProjectBenchRunner', 'run_benchmark', 'stage_bench', 'build_parser', 'cli_main',
]


if __name__ == '__main__':
    raise SystemExit(cli_main())
