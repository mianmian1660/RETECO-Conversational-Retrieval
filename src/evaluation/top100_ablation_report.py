"""RETECO 2a 最佳方案消融：报告导出、交互/覆盖/成本汇总与图表。

做什么：
- 汇总 87 条任务真实状态（82 排序 + 5 覆盖诊断）：读取 ``tasks/``、``jobs/ledger.jsonl``、
  ``oof/``、``seals/`` 与 ``audit/``，区分 unrun / running / partial / failed / complete /
  equivalent_no_change / passed_audit；
- 生成 ``reports/status.csv``、``main.csv``/``main.json``、``contrasts.csv``、``domain.csv``、
  ``fold.csv``、``slice.csv``、``interactions.csv``、``costs.csv``、``coverage.csv``、
  ``summary.json`` 与中文 ``report.md``；数值保持全精度，未测量项输出 NA 并写明原因；
- A 的 2^3 组合、边际、交互与 Shapley；V/VN 的视角集合与 2^4 边际；N/S 采样对照；
  R 覆盖诊断、成本账本和未完成项恢复命令；
- 使用 matplotlib Agg 输出矢量 PDF 与 PNG（无数据时跳过并在 summary 记录原因）；
- 仅读取运行根、配置与矩阵元信息；绝不读取 Dev 标签或 Dev 预测。

关键约束：
- 本模块只读输入、只在 ``<root>/reports``（或 ``--out-prefix``）原子写出；
- 未完成条件不估算分数、不把计划预算写成实测成本；
- 检验族与 Holm 顺序固定；未完成项仅在 Holm 中按 p=1 占位并在对照表标 not_completed；
- 公开 Dev 0.716658 仅作固定方案历史参照，本次不重开 Dev。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import importlib
import io
import json
import math
import os
import time
from collections import Counter, OrderedDict, defaultdict
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from common import top100_ablation as C  # noqa: E402
from common.joint import (  # noqa: E402
    REPO,
    atomic_json,
    atomic_write_bytes,
    fingerprint,
    read_json,
    read_jsonl,
    sha256_file,
)

# --------------------------------------------------------------------------- 常量

SCHEMA_SUMMARY = 'top100-ablation-report-v1'
STATUS_VALUES = (
    'unrun', 'running', 'partial', 'failed', 'complete',
    'equivalent_no_change', 'passed_audit',
)
FAMILY_ORDER = tuple(C.FAMILY_ORDER)
NA = 'NA'
PUBLIC_DEV_REFERENCE = 0.716658
PUBLIC_DEV_NOTE = (
    '公开 Dev 宏平均 nDCG@10 = 0.716658 为已固定方案 joint_evidence 的历史冻结参照；'
    '本次全部新增结果只使用 Train 五折 OOF，不重新读取 Dev 标签或预测，也不据此换方案、调权或筛选条件。'
)
METRIC_KEYS = ('ndcg10', 'mrr100', 'hit1', 'recall100')
SLICES = (
    'first_turn', 'second_turn', 'third_plus',
    'single_positive', 'multi_positive',
    'best_pos_rank_1', 'best_pos_rank_2_10', 'best_pos_rank_11_30',
    'best_pos_rank_31_100', 'best_pos_rank_outside', 'unlabeled_R0',
)
VIEW_KEYS = tuple(C.VIEW_KEYS)
VIEW_NAMES = {'U': 'query_only', 'C': 'current_chunk', 'A': 'author_prompt', 'Q': 'qwen_check'}

METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    'ndcg10': ('ndcg10', 'ndcg@10', 'ndcg_at_10', 'macro_ndcg10',
               'domain_macro_ndcg10', 'oof_ndcg', 'ndcg_10', 'ndcg'),
    'mrr100': ('mrr100', 'mrr@100', 'mrr_at_100', 'oof_mrr100', 'mrr_100', 'mrr',
               'recip_rank'),
    'hit1': ('hit1', 'hit@1', 'hit_at_1', 'top1_hit', 'top_1_hit', 'oof_top1_hit',
             'hit_1', 'hit1_rate'),
    'recall100': ('recall100', 'recall@100', 'recall_at_100', 'oof_recall100',
                  'recall_100', 'recall'),
}

MAIN_COLUMNS = [
    'id', 'status', 'priority', 'pool', 'folds', 'turns',
    'ndcg10', 'mrr100', 'hit1', 'recall100',
    'delta_to_full', 'gain_vs_direct',
    'effect_left', 'effect_right', 'effect', 'ci_low', 'ci_high',
    'p_raw', 'p_holm', 'family', 'wins_fold', 'wins_domain',
    'train_seconds', 'inference_seconds', 'gpu_hours', 'scored_pairs',
    'peak_memory', 'git_sha', 'config_sha', 'run_path', 'reason',
]
CONTRAST_COLUMNS = [
    'id', 'family', 'order',
    'effect_left', 'effect_right', 'effect', 'ci_low', 'ci_high',
    'p_raw', 'p_holm', 'status', 'left_ndcg10', 'right_ndcg10',
    'wins_fold', 'wins_domain', 'note',
]
DOMAIN_COLUMNS = [
    'id', 'domain', 'status', 'pool', 'turns',
    'ndcg10', 'mrr100', 'hit1', 'recall100',
    'delta_to_full', 'gain_vs_direct', 'contrast_effect', 'wins', 'reason',
]
FOLD_COLUMNS = [
    'id', 'fold', 'status', 'ndcg10', 'turns',
    'domains_available', 'domains_expected', 'domains_reported',
    'domains_present', 'domains_missing', 'reason',
]
SLICE_COLUMNS = [
    'id', 'slice', 'status', 'pool', 'turns', 'ndcg10',
    'delta_to_ref', 'domains_present', 'domains_available',
    'domains_expected', 'domains_list', 'reason',
]
INTERACTION_COLUMNS = [
    'kind', 'key', 'quantity', 'label', 'row_id', 'context',
    'd', 'a', 'e', 'ndcg10', 'delta_to_full', 'delta_to_direct',
    'value', 'value_2', 'mean_gain', 'min_gain', 'max_gain', 'reversed',
    'effect', 'ci_low', 'ci_high', 'p_raw', 'p_holm',
    'shapley_D', 'shapley_T', 'shapley_E', 'sum', 'total',
    'identity_residual', 'identity_ok', 'status', 'reason',
]
COST_FIELDS = [
    'train_seconds', 'inference_seconds', 'gpu_hours', 'scored_pairs',
    'peak_memory', 'light_calls', 'cache_hits',
]
COST_COLUMNS = [
    'id', 'status', 'priority', 'compute', 'group', 'pool',
    'train_seconds', 'inference_seconds', 'gpu_hours', 'scored_pairs',
    'peak_memory', 'peak_memory_unit', 'light_calls', 'cache_hits',
    'fit_seconds', 'wall_seconds', 'cache_misses',
    'missing', 'planned_budget', 'planned_scored_pairs', 'planned_gpu_hours',
    'budget_basis', 'source', 'note', 'reason',
]
COVERAGE_COLUMNS = [
    'id', 'status', 'priority', 'pool_source', 'compare_to', 'turns',
    'positives_in_pool', 'no_positive_turns', 'recall150', 'recall150_unpadded',
    'reachable_ndcg10_upper', 'unique_positives', 'lost_positives',
    'pool_unique_positives', 'gained_positives',
    'zero_padding_count', 'zero_padding_disclosed',
    'supplement_relevant_docs', 'supplement_to_A000_top100',
    'supplement_to_A111_top10', 'supplement_to_A111_top1',
    'domains_reported', 'domains_expected',
    'recall150_delta_to_compare', 'reachable_ndcg10_delta_to_compare',
    'note', 'reason',
]
STATUS_COLUMNS = [
    'id', 'status', 'priority', 'compute', 'group', 'pool',
    'folds', 'turns', 'domains', 'sealed_batch', 'row_path', 'reason',
]

FIGURE_CAPTIONS_ZH = {
    'fig_a_core_contrasts': '图 A：三项消融与 N-random 对照的配对效应（左减右，95% 配对区间，零线为无差异）',
    'fig_slice_first_vs_followup': '图 B：核心对照在首轮、第二轮与第三轮及以后的分层差值（左减右）',
    'fig_quality_vs_cost': '图 C：同一模型历史变体的计时对照',
    'fig_w_weight_curves': '图 D：D/T/E 权重低-原-高三点曲线与截断/绝对分变体（不用于替换冻结权重）',
    'fig_a_shapley': '图 E：A 三修正项 Shapley 分摊（若有区间则画 95% 区间；分摊不是因果归因）',
    'fig_v_view_subsets': '图 F：V/VN 视角集合移除与单视角增量对照',
    'fig_k_depth_curves': '图 G：K 打分深度与前缀锁定深度曲线',
    'fig_h_history_sensitivity': '图 H：H 单模型在不同可见历史下的敏感性',
    'fig_n_sampling_policies': '图 I：N 负例采样策略相对完整方案的配对效应',
    'fig_s_seed_repeats': '补充图：S 重复种子下难例与随机采样的配对差值',
}
REQUIRED_FIGURES = (
    'fig_a_core_contrasts', 'fig_slice_first_vs_followup', 'fig_quality_vs_cost',
    'fig_w_weight_curves', 'fig_a_shapley', 'fig_v_view_subsets',
    'fig_k_depth_curves', 'fig_h_history_sensitivity', 'fig_n_sampling_policies',
)


# --------------------------------------------------------------------------- 基础工具

def utc_now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return int(round(v))


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value in (0, 1):
            return bool(value)
    if isinstance(value, str):
        s = value.strip().lower()
        if s in ('1', 'true', 'yes', 'y', 'ok', 'passed', 'pass', 'verified'):
            return True
        if s in ('0', 'false', 'no', 'n', 'failed', 'fail', 'error'):
            return False
    return None


def _norm_key(key: Any) -> str:
    return str(key).strip().lower().replace('-', '_').replace(' ', '_')


def _first_number(mapping: Any, aliases: Sequence[str]) -> float | None:
    if not isinstance(mapping, Mapping):
        return None
    for key in aliases:
        if key in mapping:
            v = _as_float(mapping[key])
            if v is not None:
                return v
    norm = {_norm_key(k): v for k, v in mapping.items()}
    for key in aliases:
        nk = _norm_key(key)
        if nk in norm:
            v = _as_float(norm[nk])
            if v is not None:
                return v
    return None


def _first_int(mapping: Any, aliases: Sequence[str]) -> int | None:
    if not isinstance(mapping, Mapping):
        return None
    for key in aliases:
        if key in mapping:
            v = _as_int(mapping[key])
            if v is not None:
                return v
    norm = {_norm_key(k): v for k, v in mapping.items()}
    for key in aliases:
        nk = _norm_key(key)
        if nk in norm:
            v = _as_int(norm[nk])
            if v is not None:
                return v
    return None


def _first_present(mapping: Any, aliases: Sequence[str]) -> Any:
    if not isinstance(mapping, Mapping):
        return None
    for key in aliases:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    norm = {_norm_key(k): v for k, v in mapping.items()}
    for key in aliases:
        nk = _norm_key(key)
        if nk in norm and norm[nk] is not None:
            return norm[nk]
    return None


def _clean_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_clean_json(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, (float, np.float64)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (int, str, bool)) or value is None:
        return value
    return str(value)


def _csv_value(value: Any) -> str:
    if value is None:
        return NA
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return repr(v) if math.isfinite(v) else NA
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return str(int(value))
    if isinstance(value, (bool, np.bool_)):
        return 'true' if bool(value) else 'false'
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(_clean_json(value), ensure_ascii=False, sort_keys=True)
    return str(value)


def _path_under(base: Path, target: Path) -> bool:
    try:
        target.resolve().relative_to(base.resolve())
        return True
    except Exception:
        return False


def _display_path(path: Any, root: Path | None = None) -> str:
    p = Path(path)
    try:
        rp = p.resolve()
    except Exception:
        return str(p)
    candidates: list[Path] = []
    if root is not None:
        candidates.append(Path(root).resolve())
    candidates.append(REPO.resolve())
    for base in candidates:
        try:
            return str(rp.relative_to(base))
        except Exception:
            continue
    return str(rp)


def _is_dev_relative(rel: Path | str) -> bool:
    parts = [str(x).lower() for x in Path(rel).parts]
    if any(p == 'dev' for p in parts):
        return True
    name = parts[-1] if parts else ''
    return name.startswith('dev_') or name in ('dev.json', 'dev_eval.json', 'dev_per_turn.json')


def _safe_read_json(path: Path, warnings: list[str] | None = None,
                    *, root: Path | None = None, label: str | None = None) -> Any:
    if root is not None and not _path_under(root, path):
        if warnings is not None:
            warnings.append(f'{label or path}: 路径越界，跳过')
        return None
    try:
        rel = path.resolve().relative_to(root.resolve()) if root is not None else path
    except Exception:
        rel = path
    if _is_dev_relative(rel):
        if warnings is not None:
            warnings.append(f'{label or path}: 跳过 Dev 命名路径')
        return None
    if not path.is_file():
        return None
    try:
        return read_json(path)
    except Exception as exc:  # noqa: BLE001
        if warnings is not None:
            warnings.append(f'{label or path}: {type(exc).__name__}: {exc}')
        return None


def _write_csv(path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> Path:
    buf = io.StringIO(newline='')
    writer = csv.writer(buf, lineterminator='\n')
    writer.writerow(list(columns))
    for row in rows:
        writer.writerow([_csv_value(row.get(col)) for col in columns])
    return atomic_write_bytes(path, buf.getvalue().encode('utf-8'))


def _write_text(path: Path, text: str) -> Path:
    return atomic_write_bytes(path, text.encode('utf-8'))


def _result_dir(root: Path, cfg: Mapping[str, Any]) -> Path:
    return root / 'reports'


# --------------------------------------------------------------------------- 完成记录适配

def _entry_metrics(entry: Any) -> dict[str, Any]:
    empty = {k: None for k in METRIC_KEYS}
    empty['turns'] = None
    if isinstance(entry, (int, float, np.floating, np.integer)) and not isinstance(entry, bool):
        empty['ndcg10'] = _as_float(entry)
        return empty
    if not isinstance(entry, Mapping):
        return empty
    containers: list[Mapping[str, Any]] = [entry]
    for key in ('metrics', 'macro', 'summary', 'values', 'metric'):
        sub = entry.get(key)
        if isinstance(sub, Mapping):
            containers.append(sub)
    out: dict[str, Any] = {}
    for metric, aliases in METRIC_ALIASES.items():
        val = None
        for c in containers:
            val = _first_number(c, aliases)
            if val is not None:
                break
        out[metric] = val
    turns = None
    for c in containers:
        turns = _first_int(c, ('turns', 'samples', 'n_turns', 'turn_count', 'turns_count'))
        if turns is not None:
            break
    out['turns'] = turns
    return out


def _fold_value_from_collection(folds: Any, f: int) -> Any:
    if isinstance(folds, Mapping):
        for key in (f, str(f), f'fold{f}', f'fold_{f}'):
            if key in folds:
                return folds[key]
        for key, val in folds.items():
            if isinstance(key, str) and key.strip().lower() in (str(f), f'fold{f}', f'fold_{f}'):
                return val
        return None
    if isinstance(folds, (list, tuple)):
        return folds[f] if f < len(folds) else None
    return None


def _fold_entry(val: Any, fold: int) -> dict[str, Any]:
    m = _entry_metrics(val)
    turns = m.get('turns')
    domains: list[str] | None = None
    status = None
    derived = False
    if isinstance(val, Mapping):
        cand = _first_present(val, ('domains', 'domains_ok', 'domains_present', 'domain_list'))
        if isinstance(cand, (list, tuple)):
            domains = [str(x) for x in cand]
        elif isinstance(cand, int) and not isinstance(cand, bool):
            domains = None
        status_raw = val.get('status')
        if status_raw is not None:
            status = str(status_raw).strip().lower()
        derived = bool(val.get('derived_macro'))
        f_val = _as_int(val.get('fold'))
        if f_val is not None:
            fold = f_val
    return {
        'fold': int(fold), 'metrics': {k: m.get(k) for k in METRIC_KEYS},
        'turns': turns, 'domains': domains, 'status': status,
        'derived_macro': derived,
    }


def _fold_entries_from_domain_map(domain_map: Mapping[str, Any], domains: Sequence[str],
                                  n_folds: int) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for f in range(n_folds):
        dom_vals: list[float] = []
        doms: list[str] = []
        turns_total = 0
        turns_known = False
        for d in domains:
            if d not in domain_map:
                continue
            ent = domain_map[d]
            folds = None
            if isinstance(ent, Mapping):
                folds = _first_present(ent, ('folds', 'per_fold', 'fold_ndcg', 'fold_metrics'))
            fv = _fold_value_from_collection(folds, f)
            if fv is None:
                continue
            fe = _fold_entry(fv, f)
            val = fe['metrics'].get('ndcg10')
            if val is None:
                continue
            dom_vals.append(float(val))
            doms.append(str(d))
            if fe.get('turns') is not None:
                turns_total += int(fe['turns'])
                turns_known = True
        if dom_vals:
            out[f] = {
                'fold': f,
                'metrics': {'ndcg10': float(np.mean(dom_vals)), 'mrr100': None,
                            'hit1': None, 'recall100': None},
                'turns': turns_total if turns_known else None,
                'domains': doms, 'status': 'complete', 'derived_macro': True,
            }
    return out


def _normalize_per_domain(raw: Mapping[str, Any], cfg: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    domains = [str(d) for d in cfg['domains']]
    dset = set(domains)
    candidates: list[Any] = []
    for key in ('per_domain', 'domain_metrics', 'by_domain', 'domain_results', 'domains'):
        if key in raw:
            candidates.append(raw[key])
    if isinstance(raw.get('metrics'), Mapping):
        for key in ('per_domain', 'by_domain', 'domain_metrics'):
            if key in raw['metrics']:
                candidates.append(raw['metrics'][key])
    src: Mapping[str, Any] | None = None
    for cand in candidates:
        if isinstance(cand, Mapping) and set(str(k) for k in cand.keys()) & dset:
            src = cand
            break
        if isinstance(cand, (list, tuple)):
            entries = {}
            for item in cand:
                if isinstance(item, Mapping):
                    name = item.get('domain', item.get('name'))
                    if name is not None and str(name) in dset:
                        entries[str(name)] = item
            if entries:
                src = entries
                break
    out: dict[str, dict[str, Any]] = {}
    if not isinstance(src, Mapping):
        return out
    for d in domains:
        if d not in src:
            continue
        e = src[d]
        if isinstance(e, Mapping):
            m = _entry_metrics(e)
            folds = None
            for key in ('folds', 'per_fold', 'fold_ndcg', 'fold_metrics', 'by_fold'):
                if key in e:
                    folds = e[key]
                    break
            status_raw = e.get('status')
            out[d] = {
                **m,
                'status': str(status_raw).strip().lower() if status_raw is not None else None,
                'folds': folds,
            }
        elif isinstance(e, (int, float, np.floating, np.integer)) and not isinstance(e, bool):
            out[d] = {'ndcg10': _as_float(e), 'mrr100': None, 'hit1': None,
                      'recall100': None, 'turns': None, 'status': None, 'folds': None}
    return out


def _normalize_per_fold(raw: Mapping[str, Any], cfg: Mapping[str, Any],
                        per_domain: Mapping[str, Mapping[str, Any]] | None = None) -> list[dict[str, Any]]:
    n_folds = int((cfg.get('folds') or {}).get('n', 5))
    domains = [str(d) for d in cfg['domains']]
    candidates: list[Any] = []
    for key in ('per_fold', 'fold_metrics', 'per_fold_ndcg', 'by_fold', 'folds_metrics'):
        if key in raw:
            candidates.append(raw[key])
    if isinstance(raw.get('metrics'), Mapping):
        for key in ('per_fold', 'per_fold_ndcg', 'by_fold'):
            if key in raw['metrics']:
                candidates.append(raw['metrics'][key])
    out: dict[int, dict[str, Any]] = {}
    if candidates:
        c = candidates[0]
        if isinstance(c, Mapping):
            parsed = {_as_int(k): v for k, v in c.items() if _as_int(k) is not None}
            if parsed:
                for f, v in parsed.items():
                    if 0 <= int(f) < n_folds:
                        out[int(f)] = _fold_entry(v, int(f))
            elif set(str(k) for k in c.keys()) & set(domains):
                out = _fold_entries_from_domain_map(c, domains, n_folds)
        elif isinstance(c, (list, tuple)):
            for i, v in enumerate(c[:n_folds]):
                e = _fold_entry(v, i)
                f = int(e.get('fold', i))
                if 0 <= f < n_folds:
                    out[f] = e
    if not out:
        pd = per_domain if per_domain is not None else _normalize_per_domain(raw, cfg)
        out = _fold_entries_from_domain_map(pd, domains, n_folds)
    result: list[dict[str, Any]] = []
    for f in range(n_folds):
        e = out.get(f)
        if e is None:
            result.append({'fold': f, 'metrics': {k: None for k in METRIC_KEYS},
                           'turns': None, 'domains': None, 'status': 'missing',
                           'derived_macro': False})
        else:
            e = dict(e)
            e['fold'] = f
            e.setdefault('metrics', {k: None for k in METRIC_KEYS})
            result.append(e)
    return result


def _normalize_slice_entry(val: Any) -> dict[str, Any] | None:
    if isinstance(val, Mapping):
        m = _entry_metrics(val)
        domains = None
        cand = _first_present(val, ('domains', 'domains_present', 'domains_ok', 'domain_list'))
        if isinstance(cand, (list, tuple)):
            domains = [str(x) for x in cand]
        status_raw = val.get('status')
        return {
            'turns': m.get('turns'), 'ndcg10': m.get('ndcg10'),
            'mrr100': m.get('mrr100'), 'hit1': m.get('hit1'),
            'recall100': m.get('recall100'), 'domains': domains,
            'status': str(status_raw).strip().lower() if status_raw is not None else None,
        }
    if isinstance(val, (int, float, np.floating, np.integer)) and not isinstance(val, bool):
        return {'turns': None, 'ndcg10': _as_float(val), 'mrr100': None, 'hit1': None,
                'recall100': None, 'domains': None, 'status': None}
    return None


def _extract_slices(obj: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(obj, Mapping):
        return {}
    candidate: Any = None
    for key in ('slices', 'by_slice', 'slice_metrics', 'per_slice', 'slice_results'):
        if isinstance(obj.get(key), Mapping):
            candidate = obj[key]
            break
    if candidate is None and set(str(k) for k in obj.keys()) & set(SLICES):
        candidate = obj
    if candidate is None and isinstance(obj.get('metrics'), Mapping):
        for key in ('slices', 'by_slice', 'slice_metrics', 'per_slice'):
            if isinstance(obj['metrics'].get(key), Mapping):
                candidate = obj['metrics'][key]
                break
    if candidate is None:
        return {}
    out: dict[str, dict[str, Any]] = {}
    if isinstance(candidate, Mapping):
        for name, val in candidate.items():
            if str(name) not in SLICES:
                continue
            ent = _normalize_slice_entry(val)
            if ent is not None:
                out[str(name)] = ent
    elif isinstance(candidate, (list, tuple)):
        for item in candidate:
            if not isinstance(item, Mapping):
                continue
            name = item.get('slice', item.get('name', item.get('group')))
            if str(name) not in SLICES:
                continue
            ent = _normalize_slice_entry(item)
            if ent is not None:
                out[str(name)] = ent
    return out


def _map_summary_status(raw: Mapping[str, Any], metrics: Mapping[str, Any],
                        equivalent: bool, passed: bool) -> str:
    if equivalent:
        return 'equivalent_no_change'
    if passed:
        return 'passed_audit'
    status_raw = str(raw.get('status', '')).strip().lower()
    if status_raw in STATUS_VALUES:
        return status_raw
    if status_raw in ('verified', 'pass', 'passed', 'audit_passed'):
        return 'passed_audit'
    if status_raw in ('equivalent', 'no_change', 'identical', 'equivalent_to_full'):
        return 'equivalent_no_change'
    if status_raw in ('ok', 'done', 'success', 'completed', 'finished'):
        return 'complete'
    if status_raw in ('in_progress', 'started', 'queued', 'pending_running'):
        return 'running'
    if status_raw in ('error', 'fail'):
        return 'failed'
    if status_raw in ('incomplete', 'missing', 'not_started'):
        return 'partial' if metrics.get('ndcg10') is not None else 'unrun'
    if metrics.get('ndcg10') is not None:
        return 'complete'
    return 'partial' if raw else 'unrun'


def normalize_completed(cfg: Mapping[str, Any], completed: Any) -> dict[str, dict[str, Any]]:
    """把评测核心的 load_completed 结果归一为内部结构（兼容多种字段别名）。"""
    out: dict[str, dict[str, Any]] = {}
    if completed is None:
        return out
    if not isinstance(completed, Mapping):
        if isinstance(completed, (list, tuple)):
            pairs = []
            for item in completed:
                if isinstance(item, Mapping):
                    rid = item.get('id', item.get('row_id'))
                    if rid is not None:
                        pairs.append((str(rid), item))
            completed = dict(pairs)
        else:
            return out
    for rid_raw, raw in completed.items():
        rid = str(rid_raw)
        if not isinstance(raw, Mapping):
            if isinstance(raw, (int, float, np.floating, np.integer)) and not isinstance(raw, bool):
                raw = {'metrics': {'ndcg10': raw}, 'status': 'complete'}
            else:
                continue
        metrics = _entry_metrics(raw)
        per_domain = _normalize_per_domain(raw, cfg)
        per_fold = _normalize_per_fold(raw, cfg, per_domain)
        turns = metrics.get('turns')
        if turns is None:
            turns = _first_int(raw, ('turns', 'samples', 'n_turns', 'turn_count'))
        if turns is None:
            pd_turns = [int(e['turns']) for e in per_domain.values() if e.get('turns') is not None]
            if per_domain and len(pd_turns) == len(per_domain):
                turns = sum(pd_turns)
        status_raw = str(raw.get('status', '')).strip().lower()
        equivalent = bool(
            raw.get('equivalent_no_change') is True or raw.get('equivalent') is True
            or status_raw == 'equivalent_no_change'
            or (isinstance(raw.get('equivalence'), Mapping)
                and raw['equivalence'].get('equivalent') is True)
        )
        passed = bool(
            raw.get('passed_audit') is True or raw.get('audit_passed') is True
            or status_raw == 'passed_audit'
        )
        audit_obj = raw.get('audit')
        if isinstance(audit_obj, Mapping):
            a_status = str(audit_obj.get('status', audit_obj.get('result', ''))).strip().lower()
            if audit_obj.get('passed') is True or a_status in ('passed', 'pass', 'ok', 'verified'):
                passed = True
        status = _map_summary_status(raw, metrics, equivalent, passed)
        slices = _extract_slices(raw)
        raw_metric = raw.get('metrics') if isinstance(raw.get('metrics'), Mapping) else {}
        git_sha = raw.get('git_sha') or raw.get('code_sha') or raw_metric.get('git_sha')
        config_sha = (raw.get('config_sha') or raw.get('config_canonical_sha256')
                      or raw.get('config_sha256') or raw_metric.get('config_sha'))
        out[rid] = {
            'id': rid,
            'status': status,
            'metrics': metrics,
            'per_domain': per_domain,
            'per_fold': per_fold,
            'turns': turns,
            'slices': slices,
            'equivalent_no_change': equivalent or status == 'equivalent_no_change',
            'passed_audit': passed or status == 'passed_audit',
            'sealed_batch': raw.get('sealed_batch') or raw.get('batch') or raw.get('seal_batch'),
            'per_turn_path': (raw.get('per_turn_path') or raw.get('per_turn')
                              or ((raw.get('audit_paths') or {}).get('per_turn')
                                  if isinstance(raw.get('audit_paths'), Mapping) else None)),
            'turns_path': (raw.get('turns_path')
                           or ((raw.get('audit_paths') or {}).get('turns')
                               if isinstance(raw.get('audit_paths'), Mapping) else None)),
            'git_sha': git_sha,
            'config_sha': config_sha,
            'row_path': raw.get('row_path'),
        }
    return out


def _default_completed(root: Path, cfg: Mapping[str, Any],
                       warnings: list[str]) -> dict[str, Any]:
    """尝试调用独立评测核心 load_completed；不可用时返回空并记录原因。"""
    try:
        mod = importlib.import_module('evaluation.top100_ablation')
    except Exception as exc:  # noqa: BLE001
        warnings.append(f'load_completed 不可用（evaluation.top100_ablation 未就绪）: {type(exc).__name__}: {exc}')
        return {}
    fn = getattr(mod, 'load_completed', None)
    if not callable(fn):
        warnings.append('load_completed 不可用：评测核心缺少该函数')
        return {}
    try:
        val = fn(root, cfg)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f'load_completed 调用失败: {type(exc).__name__}: {exc}')
        return {}
    if isinstance(val, Mapping):
        return dict(val)
    warnings.append('load_completed 返回非映射，已忽略')
    return {}


def _default_contrasts(root: Path, cfg: Mapping[str, Any], completed: Mapping[str, Any],
                       warnings: list[str]) -> Any:
    try:
        mod = importlib.import_module('evaluation.top100_ablation')
    except Exception as exc:  # noqa: BLE001
        warnings.append(f'pair_statistics 不可用（evaluation.top100_ablation 未就绪）: {type(exc).__name__}: {exc}')
        return None
    fn = getattr(mod, 'pair_statistics', None)
    if not callable(fn):
        warnings.append('pair_statistics 不可用：评测核心缺少该函数')
        return None
    try:
        return fn(root, cfg, completed)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f'pair_statistics 调用失败: {type(exc).__name__}: {exc}')
        return None


# --------------------------------------------------------------------------- 任务状态

def _read_tasks(root: Path, cfg: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """读取 tasks/*.json，返回 row_id -> 任务列表。"""
    by_row: dict[str, list[dict[str, Any]]] = defaultdict(list)
    tdir = root / 'tasks'
    if not tdir.is_dir():
        return by_row
    ids = [str(r['id']) for r in C.all_rows(cfg)]
    ids_sorted = sorted(ids, key=len, reverse=True)
    prefixes = ('predict__', 'fit__', 'fit_score__', 'fit-score__', 'cover__',
                'seal__', 'evaluate__', 'history__', 'predict:', 'fit:')
    for path in sorted(tdir.glob('*.json')):
        obj = _safe_read_json(path, None, root=root)
        if not isinstance(obj, Mapping):
            continue
        rid = obj.get('row_id', obj.get('id'))
        rid = str(rid) if rid is not None else None
        stem = path.stem
        if rid not in ids:
            rid = None
            for pref in prefixes:
                if stem.startswith(pref):
                    rest = stem[len(pref):]
                    for cand in ids_sorted:
                        if rest == cand or rest.startswith(cand + '__') or rest.startswith(cand + '_'):
                            rid = cand
                            break
                    if rid:
                        break
            if rid is None:
                for cand in ids_sorted:
                    if stem == cand or stem.startswith(cand + '__'):
                        rid = cand
                        break
        if rid is None:
            continue
        rec = dict(obj)
        rec['_task_key'] = stem
        by_row[rid].append(rec)
    return by_row


def _read_ledger(root: Path) -> list[dict[str, Any]]:
    path = root / 'jobs' / 'ledger.jsonl'
    if not path.is_file():
        return []
    try:
        return [dict(x) for x in read_jsonl(path) if isinstance(x, Mapping)]
    except Exception:  # noqa: BLE001
        out: list[dict[str, Any]] = []
        try:
            for line in path.read_text(encoding='utf-8').splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if isinstance(obj, Mapping):
                    out.append(dict(obj))
        except Exception:
            return []
        return out


def _read_seals(root: Path) -> tuple[dict[str, list[str]], list[str]]:
    mapping: dict[str, list[str]] = defaultdict(list)
    batch_files: list[str] = []
    sdir = root / 'seals'
    if not sdir.is_dir():
        return mapping, batch_files
    for path in sorted(sdir.glob('*.json')):
        obj = _safe_read_json(path, None, root=root)
        if not isinstance(obj, Mapping):
            continue
        batch = str(obj.get('batch') or path.stem)
        batch_files.append(path.name)
        ids: list[str] = []
        for key in ('methods', 'ids', 'rows', 'conditions'):
            val = obj.get(key)
            if isinstance(val, (list, tuple)):
                ids.extend(str(x) for x in val)
        files = obj.get('files')
        if isinstance(files, Mapping):
            ids.extend(str(k) for k in files.keys())
        for rid in ids:
            if batch not in mapping[rid]:
                mapping[rid].append(batch)
    return mapping, batch_files


def _audit_passed_ids(root: Path, cfg: Mapping[str, Any]) -> set[str]:
    """从 audit/ 与 tasks 中提取显式 passed 证据（不把普通评测完成当成审计通过）。"""
    known = {str(r['id']) for r in C.all_rows(cfg)}
    passed: set[str] = set()
    adir = root / 'audit'
    if adir.is_dir():
        candidates: list[Path] = []
        candidates.extend(sorted(adir.glob('*.json')))
        rows_dir = adir / 'rows'
        if rows_dir.is_dir():
            candidates.extend(sorted(rows_dir.glob('*.json')))
        for path in candidates:
            try:
                rel = path.resolve().relative_to(root.resolve())
            except Exception:
                rel = path
            if _is_dev_relative(rel):
                continue
            try:
                if path.stat().st_size > 20 * 1024 * 1024:
                    continue
            except Exception:
                continue
            obj = _safe_read_json(path, None, root=root)
            if isinstance(obj, Mapping):
                # 独立评测核心写的 audit/rows/<rid>.json：complete + independent_check.passed
                if path.parent.name == 'rows' and path.stem in known:
                    ind = obj.get('independent_check')
                    fixed = obj.get('fixed_pool_check')
                    ind_ok = isinstance(ind, Mapping) and ind.get('passed') is True
                    fixed_ok = (not isinstance(fixed, Mapping)
                                or fixed.get('passed') is True
                                or fixed.get('applicable') is False
                                or fixed.get('passed') is None)
                    if obj.get('complete') is True and ind_ok and fixed_ok:
                        passed.add(path.stem)
                _collect_passed(obj, known, passed, depth=0)

    def _collect_from_tasks() -> None:
        tdir = root / 'tasks'
        if not tdir.is_dir():
            return
        for path in sorted(tdir.glob('evaluate__*.json')) + sorted(tdir.glob('audit__*.json')):
            obj = _safe_read_json(path, None, root=root)
            if not isinstance(obj, Mapping):
                continue
            rid = obj.get('row_id', obj.get('id'))
            if rid is None:
                stem = path.stem
                for cand in known:
                    if stem.endswith(cand):
                        rid = cand
                        break
            if rid is None or str(rid) not in known:
                continue
            status = str(obj.get('status', '')).strip().lower()
            if obj.get('passed') is True or obj.get('audit_passed') is True or status in (
                    'passed', 'pass', 'ok', 'verified', 'passed_audit'):
                passed.add(str(rid))

    _collect_from_tasks()
    return passed


def _collect_passed(obj: Any, known: set[str], out: set[str], depth: int = 0) -> None:
    if depth > 5:
        return
    if isinstance(obj, Mapping):
        for key in ('passed', 'audit_passed', 'verified', 'passed_rows', 'passed_ids'):
            val = obj.get(key)
            if isinstance(val, (list, tuple)):
                for x in val:
                    sx = str(x)
                    if sx in known:
                        out.add(sx)
            elif isinstance(val, Mapping):
                for k, v in val.items():
                    if str(k) in known and (_as_bool(v) is True or
                                            str(v).strip().lower() in ('passed', 'pass', 'ok', 'verified')):
                        out.add(str(k))
            elif val is True:
                rid = obj.get('row_id', obj.get('id', obj.get('method', obj.get('condition'))))
                if rid is not None and str(rid) in known:
                    out.add(str(rid))
        rid_candidates = [obj.get(k) for k in ('row_id', 'id', 'method', 'condition', 'row')]
        rid = next((str(x) for x in rid_candidates if x is not None and str(x) in known), None)
        status = obj.get('audit_status', obj.get('verification_status'))
        if status is None:
            status = obj.get('status')
        status_s = str(status).strip().lower() if status is not None else ''
        if rid is not None and status_s in ('passed', 'pass', 'verified', 'ok'):
            if any(k in obj for k in ('passed', 'audit_passed', 'verified', 'audit_status',
                                      'verification_status', 'audit')):
                out.add(rid)
        for key, val in obj.items():
            if key in ('per_turn', 'turns', 'predictions', 'scores', 'files', 'cases'):
                continue
            if isinstance(val, (Mapping, list, tuple)):
                _collect_passed(val, known, out, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            if isinstance(item, (Mapping, list, tuple)):
                _collect_passed(item, known, out, depth + 1)


def _inspect_oof(root: Path, rid: str, domains: Sequence[str]) -> dict[str, Any]:
    base = root / 'oof' / rid
    present: list[str] = []
    npz_with_trec: list[str] = []
    folds_seen: set[int] = set()
    folds_reported = False
    turns_total = 0
    turns_known = False
    errors: list[str] = []
    for d in domains:
        npz = base / f'{d}.npz'
        trec = base / f'{d}.trec'
        if not npz.is_file():
            continue
        present.append(d)
        if trec.is_file():
            npz_with_trec.append(d)
        try:
            with np.load(npz, allow_pickle=False) as z:
                if 'fold' in z.files:
                    arr = np.asarray(z['fold']).reshape(-1)
                    for x in arr.tolist():
                        ix = _as_int(x)
                        if ix is not None:
                            folds_seen.add(ix)
                    folds_reported = True
                if 'topics' in z.files:
                    n = len(np.asarray(z['topics']).reshape(-1))
                    turns_total += n
                    turns_known = True
        except Exception as exc:  # noqa: BLE001
            errors.append(f'{d}: {type(exc).__name__}: {exc}')
    return {
        'present_domains': present,
        'domains_with_trec': npz_with_trec,
        'folds_seen': sorted(folds_seen),
        'folds_reported': folds_reported,
        'turns': turns_total if turns_known else None,
        'errors': errors,
    }


def _coverage_payload_paths(root: Path) -> list[Path]:
    cands = [
        root / 'reports' / 'coverage_raw.json',
        root / 'coverage' / 'coverage.json',
        root / 'coverage' / 'results.json',
        root / 'coverage' / 'raw.json',
        root / 'coverage' / 'summary.json',
        root / 'reports' / 'coverage.json',
        root / 'coverage.json',
        root / 'audit' / 'coverage.json',
    ]
    return [p for p in cands if p.is_file() and not _is_dev_relative(p.name)]


def _load_coverage_payload(root: Path, coverage: Any,
                           warnings: list[str] | None = None) -> tuple[Any, str | None]:
    if coverage is not None:
        if isinstance(coverage, (str, Path)):
            p = Path(coverage)
            if not p.is_absolute():
                cwd_p = Path.cwd() / p
                root_p = root / p
                p = cwd_p if cwd_p.is_file() else (root_p if root_p.is_file() else p)
            if not p.is_file():
                if warnings is not None:
                    warnings.append(f'coverage_raw 不存在: {p}')
                return None, None
            if warnings is not None and _is_dev_relative(p):
                warnings.append(f'跳过 Dev 命名覆盖文件: {p}')
                return None, None
            try:
                return read_json(p), str(p)
            except Exception as exc:  # noqa: BLE001
                if warnings is not None:
                    warnings.append(f'coverage_raw 读取失败 {p}: {type(exc).__name__}: {exc}')
                return None, str(p)
        return coverage, 'provided'
    for p in _coverage_payload_paths(root):
        try:
            return read_json(p), str(p)
        except Exception as exc:  # noqa: BLE001
            if warnings is not None:
                warnings.append(f'覆盖诊断读取失败 {p}: {type(exc).__name__}: {exc}')
    cdir = root / 'coverage'
    if cdir.is_dir():
        entries: dict[str, Any] = {}
        for p in sorted(cdir.glob('*.json')):
            if p.name in ('coverage.json', 'results.json', 'raw.json', 'summary.json'):
                continue
            obj = _safe_read_json(p, warnings, root=root)
            if obj is None:
                continue
            if isinstance(obj, Mapping):
                rid = obj.get('id', obj.get('condition', obj.get('name', p.stem)))
                entries[str(rid)] = obj
        if entries:
            return entries, str(cdir)
    return None, None


def status_table(root: Path | str, cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    """返回全部 87 条任务（82 排序 + 5 覆盖）的真实状态行。"""
    root = Path(root)
    rows = C.all_rows(cfg)
    domains = [str(d) for d in cfg['domains']]
    n_folds = int((cfg.get('folds') or {}).get('n', 5))
    tasks = _read_tasks(root, cfg)
    ledger = _read_ledger(root)
    seal_map, _ = _read_seals(root)
    audit_passed = _audit_passed_ids(root, cfg)
    coverage_payload, cov_source = _load_coverage_payload(root, None, None)
    cov_entries = _coverage_entries_by_id(coverage_payload) if coverage_payload is not None else {}
    ledger_by_row: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ev in ledger:
        rid = ev.get('row_id', ev.get('id', ev.get('condition')))
        if rid is not None:
            ledger_by_row[str(rid)].append(ev)

    out: list[dict[str, Any]] = []
    for row in rows:
        rid = str(row['id'])
        compute = str(row.get('compute') or '')
        group = str(row.get('group') or '')
        priority = str(row.get('priority') or '')
        pool = row.get('pool') if row.get('pool') is not None else row.get('pool_source')
        base = {
            'id': rid, 'priority': priority, 'compute': compute,
            'group': group, 'pool': pool,
        }
        if compute == C.COVERAGE_COMPUTE or rid in {str(r['id']) for r in C.coverage_rows(cfg)}:
            status, turns, domains_n, reason = _coverage_status(
                root, cfg, rid, tasks.get(rid, []), ledger_by_row.get(rid, []), cov_entries,
                cov_source, audit_passed=audit_passed)
            base.update({
                'status': status,
                'folds': 'NA',
                'turns': turns,
                'domains': domains_n,
                'sealed_batch': ','.join(seal_map.get(rid, [])) or None,
                'row_path': 'coverage/coverage.json' if cov_source else 'coverage',
                'reason': reason,
                'folds_done': None, 'folds_total': n_folds,
                'equivalent_no_change': False,
                'audit_passed': rid in audit_passed,
                'change': row.get('change'),
                'family': row.get('family'),
            })
            out.append(base)
            continue

        row_tasks = tasks.get(rid, [])
        row_ledger = ledger_by_row.get(rid, [])
        row_meta_path = root / 'oof' / rid / 'row_meta.json'
        row_meta = _safe_read_json(row_meta_path, None, root=root)
        if not isinstance(row_meta, Mapping):
            row_meta = {}

        rm_status_pre = str(row_meta.get('status', '')).strip().lower()
        rm_dom_pre = row_meta.get('domains_ok')
        rm_complete_pre = rm_status_pre in (
            'complete', 'completed', 'ok', 'done', 'success',
            'passed_audit', 'passed', 'audit_passed', 'verified',
            'equivalent_no_change', 'equivalent', 'no_change')
        if rm_complete_pre and isinstance(rm_dom_pre, (list, tuple)) \
                and set(domains).issubset({str(x) for x in rm_dom_pre}):
            # 完整 row_meta 已覆盖全部 11 域，无需逐个打开 OOF NPZ 推断状态
            oof = {
                'present_domains': [d for d in domains if d in {str(x) for x in rm_dom_pre}],
                'domains_with_trec': [], 'folds_seen': [], 'folds_reported': False,
                'turns': _as_int(row_meta.get('turns')), 'errors': [], 'from_row_meta': True,
            }
        else:
            oof = _inspect_oof(root, rid, domains) if (root / 'oof' / rid).is_dir() else {
                'present_domains': [], 'domains_with_trec': [], 'folds_seen': [],
                'folds_reported': False, 'turns': None, 'errors': [],
            }

        # 任务汇总
        explicit_complete = False
        any_failed = False
        any_running = False
        task_partial = False
        task_domains: set[str] = set()
        task_turns: int | None = None
        fit_folds_ok: set[int] = set()
        fit_folds_failed: set[int] = set()
        errors: list[str] = []
        equiv_flag = False
        equiv_to = None
        task_audit_passed = False
        last_status = None
        for t in row_tasks:
            name = str(t.get('_task_key') or '')
            st = str(t.get('status', '')).strip().lower()
            last_status = st or last_status
            if st in ('running', 'in_progress', 'started'):
                any_running = True
            if st in ('failed', 'error', 'fail'):
                any_failed = True
                err = t.get('error') or t.get('reason') or t.get('traceback')
                if err:
                    errors.append(str(err).splitlines()[0][:240])
            if t.get('equivalent_no_change') is True or t.get('equivalent') is True \
                    or st in ('equivalent_no_change', 'equivalent', 'no_change'):
                equiv_flag = True
            if t.get('equivalent_to') or t.get('identical_to'):
                equiv_to = str(t.get('equivalent_to') or t.get('identical_to'))
            if st in ('passed_audit', 'passed', 'audit_passed'):
                task_audit_passed = True
                explicit_complete = True
            dom_ok = t.get('domains_ok')
            if isinstance(dom_ok, (list, tuple)):
                task_domains.update(str(x) for x in dom_ok if str(x) in set(domains))
            dom_fail = t.get('domains_failed')
            if isinstance(dom_fail, Mapping) and dom_fail:
                any_failed = True
                for d, msg in list(dom_fail.items())[:2]:
                    errors.append(f'{d}: {str(msg)[:160]}')
            tt = _as_int(t.get('turns'))
            if tt is not None:
                task_turns = tt
            if name.startswith('predict__') or name.startswith('fit__') or name.startswith('fit-score__'):
                if name.startswith('predict__'):
                    if st in ('complete', 'completed', 'done', 'ok', 'success'):
                        explicit_complete = True
                    elif st == 'partial':
                        task_partial = True
                    elif st in ('failed', 'error'):
                        any_failed = True
                if name.startswith('fit__') or name.startswith('fit-score__'):
                    fld = _as_int(t.get('fold'))
                    if fld is None:
                        parts = name.split('__')
                        if 'fold' in parts[-1]:
                            fld = _as_int(parts[-1].replace('fold', ''))
                    if fld is not None:
                        if st in ('ok', 'complete', 'completed', 'success', 'done'):
                            fit_folds_ok.add(fld)
                        elif st in ('failed', 'error'):
                            fit_folds_failed.add(fld)
        # row_meta 状态
        rm_status = str(row_meta.get('status', '')).strip().lower()
        if rm_status in ('complete', 'completed', 'ok', 'done', 'success'):
            explicit_complete = True
        elif rm_status in ('partial',):
            task_partial = True
        elif rm_status in ('equivalent_no_change', 'equivalent', 'no_change'):
            equiv_flag = True
            explicit_complete = True
        elif rm_status in ('passed_audit', 'passed', 'audit_passed', 'verified'):
            task_audit_passed = True
            explicit_complete = True
        elif rm_status in ('failed', 'error'):
            any_failed = True
            if row_meta.get('domains_failed'):
                for d, msg in list(row_meta['domains_failed'].items())[:2]:
                    errors.append(f'{d}: {str(msg)[:160]}')
        if row_meta.get('equivalent_no_change') is True or row_meta.get('equivalent') is True:
            equiv_flag = True
        if row_meta.get('equivalent_to') or row_meta.get('identical_to'):
            equiv_to = str(row_meta.get('equivalent_to') or row_meta.get('identical_to'))
        rm_domains = row_meta.get('domains_ok')
        if isinstance(rm_domains, (list, tuple)):
            task_domains.update(str(x) for x in rm_domains if str(x) in set(domains))
        rm_turns = _as_int(row_meta.get('turns'))
        if rm_turns is not None:
            task_turns = rm_turns
        if row_meta.get('row_signature') is None and row_meta and row_meta.get('status') == 'failed':
            any_failed = True

        # ledger 状态
        ledger_failed = False
        ledger_running = False
        ledger_partial = False
        for ev in row_ledger:
            st = str(ev.get('status', '')).strip().lower()
            stage = str(ev.get('stage', '')).strip().lower()
            if st in ('running', 'started', 'in_progress'):
                ledger_running = True
            if st in ('failed', 'error'):
                ledger_failed = True
                err = ev.get('error') or ev.get('reason')
                if err:
                    errors.append(f'ledger {stage}: {str(err)[:160]}')
            if st in ('partial',):
                ledger_partial = True
            if ev.get('equivalent_no_change') is True or st in (
                    'equivalent_no_change', 'equivalent', 'no_change'):
                equiv_flag = True
            if ev.get('equivalent_to') or ev.get('identical_to'):
                equiv_to = str(ev.get('equivalent_to') or ev.get('identical_to'))
            if st in ('passed_audit', 'passed', 'audit_passed'):
                task_audit_passed = True
            if ev.get('domains_ok') is not None:
                d_ok = ev.get('domains_ok')
                if isinstance(d_ok, (list, tuple)):
                    task_domains.update(str(x) for x in d_ok if str(x) in set(domains))
                elif isinstance(d_ok, int) and d_ok > 0:
                    task_partial = True
            if stage in ('predict', 'predict_row', 'predict-row'):
                dom_ev = ev.get('domain')
                if dom_ev is not None:
                    if st in ('ok', 'complete', 'completed', 'done', 'success') and str(dom_ev) in set(domains):
                        task_domains.add(str(dom_ev))
                elif st in ('complete', 'completed', 'ok', 'success'):
                    explicit_complete = True
                elif st == 'partial':
                    task_partial = True
            if stage in ('fit-score', 'fit', 'fit_score'):
                fld_ev = _as_int(ev.get('fold'))
                if fld_ev is not None:
                    if st in ('ok', 'complete', 'completed', 'success', 'done'):
                        fit_folds_ok.add(fld_ev)
                    elif st in ('failed', 'error'):
                        fit_folds_failed.add(fld_ev)

        # 仅当全部域与五折文件/折号均可在 OOF NPZ 中核出时，也可判定为 complete
        files_complete = (
            len(oof['present_domains']) == len(domains)
            and bool(oof['folds_reported'])
            and set(range(n_folds)).issubset(set(int(x) for x in oof['folds_seen']))
            and (oof.get('turns') is None or int(oof.get('turns') or 0) > 0)
        )
        if files_complete:
            explicit_complete = True
        present = oof['present_domains']
        domains_present_count = len(present)
        if task_domains:
            domains_present_count = max(domains_present_count, len(task_domains))
        if explicit_complete and 0 < domains_present_count < len(domains):
            explicit_complete = False
            task_partial = True

        # turns / folds
        turns = task_turns
        if turns is None:
            turns = oof.get('turns')
        if turns is None and present:
            turns = None
        folds_count: int | None = None
        if explicit_complete:
            folds_count = n_folds
        elif oof['folds_reported'] and oof['folds_seen']:
            folds_count = len(set(oof['folds_seen']) & set(range(n_folds)))
        if fit_folds_ok:
            folds_count = max(folds_count or 0, len(fit_folds_ok & set(range(n_folds))))
        elif row_tasks:
            # 旧任务可能记录 folds_done
            fd_list = [_as_int(t.get('folds_done')) for t in row_tasks]
            fd_list = [x for x in fd_list if x is not None]
            if fd_list:
                folds_count = max(folds_count or 0, max(fd_list))
        if folds_count is None:
            folds_count = 0
        folds_count = int(min(max(folds_count, 0), n_folds))

        # 状态判定
        progress = domains_present_count > 0 or folds_count > 0 or bool(task_partial)
        if explicit_complete:
            if equiv_flag or (equiv_to and equiv_to == rid):
                status = 'equivalent_no_change'
            elif rid in audit_passed or task_audit_passed:
                status = 'passed_audit'
            else:
                status = 'complete'
        elif any_failed or ledger_failed or fit_folds_failed:
            status = 'failed'
        elif any_running or ledger_running:
            status = 'running'
        elif progress or task_partial or ledger_partial:
            status = 'partial'
        else:
            status = 'unrun'
        if status in ('equivalent_no_change', 'complete', 'passed_audit'):
            folds_count = n_folds
            if domains_present_count == 0 and task_domains:
                domains_present_count = len(task_domains)
        reason_parts: list[str] = []
        if errors:
            reason_parts.append(errors[0])
        if status == 'partial':
            if domains_present_count:
                reason_parts.append(f'domains={domains_present_count}/{len(domains)}')
            if folds_count:
                reason_parts.append(f'folds={folds_count}/{n_folds}')
            if task_partial and not domains_present_count and not folds_count:
                reason_parts.append('task_partial')
        if status == 'running':
            reason_parts.append('in_progress')
        if status == 'failed' and not reason_parts:
            reason_parts.append('failed_without_message')
        sealed_batches = seal_map.get(rid, [])
        base.update({
            'status': status,
            'folds': f'{folds_count}/{n_folds}',
            'turns': turns,
            'domains': domains_present_count,
            'sealed_batch': ','.join(sealed_batches) or None,
            'row_path': f'oof/{rid}',
            'reason': '; '.join(reason_parts) if reason_parts else None,
            'folds_done': folds_count, 'folds_total': n_folds,
            'equivalent_no_change': status == 'equivalent_no_change' or equiv_flag,
            'audit_passed': rid in audit_passed,
            'equivalent_to': equiv_to,
            'change': row.get('change'),
            'family': row.get('family'),
        })
        out.append(base)
    return out


def _coverage_status(root: Path, cfg: Mapping[str, Any], rid: str,
                     tasks: list[dict[str, Any]], ledger_events: list[dict[str, Any]],
                     cov_entries: Mapping[str, Any], cov_source: str | None,
                     audit_passed: set[str] | None = None
                     ) -> tuple[str, int | None, int | None, str | None]:
    entry = cov_entries.get(rid)
    turns = None
    domains_n = None
    entry_status = ''
    if isinstance(entry, Mapping):
        entry_status = str(entry.get('status', '')).strip().lower()
        turns = _first_int(entry, ('turns', 'turn_count', 'n_turns'))
        pd = _first_present(entry, ('per_domain', 'by_domain', 'domains'))
        if isinstance(pd, Mapping):
            domains_n = len([k for k in pd.keys() if str(k) in set(cfg['domains'])])
        elif isinstance(pd, (list, tuple)):
            domains_n = len([x for x in pd if isinstance(x, Mapping)
                             and str(x.get('domain', x.get('name', ''))) in set(cfg['domains'])])
        elif _first_present(entry, ('domains_reported', 'domain_count')) is not None:
            domains_n = _first_int(entry, ('domains_reported', 'domain_count'))
    explicit_complete = entry is not None
    failed = entry_status in ('failed', 'error')
    running = entry_status in ('running', 'in_progress', 'started')
    partial = entry_status in ('partial', 'incomplete')
    if entry is not None and entry_status in ('missing', 'not_run', 'unrun'):
        explicit_complete = False
    if entry is not None and domains_n is not None and 0 < int(domains_n) < len(cfg['domains']):
        explicit_complete = False
        partial = True
    reason = None
    if entry_status in ('failed', 'error'):
        reason = str(entry.get('reason') or 'coverage_entry_failed') if isinstance(entry, Mapping) else 'coverage_entry_failed'
    for t in tasks:
        st = str(t.get('status', '')).strip().lower()
        if st in ('complete', 'completed', 'ok', 'done'):
            explicit_complete = True
        elif st in ('failed', 'error'):
            failed = True
            reason = str(t.get('error') or t.get('reason') or 'failed')
        elif st in ('running', 'started', 'in_progress'):
            running = True
        elif st == 'partial':
            partial = True
        if _as_int(t.get('turns')) is not None:
            turns = _as_int(t.get('turns'))
        dom_ok = t.get('domains_ok')
        if isinstance(dom_ok, (list, tuple)):
            domains_n = max(domains_n or 0, len([d for d in dom_ok if str(d) in set(cfg['domains'])]))
    for ev in ledger_events:
        st = str(ev.get('status', '')).strip().lower()
        if st in ('failed', 'error'):
            failed = True
            reason = reason or str(ev.get('error') or ev.get('reason') or 'failed')
        elif st in ('running', 'started', 'in_progress'):
            running = True
        elif st == 'partial':
            partial = True
        if isinstance(ev.get('conditions'), (list, tuple)) and rid in [str(x) for x in ev['conditions']]:
            if st in ('ok', 'complete', 'completed', 'done'):
                explicit_complete = True
    if explicit_complete and not failed:
        passed = rid in audit_passed if audit_passed is not None else (rid in _audit_passed_ids(root, cfg))
        if passed:
            return 'passed_audit', turns, domains_n, reason
        return 'complete', turns, domains_n, reason
    if failed:
        return 'failed', turns, domains_n, reason
    if running:
        return 'running', turns, domains_n, reason
    if partial or (domains_n is not None and domains_n > 0 and not explicit_complete):
        return 'partial', turns, domains_n, reason
    return 'unrun', turns, domains_n, reason or 'coverage_not_run'


# --------------------------------------------------------------------------- 覆盖解析

def _coverage_entries_by_id(payload: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if payload is None:
        return out
    if isinstance(payload, Mapping):
        # 容器字段
        for key in ('conditions', 'rows', 'results', 'pools', 'coverage'):
            val = payload.get(key)
            if isinstance(val, Mapping):
                for k, v in val.items():
                    if isinstance(v, Mapping):
                        ent = dict(v)
                        if str(k) in ('R-base', 'R-dense', 'R-current', 'R-lex', 'R-rrf'):
                            out[str(k)] = ent
                if out:
                    return out
            elif isinstance(val, (list, tuple)):
                for item in val:
                    if isinstance(item, Mapping):
                        rid = item.get('id', item.get('condition', item.get('name')))
                        if rid is not None:
                            out[str(rid)] = dict(item)
                if out:
                    return out
        # 直接以条件 ID 为键
        for k, v in payload.items():
            if isinstance(v, Mapping) and str(k) in (
                    'R-base', 'R-dense', 'R-current', 'R-lex', 'R-rrf'):
                out[str(k)] = dict(v)
    elif isinstance(payload, (list, tuple)):
        for item in payload:
            if isinstance(item, Mapping):
                rid = item.get('id', item.get('condition', item.get('name')))
                if rid is not None:
                    out[str(rid)] = dict(item)
    return out


def _flatten_scalar_map(obj: Any, prefix: str = '', depth: int = 0) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if depth > 5:
        return out
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            nk = _norm_key(k)
            path = f'{prefix}.{nk}' if prefix else nk
            if isinstance(v, Mapping):
                child = _flatten_scalar_map(v, path, depth + 1)
                for ck, cv in child.items():
                    if ck.startswith(path + '.'):
                        out[ck] = cv
            elif isinstance(v, (list, tuple)):
                continue
            elif v is not None:
                out[path] = v
                out.setdefault(nk, v)
    return out


def _cov_num(flat: Mapping[str, Any], aliases: Sequence[str]) -> float | None:
    for alias in aliases:
        a = _norm_key(alias)
        if a in flat:
            v = _as_float(flat[a])
            if v is not None:
                return v
        for key, val in flat.items():
            if key.endswith('.' + a) or key == a:
                v = _as_float(val)
                if v is not None:
                    return v
    return None


def _cov_bool(flat: Mapping[str, Any], aliases: Sequence[str]) -> bool | None:
    for alias in aliases:
        a = _norm_key(alias)
        if a in flat:
            return _as_bool(flat[a])
    return None


def _aggregate_coverage_entry(entry: Mapping[str, Any], domains: Sequence[str]) -> dict[str, Any]:
    """把可能含 per_domain 的覆盖项规整为统一字段；保留原始扁平字段。"""
    pd = _first_present(entry, ('per_domain', 'by_domain', 'domain_results'))
    if not isinstance(pd, Mapping):
        return dict(entry)
    count_fields = {
        'turns': ('turns', 'turn_count', 'n_turns'),
        'positives_in_pool': ('positives_in_pool', 'positives', 'pool_positives', 'n_positives', 'positive_docs'),
        'no_positive_turns': ('no_positive_turns', 'zero_positive_turns', 'no_pos_turns'),
        'unique_positives': ('unique_positives', 'unique_positives_vs_base', 'unique'),
        'lost_positives': ('lost_positives', 'lost_positives_vs_base', 'lost'),
        'zero_padding_count': ('zero_padding_count', 'zero_padding', 'padded_docs', 'zero_pad_count'),
    }
    rate_fields = {
        'recall150': ('recall150', 'recall_at_150', 'recall_150', 'recall'),
        'reachable_ndcg10_upper': ('reachable_ndcg10_upper', 'upper_ndcg10', 'reachable_ndcg10',
                                    'oracle_ndcg10', 'ndcg10_upper'),
    }
    out: dict[str, Any] = {k: v for k, v in entry.items() if k not in ('per_domain', 'by_domain', 'domain_results')}
    domains_present = []
    per_dom_flat = {}
    for d in domains:
        ent = pd.get(d)
        if isinstance(ent, Mapping):
            domains_present.append(d)
            per_dom_flat[d] = _flatten_scalar_map(ent)
    out['domains_reported'] = len(domains_present)
    for field, aliases in count_fields.items():
        vals = [_cov_num(per_dom_flat[d], aliases) for d in domains_present]
        vals_n = [v for v in vals if v is not None]
        if vals_n:
            out[field] = float(sum(vals_n))
    for field, aliases in rate_fields.items():
        vals = [_cov_num(per_dom_flat[d], aliases) for d in domains_present]
        vals_n = [v for v in vals if v is not None]
        if vals_n:
            out[field] = float(np.mean(vals_n))
    return out


def build_coverage_table(root: Path, cfg: Mapping[str, Any], coverage: Any = None,
                         warnings: list[str] | None = None) -> list[dict[str, Any]]:
    root = Path(root)
    warnings = warnings if warnings is not None else []
    payload, source = _load_coverage_payload(root, coverage, warnings)
    entries = _coverage_entries_by_id(payload) if payload is not None else {}
    domains = [str(d) for d in cfg['domains']]
    rows: list[dict[str, Any]] = []
    base_by_id: dict[str, dict[str, Any]] = {}
    for r in C.coverage_rows(cfg):
        rid = str(r['id'])
        raw = entries.get(rid)
        if isinstance(raw, Mapping):
            raw_n = _aggregate_coverage_entry(raw, domains)
            flat = _flatten_scalar_map(raw_n)
            domains_n = _cov_num(flat, ('domains_reported', 'domain_count', 'domains_available'))
            turns = _cov_num(flat, ('turns', 'turn_count', 'n_turns'))
            pool_unique = _cov_num(flat, ('pool_unique_positives', 'pool_positive_unique_docs',
                                          'unique_positives_pool'))
            raw_unique = _cov_num(flat, ('unique_positives', 'unique'))
            gained_explicit = _cov_num(flat, ('gained_positives', 'gained_positives_total',
                                              'unique_positives_vs_base'))
            unique_vs_base = gained_explicit if gained_explicit is not None else raw_unique
            pool_unique_out = pool_unique if pool_unique is not None else raw_unique
            row = {
                'id': rid,
                'status': str(raw.get('status', '')).strip().lower() or 'complete',
                'priority': r.get('priority'),
                'pool_source': r.get('pool_source'),
                'compare_to': r.get('compare_to'),
                'turns': _as_int(turns) if turns is not None else None,
                'positives_in_pool': _cov_num(flat, ('positives_in_pool', 'positives', 'pool_positives', 'n_positives', 'positive_docs')),
                'no_positive_turns': _cov_num(flat, ('no_positive_turns', 'zero_positive_turns', 'no_pos_turns')),
                'recall150': _cov_num(flat, ('recall150', 'recall_at_150', 'recall_150', 'recall')),
                'recall150_unpadded': _cov_num(flat, ('recall150_unpadded', 'recall_at_150_unpadded',
                                                      'recall_150_unpadded', 'recall_unpadded')),
                'reachable_ndcg10_upper': _cov_num(flat, ('reachable_ndcg10_upper', 'upper_ndcg10',
                                                          'reachable_ndcg10', 'oracle_ndcg10',
                                                          'ceiling10', 'ceiling_ndcg10', 'ndcg10_upper')),
                'unique_positives': unique_vs_base,
                'lost_positives': _cov_num(flat, ('lost_positives', 'lost_positives_vs_base', 'lost')),
                'pool_unique_positives': pool_unique_out,
                'gained_positives': gained_explicit,
                'zero_padding_count': _cov_num(flat, ('zero_padding_count', 'zero_padding', 'padded_docs', 'zero_pad_count')),
                'zero_padding_disclosed': _cov_bool(flat, ('zero_padding_disclosed', 'disclosed', 'zero_padding_reported')),
                'supplement_relevant_docs': _cov_num(flat, ('supplement_relevant_docs', 'supplement_relevant',
                                                            'relevant_in_supplement', 'supplement_positives')),
                'supplement_to_A000_top100': _cov_num(flat, ('supplement_to_a000_top100', 'supplement_enter_a000_top100',
                                                             'a000_top100', 'entered_a000_top100', 'to_a000_top100',
                                                             'supplement_a000_top100')),
                'supplement_to_A111_top10': _cov_num(flat, ('supplement_to_a111_top10', 'supplement_enter_a111_top10',
                                                            'a111_top10', 'entered_a111_top10', 'to_a111_top10',
                                                            'supplement_a111_top10')),
                'supplement_to_A111_top1': _cov_num(flat, ('supplement_to_a111_top1', 'supplement_enter_a111_top1',
                                                           'a111_top1', 'entered_a111_top1', 'to_a111_top1',
                                                           'supplement_a111_top1')),
                'domains_reported': _as_int(domains_n),
                'domains_expected': len(domains),
                'note': raw.get('note'),
                'reason': raw.get('reason'),
            }
            if row['status'] in ('', 'ok', 'done', 'success', 'passed', 'complete'):
                row['status'] = 'complete'
            rows.append(row)
            base_by_id[rid] = row
        else:
            rows.append({
                'id': rid, 'status': 'missing', 'priority': r.get('priority'),
                'pool_source': r.get('pool_source'), 'compare_to': r.get('compare_to'),
                'turns': None, 'positives_in_pool': None, 'no_positive_turns': None,
                'recall150': None, 'recall150_unpadded': None,
                'reachable_ndcg10_upper': None, 'unique_positives': None,
                'lost_positives': None, 'pool_unique_positives': None,
                'gained_positives': None, 'zero_padding_count': None,
                'zero_padding_disclosed': None, 'supplement_relevant_docs': None,
                'supplement_to_A000_top100': None, 'supplement_to_A111_top10': None,
                'supplement_to_A111_top1': None, 'domains_reported': None,
                'domains_expected': len(domains), 'note': None,
                'reason': 'coverage_not_run' if payload is None else 'condition_missing_in_coverage_raw',
            })
            base_by_id[rid] = rows[-1]
    # 参照差值
    for r in rows:
        ref_id = r.get('compare_to')
        ref = base_by_id.get(str(ref_id)) if ref_id else None
        if ref and r.get('recall150') is not None and ref.get('recall150') is not None:
            r['recall150_delta_to_compare'] = r['recall150'] - ref['recall150']
        else:
            r['recall150_delta_to_compare'] = None
        if ref and r.get('reachable_ndcg10_upper') is not None and ref.get('reachable_ndcg10_upper') is not None:
            r['reachable_ndcg10_delta_to_compare'] = r['reachable_ndcg10_upper'] - ref['reachable_ndcg10_upper']
        else:
            r['reachable_ndcg10_delta_to_compare'] = None
        r['coverage_source'] = source
    return rows


# --------------------------------------------------------------------------- 对照与统计

def _normalize_contrast_payload(contrasts: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    extras: dict[str, Any] = {}
    if contrasts is None:
        return rows, extras
    if isinstance(contrasts, Mapping):
        if (any(k in contrasts for k in ('effect_left', 'left', 'left_id'))
                and any(k in contrasts for k in ('effect_right', 'right', 'right_id'))):
            return [dict(contrasts)], extras
        found = False
        for key in ('contrasts', 'rows', 'pairs', 'results', 'tests', 'comparisons'):
            if key in contrasts:
                val = contrasts[key]
                if isinstance(val, Mapping):
                    for k, v in val.items():
                        if isinstance(v, Mapping):
                            ent = dict(v)
                            ent.setdefault('id', str(k))
                            rows.append(ent)
                    found = True
                elif isinstance(val, (list, tuple)):
                    rows.extend(dict(x) for x in val if isinstance(x, Mapping))
                    found = True
                if found:
                    break
        if not found:
            for k, v in contrasts.items():
                if isinstance(v, Mapping) and any(
                        kk in v for kk in ('effect', 'ci_low', 'p_raw', 'p_holm', 'left_ndcg10',
                                           'effect_left', 'effect_right', 'delta')):
                    ent = dict(v)
                    ent.setdefault('id', str(k))
                    rows.append(ent)
        for k, v in contrasts.items():
            if k not in ('contrasts', 'rows', 'pairs', 'results', 'tests', 'comparisons'):
                extras[str(k)] = v
    elif isinstance(contrasts, (list, tuple)):
        rows = [dict(x) for x in contrasts if isinstance(x, Mapping)]
    return rows, extras


def _contrast_pair(raw: Mapping[str, Any], rec: Mapping[str, Any] | None) -> tuple[str | None, str | None]:
    left = _first_present(raw, ('effect_left', 'left', 'left_id', 'method_left', 'old', 'baseline'))
    right = _first_present(raw, ('effect_right', 'right', 'right_id', 'method_right', 'new', 'method'))
    left = str(left) if left is not None else None
    right = str(right) if right is not None else None
    if rec is not None:
        if left is None:
            left = str(rec['effect_left']) if rec.get('effect_left') is not None else None
        if right is None:
            right = str(rec['effect_right']) if rec.get('effect_right') is not None else None
    return left, right


def _build_contrast_raw_index(cfg: Mapping[str, Any], raw_rows: Sequence[Mapping[str, Any]]
                              ) -> tuple[dict[str, Mapping[str, Any]], dict[tuple[str, str], Mapping[str, Any]]]:
    idx = C.row_index(cfg)
    by_id: dict[str, Mapping[str, Any]] = {}
    by_pair: dict[tuple[str, str], Mapping[str, Any]] = {}
    pair_to_row: dict[tuple[str, str], str] = {}
    for r in C.ranking_rows(cfg):
        if str(r['id']) == 'A111':
            continue
        if r.get('effect_left') is not None and r.get('effect_right') is not None:
            pair_to_row[(str(r['effect_left']), str(r['effect_right']))] = str(r['id'])
    for raw in raw_rows:
        rid = _first_present(raw, ('id', 'row_id', 'condition', 'contrast_id', 'rid', 'name'))
        rid_s = str(rid) if rid is not None and str(rid) in idx and str(rid) != 'A111' else None
        left = _first_present(raw, ('effect_left', 'left', 'left_id', 'method_left', 'old', 'baseline'))
        right = _first_present(raw, ('effect_right', 'right', 'right_id', 'method_right', 'new', 'method'))
        pair = (str(left), str(right)) if left is not None and right is not None else None
        if rid_s is None and pair is not None and pair in pair_to_row:
            rid_s = pair_to_row[pair]
            raw = {**raw, 'id': rid_s}
        if rid_s is not None and rid_s not in by_id:
            by_id[rid_s] = raw
        if pair is not None and pair not in by_pair:
            by_pair[pair] = raw
    return by_id, by_pair


def _row_ndcg(completed: Mapping[str, Mapping[str, Any]], rid: str | None) -> float | None:
    if rid is None:
        return None
    s = completed.get(str(rid))
    if not isinstance(s, Mapping):
        return None
    return _as_float((s.get('metrics') or {}).get('ndcg10'))


def _domain_ndcg(completed: Mapping[str, Mapping[str, Any]], rid: str | None, domain: str) -> float | None:
    if rid is None:
        return None
    s = completed.get(str(rid))
    if not isinstance(s, Mapping):
        return None
    pd = s.get('per_domain') or {}
    ent = pd.get(domain) if isinstance(pd, Mapping) else None
    if not isinstance(ent, Mapping):
        return None
    return _as_float(ent.get('ndcg10'))


def _wins_fold(completed: Mapping[str, Mapping[str, Any]], left: str | None,
               right: str | None, n_folds: int = 5) -> int | None:
    if left is None or right is None:
        return None
    ls, rs = completed.get(left), completed.get(right)
    if not isinstance(ls, Mapping) or not isinstance(rs, Mapping):
        return None
    lp = ls.get('per_fold') or []
    rp = rs.get('per_fold') or []
    lmap = {int(e['fold']): _as_float(e['metrics'].get('ndcg10')) for e in lp
            if isinstance(e, Mapping) and e.get('fold') is not None}
    rmap = {int(e['fold']): _as_float(e['metrics'].get('ndcg10')) for e in rp
            if isinstance(e, Mapping) and e.get('fold') is not None}
    pairs = [(lmap[f], rmap[f]) for f in range(n_folds)
             if lmap.get(f) is not None and rmap.get(f) is not None]
    if not pairs:
        return None
    return int(sum(1 for a, b in pairs if a > b))


def _wins_domain(completed: Mapping[str, Mapping[str, Any]], left: str | None,
                 right: str | None, domains: Sequence[str]) -> int | None:
    if left is None or right is None:
        return None
    ls, rs = completed.get(left), completed.get(right)
    if not isinstance(ls, Mapping) or not isinstance(rs, Mapping):
        return None
    lpd = ls.get('per_domain') or {}
    rpd = rs.get('per_domain') or {}
    vals = []
    for d in domains:
        a = _as_float((lpd.get(d) or {}).get('ndcg10')) if isinstance(lpd.get(d), Mapping) else None
        b = _as_float((rpd.get(d) or {}).get('ndcg10')) if isinstance(rpd.get(d), Mapping) else None
        if a is not None and b is not None:
            vals.append((a, b))
    if not vals:
        return None
    return int(sum(1 for a, b in vals if a > b))


def build_contrasts_table(cfg: Mapping[str, Any], completed_norm: Mapping[str, Mapping[str, Any]],
                          contrasts: Any = None) -> list[dict[str, Any]]:
    """构建固定 81 对对照表（固定检验族顺序；未完成项标 not_completed 且 Holm p=1 占位）。"""
    idx = C.row_index(cfg)
    domains = [str(d) for d in cfg['domains']]
    n_folds = int((cfg.get('folds') or {}).get('n', 5))
    raw_rows, _ = _normalize_contrast_payload(contrasts)
    raw_by_id, raw_by_pair = _build_contrast_raw_index(cfg, raw_rows)
    families = (cfg.get('statistics') or {}).get('family_members_by_row') or {}
    rows: list[dict[str, Any]] = []
    for family in FAMILY_ORDER:
        members = [str(x) for x in families.get(family, [])]
        for order, rid in enumerate(members):
            rec = idx.get(rid)
            if rec is None:
                continue
            left, right = _contrast_pair({}, rec)
            raw = raw_by_id.get(rid) or raw_by_pair.get((str(left), str(right)))
            if raw is None:
                raw = {}
            raw_left = _first_present(raw, ('effect_left', 'left', 'left_id', 'method_left', 'old', 'baseline'))
            raw_right = _first_present(raw, ('effect_right', 'right', 'right_id', 'method_right', 'new', 'method'))
            raw_left_s = str(raw_left) if raw_left is not None else None
            raw_right_s = str(raw_right) if raw_right is not None else None
            reversed_raw = bool(
                raw_left_s is not None and raw_right_s is not None
                and left is not None and right is not None
                and raw_left_s == str(right) and raw_right_s == str(left) and raw_left_s != raw_right_s
            )
            raw_status = str(_first_present(raw, ('status', 'state')) or '').strip().lower()
            raw_effect = _first_number(raw, ('effect', 'delta', 'diff', 'estimate', 'pair_effect'))
            ci_low = _first_number(raw, ('ci_low', 'ci_low95', 'ci95_low', 'ci_lo', 'lower'))
            ci_high = _first_number(raw, ('ci_high', 'ci_high95', 'ci95_high', 'ci_hi', 'upper'))
            if ci_low is None or ci_high is None:
                ci_val = _first_present(raw, ('ci', 'ci95', 'interval', 'paired_ci'))
                if isinstance(ci_val, (list, tuple)) and len(ci_val) == 2:
                    ci_low, ci_high = _as_float(ci_val[0]), _as_float(ci_val[1])
            p_raw = _first_number(raw, ('p_raw', 'p_value', 'p', 'permutation_p', 'raw_p'))
            p_holm = _first_number(raw, ('p_holm', 'holm_p', 'p_adj', 'adjusted_p'))
            raw_l_ndcg = _first_number(raw, ('left_ndcg10', 'left_ndcg', 'left_value', 'left_metric',
                                             'old_ndcg10'))
            raw_r_ndcg = _first_number(raw, ('right_ndcg10', 'right_ndcg', 'right_value', 'right_metric',
                                             'new_ndcg10'))
            if reversed_raw:
                if raw_effect is not None:
                    raw_effect = -raw_effect
                if ci_low is not None and ci_high is not None:
                    ci_low, ci_high = -ci_high, -ci_low
                raw_l_ndcg, raw_r_ndcg = raw_r_ndcg, raw_l_ndcg
            left_ndcg = _row_ndcg(completed_norm, left)
            right_ndcg = _row_ndcg(completed_norm, right)
            if left_ndcg is None:
                left_ndcg = raw_l_ndcg
            if right_ndcg is None:
                right_ndcg = raw_r_ndcg
            effect = raw_effect
            if effect is None and left_ndcg is not None and right_ndcg is not None:
                effect = left_ndcg - right_ndcg
            measured = effect is not None
            notes: list[str] = []
            raw_note = _first_present(raw, ('note', 'reason', 'error'))
            if raw_note:
                notes.append(str(raw_note).splitlines()[0][:240])
            if reversed_raw:
                notes.append('raw_direction_reversed_normalized_to_config')
            if measured:
                if raw_status in ('partial', 'failed', 'running'):
                    status = raw_status
                else:
                    status = 'complete'
            else:
                if raw_status in ('failed', 'running', 'partial'):
                    status = raw_status
                else:
                    status = 'not_completed'
                reasons = []
                if _row_ndcg(completed_norm, left) is None:
                    reasons.append(f'left_not_measured:{left}')
                if _row_ndcg(completed_norm, right) is None:
                    reasons.append(f'right_not_measured:{right}')
                if reasons:
                    notes.append(';'.join(reasons))
                else:
                    notes.append('contrast_not_reported')
                p_raw = None
                if p_holm is None:
                    p_holm = 1.0
            wins_fold = _first_int(raw, ('wins_fold', 'fold_wins', 'folds_won', 'wins_folds'))
            wins_domain = _first_int(raw, ('wins_domain', 'domain_wins', 'domains_won', 'domains_wins'))
            if reversed_raw or wins_fold is None:
                wf = _wins_fold(completed_norm, left, right, n_folds)
                if wf is not None:
                    wins_fold = wf
            if reversed_raw or wins_domain is None:
                wd = _wins_domain(completed_norm, left, right, domains)
                if wd is not None:
                    wins_domain = wd
            if status == 'complete':
                if ci_low is None or ci_high is None:
                    notes.append('ci_not_available')
                if p_raw is None:
                    notes.append('p_raw_not_available')
            rows.append({
                'id': rid, 'family': family, 'order': order,
                'effect_left': left, 'effect_right': right,
                'effect': effect, 'ci_low': ci_low, 'ci_high': ci_high,
                'p_raw': p_raw, 'p_holm': p_holm,
                'status': status,
                'left_ndcg10': left_ndcg, 'right_ndcg10': right_ndcg,
                'wins_fold': wins_fold, 'wins_domain': wins_domain,
                'note': '; '.join(notes) if notes else '',
            })
    # 固定检验族 Holm；未完成项 p=1 占位
    for family in FAMILY_ORDER:
        fam = [r for r in rows if r['family'] == family]
        if not fam:
            continue
        complete_rows = [r for r in fam if r['status'] == 'complete']
        need_compute = any(r['p_holm'] is None for r in complete_rows)
        if need_compute:
            n = len(fam)
            pvals = [
                float(r['p_raw']) if (r['status'] == 'complete' and r['p_raw'] is not None) else 1.0
                for r in fam
            ]
            order = sorted(range(n), key=lambda i: pvals[i])
            adjusted: dict[int, float] = {}
            running = 0.0
            for rank, i in enumerate(order):
                adj = min(1.0, (n - rank) * pvals[i])
                running = max(running, adj)
                adjusted[i] = running
            for i, r in enumerate(fam):
                if r['status'] == 'complete':
                    if r['p_raw'] is None:
                        r['p_holm'] = 1.0
                        r['note'] = '; '.join(x for x in (r['note'], 'p_raw_missing_holm_placeholder_1') if x)
                    else:
                        r['p_holm'] = adjusted[i]
                else:
                    r['p_holm'] = 1.0
                    r['note'] = '; '.join(x for x in (r['note'], 'placeholder_holm_p1_not_completed') if x)
        else:
            for r in fam:
                if r['status'] != 'complete':
                    r['p_holm'] = 1.0
                    r['note'] = '; '.join(x for x in (r['note'], 'placeholder_holm_p1_not_completed') if x)
                elif r['p_holm'] is None:
                    r['p_holm'] = 1.0
    return rows


def merge_status_rows(cfg: Mapping[str, Any], status_rows: Sequence[Mapping[str, Any]],
                      completed_norm: Mapping[str, Mapping[str, Any]]) -> OrderedDict[str, dict[str, Any]]:
    """把 status_table 与显式传入的 completed 摘要合并：有实测指标的行不能仍写成 unrun。"""
    n_folds = int((cfg.get('folds') or {}).get('n', 5))
    out: OrderedDict[str, dict[str, Any]] = OrderedDict()
    for s in status_rows:
        rid = str(s['id'])
        row = dict(s)
        summ = completed_norm.get(rid)
        if isinstance(summ, Mapping):
            metrics = summ.get('metrics') or {}
            if metrics.get('ndcg10') is not None:
                st = row.get('status')
                if summ.get('equivalent_no_change'):
                    row['status'] = 'equivalent_no_change'
                elif summ.get('passed_audit'):
                    row['status'] = 'passed_audit'
                elif st in ('unrun', 'running', 'partial', None):
                    s_st = summ.get('status')
                    row['status'] = s_st if s_st in STATUS_VALUES and s_st not in (
                        'unrun', 'running', 'partial') else 'complete'
                elif st in ('complete',):
                    row['status'] = 'complete'
                if row['status'] in ('complete', 'passed_audit', 'equivalent_no_change'):
                    row['folds'] = f'{n_folds}/{n_folds}'
                    row['folds_done'] = n_folds
                    if summ.get('turns') is not None:
                        row['turns'] = summ['turns']
                    if summ.get('per_domain'):
                        row['domains'] = max(int(row.get('domains') or 0), len(summ['per_domain']))
                    row['audit_passed'] = bool(row.get('audit_passed') or summ.get('passed_audit'))
            elif row.get('status') in ('unrun', 'running', 'partial'):
                pass
        out[rid] = row
    # 覆盖行可能不在 status_rows 中（例如调用者自定义）
    for rid, summ in completed_norm.items():
        if rid not in out:
            continue
    return out


def _identity_defaults(cfg: Mapping[str, Any], identities: Mapping[str, Any] | None) -> dict[str, Any]:
    ident = dict(identities or {})
    if ident.get('config_sha') is None:
        ident['config_sha'] = C.config_canonical_sha(cfg)
    if ident.get('git_sha') is None:
        ident['git_sha'] = None
    return ident


def build_main_table(cfg: Mapping[str, Any], completed_norm: Mapping[str, Mapping[str, Any]],
                     statuses: Any, contrast_rows: Sequence[Mapping[str, Any]],
                     cost_rows: Any, identities: Mapping[str, Any] | None = None
                     ) -> list[dict[str, Any]]:
    """82 个排序条件的主表（全精度；未测量填 None，CSV 输出 NA 并在 reason 写原因）。"""
    n_folds = int((cfg.get('folds') or {}).get('n', 5))
    ident = _identity_defaults(cfg, identities)
    status_by_id: dict[str, Mapping[str, Any]] = {}
    if isinstance(statuses, Mapping):
        for k, v in statuses.items():
            if isinstance(v, Mapping):
                status_by_id[str(k)] = v
    elif statuses is not None:
        for s in statuses:
            if isinstance(s, Mapping) and s.get('id') is not None:
                status_by_id[str(s['id'])] = s
    contrast_by_id = {str(r['id']): r for r in contrast_rows if isinstance(r, Mapping) and r.get('id') is not None}
    cost_by_id: dict[str, Mapping[str, Any]] = {}
    if isinstance(cost_rows, Mapping):
        for k, v in cost_rows.items():
            if isinstance(v, Mapping):
                cost_by_id[str(k)] = v
    elif cost_rows is not None:
        for c in cost_rows:
            if isinstance(c, Mapping) and c.get('id') is not None:
                cost_by_id[str(c['id'])] = c
    a111 = _row_ndcg(completed_norm, 'A111')
    a000 = _row_ndcg(completed_norm, 'A000')
    out: list[dict[str, Any]] = []
    for row in C.ranking_rows(cfg):
        rid = str(row['id'])
        summ = completed_norm.get(rid)
        st_row = status_by_id.get(rid, {})
        metrics = (summ or {}).get('metrics') or {} if isinstance(summ, Mapping) else {}
        ndcg = _as_float(metrics.get('ndcg10'))
        mrr = _as_float(metrics.get('mrr100'))
        hit1 = _as_float(metrics.get('hit1'))
        recall = _as_float(metrics.get('recall100'))
        reasons: list[str] = []

        # 状态
        st = st_row.get('status')
        if isinstance(summ, Mapping) and summ.get('metrics', {}).get('ndcg10') is not None:
            if summ.get('equivalent_no_change'):
                st = 'equivalent_no_change'
            elif summ.get('passed_audit'):
                st = 'passed_audit'
            elif st in (None, 'unrun', 'running', 'partial'):
                st = summ.get('status') if summ.get('status') in (
                    'complete', 'passed_audit', 'equivalent_no_change') else 'complete'
        if st not in STATUS_VALUES:
            st = 'unrun'

        # 折数与轮数
        folds_done: int | None = None
        if isinstance(summ, Mapping):
            pf = summ.get('per_fold') or []
            vals = [e for e in pf if isinstance(e, Mapping)
                    and _as_float((e.get('metrics') or {}).get('ndcg10')) is not None]
            if pf:
                folds_done = len(vals)
        if (folds_done is None or (folds_done == 0 and ndcg is not None)) \
                and ndcg is not None and st in ('complete', 'passed_audit', 'equivalent_no_change'):
            folds_done = n_folds
        if folds_done is None:
            fstr = str(st_row.get('folds', ''))
            if '/' in fstr:
                try:
                    folds_done = int(fstr.split('/', 1)[0])
                except ValueError:
                    folds_done = None
        folds_out: Any = f'{folds_done}/{n_folds}' if folds_done is not None else 'NA'
        turns = None
        if isinstance(summ, Mapping) and summ.get('turns') is not None:
            turns = _as_int(summ.get('turns'))
        if turns is None:
            turns = _as_int(st_row.get('turns'))

        delta_to_full = (a111 - ndcg) if (a111 is not None and ndcg is not None) else None
        gain_vs_direct = (ndcg - a000) if (a000 is not None and ndcg is not None) else None

        # 对照方向与统计
        crow = contrast_by_id.get(rid)
        left = row.get('effect_left')
        right = row.get('effect_right')
        if crow is not None:
            if left is None:
                left = crow.get('effect_left')
            if right is None:
                right = crow.get('effect_right')
        family = row.get('family') if row.get('family') is not None else (crow or {}).get('family')
        effect = ci_low = ci_high = p_raw = p_holm = wins_fold = wins_domain = None
        if crow is not None and crow.get('status') == 'complete':
            effect = _as_float(crow.get('effect'))
            ci_low = _as_float(crow.get('ci_low'))
            ci_high = _as_float(crow.get('ci_high'))
            p_raw = _as_float(crow.get('p_raw'))
            p_holm = _as_float(crow.get('p_holm'))
            wins_fold = _as_int(crow.get('wins_fold'))
            wins_domain = _as_int(crow.get('wins_domain'))
        elif rid != 'A111':
            l_nd = _row_ndcg(completed_norm, str(left)) if left is not None else None
            r_nd = _row_ndcg(completed_norm, str(right)) if right is not None else None
            if l_nd is not None and r_nd is not None:
                effect = l_nd - r_nd
                wins_fold = _wins_fold(completed_norm, str(left), str(right), n_folds)
                wins_domain = _wins_domain(completed_norm, str(left), str(right),
                                           [str(d) for d in cfg['domains']])
            elif crow is None:
                reasons.append('contrast_not_reported')
            else:
                reasons.append(f"contrast_not_completed(status={crow.get('status')})")

        if ndcg is None:
            reasons.append(f'not_completed(status={st})')
        else:
            for k, v in (('mrr100', mrr), ('hit1', hit1), ('recall100', recall)):
                if v is None:
                    reasons.append(f'missing_metric:{k}')
        if delta_to_full is None and ndcg is not None:
            reasons.append('missing_reference:A111')
        if gain_vs_direct is None and ndcg is not None:
            reasons.append('missing_reference:A000')
        if rid == 'A111':
            reasons.append('reference_row_no_contrast')
        elif effect is None:
            if not any(x.startswith('contrast_') for x in reasons):
                reasons.append('contrast_effect_unavailable')
        else:
            if ci_low is None or ci_high is None:
                reasons.append('ci_not_available')
            if p_raw is None or p_holm is None:
                reasons.append('p_values_not_available')
        if effect is not None and wins_fold is None:
            reasons.append('wins_fold_not_available')
        if effect is not None and wins_domain is None:
            reasons.append('wins_domain_not_available')

        crow_cost = cost_by_id.get(rid, {})
        cost_vals = {f: _as_float(crow_cost.get(f)) for f in COST_FIELDS}
        missing_cost = [f for f in COST_FIELDS if cost_vals.get(f) is None]
        if missing_cost:
            reasons.append(f"cost_missing:{','.join(missing_cost)}")
        git_sha = (summ or {}).get('git_sha') if isinstance(summ, Mapping) else None
        if git_sha is None:
            git_sha = ident.get('git_sha')
        config_sha = (summ or {}).get('config_sha') if isinstance(summ, Mapping) else None
        if config_sha is None:
            config_sha = ident.get('config_sha')
        if git_sha is None:
            reasons.append('git_sha_unavailable')
        if config_sha is None:
            reasons.append('config_sha_unavailable')
        run_path = None
        if isinstance(summ, Mapping) and summ.get('row_path'):
            run_path = str(summ['row_path'])
        run_path = run_path or f'oof/{rid}'

        # 去重并保持顺序
        reasons_out = []
        for x in reasons:
            if x and x not in reasons_out:
                reasons_out.append(x)

        out.append({
            'id': rid,
            'status': st,
            'priority': row.get('priority'),
            'pool': row.get('pool'),
            'folds': folds_out,
            'turns': turns,
            'ndcg10': ndcg, 'mrr100': mrr, 'hit1': hit1, 'recall100': recall,
            'delta_to_full': delta_to_full, 'gain_vs_direct': gain_vs_direct,
            'effect_left': left, 'effect_right': right, 'effect': effect,
            'ci_low': ci_low, 'ci_high': ci_high,
            'p_raw': p_raw, 'p_holm': p_holm,
            'family': family,
            'wins_fold': wins_fold, 'wins_domain': wins_domain,
            'train_seconds': cost_vals.get('train_seconds'),
            'inference_seconds': cost_vals.get('inference_seconds'),
            'gpu_hours': cost_vals.get('gpu_hours'),
            'scored_pairs': cost_vals.get('scored_pairs'),
            'peak_memory': cost_vals.get('peak_memory'),
            'git_sha': git_sha,
            'config_sha': config_sha,
            'run_path': run_path,
            'reason': '; '.join(reasons_out),
        })
    return out


def build_domain_table(cfg: Mapping[str, Any], completed_norm: Mapping[str, Mapping[str, Any]],
                       contrast_rows: Sequence[Mapping[str, Any]] | None = None
                       ) -> list[dict[str, Any]]:
    """逐条件逐域指标与相对 A111/A000 差值、对照胜负。"""
    domains = [str(d) for d in cfg['domains']]
    n_folds = int((cfg.get('folds') or {}).get('n', 5))
    ct_by_id = {str(r['id']): r for r in (contrast_rows or [])
                if isinstance(r, Mapping) and r.get('id') is not None}
    idx = C.row_index(cfg)
    out: list[dict[str, Any]] = []
    for r in C.ranking_rows(cfg):
        rid = str(r['id'])
        summ = completed_norm.get(rid)
        if not isinstance(summ, Mapping):
            continue
        pd = summ.get('per_domain') or {}
        if not isinstance(pd, Mapping) or not pd:
            continue
        left = r.get('effect_left')
        right = r.get('effect_right')
        for d in domains:
            ent = pd.get(d)
            reasons: list[str] = []
            if isinstance(ent, Mapping):
                ndcg = _as_float(ent.get('ndcg10'))
                mrr = _as_float(ent.get('mrr100'))
                hit1 = _as_float(ent.get('hit1'))
                recall = _as_float(ent.get('recall100'))
                turns = _as_int(ent.get('turns'))
                status_raw = ent.get('status')
                if status_raw is None:
                    status = 'complete' if ndcg is not None else 'missing_metric'
                else:
                    status = str(status_raw).strip().lower()
                    if status in ('ok', 'done', 'success'):
                        status = 'complete'
            else:
                ndcg = mrr = hit1 = recall = None
                turns = None
                status = 'missing'
                reasons.append('domain_missing_in_summary')
            a111 = _domain_ndcg(completed_norm, 'A111', d)
            a000 = _domain_ndcg(completed_norm, 'A000', d)
            delta_full = (a111 - ndcg) if (a111 is not None and ndcg is not None) else None
            gain_direct = (ndcg - a000) if (a000 is not None and ndcg is not None) else None
            if ndcg is not None and delta_full is None:
                reasons.append('missing_reference_domain:A111')
            if ndcg is not None and gain_direct is None:
                reasons.append('missing_reference_domain:A000')
            contrast_effect = None
            wins = None
            if rid != 'A111' and left is not None and right is not None:
                lv = _domain_ndcg(completed_norm, str(left), d)
                rv = _domain_ndcg(completed_norm, str(right), d)
                if lv is not None and rv is not None:
                    contrast_effect = lv - rv
                    wins = 1 if contrast_effect > 0 else 0
                elif ndcg is not None:
                    reasons.append('contrast_domain_unavailable')
            elif rid == 'A111':
                reasons.append('reference_row_no_contrast')
            if status == 'complete' and ndcg is None:
                status = 'missing_metric'
            if ndcg is not None and status in ('complete', 'missing'):
                status = 'complete'
            out.append({
                'id': rid, 'domain': d, 'status': status,
                'pool': r.get('pool'), 'turns': turns,
                'ndcg10': ndcg, 'mrr100': mrr, 'hit1': hit1, 'recall100': recall,
                'delta_to_full': delta_full, 'gain_vs_direct': gain_direct,
                'contrast_effect': contrast_effect, 'wins': wins,
                'reason': '; '.join(dict.fromkeys(reasons)),
            })
    return out


def build_fold_table(cfg: Mapping[str, Any], completed_norm: Mapping[str, Mapping[str, Any]]
                     ) -> list[dict[str, Any]]:
    """逐条件逐折的宏 nDCG@10 与逐域可用性。"""
    domains = [str(d) for d in cfg['domains']]
    expected = set(domains)
    n_expected = len(domains)
    out: list[dict[str, Any]] = []
    for r in C.ranking_rows(cfg):
        rid = str(r['id'])
        summ = completed_norm.get(rid)
        if not isinstance(summ, Mapping):
            continue
        pf = summ.get('per_fold') or []
        if not pf:
            continue
        for f in range(int((cfg.get('folds') or {}).get('n', 5))):
            ent = pf[f] if f < len(pf) and isinstance(pf[f], Mapping) else None
            reasons: list[str] = []
            if ent is None:
                ndcg = None
                turns = None
                dom_list = None
                status = 'missing'
                reported = False
                reasons.append('fold_entry_missing')
            else:
                mets = ent.get('metrics') or {}
                ndcg = _as_float(mets.get('ndcg10'))
                turns = _as_int(ent.get('turns'))
                dom_raw = ent.get('domains')
                if isinstance(dom_raw, (list, tuple)):
                    dom_list = [str(x) for x in dom_raw if str(x) in expected]
                    reported = True
                else:
                    dom_list = None
                    reported = False
                status_raw = ent.get('status')
                if ndcg is None:
                    status = 'missing'
                    reasons.append('fold_ndcg_missing')
                elif status_raw in ('partial', 'failed', 'running'):
                    status = str(status_raw)
                else:
                    status = 'complete'
                if ent.get('derived_macro'):
                    reasons.append('macro_derived_from_per_domain')
            if dom_list is not None:
                missing = [d for d in domains if d not in set(dom_list)]
                domains_available: int | None = len(dom_list)
                domains_present: Any = ';'.join(dom_list)
                domains_missing: Any = ';'.join(missing)
                if missing and status == 'complete':
                    status = 'partial'
                    reasons.append(f"missing_domains:{','.join(missing)}")
            else:
                domains_available = None
                domains_present = None
                domains_missing = None
                missing = []
                if reported is False:
                    reasons.append('domains_availability_not_reported')
            out.append({
                'id': rid, 'fold': f, 'status': status,
                'ndcg10': ndcg, 'turns': turns,
                'domains_available': domains_available,
                'domains_expected': n_expected,
                'domains_reported': reported,
                'domains_present': domains_present,
                'domains_missing': domains_missing,
                'reason': '; '.join(dict.fromkeys(reasons)),
            })
    return out


# --------------------------------------------------------------------------- 切片 / 审计加载

def _derive_slices_from_per_turn(obj: Any, cfg: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    expected_domains = [str(d) for d in cfg['domains']]
    expected_set = set(expected_domains)
    records: list[Mapping[str, Any]] = []
    if isinstance(obj, (list, tuple)):
        records = [x for x in obj if isinstance(x, Mapping)]
    elif isinstance(obj, Mapping):
        for key in ('turns', 'rows', 'records', 'per_turn', 'entries', 'items', 'results'):
            val = obj.get(key)
            if isinstance(val, (list, tuple)):
                records = [x for x in val if isinstance(x, Mapping)]
                break
            if isinstance(val, Mapping):
                records = [v for v in val.values() if isinstance(v, Mapping)]
                break
        if not records:
            records = [v for v in obj.values() if isinstance(v, Mapping) and 'domain' in v]
    if not records:
        return {}
    buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for rec in records:
        dom = str(rec.get('domain', ''))
        if dom not in expected_set:
            continue
        nd = _first_number(rec, METRIC_ALIASES['ndcg10'])
        if nd is None:
            continue
        labels: set[str] = set()
        explicit = rec.get('slice', rec.get('slice_name'))
        if isinstance(explicit, str) and explicit in SLICES:
            labels.add(explicit)
        elif isinstance(explicit, (list, tuple)):
            labels.update(str(x) for x in explicit if str(x) in SLICES)
        turn = _as_int(rec.get('turn'))
        if turn is not None:
            if turn == 1:
                labels.add('first_turn')
            elif turn == 2:
                labels.add('second_turn')
            elif turn >= 3:
                labels.add('third_plus')
        pos_raw = _first_present(rec, ('positive_count', 'positives', 'n_positives',
                                       'num_positives', 'n_relevant'))
        pos: int | None = None
        if isinstance(pos_raw, (int, float, np.integer, np.floating)) and not isinstance(pos_raw, bool):
            pos = _as_int(pos_raw)
        elif isinstance(pos_raw, (list, tuple)):
            pos = len(pos_raw)
        if pos is not None:
            if pos == 0:
                labels.add('unlabeled_R0')
            elif pos == 1:
                labels.add('single_positive')
            elif pos > 1:
                labels.add('multi_positive')
        best_keys = ('best_pos_rank', 'best_positive_rank', 'min_pos_rank', 'best_rank')
        if any(k in rec for k in best_keys) or 'positive_ranks' in rec:
            br = _first_int(rec, best_keys)
            if br is None and isinstance(rec.get('positive_ranks'), (list, tuple)):
                vals = [_as_int(x) for x in rec['positive_ranks']]
                vals = [v for v in vals if v is not None]
                br = min(vals) if vals else None
            if br is not None:
                if br == 1:
                    labels.add('best_pos_rank_1')
                elif 2 <= br <= 10:
                    labels.add('best_pos_rank_2_10')
                elif 11 <= br <= 30:
                    labels.add('best_pos_rank_11_30')
                elif 31 <= br <= 100:
                    labels.add('best_pos_rank_31_100')
                elif br > 100:
                    labels.add('best_pos_rank_outside')
            elif pos is not None and pos > 0:
                labels.add('best_pos_rank_outside')
        for sl in labels:
            buckets[sl][dom].append(float(nd))
    out: dict[str, dict[str, Any]] = {}
    for sl, dom_map in buckets.items():
        if not dom_map:
            continue
        dom_means = [float(np.mean(vals)) for vals in dom_map.values() if vals]
        turns = sum(len(vals) for vals in dom_map.values())
        out[sl] = {
            'turns': int(turns),
            'ndcg10': float(np.mean(dom_means)) if dom_means else None,
            'mrr100': None, 'hit1': None, 'recall100': None,
            'domains': sorted(dom_map.keys()), 'status': 'complete',
        }
    return out


def _merge_slices(out: dict[str, dict[str, dict[str, Any]]],
                  sources: dict[str, dict[str, str]],
                  rid: str, slices: Mapping[str, Mapping[str, Any]], source: str) -> None:
    if not slices:
        return
    cur = out.setdefault(str(rid), {})
    src_map = sources.setdefault(str(rid), {})
    for sl, ent in slices.items():
        if str(sl) in SLICES and str(sl) not in cur:
            cur[str(sl)] = dict(ent)
            src_map[str(sl)] = source


def _merge_slice_container(obj: Any, out: dict[str, dict[str, dict[str, Any]]],
                           sources: dict[str, dict[str, str]], known: set[str],
                           default_row: str | None = None, source: str = 'audit',
                           depth: int = 0) -> None:
    if depth > 5:
        return
    if isinstance(obj, Mapping):
        rid = _first_present(obj, ('row_id', 'id', 'method', 'condition', 'name'))
        rid_s = str(rid) if rid is not None and str(rid) in known else None
        if rid_s is not None:
            sl = _extract_slices(obj)
            if sl:
                _merge_slices(out, sources, rid_s, sl, source)
        if default_row and default_row in known:
            sl = _extract_slices(obj)
            if sl:
                _merge_slices(out, sources, default_row, sl, source)
        for key in ('rows', 'results', 'by_row', 'items', 'conditions'):
            val = obj.get(key)
            if isinstance(val, Mapping):
                if set(str(k) for k in val.keys()) & known:
                    for k, v in val.items():
                        if str(k) in known and isinstance(v, Mapping):
                            sl = _extract_slices(v) or _extract_slices({'slices': v})
                            if sl:
                                _merge_slices(out, sources, str(k), sl, source)
                else:
                    _merge_slice_container(val, out, sources, known, default_row, source, depth + 1)
            elif isinstance(val, (list, tuple)):
                _merge_slice_container(val, out, sources, known, default_row, source, depth + 1)
        if set(str(k) for k in obj.keys()) & known:
            for k, v in obj.items():
                if str(k) in known and isinstance(v, Mapping):
                    sl = _extract_slices(v) or _extract_slices({'slices': v})
                    if sl:
                        _merge_slices(out, sources, str(k), sl, source)
        if default_row and default_row in known and set(str(k) for k in obj.keys()) & set(SLICES):
            sl = _extract_slices({'slices': obj})
            if sl:
                _merge_slices(out, sources, default_row, sl, source)
        for key, val in obj.items():
            if key in ('slices', 'by_slice', 'slice_metrics', 'per_slice', 'slice_results'):
                if isinstance(val, Mapping) and set(str(k) for k in val.keys()) & known:
                    for k, v in val.items():
                        if str(k) in known and isinstance(v, Mapping):
                            sl = _extract_slices(v) or _extract_slices({'slices': v})
                            if sl:
                                _merge_slices(out, sources, str(k), sl, source)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            if isinstance(item, Mapping):
                _merge_slice_container(item, out, sources, known, default_row, source, depth + 1)


def _resolve_under_root(root: Path, p: Any) -> Path | None:
    if not isinstance(p, (str, Path)):
        return None
    cand = Path(p)
    if cand.is_absolute():
        return cand if _path_under(root, cand) else None
    for base in (root, root / 'audit', root / 'reports'):
        q = base / cand
        if q.is_file() and _path_under(root, q):
            return q
    return None


def _load_slices_from_npz_audits(root: Path, cfg: Mapping[str, Any],
                                 out: dict[str, dict[str, dict[str, Any]]],
                                 sources: dict[str, dict[str, str]],
                                 warnings: list[str] | None = None) -> None:
    """从 audit/per_turn/<rid>.npz 与 A000 turns 计算绝对切片 nDCG@10（与独立评测同口径）。"""
    root = Path(root)
    pt_dir = root / 'audit' / 'per_turn'
    turns_dir = root / 'audit' / 'turns'
    if not pt_dir.is_dir():
        return
    domains = [str(d) for d in cfg['domains']]
    dset = set(domains)
    base_ranks_by_key: dict[tuple[str, str], dict[str, int]] = {}
    a000_turns = turns_dir / 'A000.npz'
    a000_pt = pt_dir / 'A000.npz'
    if a000_turns.is_file() and a000_pt.is_file():
        try:
            with np.load(a000_pt, allow_pickle=False) as zpt:
                a_dom = [str(x) for x in np.asarray(zpt['domain']).tolist()]
                a_topics = [str(x) for x in np.asarray(zpt['topics']).tolist()]
            with np.load(a000_turns, allow_pickle=False) as ztr:
                t_topics = [str(x) for x in np.asarray(ztr['topics']).tolist()]
                b_json = [str(x) for x in np.asarray(ztr['base_ranks_json']).tolist()]
            if len(t_topics) == len(a_topics) and t_topics == a_topics:
                for dom, topic, raw in zip(a_dom, a_topics, b_json):
                    if dom not in dset:
                        continue
                    try:
                        ranks = json.loads(raw) if raw else {}
                    except Exception:
                        ranks = {}
                    if isinstance(ranks, Mapping):
                        clean = {}
                        for doc, rank in ranks.items():
                            rv = _as_int(rank)
                            if rv is not None:
                                clean[str(doc)] = rv
                        base_ranks_by_key[(dom, topic)] = clean
        except Exception as exc:  # noqa: BLE001
            if warnings is not None:
                warnings.append(f'读取 A000 turns 失败（best_pos_rank 切片不可用）: {type(exc).__name__}: {exc}')
    for r in C.ranking_rows(cfg):
        rid = str(r['id'])
        p = pt_dir / f'{rid}.npz'
        if not p.is_file() or _is_dev_relative(p.name):
            continue
        try:
            with np.load(p, allow_pickle=False) as z:
                fields = set(z.files)
                for need in ('topics', 'domain', 'depth', 'R', 'ndcg10'):
                    if need not in fields:
                        raise ValueError(f'缺少字段 {need}')
                topics = [str(x) for x in np.asarray(z['topics']).tolist()]
                doms_arr = [str(x) for x in np.asarray(z['domain']).tolist()]
                depths = [int(x) for x in np.asarray(z['depth']).tolist()]
                Rs = [int(x) for x in np.asarray(z['R']).tolist()]
                ndcgs = [float(x) for x in np.asarray(z['ndcg10']).tolist()]
        except Exception as exc:  # noqa: BLE001
            if warnings is not None:
                warnings.append(f'{p}: 读取逐轮审计失败: {type(exc).__name__}: {exc}')
            continue
        buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for dom, topic, depth, R, nd in zip(doms_arr, topics, depths, Rs, ndcgs):
            if dom not in dset or not math.isfinite(nd):
                continue
            labels: set[str] = set()
            if depth == 0:
                labels.add('first_turn')
            elif depth == 1:
                labels.add('second_turn')
            elif depth >= 2:
                labels.add('third_plus')
            if R == 0:
                labels.add('unlabeled_R0')
            elif R == 1:
                labels.add('single_positive')
            elif R > 1:
                labels.add('multi_positive')
            if R > 0 and base_ranks_by_key:
                ranks = base_ranks_by_key.get((dom, topic))
                if ranks is not None:
                    if not ranks:
                        labels.add('best_pos_rank_outside')
                    else:
                        best = min(ranks.values())
                        if best == 1:
                            labels.add('best_pos_rank_1')
                        elif 2 <= best <= 10:
                            labels.add('best_pos_rank_2_10')
                        elif 11 <= best <= 30:
                            labels.add('best_pos_rank_11_30')
                        elif 31 <= best <= 100:
                            labels.add('best_pos_rank_31_100')
                        else:
                            labels.add('best_pos_rank_outside')
            for sl in labels:
                buckets[sl][dom].append(float(nd))
        for sl, dom_map in buckets.items():
            cur = out.setdefault(rid, {})
            if sl in cur or not dom_map:
                continue
            dom_means = [float(np.mean(vals)) for vals in dom_map.values() if vals]
            turns = sum(len(vals) for vals in dom_map.values())
            cur[sl] = {
                'turns': int(turns),
                'ndcg10': float(np.mean(dom_means)) if dom_means else None,
                'mrr100': None, 'hit1': None, 'recall100': None,
                'domains': sorted(dom_map.keys()), 'status': 'complete',
            }
            sources.setdefault(rid, {})[sl] = f'audit_npz:per_turn/{rid}.npz'


def load_all_slices(root: Path, cfg: Mapping[str, Any],
                    completed_norm: Mapping[str, Mapping[str, Any]],
                    warnings: list[str] | None = None
                    ) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, dict[str, str]]]:
    root = Path(root)
    warnings = warnings if warnings is not None else []
    known = {str(r['id']) for r in C.all_rows(cfg)}
    out: dict[str, dict[str, dict[str, Any]]] = {}
    sources: dict[str, dict[str, str]] = {}
    for rid, summ in completed_norm.items():
        sl = summ.get('slices') if isinstance(summ, Mapping) else None
        if isinstance(sl, Mapping) and sl:
            _merge_slices(out, sources, rid,
                          {k: v for k, v in sl.items() if isinstance(v, Mapping)}, 'summary')

    candidate_files: list[tuple[Path, str | None]] = []
    explicit = [
        root / 'reports' / 'slices_raw.json',
        root / 'audit' / 'slices.json',
        root / 'audit' / 'transitions_and_slices.json',
        root / 'audit' / 'slice_metrics.json',
    ]
    seen: set[Path] = set()
    for p in explicit:
        if p.is_file() and not _is_dev_relative(p.name):
            candidate_files.append((p, None))
            seen.add(p)
    rows_dir = root / 'audit' / 'rows'
    if rows_dir.is_dir():
        for p in sorted(rows_dir.glob('*.json')):
            if not _is_dev_relative(p.name):
                stem = p.stem
                candidate_files.append((p, stem if stem in known else None))
                seen.add(p)
    slices_dir = root / 'audit' / 'slices'
    if slices_dir.is_dir():
        for p in sorted(slices_dir.glob('*.json')):
            if not _is_dev_relative(p.name):
                stem = p.stem
                candidate_files.append((p, stem if stem in known else None))
                seen.add(p)
    adir = root / 'audit'
    if adir.is_dir():
        for p in sorted(adir.glob('*.json')):
            if _is_dev_relative(p.name) or p in seen:
                continue
            candidate_files.append((p, None))
    for p, default_row in candidate_files:
        try:
            if p.stat().st_size > 20 * 1024 * 1024:
                continue
        except Exception:
            continue
        obj = _safe_read_json(p, None, root=root)
        if obj is None:
            continue
        try:
            rel = str(p.resolve().relative_to(root.resolve()))
        except Exception:
            rel = str(p)
        if isinstance(obj, Mapping) and any(k in obj for k in (
                'slices', 'by_slice', 'slice_metrics', 'per_slice', 'slice_results', 'rows',
                'results')) or isinstance(obj, (list, tuple)):
            _merge_slice_container(obj, out, sources, known, default_row, source=f'audit:{rel}')

    _load_slices_from_npz_audits(root, cfg, out, sources, warnings)

    for r in C.ranking_rows(cfg):
        rid = str(r['id'])
        summ = completed_norm.get(rid)
        if not isinstance(summ, Mapping):
            continue
        if out.get(rid):
            continue
        path = summ.get('per_turn_path')
        p = _resolve_under_root(root, path) if path else None
        if p is None:
            cand = root / 'audit' / 'per_turn' / f'{rid}.json'
            if cand.is_file() and _path_under(root, cand):
                p = cand
        if p is None or _is_dev_relative(str(p)):
            continue
        obj = _safe_read_json(p, warnings, root=root, label=f'per_turn:{rid}')
        if obj is not None:
            derived = _derive_slices_from_per_turn(obj, cfg)
            _merge_slices(out, sources, rid, derived, source=f'per_turn:{p.name}')
    return out, sources


def build_slice_table(root: Path, cfg: Mapping[str, Any],
                      completed_norm: Mapping[str, Mapping[str, Any]],
                      slices: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
                      warnings: list[str] | None = None) -> list[dict[str, Any]]:
    """逐条件逐切片表；delta_to_ref = 本行切片 − A000 同切片。"""
    root = Path(root)
    if slices is None:
        slices, _ = load_all_slices(root, cfg, completed_norm, warnings)
    domains = [str(d) for d in cfg['domains']]
    expected = set(domains)
    n_exp = len(domains)
    ref_slices = slices.get('A000') or {}
    out: list[dict[str, Any]] = []
    for r in C.ranking_rows(cfg):
        rid = str(r['id'])
        row_slices = slices.get(rid) or {}
        if not row_slices:
            continue
        for sl in SLICES:
            ent = row_slices.get(sl)
            reasons: list[str] = []
            if isinstance(ent, Mapping):
                nd = _as_float(ent.get('ndcg10'))
                turns = _as_int(ent.get('turns'))
                dom_raw = ent.get('domains')
                if isinstance(dom_raw, (list, tuple)):
                    dom_list = [str(d) for d in dom_raw if str(d) in expected]
                    dom_available: int | None = len(dom_list)
                    dom_flag: bool | None = (len(dom_list) == n_exp)
                    dom_list_s: str | None = ';'.join(dom_list)
                    if dom_flag is False:
                        missing = [d for d in domains if d not in set(dom_list)]
                        reasons.append(f"missing_domains:{','.join(missing)}")
                else:
                    dom_list = None
                    dom_available = None
                    dom_flag = None
                    dom_list_s = None
                    reasons.append('domains_not_reported')
                status_raw = ent.get('status')
                if nd is None:
                    status = 'missing'
                    reasons.append('slice_ndcg_missing')
                elif status_raw in ('partial', 'failed', 'running'):
                    status = str(status_raw)
                else:
                    status = 'complete'
                    if dom_flag is False:
                        status = 'partial'
            else:
                nd = None
                turns = None
                dom_available = None
                dom_flag = None
                dom_list_s = None
                status = 'missing'
                reasons.append('slice_missing_in_summary_or_audit')
            if rid == 'A000' and nd is not None:
                delta = 0.0
            elif nd is not None:
                ref_ent = ref_slices.get(sl) if isinstance(ref_slices, Mapping) else None
                ref_nd = _as_float(ref_ent.get('ndcg10')) if isinstance(ref_ent, Mapping) else None
                if ref_nd is not None:
                    delta = nd - ref_nd
                else:
                    delta = None
                    reasons.append('missing_reference_A000_slice')
            else:
                delta = None
                if rid != 'A000':
                    reasons.append('slice_not_measured')
            out.append({
                'id': rid, 'slice': sl, 'status': status,
                'pool': r.get('pool'), 'turns': turns, 'ndcg10': nd,
                'delta_to_ref': delta,
                'domains_present': dom_flag,
                'domains_available': dom_available,
                'domains_expected': n_exp,
                'domains_list': dom_list_s,
                'reason': '; '.join(dict.fromkeys(reasons)),
            })
    return out


# --------------------------------------------------------------------------- A / V / VN 交互与 Shapley

def _effect_block(cfg: Mapping[str, Any], rid: str,
                  completed_norm: Mapping[str, Mapping[str, Any]],
                  contrast_by_id: Mapping[str, Mapping[str, Any]],
                  rowidx: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    rec = rowidx.get(rid) or {}
    left = rec.get('effect_left')
    right = rec.get('effect_right')
    crow = contrast_by_id.get(rid)
    effect = ci_low = ci_high = p_raw = p_holm = wins_fold = wins_domain = None
    status = 'not_completed'
    note = ''
    if crow is not None and crow.get('status') == 'complete':
        effect = _as_float(crow.get('effect'))
        ci_low = _as_float(crow.get('ci_low'))
        ci_high = _as_float(crow.get('ci_high'))
        p_raw = _as_float(crow.get('p_raw'))
        p_holm = _as_float(crow.get('p_holm'))
        wins_fold = _as_int(crow.get('wins_fold'))
        wins_domain = _as_int(crow.get('wins_domain'))
        status = 'complete'
        note = str(crow.get('note') or '')
    elif rid != 'A111' and left is not None and right is not None:
        lv = _row_ndcg(completed_norm, str(left))
        rv = _row_ndcg(completed_norm, str(right))
        if lv is not None and rv is not None:
            effect = lv - rv
            wins_fold = _wins_fold(completed_norm, str(left), str(right),
                                   int((cfg.get('folds') or {}).get('n', 5)))
            wins_domain = _wins_domain(completed_norm, str(left), str(right),
                                       [str(d) for d in cfg['domains']])
            status = 'complete'
            note = 'effect_from_completed_metrics;contrast_stats_not_reported'
    if status != 'complete':
        if crow is not None:
            note = '; '.join(x for x in (note, f"contrast_{crow.get('status')}") if x)
    return {'effect_left': left, 'effect_right': right, 'effect': effect,
            'ci_low': ci_low, 'ci_high': ci_high, 'p_raw': p_raw, 'p_holm': p_holm,
            'wins_fold': wins_fold, 'wins_domain': wins_domain,
            'status': status, 'note': note}


def _base_interaction_row(kind: str, key: str, **kw: Any) -> dict[str, Any]:
    row = {col: None for col in INTERACTION_COLUMNS}
    row.update({'kind': kind, 'key': key})
    row.update(kw)
    return row


def build_interactions_table(cfg: Mapping[str, Any], completed_norm: Mapping[str, Mapping[str, Any]],
                             contrast_rows: Sequence[Mapping[str, Any]] | None = None
                             ) -> list[dict[str, Any]]:
    """A 的 8 组合、边际、交互、Shapley 与 V/VN 视角分析。"""
    rowidx = C.row_index(cfg)
    contrast_by_id = {str(r['id']): r for r in (contrast_rows or [])
                      if isinstance(r, Mapping) and r.get('id') is not None}
    out: list[dict[str, Any]] = []
    bits_list = [f'{d}{a}{e}' for d in (0, 1) for a in (0, 1) for e in (0, 1)]
    a_ndcg = {bits: _row_ndcg(completed_norm, 'A' + bits) for bits in bits_list}
    a000 = a_ndcg.get('000')
    a111 = a_ndcg.get('111')
    missing_bits = [bits for bits, v in a_ndcg.items() if v is None]
    complete_a = not missing_bits

    for bits in bits_list:
        rid = 'A' + bits
        nd = a_ndcg[bits]
        reasons = []
        if nd is None:
            reasons.append(f'not_completed(A{bits})')
        delta_full = (a111 - nd) if (a111 is not None and nd is not None) else None
        delta_direct = (nd - a000) if (a000 is not None and nd is not None) else None
        out.append(_base_interaction_row(
            'combination', bits, quantity='ndcg10', label=f'D={bits[0]}, T={bits[1]}, E={bits[2]}',
            row_id=rid, d=int(bits[0]), a=int(bits[1]), e=int(bits[2]),
            ndcg10=nd, delta_to_full=delta_full, delta_to_direct=delta_direct,
            value=nd, status='complete' if nd is not None else 'not_completed',
            reason='; '.join(reasons) if reasons else '',
        ))

    mod_names = ('D', 'T', 'E')
    marg_rows: list[dict[str, Any]] = []
    inter_rows: list[dict[str, Any]] = []
    shap_rows: list[dict[str, Any]] = []
    if complete_a:
        try:
            from policy import top100_ablation as F
            it = F.interaction_table({bits: float(a_ndcg[bits]) for bits in bits_list})
            sh = F.shapley_decomposition({bits: float(a_ndcg[bits]) for bits in bits_list})
            computed = True
            compute_err = ''
        except Exception as exc:  # noqa: BLE001
            computed = False
            compute_err = f'{type(exc).__name__}: {exc}'
            it = {}
            sh = {}
    else:
        computed = False
        compute_err = f"missing_A_combinations:{','.join('A' + b for b in missing_bits)}"

    if computed:
        for idx, name in enumerate(mod_names):
            others = [mod_names[j] for j in range(3) if j != idx]
            mdata = it['marginals'][name]
            for state in mdata['by_other_state']:
                other = tuple(int(x) for x in state['other'])
                bits = [0, 0, 0]
                bits[idx] = 1
                other_idx = [j for j in range(3) if j != idx]
                bits[other_idx[0]] = other[0]
                bits[other_idx[1]] = other[1]
                ctx = f'{others[0]}={other[0]},{others[1]}={other[1]}'
                marg_rows.append(_base_interaction_row(
                    'marginal_state', name, quantity='marginal_gain',
                    label=f'{name}=1 with {ctx}', context=ctx,
                    d=bits[0], a=bits[1], e=bits[2],
                    value=float(state['gain']), status='complete',
                ))
            marg_rows.append(_base_interaction_row(
                'marginal', name, quantity='marginal_mean_gain',
                label=f'{name} marginal across 4 other states',
                context=f'{others[0]}x{others[1]} states',
                value=float(mdata['mean']), mean_gain=float(mdata['mean']),
                min_gain=float(mdata['min']), max_gain=float(mdata['max']),
                reversed=bool(mdata['reversed']), status='complete',
            ))
        for pair_name, states in it['interactions'].items():
            a_name, b_name = pair_name.split('x')
            third = [n for n in mod_names if n not in (a_name, b_name)][0]
            for state_key, val in states.items():
                ctx = f'{third}={state_key}'
                inter_rows.append(_base_interaction_row(
                    'interaction', pair_name, quantity='interaction',
                    label=f'{a_name}x{b_name} interaction at {ctx}', context=ctx,
                    value=float(val), status='complete',
                ))
        for name in mod_names:
            val = float(sh['shapley'][name])
            shap_rows.append(_base_interaction_row(
                'shapley', name, quantity='shapley', label=f'Shapley quota of {name}',
                value=val,
                shapley_D=float(sh['shapley']['D']), shapley_T=float(sh['shapley']['T']),
                shapley_E=float(sh['shapley']['E']),
                sum=float(sh['sum']), total=float(sh['total']),
                identity_residual=float(sh['identity_residual']),
                identity_ok=bool(sh['identity_ok']), status='complete',
                reason='' if sh['identity_ok'] else 'identity_residual_exceeds_1e-10',
            ))
        shap_rows.append(_base_interaction_row(
            'shapley_summary', 'total', quantity='shapley_summary',
            label='Shapley sum vs f(111)-f(000)',
            value=float(sh['total']),
            shapley_D=float(sh['shapley']['D']), shapley_T=float(sh['shapley']['T']),
            shapley_E=float(sh['shapley']['E']),
            sum=float(sh['sum']), total=float(sh['total']),
            identity_residual=float(sh['identity_residual']),
            identity_ok=bool(sh['identity_ok']), status='complete',
            reason='' if sh['identity_ok'] else 'identity_residual_exceeds_1e-10',
        ))
    else:
        for idx, name in enumerate(mod_names):
            others = [mod_names[j] for j in range(3) if j != idx]
            for o1 in (0, 1):
                for o2 in (0, 1):
                    ctx = f'{others[0]}={o1},{others[1]}={o2}'
                    marg_rows.append(_base_interaction_row(
                        'marginal_state', name, quantity='marginal_gain',
                        label=f'{name}=1 with {ctx}', context=ctx,
                        status='not_completed', reason=compute_err,
                    ))
            marg_rows.append(_base_interaction_row(
                'marginal', name, quantity='marginal_mean_gain',
                label=f'{name} marginal across 4 other states',
                status='not_completed', reason=compute_err,
            ))
        for i, j in ((0, 1), (0, 2), (1, 2)):
            pair = f'{mod_names[i]}x{mod_names[j]}'
            third = [n for n in mod_names if n not in (mod_names[i], mod_names[j])][0]
            for k in (0, 1):
                inter_rows.append(_base_interaction_row(
                    'interaction', pair, quantity='interaction',
                    label=f'{mod_names[i]}x{mod_names[j]} interaction at {third}={k}',
                    context=f'{third}={k}', status='not_completed', reason=compute_err,
                ))
        for name in mod_names:
            shap_rows.append(_base_interaction_row(
                'shapley', name, quantity='shapley', label=f'Shapley quota of {name}',
                status='not_completed', reason=compute_err,
            ))
        shap_rows.append(_base_interaction_row(
            'shapley_summary', 'total', quantity='shapley_summary',
            label='Shapley sum vs f(111)-f(000)',
            status='not_completed', reason=compute_err,
        ))
    out.extend(marg_rows)
    out.extend(inter_rows)
    out.extend(shap_rows)

    # ------------------------------ V / VN 视角集合
    v_rows_cfg = [r for r in C.ranking_rows(cfg) if str(r.get('group')) == 'V']
    vn_rows_cfg = [r for r in C.ranking_rows(cfg) if str(r.get('group')) == 'VN']
    subset_map: dict[tuple[str, ...], dict[str, Any]] = {}
    empty_val = _row_ndcg(completed_norm, 'A110')
    full_val = _row_ndcg(completed_norm, 'A111')
    subset_map[()] = {'id': 'A110', 'value': empty_val}
    subset_map[tuple(VIEW_KEYS)] = {'id': 'A111', 'value': full_val}
    v_by_views: dict[tuple[str, ...], tuple[str, Any]] = {}

    for r in v_rows_cfg:
        rid = str(r['id'])
        params = C.resolve_params(cfg, r)
        views = [str(k) for k in params.get('views', [])]
        kept = tuple(k for k in VIEW_KEYS if k in set(views))
        removed = tuple(k for k in VIEW_KEYS if k not in set(views))
        denom = int(params.get('view_denominator', 4))
        nd = _row_ndcg(completed_norm, rid)
        eff = _effect_block(cfg, rid, completed_norm, contrast_by_id, rowidx)
        a000_val = _row_ndcg(completed_norm, 'A000')
        delta_full = (a111 - nd) if (a111 is not None and nd is not None) else None
        delta_direct = (nd - a000_val) if (a000_val is not None and nd is not None) else None
        reasons = []
        if nd is None:
            reasons.append('not_completed')
        if eff.get('effect') is None:
            reasons.append('effect_unavailable')
        if eff.get('note'):
            reasons.append(eff['note'])
        ctx = f"kept={','.join(kept)};removed={','.join(removed)};denominator={denom}"
        out.append(_base_interaction_row(
            'view_subset', rid, quantity='effect_left_minus_right',
            label=f"V kept={','.join(kept)} (denom {denom})", row_id=rid,
            context=ctx, ndcg10=nd, delta_to_full=delta_full, delta_to_direct=delta_direct,
            value=eff.get('effect'), effect=eff.get('effect'),
            ci_low=eff.get('ci_low'), ci_high=eff.get('ci_high'),
            p_raw=eff.get('p_raw'), p_holm=eff.get('p_holm'),
            status='complete' if nd is not None else 'not_completed',
            reason='; '.join(dict.fromkeys(reasons)),
        ))
        if denom == 4:
            subset_map[kept] = {'id': rid, 'value': nd}
            v_by_views[kept] = (rid, nd)

    vn_vs_v_rows: list[dict[str, Any]] = []
    for r in vn_rows_cfg:
        rid = str(r['id'])
        params = C.resolve_params(cfg, r)
        views = [str(k) for k in params.get('views', [])]
        kept = tuple(k for k in VIEW_KEYS if k in set(views))
        removed = tuple(k for k in VIEW_KEYS if k not in set(views))
        denom = int(params.get('view_denominator', 3))
        nd = _row_ndcg(completed_norm, rid)
        eff = _effect_block(cfg, rid, completed_norm, contrast_by_id, rowidx)
        v_counterpart = v_by_views.get(kept)
        v_id, v_nd = (v_counterpart if v_counterpart is not None else (None, None))
        delta_full = (a111 - nd) if (a111 is not None and nd is not None) else None
        a000_val = _row_ndcg(completed_norm, 'A000')
        delta_direct = (nd - a000_val) if (a000_val is not None and nd is not None) else None
        vn_minus_v = (nd - v_nd) if (nd is not None and v_nd is not None) else None
        reasons = []
        if nd is None:
            reasons.append('not_completed')
        if vn_minus_v is None:
            reasons.append('V_counterpart_not_available')
        if eff.get('note'):
            reasons.append(eff['note'])
        ctx = f"kept={','.join(kept)};removed={','.join(removed)};denominator={denom};ref={v_id or 'missing'}"
        out.append(_base_interaction_row(
            'vn_subset', rid, quantity='effect_left_minus_right',
            label=f"VN kept={','.join(kept)} (denom {denom})", row_id=rid,
            context=ctx, ndcg10=nd, delta_to_full=delta_full, delta_to_direct=delta_direct,
            value=eff.get('effect'), value_2=vn_minus_v, effect=eff.get('effect'),
            ci_low=eff.get('ci_low'), ci_high=eff.get('ci_high'),
            p_raw=eff.get('p_raw'), p_holm=eff.get('p_holm'),
            status='complete' if nd is not None else 'not_completed',
            reason='; '.join(dict.fromkeys(reasons)),
        ))
        vn_vs_v_rows.append(_base_interaction_row(
            'vn_vs_v', rid, quantity='vn_minus_v_same_kept',
            label=f"VN-{rid} minus {v_id or 'V-same-kept'}", row_id=rid,
            context=f"kept={','.join(kept)};V={v_id or 'missing'}",
            value=vn_minus_v, value_2=vn_minus_v,
            ndcg10=nd, status='complete' if vn_minus_v is not None else 'not_completed',
            reason='' if vn_minus_v is not None else 'V_counterpart_not_available',
        ))
    out.extend(vn_vs_v_rows)

    # 2^4 视角边际（空集=A110，全集=A111，其余为 V-* 分母 4）
    other_map = {k: [x for x in VIEW_KEYS if x != k] for k in VIEW_KEYS}
    marginal_state_rows: list[dict[str, Any]] = []
    marginal_summary_rows: list[dict[str, Any]] = []
    any_gain = False
    for view in VIEW_KEYS:
        others = other_map[view]
        gains: list[float] = []
        state_specs: list[dict[str, Any]] = []
        for o1 in (0, 1):
            for o2 in (0, 1):
                for o3 in (0, 1):
                    flags = (o1, o2, o3)
                    kept_other = tuple(others[i] for i in range(3) if flags[i] == 1)
                    ctx_key = tuple(k for k in VIEW_KEYS if k in set(kept_other))
                    with_view = tuple(k for k in VIEW_KEYS if k in set(kept_other) | {view})
                    a_info = subset_map.get(ctx_key)
                    b_info = subset_map.get(with_view)
                    a_val = a_info.get('value') if isinstance(a_info, Mapping) else None
                    b_val = b_info.get('value') if isinstance(b_info, Mapping) else None
                    gain = (b_val - a_val) if (a_val is not None and b_val is not None) else None
                    if gain is not None:
                        gains.append(float(gain))
                        any_gain = True
                    ctx_label = ','.join(kept_other) if kept_other else 'empty'
                    reason = ''
                    if gain is None:
                        missing_ids = []
                        if a_info is None or a_val is None:
                            missing_ids.append('f(kept_other)')
                        if b_info is None or b_val is None:
                            missing_ids.append('f(kept_other+view)')
                        reason = 'missing:' + ','.join(missing_ids)
                    state_specs.append({
                        'ctx_label': ctx_label, 'gain': gain,
                        'row_id': (b_info or {}).get('id') if isinstance(b_info, Mapping) else None,
                        'reason': reason,
                    })
        for spec in state_specs:
            marginal_state_rows.append(_base_interaction_row(
                'view_marginal_state', view, quantity='view_marginal_gain',
                label=f"{view} added atop kept_other={spec['ctx_label']}",
                row_id=spec['row_id'], context=f"other={spec['ctx_label']}",
                value=spec['gain'],
                status='complete' if spec['gain'] is not None else 'not_completed',
                reason=spec['reason'],
            ))
        if gains:
            mean = float(np.mean(gains))
            marginal_summary_rows.append(_base_interaction_row(
                'view_marginal', view, quantity='view_marginal_mean_gain',
                label=f'{view} marginal across 8 contexts',
                context=f'available={len(gains)}/8', value=mean, mean_gain=mean,
                min_gain=float(min(gains)), max_gain=float(max(gains)),
                reversed=bool(any(g < 0 for g in gains)),
                status='complete' if len(gains) == 8 else 'partial',
                reason='' if len(gains) == 8 else f'only_{len(gains)}_of_8_contexts',
            ))
        else:
            marginal_summary_rows.append(_base_interaction_row(
                'view_marginal', view, quantity='view_marginal_mean_gain',
                label=f'{view} marginal across 8 contexts',
                status='not_completed', reason='no_complete_context',
            ))
    if any_gain:
        out.extend(marginal_state_rows)
        out.extend(marginal_summary_rows)
    return out


# --------------------------------------------------------------------------- 成本与计划预算

COST_ALIASES: dict[str, tuple[str, ...]] = {
    'train_seconds': ('train_seconds', 'train_sec', 'training_seconds', 'train_time',
                      'train_time_seconds', 'train_wall_seconds'),
    'inference_seconds': ('inference_seconds', 'inference_sec', 'score_seconds',
                          'scoring_seconds', 'predict_seconds', 'inference_time_seconds',
                          'score_time_seconds', 'history_seconds'),
    'gpu_hours': ('gpu_hours', 'gpu_hour', 'gpu_h'),
    'scored_pairs': ('scored_pairs', 'forward_pairs', 'inference_pairs', 'pairs_scored',
                     'n_scored_pairs', 'scored_pair_count', 'total_scored_pairs',
                     'new_forward_pairs'),
    'peak_memory': ('peak_memory', 'peak_memory_mb', 'peak_memory_mib', 'peak_vram_mb',
                    'max_memory_mb', 'peak_mem_mb', 'peak_memory_gb', 'peak_memory_gib',
                    'peak_vram_gb'),
    'light_calls': ('light_calls', 'lightweight_calls', 'light_call_count',
                    'model_calls', 'llm_calls', 'forward_calls'),
    'cache_hits': ('cache_hits', 'cache_hit_count', 'cache_reuse_hits'),
}
COST_EXTRA_ALIASES: dict[str, tuple[str, ...]] = {
    'fit_seconds': ('fit_seconds', 'fit_score_seconds', 'fit_wall_seconds',
                    'train_and_score_seconds'),
    'wall_seconds': ('wall_seconds', 'total_seconds', 'elapsed_wall_seconds'),
    'cache_misses': ('cache_misses', 'cache_miss_count'),
    'benchmark_seconds': ('benchmark_seconds', 'bench_seconds', 'bench_seconds_total'),
}
_ALL_COST_ALIASES = {**COST_ALIASES, **COST_EXTRA_ALIASES}
_TIMING_EXPLICIT_FIELDS = ('train_seconds', 'inference_seconds', 'fit_seconds',
                           'wall_seconds', 'benchmark_seconds')
_GENERIC_SECONDS_KEYS = ('seconds', 'elapsed_seconds', 'time_seconds',
                         'duration_seconds', 'wall_seconds')


def _extract_cost_tree(obj: Any, *, generic_seconds: bool = False,
                       hint: str | None = None) -> dict[str, list[tuple[int, float, str, str | None]]]:
    """从任意嵌套对象抽取成本字段，返回 field -> [(depth, value, key, unit)]。"""
    records: dict[str, list[tuple[int, float, str, str | None]]] = defaultdict(list)

    def _record(field: str, key: str, val: float, depth: int) -> None:
        unit: str | None = None
        nk = _norm_key(key)
        if field == 'peak_memory':
            unit = 'MB'
            if 'gib' in nk or 'gb' in nk:
                val *= 1024.0
            elif 'bytes' in nk:
                val /= 1024.0 * 1024.0
            elif 'kb' in nk:
                val /= 1024.0
        elif field == 'gpu_hours' and ('seconds' in nk or 'second' in nk):
            val /= 3600.0
        records[field].append((depth, float(val), str(key), unit))

    def _proc(m: Mapping[str, Any], depth: int, path: tuple[str, ...]) -> None:
        explicit_timing = False
        for field, aliases in _ALL_COST_ALIASES.items():
            for alias in aliases:
                ak = _norm_key(alias)
                match = next((k for k in m.keys() if _norm_key(k) == ak), None)
                if match is None:
                    continue
                val = m[match]
                if isinstance(val, bool) or val is None:
                    continue
                if isinstance(val, (int, float, np.integer, np.floating)):
                    fv = _as_float(val)
                    if fv is None:
                        continue
                    _record(field, str(match), fv, depth)
                    if field in _TIMING_EXPLICIT_FIELDS:
                        explicit_timing = True
                    break
                if isinstance(val, (list, tuple)):
                    nums = [_as_float(x) for x in val if not isinstance(x, bool)]
                    nums = [x for x in nums if x is not None]
                    if nums and field != 'peak_memory':
                        _record(field, str(match), float(sum(nums)), depth)
                        if field in _TIMING_EXPLICIT_FIELDS:
                            explicit_timing = True
                        break
        if generic_seconds and not explicit_timing:
            path_s = '.'.join(_norm_key(p) for p in path)
            for alias in _GENERIC_SECONDS_KEYS:
                match = next((k for k in m.keys() if _norm_key(k) == _norm_key(alias)), None)
                if match is None:
                    continue
                fv = _as_float(m.get(match))
                if fv is None:
                    continue
                if _norm_key(alias) == 'wall_seconds':
                    field = 'wall_seconds'
                elif any(w in path_s for w in ('train',)):
                    field = 'train_seconds'
                elif any(w in path_s for w in ('score', 'infer', 'predict', 'history')):
                    field = 'inference_seconds'
                elif any(w in path_s for w in ('bench',)):
                    field = 'benchmark_seconds'
                elif any(w in path_s for w in ('fit', 'optim')):
                    field = 'fit_seconds'
                elif hint in ('fit', 'fit-score', 'fit_score', 'fit__'):
                    field = 'fit_seconds'
                elif hint in ('train',):
                    field = 'train_seconds'
                elif hint in ('history', 'predict', 'score'):
                    field = 'inference_seconds'
                else:
                    field = 'wall_seconds'
                _record(field, str(match), fv, depth)
                break
        for k, v in m.items():
            if isinstance(v, Mapping):
                _proc(v, depth + 1, path + (str(k),))
            elif isinstance(v, (list, tuple)):
                for item in v:
                    if isinstance(item, Mapping):
                        _proc(item, depth + 1, path + (str(k),))

    if isinstance(obj, Mapping):
        _proc(obj, 0, ())
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            if isinstance(item, Mapping):
                _proc(item, 0, ())
    return records


def _aggregate_cost_records(records: Mapping[str, Sequence[tuple[int, float, str, str | None]]]
                            ) -> tuple[dict[str, float], dict[str, str]]:
    values: dict[str, float] = {}
    units: dict[str, str] = {}
    for field, recs in records.items():
        if not recs:
            continue
        min_depth = min(r[0] for r in recs)
        chosen = [r for r in recs if r[0] == min_depth]
        vals = [r[1] for r in chosen]
        if field == 'peak_memory':
            values[field] = float(max(vals))
            units[field] = next((r[3] for r in chosen if r[3]), 'MB')
        else:
            values[field] = float(sum(vals))
    return values, units


def _aggregate_domain_meta(meta_values: Sequence[Mapping[str, float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for field in _ALL_COST_ALIASES:
        vals = [float(m[field]) for m in meta_values if m.get(field) is not None]
        if not vals:
            continue
        out[field] = max(vals) if field == 'peak_memory' else float(sum(vals))
    return out


def _stage_hint(stage: str) -> str:
    s = _norm_key(stage)
    if s in ('fit', 'fit_score', 'fit_score_fold') or 'fit' in s and 'score' not in s:
        return 'fit'
    if 'train' in s:
        return 'train'
    if 'history' in s:
        return 'history'
    if 'predict' in s or 'score' in s or 'infer' in s:
        return 'score'
    return s


def _ledger_costs_for_row(events: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    groups: dict[str, dict[tuple[Any, ...], list[float]]] = defaultdict(lambda: defaultdict(list))
    for ev in events:
        st = str(ev.get('status', '')).strip().lower()
        if st in ('failed', 'error', 'cancelled', 'skipped'):
            continue
        stage = str(ev.get('stage', ''))
        vals, _ = _aggregate_cost_records(_extract_cost_tree(
            ev, generic_seconds=True, hint=_stage_hint(stage)))
        if not vals:
            continue
        key = (stage, ev.get('fold'), ev.get('domain'), ev.get('task'), ev.get('event_id'))
        for f, v in vals.items():
            groups[f][key].append(float(v))
    out: dict[str, float] = {}
    for field, keymap in groups.items():
        stages_with_fold = {str(k[0]) for k in keymap if k[1] is not None}
        selected_vals: list[float] = []
        for key, vals in keymap.items():
            if key[1] is None and str(key[0]) in stages_with_fold:
                continue
            selected_vals.append(max(vals) if field == 'peak_memory' else float(sum(vals)))
        if not selected_vals:
            continue
        out[field] = max(selected_vals) if field == 'peak_memory' else float(sum(selected_vals))
    return out


def _task_costs_for_row(tasks: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    groups: dict[str, dict[tuple[Any, ...], list[float]]] = defaultdict(lambda: defaultdict(list))
    for t in tasks:
        st = str(t.get('status', '')).strip().lower()
        if st and st not in ('ok', 'complete', 'completed', 'done', 'success', 'partial'):
            continue
        name = str(t.get('_task_key') or '')
        if not any(name.startswith(x) for x in ('fit__', 'fit-score__', 'history__', 'predict__')):
            continue
        hint = _stage_hint(name.split('__')[0])
        vals, _ = _aggregate_cost_records(_extract_cost_tree(t, generic_seconds=True, hint=hint))
        if not vals:
            continue
        key = (name.split('__')[0], t.get('fold'), t.get('domain'))
        for f, v in vals.items():
            groups[f][key].append(float(v))
    out: dict[str, float] = {}
    for field, keymap in groups.items():
        vals = [max(vs) if field == 'peak_memory' else float(sum(vs)) for vs in keymap.values()]
        if vals:
            out[field] = max(vals) if field == 'peak_memory' else float(sum(vals))
    return out


def _load_row_cost_overrides(root: Path, warnings: list[str]) -> tuple[dict[str, dict[str, float]],
                                                                       dict[str, dict[str, float]]]:
    costs: dict[str, dict[str, float]] = {}
    bench: dict[str, dict[str, float]] = {}
    for path, bucket, label in (
        (root / 'reports' / 'costs_raw.json', costs, 'costs_raw'),
        (root / 'audit' / 'costs.json', costs, 'audit_costs'),
        (root / 'reports' / 'bench.json', bench, 'bench'),
        (root / 'bench' / 'bench.json', bench, 'bench'),
        (root / 'bench' / 'results.json', bench, 'bench'),
        (root / 'audit' / 'bench.json', bench, 'bench'),
    ):
        if not path.is_file():
            continue
        obj = _safe_read_json(path, warnings, root=root, label=label)
        if obj is None:
            continue
        entries: dict[str, Any] = {}
        if isinstance(obj, Mapping):
            if any(k in obj for k in ('rows', 'results', 'conditions')) and not (
                    set(str(k) for k in obj.keys()) & {'A111', 'A000'}):
                for key in ('rows', 'results', 'conditions'):
                    val = obj.get(key)
                    if isinstance(val, Mapping):
                        entries.update({str(k): v for k, v in val.items()})
                    elif isinstance(val, (list, tuple)):
                        for item in val:
                            if isinstance(item, Mapping):
                                rid = item.get('id', item.get('condition', item.get('row_id')))
                                if rid is not None:
                                    entries[str(rid)] = item
                    if entries:
                        break
            if not entries:
                if set(str(k) for k in obj.keys()) & {'A111', 'A000', 'R-base'} or any(
                        isinstance(v, Mapping) for v in obj.values()):
                    entries = {str(k): v for k, v in obj.items() if isinstance(v, Mapping)}
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                if isinstance(item, Mapping):
                    rid = item.get('id', item.get('condition', item.get('row_id')))
                    if rid is not None:
                        entries[str(rid)] = item
        for rid, ent in entries.items():
            vals, _ = _aggregate_cost_records(_extract_cost_tree(ent, generic_seconds=False))
            if vals:
                bucket[rid] = vals
    return costs, bench


def _planned_budget(cfg: Mapping[str, Any], row: Mapping[str, Any]) -> dict[str, Any]:
    rid = str(row['id'])
    compute = str(row.get('compute') or '')
    group = str(row.get('group') or '')
    base = 'plan §10.3 / configs/top100_ablation.json；计划预算不是实测结果'
    pairs: float | None = None
    hours: float | None = None
    if compute == 'cached':
        pairs = 0.0
        hours = 0.0
        if rid.startswith('K-local'):
            k = int(C.resolve_params(cfg, row).get('adapter_support', 100))
            theoretical = int(round(211300 * k / 100.0))
            budget = (
                f'P0 缓存复算：不新增模型前向（0 对）；P1 实测时 K-local 深度 {k} 的理论候选对为 '
                f'{theoretical}（计划注明 K-local30 = 63,390 vs 原 211,300）；实际耗时待 bench 实测'
            )
        elif rid.startswith('K-view'):
            k = int(C.resolve_params(cfg, row).get('view_support', 30))
            theoretical = int(round(4 * 211300 * k / 100.0))
            budget = (
                f'P0 缓存复算：不新增模型前向（0 对）；P1 实测时四视角深度 {k} 的理论配对数为 '
                f'{theoretical}；实际耗时待 bench 实测'
            )
        elif rid.startswith('K-mask') or rid.startswith('K-lock'):
            budget = (
                'P0 缓存复算：不新增模型前向（0 对）；K-mask/K-lock 计算量不变（原适配器 211,300 对）；'
                'P1 实测耗时待 bench'
            )
        elif rid == 'A111':
            budget = (
                'P0 缓存复算：不新增模型前向（0 对）；历史 joint_evidence 若不缓存则适配器 211,300 + '
                '四视角 253,560 = 464,860 对；P0 只读复用旧缓存，GPU 耗时未在 P0 实测'
            )
        else:
            budget = 'P0 缓存复算：不新增模型前向（0 对），只读复用 S/R 缓存；实测 GPU 耗时待后续计时阶段'
    elif compute == 'history_forward':
        if rid in ('H-plain-full', 'H-lora-full', 'H-delta-none', 'H-delta-last'):
            pairs = 0.0
            budget = 'H 复用已有 full 分数，或复用 none/last 的 plain+lora 分数；不新增前向（0 对）'
        else:
            pairs = 211300.0
            budget = ('H 历史前向：六行合计上限 4 × 211,300 = 845,200 对（none/last 各 plain+lora）；'
                      '单行按输入复用签名命中，计划上限 211,300 对；GPU 时间待实测')
        hours = None
    elif compute == 'adapter_refit':
        pairs = 211300.0
        hours = 13.51
        budget = ('五折 LoRA 训练+打分：按历史计划约 13.51 单卡任务小时/条件（train 14,161.0s + '
                  'score 34,461.9s），OOF 推理 211,300 对，训练组上限 67,616；实际需按折实测并核对正例/'
                  '样本顺序/组数/步数')
    elif compute == 'ranker_refit':
        budget = ('排序器重训：30 个 SetRank 拟合/条件 + 特征变化时至多 15 个 LightGBM 拟合/条件；'
                  '不需新的成对编码器前向预算，耗时待实测')
    elif compute == 'full_pipeline':
        budget = ('P 全流程：换池 150→100 后完整重算特征/训练/推理链；预算依赖 R 覆盖诊断与实测，'
                  '当前不给出估算结果')
    elif compute == 'coverage_only':
        budget = 'R 覆盖诊断：只统计候选池，不新增重排训练；耗时/缓存待 R 阶段实测'
    else:
        budget = f'未知 compute={compute!r}，无计划预算'
    return {
        'planned_budget': budget,
        'planned_scored_pairs': pairs,
        'planned_gpu_hours': hours,
        'budget_basis': base,
    }


def build_costs_table(root: Path, cfg: Mapping[str, Any], statuses: Any = None,
                      warnings: list[str] | None = None) -> list[dict[str, Any]]:
    """87 条条件成本账本：实测字段来自 OOF meta/ledger/成本文件；未测为 NA 并附计划预算。"""
    root = Path(root)
    warnings = warnings if warnings is not None else []
    if statuses is None:
        status_list = status_table(root, cfg)
    elif isinstance(statuses, Mapping):
        status_list = [dict(v) for v in statuses.values() if isinstance(v, Mapping)]
    else:
        status_list = [dict(s) for s in statuses if isinstance(s, Mapping)]
    status_by_id = {str(s.get('id')): s for s in status_list}
    tasks = _read_tasks(root, cfg)
    ledger_events = _read_ledger(root)
    ledger_by_row: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ev in ledger_events:
        rid = ev.get('row_id', ev.get('id', ev.get('condition')))
        if rid is not None:
            ledger_by_row[str(rid)].append(ev)
    row_costs, row_bench = _load_row_cost_overrides(root, warnings)

    out: list[dict[str, Any]] = []
    for row in C.all_rows(cfg):
        rid = str(row['id'])
        compute = str(row.get('compute') or '')
        group = str(row.get('group') or '')
        pool = row.get('pool') if row.get('pool') is not None else row.get('pool_source')
        st = status_by_id.get(rid, {})
        planned = _planned_budget(cfg, row)
        status = st.get('status')
        if status not in STATUS_VALUES:
            status = 'unrun'
        if compute == C.COVERAGE_COMPUTE:
            out.append({
                'id': rid, 'status': status, 'priority': row.get('priority'),
                'compute': compute, 'group': group, 'pool': pool,
                **{f: None for f in COST_FIELDS},
                'peak_memory_unit': None, 'fit_seconds': None, 'wall_seconds': None,
                'cache_misses': None,
                'missing': ';'.join(COST_FIELDS),
                **planned,
                'source': 'none',
                'note': f"unmeasured: R 覆盖诊断; pending_budget: {planned['planned_budget']}",
                'reason': f'coverage_only_not_measured(status={status})',
            })
            continue

        meta_values: list[dict[str, float]] = []
        meta_peak_unit = None
        meta_dir = root / 'oof' / rid
        if meta_dir.is_dir():
            for mp in sorted(meta_dir.glob('*.meta.json')):
                if _is_dev_relative(mp.name):
                    continue
                mobj = _safe_read_json(mp, warnings, root=root, label=f'oof_meta:{rid}/{mp.name}')
                if mobj is None:
                    continue
                vals, units = _aggregate_cost_records(_extract_cost_tree(
                    mobj, generic_seconds=False))
                if vals:
                    meta_values.append(vals)
                    if units.get('peak_memory'):
                        meta_peak_unit = units['peak_memory']
        meta_agg = _aggregate_domain_meta(meta_values)
        ledger_agg = _ledger_costs_for_row(ledger_by_row.get(rid, []))
        task_agg = _task_costs_for_row(tasks.get(rid, []))
        override_vals = row_costs.get(rid, {})
        bench_vals = row_bench.get(rid, {})

        sources_by_field = {
            'oof_meta': meta_agg,
            'costs_raw': override_vals,
            'bench': bench_vals,
            'ledger': ledger_agg,
            'task': task_agg,
        }
        merged: dict[str, float] = {}
        field_source: dict[str, str] = {}
        for bucket_name, bucket in sources_by_field.items():
            for f, v in bucket.items():
                if f in _ALL_COST_ALIASES and merged.get(f) is None and v is not None:
                    merged[f] = float(v)
                    field_source[f] = bucket_name
        if merged.get('gpu_hours') is None and merged.get('train_seconds') is not None \
                and merged.get('inference_seconds') is not None:
            merged['gpu_hours'] = (merged['train_seconds'] + merged['inference_seconds']) / 3600.0
            field_source['gpu_hours'] = 'derived_seconds'
        peak_unit = 'MB' if merged.get('peak_memory') is not None else None
        if peak_unit and meta_peak_unit:
            peak_unit = meta_peak_unit

        missing = [f for f in COST_FIELDS if merged.get(f) is None]
        source_str = ';'.join(f'{f}={field_source[f]}' for f in sorted(field_source)) or 'none'
        note = (f"missing={';'.join(missing) if missing else 'none'}; "
                f"pending_budget: {planned['planned_budget']}")
        if missing:
            if len(missing) == len(COST_FIELDS):
                if compute == 'cached':
                    reason = f'P0_cached_replay_not_benchmarked(status={status})'
                elif status == 'unrun':
                    reason = f'not_run(status={status})'
                else:
                    reason = f'costs_not_measured(status={status})'
            else:
                reason = f"partially_measured;missing={';'.join(missing)}"
        else:
            reason = ''
        out.append({
            'id': rid, 'status': status, 'priority': row.get('priority'),
            'compute': compute, 'group': group, 'pool': pool,
            **{f: merged.get(f) for f in COST_FIELDS},
            'peak_memory_unit': peak_unit,
            'fit_seconds': merged.get('fit_seconds'),
            'wall_seconds': merged.get('wall_seconds'),
            'cache_misses': merged.get('cache_misses'),
            'missing': ';'.join(missing),
            **planned,
            'source': source_str,
            'note': note,
            'reason': reason,
        })
    return out


# --------------------------------------------------------------------------- 锚点与案例

def verify_anchors_report(cfg: Mapping[str, Any],
                          completed_norm: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """把完成的五个旧锚点与配置参考值逐项比对（绝对误差 < 容差）。"""
    ablation = cfg.get('ablation') or {}
    expected = ablation.get('reference_anchors') or {}
    tol = float(ablation.get('anchor_tolerance', 1e-6))
    order = ['A111', 'A000', 'A101', 'A110', 'A011']
    for k in expected:
        if str(k) not in order:
            order.append(str(k))
    anchors: dict[str, Any] = {}
    for rid in order:
        exp = expected.get(rid)
        if not isinstance(exp, Mapping):
            continue
        summ = completed_norm.get(rid)
        obs = (summ.get('metrics') or {}) if isinstance(summ, Mapping) else {}
        metrics: dict[str, Any] = {}
        missing: list[str] = []
        mismatched: list[str] = []
        max_diff: float | None = None
        for metric in METRIC_KEYS:
            if metric not in exp:
                continue
            exp_v = _as_float(exp[metric])
            if exp_v is None:
                continue
            obs_v = _as_float(obs.get(metric))
            if obs_v is None:
                missing.append(metric)
                metrics[metric] = {'expected': exp_v, 'observed': None,
                                   'abs_diff': None, 'within_tolerance': None}
                continue
            diff = abs(obs_v - exp_v)
            within = diff <= tol
            if max_diff is None or diff > max_diff:
                max_diff = diff
            if not within:
                mismatched.append(metric)
            metrics[metric] = {'expected': exp_v, 'observed': obs_v,
                               'abs_diff': diff, 'within_tolerance': within}
        if mismatched:
            status = 'mismatch'
            verified: bool | None = False
        elif missing:
            status = 'not_completed'
            verified = None
        else:
            status = 'verified'
            verified = True
        anchors[rid] = {
            'id': rid,
            'expected': dict(exp),
            'observed': {m: metrics[m]['observed'] for m in metrics},
            'metrics': metrics,
            'expected_ndcg10': _as_float(exp.get('ndcg10')),
            'observed_ndcg10': _as_float(obs.get('ndcg10')),
            'abs_diff_ndcg10': (abs(_as_float(obs.get('ndcg10')) - _as_float(exp.get('ndcg10')))
                                if _as_float(obs.get('ndcg10')) is not None
                                and _as_float(exp.get('ndcg10')) is not None else None),
            'max_abs_diff': max_diff,
            'reference_type': exp.get('reference_type'),
            'metric': 'domain_macro_ndcg10',
            'tolerance': tol,
            'status': status,
            'verified': verified,
            'missing_metrics': missing,
            'mismatched_metrics': mismatched,
            'turns': _as_int(summ.get('turns')) if isinstance(summ, Mapping) else None,
        }
    verified_count = sum(1 for a in anchors.values() if a.get('verified') is True)
    completed_count = sum(1 for a in anchors.values() if a.get('observed_ndcg10') is not None)
    any_false = any(a.get('verified') is False for a in anchors.values())
    all_verified: bool | None = True if (anchors and verified_count == len(anchors)) else (
        False if any_false else None)
    return {
        'schema': 'top100-ablation-anchor-audit-v1',
        'metric': 'domain_macro_ndcg10',
        'tolerance': tol,
        'anchors': anchors,
        'all_verified': all_verified,
        'verified_count': verified_count,
        'completed_count': completed_count,
        'total': len(anchors),
        'missing': [rid for rid, a in anchors.items() if a.get('status') == 'not_completed'],
        'mismatched': [rid for rid, a in anchors.items() if a.get('status') == 'mismatch'],
    }


_CASE_TEXT_KEYS_FORBIDDEN = {
    'query', 'history', 'text', 'doc_text', 'span', 'span_text', 'answer', 'answers',
    'raw', 'prediction', 'predictions', 'scores', 'content', 'passage', 'document',
    'context', 'prompt', 'response', 'gold', 'labels', 'qrels',
}


def _extract_case_items(obj: Any) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if isinstance(obj, (list, tuple)):
        for x in obj:
            if isinstance(x, Mapping):
                items.append(dict(x))
        return items
    if isinstance(obj, Mapping):
        for key in ('all_selected', 'selected_cases'):
            val = obj.get(key)
            if isinstance(val, (list, tuple)):
                items = [dict(x) for x in val if isinstance(x, Mapping)]
                if items:
                    return items
        cats = obj.get('categories')
        if isinstance(cats, Mapping):
            for cat, val in cats.items():
                if isinstance(val, (list, tuple)):
                    for x in val:
                        if isinstance(x, Mapping):
                            ent = dict(x)
                            ent.setdefault('category', str(cat))
                            items.append(ent)
            if items:
                return items
        for key in ('cases', 'items', 'rows', 'results'):
            val = obj.get(key)
            if isinstance(val, (list, tuple)):
                for x in val:
                    if isinstance(x, Mapping):
                        items.append(dict(x))
                if items:
                    return items
            if isinstance(val, Mapping):
                for k, x in val.items():
                    if isinstance(x, Mapping):
                        ent = dict(x)
                        ent.setdefault('case_id', str(k))
                        items.append(ent)
                if items:
                    return items
        for key, group in (('improve', 'improve'), ('improved', 'improve'),
                           ('positive', 'improve'), ('decline', 'decline'),
                           ('degraded', 'decline'), ('negative', 'decline'),
                           ('median', 'median'), ('neutral', 'median')):
            val = obj.get(key)
            if isinstance(val, (list, tuple)):
                for x in val:
                    if isinstance(x, Mapping):
                        ent = dict(x)
                        ent.setdefault('kind', group)
                        items.append(ent)
        if items:
            return items
        if any(k in obj for k in ('domain', 'turn', 'kind', 'type', 'delta', 'case_id')):
            items.append(dict(obj))
    return items


def _normalize_case(item: Mapping[str, Any], group: str | None = None) -> dict[str, Any]:
    case_id = _first_present(item, ('case_id', 'id', 'key', 'name'))
    contrast = _first_present(item, ('contrast', 'pair', 'comparison', 'contrast_id',
                                     'row_id', 'method', 'condition', 'group'))
    kind = _first_present(item, ('kind', 'type', 'category', 'class', 'label', 'direction'))
    if kind is None and group is not None:
        kind = group
    domain = _first_present(item, ('domain', 'field'))
    conv = _first_present(item, ('conversation', 'conv', 'conversation_id', 'dialogue'))
    turn = _first_int(item, ('turn', 'turn_index', 'turn_id'))
    delta = _first_number(item, ('delta', 'ndcg10_delta', 'diff', 'effect'))
    ndcg_l = _first_number(item, ('ndcg_left', 'left_ndcg10', 'left_ndcg', 'ndcg10_left'))
    ndcg_r = _first_number(item, ('ndcg_right', 'right_ndcg10', 'right_ndcg', 'ndcg10_right'))
    ndcg = _first_number(item, ('ndcg10', 'ndcg', 'value'))
    note_raw = _first_present(item, ('summary_zh', 'note', 'summary', 'description', 'reason',
                                     'short', 'overview', 'conclusion'))
    note = str(note_raw) if isinstance(note_raw, str) else None
    if note is not None:
        note = note.strip()
        if len(note) > 320:
            note = note[:317] + '...'
    reviewed = _as_bool(_first_present(item, ('reviewed', 'manual_reviewed', 'checked')))
    fallback = _as_bool(_first_present(item, ('fallback', 'used_fallback', 'fallback_full')))
    out = {
        'case_id': str(case_id) if case_id is not None else None,
        'contrast': str(contrast) if contrast is not None else None,
        'kind': str(kind) if kind is not None else None,
        'domain': str(domain) if domain is not None else None,
        'conversation': str(conv) if conv is not None else None,
        'turn': turn,
        'delta': delta, 'ndcg_left': ndcg_l, 'ndcg_right': ndcg_r, 'ndcg10': ndcg,
        'note': note, 'reviewed': reviewed, 'fallback': fallback,
    }
    return out


def load_cases(root: Path, cfg: Mapping[str, Any], warnings: list[str] | None = None,
               max_items: int = 100) -> dict[str, Any]:
    root = Path(root)
    files: list[Path] = []
    for p in (root / 'audit' / 'cases.json', root / 'reports' / 'cases.json'):
        if p.is_file() and not _is_dev_relative(p.name):
            files.append(p)
    cdir = root / 'audit' / 'cases'
    if cdir.is_dir():
        for p in sorted(cdir.glob('*.json')):
            if not _is_dev_relative(p.name):
                files.append(p)
    adir = root / 'audit'
    if adir.is_dir():
        for p in sorted(adir.glob('cases_*.json')):
            if not _is_dev_relative(p.name) and p not in files:
                files.append(p)
    items: list[dict[str, Any]] = []
    seen_files: list[str] = []
    for p in files:
        try:
            if p.stat().st_size > 20 * 1024 * 1024:
                continue
        except Exception:
            continue
        obj = _safe_read_json(p, warnings, root=root, label='cases')
        if obj is None:
            continue
        seen_files.append(_display_path(p, root))
        left_id = obj.get('left_id') if isinstance(obj, Mapping) else None
        right_id = obj.get('right_id') if isinstance(obj, Mapping) else None
        for idx, item in enumerate(_extract_case_items(obj)):
            case = _normalize_case(item)
            if case.get('contrast') is None and left_id is not None and right_id is not None:
                case['contrast'] = f'{left_id}-{right_id}'
            if case.get('case_id') is None:
                parts = [
                    f'{left_id}__vs__{right_id}' if left_id is not None or right_id is not None else None,
                    case.get('contrast'), case.get('kind'), case.get('domain'),
                    case.get('conversation'), case.get('turn'), idx,
                ]
                case['case_id'] = ':'.join(str(x) for x in parts if x is not None)
            items.append(case)
    return {
        'present': bool(files),
        'files': seen_files,
        'count': len(items),
        'items': items[:max_items],
        'note': None if files else 'cases_not_found',
        'limits': '报告只保留可追溯索引与必要数值；原始文本、完整标注和逐轮预测保留在服务器 audit/。',
    }


# --------------------------------------------------------------------------- 图表

def _import_pyplot():
    try:
        # 项目约定不改旧 venv；新依赖安装在仓库内只读目录 .deps-ablation
        dep_dir = REPO / '.deps-ablation'
        if dep_dir.is_dir() and str(dep_dir) not in sys.path:
            sys.path.append(str(dep_dir))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt  # type: ignore
        return plt
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError('生成报告图需要 matplotlib（Agg 后端）；请安装 matplotlib 后重试') from exc


def _save_figure(fig: Any, plt: Any, out_dir: Path, name: str) -> tuple[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_pdf = out_dir / f'.{name}.tmp.{os.getpid()}.pdf'
    tmp_png = out_dir / f'.{name}.tmp.{os.getpid()}.png'
    try:
        fig.savefig(tmp_pdf, format='pdf', bbox_inches='tight')
        fig.savefig(tmp_png, format='png', dpi=200, bbox_inches='tight')
        pdf = out_dir / f'{name}.pdf'
        png = out_dir / f'{name}.png'
        os.replace(tmp_pdf, pdf)
        os.replace(tmp_png, png)
        return str(pdf), str(png)
    finally:
        for p in (tmp_pdf, tmp_png):
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass
        plt.close(fig)


def _fig_entry(name: str, status: str, reason: str | None = None,
               pdf: Path | None = None, png: Path | None = None,
               out_dir: Path | None = None) -> dict[str, Any]:
    entry: dict[str, Any] = {
        'name': name, 'status': status, 'reason': reason,
        'caption_zh': FIGURE_CAPTIONS_ZH.get(name, name),
        'png': None, 'pdf': None, 'png_rel': None, 'pdf_rel': None,
    }
    if pdf is not None and png is not None:
        entry['pdf'] = str(pdf)
        entry['png'] = str(png)
        entry['pdf_rel'] = f'figures/{Path(pdf).name}'
        entry['png_rel'] = f'figures/{Path(png).name}'
    return entry


def _context_pairs(text: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    if not isinstance(text, str):
        return out
    for part in text.split(';'):
        if '=' in part:
            k, v = part.split('=', 1)
            out[k.strip()] = v.strip()
    return out


def _find_shapley_ci(extras: Mapping[str, Any] | None,
                     interaction_rows: Sequence[Mapping[str, Any]]) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for r in interaction_rows:
        if isinstance(r, Mapping) and r.get('kind') == 'shapley' and str(r.get('key')) in ('D', 'T', 'E'):
            lo = _as_float(r.get('ci_low'))
            hi = _as_float(r.get('ci_high'))
            if lo is not None and hi is not None:
                out[str(r['key'])] = (lo, hi)
    if not isinstance(extras, Mapping) or not extras:
        return out

    def _parse(v: Any) -> tuple[float, float] | None:
        if isinstance(v, Mapping):
            lo = _as_float(_first_present(v, ('ci_low', 'low', 'lo', 'p025', 'q025', 'lower')))
            hi = _as_float(_first_present(v, ('ci_high', 'high', 'hi', 'p975', 'q975', 'upper')))
            if lo is not None and hi is not None:
                return lo, hi
            ci = _first_present(v, ('ci', 'ci95', 'interval', 'range'))
            if isinstance(ci, (list, tuple)) and len(ci) == 2:
                a, b = _as_float(ci[0]), _as_float(ci[1])
                if a is not None and b is not None:
                    return a, b
            for key in ('values', 'samples', 'draws', 'bootstrap'):
                arr = v.get(key)
                if isinstance(arr, (list, tuple)) and len(arr) > 2:
                    vals = [_as_float(x) for x in arr]
                    vals = [x for x in vals if x is not None]
                    if len(vals) > 2:
                        return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
            return None
        if isinstance(v, (list, tuple)):
            if len(v) == 2:
                a, b = _as_float(v[0]), _as_float(v[1])
                if a is not None and b is not None:
                    return a, b
            vals = [_as_float(x) for x in v]
            vals = [x for x in vals if x is not None]
            if len(vals) > 2:
                return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
        return None

    for key in ('shapley_ci', 'shapley_confidence', 'shapley_intervals',
                'bootstrap_shapley', 'shapley_bootstrap', 'shapley'):
        if key not in extras:
            continue
        val = extras[key]
        if isinstance(val, Mapping):
            for mod in ('D', 'T', 'E'):
                if mod in val and mod not in out:
                    parsed = _parse(val[mod])
                    if parsed is not None:
                        out[mod] = parsed
            if all(m in val for m in ('D', 'T', 'E')) and isinstance(val.get('D'), (list, tuple)):
                for mod in ('D', 'T', 'E'):
                    parsed = _parse(val.get(mod))
                    if parsed is not None and mod not in out:
                        out[mod] = parsed
        else:
            parsed = _parse(val)
            if parsed is not None:
                for mod in ('D', 'T', 'E'):
                    if mod not in out:
                        out[mod] = parsed
    return out


def generate_figures(cfg: Mapping[str, Any], out_dir: Path,
                     main_rows: Sequence[Mapping[str, Any]],
                     contrast_rows: Sequence[Mapping[str, Any]],
                     slice_rows: Sequence[Mapping[str, Any]],
                     cost_rows: Sequence[Mapping[str, Any]],
                     interaction_rows: Sequence[Mapping[str, Any]],
                     contrast_extras: Mapping[str, Any] | None = None
                     ) -> list[dict[str, Any]]:
    """生成全部图（PDF+PNG，dpi=200）；缺数据的图跳过并记录原因；缺 matplotlib 抛清晰错误。"""
    plt = _import_pyplot()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    main_by_id = {str(r['id']): r for r in main_rows if isinstance(r, Mapping) and r.get('id') is not None}
    contrast_by_id = {str(r['id']): r for r in contrast_rows
                      if isinstance(r, Mapping) and r.get('id') is not None}
    slice_by_key = {(str(r['id']), str(r['slice'])): r for r in slice_rows
                    if isinstance(r, Mapping) and r.get('id') is not None}
    cost_by_id = {str(r['id']): r for r in cost_rows if isinstance(r, Mapping) and r.get('id') is not None}
    figures: list[dict[str, Any]] = []
    palette = ['#3b6ea5', '#c46a3a', '#4c9a62', '#8a5aa8', '#b6a33a', '#6b6b6b']

    def _run(name: str, builder) -> None:
        try:
            reason = builder()
            if reason:
                figures.append(_fig_entry(name, 'skipped', reason))
                return
            # builder saved via closure and recorded paths in saved dict
            info = saved.get(name)
            if not info:
                figures.append(_fig_entry(name, 'skipped', 'builder_produced_no_figure'))
                return
            pdf, png = info
            figures.append(_fig_entry(name, 'generated', None, pdf, png, out_dir))
        except Exception as exc:  # noqa: BLE001
            try:
                plt.close('all')
            except Exception:
                pass
            figures.append(_fig_entry(name, 'skipped', f'{type(exc).__name__}: {exc}'))

    saved: dict[str, tuple[Path, Path]] = {}

    def _save(fig, name: str) -> None:
        pdf, png = _save_figure(fig, plt, out_dir, name)
        saved[name] = (Path(pdf), Path(png))

    # (a) 三项消融 + N-random 配对效应森林图
    def fig_a() -> str | None:
        ids = ['A101', 'A110', 'A011', 'N-random']
        items = []
        for rid in ids:
            c = contrast_by_id.get(rid)
            if not isinstance(c, Mapping):
                continue
            eff = _as_float(c.get('effect'))
            if eff is None:
                continue
            items.append({
                'label': f"{c.get('effect_left')} - {c.get('effect_right')} ({rid})",
                'effect': eff,
                'lo': _as_float(c.get('ci_low')),
                'hi': _as_float(c.get('ci_high')),
            })
        if not items:
            return 'no measured core contrasts (A101/A110/A011/N-random)'
        fig, ax = plt.subplots(figsize=(8.0, 4.4), layout='constrained')
        ys = list(range(len(items)))
        for i, it in enumerate(items):
            color = palette[i % len(palette)]
            if it['lo'] is not None and it['hi'] is not None:
                xerr = [[it['effect'] - it['lo']], [it['hi'] - it['effect']]]
                ax.errorbar(it['effect'], i, xerr=xerr, fmt='o', color=color,
                            capsize=4, markersize=6)
            else:
                ax.plot(it['effect'], i, 'o', color=color, markersize=6)
            ax.annotate(f"{it['effect']:+.6f}", (it['effect'], i),
                        textcoords='offset points', xytext=(6, 6), fontsize=8)
        ax.axvline(0.0, color='#888888', linestyle='--', linewidth=1)
        ax.set_yticks(ys)
        ax.set_yticklabels([it['label'] for it in items], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel('nDCG@10 difference (left - right)')
        ax.set_title('Train OOF paired differences (95% CI)')
        ax.grid(axis='x', alpha=0.25)
        _save(fig, 'fig_a_core_contrasts')
        return None

    # (b) 首轮 vs 追问切片
    def fig_b() -> str | None:
        pairs = [
            ('A111', 'A000', 'A111 - A000'),
            ('A111', 'A101', 'A111 - A101'),
            ('A111', 'N-random', 'A111 - N-random'),
            ('H-lora-full', 'H-lora-last', 'H-lora-full - H-lora-last'),
            ('A111', 'M-block', 'A111 - M-block'),
        ]
        sls = [('first_turn', 'First turn'), ('second_turn', 'Second turn'),
               ('third_plus', 'Third+ (follow-up)')]
        data: list[tuple[str, list[float | None]]] = []
        for left, right, lab in pairs:
            vals: list[float | None] = []
            for sl, _ in sls:
                le = slice_by_key.get((left, sl))
                re = slice_by_key.get((right, sl))
                lv = _as_float(le.get('ndcg10')) if isinstance(le, Mapping) else None
                rv = _as_float(re.get('ndcg10')) if isinstance(re, Mapping) else None
                vals.append((lv - rv) if (lv is not None and rv is not None) else None)
            if any(v is not None for v in vals):
                data.append((lab, vals))
        if not data:
            return 'no slice deltas for core contrasts'
        fig, ax = plt.subplots(figsize=(9.0, 4.6), layout='constrained')
        x = np.arange(len(data), dtype=float)
        width = 0.25
        for j, (sl, lab) in enumerate(sls):
            vals = [d[1][j] for d in data]
            xs = [x[i] + (j - 1) * width for i, v in enumerate(vals) if v is not None]
            ys = [v for v in vals if v is not None]
            ax.bar(xs, ys, width=width, label=lab, color=palette[j % len(palette)])
        ax.axhline(0.0, color='#888888', linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels([d[0] for d in data], rotation=15, ha='right', fontsize=8)
        ax.set_ylabel('nDCG@10 difference (left - right)')
        ax.set_title('Slice deltas by turn position (Train OOF)')
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.25)
        _save(fig, 'fig_slice_first_vs_followup')
        return None

    # (c) 质量 vs 实测成本
    def fig_c() -> str | None:
        # Never compare timings of CPU refits to GPU forward passes.
        # Only compare history variants within a single model family.
        chosen = 'inference_seconds'
        points = []
        for kind in ('lora', 'plain'):
            pts = []
            for variant in ('none', 'last'):
                rid = f'H-{kind}-{variant}'
                r = main_by_id.get(rid, {})
                y = _as_float(r.get('ndcg10'))
                x = _as_float(r.get(chosen))
                if y is not None and x is not None and x > 0:
                    pts.append((rid, x, y))
            if len(pts) == 2:
                points = pts
                break
        if not points:
            return 'no comparable paired history timings'
        fig, ax = plt.subplots(figsize=(7.8, 5.0), layout='constrained')
        xs = [p[1] for p in points]
        ys = [p[2] for p in points]
        ax.scatter(xs, ys, color=palette[0], s=28, alpha=0.85)
        for rid, x, y in points:
            ax.annotate(rid, (x, y), textcoords='offset points', xytext=(4, 3), fontsize=7)
        ax.set_xlabel(chosen)
        ax.set_ylabel('nDCG@10 (Train OOF macro)')
        ax.set_title('History variants with measured scoring time')
        ax.grid(alpha=0.25)
        _save(fig, 'fig_quality_vs_cost')
        return None

    # (d) W 权重三点曲线与截断/绝对分变体
    def fig_d() -> str | None:
        specs = [
            ('D weight (wD)', [(0.25, 'W-Dlow'), (0.5, 'A111'), (0.75, 'W-Dhigh')], 'wD'),
            ('T weight (wT)', [(0.1, 'W-Tlow'), (0.2, 'A111'), (0.3, 'W-Thigh')], 'wT'),
            ('E weight (wE)', [(0.075, 'W-Elow'), (0.15, 'A111'), (0.225, 'W-Ehigh')], 'wE'),
        ]
        variants = [('W-freeT', 'T clip off'), ('W-absT', 'T abs'), ('W-freeE', 'E clip off'),
                    ('W-absE', 'E abs')]
        any_data = False
        for _, pts, _ in specs:
            if any(rid != 'A111' and _as_float(main_by_id.get(rid, {}).get('ndcg10')) is not None
                   for _, rid in pts):
                any_data = True
        if any(_as_float(main_by_id.get(rid, {}).get('ndcg10')) is not None for rid, _ in variants):
            any_data = True
        if not any_data:
            return 'no measured W weight/variant rows beyond A111 reference'
        fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.8), layout='constrained')
        for ax, (title, pts, var) in zip(axes.flat[:3], specs):
            avail = [(x, _as_float(main_by_id.get(rid, {}).get('ndcg10')), rid)
                     for x, rid in pts]
            avail = [p for p in avail if p[1] is not None]
            if avail:
                avail.sort(key=lambda p: p[0])
                ax.plot([p[0] for p in avail], [p[1] for p in avail], marker='o',
                        color=palette[0])
                for x, y, rid in avail:
                    ax.annotate(rid, (x, y), textcoords='offset points', xytext=(4, 5), fontsize=7)
            else:
                ax.text(0.5, 0.5, 'not completed', transform=ax.transAxes, ha='center')
            ax.set_title(title)
            ax.set_xlabel(var)
            ax.set_ylabel('nDCG@10')
            ax.grid(alpha=0.25)
        ax = axes.flat[3]
        av = [(rid, _as_float(main_by_id.get(rid, {}).get('ndcg10')), lab)
              for rid, lab in variants]
        av = [p for p in av if p[1] is not None]
        if av:
            ax.bar([p[2] for p in av], [p[1] for p in av], color=palette[1])
            for i, (rid, y, lab) in enumerate(av):
                ax.annotate(f'{rid}\n{y:.6f}', (i, y), ha='center', va='bottom', fontsize=7)
        else:
            ax.text(0.5, 0.5, 'variants not completed', transform=ax.transAxes, ha='center')
        ax.set_title('Clip / abs variants')
        ax.set_ylabel('nDCG@10')
        ax.tick_params(axis='x', labelsize=8)
        ax.grid(axis='y', alpha=0.25)
        _save(fig, 'fig_w_weight_curves')
        return None

    # (e) A Shapley 贡献
    def fig_e() -> str | None:
        vals: dict[str, float] = {}
        for r in interaction_rows:
            if isinstance(r, Mapping) and r.get('kind') == 'shapley' and r.get('status') == 'complete':
                v = _as_float(r.get('value'))
                if v is not None and str(r.get('key')) in ('D', 'T', 'E'):
                    vals[str(r['key'])] = v
        if not all(m in vals for m in ('D', 'T', 'E')):
            return 'A eight combinations incomplete; Shapley not computed'
        ci = _find_shapley_ci(contrast_extras, interaction_rows)
        mods = ['D', 'T', 'E']
        y = [vals[m] for m in mods]
        fig, ax = plt.subplots(figsize=(6.8, 4.4), layout='constrained')
        x = np.arange(len(mods))
        if all(m in ci for m in mods):
            yerr = [[vals[m] - ci[m][0] for m in mods], [ci[m][1] - vals[m] for m in mods]]
            ax.bar(x, y, color=palette[:3], yerr=yerr, capsize=5)
        else:
            ax.bar(x, y, color=palette[:3])
            ax.text(0.99, 0.98, '95% CI not reported', transform=ax.transAxes,
                    ha='right', va='top', fontsize=8, color='#666666')
        for i, v in enumerate(y):
            ax.annotate(f'{v:+.6f}', (i, v), ha='center',
                        va='bottom' if v >= 0 else 'top', fontsize=8)
        ax.axhline(0.0, color='#888888', linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(['D (discount)', 'T (adapter)', 'E (views)'])
        ax.set_ylabel('Shapley contribution to nDCG@10')
        ax.set_title('A 2^3 Shapley decomposition (Train OOF)')
        ax.grid(axis='y', alpha=0.25)
        _save(fig, 'fig_a_shapley')
        return None

    # (f) V / VN 视角集合
    def fig_f() -> str | None:
        v_remove: dict[str, float] = {}
        vn_remove: dict[str, float] = {}
        single: list[tuple[str, float]] = []
        for r in interaction_rows:
            if not isinstance(r, Mapping) or r.get('status') != 'complete':
                continue
            if r.get('kind') not in ('view_subset', 'vn_subset'):
                continue
            eff = _as_float(r.get('effect'))
            if eff is None:
                continue
            ctx = _context_pairs(r.get('context'))
            removed = [x for x in ctx.get('removed', '').split(',') if x]
            kept = [x for x in ctx.get('kept', '').split(',') if x]
            if len(kept) == 3 and len(removed) == 1:
                if r.get('kind') == 'view_subset':
                    v_remove[removed[0]] = eff
                else:
                    vn_remove[removed[0]] = eff
            elif len(kept) == 1 and r.get('kind') == 'view_subset':
                single.append((kept[0], eff))
        if not v_remove and not single and not vn_remove:
            return 'no measured V/VN subset contrasts'
        fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.4), layout='constrained')
        ax = axes[0]
        views = [k for k in VIEW_KEYS if k in v_remove or k in vn_remove]
        if views:
            x = np.arange(len(views))
            width = 0.36
            if v_remove:
                ax.bar(x - width / 2, [v_remove.get(v, np.nan) for v in views], width,
                       label='V (denom 4)', color=palette[0])
            if vn_remove:
                ax.bar(x + width / 2, [vn_remove.get(v, np.nan) for v in views], width,
                       label='VN (denom 3)', color=palette[1])
            ax.set_xticks(x)
            ax.set_xticklabels([f'remove {v}' for v in views])
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, 'remove contrasts not completed', transform=ax.transAxes, ha='center')
        ax.axhline(0.0, color='#888888', linewidth=1)
        ax.set_title('Remove one view: A111 - condition')
        ax.set_ylabel('nDCG@10 difference')
        ax.grid(axis='y', alpha=0.25)
        ax = axes[1]
        if single:
            single.sort(key=lambda p: VIEW_KEYS.index(p[0]) if p[0] in VIEW_KEYS else 99)
            ax.bar([p[0] for p in single], [p[1] for p in single], color=palette[2])
        else:
            ax.text(0.5, 0.5, 'single-view additivity not completed',
                    transform=ax.transAxes, ha='center')
        ax.axhline(0.0, color='#888888', linewidth=1)
        ax.set_title('Single view added on A110: V-X - A110')
        ax.set_xlabel('kept view')
        ax.set_ylabel('nDCG@10 difference')
        ax.grid(axis='y', alpha=0.25)
        _save(fig, 'fig_v_view_subsets')
        return None

    # (g) K 深度/前缀曲线
    def fig_g() -> str | None:
        series: dict[str, list[tuple[float, float, str]]] = {
            'K-local (Z_k t,p)': [], 'K-mask (support k)': [],
            'K-lock (movable prefix k)': [], 'K-view (view depth k)': [],
        }
        for r in C.ranking_rows(cfg):
            rid = str(r['id'])
            if not rid.startswith('K-'):
                continue
            nd = _as_float(main_by_id.get(rid, {}).get('ndcg10'))
            if nd is None:
                continue
            params = C.resolve_params(cfg, r)
            if rid.startswith('K-local'):
                series['K-local (Z_k t,p)'].append(
                    (float(params['adapter_support']), nd, rid))
            elif rid.startswith('K-mask'):
                series['K-mask (support k)'].append(
                    (float(params['adapter_support']), nd, rid))
            elif rid.startswith('K-lock'):
                series['K-lock (movable prefix k)'].append(
                    (float(params['movable_prefix']), nd, rid))
            elif rid.startswith('K-view'):
                series['K-view (view depth k)'].append(
                    (float(params['view_support']), nd, rid))
        if not any(series.values()):
            return 'no measured K rows'
        a111 = _as_float(main_by_id.get('A111', {}).get('ndcg10'))
        fig, ax = plt.subplots(figsize=(7.8, 4.8), layout='constrained')
        for i, (lab, pts) in enumerate(series.items()):
            pts_sorted = sorted(pts, key=lambda p: p[0])
            if pts_sorted:
                ax.plot([p[0] for p in pts_sorted], [p[1] for p in pts_sorted],
                        marker='o', label=lab, color=palette[i % len(palette)])
        if a111 is not None:
            ax.axhline(a111, color='#888888', linestyle='--', linewidth=1, label='A111')
        ax.set_xlabel('k (depth / movable prefix)')
        ax.set_ylabel('nDCG@10')
        ax.set_title('K depth and movable-prefix curves (Train OOF)')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
        _save(fig, 'fig_k_depth_curves')
        return None

    # (h) H 历史敏感性
    def fig_h() -> str | None:
        groups = {
            'plain (frozen LightOn)': [('H-plain-full', 'full'), ('H-plain-none', 'none'),
                                       ('H-plain-last', 'last')],
            'lora (OOF adapter)': [('H-lora-full', 'full'), ('H-lora-none', 'none'),
                                   ('H-lora-last', 'last')],
        }
        avail: dict[str, dict[str, float]] = {}
        for gname, items in groups.items():
            d: dict[str, float] = {}
            for rid, var in items:
                y = _as_float(main_by_id.get(rid, {}).get('ndcg10'))
                if y is not None:
                    d[var] = y
            if d:
                avail[gname] = d
        delta_pts = []
        for rid, lab in (('H-delta-none', 'H-delta-none'), ('H-delta-last', 'H-delta-last')):
            c = contrast_by_id.get(rid)
            eff = _as_float(c.get('effect')) if isinstance(c, Mapping) else None
            if eff is not None:
                delta_pts.append((lab, eff))
        if not avail and not delta_pts:
            return 'no measured H rows or H-delta contrasts'
        fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.4), layout='constrained')
        ax = axes[0]
        order = ['none', 'last', 'full']
        for i, (gname, d) in enumerate(avail.items()):
            xs = [order.index(k) for k in order if k in d]
            ys = [d[k] for k in order if k in d]
            ax.plot(xs, ys, marker='o', label=gname, color=palette[i % len(palette)])
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order)
        ax.set_title('H single-model history variants')
        ax.set_xlabel('visible history')
        ax.set_ylabel('nDCG@10')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
        ax = axes[1]
        if delta_pts:
            ax.bar([p[0] for p in delta_pts], [p[1] for p in delta_pts], color=palette[1])
            for i, (lab, v) in enumerate(delta_pts):
                ax.annotate(f'{v:+.6f}', (i, v), ha='center',
                            va='bottom' if v >= 0 else 'top', fontsize=8)
        else:
            ax.text(0.5, 0.5, 'H-delta not completed', transform=ax.transAxes, ha='center')
        ax.axhline(0.0, color='#888888', linewidth=1)
        ax.set_title('A111 minus history variant (descriptive)')
        ax.set_ylabel('nDCG@10 difference')
        ax.grid(axis='y', alpha=0.25)
        _save(fig, 'fig_h_history_sensitivity')
        return None

    # (i) N 采样策略
    def fig_i() -> str | None:
        items = []
        for r in C.ranking_rows(cfg):
            if str(r.get('group')) != 'N':
                continue
            rid = str(r['id'])
            c = contrast_by_id.get(rid)
            if not isinstance(c, Mapping):
                continue
            eff = _as_float(c.get('effect'))
            if eff is None:
                continue
            items.append({
                'label': rid, 'effect': eff,
                'lo': _as_float(c.get('ci_low')), 'hi': _as_float(c.get('ci_high')),
            })
        if not items:
            return 'no measured N sampling contrasts'
        fig, ax = plt.subplots(figsize=(8.0, 4.4), layout='constrained')
        for i, it in enumerate(items):
            color = palette[i % len(palette)]
            if it['lo'] is not None and it['hi'] is not None:
                ax.errorbar(it['effect'], i, xerr=[[it['effect'] - it['lo']],
                                                  [it['hi'] - it['effect']]],
                            fmt='o', color=color, capsize=4)
            else:
                ax.plot(it['effect'], i, 'o', color=color)
            ax.annotate(f"{it['effect']:+.6f}", (it['effect'], i),
                        textcoords='offset points', xytext=(6, 5), fontsize=8)
        ax.axvline(0.0, color='#888888', linestyle='--', linewidth=1)
        ax.set_yticks(range(len(items)))
        ax.set_yticklabels([it['label'] for it in items], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel('nDCG@10 difference: A111 - condition')
        ax.set_title('N negative-sampling policies (Train OOF, 95% CI when available)')
        ax.grid(axis='x', alpha=0.25)
        _save(fig, 'fig_n_sampling_policies')
        return None

    # 补充：S 重复种子
    def fig_s() -> str | None:
        items = []
        for rid in ('S-random43', 'S-random44', 'S-hard43', 'S-hard44'):
            c = contrast_by_id.get(rid)
            if not isinstance(c, Mapping):
                continue
            eff = _as_float(c.get('effect'))
            if eff is None:
                continue
            items.append({'label': f"{c.get('effect_left')} - {c.get('effect_right')}",
                          'effect': eff,
                          'lo': _as_float(c.get('ci_low')), 'hi': _as_float(c.get('ci_high'))})
        if not items:
            return 'no measured S seed-repeat contrasts'
        fig, ax = plt.subplots(figsize=(8.0, 3.6), layout='constrained')
        for i, it in enumerate(items):
            color = palette[i % len(palette)]
            if it['lo'] is not None and it['hi'] is not None:
                ax.errorbar(it['effect'], i, xerr=[[it['effect'] - it['lo']],
                                                  [it['hi'] - it['effect']]],
                            fmt='o', color=color, capsize=4)
            else:
                ax.plot(it['effect'], i, 'o', color=color)
            ax.annotate(f"{it['effect']:+.6f}", (it['effect'], i),
                        textcoords='offset points', xytext=(6, 5), fontsize=8)
        ax.axvline(0.0, color='#888888', linestyle='--', linewidth=1)
        ax.set_yticks(range(len(items)))
        ax.set_yticklabels([it['label'] for it in items], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel('nDCG@10 difference (left - right)')
        ax.set_title('S seed-repeat contrasts (Train OOF)')
        ax.grid(axis='x', alpha=0.25)
        _save(fig, 'fig_s_seed_repeats')
        return None

    for name, builder in (
        ('fig_a_core_contrasts', fig_a),
        ('fig_slice_first_vs_followup', fig_b),
        ('fig_quality_vs_cost', fig_c),
        ('fig_w_weight_curves', fig_d),
        ('fig_a_shapley', fig_e),
        ('fig_v_view_subsets', fig_f),
        ('fig_k_depth_curves', fig_g),
        ('fig_h_history_sensitivity', fig_h),
        ('fig_n_sampling_policies', fig_i),
        ('fig_s_seed_repeats', fig_s),
    ):
        _run(name, builder)
    return figures


# --------------------------------------------------------------------------- 身份、摘要与审计文件

def _safe_config_shas(cfg: Mapping[str, Any], warnings: list[str]) -> tuple[str | None, str | None]:
    raw = canon = None
    try:
        raw = C.config_raw_sha(cfg=cfg)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f'config_raw_sha 失败: {type(exc).__name__}: {exc}')
    try:
        canon = C.config_canonical_sha(cfg)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f'config_canonical_sha 失败: {type(exc).__name__}: {exc}')
    return raw, canon


def _scan_run_git_sha(root: Path) -> tuple[str | None, str | None]:
    for pat in ('oof/*/row_meta.json', 'oof/*/*.meta.json'):
        for p in sorted(root.glob(pat)):
            obj = _safe_read_json(p, None, root=root)
            if isinstance(obj, Mapping):
                val = obj.get('code_sha') or obj.get('git_sha')
                if val:
                    return str(val), _display_path(p, root)
    return None, None


def _matrix_identity(cfg: Mapping[str, Any]) -> dict[str, Any]:
    ms = cfg.get('matrix_source') or {}
    rel = ms.get('path')
    recorded = ms.get('sha256')
    p = (REPO / str(rel)) if rel else None
    present = bool(p and p.is_file())
    actual = None
    matched = None
    if present:
        try:
            actual = sha256_file(p)
            matched = bool(recorded == actual)
        except Exception:  # noqa: BLE001
            actual = None
            matched = False
    return {
        'path': str(rel) if rel else None,
        'abs_path': str(p) if p else None,
        'recorded_sha256': recorded,
        'actual_sha256': actual,
        'present': present,
        'matched': matched,
    }


def _source_identity(root: Path, cfg: Mapping[str, Any], warnings: list[str]) -> dict[str, Any]:
    src = cfg.get('source') or {}
    s_info = dict(src.get('S') or {})
    r_info = dict(src.get('R') or {})
    out: dict[str, Any] = {
        'dataset_revision': src.get('dataset_revision') or cfg.get('data_revision'),
        'S': s_info,
        'R': r_info,
        'folds_sha256': (s_info.get('folds_sha256') or r_info.get('folds_sha256')),
    }
    checks = _safe_read_json(root / 'checks' / 'sources.json', warnings, root=root,
                             label='checks/sources')
    if isinstance(checks, Mapping):
        seal = checks.get('historical_train_seal') if isinstance(
            checks.get('historical_train_seal'), Mapping) else {}
        out['checks'] = {
            'present': True,
            'checked_utc': checks.get('checked_utc'),
            'S_root': checks.get('S_root'),
            'R_root': checks.get('R_root'),
            'fold_isolation': checks.get('fold_isolation'),
            'historical_train_seal': {
                'seal_path': seal.get('seal_path'),
                'seal_sha256': seal.get('seal_sha256'),
                'files_checked': seal.get('files_checked'),
                'total_trec_records': seal.get('total_trec_records'),
                'historical_git_sha': seal.get('historical_git_sha'),
                'config_sha': seal.get('config_sha'),
                'verified_without_current_head_binding': seal.get('verified_without_current_head_binding'),
                'checked_utc': seal.get('checked_utc'),
            },
            'caches': checks.get('caches'),
            'train_turns': checks.get('train_turns'),
            'train_conversations': checks.get('train_conversations'),
            'n_folds': checks.get('n_folds'),
        }
        out['historical_seal_verified'] = bool(
            seal.get('verified_without_current_head_binding') is True
            and seal.get('files_checked') is not None)
    else:
        out['checks'] = {'present': False}
        out['historical_seal_verified'] = None
    cfg_check = _safe_read_json(root / 'checks' / 'config.json', warnings, root=root,
                                label='checks/config')
    if isinstance(cfg_check, Mapping):
        out['config_check'] = {
            'present': True,
            'matrix': cfg_check.get('matrix'),
            'ranking_rows': cfg_check.get('ranking_rows'),
            'coverage_rows': cfg_check.get('coverage_rows'),
            'priority_counts': cfg_check.get('priority_counts'),
            'compute_counts': cfg_check.get('compute_counts'),
            'validated_utc': cfg_check.get('validated_utc'),
        }
    else:
        out['config_check'] = {'present': False}
    return out


def _run_identities(root: Path, cfg: Mapping[str, Any], warnings: list[str]) -> dict[str, Any]:
    manifest = _safe_read_json(root / 'manifest.json', warnings, root=root, label='manifest')
    manifest = manifest if isinstance(manifest, Mapping) else {}
    manifest_git = manifest.get('git') if isinstance(manifest.get('git'), Mapping) else {}
    run_git = (manifest.get('git_sha') or manifest.get('code_sha') or manifest.get('commit')
               or manifest_git.get('sha'))
    run_git_source = 'manifest' if run_git else None
    if run_git is None:
        run_git, meta_path = _scan_run_git_sha(root)
        if run_git is not None:
            run_git_source = f'row_meta:{meta_path}'
    workspace_git = C.code_sha()
    cfg_raw, cfg_canon = _safe_config_shas(cfg, warnings)
    manifest_raw = manifest.get('config_raw_sha256')
    manifest_canon = manifest.get('config_canonical_sha256') or manifest.get('config_sha')
    if manifest_raw is None and isinstance(manifest.get('config'), Mapping):
        manifest_raw = manifest['config'].get('raw_sha256')
    if manifest_canon is None and isinstance(manifest.get('config'), Mapping):
        manifest_canon = manifest['config'].get('canonical_sha256')
    config_sha = manifest_canon or cfg_canon
    config_raw = manifest_raw or cfg_raw
    config_path = cfg.get('_config_path') or (cfg.get('matrix_source') or {}).get('config') or str(C.DEFAULT_CONFIG)
    out = {
        'run_git_sha': str(run_git) if run_git is not None else None,
        'run_git_sha_source': run_git_source,
        'workspace_git_sha': workspace_git,
        'git_sha': str(run_git) if run_git is not None else workspace_git,
        'git_sha_source': run_git_source or ('workspace' if workspace_git else None),
        'config_path': _display_path(config_path) if config_path else None,
        'config_raw_sha256': config_raw,
        'config_canonical_sha256': cfg_canon,
        'config_sha': config_sha,
        'manifest': {
            'present': bool(manifest),
            'schema': manifest.get('schema'),
            'created_utc': manifest.get('created_utc') or manifest.get('started_utc'),
            'root': manifest.get('root'),
            'source_audit_sha256': manifest.get('source_audit_sha256'),
            'config_raw_sha256': manifest_raw,
            'config_canonical_sha256': manifest_canon,
        },
        'matrix': _matrix_identity(cfg),
        'source': _source_identity(root, cfg, warnings),
    }
    return out


def _list_review_files(root: Path, subdirs: Sequence[str] = ('audit', 'checks')) -> list[str]:
    out: list[str] = []
    for sub in subdirs:
        d = root / sub
        if not d.is_dir():
            continue
        for p in sorted(d.rglob('*')):
            if not p.is_file():
                continue
            try:
                rel = p.resolve().relative_to(root.resolve())
            except Exception:
                continue
            if _is_dev_relative(rel):
                continue
            try:
                size = p.stat().st_size
            except Exception:
                size = 0
            out.append(f'{rel} ({size} bytes)')
            if len(out) >= 240:
                return out
    return out


def _table_ref(path: Path, root: Path, rows: int | None = None,
               columns: Sequence[str] | None = None) -> dict[str, Any]:
    ref: dict[str, Any] = {
        'path': _display_path(path, root),
        'abs_path': str(Path(path).resolve()),
        'exists': Path(path).is_file(),
    }
    if rows is not None:
        ref['rows'] = int(rows)
    if columns is not None:
        ref['columns'] = list(columns)
    return ref


def _build_summary(cfg: Mapping[str, Any], root: Path, out_dir: Path,
                   table_paths: Mapping[str, Path], statuses: Sequence[Mapping[str, Any]],
                   main_rows: Sequence[Mapping[str, Any]],
                   contrast_rows: Sequence[Mapping[str, Any]],
                   coverage_rows: Sequence[Mapping[str, Any]],
                   cost_rows: Sequence[Mapping[str, Any]],
                   anchors: Mapping[str, Any], figures: Sequence[Mapping[str, Any]],
                   cases: Mapping[str, Any], identities: Mapping[str, Any],
                   warnings: Sequence[str], audit_files: Sequence[str]) -> dict[str, Any]:
    row_by_id = {str(s['id']): s for s in statuses}
    status_counts = {k: 0 for k in STATUS_VALUES}
    for s in statuses:
        st = str(s.get('status'))
        status_counts[st] = status_counts.get(st, 0) + 1
    by_priority = Counter(str(s.get('priority')) for s in statuses)
    by_compute = Counter(str(s.get('compute')) for s in statuses)
    alpha = float((cfg.get('statistics') or {}).get('alpha', 0.05))
    families = []
    fam_members = (cfg.get('statistics') or {}).get('family_members_by_row') or {}
    for order, family in enumerate(FAMILY_ORDER):
        fam_rows = [r for r in contrast_rows if str(r.get('family')) == family]
        measured = [r for r in fam_rows if r.get('status') == 'complete']
        sig = [r.get('id') for r in measured
               if _as_float(r.get('p_holm')) is not None
               and float(r['p_holm']) < alpha and _as_float(r.get('effect')) is not None]
        neg = [r.get('id') for r in measured
               if _as_float(r.get('effect')) is not None and float(r['effect']) < 0]
        non_sig = [r.get('id') for r in measured
                   if _as_float(r.get('p_holm')) is None or float(r['p_holm']) >= alpha]
        families.append({
            'name': family, 'order': order,
            'members': list(fam_members.get(family, [])),
            'expected_size': int(C.FAMILY_SIZES.get(family, len(fam_rows))),
            'size': len(fam_rows),
            'completed': len(measured),
            'not_completed': [r.get('id') for r in fam_rows if r.get('status') != 'complete'],
            'holm_alpha': alpha,
            'significant_holm': sig,
            'negative_effects': neg,
            'non_significant_or_placeholder': non_sig,
            'results': [{
                'id': r.get('id'), 'order': r.get('order'),
                'effect_left': r.get('effect_left'), 'effect_right': r.get('effect_right'),
                'left_ndcg10': r.get('left_ndcg10'), 'right_ndcg10': r.get('right_ndcg10'),
                'effect': r.get('effect'), 'ci_low': r.get('ci_low'), 'ci_high': r.get('ci_high'),
                'p_raw': r.get('p_raw'), 'p_holm': r.get('p_holm'),
                'wins_fold': r.get('wins_fold'), 'wins_domain': r.get('wins_domain'),
                'status': r.get('status'),
            } for r in fam_rows],
        })
    ranking_rows = C.ranking_rows(cfg)
    ranking_ids = [str(r['id']) for r in ranking_rows]
    cov_ids = [str(r['id']) for r in C.coverage_rows(cfg)]
    completed_ranking = [rid for rid in ranking_ids
                         if row_by_id.get(rid, {}).get('status') in (
                             'complete', 'passed_audit', 'equivalent_no_change')]
    not_completed_rows = [rid for rid in ranking_ids if rid not in set(completed_ranking)]
    measured_contrasts = [r for r in contrast_rows if r.get('status') == 'complete']
    negative_results = [{
        'id': r.get('id'), 'family': r.get('family'),
        'effect_left': r.get('effect_left'), 'effect_right': r.get('effect_right'),
        'effect': r.get('effect'), 'ci_low': r.get('ci_low'), 'ci_high': r.get('ci_high'),
        'p_raw': r.get('p_raw'), 'p_holm': r.get('p_holm'),
        'wins_fold': r.get('wins_fold'), 'wins_domain': r.get('wins_domain'),
    } for r in measured_contrasts if _as_float(r.get('effect')) is not None
        and float(r['effect']) < 0]
    coverage_status = {str(r['id']): r.get('status') for r in coverage_rows}
    coverage_missing = [rid for rid, st in coverage_status.items() if st == 'missing']
    cost_missing_all = [str(r['id']) for r in cost_rows if not r.get('missing') == '']
    cost_unmeasured = [str(r['id']) for r in cost_rows
                       if str(r.get('missing') or '').split(';') and
                       all(_as_float(r.get(f)) is None for f in COST_FIELDS)]
    fig_skips = [{'name': f.get('name'), 'reason': f.get('reason')}
                 for f in figures if f.get('status') != 'generated']
    unverified: list[str] = []
    if anchors.get('mismatched'):
        unverified.append(f"锚点不一致: {', '.join(anchors['mismatched'])}")
    if anchors.get('missing'):
        unverified.append(f"锚点未完成: {', '.join(anchors['missing'])}")
    src = identities.get('source') or {}
    if not (src.get('checks') or {}).get('present'):
        unverified.append('未找到 checks/sources.json：只读来源与旧封存未由本次运行核验')
    elif not src.get('historical_seal_verified'):
        unverified.append('checks/sources.json 未确认旧 Train seal 校验通过')
    if coverage_missing:
        unverified.append(f"覆盖诊断缺失: {', '.join(coverage_missing)}")
    if not cases.get('present'):
        unverified.append('案例产物未找到（extract_cases 未完成或未落盘）')
    if fig_skips:
        unverified.append(f"未绘制图 {len(fig_skips)} 张（数据不足，见 figures）")
    if warnings:
        unverified.append(f"加载/解析警告 {len(dict.fromkeys(warnings))} 条")
    if identities.get('git_sha') is None:
        unverified.append('运行 Git SHA 不可用')
    if identities.get('config_sha') is None:
        unverified.append('配置指纹不可用')
    if not_completed_rows:
        unverified.append(f'{len(not_completed_rows)}/{len(ranking_ids)} 个排序条件尚未完成')

    limitations = [
        '仅使用 Train 五折 OOF；本次没有重新读取 Dev 标签或预测，不调换固定方案 joint_evidence。',
        '公开 Dev 0.716658 仅为历史冻结参照，不能作为本次新增消融的测试结果。',
        'OOF 预测在更早的方案选择中已被使用；本报告解释已选系统在 Train OOF 上的机制，不是未触碰的独立测试集证据。',
        '配对对话 bootstrap/置换区间以固定折外预测为条件，只量化对话抽样波动；不覆盖全流程重训、超参或实现变化带来的不确定性。',
        'Holm 校正仅在三个预先固定的检验族内进行；未完成检验只以 p=1 占位并标记 not_completed，不能当作已完成结果。',
        '计划预算（P0 缓存 0 新前向、N/S 约 13.51 单卡小时/条件、H 上限 845,200 对等）是预算说明，不是实测成本。',
        'P-dense / P-rrf 使用换池完整重跑，与固定百篇条件不可直接同池比较；未完成时不估算。',
        '配对重采样下未显著不等于等效或“无损”；效应为负或区间跨零的结果按原样保留。',
        '运行时成本与硬件账本仅记录可用实测值；缺少真实耗时/显存条件保持 NA。',
        '报告案例只保留可追溯索引、必要数值与中文概述；原文、完整标注和逐轮预测保留在服务器 audit/。',
    ]

    tables = {
        'status_csv': _table_ref(table_paths['status'], root, len(statuses), STATUS_COLUMNS),
        'main_csv': _table_ref(table_paths['main'], root, len(main_rows), MAIN_COLUMNS),
        'main_json': _table_ref(table_paths['main_json'], root, len(main_rows), MAIN_COLUMNS),
        'contrasts_csv': _table_ref(table_paths['contrasts'], root, len(contrast_rows), CONTRAST_COLUMNS),
        'domain_csv': _table_ref(table_paths['domain'], root, None, DOMAIN_COLUMNS),
        'fold_csv': _table_ref(table_paths['fold'], root, None, FOLD_COLUMNS),
        'slice_csv': _table_ref(table_paths['slice'], root, None, SLICE_COLUMNS),
        'interactions_csv': _table_ref(table_paths['interactions'], root, None, INTERACTION_COLUMNS),
        'costs_csv': _table_ref(table_paths['costs'], root, len(cost_rows), COST_COLUMNS),
        'coverage_csv': _table_ref(table_paths['coverage'], root, len(coverage_rows), COVERAGE_COLUMNS),
        'report_md': _table_ref(table_paths['report'], root, None, None),
        'summary_json': _table_ref(table_paths['summary'], root, None, None),
        'figures_dir': {'path': _display_path(table_paths.get('figures_dir', out_dir / 'figures'), root),
                        'abs_path': str((out_dir / 'figures').resolve())},
    }
    for alias in ('status', 'main', 'main_json', 'contrasts', 'domain', 'fold',
                  'slice', 'interactions', 'costs', 'coverage', 'report', 'summary'):
        src_key = {'status': 'status_csv', 'main': 'main_csv', 'contrasts': 'contrasts_csv',
                   'domain': 'domain_csv', 'fold': 'fold_csv', 'slice': 'slice_csv',
                   'interactions': 'interactions_csv', 'costs': 'costs_csv',
                   'coverage': 'coverage_csv', 'report': 'report_md',
                   'summary': 'summary_json'}.get(alias, alias)
        if src_key in tables:
            tables.setdefault(alias, tables[src_key])
    protocol = {
        'split': 'train_oof',
        'folds': list(range(int((cfg.get('folds') or {}).get('n', 5)))),
        'domains': [str(d) for d in cfg['domains']],
        'turns': int((cfg.get('ablation') or {}).get('turns', 2113)),
        'conversations': int((cfg.get('ablation') or {}).get('conversations', 496)),
        'metric': 'domain_macro_ndcg10',
        'key': ['split', 'domain', 'conversation', 'turn'],
        'group_key': ['domain', 'conversation'],
        'pool_size': 150,
        'depth': 100,
        'fixed_pool_rows': 80,
        'rebuild_pool_rows': 2,
        'ranking_rows': len(ranking_rows),
        'coverage_rows': len(C.coverage_rows(cfg)),
        'families': {'legacy_removals': 3, 'planned_mechanisms': 4, 'exploratory': 74},
        'bootstrap': int((cfg.get('statistics') or {}).get('bootstrap', 10000)),
        'permutations': int((cfg.get('statistics') or {}).get('permutations', 10000)),
        'seed': int((cfg.get('statistics') or {}).get('seed', 42)),
        'holm_alpha': alpha,
        'fixed_winner': cfg.get('fixed_winner', 'A111'),
        'winner_source_id': cfg.get('winner_source_id', 'joint_evidence'),
        'public_dev_ndcg10_reference': PUBLIC_DEV_REFERENCE,
        'no_new_dev': True,
        'fixed_pool_expected_recall100': (cfg.get('ablation') or {}).get('expected_fixed100_recall'),
    }
    tables_counts = {
        'not_completed_rows': not_completed_rows,
        'coverage_missing': coverage_missing,
        'contrasts_not_completed': [r.get('id') for r in contrast_rows if r.get('status') != 'complete'],
        'figures_skipped': fig_skips,
        'costs_unmeasured': cost_unmeasured,
        'cost_missing_fields_count': sum(1 for r in cost_rows if str(r.get('missing') or '')),
        'audit_files_count': len(audit_files),
        'cases_count': cases.get('count'),
    }
    reproduction = [
        f"python3 -m pytest tests/test_top100_ablation_report.py",
        f"python3 src/evaluation/top100_ablation_report.py --root {_display_path(root) if root.is_absolute() else root} --config configs/top100_ablation.json",
        f"bash scripts/run_top100_ablation.sh --root {root} --stage report",
        f"bash scripts/run_top100_ablation.sh --root {root} --stage evaluate --batch anchors",
        f"bash scripts/run_top100_ablation.sh --root {root} --stage seal --batch anchors",
        'git rev-parse HEAD  # 核对两端 Git 提交号；旧 seal 以历史提交独立核验',
    ]
    return {
        'schema': SCHEMA_SUMMARY,
        'generated_utc': utc_now(),
        'root': _display_path(root) if not str(root).startswith('.') else str(root),
        'root_abs': str(root),
        'reports_dir': _display_path(out_dir, root),
        'reports_dir_abs': str(out_dir),
        'fixed_winner': {
            'id': cfg.get('fixed_winner', 'A111'),
            'source_id': cfg.get('winner_source_id', 'joint_evidence'),
            'public_dev_ndcg10_reference': PUBLIC_DEV_REFERENCE,
            'note': PUBLIC_DEV_NOTE,
            'no_new_dev': True,
        },
        'protocol': protocol,
        'config': {
            'path': identities.get('config_path'),
            'raw_sha256': identities.get('config_raw_sha256'),
            'canonical_sha256': identities.get('config_canonical_sha256'),
            'config_sha': identities.get('config_sha'),
        },
        'matrix': identities.get('matrix'),
        'source': identities.get('source'),
        'git': {
            'sha': identities.get('git_sha'),
            'source': identities.get('git_sha_source'),
            'run_git_sha': identities.get('run_git_sha'),
            'workspace_git_sha': identities.get('workspace_git_sha'),
        },
        'identities': {
            **identities,
            'config': {
                'path': identities.get('config_path'),
                'raw_sha256': identities.get('config_raw_sha256'),
                'canonical_sha256': identities.get('config_canonical_sha256'),
                'config_sha': identities.get('config_sha'),
            },
            'git': {
                'sha': identities.get('git_sha'),
                'source': identities.get('git_sha_source'),
                'run_git_sha': identities.get('run_git_sha'),
                'workspace_git_sha': identities.get('workspace_git_sha'),
            },
        },
        'counts': {
            'total_rows': len(statuses),
            'total': len(statuses),
            'ranking_rows': len(ranking_rows),
            'coverage_rows': len(C.coverage_rows(cfg)),
            'by_status': status_counts,
            'statuses': status_counts,
            'by_priority': dict(by_priority),
            'by_compute': dict(by_compute),
            'completed_ranking': len(completed_ranking),
            'not_completed_ranking': len(not_completed_rows),
            'measured_contrasts': len(measured_contrasts),
            'not_completed_contrasts': len(contrast_rows) - len(measured_contrasts),
            'completed_coverage': sum(1 for s in coverage_status.values() if s == 'complete'),
            'coverage_status': coverage_status,
            'negative_effect_contrasts': len(negative_results),
            'main_rows_measured': sum(1 for r in main_rows if r.get('ndcg10') is not None),
        },
        'status_counts': status_counts,
        'anchors': anchors,
        'families': families,
        'tables': tables,
        'figures': [dict(f) for f in figures],
        'figures_dir': _display_path(out_dir / 'figures', root),
        'negative_results': negative_results,
        'missing': {
            'rows_not_completed': not_completed_rows,
            'rows_not_completed_by_status': {
                rid: row_by_id.get(rid, {}).get('status') for rid in not_completed_rows
            },
            'coverage_missing': coverage_missing,
            'anchors_missing': anchors.get('missing') or [],
            'anchors_mismatched': anchors.get('mismatched') or [],
            'contrasts_not_completed': [r.get('id') for r in contrast_rows
                                        if r.get('status') != 'complete'],
            'figures_skipped': fig_skips,
            'costs_unmeasured_count': len(cost_unmeasured),
            'costs_missing_fields_count': sum(1 for r in cost_rows if str(r.get('missing') or '')),
            'cases_present': bool(cases.get('present')),
            'cases_note': cases.get('note'),
        },
        'cases': {
            'present': bool(cases.get('present')),
            'files': cases.get('files', []),
            'count': cases.get('count'),
            'items': cases.get('items', []),
            'note': cases.get('note'),
            'limits': cases.get('limits'),
        },
        'audit_files': list(audit_files),
        'limitations': limitations,
        'unverified_items': unverified,
        'loader_warnings': list(dict.fromkeys(str(w) for w in warnings)),
        'reproduction_commands': reproduction,
        'tables_detail': tables_counts,
        'sources': {
            'S_root': (identities.get('source') or {}).get('S', {}).get('root'),
            'R_root': (identities.get('source') or {}).get('R', {}).get('root'),
            'still_on_server': True,
        },
    }


# --------------------------------------------------------------------------- 中文 Markdown 报告

def _f(v: Any, digits: int = 6, signed: bool = False) -> str:
    if v is None:
        return '未完成'
    x = _as_float(v)
    if x is None:
        return '未完成'
    return f'{x:+.{digits}f}' if signed else f'{x:.{digits}f}'


def _fp(v: Any) -> str:
    if v is None:
        return '未完成'
    x = _as_float(v)
    if x is None:
        return '未完成'
    return f'{x:.6g}'


def _f_ci(r: Mapping[str, Any] | None) -> str:
    if not isinstance(r, Mapping):
        return '未完成'
    lo, hi = _as_float(r.get('ci_low')), _as_float(r.get('ci_high'))
    if lo is None or hi is None:
        return 'NA'
    return f'[{lo:+.6f}, {hi:+.6f}]'


def _md_escape(text: Any) -> str:
    return str(text).replace('|', '\\|').replace('\n', ' ').strip()


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    if not rows:
        return '（无记录）\n'
    out = ['| ' + ' | '.join(_md_escape(h) for h in headers) + ' |',
           '|' + '|'.join([' --- ' for _ in headers]) + '|']
    for r in rows:
        out.append('| ' + ' | '.join(_md_escape(x) for x in r) + ' |')
    return '\n'.join(out) + '\n'


def _fig_md(figures: Sequence[Mapping[str, Any]], name: str) -> str:
    fig = next((f for f in figures if f.get('name') == name), None)
    caption = FIGURE_CAPTIONS_ZH.get(name, name)
    if fig is None:
        return f'*{caption}：未生成（未找到图记录）。*\n'
    if fig.get('status') != 'generated':
        return f'*{caption}：未绘制（{fig.get("reason") or "数据不足"}）。*\n'
    png = fig.get('png_rel') or f'figures/{name}.png'
    pdf = fig.get('pdf_rel') or f'figures/{name}.pdf'
    return f'![{caption}]({png})\n\n*{caption}（矢量 PDF：`{pdf}`）*\n'


def _audit_hint(summary: Mapping[str, Any], tokens: Sequence[str]) -> str:
    files = summary.get('audit_files') or []
    hits = [f for f in files if any(t.lower() in str(f).lower() for t in tokens)]
    if not hits:
        return '（未找到相关审计文件；对应不变量需在 audit/ 中核验）'
    return '相关审计文件：' + '；'.join(f'`{Path(h.split(" (")[0]).name}`' for h in hits[:6])


def _row_group_map(cfg: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(r['id']): dict(r) for r in C.ranking_rows(cfg)}


def _render_markdown(cfg: Mapping[str, Any], summary: Mapping[str, Any],
                     main_rows: Sequence[Mapping[str, Any]],
                     contrast_rows: Sequence[Mapping[str, Any]],
                     domain_rows: Sequence[Mapping[str, Any]],
                     fold_rows: Sequence[Mapping[str, Any]],
                     slice_rows: Sequence[Mapping[str, Any]],
                     interaction_rows: Sequence[Mapping[str, Any]],
                     cost_rows: Sequence[Mapping[str, Any]],
                     coverage_rows: Sequence[Mapping[str, Any]],
                     cases: Mapping[str, Any],
                     out_dir: Path) -> str:
    L: list[str] = []
    row_group = _row_group_map(cfg)
    main_by = {str(r['id']): r for r in main_rows}
    contrast_by = {str(r['id']): r for r in contrast_rows}
    slice_by = {(str(r['id']), str(r['slice'])): r for r in slice_rows}
    cost_by = {str(r['id']): r for r in cost_rows}
    figures = summary.get('figures') or []
    anchors = summary.get('anchors') or {}
    idn = summary.get('identities') or {}
    counts = summary.get('counts') or {}
    root_disp = summary.get('root')
    done_states = {'complete', 'passed_audit', 'equivalent_no_change'}

    L.append('# RETECO 2a 最佳方案消融报告（Train OOF）\n')
    L.append(f"- 生成时间（UTC）：{summary.get('generated_utc')}")
    L.append(f"- 固定方案：`{cfg.get('winner_source_id', 'joint_evidence')}`（{cfg.get('fixed_winner', 'A111')}）；公开 Dev 宏平均 nDCG@10 **0.716658** 仅为历史冻结参照，本次没有重新读取或评测 Dev。")
    L.append(f"- 运行根：`{root_disp}`；报告目录：`{summary.get('reports_dir')}`")
    L.append(f"- 配置：`{(idn.get('config') or {}).get('path')}`；raw SHA-256 `{(idn.get('config') or {}).get('raw_sha256')}`；canonical SHA-256 `{(idn.get('config') or {}).get('canonical_sha256')}`")
    mtx = idn.get('matrix') or {}
    L.append(f"- 矩阵：`{mtx.get('path')}`；记录 SHA-256 `{mtx.get('recorded_sha256')}`；实际 `{mtx.get('actual_sha256')}`；匹配={mtx.get('matched')}")
    git = idn.get('git') or {}
    L.append(f"- Git：运行清单/行元数据 SHA `{git.get('run_git_sha')}`（来源 {git.get('source')}）；当前工作树 SHA `{git.get('workspace_git_sha')}`")
    L.append('')

    # 1 协议与来源
    L.append('## 1. 协议、来源与边界\n')
    proto = summary.get('protocol') or {}
    L.append(f"- 仅 **Train OOF**：固定五折 {proto.get('folds')}，按 `(domain, conversation)` 整段隔离；"
             f"{proto.get('domains_count', len(proto.get('domains', [])))} 域、{proto.get('conversations')} 段对话、"
             f"{proto.get('turns')} 轮；主指标为域内逐轮平均后再对 11 域宏平均的 nDCG@10。")
    L.append(f"- 标准统计：同对话整段配对 bootstrap {proto.get('bootstrap')} 次、配对置换 {proto.get('permutations')} 次，"
             f"基础种子 {proto.get('seed')}；三个固定检验族内 Holm 校正，α={proto.get('holm_alpha')}。"
             f"未完成检验只在 Holm 中按 p=1 占位并标 `not_completed`。")
    L.append('- 固定池：80 个排序条件共用原每轮同一百篇候选（`fixed100`）；P-dense / P-rrf 两行需换池完整重跑（`rebuild150to100`），单独列出，不与固定池混算。')
    L.append(f"- 任务数：82 个排序条件 + 5 个覆盖诊断 = 87；当前状态计数：{summary.get('status_counts')}。")
    src_id = (idn.get('source') or {})
    s_info = src_id.get('S') or {}
    r_info = src_id.get('R') or {}
    L.append(f"- 旧只读来源：S 根 `{s_info.get('root')}`（冻结提交 `{s_info.get('freeze_git')}`），"
             f"R 根 `{r_info.get('root')}`（冻结提交 `{r_info.get('freeze_git')}`）；折分文件 SHA-256 `{src_id.get('folds_sha256')}`。")
    checks = src_id.get('checks') or {}
    if checks.get('present'):
        seal = checks.get('historical_train_seal') or {}
        L.append(f"- 运行前核验（`checks/sources.json`，{checks.get('checked_utc')}）：旧 Train seal "
                 f"`{seal.get('seal_path')}`，历史提交 `{seal.get('historical_git_sha')}`，"
                 f"校验文件 {seal.get('files_checked')} 个，TREC {seal.get('total_trec_records')} 条；"
                 f"按历史提交绑定核验={seal.get('verified_without_current_head_binding')}（不要求当前 HEAD 等于旧提交）。")
    else:
        L.append('- 未找到 `checks/sources.json`：旧来源与旧 Train seal 的本次运行前核验缺失（不伪造核验通过）。')
    L.append(f"- 防泄漏：本报告只读 Train/运行根/只读来源元信息，不打开 Dev 标签或 Dev 预测路径；旧封存不改写、不重置 HEAD。")
    L.append('')

    # 2 锚点与审计
    L.append('## 2. 五个锚点复核与审计\n')
    L.append(f"锚点按配置参考值逐指标比较，容差 `{anchors.get('tolerance')}`；"
             f"verified={anchors.get('verified_count')}/{anchors.get('total')}，all_verified={anchors.get('all_verified')}。\n")
    arows = []
    for aid in ('A111', 'A000', 'A101', 'A110', 'A011'):
        a = (anchors.get('anchors') or {}).get(aid)
        if not isinstance(a, Mapping):
            arows.append([aid, '未配置', '未完成', '未完成', '未完成', '未完成', 'not_configured'])
            continue
        arows.append([
            aid, _f(a.get('expected_ndcg10'), 10), _f(a.get('observed_ndcg10'), 10),
            _f(a.get('abs_diff_ndcg10'), 12), _f(a.get('max_abs_diff'), 12),
            a.get('reference_type'), a.get('status'),
        ])
    L.append(_md_table(['ID', '参考 nDCG@10', '实测 nDCG@10', '|差|', '最大指标差', '参考类型', '状态'], arows))
    if anchors.get('mismatched'):
        L.append(f"- **不一致锚点**：{', '.join(anchors['mismatched'])}；不得据此宣布复现通过。")
    if anchors.get('missing'):
        L.append(f"- **未完成锚点**：{', '.join(anchors['missing'])}；未以参考值代替实测填补。")
    src_files = summary.get('audit_files') or []
    L.append(f"- 审计/核验产物共 {len(src_files)} 项（`audit/`、`checks/`）。示例："
             + ('；'.join(f'`{x}`' for x in src_files[:8]) if src_files else '无'))
    L.append('')

    # 3 总表与核心对照
    L.append('## 3. 总表与核心对照（正文消融表）\n')
    L.append('核心对照表（只填实测完成值；未完成显示“未完成”，不以参考值或计划预算替代）：\n')
    core_ids = ['A111', 'A000', 'A101', 'A110', 'A011', 'N-random', 'M-block', 'H-delta-last']
    crows = []
    for cid in core_ids:
        r = main_by.get(cid) or {}
        crows.append([
            cid, r.get('status', '未完成'), _f(r.get('ndcg10')),
            _f(r.get('delta_to_full'), signed=True), _f(r.get('gain_vs_direct'), signed=True),
            _f(r.get('effect'), signed=True), _f_ci(r), _fp(r.get('p_holm')),
            f"{r.get('wins_fold') if r.get('wins_fold') is not None else '未完成'}/{r.get('wins_domain') if r.get('wins_domain') is not None else '未完成'}",
            r.get('family') or '—',
        ])
    L.append(_md_table(['ID', '状态', 'nDCG@10', '完整−本行', '本行−直接融合', '对照效应（左−右）',
                        '95% 区间', 'Holm p', '折/域胜数', '检验族'], crows))
    c_nr = contrast_by.get('N-random')
    if isinstance(c_nr, Mapping) and c_nr.get('status') == 'complete' and _as_float(c_nr.get('effect')) is not None:
        L.append(f"- **A111 − N-random**：效应 {_f(c_nr.get('effect'), signed=True)}，95% 区间 {_f_ci(c_nr)}，"
                 f"Holm p={_fp(c_nr.get('p_holm'))}，左胜 {c_nr.get('wins_fold')}/{c_nr.get('wins_domain')}（折/域）。"
                 f"这是预先固定的首要新增对照；若 N-random 未五折完成或等价性审计未通过，不应据此下结论。")
    else:
        L.append('- **A111 − N-random**：未完成（N-random 未评测或未封存独立评测）；不填估计值。')
    for aid in ('A101', 'A110', 'A011'):
        c = contrast_by.get(aid)
        if isinstance(c, Mapping) and c.get('status') == 'complete' and _as_float(c.get('effect')) is not None:
            L.append(f"- **A111 − {aid}**：{_f(c.get('effect'), signed=True)}，95% 区间 {_f_ci(c)}，"
                     f"Holm p={_fp(c.get('p_holm'))}，左胜 {c.get('wins_fold')}/5 折、{c.get('wins_domain')}/11 域。")
        else:
            L.append(f"- **A111 − {aid}**：未完成。")
    L.append('')
    L.append('全部 82 个排序条件（完整列见 `reports/main.csv` / `main.json`；NA 的原因见 `reason` 列）：\n')
    frows = []
    for r in main_rows:
        reason = str(r.get('reason') or '')
        if len(reason) > 70:
            reason = reason[:67] + '...'
        frows.append([
            r.get('id'), r.get('status'), r.get('priority'), r.get('pool'), r.get('folds'),
            _f(r.get('turns'), 0), _f(r.get('ndcg10')), _f(r.get('delta_to_full'), signed=True),
            _f(r.get('effect'), signed=True), _f_ci(r), _fp(r.get('p_holm')),
            f"{r.get('wins_fold') if r.get('wins_fold') is not None else '—'}/{r.get('wins_domain') if r.get('wins_domain') is not None else '—'}",
            reason or '—',
        ])
    L.append(_md_table(['ID', '状态', '优先级', '池', '折', '轮数', 'nDCG@10', '完整−本行',
                        '对照效应', '95% 区间', 'Holm p', '折/域胜', 'NA/说明'], frows))
    L.append('')

    # 4 检验族与负结果
    L.append('## 4. 固定检验族、Holm 校正与负结果\n')
    fam_rows = []
    for fam in summary.get('families') or []:
        fam_rows.append([
            fam.get('name'), f"{fam.get('completed')}/{fam.get('size')}",
            ', '.join(fam.get('significant_holm') or []) or '—',
            ', '.join(fam.get('negative_effects') or []) or '—',
        ])
    L.append(_md_table(['检验族', '已完成/总数', 'Holm p<0.05', '效应为负'], fam_rows))
    measured = [r for r in contrast_rows if r.get('status') == 'complete']
    L.append(f"已测对照 {len(measured)}/81；未完成 {81 - len(measured)} 对在 `reports/contrasts.csv` 中标为 `not_completed` 并按 p=1 占位。\n")
    if measured:
        mrows = []
        for r in measured:
            mrows.append([
                r.get('family'), r.get('order'), r.get('id'),
                f"{r.get('effect_left')} − {r.get('effect_right')}",
                _f(r.get('left_ndcg10')), _f(r.get('right_ndcg10')),
                _f(r.get('effect'), signed=True), _f_ci(r),
                _fp(r.get('p_raw')), _fp(r.get('p_holm')),
                f"{r.get('wins_fold') if r.get('wins_fold') is not None else '—'}/"
                f"{r.get('wins_domain') if r.get('wins_domain') is not None else '—'}",
            ])
        L.append(_md_table(['族', '族内序', 'ID', '方向', '左 nDCG@10', '右 nDCG@10', '效应',
                            '95% 区间', 'p_raw', 'Holm p', '折/域胜'], mrows))
        ns = [r.get('id') for r in measured
              if _as_float(r.get('p_holm')) is None or float(r['p_holm']) >= float(proto.get('holm_alpha', 0.05))]
        L.append(f"- 已测对照中 Holm p≥0.05 或缺失的项（{len(ns)}）：{', '.join(str(x) for x in ns) if ns else '无'}。"
                 f"未显著不等于等效或“无损”，区间跨零也不能写成没有影响。")
    else:
        L.append('- 尚无任何对照完成配对统计（未完成）；不报告显著性结论。')
    neg = summary.get('negative_results') or []
    if neg:
        L.append('\n**负结果（效应为负，按原方向保留）**：\n')
        L.append(_md_table(['族', 'ID', '方向', '效应', '95% 区间', 'p_raw', 'Holm p'],
                           [[r.get('family'), r.get('id'),
                             f"{r.get('effect_left')} − {r.get('effect_right')}",
                             _f(r.get('effect'), signed=True), _f_ci(r),
                             _fp(r.get('p_raw')), _fp(r.get('p_holm'))] for r in neg]))
    elif measured:
        L.append('- 已测对照中没有效应为负的项；仍以区间与 Holm p 判断不确定性。')
    else:
        L.append('- 尚无已测对照，负结果待完成。')
    L.append('')
    L.append(_fig_md(figures, 'fig_a_core_contrasts'))

    # 5 A
    L.append('## 5. A：三修正项八组合、交互与 Shapley\n')
    combos = [r for r in interaction_rows if r.get('kind') == 'combination']
    L.append(_md_table(['组合位 d,a,e', 'ID', '状态', 'nDCG@10', '完整−本行', '本行−A000', '说明'],
                       [[r.get('key'), r.get('row_id'), r.get('status'),
                         _f(r.get('ndcg10')), _f(r.get('delta_to_full'), signed=True),
                         _f(r.get('delta_to_direct'), signed=True),
                         r.get('reason') or '—'] for r in combos]))
    marg = [r for r in interaction_rows if r.get('kind') == 'marginal']
    if marg:
        L.append('**逐项边际增益（另两项 4 种状态的均值/极值/是否反向）**：\n')
        L.append(_md_table(['项', '状态', '均值', '最小', '最大', '是否反向', '上下文'],
                           [[r.get('key'), r.get('status'), _f(r.get('mean_gain'), signed=True),
                             _f(r.get('min_gain'), signed=True), _f(r.get('max_gain'), signed=True),
                             r.get('reversed'), r.get('context')] for r in marg]))
    states = [r for r in interaction_rows if r.get('kind') == 'marginal_state']
    if states:
        s_text: dict[str, list[str]] = defaultdict(list)
        for r in states:
            if r.get('value') is not None:
                s_text[str(r.get('key'))].append(f"{r.get('context')}: {_f(r.get('value'), signed=True)}")
        L.append('各状态边际值：' + '；'.join(
            f"{k} = [" + ', '.join(v) + ']' for k, v in s_text.items() if v) if s_text else '未完成')
        L.append('')
    inter = [r for r in interaction_rows if r.get('kind') == 'interaction']
    if inter:
        L.append('**两两交互**：\n')
        L.append(_md_table(['模块对', '上下文', '交互值', '状态'],
                           [[r.get('key'), r.get('context'), _f(r.get('value'), signed=True),
                             r.get('status')] for r in inter]))
    shap = [r for r in interaction_rows if r.get('kind') == 'shapley']
    shap_sum = next((r for r in interaction_rows if r.get('kind') == 'shapley_summary'), None)
    if shap:
        L.append('**Shapley 分摊（6 种加入顺序平均；可加总贡献描述，不是训练因果）**：\n')
        L.append(_md_table(['项', 'Shapley', '状态'],
                           [[r.get('key'), _f(r.get('value'), signed=True), r.get('status')] for r in shap]))
        if shap_sum is not None:
            L.append(f"- 分摊之和 = {_f(shap_sum.get('sum'), 10)}；f(111)−f(000) = {_f(shap_sum.get('total'), 10)}；"
                     f"identity_residual = {_f(shap_sum.get('identity_residual'), 12)}；identity_ok = {shap_sum.get('identity_ok')}。")
        L.append('- Shapley/交互的置信区间仅在评测核心提供时绘制；未提供不伪造区间。')
    else:
        L.append('- A 八组合未补齐，Shapley 与交互未计算（未完成）。')
        miss = [r.get('reason') for r in combos if r.get('reason')]
        if miss:
            L.append(f"- 原因：{miss[0]}")
    L.append('')
    L.append(_fig_md(figures, 'fig_a_shapley'))

    # 6 V / VN
    L.append('## 6. V 与 VN：四视角是否值得保留\n')
    vsub = [r for r in interaction_rows if r.get('kind') == 'view_subset']
    if vsub:
        rows = []
        for r in vsub:
            ctx = _context_pairs(r.get('context'))
            rows.append([r.get('row_id'), ctx.get('kept', ''), ctx.get('removed', ''),
                         ctx.get('denominator', ''), _f(r.get('ndcg10')),
                         _f(r.get('effect'), signed=True), _f_ci(r), _fp(r.get('p_holm')),
                         r.get('status'), r.get('reason') or '—'])
        L.append(_md_table(['ID', '保留视角', '移除视角', '分母', 'nDCG@10', '效应（左−右）',
                            '95% 区间', 'Holm p', '状态', '说明'], rows))
    else:
        L.append('V 视角集合未完成。')
    vnsub = [r for r in interaction_rows if r.get('kind') == 'vn_subset']
    if vnsub:
        L.append('\n**VN（去掉视角后余下三项重新均分，分母 3）**：\n')
        rows = []
        for r in vnsub:
            ctx = _context_pairs(r.get('context'))
            rows.append([r.get('row_id'), ctx.get('kept', ''), ctx.get('removed', ''),
                         ctx.get('denominator', ''), _f(r.get('ndcg10')),
                         _f(r.get('effect'), signed=True), _f(r.get('value_2'), signed=True),
                         r.get('status'), r.get('reason') or '—'])
        L.append(_md_table(['ID', '保留视角', '移除视角', '分母', 'nDCG@10',
                            'A111−本行', 'VN−同集合 V', '状态', '说明'], rows))
    vm = [r for r in interaction_rows if r.get('kind') == 'view_marginal']
    if vm:
        L.append('\n**2^4 视角边际汇总（每个视角在另外 3 路 8 种上下文下的边际）**：\n')
        L.append(_md_table(['视角', '均值', '最小', '最大', '是否反向', '上下文', '状态', '说明'],
                           [[r.get('key'), _f(r.get('mean_gain'), signed=True),
                             _f(r.get('min_gain'), signed=True), _f(r.get('max_gain'), signed=True),
                             r.get('reversed'), r.get('context'), r.get('status'),
                             r.get('reason') or '—'] for r in vm]))
    vnv = [r for r in interaction_rows if r.get('kind') == 'vn_vs_v']
    if vnv:
        L.append('\n**VN-noX 与同保留集合 V 的差值**：\n')
        L.append(_md_table(['ID', '上下文', 'VN − V', '状态'],
                           [[r.get('row_id'), r.get('context'), _f(r.get('value'), signed=True),
                             r.get('status')] for r in vnv]))
    L.append('\n视角诊断（片段相同率、首轮零差、修正比例/相关性等）以评测/审计产物为准；'
             + _audit_hint(summary, ('view', 'transition', 'slice')))
    L.append('')
    L.append(_fig_md(figures, 'fig_v_view_subsets'))

    # 7 K / W / G
    L.append('## 7. K 深度、W 权重与 G 排序器\n')
    L.append('### 7.1 K：打多少篇、改多少篇、允许移动多少篇\n')
    krows_main = [r for r in main_rows if row_group.get(str(r.get('id')), {}).get('group') == 'K']
    if krows_main:
        L.append(_md_table(['ID', '改动', '状态', 'nDCG@10', '完整−本行', '效应', '95% 区间', 'Holm p', '说明'],
                           [[r.get('id'), row_group.get(str(r.get('id')), {}).get('change'),
                             r.get('status'), _f(r.get('ndcg10')), _f(r.get('delta_to_full'), signed=True),
                             _f(r.get('effect'), signed=True), _f_ci(r), _fp(r.get('p_holm')),
                             (r.get('reason') or '—')[:60]] for r in krows_main]))
    else:
        L.append('K 行未完成。')
    k30 = cost_by.get('K-local30') or {}
    L.append(f"- 计划注明 K-local30 的微调候选为 63,390 对（原 211,300 对，理论上减少该分支约 70% 配对数）；"
             f"实测耗时：{('已记录 ' + _f(k30.get('inference_seconds')) + ' s') if k30.get('inference_seconds') is not None else 'NA（bench/P1 实测未完成，不以估计代替）'}。")
    L.append(f"- K-lock 的 Top10 集合不变量与 K-mask 的区分需由独立评测/审计核验；{_audit_hint(summary, ('k_', 'lock', 'transition'))}")
    L.append('')
    L.append('### 7.2 W：权重与截断/绝对分形式稳定性\n')
    wrows = [r for r in main_rows if row_group.get(str(r.get('id')), {}).get('group') == 'W']
    if wrows:
        L.append(_md_table(['ID', '改动', '状态', 'nDCG@10', '完整−本行', '效应', '95% 区间', 'Holm p', '说明'],
                           [[r.get('id'), row_group.get(str(r.get('id')), {}).get('change'),
                             r.get('status'), _f(r.get('ndcg10')), _f(r.get('delta_to_full'), signed=True),
                             _f(r.get('effect'), signed=True), _f_ci(r), _fp(r.get('p_holm')),
                             (r.get('reason') or '—')[:60]] for r in wrows]))
    else:
        L.append('W 行未完成。')
    L.append('\n每次只改一项；截断/绝对分变体不用于替换已冻结权重，分数尺度变化需另看（修正中位数/分位/截断率见审计产物）。')
    L.append('')
    L.append(_fig_md(figures, 'fig_w_weight_curves'))
    L.append('### 7.3 G：排序器、目标函数与种子\n')
    grows = [r for r in main_rows if row_group.get(str(r.get('id')), {}).get('group') == 'G']
    if grows:
        L.append(_md_table(['ID', '改动', '状态', 'nDCG@10', '完整−本行', '效应', '95% 区间', 'Holm p', '说明'],
                           [[r.get('id'), row_group.get(str(r.get('id')), {}).get('change'),
                             r.get('status'), _f(r.get('ndcg10')), _f(r.get('delta_to_full'), signed=True),
                             _f(r.get('effect'), signed=True), _f_ci(r), _fp(r.get('p_holm')),
                             (r.get('reason') or '—')[:60]] for r in grows]))
    else:
        L.append('G 行未完成。')
    L.append('- G 只在给定原入围名单上解释排序，不改变原模型参与名单选择的事实；G-tree 的 D 与 B 应相同、折扣修正为零，需按审计核对。')
    L.append('')
    L.append(_fig_md(figures, 'fig_k_depth_curves'))

    # 8 N/S
    L.append('## 8. N 与 S：负例采样对照\n')
    nrows = [r for r in main_rows if row_group.get(str(r.get('id')), {}).get('group') == 'N']
    if nrows:
        L.append(_md_table(['ID', '改动', '状态', 'nDCG@10', '完整−本行', 'A111−本行', '95% 区间', 'Holm p', '说明'],
                           [[r.get('id'), row_group.get(str(r.get('id')), {}).get('change'),
                             r.get('status'), _f(r.get('ndcg10')), _f(r.get('delta_to_full'), signed=True),
                             _f(r.get('effect'), signed=True), _f_ci(r), _fp(r.get('p_holm')),
                             (r.get('reason') or '—')[:60]] for r in nrows]))
    else:
        L.append('N 行未完成。')
    L.append(f"- 首个新增 GPU 训练优先 N-random 五折；原难例训练的正例、样本顺序、组数和优化步数一致性需由训练审计确认。{_audit_hint(summary, ('n_random', 'negative', 'adapter', 'equiv'))}")
    L.append('- 若等价性未通过或桥接不能复现，不能用 A111 − N-random 声称单因素采样效应。')
    L.append('')
    L.append(_fig_md(figures, 'fig_n_sampling_policies'))
    srows = [r for r in main_rows if row_group.get(str(r.get('id')), {}).get('group') == 'S']
    if srows:
        L.append('**S 重复种子**（配对复现；三份同题结果不当作三倍样本量）：\n')
        L.append(_md_table(['ID', '改动', '状态', 'nDCG@10', '完整−本行', '效应', '95% 区间', 'Holm p', '说明'],
                           [[r.get('id'), row_group.get(str(r.get('id')), {}).get('change'),
                             r.get('status'), _f(r.get('ndcg10')), _f(r.get('delta_to_full'), signed=True),
                             _f(r.get('effect'), signed=True), _f_ci(r), _fp(r.get('p_holm')),
                             (r.get('reason') or '—')[:60]] for r in srows]))
    else:
        L.append('S 行未完成。')
    L.append('')
    L.append(_fig_md(figures, 'fig_s_seed_repeats'))

    # 9 H/M
    L.append('## 9. H 与 M：历史用在哪一步\n')
    hrows = [r for r in main_rows if row_group.get(str(r.get('id')), {}).get('group') == 'H']
    if hrows:
        L.append('### 9.1 H：推理时可见历史\n')
        L.append(_md_table(['ID', '改动', '状态', 'nDCG@10', '完整−本行', '效应（按配置方向）',
                            '95% 区间', 'Holm p', '说明'],
                           [[r.get('id'), row_group.get(str(r.get('id')), {}).get('change'),
                             r.get('status'), _f(r.get('ndcg10')), _f(r.get('delta_to_full'), signed=True),
                             _f(r.get('effect'), signed=True), _f_ci(r), _fp(r.get('p_holm')),
                             (r.get('reason') or '—')[:60]] for r in hrows]))
    else:
        L.append('H 行未完成。')
    L.append(f"- 首轮三输入相同、仅一轮历史时 last=full 的不变量，以及 1 轮 / 单段历史分层结论需核对；{_audit_hint(summary, ('history', 'invariant'))}")
    L.append('')
    L.append(_fig_md(figures, 'fig_h_history_sensitivity'))
    mrows_main = [r for r in main_rows if row_group.get(str(r.get('id')), {}).get('group') == 'M']
    if mrows_main:
        L.append('### 9.2 M：重训排序器，拆分记忆、门控、先验\n')
        L.append(_md_table(['ID', '改动', '状态', 'nDCG@10', '完整−本行', '效应',
                            '95% 区间', 'Holm p', '说明'],
                           [[r.get('id'), row_group.get(str(r.get('id')), {}).get('change'),
                             r.get('status'), _f(r.get('ndcg10')), _f(r.get('delta_to_full'), signed=True),
                             _f(r.get('effect'), signed=True), _f_ci(r), _fp(r.get('p_holm')),
                             (r.get('reason') or '—')[:60]] for r in mrows_main]))
    else:
        L.append('M 行未完成。')
    L.append('- M 统一固定原 150 池与原百篇，结论限定在固定百篇后的贡献；删列类条件需核对派生输入、掩码与门控上下文差集，'
             + _audit_hint(summary, ('ranker', 'ablation', 'feature', 'm_')))
    L.append('')

    # 10 R/P
    L.append('## 10. R 覆盖诊断与 P 全流程\n')
    cov_rows_md = []
    for r in coverage_rows:
        cov_rows_md.append([
            r.get('id'), r.get('status'), r.get('pool_source'), r.get('compare_to') or '—',
            _f(r.get('turns'), 0), _f(r.get('positives_in_pool'), 0), _f(r.get('no_positive_turns'), 0),
            _f(r.get('recall150')), _f(r.get('reachable_ndcg10_upper')),
            _f(r.get('unique_positives'), 0), _f(r.get('lost_positives'), 0),
            _f(r.get('zero_padding_count'), 0), r.get('zero_padding_disclosed'),
            _f(r.get('supplement_relevant_docs'), 0),
            _f(r.get('supplement_to_A000_top100'), 0),
            _f(r.get('supplement_to_A111_top10'), 0),
            _f(r.get('supplement_to_A111_top1'), 0),
            r.get('reason') or '—',
        ])
    L.append(_md_table(['ID', '状态', '池定义', '参照', '轮数', '池内正例', '无正例轮', 'Recall@150',
                        '可达 nDCG@10 上限', '独占正例', '丢失正例', '零分补位数', '补位披露',
                        '补位相关文档', '入 A000 前100', '入 A111 前10', '入 A111 首位', '说明'], cov_rows_md))
    L.append('- R-base 对 R-dense 看混合补位；R-dense 对 R-current 看历史召回；R-base 对 R-lex 看 BM25 零分补位（须披露）；R-base 对 R-rrf 看 BGE 锁定。覆盖上限不是最终重排成绩。')
    if all(r.get('status') == 'missing' for r in coverage_rows) and coverage_rows:
        L.append('- 覆盖诊断当前全部缺失（未运行 cover 阶段）；未填估计值。')
    L.append('')
    prows = [r for r in main_rows if row_group.get(str(r.get('id')), {}).get('group') == 'P']
    if prows:
        L.append('**P：换池完整重跑（与固定百篇不可直接混算）**：\n')
        L.append(_md_table(['ID', '改动', '池', '状态', 'nDCG@10', '完整−本行', '效应', '95% 区间', 'Holm p', '说明'],
                           [[r.get('id'), row_group.get(str(r.get('id')), {}).get('change'),
                             r.get('pool'), r.get('status'), _f(r.get('ndcg10')),
                             _f(r.get('delta_to_full'), signed=True), _f(r.get('effect'), signed=True),
                             _f_ci(r), _fp(r.get('p_holm')), (r.get('reason') or '—')[:60]]
                            for r in prows]))
    L.append('- P 两行依赖 R-dense / R-rrf 覆盖与新 150→100 索引映射，须完整重训及重算四视角；未完成时保持 NA，不以旧百篇搬运。')
    L.append('')

    # 11 成本
    L.append('## 11. 成本、硬件与计划预算\n')
    gpu = (cfg.get('ablation') or {}).get('gpu_allocation') or {}
    L.append(f"- 项目分配硬件：{gpu.get('card_name')} 卡号 {gpu.get('indices')}（UUID {gpu.get('uuids')}）；"
             f"运行前须用 `nvidia-smi` 核对。本报告不启动 GPU，也不把计划预算写成实测。")
    measured_fields = tuple(COST_FIELDS) + ('fit_seconds', 'wall_seconds', 'cache_misses')
    measured_cost_rows = [r for r in cost_rows
                          if any(_as_float(r.get(f)) is not None for f in measured_fields)]
    if measured_cost_rows:
        L.append('\n**已实测成本行**（来源与缺失见 `reports/costs.csv`；只有 fit_seconds 时表示训练+打分的合并计时，未拆 train/inference）：\n')
        L.append(_md_table(['ID', '状态', 'train_s', 'inference_s', 'fit_s', 'gpu_h', 'scored_pairs',
                            'peak_mem', 'light_calls', 'cache_hits', '来源'],
                           [[r.get('id'), r.get('status'), _f(r.get('train_seconds')),
                             _f(r.get('inference_seconds')), _f(r.get('fit_seconds')),
                             _f(r.get('gpu_hours'), 4),
                             _f(r.get('scored_pairs'), 0), _f(r.get('peak_memory'), 1),
                             _f(r.get('light_calls'), 0), _f(r.get('cache_hits'), 0),
                             r.get('source')] for r in measured_cost_rows]))
    else:
        L.append('\n- 尚无任何条件记录实测 train/inference/gpu_hours/scored_pairs/peak_memory 成本；P0 缓存复算不新增前向，bench 阶段未完成时保持 NA。')
    pending_groups: dict[str, dict[str, Any]] = {}
    for r in cost_rows:
        if any(_as_float(r.get(f)) is not None for f in measured_fields):
            continue
        comp = str(r.get('compute'))
        g = pending_groups.setdefault(comp, {'count': 0, 'pairs': set(), 'hours': set(), 'budget': r.get('planned_budget')})
        g['count'] += 1
        if r.get('planned_scored_pairs') is not None:
            g['pairs'].add(_as_float(r.get('planned_scored_pairs')))
        if r.get('planned_gpu_hours') is not None:
            g['hours'].add(_as_float(r.get('planned_gpu_hours')))
    if pending_groups:
        L.append('\n**未测/未运行行的计划预算（仅预算说明，不是结果）**：\n')
        L.append(_md_table(['compute', '未测行数', '计划新增前向对', '计划 GPU 小时', '计划说明'],
                           [[comp, g['count'],
                             ', '.join(str(int(x)) if x is not None else 'NA' for x in sorted(g['pairs'])) or 'NA',
                             ', '.join(f'{x:g}' for x in sorted(g['hours'])) or 'NA',
                             g['budget']] for comp, g in pending_groups.items()]))
        L.append('- 完整逐行计划预算、字段缺失与来源见 `reports/costs.csv`；`planned_*` 列不参与实测成本统计。')
    L.append('- 固定成本协议：每域最多 10 段完整对话、种子 42、热身 10 轮、重复 3 次、交错次序；bench 阶段未实现/未运行时不得报告估计延迟。')
    L.append('')
    L.append(_fig_md(figures, 'fig_quality_vs_cost'))

    # 12 slices/cases
    L.append('## 12. 分层切片、领域与案例\n')
    L.append(f"- 逐域与逐折完整表：`reports/domain.csv`（{len(domain_rows)} 行）、`reports/fold.csv`（{len(fold_rows)} 行）；"
             f"逐切片完整表：`reports/slice.csv`（{len(slice_rows)} 行）。")
    a111_sl = slice_rows and {s: slice_by.get(('A111', s)) for s in SLICES} or {}
    a000_sl = slice_rows and {s: slice_by.get(('A000', s)) for s in SLICES} or {}
    if any(isinstance(v, Mapping) for v in a111_sl.values()) or any(isinstance(v, Mapping) for v in a000_sl.values()):
        srows_md = []
        for sl in SLICES:
            r1 = a111_sl.get(sl)
            r0 = a000_sl.get(sl)
            srows_md.append([
                sl, r1.get('status') if isinstance(r1, Mapping) else '未完成',
                _f((r1 or {}).get('turns'), 0) if isinstance(r1, Mapping) else '未完成',
                _f((r1 or {}).get('ndcg10')) if isinstance(r1, Mapping) else '未完成',
                _f((r1 or {}).get('delta_to_ref'), signed=True) if isinstance(r1, Mapping) else '未完成',
                _f((r0 or {}).get('ndcg10')) if isinstance(r0, Mapping) else '未完成',
            ])
        L.append('\n**A111 / A000 的预定义切片**（delta_to_ref=A111−A000 同切片）：\n')
        L.append(_md_table(['切片', 'A111 状态', '轮数', 'A111 nDCG@10', 'A111−A000', 'A000 nDCG@10'], srows_md))
    else:
        L.append('- 尚未找到任何切片产物（summary/audit/per-turn）；切片分析未完成。')
    slice_pairs = [('A111', 'A000', 'A111−A000'), ('A111', 'A101', 'A111−A101'),
                   ('A111', 'N-random', 'A111−N-random'),
                   ('H-lora-full', 'H-lora-last', 'H-lora-full−H-lora-last'),
                   ('A111', 'M-block', 'A111−M-block')]
    if slice_rows:
        d_rows = []
        for left, right, lab in slice_pairs:
            for sl in SLICES:
                le = slice_by.get((left, sl))
                re_ = slice_by.get((right, sl))
                lv = _as_float(le.get('ndcg10')) if isinstance(le, Mapping) else None
                rv = _as_float(re_.get('ndcg10')) if isinstance(re_, Mapping) else None
                if lv is None and rv is None:
                    continue
                d_rows.append([lab, sl,
                               _f(le.get('turns'), 0) if isinstance(le, Mapping) else '—',
                               _f(re_.get('turns'), 0) if isinstance(re_, Mapping) else '—',
                               _f(lv), _f(rv), _f((lv - rv) if lv is not None and rv is not None else None, signed=True)])
        if d_rows:
            L.append('\n**核心对照按切片差值（左−右）**：\n')
            L.append(_md_table(['对照', '切片', '左轮数', '右轮数', '左 nDCG@10', '右 nDCG@10', '差值'], d_rows))
    L.append('')
    L.append(_fig_md(figures, 'fig_slice_first_vs_followup'))
    L.append('### 12.1 案例（只保留中文概述、索引与必要数值）\n')
    if cases.get('present'):
        L.append(f"- 案例文件：{len(cases.get('files') or [])} 个；共 {cases.get('count')} 条（报告最多展示 20 条）。")
        items = list(cases.get('items') or [])[:20]
        if items:
            L.append(_md_table(['case_id', '对照', '类别', '域', '对话', '轮', 'delta', '左', '右', '说明', '已复核', '回退'],
                               [[c.get('case_id'), c.get('contrast'), c.get('kind'), c.get('domain'),
                                 c.get('conversation'), c.get('turn'), _f(c.get('delta'), signed=True),
                                 _f(c.get('ndcg_left')), _f(c.get('ndcg_right')),
                                 (c.get('note') or '—')[:80], c.get('reviewed'), c.get('fallback')]
                                for c in items]))
        else:
            L.append('- 案例文件存在但未解析出案例条目。')
        L.append('- 原始查询、历史文本、完整标注和逐轮预测保留在服务器 `audit/`；未在报告中转储。')
    else:
        L.append('- 未找到案例产物（`extract_cases` 未完成或未落盘）；不编写虚构案例。计划的随机对照与人工复核需在完成后补充。')
    L.append('')

    # 13 incomplete / resume
    L.append('## 13. 未完成项、失败项与恢复命令\n')
    st_counts = summary.get('status_counts') or {}
    L.append(f"- 状态计数（87 条）：{st_counts}")
    not_done = [r for r in main_rows if r.get('status') not in done_states]
    if not_done:
        for prio in C.PRIORITY_ORDER:
            pr = [r for r in not_done if r.get('priority') == prio]
            if not pr:
                continue
            parts = []
            for st in STATUS_VALUES:
                if st in done_states:
                    continue
                ids = [str(r['id']) for r in pr if r.get('status') == st]
                if ids:
                    parts.append(f"{st}: {', '.join(ids)}")
            L.append(f"- **{prio} 未完成 {len(pr)} 行**：" + '；'.join(parts))
        failed_rows = [r for r in main_rows if r.get('status') == 'failed']
        if failed_rows:
            L.append('\n**失败项与原因**：\n')
            L.append(_md_table(['ID', '状态', '原因'],
                               [[r.get('id'), r.get('status'), r.get('reason') or '见 tasks/ledger']
                                for r in failed_rows]))
    else:
        L.append('- 全部 82 个排序条件已完成（以状态表为准）。')
    if (summary.get('missing') or {}).get('coverage_missing'):
        L.append(f"- 覆盖诊断缺失：{', '.join(summary['missing']['coverage_missing'])}")
    if anchors.get('missing') or anchors.get('mismatched'):
        L.append(f"- 锚点未通过/缺失：missing={anchors.get('missing')}；mismatched={anchors.get('mismatched')}")
    if summary.get('unverified_items'):
        L.append('- 未核验/未完成清单：')
        for item in summary.get('unverified_items') or []:
            L.append(f"  - {item}")
    fig_skips = [f for f in figures if f.get('status') != 'generated']
    if fig_skips:
        L.append('\n**未绘制图及原因**：\n')
        L.append(_md_table(['图', '原因'], [[f.get('name'), f.get('reason')] for f in fig_skips]))
    if summary.get('loader_warnings'):
        L.append('\n**加载/解析警告**：\n')
        for w in summary.get('loader_warnings') or []:
            L.append(f"- {w}")

    # resume commands
    root_arg = root_disp
    cmds: list[str] = []
    if not_done:
        by_compute: dict[str, list[str]] = defaultdict(list)
        for r in not_done:
            by_compute[str(row_group.get(str(r['id']), {}).get('compute'))].append(str(r['id']))
        cov_miss = (summary.get('missing') or {}).get('coverage_missing') or []
        if cov_miss:
            cmds.append(f'CUDA_VISIBLE_DEVICES="" bash scripts/run_top100_ablation.sh --root {root_arg} --stage cover --resume')
        cached = by_compute.get('cached') or []
        if cached:
            cmds.append('CUDA_VISIBLE_DEVICES="" bash scripts/run_top100_ablation.sh --root '
                        f'{root_arg} --stage predict --ids {",".join(cached)} --resume')
        hist = by_compute.get('history_forward') or []
        if hist:
            cmds.append('CUDA_VISIBLE_DEVICES=<GPU_ID> bash scripts/run_top100_ablation.sh --root '
                        f'{root_arg} --stage history --variants none last --kinds plain lora --resume  # 先 nvidia-smi 核对项目卡')
            cmds.append('CUDA_VISIBLE_DEVICES="" bash scripts/run_top100_ablation.sh --root '
                        f'{root_arg} --stage predict --ids {",".join(hist)} --resume')
        adapter = by_compute.get('adapter_refit') or []
        if adapter:
            cmds.append('CUDA_VISIBLE_DEVICES=<GPU_ID> bash scripts/run_top100_ablation.sh --root '
                        f'{root_arg} --stage fit-score --ids {",".join(adapter)} --fold 0 --resume  # 依次 fold 0..4；每折前后核对 GPU/预算')
        ranker = by_compute.get('ranker_refit') or []
        if ranker:
            cmds.append('CUDA_VISIBLE_DEVICES=<GPU_ID> bash scripts/run_top100_ablation.sh --root '
                        f'{root_arg} --stage fit-score --ids {",".join(ranker)} --fold 0 --resume  # 依次 fold 0..4')
        full = by_compute.get('full_pipeline') or []
        if full:
            cmds.append('# P 行需完整换池重跑实现；未实现前不可用旧百篇缓存代替：')
            cmds.append(f'CUDA_VISIBLE_DEVICES="" bash scripts/run_top100_ablation.sh --root {root_arg} '
                        f'--stage predict --ids {",".join(full)} --resume')
        cmds.extend([
            f'bash scripts/run_top100_ablation.sh --root {root_arg} --stage seal --batch <batch>',
            f'bash scripts/run_top100_ablation.sh --root {root_arg} --stage evaluate --batch <batch>',
            f'bash scripts/run_top100_ablation.sh --root {root_arg} --stage report',
        ])
        L.append('\n**可恢复命令（仅列出，不在报告生成时执行）**：\n')
        for cmd in cmds:
            L.append(f'```bash\n{cmd}\n```')
    else:
        L.append('\n- 无未完成排序/覆盖项；可用 `--stage evaluate --batch <batch>` 复算与 `--stage report` 重生成报告。')
        L.append(f'```bash\nbash scripts/run_top100_ablation.sh --root {root_arg} --stage report\n```')
    L.append('')

    # 14 reproduction
    L.append('## 14. 复现命令与文件索引\n')
    for cmd in summary.get('reproduction_commands') or []:
        L.append(f'- `{cmd}`')
    L.append('')
    L.append('主要文件：`reports/status.csv`、`reports/main.csv`、`reports/main.json`、`reports/contrasts.csv`、'
             '`reports/domain.csv`、`reports/fold.csv`、`reports/slice.csv`、`reports/interactions.csv`、'
             '`reports/costs.csv`、`reports/coverage.csv`、`reports/summary.json`、`reports/report.md` 与 `reports/figures/`。')
    L.append('')

    # 15 limitations
    L.append('## 15. 局限\n')
    for lim in summary.get('limitations') or []:
        L.append(f'- {lim}')
    L.append('')
    return '\n'.join(L) + '\n'


# --------------------------------------------------------------------------- 总入口

def write_all_reports(root: Path | str, cfg: Mapping[str, Any], *,
                      completed: Any = None, contrasts: Any = None, coverage: Any = None,
                      out_prefix: Path | str | None = None,
                      make_figures: bool = True) -> dict[str, Any]:
    """生成全部 §11.2 报告产物（原子写）；返回路径与 summary（JSON 可序列化）。

    - ``completed`` / ``contrasts`` 缺省时尝试调用独立评测核心 ``evaluation.top100_ablation``；
      不可用或失败时记录 warning 并按未完成处理，不伪造数值；
    - ``coverage`` 可为原始字典、路径或 None；None 时在 root 下查找 ``reports/coverage_raw.json``、
      ``coverage/*.json``；
    - ``out_prefix`` 为输出目录（默认 ``<root>/reports``；相对路径按当前工作目录解析）；
    - ``make_figures=False`` 时跳过绘图并在 summary 记录原因；缺少 matplotlib 时默认抛清晰错误。
    """
    root = Path(root)
    warnings: list[str] = []
    if out_prefix is None:
        out_dir = (root / 'reports')
    else:
        p = Path(out_prefix)
        out_dir = p if p.is_absolute() else (Path.cwd() / p)
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = out_dir / 'figures'

    if completed is None:
        raw_completed: Any = _default_completed(root, cfg, warnings)
    else:
        raw_completed = completed
    completed_for_stats = raw_completed if isinstance(raw_completed, Mapping) else completed
    completed_norm = normalize_completed(cfg, raw_completed)
    if contrasts is None:
        raw_contrasts = _default_contrasts(root, cfg, completed_for_stats, warnings)
    else:
        raw_contrasts = contrasts
    _, contrast_extras = _normalize_contrast_payload(raw_contrasts)

    status_raw = status_table(root, cfg)
    statuses_map = merge_status_rows(cfg, status_raw, completed_norm)
    coverage_rows = build_coverage_table(root, cfg, coverage, warnings)
    # 显式传入的 coverage 字典/路径也要反映到状态表与成本表
    for cr in coverage_rows:
        rid = str(cr.get('id'))
        st = str(cr.get('status') or '')
        if rid not in statuses_map:
            continue
        base = statuses_map[rid]
        if st in ('complete', 'passed_audit', 'partial', 'failed', 'running'):
            if base.get('status') == 'unrun' or (st == 'failed' and base.get('status') != 'failed'):
                base['status'] = st
            if cr.get('turns') is not None and base.get('turns') is None:
                base['turns'] = cr.get('turns')
            if cr.get('domains_reported') is not None:
                base['domains'] = max(int(base.get('domains') or 0), int(cr['domains_reported']))
            if not base.get('reason') and cr.get('reason'):
                base['reason'] = cr.get('reason')
    statuses = list(statuses_map.values())
    identities = _run_identities(root, cfg, warnings)

    cost_rows = build_costs_table(root, cfg, statuses=statuses, warnings=warnings)
    contrast_rows = build_contrasts_table(cfg, completed_norm, raw_contrasts)
    main_rows = build_main_table(cfg, completed_norm, statuses, contrast_rows,
                                 cost_rows, identities)
    domain_rows = build_domain_table(cfg, completed_norm, contrast_rows)
    fold_rows = build_fold_table(cfg, completed_norm)
    slice_data, slice_sources = load_all_slices(root, cfg, completed_norm, warnings)
    slice_rows = build_slice_table(root, cfg, completed_norm, slice_data, warnings)
    interaction_rows = build_interactions_table(cfg, completed_norm, contrast_rows)
    anchors = verify_anchors_report(cfg, completed_norm)
    cases = load_cases(root, cfg, warnings)
    audit_files = _list_review_files(root, ('audit', 'checks'))

    table_paths: dict[str, Path] = {
        'status': out_dir / 'status.csv',
        'main': out_dir / 'main.csv',
        'main_json': out_dir / 'main.json',
        'contrasts': out_dir / 'contrasts.csv',
        'domain': out_dir / 'domain.csv',
        'fold': out_dir / 'fold.csv',
        'slice': out_dir / 'slice.csv',
        'interactions': out_dir / 'interactions.csv',
        'costs': out_dir / 'costs.csv',
        'coverage': out_dir / 'coverage.csv',
        'summary': out_dir / 'summary.json',
        'report': out_dir / 'report.md',
        'figures_dir': figures_dir,
    }
    # 先原子写出所有表格，保证即使绘图缺依赖也有可用表
    _write_csv(table_paths['status'], STATUS_COLUMNS, statuses)
    _write_csv(table_paths['main'], MAIN_COLUMNS, main_rows)
    atomic_json(table_paths['main_json'], _clean_json(main_rows))
    _write_csv(table_paths['contrasts'], CONTRAST_COLUMNS, contrast_rows)
    _write_csv(table_paths['domain'], DOMAIN_COLUMNS, domain_rows)
    _write_csv(table_paths['fold'], FOLD_COLUMNS, fold_rows)
    _write_csv(table_paths['slice'], SLICE_COLUMNS, slice_rows)
    _write_csv(table_paths['interactions'], INTERACTION_COLUMNS, interaction_rows)
    _write_csv(table_paths['costs'], COST_COLUMNS, cost_rows)
    _write_csv(table_paths['coverage'], COVERAGE_COLUMNS, coverage_rows)

    if make_figures:
        figures = generate_figures(cfg, figures_dir, main_rows, contrast_rows, slice_rows,
                                   cost_rows, interaction_rows, contrast_extras)
    else:
        figures = [_fig_entry(name, 'skipped', 'figures_disabled')
                   for name in REQUIRED_FIGURES + ('fig_s_seed_repeats',)]

    summary = _build_summary(
        cfg, root, out_dir, table_paths, statuses, main_rows, contrast_rows,
        coverage_rows, cost_rows, anchors, figures, cases, identities, warnings, audit_files)
    root_disp = str(root) if not root.is_absolute() else _display_path(root)
    summary['root'] = root_disp
    summary['root_abs'] = str(root.resolve())
    summary['reports_dir'] = _display_path(out_dir, root)
    summary['reports_dir_abs'] = str(out_dir)
    summary['tables']['summary_json']['exists'] = True
    summary['tables']['report_md']['exists'] = True
    summary['tables']['figures_dir']['exists'] = figures_dir.is_dir()
    summary['figures_dir'] = _display_path(figures_dir, root)
    summary['loader_warnings'] = list(dict.fromkeys(str(w) for w in warnings))
    summary = _clean_json(summary)

    md = _render_markdown(cfg, summary, main_rows, contrast_rows, domain_rows, fold_rows,
                          slice_rows, interaction_rows, cost_rows, coverage_rows, cases, out_dir)
    _write_text(table_paths['report'], md)
    atomic_json(table_paths['summary'], summary)

    paths_abs = {k: str(Path(v).resolve()) for k, v in table_paths.items()}
    # 便于调用的别名（同一文件）
    for alias, key in (
        ('status_csv', 'status'), ('main_csv', 'main'), ('contrasts_csv', 'contrasts'),
        ('domain_csv', 'domain'), ('fold_csv', 'fold'), ('slice_csv', 'slice'),
        ('interactions_csv', 'interactions'), ('costs_csv', 'costs'),
        ('coverage_csv', 'coverage'), ('summary_json', 'summary'), ('report_md', 'report'),
    ):
        paths_abs.setdefault(alias, paths_abs.get(key, ''))
    for name in ('status.csv', 'main.csv', 'main.json', 'contrasts.csv', 'domain.csv',
                 'fold.csv', 'slice.csv', 'interactions.csv', 'costs.csv', 'coverage.csv',
                 'summary.json', 'report.md'):
        key = name.replace('.csv', '').replace('.json', '_json').replace('.md', '')
        if key in paths_abs:
            paths_abs.setdefault(name, paths_abs[key])
    return {
        'schema': SCHEMA_SUMMARY,
        'root': str(root),
        'root_abs': str(root.resolve()),
        'reports_dir': str(out_dir),
        'paths': paths_abs,
        'figures_dir': str(figures_dir.resolve()),
        'figures': [dict(f) for f in figures],
        'summary': summary,
        'counts': summary.get('counts'),
        'anchors': summary.get('anchors'),
        'warnings': summary.get('loader_warnings'),
        'missing': summary.get('missing'),
        'tables': summary.get('tables'),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='RETECO 2a 最佳方案消融报告（Train OOF；不读取 Dev 标签或预测）')
    p.add_argument('--root', required=True, help='消融运行根（如 runs/local-only-top100-ablation-...）')
    p.add_argument('--config', default=str(C.DEFAULT_CONFIG), help='消融配置 JSON')
    p.add_argument('--coverage-raw', default=None,
                   help='覆盖诊断原始 JSON（缺省自动查找 <root>/reports/coverage_raw.json 与 coverage/）')
    p.add_argument('--out-prefix', default=None,
                   help='输出目录（默认 <root>/reports；相对路径按当前工作目录解析）')
    p.add_argument('--no-figures', action='store_true', help='跳过绘图（summary 记录 figures_disabled）')
    return p


def cli_main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = C.load_config(args.config)
    out = write_all_reports(
        args.root, cfg, coverage=args.coverage_raw, out_prefix=args.out_prefix,
        make_figures=not args.no_figures)
    print(json.dumps({
        'schema': out['schema'],
        'root': out['root'],
        'reports_dir': out['reports_dir'],
        'paths': out['paths'],
        'figures': out['figures'],
        'status_counts': (out.get('counts') or {}).get('by_status'),
        'warnings': out.get('warnings'),
    }, ensure_ascii=False, indent=2))
    return 0


__all__ = [
    'SCHEMA_SUMMARY', 'STATUS_VALUES', 'FAMILY_ORDER', 'SLICES', 'MAIN_COLUMNS',
    'CONTRAST_COLUMNS', 'DOMAIN_COLUMNS', 'FOLD_COLUMNS', 'SLICE_COLUMNS',
    'INTERACTION_COLUMNS', 'COST_COLUMNS', 'COVERAGE_COLUMNS', 'STATUS_COLUMNS',
    'FIGURE_CAPTIONS_ZH', 'REQUIRED_FIGURES', 'PUBLIC_DEV_REFERENCE',
    'utc_now', 'normalize_completed', 'merge_status_rows', 'status_table',
    'build_contrasts_table', 'build_main_table', 'build_domain_table',
    'build_fold_table', 'load_all_slices', 'build_slice_table',
    'build_interactions_table', 'build_coverage_table', 'build_costs_table',
    'verify_anchors_report', 'load_cases', 'generate_figures',
    'write_all_reports', 'build_parser', 'cli_main',
]


if __name__ == '__main__':
    raise SystemExit(cli_main())
