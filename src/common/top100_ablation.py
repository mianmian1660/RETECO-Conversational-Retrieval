"""RETECO 2a 最佳方案消融：配置、矩阵校验、只读来源核验与统一输入加载。

做什么：
- 读取并校验 `configs/top100_ablation.json`：82 个排序条件、5 个覆盖诊断、
  defaults + 每行 override 浅覆盖（数组整体替换、null 表示禁用）、固定检验族与计数；
- 记录随附实验矩阵的 SHA-256，并在本地存在矩阵文件时逐项核对配置与矩阵一致；
- 校验旧只读来源 S/R：配置哈希、折分哈希、历史封存清单与文件哈希、旧 Train seal
  （显式按历史提交绑定，不要求当前 HEAD 等于旧提交）、缓存数量与关键数组形状；
- 提供 train OOF 固定池条件所需输入的只读加载与校验：baseline（S）、adapter_t（R）、
  views（R）、loss_fused 折扣分支（R）与 lgbm_replay 种子分数（R）；
- 原子写与签名工具，供 pipeline 与独立评测共用。

关键约束：
- 只读 source_root；绝不读取 Dev 标签或 Dev 预测来构造 Train OOF 条件；
- 旧封存核验只按配置显式记录的历史 Git SHA/哈希校验，绝不伪造 HEAD 或改写旧 seal；
- 所有不一致都抛出 ValueError/FileNotFoundError，不静默跳过。
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.joint import (  # noqa: E402
    REPO,
    atomic_json,
    atomic_npz,
    atomic_write_bytes,
    candidate_order_hash,
    enforce_offline_env,
    fingerprint,
    fold_assignment,
    load_folds,
    queries,
    query_keys_hash,
    read_json,
    sha256_file,
)
from common import top100 as T  # noqa: E402

SCHEMA_CONFIG = 'top100-ablation-config-v1'
DEFAULT_CONFIG = REPO / 'configs/top100_ablation.json'
ROOT_PREFIX = 'runs/local-only-top100-ablation'
SOURCE_ROOT_NAMES = ('S', 'R')
VIEW_KEYS = ('U', 'C', 'A', 'Q')
DEFAULT_VIEW_IDS = {
    'U': 'query_only',
    'C': 'current_chunk',
    'A': 'author_prompt',
    'Q': 'qwen_check',
}
ALL_VIEW_IDS = ('query_only', 'current_chunk', 'author_prompt', 'qwen_check')
PRIORITY_ORDER = ('P0', 'P1', 'P2', 'P3')
COMPUTE_TYPES = ('cached', 'history_forward', 'adapter_refit', 'ranker_refit', 'full_pipeline')
COVERAGE_COMPUTE = 'coverage_only'
BASE_DEPTH = 100
POOL_SIZE = 150
FIXED_POOL = 'fixed100'
REBUILD_POOL = 'rebuild150to100'
FAMILY_ORDER = ('legacy_removals', 'planned_mechanisms', 'exploratory')
FAMILY_SIZES = {'legacy_removals': 3, 'planned_mechanisms': 4, 'exploratory': 74}
OVERRIDE_KEYS = (
    'wD', 'wT', 'wE', 'setrank_weight', 'lgbm_weight', 'ranker_seeds',
    'auxiliary_loss', 'adapter_seed', 'negative_policy', 'adapter_pair_history',
    'adapter_support', 'adapter_norm', 'view_support', 'view_norm', 'views',
    'view_denominator', 'clipT', 'clipE', 'residualT', 'residualE',
    'movable_prefix', 'rank_only', 'ranker_ablation', 'pool_source',
    'retrain_all_downstream', 'history',
)

BATCHES: dict[str, tuple[str, ...]] = {
    'anchors': ('A111', 'A000', 'A101', 'A110', 'A011'),
    'A': ('A111', 'A000', 'A101', 'A110', 'A011', 'A100', 'A010', 'A001'),
    'P0': (),  # 从 priority 动态展开
    'P1': (),
    'P2': (),
    'P3': (),
}


def utc_now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def load_config(path: Path | str | None = None) -> dict:
    p = Path(path) if path is not None else DEFAULT_CONFIG
    if not p.is_file():
        raise FileNotFoundError(f'缺少消融配置: {p}')
    cfg = read_json(p)
    cfg['_config_path'] = str(p)
    return cfg


def strip_private(cfg: Mapping[str, Any]) -> dict:
    return {k: v for k, v in cfg.items() if not str(k).startswith('_')}


def config_raw_sha(path: Path | str | None = None, cfg: Mapping[str, Any] | None = None) -> str:
    candidates: list[Path] = []
    if path is not None:
        candidates.append(Path(path))
    if cfg is not None and cfg.get('_config_path'):
        candidates.append(Path(str(cfg['_config_path'])))
    if not candidates:
        candidates.append(DEFAULT_CONFIG)
    for p in candidates:
        if p.is_file():
            return sha256_file(p)
    raise FileNotFoundError(f'找不到配置文件以计算原始 SHA: {candidates}')


def config_canonical_sha(cfg: Mapping[str, Any]) -> str:
    return fingerprint(strip_private(cfg))


def resolution_config_path(cfg: Mapping[str, Any]) -> Path:
    return Path(str(cfg.get('_config_path') or DEFAULT_CONFIG))


def legacy_config(cfg: Mapping[str, Any]) -> dict:
    """返回旧公共加载器可读的配置视图（补齐 candidate/folds/domains 等字段）。"""
    out = copy.deepcopy(dict(cfg))
    out.pop('_config_path', None)
    return out


def ranking_rows(cfg: Mapping[str, Any]) -> list[dict]:
    rows = cfg.get('ranking')
    if not isinstance(rows, list):
        raise ValueError('配置缺少 ranking 列表')
    return rows


def coverage_rows(cfg: Mapping[str, Any]) -> list[dict]:
    rows = cfg.get('coverage_only')
    if not isinstance(rows, list):
        raise ValueError('配置缺少 coverage_only 列表')
    return rows


def all_rows(cfg: Mapping[str, Any]) -> list[dict]:
    return list(ranking_rows(cfg)) + list(coverage_rows(cfg))


def row_index(cfg: Mapping[str, Any]) -> dict[str, dict]:
    index: dict[str, dict] = {}
    for row in all_rows(cfg):
        rid = str(row['id'])
        if rid in index:
            raise ValueError(f'条件 ID 重复: {rid}')
        index[rid] = row
    return index


def row_by_id(cfg: Mapping[str, Any], row_id: str) -> dict:
    idx = row_index(cfg)
    if row_id not in idx:
        raise KeyError(f'未知条件 ID: {row_id}')
    return idx[row_id]


def resolve_params(cfg: Mapping[str, Any], row: Mapping[str, Any]) -> dict:
    """defaults 加该行 override 浅覆盖；数组整体替换，null 表示禁用指定项。"""
    params = copy.deepcopy(cfg['defaults'])
    overrides = row.get('override') or {}
    if not isinstance(overrides, Mapping):
        raise ValueError(f'{row.get("id")}: override 必须为对象')
    unknown = sorted(set(overrides) - set(params))
    if unknown:
        raise ValueError(f'{row.get("id")}: override 含未知参数 {unknown}')
    for key, value in overrides.items():
        if key not in OVERRIDE_KEYS:
            raise ValueError(f'{row.get("id")}: override 参数未登记 {key}')
        params[key] = copy.deepcopy(value)
    _validate_params(str(row.get('id')), params)
    return params


def _validate_params(rid: str, p: Mapping[str, Any]) -> None:
    for key in ('wD', 'wT', 'wE', 'setrank_weight', 'lgbm_weight'):
        v = p.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f'{rid}: 参数 {key} 必须为有限数值，收到 {v!r}')
    views = p.get('views')
    if not isinstance(views, list) or any(v not in VIEW_KEYS for v in views) or len(views) != len(set(views)):
        raise ValueError(f'{rid}: views 必须是 {VIEW_KEYS} 的无重复子集列表，收到 {views!r}')
    denom = p.get('view_denominator')
    if isinstance(denom, bool) or not isinstance(denom, int) or denom < 1:
        raise ValueError(f'{rid}: view_denominator 必须为正整数，收到 {denom!r}')
    for key in ('adapter_support', 'adapter_norm', 'view_support', 'view_norm', 'movable_prefix'):
        v = p.get(key)
        if isinstance(v, bool) or not isinstance(v, int) or v < 1 or v > BASE_DEPTH:
            raise ValueError(f'{rid}: {key} 必须在 1..{BASE_DEPTH}，收到 {v!r}')
    for key in ('clipT', 'clipE'):
        v = p.get(key)
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or float(v) <= 0):
            raise ValueError(f'{rid}: {key} 必须为 null 或正数，收到 {v!r}')
    for key in ('residualT', 'residualE', 'retrain_all_downstream'):
        if not isinstance(p.get(key), bool):
            raise ValueError(f'{rid}: {key} 必须为布尔值')
    for key in ('adapter_seed', 'adapter_pair_history', 'negative_policy', 'history'):
        if p.get(key) is None:
            raise ValueError(f'{rid}: {key} 不能为空')
    if p.get('auxiliary_loss') not in ('discount_pair', 'first_hit'):
        raise ValueError(f'{rid}: auxiliary_loss 非法: {p.get("auxiliary_loss")!r}')
    if p.get('rank_only') not in (None, 'plain', 'lora'):
        raise ValueError(f'{rid}: rank_only 非法: {p.get("rank_only")!r}')
    if p.get('ranker_ablation') not in (None, 'block', 'gate', 'memory', 'answer', 'prior', 'anchor'):
        raise ValueError(f'{rid}: ranker_ablation 非法: {p.get("ranker_ablation")!r}')
    seeds = p.get('ranker_seeds')
    if not isinstance(seeds, list) or not seeds or any(isinstance(s, bool) or not isinstance(s, int) for s in seeds):
        raise ValueError(f'{rid}: ranker_seeds 必须为非空整数列表')
    if p.get('movable_prefix', BASE_DEPTH) != BASE_DEPTH and p.get('rank_only') is None:
        # K-lock 允许前缀锁定；其它行若显式改 movable_prefix 也允许，但必须 1..100（已校验）
        pass


def validate_config(cfg: Mapping[str, Any], *, matrix_path: Path | str | None = None,
                    strict_matrix: bool = True) -> dict:
    """校验配置计数、ID、override、检验族与矩阵哈希；返回审计摘要。"""
    if cfg.get('schema') != SCHEMA_CONFIG:
        raise ValueError(f'配置 schema 错误: {cfg.get("schema")!r}')
    ranking = ranking_rows(cfg)
    coverage = coverage_rows(cfg)
    if len(ranking) != int(cfg.get('ablation', {}).get('expected_ranking_rows', 82)):
        raise ValueError(f'ranking 行数 {len(ranking)} != 82')
    if len(coverage) != 5:
        raise ValueError(f'coverage_only 行数 {len(coverage)} != 5')
    ids = [str(r['id']) for r in ranking]
    cov_ids = [str(r['id']) for r in coverage]
    if len(ids) != len(set(ids)):
        raise ValueError('ranking ID 存在重复')
    if len(cov_ids) != len(set(cov_ids)):
        raise ValueError('coverage_only ID 存在重复')
    if set(ids) & set(cov_ids):
        raise ValueError('ranking 与 coverage_only ID 重叠')
    # priority / compute 计数
    prio_counts: dict[str, int] = {}
    comp_counts: dict[str, int] = {}
    for row in ranking:
        rid = str(row['id'])
        prio = str(row.get('priority'))
        comp = str(row.get('compute'))
        if prio not in PRIORITY_ORDER:
            raise ValueError(f'{rid}: priority 非法 {prio!r}')
        if comp not in COMPUTE_TYPES:
            raise ValueError(f'{rid}: compute 非法 {comp!r}')
        prize = (row.get('pool') == FIXED_POOL)
        if comp == 'full_pipeline' and row.get('pool') != REBUILD_POOL:
            raise ValueError(f'{rid}: full_pipeline 必须使用 {REBUILD_POOL} 池')
        if comp in ('cached', 'history_forward', 'adapter_refit', 'ranker_refit') and not prize:
            raise ValueError(f'{rid}: {comp} 必须为固定池条件')
        prio_counts[prio] = prio_counts.get(prio, 0) + 1
        comp_counts[comp] = comp_counts.get(comp, 0) + 1
        if row.get('compare_to') is not None and str(row['compare_to']) not in set(ids):
            raise ValueError(f'{rid}: compare_to={row.get("compare_to")!r} 不存在')
        resolve_params(cfg, row)
    expected_prio = cfg.get('counts', {}).get('by_priority', {})
    if prio_counts != {k: int(v) for k, v in expected_prio.items()}:
        raise ValueError(f'priority 计数不一致: {prio_counts} != {expected_prio}')
    expected_comp = cfg.get('counts', {}).get('by_compute', {})
    if comp_counts != {k: int(v) for k, v in expected_comp.items()}:
        raise ValueError(f'compute 计数不一致: {comp_counts} != {expected_comp}')
    # 覆盖条件池
    for row in coverage:
        if row.get('compute') != COVERAGE_COMPUTE:
            raise ValueError(f'{row.get("id")}: coverage compute 非法')
        if row.get('compare_to') is not None and str(row['compare_to']) not in set(cov_ids):
            raise ValueError(f'{row.get("id")}: compare_to 不存在')
    # 统计族
    stats = cfg.get('statistics') or {}
    fams = stats.get('family_members_by_row') or {}
    if set(fams) != set(FAMILY_ORDER):
        raise ValueError(f'检验族集合错误: {sorted(fams)}')
    for fam, members in fams.items():
        if len(members) != FAMILY_SIZES[fam]:
            raise ValueError(f'{fam} 成员数 {len(members)} != {FAMILY_SIZES[fam]}')
        if len(members) != len(set(members)):
            raise ValueError(f'{fam} 成员重复')
        for mid in members:
            if mid not in set(ids):
                raise ValueError(f'{fam}: 成员 {mid} 不存在')
    # 方向/效应字段：除 A111 外每行应给出 effect_left/right（矩阵约定）
    for row in ranking:
        rid = str(row['id'])
        if rid == 'A111':
            if row.get('effect_left') not in (None,):
                raise ValueError('A111 不应有 effect_left')
            continue
        if row.get('effect_left') not in set(ids) or row.get('effect_right') not in set(ids):
            raise ValueError(f'{rid}: effect_left/effect_right 必须指向已知行')
    # 参考锚点
    anchors = cfg.get('ablation', {}).get('reference_anchors', {})
    if set(anchors) != {'A111', 'A000', 'A101', 'A110', 'A011'}:
        raise ValueError('reference_anchors 必须为五个锚点')
    for rid, vals in anchors.items():
        row = next(r for r in ranking if str(r['id']) == rid)
        if abs(float(row.get('reference_ndcg10', 'nan')) - float(vals['ndcg10'])) > 1e-12:
            raise ValueError(f'{rid}: reference_ndcg10 与锚点表不一致')
    # 矩阵文件核对（本地存在时）
    matrix_info: dict[str, Any] = {'path': (cfg.get('matrix_source') or {}).get('path'),
                                   'recorded_sha256': (cfg.get('matrix_source') or {}).get('sha256')}
    mpath = Path(matrix_path) if matrix_path is not None else REPO / str(
        (cfg.get('matrix_source') or {}).get('path', 'docs/最佳方案消融实验矩阵.json'))
    if mpath.is_file():
        actual_sha = sha256_file(mpath)
        matrix_info['actual_sha256'] = actual_sha
        if actual_sha != matrix_info['recorded_sha256']:
            raise ValueError(f'随附矩阵哈希不一致: {actual_sha} != {matrix_info["recorded_sha256"]}')
        if strict_matrix:
            matrix = read_json(mpath)
            for key in ('fixed_winner', 'winner_source_id', 'no_new_dev', 'source', 'design',
                        'defaults', 'view_key', 'negative_control_folds', 'statistics',
                        'priority_order', 'counts', 'ranking', 'coverage_only'):
                cfg_value = cfg.get(key)
                cfg_value = strip_private(cfg_value) if isinstance(cfg_value, Mapping) else cfg_value
                if matrix.get(key) != cfg_value:
                    raise ValueError(f'配置与随附矩阵字段不一致: {key}')
            matrix_info['matched'] = True
    else:
        matrix_info['present'] = False
    return {
        'schema': 'top100-ablation-config-audit-v1',
        'config_raw_sha256': config_raw_sha(cfg=cfg),
        'config_canonical_sha256': config_canonical_sha(cfg),
        'ranking_rows': len(ranking),
        'coverage_rows': len(coverage),
        'priority_counts': prio_counts,
        'compute_counts': comp_counts,
        'families': {k: list(v) for k, v in fams.items()},
        'matrix': matrix_info,
        'validated_utc': utc_now(),
    }


def select_rows(cfg: Mapping[str, Any], ids: Sequence[str] | None = None,
                priority: str | None = None, group: str | None = None,
                batch: str | None = None, include_coverage: bool = False) -> list[dict]:
    """按 --ids / --priority / --group / --batch 选择行；保持矩阵顺序。"""
    rows = list(ranking_rows(cfg))
    if include_coverage:
        rows += coverage_rows(cfg)
    idx = {str(r['id']): r for r in rows}
    if batch:
        if batch in ('P0', 'P1', 'P2', 'P3'):
            rows = [r for r in rows if r.get('priority') == batch]
        elif batch == 'all':
            pass
        elif batch == 'coverage':
            rows = coverage_rows(cfg)
        else:
            members = BATCHES.get(batch)
            if members is None:
                if not ids:
                    raise ValueError(f'未知 batch: {batch}')
                # 允许以任意字符串作为自定义封存批次名，此时由 --ids 选定行
            else:
                rows = [r for r in rows if str(r['id']) in set(members)]
    if priority:
        for p in str(priority).split(','):
            p = p.strip()
            if p not in PRIORITY_ORDER:
                raise ValueError(f'未知 priority: {p}')
        want = {x.strip() for x in str(priority).split(',')}
        rows = [r for r in rows if str(r.get('priority')) in want]
    if group:
        rows = [r for r in rows if str(r.get('group')) == str(group)]
    if ids:
        chosen: list[str] = []
        for part in ids:
            for token in str(part).replace(' ', ',').split(','):
                if token.strip():
                    chosen.append(token.strip())
        unknown = [t for t in chosen if t not in idx]
        if unknown:
            raise KeyError(f'未知条件 ID: {unknown}')
        selected = []
        for row in rows:
            if str(row['id']) in set(chosen):
                selected.append(row)
        missing = [t for t in chosen if t not in {str(r['id']) for r in selected}]
        if missing:
            raise ValueError(f'所选 ID 不在当前批次/过滤条件中: {missing}')
        rows = selected
    return rows


def batch_members(cfg: Mapping[str, Any], batch: str) -> list[str]:
    return [str(r['id']) for r in select_rows(cfg, batch=batch, include_coverage=(batch == 'coverage'))]


# --------------------------------------------------------------------------- 只读来源核验

def source_roots(cfg: Mapping[str, Any]) -> tuple[Path, Path]:
    src = cfg.get('source') or {}
    S = (REPO / str(src['S']['root'])).resolve()
    R = (REPO / str(src['R']['root'])).resolve()
    return S, R


def _check_frozen_sidecar(root: Path) -> tuple[dict, str]:
    path = root / 'freeze' / 'frozen.json'
    sidecar = root / 'freeze' / 'frozen.sha256'
    if not path.is_file() or not sidecar.is_file():
        raise FileNotFoundError(f'缺少冻结清单或侧车: {path} / {sidecar}')
    actual = sha256_file(path)
    recorded = sidecar.read_text(encoding='utf-8').strip()
    if actual != recorded:
        raise ValueError(f'{sidecar}: frozen.json 哈希不匹配')
    return read_json(path), actual


def verify_historical_train_seal(root: Path, cfg: Mapping[str, Any],
                                 expected_git_sha: str,
                                 expected_config_sha: str,
                                 expected_methods: Sequence[str] | None = None,
                                 expected_domains: Sequence[str] | None = None,
                                 expected_total_trec: int = 2324300) -> dict:
    """独立校验旧 R Train seal；显式绑定配置记录的历史提交，不比较当前 HEAD。"""
    seal_path = root / 'oof' / 'sealed.json'
    if not seal_path.is_file():
        raise FileNotFoundError(f'缺少旧 Train seal: {seal_path}')
    seal = read_json(seal_path)
    if seal.get('schema') != 'top100-sealed-predictions-v1':
        raise ValueError(f'{seal_path}: schema 错误 {seal.get("schema")!r}')
    if seal.get('split') != 'train':
        raise ValueError(f'{seal_path}: split={seal.get("split")!r}')
    methods = [str(m) for m in seal.get('methods', [])]
    if expected_methods is not None and methods != list(expected_methods):
        raise ValueError(f'{seal_path}: 方法列表不一致 {methods}')
    if len(methods) != 11:
        raise ValueError(f'{seal_path}: 方法数 {len(methods)} != 11')
    domains = list(expected_domains or cfg['domains'])
    if len(domains) != 11:
        raise ValueError('domains 必须为 11 个域')
    exp_names = {f'{d}.npz' for d in domains} | {f'{d}.trec' for d in domains}
    files = seal.get('files')
    if not isinstance(files, dict) or set(files) != set(methods):
        raise ValueError(f'{seal_path}: 文件清单方法集合不一致')
    checked = 0
    for m in methods:
        recs = files[m]
        if set(recs) != exp_names:
            raise ValueError(f'{seal_path}: {m} 文件集合不一致')
        for name, rec in recs.items():
            rel = f'oof/{m}/{name}'
            if rec.get('path') != rel:
                raise ValueError(f'{seal_path}: {m}/{name} path={rec.get("path")!r} != {rel!r}')
            p = (root / rel).resolve()
            try:
                p.relative_to(root.resolve())
            except ValueError as exc:
                raise ValueError(f'{seal_path}: 路径越界 {rel}') from exc
            if not p.is_file():
                raise FileNotFoundError(f'旧封存文件缺失: {p}')
            if p.stat().st_size != int(rec['bytes']):
                raise ValueError(f'{p}: 大小与 seal 不一致')
            if sha256_file(p) != str(rec['sha256']):
                raise ValueError(f'{p}: 哈希与 seal 不一致')
            checked += 1
    counts = seal.get('counts') or {}
    exp = seal.get('expected') or {}
    turns = int((cfg.get('ablation') or {}).get('turns', 2113))
    if 'total_trec_records' in counts and int(counts['total_trec_records']) != int(expected_total_trec):
        raise ValueError(f'{seal_path}: total_trec_records={counts["total_trec_records"]} != {expected_total_trec}')
    if exp:
        if int(exp.get('turns_per_method', -1)) != turns:
            raise ValueError(f'{seal_path}: expected.turns_per_method 不符')
        if int(exp.get('trec_records_per_method', -1)) != turns * 100:
            raise ValueError(f'{seal_path}: expected.trec_records_per_method 不符')
        if set(exp.get('domains', [])) != set(domains):
            raise ValueError(f'{seal_path}: expected.domains 不符')
        if list(exp.get('methods', [])) != methods:
            raise ValueError(f'{seal_path}: expected.methods 不符')
    if str(seal.get('config_sha')) != str(expected_config_sha):
        raise ValueError(f'{seal_path}: config_sha={seal.get("config_sha")} != {expected_config_sha}')
    if str(seal.get('git_sha')) != str(expected_git_sha):
        raise ValueError(f'{seal_path}: git_sha={seal.get("git_sha")} != {expected_git_sha}')
    return {
        'seal_path': str(seal_path),
        'seal_sha256': sha256_file(seal_path),
        'methods': methods,
        'domains': domains,
        'files_checked': checked,
        'total_trec_records': int(counts.get('total_trec_records', 0)),
        'historical_git_sha': expected_git_sha,
        'config_sha': expected_config_sha,
        'verified_without_current_head_binding': True,
        'checked_utc': utc_now(),
    }


def _validate_replay_caches(R: Path, cfg: Mapping[str, Any]) -> dict:
    domains = list(cfg['domains'])
    folds = int(cfg.get('folds', {}).get('n', 5))
    replay_count = 0
    for f in range(folds):
        for d in domains:
            p = R / 'cache' / 'lgbm_replay' / 'train' / f'fold{f}' / f'{d}.npz'
            if not p.is_file():
                raise FileNotFoundError(f'缺少 lgbm_replay 缓存: {p}')
            with np.load(p, allow_pickle=False) as z:
                for k in ('setrank_seed_scores', 'lgbm_seed_scores'):
                    if k not in z.files:
                        raise ValueError(f'{p}: 缺少数组 {k}')
                    a = np.asarray(z[k])
                    if a.ndim != 3 or a.shape[0] != 3 or a.shape[1] < 1 or a.shape[2] != POOL_SIZE:
                        raise ValueError(f'{p}: {k} 形状 {a.shape} 不符合 (3, rows, {POOL_SIZE})')
                    if not np.isfinite(a).all():
                        raise ValueError(f'{p}: {k} 含非有限值')
                if 'fused' not in z.files:
                    raise ValueError(f'{p}: 缺少数组 fused')
                fused_arr = np.asarray(z['fused'])
                if fused_arr.ndim != 2 or fused_arr.shape[0] < 1 or fused_arr.shape[1] != POOL_SIZE:
                    raise ValueError(f'{p}: fused 形状 {fused_arr.shape} 不符合 (rows,{POOL_SIZE})')
                if not np.isfinite(fused_arr).all():
                    raise ValueError(f'{p}: fused 含非有限值')
                if 'topics' not in z.files:
                    raise ValueError(f'{p}: 缺少 topics')
            replay_count += 1
    disc_count = 0
    for f in range(folds):
        for s in (42, 43, 44):
            p = R / 'models' / 'oof' / 'discount_pair' / f'fold{f}' / f'seed{s}' / 'predictions_B.npz'
            if not p.is_file():
                raise FileNotFoundError(f'缺少折扣分支预测: {p}')
            with np.load(p, allow_pickle=False) as z:
                for k in ('topics', 'domains', 'scores'):
                    if k not in z.files:
                        raise ValueError(f'{p}: 缺少数组 {k}')
                if np.asarray(z['scores']).ndim != 2 or np.asarray(z['scores']).shape[1] != 150:
                    raise ValueError(f'{p}: scores 形状错误')
            disc_count += 1
    loss_cache = {}
    for method in ('discount_pair', 'first_hit'):
        loss_cache[method] = 0
        for d in domains:
            p = R / 'cache' / 'loss_fused' / method / f'{d}.npz'
            if not p.is_file():
                raise FileNotFoundError(f'缺少 loss_fused 缓存: {p}')
            with np.load(p, allow_pickle=False) as z:
                for k in ('topics', 'b_new_100', 'fused_150'):
                    if k not in z.files:
                        raise ValueError(f'{p}: 缺少数组 {k}')
                if np.asarray(z['b_new_100']).shape[1] != 100 or np.asarray(z['fused_150']).shape[1] != 150:
                    raise ValueError(f'{p}: 形状错误')
            loss_cache[method] += 1
    adapter_t = 0
    for d in domains:
        p = R / 'adapter_t' / 'train' / f'{d}.npz'
        if not p.is_file():
            raise FileNotFoundError(f'缺少 adapter_t/train: {p}')
        with np.load(p, allow_pickle=False) as z:
            for k in ('topics', 'raw_score', 'base_index'):
                if k not in z.files:
                    raise ValueError(f'{p}: 缺少数组 {k}')
            if np.asarray(z['raw_score']).shape[1] != 100:
                raise ValueError(f'{p}: raw_score 宽度错误')
        adapter_t += 1
    views = 0
    for split in ('train',):
        for view in ALL_VIEW_IDS:
            for d in domains:
                p = R / 'views' / split / view / f'{d}.npz'
                if not p.is_file():
                    raise FileNotFoundError(f'缺少 views 缓存: {p}')
                with np.load(p, allow_pickle=False) as z:
                    for k in ('topics', 'raw_score'):
                        if k not in z.files:
                            raise ValueError(f'{p}: 缺少数组 {k}')
                    if np.asarray(z['raw_score']).shape[1] != 30:
                        raise ValueError(f'{p}: raw_score 宽度错误')
                views += 1
    adapters = 0
    for f in range(folds):
        p = R / 'models' / 'adapters' / f'fold{f}' / 'meta.json'
        if not p.is_file():
            raise FileNotFoundError(f'缺少折外适配器: {p}')
        meta = read_json(p)
        if not meta.get('complete'):
            raise ValueError(f'{p}: complete 非真')
        if not (p.parent / 'training_log.json').is_file():
            raise ValueError(f'{p.parent}: 缺少 training_log.json')
        adapters += 1
    return {
        'lgbm_replay_files': replay_count,
        'discount_seed_prediction_files': disc_count,
        'loss_fused_files': loss_cache,
        'adapter_t_files': adapter_t,
        'view_cache_files': views,
        'fold_adapters': adapters,
    }


def verify_sources(cfg: Mapping[str, Any], *, deep_source_hash: bool = True) -> dict:
    """只读核验 S/R 来源与旧封存；返回可持久化审计。"""
    S, R = source_roots(cfg)
    for p in (S, R):
        if not p.is_dir():
            raise FileNotFoundError(f'只读来源目录不存在: {p}')
    src = cfg['source']
    # 配置文件哈希
    r_cfg_path = REPO / str(src['R']['config'])
    s_cfg_path = REPO / str(src['S']['config'])
    r_cfg = read_json(r_cfg_path)
    s_cfg = read_json(s_cfg_path)
    r_raw = sha256_file(r_cfg_path)
    s_raw = sha256_file(s_cfg_path)
    r_canon = fingerprint(r_cfg)
    s_canon = fingerprint(s_cfg)
    if r_raw != src['R']['config_raw_sha256']:
        raise ValueError(f'R 配置原始哈希不一致: {r_raw} != {src["R"]["config_raw_sha256"]}')
    if r_canon != src['R']['config_canonical_sha256']:
        raise ValueError(f'R 配置规范化哈希不一致: {r_canon}')
    if s_canon != src['S']['config_canonical_sha256']:
        raise ValueError(f'S 配置规范化哈希不一致: {s_canon}')
    if 'config_raw_sha256' in src['S'] and s_raw != src['S']['config_raw_sha256']:
        raise ValueError(f'S 配置原始哈希不一致: {s_raw}')
    # 冻结清单与哈希
    r_frozen, r_frozen_sha = _check_frozen_sidecar(R)
    s_frozen, s_frozen_sha = _check_frozen_sidecar(S)
    if r_frozen.get('schema') != 'top100-frozen-v1':
        raise ValueError('R frozen schema 错误')
    if r_frozen.get('git_sha') != src['R']['freeze_git']:
        raise ValueError(f'R frozen git_sha 不一致: {r_frozen.get("git_sha")}')
    if r_frozen.get('config_raw_sha256') != src['R']['config_raw_sha256']:
        raise ValueError('R frozen config_raw_sha256 不一致')
    if r_frozen.get('config_canonical_sha') != src['R']['config_canonical_sha256']:
        raise ValueError('R frozen config_canonical_sha 不一致')
    if s_frozen.get('schema') != 'joint-frozen-v1':
        raise ValueError('S frozen schema 错误')
    if s_frozen.get('git_sha') != src['S']['freeze_git']:
        raise ValueError(f'S frozen git_sha 不一致: {s_frozen.get("git_sha")}')
    if s_frozen.get('config_sha') != src['S']['config_canonical_sha256']:
        raise ValueError('S frozen config_sha 不一致')
    # 折分文件哈希
    folds_hash = src['S']['folds_sha256']
    for name, root in (('S', S), ('R', R)):
        p = root / 'folds' / 'folds.json'
        if not p.is_file():
            raise FileNotFoundError(f'缺少折分文件: {p}')
        if sha256_file(p) != folds_hash:
            raise ValueError(f'{name} folds.json 哈希不一致')
    # 历史 Train seal 独立校验
    seal_audit = verify_historical_train_seal(
        R, cfg, expected_git_sha=src['R']['freeze_git'],
        expected_config_sha=src['R']['config_raw_sha256'])
    # 折分与隔离（只读）
    legacy = legacy_config(cfg)
    folds = load_folds(S)
    T.validate_folds(folds, legacy)
    isolation = T.check_fold_isolation(S, legacy)
    source_audit = None
    if deep_source_hash:
        source_audit = T.validate_source_root(S, r_cfg)
    cache_audit = _validate_replay_caches(R, cfg)
    n_folds = int(cfg.get('folds', {}).get('n', 5))
    turns_total = 0
    convs_total = 0
    for d in cfg['domains']:
        rows = queries(d, 'train', legacy)
        turns_total += len(rows)
        convs_total += len({r['conversation'] for r in rows})
    if turns_total != int(cfg['ablation']['turns']) or convs_total != int(cfg['ablation']['conversations']):
        raise ValueError(f'Train 计数不一致: turns={turns_total} convs={convs_total}')
    return {
        'schema': 'top100-ablation-source-audit-v1',
        'checked_utc': utc_now(),
        'S_root': str(S),
        'R_root': str(R),
        'configs': {
            'R_raw_sha256': r_raw,
            'R_canonical_sha256': r_canon,
            'S_raw_sha256': s_raw,
            'S_canonical_sha256': s_canon,
        },
        'frozen': {
            'S_sha256': s_frozen_sha,
            'R_sha256': r_frozen_sha,
            'S_git_sha': s_frozen.get('git_sha'),
            'R_git_sha': r_frozen.get('git_sha'),
        },
        'folds_sha256': folds_hash,
        'fold_isolation': isolation,
        'historical_train_seal': seal_audit,
        'source_root_audit': source_audit,
        'caches': cache_audit,
        'train_turns': turns_total,
        'train_conversations': convs_total,
        'domains': list(cfg['domains']),
        'n_folds': n_folds,
    }


# --------------------------------------------------------------------------- 行签名与原子写

def row_signature(cfg: Mapping[str, Any], row: Mapping[str, Any],
                  extra: Mapping[str, Any] | None = None) -> str:
    payload = {
        'schema': 'top100-ablation-row-signature-v1',
        'id': str(row['id']),
        'priority': row.get('priority'),
        'compute': row.get('compute'),
        'pool': row.get('pool'),
        'params': resolve_params(cfg, row),
        'config_canonical_sha256': config_canonical_sha(cfg),
        'source_folds_sha256': cfg['source']['S']['folds_sha256'],
        'source_R_frozen_git_sha': cfg['source']['R']['freeze_git'],
        'source_S_frozen_git_sha': cfg['source']['S']['freeze_git'],
        'source_R_frozen_sha256': sha256_file(source_roots(cfg)[1] / 'freeze' / 'frozen.json'),
        'source_S_frozen_sha256': sha256_file(source_roots(cfg)[0] / 'freeze' / 'frozen.json'),
    }
    if extra:
        payload['extra'] = dict(extra)
    return fingerprint(payload)


def code_sha() -> str | None:
    try:
        return subprocess.check_output(
            ['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True, timeout=20).strip() or None
    except Exception:  # noqa: BLE001
        return None


def write_json(path: Path | str, value: Any) -> Path:
    return atomic_json(path, value)


def _align_topics(stored_topics: Any, expected_topics: Sequence[str], name: str) -> np.ndarray:
    topics = [str(t) for t in np.asarray(stored_topics).tolist()]
    exp = [str(t) for t in expected_topics]
    if len(topics) != len(set(topics)):
        raise ValueError(f'{name}: topics 存在重复')
    if set(topics) != set(exp) or len(topics) != len(exp):
        raise ValueError(f'{name}: topics 集合与预期不一致')
    if topics == exp:
        return np.arange(len(topics), dtype=np.int64)
    idx = {t: i for i, t in enumerate(topics)}
    return np.asarray([idx[t] for t in exp], dtype=np.int64)


def _as_float_matrix(arr: Any, name: str, shape: tuple[int, int] | None = None) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f'{name} 必须为二维，收到 {a.shape}')
    if shape is not None and a.shape != shape:
        raise ValueError(f'{name} 形状 {a.shape} != {shape}')
    if not np.isfinite(a).all():
        raise ValueError(f'{name} 含非有限值')
    return a


# --------------------------------------------------------------------------- 输入加载（旧只读缓存）

def load_train_baseline(cfg: Mapping[str, Any], domain: str) -> dict:
    S, _ = source_roots(cfg)
    legacy = legacy_config(cfg)
    base = T.load_baseline(S, 'train', domain, legacy)
    if base['base_index'].shape != (len(base['topics']), BASE_DEPTH):
        raise ValueError(f'{domain}: baseline base_index 形状错误')
    return base


def load_adapter_t(R: Path, cfg: Mapping[str, Any], domain: str, baseline: Mapping[str, Any]) -> np.ndarray:
    """只读加载 R/adapter_t/train/<domain>.npz 的 100 列 OOF 微调分 t。"""
    path = R / 'adapter_t' / 'train' / f'{domain}.npz'
    if not path.is_file():
        raise FileNotFoundError(f'缺少 adapter_t: {path}')
    with np.load(path, allow_pickle=False) as z:
        for k in ('topics', 'raw_score', 'base_index'):
            if k not in z.files:
                raise ValueError(f'{path}: 缺少数组 {k}')
        order = _align_topics(z['topics'], baseline['topics'], str(path))
        raw = np.asarray(z['raw_score'], dtype=np.float32)[order]
        base_index = np.asarray(z['base_index'], dtype=np.int64)[order]
        if 'doc_ids' in z.files:
            docs = np.asarray(z['doc_ids'], dtype=str)[order]
            if not np.array_equal(docs, baseline['doc_ids']):
                raise ValueError(f'{path}: doc_ids 与 baseline 不一致')
    n = len(baseline['topics'])
    _as_float_matrix(raw, str(path) + ':raw_score', (n, BASE_DEPTH))
    if not np.array_equal(base_index, baseline['base_index']):
        raise ValueError(f'{path}: base_index 与 baseline 不一致')
    return raw.astype(np.float32)


def load_view_scores(R: Path, cfg: Mapping[str, Any], domain: str,
                     baseline: Mapping[str, Any], view_key: str) -> np.ndarray:
    """只读加载 R/views/train/<view_id>/<domain>.npz 的 30 列原始分。"""
    view_id = DEFAULT_VIEW_IDS.get(view_key, view_key)
    if view_id not in ALL_VIEW_IDS:
        raise ValueError(f'未知视角: {view_key}')
    path = R / 'views' / 'train' / view_id / f'{domain}.npz'
    if not path.is_file():
        raise FileNotFoundError(f'缺少视角缓存: {path}')
    with np.load(path, allow_pickle=False) as z:
        for k in ('topics', 'raw_score'):
            if k not in z.files:
                raise ValueError(f'{path}: 缺少数组 {k}')
        order = _align_topics(z['topics'], baseline['topics'], str(path))
        raw = np.asarray(z['raw_score'], dtype=np.float32)[order]
        if 'base_index' in z.files:
            base_index = np.asarray(z['base_index'], dtype=np.int64)[order]
            depth = raw.shape[1]
            if not np.array_equal(base_index, baseline['base_index'][:, :depth]):
                raise ValueError(f'{path}: base_index 与 baseline 前 {depth} 列不一致')
        if 'doc_ids' in z.files:
            docs = np.asarray(z['doc_ids'], dtype=str)[order]
            depth = raw.shape[1]
            if not np.array_equal(docs, baseline['doc_ids'][:, :depth]):
                raise ValueError(f'{path}: doc_ids 与 baseline 前 {depth} 列不一致')
    n = len(baseline['topics'])
    _as_float_matrix(raw, str(path) + ':raw_score', (n, raw.shape[1]))
    return raw.astype(np.float32)


def load_loss_fused_cache(R: Path, cfg: Mapping[str, Any], method: str, domain: str,
                          baseline: Mapping[str, Any]) -> dict:
    """只读加载 R/cache/loss_fused/<method>/<domain>.npz，返回 g_100 与 fused_150。"""
    if method not in ('discount_pair', 'first_hit'):
        raise ValueError(f'未知损失分支: {method}')
    path = R / 'cache' / 'loss_fused' / method / f'{domain}.npz'
    with np.load(path, allow_pickle=False) as z:
        for k in ('topics', 'b_new_100', 'fused_150'):
            if k not in z.files:
                raise ValueError(f'{path}: 缺少数组 {k}')
        order = _align_topics(z['topics'], baseline['topics'], str(path))
        b_new = np.asarray(z['b_new_100'], dtype=np.float32)[order]
        fused = np.asarray(z['fused_150'], dtype=np.float32)[order]
    n = len(baseline['topics'])
    _as_float_matrix(b_new, str(path) + ':b_new_100', (n, BASE_DEPTH))
    _as_float_matrix(fused, str(path) + ':fused_150', (n, POOL_SIZE))
    gathered = np.take_along_axis(fused.astype(np.float64), baseline['base_index'], axis=1).astype(np.float32)
    if not np.array_equal(gathered, b_new):
        raise ValueError(f'{path}: b_new_100 != fused_150[base_index]')
    return {'g': b_new, 'fused_150': fused, 'topics': [str(t) for t in baseline['topics']]}


def load_replay_seed_caches(R: Path, cfg: Mapping[str, Any], domain: str,
                            baseline: Mapping[str, Any]) -> dict:
    """读取五折 lgbm_replay 缓存并对齐到 baseline 行：返回 (sr_seeds, lg_seeds) (3,N,150)。"""
    domains = list(cfg['domains'])
    folds_n = int(cfg.get('folds', {}).get('n', 5))
    n = len(baseline['topics'])
    topics = [str(t) for t in baseline['topics']]
    fold_arr = np.asarray(baseline['fold'], dtype=np.int64)
    sr = np.full((3, n, POOL_SIZE), np.nan, dtype=np.float32)
    lg = np.full((3, n, POOL_SIZE), np.nan, dtype=np.float32)
    seen = np.zeros(n, dtype=bool)
    for f in range(folds_n):
        path = R / 'cache' / 'lgbm_replay' / 'train' / f'fold{f}' / f'{domain}.npz'
        with np.load(path, allow_pickle=False) as z:
            stored_topics = [str(t) for t in np.asarray(z['topics']).tolist()]
            sr_f = np.asarray(z['setrank_seed_scores'], dtype=np.float32)
            lg_f = np.asarray(z['lgbm_seed_scores'], dtype=np.float32)
            fused_f = np.asarray(z['fused'], dtype=np.float32)
        if len(stored_topics) != len(set(stored_topics)):
            raise ValueError(f'{path}: topics 重复')
        if sr_f.shape != (3, len(stored_topics), POOL_SIZE) or lg_f.shape != (3, len(stored_topics), POOL_SIZE):
            raise ValueError(f'{path}: 种子分数形状错误')
        if not (np.isfinite(sr_f).all() and np.isfinite(lg_f).all() and np.isfinite(fused_f).all()):
            raise ValueError(f'{path}: 分数含非有限值')
        idx = {t: i for i, t in enumerate(stored_topics)}
        for i, topic in enumerate(topics):
            if int(fold_arr[i]) != f:
                continue
            if topic not in idx:
                raise ValueError(f'{path}: 缺少 baseline topic {topic}')
            j = idx[topic]
            sr[:, i, :] = sr_f[:, j, :]
            lg[:, i, :] = lg_f[:, j, :]
            seen[i] = True
    if not seen.all():
        missing = int((~seen).sum())
        raise ValueError(f'{domain}: lgbm_replay 未覆盖 {missing} 行')
    if not (np.isfinite(sr).all() and np.isfinite(lg).all()):
        raise ValueError(f'{domain}: 对齐后种子分数含非有限值')
    return {'setrank_seed_scores': sr, 'lgbm_seed_scores': lg}


def load_discount_seed_caches(R: Path, cfg: Mapping[str, Any], domain: str,
                              baseline: Mapping[str, Any]) -> dict:
    """读取 R/models/oof/discount_pair/fold{f}/seed{s}/predictions_B.npz，对齐到 baseline 行。"""
    folds_n = int(cfg.get('folds', {}).get('n', 5))
    n = len(baseline['topics'])
    topics = [str(t) for t in baseline['topics']]
    fold_arr = np.asarray(baseline['fold'], dtype=np.int64)
    out = np.full((3, n, POOL_SIZE), np.nan, dtype=np.float32)
    seen = np.zeros(n, dtype=bool)
    for f in range(folds_n):
        for si, seed in enumerate((42, 43, 44)):
            path = R / 'models' / 'oof' / 'discount_pair' / f'fold{f}' / f'seed{seed}' / 'predictions_B.npz'
            with np.load(path, allow_pickle=False) as z:
                t = [str(x) for x in np.asarray(z['topics']).tolist()]
                doms = [str(x) for x in np.asarray(z['domains']).tolist()]
                scores = np.asarray(z['scores'], dtype=np.float32)
            if len(t) != len(doms) or len(t) != scores.shape[0] or scores.shape[1] != POOL_SIZE:
                raise ValueError(f'{path}: 形状错误')
            if not np.isfinite(scores).all():
                raise ValueError(f'{path}: 含非有限值')
            index: dict[tuple[str, str], int] = {}
            for i, (dd, tt) in enumerate(zip(doms, t)):
                key = (dd, tt)
                if key in index:
                    raise ValueError(f'{path}: (domain, topic) 重复 {key}')
                index[key] = i
            for i, topic in enumerate(topics):
                if int(fold_arr[i]) != f:
                    continue
                key = (domain, topic)
                if key not in index:
                    raise ValueError(f'{path}: 缺少 ({domain},{topic})')
                out[si, i, :] = scores[index[key], :]
                seen[i] = True
    if not seen.all():
        raise ValueError(f'{domain}: 折扣种子预测未覆盖 {(~seen).sum()} 行')
    if not np.isfinite(out).all():
        raise ValueError(f'{domain}: 折扣种子分数含非有限值')
    return {'discount_seed_scores': out}


def load_fixed_inputs(cfg: Mapping[str, Any], domain: str) -> dict:
    """读取一个域的固定池输入：baseline、p、t、四视角、g、replay/discount 种子缓存。"""
    S, R = source_roots(cfg)
    base = load_train_baseline(cfg, domain)
    t = load_adapter_t(R, cfg, domain, base)
    views = {k: load_view_scores(R, cfg, domain, base, k) for k in VIEW_KEYS}
    g_cache = load_loss_fused_cache(R, cfg, 'discount_pair', domain, base)
    return {
        'domain': domain,
        'baseline': base,
        'x': np.asarray(base['base_score'], dtype=np.float32),
        'p': np.asarray(base['p'], dtype=np.float32),
        't': t,
        'views': views,
        'g': g_cache['g'],
        'fused_150_discount': g_cache['fused_150'],
        'replay': load_replay_seed_caches(R, cfg, domain, base),
        'discount_seeds': load_discount_seed_caches(R, cfg, domain, base),
    }


__all__ = [
    'SCHEMA_CONFIG', 'DEFAULT_CONFIG', 'ROOT_PREFIX', 'VIEW_KEYS', 'DEFAULT_VIEW_IDS',
    'ALL_VIEW_IDS', 'PRIORITY_ORDER', 'COMPUTE_TYPES', 'FAMILY_ORDER', 'FAMILY_SIZES',
    'BATCHES', 'utc_now', 'load_config', 'strip_private', 'config_raw_sha',
    'config_canonical_sha', 'legacy_config', 'ranking_rows', 'coverage_rows',
    'all_rows', 'row_index', 'row_by_id', 'resolve_params', 'validate_config',
    'select_rows', 'batch_members', 'source_roots', 'verify_historical_train_seal',
    'verify_sources', 'row_signature', 'code_sha', 'write_json', 'load_train_baseline',
    'load_adapter_t', 'load_view_scores', 'load_loss_fused_cache',
    'load_replay_seed_caches', 'load_discount_seed_caches', 'load_fixed_inputs',
]
