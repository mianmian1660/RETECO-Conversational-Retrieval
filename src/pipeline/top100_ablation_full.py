"""RETECO 2a 最佳方案消融：P-dense / P-rrf 换池完整重跑。

做什么：
- 按计划 §7 P 为 P-dense（完整历史 BGE 前 150）和 P-rrf（原权重加权 RRF
  前 150，不锁定 BGE）各重建一个等宽候选池，并只在 Train 上重跑整条链：
  候选表与真实 BGE 补算、基础词法/RRF/BGE 特征、冻结 LightOn、历史特征与门控、
  折内条件长度先验、新池标签与 A-only 折视图、SetRank B/D、LightGBM LambdaRank、
  四视角 top30、五折 hard-negative LoRA、最终统一计算式 J 与 OOF/TREC；
- 所有产物都写在调用方给定的运行根 `<root>` 的独立命名空间
  `<root>/full/<pool_id>/`；最终 OOF 写 `<root>/oof/<pool_id>/`，重建池映射同时
  写 `<root>/shared/rebuild/<pool_id>/` 供独立评测读取；
- 每个阶段按输入/代码/配置签名与文件哈希断点续跑；失败域记录在 status/tasks/
  ledger，不静默伪造；任一阶段缺依赖都明确抛错。

关键约束：
- 只读旧来源 S（及配置中的来源元信息）；绝不修改旧封存或旧运行根；
- 只读取 Train 查询、候选、索引、缓存与标签，不读取任何留出划分的标签/预测；
- 不调用任何在线或商业服务；模型、数据和缓存留在服务器；
- 最终公式固定为 A111（wD=0.5, wT=0.2, wE=0.15，四视角分母 4），
  融合固定 0.6/0.4，禁用旧交换；新入围百篇只按新池 OOF x 的 float64 稳定降序选取。
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common.base as BASE  # noqa: E402
import common.joint as J  # noqa: E402
import common.top100 as T  # noqa: E402
import common.top100_ablation as C  # noqa: E402

SCHEMA_MANIFEST = 'top100-ablation-full-manifest-v1'
SCHEMA_STATUS = 'top100-ablation-full-status-v1'
SCHEMA_STAGE = 'top100-ablation-full-stage-v1'
SCHEMA_MAPPING = 'top100-ablation-rebuild-mapping-v1'
SCHEMA_POOL_META = 'top100-ablation-rebuild-pool-meta-v1'
SCHEMA_TASK = 'top100-ablation-task-v1'
SCHEMA_OOF_DOMAIN = 'top100-ablation-oof-domain-v1'
SCHEMA_ROW_META = 'top100-ablation-row-meta-v1'
SCHEMA_LABEL_VIEW = 'top100-ablation-a-labels-v1'
SCHEMA_SUMMARY = 'top100-ablation-full-summary-v1'

POOL_SIZE = 150
BASE_DEPTH = 100
VIEW_DEPTH = 30
NEGATIVE_POLICY = 'hard'
SAMPLE_SEED = 42
DEFAULT_SEEDS = (42, 43, 44)
DISCOUNT_LOSS_WEIGHTS = {'base': 0.7, 'aux': 0.3}
FUSION_WEIGHTS = {'setrank_weight': 0.6, 'lgbm_weight': 0.4}

POOL_SPECS: dict[str, dict[str, str]] = {
    'P-dense': {
        'r_condition': 'R-dense',
        'pool_source': 'dense_full_150',
        'pool_kind': 'dense',
        'supplement_label': 'bge_full_top150',
        'description': '完整历史 BGE 前 150，去掉混合补位',
    },
    'P-rrf': {
        'r_condition': 'R-rrf',
        'pool_source': 'rrf_150',
        'pool_kind': 'rrf',
        'supplement_label': 'rrf_weighted_top150',
        'description': '原权重加权 RRF 前 150，去掉 BGE 锁定',
    },
}
BUILD_STAGES = (
    'prepare', 'bge', 'features', 'features_lighton', 'history', 'prior',
    'labels', 'train', 'views', 'adapter', 'compose',
)
STAGE_USAGE = ('plan',) + BUILD_STAGES + ('all',)
STAGES = STAGE_USAGE
STAGE_DEPS: dict[str, tuple[str, ...]] = {
    'plan': (),
    'prepare': (),
    'bge': ('prepare',),
    'features': ('bge',),
    'features_lighton': ('bge',),
    'history': ('features_lighton',),
    'prior': ('bge',),
    'labels': ('prepare',),
    'train': ('features', 'features_lighton', 'history', 'prior', 'labels'),
    'views': ('train',),
    'adapter': ('train', 'labels'),
    'compose': (BUILD_STAGES[0], BUILD_STAGES[1], BUILD_STAGES[2],
                BUILD_STAGES[3], BUILD_STAGES[4], BUILD_STAGES[5],
                BUILD_STAGES[6], BUILD_STAGES[7], BUILD_STAGES[8],
                BUILD_STAGES[9]),
}
VIEW_KEYS = tuple(C.VIEW_KEYS)
VIEW_IDS = tuple(C.ALL_VIEW_IDS)
VIEW_KEY_TO_ID = dict(C.DEFAULT_VIEW_IDS)


class MissingDependencyError(FileNotFoundError):
    """缺少上游阶段产物或只读来源文件。"""


class StageExecutionError(RuntimeError):
    """一个阶段中至少一个域/折失败；失败详情已写入 status/ledger。"""

    def __init__(self, message: str, *, failures: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.failures = dict(failures or {})


class LabelRemapError(ValueError):
    """旧/新候选池按文档 ID 重映射标签失败。"""


class ProtocolError(ValueError):
    """协议、集合或数值校验失败。"""


# --------------------------------------------------------------------------- 基础工具

def utc_now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def _safe_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} 不能为布尔值: {value!r}')
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)) or float(value) != math.floor(float(value)):
            raise ValueError(f'{name} 必须为整数: {value!r}')
        return int(value)
    if isinstance(value, str) and value.strip().lstrip('-').isdigit():
        return int(value.strip())
    raise ValueError(f'{name} 必须为整数: {value!r}')


def _strip_private(cfg: Mapping[str, Any]) -> dict:
    return {str(k): copy.deepcopy(v) for k, v in dict(cfg).items()
            if not str(k).startswith('_')}


def _legacy_cfg(cfg: Mapping[str, Any]) -> dict:
    return copy.deepcopy(_strip_private(cfg))


def _config_hashes(cfg: Mapping[str, Any]) -> dict[str, str | None]:
    canon = C.config_canonical_sha(cfg)
    raw = None
    try:
        raw = C.config_raw_sha(cfg=cfg)
    except Exception:
        p = cfg.get('_config_path')
        if p and Path(str(p)).is_file():
            raw = J.sha256_file(Path(str(p)))
    return {'raw_sha256': raw, 'canonical_sha256': canon}


def _git_sha() -> str | None:
    return C.code_sha()


def _resolve_path(value: Path | str, base: Path | None = None) -> Path:
    p = Path(str(value)).expanduser()
    if not p.is_absolute():
        p = (base or J.REPO) / p
    return p.resolve()


def _normalize_pool_id(pool_id: Any) -> str:
    pid = str(pool_id)
    if pid not in POOL_SPECS:
        raise ValueError(f'未知换池条件 ID: {pool_id!r}（仅支持 {sorted(POOL_SPECS)}）')
    return pid


def _row_and_params(cfg: Mapping[str, Any], pool_id: str) -> tuple[dict, dict]:
    pid = _normalize_pool_id(pool_id)
    try:
        row = C.row_by_id(cfg, pid)
    except KeyError as exc:
        raise ValueError(f'配置 ranking 中缺少条件 {pid}') from exc
    if str(row.get('pool')) != C.REBUILD_POOL:
        raise ValueError(f'{pid}: pool={row.get("pool")!r} != {C.REBUILD_POOL!r}')
    if str(row.get('compute')) != 'full_pipeline':
        raise ValueError(f'{pid}: compute={row.get("compute")!r} != full_pipeline')
    params = C.resolve_params(cfg, row)
    spec = POOL_SPECS[pid]
    if str(params.get('pool_source')) != spec['pool_source']:
        raise ValueError(
            f'{pid}: pool_source={params.get("pool_source")!r} != {spec["pool_source"]!r}')
    if params.get('retrain_all_downstream') is not True:
        raise ValueError(f'{pid}: 必须声明 retrain_all_downstream=true')
    if params.get('ranker_ablation') is not None or params.get('rank_only') is not None:
        raise ValueError(f'{pid}: 换池重跑不得启用 ranker_ablation/rank_only')
    return dict(row), params


def _validate_canonical_pool_params(params: Mapping[str, Any], pool_id: str) -> None:
    expected = {
        'wD': 0.5, 'wT': 0.2, 'wE': 0.15,
        'setrank_weight': 0.6, 'lgbm_weight': 0.4,
        'ranker_seeds': [42, 43, 44],
        'auxiliary_loss': 'discount_pair',
        'adapter_seed': 42,
        'negative_policy': 'hard',
        'adapter_pair_history': 'full',
        'adapter_support': 100, 'adapter_norm': 100,
        'view_support': 30, 'view_norm': 30,
        'views': list(VIEW_KEYS),
        'view_denominator': 4,
        'clipT': 2, 'clipE': 2,
        'residualT': True, 'residualE': True,
        'movable_prefix': 100,
        'pool_source': POOL_SPECS[_normalize_pool_id(pool_id)]['pool_source'],
    }
    diffs = {}
    for key, want in expected.items():
        got = params.get(key)
        if isinstance(want, (int, float)) and not isinstance(want, bool):
            ok = (not isinstance(got, bool) and isinstance(got, (int, float, np.integer, np.floating))
                  and abs(float(got) - float(want)) <= 1e-15)
        elif isinstance(want, list):
            ok = list(got or []) == want
        else:
            ok = got == want
        if not ok:
            diffs[key] = {'expected': want, 'got': got}
    if diffs:
        raise ProtocolError(f'{pool_id}: 固定协议参数被改动，拒绝运行: {diffs}')


def _source_root(cfg: Mapping[str, Any], override: Path | str | None = None) -> Path:
    if override is not None:
        p = _resolve_path(override)
        if not p.is_dir():
            raise FileNotFoundError(f'--source-root 不存在或不是目录: {p}')
        return p
    S, _R = C.source_roots(cfg)
    return Path(S).resolve()


def _guard_output_root(root: Path, cfg: Mapping[str, Any], source_root: Path) -> None:
    root_res = root.resolve()
    S, R = C.source_roots(cfg)
    for src in (Path(S).resolve(), Path(R).resolve(), Path(source_root).resolve()):
        if root_res == src or root_res.is_relative_to(src):
            raise ValueError(f'拒绝把新运行根写入只读来源: root={root_res} source={src}')
        if src.is_relative_to(root_res):
            raise ValueError(f'拒绝让新运行根包含只读来源: root={root_res} source={src}')


def _resolve_domains(cfg: Mapping[str, Any], domains: Sequence[str] | None) -> list[str]:
    all_domains = [str(d) for d in cfg.get('domains', [])]
    if not all_domains:
        raise ValueError('配置 domains 为空')
    if not domains:
        return all_domains
    out: list[str] = []
    for part in domains:
        for token in str(part).replace(',', ' ').split():
            if token:
                out.append(token.strip())
    if not out:
        return all_domains
    unknown = sorted(set(out) - set(all_domains))
    if unknown:
        raise ValueError(f'未知 domains: {unknown}')
    if len(set(out)) != len(out):
        raise ValueError(f'domains 存在重复: {out}')
    return out


def _source_provenance(cfg: Mapping[str, Any], source_root: Path,
                       source_override: str | None = None) -> dict:
    S, R = [Path(p).resolve() for p in C.source_roots(cfg)]
    src = cfg.get('source') or {}
    def _sha(path: Path) -> str | None:
        return J.sha256_file(path) if path.is_file() else None
    return {
        'S_root': str(source_root),
        'S_config_root': str(S),
        'R_root': str(R),
        'source_root_override': source_override,
        'S_frozen_sha256': _sha(source_root / 'freeze/frozen.json'),
        'S_folds_sha256': _sha(source_root / 'folds/folds.json'),
        'R_frozen_sha256': _sha(R / 'freeze/frozen.json'),
        'S_recorded_freeze_git': (src.get('S') or {}).get('freeze_git'),
        'R_recorded_freeze_git': (src.get('R') or {}).get('freeze_git'),
        'S_recorded_config_canonical_sha256': (src.get('S') or {}).get('config_canonical_sha256'),
        'R_recorded_config_canonical_sha256': (src.get('R') or {}).get('config_canonical_sha256'),
        'data_revision': cfg.get('data_revision') or cfg.get('source', {}).get('dataset_revision'),
    }


def _validate_cfg_light(cfg: Mapping[str, Any]) -> dict:
    if cfg.get('schema') == C.SCHEMA_CONFIG:
        return C.validate_config(cfg)
    return {'schema': 'synthetic-config', 'config_canonical_sha256': C.config_canonical_sha(cfg)}


def _hash_files(paths: Iterable[Path], base: Path) -> list[dict]:
    base_res = base.resolve()
    out = []
    for path in paths:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f'产物文件缺失，无法记录哈希: {p}')
        try:
            rel = p.resolve().relative_to(base_res).as_posix()
        except ValueError:
            rel = str(p.resolve())
        out.append({'path': rel, 'bytes': int(p.stat().st_size),
                    'sha256': J.sha256_file(p)})
    return out


def _verify_file_records(records: Any, base: Path) -> list[str]:
    problems: list[str] = []
    if not isinstance(records, list):
        return ['files 记录不是列表']
    for rec in records:
        if not isinstance(rec, Mapping) or 'path' not in rec or 'sha256' not in rec:
            problems.append(f'非法文件记录: {rec!r}')
            continue
        p = Path(str(rec['path']))
        if not p.is_absolute():
            p = Path(base) / p
        if not p.is_file():
            problems.append(f'缺少文件: {p}')
            continue
        if 'bytes' in rec and int(rec['bytes']) != p.stat().st_size:
            problems.append(f'大小不一致: {p}')
        if str(rec['sha256']) != J.sha256_file(p):
            problems.append(f'哈希不一致: {p}')
    return problems


# --------------------------------------------------------------------------- 路径布局

def work_dir(root: Path | str, pool_id: str) -> Path:
    return Path(root) / 'full' / _normalize_pool_id(pool_id)


def domain_dir(work: Path, domain: str) -> Path:
    return work / 'shared' / 'train' / str(domain)


def stage_meta_path(work: Path, stage: str, key: str) -> Path:
    return work / 'stages' / str(stage) / f'{key}.json'


def status_path(work: Path) -> Path:
    return work / 'status.json'


def manifest_path(work: Path) -> Path:
    return work / 'manifest.json'


def _ensure_dirs(work: Path) -> None:
    for rel in (
        'shared/train', 'folds', 'indexes/bge', 'labels/train', 'labels_A',
        'oof/joint_rerank', 'scores/ranker', 'models/ranker', 'views/train',
        'cache/hybrid/train', 'cache/lighton/train', 'mapping', 'stages',
        'diagnostics', 'tasks',
    ):
        (work / rel).mkdir(parents=True, exist_ok=True)


def _ensure_link(path: Path, target: Path, *, is_dir: bool = False) -> dict:
    path = Path(path)
    target = Path(target).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not (target.is_dir() if is_dir else target.is_file()):
        raise MissingDependencyError(f'只读来源目标不存在: {target}')
    if path.is_symlink():
        if path.resolve() != target:
            raise RuntimeError(f'已有链接指向不同目标: {path} -> {path.resolve()} != {target}')
        return {'path': str(path), 'target': str(target), 'mode': 'symlink'}
    if path.exists():
        if is_dir:
            raise RuntimeError(f'目标位置已有非链接目录: {path}')
        if J.sha256_file(path) != J.sha256_file(target):
            raise RuntimeError(f'目标位置已有内容不同的文件: {path}')
        return {'path': str(path), 'target': str(target), 'mode': 'existing_copy'}
    try:
        os.symlink(str(target), str(path), target_is_directory=is_dir)
        return {'path': str(path), 'target': str(target), 'mode': 'symlink'}
    except OSError:
        if is_dir:
            raise
        import shutil
        shutil.copy2(str(target), str(path))
        return {'path': str(path), 'target': str(target), 'mode': 'copy'}


# --------------------------------------------------------------------------- 状态、账本与任务

def _read_status(work: Path, pool_id: str) -> dict:
    p = status_path(work)
    if p.is_file():
        obj = J.read_json(p)
        if isinstance(obj, Mapping):
            out = dict(obj)
            out.setdefault('schema', SCHEMA_STATUS)
            out.setdefault('row_id', pool_id)
            out.setdefault('stages', {})
            return out
    return {'schema': SCHEMA_STATUS, 'row_id': pool_id, 'stages': {},
            'created_utc': utc_now(), 'updated_utc': utc_now()}


def _write_status(work: Path, pool_id: str, status: Mapping[str, Any]) -> None:
    out = dict(status)
    out['schema'] = SCHEMA_STATUS
    out['row_id'] = pool_id
    out['updated_utc'] = utc_now()
    J.atomic_json(status_path(work), out)


def _ledger(root: Path, event: Mapping[str, Any]) -> None:
    p = Path(root) / 'jobs' / 'ledger.jsonl'
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {'at': time.time(), 'utc': utc_now(), **dict(event)}
    with p.open('a', encoding='utf-8') as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, default=str) + '\n')
        fh.flush()
        os.fsync(fh.fileno())


def _write_task(root: Path, key: str, value: Mapping[str, Any]) -> Path:
    safe = str(key).replace('/', '__').replace(':', '_')
    path = Path(root) / 'tasks' / f'{safe}.json'
    J.atomic_json(path, {'schema': SCHEMA_TASK, 'task_key': key,
                         'updated_utc': utc_now(), **dict(value)})
    return path


def _record_stage_result(root: Path, work: Path, cfg: Mapping[str, Any],
                         pool_id: str, stage: str, key: str, kind: str,
                         record: Mapping[str, Any]) -> None:
    status = _read_status(work, pool_id)
    stages = status.setdefault('stages', {})
    st = stages.setdefault(stage, {})
    bucket = st.setdefault(kind, {})
    bucket[str(key)] = dict(record)
    entries = list(bucket.values())
    ok_n = sum(1 for x in entries if x.get('status') in ('ok', 'resumed', 'cached'))
    failed_n = sum(1 for x in entries if x.get('status') == 'failed')
    st['status'] = ('complete' if entries and failed_n == 0 and ok_n == len(entries)
                    else ('failed' if failed_n and ok_n == 0 else ('partial' if entries else 'missing')))
    st['updated_utc'] = utc_now()
    st.setdefault('kind', kind)
    _write_status(work, pool_id, status)
    task = {'stage': stage, 'pool_id': pool_id, 'key': str(key),
            **dict(record)}
    _write_task(root, f'full__{pool_id}__{stage}__{key}', task)
    _ledger(root, {'stage': 'full:' + stage, 'row_id': pool_id,
                   'key': str(key), **{k: v for k, v in record.items()
                                       if k in ('status', 'seconds', 'signature',
                                                'error', 'cache_hits', 'computed_pairs')}})


def _check_resume(meta_path: Path, signature: str, root: Path, *,
                  resume: bool) -> dict | None:
    if not resume or not meta_path.is_file():
        return None
    meta = J.read_json(meta_path)
    if not isinstance(meta, Mapping) or meta.get('schema') != SCHEMA_STAGE:
        raise RuntimeError(f'已有阶段元数据格式错误: {meta_path}')
    if str(meta.get('signature')) != str(signature):
        raise RuntimeError(
            f'已有产物签名不一致，拒绝覆盖: {meta_path} '
            f'({meta.get("signature")} != {signature})')
    problems = _verify_file_records(meta.get('files'), root)
    if problems:
        raise RuntimeError(f'已有产物文件校验失败: {meta_path}: {problems[:5]}')
    return dict(meta)


def _write_stage_meta(meta_path: Path, signature: str, root: Path,
                      files: Sequence[Path], extra: Mapping[str, Any]) -> dict:
    meta = {
        'schema': SCHEMA_STAGE,
        'signature': str(signature),
        'files': _hash_files(files, root),
        'created_utc': utc_now(),
        **dict(extra),
    }
    J.atomic_json(meta_path, meta)
    return meta


def _gpu_snapshot() -> dict:
    try:
        import subprocess
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used,utilization.gpu,uuid',
             '--format=csv,noheader,nounits'], text=True, timeout=15)
        rows = []
        for line in out.splitlines():
            vals = [x.strip() for x in line.split(',')]
            if len(vals) >= 6:
                rows.append({'index': int(vals[0]), 'name': vals[1],
                             'memory_total_mib': int(float(vals[2])),
                             'memory_used_mib': int(float(vals[3])),
                             'utilization_gpu': vals[4], 'uuid': vals[5]})
        return {'gpus': rows, 'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES')}
    except Exception as exc:
        return {'gpus': [], 'error': repr(exc),
                'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES')}


def _torch_peak_gb() -> float:
    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated()) / 1e9
    except Exception:
        pass
    return 0.0


def _reset_torch_peak() -> None:
    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _sync_manifest(work: Path, cfg: Mapping[str, Any], pool_id: str,
                   source_root: Path, *, source_override: str | None = None,
                   extra: Mapping[str, Any] | None = None) -> dict:
    root = work.parents[1]
    status = _read_status(work, pool_id)
    existing = {}
    if manifest_path(work).is_file():
        try:
            existing = J.read_json(manifest_path(work))
        except Exception:
            existing = {}
    row, _params = _row_and_params(cfg, pool_id)
    spec = POOL_SPECS[pool_id]
    cfg_audit = _config_hashes(cfg)
    manifest = {
        'schema': SCHEMA_MANIFEST,
        'row_id': pool_id,
        'pool_condition': spec['r_condition'],
        'pool_source': spec['pool_source'],
        'pool_kind': spec['pool_kind'],
        'pool_size': POOL_SIZE,
        'base_depth': BASE_DEPTH,
        'root': str(Path(root).resolve()),
        'work_dir': str(work.resolve()),
        'created_utc': existing.get('created_utc', utc_now()),
        'updated_utc': utc_now(),
        'git_sha_start': existing.get('git_sha_start', _git_sha()),
        'git_sha_current': _git_sha(),
        'config_path': str(cfg.get('_config_path', '')),
        'config_raw_sha256': cfg_audit['raw_sha256'],
        'config_canonical_sha256': cfg_audit['canonical_sha256'],
        'row_signature': C.row_signature(cfg, row),
        'params': C.resolve_params(cfg, row),
        'source': _source_provenance(cfg, source_root, source_override),
        'no_heldout_split_access': True,
        'offline': True,
        'status': {k: {'status': v.get('status'),
                       'kind': v.get('kind'),
                       'count': len(v.get(v.get('kind') or 'domains', {}))}
                   for k, v in (status.get('stages') or {}).items()},
        'status_path': str(status_path(work).relative_to(root)),
        'ledger_path': 'jobs/ledger.jsonl',
        'stages': copy.deepcopy(status.get('stages') or {}),
    }
    if extra:
        manifest.update(dict(extra))
    J.atomic_json(manifest_path(work), manifest)
    return manifest


def _ensure_workspace(root: Path, cfg: Mapping[str, Any], pool_id: str,
                      source_root: Path, *, source_override: str | None = None) -> Path:
    root = Path(root).resolve()
    _guard_output_root(root, cfg, source_root)
    work = work_dir(root, pool_id)
    _ensure_dirs(work)
    row, _params = _row_and_params(cfg, pool_id)
    if manifest_path(work).is_file():
        old = J.read_json(manifest_path(work))
        if str(old.get('config_canonical_sha256')) != C.config_canonical_sha(cfg):
            raise RuntimeError('运行根 manifest 配置规范化哈希不一致；请使用新运行根')
        old_s = (old.get('source') or {}).get('S_root')
        if old_s and str(Path(old_s).resolve()) != str(Path(source_root).resolve()):
            raise RuntimeError(f'运行根 manifest 来源 S 不一致: {old_s} != {source_root}')
    if not manifest_path(work).is_file():
        _sync_manifest(work, cfg, pool_id, source_root, source_override=source_override)
    return work


# --------------------------------------------------------------------------- 纯候选池/排序/标签/映射工具

def _validate_topic_list(topics: Sequence[Any], name: str = 'topics') -> list[str]:
    out = [str(t) for t in topics]
    if not out or any(not t for t in out):
        raise ValueError(f'{name} 为空或含空 topic')
    if len(set(out)) != len(out):
        raise ValueError(f'{name} 存在重复 topic')
    return out


def dense_pool_docs_from_rankings(rankings: Mapping[str, Any], topics: Sequence[str],
                                  cap: int = POOL_SIZE) -> list[list[str]]:
    """从 full 视角 BGE 排名取前 cap 篇（P-dense 后备实现；不做补位/锁定）。"""
    cap = int(cap)
    if cap != POOL_SIZE:
        raise ValueError(f'P 候选池固定 {POOL_SIZE} 篇，收到 cap={cap}')
    if not isinstance(rankings, Mapping):
        raise ValueError('rankings 必须为对象')
    if rankings.get('split') not in (None, 'train'):
        raise ValueError(f'rankings split 非 Train: {rankings.get("split")!r}')
    views = rankings.get('views')
    if not isinstance(views, Mapping) or not isinstance(views.get('full'), Mapping):
        raise ValueError('rankings 缺少 views.full')
    full = views['full']
    topic_list = _validate_topic_list(topics)
    depth = rankings.get('depth')
    if depth is not None and int(depth) < cap:
        raise ValueError(f'BGE full 排名深度 {depth} < {cap}')
    out: list[list[str]] = []
    for topic in topic_list:
        entry = full.get(topic)
        if isinstance(entry, Mapping):
            docs_raw = entry.get('doc_ids')
            scores = entry.get('scores')
            if scores is not None and (not isinstance(scores, (list, tuple))
                                       or len(scores) != len(docs_raw or [])):
                raise ValueError(f'{topic}: BGE full doc_ids/scores 长度不一致')
        else:
            docs_raw = entry
        if not isinstance(docs_raw, (list, tuple)):
            raise ValueError(f'{topic}: BGE full 缺少 doc_ids 列表')
        docs = [str(d) for d in list(docs_raw)[:cap]]
        if len(docs) != cap or any(not d for d in docs) or len(set(docs)) != cap:
            raise ValueError(f'{topic}: BGE full 前 {cap} 篇不足/含空/重复')
        out.append(docs)
    return out


def weighted_rrf_pool_from_views(views_topk: Mapping[str, tuple[Any, Any]],
                                 weights: Mapping[str, Any], *,
                                 rrf_k: float = 60.0, pool_size: int = POOL_SIZE
                                 ) -> dict:
    """原权重加权 RRF：按 weights 插入顺序累加 w/(rrf_k+rank)，同分按语料下标。

    与 retrieval.joint_hybrid / top100_ablation_retrieval 的实现逐项一致，不做
    BGE 锁定或任何补位；不足 pool_size 直接失败。
    """
    pool_size = int(pool_size)
    if pool_size < 1:
        raise ValueError(f'pool_size 必须 >= 1: {pool_size}')
    rrf_k = float(rrf_k)
    if not math.isfinite(rrf_k) or rrf_k < 0.0:
        raise ValueError(f'rrf_k 非法: {rrf_k!r}')
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError('weights 不能为空')
    rank_maps: dict[str, dict[int, int]] = {}
    needed: set[str] = set()
    for name, w in weights.items():
        wf = float(w)
        if not math.isfinite(wf):
            raise ValueError(f'{name}: 权重非有限 {w!r}')
        if wf <= 0.0:
            continue
        name = str(name)
        if name not in views_topk:
            raise KeyError(f'RRF 缺少视图: {name}')
        needed.add(name)
    for name in needed:
        idxs, scs = views_topk[name]
        idx_arr = np.asarray(idxs)
        sc_arr = np.asarray(scs)
        if idx_arr.ndim != 1 or sc_arr.ndim != 1:
            raise ValueError(f'{name}: 视图数组必须为一维')
        if len(idx_arr) != len(sc_arr):
            raise ValueError(f'{name}: 视图下标/分数长度不一致')
        idx_list = [int(x) for x in idx_arr.tolist()]
        if len(set(idx_list)) != len(idx_list) or any(i < 0 for i in idx_list):
            raise ValueError(f'{name}: 视图内文档下标重复或为负')
        if not np.isfinite(sc_arr.astype(np.float64)).all():
            raise ValueError(f'{name}: 视图分数含非有限值')
        rank_maps[name] = {d: rk for rk, d in enumerate(idx_list, 1)}
    rrf_map: dict[int, float] = {}
    for name, w in weights.items():
        wf = float(w)
        if wf <= 0.0:
            continue
        for doc_idx, rk in rank_maps[str(name)].items():
            rrf_map[doc_idx] = rrf_map.get(doc_idx, 0.0) + wf / (rrf_k + float(rk))
    ranked = sorted(rrf_map.items(), key=lambda x: (-x[1], x[0]))
    if len(ranked) < pool_size:
        raise ValueError(f'加权 RRF 仅 {len(ranked)} 篇可用，不足 {pool_size}')
    top = ranked[:pool_size]
    return {
        'doc_indices': np.asarray([d for d, _ in top], dtype=np.int64),
        'scores': np.asarray([s for _, s in top], dtype=np.float64),
        'rrf_map': rrf_map,
        'rrf_ranked': ranked,
        'depth': pool_size,
        'rrf_k': rrf_k,
        'weights': {str(k): float(v) for k, v in weights.items()},
    }


def validate_pool_doc_matrix(topics: Sequence[str], docs150: Any,
                             rows: Sequence[Mapping[str, Any]] | None = None) -> np.ndarray:
    topics_list = _validate_topic_list(topics)
    arr = np.asarray(docs150, dtype=str)
    if arr.shape != (len(topics_list), POOL_SIZE):
        raise ValueError(f'docs150 形状 {arr.shape} != {(len(topics_list), POOL_SIZE)}')
    for i in range(len(topics_list)):
        row = [str(d) for d in arr[i].tolist()]
        if any(not d for d in row) or len(set(row)) != POOL_SIZE:
            raise ValueError(f'{topics_list[i]}: 候选池存在空或重复 doc_id')
    if rows is not None:
        row_topics = [str(r['topic']) for r in rows]
        if row_topics != topics_list:
            raise ValueError('rows topics 与 docs150 行序不一致')
    return arr


def candidate_rows_for_pool(domain: str, rows: Sequence[Mapping[str, Any]],
                            docs150: Any, pool_id: str, *,
                            supplement_label: str, pool_source: str) -> list[dict]:
    """构造新池 candidates.jsonl 行；merged_rank 严格按 pool order 1..150。"""
    pid = _normalize_pool_id(pool_id)
    spec = POOL_SPECS[pid]
    topics = [str(r['topic']) for r in rows]
    arr = validate_pool_doc_matrix(topics, docs150, rows)
    if str(supplement_label) == 'bge_top100' or 'locked100' in str(supplement_label):
        raise ProtocolError('新池不得伪造成旧 BGE 锁定前百来源')
    out: list[dict] = []
    for i, row in enumerate(rows):
        if str(row.get('domain', domain)) != str(domain):
            raise ValueError(f'{domain}/{row.get("topic")}: query domain 错位')
        if str(row.get('split', 'train')) != 'train':
            raise ValueError(f'{domain}/{row.get("topic")}: 只允许 Train 查询')
        for j, doc in enumerate(arr[i].tolist()):
            out.append({
                'schema': 'joint-candidate-v1',
                'split': 'train',
                'domain': str(domain),
                'conversation': str(row['conversation']),
                'turn': int(row['turn']),
                'topic': str(row['topic']),
                'doc_id': str(doc),
                'merged_rank': int(j + 1),
                'supplement_source': str(supplement_label),
                'pool_source': str(pool_source),
                'rebuild_pool_id': pid,
                'pool_condition': spec['r_condition'],
            })
    if len(out) != len(rows) * POOL_SIZE:
        raise AssertionError('candidate_rows_for_pool 行数错误')
    return out


def map_old_to_new_pool(topics: Sequence[str], old_docs: Any, new_docs: Any,
                        *, allow_missing: bool = True) -> dict:
    """按 doc_id 把旧 150 池位置映射到新 150/100 池位置；拒绝 topic/文档错位。"""
    topic_list = _validate_topic_list(topics)
    old = np.asarray(old_docs, dtype=str)
    new = np.asarray(new_docs, dtype=str)
    if old.ndim != 2 or old.shape[0] != len(topic_list):
        raise ValueError(f'old_docs 形状 {old.shape} 与 topics 不一致')
    if new.ndim != 2 or new.shape[0] != len(topic_list):
        raise ValueError(f'new_docs 形状 {new.shape} 与 topics 不一致')
    n_old, n_new = old.shape[1], new.shape[1]
    old_to_new = np.full((len(topic_list), n_old), -1, dtype=np.int32)
    new_to_old = np.full((len(topic_list), n_new), -1, dtype=np.int32)
    for i, topic in enumerate(topic_list):
        old_row = [str(d) for d in old[i].tolist()]
        new_row = [str(d) for d in new[i].tolist()]
        if any(not d for d in old_row) or len(set(old_row)) != n_old:
            raise ValueError(f'{topic}: 旧池存在空/重复 doc_id')
        if any(not d for d in new_row) or len(set(new_row)) != n_new:
            raise ValueError(f'{topic}: 新池存在空/重复 doc_id')
        new_pos = {d: j for j, d in enumerate(new_row)}
        old_pos = {d: j for j, d in enumerate(old_row)}
        for j, d in enumerate(old_row):
            if d in new_pos:
                old_to_new[i, j] = int(new_pos[d])
            elif not allow_missing:
                raise LabelRemapError(f'{topic}: 旧文档 {d!r} 不在新池，无法完整映射')
        for j, d in enumerate(new_row):
            if d in old_pos:
                new_to_old[i, j] = int(old_pos[d])
            elif not allow_missing:
                raise LabelRemapError(f'{topic}: 新文档 {d!r} 不在旧池，无法完整映射')
    return {'old_to_new': old_to_new, 'new_to_old': new_to_old}


def validate_label_arrays(topics: Sequence[str], y: Any, R: Any, H: Any,
                         *, where: str = 'labels') -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    topic_list = _validate_topic_list(topics)
    y_arr = np.asarray(y, dtype=np.uint8)
    R_arr = np.asarray(R, dtype=np.int32)
    H_arr = np.asarray(H, dtype=np.int32)
    n = len(topic_list)
    if y_arr.shape != (n, POOL_SIZE):
        raise ValueError(f'{where}: y 形状 {y_arr.shape} != {(n, POOL_SIZE)}')
    if ((y_arr != 0) & (y_arr != 1)).any():
        raise ValueError(f'{where}: y 含 0/1 之外的值')
    if R_arr.shape != (n,) or H_arr.shape != (n,):
        raise ValueError(f'{where}: R/H 形状错误 {R_arr.shape}/{H_arr.shape}')
    if (R_arr < 0).any() or (H_arr < 0).any():
        raise ValueError(f'{where}: R/H 含负值')
    if not np.array_equal(H_arr, y_arr.sum(axis=1, dtype=np.int32)):
        raise ValueError(f'{where}: H 与 y.sum 不一致')
    if (H_arr > R_arr).any():
        raise ValueError(f'{where}: 池内正例 H 超过全库正例 R')
    return y_arr, R_arr, H_arr


def build_labels_from_qrels(domain: str, topics: Sequence[str], doc_ids: Any,
                            qrels: Mapping[str, Mapping[str, int]],
                            *, where: str = 'labels') -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按文档 ID 从 qrels 现算新池标签；绝不按旧池位置复用旧标签。"""
    topic_list = _validate_topic_list(topics)
    docs = validate_pool_doc_matrix(topic_list, doc_ids)
    n = len(topic_list)
    y = np.zeros((n, POOL_SIZE), dtype=np.uint8)
    R = np.zeros(n, dtype=np.int32)
    H = np.zeros(n, dtype=np.int32)
    for i, topic in enumerate(topic_list):
        judged = qrels.get(topic, {}) or {}
        if not isinstance(judged, Mapping):
            raise ValueError(f'{where}/{domain}/{topic}: qrels 项不是对象')
        pos = {str(d) for d, rel in judged.items() if int(rel) > 0}
        R[i] = len(pos)
        row = docs[i].tolist()
        for j, d in enumerate(row):
            if str(d) in pos:
                y[i, j] = 1
        H[i] = int(y[i].sum())
    validate_label_arrays(topic_list, y, R, H, where=where)
    return y, R, H


def remap_labels_by_doc_ids(topics: Sequence[str], src_topics: Sequence[str],
                            src_docs: Any, dst_docs: Any, y: Any, R: Any, H: Any,
                            *, require_all_dst_in_src: bool = True) -> dict:
    """旧标签按文档 ID 重映射（仅用于审计/小规模转换）；缺文档一律拒绝。

    新池标签正常由 qrels 现算；本函数不得把旧 150 位置标签直接搬到新池。
    """
    topic_list = _validate_topic_list(topics, 'topics')
    src_topic_list = _validate_topic_list(src_topics, 'src_topics')
    if topic_list != src_topic_list:
        raise LabelRemapError('topics 与 src_topics 顺序或集合不一致，拒绝按位置/ID 重映射')
    src = validate_pool_doc_matrix(src_topic_list, src_docs)
    dst = validate_pool_doc_matrix(topic_list, dst_docs)
    y_src, R_src, H_src = validate_label_arrays(src_topic_list, y, R, H,
                                               where='source_labels')
    mapping = map_old_to_new_pool(topic_list, src, dst, allow_missing=False)
    # map_old_to_new_pool 的 new_to_old 是从 dst -> src；这里直接用位置映射
    new_to_old = mapping['new_to_old']
    if require_all_dst_in_src and (new_to_old < 0).any():
        raise LabelRemapError('目标池含旧标签未知文档，拒绝重映射')
    n = len(topic_list)
    y_new = np.zeros_like(y_src)
    for i in range(n):
        for j in range(dst.shape[1]):
            k = int(new_to_old[i, j])
            if k >= 0:
                y_new[i, j] = y_src[i, k]
    H_new = y_new.sum(axis=1, dtype=np.int32)
    validate_label_arrays(topic_list, y_new, R_src, H_new, where='remapped_labels')
    return {'y': y_new, 'R': R_src.copy(), 'H': H_new, 'new_to_old': new_to_old}


def select_new_baseline_from_x(x150: Any, g150: Any, p150: Any,
                               pool_docs: Any, *, base_depth: int = BASE_DEPTH,
                               pool_size: int = POOL_SIZE) -> dict:
    """新池 OOF x150 -> float64 稳定降序前 100；同一 I 抽 x/g/p 与文档。"""
    x = np.asarray(x150, dtype=np.float32)
    g = np.asarray(g150, dtype=np.float32)
    p = np.asarray(p150, dtype=np.float32)
    docs = np.asarray(pool_docs, dtype=str)
    if x.ndim != 2 or x.shape[1] != pool_size:
        raise ValueError(f'x150 形状 {x.shape} != (N,{pool_size})')
    n = x.shape[0]
    if g.shape != (n, pool_size) or p.shape != (n, pool_size):
        raise ValueError(f'g150/p150 形状错误 {g.shape}/{p.shape}')
    if docs.shape != (n, pool_size):
        raise ValueError(f'pool_docs 形状 {docs.shape} != {(n, pool_size)}')
    if not (np.isfinite(x.astype(np.float64)).all()
            and np.isfinite(g.astype(np.float64)).all()
            and np.isfinite(p.astype(np.float64)).all()):
        raise ValueError('x/g/p 含非有限值')
    if base_depth != BASE_DEPTH:
        raise ValueError(f'基线深度固定 {BASE_DEPTH}，收到 {base_depth}')
    order = np.argsort(-x.astype(np.float64), axis=1, kind='stable')
    base_index = order[:, :base_depth].astype(np.int64)
    rows = np.arange(n, dtype=np.int64)[:, None]
    x_base = x[rows, base_index].astype(np.float32)
    g_base = g[rows, base_index].astype(np.float32)
    p_base = p[rows, base_index].astype(np.float32)
    doc_base = docs[rows, base_index]
    if any(len(set(doc_base[i].tolist())) != base_depth for i in range(n)):
        raise ValueError('新池基线前百出现重复文档')
    return {
        'base_index': base_index,
        'x': x_base,
        'g': g_base,
        'p': p_base,
        'doc_ids': doc_base,
        'order150': order.astype(np.int64),
    }


# --------------------------------------------------------------------------- 池选择（优先复用 R 覆盖模块）

def _pool_spec(pool_id: str) -> dict[str, str]:
    return dict(POOL_SPECS[_normalize_pool_id(pool_id)])


def _fallback_rrf_pool_docs(cfg: Mapping[str, Any], S: Path, domain: str,
                            rows: Sequence[Mapping[str, Any]],
                            rankings: Mapping[str, Any]) -> list[list[str]]:
    from retrieval import joint_hybrid as H
    from retrieval import joint_bge as JB
    legacy = _legacy_cfg(cfg)
    hy = dict(cfg.get('hybrid') or {})
    retrieval_depth = int(hy.get('depth', 300))
    rrf_k = float(hy.get('rrf_k', 60.0))
    weights_t1 = dict(hy.get('weights_first_turn') or {})
    weights_t2 = dict(hy.get('weights_follow_up') or {})
    if not weights_t1 or not weights_t2:
        raise ValueError('配置缺少 hybrid 权重')
    ids, texts = J.corpus(domain, legacy)
    doc_index = {d: i for i, d in enumerate(ids)}
    n_docs = len(ids)
    lexical = H._make_lexical_index(domain, legacy, ids, texts)
    if list(getattr(lexical, 'ids', ids)) != ids:
        raise ValueError(f'{domain}: 词法索引文档顺序与官方语料不一致')
    topics = [str(r['topic']) for r in rows]
    if rankings.get('schema') != JB.SCHEMA_RANKINGS:
        raise ValueError(f'{domain}: bge_rankings schema 不一致')
    qhash = J.query_keys_hash(rows)
    if rankings.get('queries_hash') != qhash:
        raise ValueError(f'{domain}: bge_rankings queries_hash 不一致')
    stored_view = rankings.get('views') or {}
    out: list[list[str]] = []
    for row, topic in zip(rows, topics):
        qs = H._lexical_scores_safe(lexical, str(row['query']), n_docs)
        fs = H._lexical_scores_safe(lexical, BASE.full_query(dict(row)), n_docs)
        h_text = str(row.get('history') or '')
        last_text = H.extract_last_turn(h_text)
        qls = (H._lexical_scores_safe(lexical, H.query_with_last_turn(row), n_docs)
               if last_text else qs)
        b1_idx, b1_sc = H._topk_1d(fs, retrieval_depth, positive_only=True)
        b0_idx, b0_sc = H._topk_1d(qs, retrieval_depth, positive_only=True)
        bl_idx, bl_sc = H._topk_1d(qls, retrieval_depth, positive_only=True)
        views_topk = {'b1': (b1_idx, b1_sc), 'b0': (b0_idx, b0_sc), 'bl': (bl_idx, bl_sc)}
        for view_name, key in (('full', 'df'), ('current', 'dc')):
            entry = (stored_view.get(view_name) or {}).get(topic)
            if entry is None:
                raise ValueError(f'{domain}/{topic}: 缺少 BGE {view_name} 排名')
            raw_docs = entry.get('doc_ids') if isinstance(entry, Mapping) else entry
            raw_scores = entry.get('scores') if isinstance(entry, Mapping) else None
            if not isinstance(raw_docs, (list, tuple)) or raw_scores is None:
                raise ValueError(f'{domain}/{topic}: BGE {view_name} 缺少 doc_ids/scores')
            if len(raw_docs) != len(raw_scores):
                raise ValueError(f'{domain}/{topic}: BGE {view_name} 长度不一致')
            if len(raw_docs) < retrieval_depth:
                raise ValueError(f'{domain}/{topic}: BGE {view_name} 深度不足')
            cap_docs = [str(x) for x in list(raw_docs)[:retrieval_depth]]
            cap_scores = [float(x) for x in list(raw_scores)[:retrieval_depth]]
            missing = [x for x in cap_docs if x not in doc_index]
            if missing:
                raise ValueError(f'{domain}/{topic}: BGE 文档不在语料: {missing[:3]}')
            idx_arr = np.asarray([doc_index[x] for x in cap_docs], dtype=np.int64)
            views_topk[key] = (idx_arr, np.asarray(cap_scores, dtype=np.float32))
        weights = weights_t1 if int(row.get('depth', 0)) == 0 else weights_t2
        res = weighted_rrf_pool_from_views(views_topk, weights, rrf_k=rrf_k,
                                           pool_size=POOL_SIZE)
        docs = [ids[int(i)] for i in res['doc_indices'].tolist()]
        if len(set(docs)) != POOL_SIZE:
            raise ValueError(f'{domain}/{topic}: RRF 候选池重复')
        out.append(docs)
    return out


def _select_pool_docs(cfg: Mapping[str, Any], S: Path, domain: str, pool_id: str,
                      rows: Sequence[Mapping[str, Any]] | None = None) -> tuple[np.ndarray, dict]:
    pid = _normalize_pool_id(pool_id)
    spec = POOL_SPECS[pid]
    legacy = _legacy_cfg(cfg)
    if rows is None:
        rows = T.load_queries_source(S, 'train', domain, legacy)
    topics = [str(r['topic']) for r in rows]
    candidates: list[list[str]] | None = None
    meta: dict[str, Any] = {'pool_id': pid, 'r_condition': spec['r_condition'],
                            'pool_source': spec['pool_source'], 'pool_kind': spec['pool_kind']}
    try:
        from retrieval import top100_ablation_retrieval as RT
    except Exception as exc:
        RT = None  # type: ignore
        meta['retrieval_import_error'] = repr(exc)
    if RT is not None and hasattr(RT, 'load_domain_inputs') and hasattr(RT, 'pool_for_condition'):
        inputs = RT.load_domain_inputs(cfg, S, domain)
        res = RT.pool_for_condition(spec['r_condition'], inputs, cfg)
        docs = res.get('doc_ids')
        candidates = validate_pool_doc_matrix(topics, docs)
        meta.update({
            'builder': 'retrieval.top100_ablation_retrieval',
            'builder_condition': spec['r_condition'],
            'condition_metadata': copy.deepcopy(dict(res.get('metadata') or {})),
            'lock_applied': bool((res.get('metadata') or {}).get('lock_applied', False)),
        })
        if meta['lock_applied']:
            raise ProtocolError(f'{pid}: 重建池不得锁定 BGE 前百')
    else:
        rankings_path = S / 'shared' / 'train' / domain / 'bge_rankings.json'
        if not rankings_path.is_file():
            raise MissingDependencyError(f'缺少 BGE 排名: {rankings_path}')
        rankings = J.read_json(rankings_path)
        if spec['pool_kind'] == 'dense':
            candidates = dense_pool_docs_from_rankings(rankings, topics, cap=POOL_SIZE)
        else:
            candidates = _fallback_rrf_pool_docs(cfg, S, domain, rows, rankings)
        meta.update({'builder': 'local_compatible_fallback',
                     'lock_applied': False})
    arr = validate_pool_doc_matrix(topics, candidates)
    meta.update({
        'domain': domain,
        'topics': topics,
        'turns': int(len(topics)),
        'pool_size': POOL_SIZE,
        'candidate_hash': J.candidate_order_hash(topics, arr.tolist()),
        'query_hash': J.query_keys_hash(rows),
        'supplement_source_label': spec['supplement_label'],
        'merged_rank_rule': 'pool order 1..150; no BGE lock, no hybrid supplement',
        'source_candidate_hash': None,
    })
    return arr, meta


# --------------------------------------------------------------------------- 工作区读取与基础特征

def _load_workspace_queries(work: Path, domain: str, cfg: Mapping[str, Any]) -> list[dict]:
    path = work / 'shared' / 'train' / domain / 'queries.json'
    if not path.is_file():
        raise MissingDependencyError(f'缺少工作区查询表: {path}')
    rows = T.load_queries_source(work, 'train', domain, _legacy_cfg(cfg))
    if not rows:
        raise ValueError(f'{domain}: 查询表为空')
    return [{k: r.get(k) for k in (
        'split', 'domain', 'conversation', 'turn', 'topic', 'depth', 'query', 'history')}
        for r in rows]


def _load_workspace_candidates(work: Path, domain: str, cfg: Mapping[str, Any]
                               ) -> dict[str, Any]:
    queries = _load_workspace_queries(work, domain, cfg)
    topics = [str(r['topic']) for r in queries]
    cand_path = work / 'shared' / 'train' / domain / 'candidates.jsonl'
    meta_path = work / 'shared' / 'train' / domain / 'candidates.meta.json'
    if not cand_path.is_file() or not meta_path.is_file():
        raise MissingDependencyError(f'缺少工作区候选表或 meta: {cand_path} / {meta_path}')
    meta = J.read_json(meta_path)
    if not isinstance(meta, Mapping):
        raise ValueError(f'{meta_path}: 必须为 JSON 对象')
    if meta.get('schema') not in (None, 'joint-candidates-meta-v1'):
        raise ValueError(f'{meta_path}: schema 错误 {meta.get("schema")!r}')
    if str(meta.get('split', 'train')) != 'train' or str(meta.get('domain', domain)) != domain:
        raise ValueError(f'{meta_path}: split/domain 不一致')
    qhash = J.query_keys_hash(queries)
    if meta.get('query_hash') != qhash:
        raise ValueError(f'{meta_path}: query_hash 不一致')
    q_by_topic = {str(r['topic']): r for r in queries}
    buckets: dict[str, list[dict]] = {}
    raw = J.read_jsonl(cand_path)
    for lineno, item in enumerate(raw, 1):
        if not isinstance(item, Mapping):
            raise ValueError(f'{cand_path}:{lineno}: 候选行不是对象')
        topic = str(item.get('topic', ''))
        if topic not in q_by_topic:
            raise ValueError(f'{cand_path}:{lineno}: 未知 topic {topic!r}')
        if str(item.get('split', 'train')) != 'train':
            raise ValueError(f'{cand_path}:{lineno}: split 错位')
        if str(item.get('domain', domain)) != domain:
            raise ValueError(f'{cand_path}:{lineno}: domain 错位')
        q = q_by_topic[topic]
        if 'conversation' in item and str(item['conversation']) != str(q['conversation']):
            raise ValueError(f'{cand_path}:{lineno}: conversation 错位')
        if 'turn' in item and int(item['turn']) != int(q['turn']):
            raise ValueError(f'{cand_path}:{lineno}: turn 错位')
        if 'doc_id' not in item or 'merged_rank' not in item:
            raise ValueError(f'{cand_path}:{lineno}: 缺少 doc_id/merged_rank')
        buckets.setdefault(topic, []).append(dict(item))
    if set(buckets) != set(topics):
        raise ValueError(f'{cand_path}: topic 集合不一致')
    rows_by_topic: dict[str, list[dict]] = {}
    doc_rows: list[list[str]] = []
    for topic in topics:
        items = buckets[topic]
        if len(items) != POOL_SIZE:
            raise ValueError(f'{cand_path}/{topic}: 候选数 {len(items)} != {POOL_SIZE}')
        ranked = sorted(items, key=lambda x: _safe_int(x['merged_rank'], f'{topic}.merged_rank'))
        ranks = [int(x['merged_rank']) for x in ranked]
        if ranks != list(range(1, POOL_SIZE + 1)):
            raise ValueError(f'{cand_path}/{topic}: merged_rank 不是 1..{POOL_SIZE} 连续')
        docs = [str(x['doc_id']) for x in ranked]
        if any(not d for d in docs) or len(set(docs)) != POOL_SIZE:
            raise ValueError(f'{cand_path}/{topic}: doc_id 为空或重复')
        rows_by_topic[topic] = ranked
        doc_rows.append(docs)
    chash = J.candidate_order_hash(topics, doc_rows)
    if meta.get('candidate_hash') != chash:
        raise ValueError(f'{meta_path}: candidate_hash 不一致')
    return {
        'queries': queries,
        'topics': topics,
        'docs150': np.asarray(doc_rows, dtype=str),
        'rows_by_topic': rows_by_topic,
        'meta': dict(meta),
        'query_hash': qhash,
        'candidate_hash': chash,
        'candidates_path': cand_path,
        'meta_path': meta_path,
    }


def _load_s_old_docs(S: Path, domain: str, cfg: Mapping[str, Any]) -> np.ndarray:
    _rows, docs, _qh, _ch = T.load_candidate_table(S, 'train', domain, _legacy_cfg(cfg))
    return np.asarray(docs, dtype=str)


def _validate_rankings(rankings: Mapping[str, Any], domain: str, topics: Sequence[str],
                       queries_hash: str, min_depth: int) -> None:
    if not isinstance(rankings, Mapping):
        raise ValueError('bge_rankings 必须为对象')
    if rankings.get('schema') != 'joint-bge-rankings-v1':
        raise ValueError(f'bge_rankings schema 错误: {rankings.get("schema")!r}')
    if str(rankings.get('domain')) != domain or str(rankings.get('split')) != 'train':
        raise ValueError('bge_rankings domain/split 不一致')
    if rankings.get('queries_hash') != queries_hash:
        raise ValueError('bge_rankings queries_hash 不一致')
    depth = rankings.get('depth')
    if depth is None or int(depth) < int(min_depth):
        raise ValueError(f'bge_rankings depth {depth} < 要求 {min_depth}')
    views = rankings.get('views')
    if not isinstance(views, Mapping):
        raise ValueError('bge_rankings 缺少 views')
    for view in ('full', 'current'):
        vm = views.get(view)
        if not isinstance(vm, Mapping) or set(str(k) for k in vm) != set(topics):
            raise ValueError(f'bge_rankings views.{view} topic 集合不一致')


def build_pre_bge_bundle(*, domain: str, rows: Sequence[Mapping[str, Any]],
                         docs150: Any, corpus_ids: Sequence[str],
                         corpus_texts: Sequence[str], rankings: Mapping[str, Any],
                         lexical: Any, cfg: Mapping[str, Any],
                         query_hash: str | None = None,
                         candidate_hash: str | None = None) -> dict:
    """为任意 150 池重算词法、RRF 与上下文特征（与 joint_hybrid.merge 同式）。

    不依赖旧候选顺序：每轮读全库 BM25/BGE 视图，按 P 池的文档顺序写入特征。
    """
    from collections import Counter
    from retrieval import joint_hybrid as H

    topics = _validate_topic_list([str(r['topic']) for r in rows])
    if len(rows) != len(topics):
        raise ValueError('rows topics 数量错误')
    docs = validate_pool_doc_matrix(topics, docs150)
    if len(corpus_ids) != len(corpus_texts):
        raise ValueError('corpus_ids 与 corpus_texts 长度不一致')
    ids = [str(x) for x in corpus_ids]
    texts = [str(x) for x in corpus_texts]
    if len(ids) != len(set(ids)) or any(not d for d in ids):
        raise ValueError('语料 doc_id 为空或重复')
    doc_index = {d: i for i, d in enumerate(ids)}
    n_docs = len(ids)
    if n_docs <= 0:
        raise ValueError('语料为空')
    for count, text in zip(ids, texts):
        if not isinstance(text, str):
            raise ValueError(f'语料正文不是字符串: {count}')
    for i, topic in enumerate(topics):
        missing = [d for d in docs[i].tolist() if d not in doc_index]
        if missing:
            raise ValueError(f'{topic}: 候选不在语料: {missing[:3]}')

    qhash = str(query_hash or J.query_keys_hash(rows))
    chash = str(candidate_hash or J.candidate_order_hash(topics, docs.tolist()))
    hy = dict(cfg.get('hybrid') or {})
    cand = dict(cfg.get('candidate') or {})
    retrieval_depth = int(hy.get('depth', 300))
    rrf_k = float(hy.get('rrf_k', 60.0))
    weights_t1 = dict(hy.get('weights_first_turn') or {})
    weights_t2 = dict(hy.get('weights_follow_up') or {})
    if not weights_t1 or not weights_t2:
        raise ValueError('配置缺少 hybrid 权重')
    locked_bge = int(cand.get('locked_bge', 100))
    supplement_count = int(cand.get('hybrid_supplement', 50))
    primary_pool_depth = int(hy.get('primary_pool_depth', 100))
    pool_size = int(cand.get('pool_size', POOL_SIZE))
    if pool_size != POOL_SIZE:
        raise ValueError(f'候选池固定 {POOL_SIZE}，收到 {pool_size}')
    _validate_rankings(rankings, domain, topics, qhash, retrieval_depth)

    if not hasattr(lexical, 'lookup') or not hasattr(lexical, 'scores'):
        raise ValueError('lexical 对象缺少 lookup/scores 接口')
    lex_ids = getattr(lexical, 'ids', None)
    if lex_ids is not None and [str(x) for x in lex_ids] != ids:
        raise ValueError('词法索引文档顺序与语料不一致')

    doc_tokens = [BASE.tokenize(t) for t in texts]
    df = Counter(tok for toks in doc_tokens for tok in set(toks))
    idf = {tok: math.log((n_docs + 1) / (n + 1)) + 1.0 for tok, n in df.items()}
    doc_cache = H.DocPassageCache(doc_tokens, window_size=150, stride=75)

    N = len(rows)
    K = POOL_SIZE
    pre_F = len(H.PRE_BGE_COLUMNS)
    pre_features = np.full((N, K, pre_F), np.nan, dtype=np.float32)
    pre_mask = np.zeros((N, K, pre_F), dtype=bool)
    ctx_F = len(H.CONTEXT_COLUMNS)
    context = np.zeros((N, ctx_F), dtype=np.float32)
    context_mask = np.ones((N, ctx_F), dtype=bool)
    rrf_top5: dict[str, list[str]] = {}
    view_raw = rankings['views']

    def _bge_view_indices(view: str, topic: str) -> tuple[np.ndarray, np.ndarray]:
        entry = view_raw[view][topic]
        if not isinstance(entry, Mapping):
            raise ValueError(f'{domain}/{topic}: BGE {view} 项不是对象')
        dlist = entry.get('doc_ids')
        slist = entry.get('scores')
        if not isinstance(dlist, (list, tuple)) or not isinstance(slist, (list, tuple)):
            raise ValueError(f'{domain}/{topic}: BGE {view} 缺少 doc_ids/scores')
        if len(dlist) != len(slist) or len(dlist) < retrieval_depth:
            raise ValueError(f'{domain}/{topic}: BGE {view} 长度/深度非法')
        dlist = [str(x) for x in dlist]
        if any(not d for d in dlist) or len(set(dlist)) != len(dlist):
            raise ValueError(f'{domain}/{topic}: BGE {view} doc_ids 空或重复')
        missing = [d for d in dlist if d not in doc_index]
        if missing:
            raise ValueError(f'{domain}/{topic}: BGE {view} 文档不在语料: {missing[:3]}')
        sarr = np.asarray([float(x) for x in slist], dtype=np.float64)
        if not np.isfinite(sarr).all():
            raise ValueError(f'{domain}/{topic}: BGE {view} 分数含非有限值')
        idx = np.asarray([doc_index[d] for d in dlist], dtype=np.int64)
        return idx, sarr.astype(np.float32)

    for qi, row in enumerate(rows):
        topic = topics[qi]
        if str(row.get('topic')) != topic:
            raise ValueError(f'{domain}: row topic 错位 {row.get("topic")!r} != {topic!r}')
        q_text = str(row.get('query', '') or '')
        h_text = str(row.get('history', '') or '')
        full_text = BASE.full_query(dict(row))
        last_text = H.extract_last_turn(h_text)
        qs = H._lexical_scores_safe(lexical, q_text, n_docs)
        fs = H._lexical_scores_safe(lexical, full_text, n_docs)
        hs = H._lexical_scores_safe(lexical, h_text, n_docs)
        ls = H._lexical_scores_safe(lexical, last_text, n_docs)
        qls = (H._lexical_scores_safe(lexical, H.query_with_last_turn(row), n_docs)
               if last_text else qs)
        b1_idx, b1_sc = H._topk_1d(fs, retrieval_depth, positive_only=True)
        b0_idx, b0_sc = H._topk_1d(qs, retrieval_depth, positive_only=True)
        bl_idx, bl_sc = H._topk_1d(qls, retrieval_depth, positive_only=True)
        df_idx, df_sc = _bge_view_indices('full', topic)
        dc_idx, dc_sc = _bge_view_indices('current', topic)
        views_topk = {
            'b1': (b1_idx, b1_sc),
            'b0': (b0_idx, b0_sc),
            'bl': (bl_idx, bl_sc),
            'df': (df_idx, df_sc),
            'dc': (dc_idx, dc_sc),
        }
        weights = weights_t1 if int(row.get('depth', 0)) == 0 else weights_t2
        fusion = H.select_candidate_pool(
            views_topk=views_topk,
            bge_full=(df_idx, df_sc),
            depth_turn=int(row.get('depth', 0)),
            weights_t1=weights_t1,
            weights_t2=weights_t2,
            rrf_k=rrf_k,
            pool_size=pool_size,
            locked_bge=locked_bge,
            supplement_count=supplement_count,
            primary_pool_depth=primary_pool_depth,
            retrieval_depth=retrieval_depth,
        )
        rank_maps = fusion['rank_maps']
        score_maps = fusion['score_maps']
        mm_maps = fusion['mm_maps']
        mm_weights = fusion['mm_weights']
        rrf_map = fusion['rrf_map']
        rrf_rank = fusion['rrf_rank']
        rrf_ranked = fusion['rrf_ranked']

        doc_row = [str(d) for d in docs[qi].tolist()]
        doc_indices = [int(doc_index[d]) for d in doc_row]
        if len(set(doc_indices)) != POOL_SIZE:
            raise ValueError(f'{domain}/{topic}: 候选池重复')
        lex_feats, turn_feats = H.compute_lexical_row(
            row, doc_row, doc_cache, idf, lexical,
            {'q': qs, 'h': hs, 'full': fs, 'last': ls},
        )
        if lex_feats.shape != (POOL_SIZE, len(H.LEXICAL_COLUMNS)):
            raise RuntimeError('词法特征形状错误')
        if turn_feats.shape != (POOL_SIZE, len(H.TURN_COLUMNS)):
            raise RuntimeError('轮次特征形状错误')
        for ci, name in enumerate(H.LEXICAL_COLUMNS):
            j = H.PRE_BGE_COLUMNS.index(name)
            pre_features[qi, :, j] = lex_feats[:, ci]
            pre_mask[qi, :, j] = True
        for ci, name in enumerate(H.TURN_COLUMNS):
            j = H.PRE_BGE_COLUMNS.index(name)
            pre_features[qi, :, j] = turn_feats[:, ci]
            pre_mask[qi, :, j] = True

        rrf_vals = np.full(POOL_SIZE, np.nan, dtype=np.float32)
        for ci, d in enumerate(doc_indices):
            rrf_s = rrf_map.get(d)
            if rrf_s is not None:
                rrf_vals[ci] = float(rrf_s)
        rrf_z, rrf_z_mask = H._row_zscore(rrf_vals)
        for ci, d in enumerate(doc_indices):
            vals: dict[str, float] = {
                'rrf_score': float(rrf_map[d]) if d in rrf_map else np.nan,
                'rrf_score_z': float(rrf_z[ci]) if rrf_z_mask[ci] else np.nan,
                'rrf_rank_inv': (1.0 / rrf_rank[d]) if d in rrf_rank else np.nan,
                'rrf_minmax_score': float(sum(
                    float(w) * float(mm_maps[name].get(d, 0.0))
                    for name, w in mm_weights.items())),
                'multi_source_cnt': float(sum(
                    1 for name in H.VIEWS
                    if rank_maps[name].get(d) is not None and rank_maps[name].get(d) <= 100)),
                'both_lex_dense': 1.0 if (
                    rank_maps['b1'].get(d) is not None and rank_maps['b1'][d] <= 100
                    and rank_maps['df'].get(d) is not None and rank_maps['df'][d] <= 100
                ) else 0.0,
            }
            for name in H.VIEWS:
                rk = rank_maps[name].get(d)
                vals[f'rrf_{name}_inv_rank'] = (
                    1.0 / (rrf_k + rk) if rk is not None else np.nan)
            depth_f = float(retrieval_depth)
            rk_b1 = rank_maps['b1'].get(d)
            rk_df = rank_maps['df'].get(d)
            b1_pct = (depth_f - min(float(rk_b1) if rk_b1 is not None else depth_f, depth_f)) / depth_f
            df_pct = (depth_f - min(float(rk_df) if rk_df is not None else depth_f, depth_f)) / depth_f
            vals['df_minus_b1_rank'] = float(df_pct - b1_pct)
            vals['lex_dense_agreement'] = float(1.0 - abs(df_pct - b1_pct))
            for name, val in vals.items():
                j = H.PRE_BGE_COLUMNS.index(name)
                if isinstance(val, float) and math.isnan(val):
                    pre_features[qi, ci, j] = np.nan
                    pre_mask[qi, ci, j] = False
                else:
                    pre_features[qi, ci, j] = float(val)
                    pre_mask[qi, ci, j] = True

        df_entry = view_raw['full'][topic]
        dc_entry = view_raw['current'][topic]
        df_scores_list = [float(x) for x in df_entry.get('scores', [])]
        dc_scores_list = [float(x) for x in dc_entry.get('scores', [])]
        rrf_sorted_scores = [float(s) for _, s in rrf_ranked]
        b1_top_scores = [float(x) for x in b1_sc.tolist()]
        gap_bge_1_2 = (df_scores_list[0] - df_scores_list[1]) if len(df_scores_list) >= 2 else 0.0
        gap_bge_1_10 = (df_scores_list[0] - df_scores_list[min(9, len(df_scores_list) - 1)]
                        if len(df_scores_list) >= 2 else 0.0)
        gap_rrf = (rrf_sorted_scores[0] - rrf_sorted_scores[1]) if len(rrf_sorted_scores) >= 2 else 0.0
        gap_bm25 = (b1_top_scores[0] - b1_top_scores[min(9, len(b1_top_scores) - 1)]
                    if len(b1_top_scores) >= 2 else 0.0)
        df_top10 = set(int(x) for x in df_idx[:10].tolist())
        dc_top10 = set(int(x) for x in dc_idx[:10].tolist())
        b1_top10 = set(int(x) for x in b1_idx[:10].tolist())
        rrf_top10 = set(int(d) for d, _ in rrf_ranked[:10])
        context[qi] = np.asarray([
            1.0 if int(row.get('depth', 0)) == 0 else 0.0,
            1.0 if h_text.strip() else 0.0,
            math.log1p(len(BASE.tokenize(h_text))),
            gap_bge_1_2, gap_bge_1_10, gap_rrf, gap_bm25,
            len(df_top10 & rrf_top10) / 10.0,
            len(df_top10 & b1_top10) / 10.0,
            len(rrf_top10 & b1_top10) / 10.0,
            len(df_top10 & dc_top10) / 10.0,
        ], dtype=np.float32)
        rrf_top5[topic] = [ids[int(d)] for d, _ in rrf_ranked[:5]]
        if qi % 32 == 0 or qi + 1 == N:
            print(f'P_PRE_BGE {domain} {qi + 1}/{N}', flush=True)

    if not np.isfinite(pre_features[pre_mask]).all():
        raise ValueError('pre-BGE 有效掩码处出现非有限值')
    if np.any(np.isfinite(pre_features[~pre_mask])):
        raise ValueError('pre-BGE 无效掩码处应为 NaN')
    if not np.isfinite(context).all():
        raise ValueError('context 出现非有限值')
    for col in H.PRE_BGE_COLUMNS:
        if int(pre_mask[:, :, H.PRE_BGE_COLUMNS.index(col)].sum()) == 0:
            raise ValueError(f'pre-BGE 特征列从未有效: {col}')
    return {
        'features': pre_features,
        'mask': pre_mask,
        'context': context,
        'context_mask': context_mask,
        'columns': list(H.PRE_BGE_COLUMNS),
        'context_columns': list(H.CONTEXT_COLUMNS),
        'rrf_top5': rrf_top5,
        'query_hash': qhash,
        'candidate_hash': chash,
        'topics': topics,
    }


# --------------------------------------------------------------------------- 阶段调度与依赖

def _module_code_sha() -> str:
    try:
        return J.sha256_file(Path(__file__).resolve())
    except OSError:
        return ''


def _stage_signature(stage: str, pool_id: str, domain_key: str,
                     payload: Mapping[str, Any]) -> str:
    return J.fingerprint({
        'schema': SCHEMA_STAGE,
        'stage': stage,
        'pool_id': pool_id,
        'key': str(domain_key),
        'pipeline_code_sha': _module_code_sha(),
        'git_sha': _git_sha(),
        'payload': dict(payload),
    })


def _require_stage_meta(work: Path, stage: str, key: str, root: Path) -> dict:
    path = stage_meta_path(work, stage, key)
    if not path.is_file():
        raise MissingDependencyError(f'缺少前置阶段产物 {stage}/{key}: {path}')
    meta = J.read_json(path)
    if not isinstance(meta, Mapping) or meta.get('schema') != SCHEMA_STAGE:
        raise MissingDependencyError(f'前置阶段元数据格式错误: {path}')
    files_records = meta.get('files')
    if stage == 'bge':
        # features 阶段会按 joint_hybrid 语义更新 candidates.meta.json（追加特征哈希），
        # 因此 bge 阶段的不可变文件哈希不锁定该文件；这里改为校验其 current candidate_hash。
        cur_meta_p = work / 'shared' / 'train' / str(key) / 'candidates.meta.json'
        if cur_meta_p.is_file() and meta.get('candidate_hash') is not None:
            try:
                cur_meta = J.read_json(cur_meta_p)
            except Exception as exc:  # noqa: BLE001
                raise MissingDependencyError(f'候选元数据不可解析: {cur_meta_p}: {exc!r}') from exc
            if str(cur_meta.get('candidate_hash')) != str(meta.get('candidate_hash')):
                raise MissingDependencyError(
                    f'候选元数据 candidate_hash 不一致: {cur_meta_p}')
        if isinstance(files_records, list):
            files_records = [r for r in files_records
                             if not str((r or {}).get('path', '')).endswith('candidates.meta.json')]
    problems = _verify_file_records(files_records, root)
    if problems:
        raise MissingDependencyError(f'前置阶段产物校验失败 {stage}/{key}: {problems[:3]}')
    return dict(meta)


def _run_stage_items(root: Path, cfg: Mapping[str, Any], pool_id: str, stage: str,
                     items: Sequence[Any], fn: Callable[[Any], dict], *,
                     kind: str = 'domains') -> dict:
    work = work_dir(root, pool_id)
    results: dict[str, dict] = {}
    failures: dict[str, dict] = {}
    for item in items:
        key = str(item)
        started = time.perf_counter()
        try:
            rec = dict(fn(item))
            rec.setdefault('status', 'ok')
            if rec['status'] != 'resumed':
                rec.setdefault('seconds', max(0.0, time.perf_counter() - started))
            else:
                rec.setdefault('seconds', 0.0)
            rec['signature'] = str(rec.get('signature', _stage_signature(
                stage, pool_id, key, {'missing_signature': True})))
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            rec = {
                'status': 'failed', 'stage': stage, 'key': key,
                'seconds': max(0.0, time.perf_counter() - started),
                'error': repr(exc), 'traceback': traceback.format_exc(),
            }
            failures[key] = rec
        rec.setdefault('stage', stage)
        rec.setdefault('key', key)
        _record_stage_result(root, work, cfg, pool_id, stage, key, kind, rec)
        results[key] = rec
    if failures:
        detail = {k: v.get('error') for k, v in failures.items()}
        raise StageExecutionError(f'{stage} 阶段失败: {detail}', failures=failures)
    return {'stage': stage, 'root': str(root), 'pool_id': pool_id,
            'results': results, 'failures': {}}


def _stage_plan_entry(work: Path, stage: str) -> dict:
    return {'stage': stage, 'depends_on': list(STAGE_DEPS.get(stage, ())),
            'status': ('complete' if stage_meta_path(work, stage, 'plan').is_file()
                       else 'missing')}


def stage_plan(root: Path | str, cfg: Mapping[str, Any], pool_id: str = 'P-dense', *,
               source_root: Path | str | None = None,
               domains: Sequence[str] | None = None,
               fold: int | None = None, dry_run: bool = True) -> dict:
    """只读计划：依赖图、来源状态、输入预算与计划写入路径（不写产物）。"""
    root_p = Path(root).resolve()
    pid = _normalize_pool_id(pool_id)
    row, params = _row_and_params(cfg, pid)
    _validate_canonical_pool_params(params, pid)
    cfg_audit = _config_hashes(cfg)
    dom_list = _resolve_domains(cfg, domains)
    S_override = str(source_root) if source_root is not None else None
    S = _source_root(cfg, S_override)
    work = work_dir(root_p, pid)
    status = _read_status(work, pid) if work.is_dir() else {'stages': {}}
    turns_by_domain: dict[str, int] = {}
    convs_by_domain: dict[str, int] = {}
    source_ok = True
    source_errors = []
    for d in dom_list:
        qpath = S / 'shared' / 'train' / d / 'queries.json'
        if qpath.is_file():
            try:
                qrows = J.read_json(qpath)
                turns_by_domain[d] = len(qrows)
                convs_by_domain[d] = len({str(r.get('conversation')) for r in qrows})
            except Exception as exc:  # noqa: BLE001
                source_ok = False
                source_errors.append(f'{qpath}: {exc!r}')
        else:
            source_ok = False
            source_errors.append(f'缺少 S 查询表: {qpath}')
    expected_turns = int(sum(turns_by_domain.values())) if turns_by_domain else None
    stages = []
    for st in BUILD_STAGES:
        deps = list(STAGE_DEPS.get(st, ()))
        met = (status.get('stages') or {}).get(st) or {}
        stages.append({
            'stage': st, 'depends_on': deps,
            'status': met.get('status', 'missing'),
            'planned_meta': str(stage_meta_path(work, st, '<domain-or-fold>')),
        })
    planned_paths = {
        'work_dir': str(work),
        'manifest': str(manifest_path(work)),
        'status': str(status_path(work)),
        'pool_files': [str(domain_dir(work, d) / 'candidates.jsonl') for d in dom_list],
        'oof': [str(root_p / 'oof' / pid / f'{d}.npz') for d in dom_list],
        'rebuild_shared': [str(root_p / 'shared' / 'rebuild' / pid / d / 'candidates.jsonl')
                           for d in dom_list],
        'mapping': [str(work / 'mapping' / f'{d}.npz') for d in dom_list],
    }
    return {
        'schema': 'top100-ablation-full-plan-v1',
        'stage': 'plan', 'pool_id': pid, 'row_id': pid,
        'row': dict(row), 'params': dict(params),
        'pool_condition': POOL_SPECS[pid]['r_condition'],
        'pool_source': POOL_SPECS[pid]['pool_source'],
        'source_root': str(S), 'source_override': S_override,
        'source_exists': S.is_dir(), 'source_ok': source_ok,
        'source_errors': source_errors,
        'domains': dom_list, 'fold': fold,
        'config': cfg_audit,
        'git_sha': _git_sha(),
        'code_sha': _module_code_sha(),
        'input_budget': {
            'domains': len(dom_list),
            'turns_total': expected_turns,
            'conversations_total': int(sum(convs_by_domain.values())) if convs_by_domain else None,
            'pool_size': POOL_SIZE,
            'base_depth': BASE_DEPTH,
            'lighton_pair_upper_bound': (expected_turns * POOL_SIZE
                                         if expected_turns is not None else None),
            'adapter_pairs': expected_turns * BASE_DEPTH if expected_turns is not None else None,
            'view_pairs': expected_turns * VIEW_DEPTH * len(VIEW_IDS) if expected_turns is not None else None,
            'turns_by_domain': turns_by_domain,
        },
        'stages': stages,
        'planned_paths': planned_paths,
        'dry_run': bool(dry_run),
        'no_heldout_split_access': True,
        'note': 'plan 阶段只读；所有新产物只写 root/full/<id> 与 root/oof/<id>（compose）',
    }


def _stage_plan_dry(stage: str, root: Path | str, cfg: Mapping[str, Any],
                    pool_id: str, domains: Sequence[str] | None, fold: int | None,
                    extra: Mapping[str, Any] | None = None) -> dict:
    pid = _normalize_pool_id(pool_id)
    root_p = Path(root).resolve()
    dom_list = _resolve_domains(cfg, domains)
    work = work_dir(root_p, pid)
    out = {
        'stage': stage, 'dry_run': True, 'pool_id': pid, 'root': str(root_p),
        'work_dir': str(work), 'domains': dom_list, 'fold': fold,
        'depends_on': list(STAGE_DEPS.get(stage, ())),
        'planned_outputs': [],
        'no_heldout_split_access': True,
    }
    if stage == 'prepare':
        out['planned_outputs'] = [str(domain_dir(work, d) / 'candidates.jsonl') for d in dom_list]
    elif stage == 'bge':
        out['planned_outputs'] = [str(domain_dir(work, d) / 'bge_candidate_scores.npz') for d in dom_list]
    elif stage == 'features':
        out['planned_outputs'] = [str(domain_dir(work, d) / 'base_features.npz') for d in dom_list]
    elif stage == 'features_lighton':
        out['planned_outputs'] = [str(domain_dir(work, d) / 'features_lighton.npz') for d in dom_list]
    elif stage == 'history':
        out['planned_outputs'] = [str(domain_dir(work, d) / 'history_features.npz') for d in dom_list]
    elif stage == 'prior':
        out['planned_outputs'] = [str(domain_dir(work, d) / 'prior_fold0.npz') for d in dom_list]
        out['note'] = '先验必须对配置全部域联合拟合，--domains 不能只跑子集'
    elif stage == 'labels':
        folds = [int(fold)] if fold is not None else list(range(int(cfg.get('folds', {}).get('n', 5))))
        out['planned_outputs'] = [str(work / 'labels' / 'train' / f'{d}.npz') for d in dom_list]
        out['planned_a_views'] = [str(work / 'labels_A' / f'fold{f}' / f'{d}.npz')
                                  for f in folds for d in dom_list]
    elif stage == 'train':
        folds = [int(fold)] if fold is not None else list(range(int(cfg.get('folds', {}).get('n', 5))))
        out['planned_outputs'] = [str(work / 'scores' / 'ranker' / f'fold{f}' / f'{d}.npz')
                                  for f in folds for d in dom_list]
        out['folds'] = folds
    elif stage == 'views':
        out['planned_outputs'] = [str(work / 'views' / 'train' / v / f'{d}.npz')
                                  for d in dom_list for v in VIEW_IDS]
    elif stage == 'adapter':
        folds = [int(fold)] if fold is not None else list(range(int(cfg.get('folds', {}).get('n', 5))))
        out['planned_outputs'] = [str(work / 'models' / pid / f'fold{f}') for f in folds]
        out['score_outputs'] = [str(work / 'scores' / pid / 'adapter_t' / f'{d}.npz')
                                for d in dom_list]
    elif stage == 'compose':
        out['planned_outputs'] = [
            str(root_p / 'oof' / pid / f'{d}.npz') for d in dom_list
        ] + [str(work / 'mapping' / f'{d}.npz') for d in dom_list]
    if extra:
        out.update(dict(extra))
    return out


# --------------------------------------------------------------------------- stage: prepare

PREPARE_SOURCE_REL = (
    'queries.json', 'candidates.jsonl', 'candidates.meta.json',
    'bge_rankings.json', 'bge_query_vectors.npz', 'bge_query_vectors.meta.json',
)


def _global_links(work: Path, S: Path, domain: str) -> list[dict]:
    links = []
    base = S / 'shared' / 'train' / domain
    wbase = domain_dir(work, domain)
    wbase.mkdir(parents=True, exist_ok=True)
    for name in ('queries.json', 'bge_rankings.json', 'bge_query_vectors.npz',
                 'bge_query_vectors.meta.json'):
        target = base / name
        if not target.is_file():
            raise MissingDependencyError(f'缺少只读来源文件: {target}')
        links.append(_ensure_link(wbase / name, target, is_dir=False))
    idx_target = S / 'indexes' / 'bge' / domain
    if not idx_target.is_dir():
        raise MissingDependencyError(f'缺少只读 BGE 索引目录: {idx_target}')
    links.append(_ensure_link(work / 'indexes' / 'bge' / domain, idx_target, is_dir=True))
    folds_target = S / 'folds' / 'folds.json'
    if not folds_target.is_file():
        raise MissingDependencyError(f'缺少只读折分文件: {folds_target}')
    links.append(_ensure_link(work / 'folds' / 'folds.json', folds_target, is_dir=False))
    return links


def stage_prepare(root: Path | str, cfg: Mapping[str, Any], pool_id: str = 'P-dense', *,
                  source_root: Path | str | None = None,
                  domains: Sequence[str] | None = None, fold: int | None = None,
                  device: str = 'cuda', resume: bool = False,
                  dry_run: bool = False) -> dict:
    pid = _normalize_pool_id(pool_id)
    row, params = _row_and_params(cfg, pid)
    _validate_canonical_pool_params(params, pid)
    if dry_run:
        return _stage_plan_dry('prepare', root, cfg, pid, domains, fold)
    S_override = str(source_root) if source_root is not None else None
    S = _source_root(cfg, S_override)
    root_p = Path(root).resolve()
    _guard_output_root(root_p, cfg, S)
    dom_list = _resolve_domains(cfg, domains)
    work = _ensure_workspace(root_p, cfg, pid, S, source_override=S_override)
    spec = POOL_SPECS[pid]
    cfg_audit = _config_hashes(cfg)
    row_sig = C.row_signature(cfg, row)

    def run_domain(domain: str) -> dict:
        meta_path = stage_meta_path(work, 'prepare', domain)
        base = S / 'shared' / 'train' / domain
        req = [base / n for n in ('queries.json', 'bge_rankings.json', 'bge_query_vectors.npz')]
        idx = S / 'indexes' / 'bge' / domain
        folds_p = S / 'folds' / 'folds.json'
        missing = [str(p) for p in req if not p.is_file()] + ([str(idx)] if not idx.is_dir() else [])
        if not folds_p.is_file():
            missing.append(str(folds_p))
        if missing:
            raise MissingDependencyError(f'{domain}: 只读来源缺失: {missing[:6]}')
        source_files = {
            'queries': J.sha256_file(base / 'queries.json'),
            'folds': J.sha256_file(folds_p),
            'bge_rankings': J.sha256_file(base / 'bge_rankings.json'),
            'bge_query_vectors': J.sha256_file(base / 'bge_query_vectors.npz'),
            'index_complete': (J.sha256_file(idx / 'complete.json')
                               if (idx / 'complete.json').is_file() else None),
        }
        signature = _stage_signature('prepare', pid, domain, {
            'row_signature': row_sig, 'config': cfg_audit,
            'source_root': str(S), 'source_override': S_override,
            'pool_condition': spec['r_condition'], 'pool_source': spec['pool_source'],
            'source_files': source_files,
        })
        prior = _check_resume(meta_path, signature, root_p, resume=resume)
        if prior is not None:
            return {'status': 'resumed', 'signature': signature,
                    'meta_path': str(meta_path), 'files': prior.get('files')}
        started = time.perf_counter()
        links = _global_links(work, S, domain)
        legacy = _legacy_cfg(cfg)
        qrows = T.load_queries_source(S, 'train', domain, legacy)
        if not qrows:
            raise ValueError(f'{domain}: S 查询表为空')
        documents, pool_build = _select_pool_docs(cfg, S, domain, pid, rows=qrows)
        topics = [str(r['topic']) for r in qrows]
        old_docs = _load_s_old_docs(S, domain, cfg)
        if old_docs.shape[0] != len(topics):
            raise ValueError(f'{domain}: 旧候选表行数 {old_docs.shape[0]} != {len(topics)}')
        mapping = map_old_to_new_pool(topics, old_docs, documents, allow_missing=True)
        cand_rows = candidate_rows_for_pool(
            domain, qrows, documents, pid,
            supplement_label=spec['supplement_label'], pool_source=spec['pool_source'])
        qhash = J.query_keys_hash(qrows)
        chash = J.candidate_order_hash(topics, documents.tolist())
        ddir = domain_dir(work, domain)
        cand_path = ddir / 'candidates.jsonl'
        meta_path_c = ddir / 'candidates.meta.json'
        J.atomic_jsonl(cand_path, cand_rows)
        cand_meta = {
            'schema': 'joint-candidates-meta-v1',
            'split': 'train', 'domain': domain,
            'query_hash': qhash, 'candidate_hash': chash,
            'n_queries': len(topics), 'pool_size': POOL_SIZE,
            'pool_source': spec['pool_source'],
            'pool_condition': spec['r_condition'],
            'rebuild_pool_id': pid,
            'lock_applied': False, 'locked_bge': 0, 'supplement_count': 0,
            'supplement_source_label': spec['supplement_label'],
            'merged_rank_definition': '1..150 in new pool order; no old locked prefix',
            'source_candidate_hash': J.candidate_order_hash(
                topics, old_docs.tolist()),
            'source_root': str(S),
            'bge_provisional': True,
            'config_canonical_sha256': cfg_audit['canonical_sha256'],
            'created_utc': utc_now(),
            'supplement_counts': {spec['supplement_label']:
                                  int(len(qrows) * POOL_SIZE)},
        }
        J.atomic_json(meta_path_c, cand_meta)
        # 旧 150 -> 新 150 映射（供后续最终 old150->new100 映射使用）
        map_dir = work / 'mapping' / 'pool'
        map_dir.mkdir(parents=True, exist_ok=True)
        map_npz = map_dir / f'{domain}.npz'
        J.atomic_npz(
            map_npz,
            topics=np.asarray(topics, dtype=str),
            old_doc_ids=old_docs.astype(str),
            new_doc_ids=documents.astype(str),
            old_to_new=mapping['old_to_new'].astype(np.int32),
            new_to_old=mapping['new_to_old'].astype(np.int32),
            old_candidate_hash=np.asarray(str(cand_meta['source_candidate_hash'])),
            candidate_hash=np.asarray(str(chash)),
            query_hash=np.asarray(str(qhash)),
        )
        map_meta = map_dir / f'{domain}.meta.json'
        J.atomic_json(map_meta, {
            'schema': SCHEMA_POOL_META,
            'domain': domain, 'pool_id': pid,
            'pool_source': spec['pool_source'],
            'topics_hash': J.fingerprint(topics),
            'old_candidate_hash': cand_meta['source_candidate_hash'],
            'candidate_hash': chash,
            'query_hash': qhash,
            'map_npz_sha256': J.sha256_file(map_npz),
            'created_utc': utc_now(),
        })
        files = [cand_path, meta_path_c, map_npz, map_meta]
        files.extend(Path(x['path']) for x in links if Path(x['path']).is_file())
        meta = _write_stage_meta(meta_path, signature, root_p, files, {
            'domain': domain, 'stage': 'prepare', 'pool_id': pid,
            'pool_build': pool_build,
            'links': links,
            'candidate_hash': chash, 'query_hash': qhash,
            'turns': len(topics), 'pool_size': POOL_SIZE,
            'rows': len(cand_rows),
            'seconds': time.perf_counter() - started,
            'source_files': source_files,
        })
        return {'status': 'ok', 'signature': signature, 'meta_path': str(meta_path),
                'files': meta['files'], 'candidate_hash': chash,
                'query_hash': qhash, 'seconds': meta['seconds'],
                'pool_build': pool_build.get('builder')}

    out = _run_stage_items(root_p, cfg, pid, 'prepare', dom_list, run_domain)
    _sync_manifest(work, cfg, pid, S, source_override=S_override)
    return out


# --------------------------------------------------------------------------- stage: bge rescore

def _validate_bge_candidate_rows(rows_by_topic: Mapping[str, Sequence[Mapping[str, Any]]],
                                 domain: str) -> dict:
    counts = {'rows': 0, 'topics': 0, 'max_rank': 0}
    required = ('bge_rank', 'bge_score', 'bge_best_chunk', 'bge_chunk_count',
                'bge_doc_tokens', 'bge_text_sha', 'bge_current_rank',
                'bge_current_score', 'bge_current_best_chunk')
    for topic, items in rows_by_topic.items():
        counts['topics'] += 1
        if len(items) != POOL_SIZE:
            raise ValueError(f'{domain}/{topic}: 候选数 {len(items)} != {POOL_SIZE}')
        for item in items:
            doc = str(item.get('doc_id'))
            for key in required:
                if item.get(key) is None or item.get(key) == '':
                    raise ProtocolError(f'{domain}/{topic}/{doc}: 缺少 BGE rescore 字段 {key}')
            for key in ('bge_rank', 'bge_current_rank', 'bge_chunk_count', 'bge_doc_tokens'):
                val = _safe_int(item[key], f'{topic}.{doc}.{key}')
                if key in ('bge_rank', 'bge_current_rank') and val < 1:
                    raise ProtocolError(f'{domain}/{topic}/{doc}: {key} < 1')
                if key in ('bge_chunk_count', 'bge_doc_tokens') and val < 1:
                    raise ProtocolError(f'{domain}/{topic}/{doc}: {key} < 1')
            for key in ('bge_score', 'bge_current_score'):
                if not math.isfinite(float(item[key])):
                    raise ProtocolError(f'{domain}/{topic}/{doc}: {key} 非有限')
            bc = _safe_int(item['bge_best_chunk'], f'{topic}.{doc}.bge_best_chunk')
            cbc = _safe_int(item['bge_current_best_chunk'], f'{topic}.{doc}.bge_current_best_chunk')
            cc = int(item['bge_chunk_count'])
            if not (0 <= bc < cc) or not (0 <= cbc < cc):
                raise ProtocolError(f'{domain}/{topic}/{doc}: best_chunk 越界')
            if len(str(item['bge_text_sha'])) != 64:
                raise ProtocolError(f'{domain}/{topic}/{doc}: bge_text_sha 长度错误')
            counts['rows'] += 1
            counts['max_rank'] = max(counts['max_rank'], int(item['bge_rank']))
    return counts


def stage_bge(root: Path | str, cfg: Mapping[str, Any], pool_id: str = 'P-dense', *,
              source_root: Path | str | None = None,
              domains: Sequence[str] | None = None, fold: int | None = None,
              device: str = 'cuda', resume: bool = False,
              dry_run: bool = False) -> dict:
    pid = _normalize_pool_id(pool_id)
    row, params = _row_and_params(cfg, pid)
    _validate_canonical_pool_params(params, pid)
    if dry_run:
        return _stage_plan_dry('bge', root, cfg, pid, domains, fold)
    S = _source_root(cfg, source_root)
    root_p = Path(root).resolve()
    _guard_output_root(root_p, cfg, S)
    work = work_dir(root_p, pid)
    dom_list = _resolve_domains(cfg, domains)
    cfg_audit = _config_hashes(cfg)
    spec = POOL_SPECS[pid]

    def run_domain(domain: str) -> dict:
        prep = _require_stage_meta(work, 'prepare', domain, root_p)
        meta_path = stage_meta_path(work, 'bge', domain)
        cand = _load_workspace_candidates(work, domain, cfg)
        cand_hash = cand['candidate_hash']
        if prep.get('candidate_hash') not in (None, cand_hash):
            raise ProtocolError(f'{domain}: prepare candidate_hash 与当前候选表不一致')
        qvec_path = domain_dir(work, domain) / 'bge_query_vectors.npz'
        idx_dir = work / 'indexes' / 'bge' / domain
        if not qvec_path.is_file() or not idx_dir.exists():
            raise MissingDependencyError(f'{domain}: 缺少查询向量或 BGE 索引链接')
        signature = _stage_signature('bge', pid, domain, {
            'prepare_signature': prep.get('signature'),
            'candidate_hash': cand_hash,
            'config': cfg_audit,
            'query_vectors_sha256': J.sha256_file(qvec_path),
            'index_complete_sha256': (J.sha256_file(idx_dir / 'complete.json')
                                      if (idx_dir / 'complete.json').is_file() else None),
            'bge_config': dict(cfg.get('bge') or {}),
        })
        prior = _check_resume(meta_path, signature, root_p, resume=resume)
        if prior is not None:
            return {'status': 'resumed', 'signature': signature,
                    'meta_path': str(meta_path), 'files': prior.get('files')}
        started = time.perf_counter()
        from retrieval import joint_bge as JB
        JB.rescore_candidates(domain, 'train', work, cfg, device=device, force=False)
        reloaded = _load_workspace_candidates(work, domain, cfg)
        if reloaded['candidate_hash'] != cand_hash:
            raise ProtocolError(f'{domain}: rescore 改变了候选表哈希/顺序')
        counts = _validate_bge_candidate_rows(reloaded['rows_by_topic'], domain)
        scores_p = domain_dir(work, domain) / 'bge_candidate_scores.npz'
        scores_meta_p = domain_dir(work, domain) / 'bge_candidate_scores.meta.json'
        if not scores_p.is_file() or not scores_meta_p.is_file():
            raise RuntimeError(f'{domain}: rescore 未写出 bge_candidate_scores')
        smeta = J.read_json(scores_meta_p)
        if smeta.get('query_hash') != reloaded['query_hash'] or \
                smeta.get('candidate_hash') != cand_hash:
            raise ProtocolError(f'{domain}: bge_candidate_scores meta 哈希不一致')
        with np.load(scores_p, allow_pickle=False) as z:
            for key in ('full_score', 'current_score', 'full_rank', 'current_rank',
                        'full_best_chunk', 'current_best_chunk', 'chunk_count',
                        'doc_tokens', 'text_sha'):
                if key not in z.files:
                    raise ProtocolError(f'{scores_p}: 缺少数组 {key}')
            for key in ('full_score', 'current_score'):
                arr = np.asarray(z[key], dtype=np.float64)
                if arr.shape != (counts['topics'], POOL_SIZE) or not np.isfinite(arr).all():
                    raise ProtocolError(f'{scores_p}: {key} 形状/数值错误')
        files = [domain_dir(work, domain) / 'candidates.jsonl',
                 scores_p, scores_meta_p]
        meta = _write_stage_meta(meta_path, signature, root_p, files, {
            'domain': domain, 'stage': 'bge', 'pool_id': pid,
            'candidate_hash': cand_hash, 'query_hash': reloaded['query_hash'],
            'counts': counts, 'rescore_seconds': smeta.get('seconds'),
            'seconds': time.perf_counter() - started,
            'bge_scores_sha256': J.sha256_file(scores_p),
            'config_canonical_sha256': cfg_audit['canonical_sha256'],
        })
        return {'status': 'ok', 'signature': signature, 'meta_path': str(meta_path),
                'files': meta['files'], 'counts': counts,
                'seconds': meta['seconds']}

    return _run_stage_items(root_p, cfg, pid, 'bge', dom_list, run_domain)


# --------------------------------------------------------------------------- stage: base features

def _official_train_query_topics(domain: str, cfg: Mapping[str, Any]) -> list[str]:
    rows = J.queries(domain, 'train', _legacy_cfg(cfg))
    out = [str(r['topic']) for r in rows]
    if len(out) != len(set(out)):
        raise ProtocolError(f'{domain}: 官方 Train 查询 topic 重复')
    return out


def _assert_workspace_query_order(work: Path, domain: str, cfg: Mapping[str, Any]) -> None:
    ws = [str(r['topic']) for r in _load_workspace_queries(work, domain, cfg)]
    off = _official_train_query_topics(domain, cfg)
    if ws != off:
        raise ProtocolError(
            f'{domain}: 工作区 queries.json 顺序与官方 Train 不一致；'
            '禁止静默重排，请使用原 S 查询表副本')

def stage_features(root: Path | str, cfg: Mapping[str, Any], pool_id: str = 'P-dense', *,
                   source_root: Path | str | None = None,
                   domains: Sequence[str] | None = None, fold: int | None = None,
                   device: str = 'cuda', resume: bool = False,
                   dry_run: bool = False) -> dict:
    pid = _normalize_pool_id(pool_id)
    row, params = _row_and_params(cfg, pid)
    _validate_canonical_pool_params(params, pid)
    if dry_run:
        return _stage_plan_dry('features', root, cfg, pid, domains, fold)
    S = _source_root(cfg, source_root)
    root_p = Path(root).resolve()
    _guard_output_root(root_p, cfg, S)
    work = work_dir(root_p, pid)
    dom_list = _resolve_domains(cfg, domains)
    cfg_audit = _config_hashes(cfg)
    spec = POOL_SPECS[pid]

    def run_domain(domain: str) -> dict:
        bge = _require_stage_meta(work, 'bge', domain, root_p)
        meta_path = stage_meta_path(work, 'features', domain)
        cand = _load_workspace_candidates(work, domain, cfg)
        _validate_bge_candidate_rows(cand['rows_by_topic'], domain)
        rankings_p = domain_dir(work, domain) / 'bge_rankings.json'
        scores_p = domain_dir(work, domain) / 'bge_candidate_scores.npz'
        if not rankings_p.is_file() or not scores_p.is_file():
            raise MissingDependencyError(f'{domain}: 缺少 bge_rankings 或 bge_candidate_scores')
        signature = _stage_signature('features', pid, domain, {
            'bge_signature': bge.get('signature'),
            'bge_scores_sha256': J.sha256_file(scores_p),
            'bge_rankings_sha256': J.sha256_file(rankings_p),
            'candidate_hash': cand['candidate_hash'],
            'query_hash': cand['query_hash'],
            'config': cfg_audit,
            'hybrid': dict(cfg.get('hybrid') or {}),
            'candidate_cfg': dict(cfg.get('candidate') or {}),
        })
        prior = _check_resume(meta_path, signature, root_p, resume=resume)
        if prior is not None:
            return {'status': 'resumed', 'signature': signature,
                    'meta_path': str(meta_path), 'files': prior.get('files')}
        started = time.perf_counter()
        from retrieval import joint_hybrid as H
        legacy = _legacy_cfg(cfg)
        _assert_workspace_query_order(work, domain, cfg)
        queries = cand['queries']
        rankings = J.read_json(rankings_p)
        _validate_rankings(rankings, domain, cand['topics'], cand['query_hash'],
                           int((cfg.get('hybrid') or {}).get('depth', 300)))
        corpus_ids, corpus_texts = J.corpus(domain, legacy)
        lexical = H._make_lexical_index(domain, legacy, corpus_ids, corpus_texts)
        bundle = build_pre_bge_bundle(
            domain=domain, rows=queries, docs150=cand['docs150'],
            corpus_ids=corpus_ids, corpus_texts=corpus_texts,
            rankings=rankings, lexical=lexical, cfg=cfg,
            query_hash=cand['query_hash'], candidate_hash=cand['candidate_hash'])
        ddir = domain_dir(work, domain)
        merge_fp = J.fingerprint({
            'pool_id': pid, 'domain': domain,
            'pool_source': spec['pool_source'],
            'candidate_hash': cand['candidate_hash'],
            'query_hash': cand['query_hash'],
            'bge_scores_sha256': J.sha256_file(scores_p),
            'columns': bundle['columns'],
            'context_columns': bundle['context_columns'],
        })
        pre_path = ddir / 'base_pre_bge.npz'
        pre_meta_p = ddir / 'base_pre_bge.meta.json'
        J.atomic_npz(pre_path, features=bundle['features'], mask=bundle['mask'],
                     query_hash=np.asarray(cand['query_hash']),
                     candidate_hash=np.asarray(cand['candidate_hash']))
        pre_meta = {
            'schema': H.SCHEMA_PRE,
            'domain': domain, 'split': 'train', 'pool_id': pid,
            'pool_source': spec['pool_source'],
            'columns': bundle['columns'],
            'masked_columns': [
                'rrf_score', 'rrf_score_z', 'rrf_rank_inv',
                'rrf_b1_inv_rank', 'rrf_b0_inv_rank', 'rrf_bl_inv_rank',
                'rrf_df_inv_rank', 'rrf_dc_inv_rank'],
            'query_hash': cand['query_hash'],
            'candidate_hash': cand['candidate_hash'],
            'merge_fingerprint': merge_fp,
            'input_sources': ['official_bm25_lexical_index', 'bge_local_index_rankings'],
            'rrf_k': float((cfg.get('hybrid') or {}).get('rrf_k', 60.0)),
            'rrf_weights_first_turn': (cfg.get('hybrid') or {}).get('weights_first_turn', {}),
            'rrf_weights_follow_up': (cfg.get('hybrid') or {}).get('weights_follow_up', {}),
            'retrieval_depth': int((cfg.get('hybrid') or {}).get('depth', 300)),
            'pool_candidate_order_recomputed': True,
            'created_utc': utc_now(),
        }
        J.atomic_json(pre_meta_p, pre_meta)
        ctx_path = ddir / 'context.npz'
        ctx_meta_p = ddir / 'context.meta.json'
        J.atomic_npz(ctx_path, context=bundle['context'],
                     context_mask=bundle['context_mask'],
                     columns=np.asarray(bundle['context_columns']),
                     query_hash=np.asarray(cand['query_hash']),
                     candidate_hash=np.asarray(cand['candidate_hash']))
        J.atomic_json(ctx_meta_p, {
            'schema': H.SCHEMA_CONTEXT,
            'columns': bundle['context_columns'],
            'query_hash': cand['query_hash'],
            'candidate_hash': cand['candidate_hash'],
            'pool_id': pid, 'pool_source': spec['pool_source'],
            'definitions': {
                'is_first_turn': '1 if depth==0 else 0',
                'has_history': '1 if history non-empty',
                'history_len_log': 'log1p(number of BASE.tokenize(history) tokens)',
                'bge_full_gap_top1_top2': 'BGE full MaxP top1 - top2 (0 if <2)',
                'bge_full_gap_top1_top10': 'BGE full MaxP top1 - top10 (0 if <2)',
                'rrf_gap_top1_top2': 'weighted RRF top1 - top2 (0 if <2)',
                'bm25_b1_gap_top1_top10': 'full-history BM25 top1 - top10 (0 if <2)',
                'top10_overlap_*': '|A_top10 intersect B_top10| / 10',
            },
            'created_utc': utc_now(),
        })
        state_path = work / 'cache' / 'hybrid' / 'train' / f'{domain}.json'
        state_path.parent.mkdir(parents=True, exist_ok=True)
        J.atomic_json(state_path, {
            'schema': 'joint-hybrid-state-v1',
            'domain': domain, 'split': 'train', 'pool_id': pid,
            'query_hash': cand['query_hash'],
            'candidate_hash': cand['candidate_hash'],
            'merge_fingerprint': merge_fp,
            'rrf_top5': bundle['rrf_top5'],
            'context_columns': bundle['context_columns'],
            'pool_source': spec['pool_source'],
        })
        # 复用 joint_hybrid.features 组装 BGE + LOO 基础特征
        feat_meta = H.features_domain(domain, 'train', work, cfg, force=False)
        feat_path = ddir / 'base_features.npz'
        feat_meta_p = ddir / 'base_features.meta.json'
        if not feat_path.is_file() or not feat_meta_p.is_file():
            raise RuntimeError(f'{domain}: features_domain 未写出 base_features')
        with np.load(feat_path, allow_pickle=False) as z:
            if 'features' not in z.files or 'mask' not in z.files:
                raise ProtocolError(f'{feat_path}: 缺少 features/mask')
            farr = np.asarray(z['features'], dtype=np.float32)
            fmask = np.asarray(z['mask'], dtype=bool)
            if farr.shape[:2] != (len(queries), POOL_SIZE):
                raise ProtocolError(f'{feat_path}: 形状错误 {farr.shape}')
            if not np.isfinite(farr[fmask]).all():
                raise ProtocolError(f'{feat_path}: 有效掩码处非有限')
        if feat_meta.get('query_hash') != cand['query_hash'] or \
                feat_meta.get('candidate_hash') != cand['candidate_hash']:
            raise ProtocolError(f'{domain}: base_features meta 哈希不一致')
        files = [pre_path, pre_meta_p, ctx_path, ctx_meta_p, state_path,
                 feat_path, feat_meta_p, ddir / 'candidates.meta.json']
        meta = _write_stage_meta(meta_path, signature, root_p, files, {
            'domain': domain, 'stage': 'features', 'pool_id': pid,
            'candidate_hash': cand['candidate_hash'], 'query_hash': cand['query_hash'],
            'columns': list(feat_meta.get('columns') or []),
            'feature_hash': feat_meta.get('fingerprint'),
            'seconds': time.perf_counter() - started,
        })
        return {'status': 'ok', 'signature': signature, 'meta_path': str(meta_path),
                'files': meta['files'], 'seconds': meta['seconds'],
                'feature_hash': meta['feature_hash']}

    return _run_stage_items(root_p, cfg, pid, 'features', dom_list, run_domain)


# --------------------------------------------------------------------------- stage: features_lighton

def _lighton_source_cache_files(S: Path, domain: str) -> list[Path]:
    base = S / 'cache' / 'lighton' / 'train'
    files = []
    final = base / f'{domain}.npz'
    if final.is_file():
        files.append(final)
    if base.is_dir():
        shards = sorted(base.glob(f'{domain}.shard-*-of-*.npz'))
        files.extend(shards)
    return files


def _lighton_reuse_entries(S: Path, cfg: Mapping[str, Any], domain: str,
                           queries: Sequence[Mapping[str, Any]],
                           candidates_by_topic: Sequence[Sequence[Mapping[str, Any]]],
                           model_info: Mapping[str, Any], max_tokens: int) -> tuple[dict[str, dict], dict]:
    """从只读旧来源的精确 pair 缓存筛选命中项；签名/文本/块任何不一致都不复用。"""
    from methods import joint_lighton as JL
    template = str(model_info['template'])
    prompt_sha = str(model_info['prompt_sha'])
    expected: dict[str, dict] = {}
    topics = [str(q['topic']) for q in queries]
    if len(candidates_by_topic) != len(queries):
        raise ValueError('queries 与 candidates_by_topic 长度不一致')
    for q, cands in zip(queries, candidates_by_topic):
        topic = str(q['topic'])
        if len(cands) != POOL_SIZE:
            raise ValueError(f'{topic}: 候选数 {len(cands)} != {POOL_SIZE}')
        for cand in cands:
            doc_id = str(cand['doc_id'])
            raw_chunk = cand.get('bge_best_chunk', cand.get('best_chunk'))
            if raw_chunk is None:
                raise MissingDependencyError(f'{topic}/{doc_id}: 缺少 bge_best_chunk')
            best_chunk = _safe_int(raw_chunk, f'{topic}.{doc_id}.bge_best_chunk')
            text_sha = str(cand.get('bge_text_sha', '') or '')
            if len(text_sha) != 64:
                raise MissingDependencyError(f'{topic}/{doc_id}: 缺少合法 bge_text_sha')
            sig = JL.pair_signature(model_info, template, prompt_sha, max_tokens,
                                    q, doc_id, best_chunk, text_sha)
            if sig in expected:
                raise ProtocolError(f'{domain}/{topic}/{doc_id}: 重复配对签名')
            expected[sig] = {'topic': topic, 'doc_id': doc_id,
                             'best_chunk': best_chunk, 'text_sha': text_sha}
    stats: dict[str, Any] = {
        'candidate_pairs': len(expected),
        'source_files': [],
        'source_cache_present': False,
        'reused_prefilled': 0,
        'skipped_truncated': 0,
        'skipped_mismatch': 0,
        'warnings': [],
    }
    entries: dict[str, dict] = {}
    wanted_list = list(expected.keys())
    for path in _lighton_source_cache_files(S, domain):
        stats['source_files'].append({'path': str(path), 'bytes': path.stat().st_size,
                                      'sha256': J.sha256_file(path)})
        stats['source_cache_present'] = True
        try:
            with np.load(path, allow_pickle=False) as z:
                missing = [k for k in ('signatures', 'scores', 'prompt_tokens',
                                       'trunc_flags', 'prompt_input_shas', 'text_shas',
                                       'topics', 'doc_ids', 'best_chunks')
                           if k not in z.files]
                if missing:
                    raise ValueError(f'缺少数组 {missing}')
                arr = {k: np.asarray(z[k]) for k in (
                    'signatures', 'scores', 'prompt_tokens', 'trunc_flags',
                    'prompt_input_shas', 'text_shas', 'topics', 'doc_ids', 'best_chunks')}
        except Exception as exc:  # noqa: BLE001
            stats['warnings'].append(f'{path}: {exc!r}')
            continue
        sigs = np.asarray(arr['signatures'], dtype=str)
        if sigs.ndim != 1:
            stats['warnings'].append(f'{path}: signatures 非一维')
            continue
        mask = np.isin(sigs, np.asarray(wanted_list, dtype=str))
        for idx in np.flatnonzero(mask).tolist():
            sig = str(sigs[idx])
            exp = expected.get(sig)
            if exp is None:
                continue
            topic = str(arr['topics'][idx])
            doc_id = str(arr['doc_ids'][idx])
            bc = _safe_int(arr['best_chunks'][idx], f'{path}.best_chunk')
            text_sha = str(arr['text_shas'][idx])
            if (topic != exp['topic'] or doc_id != exp['doc_id'] or bc != exp['best_chunk']
                    or text_sha != exp['text_sha']):
                stats['skipped_mismatch'] += 1
                continue
            flags = int(arr['trunc_flags'][idx])
            if flags != 0:
                stats['skipped_truncated'] += 1
                continue
            score = float(arr['scores'][idx])
            prompt_tokens = int(arr['prompt_tokens'][idx])
            prompt_input_sha = str(arr['prompt_input_shas'][idx])
            if not math.isfinite(score) or prompt_tokens <= 0 or not prompt_input_sha:
                stats['skipped_mismatch'] += 1
                continue
            entry = {
                'signature': sig, 'score': score,
                'prompt_tokens': prompt_tokens, 'trunc_flags': 0,
                'prompt_input_sha': prompt_input_sha, 'text_sha': text_sha,
                'topic': topic, 'doc_id': doc_id, 'best_chunk': bc,
            }
            if sig in entries:
                old = entries[sig]
                if (abs(float(old['score']) - score) > 1e-9
                        or int(old['best_chunk']) != bc or str(old['text_sha']) != text_sha):
                    raise ProtocolError(f'{path}: 已有复用缓存条目冲突 {sig[:12]}')
                continue
            entries[sig] = entry
    stats['reused_prefilled'] = len(entries)
    return entries, stats


def stage_features_lighton(root: Path | str, cfg: Mapping[str, Any],
                           pool_id: str = 'P-dense', *,
                           source_root: Path | str | None = None,
                           domains: Sequence[str] | None = None, fold: int | None = None,
                           device: str = 'cuda', resume: bool = False,
                           dry_run: bool = False,
                           lighton_scorer_factory: Callable | None = None,
                           lighton_resolver_factory: Callable | None = None,
                           lighton_model_info: Mapping[str, Any] | None = None) -> dict:
    pid = _normalize_pool_id(pool_id)
    row, params = _row_and_params(cfg, pid)
    _validate_canonical_pool_params(params, pid)
    if dry_run:
        return _stage_plan_dry('features_lighton', root, cfg, pid, domains, fold)
    S = _source_root(cfg, source_root)
    root_p = Path(root).resolve()
    _guard_output_root(root_p, cfg, S)
    work = work_dir(root_p, pid)
    dom_list = _resolve_domains(cfg, domains)
    cfg_audit = _config_hashes(cfg)

    def run_domain(domain: str) -> dict:
        bge = _require_stage_meta(work, 'bge', domain, root_p)
        meta_path = stage_meta_path(work, 'features_lighton', domain)
        cand_before = _load_workspace_candidates(work, domain, cfg)
        _validate_bge_candidate_rows(cand_before['rows_by_topic'], domain)
        cand_jsonl = domain_dir(work, domain) / 'candidates.jsonl'
        cand_meta_p = domain_dir(work, domain) / 'candidates.meta.json'
        from methods import joint_lighton as JL
        model_info = dict(lighton_model_info or JL.model_identity(cfg))
        max_tokens = int((cfg.get('lighton') or {}).get('max_input_tokens', 4096))
        if str(model_info.get('template')) not in ('native', 'author'):
            raise ProtocolError(f'{domain}: LightOn template 非法')
        if bool(model_info.get('thinking')):
            raise ProtocolError('LightOn 必须关闭思考')
        source_caches = _lighton_source_cache_files(S, domain)
        signature = _stage_signature('features_lighton', pid, domain, {
            'bge_signature': bge.get('signature'),
            'candidates_sha256': J.sha256_file(cand_jsonl),
            'candidate_hash': cand_before['candidate_hash'],
            'query_hash': cand_before['query_hash'],
            'model': {k: model_info.get(k) for k in (
                'key', 'repo', 'revision', 'model_sha', 'template', 'prompt_sha',
                'precision', 'thinking', 'prompt_version')},
            'max_input_tokens': max_tokens,
            'source_caches': [{'path': str(p), 'bytes': p.stat().st_size,
                               'sha256': J.sha256_file(p)} for p in source_caches],
            'config': cfg_audit,
        })
        prior = _check_resume(meta_path, signature, root_p, resume=resume)
        if prior is not None:
            return {'status': 'resumed', 'signature': signature,
                    'meta_path': str(meta_path), 'files': prior.get('files')}
        started = time.perf_counter()
        queries = JL.load_query_table(work, 'train', domain)
        candidates_by_topic, _cmeta = JL.load_candidate_table(work, 'train', domain, queries, cfg)
        reuse_entries, reuse_stats = _lighton_reuse_entries(
            S, cfg, domain, queries, candidates_by_topic, model_info, max_tokens)
        shard_npz, shard_meta_p = JL._shard_paths(work, 'train', domain, 0, 1)
        prefilled = False
        if reuse_entries and not shard_npz.exists() and not shard_meta_p.exists():
            cfg_path = cfg.get('_config_path')
            header = JL._make_header(cfg, cfg_path, model_info, 'train', domain,
                                     queries, candidates_by_topic, max_tokens)
            shard_meta = {
                **header,
                'shard_schema': JL.SCHEMA_SHARD,
                'shard': 0, 'n_shards': 1, 'complete': False,
                'queries_done': [], 'queries_assigned': len(queries),
                'cache_hits': 0, 'computed_pairs': 0,
                'extraction': {'full_text_single_chunk': 0, 'bge_chunk_boundary_decode': 0},
                'oom_events': [], 'batch_fallback': False, 'consistency': None,
                'seconds': 0.0, 'peak_gpu_gb': 0.0,
                'gpu': JL.gpu_snapshot(), 'updated_at_utc': JL._utc_now(),
            }
            shard_npz.parent.mkdir(parents=True, exist_ok=True)
            JL.save_cache_npz(shard_npz, reuse_entries)
            shard_meta['entry_count'] = len(reuse_entries)
            shard_meta['signature_hash'] = JL.entries_signature_hash(reuse_entries)
            J.atomic_json(shard_meta_p, shard_meta)
            prefilled = True
        if lighton_scorer_factory is None:
            def _scorer_factory(cfg_, batch_size, mt, template):
                return JL.load_lighton_scorer(
                    cfg_, batch_size=batch_size, max_input_tokens=mt,
                    template=template, device=device)
        else:
            _scorer_factory = lighton_scorer_factory
        cfg_path = cfg.get('_config_path')
        proc = JL.process_domain(
            work, cfg, cfg_path, 'train', domain, 0, 1,
            batch_size=int((cfg.get('lighton') or {}).get('batch_size', 8)),
            max_input_tokens=max_tokens,
            scorer_factory=_scorer_factory,
            resolver_factory=lighton_resolver_factory,
            model_info=model_info)
        ddir = domain_dir(work, domain)
        feats_p = ddir / 'features_lighton.npz'
        feats_meta_p = ddir / 'features_lighton.meta.json'
        pairs_meta_p = ddir / 'lighton_pairs.meta.json'
        if not feats_p.is_file() or not feats_meta_p.is_file():
            raise RuntimeError(f'{domain}: process_domain 未产出 features_lighton: {proc!r}')
        fmeta = J.read_json(feats_meta_p)
        if fmeta.get('query_hash') != cand_before['query_hash'] or \
                fmeta.get('candidate_hash') != cand_before['candidate_hash']:
            raise ProtocolError(f'{domain}: features_lighton meta 哈希不一致')
        trunc = int(fmeta.get('truncated_pairs', 0) or 0)
        trunc_counts = fmeta.get('truncation_counts') or {}
        if trunc != 0 or any(int(v or 0) != 0 for v in trunc_counts.values()):
            raise ProtocolError(f'{domain}: LightOn 出现截断对 (truncated={trunc}, {trunc_counts})')
        with np.load(feats_p, allow_pickle=False) as z:
            for key in ('features', 'mask', 'raw_diff', 'best_chunk'):
                if key not in z.files:
                    raise ProtocolError(f'{feats_p}: 缺少数组 {key}')
            raw = np.asarray(z['raw_diff'], dtype=np.float64)
            if raw.shape != (len(queries), POOL_SIZE) or not np.isfinite(raw).all():
                raise ProtocolError(f'{feats_p}: raw_diff 形状/数值错误')
        cache_files = []
        final_npz, final_meta = JL._final_cache_paths(work, 'train', domain)
        if final_npz.is_file():
            cache_files.append(final_npz)
        if final_meta.is_file():
            cache_files.append(final_meta)
        files = [feats_p, feats_meta_p]
        if pairs_meta_p.is_file():
            files.append(pairs_meta_p)
        files.extend(cache_files)
        counts = {
            'total_pairs': int(fmeta.get('total_pairs', 0)),
            'cache_hits': int(fmeta.get('cache_hits', 0)),
            'computed_pairs': int(fmeta.get('computed_pairs', 0)),
            'truncated_pairs': trunc,
            'prompt_tokens_total': int(fmeta.get('prompt_tokens_total', 0)),
            'reuse_source_entries_prefilled': int(reuse_stats['reused_prefilled']),
            'prefilled_shard_created': bool(prefilled),
        }
        if counts['total_pairs'] != len(queries) * POOL_SIZE:
            raise ProtocolError(f'{domain}: total_pairs={counts["total_pairs"]} 不符')
        if counts['cache_hits'] + counts['computed_pairs'] != counts['total_pairs']:
            raise ProtocolError(f'{domain}: cache_hits + computed != total_pairs')
        meta = _write_stage_meta(meta_path, signature, root_p, files, {
            'domain': domain, 'stage': 'features_lighton', 'pool_id': pid,
            'device': device,
            'candidate_hash': cand_before['candidate_hash'],
            'query_hash': cand_before['query_hash'],
            'counts': counts,
            'reuse_stats': reuse_stats,
            'seconds': time.perf_counter() - started,
            'lighton_seconds': fmeta.get('seconds'),
            'peak_gpu_gb': fmeta.get('peak_gpu_gb'),
            'gpu': fmeta.get('gpu'),
            'process_status': proc.get('status') if isinstance(proc, Mapping) else None,
        })
        return {'status': 'ok', 'signature': signature, 'meta_path': str(meta_path),
                'files': meta['files'], 'counts': counts,
                'seconds': meta['seconds'], 'reuse_stats': reuse_stats}

    return _run_stage_items(root_p, cfg, pid, 'features_lighton', dom_list, run_domain)


# --------------------------------------------------------------------------- stage: history

def stage_history(root: Path | str, cfg: Mapping[str, Any], pool_id: str = 'P-dense', *,
                  source_root: Path | str | None = None,
                  domains: Sequence[str] | None = None, fold: int | None = None,
                  device: str = 'cuda', resume: bool = False,
                  dry_run: bool = False,
                  history_lexical_provider: Callable | None = None,
                  history_corpus_provider: Callable | None = None) -> dict:
    pid = _normalize_pool_id(pool_id)
    row, params = _row_and_params(cfg, pid)
    _validate_canonical_pool_params(params, pid)
    if dry_run:
        return _stage_plan_dry('history', root, cfg, pid, domains, fold)
    S = _source_root(cfg, source_root)
    root_p = Path(root).resolve()
    _guard_output_root(root_p, cfg, S)
    work = work_dir(root_p, pid)
    dom_list = _resolve_domains(cfg, domains)
    cfg_audit = _config_hashes(cfg)

    def run_domain(domain: str) -> dict:
        lo = _require_stage_meta(work, 'features_lighton', domain, root_p)
        meta_path = stage_meta_path(work, 'history', domain)
        cand = _load_workspace_candidates(work, domain, cfg)
        ddir = domain_dir(work, domain)
        lo_p = ddir / 'features_lighton.npz'
        lo_meta_p = ddir / 'features_lighton.meta.json'
        rankings_p = ddir / 'bge_rankings.json'
        for p in (lo_p, lo_meta_p, rankings_p):
            if not p.is_file():
                raise MissingDependencyError(f'{domain}: 缺少历史特征依赖 {p}')
        signature = _stage_signature('history', pid, domain, {
            'lighton_signature': lo.get('signature'),
            'lighton_features_sha256': J.sha256_file(lo_p),
            'lighton_meta_sha256': J.sha256_file(lo_meta_p),
            'bge_rankings_sha256': J.sha256_file(rankings_p),
            'candidate_hash': cand['candidate_hash'],
            'query_hash': cand['query_hash'],
            'config': cfg_audit,
            'history_cfg': dict((cfg.get('history') or {})),
            'lexical_index_root': (cfg.get('hybrid') or {}).get('lexical_index_root'),
            'data_revision': cfg.get('data_revision'),
        })
        prior = _check_resume(meta_path, signature, root_p, resume=resume)
        if prior is not None:
            return {'status': 'resumed', 'signature': signature,
                    'meta_path': str(meta_path), 'files': prior.get('files')}
        started = time.perf_counter()
        from policy import joint_history as JH
        kwargs = {'domains': [domain], 'split': 'train'}
        if history_lexical_provider is not None:
            kwargs['lexical_provider'] = history_lexical_provider
        if history_corpus_provider is not None:
            kwargs['corpus_provider'] = history_corpus_provider
        JH.build_history_files(work, cfg, **kwargs)
        h_p = ddir / 'history_features.npz'
        h_meta_p = ddir / 'history_features.meta.json'
        g_p = ddir / 'history_gate.npz'
        g_meta_p = ddir / 'history_gate.meta.json'
        for p in (h_p, h_meta_p, g_p, g_meta_p):
            if not p.is_file():
                raise RuntimeError(f'{domain}: build_history_files 未写出 {p}')
        bundle = JH.load_history_bundle(work, 'train', domain)
        if bundle['meta'].get('query_hash') != cand['query_hash'] or \
                bundle['meta'].get('candidate_hash') != cand['candidate_hash']:
            raise ProtocolError(f'{domain}: history_features meta 哈希不一致')
        if bundle['gate_meta'].get('query_hash') != cand['query_hash'] or \
                bundle['gate_meta'].get('candidate_hash') != cand['candidate_hash']:
            raise ProtocolError(f'{domain}: history_gate meta 哈希不一致')
        if bundle['features'].shape != (len(cand['queries']), POOL_SIZE,
                                        len(JH.HISTORY_COLUMNS)):
            raise ProtocolError(f'{domain}: history_features 形状错误')
        files = [h_p, h_meta_p, g_p, g_meta_p]
        meta = _write_stage_meta(meta_path, signature, root_p, files, {
            'domain': domain, 'stage': 'history', 'pool_id': pid,
            'candidate_hash': cand['candidate_hash'],
            'query_hash': cand['query_hash'],
            'turns': len(cand['queries']),
            'columns': list(JH.HISTORY_COLUMNS),
            'gate_columns': list(JH.HISTORY_GATE_COLUMNS),
            'seconds': time.perf_counter() - started,
        })
        return {'status': 'ok', 'signature': signature, 'meta_path': str(meta_path),
                'files': meta['files'], 'seconds': meta['seconds']}

    return _run_stage_items(root_p, cfg, pid, 'history', dom_list, run_domain)


# --------------------------------------------------------------------------- stage: prior (联合全配置域)

def stage_prior(root: Path | str, cfg: Mapping[str, Any], pool_id: str = 'P-dense', *,
                source_root: Path | str | None = None,
                domains: Sequence[str] | None = None, fold: int | None = None,
                device: str = 'cuda', resume: bool = False,
                dry_run: bool = False,
                prior_labels_provider: Callable | None = None) -> dict:
    pid = _normalize_pool_id(pool_id)
    row, params = _row_and_params(cfg, pid)
    _validate_canonical_pool_params(params, pid)
    all_domains = [str(d) for d in cfg.get('domains', [])]
    if dry_run:
        return _stage_plan_dry('prior', root, cfg, pid, all_domains, fold)
    req_domains = _resolve_domains(cfg, domains)
    if set(req_domains) != set(all_domains):
        raise ValueError(
            'prior 必须对配置全部域联合拟合（全局桶计数）；--domains 不能只跑子集')
    S = _source_root(cfg, source_root)
    root_p = Path(root).resolve()
    _guard_output_root(root_p, cfg, S)
    work = work_dir(root_p, pid)
    cfg_audit = _config_hashes(cfg)
    folds_path = work / 'folds' / 'folds.json'
    if not folds_path.is_file():
        raise MissingDependencyError(f'缺少折分链接: {folds_path}')
    folds_sha = J.sha256_file(folds_path)
    # 依赖所有域 bge 阶段
    cand_inputs = {}
    for d in all_domains:
        bge = _require_stage_meta(work, 'bge', d, root_p)
        cand = _load_workspace_candidates(work, d, cfg)
        cand_inputs[d] = {
            'bge_signature': bge.get('signature'),
            'candidate_hash': cand['candidate_hash'],
            'query_hash': cand['query_hash'],
            'candidates_jsonl_sha256': J.sha256_file(domain_dir(work, d) / 'candidates.jsonl'),
        }
    common_payload = {
        'folds_sha256': folds_sha,
        'domains': all_domains,
        'candidates': cand_inputs,
        'config': cfg_audit,
        'prior_cfg': dict(cfg.get('prior') or {}),
        'folds_cfg': dict(cfg.get('folds') or {}),
        'data_revision': cfg.get('data_revision'),
    }

    def sig_for(d: str) -> str:
        return _stage_signature('prior', pid, d, common_payload)

    existing_meta: dict[str, dict] = {}
    if resume:
        for d in all_domains:
            mp = stage_meta_path(work, 'prior', d)
            if mp.is_file():
                meta = J.read_json(mp)
                if not isinstance(meta, Mapping) or meta.get('schema') != SCHEMA_STAGE:
                    raise RuntimeError(f'已有先验阶段元数据错误: {mp}')
                if str(meta.get('signature')) != sig_for(d):
                    raise RuntimeError(f'已有先验签名不一致，拒绝覆盖: {mp}')
                problems = _verify_file_records(meta.get('files'), root_p)
                if problems:
                    raise RuntimeError(f'已有先验产物校验失败: {mp}: {problems[:3]}')
                existing_meta[d] = dict(meta)
        if len(existing_meta) == len(all_domains):
            out = {}
            for d in all_domains:
                out[d] = {'status': 'resumed', 'signature': sig_for(d),
                          'meta_path': str(stage_meta_path(work, 'prior', d)),
                          'files': existing_meta[d].get('files')}
            return {'stage': 'prior', 'root': str(root_p), 'pool_id': pid,
                    'results': out, 'failures': {}}
    started = time.perf_counter()
    try:
        from policy import joint_prior as JP
        kwargs = {'domains': all_domains, 'folds': J.load_folds(work),
                  'split': 'train', 'include_dev': False}
        if prior_labels_provider is not None:
            kwargs['labels_provider'] = prior_labels_provider
        JP.build_prior_files(work, cfg, **kwargs)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        failures = {}
        for d in all_domains:
            rec = {'status': 'failed', 'stage': 'prior', 'key': d,
                   'seconds': max(0.0, time.perf_counter() - started),
                   'error': repr(exc), 'traceback': traceback.format_exc()}
            failures[d] = rec
            _record_stage_result(root_p, work, cfg, pid, 'prior', d, 'domains', rec)
        raise StageExecutionError(f'prior 阶段失败: {exc!r}', failures=failures) from exc
    elapsed = time.perf_counter() - started
    expected_stems = [f'prior_fold{i}' for i in range(int((cfg.get('folds') or {}).get('n', 5)))] + \
        ['prior_full_train_loo']
    results: dict[str, dict] = {}
    for d in all_domains:
        ddir = domain_dir(work, d)
        expected_rows = len(_load_workspace_queries(work, d, cfg))
        files = []
        for stem in expected_stems:
            fp = ddir / f'{stem}.npz'
            mp = ddir / f'{stem}.meta.json'
            if not fp.is_file() or not mp.is_file():
                raise RuntimeError(f'{d}: 先验产物缺失 {fp} / {mp}')
            meta_data = J.read_json(mp)
            if meta_data.get('query_hash') != cand_inputs[d]['query_hash'] or \
                    meta_data.get('candidate_hash') != cand_inputs[d]['candidate_hash']:
                raise ProtocolError(f'{d}/{stem}: 先验 meta 哈希与候选表不一致')
            with np.load(fp, allow_pickle=False) as z:
                for key in ('features', 'mask'):
                    if key not in z.files:
                        raise ProtocolError(f'{fp}: 缺少数组 {key}')
                farr = np.asarray(z['features'], dtype=np.float32)
                fmask = np.asarray(z['mask'], dtype=bool)
                if farr.ndim != 3 or farr.shape != (expected_rows, POOL_SIZE, 1):
                    raise ProtocolError(
                        f'{fp}: 先验形状错误 {farr.shape} != {(expected_rows, POOL_SIZE, 1)}')
                if fmask.shape != farr.shape or not fmask.all():
                    raise ProtocolError(f'{fp}: 先验 mask 非全有效')
                if not np.isfinite(farr).all():
                    raise ProtocolError(f'{fp}: 先验含非有限值')

            files.extend([fp, mp])
        sig = sig_for(d)
        mp_stage = stage_meta_path(work, 'prior', d)
        meta = _write_stage_meta(mp_stage, sig, root_p, files, {
            'domain': d, 'stage': 'prior', 'pool_id': pid,
            'folds': int((cfg.get('folds') or {}).get('n', 5)),
            'files_stems': expected_stems,
            'candidate_hash': cand_inputs[d]['candidate_hash'],
            'query_hash': cand_inputs[d]['query_hash'],
            'seconds': elapsed if d == all_domains[0] else 0.0,
        })
        results[d] = {'status': 'ok', 'signature': sig, 'meta_path': str(mp_stage),
                      'files': meta['files'],
                      'seconds': meta['seconds']}
        _record_stage_result(root_p, work, cfg, pid, 'prior', d, 'domains', results[d])
    _sync_manifest(work, cfg, pid, S)
    return {'stage': 'prior', 'root': str(root_p), 'pool_id': pid,
            'results': results, 'failures': {}}


# --------------------------------------------------------------------------- stage: labels 与 A-only 视图

def _write_a_view_domain(work: Path, domain: str, fold: int, queries: Sequence[Mapping[str, Any]],
                         assignment: Mapping[str, int], y: np.ndarray, R: np.ndarray,
                         H: np.ndarray, source_label_sha: str, folds_sha: str,
                         cfg_audit: Mapping[str, Any], schema_cfg_sha: str,
                         n_folds: int) -> dict:
    n_folds = int(n_folds)
    if not (0 <= int(fold) < n_folds):
        raise ValueError(f'fold 越界: {fold} not in 0..{n_folds - 1}')
    queries = list(queries)
    topics_all = [str(q['topic']) for q in queries]
    fold_vals = [int(assignment[str(q['conversation'])]) for q in queries]
    a_idx = [i for i, f in enumerate(fold_vals) if f != int(fold)]
    b_idx = [i for i, f in enumerate(fold_vals) if f == int(fold)]
    if not a_idx:
        raise ValueError(f'{domain}: fold={fold} 的 A 侧为空')
    a_topics = [topics_all[i] for i in a_idx]
    b_topics = [topics_all[i] for i in b_idx]
    if set(a_topics) & set(b_topics):
        raise ProtocolError(f'{domain}: A/B topics 交集非空')
    y_a = np.ascontiguousarray(y[a_idx], dtype=np.uint8)
    R_a = np.ascontiguousarray(R[a_idx], dtype=np.int32)
    H_a = np.ascontiguousarray(H[a_idx], dtype=np.int32)
    validate_label_arrays(a_topics, y_a, R_a, H_a, where=f'{domain}/fold{fold}/a_view')
    topics_hash = J.fingerprint(a_topics)
    row_fold = np.asarray([fold_vals[i] for i in a_idx], dtype=np.int32)
    if (row_fold == int(fold)).any():
        raise RuntimeError(f'{domain}: A 视图混入本折 B 行')
    digest = hashlib.sha256()
    digest.update(str(domain).encode('utf-8'))
    digest.update(b'\x00')
    for t in a_topics:
        digest.update(t.encode('utf-8') + b'\x00')
    digest.update(np.ascontiguousarray(y_a).tobytes())
    digest.update(np.ascontiguousarray(R_a).tobytes())
    digest.update(np.ascontiguousarray(H_a).tobytes())
    a_digest = digest.hexdigest()
    out_dir = work / 'labels_A' / f'fold{int(fold)}'
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f'{domain}.npz'
    J.atomic_npz(
        npz_path,
        topics=np.asarray(a_topics, dtype=str),
        y=y_a, R=R_a, H=H_a,
        fold=np.asarray(int(fold), dtype=np.int32),
        domain=np.asarray(str(domain)),
        a_label_digest=np.asarray(a_digest),
        source_sha256=np.asarray(str(source_label_sha)),
        a_only=np.asarray(True),
        row_fold=row_fold,
        source_local_index=np.asarray(a_idx, dtype=np.int64),
        topics_hash=np.asarray(topics_hash),
        label_sha256=np.asarray(str(source_label_sha)),
        folds_sha256=np.asarray(str(folds_sha)),
        schema=np.asarray(SCHEMA_LABEL_VIEW),
    )
    npz_sha = J.sha256_file(npz_path)
    meta = {
        'schema': SCHEMA_LABEL_VIEW,
        'domain': str(domain),
        'fold': int(fold),
        'a_only': True,
        'b_rows_included': 0,
        'row_count': int(len(a_topics)),
        'topics_hash': topics_hash,
        'a_label_digest': a_digest,
        'source_path': str(work / 'labels' / 'train' / f'{domain}.npz'),
        'source_sha256': str(source_label_sha),
        'source_label_sha256': str(source_label_sha),
        'folds_sha256': str(folds_sha),
        'npz_sha256': npz_sha,
        'a_conversation_count': len({str(queries[i]['conversation']) for i in a_idx}),
        'a_conversation_set_hash': J.fingerprint(
            sorted({str(queries[i]['conversation']) for i in a_idx})),
        'b_topic_count': int(len(b_idx)),
        'b_topics_hash': J.fingerprint(b_topics),
        'config_canonical_sha256': cfg_audit['canonical_sha256'],
        'config_raw_sha256': cfg_audit.get('raw_sha256'),
        'config_sha': schema_cfg_sha,
        'created_utc': utc_now(),
        'git_sha': _git_sha(),
    }
    meta_path = npz_path.with_suffix('.meta.json')
    J.atomic_json(meta_path, meta)
    return {'npz': npz_path, 'meta': meta_path, 'topics': a_topics,
            'digest': a_digest, 'npz_sha256': npz_sha,
            'rows': len(a_topics), 'b_rows': len(b_idx)}


def stage_labels(root: Path | str, cfg: Mapping[str, Any], pool_id: str = 'P-dense', *,
                 source_root: Path | str | None = None,
                 domains: Sequence[str] | None = None, fold: int | None = None,
                 device: str = 'cuda', resume: bool = False,
                 dry_run: bool = False) -> dict:
    pid = _normalize_pool_id(pool_id)
    row, params = _row_and_params(cfg, pid)
    _validate_canonical_pool_params(params, pid)
    if dry_run:
        return _stage_plan_dry('labels', root, cfg, pid, domains, fold)
    S = _source_root(cfg, source_root)
    root_p = Path(root).resolve()
    _guard_output_root(root_p, cfg, S)
    work = work_dir(root_p, pid)
    dom_list = _resolve_domains(cfg, domains)
    n_folds = int((cfg.get('folds') or {}).get('n', 5))
    if fold is not None:
        if not (0 <= int(fold) < n_folds):
            raise ValueError(f'--fold 越界: {fold}')
        target_folds = [int(fold)]
    else:
        target_folds = list(range(n_folds))
    cfg_audit = _config_hashes(cfg)
    schema_cfg_sha = cfg_audit['canonical_sha256']

    def run_domain(domain: str) -> dict:
        prep = _require_stage_meta(work, 'prepare', domain, root_p)
        meta_path = stage_meta_path(work, 'labels', domain)
        cand = _load_workspace_candidates(work, domain, cfg)
        folds_path = work / 'folds' / 'folds.json'
        if not folds_path.is_file():
            raise MissingDependencyError(f'缺少折分链接: {folds_path}')
        folds_sha = J.sha256_file(folds_path)
        cand_jsonl = domain_dir(work, domain) / 'candidates.jsonl'
        cand_meta_p = domain_dir(work, domain) / 'candidates.meta.json'
        signature = _stage_signature('labels', pid, domain, {
            'prepare_signature': prep.get('signature'),
            'candidate_hash': cand['candidate_hash'],
            'query_hash': cand['query_hash'],
            'folds_sha256': folds_sha,
            'config': cfg_audit,
            'data_revision': cfg.get('data_revision'),
        })
        if resume and meta_path.is_file():
            old = J.read_json(meta_path)
            if not isinstance(old, Mapping) or old.get('schema') != SCHEMA_STAGE:
                raise RuntimeError(f'已有标签阶段元数据格式错误: {meta_path}')
            if str(old.get('signature')) != signature:
                raise RuntimeError(f'已有标签阶段签名不一致: {meta_path}')
            problems = _verify_file_records(old.get('files'), root_p)
            if problems:
                raise RuntimeError(f'已有标签产物校验失败: {meta_path}: {problems[:3]}')
            folds_written = {int(x) for x in (old.get('folds_written') or [])}
            needed = set(target_folds) <= folds_written
            paths_in_meta = {str(rec.get('path')) for rec in (old.get('files') or [])
                             if isinstance(rec, Mapping)}
            for f in target_folds:
                want_npz = (work / 'labels_A' / f'fold{f}' / f'{domain}.npz').resolve()
                want_meta = (work / 'labels_A' / f'fold{f}' / f'{domain}.meta.json').resolve()
                rel_npz = want_npz.relative_to(root_p.resolve()).as_posix()
                rel_meta = want_meta.relative_to(root_p.resolve()).as_posix()
                if rel_npz not in paths_in_meta or rel_meta not in paths_in_meta:
                    needed = False
                    break
                if not want_npz.is_file() or not want_meta.is_file():
                    needed = False
                    break
            if needed:
                return {'status': 'resumed', 'signature': signature,
                        'meta_path': str(meta_path), 'files': old.get('files'),
                        'folds_written': sorted(folds_written)}
        started = time.perf_counter()
        queries = _load_workspace_queries(work, domain, cfg)
        topics = [str(q['topic']) for q in queries]
        docs = cand['docs150']
        legacy = _legacy_cfg(cfg)
        qrels = J.filtered_judgments(domain, 'train', topics, legacy)
        y, R, H_arr = build_labels_from_qrels(domain, topics, docs, qrels,
                                              where=f'{domain}/labels')
        digest = hashlib.sha256()
        digest.update(np.ascontiguousarray(y).tobytes())
        digest.update(np.ascontiguousarray(R).tobytes())
        digest.update(np.ascontiguousarray(H_arr).tobytes())
        label_sha = digest.hexdigest()
        labels_dir = work / 'labels' / 'train'
        labels_dir.mkdir(parents=True, exist_ok=True)
        labels_p = labels_dir / f'{domain}.npz'
        J.atomic_npz(labels_p, topics=np.asarray(topics, dtype=str),
                     y=y, R=R, H=H_arr,
                     label_sha=np.asarray([label_sha], dtype=str))
        labels_meta_p = labels_p.with_suffix('.meta.json')
        labels_meta = {
            'schema': 'joint-labels-v1', 'split': 'train', 'domain': domain,
            'turns': len(topics), 'pool_size': POOL_SIZE,
            'query_hash': cand['query_hash'],
            'candidate_hash': cand['candidate_hash'],
            'label_sha256': label_sha,
            'R_total': int(R.sum()), 'H_total': int(H_arr.sum()),
            'turns_R_gt0': int((R > 0).sum()),
            'turns_H_gt0': int((H_arr > 0).sum()),
            'file_sha256': J.sha256_file(labels_p),
            'source': 'Train qrels by doc_id via build_labels_from_qrels',
            'config_canonical_sha256': schema_cfg_sha,
            'created_utc': utc_now(),
        }
        J.atomic_json(labels_meta_p, labels_meta)
        labels_sha = J.sha256_file(labels_p)
        folds = J.load_folds(work)
        assignment = J.fold_assignment(folds, domain)
        missing_conv = [str(q['conversation']) for q in queries
                        if str(q['conversation']) not in assignment]
        if missing_conv:
            raise ValueError(f'{domain}: folds 缺少对话 {missing_conv[:3]}')
        files: list[Path] = [labels_p, labels_meta_p]
        fold_info: dict[str, dict] = {}
        for f in target_folds:
            info = _write_a_view_domain(
                work, domain, f, queries, assignment, y, R, H_arr,
                labels_sha, folds_sha, cfg_audit, schema_cfg_sha, n_folds)
            files.extend([info['npz'], info['meta']])
            fold_info[str(f)] = {'rows': info['rows'], 'b_rows': info['b_rows'],
                                 'digest': info['digest'],
                                 'npz_sha256': info['npz_sha256']}
        meta = _write_stage_meta(meta_path, signature, root_p, files, {
            'domain': domain, 'stage': 'labels', 'pool_id': pid,
            'candidate_hash': cand['candidate_hash'],
            'query_hash': cand['query_hash'],
            'label_sha256': label_sha,
            'turns': len(topics),
            'folds_written': target_folds,
            'fold_info': fold_info,
            'seconds': time.perf_counter() - started,
        })
        return {'status': 'ok', 'signature': signature, 'meta_path': str(meta_path),
                'files': meta['files'], 'folds_written': target_folds,
                'label_sha256': label_sha, 'seconds': meta['seconds']}

    return _run_stage_items(root_p, cfg, pid, 'labels', dom_list, run_domain)


# --------------------------------------------------------------------------- stage: train (SetRank B/D + LightGBM)

def _load_a_views_labels_for_fold(work: Path, cfg: Mapping[str, Any], fold: int,
                                  features_data: Mapping[str, Any],
                                  idx_a: np.ndarray) -> tuple[dict, dict]:
    """只从 A-only 折视图装配训练标签；缺失、B 泄漏、形状错误都立即失败。"""
    fold = int(fold)
    domains_all = [str(d) for d in features_data['domain_names']]
    topics_all = [str(t) for t in features_data['topics']]
    domains_rows = [str(d) for d in features_data['domains']]
    fold_rows = np.asarray(features_data['fold'], dtype=np.int64)
    idx_a = np.asarray(idx_a, dtype=np.int64)
    if len(idx_a) != len(set(idx_a.tolist())):
        raise ProtocolError('idx_a 存在重复')
    if (fold_rows[idx_a] == fold).any():
        raise ProtocolError(f'fold{fold}: idx_a 混入本折 B 行')
    expected_a: dict[str, list[str]] = {d: [] for d in domains_all}
    expected_b: dict[str, set[str]] = {d: set() for d in domains_all}
    for i, topic in enumerate(topics_all):
        d = domains_rows[i]
        if int(fold_rows[i]) == fold:
            expected_b.setdefault(d, set()).add(topic)
        else:
            expected_a.setdefault(d, []).append(topic)
    views: dict[str, dict] = {}
    file_records: list[dict] = []
    for d in domains_all:
        npz_p = work / 'labels_A' / f'fold{fold}' / f'{d}.npz'
        meta_p = npz_p.with_suffix('.meta.json')
        if not npz_p.is_file() or not meta_p.is_file():
            raise MissingDependencyError(f'缺少 A-only 标签视图: {npz_p}')
        meta = J.read_json(meta_p)
        if not isinstance(meta, Mapping):
            raise ProtocolError(f'{meta_p}: 必须为对象')
        allowed_schema = (SCHEMA_LABEL_VIEW, 'top100-ablation-a-label-view-v1')
        if meta.get('schema') not in allowed_schema:
            raise ProtocolError(f'{meta_p}: schema 错误 {meta.get("schema")!r}')
        if meta.get('a_only') is not True or int(meta.get('b_rows_included', 0)) != 0:
            raise ProtocolError(f'{meta_p}: 非 A-only 视图')
        if str(meta.get('domain')) != d or int(meta.get('fold', -1)) != fold:
            raise ProtocolError(f'{meta_p}: domain/fold 不一致')
        if meta.get('npz_sha256') != J.sha256_file(npz_p):
            raise ProtocolError(f'{meta_p}: npz 哈希不一致')
        with np.load(npz_p, allow_pickle=False) as z:
            for key in ('topics', 'y', 'R', 'H'):
                if key not in z.files:
                    raise ProtocolError(f'{npz_p}: 缺少数组 {key}')
            topics = [str(x) for x in np.asarray(z['topics']).tolist()]
            y = np.asarray(z['y'], dtype=np.uint8)
            R = np.asarray(z['R'], dtype=np.int32)
            H = np.asarray(z['H'], dtype=np.int32)
            fold_scalar = (int(np.asarray(z['fold']).reshape(-1)[0])
                           if 'fold' in z.files else fold)
            domain_scalar = (str(np.asarray(z['domain']).reshape(-1)[0])
                             if 'domain' in z.files else d)
        validate_label_arrays(topics, y, R, H, where=f'{d}/fold{fold}/a_view')
        if fold_scalar != fold or domain_scalar != d:
            raise ProtocolError(f'{npz_p}: 内嵌 fold/domain 不一致')
        if len(topics) != len(expected_a.get(d, [])):
            raise ProtocolError(f'{d}/fold{fold}: A 视图行数 {len(topics)} != 期望 {len(expected_a.get(d, []))}')
        if set(topics) != set(expected_a.get(d, [])):
            raise ProtocolError(f'{d}/fold{fold}: A 视图 topics 与 A 行不一致（疑似混入 B 行）')
        leak = set(topics) & expected_b.get(d, set())
        if leak:
            raise ProtocolError(f'{d}/fold{fold}: A 视图含 B 行 topic: {sorted(leak)[:3]}')
        if meta.get('topics_hash') not in (None, J.fingerprint(topics)):
            raise ProtocolError(f'{meta_p}: topics_hash 与 npz 不一致')
        views[d] = {
            'topics': topics,
            'topic_to_row': {t: i for i, t in enumerate(topics)},
            'y': y, 'R': R, 'H': H, 'meta': dict(meta),
            'path': str(npz_p), 'sha256': J.sha256_file(npz_p),
        }
        file_records.append({'path': str(npz_p), 'sha256': J.sha256_file(npz_p)})
        file_records.append({'path': str(meta_p), 'sha256': J.sha256_file(meta_p)})
    y_list, R_list, H_list = [], [], []
    for gi in idx_a.tolist():
        d = str(domains_rows[gi])
        topic = str(topics_all[gi])
        view = views[d]
        pos = view['topic_to_row'].get(topic)
        if pos is None:
            raise ProtocolError(f'{d}/{topic}: A 视图缺少训练行')
        y_list.append(view['y'][pos])
        R_list.append(int(view['R'][pos]))
        H_list.append(int(view['H'][pos]))
    y = np.asarray(y_list, dtype=np.uint8)
    R = np.asarray(R_list, dtype=np.int32)
    H = np.asarray(H_list, dtype=np.int32)
    if y.shape != (len(idx_a), POOL_SIZE):
        raise ProtocolError(f'A 标签矩阵形状错误 {y.shape}')
    validate_label_arrays(topics_all[:1] if len(topics_all) == 1 else
                          [f'{d}_{i}' for i, d in enumerate(
                              [domains_rows[int(k)] for k in idx_a.tolist()])],
                          y, R, H, where=f'fold{fold}/a_labels')
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(y).tobytes())
    digest.update(np.ascontiguousarray(R).tobytes())
    digest.update(np.ascontiguousarray(H).tobytes())
    return {'y': y, 'R': R, 'H': H}, {
        'file_records': file_records,
        'label_sha256': digest.hexdigest(),
        'rows_A': int(len(idx_a)),
        'per_domain_rows': {d: len(expected_a.get(d, [])) for d in domains_all},
    }


def _train_input_snapshot(work: Path, cfg: Mapping[str, Any], fold: int,
                          domains: Sequence[str]) -> dict:
    fold = int(fold)
    domains = [str(d) for d in domains]
    files: list[Path] = []
    for d in domains:
        ddir = domain_dir(work, d)
        for rel in (
            'base_features.npz', 'base_features.meta.json',
            'context.npz', 'context.meta.json',
            'features_lighton.npz', 'features_lighton.meta.json',
            'history_features.npz', 'history_features.meta.json',
            'history_gate.npz', 'history_gate.meta.json',
            f'prior_fold{fold}.npz', f'prior_fold{fold}.meta.json',
            'candidates.jsonl', 'candidates.meta.json',
        ):
            p = ddir / rel
            if not p.is_file():
                raise MissingDependencyError(f'训练输入缺失: {p}')
            files.append(p)
        av = work / 'labels_A' / f'fold{fold}' / f'{d}.npz'
        av_meta = av.with_suffix('.meta.json')
        if not av.is_file() or not av_meta.is_file():
            raise MissingDependencyError(f'训练 A 视图缺失: {av}')
        files.extend([av, av_meta])
    folds_p = work / 'folds' / 'folds.json'
    if not folds_p.is_file():
        raise MissingDependencyError(f'缺少折分文件: {folds_p}')
    files.append(folds_p)
    return {
        'files': _hash_files(files, work),
        'folds_sha256': J.sha256_file(folds_p),
        'paths': [str(p) for p in files],
    }


def _train_ranker_fold(work: Path, cfg: Mapping[str, Any], pool_id: str, fold: int,
                       domains: Sequence[str], device: str) -> dict:
    from pipeline import joint_ranking as JP
    from methods import joint_setrank as JS
    from policy import joint_gbm as GBM

    fold = int(fold)
    domains = [str(d) for d in domains]
    legacy = _legacy_cfg(cfg)
    fusion_cfg = copy.deepcopy(legacy)
    fusion_cfg['fusion'] = {**dict(cfg.get('fusion') or {}),
                            'setrank_weight': 0.6, 'lgbm_weight': 0.4}
    if int((cfg.get('fusion') or {}).get('max_swaps', 0)) != 0:
        raise ProtocolError('P 完整重跑必须禁用旧交换 (fusion.max_swaps == 0)')
    seeds = [int(s) for s in cfg.get('train', {}).get('joint_seeds', DEFAULT_SEEDS)]
    if seeds != list(DEFAULT_SEEDS):
        raise ProtocolError(f'P 排序器种子固定 {DEFAULT_SEEDS}，收到 {seeds}')
    if abs(float(fusion_cfg['fusion']['setrank_weight']) - 0.6) > 1e-15 or \
            abs(float(fusion_cfg['fusion']['lgbm_weight']) - 0.4) > 1e-15:
        raise ProtocolError('P 融合权重固定 0.6/0.4')
    for d in domains:
        _assert_workspace_query_order(work, d, cfg)
    started = time.perf_counter()
    features_data = JP._full_feature_dataset(
        work, legacy, 'train', domains, 'ndcg_gain', fold, include_doc_ids=False)
    # 核验查询行与工作区查询表集合一致
    for d in domains:
        qrows = _load_workspace_queries(work, d, cfg)
        exp = {str(r['topic']) for r in qrows}
        got = {str(features_data['topics'][i])
               for i, dd in enumerate(features_data['domains']) if str(dd) == d}
        if got != exp:
            raise ProtocolError(
                f'{d}: 特征数据集 topic 集合与工作区查询表不一致 '
                f'(missing={sorted(exp - got)[:3]}, extra={sorted(got - exp)[:3]})')
        if len(got) != len(exp):
            raise ProtocolError(f'{d}: 特征数据集 topic 数不一致')
    fold_arr = np.asarray(features_data['fold'], dtype=np.int64)
    idx_a = np.flatnonzero(fold_arr != fold)
    idx_b = np.flatnonzero(fold_arr == fold)
    if len(idx_a) == 0 or len(idx_b) == 0:
        raise ProtocolError(f'fold{fold}: A/B 行数为空 A={len(idx_a)} B={len(idx_b)}')
    labels_a, label_meta = _load_a_views_labels_for_fold(work, cfg, fold,
                                                         features_data, idx_a)
    a_bundle = JP._slice_bundle(features_data, idx_a, labels=labels_a)
    b_bundle = JP._slice_bundle(features_data, idx_b, labels=None)
    for key in ('y', 'R', 'H'):
        if key in b_bundle:
            raise ProtocolError(f'fold{fold}: B bundle 混入标签 {key}')
    if a_bundle['y'].shape[0] != len(idx_a):
        raise ProtocolError('A bundle 标签行数错误')
    n_b = int(len(idx_b))
    n_a = int(len(idx_a))
    # ---------- SetRank B / D 支三种子
    sr_b_list: list[np.ndarray] = []
    sr_d_list: list[np.ndarray] = []
    model_records: dict[str, Any] = {}
    model_files: list[Path] = []
    total_train_seconds = 0.0
    total_predict_seconds = 0.0
    for seed in seeds:
        seed_dir = work / 'models' / 'ranker' / f'fold{fold}' / f'seed{seed}'
        b_dir = seed_dir / 'B'
        d_dir = seed_dir / 'D'
        _reset_torch_peak()
        t0 = time.perf_counter()
        model_b = JS.train_setrank(
            a_bundle, cfg, 'ndcg_gain', int(seed), device=device, save_dir=b_dir,
            loss_mode='ndcg_gain', method_label='ndcg_gain')
        t_b_train = time.perf_counter() - t0
        peak_b = _torch_peak_gb()
        t1 = time.perf_counter()
        pred_b = JS.predict_setrank(model_b, b_bundle, 'ndcg_gain', device=device, cfg=cfg)
        t_b_pred = time.perf_counter() - t1
        del model_b
        if np.asarray(pred_b).shape != (n_b, POOL_SIZE) or not np.isfinite(pred_b).all():
            raise ProtocolError(f'fold{fold}/seed{seed}: B SetRank 预测形状/数值错误')
        _reset_torch_peak()
        t0 = time.perf_counter()
        model_d = JS.train_setrank(
            a_bundle, cfg, 'ndcg_gain', int(seed), device=device, save_dir=d_dir,
            loss_mode='discount_pair', loss_weights=dict(DISCOUNT_LOSS_WEIGHTS),
            method_label='discount_pair')
        t_d_train = time.perf_counter() - t0
        peak_d = _torch_peak_gb()
        t1 = time.perf_counter()
        pred_d = JS.predict_setrank(model_d, b_bundle, 'ndcg_gain', device=device, cfg=cfg)
        t_d_pred = time.perf_counter() - t1
        del model_d
        if np.asarray(pred_d).shape != (n_b, POOL_SIZE) or not np.isfinite(pred_d).all():
            raise ProtocolError(f'fold{fold}/seed{seed}: D SetRank 预测形状/数值错误')
        sr_b_list.append(np.asarray(pred_b, dtype=np.float32))
        sr_d_list.append(np.asarray(pred_d, dtype=np.float32))
        total_train_seconds += t_b_train + t_d_train
        total_predict_seconds += t_b_pred + t_d_pred
        for arm, ddir_, t_train, t_pred, peak in (
                ('B', b_dir, t_b_train, t_b_pred, peak_b),
                ('D', d_dir, t_d_train, t_d_pred, peak_d)):
            label = 'ndcg_gain' if arm == 'B' else 'discount_pair'
            ckpt = ddir_ / f'setrank_{label}_seed{seed}.pt'
            logp = ddir_ / f'training_log_{label}_seed{seed}.json'
            log = J.read_json(logp) if logp.is_file() else {}
            hist = log.get('history') or []
            model_records[f'seed{seed}_{arm}'] = {
                'checkpoint': str(ckpt), 'checkpoint_sha256': J.sha256_file(ckpt),
                'training_log': str(logp), 'training_log_sha256': J.sha256_file(logp),
                'train_seconds': float(t_train), 'predict_seconds': float(t_pred),
                'peak_gpu_gb': float(peak),
                'batches': int(sum(int(h.get('batches', 0)) for h in hist)),
                'epochs': int(log.get('epochs', 0)),
                'loss_mode': label,
            }
            if ckpt.is_file():
                model_files.append(ckpt)
            if logp.is_file():
                model_files.append(logp)
    sr_b = np.stack(sr_b_list, axis=0).astype(np.float32)
    sr_d = np.stack(sr_d_list, axis=0).astype(np.float32)
    # ---------- LightGBM LambdaRank 三种子（CPU）
    lgbm_dir = work / 'models' / 'ranker' / f'fold{fold}' / 'lgbm'
    t0 = time.perf_counter()
    lgbm_models = GBM.train_lgbm(a_bundle, cfg, method_id='joint_rerank',
                                 seeds=seeds, save_dir=lgbm_dir)
    t_lgbm_train = time.perf_counter() - t0
    t1 = time.perf_counter()
    lgbm_preds = GBM.predict_lgbm(lgbm_models, b_bundle)
    t_lgbm_pred = time.perf_counter() - t1
    if not isinstance(lgbm_preds, (list, tuple)) or len(lgbm_preds) != len(seeds):
        raise ProtocolError(f'fold{fold}: LightGBM 种子预测数量错误')
    lgbm_list = []
    for i, pred in enumerate(lgbm_preds):
        arr = np.asarray(pred, dtype=np.float32)
        if arr.shape != (n_b, POOL_SIZE) or not np.isfinite(arr).all():
            raise ProtocolError(f'fold{fold}/lgbm seed{seeds[i]}: 预测形状/数值错误')
        lgbm_list.append(arr)
    lgbm_scores = np.stack(lgbm_list, axis=0).astype(np.float32)
    lgbm_meta_p = lgbm_dir / 'lgbm_joint_rerank_meta.json'
    lgbm_record = {
        'train_seconds': float(t_lgbm_train),
        'predict_seconds': float(t_lgbm_pred),
        'meta': str(lgbm_meta_p),
        'meta_sha256': J.sha256_file(lgbm_meta_p) if lgbm_meta_p.is_file() else None,
        'models': [str(lgbm_dir / f'lgbm_joint_rerank_seed{s}.txt') for s in seeds],
    }
    for p in lgbm_dir.glob('lgbm_joint_rerank_*'):
        if p.is_file():
            model_files.append(p)
    if lgbm_meta_p.is_file():
        model_files.append(lgbm_meta_p)
    # ---------- 150 列融合；禁用交换与 gain regressor
    comp_b = GBM.fuse_components(sr_b_list, lgbm_list, fusion_cfg)
    comp_d = GBM.fuse_components(sr_d_list, lgbm_list, fusion_cfg)
    if tuple(np.round([comp_b['weights']['setrank'], comp_b['weights']['lgbm']], 12)) != (0.6, 0.4):
        raise ProtocolError('融合权重非 0.6/0.4')
    x150 = np.asarray(comp_b['fused'], dtype=np.float32)
    g150 = np.asarray(comp_d['fused'], dtype=np.float32)
    if x150.shape != (n_b, POOL_SIZE) or g150.shape != (n_b, POOL_SIZE):
        raise ProtocolError('x150/g150 形状错误')
    if not (np.isfinite(x150).all() and np.isfinite(g150).all()):
        raise ProtocolError('x150/g150 含非有限值')
    topics_b = [str(t) for t in b_bundle['topics']]
    domains_b = [str(d) for d in b_bundle['domains']]
    score_files: list[Path] = []
    per_domain_rows: dict[str, int] = {}
    for d in domains:
        rows = [i for i, dd in enumerate(domains_b) if dd == d]
        if not rows:
            raise ProtocolError(f'fold{fold}/{d}: B 行为空')
        per_domain_rows[d] = len(rows)
        out_dir = work / 'scores' / 'ranker' / f'fold{fold}'
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_p = out_dir / f'{d}.npz'
        meta_p = out_dir / f'{d}.meta.json'
        J.atomic_npz(
            npz_p,
            topics=np.asarray([topics_b[i] for i in rows], dtype=str),
            domains=np.asarray([d] * len(rows), dtype=str),
            fold=np.full(len(rows), fold, dtype=np.int32),
            x150=x150[rows], g150=g150[rows],
            setrank_seed_scores_B=np.stack(sr_b_list, axis=0)[:, rows, :].astype(np.float32),
            setrank_seed_scores_D=np.stack(sr_d_list, axis=0)[:, rows, :].astype(np.float32),
            lgbm_seed_scores=lgbm_scores[:, rows, :].astype(np.float32),
            fused_B=x150[rows], fused_D=g150[rows],
            seeds=np.asarray(seeds, dtype=np.int64),
            feature_hash=np.asarray(str(features_data.get('feature_hash', ''))),
            query_hash=np.asarray(str(features_data.get('query_hash', ''))),
            candidate_hash=np.asarray(str(features_data.get('candidate_hash', ''))),
            label_view_sha256=np.asarray(str(label_meta['label_sha256'])),
        )
        meta_side = {
            'schema': 'top100-ablation-full-ranker-fold-domain-v1',
            'pool_id': pool_id, 'row_id': pool_id, 'fold': fold,
            'domain': d, 'rows': len(rows), 'seeds': seeds,
            'fusion_weights': {'setrank_weight': 0.6, 'lgbm_weight': 0.4},
            'loss_weights_D': dict(DISCOUNT_LOSS_WEIGHTS),
            'tree_changed': True, 'tree_reused': False,
            'gain_regressor_skipped': True, 'swap_disabled': True,
            'feature_hash': features_data.get('feature_hash'),
            'query_hash': features_data.get('query_hash'),
            'candidate_hash': features_data.get('candidate_hash'),
            'label_view_sha256': label_meta['label_sha256'],
            'npz_sha256': J.sha256_file(npz_p),
            'created_utc': utc_now(),
        }
        J.atomic_json(meta_p, meta_side)
        score_files.extend([npz_p, meta_p])
    total_seconds = time.perf_counter() - started
    files = score_files + model_files
    extra = {
        'fold': fold, 'domains': domains,
        'rows': {'A': n_a, 'B': n_b},
        'per_domain_B_rows': per_domain_rows,
        'seeds': seeds,
        'labels': {k: v for k, v in label_meta.items() if k != 'file_records'},
        'models': model_records,
        'lgbm': lgbm_record,
        'fusion': {
            'setrank_weight': 0.6, 'lgbm_weight': 0.4,
            'max_swaps': 0, 'swapped': False,
            'gain_regressor': 'skipped_no_swaps',
        },
        'feature_hash': features_data.get('feature_hash'),
        'query_hash': features_data.get('query_hash'),
        'candidate_hash': features_data.get('candidate_hash'),
        'seconds': total_seconds,
        'train_seconds': total_train_seconds + t_lgbm_train,
        'predict_seconds': total_predict_seconds + t_lgbm_pred,
    }
    return {'files': files, 'extra': extra}


def _merge_pool_oof(work: Path, cfg: Mapping[str, Any], domains: Sequence[str],
                    n_folds: int = 5) -> dict[str, dict]:
    merged: dict[str, dict] = {}
    for d in [str(x) for x in domains]:
        queries = _load_workspace_queries(work, d, cfg)
        topics = [str(q['topic']) for q in queries]
        fold_map = J.fold_assignment(J.load_folds(work), d)
        fold_paths = [work / 'scores' / 'ranker' / f'fold{f}' / f'{d}.npz' for f in range(n_folds)]
        if not all(p.is_file() for p in fold_paths):
            merged[d] = {'status': 'missing_folds',
                         'missing': [str(p) for p in fold_paths if not p.is_file()]}
            continue
        N = len(topics)
        x150 = np.full((N, POOL_SIZE), np.nan, dtype=np.float32)
        g150 = np.full((N, POOL_SIZE), np.nan, dtype=np.float32)
        sr_b = np.full((3, N, POOL_SIZE), np.nan, dtype=np.float32)
        sr_d = np.full((3, N, POOL_SIZE), np.nan, dtype=np.float32)
        lgbm = np.full((3, N, POOL_SIZE), np.nan, dtype=np.float32)
        fold_arr = np.full(N, -1, dtype=np.int32)
        seen: set[str] = set()
        source_records = []
        for f in range(n_folds):
            npz_p = fold_paths[f]
            meta_p = npz_p.with_suffix('.meta.json')
            if not meta_p.is_file():
                raise ProtocolError(f'缺少折内分数 meta: {meta_p}')
            meta_side = J.read_json(meta_p)
            if meta_side.get('npz_sha256') != J.sha256_file(npz_p):
                raise ProtocolError(f'{meta_p}: npz 哈希不一致')
            with np.load(npz_p, allow_pickle=False) as z:
                for key in ('topics', 'domains', 'fold', 'x150', 'g150',
                            'setrank_seed_scores_B', 'setrank_seed_scores_D',
                            'lgbm_seed_scores', 'fused_B', 'fused_D'):
                    if key not in z.files:
                        raise ProtocolError(f'{npz_p}: 缺少数组 {key}')
                zt = [str(x) for x in np.asarray(z['topics']).tolist()]
                zd = [str(x) for x in np.asarray(z['domains']).tolist()]
                zf = np.asarray(z['fold']).reshape(-1)
                zx = np.asarray(z['x150'], dtype=np.float32)
                zg = np.asarray(z['g150'], dtype=np.float32)
                zb = np.asarray(z['setrank_seed_scores_B'], dtype=np.float32)
                zdsc = np.asarray(z['setrank_seed_scores_D'], dtype=np.float32)
                zl = np.asarray(z['lgbm_seed_scores'], dtype=np.float32)
            n = len(zt)
            if n != len(zd) or n != len(zf) or any(x != d for x in zd) or any(int(x) != f for x in zf.tolist()):
                raise ProtocolError(f'{npz_p}: domains/fold 数组不一致')
            for name, arr, shape in (
                    ('x150', zx, (n, POOL_SIZE)),
                    ('g150', zg, (n, POOL_SIZE)),
                    ('sr_b', zb, (3, n, POOL_SIZE)),
                    ('sr_d', zdsc, (3, n, POOL_SIZE)),
                    ('lgbm', zl, (3, n, POOL_SIZE))):
                if arr.shape != shape or not np.isfinite(arr).all():
                    raise ProtocolError(f'{npz_p}: {name} 形状/数值错误 {arr.shape}')
            topic_to_i = {t: i for i, t in enumerate(topics)}
            for j, topic in enumerate(zt):
                if topic not in topic_to_i:
                    raise ProtocolError(f'{npz_p}: 未知 topic {topic}')
                if topic in seen:
                    raise ProtocolError(f'{npz_p}: topic 跨折重复 {topic}')
                seen.add(topic)
                gi = topic_to_i[topic]
                if int(zf[j]) != int(fold_map[str(queries[gi]['conversation'])]):
                    raise ProtocolError(f'{npz_p}: {topic} 折号与 folds 不一致')
                x150[gi] = zx[j]
                g150[gi] = zg[j]
                sr_b[:, gi, :] = zb[:, j, :]
                sr_d[:, gi, :] = zdsc[:, j, :]
                lgbm[:, gi, :] = zl[:, j, :]
                fold_arr[gi] = int(f)
            source_records.append({'path': str(npz_p), 'sha256': J.sha256_file(npz_p),
                                   'meta_sha256': J.sha256_file(meta_p)})
        if len(seen) != N or (fold_arr < 0).any():
            raise ProtocolError(f'{d}: 五折未覆盖全部 Train 行 ({len(seen)}/{N})')
        for name, arr in (('x150', x150), ('g150', g150), ('sr_b', sr_b),
                          ('sr_d', sr_d), ('lgbm', lgbm)):
            if not np.isfinite(arr).all():
                raise ProtocolError(f'{d}: 合并 {name} 含非有限值')
        out_dir = work / 'oof' / 'joint_rerank'
        out_dir.mkdir(parents=True, exist_ok=True)
        out_npz = out_dir / f'{d}.npz'
        out_meta_p = out_dir / f'{d}.meta.json'
        cand = _load_workspace_candidates(work, d, cfg)
        J.atomic_npz(
            out_npz,
            topics=np.asarray(topics, dtype=str),
            domains=np.asarray([d] * N, dtype=str),
            fold=fold_arr,
            scores=x150,
            x150=x150, g150=g150,
            setrank_seed_scores_B=sr_b, setrank_seed_scores_D=sr_d,
            lgbm_seed_scores=lgbm,
            fused_B=x150, fused_D=g150,
            seeds=np.asarray(DEFAULT_SEEDS, dtype=np.int64),
            query_hash=np.asarray(cand['query_hash']),
            candidate_hash=np.asarray(cand['candidate_hash']),
        )
        meta = {
            'schema': 'top100-ablation-full-ranker-oof-v1',
            'pool_id': None, 'domain': d, 'rows': N,
            'folds': n_folds,
            'fold_coverage': {str(f): int((fold_arr == f).sum()) for f in range(n_folds)},
            'query_hash': cand['query_hash'],
            'candidate_hash': cand['candidate_hash'],
            'topics_hash': J.fingerprint(topics),
            'folds_sha256': J.sha256_file(work / 'folds' / 'folds.json'),
            'fusion_weights': {'setrank_weight': 0.6, 'lgbm_weight': 0.4},
            'swap_disabled': True,
            'source_folds': source_records,
            'npz_sha256': J.sha256_file(out_npz),
            'created_utc': utc_now(),
        }
        J.atomic_json(out_meta_p, meta)
        merged[d] = {'status': 'ok', 'npz': str(out_npz),
                     'meta': str(out_meta_p),
                     'npz_sha256': meta['npz_sha256'],
                     'rows': N,
                     'fold_coverage': meta['fold_coverage']}
    return merged


def stage_train(root: Path | str, cfg: Mapping[str, Any], pool_id: str = 'P-dense', *,
                source_root: Path | str | None = None,
                domains: Sequence[str] | None = None, fold: int | None = None,
                device: str = 'cuda', resume: bool = False,
                dry_run: bool = False) -> dict:
    pid = _normalize_pool_id(pool_id)
    row, params = _row_and_params(cfg, pid)
    _validate_canonical_pool_params(params, pid)
    all_domains = [str(d) for d in cfg.get('domains', [])]
    n_folds = int((cfg.get('folds') or {}).get('n', 5))
    if dry_run:
        return _stage_plan_dry('train', root, cfg, pid, all_domains, fold)
    req = _resolve_domains(cfg, domains)
    if set(req) != set(all_domains) or len(req) != len(all_domains):
        raise ValueError('train 必须对配置全部域联合训练（单一外折模型跨全部域）')
    S = _source_root(cfg, source_root)
    root_p = Path(root).resolve()
    _guard_output_root(root_p, cfg, S)
    work = work_dir(root_p, pid)
    if fold is not None and not (0 <= int(fold) < n_folds):
        raise ValueError(f'--fold 越界: {fold}')
    target_folds = [int(fold)] if fold is not None else list(range(n_folds))
    cfg_audit = _config_hashes(cfg)
    row_sig = C.row_signature(cfg, row)

    def run_fold(f: int) -> dict:
        f = int(f)
        for d in all_domains:
            _require_stage_meta(work, 'features', d, root_p)
            _require_stage_meta(work, 'features_lighton', d, root_p)
            _require_stage_meta(work, 'history', d, root_p)
            _require_stage_meta(work, 'prior', d, root_p)
            _require_stage_meta(work, 'labels', d, root_p)
        snapshot = _train_input_snapshot(work, cfg, f, all_domains)
        meta_path = stage_meta_path(work, 'train', f'fold{f}')
        signature = _stage_signature('train', pid, f'fold{f}', {
            'row_signature': row_sig,
            'fold': f,
            'config': cfg_audit,
            'domains': all_domains,
            'inputs': snapshot['files'],
            'folds_sha256': snapshot['folds_sha256'],
            'train_cfg': dict(cfg.get('train') or {}),
            'lgbm_cfg': dict(cfg.get('lgbm') or {}),
            'fusion_cfg': dict(cfg.get('fusion') or {}),
        })
        prior = _check_resume(meta_path, signature, root_p, resume=resume)
        if prior is not None:
            if not (work / 'oof' / 'joint_rerank').is_dir():
                raise ProtocolError('train 续跑状态存在但缺少 pool OOF 目录')
            return {'status': 'resumed', 'signature': signature,
                    'meta_path': str(meta_path), 'files': prior.get('files'),
                    'fold': f}
        res = _train_ranker_fold(work, cfg, pid, f, all_domains, device)
        meta = _write_stage_meta(meta_path, signature, root_p, res['files'], {
            'stage': 'train', 'pool_id': pid, **res['extra'],
            'input_files': snapshot['files'],
        })
        # 五折齐全后合并该池 OOF（供 baseline/view/adapter/compose）
        merged = _merge_pool_oof(work, cfg, all_domains, n_folds=n_folds)
        J.atomic_json(work / 'stages' / 'train' / 'merged.json', {
            'schema': 'top100-ablation-full-train-merged-v1',
            'pool_id': pid, 'updated_utc': utc_now(), 'domains': merged,
        })
        return {'status': 'ok', 'signature': signature, 'meta_path': str(meta_path),
                'files': meta['files'], 'seconds': meta.get('seconds', 0.0),
                'fold': f, 'merged': merged}

    out = _run_stage_items(root_p, cfg, pid, 'train', target_folds, run_fold,
                           kind='folds')
    # 即便 --fold 只补一折，也尝试对已齐全五折的域合并 pool OOF
    if all((work / 'scores' / 'ranker' / f'fold{f}' / f'{d}.npz').is_file()
           for f in range(n_folds) for d in all_domains):
        merged = _merge_pool_oof(work, cfg, all_domains, n_folds=n_folds)
        J.atomic_json(work / 'stages' / 'train' / 'merged.json', {
            'schema': 'top100-ablation-full-train-merged-v1',
            'pool_id': pid, 'updated_utc': utc_now(), 'domains': merged})
    status = _read_status(work, pid)
    merged_p = work / 'stages' / 'train' / 'merged.json'
    if merged_p.is_file():
        status.setdefault('stages', {}).setdefault('train', {})['merged_oof'] = \
            J.read_json(merged_p).get('domains')
        _write_status(work, pid, status)
    return out


# --------------------------------------------------------------------------- stage: views (四视角 top30)

def _load_pool_oof(work: Path, domain: str, cfg: Mapping[str, Any]) -> dict:
    path = work / 'oof' / 'joint_rerank' / f'{domain}.npz'
    meta_p = path.with_suffix('.meta.json')
    if not path.is_file() or not meta_p.is_file():
        raise MissingDependencyError(f'缺少 train 合并的 pool OOF: {path}')
    meta = J.read_json(meta_p)
    if meta.get('npz_sha256') != J.sha256_file(path):
        raise ProtocolError(f'{meta_p}: npz 哈希不一致')
    with np.load(path, allow_pickle=False) as z:
        for key in ('topics', 'scores', 'g150', 'fold'):
            if key not in z.files:
                raise ProtocolError(f'{path}: 缺少数组 {key}')
        topics = [str(x) for x in np.asarray(z['topics']).tolist()]
        scores = np.asarray(z['scores'], dtype=np.float32)
        g150 = np.asarray(z['g150'], dtype=np.float32)
        fold = np.asarray(z['fold'], dtype=np.int32)
    if len(topics) != len(set(topics)) or len(topics) != len(scores):
        raise ProtocolError(f'{path}: topics/行数错误')
    if scores.shape != (len(topics), POOL_SIZE) or g150.shape != (len(topics), POOL_SIZE):
        raise ProtocolError(f'{path}: scores/g150 形状错误')
    if not (np.isfinite(scores).all() and np.isfinite(g150).all()):
        raise ProtocolError(f'{path}: scores/g150 含非有限值')
    return {'path': path, 'meta_path': meta_p, 'meta': meta,
            'topics': topics, 'x150': scores, 'g150': g150, 'fold': fold,
            'sha256': J.sha256_file(path), 'meta_sha256': J.sha256_file(meta_p)}


def stage_views(root: Path | str, cfg: Mapping[str, Any], pool_id: str = 'P-dense', *,
                source_root: Path | str | None = None,
                domains: Sequence[str] | None = None, fold: int | None = None,
                device: str = 'cuda', resume: bool = False,
                dry_run: bool = False) -> dict:
    pid = _normalize_pool_id(pool_id)
    row, params = _row_and_params(cfg, pid)
    _validate_canonical_pool_params(params, pid)
    if dry_run:
        return _stage_plan_dry('views', root, cfg, pid, domains, fold)
    S = _source_root(cfg, source_root)
    root_p = Path(root).resolve()
    _guard_output_root(root_p, cfg, S)
    work = work_dir(root_p, pid)
    dom_list = _resolve_domains(cfg, domains)
    cfg_audit = _config_hashes(cfg)

    def run_domain(domain: str) -> dict:
        meta_path = stage_meta_path(work, 'views', domain)
        train_merged = work / 'stages' / 'train' / 'merged.json'
        if not train_merged.is_file():
            raise MissingDependencyError(f'缺少 train 合并状态: {train_merged}')
        for f in range(int((cfg.get('folds') or {}).get('n', 5))):
            _require_stage_meta(work, 'train', f'fold{f}', root_p)
        oof = _load_pool_oof(work, domain, cfg)
        ddir = domain_dir(work, domain)
        cand = _load_workspace_candidates(work, domain, cfg)
        for p in (ddir / 'features_lighton.npz', ddir / 'features_lighton.meta.json',
                  ddir / 'bge_candidate_scores.npz', ddir / 'bge_candidate_scores.meta.json'):
            if not p.is_file():
                raise MissingDependencyError(f'{domain}: 缺少 views 依赖 {p}')
        signature = _stage_signature('views', pid, domain, {
            'oof_sha256': oof['sha256'],
            'oof_meta_sha256': oof['meta_sha256'],
            'candidate_hash': cand['candidate_hash'],
            'query_hash': cand['query_hash'],
            'candidates_jsonl_sha256': J.sha256_file(ddir / 'candidates.jsonl'),
            'features_lighton_sha256': J.sha256_file(ddir / 'features_lighton.npz'),
            'features_lighton_meta_sha256': J.sha256_file(ddir / 'features_lighton.meta.json'),
            'bge_scores_sha256': J.sha256_file(ddir / 'bge_candidate_scores.npz'),
            'views_cfg': dict(cfg.get('views') or {}),
            'config': cfg_audit,
        })
        prior = _check_resume(meta_path, signature, root_p, resume=resume)
        if prior is not None:
            return {'status': 'resumed', 'signature': signature,
                    'meta_path': str(meta_path), 'files': prior.get('files')}
        started = time.perf_counter()
        legacy = _legacy_cfg(cfg)
        baseline = T.load_baseline(work, 'train', domain, legacy)
        if list(str(x) for x in baseline['topics']) != [str(x) for x in oof['topics']]:
            raise ProtocolError(f'{domain}: baseline topics 与 pool OOF topics 不一致')
        from methods import top100_views as TV
        view_results: dict[str, Any] = {}
        files: list[Path] = []
        for view_id in VIEW_IDS:
            res = TV.score_domain(
                work, work, cfg, 'train', domain, view_id, baseline,
                device=device, resume=bool(resume),
                batch_size=int((cfg.get('views') or {}).get('batch_size', 8)),
                config_path=cfg.get('_config_path'))
            npz_p = work / 'views' / 'train' / view_id / f'{domain}.npz'
            meta_p = work / 'views' / 'train' / view_id / f'{domain}.meta.json'
            if not npz_p.is_file() or not meta_p.is_file():
                raise RuntimeError(f'{domain}/{view_id}: score_domain 未写出产物')
            vmeta = J.read_json(meta_p)
            if int(vmeta.get('truncated_pairs', 0) or 0) != 0:
                raise ProtocolError(f'{domain}/{view_id}: 视角打分出现截断')
            counts = vmeta.get('counts') or {}
            if int(counts.get('pairs', -1)) != len(oof['topics']) * VIEW_DEPTH:
                raise ProtocolError(f'{domain}/{view_id}: 视角 pair 数不符 {counts.get("pairs")}')
            with np.load(npz_p, allow_pickle=False) as z:
                for key in ('topics', 'raw_score', 'base_index', 'doc_ids'):
                    if key not in z.files:
                        raise ProtocolError(f'{npz_p}: 缺少数组 {key}')
                if np.asarray(z['raw_score']).shape != (len(oof['topics']), VIEW_DEPTH):
                    raise ProtocolError(f'{npz_p}: raw_score 形状错误')
                if not np.isfinite(np.asarray(z['raw_score'], dtype=np.float64)).all():
                    raise ProtocolError(f'{npz_p}: raw_score 含非有限值')
            files.extend([npz_p, meta_p])
            view_results[view_id] = {
                'status': res.get('status'), 'seconds': float(res.get('seconds', 0.0) or 0.0),
                'counts': {k: counts.get(k) for k in (
                    'pairs', 'cache_hits', 'computed', 'truncated',
                    'prompt_tokens', 'untruncated_tokens')},
                'file_sha256': J.sha256_file(npz_p),
                'meta_sha256': J.sha256_file(meta_p),
            }
        meta = _write_stage_meta(meta_path, signature, root_p, files, {
            'domain': domain, 'stage': 'views', 'pool_id': pid,
            'device': device,
            'candidate_hash': cand['candidate_hash'],
            'query_hash': cand['query_hash'],
            'baseline_hash': baseline.get('baseline_hash'),
            'views': view_results,
            'seconds': time.perf_counter() - started,
        })
        return {'status': 'ok', 'signature': signature, 'meta_path': str(meta_path),
                'files': meta['files'], 'views': view_results,
                'seconds': meta['seconds']}

    return _run_stage_items(root_p, cfg, pid, 'views', dom_list, run_domain)


# --------------------------------------------------------------------------- stage: adapter (hard-negative LoRA)

def _pool_cfg_copy(cfg: Mapping[str, Any], work: Path) -> dict:
    """供既有 adapter 模块读取重建池作为只读基线的配置副本（不写配置，不改旧根）。"""
    out = copy.deepcopy(cfg)
    src = copy.deepcopy(dict(out.get('source') or {}))
    snode = copy.deepcopy(dict(src.get('S') or {}))
    snode['root'] = str(Path(work).resolve())
    # 让旧来源元信息不误导 adapter 的配置指纹；其产物只写 work。
    src['S'] = snode
    out['source'] = src
    return out


def _adapter_fold_inputs_snapshot(work: Path, cfg: Mapping[str, Any], fold: int,
                                  domains: Sequence[str]) -> dict:
    fold = int(fold)
    files: list[Path] = []
    for d in domains:
        ddir = domain_dir(work, d)
        for rel in ('candidates.jsonl', 'candidates.meta.json',
                    'features_lighton.npz', 'features_lighton.meta.json',
                    'bge_candidate_scores.npz', 'bge_candidate_scores.meta.json'):
            p = ddir / rel
            if not p.is_file():
                raise MissingDependencyError(f'adapter 输入缺失: {p}')
            files.append(p)
        av = work / 'labels_A' / f'fold{fold}' / f'{d}.npz'
        av_meta = av.with_suffix('.meta.json')
        if not av.is_file() or not av_meta.is_file():
            raise MissingDependencyError(f'adapter A 视图缺失: {av}')
        files.extend([av, av_meta])
        oof = work / 'oof' / 'joint_rerank' / f'{d}.npz'
        oof_meta = oof.with_suffix('.meta.json')
        if not oof.is_file() or not oof_meta.is_file():
            raise MissingDependencyError(f'adapter 缺少池 OOF 基线: {oof}')
        files.extend([oof, oof_meta])
    folds_p = work / 'folds' / 'folds.json'
    if not folds_p.is_file():
        raise MissingDependencyError(f'缺少折分文件: {folds_p}')
    files.append(folds_p)
    return {'files': _hash_files(files, work), 'folds_sha256': J.sha256_file(folds_p)}


def _summarize_adapter_train(res: Mapping[str, Any]) -> dict:
    keys = ('status', 'fold', 'row_id', 'policy', 'sample_seed', 'model_seed',
            'adapter_sha256', 'effective_queries', 'steps', 'warmup_steps',
            'order_hash', 'groups', 'negatives', 'peak_gpu_gb', 'seconds',
            'data_view_hash', 'a_label_digest', 'a_conversation_set_hash',
            'a_turn_keys_hash', 'positive_hash', 'negative_hash', 'samples_hash',
            'input_signature')
    out = {k: res.get(k) for k in keys if k in res}
    log = res.get('training_log')
    if isinstance(log, Mapping):
        out['training_log'] = {k: log.get(k) for k in (
            'steps', 'effective_queries', 'loss_mean', 'loss_final', 'seconds',
            'peak_gpu_gb', 'batch_fallback', 'order_hash', 'groups', 'negatives')}
        out['training_log']['counts'] = log.get('counts')
        out['training_log']['warmup_steps'] = log.get('warmup_steps')
    out['adapter_dir'] = res.get('adapter_dir')
    out['adapter_file'] = (res.get('adapter_file') or res.get('adapter_path'))
    out['samples_manifest_path'] = res.get('samples_manifest_path')
    return out


def stage_adapter(root: Path | str, cfg: Mapping[str, Any], pool_id: str = 'P-dense', *,
                  source_root: Path | str | None = None,
                  domains: Sequence[str] | None = None, fold: int | None = None,
                  device: str = 'cuda', resume: bool = False,
                  dry_run: bool = False) -> dict:
    pid = _normalize_pool_id(pool_id)
    row, params = _row_and_params(cfg, pid)
    _validate_canonical_pool_params(params, pid)
    all_domains = [str(d) for d in cfg.get('domains', [])]
    n_folds = int((cfg.get('folds') or {}).get('n', 5))
    if dry_run:
        return _stage_plan_dry('adapter', root, cfg, pid, all_domains, fold)
    req = _resolve_domains(cfg, domains)
    if set(req) != set(all_domains) or len(req) != len(all_domains):
        raise ValueError('adapter 必须对配置全部域联合训练/打分')
    S = _source_root(cfg, source_root)
    root_p = Path(root).resolve()
    _guard_output_root(root_p, cfg, S)
    work = work_dir(root_p, pid)
    if fold is not None and not (0 <= int(fold) < n_folds):
        raise ValueError(f'--fold 越界: {fold}')
    target_folds = [int(fold)] if fold is not None else list(range(n_folds))
    cfg_audit = _config_hashes(cfg)
    cfg_pool = _pool_cfg_copy(cfg, work)
    cfg_pool_audit = _config_hashes(cfg_pool)
    model_seed = int(params['adapter_seed'])
    if params.get('negative_policy') != NEGATIVE_POLICY:
        raise ProtocolError(f'adapter 必须使用原 hard 负例策略，收到 {params.get("negative_policy")}')

    def run_fold(f: int) -> dict:
        f = int(f)
        for d in all_domains:
            _require_stage_meta(work, 'labels', d, root_p)
        for ff in range(n_folds):
            if not (work / 'stages' / 'train' / f'fold{ff}.json').is_file():
                raise MissingDependencyError(f'缺少 train fold{ff} 阶段产物')
        snapshot = _adapter_fold_inputs_snapshot(work, cfg, f, all_domains)
        meta_path = stage_meta_path(work, 'adapter', f'fold{f}')
        signature = _stage_signature('adapter', pid, f'fold{f}', {
            'row_signature': C.row_signature(cfg, row),
            'fold': f, 'config': cfg_audit, 'pool_config': cfg_pool_audit,
            'domains': all_domains,
            'policy': NEGATIVE_POLICY, 'sample_seed': SAMPLE_SEED,
            'model_seed': model_seed,
            'adapter_cfg': dict(cfg.get('adapter') or {}),
            'inputs': snapshot['files'],
            'folds_sha256': snapshot['folds_sha256'],
        })
        prior = _check_resume(meta_path, signature, root_p, resume=resume)
        if prior is not None:
            return {'status': 'resumed', 'signature': signature,
                    'meta_path': str(meta_path), 'files': prior.get('files'),
                    'fold': f}
        from methods import top100_ablation_adapter as AA
        started = time.perf_counter()
        a_dir = work / 'labels_A'
        train_started = time.perf_counter()
        train_res = AA.train_adapter_ablation(
            cfg, work, work, row_id=pid, policy=NEGATIVE_POLICY,
            sample_seed=SAMPLE_SEED, model_seed=model_seed, fold=f,
            device=device, resume=bool(resume), domains=all_domains,
            a_label_dir=a_dir)
        train_seconds = time.perf_counter() - train_started
        score_started = time.perf_counter()
        score_res = AA.score_adapter_ablation(
            cfg_pool, work, work, row_id=pid, policy=NEGATIVE_POLICY,
            sample_seed=SAMPLE_SEED, model_seed=model_seed, fold=f,
            domains=all_domains, device=device, resume=bool(resume))
        score_seconds = time.perf_counter() - score_started
        files: list[Path] = []
        per_domain = {}
        for d in all_domains:
            npz_p = work / 'scores' / pid / 'adapter_t' / f'fold{f}' / f'{d}.npz'
            meta_p = npz_p.with_suffix('.meta.json')
            if not npz_p.is_file() or not meta_p.is_file():
                raise RuntimeError(f'{d}: adapter score 未写出产物')
            sm = J.read_json(meta_p)
            if int(sm.get('truncated_pairs', 0) or 0) != 0:
                raise ProtocolError(f'{d}: adapter 打分出现截断')
            if not sm.get('complete', False):
                raise ProtocolError(f'{d}: adapter 打分未完成')
            with np.load(npz_p, allow_pickle=False) as z:
                for key in ('doc_ids', 'base_index', 'raw_score', 'fold'):
                    if key not in z.files:
                        raise ProtocolError(f'{npz_p}: 缺少数组 {key}')
                raw = np.asarray(z['raw_score'], dtype=np.float64)
                if raw.ndim != 2 or raw.shape[1] != BASE_DEPTH or not np.isfinite(raw).all():
                    raise ProtocolError(f'{npz_p}: raw_score 形状/数值错误')
            files.extend([npz_p, meta_p])
            per_domain[d] = {
                'rows': int(raw.shape[0]),
                'npz_sha256': J.sha256_file(npz_p),
                'meta_sha256': J.sha256_file(meta_p),
                'counts': sm.get('counts'),
                'seconds': sm.get('seconds'),
            }
        adapter_dir = work / 'models' / pid / f'fold{f}'
        for name in ('meta.json', 'training_log.json', 'samples_manifest.json'):
            p = adapter_dir / name
            if p.is_file():
                files.append(p)
        # fold 级别 summary 仅存轻量字段
        train_sum = _summarize_adapter_train(train_res)
        if isinstance(score_res, Mapping):
            score_sum = {k: score_res.get(k) for k in (
                'action', 'fold', 'row_id', 'policy', 'sample_seed', 'model_seed',
                'adapter_sha256')}
        else:
            score_sum = {}
        meta = _write_stage_meta(meta_path, signature, root_p, files, {
            'stage': 'adapter', 'pool_id': pid, 'fold': f,
            'domains': all_domains,
            'device': device,
            'train_summary': train_sum,
            'score_summary': score_sum,
            'score_domains': per_domain,
            'train_seconds': train_seconds,
            'score_seconds': score_seconds,
            'seconds': time.perf_counter() - started,
            'peak_gpu_gb': train_res.get('peak_gpu_gb'),
            'config_canonical_sha256': cfg_audit['canonical_sha256'],
            'pool_config_canonical_sha256': cfg_pool_audit['canonical_sha256'],
            'source_root_for_adapter_baseline': str(work.resolve()),
        })
        return {'status': 'ok', 'signature': signature, 'meta_path': str(meta_path),
                'files': meta['files'], 'seconds': meta['seconds'],
                'train_seconds': train_seconds, 'score_seconds': score_seconds,
                'fold': f}

    try:
        out = _run_stage_items(root_p, cfg, pid, 'adapter', target_folds, run_fold,
                               kind='folds')
    finally:
        pass
    # 五折齐全后合并 adapter_t
    all_fold_files = all(
        (work / 'scores' / pid / 'adapter_t' / f'fold{f}' / f'{d}.npz').is_file()
        for f in range(n_folds) for d in all_domains)
    if all_fold_files:
        from methods import top100_ablation_adapter as AA
        merge_res = AA.merge_adapter_scores_ablation(work, cfg_pool, pid,
                                                     domains=all_domains)
        merged_summary = {}
        for d in all_domains:
            mnpz = work / 'scores' / pid / 'adapter_t' / f'{d}.npz'
            mmeta = mnpz.with_suffix('.meta.json')
            if not mnpz.is_file() or not mmeta.is_file():
                raise RuntimeError(f'{d}: adapter 合并产物缺失')
            with np.load(mnpz, allow_pickle=False) as z:
                for key in ('topics', 'doc_ids', 'base_index', 'raw_score'):
                    if key not in z.files:
                        raise ProtocolError(f'{mnpz}: 缺少数组 {key}')
                raw = np.asarray(z['raw_score'], dtype=np.float64)
                if raw.ndim != 2 or raw.shape[1] != BASE_DEPTH or not np.isfinite(raw).all():
                    raise ProtocolError(f'{mnpz}: raw_score 形状/数值错误')
            merged_summary[d] = {
                'npz': str(mnpz), 'meta': str(mmeta),
                'npz_sha256': J.sha256_file(mnpz),
                'meta_sha256': J.sha256_file(mmeta),
                'rows': int(raw.shape[0]),
            }
        J.atomic_json(work / 'stages' / 'adapter' / 'merged.json', {
            'schema': 'top100-ablation-full-adapter-merged-v1',
            'pool_id': pid, 'updated_utc': utc_now(),
            'domains': merged_summary,
            'merge_status': merge_res.get('action') if isinstance(merge_res, Mapping) else None,
        })
        status = _read_status(work, pid)
        status.setdefault('stages', {}).setdefault('adapter', {})['merged'] = merged_summary
        _write_status(work, pid, status)
    return out


# --------------------------------------------------------------------------- stage: compose P OOF / mapping

def _align_by_topics(stored_topics: Any, expected_topics: Sequence[str], name: str) -> np.ndarray:
    stored = [str(t) for t in np.asarray(stored_topics).tolist()]
    exp = [str(t) for t in expected_topics]
    if len(stored) != len(exp) or len(set(stored)) != len(stored) or set(stored) != set(exp):
        raise ProtocolError(f'{name}: topics 与工作区查询不一致')
    if stored == exp:
        return np.arange(len(exp), dtype=np.int64)
    idx = {t: i for i, t in enumerate(stored)}
    return np.asarray([idx[t] for t in exp], dtype=np.int64)


def _load_adapter_merged_for_compose(work: Path, pid: str, domain: str,
                                     expected_topics: Sequence[str],
                                     expected_base_index: np.ndarray,
                                     expected_doc_ids: np.ndarray) -> dict:
    base = work / 'scores' / pid / 'adapter_t'
    npz_p = base / f'{domain}.npz'
    meta_p = npz_p.with_suffix('.meta.json')
    if not npz_p.is_file() or not meta_p.is_file():
        raise MissingDependencyError(f'缺少合并 adapter_t: {npz_p}')
    meta = J.read_json(meta_p)
    if meta.get('npz_sha256') not in (None, J.sha256_file(npz_p)):
        raise ProtocolError(f'{meta_p}: npz 哈希与 meta 不一致')
    with np.load(npz_p, allow_pickle=False) as z:
        for key in ('topics', 'doc_ids', 'base_index', 'raw_score'):
            if key not in z.files:
                raise ProtocolError(f'{npz_p}: 缺少数组 {key}')
        topics = [str(x) for x in np.asarray(z['topics']).tolist()]
        doc_ids = np.asarray(z['doc_ids'], dtype=str)
        base_index = np.asarray(z['base_index'], dtype=np.int64)
        raw = np.asarray(z['raw_score'], dtype=np.float32)
    order = _align_by_topics(topics, expected_topics, str(npz_p))
    doc_ids = doc_ids[order]
    base_index = base_index[order]
    raw = raw[order]
    if base_index.shape != expected_base_index.shape or not np.array_equal(base_index, expected_base_index):
        raise ProtocolError(f'{npz_p}: base_index 与新池 x 百篇映射不一致')
    if doc_ids.shape != expected_doc_ids.shape or not np.array_equal(doc_ids.astype(str), expected_doc_ids.astype(str)):
        raise ProtocolError(f'{npz_p}: doc_ids 与新池 x 百篇不一致')
    if raw.shape != expected_base_index.shape or not np.isfinite(raw.astype(np.float64)).all():
        raise ProtocolError(f'{npz_p}: raw_score 形状/数值错误 {raw.shape}')
    return {'t': raw.astype(np.float32), 'path': str(npz_p), 'meta_path': str(meta_p),
            'sha256': J.sha256_file(npz_p), 'meta_sha256': J.sha256_file(meta_p),
            'meta': meta}


def _load_view_for_compose(work: Path, view_key: str, domain: str,
                           expected_topics: Sequence[str],
                           expected_base_index: np.ndarray,
                           expected_doc_ids: np.ndarray) -> dict:
    view_id = VIEW_KEY_TO_ID[view_key]
    npz_p = work / 'views' / 'train' / view_id / f'{domain}.npz'
    meta_p = npz_p.with_suffix('.meta.json')
    if not npz_p.is_file() or not meta_p.is_file():
        raise MissingDependencyError(f'缺少视角产物 {view_id}/{domain}: {npz_p}')
    meta = J.read_json(meta_p)
    if int(meta.get('truncated_pairs', 0) or 0) != 0:
        raise ProtocolError(f'{npz_p}: 视角存在截断')
    with np.load(npz_p, allow_pickle=False) as z:
        for key in ('topics', 'raw_score', 'base_index', 'doc_ids'):
            if key not in z.files:
                raise ProtocolError(f'{npz_p}: 缺少数组 {key}')
        topics = [str(x) for x in np.asarray(z['topics']).tolist()]
        raw = np.asarray(z['raw_score'], dtype=np.float32)
        bi = np.asarray(z['base_index'], dtype=np.int64)
        docs = np.asarray(z['doc_ids'], dtype=str)
    order = _align_by_topics(topics, expected_topics, str(npz_p))
    raw = raw[order]
    bi = bi[order]
    docs = docs[order]
    exp_bi30 = expected_base_index[:, :VIEW_DEPTH]
    exp_docs30 = expected_doc_ids[:, :VIEW_DEPTH]
    if bi.shape != exp_bi30.shape or not np.array_equal(bi, exp_bi30):
        raise ProtocolError(f'{npz_p}: base_index 前 30 与新百篇不一致')
    if docs.shape != exp_docs30.shape or not np.array_equal(docs.astype(str), exp_docs30.astype(str)):
        raise ProtocolError(f'{npz_p}: doc_ids 前 30 与新百篇不一致')
    if raw.shape != exp_bi30.shape or not np.isfinite(raw.astype(np.float64)).all():
        raise ProtocolError(f'{npz_p}: raw_score 形状/数值错误 {raw.shape}')
    return {'score': raw.astype(np.float32), 'path': str(npz_p), 'meta_path': str(meta_p),
            'sha256': J.sha256_file(npz_p), 'meta_sha256': J.sha256_file(meta_p),
            'meta': meta}


def _write_final_oof_domain(root: Path, cfg: Mapping[str, Any], row: Mapping[str, Any],
                            pid: str, domain: str, *, topics: Sequence[str],
                            conversation: Sequence[str], turn: Sequence[int],
                            fold: Sequence[int], base_index: Any, doc_ids: Any,
                            base_score: Any, final_score: Any, order_local: Any,
                            params: Mapping[str, Any], counts: Mapping[str, Any],
                            query_hash: str, candidate_hash: str,
                            source_meta: Mapping[str, Any]) -> dict:
    topics_list = _validate_topic_list(topics)
    N = len(topics_list)
    if len(conversation) != N or len(turn) != N or len(fold) != N:
        raise ProtocolError(f'{domain}: OOF 列长度不一致')
    bi = np.asarray(base_index, dtype=np.int64)
    docs = np.asarray(doc_ids, dtype=str)
    x = np.asarray(base_score, dtype=np.float32)
    fs = np.asarray(final_score, dtype=np.float32)
    ol = np.asarray(order_local, dtype=np.int64)
    shape = (N, BASE_DEPTH)
    for name, arr in (('base_index', bi), ('doc_ids', docs), ('base_score', x),
                      ('final_score', fs), ('order_local', ol)):
        if arr.shape != shape:
            raise ProtocolError(f'{domain}: {name} 形状 {arr.shape} != {shape}')
    if not np.isfinite(x.astype(np.float64)).all() or not np.isfinite(fs.astype(np.float64)).all():
        raise ProtocolError(f'{domain}: base_score/final_score 含非有限值')
    arange = np.arange(BASE_DEPTH, dtype=np.int64)
    final_docs_by_topic: dict[str, list[str]] = {}
    for i in range(N):
        if doc_ids[i].shape[0] != BASE_DEPTH:
            raise ProtocolError(f'{domain}/{topics_list[i]}: doc_ids 列数错误')
        if any(not d for d in docs[i].tolist()) or len(set(docs[i].tolist())) != BASE_DEPTH:
            raise ProtocolError(f'{domain}/{topics_list[i]}: 最终百篇含空/重复')
        if bi[i].min() < 0 or bi[i].max() >= POOL_SIZE or len(set(bi[i].tolist())) != BASE_DEPTH:
            raise ProtocolError(f'{domain}/{topics_list[i]}: base_index 非法')
        if not np.array_equal(np.sort(ol[i]), arange):
            raise ProtocolError(f'{domain}/{topics_list[i]}: order_local 不是 0..99 排列')
        if (ol[i] < 0).any() or (ol[i] >= BASE_DEPTH).any():
            raise ProtocolError(f'{domain}/{topics_list[i]}: order_local 越界')
        saved = fs[i, ol[i]].astype(np.float64)
        if saved.size > 1 and np.any(np.diff(saved) > 1e-12):
            raise ProtocolError(f'{domain}/{topics_list[i]}: order_local 未按 final_score 降序')
        # base_score 沿基线位置非递增（稳定排序结果）
        if np.any(np.diff(x[i].astype(np.float64)) > 1e-6):
            raise ProtocolError(f'{domain}/{topics_list[i]}: base_score 非降序')
        final_docs_by_topic[topics_list[i]] = [str(docs[i, int(k)]) for k in ol[i].tolist()]
        if len(set(final_docs_by_topic[topics_list[i]])) != BASE_DEPTH:
            raise ProtocolError(f'{domain}/{topics_list[i]}: 最终百篇重复')
    order_pool = np.take_along_axis(bi, ol, axis=1).astype(np.int64)
    base_order_local = np.tile(arange, (N, 1)).astype(np.int64)
    movable_depth = np.full(N, BASE_DEPTH, dtype=np.int32)
    out_dir = root / 'oof' / pid
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f'{domain}.npz'
    trec_path = out_dir / f'{domain}.trec'
    meta_path = out_dir / f'{domain}.meta.json'
    J.atomic_npz(
        npz_path,
        topics=np.asarray(topics_list, dtype=str),
        conversation=np.asarray([str(c) for c in conversation], dtype=str),
        turn=np.asarray([int(t) for t in turn], dtype=np.int64),
        fold=np.asarray([int(f) for f in fold], dtype=np.int32),
        base_index=bi,
        doc_ids=docs.astype(str),
        base_score=x.astype(np.float32),
        final_score=fs.astype(np.float32),
        order_local=ol,
        order_pool=order_pool,
        movable_depth=movable_depth,
        base_order_local=base_order_local,
    )
    lines: list[str] = []
    for i, topic in enumerate(topics_list):
        docs_i = final_docs_by_topic[topic]
        for rank, doc in enumerate(docs_i, 1):
            lines.append(f'{topic} Q0 {doc} {rank} {101 - rank} {pid}')
    data = ('\n'.join(lines) + '\n').encode('utf-8')
    J.atomic_write_bytes(trec_path, data)
    baseline_payload = {
        'schema': 'top100-baseline-v1', 'split': 'train', 'domain': domain,
        'topics': topics_list, 'base_index': bi.tolist(), 'doc_ids': docs.tolist(),
    }
    baseline_hash = J.fingerprint(baseline_payload)
    doc_ids_sha = J.fingerprint([[t, [str(x) for x in docs[i].tolist()]]
                                 for i, t in enumerate(topics_list)])
    config_hashes = _config_hashes(cfg)
    meta = {
        'schema': SCHEMA_OOF_DOMAIN,
        'row_id': pid, 'method_id': pid, 'domain': domain, 'split': 'train',
        'priority': row.get('priority'), 'group': row.get('group'),
        'compute': row.get('compute'), 'pool': row.get('pool'),
        'pool_source': params.get('pool_source'),
        'turn_count': int(N), 'turns': int(N),
        'top100_records': int(N * BASE_DEPTH),
        'pool_size': POOL_SIZE,
        'movable_depth': BASE_DEPTH,
        'movable_depth_values': [BASE_DEPTH],
        'order_mode': 'full',
        'counts': dict(counts),
        'params': dict(params),
        'row_signature': C.row_signature(cfg, row),
        'config_raw_sha256': config_hashes['raw_sha256'],
        'config_canonical_sha256': config_hashes['canonical_sha256'],
        'code_sha': _git_sha(),
        'query_hash': str(query_hash),
        'candidate_hash': str(candidate_hash),
        'baseline_hash': baseline_hash,
        'doc_ids_sha256': doc_ids_sha,
        'npz_sha256': J.sha256_file(npz_path),
        'trec_sha256': J.sha256_file(trec_path),
        'source_meta': dict(source_meta),
        'created_utc': utc_now(),
    }
    J.atomic_json(meta_path, meta)
    return {'npz': npz_path, 'trec': trec_path, 'meta': meta_path,
            'meta_obj': meta, 'npz_sha256': meta['npz_sha256'],
            'trec_sha256': meta['trec_sha256'], 'meta_sha256': J.sha256_file(meta_path)}


def _compose_domain(work: Path, root: Path, cfg: Mapping[str, Any], pid: str,
                    row: Mapping[str, Any], params: Mapping[str, Any],
                    domain: str) -> dict:
    queries = _load_workspace_queries(work, domain, cfg)
    topics = [str(q['topic']) for q in queries]
    cand = _load_workspace_candidates(work, domain, cfg)
    if cand['topics'] != topics:
        raise ProtocolError(f'{domain}: 工作区候选 topic 顺序与查询表不一致')
    fold_info = J.load_folds(work)
    assignment = J.fold_assignment(fold_info, domain)
    missing_conv = [str(q['conversation']) for q in queries
                    if str(q['conversation']) not in assignment]
    if missing_conv:
        raise ProtocolError(f'{domain}: 折分缺少对话 {missing_conv[:3]}')
    fold_arr = np.asarray([int(assignment[str(q['conversation'])]) for q in queries],
                          dtype=np.int32)
    conversation = [str(q['conversation']) for q in queries]
    turn = [int(q['turn']) for q in queries]
    oof = _load_pool_oof(work, domain, cfg)
    if oof['topics'] != topics:
        raise ProtocolError(f'{domain}: pool OOF topics 与工作区查询表不一致')
    if not np.array_equal(oof['fold'].astype(np.int32), fold_arr):
        raise ProtocolError(f'{domain}: pool OOF fold 与折分不一致')
    x150 = oof['x150']
    g150 = oof['g150']
    ddir = domain_dir(work, domain)
    lo_path = ddir / 'features_lighton.npz'
    lo_meta_p = ddir / 'features_lighton.meta.json'
    if not lo_path.is_file() or not lo_meta_p.is_file():
        raise MissingDependencyError(f'{domain}: 缺少 features_lighton')
    lometa = J.read_json(lo_meta_p)
    if lometa.get('query_hash') != cand['query_hash'] or \
            lometa.get('candidate_hash') != cand['candidate_hash']:
        raise ProtocolError(f'{domain}: features_lighton meta 哈希不一致')
    with np.load(lo_path, allow_pickle=False) as z:
        if 'raw_diff' not in z.files:
            raise ProtocolError(f'{lo_path}: 缺少 raw_diff')
        p150 = np.asarray(z['raw_diff'], dtype=np.float32)
    if p150.shape != (len(topics), POOL_SIZE) or not np.isfinite(p150.astype(np.float64)).all():
        raise ProtocolError(f'{domain}: raw_diff 形状/数值错误')
    sel = select_new_baseline_from_x(x150, g150, p150, cand['docs150'])
    I = sel['base_index']
    x = sel['x']
    g = sel['g']
    p = sel['p']
    new_doc_ids = sel['doc_ids']
    adapter = _load_adapter_merged_for_compose(
        work, pid, domain, topics, I, new_doc_ids)
    t = adapter['t']
    views: dict[str, np.ndarray] = {}
    view_sources: dict[str, dict] = {}
    for key in VIEW_KEYS:
        v = _load_view_for_compose(work, key, domain, topics, I, new_doc_ids)
        views[key] = v['score']
        view_sources[key] = {'path': v['path'], 'meta_path': v['meta_path'],
                             'sha256': v['sha256'], 'meta_sha256': v['meta_sha256']}
    from policy import top100_ablation as F
    arrays = {'x': x, 'g': g, 'p': p, 't': t, 'views': views}
    composed = F.compose_condition(cfg, row, arrays, params=params)
    ol = np.asarray(composed['order_local'], dtype=np.int64)
    fs = np.asarray(composed['final_score'], dtype=np.float32)
    if ol.shape != (len(topics), BASE_DEPTH) or fs.shape != (len(topics), BASE_DEPTH):
        raise ProtocolError(f'{domain}: compose 输出形状错误 {ol.shape}/{fs.shape}')
    if not np.isfinite(fs.astype(np.float64)).all():
        raise ProtocolError(f'{domain}: compose final_score 非有限')
    comp = composed.get('components') or {}
    for key in ('B', 'D', 'T', 'E', 'J64'):
        if key not in comp or np.asarray(comp[key]).shape != (len(topics), BASE_DEPTH):
            raise ProtocolError(f'{domain}: compose 缺少分量 {key}')
    direct_B = np.asarray(comp['B'], dtype=np.float64)
    direct_order = np.argsort(-direct_B, axis=1, kind='stable').astype(np.int64)
    diag_dir = work / 'diagnostics'
    diag_dir.mkdir(parents=True, exist_ok=True)
    diag_path = diag_dir / f'{domain}.npz'
    J.atomic_npz(
        diag_path,
        topics=np.asarray(topics, dtype=str),
        x=x, g=g, p=p, t=t,
        views_U=views['U'], views_C=views['C'], views_A=views['A'], views_Q=views['Q'],
        B=np.asarray(comp['B'], dtype=np.float32),
        D=np.asarray(comp['D'], dtype=np.float32),
        T=np.asarray(comp['T'], dtype=np.float32),
        E=np.asarray(comp['E'], dtype=np.float32),
        J64=np.asarray(comp['J64'], dtype=np.float64),
        final_score=fs,
        order_local=ol,
        direct_fusion_B=np.asarray(comp['B'], dtype=np.float32),
        direct_fusion_order_local=direct_order,
        base_index=I,
        doc_ids=new_doc_ids,
    )
    diag_meta_p = diag_path.with_suffix('.meta.json')
    J.atomic_json(diag_meta_p, {
        'schema': 'top100-ablation-full-compose-diagnostics-v1',
        'domain': domain, 'pool_id': pid,
        'formula': 'B + 0.50*(D-B) + 0.20*T + 0.15*E',
        'params': dict(params),
        'direct_fusion_definition': 'A000: stable sort by B=Z100(x); direct_fusion_B',
        'npz_sha256': J.sha256_file(diag_path),
        'created_utc': utc_now(),
    })
    # mapping: old150 -> new150 -> new100
    pool_map_p = work / 'mapping' / 'pool' / f'{domain}.npz'
    if not pool_map_p.is_file():
        raise MissingDependencyError(f'缺少 prepare 池映射: {pool_map_p}')
    with np.load(pool_map_p, allow_pickle=False) as z:
        old_docs = np.asarray(z['old_doc_ids'], dtype=str)
        pool_docs_map = np.asarray(z['new_doc_ids'], dtype=str)
        old_to_new_saved = np.asarray(z['old_to_new'], dtype=np.int32)
    if pool_docs_map.shape != cand['docs150'].shape or not np.array_equal(pool_docs_map, cand['docs150']):
        raise ProtocolError(f'{domain}: pool 映射的 new_doc_ids 与当前候选池不一致')
    map_recalc = map_old_to_new_pool(topics, old_docs, cand['docs150'], allow_missing=True)['old_to_new']
    if not np.array_equal(old_to_new_saved, map_recalc):
        raise ProtocolError(f'{domain}: 已存 old_to_new 映射与当前池重算不一致')
    pool_pos_to_base = np.full((len(topics), POOL_SIZE), -1, dtype=np.int32)
    rows_idx = np.arange(len(topics), dtype=np.int64)[:, None]
    pool_pos_to_base[rows_idx, I] = np.arange(BASE_DEPTH, dtype=np.int32)[None, :]
    old_to_new100 = np.full_like(old_to_new_saved, -1)
    mask_valid = old_to_new_saved >= 0
    mapped = np.where(mask_valid, pool_pos_to_base[rows_idx, np.where(mask_valid, old_to_new_saved, 0)], -1)
    old_to_new100[mask_valid] = mapped[mask_valid]
    map_path = work / 'mapping' / f'{domain}.npz'
    J.atomic_npz(
        map_path,
        topics=np.asarray(topics, dtype=str),
        fold=fold_arr,
        old_doc_ids=old_docs.astype(str),
        pool_doc_ids=cand['docs150'].astype(str),
        base_index=I.astype(np.int64),
        new_base_index=I.astype(np.int64),
        doc_ids=new_doc_ids.astype(str),
        new_doc_ids=new_doc_ids.astype(str),
        base_score=x.astype(np.float32),
        old_to_new_pos=old_to_new_saved.astype(np.int32),
        old_to_new150_pos=old_to_new_saved.astype(np.int32),
        old_to_new100_pos=old_to_new100.astype(np.int32),
        new_to_old150_pos=np.asarray(
            map_old_to_new_pool(topics, old_docs, cand['docs150'], allow_missing=True)['new_to_old'],
            dtype=np.int32),
        query_hash=np.asarray(cand['query_hash']),
        candidate_hash=np.asarray(cand['candidate_hash']),
        pool_source=np.asarray(str(params['pool_source'])),
    )
    map_meta = {
        'schema': SCHEMA_MAPPING,
        'row_id': pid, 'pool_id': pid, 'domain': domain,
        'pool_source': params['pool_source'],
        'query_hash': cand['query_hash'],
        'candidate_hash': cand['candidate_hash'],
        'topics_hash': J.fingerprint(topics),
        'old150_to_new150_rule': 'by original doc_id; missing=-1',
        'old150_to_new100_rule': 'by original doc_id against new x stable top100; missing=-1',
        'old_overlap_new150': int((old_to_new_saved >= 0).sum()),
        'old_overlap_new100': int((old_to_new100 >= 0).sum()),
        'npz_sha256': J.sha256_file(map_path),
        'created_utc': utc_now(),
    }
    map_meta_path = map_path.with_suffix('.meta.json')
    J.atomic_json(map_meta_path, map_meta)
    # shared rebuild pool for independent evaluation
    rb_dir = root / 'shared' / 'rebuild' / pid / domain
    rb_dir.mkdir(parents=True, exist_ok=True)
    rb_rows: list[dict] = []
    for i, topic in enumerate(topics):
        for j, item in enumerate(cand['rows_by_topic'][topic]):
            row_out = dict(item)
            row_out['merged_rank'] = int(j + 1)
            row_out['doc_id'] = str(cand['docs150'][i, j])
            row_out['pool_source'] = params['pool_source']
            rb_rows.append(row_out)
    rb_jsonl = rb_dir / 'candidates.jsonl'
    J.atomic_jsonl(rb_jsonl, rb_rows)
    rb_pool = rb_dir / 'pool.npz'
    J.atomic_npz(rb_pool, topics=np.asarray(topics, dtype=str),
                 doc_ids=cand['docs150'].astype(str),
                 pool_source=np.asarray(str(params['pool_source'])),
                 candidate_hash=np.asarray(cand['candidate_hash']),
                 query_hash=np.asarray(cand['query_hash']))
    rb_meta = {
        'schema': SCHEMA_POOL_META,
        'row_id': pid, 'domain': domain, 'split': 'train',
        'pool_source': params['pool_source'],
        'pool_size': POOL_SIZE,
        'query_hash': cand['query_hash'],
        'candidate_hash': cand['candidate_hash'],
        'supplement_source_label': POOL_SPECS[pid]['supplement_label'],
        'candidates_path': str(rb_jsonl),
        'pool_path': str(rb_pool),
        'candidates_sha256': J.sha256_file(rb_jsonl),
        'pool_sha256': J.sha256_file(rb_pool),
        'created_utc': utc_now(),
    }
    rb_meta_p = rb_dir / 'pool.meta.json'
    J.atomic_json(rb_meta_p, rb_meta)
    source_meta = {
        'pool_id': pid, 'pool_condition': POOL_SPECS[pid]['r_condition'],
        'pool_source': params['pool_source'],
        'rebuild_pool': {
            'candidates_jsonl': str(rb_jsonl.relative_to(root)),
            'candidates_sha256': rb_meta['candidates_sha256'],
            'pool_npz': str(rb_pool.relative_to(root)),
            'pool_sha256': rb_meta['pool_sha256'],
            'meta': str(rb_meta_p.relative_to(root)),
            'candidate_hash': cand['candidate_hash'],
            'query_hash': cand['query_hash'],
        },
        'mapping': {
            'path': str(map_path.relative_to(root)),
            'sha256': map_meta['npz_sha256'],
            'meta': str(map_meta_path.relative_to(root)),
            'old_overlap_new100': map_meta['old_overlap_new100'],
        },
        'diagnostics': {
            'path': str(diag_path.relative_to(root)),
            'sha256': J.sha256_file(diag_path),
            'meta': str(diag_meta_p.relative_to(root)),
            'direct_fusion_order_local': 'stable argsort(-B) diagnostic',
        },
        'train_oof': {'path': str(oof['path'].relative_to(root)),
                      'sha256': oof['sha256'],
                      'meta_sha256': oof['meta_sha256']},
        'adapter_t': {'path': str(Path(adapter['path']).relative_to(root)),
                      'sha256': adapter['sha256'],
                      'meta_sha256': adapter['meta_sha256']},
        'views': view_sources,
        'features_lighton_sha256': J.sha256_file(lo_path),
        'new_base_index_rule': 'float64 stable argsort(-x150) top100',
        'pool_builder_note': 'rebuilt 150 ordered candidates; no old locked prefix',
    }
    written = _write_final_oof_domain(
        root, cfg, row, pid, domain,
        topics=topics, conversation=conversation, turn=turn, fold=fold_arr,
        base_index=I, doc_ids=new_doc_ids, base_score=x, final_score=fs,
        order_local=ol, params=params, counts=composed.get('counts') or {},
        query_hash=cand['query_hash'], candidate_hash=cand['candidate_hash'],
        source_meta=source_meta)
    files = [diag_path, diag_meta_p, map_path, map_meta_path,
             rb_jsonl, rb_pool, rb_meta_p,
             written['npz'], written['trec'], written['meta']]
    return {
        'files': files,
        'written': written,
        'mapping_path': str(map_path),
        'rebuild_pool_path': str(rb_jsonl),
        'diagnostics_path': str(diag_path),
        'turns': len(topics),
        'fold_coverage': {str(f): int((fold_arr == f).sum()) for f in range(int(fold_info.get('n_folds', 5)))},
        'old_overlap_new100': map_meta['old_overlap_new100'],
        'params': dict(params),
        'counts': dict(composed.get('counts') or {}),
    }


def _load_and_validate_oof_domain(root: Path, cfg: Mapping[str, Any], row: Mapping[str, Any],
                                  pid: str, domain: str) -> dict:
    rid = pid
    npz_p = root / 'oof' / rid / f'{domain}.npz'
    trec_p = root / 'oof' / rid / f'{domain}.trec'
    meta_p = root / 'oof' / rid / f'{domain}.meta.json'
    for p in (npz_p, trec_p, meta_p):
        if not p.is_file():
            raise MissingDependencyError(f'缺少 OOF 产物: {p}')
    meta = J.read_json(meta_p)
    if meta.get('schema') != SCHEMA_OOF_DOMAIN:
        raise ProtocolError(f'{meta_p}: schema 错误')
    if meta.get('row_id') != rid or meta.get('domain') != domain:
        raise ProtocolError(f'{meta_p}: row_id/domain 错误')
    if meta.get('row_signature') != C.row_signature(cfg, row):
        raise ProtocolError(f'{meta_p}: row_signature 与当前配置不一致')
    if meta.get('npz_sha256') != J.sha256_file(npz_p):
        raise ProtocolError(f'{meta_p}: npz 哈希不一致')
    if meta.get('trec_sha256') != J.sha256_file(trec_p):
        raise ProtocolError(f'{meta_p}: trec 哈希不一致')
    with np.load(npz_p, allow_pickle=False) as z:
        required = ('topics', 'conversation', 'turn', 'fold', 'base_index',
                    'doc_ids', 'base_score', 'final_score', 'order_local',
                    'order_pool', 'movable_depth', 'base_order_local')
        for key in required:
            if key not in z.files:
                raise ProtocolError(f'{npz_p}: 缺少数组 {key}')
        topics = [str(x) for x in np.asarray(z['topics']).tolist()]
        conv = [str(x) for x in np.asarray(z['conversation']).tolist()]
        turn = np.asarray(z['turn'], dtype=np.int64)
        fold = np.asarray(z['fold'], dtype=np.int64)
        doc_ids = np.asarray(z['doc_ids'], dtype=str)
        fs = np.asarray(z['final_score'], dtype=np.float32)
        ol = np.asarray(z['order_local'], dtype=np.int64)
        md = np.asarray(z['movable_depth'])
    n = len(topics)
    if n == 0 or len(set(topics)) != n:
        raise ProtocolError(f'{npz_p}: topics 为空/重复')
    if len(conv) != n or turn.shape != (n,) or fold.shape != (n,):
        raise ProtocolError(f'{npz_p}: 主键列长度错误')
    if doc_ids.shape != (n, BASE_DEPTH) or fs.shape != (n, BASE_DEPTH) or ol.shape != (n, BASE_DEPTH):
        raise ProtocolError(f'{npz_p}: 数组形状错误')
    if md.ndim != 1 or md.shape != (n,) or np.any(md.astype(np.int64) != BASE_DEPTH):
        raise ProtocolError(f'{npz_p}: movable_depth 错误 {md.shape}')
    for i in range(n):
        if len(set(doc_ids[i].tolist())) != BASE_DEPTH:
            raise ProtocolError(f'{npz_p}/{topics[i]}: 最终文档重复')
        if not np.array_equal(np.sort(ol[i]), np.arange(BASE_DEPTH, dtype=np.int64)):
            raise ProtocolError(f'{npz_p}/{topics[i]}: order_local 非排列')
    trec_lines = trec_p.read_text(encoding='utf-8').splitlines()
    nonempty = [ln for ln in trec_lines if ln.strip()]
    if len(nonempty) != n * BASE_DEPTH:
        raise ProtocolError(f'{trec_p}: TREC 行数 {len(nonempty)} != {n * BASE_DEPTH}')
    by_topic: dict[str, list[tuple[int, str]]] = {}
    for lineno, line in enumerate(nonempty, 1):
        parts = line.split()
        if len(parts) != 6 or parts[1] != 'Q0':
            raise ProtocolError(f'{trec_p}:{lineno}: 行格式错误')
        topic, _q0, doc, rank_s, score_s, _tag = parts
        rank = int(rank_s)
        if abs(float(score_s) - float(101 - rank)) > 1e-12 or not (1 <= rank <= BASE_DEPTH):
            raise ProtocolError(f'{trec_p}:{lineno}: 名次/分数错误')
        by_topic.setdefault(topic, []).append((rank, doc))
    if set(by_topic) != set(topics):
        raise ProtocolError(f'{trec_p}: topic 集合不一致')
    for i, topic in enumerate(topics):
        entries = sorted(by_topic[topic])
        if [r for r, _ in entries] != list(range(1, BASE_DEPTH + 1)):
            raise ProtocolError(f'{trec_p}/{topic}: 名次不连续')
        exp = [str(doc_ids[i, int(k)]) for k in ol[i].tolist()]
        if [d for _, d in entries] != exp:
            raise ProtocolError(f'{trec_p}/{topic}: 与 NPZ 最终顺序不一致')
    return {'topics': topics, 'conversation': conv, 'turn': turn, 'fold': fold,
            'rows': n, 'path': str(npz_p), 'meta_path': str(meta_p),
            'trec_path': str(trec_p), 'npz_sha256': J.sha256_file(npz_p),
            'trec_sha256': J.sha256_file(trec_p), 'meta_sha256': J.sha256_file(meta_p),
            'meta': meta}


def stage_compose(root: Path | str, cfg: Mapping[str, Any], pool_id: str = 'P-dense', *,
                  source_root: Path | str | None = None,
                  domains: Sequence[str] | None = None, fold: int | None = None,
                  device: str = 'cuda', resume: bool = False,
                  dry_run: bool = False) -> dict:
    pid = _normalize_pool_id(pool_id)
    row, params = _row_and_params(cfg, pid)
    _validate_canonical_pool_params(params, pid)
    if dry_run:
        return _stage_plan_dry('compose', root, cfg, pid, domains, fold)
    S = _source_root(cfg, source_root)
    root_p = Path(root).resolve()
    _guard_output_root(root_p, cfg, S)
    work = work_dir(root_p, pid)
    dom_list = _resolve_domains(cfg, domains)
    cfg_audit = _config_hashes(cfg)
    row_sig = C.row_signature(cfg, row)

    def run_domain(domain: str) -> dict:
        meta_path = stage_meta_path(work, 'compose', domain)
        cand = _load_workspace_candidates(work, domain, cfg)
        oof = _load_pool_oof(work, domain, cfg)
        lo_p = domain_dir(work, domain) / 'features_lighton.npz'
        lo_meta_p = domain_dir(work, domain) / 'features_lighton.meta.json'
        adapter_p = work / 'scores' / pid / 'adapter_t' / f'{domain}.npz'
        adapter_meta = adapter_p.with_suffix('.meta.json')
        for req in (lo_p, lo_meta_p, adapter_p, adapter_meta):
            if not req.is_file():
                raise MissingDependencyError(f'{domain}: 缺少 compose 依赖 {req}')
        n_folds_cfg = int((cfg.get('folds') or {}).get('n', 5))
        for f in range(n_folds_cfg):
            _require_stage_meta(work, 'train', f'fold{f}', root_p)
            _require_stage_meta(work, 'adapter', f'fold{f}', root_p)
        _require_stage_meta(work, 'views', domain, root_p)
        for view_id in VIEW_IDS:
            for vp in (work / 'views' / 'train' / view_id / f'{domain}.npz',
                       work / 'views' / 'train' / view_id / f'{domain}.meta.json'):
                if not vp.is_file():
                    raise MissingDependencyError(f'{domain}: 缺少视角产物 {vp}')
        signature = _stage_signature('compose', pid, domain, {
            'row_signature': row_sig, 'params': dict(params), 'config': cfg_audit,
            'candidate_hash': cand['candidate_hash'],
            'query_hash': cand['query_hash'],
            'oof_sha256': oof['sha256'], 'oof_meta_sha256': oof['meta_sha256'],
            'features_lighton_sha256': J.sha256_file(lo_p),
            'adapter_t_sha256': J.sha256_file(adapter_p),
            'views': [J.sha256_file(work / 'views' / 'train' / v / f'{domain}.npz')
                      for v in VIEW_IDS],
            'views_meta': [J.sha256_file(work / 'views' / 'train' / v / f'{domain}.meta.json')
                           for v in VIEW_IDS],
        })
        prior = _check_resume(meta_path, signature, root_p, resume=resume)
        if prior is not None:
            return {'status': 'resumed', 'signature': signature,
                    'meta_path': str(meta_path), 'files': prior.get('files')}
        started = time.perf_counter()
        res = _compose_domain(work, root_p, cfg, pid, row, params, domain)
        meta = _write_stage_meta(meta_path, signature, root_p, res['files'], {
            'stage': 'compose', 'pool_id': pid, 'domain': domain,
            'turns': res['turns'],
            'fold_coverage': res['fold_coverage'],
            'old_overlap_new100': res['old_overlap_new100'],
            'mapping_path': res['mapping_path'],
            'rebuild_pool_path': res['rebuild_pool_path'],
            'diagnostics_path': res['diagnostics_path'],
            'seconds': time.perf_counter() - started,
        })
        return {'status': 'ok', 'signature': signature, 'meta_path': str(meta_path),
                'files': meta['files'], 'seconds': meta['seconds'],
                'turns': res['turns'], 'mapping_path': res['mapping_path'],
                'rebuild_pool_path': res['rebuild_pool_path']}

    out = _run_stage_items(root_p, cfg, pid, 'compose', dom_list, run_domain)
    # 全配置域检查、最终 manifest、row_meta 与 status
    all_domains = [str(d) for d in cfg['domains']]
    domain_artifacts: dict[str, dict] = {}
    missing: list[str] = []
    total_turns = 0
    folds_seen: set[int] = set()
    for d in all_domains:
        try:
            val = _load_and_validate_oof_domain(root_p, cfg, row, pid, d)
            extra_req = [
                work / 'mapping' / f'{d}.npz',
                work / 'mapping' / f'{d}.meta.json',
                work / 'diagnostics' / f'{d}.npz',
                work / 'diagnostics' / f'{d}.meta.json',
                root_p / 'shared' / 'rebuild' / pid / d / 'candidates.jsonl',
                root_p / 'shared' / 'rebuild' / pid / d / 'pool.npz',
            ]
            miss_extra = [str(p) for p in extra_req if not p.is_file()]
            if miss_extra:
                raise MissingDependencyError(f'{d}: 缺少映射/诊断/重建池产物: {miss_extra[:3]}')
        except Exception as exc:  # noqa: BLE001
            missing.append(f'{d}: {exc!r}')
            continue
        domain_artifacts[d] = val
        total_turns += val['rows']
        folds_seen.update(int(x) for x in val['fold'].tolist())
    complete = (not missing and len(domain_artifacts) == len(all_domains))
    expected_turns = (cfg.get('ablation') or {}).get('turns')
    if complete and expected_turns is not None and int(expected_turns) != int(total_turns):
        raise ProtocolError(f'完整 OOF 总轮数 {total_turns} != 配置预期 {expected_turns}')
    if complete:
        n_folds = int((cfg.get('folds') or {}).get('n', 5))
        if folds_seen != set(range(n_folds)):
            raise ProtocolError(f'完整 OOF 折覆盖不完整: {sorted(folds_seen)}')
    art_records: dict[str, dict] = {}
    for d, val in domain_artifacts.items():
        mapping_p = work / 'mapping' / f'{d}.npz'
        mapping_meta = mapping_p.with_suffix('.meta.json')
        rb_dir = root_p / 'shared' / 'rebuild' / pid / d
        diag_p = work / 'diagnostics' / f'{d}.npz'
        diag_meta = diag_p.with_suffix('.meta.json')
        art_records[d] = {
            'turns': val['rows'],
            'folds': sorted(set(int(x) for x in val['fold'].tolist())),
            'oof_npz': {'path': str(Path(val['path']).relative_to(root_p)),
                        'sha256': val['npz_sha256'],
                        'bytes': Path(val['path']).stat().st_size},
            'oof_trec': {'path': str(Path(val['trec_path']).relative_to(root_p)),
                         'sha256': val['trec_sha256'],
                         'bytes': Path(val['trec_path']).stat().st_size},
            'oof_meta': {'path': str(Path(val['meta_path']).relative_to(root_p)),
                         'sha256': val['meta_sha256'],
                         'bytes': Path(val['meta_path']).stat().st_size},
            'mapping': ({
                'path': str(mapping_p.relative_to(root_p)),
                'meta': str(mapping_meta.relative_to(root_p)),
                'npz_sha256': J.sha256_file(mapping_p),
                'meta_sha256': J.sha256_file(mapping_meta),
            } if mapping_p.is_file() and mapping_meta.is_file() else None),
            'rebuild_pool': ({
                'candidates_jsonl': str((rb_dir / 'candidates.jsonl').relative_to(root_p)),
                'candidates_sha256': J.sha256_file(rb_dir / 'candidates.jsonl'),
                'pool_npz': str((rb_dir / 'pool.npz').relative_to(root_p)),
                'pool_sha256': J.sha256_file(rb_dir / 'pool.npz'),
                'meta': str((rb_dir / 'pool.meta.json').relative_to(root_p)),
            } if (rb_dir / 'candidates.jsonl').is_file() else None),
            'diagnostics': ({
                'path': str(diag_p.relative_to(root_p)),
                'sha256': J.sha256_file(diag_p),
                'meta': str(diag_meta.relative_to(root_p)),
            } if diag_p.is_file() and diag_meta.is_file() else None),
        }
    row_meta_path = root_p / 'oof' / pid / 'row_meta.json'
    if complete:
        row_meta = {
            'schema': SCHEMA_ROW_META,
            'row_id': pid, 'status': 'complete',
            'priority': row.get('priority'), 'group': row.get('group'),
            'compute': row.get('compute'), 'pool': row.get('pool'),
            'pool_source': params.get('pool_source'),
            'params': dict(params),
            'row_signature': row_sig,
            'compute_signature': J.fingerprint({
                'row_signature': row_sig, 'code_sha': _git_sha(),
                'pool_output': True}),
            'config_canonical_sha256': cfg_audit['canonical_sha256'],
            'config_raw_sha256': cfg_audit['raw_sha256'],
            'code_sha': _git_sha(),
            'domains_ok': all_domains,
            'domains_failed': {},
            'turns': int(total_turns),
            'rows': int(total_turns),
            'folds': sorted(folds_seen),
            'full_pipeline': True,
            'rebuild_pool_root': str((root_p / 'shared' / 'rebuild' / pid).relative_to(root_p)),
            'mapping_dir': str((work / 'mapping').relative_to(root_p)),
            'manifest_path': str(manifest_path(work).relative_to(root_p)),
            'updated_utc': utc_now(),
        }
        J.atomic_json(row_meta_path, row_meta)
        _write_task(root_p, f'predict__{pid}', row_meta)
    status = _read_status(work, pid)
    status['complete'] = bool(complete)
    status['domains_complete'] = sorted(domain_artifacts)
    status['missing_domains'] = missing
    status['total_turns'] = int(total_turns)
    status['folds_complete'] = sorted(folds_seen)
    status['row_meta_path'] = str(row_meta_path.relative_to(root_p)) if row_meta_path.is_file() else None
    _write_status(work, pid, status)
    manifest_extra = {
        'complete': bool(complete),
        'domains_complete': sorted(domain_artifacts),
        'missing_domains': missing,
        'total_turns': int(total_turns),
        'folds_complete': sorted(folds_seen),
        'row_meta_path': (str(row_meta_path.relative_to(root_p))
                          if row_meta_path.is_file() else None),
        'row_signature': row_sig,
        'params': dict(params),
        'artifacts': art_records,
        'costs': {
            'by_stage': {
                stage: {
                    'status': st.get('status'),
                    'seconds_sum': float(sum(
                        float(rec.get('seconds', 0.0) or 0.0)
                        for bucket in ('domains', 'folds')
                        for rec in (st.get(bucket) or {}).values()
                        if isinstance(rec, Mapping))),
                    'entries': len(st.get('domains') or {}) + len(st.get('folds') or {}),
                }
                for stage, st in (status.get('stages') or {}).items()
            }
        },
        'task_ledger_path': 'jobs/ledger.jsonl',
        'gpu_snapshot': _gpu_snapshot(),
    }
    manifest = _sync_manifest(work, cfg, pid, S, extra=manifest_extra)
    out['manifest_path'] = str(manifest_path(work))
    out['row_meta_path'] = str(row_meta_path) if row_meta_path.is_file() else None
    out['complete'] = bool(complete)
    out['domains_ok'] = sorted(domain_artifacts)
    out['missing_domains'] = missing
    out['total_turns'] = int(total_turns)
    _ledger(root_p, {'stage': 'full:compose', 'row_id': pid, 'status': 'ok',
                     'complete': bool(complete), 'domains': sorted(domain_artifacts),
                     'total_turns': int(total_turns)})
    return out


# --------------------------------------------------------------------------- 汇总与主流程入口

STAGE_FUNCS: dict[str, Callable[..., dict]] = {
    'plan': stage_plan,
    'prepare': stage_prepare,
    'bge': stage_bge,
    'features': stage_features,
    'features_lighton': stage_features_lighton,
    'history': stage_history,
    'prior': stage_prior,
    'labels': stage_labels,
    'train': stage_train,
    'views': stage_views,
    'adapter': stage_adapter,
    'compose': stage_compose,
}


def pool_rebuild_summary(root: Path | str, cfg: Mapping[str, Any],
                         id: str | None = None, **kwargs: Any) -> dict:
    """返回 P 行的重建状态/路径/哈希摘要（供主流程与报告调用）。"""
    chosen = kwargs.get('pool_id') if kwargs.get('pool_id') is not None else id
    pool_id = _normalize_pool_id(chosen if chosen is not None else 'P-dense')
    root_p = Path(root).resolve()
    work = work_dir(root_p, pool_id)
    cfg_audit = _config_hashes(cfg)
    status = _read_status(work, pool_id) if work.is_dir() else {'stages': {}}
    manifest = {}
    if manifest_path(work).is_file():
        try:
            manifest = J.read_json(manifest_path(work))
        except Exception as exc:  # noqa: BLE001
            manifest = {'_error': repr(exc)}
    domains = [str(d) for d in cfg.get('domains', [])]
    per_domain: dict[str, dict] = {}
    missing: list[str] = []
    total_turns = 0
    folds_seen: set[int] = set()
    for d in domains:
        npz_p = root_p / 'oof' / pool_id / f'{d}.npz'
        trec_p = root_p / 'oof' / pool_id / f'{d}.trec'
        meta_p = root_p / 'oof' / pool_id / f'{d}.meta.json'
        map_p = work / 'mapping' / f'{d}.npz'
        map_meta_p = map_p.with_suffix('.meta.json')
        rb_dir = root_p / 'shared' / 'rebuild' / pool_id / d
        diag_p = work / 'diagnostics' / f'{d}.npz'
        entry = {'domain': d, 'missing': []}
        for name, p in (('oof_npz', npz_p), ('oof_trec', trec_p), ('oof_meta', meta_p),
                        ('mapping', map_p), ('mapping_meta', map_meta_p),
                        ('rebuild_candidates', rb_dir / 'candidates.jsonl'),
                        ('rebuild_pool', rb_dir / 'pool.npz'),
                        ('diagnostics', diag_p)):
            if p.is_file():
                entry[name] = {'path': str(p.relative_to(root_p)),
                               'bytes': p.stat().st_size,
                               'sha256': J.sha256_file(p)}
            else:
                entry[name] = None
                entry['missing'].append(name)
        if npz_p.is_file():
            try:
                with np.load(npz_p, allow_pickle=False) as z:
                    n = len(z['topics'])
                    total_turns += n
                    folds_seen.update(int(x) for x in np.asarray(z['fold']).tolist())
                    entry['turns'] = int(n)
            except Exception as exc:  # noqa: BLE001
                entry['read_error'] = repr(exc)
        if entry['missing']:
            missing.append(f'{d}: {entry["missing"]}')
        per_domain[d] = entry
    row_meta_p = root_p / 'oof' / pool_id / 'row_meta.json'
    row_meta = None
    if row_meta_p.is_file():
        try:
            row_meta = J.read_json(row_meta_p)
        except Exception as exc:  # noqa: BLE001
            row_meta = {'error': repr(exc)}
    complete = (len(domains) == len(cfg.get('domains', [])) and not missing
                and isinstance(row_meta, Mapping) and row_meta.get('status') == 'complete')
    return {
        'schema': SCHEMA_SUMMARY,
        'row_id': pool_id, 'pool_id': pool_id,
        'pool_condition': POOL_SPECS[pool_id]['r_condition'],
        'pool_source': POOL_SPECS[pool_id]['pool_source'],
        'root': str(root_p), 'work_dir': str(work),
        'manifest_path': str(manifest_path(work)),
        'manifest': manifest,
        'status_path': str(status_path(work)),
        'status': status.get('stages', {}),
        'complete': bool(complete),
        'missing': missing,
        'total_turns': int(total_turns),
        'folds_seen': sorted(folds_seen),
        'domains': per_domain,
        'row_meta_path': str(row_meta_p) if row_meta_p.is_file() else None,
        'row_meta': row_meta,
        'config_canonical_sha256': cfg_audit['canonical_sha256'],
        'config_raw_sha256': cfg_audit['raw_sha256'],
        'git_sha': _git_sha(),
        'no_heldout_split_access': True,
    }


def run_full_pipeline(root: Path | str, cfg: Mapping[str, Any],
                      id: str | None = None, *,
                      pool_id: str | None = None,
                      source_root: Path | str | None = None,
                      domains: Sequence[str] | None = None,
                      fold: int | None = None,
                      device: str = 'cuda', resume: bool = True,
                      dry_run: bool = False,
                      stages: Sequence[str] | None = None,
                      **kwargs: Any) -> dict:
    """P-dense / P-rrf 完整重跑入口；按依赖顺序执行并支持断点续跑。"""
    J.enforce_offline_env()
    pid = _normalize_pool_id(pool_id if pool_id is not None else
                             (id if id is not None else 'P-dense'))
    row, params = _row_and_params(cfg, pid)
    _validate_canonical_pool_params(params, pid)
    _validate_cfg_light(cfg)
    root_p = Path(root).resolve()
    if dry_run:
        return stage_plan(root_p, cfg, pid, source_root=source_root,
                          domains=domains, fold=fold, dry_run=True)
    S = _source_root(cfg, source_root)
    _guard_output_root(root_p, cfg, S)
    if stages is None:
        stage_list = list(BUILD_STAGES)
    else:
        requested: list[str] = []
        for part in stages:
            for tok in str(part).replace(',', ' ').split():
                if tok:
                    requested.append(tok.strip())
        if not requested:
            stage_list = list(BUILD_STAGES)
        elif 'all' in requested:
            stage_list = list(BUILD_STAGES)
        else:
            unknown = [s for s in requested if s not in STAGE_FUNCS or s == 'plan']
            if unknown:
                raise ValueError(f'未知 stage: {unknown}')
            stage_list = [s for s in BUILD_STAGES if s in set(requested)]
    results: dict[str, Any] = {}
    if 'plan' in ([] if stages is None else [str(s) for s in stages]):
        results['plan'] = stage_plan(root_p, cfg, pid, source_root=source_root,
                                     domains=domains, fold=fold, dry_run=False)
    # 原协议中 prior/train/adapter 必须使用配置全部域
    if domains is not None:
        req = _resolve_domains(cfg, domains)
        all_d = [str(d) for d in cfg.get('domains', [])]
        if set(req) != set(all_d) and any(s in stage_list for s in ('prior', 'train', 'adapter')):
            raise ValueError('所选阶段中的 prior/train/adapter 必须覆盖配置全部域')
    for st in stage_list:
        if st == 'plan':
            continue
        fn = STAGE_FUNCS[st]
        # 只把该阶段支持的额外依赖注入参数传入
        stage_kwargs = dict(kwargs)
        call_kwargs: dict[str, Any] = {
            'source_root': source_root, 'domains': domains, 'fold': fold,
            'device': device, 'resume': bool(resume), 'dry_run': False,
        }
        if st == 'features_lighton':
            for key in ('lighton_scorer_factory', 'lighton_resolver_factory',
                        'lighton_model_info'):
                if key in stage_kwargs:
                    call_kwargs[key] = stage_kwargs[key]
        if st == 'history':
            for key in ('history_lexical_provider', 'history_corpus_provider'):
                if key in stage_kwargs:
                    call_kwargs[key] = stage_kwargs[key]
        if st == 'prior':
            if 'prior_labels_provider' in stage_kwargs:
                call_kwargs['prior_labels_provider'] = stage_kwargs['prior_labels_provider']
        results[st] = fn(root_p, cfg, pid, **call_kwargs)
    summary = pool_rebuild_summary(root_p, cfg, pid)
    return {
        'schema': 'top100-ablation-full-run-v1',
        'root': str(root_p), 'pool_id': pid, 'pool_condition': POOL_SPECS[pid]['r_condition'],
        'stages': results, 'summary': summary,
    }


def stage_all(root: Path | str, cfg: Mapping[str, Any], pool_id: str = 'P-dense', **kwargs: Any) -> dict:
    """CLI `--stage all` 的程序化别名；等价于按依赖顺序执行完整换池链。"""
    return run_full_pipeline(root, cfg, pool_id, **kwargs)


# --------------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='RETECO 2a 最佳方案消融 P-dense/P-rrf 换池完整重跑（仅 Train OOF）')
    parser.add_argument('--config', default=None,
                        help='消融配置 JSON（默认 configs/top100_ablation.json）')
    parser.add_argument('--source-root', default=None,
                        help='只读来源 S 根（默认取配置 source.S.root）')
    parser.add_argument('--root', required=True, help='新运行根（产物仅写此目录）')
    parser.add_argument('--id', '--pool-id', dest='pool_id', required=True,
                        choices=['P-dense', 'P-rrf'],
                        help='换池条件：P-dense 或 P-rrf')
    parser.add_argument('--stage', required=True, choices=list(STAGE_USAGE),
                        help='plan/prepare/.../compose/all')
    parser.add_argument('--fold', type=int, default=None,
                        help='仅对 train/adapter/labels 运行指定折（0..4）')
    parser.add_argument('--domains', nargs='+', default=None,
                        help='限定域（默认 11 域；prior/train/adapter 必须全配置域）')
    parser.add_argument('--device', default='cuda',
                        help='模型设备（默认 cuda；GPU 任务由 CUDA_VISIBLE_DEVICES 绑定）')
    parser.add_argument('--resume', action='store_true', default=False,
                        help='仅复用签名/哈希完全一致的产物')
    parser.add_argument('--dry-run', action='store_true', default=False,
                        help='只输出依赖图/计划路径，不写产物')
    return parser


def run_cli(argv: Sequence[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)
    J.enforce_offline_env()
    cfg_path = Path(args.config) if args.config else C.DEFAULT_CONFIG
    if not cfg_path.is_file():
        raise FileNotFoundError(f'缺少消融配置: {cfg_path}')
    cfg = C.load_config(cfg_path)
    root_p = _resolve_path(args.root)
    pid = _normalize_pool_id(args.pool_id)
    row, params = _row_and_params(cfg, pid)
    _validate_canonical_pool_params(params, pid)
    _validate_cfg_light(cfg)
    if args.stage == 'plan':
        return stage_plan(root_p, cfg, pid, source_root=args.source_root,
                          domains=args.domains, fold=args.fold, dry_run=True)
    if args.stage == 'all':
        if args.dry_run:
            return stage_plan(root_p, cfg, pid, source_root=args.source_root,
                              domains=args.domains, fold=args.fold, dry_run=True)
        return run_full_pipeline(root_p, cfg, pid, source_root=args.source_root,
                                 domains=args.domains, fold=args.fold,
                                 device=args.device, resume=args.resume,
                                 dry_run=False)
    fn = STAGE_FUNCS[args.stage]
    return fn(root_p, cfg, pid, source_root=args.source_root, domains=args.domains,
              fold=args.fold, device=args.device, resume=args.resume,
              dry_run=args.dry_run)


def cli_main(argv: Sequence[str] | None = None) -> int:
    result = run_cli(argv)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return cli_main(argv)


__all__ = [
    'POOL_SIZE', 'BASE_DEPTH', 'POOL_SPECS', 'BUILD_STAGES', 'STAGE_DEPS',
    'SCHEMA_MANIFEST', 'SCHEMA_STATUS', 'SCHEMA_STAGE', 'SCHEMA_MAPPING',
    'SCHEMA_OOF_DOMAIN', 'SCHEMA_ROW_META', 'SCHEMA_SUMMARY',
    'MissingDependencyError', 'StageExecutionError', 'LabelRemapError', 'ProtocolError',
    'dense_pool_docs_from_rankings', 'weighted_rrf_pool_from_views',
    'validate_pool_doc_matrix', 'candidate_rows_for_pool', 'map_old_to_new_pool',
    'validate_label_arrays', 'build_labels_from_qrels', 'remap_labels_by_doc_ids',
    'select_new_baseline_from_x', 'build_pre_bge_bundle',
    'work_dir', 'stage_plan', 'stage_prepare', 'stage_bge', 'stage_features',
    'stage_features_lighton', 'stage_history', 'stage_prior', 'stage_labels',
    'stage_train', 'stage_views', 'stage_adapter', 'stage_compose',
    'pool_rebuild_summary', 'run_full_pipeline', 'build_parser', 'run_cli',
    'cli_main', 'main', 'STAGE_FUNCS', 'STAGES', 'stage_all',
]


if __name__ == '__main__':
    raise SystemExit(cli_main())
