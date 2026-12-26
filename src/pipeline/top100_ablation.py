"""RETECO 2a 最佳方案消融：本地只读来源编排、固定池预测、训练入口、封存与独立评测。

做什么：
- 单 CLI：preflight / predict / fit-score / history / seal / evaluate / report /
  cover / bench / all；
- 首个 preflight 创建并以 manifest.json 持久记录独立运行根；恢复不覆盖旧封存；
- predict 按矩阵行（固定百篇池）从 S/R 只读缓存生成统一公式 J 的 OOF 预测，
  支持 A/V/VN/K/W/G/H(full/H-delta)/N/S/M 条件；P 行需另行完整重跑；
- fit-score 作为 N/S 适配器与 M 排序器按折重训/打分入口，独立子进程由
  CUDA_VISIBLE_DEVICES 绑定项目分配的 GPU；
- seal 按批次写入不可覆盖的 seals/<batch>.json；evaluate 先校验 seal 再独立计分；
- 所有新产物只写 --root；绝不读取 Dev 标签或 Dev 预测，不修改 S/R 只读来源。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
import traceback
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import numpy as np

from common.joint import (  # noqa: E402
    REPO,
    atomic_json,
    atomic_npz,
    atomic_write_bytes,
    enforce_offline_env,
    fingerprint,
    load_folds,
    read_json,
    sha256_file,
)
from common import joint as J  # noqa: E402
from common import top100_ablation as C  # noqa: E402
from policy import top100_ablation as F  # noqa: E402

SCHEMA_MANIFEST = 'top100-ablation-manifest-v1'
SCHEMA_SEAL = 'top100-ablation-sealed-predictions-v1'
SCHEMA_OOF_DOMAIN = 'top100-ablation-oof-domain-v1'
SCHEMA_ROW_META = 'top100-ablation-row-meta-v1'
SCHEMA_TASK = 'top100-ablation-task-v1'
SCHEMA_STATUS = 'top100-ablation-status-v1'
STAGES = (
    'preflight', 'predict', 'fit-score', 'history', 'seal', 'evaluate', 'report',
    'cover', 'bench', 'all',
)
DEFAULT_CONFIG = REPO / 'configs/top100_ablation.json'


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def git_sha() -> str | None:
    return C.code_sha()


def _root_path(value: str | Path) -> Path:
    p = Path(value)
    if not p.is_absolute():
        p = (Path.cwd() / p).resolve()
    return p


def _ensure_dirs(root: Path) -> None:
    for rel in (
        'checks', 'audit', 'audit/per_turn', 'audit/turns', 'audit/rows',
        'audit/transitions', 'audit/cases', 'jobs', 'tasks', 'seals',
        'scores', 'models', 'oof', 'reports', 'reports/figures', 'coverage',
        'cache', 'cache/history_scores', 'labels_A',
    ):
        (root / rel).mkdir(parents=True, exist_ok=True)


def _ledger(root: Path, event: Mapping[str, Any]) -> None:
    root = Path(root)
    (root / 'jobs').mkdir(parents=True, exist_ok=True)
    record = {'at': time.time(), 'utc': utc_now(), **dict(event)}
    with (root / 'jobs' / 'ledger.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')
        f.flush()
        os.fsync(f.fileno())


def _write_task(root: Path, key: str, value: Mapping[str, Any]) -> Path:
    path = root / 'tasks' / f'{key}.json'
    atomic_json(path, {'schema': SCHEMA_TASK, 'task_key': key, 'updated_utc': utc_now(), **dict(value)})
    return path


def _read_task(root: Path, key: str) -> dict | None:
    path = root / 'tasks' / f'{key}.json'
    if not path.is_file():
        return None
    try:
        return read_json(path)
    except Exception:  # noqa: BLE001
        return None


def gpu_snapshot() -> dict:
    snap: dict[str, Any] = {'utc': utc_now()}
    try:
        out = subprocess.check_output(
            ['nvidia-smi',
             '--query-gpu=index,name,memory.total,memory.used,utilization.gpu,uuid',
             '--format=csv,noheader,nounits'], text=True, timeout=20)
        gpus = []
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 6:
                gpus.append({
                    'index': int(parts[0]), 'name': parts[1],
                    'memory_total_mib': int(float(parts[2])),
                    'memory_used_mib': int(float(parts[3])),
                    'utilization_gpu': parts[4], 'uuid': parts[5],
                })
        snap['gpus'] = gpus
    except Exception as exc:  # noqa: BLE001
        snap['error'] = repr(exc)
        snap['gpus'] = []
    try:
        apps = subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory',
             '--format=csv,noheader'], text=True, timeout=20)
        snap['compute_apps'] = [a.strip() for a in apps.splitlines() if a.strip()]
    except Exception as exc:  # noqa: BLE001
        snap['compute_apps'] = []
        snap['apps_error'] = repr(exc)
    return snap


def check_gpu_allowed(cfg: Mapping[str, Any]) -> dict:
    """核对当前 CUDA_VISIBLE_DEVICES 仅指向项目分配的两张卡且未被他人占用。"""
    alloc = cfg.get('gpu_allocation', {})
    allowed_idx = set(int(i) for i in alloc.get('indices', [2, 3]))
    allowed_uuid = set(str(u) for u in alloc.get('uuids', []))
    env_dev = os.environ.get('CUDA_VISIBLE_DEVICES')
    if env_dev is None or str(env_dev).strip() == '':
        raise RuntimeError('GPU 任务必须设置 CUDA_VISIBLE_DEVICES 为项目分配卡号（2 或 3）')
    visible = [p.strip() for p in str(env_dev).split(',') if p.strip()]
    snap = gpu_snapshot()
    gpus = {int(g['index']): g for g in snap.get('gpus', [])}
    selected = []
    for token in visible:
        if token.isdigit():
            idx = int(token)
            if idx not in allowed_idx:
                raise RuntimeError(f'CUDA_VISIBLE_DEVICES 含未分配卡 {idx}，允许 {sorted(allowed_idx)}')
            g = gpus.get(idx)
            if g is None:
                raise RuntimeError(f'nvidia-smi 未找到卡 {idx}')
            if allowed_uuid and g.get('uuid') not in allowed_uuid:
                raise RuntimeError(f'卡 {idx} UUID {g.get("uuid")} 不在项目分配列表')
            max_other = int(alloc.get('max_other_memory_mib', 2000))
            if int(g.get('memory_used_mib', 0)) > max_other:
                raise RuntimeError(
                    f'卡 {idx} 已用显存 {g.get("memory_used_mib")} MiB > {max_other} MiB，疑似他人占用')
            selected.append({'index': idx, 'uuid': g.get('uuid'),
                             'name': g.get('name'), 'memory_used_mib': g.get('memory_used_mib')})
        else:
            if token not in allowed_uuid:
                raise RuntimeError(f'CUDA_VISIBLE_DEVICES 含未知 GPU UUID: {token}')
            selected.append({'uuid': token})
    return {'cuda_visible_devices': str(env_dev), 'selected': selected, 'snapshot': snap}



def environment_snapshot(cfg: Mapping[str, Any]) -> dict:
    """记录 Python、依赖版本与离线环境（不安装/不联网）。"""
    info: dict[str, Any] = {
        'python': sys.version,
        'executable': sys.executable,
        'cwd': os.getcwd(),
        'env': {k: os.environ.get(k) for k in (
            'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_DATASETS_OFFLINE',
            'TOKENIZERS_PARALLELISM', 'CUDA_VISIBLE_DEVICES')},
        'packages': {},
    }
    for dep_dir in (REPO / '.deps-ablation', REPO / '.deps-top100'):
        if dep_dir.is_dir() and str(dep_dir) not in sys.path:
            sys.path.append(str(dep_dir))
    for mod in ('numpy', 'torch', 'transformers', 'accelerate', 'lightgbm',
                'pytrec_eval', 'matplotlib', 'peft', 'safetensors'):
        try:
            m = __import__(mod)
            info['packages'][mod] = getattr(m, '__version__', 'ok')
        except Exception as exc:  # noqa: BLE001
            # peft 与部分依赖位于旧运行 .deps-top100，按项目约定尝试读取只读目录
            deps = REPO / '.deps-top100'
            if mod == 'peft' and deps.is_dir():
                if str(deps) not in sys.path:
                    sys.path.insert(0, str(deps))
                try:
                    import peft  # type: ignore
                    info['packages'][mod] = getattr(peft, '__version__', 'ok')
                    continue
                except Exception as exc2:  # noqa: BLE001
                    info['packages'][mod] = f'missing:{exc2!r}'
                    continue
            info['packages'][mod] = f'missing:{exc!r}'
    return info

def _manifest_path(root: Path) -> Path:
    return root / 'manifest.json'


def _load_manifest(root: Path) -> dict:
    p = _manifest_path(root)
    if not p.is_file():
        raise RuntimeError(f'运行根尚未预检（缺少 manifest.json）: {root}')
    return read_json(p)


def _env_for_task(extra: Mapping[str, str] | None = None) -> dict:
    env = dict(os.environ)
    for k, v in {
        'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1',
        'HF_HUB_DISABLE_TELEMETRY': '1', 'DO_NOT_TRACK': '1',
        'TOKENIZERS_PARALLELISM': 'false', 'PYTHONUNBUFFERED': '1',
    }.items():
        env.setdefault(k, v)
    if extra:
        env.update({str(k): str(v) for k, v in extra.items()})
    return env


# --------------------------------------------------------------------------- preflight

def stage_preflight(root: Path, cfg: dict, cfg_path: str | Path | None = None,
                    *, dry_run: bool = False, require_gpu: bool = False,
                    deep_source_hash: bool = True, skip_replay: bool = False) -> dict:
    enforce_offline_env()
    lookup_path = Path(cfg_path) if cfg_path else Path(str(cfg.get('_config_path') or DEFAULT_CONFIG))
    if not cfg.get('_config_path'):
        cfg = dict(cfg)
        cfg['_config_path'] = str(lookup_path)
    cfg_audit = C.validate_config(cfg)
    S, R = C.source_roots(cfg)
    plan_rows = C.ranking_rows(cfg)
    if dry_run:
        return {
            'stage': 'preflight', 'dry_run': True, 'root': str(root),
            'config_audit': cfg_audit,
            'source_roots': {'S': str(S), 'R': str(R)},
            'rows': {'ranking': len(plan_rows), 'coverage': len(C.coverage_rows(cfg))},
            'gpu_snapshot': gpu_snapshot(),
            'planned_paths': [str(root / p) for p in ('manifest.json', 'checks/sources.json',
                                                       'checks/folds.json', 'checks/config.json',
                                                       'checks/replay.json')],
        }
    root.mkdir(parents=True, exist_ok=True)
    _ensure_dirs(root)
    manifest_path = _manifest_path(root)
    existing = read_json(manifest_path) if manifest_path.is_file() else None
    if existing is not None:
        if existing.get('config_canonical_sha256') != cfg_audit['config_canonical_sha256']:
            raise RuntimeError('运行根 manifest 的配置规范化哈希与当前配置不一致；请使用新的运行根')
        if existing.get('config_raw_sha256') != cfg_audit['config_raw_sha256']:
            raise RuntimeError('运行根 manifest 的配置原始哈希与当前配置不一致；请使用新的运行根')
    # 旧来源核验
    source_audit = C.verify_sources(cfg, deep_source_hash=deep_source_hash)
    atomic_json(root / 'checks' / 'sources.json', source_audit)
    atomic_json(root / 'checks' / 'folds.json', {
        'schema': 'top100-ablation-folds-check-v1',
        'folds_sha256': cfg['source']['S']['folds_sha256'],
        'fold_isolation': source_audit['fold_isolation'],
        'n_folds': source_audit['n_folds'],
        'turns': source_audit['train_turns'],
        'conversations': source_audit['train_conversations'],
        'domains': source_audit['domains'],
        'checked_utc': utc_now(),
    })
    atomic_json(root / 'checks' / 'config.json', cfg_audit)
    gpu = gpu_snapshot()
    atomic_json(root / 'checks' / 'gpu_preflight.json', gpu)
    env_snap = environment_snapshot(cfg)
    atomic_json(root / 'checks' / 'environment.json', env_snap)
    if require_gpu:
        check_gpu_allowed(cfg)
    manifest = {
        'schema': SCHEMA_MANIFEST,
        'root': str(root),
        'created_utc': (existing or {}).get('created_utc', utc_now()),
        'updated_utc': utc_now(),
        'resume_count': int((existing or {}).get('resume_count', 0)) + (1 if existing else 0),
        'config_path': str(lookup_path),
        'config_raw_sha256': cfg_audit['config_raw_sha256'],
        'config_canonical_sha256': cfg_audit['config_canonical_sha256'],
        'matrix': cfg_audit['matrix'],
        'fixed_winner': cfg.get('fixed_winner'),
        'winner_source_id': cfg.get('winner_source_id'),
        'no_new_dev': True,
        'git_sha': (existing or {}).get('git_sha', git_sha()),
        'last_code_sha': git_sha(),
        'source_roots': {'S': str(S), 'R': str(R)},
        'source_audit_sha256': sha256_file(root / 'checks' / 'sources.json'),
        'gpu_allocation': cfg.get('gpu_allocation'),
        'environment': env_snap,
        'protocol': {
            'split': 'train_oof', 'no_dev': True, 'offline': True,
            'local_only': True, 'commercial_api': False,
        },
    }
    atomic_json(manifest_path, manifest)
    _ledger(root, {'stage': 'preflight', 'status': 'ok', 'resume': existing is not None,
                   'config_canonical_sha256': cfg_audit['config_canonical_sha256']})
    replay: dict[str, Any]
    replay_path = root / 'checks' / 'replay.json'
    if skip_replay:
        replay = {'schema': 'top100-ablation-replay-check-v1', 'status': 'skipped',
                  'reason': '--skip-replay', 'checked_utc': utc_now()}
        atomic_json(replay_path, replay)
    elif replay_path.is_file():
        replay = read_json(replay_path)
    else:
        from evaluation import top100_ablation as EV  # local import to avoid cycles
        try:
            replay = EV.replay_legacy_anchor_audit(S, R, cfg, root)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            replay = {'schema': 'top100-ablation-replay-check-v1', 'status': 'failed',
                      'error': repr(exc), 'checked_utc': utc_now()}
            atomic_json(replay_path, replay)
            raise
    return {'manifest': manifest, 'config_audit': cfg_audit, 'source_audit': source_audit,
            'replay': replay, 'gpu': gpu}


# --------------------------------------------------------------------------- OOF 读写

def _row_meta_ok(root: Path, cfg: Mapping[str, Any], row: Mapping[str, Any],
                 domain: str, signature: str, *, require_current_code: bool = False) -> bool:
    rid = str(row['id'])
    base = root / 'oof' / rid
    npz_p = base / f'{domain}.npz'
    trec_p = base / f'{domain}.trec'
    meta_p = base / f'{domain}.meta.json'
    if not (npz_p.is_file() and trec_p.is_file() and meta_p.is_file()):
        return False
    try:
        meta = read_json(meta_p)
    except Exception:  # noqa: BLE001
        return False
    if (meta.get('schema') != SCHEMA_OOF_DOMAIN or meta.get('row_id') != rid
            or meta.get('domain') != domain or meta.get('row_signature') != signature):
        return False
    if require_current_code and meta.get('code_sha') != git_sha():
        return False
    if meta.get('npz_sha256') != sha256_file(npz_p) or meta.get('trec_sha256') != sha256_file(trec_p):
        return False
    return True


def _write_trec(path: Path, row_id: str, topics: Sequence[str], final_docs: Sequence[Sequence[str]]) -> None:
    lines = []
    for topic, docs in zip(topics, final_docs):
        if len(docs) != C.BASE_DEPTH or len(set(docs)) != C.BASE_DEPTH:
            raise ValueError(f'{row_id}/{topic}: 最终文档数不为 100 唯一')
        for rank, doc in enumerate(docs, 1):
            lines.append(f'{topic} Q0 {doc} {rank} {101 - rank} {row_id}')
    data = ('\n'.join(lines) + '\n').encode('utf-8')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp.{os.getpid()}')
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write_oof_domain(root: Path, cfg: Mapping[str, Any], row: Mapping[str, Any], domain: str,
                     baseline: Mapping[str, Any], composed: Mapping[str, Any],
                     *, row_signature: str, source_meta: Mapping[str, Any] | None = None,
                     topics_order: Sequence[str] | None = None) -> dict:
    """按旧格式写 oof/<row>/<domain>.npz/.trec/.meta.json。"""
    rid = str(row['id'])
    out_dir = root / 'oof' / rid
    out_dir.mkdir(parents=True, exist_ok=True)
    order_local = np.asarray(composed['order_local'], dtype=np.int64)
    final_score = np.asarray(composed['final_score'], dtype=np.float32)
    base_index = np.asarray(baseline['base_index'], dtype=np.int64)
    doc_ids_base = np.asarray(baseline['doc_ids'], dtype=str)
    topics = [str(t) for t in baseline['topics']]
    if topics_order is not None and list(topics_order) != topics:
        raise ValueError(f'{rid}/{domain}: topics 顺序不一致')
    n = len(topics)
    if order_local.shape != (n, C.BASE_DEPTH) or final_score.shape != (n, C.BASE_DEPTH):
        raise ValueError(f'{rid}/{domain}: 输出形状错误 {order_local.shape}/{final_score.shape}')
    if not np.isfinite(final_score).all():
        raise ValueError(f'{rid}/{domain}: final_score 含非有限值')
    active = int(composed.get('movable_depth', C.BASE_DEPTH))
    if active < 1 or active > C.BASE_DEPTH:
        raise ValueError(f'{rid}/{domain}: movable_depth={active} 超出 1..{C.BASE_DEPTH}')
    movable_depth = np.full(n, active, dtype=np.int32)
    order_pool = np.take_along_axis(base_index, order_local, axis=1).astype(np.int64)
    # 校验 order_local 形状/排列与活动区域
    arange = np.arange(C.BASE_DEPTH, dtype=np.int64)
    for i in range(n):
        if not np.array_equal(np.sort(order_local[i]), arange):
            raise ValueError(f'{rid}/{domain}: 第 {i} 轮 order_local 非 0..99 排列')
        act = active
        if act < C.BASE_DEPTH:
            if not np.array_equal(order_local[i, act:], arange[act:]):
                raise ValueError(f'{rid}/{domain}: 第 {i} 轮前缀锁定后段改变')
        # 排序由 float64 完成后再保存 float32；float32 四舍五入可能合并极近分数，
        # 因此只要求活动前缀按保存分数非递增（同分按基线顺序由写出阶段保留）。
        saved = final_score[i, order_local[i, :act]].astype(np.float64)
        if saved.size > 1 and np.any(np.diff(saved) > 1e-12):
            raise ValueError(f'{rid}/{domain}: 第 {i} 轮 order_local 未按 final_score 降序')
    final_docs_rows = [[str(doc_ids_base[i, int(k)]) for k in order_local[i].tolist()] for i in range(n)]
    npz_path = out_dir / f'{domain}.npz'
    trec_path = out_dir / f'{domain}.trec'
    meta_path = out_dir / f'{domain}.meta.json'
    atomic_npz(
        npz_path,
        topics=np.asarray(topics, dtype=str),
        conversation=np.asarray(baseline['conversation'], dtype=str),
        turn=np.asarray(baseline['turn'], dtype=np.int64),
        fold=np.asarray(baseline['fold'], dtype=np.int32),
        base_index=base_index,
        doc_ids=doc_ids_base,
        base_score=np.asarray(baseline['base_score'], dtype=np.float32),
        final_score=final_score,
        order_local=order_local,
        order_pool=order_pool,
        movable_depth=movable_depth,
        base_order_local=np.tile(arange, (n, 1)),
    )
    _write_trec(trec_path, rid, topics, final_docs_rows)
    meta = {
        'schema': SCHEMA_OOF_DOMAIN,
        'row_id': rid,
        'domain': domain,
        'priority': row.get('priority'),
        'group': row.get('group'),
        'compute': row.get('compute'),
        'pool': row.get('pool'),
        'turn_count': int(n),
        'top100_records': int(n * C.BASE_DEPTH),
        'movable_depth': int(active),
        'movable_depth_values': sorted(set(int(x) for x in movable_depth.tolist())),
        'order_mode': composed.get('order_mode', 'full'),
        'counts': composed.get('counts', {}),
        'params': composed.get('params'),
        'row_signature': row_signature,
        'config_raw_sha256': C.config_raw_sha(cfg=cfg),
        'config_canonical_sha256': C.config_canonical_sha(cfg),
        'code_sha': git_sha(),
        'query_hash': baseline.get('query_hash'),
        'candidate_hash': baseline.get('candidate_hash'),
        'baseline_hash': baseline.get('baseline_hash'),
        'doc_ids_sha256': fingerprint([[str(t), [str(x) for x in docs]]
                                       for t, docs in zip(topics, doc_ids_base.tolist())]),
        'npz_sha256': sha256_file(npz_path),
        'trec_sha256': sha256_file(trec_path),
        'source_meta': dict(source_meta or {}),
        'created_utc': utc_now(),
    }
    atomic_json(meta_path, meta)
    return meta


def _load_history_score_cache(root: Path, kind: str, variant: str, domain: str,
                              baseline: Mapping[str, Any]) -> np.ndarray:
    path = root / 'cache' / 'history_scores' / kind / variant / f'{domain}.npz'
    if not path.is_file():
        raise FileNotFoundError(f'缺少历史分数缓存 {kind}/{variant}/{domain}: {path}')
    with np.load(path, allow_pickle=False) as z:
        if 'topics' not in z.files or 'raw_score' not in z.files:
            raise ValueError(f'{path}: 缺少 topics/raw_score')
        topics = [str(x) for x in np.asarray(z['topics']).tolist()]
        expected = [str(x) for x in baseline['topics']]
        if topics != expected:
            raise ValueError(f'{path}: topics 顺序与 baseline 不一致')
        raw = np.asarray(z['raw_score'], dtype=np.float32)
    if raw.shape != (len(expected), C.BASE_DEPTH) or not np.isfinite(raw).all():
        raise ValueError(f'{path}: raw_score 形状/有限值错误 {raw.shape}')
    return raw


def _load_merged_adapter_t(root: Path, row_id: str, domain: str,
                           baseline: Mapping[str, Any]) -> np.ndarray:
    path = root / 'scores' / row_id / 'adapter_t' / f'{domain}.npz'
    if not path.is_file():
        raise FileNotFoundError(f'缺少适配器合并分数: {path}')
    with np.load(path, allow_pickle=False) as z:
        for k in ('topics', 'raw_score', 'base_index'):
            if k not in z.files:
                raise ValueError(f'{path}: 缺少数组 {k}')
        topics = [str(x) for x in np.asarray(z['topics']).tolist()]
        if topics != [str(x) for x in baseline['topics']]:
            raise ValueError(f'{path}: topics 顺序不一致')
        raw = np.asarray(z['raw_score'], dtype=np.float32)
        bi = np.asarray(z['base_index'], dtype=np.int64)
    if raw.shape != (len(topics), C.BASE_DEPTH) or not np.isfinite(raw).all():
        raise ValueError(f'{path}: raw_score 形状/有限值错误')
    if not np.array_equal(bi, baseline['base_index']):
        raise ValueError(f'{path}: base_index 与 baseline 不一致')
    return raw


def _load_merged_ranker_xg(root: Path, row_id: str, domain: str,
                           baseline: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    path = root / 'scores' / row_id / 'ranker' / f'{domain}.npz'
    if not path.is_file():
        raise FileNotFoundError(f'缺少排序器合并分数: {path}')
    with np.load(path, allow_pickle=False) as z:
        for k in ('topics', 'x150', 'g150'):
            if k not in z.files:
                raise ValueError(f'{path}: 缺少数组 {k}')
        topics = [str(x) for x in np.asarray(z['topics']).tolist()]
        x150 = np.asarray(z['x150'], dtype=np.float32)
        g150 = np.asarray(z['g150'], dtype=np.float32)
    if topics != [str(x) for x in baseline['topics']]:
        raise ValueError(f'{path}: topics 顺序不一致')
    if x150.shape != (len(topics), C.POOL_SIZE) or g150.shape != (len(topics), C.POOL_SIZE):
        raise ValueError(f'{path}: x150/g150 形状错误')
    if not (np.isfinite(x150).all() and np.isfinite(g150).all()):
        raise ValueError(f'{path}: 分数含非有限值')
    I = np.asarray(baseline['base_index'], dtype=np.int64)
    x = np.take_along_axis(x150.astype(np.float64), I, axis=1).astype(np.float32)
    g = np.take_along_axis(g150.astype(np.float64), I, axis=1).astype(np.float32)
    return x, g


def _compose_one_row(root: Path, cfg: Mapping[str, Any], row: Mapping[str, Any],
                     domain: str, base_inputs: dict, row_signature: str) -> tuple[dict, dict]:
    """对一个 (row, domain) 计算 composed 与 composed_params；返回 (composed, source_meta)。"""
    rid = str(row['id'])
    params = C.resolve_params(cfg, row)
    compute = str(row.get('compute'))
    source_meta: dict[str, Any] = {'compute': compute}
    arrays = {
        'x': base_inputs['x'], 'g': base_inputs['g'],
        'p': base_inputs['p'], 't': base_inputs['t'], 'views': base_inputs['views'],
    }
    # G 重建（含 G-hit 首中分支）
    if row.get('group') == 'G':
        if params['auxiliary_loss'] == 'first_hit':
            first_hit = C.load_loss_fused_cache(C.source_roots(cfg)[1], cfg, 'first_hit', domain,
                                               base_inputs['baseline'])
            arrays['g_first_hit'] = first_hit['g']
        recon = F.prepare_ranker_arrays(cfg, params, {**base_inputs, **arrays}, row_id=rid)
        arrays['x'] = recon['x']
        arrays['g'] = recon['g']
        source_meta['ranker_reconstruction'] = recon['audit']
    if compute == 'cached':
        composed = F.compose_condition(cfg, row, arrays, params=params)
        return composed, source_meta
    if compute == 'history_forward':
        if params.get('rank_only') is not None:
            kind = 'plain' if params['rank_only'] == 'plain' else 'lora'
            variant = str(params['history'])
            score = _load_history_score_cache(root, kind, variant, domain, base_inputs['baseline'])
            source_meta['history_score'] = {'kind': kind, 'variant': variant}
            composed = F.compose_condition(cfg, row, arrays, params=params, rank_score=score)
            return composed, source_meta
        variant = str(params['adapter_pair_history'])
        p_h = _load_history_score_cache(root, 'plain', variant, domain, base_inputs['baseline'])
        t_h = _load_history_score_cache(root, 'lora', variant, domain, base_inputs['baseline'])
        source_meta['history_score'] = {'kind': 'plain+lora', 'variant': variant}
        composed = F.compose_condition(cfg, row, arrays, params=params,
                                       p_for_T=p_h, t_for_T=t_h)
        return composed, source_meta
    if compute == 'adapter_refit':
        t_new = _load_merged_adapter_t(root, rid, domain, base_inputs['baseline'])
        source_meta['adapter_scores'] = f'scores/{rid}/adapter_t/{domain}.npz'
        composed = F.compose_condition(cfg, row, arrays, params=params, t=t_new)
        return composed, source_meta
    if compute == 'ranker_refit':
        x_new, g_new = _load_merged_ranker_xg(root, rid, domain, base_inputs['baseline'])
        source_meta['ranker_scores'] = f'scores/{rid}/ranker/{domain}.npz'
        composed = F.compose_condition(cfg, row, arrays, params=params, x=x_new, g=g_new)
        return composed, source_meta
    if compute == 'full_pipeline':
        # P-dense / P-rrf：依赖 P 完整重跑产物；未实现前明确缺失，不伪造
        raise NotImplementedError(
            f'{rid}: full_pipeline 需要完整换池重跑（P 模块）产物，当前不可从旧只读缓存直接生成')
    raise ValueError(f'{rid}: 未知 compute={compute}')


def stage_predict(root: Path, cfg: dict, cfg_path: str | Path | None = None, *,
                  ids: Sequence[str] | None = None, priority: str | None = None,
                  group: str | None = None, batch: str | None = None,
                  domains: Sequence[str] | None = None, dry_run: bool = False,
                  resume: bool = True) -> dict:
    enforce_offline_env()
    if not cfg.get('_config_path'):
        cfg = dict(cfg)
        cfg['_config_path'] = str(cfg_path or DEFAULT_CONFIG)
    C.validate_config(cfg)
    rows = C.select_rows(cfg, ids=ids, priority=priority, group=group, batch=batch)
    domains = list(domains) if domains else list(cfg['domains'])
    if dry_run:
        plan = []
        for row in rows:
            params = C.resolve_params(cfg, row)
            plan.append({
                'id': row['id'], 'priority': row.get('priority'), 'group': row.get('group'),
                'compute': row.get('compute'), 'pool': row.get('pool'),
                'needs': row.get('needs', []),
                'planned_outputs': [str(root / 'oof' / str(row['id']) / f'{d}.npz') for d in domains],
                'input_budget': {
                    'estimated_new_forward_pairs': 0 if row.get('compute') == 'cached' else None,
                    'note': 'cached uses read-only S/R tensors; history/adapter/ranker use run-root caches',
                },
            })
        return {'stage': 'predict', 'dry_run': True, 'root': str(root), 'rows': plan}
    _load_manifest(root)
    _ensure_dirs(root)
    row_results: dict[str, dict] = {}
    for row in rows:
        row_results[str(row['id'])] = {'id': row['id'], 'domains_ok': [], 'domains_failed': {}}
    for domain in domains:
        # 非固定池行（P）明确记录未实现，即使本批次没有固定池行也逐域记录
        for row in rows:
            if row.get('pool') == C.FIXED_POOL:
                continue
            rid = str(row['id'])
            row_results[rid]['domains_failed'][domain] = (
                'full_pipeline rebuild requires P module output (not implemented yet)')
        # 该域是否至少有一行需要固定池输入
        fixed_rows = [r for r in rows if r.get('pool') == C.FIXED_POOL]
        if not fixed_rows:
            continue
        base_inputs = C.load_fixed_inputs(cfg, domain)
        for row in fixed_rows:
            rid = str(row['id'])
            sig = C.row_signature(cfg, row)
            res = row_results[rid]
            if resume and _row_meta_ok(root, cfg, row, domain, sig, require_current_code=True):
                res['domains_ok'].append(domain)
                continue
            try:
                composed, source_meta = _compose_one_row(root, cfg, row, domain, base_inputs, sig)
                meta = write_oof_domain(
                    root, cfg, row, domain, base_inputs['baseline'], composed,
                    row_signature=sig, source_meta=source_meta)
                res['domains_ok'].append(domain)
                _ledger(root, {'stage': 'predict', 'row_id': rid, 'domain': domain,
                               'status': 'ok', 'movable_depth': meta['movable_depth'],
                               'order_mode': meta['order_mode']})
            except Exception as exc:  # noqa: BLE001
                res['domains_failed'][domain] = repr(exc)
                _ledger(root, {'stage': 'predict', 'row_id': rid, 'domain': domain,
                               'status': 'failed', 'error': repr(exc)})
    # 汇总行状态
    summary = {'schema': 'top100-ablation-predict-summary-v1', 'root': str(root),
               'domains': domains, 'checked_utc': utc_now(), 'rows': {}}
    for row in rows:
        rid = str(row['id'])
        res = row_results[rid]
        expected_domains = [d for d in domains]
        complete = set(res['domains_ok']) == set(expected_domains) and not res['domains_failed']
        status = 'complete' if complete else ('partial' if res['domains_ok'] else 'failed')
        params = C.resolve_params(cfg, row)
        sig = C.row_signature(cfg, row)
        compute_sig = fingerprint({'row_signature': sig, 'code_sha': git_sha()})
        row_meta = {
            'schema': SCHEMA_ROW_META, 'row_id': rid, 'status': status,
            'priority': row.get('priority'), 'group': row.get('group'),
            'compute': row.get('compute'), 'pool': row.get('pool'),
            'params': params, 'row_signature': sig, 'compute_signature': compute_sig,
            'config_canonical_sha256': C.config_canonical_sha(cfg),
            'config_raw_sha256': C.config_raw_sha(cfg=cfg),
            'code_sha': git_sha(), 'domains_ok': res['domains_ok'],
            'domains_failed': res['domains_failed'], 'updated_utc': utc_now(),
        }
        if complete:
            total_turns = 0
            for d in expected_domains:
                with np.load(root / 'oof' / rid / f'{d}.npz', allow_pickle=False) as z:
                    total_turns += len(z['topics'])
            row_meta['turns'] = int(total_turns)
        atomic_json(root / 'oof' / rid / 'row_meta.json', row_meta)
        _write_task(root, f'predict__{rid}', row_meta)
        summary['rows'][rid] = row_meta
        _ledger(root, {'stage': 'predict', 'row_id': rid, 'status': status,
                       'domains_ok': len(res['domains_ok']),
                       'domains_failed': res['domains_failed']})
    atomic_json(root / 'reports' / 'predict_last.json', summary)
    return summary


# --------------------------------------------------------------------------- 训练/历史/覆盖入口

def _ensure_a_label_views(root: Path, cfg: Mapping[str, Any]) -> dict:
    """为每个 fold 生成本折 A 侧标签视图（只含 A 行），供新重训入口读取。"""
    S, _ = C.source_roots(cfg)
    folds = load_folds(S)
    legacy = C.legacy_config(cfg)
    n_folds = int(cfg.get('folds', {}).get('n', 5))
    out: dict[str, Any] = {'schema': 'top100-ablation-a-label-views-v1', 'folds': {}}
    for f in range(n_folds):
        fold_report = {}
        for domain in cfg['domains']:
            view_dir = root / 'labels_A' / f'fold{f}'
            view_dir.mkdir(parents=True, exist_ok=True)
            path = view_dir / f'{domain}.npz'
            meta_path = view_dir / f'{domain}.meta.json'
            src_path = S / 'labels' / 'train' / f'{domain}.npz'
            if not src_path.is_file():
                raise FileNotFoundError(f'缺少 Train 标签: {src_path}')
            qrows = J.queries(domain, 'train', legacy)
            topics_all = [str(r['topic']) for r in qrows]
            convs = [str(r['conversation']) for r in qrows]
            assignment = J.fold_assignment(folds, domain)
            a_idx = [i for i, c in enumerate(convs) if int(assignment[c]) != f]
            with np.load(src_path, allow_pickle=True) as z:
                stored = [str(t) for t in np.asarray(z['topics']).tolist()]
                if stored != topics_all:
                    raise ValueError(f'{src_path}: 标签 topics 顺序与查询表不一致')
                y = np.asarray(z['y'], dtype=np.uint8)
                R = np.asarray(z['R'], dtype=np.int32)
                H = np.asarray(z['H'], dtype=np.int32)
            topics_a = [topics_all[i] for i in a_idx]
            y_a = y[a_idx]
            R_a = R[a_idx]
            H_a = H[a_idx]
            digest = fingerprint({
                'domain': domain, 'fold': f, 'topics': topics_a,
                'y_sha': hashlib.sha256(y_a.tobytes()).hexdigest(),
                'R_sha': hashlib.sha256(R_a.tobytes()).hexdigest(),
                'H_sha': hashlib.sha256(H_a.tobytes()).hexdigest(),
            })
            need_write = True
            if path.is_file() and meta_path.is_file():
                try:
                    meta = read_json(meta_path)
                    if (meta.get('digest') == digest and meta.get('npz_sha256') == sha256_file(path)
                            and meta.get('schema') == 'top100-ablation-a-label-view-v1'):
                        need_write = False
                except Exception:  # noqa: BLE001
                    need_write = True
            if need_write:
                atomic_npz(path, topics=np.asarray(topics_a, dtype=str), y=y_a, R=R_a, H=H_a)
                atomic_json(meta_path, {
                    'schema': 'top100-ablation-a-label-view-v1',
                    'domain': domain, 'fold': f, 'turns_A': len(topics_a),
                    'conversations_A': len(set(convs[i] for i in a_idx)),
                    'source_label_sha256': sha256_file(src_path),
                    'digest': digest, 'npz_sha256': sha256_file(path),
                    'created_utc': utc_now(), 'note': '仅含 A 侧（fold != f）Train 标签行',
                })
            fold_report[domain] = {'turns_A': len(topics_a), 'digest': digest}
        out['folds'][str(f)] = fold_report
    atomic_json(root / 'checks' / 'a_label_views.json', out)
    return out


def stage_fit_score(root: Path, cfg: dict, cfg_path: str | Path | None = None, *,
                    ids: Sequence[str] | None = None, priority: str | None = None,
                    batch: str | None = None, fold: int | None = None,
                    domains: Sequence[str] | None = None, device: str = 'cuda',
                    dry_run: bool = False, resume: bool = True) -> dict:
    enforce_offline_env()
    if not cfg.get('_config_path'):
        cfg = dict(cfg)
        cfg['_config_path'] = str(cfg_path or DEFAULT_CONFIG)
    C.validate_config(cfg)
    rows = C.select_rows(cfg, ids=ids, priority=priority, batch=batch)
    rows = [r for r in rows if r.get('compute') in ('adapter_refit', 'ranker_refit')]
    if not rows:
        raise ValueError('fit-score 未选中 adapter_refit / ranker_refit 条件')
    domains = list(domains) if domains else list(cfg['domains'])
    n_folds = int(cfg.get('folds', {}).get('n', 5))
    folds = [int(fold)] if fold is not None else list(range(n_folds))
    if dry_run:
        plan = []
        for row in rows:
            params = C.resolve_params(cfg, row)
            for f in folds:
                plan.append({
                    'id': row['id'], 'compute': row['compute'], 'fold': f,
                    'policy': params.get('negative_policy'),
                    'adapter_seed': params.get('adapter_seed'),
                    'ranker_ablation': params.get('ranker_ablation'),
                    'device': device,
                    'planned_outputs': [
                        str(root / 'scores' / str(row['id'])),
                        str(root / 'models' / str(row['id'])),
                    ],
                })
        return {'stage': 'fit-score', 'dry_run': True, 'root': str(root), 'tasks': plan}
    _load_manifest(root)
    _ensure_dirs(root)
    gpu_meta = check_gpu_allowed(cfg) if str(device).startswith('cuda') else {'device': device}
    _ensure_a_label_views(root, cfg)
    results: dict[str, Any] = {}
    for row in rows:
        rid = str(row['id'])
        params = C.resolve_params(cfg, row)
        compute = str(row['compute'])
        group = str(row.get('group'))
        for f in folds:
            key = f'fit__{rid}__fold{f}'
            prev = _read_task(root, key)
            sig = fingerprint({
                'task': key, 'params': params, 'config': C.config_canonical_sha(cfg),
                'source_folds': cfg['source']['S']['folds_sha256'],
                'code_sha': git_sha(), 'fold': f, 'group': group,
            })
            if resume and prev and prev.get('status') == 'ok' and prev.get('signature') == sig:
                results[f'{rid}/fold{f}'] = {'status': 'skipped', 'task': prev}
                continue
            started = time.time()
            status = 'running'
            _write_task(root, key, {'status': status, 'row_id': rid, 'fold': f,
                                    'signature': sig, 'started_utc': utc_now(), 'gpu': gpu_meta})
            try:
                if compute == 'adapter_refit':
                    from methods import top100_ablation_adapter as AA
                    policy = str(params['negative_policy'])
                    model_seed = int(params['adapter_seed'])
                    sample_seed = model_seed if group == 'S' else 42
                    train_out = AA.train_adapter_ablation(
                        cfg, C.source_roots(cfg)[0], root, row_id=rid, policy=policy,
                        sample_seed=sample_seed, model_seed=model_seed, fold=f,
                        device=device, resume=resume, domains=domains,
                        a_label_dir=str(root / 'labels_A'))
                    score_out = AA.score_adapter_ablation(
                        cfg, C.source_roots(cfg)[0], root, row_id=rid, policy=policy,
                        sample_seed=sample_seed, model_seed=model_seed, fold=f,
                        domains=domains, device=device, resume=resume)
                    # 五折齐全后合并
                    fold_scores = [root / 'scores' / rid / 'adapter_t' / f'fold{g}' /
                                   f'{domains[0]}.npz' for g in range(n_folds)]
                    merge_out = None
                    if all(p.is_file() for p in fold_scores):
                        merge_out = AA.merge_adapter_scores_ablation(root, cfg, rid, domains)
                    out = {'train': train_out, 'score': score_out, 'merge': merge_out}
                elif compute == 'ranker_refit':
                    from methods import top100_ablation_ranker as AR
                    mode = str(params['ranker_ablation'])
                    out = AR.train_predict_fold(
                        root, cfg, C.source_roots(cfg)[0], rid, mode, f, domains,
                        device=device, resume=resume)
                    fold_scores = [root / 'scores' / rid / 'ranker' / f'fold{g}' /
                                   f'{domains[0]}.npz' for g in range(n_folds)]
                    if all(p.is_file() for p in fold_scores):
                        out['merge'] = AR.merge_ranker_scores(root, cfg, rid, domains)
                else:
                    raise ValueError(f'{rid}: 不支持 fit-score compute={compute}')
                status = 'ok'
                record = {'status': status, 'row_id': rid, 'fold': f, 'signature': sig,
                          'started_utc': utc_now(), 'finished_utc': utc_now(),
                          'seconds': time.time() - started, 'gpu': gpu_meta,
                          'output': out}
                _write_task(root, key, record)
                results[f'{rid}/fold{f}'] = record
                _ledger(root, {'stage': 'fit-score', 'row_id': rid, 'fold': f,
                               'status': 'ok', 'seconds': record['seconds']})
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                record = {'status': 'failed', 'row_id': rid, 'fold': f, 'signature': sig,
                          'started_utc': utc_now(), 'finished_utc': utc_now(),
                          'seconds': time.time() - started, 'error': repr(exc),
                          'traceback': traceback.format_exc()}
                _write_task(root, key, record)
                results[f'{rid}/fold{f}'] = record
                _ledger(root, {'stage': 'fit-score', 'row_id': rid, 'fold': f,
                               'status': 'failed', 'error': repr(exc)})
    return {'stage': 'fit-score', 'root': str(root), 'results': results}


def stage_history(root: Path, cfg: dict, cfg_path: str | Path | None = None, *,
                  variants: Sequence[str] = ('none', 'last'), kinds: Sequence[str] = ('plain', 'lora'),
                  domains: Sequence[str] | None = None, device: str = 'cuda',
                  dry_run: bool = False, resume: bool = True) -> dict:
    enforce_offline_env()
    if not cfg.get('_config_path'):
        cfg = dict(cfg)
        cfg['_config_path'] = str(cfg_path or DEFAULT_CONFIG)
    C.validate_config(cfg)
    domains = list(domains) if domains else list(cfg['domains'])
    if dry_run:
        return {'stage': 'history', 'dry_run': True, 'kinds': list(kinds),
                'variants': list(variants), 'domains': domains, 'device': device}
    _load_manifest(root)
    _ensure_dirs(root)
    gpu_meta = check_gpu_allowed(cfg) if str(device).startswith('cuda') else {'device': device}
    from methods import top100_ablation_history as AH
    out: dict[str, Any] = {'stage': 'history', 'root': str(root), 'gpu': gpu_meta}
    S, R = C.source_roots(cfg)
    if 'plain' in kinds:
        out['plain'] = AH.score_plain_history(
            cfg, S, root, domains=domains, variants=tuple(variants),
            device=device, resume=resume)
    if 'lora' in kinds:
        out['lora'] = AH.score_lora_history(
            cfg, R, root, domains=domains, variants=tuple(variants),
            device=device, resume=resume)
    if hasattr(AH, 'audit_history_invariants'):
        out['audit'] = AH.audit_history_invariants(root, cfg, S, domains)
    _ledger(root, {'stage': 'history', 'status': 'ok', 'variants': list(variants),
                   'kinds': list(kinds), 'domains': domains})
    return out


def stage_cover(root: Path, cfg: dict, cfg_path: str | Path | None = None, *,
                domains: Sequence[str] | None = None, resume: bool = True,
                workers: int = 1, dry_run: bool = False) -> dict:
    enforce_offline_env()
    if not cfg.get('_config_path'):
        cfg = dict(cfg)
        cfg['_config_path'] = str(cfg_path or DEFAULT_CONFIG)
    C.validate_config(cfg)
    domains = list(domains) if domains else list(cfg['domains'])
    if dry_run:
        return {'stage': 'cover', 'dry_run': True, 'domains': domains, 'workers': workers,
                'conditions': [r['id'] for r in C.coverage_rows(cfg)]}
    _load_manifest(root)
    _ensure_dirs(root)
    from retrieval import top100_ablation_retrieval as RT
    S, _ = C.source_roots(cfg)
    out = RT.build_coverage(root, cfg, source_root=S, domains=domains,
                            resume=resume, workers=workers)
    _ledger(root, {'stage': 'cover', 'status': 'ok', 'domains': domains})
    return out


# --------------------------------------------------------------------------- seal / evaluate / report

def _check_row_complete_for_seal(root: Path, cfg: Mapping[str, Any], row: Mapping[str, Any],
                                 domains: Sequence[str], expected_turns: int) -> tuple[bool, dict]:
    rid = str(row['id'])
    sig = C.row_signature(cfg, row)
    row_meta_path = root / 'oof' / rid / 'row_meta.json'
    if not row_meta_path.is_file():
        return False, {'reason': 'missing_row_meta'}
    try:
        row_meta = read_json(row_meta_path)
    except Exception as exc:  # noqa: BLE001
        return False, {'reason': f'row_meta_parse:{exc!r}'}
    if row_meta.get('status') != 'complete':
        return False, {'reason': f'row_status={row_meta.get("status")}',
                       'domains_failed': row_meta.get('domains_failed')}
    if row_meta.get('row_signature') != sig:
        return False, {'reason': 'row_signature_changed'}
    legacy = C.legacy_config(cfg)
    total_turns = 0
    total_convs = 0
    folds_seen: set[int] = set()
    for d in domains:
        if not _row_meta_ok(root, cfg, row, d, sig, require_current_code=False):
            return False, {'reason': f'missing_or_invalid_domain:{d}'}
        expected_domain_rows = J.queries(d, 'train', legacy)
        expected_n = len(expected_domain_rows)
        expected_convs = len({str(r['conversation']) for r in expected_domain_rows})
        with np.load(root / 'oof' / rid / f'{d}.npz', allow_pickle=False) as z:
            topics = [str(x) for x in np.asarray(z['topics']).tolist()]
            conv = [str(x) for x in np.asarray(z['conversation']).tolist()]
            fold = np.asarray(z['fold'], dtype=np.int64)
            order = np.asarray(z['order_local'], dtype=np.int64)
            nn = len(topics)
            if nn != expected_n:
                return False, {'reason': f'domain_turns:{d}:{nn}!={expected_n}'}
            if len(set(topics)) != nn or len(fold) != nn or len(conv) != nn:
                return False, {'reason': f'topic_dup_or_fold_len:{d}'}
            if len(set(conv)) != expected_convs:
                return False, {'reason': f'domain_conversations:{d}:{len(set(conv))}!={expected_convs}'}
            folds_seen.update(int(x) for x in fold.tolist())
            arange = np.arange(C.BASE_DEPTH, dtype=np.int64)
            for i in range(nn):
                if not np.array_equal(np.sort(order[i]), arange):
                    return False, {'reason': f'order_not_permutation:{d}/{topics[i]}'}
        trec_lines = sum(1 for line in (root / 'oof' / rid / f'{d}.trec').open(encoding='utf-8')
                         if line.strip())
        if trec_lines != nn * C.BASE_DEPTH:
            return False, {'reason': f'trec_line_count:{d}:{trec_lines}'}
        total_turns += nn
        total_convs += expected_convs
    if total_turns != expected_turns:
        return False, {'reason': f'total_turns={total_turns}!={expected_turns}'}
    expected_convs_total = int(cfg['ablation'].get('conversations', 496))
    if total_convs != expected_convs_total:
        return False, {'reason': f'total_conversations={total_convs}!={expected_convs_total}'}
    n_folds_cfg = int(cfg.get('folds', {}).get('n', 5))
    if folds_seen != set(range(n_folds_cfg)):
        return False, {'reason': f'fold_coverage={sorted(folds_seen)}'}
    return True, {'row_signature': sig, 'turns': total_turns, 'conversations': total_convs,
                  'domains': list(domains)}


def stage_seal(root: Path, cfg: dict, cfg_path: str | Path | None = None, *,
               batch: str | None = None, ids: Sequence[str] | None = None,
               dry_run: bool = False) -> dict:
    enforce_offline_env()
    if not cfg.get('_config_path'):
        cfg = dict(cfg)
        cfg['_config_path'] = str(cfg_path or DEFAULT_CONFIG)
    C.validate_config(cfg)
    if not batch and not ids:
        raise ValueError('seal 需要 --batch 或 --ids')
    rows = C.select_rows(cfg, ids=ids, batch=batch)
    if not rows:
        raise ValueError('seal 未选中条件')
    batch_name = str(batch or 'custom')
    domains = list(cfg['domains'])
    expected_turns = int(cfg['ablation']['turns'])
    if dry_run:
        return {'stage': 'seal', 'dry_run': True, 'batch': batch_name,
                'ids': [r['id'] for r in rows], 'domains': domains}
    _load_manifest(root)
    _ensure_dirs(root)
    seal_path = root / 'seals' / f'{batch_name}.json'
    if seal_path.is_file():
        from evaluation import top100_ablation as EV
        seal = EV.verify_ablation_seal(root, cfg, batch_name, require=True)
        requested = [str(r['id']) for r in rows]
        missing = [m for m in requested if m not in seal.get('methods', [])]
        if missing:
            raise RuntimeError(f'封存 {batch_name} 已存在且不覆盖；缺少请求条件 {missing}')
        return {'stage': 'seal', 'batch': batch_name, 'seal_path': str(seal_path),
                'status': 'already_sealed', 'methods': seal.get('methods'), 'excluded': seal.get('excluded')}
    complete: list[dict] = []
    excluded: list[dict] = []
    for row in rows:
        ok, detail = _check_row_complete_for_seal(root, cfg, row, domains, expected_turns)
        if ok:
            complete.append({'row': row, 'detail': detail})
        else:
            excluded.append({'id': row['id'], 'detail': detail})
    if not complete:
        raise RuntimeError(f'批次 {batch_name} 没有完整条件可供封存; excluded={excluded}')
    files: dict[str, dict[str, dict]] = {}
    counts_methods: dict[str, dict] = {}
    total_trec = 0
    for item in complete:
        row = item['row']
        rid = str(row['id'])
        files[rid] = {}
        trec_total = 0
        turns_total = 0
        for d in domains:
            for name in (f'{d}.npz', f'{d}.trec'):
                p = root / 'oof' / rid / name
                rel = f'oof/{rid}/{name}'
                files[rid][name] = {'path': rel, 'bytes': p.stat().st_size,
                                    'sha256': sha256_file(p)}
            with np.load(root / 'oof' / rid / f'{d}.npz', allow_pickle=False) as z:
                nn = len(z['topics'])
            turns_total += nn
            trec_total += nn * C.BASE_DEPTH
        counts_methods[rid] = {'turns': turns_total, 'trec_records': trec_total}
        total_trec += trec_total
    seal = {
        'schema': SCHEMA_SEAL,
        'batch': batch_name,
        'created_utc': utc_now(),
        'git_sha': git_sha(),
        'config_path': str(cfg.get('_config_path')),
        'config_raw_sha256': C.config_raw_sha(cfg=cfg),
        'config_canonical_sha256': C.config_canonical_sha(cfg),
        'source_folds_sha256': cfg['source']['S']['folds_sha256'],
        'methods': [str(x['row']['id']) for x in complete],
        'files': files,
        'counts': {
            'methods': len(complete),
            'turns_per_method': expected_turns,
            'trec_records_per_method': expected_turns * C.BASE_DEPTH,
            'by_method': counts_methods,
            'total_trec_records': total_trec,
        },
        'excluded': excluded,
        'manifest_sha256': sha256_file(root / 'manifest.json'),
        'source_audit_sha256': sha256_file(root / 'checks' / 'sources.json')
        if (root / 'checks' / 'sources.json').is_file() else None,
    }
    atomic_json(seal_path, seal)
    try:
        os.chmod(seal_path, 0o444)
    except OSError:
        pass
    from evaluation import top100_ablation as EV
    verified = EV.verify_ablation_seal(root, cfg, batch_name, require=True)
    _ledger(root, {'stage': 'seal', 'batch': batch_name, 'status': 'ok',
                   'methods': seal['methods'], 'excluded': seal['excluded'],
                   'seal_sha256': sha256_file(seal_path)})
    return {'stage': 'seal', 'batch': batch_name, 'seal_path': str(seal_path),
            'methods': seal['methods'], 'excluded': seal['excluded'], 'verified': True}


def stage_evaluate(root: Path, cfg: dict, cfg_path: str | Path | None = None, *,
                   batch: str | None = None, dry_run: bool = False,
                   use_pytrec: Any = 'auto', update_reports: bool = True) -> dict:
    enforce_offline_env()
    if not cfg.get('_config_path'):
        cfg = dict(cfg)
        cfg['_config_path'] = str(cfg_path or DEFAULT_CONFIG)
    C.validate_config(cfg)
    if dry_run:
        return {'stage': 'evaluate', 'dry_run': True, 'batch': batch}
    _load_manifest(root)
    _ensure_dirs(root)
    from evaluation import top100_ablation as EV
    batches = [str(batch)] if batch else [
        p.stem for p in sorted((root / 'seals').glob('*.json')) if not p.name.startswith('.')]
    if not batches:
        raise RuntimeError('没有已封存批次可评测；请先运行 seal')
    batch_results = {}
    for b in batches:
        batch_results[b] = EV.evaluate_batch(root, cfg, b, use_pytrec=use_pytrec)
    completed = EV.load_completed(root, cfg)
    contrasts = EV.pair_statistics(root, cfg, completed, use_pytrec=use_pytrec)
    anchors = None
    if hasattr(EV, 'verify_anchors'):
        anchors = EV.verify_anchors(root, cfg, completed)
    result = {'stage': 'evaluate', 'root': str(root), 'batches': batch_results,
              'completed': sorted(completed), 'contrasts': contrasts, 'anchors': anchors}
    atomic_json(root / 'audit' / 'evaluate_last.json', result)
    if update_reports:
        from evaluation import top100_ablation_report as RP
        try:
            reports = RP.write_all_reports(root, cfg, completed=completed, contrasts=contrasts)
            result['reports'] = reports
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            result['reports_error'] = repr(exc)
    _ledger(root, {'stage': 'evaluate', 'status': 'ok', 'batches': batches,
                   'completed': sorted(completed)})
    return result


def stage_report(root: Path, cfg: dict, cfg_path: str | Path | None = None, *,
                 dry_run: bool = False) -> dict:
    enforce_offline_env()
    if not cfg.get('_config_path'):
        cfg = dict(cfg)
        cfg['_config_path'] = str(cfg_path or DEFAULT_CONFIG)
    C.validate_config(cfg)
    if dry_run:
        return {'stage': 'report', 'dry_run': True, 'root': str(root)}
    _load_manifest(root)
    from evaluation import top100_ablation as EV
    from evaluation import top100_ablation_report as RP
    completed = EV.load_completed(root, cfg)
    contrasts = EV.pair_statistics(root, cfg, completed)
    out = RP.write_all_reports(root, cfg, completed=completed, contrasts=contrasts)
    _ledger(root, {'stage': 'report', 'status': 'ok'})
    return {'stage': 'report', 'root': str(root), 'outputs': out}


def stage_bench(root: Path, cfg: dict, cfg_path: str | Path | None = None, *,
                conditions: Sequence[str] | None = None, device: str = 'cpu',
                dry_run: bool = False, resume: bool = True,
                max_conversations: int | None = None) -> dict:
    enforce_offline_env()
    if not cfg.get('_config_path'):
        cfg = dict(cfg)
        cfg['_config_path'] = str(cfg_path or DEFAULT_CONFIG)
    C.validate_config(cfg)
    if dry_run:
        return {'stage': 'bench', 'dry_run': True,
                'conditions': list(conditions or cfg.get('benchmark', {}).get('conditions', [])),
                'device': device, 'max_conversations': max_conversations}
    _load_manifest(root)
    _ensure_dirs(root)
    if str(device).startswith('cuda') and not dry_run:
        check_gpu_allowed(cfg)
    from evaluation import top100_ablation_bench as BN
    out = BN.run_benchmark(
        root, cfg, conditions=conditions, device=device, resume=resume,
        dry_run=dry_run, max_conversations=max_conversations)
    _ledger(root, {'stage': 'bench', 'status': 'ok', 'conditions': conditions,
                   'device': device})
    return {'stage': 'bench', 'root': str(root), 'result': out}


# --------------------------------------------------------------------------- CLI

def _resolve_root(value: str | None) -> Path:
    if value:
        return _root_path(value)
    stamp = time.strftime('%Y%m%d', time.gmtime())
    short = (git_sha() or 'local')[:7]
    return (REPO / f'{C.ROOT_PREFIX}-{stamp}-{short}').resolve()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='RETECO 2a 最佳方案消融流水线（Train OOF，禁止 Dev）')
    p.add_argument('--config', default=None)
    p.add_argument('--root', default=None)
    p.add_argument('--stage', required=True, choices=STAGES)
    p.add_argument('--ids', nargs='+', default=None)
    p.add_argument('--priority', default=None)
    p.add_argument('--group', default=None)
    p.add_argument('--batch', default=None)
    p.add_argument('--fold', type=int, default=None)
    p.add_argument('--domains', nargs='+', default=None)
    p.add_argument('--variants', nargs='+', default=['none', 'last'])
    p.add_argument('--kinds', nargs='+', default=['plain', 'lora'])
    p.add_argument('--device', default='cpu')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--require-gpu', action='store_true')
    p.add_argument('--skip-replay', action='store_true')
    p.add_argument('--shallow-source-hash', action='store_true')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--conditions', nargs='+', default=None)
    p.add_argument('--max-conversations', type=int, default=None)
    p.add_argument('--no-report', action='store_true')
    p.add_argument('--skip-pytrec', action='store_true')
    return p


def main(argv: Sequence[str] | None = None) -> int:
    enforce_offline_env()
    args = build_parser().parse_args(argv)
    cfg_path = Path(args.config) if args.config else DEFAULT_CONFIG
    cfg = C.load_config(cfg_path)
    root = _resolve_root(args.root)
    # 禁止把新产物写进只读来源根
    S, R = C.source_roots(cfg)
    for src in (S, R):
        try:
            root.relative_to(src.resolve())
            raise SystemExit(f'拒绝将新运行根 {root} 写入只读来源 {src}')
        except ValueError:
            pass
        try:
            src.relative_to(root)
            raise SystemExit(f'拒绝让新运行根 {root} 包含只读来源 {src}')
        except ValueError:
            pass
    use_pytrec: Any = None if args.skip_pytrec else 'auto'
    if args.stage == 'preflight':
        out = stage_preflight(root, cfg, cfg_path, dry_run=args.dry_run,
                              require_gpu=args.require_gpu,
                              deep_source_hash=not args.shallow_source_hash,
                              skip_replay=args.skip_replay)
    elif args.stage == 'predict':
        out = stage_predict(root, cfg, cfg_path, ids=args.ids, priority=args.priority,
                            group=args.group, batch=args.batch, domains=args.domains,
                            dry_run=args.dry_run, resume=args.resume)
    elif args.stage == 'fit-score':
        out = stage_fit_score(root, cfg, cfg_path, ids=args.ids, priority=args.priority,
                              batch=args.batch, fold=args.fold, domains=args.domains,
                              device=args.device, dry_run=args.dry_run, resume=args.resume)
    elif args.stage == 'history':
        out = stage_history(root, cfg, cfg_path, variants=args.variants, kinds=args.kinds,
                            domains=args.domains, device=args.device,
                            dry_run=args.dry_run, resume=args.resume)
    elif args.stage == 'seal':
        out = stage_seal(root, cfg, cfg_path, batch=args.batch, ids=args.ids,
                         dry_run=args.dry_run)
    elif args.stage == 'evaluate':
        out = stage_evaluate(root, cfg, cfg_path, batch=args.batch, dry_run=args.dry_run,
                             use_pytrec=use_pytrec, update_reports=not args.no_report)
    elif args.stage == 'report':
        out = stage_report(root, cfg, cfg_path, dry_run=args.dry_run)
    elif args.stage == 'cover':
        out = stage_cover(root, cfg, cfg_path, domains=args.domains,
                          resume=args.resume, workers=args.workers, dry_run=args.dry_run)
    elif args.stage == 'bench':
        out = stage_bench(root, cfg, cfg_path, conditions=args.conditions,
                          device=args.device, dry_run=args.dry_run,
                          resume=args.resume, max_conversations=args.max_conversations)
    elif args.stage == 'all':
        out = {
            'preflight': stage_preflight(root, cfg, cfg_path, dry_run=args.dry_run,
                                         require_gpu=args.require_gpu,
                                         deep_source_hash=not args.shallow_source_hash,
                                         skip_replay=args.skip_replay),
            'predict': stage_predict(root, cfg, cfg_path, batch='P0',
                                     domains=args.domains, dry_run=args.dry_run,
                                     resume=args.resume),
            'seal': stage_seal(root, cfg, cfg_path, batch='P0', dry_run=args.dry_run),
            'evaluate': stage_evaluate(root, cfg, cfg_path, batch='P0',
                                       dry_run=args.dry_run, use_pytrec=use_pytrec,
                                       update_reports=not args.no_report),
        }
    else:
        raise SystemExit(f'未知 stage: {args.stage}')
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
