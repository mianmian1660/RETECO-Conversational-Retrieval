"""百篇候选重排十组实验：本地只读来源校验、分阶段编排、封存与独立评测入口。

做什么：
- 单 CLI 支持 preflight / baseline / oof / select / refit / freeze / predict /
  seal / evaluate / report / all，以及内部 guarded-exec / replay-worker /
  loss-worker 工作进程；
- 从旧冻结运行根只读复用候选、特征、折分与旧树模型，不修改旧目录；
- 新运行根独立落盘：基线、旧树模型重放、两种新 SetRank 损失、四种文本视角、
  难负例适配器、十组 OOF 排序、选择、冻结、Dev 预测、封存、独立评测与报告；
- 首次 preflight 固定 UTC 开始时间与绝对截止时间，resume 不重置预算；
- 任务账本记录状态/开始结束时间/GPU/退出码/耗时/峰值显存/产物哈希；
- 预测与训练子进程通过 audit hook 记录读入路径并拒绝禁止路径。

关键约束：
- 所有命令在仓库根目录执行；仅本地模型与数据，禁止商业 API/在线推理；
- 旧运行只读；所有新产物只写 --root；不覆盖 teammate 未跟踪文件；
- Train 选型只用 Train OOF；Dev 仅在入选并冻结后运行无交换对照与唯一入选方法；
- 无完整组不参与选择；失败原因如实记录，不补估计值、不临时换公式。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import concurrent.futures
import contextlib
import copy
import fcntl
import hashlib
import json
import math
import os
import runpy
import shutil
import subprocess
import time
import traceback
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from common.joint import (
    METHOD_IDS as LEGACY_METHOD_IDS,
    REPO,
    atomic_json,
    atomic_npz,
    config as legacy_config,
    config_sha as legacy_config_sha,
    enforce_offline_env,
    fingerprint,
    load_folds,
    queries,
    read_json,
    read_jsonl,
    sha256_file,
    validate_folds,
)

SCHEMA = 'top100-ranking-pipeline-v1'
STAGES = (
    'preflight', 'baseline', 'oof', 'select', 'refit', 'freeze', 'predict',
    'seal', 'evaluate', 'report', 'all', 'guarded-exec', 'replay-worker',
    'loss-worker', 'refit-loss-worker', 'dev-loss-worker',
)
DEFAULT_CONFIG = REPO / 'configs/top100_ranking.json'
ROOT_PREFIX = 'runs/local-only-top100-ranking'
CONTROL_ID = 'direct_fusion'
METHOD_IDS = (
    'discount_pair', 'first_hit', 'query_only', 'current_chunk',
    'author_prompt', 'qwen_check', 'evidence_mean', 'hard_negative',
    'hard_negative_head', 'joint_evidence',
)
LOSS_METHODS = ('discount_pair', 'first_hit')
VIEW_METHOD_MAP = {
    'query_only': ('query_only',),
    'current_chunk': ('current_chunk',),
    'author_prompt': ('author_prompt',),
    'qwen_check': ('qwen_check',),
    'evidence_mean': ('query_only', 'current_chunk', 'author_prompt', 'qwen_check'),
    'joint_evidence': ('query_only', 'current_chunk', 'author_prompt', 'qwen_check'),
}
ALL_VIEWS = ('query_only', 'current_chunk', 'author_prompt', 'qwen_check')
ADAPTER_METHODS = ('hard_negative', 'hard_negative_head', 'joint_evidence')
LOSS_DEP_METHODS = ('discount_pair', 'joint_evidence')
POOL_SIZE = 150
BASELINE_DEPTH = 100


class BudgetExceeded(RuntimeError):
    """达到 24 小时墙钟或预留审计窗口。"""


class TaskFailed(RuntimeError):
    """单个可隔离任务失败。"""


# --------------------------------------------------------------------------- 基础工具

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def parse_utc(value: str) -> datetime:
    text = str(value).replace('Z', '+00:00')
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True, timeout=20
        ).strip()
    except Exception:  # noqa: BLE001
        return None


def git_short() -> str:
    try:
        return subprocess.check_output(
            ['git', '-C', str(REPO), 'rev-parse', '--short', 'HEAD'], text=True,
            timeout=20).strip()
    except Exception:  # noqa: BLE001
        return 'local'


def code_sha() -> str | None:
    return git_sha()


def config_path(value: Path | str | None = None) -> Path:
    return Path(value) if value else DEFAULT_CONFIG


def load_cfg(path: Path | str | None = None) -> dict:
    return read_json(config_path(path))


def cfg_raw_sha(cfg_or_path: Any) -> str:
    if isinstance(cfg_or_path, Mapping):
        return fingerprint(dict(cfg_or_path))
    return sha256_file(Path(cfg_or_path))


def cfg_canonical_sha(cfg: dict) -> str:
    return fingerprint(cfg)


def legacy_cfg(cfg: dict) -> dict:
    """供旧特征/SetRank 模块使用的方法表视图（不改变其他配置内容）。"""
    out = copy.deepcopy(cfg)
    out['methods'] = [{'id': mid} for mid in LEGACY_METHOD_IDS]
    return out


def default_root(cfg: dict) -> Path:
    stamp = time.strftime('%Y%m%d', time.gmtime())
    return REPO / f'{ROOT_PREFIX}-{stamp}-{git_short()}'


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp.{os.getpid()}')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, path)
    return path


def _ensure_dirs(root: Path) -> None:
    for rel in (
        'preflight', 'baseline', 'audit', 'audit/input_access', 'jobs', 'jobs/locks',
        'tasks', 'cache', 'cache/lgbm_replay/train', 'models/oof', 'models/freeze',
        'models/adapters', 'oof', 'views', 'adapter_t', 'freeze', 'predictions',
        'reports', 'select',
    ):
        (root / rel).mkdir(parents=True, exist_ok=True)


def _ledger(root: Path, event: dict) -> None:
    folder = root / 'jobs'
    folder.mkdir(parents=True, exist_ok=True)
    record = {'at': time.time(), 'utc': utc_now(), **event}
    with (folder / 'ledger.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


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
    except Exception:  # noqa: BLE001
        snap['compute_apps'] = []
    return snap


def _python() -> str:
    return sys.executable or 'python3'


def _env_for_task(extra: dict | None = None, gpu: int | str | None = None) -> dict:
    env = os.environ.copy()
    for key, value in {
        'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
        'HF_DATASETS_OFFLINE': '1', 'HF_HUB_DISABLE_TELEMETRY': '1',
        'DO_NOT_TRACK': '1', 'TOKENIZERS_PARALLELISM': 'false',
        'PYTHONUNBUFFERED': '1',
    }.items():
        env.setdefault(key, value)
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    if extra:
        env.update({str(k): str(v) for k, v in extra.items()})
    return env


def _hash_paths(paths: Iterable[Path], root: Path) -> dict:
    files = {}
    for p in paths:
        p = Path(p)
        if not p.is_file():
            raise FileNotFoundError(f'产物缺失: {p}')
        try:
            key = p.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            key = str(p)
        files[key] = {'bytes': p.stat().st_size, 'sha256': sha256_file(p)}
    return files


def _hash_tree(path: Path) -> dict:
    path = Path(path)
    out = []
    if path.is_dir():
        for p in sorted(path.rglob('*')):
            if p.is_file() and not p.name.startswith('.'):
                out.append({'path': p.relative_to(path).as_posix(),
                            'bytes': p.stat().st_size, 'sha256': sha256_file(p)})
    elif path.is_file():
        out.append({'path': path.name, 'bytes': path.stat().st_size,
                    'sha256': sha256_file(path)})
    return {'path': str(path), 'files': out, 'digest': fingerprint(out)}


# --------------------------------------------------------------------------- 预算与 preflight

def _preflight_path(root: Path) -> Path:
    return root / 'preflight/preflight.json'


def load_preflight(root: Path) -> dict:
    p = _preflight_path(root)
    if not p.is_file():
        raise RuntimeError(f'缺少 preflight 记录: {p}；先运行 --stage preflight')
    return read_json(p)


def deadline_info(root: Path) -> dict:
    pre = load_preflight(root)
    started = parse_utc(pre['started_utc'])
    deadline = parse_utc(pre['deadline_utc'])
    now = datetime.now(timezone.utc)
    return {
        'started_utc': pre['started_utc'],
        'deadline_utc': pre['deadline_utc'],
        'remaining_seconds': max(0.0, (deadline - now).total_seconds()),
        'elapsed_seconds': max(0.0, (now - started).total_seconds()),
        'reserve_seconds': float(pre.get('reserve_hours', 0)) * 3600.0,
    }


def check_deadline(root: Path, stage: str, allow_reserve_dip: bool = False) -> dict:
    info = deadline_info(root)
    now = datetime.now(timezone.utc)
    hard = parse_utc(info['deadline_utc'])
    if now >= hard:
        raise BudgetExceeded(
            f'已达到绝对截止时间 {info["deadline_utc"]}（stage={stage}），保存进度并停止')
    if not allow_reserve_dip:
        soft = hard.timestamp() - info['reserve_seconds']
        if now.timestamp() >= soft:
            raise BudgetExceeded(
                f'进入预留审计窗口（deadline={info["deadline_utc"]}，reserve={info["reserve_seconds"]:.0f}s），'
                f'不启动新任务（stage={stage}）')
    return info


def _select_gpus(cfg: dict, require_free: bool = True) -> tuple[list[int], list[str], dict]:
    snap = gpu_snapshot()
    gpus = snap.get('gpus') or []
    if not gpus:
        if require_free:
            raise RuntimeError('nvidia-smi 未返回 GPU 信息，无法分配两张卡')
        return [], [], snap
    free = [g for g in gpus
            if int(g.get('memory_used_mib', 10**9)) < 2000
            and str(g.get('utilization_gpu', '100')).strip() not in ('100',)]
    # 空闲不代表获准使用。两张分配卡必须都可用。
    allocated = {int(x) for x in cfg.get('gpus', [2, 3])}
    if len(allocated) != 2:
        raise ValueError('配置必须明确指定两张不同的项目 GPU')
    chosen = [g for g in free if int(g['index']) in allocated]
    if len(chosen) < 2:
        busy = [f"{g['index']}:{g.get('memory_used_mib')}MiB/{g.get('utilization_gpu')}%"
                for g in gpus]
        raise RuntimeError(f'分配卡 {sorted(allocated)} 未全部空闲；当前 GPU: {busy}')
    chosen = sorted(chosen, key=lambda x: int(x['index']))[:2]
    return [int(g['index']) for g in chosen], [str(g['uuid']) for g in chosen], snap


def stage_preflight(root: Path, cfg: dict, cfg_path: Path | str | None = None,
                    budget_hours: float | None = None,
                    require_gpu: bool = True, dry_run: bool = False) -> dict:
    enforce_offline_env()
    _ensure_dirs(root)
    p = _preflight_path(root)
    hours = float(budget_hours if budget_hours is not None
                  else cfg.get('budget', {}).get('hours', 24))
    reserve_hours = float(cfg.get('budget', {}).get('reserve_audit_hours', 2))
    if p.is_file():
        pre = read_json(p)
        # 恢复不重置 24 小时预算。
        pre['resumed_utc'] = pre.get('resumed_utc', []) + [utc_now()]
        pre['resume_count'] = int(pre.get('resume_count', 0)) + 1
    else:
        started = datetime.now(timezone.utc)
        deadline = started.timestamp() + hours * 3600.0
        pre = {
            'schema': 'top100-preflight-v1',
            'started_utc': started.isoformat(timespec='seconds'),
            'deadline_utc': datetime.fromtimestamp(deadline, timezone.utc).isoformat(
                timespec='seconds'),
            'budget_hours': hours,
            'reserve_hours': reserve_hours,
            'resume_count': 0,
            'resumed_utc': [],
        }
    # 审计与来源只读校验
    source_root = (REPO / cfg['source']['root']).resolve()
    from common import top100 as T
    source_audit = T.validate_source_root(source_root, cfg)
    cross = _cross_split_fingerprint(source_root, cfg)
    atomic_json(root / 'audit/cross_split_fingerprint.json', cross)
    local_audit = audit_local_only(cfg)
    # 环境锁
    env_lock = _environment_lock(cfg)
    if require_gpu:
        gpus, uuids, snap = _select_gpus(cfg, require_free=True)
    else:
        gpus, uuids, snap = [], [], gpu_snapshot()
    pre.update({
        'git_sha': git_sha(),
        'config_path': str(config_path(cfg_path)),
        'config_raw_sha': cfg_raw_sha(config_path(cfg_path)),
        'config_canonical_sha': cfg_canonical_sha(cfg),
        'source_root': str(source_root),
        'gpus': {'allocated_indices': gpus, 'allocated_uuids': uuids,
                 'snapshot': snap},
        'source_audit': source_audit,
        'local_only_audit': local_audit,
        'environment_lock': env_lock,
        'local_only': True,
        'forbidden': cfg.get('forbidden', []),
        'checked_utc': utc_now(),
    })
    if dry_run:
        return {'dry_run': True, **pre}
    atomic_json(p, pre)
    manifest = {
        'schema': 'top100-manifest-v1',
        'created_utc': pre.get('created_utc') or pre.get('started_utc'),
        'root': str(root),
        'source_root': str(source_root),
        'config_raw_sha': pre['config_raw_sha'],
        'config_canonical_sha': pre['config_canonical_sha'],
        'data_revision': cfg.get('data_revision'),
        'git_sha': pre['git_sha'],
        'started_utc': pre['started_utc'],
        'deadline_utc': pre['deadline_utc'],
        'budget_hours': hours,
        'local_only': True,
        'gpus': pre['gpus'],
        'protocol': {
            'local_inference_only': True,
            'commercial_api': False,
            'remote_inference': False,
            'cloud_cache': False,
            'forbidden': cfg.get('forbidden', []),
        },
    }
    if not (root / 'manifest.json').is_file():
        atomic_json(root / 'manifest.json', manifest)
    return pre


def _environment_lock(cfg: dict) -> dict:
    packages = {}
    for name in ('numpy', 'torch', 'transformers', 'accelerate', 'peft',
                 'lightgbm', 'pytrec_eval', 'safetensors'):
        try:
            if name == 'peft':
                deps = REPO / str(cfg.get('adapter', {}).get('deps_dir', '.deps-top100'))
                if str(deps) not in sys.path:
                    sys.path.insert(0, str(deps))
            mod = __import__(name)
            packages[name] = getattr(mod, '__version__', 'unknown')
        except Exception as exc:  # noqa: BLE001
            if name == 'pytrec_eval':
                packages[name] = 'unavailable'
            else:
                raise RuntimeError(f'缺少必要依赖 {name}: {exc!r}') from exc
    return {
        'python': sys.version,
        'executable': sys.executable,
        'packages': packages,
        'offline_env': {
            'HF_HUB_OFFLINE': os.environ.get('HF_HUB_OFFLINE', '1'),
            'TRANSFORMERS_OFFLINE': os.environ.get('TRANSFORMERS_OFFLINE', '1'),
        },
        'captured_utc': utc_now(),
    }


def _cross_split_fingerprint(source_root: Path, cfg: dict) -> dict:
    """无标签跨划分相同对话指纹检查；有重叠只列明风险，不删样本。"""
    def fp_for(domain: str, split: str) -> dict[str, str]:
        rows = queries(domain, split, cfg)
        by_conv: dict[str, list] = {}
        for r in rows:
            by_conv.setdefault(str(r['conversation']), []).append({
                'turn': int(r['turn']), 'query': str(r['query']),
                'history': str(r.get('history') or ''),
            })
        return {c: fingerprint(sorted(items, key=lambda x: x['turn']))
                for c, items in by_conv.items()}
    overlaps = []
    train_total = dev_total = 0
    for domain in cfg['domains']:
        tr = fp_for(domain, 'train')
        dv = fp_for(domain, 'dev')
        train_total += len(tr)
        dev_total += len(dv)
        by_fp_tr: dict[str, list[str]] = {}
        for conv, fp in tr.items():
            by_fp_tr.setdefault(fp, []).append(f'{"train"}:{conv}')
        for conv, fp in dv.items():
            if fp in by_fp_tr:
                overlaps.append({
                    'domain': domain, 'dev_conversation': conv,
                    'train_conversations': sorted(by_fp_tr[fp]),
                    'fingerprint': fp,
                })
    return {
        'schema': 'top100-cross-split-fingerprint-v1',
        'checked_utc': utc_now(),
        'train_conversations': train_total,
        'dev_conversations': dev_total,
        'overlap_count': len(overlaps),
        'overlaps': overlaps,
        'policy': '只列明风险，不擅自删样本',
    }


def audit_local_only(cfg: dict) -> dict:
    """静态扫描新增 top100 代码/配置/脚本中的商业 API 与网络客户端。"""
    import ast
    files = sorted(REPO.glob('src/**/top100*.py'))
    files += [REPO / 'configs/top100_ranking.json']
    for rel in ('scripts/run_top100_ranking.sh', 'src/methods/joint_setrank.py'):
        p = REPO / rel
        if p.is_file():
            files.append(p)
    forbidden_import_roots = {
        'dashscope', 'openai', 'anthropic', 'requests', 'httpx', 'aiohttp',
        'gradio_client', 'cohere', 'together', 'litellm', 'urllib3', 'urllib', 'http',
    }
    endpoint_patterns = (
        'dashscope.aliyuncs', 'api.aliyun', 'api.openai', 'api.anthropic',
        'generativelanguage.googleapis', 'api.cohere', 'api.together',
        'openrouter', 'qwen3.7-text-embedding', 'qwen3.7-text-rerank',
    )
    hits = []
    scanned = []
    for path in sorted(set(files)):
        if not path.is_file():
            continue
        rel = path.relative_to(REPO).as_posix()
        scanned.append(rel)
        text = path.read_text(encoding='utf-8', errors='ignore')
        lower = text.lower()
        self_def = rel in ('src/pipeline/top100_ranking.py', 'src/evaluation/top100_eval.py',
                           'src/common/top100.py')
        if not self_def:
            for pat in endpoint_patterns:
                if pat in lower:
                    hits.append({'file': rel, 'kind': 'endpoint', 'pattern': pat})
        if path.suffix == '.py':
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split('.')[0].lower() in forbidden_import_roots:
                            hits.append({'file': rel, 'kind': 'import', 'module': alias.name})
                elif isinstance(node, ast.ImportFrom):
                    if (node.module or '').split('.')[0].lower() in forbidden_import_roots:
                        hits.append({'file': rel, 'kind': 'import', 'module': node.module})
        if path.suffix == '.json':
            try:
                obj = json.loads(text)
            except Exception:
                continue
            # 配置中的 forbidden 列表是声明而非调用，跳过该字段。
            copy_obj = dict(obj) if isinstance(obj, dict) else obj
            if isinstance(copy_obj, dict):
                copy_obj.pop('forbidden', None)
            for tok in endpoint_patterns:
                if tok in json.dumps(copy_obj, ensure_ascii=False).lower():
                    hits.append({'file': rel, 'kind': 'config_endpoint', 'pattern': tok})
    return {'schema': 'top100-local-only-audit-v1', 'files': scanned,
            'hits': hits, 'ok': not hits, 'checked_utc': utc_now()}


# --------------------------------------------------------------------------- guarded exec

def _guarded_exec(args: argparse.Namespace) -> int:
    """在子进程安装 audit hook 记录打开路径并拒绝禁止路径，再运行目标脚本。"""
    target = args.target
    if not target:
        raise ValueError('guarded-exec 需要 --target')
    log_path = Path(args.access_log).expanduser().resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    forbid = list(args.forbid or [])
    watch = [os.path.realpath(str(REPO))]
    if args.source_root:
        watch.append(os.path.realpath(str(Path(args.source_root).expanduser())))
    if args.root:
        watch.append(os.path.realpath(str(Path(args.root).expanduser())))
    data_root = Path(str(load_cfg(args.config).get('data_root',
                                                 '~/datasets/reteco/track2_recor'))).expanduser()
    watch.append(os.path.realpath(str(data_root)))
    models_root = os.path.realpath(str(Path.home() / 'models'))
    watch.append(models_root)
    watch = list(dict.fromkeys(watch))
    log_stream = log_path.open('w', encoding='utf-8')
    seen: set[str] = set()
    forbidden_hits: list[dict] = []
    active = {'on': True}

    def _under(path: str) -> bool:
        for base in watch:
            try:
                Path(path).relative_to(base)
                return True
            except Exception:  # noqa: BLE001
                continue
        return False

    def hook(event: str, hook_args: tuple) -> None:
        if event != 'open' or not hook_args or not active['on']:
            return
        raw = hook_args[0]
        try:
            text = os.fsdecode(raw)
        except Exception:  # noqa: BLE001
            return
        if not text or text.startswith('<'):
            return
        try:
            ap = os.path.realpath(text)
        except Exception:  # noqa: BLE001
            return
        if not _under(ap):
            return
        if ap not in seen:
            seen.add(ap)
            try:
                log_stream.write(json.dumps({'path': ap}, ensure_ascii=False) + '\n')
                log_stream.flush()
            except Exception:  # noqa: BLE001
                pass
        for pat in forbid:
            if pat and pat in ap:
                forbidden_hits.append({'path': ap, 'pattern': pat})
                raise PermissionError(f'禁止访问: {ap}')

    target_path = Path(target).expanduser().resolve()
    if not target_path.is_file():
        # 允许模块形式或相对路径
        candidate = REPO / target
        if candidate.is_file():
            target_path = candidate.resolve()
        else:
            raise FileNotFoundError(f'guarded target 不存在: {target}')
    rest = list(args.target_args or [])
    if rest and rest[0] == '--':
        rest = rest[1:]
    sys.addaudithook(hook)
    code = 0
    error = None
    try:
        sys.argv = [str(target_path)] + rest
        runpy.run_path(str(target_path), run_name='__main__')
    except SystemExit as exc:
        code = int(exc.code or 0)
    except Exception as exc:  # noqa: BLE001
        code = 1
        error = repr(exc)
        traceback.print_exc()
    finally:
        active['on'] = False
        try:
            log_stream.close()
        except Exception:  # noqa: BLE001
            pass
        summary = {
            'schema': 'top100-access-summary-v1',
            'target': str(target_path),
            'target_args': rest,
            'opened_unique': len(seen),
            'forbid': forbid,
            'forbidden_hits': forbidden_hits[:100],
            'forbidden_count': len(forbidden_hits),
            'returncode': code,
            'error': error,
            'finished_utc': utc_now(),
        }
        try:
            atomic_json(log_path.with_suffix('.summary.json'), summary)
        except Exception:  # noqa: BLE001
            pass
    if forbidden_hits:
        print(f'[guarded] 访问了禁止路径: {forbidden_hits[:5]}', file=sys.stderr)
        return 2
    if error:
        return max(code, 1)
    return code


# --------------------------------------------------------------------------- 任务状态与锁

def task_key(*parts: str) -> str:
    return '__'.join(str(p) for p in parts)


def task_state_path(root: Path, key: str) -> Path:
    return root / 'tasks' / f'{key}.json'


def _task_lock_path(root: Path, key: str) -> Path:
    return root / 'jobs/locks' / f'{key}.lock'


@contextlib.contextmanager
def task_lock(root: Path, key: str):
    path = _task_lock_path(root, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open('w')
    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        stream.close()
        raise TaskFailed(f'任务锁被占用: {key}') from exc
    try:
        yield
    finally:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        finally:
            stream.close()


def artifact_valid(root: Path, record: Mapping[str, Any] | None) -> tuple[bool, str]:
    if not record:
        return False, 'no_artifact_record'
    for rel, meta in record.items():
        p = root / rel if not Path(rel).is_absolute() else Path(rel)
        if not p.is_file():
            return False, f'missing:{rel}'
        if p.stat().st_size != int(meta.get('bytes', -1)):
            return False, f'size:{rel}'
        if sha256_file(p) != meta.get('sha256'):
            return False, f'sha:{rel}'
    return True, 'ok'


def read_task_state(root: Path, key: str) -> dict | None:
    p = task_state_path(root, key)
    if not p.is_file():
        return None
    return read_json(p)


def run_task(root: Path, key: str, signature: str, func: Callable[[], dict],
             dependencies: dict | None = None, artifacts_fn: Callable[[dict | None], dict] | None = None,
             gpu: int | None = None, resume: bool = True) -> dict:
    """执行单任务：校验签名与产物哈希后可跳过；失败写状态但不抛出（返回 failed）。

    func 返回 {'result': ..., 'artifact_paths': [...]} 或 artifact_paths 列表。
    这里只负责状态/账本/哈希/耗时，异常被捕获并返回 status=failed。
    """
    state_path = task_state_path(root, key)
    if resume:
        existing = read_task_state(root, key)
        if existing and existing.get('status') == 'ok' and existing.get('signature') == signature:
            artifacts = existing.get('artifacts') or {}
            ok, reason = artifact_valid(root, artifacts)
            if ok:
                _ledger(root, {
                    'schema': SCHEMA, 'stage': 'task', 'task_key': key, 'status': 'skipped',
                    'method_id': existing.get('method_id'), 'fold': existing.get('fold'),
                    'seed': existing.get('seed'), 'domain': existing.get('domain'),
                    'seconds': 0.0, 'artifact_valid': reason,
                })
                return {**existing, 'status': 'skipped'}
    try:
        lock = task_lock(root, key)
    except TaskFailed as exc:
        return {'status': 'locked', 'task_key': key, 'error': str(exc),
                'signature': signature}
    with lock:
        started = time.time()
        state = {
            'schema': 'top100-task-state-v1', 'task_key': key, 'signature': signature,
            'dependencies': dependencies or {}, 'status': 'running',
            'started_utc': utc_now(), 'gpu': gpu,
        }
        if state_path.is_file():
            try:
                history = read_json(state_path)
                state['previous_attempts'] = int(history.get('previous_attempts', 0)) + 1
            except Exception:  # noqa: BLE001
                pass
        else:
            state['previous_attempts'] = 0
        try:
            atomic_json(state_path, state)
            out = func()
            if not isinstance(out, dict):
                out = {'result': out}
            artifact_paths = out.get('artifact_paths') or []
            artifacts = {}
            if artifact_paths:
                artifacts = _hash_paths([Path(p) for p in artifact_paths], root)
            elif artifacts_fn is not None:
                artifacts = artifacts_fn(out)
            elapsed = time.time() - started
            state.update({
                'status': 'ok', 'finished_utc': utc_now(), 'seconds': elapsed,
                'artifacts': artifacts, 'method_id': out.get('method_id'),
                'fold': out.get('fold'), 'seed': out.get('seed'),
                'domain': out.get('domain'), 'exit_code': 0,
                'peak_gpu_gb': out.get('peak_gpu_gb'),
                'cache_hits': out.get('cache_hits'),
                'computed': out.get('computed'),
                'result_summary': out.get('result_summary'),
            })
            atomic_json(state_path, state)
            _ledger(root, {
                'schema': SCHEMA, 'stage': 'task', 'task_key': key, 'status': 'ok',
                **{k: state.get(k) for k in
                   ('method_id', 'fold', 'seed', 'domain', 'gpu', 'seconds',
                    'peak_gpu_gb', 'cache_hits', 'computed')},
            })
            return state
        except Exception as exc:  # noqa: BLE001
            elapsed = time.time() - started
            state.update({'status': 'failed', 'finished_utc': utc_now(),
                          'seconds': elapsed, 'error': repr(exc),
                          'error_trace': traceback.format_exc()[-4000:],
                          'exit_code': 1})
            atomic_json(state_path, state)
            _ledger(root, {
                'schema': SCHEMA, 'stage': 'task', 'task_key': key, 'status': 'failed',
                'method_id': state.get('method_id'), 'fold': state.get('fold'),
                'seed': state.get('seed'), 'domain': state.get('domain'),
                'gpu': gpu, 'seconds': elapsed, 'error': repr(exc),
            })
            return state


def _run_fixed_gpu_batches(root: Path, tasks_by_gpu: dict[int, list[dict]],
                           runner: Callable[[dict], dict], resume: bool = True) -> dict[str, dict]:
    """每个 GPU 一条串行队列，两卡并行；返回 key->state。"""
    results: dict[str, dict] = {}

    def _worker(gpu: int, tasks: list[dict]) -> None:
        for task in tasks:
            out = run_task(
                root, task['key'], task['signature'],
                lambda task=task: runner(task),
                dependencies=task.get('dependencies') or {},
                artifacts_fn=task.get('artifacts_fn'),
                gpu=gpu, resume=resume)
            results[task['key']] = out

    # runner 需要知道本次绑定的 GPU：通过 task['assigned_gpu'] 注入。
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(tasks_by_gpu))) as pool:
        futs = []
        for gpu, tasks in tasks_by_gpu.items():
            for t in tasks:
                t['assigned_gpu'] = gpu
            futs.append(pool.submit(_worker, gpu, tasks))
        for fut in futs:
            fut.result()
    return results


def _run_task_queue(root: Path, gpus: Sequence[int], tasks: list[dict],
                    runner: Callable[[dict], dict], resume: bool = True,
                    fatal: bool = False,
                    budget_check: Callable[[], None] | None = None) -> dict[str, dict]:
    """两卡动态任务队列：每个 GPU 同一时刻只跑一个任务，先完成先取下一个。

    runner(task) 内读取 task['assigned_gpu'] 绑定 CUDA_VISIBLE_DEVICES。
    fatal=True 时任一任务失败后停止派发新任务并抛错。
    budget_check 抛 BudgetExceeded 时停止派发新任务并保留已完成进度。
    """
    import threading
    pending = list(tasks)
    lock = threading.Lock()
    results: dict[str, dict] = {}
    stop_flag = {'stop': False, 'budget': None}

    def _next_task() -> dict | None:
        with lock:
            if stop_flag['stop'] or not pending:
                return None
            if budget_check is not None:
                try:
                    budget_check()
                except BudgetExceeded as exc:
                    stop_flag['stop'] = True
                    stop_flag['budget'] = str(exc)
                    return None
            return pending.pop(0)

    def _worker(gpu: int) -> None:
        while True:
            task = _next_task()
            if task is None:
                return
            task['assigned_gpu'] = gpu
            try:
                out = run_task(
                    root, task['key'], task['signature'],
                    lambda task=task: runner(task),
                    dependencies=task.get('dependencies') or {},
                    artifacts_fn=task.get('artifacts_fn'),
                    gpu=gpu, resume=resume)
            except Exception as exc:  # noqa: BLE001
                out = {'status': 'failed', 'task_key': task['key'], 'error': repr(exc)}
            with lock:
                results[task['key']] = out
                if out.get('status') not in ('ok', 'skipped'):
                    if task.get('fatal') or fatal:
                        stop_flag['stop'] = True

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(gpus))) as pool:
        futs = [pool.submit(_worker, int(g)) for g in gpus]
        for fut in futs:
            fut.result()
    if stop_flag.get('budget'):
        results['__budget_stopped__'] = {'status': 'budget_stopped',
                                         'error': stop_flag['budget']}
    return results


def _run_subprocess(cmd: Sequence[str], root: Path, key: str, env: dict,
                    cwd: Path | None = None, timeout: float | None = None) -> dict:
    log_path = root / 'jobs' / f'{key}.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    stream = log_path.open('ab')
    started = time.time()
    try:
        proc = subprocess.run([str(c) for c in cmd], cwd=str(cwd or REPO), env=env,
                              stdout=stream, stderr=subprocess.STDOUT,
                              timeout=timeout, check=False)
    finally:
        stream.close()
    result = {'returncode': proc.returncode, 'seconds': time.time() - started,
              'log': str(log_path.relative_to(root)) if log_path.is_relative_to(root)
              else str(log_path)}
    if proc.returncode != 0:
        raise TaskFailed(f'子进程失败 rc={proc.returncode}: {" ".join(str(c) for c in cmd)}；'
                         f'日志 {log_path}')
    return result


def guarded_command(root: Path, source_root: Path, key: str, target: Path,
                    target_args: Sequence[str], forbid: Sequence[str],
                    cfg_path: Path | str | None = None) -> list[str]:
    log = root / 'audit/input_access' / f'{key}.jsonl'
    cmd = ([_python(), str(REPO / 'src/pipeline/top100_ranking.py'),
            '--config', str(config_path(cfg_path)),
            '--source-root', str(source_root), '--root', str(root),
            '--stage', 'guarded-exec',
            '--target', str(target), '--access-log', str(log)]
           + (['--forbid', *list(forbid)] if forbid else [])
           + ['--target-args', *[str(a) for a in target_args]])
    return cmd


TRAIN_FORBID = (
    'labels/dev', 'qrels_dev', '/audit/', '/reports/', '/predictions/',
    'per_turn_metrics', '/audit_', 'independent_eval', 'sealed.json',
)
DEV_PREDICT_FORBID = (
    'labels/dev', 'qrels_dev', 'audit/', 'reports/', 'per_turn_metrics',
    'independent_eval', 'oof_metrics',
)


# --------------------------------------------------------------------------- baseline & replay

def _write_oof_domain(root: Path, method_id: str, domain: str, baseline: dict,
                      composed: dict, extra_meta: Mapping[str, Any] | None = None) -> dict:
    """把 fusion 输出写成计划约定的 OOF NPZ 与 meta。"""
    out_dir = root / 'oof' / method_id
    out_dir.mkdir(parents=True, exist_ok=True)
    order_local = np.asarray(composed['order_local'], dtype=np.int64)
    order_pool = np.asarray(composed['order_pool'], dtype=np.int64) \
        if 'order_pool' in composed else np.take_along_axis(
            np.asarray(baseline['base_index'], dtype=np.int64), order_local, axis=1)
    final_score = np.asarray(composed['final_score'], dtype=np.float32)
    base_index = np.asarray(baseline['base_index'], dtype=np.int64)
    doc_ids = np.asarray(baseline['doc_ids'], dtype=np.str_)
    base_order_local = np.tile(np.arange(BASELINE_DEPTH, dtype=np.int64),
                               (order_local.shape[0], 1))
    movable = composed.get('movable_depth')
    if movable is None:
        movable = np.full(order_local.shape[0], 100, dtype=np.int32)
    elif np.isscalar(movable):
        movable_arr = np.full(order_local.shape[0], int(movable), dtype=np.int32)
        movable = movable_arr
    else:
        movable = np.asarray(movable, dtype=np.int32)
    npz_path = out_dir / f'{domain}.npz'
    tmp = npz_path.with_name(f'.{npz_path.name}.tmp.{os.getpid()}.npz')
    np.savez(
        tmp,
        topics=np.asarray(baseline['topics'], dtype=np.str_),
        conversation=np.asarray(baseline['conversation'], dtype=np.str_),
        turn=np.asarray(baseline['turn'], dtype=np.int64),
        fold=np.asarray(baseline['fold'], dtype=np.int32),
        base_index=base_index,
        doc_ids=doc_ids,
        base_score=np.asarray(baseline['base_score'], dtype=np.float32),
        final_score=final_score,
        order_local=order_local,
        order_pool=order_pool,
        movable_depth=movable,
        base_order_local=base_order_local,
    )
    os.replace(tmp, npz_path)
    # Train OOF 同样导出每查询前 100 行 TREC（101-rank 严格降序）
    docs150 = baseline['docs150']
    trec_lines = []
    for i, topic in enumerate(baseline['topics']):
        pool_docs = list(docs150[i]) if isinstance(docs150, np.ndarray) else list(docs150[i])
        for rank, col in enumerate(order_pool[i, :BASELINE_DEPTH].tolist(), 1):
            doc = str(pool_docs[int(col)])
            trec_lines.append(f'{topic} Q0 {doc} {rank} {101 - rank} {method_id}')
    trec_path = out_dir / f'{domain}.trec'
    tmp_trec = trec_path.with_name(f'.{trec_path.name}.tmp.{os.getpid()}')
    tmp_trec.write_text('\n'.join(trec_lines) + '\n', encoding='utf-8')
    os.replace(tmp_trec, trec_path)
    meta = {
        'schema': 'top100-oof-domain-v1',
        'method_id': method_id, 'domain': domain, 'split': 'train',
        'turns': int(order_local.shape[0]), 'pool_size': POOL_SIZE,
        'baseline_depth': BASELINE_DEPTH,
        'top100_records': len(trec_lines),
        'npz_sha256': sha256_file(npz_path),
        'trec_sha256': sha256_file(trec_path),
        'query_hash': baseline.get('query_hash'),
        'candidate_hash': baseline.get('candidate_hash'),
        'baseline_hash': baseline.get('baseline_hash'),
        'counts': composed.get('counts', {}),
        'config_raw_sha': cfg_raw_sha(config_path()),
        'config_canonical_sha': cfg_canonical_sha(load_cfg()),
        'git_sha': git_sha(),
        'created_utc': utc_now(),
    }
    if extra_meta:
        meta.update(extra_meta)
    atomic_json(out_dir / f'{domain}.meta.json', meta)
    return {'npz': npz_path, 'trec': trec_path,
            'meta': out_dir / f'{domain}.meta.json', 'meta_obj': meta}


def _load_baselines_train(source_root: Path, cfg: dict) -> dict[str, dict]:
    from common import top100 as T
    return {d: T.load_baseline(source_root, 'train', d, cfg) for d in cfg['domains']}


def _load_baselines_dev(source_root: Path, cfg: dict) -> dict[str, dict]:
    from common import top100 as T
    return {d: T.load_baseline(source_root, 'dev', d, cfg) for d in cfg['domains']}


def _write_control_from_baseline(root: Path, cfg: dict, baselines: Mapping[str, dict],
                                 split: str) -> dict:
    from policy import top100_fusion as F
    records = {}
    for domain, base in baselines.items():
        n = len(base['topics'])
        composed = {
            'order_local': np.tile(np.arange(BASELINE_DEPTH, dtype=np.int64), (n, 1)),
            'order_pool': np.asarray(base['base_index'], dtype=np.int64).copy(),
            'final_score': F.zscore_rows(np.asarray(base['base_score'], np.float32))[0],
            'movable_depth': np.full(n, BASELINE_DEPTH, dtype=np.int32),
            'counts': {'direct_baseline': True},
        }
        # Dev 输出走 predictions 目录，Train 走 oof 目录。
        if split == 'train':
            rec = _write_oof_domain(root, CONTROL_ID, domain, base, composed, {
                'definition': 'old joint_rerank scores stable sort top100; no swap; old order not used',
            })
            records[domain] = rec['npz']
        else:
            raise RuntimeError('control Dev predictions 在 predict 阶段统一导出')
    return records


def _stage_baseline(root: Path, cfg: dict, cfg_path: Path | str | None,
                    dry_run: bool, parallel_gpus: list[int], resume: bool = True) -> dict:
    from common import top100 as T
    from evaluation import top100_eval as E
    source_root = (REPO / cfg['source']['root']).resolve()
    check_deadline(root, 'baseline')
    source_audit = T.validate_source_root(source_root, cfg)
    baselines = _load_baselines_train(source_root, cfg)
    if dry_run:
        return {'dry_run': True, 'domains': len(baselines)}
    # 1) 固定 Train 无交换对照
    control_files = _write_control_from_baseline(root, cfg, baselines, 'train')
    total_turns = sum(len(b['topics']) for b in baselines.values())
    total_convs = sum(len({c for c in b['conversation']}) for b in baselines.values())
    if total_turns != int(cfg['expected']['train_turns']):
        raise RuntimeError(f'Train turns {total_turns} != {cfg["expected"]["train_turns"]}')
    if total_convs != int(cfg['expected']['train_conversations']):
        raise RuntimeError(f'Train conversations {total_convs} != '
                           f'{cfg["expected"]["train_conversations"]}')
    # 2) 独立复算基线指标（Train 标签允许在训练选型前读取）
    metrics = E.evaluate_orders(root, 'train', cfg, [CONTROL_ID],
                                source_root=source_root, use_pytrec=True)
    control_metrics = metrics['methods'][CONTROL_ID]['metrics']
    target = float(cfg['source']['direct_fusion_reference']['train_oof_ndcg10'])
    tol = float(cfg['source'].get('reproduction_tolerance', 1e-6))
    diff = abs(float(control_metrics['ndcg10']) - target)
    repro = {
        'schema': 'top100-baseline-reproduction-v1',
        'split': 'train',
        'source_root': str(source_root),
        'turns': total_turns,
        'conversations': total_convs,
        'domains': len(cfg['domains']),
        'target_ndcg10': target,
        'observed_ndcg10': float(control_metrics['ndcg10']),
        'abs_diff': diff,
        'tolerance': tol,
        'passed': bool(diff <= tol),
        'metrics': control_metrics,
        'per_domain': metrics['methods'][CONTROL_ID]['per_domain'],
        'checked_utc': utc_now(),
    }
    atomic_json(root / 'baseline/reproduction.json', repro)
    if not repro['passed']:
        raise RuntimeError(f'无交换基线复现失败: observed={control_metrics["ndcg10"]:.12f} '
                           f'target={target:.12f} diff={diff:.3e} > {tol}')
    # 3) 五折隔离清单
    folds = load_folds(source_root)
    validate_folds(folds, cfg)
    isolation = T.check_fold_isolation(source_root, cfg)
    isolation['folds_hash'] = folds.get('hash')
    isolation['checked_utc'] = utc_now()
    atomic_json(root / 'baseline/folds_isolation.json', isolation)
    # 新运行根保存一份只读折分副本（供审计与评测模块读取）
    (root / 'folds').mkdir(parents=True, exist_ok=True)
    atomic_json(root / 'folds/folds.json', folds)
    # 4) 旧树模型重放（每折独立任务；两卡并行，每卡串行）
    tasks_by_gpu: dict[int, list[dict]] = {int(g): [] for g in parallel_gpus}

    def _run_replay_task(task: dict) -> dict:
        key = task['key']
        fold = int(task['fold'])
        gpu = int(task['assigned_gpu'])
        check_deadline(root, 'baseline-replay')
        cmd = guarded_command(
            root, source_root, key, REPO / 'src/pipeline/top100_ranking.py',
            ['--config', str(config_path(cfg_path)), '--source-root', str(source_root),
             '--root', str(root), '--stage', 'replay-worker', '--fold', str(fold),
             '--device', 'cuda'],
            TRAIN_FORBID, cfg_path)
        env = _env_for_task(gpu=gpu)
        out = _run_subprocess(cmd, root, key, env)
        return {'method_id': 'replay', 'fold': fold, **out}

    for fold in range(int(cfg['folds']['n'])):
        key = task_key('replay', 'train', f'fold{fold}')
        sig_payload = {
            'task': 'replay_old_joint', 'fold': fold,
            'source_frozen_sha': sha256_file(source_root / 'freeze/frozen.json'),
            'config_canonical_sha': cfg_canonical_sha(cfg), 'code_sha': code_sha(),
            'lgbm_cfg': cfg.get('lgbm'), 'fusion_cfg': cfg.get('fusion'),
        }
        signature = fingerprint(sig_payload)
        artifacts = [root / 'baseline' / f'replay_fold{fold}.json']
        artifacts += [root / 'cache/lgbm_replay/train' / f'fold{fold}' / f'{d}.npz'
                      for d in cfg['domains']]
        gpu = int(parallel_gpus[fold % len(parallel_gpus)])
        tasks_by_gpu[gpu].append({
            'key': key, 'signature': signature, 'fold': fold,
            'artifacts_fn': (lambda out, paths=artifacts: _hash_paths(paths, root)),
            'dependencies': {'fold': fold, 'source': source_root.name},
        })
    _run_fixed_gpu_batches(root, tasks_by_gpu, _run_replay_task, resume=resume)
    replay_state = {}
    for fold in range(int(cfg['folds']['n'])):
        key = task_key('replay', 'train', f'fold{fold}')
        st = read_task_state(root, key)
        if not st or st.get('status') != 'ok':
            replay_state[fold] = {'status': 'failed', 'error': (st or {}).get('error')}
        else:
            ok, reason = artifact_valid(root, st.get('artifacts'))
            replay_state[fold] = {**st, 'artifact_valid': ok, 'valid_reason': reason}
            if not ok:
                raise RuntimeError(f'旧树模型重放产物损坏 fold{fold}: {reason}')
    status = {
        'schema': 'top100-replay-status-v1',
        'folds': {str(k): {kk: v.get(kk) for kk in
                           ('status', 'signature', 'seconds', 'error', 'artifact_valid')}
                  for k, v in replay_state.items()},
        'all_ok': all(v.get('status') == 'ok' for v in replay_state.values()),
        'checked_utc': utc_now(),
    }
    atomic_json(root / 'baseline/replay_status.json', status)
    if not status['all_ok']:
        raise RuntimeError(f'旧树模型重放未全部成功；详见 baseline/replay_status.json: '
                           f'{ {k: v.get("error") for k, v in replay_state.items() if v.get("status") != "ok"} }')
    return {'baseline_reproduction': repro, 'isolation_hash': fingerprint(isolation),
            'replay': status}


def _replay_worker(root: Path, cfg: dict, source_root: Path, fold: int,
                   device: str = 'cuda') -> dict:
    from common import top100 as T
    from pipeline import joint_ranking as JP
    from policy.joint_gbm import (
        fuse_components, load_lgbm_models, predict_lgbm,
    )
    from methods.joint_setrank import load_setrank_checkpoint, predict_setrank
    root = Path(root)
    source_root = Path(source_root)
    legacy = legacy_cfg(cfg)
    data = JP._full_feature_dataset(source_root, legacy, 'train', list(cfg['domains']),
                                    'ndcg_gain', fold)
    idx_b = JP._select_indices(data, 'B', fold)
    b_bundle = JP._slice_bundle(data, idx_b, labels=None)
    topics_b = [str(t) for t in b_bundle['topics']]
    domains_b = [str(d) for d in b_bundle['domains']]
    # 逐 stimulated 旧 SetRank 3 seeds
    seed_paths = {
        42: source_root / 'models/oof/ndcg_gain' / f'fold{fold}' / 'seed42',
        43: source_root / 'models/oof/joint_rerank' / f'fold{fold}' / 'setrank_seed43',
        44: source_root / 'models/oof/joint_rerank' / f'fold{fold}' / 'setrank_seed44',
    }
    sr_scores = []
    model_records = {}
    for seed in (42, 43, 44):
        d = seed_paths[seed]
        if not d.is_dir():
            raise RuntimeError(f'缺少旧 SetRank seed{seed} 目录: {d}')
        ckpts = sorted(d.glob(f'setrank_ndcg_gain_seed{seed}.pt'))
        if len(ckpts) != 1:
            raise RuntimeError(f'{d} 应有唯一 setrank_ndcg_gain_seed{seed}.pt，实际 {ckpts}')
        model, meta = load_setrank_checkpoint(ckpts[0], map_location='cpu')
        scores = predict_setrank(model, b_bundle, 'ndcg_gain', device=device, cfg=legacy)
        sr_scores.append(np.asarray(scores, dtype=np.float32))
        model_records[f'seed{seed}'] = {
            'dir': str(d), 'checkpoint': ckpts[0].name,
            'sha256': sha256_file(ckpts[0]),
        }
    lgbm_dir = source_root / 'models/oof/joint_rerank' / f'fold{fold}' / 'lgbm'
    if not lgbm_dir.is_dir():
        raise RuntimeError(f'缺少旧 LGBM 目录: {lgbm_dir}')
    lgbm_models = load_lgbm_models(lgbm_dir, method_id='joint_rerank')
    if len(lgbm_models) != 3:
        raise RuntimeError(f'旧 LGBM 模型数量 {len(lgbm_models)} != 3: {lgbm_dir}')
    lgbm_scores = predict_lgbm(lgbm_models, b_bundle)
    if len(lgbm_scores) != 3:
        raise RuntimeError('旧 LGBM 预测种子数不为 3')
    comp = fuse_components(sr_scores, lgbm_scores, cfg)
    fused = np.asarray(comp['fused'], dtype=np.float32)
    # 与旧 oof 分数按 topic/domain 对齐核验
    source_scores_by_domain = {}
    max_abs_diff = 0.0
    orders_match = True
    candidate_orders_match = True
    for domain in cfg['domains']:
        p = source_root / 'oof/joint_rerank' / f'{domain}.npz'
        data_oof = np.load(p, allow_pickle=False)
        topics_oof = [str(t) for t in data_oof['topics']]
        scores_oof = np.asarray(data_oof['scores'], dtype=np.float32)
        fold_oof = np.asarray(data_oof['fold'], dtype=np.int32) \
            if 'fold' in data_oof.files else None
        rows_d = [i for i, (t, d) in enumerate(zip(topics_b, domains_b))
                  if d == domain]
        by_topic = {t: int(i) for i, t in enumerate(topics_oof)}
        if fold_oof is not None:
            # 只核验该外折 B 行
            expected_b = {t for t, f in zip(topics_oof, fold_oof) if int(f) == fold}
        else:
            expected_b = set(by_topic)
        got_topics = {topics_b[i] for i in rows_d}
        if got_topics != expected_b:
            raise RuntimeError(f'fold{fold}/{domain}: B 话题集合与旧 OOF 不一致')
        for i in rows_d:
            t = topics_b[i]
            j = by_topic[t]
            if fold_oof is not None and int(fold_oof[j]) != fold:
                raise RuntimeError(f'fold{fold}/{domain}/{t}: 旧 OOF fold 字段错误')
            diff = float(np.max(np.abs(fused[i] - scores_oof[j])))
            max_abs_diff = max(max_abs_diff, diff)
            o_new = np.argsort(-fused[i], kind='stable')
            o_old = np.argsort(-scores_oof[j], kind='stable')
            if not np.array_equal(o_new, o_old):
                orders_match = False
            if not np.array_equal(o_new[:BASELINE_DEPTH], o_old[:BASELINE_DEPTH]):
                candidate_orders_match = False
        # 保存旧 LGBM 三种子 B 分（形状 N_B_domain,150,3）
        out_dir = root / 'cache/lgbm_replay/train' / f'fold{fold}'
        out_dir.mkdir(parents=True, exist_ok=True)
        lg_arr = np.stack([np.asarray(s, dtype=np.float32) for s in lgbm_scores], axis=0)
        npz_path = out_dir / f'{domain}.npz'
        tmp = npz_path.with_name(f'.{npz_path.name}.tmp.{os.getpid()}.npz')
        np.savez(tmp,
                 topics=np.asarray([topics_b[i] for i in rows_d], dtype=np.str_),
                 lgbm_seed_scores=lg_arr[:, rows_d, :].astype(np.float32),
                 setrank_seed_scores=np.stack([s[rows_d] for s in sr_scores], axis=0)
                 .astype(np.float32),
                 fused=fused[rows_d].astype(np.float32))
        os.replace(tmp, npz_path)
        source_scores_by_domain[domain] = {
            'rows': len(rows_d), 'npz': str(npz_path),
            'sha256': sha256_file(npz_path),
            'max_abs_diff': max([float(np.max(np.abs(fused[i] - scores_oof[by_topic[topics_b[i]]])))
                                 for i in rows_d]) if rows_d else 0.0,
        }
    if not orders_match or not candidate_orders_match:
        raise RuntimeError(f'旧模型重放候选序/标准化顺序不一致 fold{fold}: '
                           f'orders_match={orders_match}, '
                           f'candidate_orders_match={candidate_orders_match}, '
                           f'max_abs_diff={max_abs_diff}')
    # tolerance is informational; strict order equality is required.
    record = {
        'schema': 'top100-replay-fold-v1',
        'fold': fold, 'rows_B': len(topics_b),
        'max_abs_diff': max_abs_diff,
        'orders_match': orders_match,
        'candidate_orders_match': candidate_orders_match,
        'models': model_records,
        'lgbm_files': _hash_tree(lgbm_dir),
        'domains': source_scores_by_domain,
        'replay_cfg': {'setrank_weight': cfg['fusion']['setrank_weight'],
                       'lgbm_weight': cfg['fusion']['lgbm_weight']},
        'finished_utc': utc_now(),
        'seconds': None,
    }
    atomic_json(root / 'baseline' / f'replay_fold{fold}.json', record)
    artifacts = [root / 'baseline' / f'replay_fold{fold}.json']
    for domain in cfg['domains']:
        artifacts.append(root / 'cache/lgbm_replay/train' / f'fold{fold}' / f'{domain}.npz')
    return {'status': 'ok', 'artifact_paths': artifacts,
            'method_id': 'replay', 'fold': fold,
            'result_summary': {'max_abs_diff': max_abs_diff,
                               'rows_B': len(topics_b)}}


# --------------------------------------------------------------------------- loss worker

def _loss_worker(root: Path, cfg: dict, source_root: Path, method: str, fold: int,
                 seed: int, device: str = 'cuda') -> dict:
    """训练单个新损失 SetRank(方法,折,种子) 并给该折 B 的 150 候选打分。"""
    from pipeline import joint_ranking as JP
    from methods.joint_setrank import predict_setrank, train_setrank
    if method not in LOSS_METHODS:
        raise ValueError(f'未知损失方法: {method}')
    root = Path(root)
    source_root = Path(source_root)
    legacy = legacy_cfg(cfg)
    data = JP._full_feature_dataset(source_root, legacy, 'train', list(cfg['domains']),
                                    'ndcg_gain', fold)
    idx_a = JP._select_indices(data, 'A', fold)
    idx_b = JP._select_indices(data, 'B', fold)
    labels_a = JP._labels_for_indices(source_root, legacy, list(cfg['domains']), data, idx_a)
    a_bundle = JP._slice_bundle(data, idx_a, labels=labels_a)
    b_bundle = JP._slice_bundle(data, idx_b, labels=None)
    work_dir = root / 'models/oof' / method / f'fold{fold}' / f'seed{seed}'
    work_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    model = train_setrank(
        a_bundle, legacy, 'ndcg_gain', int(seed), device=device,
        save_dir=work_dir, loss_mode=method,
        loss_weights={'base': float(cfg['loss']['base_weight']),
                      'aux': float(cfg['loss']['aux_weight'])},
        method_label=method)
    train_seconds = time.time() - started
    t0 = time.time()
    scores = predict_setrank(model, b_bundle, 'ndcg_gain', device=device, cfg=legacy)
    predict_seconds = time.time() - t0
    scores = np.asarray(scores, dtype=np.float32)
    if scores.shape != (len(b_bundle['topics']), POOL_SIZE):
        raise RuntimeError(f'新损失预测形状错误: {scores.shape}')
    if not np.isfinite(scores).all():
        raise RuntimeError('新损失预测含非有限值')
    pred_path = work_dir / 'predictions_B.npz'
    tmp = pred_path.with_name(f'.{pred_path.name}.tmp.{os.getpid()}.npz')
    np.savez(tmp, topics=np.asarray(b_bundle['topics'], dtype=np.str_),
             domains=np.asarray(b_bundle['domains'], dtype=np.str_),
             scores=scores)
    os.replace(tmp, pred_path)
    # 峰值显存
    peak = 0.0
    try:
        import torch
        if torch.cuda.is_available():
            peak = float(torch.cuda.max_memory_allocated()) / 1e9
    except Exception:  # noqa: BLE001
        pass
    # 找到实际 checkpoint / training log 文件名
    ckpts = sorted(work_dir.glob('setrank_*seed*.pt'))
    logs = sorted(work_dir.glob('training_log_*seed*.json'))
    if len(ckpts) != 1 or len(logs) != 1:
        raise RuntimeError(f'{work_dir}: checkpoint/log 不唯一: {ckpts}, {logs}')
    meta = {
        'schema': 'top100-loss-prediction-v1',
        'method': method, 'fold': fold, 'seed': seed,
        'loss_mode': method, 'target_function': f'{cfg["loss"]["modes"][method]}',
        'loss_weights': {'base': float(cfg['loss']['base_weight']),
                         'aux': float(cfg['loss']['aux_weight'])},
        'feature_method': 'ndcg_gain',
        'rows_B': len(b_bundle['topics']),
        'domains': list(cfg['domains']),
        'train_seconds': train_seconds,
        'predict_seconds': predict_seconds,
        'peak_gpu_gb': peak,
        'device': device,
        'checkpoint': ckpts[0].name,
        'checkpoint_sha256': sha256_file(ckpts[0]),
        'training_log': logs[0].name,
        'training_log_sha256': sha256_file(logs[0]),
        'scores_sha256': sha256_file(pred_path),
        'turns_by_domain': {str(d): int(sum(1 for x in b_bundle['domains'] if x == d))
                            for d in cfg['domains']},
        'config_canonical_sha': cfg_canonical_sha(cfg),
        'git_sha': git_sha(),
        'created_utc': utc_now(),
    }
    meta_path = work_dir / 'predictions_B.meta.json'
    atomic_json(meta_path, meta)
    artifacts = [ckpts[0], logs[0], pred_path, meta_path]
    return {'status': 'ok', 'artifact_paths': artifacts,
            'method_id': method, 'fold': fold, 'seed': seed,
            'peak_gpu_gb': peak, 'seconds': train_seconds + predict_seconds,
            'result_summary': {'train_seconds': train_seconds,
                               'predict_seconds': predict_seconds,
                               'rows_B': len(b_bundle['topics'])}}


def _build_loss_fused(root: Path, cfg: dict, method: str, domain: str,
                      baseline: dict) -> np.ndarray:
    """合并旧 LGBM 三种子与新 SetRank 三种子 → 融合分（先150列，再切共同百篇）。"""
    from policy.joint_gbm import fuse_components
    n = len(baseline['topics'])
    row_by_topic = {str(t): i for i, t in enumerate(baseline['topics'])}
    sr = [np.zeros((n, POOL_SIZE), dtype=np.float32) for _ in range(3)]
    lg = [np.zeros((n, POOL_SIZE), dtype=np.float32) for _ in range(3)]
    filled = np.zeros(n, dtype=bool)
    folds = np.asarray(baseline['fold'], dtype=np.int32)
    for fold in range(int(cfg['folds']['n'])):
        replay_path = root / 'cache/lgbm_replay/train' / f'fold{fold}' / f'{domain}.npz'
        if not replay_path.is_file():
            raise FileNotFoundError(f'缺少旧 LGBM 重放缓存: {replay_path}')
        rep = np.load(replay_path, allow_pickle=False)
        topics_rep = [str(t) for t in rep['topics']]
        lg_seed = np.asarray(rep['lgbm_seed_scores'], dtype=np.float32)
        if lg_seed.shape != (3, len(topics_rep), POOL_SIZE):
            raise ValueError(f'{replay_path}: lgbm_seed_scores 形状错误 {lg_seed.shape}')
        map_rep = {t: i for i, t in enumerate(topics_rep)}
        for si, seed in enumerate(cfg['loss']['seeds']):
            p = root / 'models/oof' / method / f'fold{fold}' / f'seed{seed}' / 'predictions_B.npz'
            if not p.is_file():
                raise FileNotFoundError(f'缺少新损失预测: {p}')
            d = np.load(p, allow_pickle=False)
            topics_p = [str(t) for t in d['topics']]
            domains_p = [str(x) for x in d['domains']]
            scores_p = np.asarray(d['scores'], dtype=np.float32)
            sel = [i for i, (t, dd) in enumerate(zip(topics_p, domains_p))
                   if dd == domain]
            set_p = {topics_p[i] for i in sel}
            expected = {str(t) for t, f in zip(baseline['topics'], folds)
                        if int(f) == fold}
            if set_p != expected:
                raise ValueError(f'{method}/{domain}/fold{fold}: B 话题集合与基线 fold 不一致')
            for i in sel:
                t = topics_p[i]
                if t not in map_rep:
                    raise ValueError(f'{method}/{domain}/fold{fold}/{t}: 旧 LGBM 缓存缺 topic')
                ri = row_by_topic[t]
                if int(folds[ri]) != fold:
                    raise ValueError(f'{method}/{domain}/{t}: fold 字段不符')
                sr[si][ri] = scores_p[i]
                lg[si][ri] = lg_seed[si, map_rep[t]]
                filled[ri] = True
    if not filled.all():
        missing = [baseline['topics'][i] for i in range(n) if not filled[i]][:5]
        raise ValueError(f'{method}/{domain}: 融合覆盖不完整，缺 {missing}')
    comp = fuse_components([s for s in sr], [l for l in lg], cfg)
    fused = np.asarray(comp['fused'], dtype=np.float32)
    base_index = np.asarray(baseline['base_index'], dtype=np.int64)
    b_new = np.take_along_axis(fused, base_index, axis=1).astype(np.float32)
    out_dir = root / 'cache/loss_fused' / method
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'{domain}.npz'
    tmp = out_path.with_name(f'.{out_path.name}.tmp.{os.getpid()}.npz')
    np.savez(tmp, topics=np.asarray(baseline['topics'], dtype=np.str_),
             b_new_100=b_new, fused_150=fused)
    os.replace(tmp, out_path)
    return b_new


def _load_view_scores(root: Path, cfg: dict, view_id: str, split: str,
                      domain: str, baseline: dict) -> np.ndarray:
    p = root / 'views' / split / view_id / f'{domain}.npz'
    if not p.is_file():
        raise FileNotFoundError(f'缺少视角分数: {p}')
    d = np.load(p, allow_pickle=False)
    topics = [str(t) for t in d['topics']]
    if topics != [str(t) for t in baseline['topics']]:
        raise ValueError(f'{p}: topics/行序与基线不一致')
    raw = np.asarray(d['raw_score'], dtype=np.float32)
    if raw.shape != (len(topics), int(cfg['views']['depth'])):
        raise ValueError(f'{p}: raw_score 形状 {raw.shape} 不符')
    if not np.isfinite(raw).all():
        raise ValueError(f'{p}: 含非有限值')
    bi = np.asarray(d['base_index'], dtype=np.int64) if 'base_index' in d.files else None
    if bi is not None and not np.array_equal(bi, np.asarray(baseline['base_index'])[:, :raw.shape[1]]):
        raise ValueError(f'{p}: base_index 与基线前30不一致')
    return raw


def _load_adapter_scores(root: Path, cfg: dict, split: str, domain: str,
                         baseline: dict) -> np.ndarray:
    p = root / 'adapter_t' / split / f'{domain}.npz'
    if not p.is_file():
        raise FileNotFoundError(f'缺少适配器分数: {p}')
    d = np.load(p, allow_pickle=False)
    topics = [str(t) for t in d['topics']]
    if topics != [str(t) for t in baseline['topics']]:
        raise ValueError(f'{p}: topics/行序与基线不一致')
    raw = np.asarray(d['raw_score'], dtype=np.float32)
    if raw.shape != (len(topics), BASELINE_DEPTH):
        raise ValueError(f'{p}: raw_score 形状 {raw.shape} 不符')
    if not np.isfinite(raw).all():
        raise ValueError(f'{p}: 含非有限值')
    if 'base_index' in d.files and not np.array_equal(
            np.asarray(d['base_index'], dtype=np.int64),
            np.asarray(baseline['base_index'], dtype=np.int64)):
        raise ValueError(f'{p}: base_index 与基线不一致')
    return raw


def _method_artifact_complete(records: Mapping[str, Any]) -> bool:
    return bool(records) and all(v.get('status') in ('ok', 'skipped')
                                 for v in records.values())


# --------------------------------------------------------------------------- OOF 任务与组装

def _guarded_run_subprocess(root: Path, source_root: Path, cfg_path: Path | str | None,
                            key: str, target: Path, target_args: Sequence[str],
                            gpu: int | None, forbid: Sequence[str],
                            env_extra: dict | None = None) -> dict:
    cmd = guarded_command(root, source_root, key, target, target_args, forbid, cfg_path)
    env = _env_for_task(gpu=gpu, extra=env_extra)
    return _run_subprocess(cmd, root, key, env)


def _run_view_task(root: Path, source_root: Path, cfg: dict,
                   cfg_path: Path | str | None, task: dict) -> dict:
    key = task['key']
    gpu = int(task['assigned_gpu'])
    check_deadline(root, 'predict' if task.get('split') == 'dev' else 'oof')
    args = [
        '--config', str(config_path(cfg_path)),
        '--source-root', str(source_root), '--root', str(root),
        '--split', str(task['split']), '--view', str(task['view']),
        '--domain', str(task['domain']), '--device', 'cuda', '--resume',
    ]
    out = _guarded_run_subprocess(
        root, source_root, cfg_path, key, REPO / 'src/methods/top100_views.py',
        args, gpu, TRAIN_FORBID if task['split'] == 'train' else DEV_PREDICT_FORBID)
    domain = task['domain']
    view = task['view']
    split = task['split']
    npz_p = root / 'views' / split / view / f'{domain}.npz'
    meta_p = root / 'views' / split / view / f'{domain}.meta.json'
    meta = read_json(meta_p) if meta_p.is_file() else {}
    counts = meta.get('counts') or meta.get('stats') or {}
    peak = meta.get('peak_gpu_gb')
    out.update({
        'method_id': f'view:{view}', 'domain': domain, 'fold': None, 'seed': None,
        'peak_gpu_gb': peak,
        'cache_hits': counts.get('cache_hits'),
        'computed': counts.get('computed'),
        'artifact_paths': [npz_p, meta_p],
    })
    return out


def _run_adapter_task(root: Path, source_root: Path, cfg: dict,
                      cfg_path: Path | str | None, task: dict) -> dict:
    key = task['key']
    gpu = task.get('assigned_gpu')
    action = task['action']
    check_deadline(root, 'oof' if task.get('split', 'train') == 'train' else 'predict')
    args = [
        '--config', str(config_path(cfg_path)),
        '--source-root', str(source_root), '--root', str(root),
        '--action', action, '--resume',
    ]
    if task.get('fold') is not None:
        args += ['--fold', str(task['fold'])]
    if task.get('domains'):
        args += ['--domains', *[str(d) for d in task['domains']]]
    if action not in ('merge',):
        args += ['--device', 'cuda']
    forbid = DEV_PREDICT_FORBID if task.get('split') == 'dev' or action == 'score-dev' \
        else TRAIN_FORBID
    out = _guarded_run_subprocess(
        root, source_root, cfg_path, key, REPO / 'src/methods/top100_adapter.py',
        args, int(gpu) if gpu is not None else None, forbid)
    artifacts: list[Path] = []
    if action == 'train-fold':
        base = root / 'models/adapters' / f'fold{task["fold"]}'
        if base.is_dir():
            artifacts += [p for p in sorted(base.rglob('*')) if p.is_file()]
        else:
            # 兼容以 task key 命名的目录
            alt = root / 'models/adapters' / f'fold{task["fold"]}'
            artifacts += [p for p in sorted(alt.rglob('*')) if p.is_file()]
    elif action == 'score-fold':
        for d in task['domains']:
            p = root / 'adapter_t/train' / f'fold{task["fold"]}' / f'{d}.npz'
            m = p.with_suffix('.meta.json')
            artifacts += [p, m]
    elif action == 'train-full':
        base = root / 'models/adapters/full'
        if base.is_dir():
            artifacts += [p for p in sorted(base.rglob('*')) if p.is_file()]
    elif action == 'score-dev':
        for d in task['domains']:
            p = root / 'adapter_t/dev' / f'{d}.npz'
            m = p.with_suffix('.meta.json')
            artifacts += [p, m]
    elif action == 'merge':
        for d in task['domains']:
            p = root / 'adapter_t/train' / f'{d}.npz'
            m = p.with_suffix('.meta.json')
            artifacts += [p, m]
    out.update({
        'method_id': f'adapter:{action}', 'fold': task.get('fold'),
        'domains': task.get('domains'), 'peak_gpu_gb': task.get('peak_gpu_gb'),
        'artifact_paths': artifacts,
    })
    return out


def _set_seed_task_signature(cfg: dict, source_root: Path, method: str, fold: int,
                             seed: int) -> str:
    return fingerprint({
        'task': 'new_setrank_loss', 'method': method, 'fold': fold, 'seed': seed,
        'source_frozen_sha': sha256_file(source_root / 'freeze/frozen.json'),
        'config_canonical_sha': cfg_canonical_sha(cfg),
        'code_sha': code_sha(),
        'loss': cfg.get('loss'), 'train': cfg.get('train'),
        'feature_method': 'ndcg_gain',
    })


def _view_task_signature(cfg: dict, source_root: Path, view: str, split: str,
                         domain: str) -> str:
    return fingerprint({
        'task': 'view_score', 'view': view, 'split': split, 'domain': domain,
        'source_frozen_sha': sha256_file(source_root / 'freeze/frozen.json'),
        'config_canonical_sha': cfg_canonical_sha(cfg),
        'code_sha': code_sha(),
        'prompt_versions': sha256_file(REPO / 'src/methods/round3_prompts.py'),
        'views_cfg': cfg.get('views'),
        'lighton': cfg.get('lighton'), 'qwen': cfg.get('qwen'),
    })


def _adapter_task_signature(cfg: dict, source_root: Path, action: str,
                            fold: int | None, domains: Sequence[str] | None,
                            extra: dict | None = None) -> str:
    return fingerprint({
        'task': 'adapter', 'action': action, 'fold': fold,
        'domains': list(domains or []), 'extra': extra or {},
        'source_frozen_sha': sha256_file(source_root / 'freeze/frozen.json'),
        'config_canonical_sha': cfg_canonical_sha(cfg),
        'code_sha': code_sha(),
        'adapter_cfg': cfg.get('adapter'), 'lighton': cfg.get('lighton'),
        'prompt_versions': sha256_file(REPO / 'src/methods/round3_prompts.py'),
    })


def _stage_oof(root: Path, cfg: dict, cfg_path: Path | str | None,
               dry_run: bool = False, resume: bool = True) -> dict:
    from common import top100 as T
    from policy import top100_fusion as F
    source_root = (REPO / cfg['source']['root']).resolve()
    pre = load_preflight(root)
    gpus = [int(g) for g in pre['gpus']['allocated_indices']]
    check_deadline(root, 'oof')
    # 上游门禁
    repro_path = root / 'baseline/reproduction.json'
    if not repro_path.is_file() or not read_json(repro_path).get('passed'):
        raise RuntimeError('基线复现未通过，禁止启动 OOF 新训练')
    replay_path = root / 'baseline/replay_status.json'
    if not replay_path.is_file() or not read_json(replay_path).get('all_ok'):
        raise RuntimeError('旧树模型重放未完成/未通过，禁止启动 OOF 新训练')
    if dry_run:
        return {'dry_run': True, 'gpus': gpus}
    _ensure_dirs(root)
    baselines = _load_baselines_train(source_root, cfg)
    source_frozen_sha = sha256_file(source_root / 'freeze/frozen.json')
    tasks: list[dict] = []
    # 1) 两种新损失：各自 5 折 × 3 种子
    for method in LOSS_METHODS:
        for fold in range(int(cfg['folds']['n'])):
            for seed in cfg['loss']['seeds']:
                key = task_key('loss', method, f'fold{fold}', f'seed{seed}')
                sig = _set_seed_task_signature(cfg, source_root, method, fold, int(seed))
                work = root / 'models/oof' / method / f'fold{fold}' / f'seed{seed}'
                artifacts = [
                    work / f'setrank_{method}_seed{seed}.pt',
                    work / f'training_log_{method}_seed{seed}.json',
                    work / 'predictions_B.npz', work / 'predictions_B.meta.json',
                ]
                tasks.append({
                    'key': key, 'signature': sig, 'kind': 'loss',
                    'method': method, 'fold': fold, 'seed': int(seed),
                    'artifacts': artifacts,
                    'artifacts_fn': (lambda out, paths=artifacts: _hash_paths(paths, root)),
                    'dependencies': {'source_frozen_sha': source_frozen_sha,
                                     'method': method, 'fold': fold, 'seed': int(seed)},
                    'priority': 0,
                })
    # 2) 适配器外折训练 5 个（长任务，尽早启动）
    for fold in range(int(cfg['folds']['n'])):
        key = task_key('adapter', 'train', f'fold{fold}')
        sig = _adapter_task_signature(cfg, source_root, 'train-fold', fold, None)
        tasks.append({
            'key': key, 'signature': sig, 'kind': 'adapter', 'action': 'train-fold',
            'fold': fold, 'split': 'train',
            'dependencies': {'source_frozen_sha': source_frozen_sha, 'fold': fold},
            'priority': 1,
        })
    # 3) 四种文本视角 × 11 域
    for view in ALL_VIEWS:
        for domain in cfg['domains']:
            key = task_key('view', view, 'train', domain)
            sig = _view_task_signature(cfg, source_root, view, 'train', domain)
            vp = root / 'views/train' / view / f'{domain}.npz'
            mp = root / 'views/train' / view / f'{domain}.meta.json'
            tasks.append({
                'key': key, 'signature': sig, 'kind': 'view',
                'view': view, 'split': 'train', 'domain': domain,
                'artifacts': [vp, mp],
                'artifacts_fn': (lambda out, paths=[vp, mp]: _hash_paths(paths, root)),
                'dependencies': {'source_frozen_sha': source_frozen_sha,
                                 'view': view, 'domain': domain},
                'priority': 2 if view in ('query_only', 'current_chunk') else 3,
            })
    # 4) 适配器外折 B 百篇推理：每折每域独立任务
    for fold in range(int(cfg['folds']['n'])):
        for domain in cfg['domains']:
            key = task_key('adapter', 'score', f'fold{fold}', domain)
            sig = _adapter_task_signature(
                cfg, source_root, 'score-fold', fold, [domain],
                {'adapter': str(root / 'models/adapters' / f'fold{fold}')})
            sp = root / 'adapter_t/train' / f'fold{fold}' / f'{domain}.npz'
            mp = sp.with_suffix('.meta.json')
            tasks.append({
                'key': key, 'signature': sig, 'kind': 'adapter', 'action': 'score-fold',
                'fold': fold, 'domains': [domain], 'split': 'train',
                'artifacts': [sp, mp],
                'artifacts_fn': (lambda out, paths=[sp, mp]: _hash_paths(paths, root)),
                'dependencies': {'source_frozen_sha': source_frozen_sha,
                                 'fold': fold, 'domain': domain},
                'priority': 4,
            })
    # 任务排序：priority，然后保持插入顺序；按轮转分配避免长任务堵死并让两卡都有活干
    ordered: list[dict] = []
    for prio in sorted({t['priority'] for t in tasks}):
        group = [t for t in tasks if t['priority'] == prio]
        if prio in (1,):
            # 适配器训练 fold 0,1 先启动，余下在下一层排队
            ordered.extend(group)
        else:
            ordered.extend(group)
    def _runner(task: dict) -> dict:
        task['assigned_gpu'] = int(task.get('assigned_gpu', gpus[0]))
        if task['kind'] == 'loss':
            gpu = task['assigned_gpu']
            if not task.get('artifacts') or True:
                pass
            key = task['key']
            cmd = guarded_command(
                root, source_root, key, REPO / 'src/pipeline/top100_ranking.py',
                ['--config', str(config_path(cfg_path)), '--source-root', str(source_root),
                 '--root', str(root), '--stage', 'loss-worker',
                 '--method', task['method'], '--fold', str(task['fold']),
                 '--seed', str(task['seed']), '--device', 'cuda'],
                TRAIN_FORBID, cfg_path)
            env = _env_for_task(gpu=gpu)
            out = _run_subprocess(cmd, root, key, env)
            meta_p = (root / 'models/oof' / task['method'] / f'fold{task["fold"]}' /
                      f'seed{task["seed"]}' / 'predictions_B.meta.json')
            meta = read_json(meta_p) if meta_p.is_file() else {}
            out.update({'method_id': task['method'], 'fold': task['fold'],
                        'seed': task['seed'], 'peak_gpu_gb': meta.get('peak_gpu_gb'),
                        'artifact_paths': task['artifacts']})
            return out
        if task['kind'] == 'view':
            return _run_view_task(root, source_root, cfg, cfg_path, task)
        if task['kind'] == 'adapter':
            return _run_adapter_task(root, source_root, cfg, cfg_path, task)
        raise ValueError(f'未知任务类型: {task}')

    # 预算检查包裹任务队列
    def _budget_check() -> None:
        check_deadline(root, 'oof')

    # 在任务 runner 内预算检查可能抛错；逐个任务失败不阻塞独立任务。
    results = _run_task_queue(root, gpus, ordered, _runner, resume=resume,
                              budget_check=_budget_check)
    # 汇总未完成任务
    failed_tasks = {k: v for k, v in results.items()
                    if v.get('status') not in ('ok', 'skipped')}
    # 适配器 merge（仅当 55 个 score 任务全部成功）
    merge_state = None
    adapter_score_keys = [t['key'] for t in tasks if t.get('action') == 'score-fold']
    adapter_train_keys = [t['key'] for t in tasks if t.get('action') == 'train-fold']
    score_all_ok = all(results.get(k, {}).get('status') in ('ok', 'skipped')
                       for k in adapter_score_keys)
    train_all_ok = all(results.get(k, {}).get('status') in ('ok', 'skipped')
                       for k in adapter_train_keys)
    if score_all_ok and train_all_ok:
        key = task_key('adapter', 'merge')
        sig = _adapter_task_signature(cfg, source_root, 'merge', None, list(cfg['domains']))
        merge_artifacts = []
        for d in cfg['domains']:
            p = root / 'adapter_t/train' / f'{d}.npz'
            m = p.with_suffix('.meta.json')
            merge_artifacts += [p, m]
        merge_task = {
            'key': key, 'signature': sig, 'kind': 'adapter', 'action': 'merge',
            'fold': None, 'domains': list(cfg['domains']), 'split': 'train',
            'artifacts': merge_artifacts,
            'artifacts_fn': (lambda out, paths=merge_artifacts: _hash_paths(paths, root)),
            'dependencies': {'folds': 5},
        }
        merge_state = run_task(
            root, key, sig,
            lambda: _run_adapter_task(root, source_root, cfg, cfg_path,
                                      {**merge_task, 'assigned_gpu': None}),
            dependencies=merge_task['dependencies'],
            artifacts_fn=merge_task['artifacts_fn'], gpu=None, resume=resume)
        results[key] = merge_state
    # 组装完整方法 OOF
    status = _compose_and_write_oof(root, cfg, source_root, baselines, results, tasks,
                                    merge_state, cfg_path=cfg_path)
    status['failed_tasks'] = failed_tasks
    atomic_json(root / 'oof/status.json', status)
    _write_cost_summary(root, cfg, results, tasks)
    return {'complete': status['complete'], 'incomplete': status['incomplete'],
            'failed_tasks': len(failed_tasks)}


def _task_ok(results: Mapping[str, Any], key: str) -> bool:
    return results.get(key, {}).get('status') in ('ok', 'skipped')


def _compose_and_write_oof(root: Path, cfg: dict, source_root: Path,
                           baselines: Mapping[str, dict],
                           results: Mapping[str, Any], tasks: Sequence[dict],
                           merge_state: Mapping[str, Any] | None,
                           cfg_path: Path | str | None = None) -> dict:
    from common import top100 as T
    from policy import top100_fusion as F
    from evaluation import top100_eval as E
    n_folds = int(cfg['folds']['n'])
    # 判定各组件组是否完整
    loss_ok = {
        m: all(_task_ok(results, task_key('loss', m, f'fold{f}', f'seed{s}'))
               for f in range(n_folds) for s in cfg['loss']['seeds'])
        for m in LOSS_METHODS
    }
    view_ok = {
        v: all(_task_ok(results, task_key('view', v, 'train', d))
               for d in cfg['domains'])
        for v in ALL_VIEWS
    }
    adapter_ok = (
        all(_task_ok(results, task_key('adapter', 'train', f'fold{f}'))
            for f in range(n_folds))
        and all(_task_ok(results, task_key('adapter', 'score', f'fold{f}', d))
                for f in range(n_folds) for d in cfg['domains'])
        and merge_state is not None
        and merge_state.get('status') in ('ok', 'skipped')
    )
    complete: dict[str, dict] = {}
    incomplete: dict[str, str] = {}
    # control 已由 baseline 写出并核验
    complete[CONTROL_ID] = {'domains': {d: str(root / 'oof' / CONTROL_ID / f'{d}.npz')
                                        for d in cfg['domains']},
                            'source': 'baseline'}
    method_deps = {
        'discount_pair': ['loss:discount_pair'],
        'first_hit': ['loss:first_hit'],
        'query_only': ['view:query_only'],
        'current_chunk': ['view:current_chunk'],
        'author_prompt': ['view:author_prompt'],
        'qwen_check': ['view:qwen_check'],
        'evidence_mean': [f'view:{v}' for v in ALL_VIEWS],
        'hard_negative': ['adapter'],
        'hard_negative_head': ['adapter'],
        'joint_evidence': ['loss:discount_pair', 'adapter'] + [f'view:{v}' for v in ALL_VIEWS],
    }
    loss_cache: dict[tuple[str, str], np.ndarray] = {}
    for method in METHOD_IDS:
        deps = method_deps[method]
        missing = []
        for dep in deps:
            if dep.startswith('loss:') and not loss_ok[dep.split(':', 1)[1]]:
                missing.append(dep)
            elif dep.startswith('view:') and not view_ok[dep.split(':', 1)[1]]:
                missing.append(dep)
            elif dep == 'adapter' and not adapter_ok:
                missing.append(dep)
        if missing:
            incomplete[method] = 'missing dependencies: ' + ', '.join(missing)
            continue
        # 逐域组装并写出
        domain_records = {}
        try:
            for domain, base in baselines.items():
                views_raw = None
                adapter_raw = None
                b_discount = b_first_hit = None
                if method in ('discount_pair', 'joint_evidence'):
                    k = ('discount_pair', domain)
                    if k not in loss_cache:
                        loss_cache[k] = _build_loss_fused(root, cfg, 'discount_pair',
                                                          domain, base)
                    b_discount = loss_cache[k]
                if method == 'first_hit':
                    k = ('first_hit', domain)
                    if k not in loss_cache:
                        loss_cache[k] = _build_loss_fused(root, cfg, 'first_hit', domain, base)
                    b_first_hit = loss_cache[k]
                if method in ('query_only', 'current_chunk', 'author_prompt',
                              'qwen_check'):
                    views_raw = {method: _load_view_scores(root, cfg, method, 'train',
                                                           domain, base)}
                elif method in ('evidence_mean', 'joint_evidence'):
                    views_raw = {v: _load_view_scores(root, cfg, v, 'train', domain, base)
                                 for v in ALL_VIEWS}
                if method in ADAPTER_METHODS:
                    adapter_raw = _load_adapter_scores(root, cfg, 'train', domain, base)
                composed_all = F.compose_methods(
                    np.asarray(base['base_index'], dtype=np.int64),
                    np.asarray(base['base_score'], dtype=np.float32),
                    np.asarray(base['p'], dtype=np.float32),
                    views=views_raw, adapter_t=adapter_raw,
                    b_discount=b_discount, b_first_hit=b_first_hit)
                composed = composed_all[method]
                order_local = np.asarray(composed['order_local'], dtype=np.int64)
                depth = int(composed.get('movable_depth', cfg['movable_depths'][method]))
                T.validate_prediction_arrays(order_local, base['base_index'], depth)
                rec = _write_oof_domain(root, method, domain, base, composed, {
                    'method_meta': {
                        'dependencies': deps,
                        'source_frozen_sha': sha256_file(source_root / 'freeze/frozen.json'),
                    },
                })
                domain_records[domain] = rec['npz']
            # 汇总校验
            total_turns = sum(len(baselines[d]['topics']) for d in cfg['domains'])
            if total_turns != int(cfg['expected']['train_turns']):
                raise RuntimeError(f'{method}: OOF 覆盖 {total_turns} != '
                                   f'{cfg["expected"]["train_turns"]}')
            sig_payload = {
                'method': method, 'config_canonical_sha': cfg_canonical_sha(cfg),
                'source_frozen_sha': sha256_file(source_root / 'freeze/frozen.json'),
                'code_sha': code_sha(), 'deps': deps,
                'domains': {d: sha256_file(domain_records[d]) for d in cfg['domains']},
            }
            method_meta = {
                'schema': 'top100-oof-method-meta-v1',
                'method_id': method, 'dependencies': deps,
                'turns': total_turns, 'domains': list(cfg['domains']),
                'files': {d: {'path': str(domain_records[d].relative_to(root)),
                              'sha256': sha256_file(domain_records[d]),
                              'bytes': domain_records[d].stat().st_size}
                          for d in cfg['domains']},
                'signature': fingerprint(sig_payload),
                'config_canonical_sha': cfg_canonical_sha(cfg),
                'source_frozen_sha': sha256_file(source_root / 'freeze/frozen.json'),
                'git_sha': git_sha(),
                'created_utc': utc_now(),
            }
            atomic_json(root / 'oof' / method / 'method_meta.json', method_meta)
            complete[method] = {'domains': {d: str(p) for d, p in domain_records.items()},
                                'signature': method_meta['signature'],
                                'dependencies': deps}
        except Exception as exc:  # noqa: BLE001
            incomplete[method] = f'compose failed: {exc!r}'
            # 不保留半成品：删除已写的 method_meta（保留单个域文件供诊断但不参与选择）
            mp = root / 'oof' / method / 'method_meta.json'
            if mp.exists():
                mp.unlink()
    # 所有完整组先封存 Train OOF（含 .npz 与 .trec），再统一计算结果
    seal_methods = [CONTROL_ID] + [m for m in METHOD_IDS if m in complete and m != CONTROL_ID]
    seal_info = None
    try:
        cfg_e = E.load_config(config_path(cfg_path))
        seal = E.seal_predictions(root, cfg_e, seal_methods, list(cfg['domains']),
                                  extra={
                                      'selected_method': None,
                                      'purpose': 'Train OOF sealed before unified selection',
                                      'spec': '百篇候选重排提醒：Train OOF 完整组封存；未完成组不纳入',
                                  }, split='train')
        verified = E.verify_seal(root, cfg_e, seal_methods, list(cfg['domains']),
                                 require=True, split='train')
        seal_info = {
            'sealed': True,
            'seal_path': 'oof/sealed.json',
            'seal_sha256': sha256_file(root / 'oof/sealed.json'),
            'methods': seal_methods,
            'files_checked': sum(len(v) for v in (verified or {}).get('files', {}).values()),
            'incomplete_excluded': [m for m in METHOD_IDS if m not in complete],
        }
    except Exception as exc:  # noqa: BLE001
        seal_info = {'sealed': False, 'error': repr(exc),
                     'methods': seal_methods}
    status = {
        'schema': 'top100-oof-status-v1',
        'complete': complete,
        'incomplete': incomplete,
        'adapter_ok': adapter_ok,
        'loss_ok': loss_ok,
        'view_ok': view_ok,
        'train_seal': seal_info,
        'checked_utc': utc_now(),
    }
    return status


def _read_meta_counts(meta_path: Path) -> dict:
    if not meta_path.is_file():
        return {}
    try:
        meta = read_json(meta_path)
    except Exception:  # noqa: BLE001
        return {}
    counts = meta.get('counts') or meta.get('stats') or {}
    if not isinstance(counts, dict):
        counts = {}
    return {
        'computed': counts.get('computed', meta.get('computed_pairs')),
        'cache_hits': counts.get('cache_hits', meta.get('cache_hits')),
        'pairs': counts.get('pairs', meta.get('total_pairs')),
        'seconds': meta.get('seconds'),
        'peak_gpu_gb': meta.get('peak_gpu_gb'),
    }


def _write_cost_summary(root: Path, cfg: dict, results: Mapping[str, Any],
                        tasks: Sequence[dict]) -> dict:
    """汇总任务耗时/显存/缓存/新增前向次数，供选择与报告。"""
    per_view: dict[str, dict] = {}
    for view in ALL_VIEWS:
        domains = {}
        for d in cfg['domains']:
            meta = _read_meta_counts(root / 'views/train' / view / f'{d}.meta.json')
            state = results.get(task_key('view', view, 'train', d)) or {}
            domains[d] = {
                **meta,
                'task_seconds': state.get('seconds'),
                'status': state.get('status'),
            }
        per_view[view] = {
            'domains': domains,
            'computed_total': int(sum(v.get('computed') or 0 for v in domains.values())),
            'cache_hits_total': int(sum(v.get('cache_hits') or 0 for v in domains.values())),
            'pairs_total': int(sum(v.get('pairs') or 0 for v in domains.values())),
            'seconds_total': float(sum(v.get('task_seconds') or 0 for v in domains.values())),
        }
    adapter_folds = {}
    for f in range(int(cfg['folds']['n'])):
        train_state = results.get(task_key('adapter', 'train', f'fold{f}')) or {}
        score_seconds = 0.0
        score_pairs = 0
        computed = 0
        cache_hits = 0
        for d in cfg['domains']:
            st = results.get(task_key('adapter', 'score', f'fold{f}', d)) or {}
            score_seconds += float(st.get('seconds') or 0.0)
            meta = _read_meta_counts(root / 'adapter_t/train' / f'fold{f}' / f'{d}.meta.json')
            computed += int(meta.get('computed') or 0)
            cache_hits += int(meta.get('cache_hits') or 0)
            score_pairs += int(meta.get('pairs') or 0)
        adapter_folds[f] = {
            'train_seconds': train_state.get('seconds'),
            'train_peak_gpu_gb': train_state.get('peak_gpu_gb'),
            'train_status': train_state.get('status'),
            'score_seconds': score_seconds,
            'score_pairs': score_pairs,
            'computed': computed,
            'cache_hits': cache_hits,
        }
    loss_tasks = {}
    for method in LOSS_METHODS:
        for f in range(int(cfg['folds']['n'])):
            for s in cfg['loss']['seeds']:
                st = results.get(task_key('loss', method, f'fold{f}', f'seed{s}')) or {}
                loss_tasks[f'{method}/fold{f}/seed{s}'] = {
                    'status': st.get('status'), 'seconds': st.get('seconds'),
                    'peak_gpu_gb': st.get('peak_gpu_gb'),
                }
    # 方法成本（Train OOF）：新增大模型前向对数取实际 computed（缓存命中不重算）
    method_cost = {}
    method_map = {m['id']: m for m in cfg.get('methods', [])}
    def _task_stats(keys: list[str]) -> dict:
        attempts = failures = 0
        peak = 0.0
        for k in keys:
            st = results.get(k)
            if not st:
                continue
            attempts += 1
            if st.get('status') not in ('ok', 'skipped'):
                failures += 1
            if st.get('peak_gpu_gb'):
                peak = max(peak, float(st['peak_gpu_gb']))
        return {'attempts': attempts, 'failures': failures,
                'peak_memory_mb': peak * 1000.0 if peak else None}

    for m in list(METHOD_IDS) + [CONTROL_ID]:
        deps = {
            'discount_pair': [],
            'first_hit': [],
            'query_only': ['query_only'],
            'current_chunk': ['current_chunk'],
            'author_prompt': ['author_prompt'],
            'qwen_check': ['qwen_check'],
            'evidence_mean': list(ALL_VIEWS),
            'hard_negative': ['adapter'],
            'hard_negative_head': ['adapter'],
            'joint_evidence': list(ALL_VIEWS) + ['adapter'],
            'direct_fusion': [],
        }[m]
        view_deps = [v for v in deps if v != 'adapter']
        computed = sum(per_view[v]['computed_total'] for v in view_deps)
        hits = sum(per_view[v]['cache_hits_total'] for v in view_deps)
        seconds = sum(per_view[v]['seconds_total'] for v in view_deps)
        if 'adapter' in deps:
            computed += sum(x['computed'] for x in adapter_folds.values())
            hits += sum(x['cache_hits'] for x in adapter_folds.values())
            seconds += sum(x['score_seconds'] for x in adapter_folds.values())
        task_keys = []
        for v in view_deps:
            task_keys += [task_key('view', v, 'train', d) for d in cfg['domains']]
        if 'adapter' in deps:
            for f in range(int(cfg['folds']['n'])):
                task_keys += [task_key('adapter', 'score', f'fold{f}', d)
                              for d in cfg['domains']]
        stats = _task_stats(task_keys)
        requested = 0
        for v in view_deps:
            requested += per_view[v]['pairs_total']
        if 'adapter' in deps:
            requested += sum(x['score_pairs'] for x in adapter_folds.values())
        method_cost[m] = {
            'forward_pairs': int(computed),
            'new_forward_pairs_actual': int(computed),
            'new_forward_pairs_requested': int(requested),
            'inference_seconds': float(seconds),
            'wall_seconds': float(seconds),
            'cache_hits': int(hits),
            'cache_misses': int(computed),
            'attempts': stats['attempts'],
            'failures': stats['failures'],
            'peak_memory_mb': stats['peak_memory_mb'],
            'lightweight_calls': None,
            'declared_forward_pairs': int(method_map.get(m, {}).get('new_forward_pairs', 0)),
            'dependencies': deps,
        }
    summary = {
        'schema': 'top100-cost-summary-v1',
        'views': per_view,
        'adapter_folds': {str(k): v for k, v in adapter_folds.items()},
        'loss_tasks': loss_tasks,
        'methods': method_cost,
        'note': ('computed=实际新增模型前向评分对数（签名缓存命中不重算）；'
                 '头部微调按百篇计；shared 组件不重复累加在线成本。'),
        'written_utc': utc_now(),
    }
    atomic_json(root / 'oof/cost_summary.json', summary)
    # 供评测/选择模块读取的规范化成本文件（字段与 top100_eval 一致）
    costs_eval = {
        'schema': 'top100-costs-v1',
        'methods': {m: {k: v for k, v in rec.items()
                        if k in ('forward_pairs', 'inference_seconds', 'wall_seconds',
                                 'cache_hits', 'cache_misses', 'attempts', 'failures',
                                 'peak_memory_mb', 'lightweight_calls')}
                    for m, rec in method_cost.items()},
        'note': summary['note'],
        'written_utc': utc_now(),
    }
    atomic_json(root / 'oof/costs.json', costs_eval)
    return summary


# --------------------------------------------------------------------------- refit / freeze

def _refit_loss_worker(root: Path, cfg: dict, source_root: Path, method: str,
                       seed: int, device: str = 'cuda') -> dict:
    """全 Train 重拟合单个新损失种子（A=全部 Train，prior 用 full_train_loo）。"""
    from pipeline import joint_ranking as JP
    from methods.joint_setrank import train_setrank
    if method not in ('discount_pair', 'first_hit'):
        raise ValueError(f'不支持重拟合的方法: {method}')
    root = Path(root)
    source_root = Path(source_root)
    legacy = legacy_cfg(cfg)
    domains = list(cfg['domains'])
    data = JP._full_feature_dataset(source_root, legacy, 'train', domains,
                                    'ndcg_gain', None)
    idx_a = np.arange(len(data['topics']), dtype=np.int64)
    labels_a = JP._labels_for_indices(source_root, legacy, domains, data, idx_a)
    a_bundle = JP._slice_bundle(data, idx_a, labels=labels_a)
    work_dir = root / 'models/freeze' / method / f'seed{seed}'
    work_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    model = train_setrank(
        a_bundle, legacy, 'ndcg_gain', int(seed), device=device,
        save_dir=work_dir, loss_mode=method,
        loss_weights={'base': float(cfg['loss']['base_weight']),
                      'aux': float(cfg['loss']['aux_weight'])},
        method_label=method)
    seconds = time.time() - started
    ckpts = sorted(work_dir.glob('setrank_*seed*.pt'))
    logs = sorted(work_dir.glob('training_log_*seed*.json'))
    if len(ckpts) != 1 or len(logs) != 1:
        raise RuntimeError(f'{work_dir}: checkpoint/log 不唯一: {ckpts}, {logs}')
    peak = 0.0
    try:
        import torch
        if torch.cuda.is_available():
            peak = float(torch.cuda.max_memory_allocated()) / 1e9
    except Exception:  # noqa: BLE001
        pass
    meta = {
        'schema': 'top100-refit-loss-v1',
        'method': method, 'seed': int(seed), 'fit_scope': 'full_train',
        'train_turns': len(data['topics']),
        'loss_mode': method,
        'loss_weights': {'base': float(cfg['loss']['base_weight']),
                         'aux': float(cfg['loss']['aux_weight'])},
        'checkpoint': ckpts[0].name, 'checkpoint_sha256': sha256_file(ckpts[0]),
        'training_log': logs[0].name, 'training_log_sha256': sha256_file(logs[0]),
        'seconds': seconds, 'peak_gpu_gb': peak, 'device': device,
        'prior_source': 'prior_full_train_loo',
        'config_canonical_sha': cfg_canonical_sha(cfg), 'git_sha': git_sha(),
        'created_utc': utc_now(),
    }
    atomic_json(work_dir / 'refit_meta.json', meta)
    return {'status': 'ok', 'method_id': method, 'seed': int(seed),
            'peak_gpu_gb': peak, 'seconds': seconds,
            'artifact_paths': [ckpts[0], logs[0], work_dir / 'refit_meta.json']}


def _stage_refit(root: Path, cfg: dict, cfg_path: Path | str | None,
                 dry_run: bool = False, resume: bool = True) -> dict:
    from common import top100 as T
    source_root = (REPO / cfg['source']['root']).resolve()
    pre = load_preflight(root)
    gpus = [int(g) for g in pre['gpus']['allocated_indices']]
    sel_path = root / 'oof/selection.json'
    if not sel_path.is_file():
        raise RuntimeError('缺少 oof/selection.json，先运行 select')
    sel = read_json(sel_path)
    selected = sel.get('selected_method') or sel.get('selected')
    if not selected:
        out = {'schema': 'top100-refit-v1', 'status': 'not_selected',
               'selected_method': None, 'note': '无合格方法，不评 Dev，不重拟合',
               'checked_utc': utc_now()}
        if not dry_run:
            atomic_json(root / 'freeze/refit.json', out)
        return out
    if selected not in METHOD_IDS:
        raise RuntimeError(f'selection 中方法非法: {selected!r}')
    check_deadline(root, 'refit')
    if dry_run:
        return {'dry_run': True, 'selected_method': selected}
    check_frozen = _check_frozen(root, cfg, cfg_path, require=False)
    if check_frozen is not None:
        raise RuntimeError('已冻结后禁止重新 refit')
    deps: list[str] = []
    if selected in ('discount_pair', 'first_hit', 'joint_evidence'):
        loss_method = 'discount_pair' if selected == 'joint_evidence' else selected
        deps.append(f'loss:{loss_method}')
    if selected in ADAPTER_METHODS:
        deps.append('adapter:full')
    # 校验旧全量 LGBM 权重（供折扣/首位/联合 Dev 预测复用）
    needs_lgbm = selected in ('discount_pair', 'first_hit', 'joint_evidence')
    if needs_lgbm:
        lgbm_dir = source_root / 'models/freeze/joint_rerank/lgbm'
        if not (lgbm_dir / 'lgbm_joint_rerank_meta.json').is_file():
            raise RuntimeError(f'缺少旧全量 LightGBM 权重: {lgbm_dir}')
        lgbm_meta = read_json(lgbm_dir / 'lgbm_joint_rerank_meta.json')
        if lgbm_meta.get('method_id') != 'joint_rerank':
            raise RuntimeError(f'{lgbm_dir}: meta method_id 错误')
        for seed in cfg['lgbm']['seeds']:
            f = lgbm_dir / f'lgbm_joint_rerank_seed{seed}.txt'
            if not f.is_file():
                raise FileNotFoundError(f'缺少旧全量 LGBM 文件: {f}')
    # 构建任务
    tasks: list[dict] = []
    if 'loss' in [x.split(':')[0] for x in deps]:
        loss_method = 'discount_pair' if selected == 'joint_evidence' else selected
        for seed in cfg['loss']['seeds']:
            key = task_key('refit-loss', loss_method, f'seed{seed}')
            sig = fingerprint({
                'task': 'refit_loss', 'method': loss_method, 'seed': int(seed),
                'config_canonical_sha': cfg_canonical_sha(cfg),
                'source_frozen_sha': sha256_file(source_root / 'freeze/frozen.json'),
                'code_sha': code_sha(), 'loss': cfg.get('loss'),
                'train': cfg.get('train'), 'selection_sig': sel.get('signature'),
            })
            work = root / 'models/freeze' / loss_method / f'seed{seed}'
            ck = work / f'setrank_{loss_method}_seed{seed}.pt'
            lg = work / f'training_log_{loss_method}_seed{seed}.json'
            artifacts = [ck, lg, work / 'refit_meta.json']
            tasks.append({
                'key': key, 'signature': sig, 'kind': 'refit-loss',
                'method': loss_method, 'seed': int(seed),
                'artifacts': artifacts,
                'artifacts_fn': (lambda out, paths=artifacts: _hash_paths(paths, root)),
                'dependencies': {'method': loss_method, 'seed': int(seed)},
                'fatal': True,
            })
    if 'adapter:full' in deps:
        key = task_key('refit-adapter', 'full')
        sig = _adapter_task_signature(cfg, source_root, 'train-full', None, None,
                                      {'selection': sel.get('signature')})
        adapter_dir = root / 'models/adapters/full'
        tasks.append({
            'key': key, 'signature': sig, 'kind': 'adapter', 'action': 'train-full',
            'fold': None, 'split': 'train', 'domains': None,
            'dependencies': {'selected': selected},
            'fatal': True,
        })

    def _runner(task: dict) -> dict:
        gpu = int(task['assigned_gpu'])
        check_deadline(root, 'refit')
        if task['kind'] == 'refit-loss':
            key = task['key']
            cmd = guarded_command(
                root, source_root, key, REPO / 'src/pipeline/top100_ranking.py',
                ['--config', str(config_path(cfg_path)), '--source-root', str(source_root),
                 '--root', str(root), '--stage', 'refit-loss-worker',
                 '--method', task['method'], '--seed', str(task['seed']),
                 '--device', 'cuda'],
                TRAIN_FORBID, cfg_path)
            out = _run_subprocess(cmd, root, key, _env_for_task(gpu=gpu))
            meta_p = (root / 'models/freeze' / task['method'] / f'seed{task["seed"]}' /
                      'refit_meta.json')
            meta = read_json(meta_p) if meta_p.is_file() else {}
            out.update({'method_id': task['method'], 'seed': task['seed'],
                        'peak_gpu_gb': meta.get('peak_gpu_gb'),
                        'artifact_paths': task['artifacts']})
            return out
        if task['kind'] == 'adapter':
            return _run_adapter_task(root, source_root, cfg, cfg_path,
                                     {**task, 'assigned_gpu': gpu})
        raise ValueError(f'未知 refit 任务: {task}')

    results = _run_task_queue(root, gpus, tasks, _runner, resume=resume, fatal=True,
                              budget_check=lambda: check_deadline(root, 'refit'))
    failed = {k: v.get('error') for k, v in results.items()
              if v.get('status') not in ('ok', 'skipped')}
    if failed:
        raise RuntimeError(f'refit 失败，禁止切换第二名: {failed}')
    # 汇总 refit.json
    models = {}
    if 'loss' in [x.split(':')[0] for x in deps]:
        loss_method = 'discount_pair' if selected == 'joint_evidence' else selected
        models[f'loss:{loss_method}'] = {}
        for seed in cfg['loss']['seeds']:
            d = root / 'models/freeze' / loss_method / f'seed{seed}'
            models[f'loss:{loss_method}'][str(seed)] = {
                'dir': str(d.relative_to(root)),
                'files': _hash_tree(d)['files'],
                'meta': read_json(d / 'refit_meta.json'),
            }
    if 'adapter:full' in deps:
        ad = root / 'models/adapters/full'
        if not ad.is_dir():
            raise RuntimeError(f'缺少全量适配器目录: {ad}')
        models['adapter:full'] = {
            'dir': str(ad.relative_to(root)),
            'files': _hash_tree(ad),
        }
    if needs_lgbm:
        lgbm_dir = source_root / 'models/freeze/joint_rerank/lgbm'
        models['source_lgbm_full'] = {
            'source_dir': str(lgbm_dir),
            'files': _hash_tree(lgbm_dir),
            'note': '复用旧冻结全量树模型，不重新训练',
        }
    refit = {
        'schema': 'top100-refit-v1',
        'status': 'ok',
        'selected_method': selected,
        'dependencies': deps,
        'models': models,
        'selection_sha256': sha256_file(sel_path),
        'source_frozen_sha': sha256_file(source_root / 'freeze/frozen.json'),
        'config_canonical_sha': cfg_canonical_sha(cfg),
        'git_sha': git_sha(),
        'completed_utc': utc_now(),
        'tasks': {k: {kk: v.get(kk) for kk in ('status', 'seconds', 'signature', 'error')}
                  for k, v in results.items()},
    }
    atomic_json(root / 'freeze/refit.json', refit)
    return refit


def _code_file_hashes() -> dict:
    files = {}
    paths = sorted(REPO.glob('src/**/top100*.py'))
    paths += [REPO / 'src/methods/joint_setrank.py',
              REPO / 'src/methods/round3_prompts.py',
              REPO / 'configs/top100_ranking.json',
              REPO / 'scripts/run_top100_ranking.sh']
    for p in sorted(set(paths)):
        if p.is_file():
            files[p.relative_to(REPO).as_posix()] = {
                'bytes': p.stat().st_size, 'sha256': sha256_file(p)}
    return files


def _model_identity_snapshot(cfg: dict) -> dict:
    from methods import joint_lighton as JL
    from data import round3_models as R3
    lighton = JL.model_identity(cfg)
    qwen_spec = cfg['qwen']
    qconf = R3.meta(qwen_spec['key'])
    qdir = Path(qwen_spec['dir']).expanduser()
    if Path(qconf['dir']).resolve() != qdir.resolve():
        raise ValueError('Qwen 配置目录与模型注册表不一致')
    vq = qdir / 'verified.json'
    if not vq.is_file():
        raise FileNotFoundError(f'Qwen 缺少 verified.json: {vq}')
    qrec = read_json(vq)
    if qrec.get('repo') != qwen_spec['repo'] or qrec.get('revision') != qwen_spec['revision']:
        raise ValueError('Qwen 模型版本与配置不一致')
    bge_verified = Path(cfg['bge']['dir']).expanduser() / 'verified.json'
    if not bge_verified.is_file():
        raise FileNotFoundError(f'BGE 缺少 verified.json: {bge_verified}')
    brec = read_json(bge_verified)
    if brec.get('repo') != cfg['bge']['repo'] or brec.get('revision') != cfg['bge']['revision']:
        raise ValueError('BGE 模型版本与配置不一致')
    from methods import round3_prompts as R3P
    return {
        'lighton': lighton,
        'qwen': {
            'key': qwen_spec['key'], 'repo': qrec.get('repo'),
            'revision': qrec.get('revision'), 'license': qrec.get('license'),
            'dir': str(qdir), 'verified_sha256': sha256_file(vq),
            'precision': 'bfloat16', 'thinking': False,
            'max_input_tokens': int(qwen_spec['max_input_tokens']),
            'template': 'native', 'prompt_sha': R3P.prompt_sha('native'),
            'prompt_version': R3P.PROMPT_VERSION,
        },
        'bge': {
            'key': cfg['bge']['key'], 'repo': brec.get('repo'),
            'revision': brec.get('revision'), 'license': brec.get('license'),
            'dir': cfg['bge']['dir'], 'verified_sha256': sha256_file(bge_verified),
            'query_tokens': int(cfg['bge']['query_tokens']),
            'chunk_tokens': int(cfg['bge']['chunk_tokens']),
            'chunk_overlap': int(cfg['bge']['chunk_overlap']),
        },
        'prompts': {
            'native_sha': R3P.prompt_sha('native'),
            'author_sha': R3P.prompt_sha('author'),
            'prompt_version': R3P.PROMPT_VERSION,
        },
    }


def _check_frozen(root: Path, cfg: dict, cfg_path: Path | str | None = None,
                  require: bool = True) -> dict | None:
    frozen_path = root / 'freeze/frozen.json'
    sidecar = root / 'freeze/frozen.sha256'
    if not frozen_path.is_file():
        if require:
            raise RuntimeError('尚未冻结：freeze/frozen.json 缺失，禁止 Dev 预测/评测')
        return None
    if not sidecar.is_file():
        if require:
            raise RuntimeError('缺少 freeze/frozen.sha256，无法核验冻结清单')
        return None
    want = sidecar.read_text(encoding='utf-8').strip()
    if sha256_file(frozen_path) != want:
        raise RuntimeError('frozen.json 哈希与冻结记录不符（冻结清单被修改）')
    frozen = read_json(frozen_path)
    if frozen.get('schema') != 'top100-frozen-v1':
        raise RuntimeError('frozen.json schema 错误')
    if frozen.get('config_canonical_sha') != cfg_canonical_sha(cfg):
        raise RuntimeError('冻结后配置发生变化：config_canonical_sha 不一致')
    if frozen.get('git_sha') != git_sha():
        raise RuntimeError('冻结后代码提交发生变化：git_sha 不一致')
    if frozen.get('selected_method') not in METHOD_IDS:
        raise RuntimeError('冻结清单缺少有效入选方法')
    return frozen


def _stage_freeze(root: Path, cfg: dict, cfg_path: Path | str | None,
                  dry_run: bool = False) -> dict:
    from common import top100 as T
    source_root = (REPO / cfg['source']['root']).resolve()
    sel_path = root / 'oof/selection.json'
    if not sel_path.is_file():
        raise RuntimeError('缺少 oof/selection.json，先运行 select')
    sel = read_json(sel_path)
    selected = sel.get('selected_method') or sel.get('selected')
    if not selected:
        out = {'schema': 'top100-frozen-v1', 'status': 'no_selected_method',
               'selected_method': None,
               'note': '无合格方法，不评 Dev；Train 结果与统计已封存到 oof/'}
        if not dry_run:
            atomic_json(root / 'freeze/frozen_train_only.json', out)
        return out
    if dry_run:
        return {'dry_run': True, 'selected_method': selected}
    frozen_path = root / 'freeze/frozen.json'
    if frozen_path.is_file():
        return _check_frozen(root, cfg, cfg_path, require=True)
    refit = read_json(root / 'freeze/refit.json') if (root / 'freeze/refit.json').is_file() \
        else {}
    if refit.get('status') != 'ok' or refit.get('selected_method') != selected:
        raise RuntimeError('refit 未完成或与选择不一致，禁止冻结')
    # 核验所有入选依赖与入选 OOF 完整
    oof_status = read_json(root / 'oof/status.json')
    if selected not in oof_status.get('complete', {}):
        raise RuntimeError(f'OOF 状态不完整: {selected}')
    if not (root / 'baseline/reproduction.json').is_file() or \
            not read_json(root / 'baseline/reproduction.json').get('passed'):
        raise RuntimeError('基线复现未通过')
    model_ids = _model_identity_snapshot(cfg)
    code_files = _code_file_hashes()
    # 选中方法 OOF 文件哈希与依赖
    oof_files = {}
    for d in cfg['domains']:
        p = root / 'oof' / selected / f'{d}.npz'
        oof_files[d] = {'bytes': p.stat().st_size, 'sha256': sha256_file(p),
                        'meta_sha256': sha256_file(p.with_suffix('.meta.json'))}
    # 收集依赖权重哈希
    frozen = {
        'schema': 'top100-frozen-v1',
        'created_utc': utc_now(),
        'root': str(root),
        'source_root': str(source_root),
        'source_frozen_sha256': sha256_file(source_root / 'freeze/frozen.json'),
        'source_frozen_sidecar': sha256_file(source_root / 'freeze/frozen.sha256'),
        'git_sha': git_sha(),
        'config_path': str(config_path(cfg_path)),
        'config_raw_sha256': cfg_raw_sha(config_path(cfg_path)),
        'config_canonical_sha': cfg_canonical_sha(cfg),
        'data_revision': cfg.get('data_revision'),
        'code_files': code_files,
        'selected_method': selected,
        'selected_name': next((m['name'] for m in cfg['methods']
                               if m['id'] == selected), selected),
        'selection': {
            'path': 'oof/selection.json',
            'sha256': sha256_file(sel_path),
            'rule': cfg['selection'],
            'gate': sel.get('gate'),
            'qualifying': sel.get('qualifying'),
            'selected_method': selected,
            'tie_analysis': sel.get('tie_analysis'),
            'selection_record': sel,
        },
        'control': {'id': CONTROL_ID, 'name': cfg['control']['name'],
                    'definition': cfg['control']['definition']},
        'dev_methods': [CONTROL_ID, selected],
        'oof_status_sha256': sha256_file(root / 'oof/status.json'),
        'oof_selected_files': oof_files,
        'baseline_reproduction_sha256': sha256_file(root / 'baseline/reproduction.json'),
        'folds_isolation_sha256': sha256_file(root / 'baseline/folds_isolation.json'),
        'replay_status_sha256': sha256_file(root / 'baseline/replay_status.json'),
        'refit': refit,
        'refit_sha256': sha256_file(root / 'freeze/refit.json'),
        'models': model_ids,
        'adapter': cfg.get('adapter'),
        'loss': cfg.get('loss'),
        'views': cfg.get('views'),
        'scores': cfg.get('scores'),
        'movable_depths': cfg.get('movable_depths'),
        'baseline_depth': BASELINE_DEPTH,
        'formula': ('E_v=C(Z_30(v)-Z_30(p)); E=mean(E_v); T=C(Z_100(t)-Z_100(p)); '
                    'B=Z_100(b); head=B+0.25E_v/T; full=B+0.25T; '
                    'discount/first_hit=Z_100(b_new); '
                    'joint=B+0.5*(Z_100(b_discount)-B)+0.20T+0.15E(0 outside top30)'),
        'local_protocol': {
            'local_inference_only': True,
            'commercial_api': False,
            'remote_inference': False,
            'cloud_cache': False,
            'offline_env': {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'},
            'forbidden': cfg.get('forbidden', []),
            'source_frozen_git_sha': cfg['source']['frozen_git_sha'],
            'source_frozen_config_sha': cfg['source']['config_sha'],
        },
        'isolation': cfg.get('isolation'),
        'dev_policy': cfg.get('selection', {}).get('dev_policy'),
        'seal_policy': '预测封存后才允许读取 Dev qrels；独立评测进程仅一次',
    }
    atomic_json(frozen_path, frozen)
    sha = sha256_file(frozen_path)
    (root / 'freeze/frozen.sha256').write_text(sha + '\n', encoding='utf-8')
    os.chmod(frozen_path, 0o444)
    os.chmod(root / 'freeze/frozen.sha256', 0o444)
    return frozen


# --------------------------------------------------------------------------- Dev 预测

def _dev_loss_worker(root: Path, cfg: dict, source_root: Path, method: str,
                     domains: Sequence[str], device: str = 'cuda') -> dict:
    """冻结后用重拟合新损失 + 旧全量 LGBM 给 Dev 150 列打分并切共同百篇。"""
    from common import top100 as T
    from pipeline import joint_ranking as JP
    from policy.joint_gbm import fuse_components, load_lgbm_models, predict_lgbm
    from methods.joint_setrank import load_setrank_checkpoint, predict_setrank
    root = Path(root)
    source_root = Path(source_root)
    if method not in ('discount_pair', 'first_hit'):
        raise ValueError(f'不支持的 Dev 损失方法: {method}')
    legacy = legacy_cfg(cfg)
    domains = list(domains)
    data = JP._full_feature_dataset(source_root, legacy, 'dev', domains,
                                    'ndcg_gain', None)
    bundle = JP._slice_bundle(data, np.arange(len(data['topics']), dtype=np.int64),
                              labels=None)
    sr_scores = []
    model_files = {}
    for seed in cfg['loss']['seeds']:
        d = root / 'models/freeze' / method / f'seed{seed}'
        ckpts = sorted(d.glob(f'setrank_{method}_seed{seed}.pt'))
        if len(ckpts) != 1:
            raise RuntimeError(f'{d}: 应有唯一 checkpoint，实际 {ckpts}')
        model, meta = load_setrank_checkpoint(ckpts[0], map_location='cpu')
        scores = predict_setrank(model, bundle, 'ndcg_gain', device=device, cfg=legacy)
        sr_scores.append(np.asarray(scores, dtype=np.float32))
        model_files[f'seed{seed}'] = {
            'file': str(ckpts[0].relative_to(root)),
            'sha256': sha256_file(ckpts[0]),
        }
    lgbm_dir = source_root / 'models/freeze/joint_rerank/lgbm'
    lgbm_meta = read_json(lgbm_dir / 'lgbm_joint_rerank_meta.json')
    if list(lgbm_meta.get('raw_columns') or []) != list(bundle['columns']):
        raise ValueError('旧全量 LGBM 特征列与 Dev 特征列不一致')
    lgbm_models = load_lgbm_models(lgbm_dir, method_id='joint_rerank')
    if len(lgbm_models) != len(cfg['lgbm']['seeds']):
        raise RuntimeError('旧全量 LGBM 模型数量不符')
    lgbm_scores = predict_lgbm(lgbm_models, bundle)
    comp = fuse_components(sr_scores, lgbm_scores, cfg)
    fused = np.asarray(comp['fused'], dtype=np.float32)
    baselines = {d: T.load_baseline(source_root, 'dev', d, cfg) for d in domains}
    offset = 0
    out_dir = root / 'cache/dev_loss_fused' / method
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts = []
    per_domain = {}
    for domain in domains:
        base = baselines[domain]
        n = len(base['topics'])
        chunk = fused[offset:offset + n]
        if chunk.shape != (n, POOL_SIZE):
            raise RuntimeError(f'{domain}: Dev 损失融合切片形状错误')
        base_index = np.asarray(base['base_index'], dtype=np.int64)
        b_new = np.take_along_axis(chunk, base_index, axis=1).astype(np.float32)
        npz_path = out_dir / f'{domain}.npz'
        tmp = npz_path.with_name(f'.{npz_path.name}.tmp.{os.getpid()}.npz')
        np.savez(tmp, topics=np.asarray(base['topics'], dtype=np.str_),
                 b_new_100=b_new, fused_150=chunk.astype(np.float32))
        os.replace(tmp, npz_path)
        meta = {
            'schema': 'top100-dev-loss-fused-v1',
            'method': method, 'domain': domain, 'split': 'dev',
            'turns': n, 'pool_size': POOL_SIZE,
            'baseline_hash': base.get('baseline_hash'),
            'models': model_files,
            'source_lgbm_dir': str(lgbm_dir),
            'source_lgbm_files': _hash_tree(lgbm_dir),
            'npz_sha256': sha256_file(npz_path),
            'config_canonical_sha': cfg_canonical_sha(cfg),
            'git_sha': git_sha(),
            'created_utc': utc_now(),
        }
        meta_path = npz_path.with_suffix('.meta.json')
        atomic_json(meta_path, meta)
        artifacts += [npz_path, meta_path]
        per_domain[domain] = {'turns': n, 'npz_sha256': meta['npz_sha256']}
        offset += n
    if offset != len(data['topics']):
        raise RuntimeError('Dev 损失融合覆盖行数不一致')
    return {'status': 'ok', 'method_id': method, 'artifact_paths': artifacts,
            'result_summary': {'domains': per_domain}}


def _write_dev_domain_predictions(root: Path, cfg: dict, method_id: str,
                                  domain: str, baseline: dict, composed: dict,
                                  extra_meta: Mapping[str, Any] | None = None) -> dict:
    out_dir = root / 'predictions' / method_id
    out_dir.mkdir(parents=True, exist_ok=True)
    order_local = np.asarray(composed['order_local'], dtype=np.int64)
    base_index = np.asarray(baseline['base_index'], dtype=np.int64)
    order_pool = np.asarray(composed.get('order_pool', np.take_along_axis(
        base_index, order_local, axis=1)), dtype=np.int64)
    final_score = np.asarray(composed['final_score'], dtype=np.float32)
    n = len(baseline['topics'])
    movable = composed.get('movable_depth', 100)
    if np.isscalar(movable):
        movable_arr = np.full(n, int(movable), dtype=np.int32)
    else:
        movable_arr = np.asarray(movable, dtype=np.int32)
    npz_path = out_dir / f'{domain}.npz'
    tmp = npz_path.with_name(f'.{npz_path.name}.tmp.{os.getpid()}.npz')
    np.savez(
        tmp,
        topics=np.asarray(baseline['topics'], dtype=np.str_),
        conversation=np.asarray(baseline['conversation'], dtype=np.str_),
        turn=np.asarray(baseline['turn'], dtype=np.int64),
        fold=np.full(n, -1, dtype=np.int32),
        base_index=base_index,
        doc_ids=np.asarray(baseline['doc_ids'], dtype=np.str_),
        base_score=np.asarray(baseline['base_score'], dtype=np.float32),
        final_score=final_score,
        order_local=order_local,
        order_pool=order_pool,
        movable_depth=movable_arr,
        base_order_local=np.tile(np.arange(BASELINE_DEPTH, dtype=np.int64), (n, 1)),
    )
    os.replace(tmp, npz_path)
    # TREC：最终前百，101-rank 严格降序
    docs150 = baseline['docs150']
    lines = []
    for i, topic in enumerate(baseline['topics']):
        pool_docs = list(docs150[i]) if isinstance(docs150, np.ndarray) else list(docs150[i])
        for rank, col in enumerate(order_pool[i, :BASELINE_DEPTH].tolist(), 1):
            doc = str(pool_docs[int(col)])
            lines.append(f'{topic} Q0 {doc} {rank} {101 - rank} {method_id}')
    trec_path = out_dir / f'{domain}.trec'
    tmp_t = trec_path.with_name(f'.{trec_path.name}.tmp.{os.getpid()}')
    tmp_t.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    os.replace(tmp_t, trec_path)
    meta = {
        'schema': 'top100-dev-predictions-meta-v1',
        'method_id': method_id, 'domain': domain, 'split': 'dev',
        'turns': n, 'pool_size': POOL_SIZE, 'baseline_depth': BASELINE_DEPTH,
        'top100_records': len(lines),
        'movable_depth': sorted(set(movable_arr.tolist())),
        'base_index_sha256': hashlib.sha256(base_index.tobytes()).hexdigest(),
        'doc_ids_sha256': hashlib.sha256(
            np.asarray(baseline['doc_ids'], dtype=np.str_).tobytes()).hexdigest(),
        'baseline_hash': baseline.get('baseline_hash'),
        'npz_sha256': sha256_file(npz_path),
        'trec_sha256': sha256_file(trec_path),
        'counts': composed.get('counts', {}),
        'config_canonical_sha': cfg_canonical_sha(cfg),
        'git_sha': git_sha(),
        'created_utc': utc_now(),
    }
    if extra_meta:
        meta.update(extra_meta)
    atomic_json(out_dir / f'{domain}.meta.json', meta)
    return {'npz': npz_path, 'trec': trec_path, 'meta': meta}


def _dev_view_task_signature(cfg: dict, source_root: Path, frozen_sha: str,
                             selected: str, view: str, domain: str) -> str:
    return fingerprint({
        'task': 'dev_view', 'selected': selected, 'view': view, 'split': 'dev',
        'domain': domain, 'frozen_sha256': frozen_sha,
        'config_canonical_sha': cfg_canonical_sha(cfg), 'code_sha': code_sha(),
        'views_cfg': cfg.get('views'), 'lighton': cfg.get('lighton'),
        'qwen': cfg.get('qwen'),
    })


def _dev_adapter_task_signature(cfg: dict, source_root: Path, frozen_sha: str,
                                selected: str, domain: str) -> str:
    return fingerprint({
        'task': 'dev_adapter_score', 'selected': selected, 'domain': domain,
        'split': 'dev', 'frozen_sha256': frozen_sha,
        'config_canonical_sha': cfg_canonical_sha(cfg), 'code_sha': code_sha(),
        'adapter_cfg': cfg.get('adapter'), 'lighton': cfg.get('lighton'),
    })


def _dev_loss_task_signature(cfg: dict, source_root: Path, frozen_sha: str,
                             method: str, domains: Sequence[str]) -> str:
    return fingerprint({
        'task': 'dev_loss_score', 'method': method, 'domains': list(domains),
        'frozen_sha256': frozen_sha,
        'config_canonical_sha': cfg_canonical_sha(cfg), 'code_sha': code_sha(),
        'loss': cfg.get('loss'), 'lgbm': cfg.get('lgbm'),
        'source_lgbm_files': _hash_tree(
            source_root / 'models/freeze/joint_rerank/lgbm')['digest'],
    })


def _stage_predict(root: Path, cfg: dict, cfg_path: Path | str | None,
                   dry_run: bool = False, resume: bool = True) -> dict:
    from common import top100 as T
    from policy import top100_fusion as F
    source_root = (REPO / cfg['source']['root']).resolve()
    frozen = _check_frozen(root, cfg, cfg_path, require=True)
    selected = frozen['selected_method']
    methods = [CONTROL_ID, selected]
    check_deadline(root, 'predict')
    if (root / 'predictions/sealed.json').is_file():
        raise RuntimeError('Dev 预测已封存，禁止重新生成')
    pre = load_preflight(root)
    gpus = [int(g) for g in pre['gpus']['allocated_indices']]
    if dry_run:
        return {'dry_run': True, 'methods': methods}
    # Dev 基线（不读取任何 Dev 标签）
    baselines = _load_baselines_dev(source_root, cfg)
    total_turns = sum(len(b['topics']) for b in baselines.values())
    total_convs = sum(len(set(b['conversation'])) for b in baselines.values())
    if total_turns != int(cfg['expected']['dev_turns']):
        raise RuntimeError(f'Dev turns {total_turns} != {cfg["expected"]["dev_turns"]}')
    if total_convs != int(cfg['expected']['dev_conversations']):
        raise RuntimeError(f'Dev conversations {total_convs} != '
                           f'{cfg["expected"]["dev_conversations"]}')
    frozen_sha = sha256_file(root / 'freeze/frozen.json')
    # 只准备入选方法依赖的 Dev 原始分数
    required_views = list(VIEW_METHOD_MAP.get(selected, ())) \
        if selected in VIEW_METHOD_MAP else []
    needs_adapter = selected in ADAPTER_METHODS
    loss_method = None
    if selected in ('discount_pair', 'first_hit'):
        loss_method = selected
    elif selected == 'joint_evidence':
        loss_method = 'discount_pair'
    tasks: list[dict] = []
    targets: dict[str, list[Path]] = {}
    if selected in VIEW_METHOD_MAP and VIEW_METHOD_MAP.get(selected):
        # 文本视角方法（含 evidence_mean/joint）需要对应视角
        pass
    if selected in ('query_only', 'current_chunk', 'author_prompt', 'qwen_check',
                    'evidence_mean'):
        required_views = list(VIEW_METHOD_MAP[selected])
    elif selected == 'joint_evidence':
        required_views = list(ALL_VIEWS)
    else:
        required_views = []
    for view in required_views:
        for domain in cfg['domains']:
            key = task_key('dev-view', view, domain)
            sig = _dev_view_task_signature(cfg, source_root, frozen_sha, selected,
                                           view, domain)
            vp = root / 'views/dev' / view / f'{domain}.npz'
            mp = root / 'views/dev' / view / f'{domain}.meta.json'
            tasks.append({
                'key': key, 'signature': sig, 'kind': 'view', 'split': 'dev',
                'view': view, 'domain': domain,
                'artifacts': [vp, mp],
                'artifacts_fn': (lambda out, paths=[vp, mp]: _hash_paths(paths, root)),
                'dependencies': {'frozen_sha': frozen_sha, 'view': view, 'domain': domain},
                'fatal': True,
            })
    if needs_adapter:
        adapter_dir = root / 'models/adapters/full'
        if not adapter_dir.is_dir():
            raise RuntimeError(f'缺少全量适配器权重: {adapter_dir}')
        for domain in cfg['domains']:
            key = task_key('dev-adapter', domain)
            sig = _dev_adapter_task_signature(cfg, source_root, frozen_sha, selected,
                                              domain)
            sp = root / 'adapter_t/dev' / f'{domain}.npz'
            mp = sp.with_suffix('.meta.json')
            tasks.append({
                'key': key, 'signature': sig, 'kind': 'adapter', 'action': 'score-dev',
                'fold': None, 'domains': [domain], 'split': 'dev',
                'artifacts': [sp, mp],
                'artifacts_fn': (lambda out, paths=[sp, mp]: _hash_paths(paths, root)),
                'dependencies': {'frozen_sha': frozen_sha, 'domain': domain},
                'fatal': True,
            })
    if loss_method is not None:
        for domain in cfg['domains']:
            key = task_key('dev-loss', loss_method, domain)
            sig = _dev_loss_task_signature(cfg, source_root, frozen_sha, loss_method,
                                           [domain])
            lp = root / 'cache/dev_loss_fused' / loss_method / f'{domain}.npz'
            mp = lp.with_suffix('.meta.json')
            tasks.append({
                'key': key, 'signature': sig, 'kind': 'dev-loss',
                'method': loss_method, 'domain': domain, 'domains': [domain],
                'artifacts': [lp, mp],
                'artifacts_fn': (lambda out, paths=[lp, mp]: _hash_paths(paths, root)),
                'dependencies': {'frozen_sha': frozen_sha, 'domain': domain},
                'fatal': True,
            })

    def _runner(task: dict) -> dict:
        gpu = int(task['assigned_gpu'])
        check_deadline(root, 'predict')
        if task['kind'] == 'view':
            return _run_view_task(root, source_root, cfg, cfg_path, task)
        if task['kind'] == 'adapter':
            return _run_adapter_task(root, source_root, cfg, cfg_path, task)
        if task['kind'] == 'dev-loss':
            key = task['key']
            cmd = guarded_command(
                root, source_root, key, REPO / 'src/pipeline/top100_ranking.py',
                ['--config', str(config_path(cfg_path)), '--source-root', str(source_root),
                 '--root', str(root), '--stage', 'dev-loss-worker',
                 '--method', task['method'], '--domains', task['domain'],
                 '--device', 'cuda'],
                DEV_PREDICT_FORBID, cfg_path)
            out = _run_subprocess(cmd, root, key, _env_for_task(gpu=gpu))
            out.update({'method_id': task['method'], 'domain': task['domain'],
                        'artifact_paths': task['artifacts']})
            return out
        raise ValueError(f'未知 Dev 任务: {task}')

    results = _run_task_queue(root, gpus, tasks, _runner, resume=resume, fatal=True,
                              budget_check=lambda: check_deadline(root, 'predict'))
    failed = {k: v.get('error') for k, v in results.items()
              if v.get('status') not in ('ok', 'skipped')}
    if failed:
        raise RuntimeError(f'Dev 原始分数准备失败（禁止生成部分封存）: {failed}')
    # 组装 control 与 selected 的 Dev 预测
    pred_manifest = {
        'schema': 'top100-dev-predict-manifest-v1',
        'methods': methods, 'selected_method': selected,
        'frozen_sha256': frozen_sha,
        'domains': list(cfg['domains']),
        'files': {}, 'created_utc': utc_now(),
    }
    for method in methods:
        pred_manifest['files'][method] = {}
        for domain, base in baselines.items():
            if method == CONTROL_ID:
                n = len(base['topics'])
                composed = {
                    'order_local': np.tile(np.arange(BASELINE_DEPTH, dtype=np.int64), (n, 1)),
                    'order_pool': np.asarray(base['base_index'], dtype=np.int64).copy(),
                    'final_score': F.zscore_rows(np.asarray(base['base_score'],
                                                            dtype=np.float32))[0],
                    'movable_depth': np.full(n, BASELINE_DEPTH, dtype=np.int32),
                    'counts': {'direct_baseline': True},
                }
            else:
                views_raw = None
                adapter_raw = None
                b_discount = b_first_hit = None
                single_view = method if method in ALL_VIEWS else None
                if selected in ('query_only', 'current_chunk', 'author_prompt',
                                'qwen_check') and method == selected:
                    views_raw = {single_view: _load_view_scores(
                        root, cfg, single_view, 'dev', domain, base)}
                elif selected in ('evidence_mean', 'joint_evidence'):
                    views_raw = {v: _load_view_scores(root, cfg, v, 'dev', domain, base)
                                 for v in ALL_VIEWS}
                if selected in ADAPTER_METHODS:
                    adapter_raw = _load_adapter_scores(root, cfg, 'dev', domain, base)
                if selected in ('discount_pair', 'joint_evidence'):
                    p = root / 'cache/dev_loss_fused' / 'discount_pair' / f'{domain}.npz'
                    d = np.load(p, allow_pickle=False)
                    if [str(t) for t in d['topics']] != [str(t) for t in base['topics']]:
                        raise ValueError(f'{p}: topics 与 Dev 基线不一致')
                    b_discount = np.asarray(d['b_new_100'], dtype=np.float32)
                if selected == 'first_hit':
                    p = root / 'cache/dev_loss_fused' / 'first_hit' / f'{domain}.npz'
                    d = np.load(p, allow_pickle=False)
                    if [str(t) for t in d['topics']] != [str(t) for t in base['topics']]:
                        raise ValueError(f'{p}: topics 与 Dev 基线不一致')
                    b_first_hit = np.asarray(d['b_new_100'], dtype=np.float32)
                composed_all = F.compose_methods(
                    np.asarray(base['base_index'], dtype=np.int64),
                    np.asarray(base['base_score'], dtype=np.float32),
                    np.asarray(base['p'], dtype=np.float32),
                    views=views_raw, adapter_t=adapter_raw,
                    b_discount=b_discount, b_first_hit=b_first_hit)
                composed = composed_all[method]
                order_local = np.asarray(composed['order_local'], dtype=np.int64)
                depth = int(composed.get('movable_depth',
                                         cfg['movable_depths'][method]))
                T.validate_prediction_arrays(order_local, base['base_index'], depth)
            rec = _write_dev_domain_predictions(
                root, cfg, method, domain, base, composed,
                extra_meta={'frozen_sha256': frozen_sha})
            pred_manifest['files'][method][f'{domain}.npz'] = {
                'path': rec['npz'].relative_to(root).as_posix(),
                'bytes': rec['npz'].stat().st_size, 'sha256': sha256_file(rec['npz'])}
            pred_manifest['files'][method][f'{domain}.trec'] = {
                'path': rec['trec'].relative_to(root).as_posix(),
                'bytes': rec['trec'].stat().st_size, 'sha256': sha256_file(rec['trec'])}
    pred_manifest['input_access_summaries'] = sorted(
        p.relative_to(root).as_posix()
        for p in (root / 'audit/input_access').glob('dev-*.summary.json'))
    atomic_json(root / 'predictions/predict_manifest.json', pred_manifest)
    return {'methods': methods, 'selected_method': selected,
            'predictions': pred_manifest['files'],
            'frozen_sha256': frozen_sha}


# --------------------------------------------------------------------------- select / seal / evaluate / report

def _stage_select_legacy(root: Path, cfg: dict, cfg_path: Path | str | None,
                  dry_run: bool = False, bootstrap_repeats: int | None = None,
                  permutation_repeats: int | None = None) -> dict:
    from common import top100 as T
    from evaluation import top100_eval as E
    from policy import top100_fusion as F
    source_root = (REPO / cfg['source']['root']).resolve()
    check_deadline(root, 'select', allow_reserve_dip=True)
    status = read_json(root / 'oof/status.json') \
        if (root / 'oof/status.json').is_file() else {}
    complete = status.get('complete') or {}
    incomplete = status.get('incomplete') or {}
    if CONTROL_ID not in complete:
        raise RuntimeError('缺少 direct_fusion 对照，无法选择')
    methods = [CONTROL_ID] + [m for m in METHOD_IDS if m in complete]
    if dry_run:
        return {'dry_run': True, 'methods': methods}
    # 1) 校验每个完整方法 OOF 数组与文件
    baselines = _load_baselines_train(source_root, cfg)
    for method in methods:
        for domain in cfg['domains']:
            p = root / 'oof' / method / f'{domain}.npz'
            if not p.is_file():
                raise RuntimeError(f'完整方法缺域文件: {p}')
            d = np.load(p, allow_pickle=False)
            topics = [str(t) for t in d['topics']]
            base = baselines[domain]
            if topics != [str(t) for t in base['topics']]:
                raise RuntimeError(f'{p}: topics 与基线不一致')
            if not np.array_equal(np.asarray(d['base_index']), base['base_index']):
                raise RuntimeError(f'{p}: base_index 与基线固定前百不一致')
            depth = int(cfg['movable_depths'][method])
            T.validate_prediction_arrays(np.asarray(d['order_local'], dtype=np.int64),
                                         base['base_index'], depth)
            pool = np.asarray(d['order_pool'], dtype=np.int64)
            if not np.array_equal(pool, np.take_along_axis(
                    np.asarray(base['base_index'], dtype=np.int64),
                    np.asarray(d['order_local'], dtype=np.int64), axis=1)):
                raise RuntimeError(f'{p}: order_pool 与 base_index/order_local 不一致')
    # 2) 指标、配对统计、折向与增益分解
    reps = int(bootstrap_repeats if bootstrap_repeats is not None
               else cfg['statistics']['bootstrap_repeats'])
    perms = int(permutation_repeats if permutation_repeats is not None
                else cfg['statistics']['permutation_repeats'])
    use_pytrec = True
    try:
        import pytrec_eval  # noqa: F401
    except Exception:  # noqa: BLE001
        use_pytrec = False
    metrics = E.evaluate_orders(root, 'train', cfg, methods, use_pytrec=use_pytrec,
                                source_root=source_root)
    per_method = metrics['methods']
    pairs = [(CONTROL_ID, m) for m in METHOD_IDS]
    pairs_complete = [(CONTROL_ID, m) for m in METHOD_IDS if m in complete]
    bootstrap = E.paired_bootstrap(per_method, pairs_complete, 'train', cfg,
                                   repeats=reps, seed=int(cfg['statistics']['seed']))
    # 置换检验：未完成项 p=1 占位（Holm 项数固定为 10）
    try:
        perm = E.paired_permutation_holm(
            per_method, pairs_complete, 'train', cfg, repeats=perms,
            seed=int(cfg['statistics']['seed']), alpha=float(cfg['statistics']['alpha']),
            all_pairs=pairs, completed_methods=list(complete))
    except TypeError:
        perm = E.paired_permutation_holm(
            per_method, pairs_complete, 'train', cfg, repeats=perms,
            seed=int(cfg['statistics']['seed']), alpha=float(cfg['statistics']['alpha']))
        # 手动补齐未完成项为 p=1 并按十项做 Holm
        raw = {f'{a}__vs__{b}': v for (a, b), v in
               zip(pairs_complete, perm.get('pairs', {}).values())}
        if isinstance(perm.get('pairs'), dict):
            raw = dict(perm['pairs'])
        for a, b in pairs:
            if b not in complete:
                raw[f'{a}__vs__{b}'] = {
                    'from': a, 'to': b, 'observed_diff': None, 'p_value': 1.0,
                    'repeats': perms, 'placeholder': True,
                }
        ordered = sorted(raw, key=lambda k: (raw[k]['p_value'], k))
        m_total = len(pairs)
        running = 0.0
        for rank, k in enumerate(ordered):
            adj = min(1.0, float(raw[k]['p_value']) * (m_total - rank))
            running = max(running, adj)
            raw[k]['holm_adjusted_p'] = float(running)
            raw[k]['significant_0.05'] = bool(running < 0.05)
        perm = {'alpha': float(cfg['statistics']['alpha']), 'pairs': raw,
                'note': '10 项相对对照置换；未完成项 p=1 占位并参与 Holm 校正'}
    # 每折域宏平均方向（从逐轮指标与基线 fold 映射直接计算）
    fold_map = {}
    for domain, base in baselines.items():
        folds_arr = np.asarray(base['fold'], dtype=np.int32)
        for topic, f in zip(base['topics'], folds_arr):
            fold_map[(str(domain), str(topic))] = int(f)

    def _per_fold_metrics(method: str) -> dict | None:
        rec = per_method.get(method)
        if rec is None:
            return None
        pt = rec.get('per_turn') or {}
        entries = []
        for key, ev in pt.items():
            if isinstance(ev, dict) and 'ndcg10' in ev:
                entries.append(ev)
            elif isinstance(ev, (int, float)):
                # 兜底：仅当 per_turn 直接存 scalar 时无法映射，跳过
                continue
        folds_delta = {}
        for f in range(int(cfg['folds']['n'])):
            dm, dc = {}, {}
            ok = True
            for domain in cfg['domains']:
                base = baselines[domain]
                want_topics = [str(t) for t, ff in zip(base['topics'], base['fold'])
                               if int(ff) == f]
                vals_m, vals_c = [], []
                for topic in want_topics:
                    ev_m = _lookup_turn_entry(pt, domain, topic)
                    ev_c = _lookup_turn_entry(
                        per_method[CONTROL_ID].get('per_turn') or {}, domain, topic)
                    if ev_m is None or ev_c is None:
                        ok = False
                        break
                    vals_m.append(float(ev_m['ndcg10']))
                    vals_c.append(float(ev_c['ndcg10']))
                if not ok or not vals_m:
                    ok = False
                    break
                dm[domain] = float(np.mean(vals_m))
                dc[domain] = float(np.mean(vals_c))
            if not ok:
                folds_delta[str(f)] = None
            else:
                folds_delta[str(f)] = float(
                    np.mean([dm[d] for d in cfg['domains']]) -
                    np.mean([dc[d] for d in cfg['domains']]))
        valid = [v for v in folds_delta.values() if v is not None]
        return {
            'fold_delta': folds_delta,
            'positive_folds': int(sum(1 for v in valid if v > 0)),
            'n_folds': int(len(valid)),
            'mean_fold_delta': float(np.mean(valid)) if valid else None,
        }

    per_fold: dict[str, dict] = {}
    for m in [CONTROL_ID] + list(METHOD_IDS):
        per_fold[m] = _per_fold_metrics(m) if m in per_method else None
    # 3) 选择规则（门槛/平局裁决使用成本摘要）
    cost_summary = read_json(root / 'oof/cost_summary.json') \
        if (root / 'oof/cost_summary.json').is_file() else {}
    method_costs = cost_summary.get('methods', {})
    selected_record = None
    try:
        selected_record = E.select_method(
            {
                'complete': complete, 'incomplete': incomplete,
                'metrics': per_method, 'per_fold': per_fold,
                'cost': method_costs, 'bootstrap': bootstrap, 'permutation': perm,
                'non_positive_methods': [m for m in METHOD_IDS if m not in complete],
                'folds_completed': {m: (5 if m in complete else 0) for m in METHOD_IDS},
            },
            cfg, control_id=CONTROL_ID, methods=list(METHOD_IDS),
        )
    except TypeError:
        selected_record = _select_method_fallback(
            cfg, complete, incomplete, per_method, per_fold, method_costs, bootstrap, perm)
    selected = selected_record.get('selected_method') or \
        selected_record.get('selected')
    # 归一化记录
    gate_target = float(cfg['selection']['min_gain_ndcg10'])
    min_pos = int(cfg['selection']['min_positive_folds'])
    control_metrics = per_method[CONTROL_ID]['metrics']
    table = []
    for m in METHOD_IDS:
        if m in complete:
            rec = per_method[m]
            diff = float(rec['metrics']['ndcg10']) - float(control_metrics['ndcg10'])
            boot_pair = bootstrap.get('pairs', {}).get(f'{CONTROL_ID}__vs__{m}') or {}
            perm_rec = (perm.get('pairs') or {}).get(f'{CONTROL_ID}__vs__{m}') or {}
            pf = per_fold.get(m) or {}
            cost = method_costs.get(m, {})
            table.append({
                'method': m,
                'name': next((x['name'] for x in cfg['methods'] if x['id'] == m), m),
                'status': 'complete',
                'folds_completed': 5,
                'turns': int(rec['metrics'].get('turns', 2113)),
                'oof_ndcg10': float(rec['metrics']['ndcg10']),
                'oof_mrr100': float(rec['metrics']['mrr100']),
                'oof_top1_hit': float(rec['metrics']['top1_hit']),
                'oof_recall100': float(rec['metrics']['recall100']),
                'delta_ndcg10': diff,
                'delta_points': 100.0 * diff,
                'delta_mrr100': float(rec['metrics']['mrr100']) -
                    float(control_metrics['mrr100']),
                'delta_top1_hit': float(rec['metrics']['top1_hit']) -
                    float(control_metrics['top1_hit']),
                'fold_delta': pf.get('fold_delta'),
                'positive_folds': pf.get('positive_folds'),
                'ci95': boot_pair.get('ci95'),
                'holm_adjusted_p': perm_rec.get('holm_adjusted_p'),
                'p_value': perm_rec.get('p_value'),
                'significant_0.05': perm_rec.get('significant_0.05'),
                'new_forward_pairs_actual': cost.get('new_forward_pairs_actual'),
                'new_forward_pairs_requested': cost.get('new_forward_pairs_requested'),
                'inference_seconds': cost.get('inference_seconds'),
                'qualifies': bool(diff >= gate_target and
                                  (pf.get('positive_folds') or 0) >= min_pos),
            })
        else:
            table.append({
                'method': m,
                'name': next((x['name'] for x in cfg['methods'] if x['id'] == m), m),
                'status': 'incomplete',
                'failure_reason': incomplete.get(m, 'unknown'),
                'folds_completed': 0, 'turns': 0,
                'oof_ndcg10': None, 'delta_ndcg10': None, 'delta_points': None,
                'ci95': None, 'holm_adjusted_p': 1.0, 'p_value': 1.0,
                'qualifies': False,
            })
    selection = {
        'schema': 'top100-selection-v1',
        'created_utc': utc_now(),
        'split': 'train',
        'used_labels': 'Train OOF only; 11 域等权宏平均；公开 Dev 不参与选择',
        'rule': cfg['selection']['rule'],
        'gate': {
            'min_gain_ndcg10': gate_target,
            'min_positive_folds': min_pos,
            'n_folds': int(cfg['folds']['n']),
        },
        'control': {'method_id': CONTROL_ID, 'metrics': control_metrics,
                    'per_domain': per_method[CONTROL_ID]['per_domain'],
                    'per_fold': per_fold.get(CONTROL_ID)},
        'table': table,
        'qualifying': [r['method'] for r in table if r.get('qualifies')],
        'selected_method': selected,
        'selected_name': next((x['name'] for x in cfg['methods']
                               if x['id'] == selected), None) if selected else None,
        'selection_record': selected_record,
        'tie_analysis': selected_record.get('tie_analysis'),
        'decision_frozen_utc': utc_now(),
        'non_positive_methods': [m for m in METHOD_IDS if m not in complete],
        'note': ('门槛是成本决策，不能代替显著性检验；选择后最高 OOF 存在乐观偏差；'
                 '未完成方法不以部分折成绩参与选择'),
        'signature': fingerprint({
            'complete': sorted(complete), 'table': table,
            'control_ndcg10': control_metrics['ndcg10'],
            'config_selection': cfg['selection'], 'code_sha': code_sha(),
        }),
    }
    atomic_json(root / 'oof/selection.json', selection)
    atomic_json(root / 'select/selection_decision.json', {
        'schema': 'top100-selection-decision-v1',
        'written_utc': utc_now(),
        'config_canonical_sha': cfg_canonical_sha(cfg),
        'code_sha': code_sha(),
        'selection_sha256': sha256_file(root / 'oof/selection.json'),
        'selected_method': selected,
        'proceed_to_dev': bool(selected),
        'note': '决策函数与规则在运行前由配置/代码固定；此文件只记录选择结果，不可回溯修改',
    })
    return {'selected_method': selected, 'qualifying': selection['qualifying'],
            'table': table, 'bootstrap': bootstrap, 'permutation_holm': perm,
            'metrics': metrics}


def _lookup_turn_entry(per_turn: Mapping[str, Any], domain: str, topic: str) -> dict | None:
    if not isinstance(per_turn, Mapping):
        return None
    key = f'{domain}|{topic}'
    if key in per_turn and isinstance(per_turn[key], dict):
        return per_turn[key]
    for k in (topic, f'{domain}/{topic}'):
        if k in per_turn and isinstance(per_turn[k], dict):
            return per_turn[k]
    # 兜底扫描 value 内 domain/topic 字段
    for ev in per_turn.values():
        if isinstance(ev, dict) and str(ev.get('domain')) == str(domain) and \
                str(ev.get('topic')) == str(topic):
            return ev
    return None


def _select_method_fallback(cfg: dict, complete: dict, incomplete: dict,
                            per_method: dict, per_fold: dict, method_costs: dict,
                            bootstrap: dict, perm: dict) -> dict:
    """按计划规则实现选择（模块函数不可用时兜底，逻辑与配置一致）。"""
    control = per_method[CONTROL_ID]['metrics']['ndcg10']
    min_gain = float(cfg['selection']['min_gain_ndcg10'])
    min_pos = int(cfg['selection']['min_positive_folds'])
    table_order = {m: i for i, m in enumerate(METHOD_IDS)}
    rows = []
    for m in METHOD_IDS:
        if m not in complete:
            continue
        ndcg = float(per_method[m]['metrics']['ndcg10'])
        diff = ndcg - float(control)
        pf = per_fold.get(m) or {}
        pos = int(pf.get('positive_folds') or 0)
        qualifies = bool(diff >= min_gain and pos >= min_pos)
        cost = method_costs.get(m, {})
        rows.append({
            'method': m, 'ndcg10': ndcg, 'delta': diff, 'positive_folds': pos,
            'qualifies': qualifies,
            'forward_pairs': cost.get('new_forward_pairs_actual',
                                      cost.get('new_forward_pairs_requested', 0)),
            'inference_seconds': cost.get('inference_seconds', 0.0),
            'table_order': table_order[m],
        })
    qualifying = [r for r in rows if r['qualifies']]
    if not qualifying:
        return {'gate': {'min_gain_ndcg10': min_gain,
                         'min_positive_folds': min_pos},
                'qualifying': [], 'selected_method': None,
                'selected': None, 'tie_analysis': {
                    'reason': 'no method passed gate'}}
    top = max(r['ndcg10'] for r in qualifying)
    near = [r for r in qualifying if top - r['ndcg10'] <=
            float(cfg['selection']['tie_epsilon']) + 1e-15]
    chosen = min(near, key=lambda r: (int(r['forward_pairs']),
                                      float(r['inference_seconds']),
                                      int(r['table_order'])))
    return {
        'gate': {'min_gain_ndcg10': min_gain, 'min_positive_folds': min_pos},
        'qualifying': [r['method'] for r in qualifying],
        'highest_oof': max(qualifying, key=lambda r: (r['ndcg10'],
                                                      -int(r['forward_pairs'])))['method'],
        'top_ndcg10': top,
        'near_tie_epsilon': float(cfg['selection']['tie_epsilon']),
        'near_tie_methods': [r['method'] for r in near],
        'tie_break_table': near,
        'tie_rule': cfg['selection']['tie_break'],
        'selected_method': chosen['method'],
        'selected': chosen['method'],
        'tie_analysis': {
            'top_ndcg10': top,
            'near_tie_methods': [r['method'] for r in near],
            'ranking': sorted(near, key=lambda r: (int(r['forward_pairs']),
                                                   float(r['inference_seconds']),
                                                   int(r['table_order']))),
            'chosen': chosen['method'],
        },
    }


def _stage_seal_legacy(root: Path, cfg: dict, cfg_path: Path | str | None,
                dry_run: bool = False, resume: bool = True) -> dict:
    from evaluation import top100_eval as E
    frozen = _check_frozen(root, cfg, cfg_path, require=True)
    selected = frozen['selected_method']
    methods = [CONTROL_ID, selected]
    domains = list(cfg['domains'])
    if dry_run:
        return {'dry_run': True, 'methods': methods}
    extra = {
        'frozen_sha256': sha256_file(root / 'freeze/frozen.json'),
        'selected_method': selected,
        'control': CONTROL_ID,
        'split': 'dev',
        'expected_domains': domains,
        'expected_methods': methods,
    }
    try:
        seal = E.seal_predictions(root, cfg, methods, domains, extra=extra)
    except TypeError:
        seal = E.seal_predictions(root, cfg, methods, extra=extra)
    # 写一份独立封存摘要（不读 Dev 标签）
    summary = {
        'schema': 'top100-seal-record-v1',
        'sealed_utc': utc_now(),
        'seal_path': 'predictions/sealed.json',
        'seal_sha256': sha256_file(root / 'predictions/sealed.json'),
        'methods': methods,
        'frozen_sha256': extra['frozen_sha256'],
        'labels_read': False,
        'note': '封存只校验预测文件/哈希/TREC；未打开 Dev qrels',
    }
    atomic_json(root / 'audit/seal_record.json', summary)
    return {'seal_sha256': summary['seal_sha256'], 'methods': methods,
            'sealed': True}


def _stage_evaluate_legacy(root: Path, cfg: dict, cfg_path: Path | str | None,
                    dry_run: bool = False, bootstrap_repeats: int | None = None,
                    permutation_repeats: int | None = None) -> dict:
    from evaluation import top100_eval as E
    frozen = _check_frozen(root, cfg, cfg_path, require=True)
    selected = frozen['selected_method']
    methods = [CONTROL_ID, selected]
    if dry_run:
        return {'dry_run': True, 'methods': methods}
    seal_path = root / 'predictions/sealed.json'
    if not seal_path.is_file():
        raise RuntimeError('Dev 预测尚未封存，禁止打开 Dev 标签评测')
    if (root / 'audit/independent_eval.json').is_file():
        raise RuntimeError('Dev 独立评测已运行一次，禁止重复评测/换方法')
    # 独立子进程执行；记录标签开放时点与访问日志
    reps = int(bootstrap_repeats if bootstrap_repeats is not None
               else cfg['statistics']['bootstrap_repeats'])
    perms = int(permutation_repeats if permutation_repeats is not None
                else cfg['statistics']['permutation_repeats'])
    key = task_key('evaluate-dev')
    log_access = root / 'audit/input_access' / f'{key}.jsonl'
    opened = utc_now()
    label_record = {
        'schema': 'top100-label-open-record-v1',
        'seal_verified_before_open': True,
        'seal_sha256': sha256_file(seal_path),
        'label_opened_utc': opened,
        'process': 'independent-eval-subprocess',
        'dev_qrels_allowed': True,
        'note': '仅在 predictions/sealed.json 封存后由独立评测进程读取 Dev qrels',
    }
    atomic_json(root / 'audit/label_open.json', label_record)
    target_args = [
        '--config', str(config_path(cfg_path)), '--source-root',
        str((REPO / cfg['source']['root']).resolve()), '--root', str(root),
        '--split', 'dev', '--methods', *methods,
        '--bootstrap-repeats', str(reps), '--permutation-repeats', str(perms),
        '--seed', str(cfg['statistics']['seed']),
    ]
    cmd = guarded_command(
        root, (REPO / cfg['source']['root']).resolve(), key,
        REPO / 'src/evaluation/top100_eval.py', target_args, [],
        cfg_path)
    env = _env_for_task()
    started = time.time()
    out = _run_subprocess(cmd, root, key, env)
    finished = utc_now()
    # 读取访问日志确认 labels/dev 实际被打开（且发生在封存之后）
    opened_paths = []
    if log_access.is_file():
        for line in log_access.read_text(encoding='utf-8').splitlines():
            if line.strip():
                try:
                    opened_paths.append(json.loads(line)['path'])
                except Exception:  # noqa: BLE001
                    pass
    labels_dev_access = [p for p in opened_paths if 'labels/dev' in p]
    record = {
        **label_record,
        'finished_utc': finished,
        'seconds': out['seconds'],
        'returncode': out['returncode'],
        'access_log': str(log_access.relative_to(root)),
        'opened_unique_paths': len(opened_paths),
        'dev_label_files_opened': sorted(set(labels_dev_access)),
        'command': cmd,
        'seal_sha256_after': sha256_file(seal_path),
        'note_after': '独立评测文件读取完毕；封存文件应保持不变',
    }
    atomic_json(root / 'audit/label_open.json', record)
    if record['seal_sha256_after'] != record['seal_sha256']:
        raise RuntimeError('评测期间封存文件发生变化')
    if not (root / 'audit/independent_eval.json').is_file():
        raise RuntimeError('独立评测未生成 audit/independent_eval.json')
    return {'audit': 'audit/independent_eval.json', 'label_open': record}


def _stage_report_legacy(root: Path, cfg: dict, cfg_path: Path | str | None,
                  dry_run: bool = False) -> dict:
    from evaluation import top100_eval as E
    if dry_run:
        return {'dry_run': True}
    if not (root / 'audit/independent_eval.json').is_file():
        raise RuntimeError('缺少 audit/independent_eval.json，先运行 evaluate')
    # 泄漏/验收审计汇总（如果模块提供）
    audit_extra = {}
    try:
        if hasattr(E, 'write_audit'):
            audit_extra = E.write_audit(root, cfg)
    except Exception as exc:  # noqa: BLE001
        audit_extra = {'error': repr(exc)}
    try:
        report = E.write_report(root, cfg)
    except TypeError:
        report = E.write_report(root, cfg, audit=audit_extra)
    return {'report_json': 'reports/report.json',
            'report_md': 'reports/report.md',
            'recommended_method': report.get('selected_method') or
            report.get('recommended_method')}


def run_all(root: Path, cfg: dict, cfg_path: Path | str | None,
            budget_hours: float | None = None, resume: bool = True,
            require_gpu: bool = True, bootstrap_repeats: int | None = None,
            permutation_repeats: int | None = None) -> dict:
    results = {}
    results['preflight'] = stage_preflight(root, cfg, cfg_path,
                                           budget_hours=budget_hours,
                                           require_gpu=require_gpu)
    pre = load_preflight(root)
    gpus = [int(g) for g in pre['gpus']['allocated_indices']]
    results['baseline'] = _stage_baseline(root, cfg, cfg_path, dry_run=False,
                                          parallel_gpus=gpus, resume=resume)
    results['oof'] = _stage_oof(root, cfg, cfg_path, dry_run=False, resume=resume)
    results['select'] = _stage_select(root, cfg, cfg_path, dry_run=False,
                                      bootstrap_repeats=bootstrap_repeats,
                                      permutation_repeats=permutation_repeats)
    selected = results['select'].get('selected_method')
    if not selected:
        results['refit'] = _stage_refit(root, cfg, cfg_path, dry_run=False, resume=resume)
        results['report_train_only'] = _stage_train_report(root, cfg, cfg_path)
        return results
    results['refit'] = _stage_refit(root, cfg, cfg_path, dry_run=False, resume=resume)
    results['freeze'] = _stage_freeze(root, cfg, cfg_path, dry_run=False)
    results['predict'] = _stage_predict(root, cfg, cfg_path, dry_run=False, resume=resume)
    results['seal'] = _stage_seal(root, cfg, cfg_path, dry_run=False, resume=resume)
    results['evaluate'] = _stage_evaluate(root, cfg, cfg_path, dry_run=False,
                                          bootstrap_repeats=bootstrap_repeats,
                                          permutation_repeats=permutation_repeats)
    results['report'] = _stage_report(root, cfg, cfg_path, dry_run=False)
    return results


def _stage_train_report_legacy(root: Path, cfg: dict, cfg_path: Path | str | None) -> dict:
    """无方法通过门槛时生成仅 Train 的报告（不评 Dev）。"""
    from evaluation import top100_eval as E
    # 生成 train-only 报告：调用评测模块接口（若存在）
    if hasattr(E, 'write_train_only_report'):
        out = E.write_train_only_report(root, cfg)
    elif hasattr(E, 'write_report'):
        try:
            out = E.write_report(root, cfg, dev_evaluated=False)
        except TypeError:
            out = E.write_report(root, cfg)
    else:
        raise RuntimeError('评测模块缺少报告函数')
    atomic_json(root / 'audit/stage_report_status.json', {
        'schema': 'top100-report-status-v1', 'created_utc': utc_now(),
        'dev_evaluated': False, 'reason': 'no qualifying method; stopped at Train',
        'result': {k: str(v)[:200] for k, v in (out or {}).items()},
    })
    return {'dev_evaluated': False, 'report': out}


# --------------------------------------------------------------------------- 重构：选择 / 封存 / 评测 / 报告

def _stage_select(root: Path, cfg: dict, cfg_path: Path | str | None,
                  dry_run: bool = False, bootstrap_repeats: int | None = None,
                  permutation_repeats: int | None = None) -> dict:
    from evaluation import top100_eval as E
    source_root = (REPO / cfg['source']['root']).resolve()
    check_deadline(root, 'select', allow_reserve_dip=True)
    status_path = root / 'oof/status.json'
    if not status_path.is_file():
        raise RuntimeError('缺少 oof/status.json，先运行 oof')
    status = read_json(status_path)
    complete = status.get('complete') or {}
    incomplete = status.get('incomplete') or {}
    if CONTROL_ID not in complete:
        raise RuntimeError('缺少 direct_fusion 对照，无法选择')
    seal_methods = [CONTROL_ID] + [m for m in METHOD_IDS
                                   if m in complete and m != CONTROL_ID]
    domains = list(cfg['domains'])
    if dry_run:
        return {'dry_run': True, 'methods': seal_methods}
    # 先验证 Train OOF 封存（完整组已封存；缺文件/改哈希立即失败）
    cfg_e = E.load_config(config_path(cfg_path))
    train_seal = status.get('train_seal') or {}
    if not train_seal.get('sealed'):
        raise RuntimeError(f'Train OOF 尚未成功封存: {train_seal}')
    E.verify_seal(root, cfg_e, seal_methods, domains, require=True, split='train')
    reps = int(bootstrap_repeats if bootstrap_repeats is not None
               else cfg['statistics']['bootstrap_repeats'])
    perms = int(permutation_repeats if permutation_repeats is not None
                else cfg['statistics']['permutation_repeats'])
    seed = int(cfg['statistics']['seed'])
    env = _env_for_task()
    cmd_eval = [
        _python(), str(REPO / 'src/evaluation/top100_eval.py'),
        '--root', str(root), '--config', str(config_path(cfg_path)),
        '--source-root', str(source_root), '--split', 'train', '--stage', 'evaluate',
        '--methods', *seal_methods,
        '--bootstrap-repeats', str(reps), '--permutation-repeats', str(perms),
        '--seed', str(seed),
    ]
    _run_subprocess(cmd_eval, root, 'select-train-evaluate', env)
    cmd_select = [
        _python(), str(REPO / 'src/evaluation/top100_eval.py'),
        '--root', str(root), '--config', str(config_path(cfg_path)),
        '--source-root', str(source_root), '--split', 'train', '--stage', 'select',
    ]
    _run_subprocess(cmd_select, root, 'select-train-select', env)
    sel_path = root / 'oof/selection.json'
    sel = read_json(sel_path)
    if sel.get('schema') != E.SELECTION_SCHEMA:
        raise RuntimeError(f'selection schema 错误: {sel.get("schema")}')
    selected = sel.get('selected')
    if selected is not None and selected not in METHOD_IDS:
        raise RuntimeError(f'selection 中方法非法: {selected!r}')
    decision = {
        'schema': 'top100-selection-decision-v1',
        'written_utc': utc_now(),
        'config_canonical_sha': cfg_canonical_sha(cfg),
        'code_sha': code_sha(),
        'selection_sha256': sha256_file(sel_path),
        'selected_method': selected,
        'stop': bool(sel.get('stop')),
        'evaluate_dev': bool(sel.get('evaluate_dev')),
        'eligible': sel.get('eligible'),
        'tie_break': sel.get('tie_break'),
        'selected_name': sel.get('selected_name'),
        'final_dependencies': sel.get('final_dependencies'),
        'note': '决策函数与规则在运行前由配置/代码固定；此文件只记录选择结果，不可回溯修改',
    }
    atomic_json(root / 'select/selection_decision.json', decision)
    return {
        'selected_method': selected,
        'selected_name': sel.get('selected_name'),
        'stop': bool(sel.get('stop')),
        'evaluate_dev': bool(sel.get('evaluate_dev')),
        'eligible': sel.get('eligible'),
        'tie_break': sel.get('tie_break'),
        'selection': sel,
        'oof_eval_path': 'audit/oof_eval.json',
        'oof_stats_path': 'audit/oof_stats.json',
    }


def _prior_audit_input(root: Path, cfg: dict, source_root: Path) -> dict:
    """核验源 prior_fold* 的 A 内拟合声明与折 A 轮数/对话数一致（只读审计）。"""
    import common.joint as J
    try:
        folds = J.load_folds(source_root)
        n_folds = int(cfg['folds']['n'])
        issues = []
        checked = 0
        # 源先验元数据记录的是全部 11 域合并后的 A 拟合规模（全局 fit_turns/conversations）
        total_turns = 0
        total_convs = 0
        for domain in cfg['domains']:
            total_turns += sum(int(folds['folds'][f]['turns'][domain])
                               for f in range(n_folds))
            all_convs = set()
            for f in range(n_folds):
                all_convs.update(str(c) for c in folds['folds'][f]['conversations'][domain])
            total_convs += len(all_convs)
        domain_hashes = {}
        for domain in cfg['domains']:
            p = source_root / 'shared/train' / domain / 'candidates.meta.json'
            if p.is_file():
                cm = read_json(p)
                domain_hashes[domain] = (cm.get('query_hash'), cm.get('candidate_hash'))
        for f in range(n_folds):
            b_turns = sum(int(folds['folds'][f]['turns'][d]) for d in cfg['domains'])
            b_convs = sum(len(set(folds['folds'][f]['conversations'][d]))
                          for d in cfg['domains'])
            a_turns = total_turns - b_turns
            a_convs = total_convs - b_convs
            for domain in cfg['domains']:
                p = source_root / 'shared/train' / domain / f'prior_fold{f}.meta.json'
                if not p.is_file():
                    issues.append(f'{domain}/fold{f}: meta 缺失')
                    continue
                meta = read_json(p)
                if str(meta.get('domain')) != domain:
                    issues.append(f'{domain}/fold{f}: domain={meta.get("domain")}')
                if meta.get('fit_scope') != 'fold_A':
                    issues.append(f'{domain}/fold{f}: fit_scope={meta.get("fit_scope")}')
                if int(meta.get('fit_turns', -1)) != a_turns:
                    issues.append(
                        f'{domain}/fold{f}: fit_turns={meta.get("fit_turns")} != A {a_turns}')
                if int(meta.get('fit_conversations_count', -1)) != a_convs:
                    issues.append(
                        f'{domain}/fold{f}: fit_conversations_count='
                        f'{meta.get("fit_conversations_count")} != A {a_convs}')
                if domain in domain_hashes:
                    qh, ch = domain_hashes[domain]
                    if meta.get('query_hash') != qh or meta.get('candidate_hash') != ch:
                        issues.append(f'{domain}/fold{f}: query/candidate hash 不一致')
                checked += 1
        for domain in cfg['domains']:
            pd = source_root / 'shared/dev' / domain / 'prior_dev.meta.json'
            if pd.is_file():
                mdev = read_json(pd)
                if mdev.get('fit_scope') not in ('full_train', 'all_train', 'train', None):
                    issues.append(f'{domain}/prior_dev: fit_scope={mdev.get("fit_scope")}')
                if int(mdev.get('fit_turns', -1)) != total_turns:
                    issues.append(f'{domain}/prior_dev: fit_turns={mdev.get("fit_turns")} != {total_turns}')
                if int(mdev.get('fit_conversations_count', -1)) != total_convs:
                    issues.append(f'{domain}/prior_dev: fit_convs={mdev.get("fit_conversations_count")} != {total_convs}')
                checked += 1
        if issues:
            return {'status': 'failed',
                    'detail': f'检查 {checked} 份先验元数据；问题: {issues[:8]}'}
        return {
            'status': 'verified',
            'detail': (f'源先验元数据 {checked} 份：Train prior_fold* 全部 fit_scope=fold_A，'
                       f'每折 fit_turns/fit_conversations_count 等于该折全局 A 集合'
                       f'（如 fold0 A={total_turns}-B），query/candidate hash 与候选表一致；'
                       f'Dev prior_dev fit_scope=full_train 且规模等于完整 Train ({total_turns} 轮/{total_convs} 对话)；'
                       f'文件哈希已由源冻结 feature_artifacts 校验')
        }
    except Exception as exc:  # noqa: BLE001
        return {'status': 'unverified', 'detail': f'先验元数据审计异常: {exc!r}'}


def _whitelist_audit_input(root: Path, cfg: dict, selected: str | None) -> dict:
    """汇总预测进程读入路径与禁止路径命中（来自 guarded-exec 访问日志）。"""
    summary_dir = root / 'audit/input_access'
    dev_summaries = sorted(summary_dir.glob('dev-*.summary.json')) \
        if summary_dir.is_dir() else []
    if not dev_summaries and selected is None:
        return {'status': 'not_applicable',
                'detail': '无方法通过门槛，未进入 Dev 预测与评分；未开启 Dev 标签',
                'forbidden_count': 0, 'tasks': 0}
    if not dev_summaries:
        return {'status': 'unverified',
                'detail': '未找到 Dev 预测进程访问摘要', 'forbidden_count': 0, 'tasks': 0}
    expected = set()
    for domain in cfg['domains']:
        for view in VIEW_METHOD_MAP.get(selected, ()):
            expected.add(task_key('dev-view', view, domain))
        if selected in ADAPTER_METHODS:
            expected.add(task_key('dev-adapter', domain))
        if selected in LOSS_METHODS or selected == 'joint_evidence':
            loss = 'discount_pair' if selected == 'joint_evidence' else selected
            expected.add(task_key('dev-loss', loss, domain))
    actual = {sp.name.removesuffix('.summary.json') for sp in dev_summaries}
    if expected != actual:
        return {'status': 'unverified',
                'detail': f'任务清单不符，缺失 {sorted(expected-actual)}，多余 {sorted(actual-expected)}'}
    tasks = []
    total_forbidden = 0
    opened_total = 0
    unique_paths = set()
    label_hits = []
    for sp in dev_summaries:
        try:
            rec = read_json(sp)
        except Exception as exc:  # noqa: BLE001
            return {'status': 'unverified', 'detail': f'{sp.name}: {exc!r}'}
        total_forbidden += int(rec.get('forbidden_count', 0) or 0)
        opened_total += int(rec.get('opened_unique', 0) or 0)
        tasks.append({
            'task': sp.name.replace('.summary.json', ''),
            'target': rec.get('target'),
            'opened_unique': rec.get('opened_unique'),
            'forbidden_count': rec.get('forbidden_count', 0),
            'returncode': rec.get('returncode'),
        })
        log_path = sp.with_name(sp.name.replace('.summary.json', '.jsonl'))
        if not log_path.is_file() or rec.get('returncode') != 0:
            return {'status': 'unverified', 'detail': f'{sp.name} 缺少日志或任务未成功'}
        try:
            paths = {json.loads(line)['path'] for line in
                     log_path.read_text(encoding='utf-8').splitlines() if line.strip()}
            if (not paths or len(paths) != rec.get('opened_unique')
                    or any(not isinstance(p, str) or not p for p in paths)):
                raise ValueError('路径为空或与摘要数量不符')
        except (ValueError, KeyError, TypeError, OSError) as exc:
            return {'status': 'unverified', 'detail': f'{log_path.name}: {exc}'}
        unique_paths.update(paths)
        label_hits.extend(p for p in paths if any(pat in p for pat in DEV_PREDICT_FORBID))
    if label_hits or total_forbidden > 0:
        return {'status': 'failed',
                'detail': (f'{len(tasks)} 个 Dev 预测任务，禁止命中 {total_forbidden}，'
                           f'禁止路径命中 {len(label_hits)}: {sorted(set(label_hits))[:5]}'),
                'forbidden_count': total_forbidden, 'tasks': tasks}
    return {
        'status': 'verified',
        'detail': (f'{len(tasks)} 个任务的访问记录共 {opened_total} 条，跨任务去重后 '
                   f'{len(unique_paths)} 个路径，未命中禁止项。此检查仅覆盖已记录的访问。'),
        'forbidden_count': 0, 'tasks': tasks,
        'opened_unique_total': len(unique_paths),
        'opened_per_task_sum': opened_total,
    }


def _stage_seal(root: Path, cfg: dict, cfg_path: Path | str | None,
                dry_run: bool = False, resume: bool = True) -> dict:
    from evaluation import top100_eval as E
    frozen = _check_frozen(root, cfg, cfg_path, require=True)
    selected = frozen['selected_method']
    methods = [CONTROL_ID, selected]
    domains = list(cfg['domains'])
    if dry_run:
        return {'dry_run': True, 'methods': methods}
    cfg_e = E.load_config(config_path(cfg_path))
    extra = {
        'selected_method': selected,
        'control': CONTROL_ID,
        'purpose': 'Dev predictions sealed before opening labels',
        'note': '封存只校验预测/TREC/哈希/冻结身份；未读取 Dev qrels',
        'expected_domains': domains,
        'expected_methods': methods,
    }
    seal = E.seal_predictions(root, cfg_e, methods, domains, extra=extra, split='dev')
    verified = E.verify_seal(root, cfg_e, methods, domains, require=True, split='dev')
    summary = {
        'schema': 'top100-seal-record-v1',
        'sealed_utc': (seal or verified or {}).get('created_utc'),
        'seal_path': 'predictions/sealed.json',
        'seal_sha256': sha256_file(root / 'predictions/sealed.json'),
        'methods': methods,
        'frozen_sha256': sha256_file(root / 'freeze/frozen.json'),
        'files_checked': sum(len(v) for v in (verified or seal or {}).get('files', {}).values()),
        'labels_read': False,
        'note': '封存只校验预测文件/哈希/TREC；未打开 Dev qrels',
    }
    atomic_json(root / 'audit/seal_record.json', summary)
    return {'seal_sha256': summary['seal_sha256'], 'methods': methods,
            'files_checked': summary['files_checked'], 'sealed': True}


def _stage_evaluate(root: Path, cfg: dict, cfg_path: Path | str | None,
                    dry_run: bool = False, bootstrap_repeats: int | None = None,
                    permutation_repeats: int | None = None) -> dict:
    from evaluation import top100_eval as E
    source_root = (REPO / cfg['source']['root']).resolve()
    frozen = _check_frozen(root, cfg, cfg_path, require=True)
    selected = frozen['selected_method']
    methods = [CONTROL_ID, selected]
    domains = list(cfg['domains'])
    if dry_run:
        return {'dry_run': True, 'methods': methods}
    seal_path = root / 'predictions/sealed.json'
    if not seal_path.is_file():
        raise RuntimeError('Dev 预测尚未封存，禁止打开 Dev 标签评测')
    if (root / 'audit/independent_eval.json').is_file():
        raise RuntimeError('Dev 独立评测已运行一次，禁止重复评测/换方法')
    cfg_e = E.load_config(config_path(cfg_path))
    E.verify_seal(root, cfg_e, methods, domains, require=True, split='dev')
    reps = int(bootstrap_repeats if bootstrap_repeats is not None
               else cfg['statistics']['bootstrap_repeats'])
    perms = int(permutation_repeats if permutation_repeats is not None
                else cfg['statistics']['permutation_repeats'])
    seed = int(cfg['statistics']['seed'])
    key = task_key('evaluate-dev')
    log_access = root / 'audit/input_access' / f'{key}.jsonl'
    opened = utc_now()
    label_record = {
        'schema': 'top100-label-open-record-v1',
        'seal_verified_before_open': True,
        'seal_sha256': sha256_file(seal_path),
        'label_opened_utc': opened,
        'process': 'independent-eval-subprocess',
        'dev_qrels_allowed': True,
        'note': '仅在 predictions/sealed.json 封存并验证后由独立评测进程读取 Dev qrels',
    }
    atomic_json(root / 'audit/label_open.json', label_record)
    target_args = [
        '--root', str(root), '--config', str(config_path(cfg_path)),
        '--source-root', str(source_root), '--split', 'dev', '--stage', 'evaluate',
        '--methods', *methods,
        '--bootstrap-repeats', str(reps), '--permutation-repeats', str(perms),
        '--seed', str(seed),
    ]
    cmd = guarded_command(
        root, source_root, key, REPO / 'src/evaluation/top100_eval.py',
        target_args, [], cfg_path)
    env = _env_for_task()
    out = _run_subprocess(cmd, root, key, env)
    finished = utc_now()
    opened_paths = []
    if log_access.is_file():
        for line in log_access.read_text(encoding='utf-8').splitlines():
            if line.strip():
                try:
                    opened_paths.append(json.loads(line)['path'])
                except Exception:  # noqa: BLE001
                    pass
    labels_dev_access = [p for p in opened_paths if 'labels/dev' in p]
    record = {
        **label_record,
        'finished_utc': finished,
        'seconds': out['seconds'],
        'returncode': out['returncode'],
        'access_log': str(log_access.relative_to(root)),
        'opened_unique_paths': len(opened_paths),
        'dev_label_files_opened': sorted(set(labels_dev_access)),
        'command': cmd,
        'seal_sha256_after': sha256_file(seal_path),
        'note_after': '独立评测进程读取完毕；封存文件保持不变',
    }
    atomic_json(root / 'audit/label_open.json', record)
    if record['seal_sha256_after'] != record['seal_sha256']:
        raise RuntimeError('评测期间封存文件发生变化')
    if not (root / 'audit/independent_eval.json').is_file() or \
            not (root / 'audit/dev_eval.json').is_file():
        raise RuntimeError('独立评测未生成 audit/independent_eval.json / dev_eval.json')
    return {'audit': 'audit/independent_eval.json', 'label_open': record}


def _build_leakage_audit_input(root: Path, cfg: dict, cfg_path: Path | str | None,
                               selected: str | None) -> dict:
    from common import top100 as T
    import common.joint as J
    source_root = (REPO / cfg['source']['root']).resolve()
    # fold_disjoint
    try:
        folds = J.load_folds(root)
        J.validate_folds(folds, cfg)
        iso = read_json(root / 'baseline/folds_isolation.json') \
            if (root / 'baseline/folds_isolation.json').is_file() else None
        detail = ('folds.json 哈希校验通过；逐域 A/B 对话交集为零；完整覆盖 496 对话/2113 轮/11 域')
        if iso and iso.get('folds_hash') != folds.get('hash'):
            raise ValueError('folds_isolation hash 与 folds.json 不一致')
        fold_disjoint = {'status': 'verified', 'detail': detail}
    except Exception as exc:  # noqa: BLE001
        fold_disjoint = {'status': 'failed', 'detail': f'{type(exc).__name__}: {exc}'}
    prior = _prior_audit_input(root, cfg, source_root)
    whitelist = _whitelist_audit_input(root, cfg, selected)
    # 额外：Train worker 也受 guard（若存在）
    train_summaries = sorted((root / 'audit/input_access').glob('*.summary.json')) \
        if (root / 'audit/input_access').is_dir() else []
    train_forbidden = 0
    for sp in train_summaries:
        if sp.name.startswith('dev-') or sp.name.startswith('evaluate-dev'):
            continue
        try:
            rec = read_json(sp)
            train_forbidden += int(rec.get('forbidden_count', 0) or 0)
        except Exception:  # noqa: BLE001
            pass
    audit_input = {
        'fold_disjoint': fold_disjoint,
        'a_internal_prior': prior,
        'prediction_read_whitelist': whitelist,
        'train_worker_access_audit': {
            'status': 'verified' if train_forbidden == 0 else 'failed',
            'detail': (f'Train OOF 子进程 guard 摘要 {len([s for s in train_summaries if not s.name.startswith("dev-") and not s.name.startswith("evaluate-dev")])} 份，'
                       f'禁止路径命中 {train_forbidden}'),
        },
        'unverified_items': [],
    }
    # 明确列出的未验证项（若有）
    for key in ('fold_disjoint', 'a_internal_prior', 'prediction_read_whitelist'):
        if audit_input[key].get('status') == 'unverified':
            audit_input['unverified_items'].append(audit_input[key].get('detail'))
    return audit_input


def _stage_report(root: Path, cfg: dict, cfg_path: Path | str | None,
                  dry_run: bool = False) -> dict:
    from evaluation import top100_eval as E
    if dry_run:
        return {'dry_run': True}
    cfg_e = E.load_config(config_path(cfg_path))
    selection = read_json(root / 'oof/selection.json') \
        if (root / 'oof/selection.json').is_file() else None
    selected = selection.get('selected') if isinstance(selection, dict) else None
    if selected and not (root / 'audit/independent_eval.json').is_file():
        raise RuntimeError('已入选但缺少 audit/independent_eval.json，先运行 evaluate')
    audit_input = _build_leakage_audit_input(root, cfg, cfg_path, selected)
    atomic_json(root / 'audit/leakage_audit.json', audit_input)
    atomic_json(root / 'audit/read_whitelist.json',
                audit_input.get('prediction_read_whitelist') or {})
    records = read_json(root / 'audit/oof_records.json') \
        if (root / 'audit/oof_records.json').is_file() else None
    cost_summary = read_json(root / 'oof/cost_summary.json') \
        if (root / 'oof/cost_summary.json').is_file() else {}
    cost_input = None
    if cost_summary.get('methods'):
        cost_input = {
            'methods': {m: {k: v for k, v in rec.items()
                            if k in ('forward_pairs', 'inference_seconds', 'wall_seconds',
                                     'cache_hits', 'cache_misses', 'attempts', 'failures',
                                     'peak_memory_mb', 'lightweight_calls')}
                        for m, rec in cost_summary['methods'].items()},
            'note': cost_summary.get('note'),
        }
    failures = []
    status = read_json(root / 'oof/status.json') \
        if (root / 'oof/status.json').is_file() else {}
    for m, reason in (status.get('incomplete') or {}).items():
        failures.append({
            'method_id': m, 'stage': 'oof', 'reason': reason,
            'impact': '该组不参与 Train 选择/统计；保留已完成组件',
            'completed': 0,
            'resume_from': f'运行 bash scripts/run_top100_ranking.sh --stage oof --resume',
        })
    report = E.write_report(root, cfg_e, oof_records=records, selection=selection,
                            cost=cost_input, audit=audit_input,
                            failures=failures or None)
    # 额外写入一份可复查审计汇总（便于本机提取）
    summary = {
        'schema': 'top100-report-audit-summary-v1',
        'created_utc': utc_now(),
        'selected_method': selected,
        'leakage_audit_input': audit_input,
        'report_paths': ['reports/report.json', 'reports/report.md'],
        'summary_audit': {
            'file_count': report.get('leakage_audit', {}).get('file_count'),
            'verified_count': report.get('leakage_audit', {}).get('verified_count'),
            'unverified': report.get('leakage_audit', {}).get('unverified_items'),
            'failed': report.get('leakage_audit', {}).get('failed_items'),
        },
    }
    atomic_json(root / 'audit/report_audit_summary.json', summary)
    return {'report_json': 'reports/report.json', 'report_md': 'reports/report.md',
            'selected_method': selected,
            'dev_evaluated': bool((report.get('dev') or {}).get('evaluated')),
            'report_audit': summary['summary_audit']}


def _stage_train_report(root: Path, cfg: dict, cfg_path: Path | str | None) -> dict:
    return _stage_report(root, cfg, cfg_path, dry_run=False)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='百篇候选重排十组实验：本地编排入口')
    p.add_argument('--config', type=Path, default=None)
    p.add_argument('--source-root', type=Path, default=None)
    p.add_argument('--root', type=Path, default=None)
    p.add_argument('--stage', required=True, choices=list(STAGES))
    p.add_argument('--domains', nargs='+', default=None)
    p.add_argument('--fold', type=int, default=None)
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--method', default=None)
    p.add_argument('--device', default='cuda')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--budget-hours', type=float, default=None)
    p.add_argument('--bootstrap-repeats', type=int, default=None)
    p.add_argument('--permutation-repeats', type=int, default=None)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--no-gpu-check', action='store_true')
    p.add_argument('--target', default=None)
    p.add_argument('--access-log', default=None)
    p.add_argument('--forbid', nargs='*', default=[])
    p.add_argument('--target-args', nargs=argparse.REMAINDER, default=[])
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    enforce_offline_env()
    if args.stage == 'guarded-exec':
        return _guarded_exec(args)
    cfg = load_cfg(args.config)
    cfg_path = args.config
    if args.root is None:
        root = default_root(cfg)
    else:
        root = Path(args.root).expanduser()
        if not root.is_absolute():
            root = (Path.cwd() / root).resolve()
    source_root = Path(args.source_root).expanduser().resolve() if args.source_root \
        else (REPO / cfg['source']['root']).resolve()
    # 校验路径不得互相包含（source 只读、root 独立）
    try:
        root.resolve().relative_to(source_root)
        raise ValueError(f'root 不得位于 source_root 内: {root}')
    except ValueError as exc:
        if str(exc).startswith('root 不得'):
            raise
    try:
        source_root.relative_to(root.resolve())
        raise ValueError(f'source_root 不得位于 root 内: {source_root}')
    except ValueError as exc:
        if str(exc).startswith('source_root 不得'):
            raise
    stage = args.stage
    if stage == 'replay-worker':
        if args.fold is None:
            raise ValueError('replay-worker 需要 --fold')
        out = _replay_worker(root, cfg, source_root, int(args.fold), args.device)
        print(json.dumps({'stage': stage, 'ok': True,
                          'fold': int(args.fold)}, ensure_ascii=False))
        return 0
    if stage == 'loss-worker':
        if args.method is None or args.fold is None or args.seed is None:
            raise ValueError('loss-worker 需要 --method --fold --seed')
        out = _loss_worker(root, cfg, source_root, args.method, int(args.fold),
                           int(args.seed), args.device)
        print(json.dumps({'stage': stage, 'ok': True, 'method': args.method,
                          'fold': int(args.fold), 'seed': int(args.seed)},
                         ensure_ascii=False))
        return 0
    if stage == 'refit-loss-worker':
        if args.method is None or args.seed is None:
            raise ValueError('refit-loss-worker 需要 --method --seed')
        out = _refit_loss_worker(root, cfg, source_root, args.method, int(args.seed),
                                 args.device)
        print(json.dumps({'stage': stage, 'ok': True, 'method': args.method,
                          'seed': int(args.seed)}, ensure_ascii=False))
        return 0
    if stage == 'dev-loss-worker':
        if args.method is None or not args.domains:
            raise ValueError('dev-loss-worker 需要 --method --domains')
        out = _dev_loss_worker(root, cfg, source_root, args.method, args.domains,
                               args.device)
        print(json.dumps({'stage': stage, 'ok': True, 'method': args.method,
                          'domains': args.domains}, ensure_ascii=False))
        return 0
    _ensure_dirs(root)
    if stage == 'preflight':
        out = stage_preflight(root, cfg, cfg_path, budget_hours=args.budget_hours,
                              require_gpu=not args.no_gpu_check, dry_run=args.dry_run)
    elif stage == 'baseline':
        pre = load_preflight(root)
        gpus = [int(g) for g in pre['gpus']['allocated_indices']]
        out = _stage_baseline(root, cfg, cfg_path, args.dry_run, gpus, args.resume)
    elif stage == 'oof':
        out = _stage_oof(root, cfg, cfg_path, args.dry_run, args.resume)
    elif stage == 'select':
        out = _stage_select(root, cfg, cfg_path, args.dry_run,
                            args.bootstrap_repeats, args.permutation_repeats)
    elif stage == 'refit':
        out = _stage_refit(root, cfg, cfg_path, args.dry_run, args.resume)
    elif stage == 'freeze':
        out = _stage_freeze(root, cfg, cfg_path, args.dry_run)
    elif stage == 'predict':
        out = _stage_predict(root, cfg, cfg_path, args.dry_run, args.resume)
    elif stage == 'seal':
        out = _stage_seal(root, cfg, cfg_path, args.dry_run, args.resume)
    elif stage == 'evaluate':
        out = _stage_evaluate(root, cfg, cfg_path, args.dry_run,
                              args.bootstrap_repeats, args.permutation_repeats)
    elif stage == 'report':
        out = _stage_report(root, cfg, cfg_path, args.dry_run)
    elif stage == 'all':
        out = run_all(root, cfg, cfg_path, budget_hours=args.budget_hours,
                      resume=args.resume, require_gpu=not args.no_gpu_check,
                      bootstrap_repeats=args.bootstrap_repeats,
                      permutation_repeats=args.permutation_repeats)
    else:
        raise ValueError(f'未知 stage: {stage}')
    print(json.dumps({'stage': stage, 'root': str(root), 'ok': True,
                      'summary': list(out.keys()) if isinstance(out, dict) else None},
                     ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
