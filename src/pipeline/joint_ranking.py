"""多源证据融合与历史感知重排：统一本地编排入口。

做什么：
- 单一 CLI 支持 preflight / folds / labels / bge-index / bge-search / hybrid /
  lighton / features / oof / freeze / dev / evaluate / report / all / resume；
- 强制离线本地推理（禁止任何商业 API、在线 embedding/rerank、外发与云端缓存）；
- 每次写任务账本（jobs/ledger.jsonl），原子落盘，断点续跑只跳过输入签名、行数与
  哈希全部校验通过的任务；
- 严格数据边界：共享无监督特征/候选不读 qrels；labels 单独导出；Dev qrels 在
  六组预测全部封印（predictions/sealed.json）后才允许读取与评测。

输入输出：命令行参数与 configs/joint_ranking.json；产物只写 --root 指定目录。
关键约束：
- 所有命令在仓库根目录执行；不自动在线回退；缺资产明确失败；
- GPU 使用预检记录分配的两张卡，不硬编码历史卡号，每次记录 nvidia-smi/UUID；
- OOF 选型只用 Train OOF；冻结后按同一配置全 Train 重拟合，Dev 不用于任何选择。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import ast
import contextlib
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import shutil
import subprocess
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from common.joint import (
    METHOD_IDS, METHOD_NAMES_ZH, METHOD_ORDER, REPO, ROOT_PREFIX,
    atomic_json, atomic_jsonl, atomic_npz, build_folds, config, config_sha,
    corpus, data_root, dcg_at_k, enforce_offline_env, expected_turn_counts,
    filtered_judgments, find_forbidden_references, fingerprint, fold_assignment,
    idcg10, inverse_domain_turn_weights, label_matrix, load_folds, model_dir,
    queries, read_json, read_jsonl, save_folds, sha256_file, validate_folds,
)

SCHEMA = 'joint-ranking-pipeline-v1'
STAGES = (
    'preflight', 'folds', 'labels', 'bge-index', 'bge-search', 'hybrid',
    'lighton', 'features', 'oof', 'freeze', 'dev', 'evaluate', 'report',
    'all', 'resume',
)
FORBIDDEN_IMPORT_ROOTS = {
    'dashscope', 'openai', 'anthropic', 'requests', 'httpx', 'aiohttp',
    'gradio_client', 'cohere', 'together', 'litellm', 'urllib3', 'urllib', 'http',
}
FORBIDDEN_ENDPOINT_PATTERNS = (
    'dashscope.aliyuncs', 'api.aliyun', 'api.openai', 'api.anthropic',
    'generativelanguage.googleapis', 'api.cohere', 'api.together', 'openrouter',
    'huggingface.co/api/models', 'qwen3.7-text-embedding', 'qwen3.7-text-rerank',
)
METHOD_LOSS_MODE = {
    'hybrid_retrieval': 'ce',
    'full_pool_rerank': 'ce',
    'adaptive_prior': 'ce',
    'history_evidence': 'ce',
    'ndcg_gain': 'ndcg_gain',
    'joint_rerank': 'ndcg_gain',
}
COST_RANK = {
    'hybrid_retrieval': 0,
    'full_pool_rerank': 1,
    'adaptive_prior': 2,
    'history_evidence': 3,
    'ndcg_gain': 4,
    'joint_rerank': 5,
}

# 同进程内保存重拟合模型，避免 lacked load API 时重复加载；跨进程仍走 load 适配器。
_MODEL_CACHE: dict[str, Any] = {}


# --------------------------------------------------------------------------- 基础工具

def utc_now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def git_sha() -> str | None:
    try:
        return subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'],
                                       text=True, timeout=20).strip()
    except Exception:  # noqa: BLE001
        return None


def git_short() -> str:
    try:
        return subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', '--short', 'HEAD'],
                                       text=True, timeout=20).strip()
    except Exception:  # noqa: BLE001
        return 'local'


def default_root(cfg: dict) -> Path:
    stamp = time.strftime('%Y%m%d', time.gmtime())
    return REPO / f'{ROOT_PREFIX}-{stamp}-{git_short()}'


def _cfg_sha(cfg: dict, cfg_path: Path | str | None = None) -> str:
    # 始终使用规范化内容指纹，避免同一配置因传入路径不同导致冻结门禁误报。
    return fingerprint(cfg)


def _append_ledger(root: Path, event: dict) -> None:
    folder = root / 'jobs'
    folder.mkdir(parents=True, exist_ok=True)
    line = json.dumps({'at': time.time(), 'utc': utc_now(), **event}, ensure_ascii=False)
    with (folder / 'ledger.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(line + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def gpu_snapshot() -> dict:
    snap: dict[str, Any] = {'utc': utc_now()}
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used,utilization.gpu,uuid',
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


@contextlib.contextmanager
def stage_ledger(root: Path, stage: str, args_dict: dict, dry_run: bool = False):
    if dry_run:
        yield {}
        return
    start = time.time()
    event = {
        'schema': SCHEMA, 'stage': stage, 'status': 'running',
        'args': args_dict, 'command': list(sys.argv),
        'started_utc': utc_now(), 'git_sha': git_sha(),
        'gpu': gpu_snapshot(),
    }
    try:
        yield event
    except Exception as exc:  # noqa: BLE001
        event.update({'status': 'failed', 'error': repr(exc), 'seconds': time.time() - start,
                      'finished_utc': utc_now()})
        _append_ledger(root, event)
        raise
    else:
        event.update({'status': 'ok', 'seconds': time.time() - start,
                      'finished_utc': utc_now()})
        _append_ledger(root, event)


def _ensure_dirs(root: Path) -> None:
    for rel in (
        'assets', 'folds', 'indexes/bge', 'shared/train', 'shared/dev',
        'labels/train', 'labels/dev', 'cache/lighton', 'oof', 'models/oof',
        'models/freeze', 'freeze', 'predictions', 'audit', 'reports', 'jobs',
    ):
        (root / rel).mkdir(parents=True, exist_ok=True)


def _allocated_gpus(root: Path, cfg: dict) -> list[int]:
    manifest_path = root / 'manifest.json'
    if manifest_path.is_file():
        try:
            manifest = read_json(manifest_path)
            indices = manifest.get('gpus', {}).get('allocated_indices')
            if isinstance(indices, list) and indices:
                return [int(i) for i in indices]
        except Exception:  # noqa: BLE001
            pass
    return [int(i) for i in cfg.get('gpus', [])]


def _python() -> str:
    return sys.executable or 'python3'


def _script(rel: str) -> Path:
    path = REPO / rel
    if not path.is_file():
        raise FileNotFoundError(f'缺少子模块脚本: {path}（等待集成或路径错误）')
    return path


def _run_command(cmd: Sequence[str], env: dict | None = None, log_path: Path | None = None,
                 timeout: float | None = None) -> dict:
    cmd = [str(c) for c in cmd]
    merged_env = os.environ.copy()
    for k in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_DATASETS_OFFLINE',
              'HF_HUB_DISABLE_TELEMETRY', 'DO_NOT_TRACK', 'TOKENIZERS_PARALLELISM'):
        merged_env.setdefault(k, '1' if k != 'TOKENIZERS_PARALLELISM' else 'false')
    merged_env.setdefault('PYTHONUNBUFFERED', '1')
    if env:
        merged_env.update({str(k): str(v) for k, v in env.items()})
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        stream = log_path.open('ab')
    else:
        stream = None
    started = time.time()
    try:
        proc = subprocess.run(cmd, cwd=str(REPO), env=merged_env, stdout=stream,
                              stderr=subprocess.STDOUT if stream is not None else None,
                              timeout=timeout, check=False, text=stream is None)
    finally:
        if stream is not None:
            stream.close()
    result = {
        'command': cmd, 'returncode': proc.returncode,
        'seconds': time.time() - started,
        'log': str(log_path.relative_to(REPO)) if log_path and log_path.is_relative_to(REPO)
        else (str(log_path) if log_path else None),
    }
    if proc.returncode != 0:
        raise RuntimeError(f'子进程失败 rc={proc.returncode}: {" ".join(cmd)}；日志: {log_path}')
    return result


def _run_parallel(specs: list[dict], root: Path, tag: str, dry_run: bool) -> list[dict]:
    """并行启动多个子命令（每个绑定一张 GPU 或 CPU 分片），全部成功才返回。

    specs: [{'name','cmd','env'}]
    """
    if dry_run:
        for spec in specs:
            print('[dry-run]', tag, spec['name'], ' '.join(str(c) for c in spec['cmd']),
                  spec.get('env') or '')
        return []
    procs = []
    try:
        for spec in specs:
            cmd = [str(c) for c in spec['cmd']]
            env = os.environ.copy()
            for k in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_DATASETS_OFFLINE',
                      'HF_HUB_DISABLE_TELEMETRY', 'DO_NOT_TRACK', 'TOKENIZERS_PARALLELISM'):
                env.setdefault(k, '1' if k != 'TOKENIZERS_PARALLELISM' else 'false')
            env.setdefault('PYTHONUNBUFFERED', '1')
            for k, v in (spec.get('env') or {}).items():
                env[str(k)] = str(v)
            log_path = root / 'jobs' / f'{tag}-{spec["name"]}.log'
            log_path.parent.mkdir(parents=True, exist_ok=True)
            stream = log_path.open('ab')
            started = time.time()
            proc = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=stream,
                                    stderr=subprocess.STDOUT)
            procs.append({'name': spec['name'], 'proc': proc, 'stream': stream,
                          'cmd': cmd, 'log': log_path, 'started': started})
        results = []
        failed = []
        for item in procs:
            rc = item['proc'].wait()
            item['stream'].close()
            rec = {'name': item['name'], 'command': item['cmd'], 'returncode': rc,
                   'seconds': time.time() - item['started'], 'log': str(item['log'])}
            results.append(rec)
            if rc != 0:
                failed.append(rec)
        if failed:
            raise RuntimeError(f'{tag} 子进程失败: {failed}')
        return results
    finally:
        for item in procs:
            if item['proc'].poll() is None:
                item['proc'].terminate()
            try:
                if not item['stream'].closed:
                    item['stream'].close()
            except Exception:  # noqa: BLE001
                pass


# --------------------------------------------------------------------------- 离线/来源审计

def audit_local_only(cfg: dict | None = None) -> dict:
    """静态扫描新增 joint_* 源码、配置与脚本，禁止商业/在线调用依赖。"""
    files = sorted(REPO.glob('src/**/joint_*.py'))
    if (REPO / 'src/common/joint.py').is_file():
        files = [REPO / 'src/common/joint.py'] + files
    files += [REPO / 'configs/joint_ranking.json']
    shell = REPO / 'scripts/run_joint_ranking.sh'
    if shell.is_file():
        files.append(shell)
    import_hits = []
    endpoint_hits = []
    literal_hits = []
    for path in files:
        if not path.is_file():
            continue
        rel = path.relative_to(REPO).as_posix()
        text = path.read_text(encoding='utf-8', errors='ignore')
        lower = text.lower()
        # 本编排文件自身定义禁用模式常量，不将定义文本误判为调用。
        self_definition = rel in ('src/pipeline/joint_ranking.py', 'src/evaluation/joint_eval.py',
                                  'src/common/joint.py')
        if not self_definition:
            for pattern in FORBIDDEN_ENDPOINT_PATTERNS:
                if pattern in lower:
                    endpoint_hits.append({'file': rel, 'pattern': pattern})
        if path.suffix == '.py':
            try:
                tree = ast.parse(text)
            except SyntaxError as exc:
                raise RuntimeError(f'源码语法错误: {rel}: {exc}') from exc
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split('.')[0].lower()
                        if root in FORBIDDEN_IMPORT_ROOTS:
                            import_hits.append({'file': rel, 'line': node.lineno, 'module': alias.name})
                elif isinstance(node, ast.ImportFrom):
                    mod = (node.module or '').split('.')[0].lower()
                    if mod in FORBIDDEN_IMPORT_ROOTS:
                        import_hits.append({'file': rel, 'line': node.lineno, 'module': node.module})
                elif (isinstance(node, ast.Constant) and isinstance(node.value, str)
                      and not self_definition):
                    # 跳过 module/class/function docstring
                    val = node.value.lower()
                    if len(val) > 4000:
                        continue
                    for pattern in ('dashscope.aliyuncs', 'aliyuncs.com', 'api.openai.com',
                                    'api.anthropic.com', 'https://dashscope', 'http://dashscope'):
                        if pattern in val:
                            literal_hits.append({'file': rel, 'line': node.lineno, 'pattern': pattern})
    hits = [
        *({'kind': 'forbidden_import', **h} for h in import_hits),
        *({'kind': 'forbidden_endpoint', **h} for h in endpoint_hits),
        *({'kind': 'forbidden_literal', **h} for h in literal_hits),
    ]
    return {
        'schema': 'joint-local-source-audit-v1',
        'files_checked': [p.relative_to(REPO).as_posix() for p in files if p.is_file()],
        'hits': hits,
        'passed': not hits,
        'note': '只检查新增 joint_* 源码、配置与入口脚本的导入、端点与可执行字符串；历史文档/旧模块不在本检查内。',
    }


def audit_runtime_outputs(root: Path) -> dict:
    """扫描运行产物元数据是否混入云端缓存/商业来源标记。"""
    tokens = ('dashscope', 'bailian', 'aliyun', 'aliyuncs', 'qwen3.7-text-embedding',
              'qwen3.7-text-rerank', 'full_docs.npz', 'raw_rerank', 'q37_emb_flash')
    hits = []
    skip_ext = {'.npy', '.npz', '.trec', '.pt', '.bin', '.safetensors', '.joblib', '.log'}
    for sub in ('shared', 'oof', 'predictions', 'freeze', 'models', 'audit'):
        base = root / sub
        if not base.exists():
            continue
        for path in base.rglob('*'):
            if not path.is_file() or path.suffix.lower() in skip_ext:
                continue
            if path.stat().st_size > 4 * 1024 * 1024:
                continue
            try:
                text = path.read_text(encoding='utf-8', errors='ignore').lower()
            except OSError:
                continue
            for tok in tokens:
                if tok in text:
                    hits.append({'path': path.relative_to(root).as_posix(), 'token': tok})
                    break
    return {'schema': 'joint-runtime-source-audit-v1', 'hits': hits, 'passed': not hits}


# --------------------------------------------------------------------------- preflight

def _check_model_directory(path: Path, spec: dict, kind: str) -> tuple[dict, list[str]]:
    issues: list[str] = []
    record: dict[str, Any] = {
        'kind': kind, 'path': str(path), 'exists': path.exists(),
        'repo': spec.get('repo'), 'revision': spec.get('revision'),
    }
    if not path.is_dir():
        return record, [f'{kind} 权重目录不存在: {path}']
    weight_files: list[str] = []
    index_path = path / 'model.safetensors.index.json'
    if index_path.is_file():
        try:
            idx = read_json(index_path)
            weight_files = sorted(set(idx.get('weight_map', {}).values()))
        except Exception as exc:  # noqa: BLE001
            issues.append(f'{kind} index 读取失败: {exc}')
    elif (path / 'model.safetensors').is_file():
        weight_files = ['model.safetensors']
    else:
        found = sorted(p.name for p in path.glob('*.safetensors'))
        weight_files = found
    if not weight_files:
        issues.append(f'{kind} 缺少模型权重文件')
    total_bytes = 0
    missing_weights = []
    for name in weight_files:
        wp = path / name
        if not wp.is_file() or wp.stat().st_size <= 0:
            missing_weights.append(name)
        else:
            total_bytes += wp.stat().st_size
    if missing_weights:
        issues.append(f'{kind} 权重分片缺失或为空: {missing_weights[:5]}')
    tokenizer_ok = any((path / name).is_file() for name in
                       ('tokenizer.json', 'tokenizer_config.json', 'vocab.json'))
    if not (path / 'config.json').is_file():
        issues.append(f'{kind} 缺少 config.json')
    if not tokenizer_ok:
        issues.append(f'{kind} 缺少 tokenizer 文件')
    small_hashes = {}
    for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json',
                 'model.safetensors.index.json', 'chat_template.jinja', 'verified.json'):
        fp = path / name
        if fp.is_file():
            small_hashes[name] = sha256_file(fp)
    record.update({
        'weight_files': len(weight_files), 'weight_total_bytes': total_bytes,
        'small_file_sha256': small_hashes,
    })
    verified_path = path / 'verified.json'
    if verified_path.is_file():
        try:
            verified = read_json(verified_path)
            for field in ('repo', 'revision'):
                if spec.get(field) and verified.get(field) != spec.get(field):
                    issues.append(f'{kind} verified.json {field}={verified.get(field)} != 配置 {spec.get(field)}')
            for item in verified.get('files', []):
                fp = path / item['file']
                if not fp.is_file():
                    issues.append(f'{kind} verified 文件缺失: {item["file"]}')
                    break
                if int(fp.stat().st_size) != int(item.get('bytes', fp.stat().st_size)):
                    issues.append(f'{kind} verified 字节数不符: {item["file"]}')
                    break
            record['verified_sha256'] = sha256_file(verified_path)
        except Exception as exc:  # noqa: BLE001
            issues.append(f'{kind} verified.json 解析失败: {exc}')
    if not issues and not (path / 'verified.json').is_file():
        record['note'] = '无 verified.json，已核对权重分片存在与 config/tokenizer 哈希'
    return record, issues


def _check_bm25(cfg: dict, check_java: bool = True) -> tuple[dict, list[str]]:
    issues: list[str] = []
    raw_root = cfg.get('hybrid', {}).get('lexical_index_root', 'runs/method-sweep-20261202')
    root = Path(raw_root)
    if not root.is_absolute():
        root = REPO / root
    record: dict[str, Any] = {'root': str(root), 'domains': {}, 'exists': root.is_dir()}
    if not root.is_dir():
        issues.append(f'官方 BM25 词法索引根不存在: {root}')
        return record, issues
    for domain in cfg['domains']:
        path = root / domain / 'lexical.joblib'
        if not path.is_file() or path.stat().st_size <= 0:
            issues.append(f'BM25 词法缓存缺失: {path}')
            record['domains'][domain] = {'exists': False, 'path': str(path)}
        else:
            record['domains'][domain] = {
                'exists': True, 'path': str(path),
                'bytes': path.stat().st_size, 'sha256': sha256_file(path),
            }
    java_home = Path.home() / '.local/jdks/java-home.txt'
    record['java_home_file'] = str(java_home)
    record['java_home_present'] = java_home.is_file()
    if check_java and not java_home.is_file():
        issues.append(f'缺少 Java home 记录: {java_home}')
    return record, issues


def stage_preflight(root: Path, cfg: dict, cfg_path: Path | str | None = None,
                    dry_run: bool = False, require_gpu: bool = True,
                    allow_busy_gpu: bool = False, check_java: bool = True,
                    min_free_gb: float = 50.0) -> dict:
    enforce_offline_env()
    if not dry_run:
        _ensure_dirs(root)
    issues: list[str] = []
    data_record: dict[str, Any] = {'expected': cfg['expected'], 'domains': {}}
    data_dir = data_root(cfg)
    if not data_dir.is_dir():
        issues.append(f'数据根不存在: {data_dir}')
    total_docs = total_train = total_dev = total_train_conv = total_dev_conv = 0
    for domain in cfg['domains']:
        dd = data_dir / domain
        rec: dict[str, Any] = {'path': str(dd), 'exists': dd.is_dir()}
        if not dd.is_dir():
            issues.append(f'领域数据目录缺失: {dd}')
            data_record['domains'][domain] = rec
            continue
        docs_file = dd / 'documents.jsonl'
        if not docs_file.is_file():
            issues.append(f'缺少 documents.jsonl: {docs_file}')
        else:
            n_docs = 0
            with docs_file.open(encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        n_docs += 1
            rec['documents'] = n_docs
            rec['documents_sha256'] = sha256_file(docs_file)
            total_docs += n_docs
        try:
            train_rows = queries(domain, 'train', cfg)
            dev_rows = queries(domain, 'dev', cfg)
        except Exception as exc:  # noqa: BLE001
            issues.append(f'{domain} benchmark 查询读取失败: {exc}')
            data_record['domains'][domain] = rec
            continue
        rec['train_turns'] = len(train_rows)
        rec['train_conversations'] = len({r['conversation'] for r in train_rows})
        rec['dev_turns'] = len(dev_rows)
        rec['dev_conversations'] = len({r['conversation'] for r in dev_rows})
        total_train += rec['train_turns']
        total_dev += rec['dev_turns']
        total_train_conv += rec['train_conversations']
        total_dev_conv += rec['dev_conversations']
        for split in ('train', 'dev'):
            for name in (f'benchmark_{split}.json', f'qrels_{split}.txt'):
                fp = dd / name
                if not fp.is_file():
                    issues.append(f'{domain} 缺少 {name}')
                else:
                    rec[f'{name}_sha256'] = sha256_file(fp)
        data_record['domains'][domain] = rec
    expected = cfg['expected']
    actual = {'documents': total_docs, 'train_turns': total_train, 'dev_turns': total_dev,
              'train_conversations': total_train_conv, 'dev_conversations': total_dev_conv}
    data_record['actual'] = actual
    for key, want in expected.items():
        if key in actual and int(want) != int(actual[key]):
            issues.append(f'数据计数不符 {key}: 实际 {actual[key]} != 期望 {want}')

    bge_record, bge_issues = _check_model_directory(
        model_dir('bge', cfg), cfg['bge'], 'bge')
    lighton_record, lighton_issues = _check_model_directory(
        model_dir('lighton', cfg), cfg['lighton'], 'lighton')
    issues += bge_issues + lighton_issues
    bm25_record, bm25_issues = _check_bm25(cfg, check_java=check_java)
    issues += bm25_issues

    gpu = gpu_snapshot()
    allocated = [int(i) for i in cfg.get('gpus', [])]
    gpu_index = {int(g['index']): g for g in gpu.get('gpus', [])}
    gpu_issues: list[str] = []
    if require_gpu:
        if gpu.get('error'):
            gpu_issues.append(f'nvidia-smi 失败: {gpu["error"]}')
        if len(allocated) != 2:
            gpu_issues.append(f'协议要求两张卡，配置 gpus={allocated}')
        for idx in allocated:
            if idx not in gpu_index:
                gpu_issues.append(f'GPU {idx} 不存在')
            elif gpu_index[idx]['memory_used_mib'] > 1024 and not allow_busy_gpu:
                gpu_issues.append(f'GPU {idx} 已被占用 {gpu_index[idx]["memory_used_mib"]} MiB')
        if gpu.get('compute_apps') and not allow_busy_gpu and not dry_run:
            # 仅当分配卡存在进程时由 memory_used 判定；进程列表记录供审计。
            pass
        issues += gpu_issues
    gpu_record = {
        'allocated_indices': allocated,
        'allocated_uuids': [gpu_index[i]['uuid'] for i in allocated if i in gpu_index],
        'snapshot': gpu,
    }

    try:
        usage = shutil.disk_usage(REPO)
        disk_record = {'path': str(REPO), 'free_bytes': usage.free, 'total_bytes': usage.total}
        if usage.free < min_free_gb * 1024 ** 3:
            issues.append(f'磁盘剩余不足 {min_free_gb}GiB: {usage.free} bytes')
    except Exception as exc:  # noqa: BLE001
        disk_record = {'error': repr(exc)}
        issues.append(f'磁盘检查失败: {exc}')

    source_audit = audit_local_only(cfg)
    if not source_audit['passed']:
        issues.append(f'源码/依赖命中禁止在线/商业标记: {source_audit["hits"]}')

    assets = {
        'schema': 'joint-assets-v1',
        'created_utc': utc_now(),
        'local_only': True,
        'data': data_record,
        'bge_model': bge_record,
        'lighton_model': lighton_record,
        'bm25_indices': bm25_record,
        'gpus': gpu_record,
        'disk': disk_record,
        'bge_index_status': {
            d: (root / 'indexes/bge' / d / 'complete.json').is_file() for d in cfg['domains']
        },
        'forbidden_cloud_assets': {
            'policy': '全部隔离，不复用任何商业 API 产生的向量、分数及派生特征',
            'excluded_sources': [
                'Hunter qwen3.7-text-embedding 全库向量/查询向量/下游 sidecar',
                'Hunter qwen3.7-text-rerank 原始输出及增量复用缓存',
                '旧混合候选/入选标记/PRF/跨轮记忆/云教师标签/融合权重',
            ],
            'runtime_audit': audit_runtime_outputs(root) if root.exists() else {'passed': True, 'hits': []},
        },
        'offline_environment': {k: os.environ.get(k) for k in
                                ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_DATASETS_OFFLINE')},
        'source_audit': source_audit,
        'issues': issues,
    }
    manifest_path = root / 'manifest.json'
    existing = read_json(manifest_path) if manifest_path.is_file() else None
    current_cfg_sha = _cfg_sha(cfg, cfg_path)
    if existing is not None:
        if existing.get('config_sha') != current_cfg_sha:
            raise RuntimeError('已有 manifest 的 config_sha 与当前配置不一致；请使用新运行根')
        manifest = existing
        manifest['gpus'] = gpu_record
    else:
        manifest = {
            'schema': 'joint-manifest-v1',
            'created_utc': utc_now(),
            'root': str(root),
            'config_path': str(cfg_path) if cfg_path else None,
            'config_sha': current_cfg_sha,
            'data_revision': cfg.get('data_revision'),
            'git_sha': git_sha(),
            'local_only': True,
            'gpus': gpu_record,
            'protocol': {
                'schema': 'joint-local-protocol-v1',
                'registered_utc': utc_now(),
                'local_inference_only': True,
                'forbidden': ['commercial_api', 'online_embedding', 'online_rerank',
                              'remote_inference', 'cloud_vectors_scores_features'],
                'labels_boundary': 'shared features/candidates never read qrels; dev sealed before eval',
                'folds': cfg['folds'],
                'candidate_pool': cfg['candidate'],
                'models': {
                    'bge': {'repo': cfg['bge']['repo'], 'revision': cfg['bge']['revision']},
                    'lighton': {'repo': cfg['lighton']['repo'], 'revision': cfg['lighton']['revision']},
                },
            },
        }
    if dry_run:
        return {'assets': assets, 'manifest': manifest, 'issues': issues,
                'ok': not issues}
    if issues:
        # 保留审计现场但不写正式 manifest，明确错误退出
        atomic_json(root / 'assets/assets.json', assets)
        raise RuntimeError('preflight 失败：' + '；'.join(issues))
    atomic_json(root / 'assets/assets.json', assets)
    atomic_json(manifest_path, manifest)
    atomic_json(root / 'assets/preflight_latest.json', {
        'checked_utc': utc_now(), 'issues': issues, 'source_audit': source_audit,
    })
    return {'assets': assets, 'manifest': manifest, 'issues': issues, 'ok': True}


# --------------------------------------------------------------------------- folds / labels

def stage_folds(root: Path, cfg: dict, dry_run: bool = False) -> dict:
    path = root / 'folds/folds.json'
    folds = build_folds(cfg)
    if path.is_file():
        existing = load_folds(root)
        if existing.get('hash') != folds.get('hash'):
            raise RuntimeError('folds.json 已存在且哈希不一致；禁止覆盖既有划分')
        result = existing
    else:
        if dry_run:
            return {'folds_hash': folds['hash'], 'dry_run': True}
        save_folds(root, folds)
        validate_folds(folds, cfg)
        result = folds
    if not dry_run:
        # 重复查询与近重复风险记录（不改变划分）
        checks = {'schema': 'joint-duplicate-query-check-v1', 'by_domain': {}}
        for domain in cfg['domains']:
            for split in ('train', 'dev'):
                rows = queries(domain, split, cfg)
                exact = {}
                prefix = {}
                for r in rows:
                    q = ' '.join(r['query'].lower().split())
                    exact.setdefault(q, []).append(r['topic'])
                    prefix.setdefault(q[:120], []).append(r['topic'])
                exact_dups = {k: v for k, v in exact.items() if len(v) > 1}
                prefix_dups = {k: v for k, v in prefix.items() if len(v) > 1}
                checks['by_domain'].setdefault(domain, {})[split] = {
                    'turns': len(rows),
                    'exact_duplicate_groups': len(exact_dups),
                    'exact_duplicate_turns': sum(len(v) for v in exact_dups.values()),
                    'prefix120_duplicate_groups': len(prefix_dups),
                    'examples': [v for v in list(exact_dups.values())[:3]],
                }
        checks['note'] = '仅记录风险，不据此调整固定五折；不读取 Dev 标签。'
        atomic_json(root / 'folds/duplicate_checks.json', checks)
    return {'folds_hash': result.get('hash'), 'per_domain': result.get('per_domain')}


def _read_candidate_docs_inline(root: Path, split: str, domain: str,
                               topics: Sequence[str], pool_size: int = 150) -> dict[str, list[str]]:
    path = root / 'shared' / split / domain / 'candidates.jsonl'
    if not path.is_file():
        raise FileNotFoundError(f'缺少候选表: {path}（先运行 hybrid）')
    by_topic: dict[str, list[tuple[int, str]]] = {}
    seen: set[tuple] = set()
    with path.open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (str(row['split']), str(row['domain']), str(row['conversation']),
                   int(row['turn']), str(row['doc_id']))
            if key in seen:
                raise ValueError(f'{path}: 重复候选键 {key}')
            seen.add(key)
            by_topic.setdefault(str(row['topic']), []).append(
                (int(row['merged_rank']), str(row['doc_id'])))
    out = {}
    for topic, pairs in by_topic.items():
        pairs.sort()
        if [r for r, _ in pairs] != list(range(1, pool_size + 1)):
            raise ValueError(f'{path}: {topic} merged_rank 非 1..{pool_size}')
        docs = [d for _, d in pairs]
        if len(set(docs)) != pool_size:
            raise ValueError(f'{path}: {topic} 候选重复文档')
        out[topic] = docs
    if set(out) != set(topics):
        raise ValueError(f'{path}: 候选话题集合与查询表不一致')
    return out


def stage_labels(root: Path, cfg: dict, split: str, domains: Sequence[str],
                 dry_run: bool = False) -> dict:
    if split not in ('train', 'dev'):
        raise ValueError(f'未知 split: {split}')
    if dry_run:
        return {'split': split, 'domains': list(domains), 'dry_run': True}
    if split == 'dev' and not (root / 'predictions/sealed.json').is_file():
        raise RuntimeError('Dev 标签只能在六组预测全部封印后导出/读取')
    wrote = {}
    out_dir = root / 'labels' / split
    out_dir.mkdir(parents=True, exist_ok=True)
    for domain in domains:
        rows = queries(domain, split, cfg)
        topics = [r['topic'] for r in rows]
        docs_map = _read_candidate_docs_inline(root, split, domain, topics)
        doc_matrix = [docs_map[t] for t in topics]
        y, R, H = label_matrix(domain, split, topics, doc_matrix, cfg)
        # 标签摘要：仅用于缓存键与审计
        digest = hashlib.sha256()
        digest.update(np.ascontiguousarray(y).tobytes())
        digest.update(np.ascontiguousarray(R).tobytes())
        digest.update(np.ascontiguousarray(H).tobytes())
        path = out_dir / f'{domain}.npz'
        atomic_npz(path, y=y, R=R, H=H,
                   topics=np.asarray(topics, dtype=object),
                   label_sha=np.asarray([digest.hexdigest()], dtype=object))
        wrote[domain] = {
            'path': str(path.relative_to(root)), 'turns': len(topics),
            'positives_H': int(H.sum()), 'label_sha256': digest.hexdigest(),
            'sha256': sha256_file(path),
        }
    if not dry_run:
        meta_path = out_dir / 'meta.json'
        existing = read_json(meta_path) if meta_path.is_file() else {'domains': {}}
        existing.update({'schema': 'joint-labels-v1', 'split': split})
        existing.setdefault('domains', {}).update(wrote)
        atomic_json(meta_path, existing)
    return {'split': split, 'domains': wrote}


# --------------------------------------------------------------------------- 子模块调度

_DOMAIN_DOC_WEIGHT = {
    'biology': 57359, 'drones': 16381, 'earth_science': 121249,
    'economics': 50220, 'hardware': 26308, 'law': 20027,
    'medicalsciences': 23297, 'politics': 16712, 'psychology': 52835,
    'robotics': 61961, 'sustainable_living': 60792,
}


def _domain_chunks(domains: Sequence[str], n: int) -> list[list[str]]:
    """按语料规模贪心均衡地分成至多 n 个域集合（只影响并行分片，不改变结果）。"""
    n = max(1, int(n))
    if n == 1 or len(domains) <= 1:
        return [list(domains)]
    chunks: list[list[str]] = [[] for _ in range(n)]
    loads = [0] * n
    order = {d: i for i, d in enumerate(domains)}
    for d in sorted(domains, key=lambda x: (-_DOMAIN_DOC_WEIGHT.get(x, 0), order[x])):
        j = min(range(n), key=lambda k: (loads[k], len(chunks[k]), k))
        chunks[j].append(d)
        loads[j] += _DOMAIN_DOC_WEIGHT.get(d, 0)
    out = [sorted(c, key=lambda x: order[x]) for c in chunks if c]
    return out


def stage_bge_index(root: Path, cfg: dict, domains: Sequence[str], dry_run: bool = False) -> dict:
    script = _script('src/retrieval/joint_bge.py')
    gpus = _allocated_gpus(root, cfg)
    chunks = _domain_chunks(domains, min(max(1, len(gpus)), len(domains)))
    specs = []
    for i, chunk in enumerate(chunks):
        cmd = [_python(), str(script), '--root', str(root), '--stage', 'build-index',
               '--domains', *chunk]
        env = ({'CUDA_VISIBLE_DEVICES': str(gpus[i])} if gpus else {})
        specs.append({'name': f'shard{i}', 'cmd': cmd, 'env': env})
    results = _run_parallel(specs, root, 'bge-index', dry_run)
    if dry_run:
        return {'dry_run': True, 'specs': len(specs)}
    missing = [d for d in domains if not (root / 'indexes/bge' / d / 'complete.json').is_file()]
    if missing:
        raise RuntimeError(f'BGE 索引未完成，缺少 complete.json: {missing}')
    return {'built': list(domains), 'results': results}


def stage_bge_search(root: Path, cfg: dict, split: str, domains: Sequence[str],
                     dry_run: bool = False) -> dict:
    script = _script('src/retrieval/joint_bge.py')
    gpus = _allocated_gpus(root, cfg)
    chunks = _domain_chunks(domains, min(max(1, len(gpus)), len(domains)))
    specs = []
    for i, chunk in enumerate(chunks):
        cmd = [_python(), str(script), '--root', str(root), '--stage', 'search',
               '--split', split, '--domains', *chunk]
        env = ({'CUDA_VISIBLE_DEVICES': str(gpus[i])} if gpus else {})
        specs.append({'name': f'shard{i}', 'cmd': cmd, 'env': env})
    results = _run_parallel(specs, root, f'bge-search-{split}', dry_run)
    if dry_run:
        return {'dry_run': True, 'specs': len(specs)}
    missing = [d for d in domains
               if not (root / 'shared' / split / d / 'bge_rankings.json').is_file()]
    if missing:
        raise RuntimeError(f'BGE 检索未完成，缺少 bge_rankings.json: {missing}')
    return {'split': split, 'domains': list(domains), 'results': results}


def _hybrid_ready(root: Path, split: str, domains: Sequence[str]) -> bool:
    for d in domains:
        base = root / 'shared' / split / d
        for name in ('candidates.jsonl', 'candidates.meta.json',
                     'base_features.npz', 'base_features.meta.json',
                     'context.npz', 'context.meta.json'):
            if not (base / name).is_file():
                return False
    return True


def stage_hybrid(root: Path, cfg: dict, split: str, domains: Sequence[str],
                 dry_run: bool = False) -> dict:
    script = _script('src/retrieval/joint_hybrid.py')
    bge_script = _script('src/retrieval/joint_bge.py')
    merge_cmd = [_python(), str(script), '--root', str(root), '--stage', 'merge',
                 '--split', split, '--domains', *domains]
    gpus = _allocated_gpus(root, cfg)
    rescore_specs = []
    chunks = _domain_chunks(domains, min(max(1, len(gpus)), len(domains)))
    for i, chunk in enumerate(chunks):
        cmd = [_python(), str(bge_script), '--root', str(root), '--stage', 'rescore',
               '--split', split, '--domains', *chunk]
        env = ({'CUDA_VISIBLE_DEVICES': str(gpus[i])} if gpus else {})
        rescore_specs.append({'name': f'shard{i}', 'cmd': cmd, 'env': env})
    feature_cmd = [_python(), str(script), '--root', str(root), '--stage', 'features',
                   '--split', split, '--domains', *domains]
    if dry_run:
        print('[dry-run] hybrid merge', ' '.join(merge_cmd))
        for spec in rescore_specs:
            print('[dry-run] bge rescore', spec['name'], ' '.join(str(c) for c in spec['cmd']),
                  spec.get('env') or '')
        print('[dry-run] hybrid features', ' '.join(feature_cmd))
        return {'dry_run': True}
    if _hybrid_ready(root, split, domains):
        return {'split': split, 'domains': list(domains), 'skipped': True}
    # 1) 合并候选池（锁定 BGE 前百 + 本地混合补 50）
    r_merge = _run_command(merge_cmd, log_path=root / 'jobs' / f'hybrid-merge-{split}.log')
    missing_cand = [d for d in domains
                    if not (root / 'shared' / split / d / 'candidates.jsonl').is_file()]
    if missing_cand:
        raise RuntimeError(f'hybrid merge 产物缺失: {missing_cand}')
    # 2) BGE 候选补算（需要本地 BGE tokenizer + 索引精确点积）
    need_rescore = [d for d in domains
                    if not ((root / 'shared' / split / d / 'bge_candidate_scores.npz').is_file()
                            and (root / 'shared' / split / d / 'bge_candidate_scores.meta.json').is_file())]
    if need_rescore:
        r_rescore = _run_parallel(rescore_specs, root, f'bge-rescore-{split}', dry_run=False)
    else:
        r_rescore = []
    missing_scores = [d for d in domains
                      if not (root / 'shared' / split / d / 'bge_candidate_scores.npz').is_file()]
    if missing_scores:
        raise RuntimeError(f'BGE rescore 产物缺失: {missing_scores}')
    # 3) 计算共享基础特征与 context
    r_features = _run_command(feature_cmd, log_path=root / 'jobs' / f'hybrid-features-{split}.log')
    missing = []
    for d in domains:
        base = root / 'shared' / split / d
        for name in ('base_features.npz', 'base_features.meta.json',
                     'context.npz', 'context.meta.json'):
            if not (base / name).is_file():
                missing.append(str((base / name).relative_to(root)))
    if missing:
        raise RuntimeError(f'hybrid 特征产物缺失: {missing[:10]}')
    return {'split': split, 'domains': list(domains), 'merge': r_merge,
            'rescore': r_rescore, 'features': r_features}


def stage_lighton(root: Path, cfg: dict, split: str, domains: Sequence[str],
                  dry_run: bool = False, cfg_path: Path | str | None = None) -> dict:
    script = _script('src/methods/joint_lighton.py')
    gpus = _allocated_gpus(root, cfg)
    n_shards = max(1, min(len(gpus), max(1, len(domains))))
    specs = []
    for i in range(n_shards):
        cmd = [_python(), str(script), '--root', str(root), '--stage', 'score',
               '--split', split, '--domains', *domains, '--shard', f'{i}/{n_shards}']
        if cfg_path is not None:
            cmd += ['--config', str(cfg_path)]
        env = ({'CUDA_VISIBLE_DEVICES': str(gpus[i])} if gpus else {})
        specs.append({'name': f'shard{i}', 'cmd': cmd, 'env': env})
    results = _run_parallel(specs, root, f'lighton-{split}', dry_run)
    if dry_run:
        return {'dry_run': True, 'specs': len(specs)}

    def _missing():
        return [d for d in domains
                if not ((root / 'shared' / split / d / 'features_lighton.npz').is_file()
                        and (root / 'shared' / split / d / 'features_lighton.meta.json').is_file())]
    missing = _missing()
    if missing:
        # 子片写完独立文件后由 merge 合并（若脚本支持）；仍缺失则失败。
        merge_cmd = [_python(), str(script), '--root', str(root), '--stage', 'merge',
                     '--split', split, '--domains', *domains, '--shard', f'0/{n_shards}']
        if cfg_path is not None:
            merge_cmd += ['--config', str(cfg_path)]
        try:
            _run_command(merge_cmd, log_path=root / 'jobs' / f'lighton-merge-{split}.log')
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f'LightOn 分片后仍缺产物且 merge 失败: {missing[:5]}; {exc}') from exc
        missing = _missing()
    if missing:
        raise RuntimeError(f'LightOn 打分未完成，缺少 features_lighton: {missing}')
    return {'split': split, 'domains': list(domains), 'results': results}


def _call_with_supported(func: Callable, available: dict, aliases: dict | None = None) -> Any:
    """按函数签名只传入可接受的关键字参数（适配相邻子模块接口差异）。"""
    aliases = aliases or {}
    sig = inspect.signature(func)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        kwargs = dict(available)
        for src, dst in aliases.items():
            if src in available:
                kwargs.setdefault(dst, available[src])
        return func(**kwargs)
    kwargs = {}
    for name, p in params.items():
        if name in available:
            kwargs[name] = available[name]
        elif name in aliases and aliases[name] in available:
            kwargs[name] = available[aliases[name]]
    missing_required = [n for n, p in params.items()
                        if p.default is inspect.Parameter.empty
                        and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                       inspect.Parameter.KEYWORD_ONLY)
                        and n not in kwargs]
    if missing_required:
        raise TypeError(f'{func.__name__} 需要参数 {missing_required}，已提供 {sorted(kwargs)}')
    return func(**kwargs)


def _import_optional(name: str):
    try:
        return importlib.import_module(name)
    except Exception:  # noqa: BLE001
        return None


def _required_history(root: Path, split: str, domain: str) -> tuple[Path, Path]:
    base = root / 'shared' / split / domain
    return base / 'history_features.npz', base / 'history_gate.npz'


def stage_features(root: Path, cfg: dict, split: str, domains: Sequence[str],
                   dry_run: bool = False) -> dict:
    """生成历史特征与条件先验（无监督历史特征 + 仅 Train 标签拟合的先验）。"""
    planned: list[str] = []
    # 1) 历史特征（只使用无监督 LightOn 与给定历史）
    built_history = False
    mod_h = _import_optional('policy.joint_history')
    if mod_h is not None:
        for fname in ('build_history_files', 'build_history_features', 'build_history'):
            func = getattr(mod_h, fname, None)
            if callable(func):
                planned.append(f'policy.joint_history.{fname}')
                if not dry_run:
                    _call_with_supported(func, {
                        'root': root, 'cfg': cfg, 'config': cfg, 'split': split,
                        'domains': list(domains),
                    }, aliases={'config': 'cfg'})
                built_history = True
                break
    if not built_history:
        script = REPO / 'src/policy/joint_history.py'
        if script.is_file():
            cmd = [_python(), str(script), '--root', str(root),
                   '--domains', *domains]
            if split:
                cmd += ['--split', split]
            planned.append(' '.join(cmd))
            if not dry_run:
                _run_command(cmd, log_path=root / 'jobs' / f'history-{split}.log')
            built_history = True
    if not dry_run:
        missing = []
        for d in domains:
            hp, gp = _required_history(root, split, d)
            if not (hp.is_file() and Path(str(hp).replace('.npz', '.meta.json')).is_file()):
                missing.append(str(hp.relative_to(root)))
            if not (gp.is_file() and Path(str(gp).replace('.npz', '.meta.json')).is_file()):
                missing.append(str(gp.relative_to(root)))
        if missing:
            raise RuntimeError(f'历史特征产物缺失: {missing[:10]}')
    # 2) 条件先验（仅 Train 标签；Dev 只使用 Train 计数）
    if split in ('train', 'dev'):
        built_prior = False
        mod_p = _import_optional('policy.joint_prior')
        if mod_p is not None:
            for fname in ('build_prior_files', 'build_all_priors', 'build_priors', 'run'):
                func = getattr(mod_p, fname, None)
                if callable(func):
                    planned.append(f'policy.joint_prior.{fname}')
                    if not dry_run:
                        _call_with_supported(func, {
                            'root': root, 'cfg': cfg, 'config': cfg,
                            'domains': list(domains), 'split': split,
                            'include_dev': split == 'dev', 'write': True,
                        }, aliases={'config': 'cfg'})
                    built_prior = True
                    break
        if not built_prior:
            script = REPO / 'src/policy/joint_prior.py'
            if script.is_file():
                cmd = [_python(), str(script), '--root', str(root), '--domains', *domains]
                if split == 'train':
                    # 仍需生成 Dev 先验时由函数入口处理；缺函数才用 --skip-dev 降级
                    pass
                planned.append(' '.join(cmd))
                if not dry_run:
                    _run_command(cmd, log_path=root / 'jobs' / f'prior-{split}.log')
                built_prior = True
        if dry_run:
            return {'dry_run': True, 'planned': planned}
        # 校验先验文件（按域存放）
        missing = []
        if split == 'train':
            for d in domains:
                base = root / 'shared/train' / d
                for f in range(int(cfg['folds']['n'])):
                    p = base / f'prior_fold{f}.npz'
                    if not p.is_file():
                        missing.append(str(p.relative_to(root)))
                p = base / 'prior_full_train_loo.npz'
                if not p.is_file():
                    missing.append(str(p.relative_to(root)))
        else:
            for d in domains:
                p = root / 'shared/dev' / d / 'prior_dev.npz'
                if not p.is_file():
                    missing.append(str(p.relative_to(root)))
        if missing:
            raise RuntimeError(f'先验文件缺失: {missing[:10]}')
    if dry_run:
        return {'dry_run': True, 'planned': planned}
    return {'split': split, 'domains': list(domains), 'planned': planned}


# --------------------------------------------------------------------------- 特征加载与 bundle

FEATURE_METHOD = {
    'hybrid_retrieval': 'hybrid_retrieval',
    'full_pool_rerank': 'full_pool_rerank',
    'adaptive_prior': 'adaptive_prior',
    'history_evidence': 'history_evidence',
    'ndcg_gain': 'ndcg_gain',
    'joint_rerank': 'ndcg_gain',  # 第 6 组与第 5 组共享同一份历史增强特征
}
POOL_SIZE = 150
ANCHOR_COLUMNS_FALLBACK = ('anchor_bm25_full_z', 'anchor_bge_full_z',
                           'anchor_hybrid_rrf_z', 'anchor_lighton_z')
ANCHOR_COLUMN_ALIASES = [
    ('anchor_bm25_full_z', 'bm25_b1_z'),
    ('anchor_bge_full_z', 'bge_full_z'),
    ('anchor_hybrid_rrf_z', 'rrf_score_z'),
    ('anchor_lighton_z', 'lighton_z'),
]
METHOD_STAGE = {
    'hybrid_retrieval': 1,
    'full_pool_rerank': 2,
    'adaptive_prior': 3,
    'history_evidence': 4,
    'ndcg_gain': 4,
    'joint_rerank': 4,
}


def _base_columns(root: Path, cfg: dict) -> list[str]:
    meta_path = root / 'shared/train' / cfg['domains'][0] / 'base_features.meta.json'
    if not meta_path.is_file():
        raise FileNotFoundError(f'缺少基础特征 meta: {meta_path}')
    return list(read_json(meta_path).get('columns', []))


def _allowed_columns(root: Path, method_id: str, cfg: dict) -> list[str]:
    """按 policy.joint_features 的白名单函数计算该组允许列（含顺序）。"""
    mod = _import_optional('policy.joint_features')
    if mod is not None:
        for fname in ('allowed_columns', 'columns_for_method'):
            func = getattr(mod, fname, None)
            if callable(func):
                base = _base_columns(root, cfg)
                cols = _call_with_supported(func, {
                    'method_id': method_id, 'method': method_id,
                    'base_columns': base, 'cfg': cfg, 'config': cfg,
                })
                if cols is not None:
                    return [str(c) for c in cols]
    raise RuntimeError(f'缺少 policy.joint_features 白名单函数，无法核验 {method_id} 特征白名单')


def _load_method_features_raw(root: Path, cfg: dict, split: str, domain: str,
                              method_id: str, fold: int | str | None) -> dict:
    mod = _import_optional('policy.joint_features')
    if mod is None or not hasattr(mod, 'load_method_features'):
        raise RuntimeError('缺少 policy.joint_features.load_method_features（等待特征子模块集成）')
    func = mod.load_method_features
    loader_fold = fold
    replace_full_loo = False
    if split == 'train' and fold is None and METHOD_STAGE.get(method_id, 4) >= 3:
        # 当前子模块 loader 要求 Train 指定外折；全 Train 重拟合用 prior_full_train_loo。
        loader_fold = 0
        replace_full_loo = True
    out = _call_with_supported(func, {
        'root': root, 'cfg': cfg, 'config': cfg, 'split': split, 'domain': domain,
        'method_id': method_id, 'fold': loader_fold,
    }, aliases={'config': 'cfg'})
    if not isinstance(out, dict):
        raise TypeError('load_method_features 必须返回 dict')
    if replace_full_loo:
        out = dict(out)
        cols = [str(c) for c in out['columns']]
        if 'prior_cond_logit_delta' not in cols:
            raise RuntimeError(f'{method_id}/{domain}: 期望先验列缺失，无法替换 prior_full_train_loo')
        prior_path = root / 'shared/train' / domain / 'prior_full_train_loo.npz'
        if not prior_path.is_file():
            raise FileNotFoundError(f'缺少 Train 全量留对话先验: {prior_path}')
        prior_meta = read_json(prior_path.with_suffix('.meta.json'))
        if prior_meta.get('query_hash') != out.get('query_hash') or \
                prior_meta.get('candidate_hash') != out.get('candidate_hash'):
            raise ValueError(f'{prior_path}: 先验 key 哈希与特征不一致')
        pdata = np.load(prior_path)
        pfeat = np.asarray(pdata['features'], dtype=np.float32)
        if pfeat.shape != (out['features'].shape[0], out['features'].shape[1], 1):
            raise ValueError(f'{prior_path}: 形状 {pfeat.shape} 不符')
        j = cols.index('prior_cond_logit_delta')
        feats = np.asarray(out['features'], dtype=np.float32).copy()
        mask = np.asarray(out.get('mask', np.ones(feats.shape, dtype=bool)), dtype=bool).copy()
        feats[:, :, j] = pfeat[:, :, 0]
        mask[:, :, j] = np.isfinite(pfeat[:, :, 0])
        feats[~mask] = np.nan
        out['features'] = feats
        out['mask'] = mask
        out['prior_source'] = 'prior_full_train_loo'
    return out


def _full_feature_dataset(root: Path, cfg: dict, split: str, domains: Sequence[str],
                          method_id: str, fold: int | str | None,
                          include_doc_ids: bool = False) -> dict:
    """加载 split 指定域全部轮次的特征（不含标签）。"""
    feature_method = FEATURE_METHOD.get(method_id, method_id)
    per_domain = {}
    common_columns = None
    common_ctx_cols = None
    common_gate_cols = None
    common_memory = None
    query_hashes = []
    candidate_hashes = []
    whitelist_hashes = []
    source_file_hashes: list[dict] = []
    topics_all: list[str] = []
    domains_all: list[str] = []
    row_domain: list[str] = []
    row_fold: list[int] = []
    doc_ids_all = []
    folds = load_folds(root) if split == 'train' else None
    for domain in domains:
        rows = queries(domain, split, cfg)
        books = _load_method_features_raw(root, cfg, split, domain, feature_method, fold)
        feats = np.asarray(books['features'], dtype=np.float32)
        n = len(rows)
        if feats.shape != (n, POOL_SIZE, len(books['columns'])):
            raise ValueError(f'{method_id}/{split}/{domain} 特征形状 {feats.shape} 不符')
        mask = books.get('mask')
        if mask is None:
            mask = np.ones(feats.shape, dtype=bool)
        else:
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != feats.shape:
                raise ValueError(f'{method_id}/{split}/{domain} mask 形状错误')
        columns = [str(c) for c in books['columns']]
        if common_columns is None:
            common_columns = columns
        elif columns != common_columns:
            raise ValueError(f'{domain} 特征列与其他域不一致')
        context = np.asarray(books.get('context', np.zeros((n, 0), dtype=np.float32)), dtype=np.float32)
        if context.ndim != 2 or context.shape[0] != n:
            raise ValueError(f'{domain} context 形状错误: {context.shape}')
        context_mask = books.get('context_mask')
        if context_mask is None:
            context_mask = np.ones(context.shape, dtype=bool)
        else:
            context_mask = np.asarray(context_mask, dtype=bool)
            if context_mask.shape != context.shape:
                raise ValueError(f'{domain} context_mask 形状错误')
        context_columns = [str(c) for c in books.get('context_columns', [])]
        if len(context_columns) != context.shape[1]:
            context_columns = [f'context_{i}' for i in range(context.shape[1])]
        if common_ctx_cols is None:
            common_ctx_cols = context_columns
        elif context_columns != common_ctx_cols:
            raise ValueError(f'{domain} context_columns 不一致')
        anchor_key = None
        if 'anchor_sources' in books and books['anchor_sources'] is not None:
            anchor_key = 'anchor_sources'
        elif 'anchors' in books and books['anchors'] is not None:
            anchor_key = 'anchors'
        if anchor_key is not None:
            anchors = np.asarray(books[anchor_key], dtype=np.float32)
            anchor_mask = books.get('anchor_mask')
            anchor_mask = (np.ones(anchors.shape, dtype=bool) if anchor_mask is None
                           else np.asarray(anchor_mask, dtype=bool))
        else:
            anchors = np.zeros((n, POOL_SIZE, 4), dtype=np.float32)
            anchor_mask = np.zeros((n, POOL_SIZE, 4), dtype=bool)
            for src_i, (canon, alias) in enumerate(ANCHOR_COLUMN_ALIASES):
                col = canon if canon in columns else (alias if alias in columns else None)
                if col is not None:
                    arr = feats[:, :, columns.index(col)]
                    m = mask[:, :, columns.index(col)] & np.isfinite(arr)
                    z = np.zeros_like(arr, dtype=np.float32)
                    for qi in range(n):
                        valid = m[qi]
                        if valid.sum() > 1:
                            vals = arr[qi][valid]
                            std = float(vals.std())
                            if std > 1e-8:
                                z[qi][valid] = (vals - vals.mean()) / std
                    anchors[:, :, src_i] = z
                    anchor_mask[:, :, src_i] = m
            if feature_method not in ('hybrid_retrieval', 'full_pool_rerank') and not anchor_mask.any():
                raise ValueError(f'{method_id}/{domain} 缺少锚点源（anchors）且无法从列回退')
        if anchors.shape != (n, POOL_SIZE, 4):
            raise ValueError(f'{domain} anchors 形状错误: {anchors.shape}')
        if anchor_mask.shape != anchors.shape:
            raise ValueError(f'{domain} anchor_mask 形状错误')
        history_gate = np.asarray(books.get('history_gate', np.zeros((n, 0), dtype=np.float32)),
                                  dtype=np.float32)
        if history_gate.ndim != 2 or history_gate.shape[0] != n:
            raise ValueError(f'{domain} history_gate 形状错误: {history_gate.shape}')
        history_gate_mask = books.get('history_gate_mask')
        history_gate_mask = (np.ones(history_gate.shape, dtype=bool) if history_gate_mask is None
                             else np.asarray(history_gate_mask, dtype=bool))
        if history_gate_mask.shape != history_gate.shape:
            raise ValueError(f'{domain} history_gate_mask 形状错误')
        gate_columns = [str(c) for c in books.get('history_gate_columns', [])]
        if len(gate_columns) != history_gate.shape[1]:
            gate_columns = [f'history_gate_{i}' for i in range(history_gate.shape[1])]
        if common_gate_cols is None:
            common_gate_cols = gate_columns
        elif gate_columns != common_gate_cols:
            raise ValueError(f'{domain} history_gate_columns 不一致')
        memory_columns = [str(c) for c in books.get('memory_columns', [])]
        if common_memory is None:
            common_memory = memory_columns
        elif memory_columns != common_memory:
            raise ValueError(f'{domain} memory_columns 不一致')
        query_hashes.append(str(books.get('query_hash', '')))
        candidate_hashes.append(str(books.get('candidate_hash', '')))
        whitelist_hashes.append(str(books.get('feature_whitelist_sha', '')))
        stage_num = METHOD_STAGE.get(feature_method, 4)
        base_dir = root / 'shared' / split / domain
        source_names = ['base_features.npz', 'base_features.meta.json',
                        'context.npz', 'context.meta.json']
        if stage_num >= 2:
            source_names += ['features_lighton.npz', 'features_lighton.meta.json']
        if stage_num >= 3:
            if split == 'train':
                pname = 'prior_full_train_loo.npz' if (fold is None or books.get('prior_source') == 'prior_full_train_loo') else f'prior_fold{int(fold)}.npz'
            else:
                pname = 'prior_dev.npz'
            source_names += [pname, pname.replace('.npz', '.meta.json')]
        if stage_num >= 4:
            source_names += ['history_features.npz', 'history_features.meta.json',
                             'history_gate.npz', 'history_gate.meta.json']
        fh = {}
        for name in source_names:
            fp = base_dir / name
            if not fp.is_file():
                raise FileNotFoundError(f'缺少特征依赖文件: {fp}')
            fh[name] = sha256_file(fp)
        source_file_hashes.append({'domain': domain, 'files': fh})
        topics = [r['topic'] for r in rows]
        topics_all.extend(topics)
        domains_all.extend([domain] * n)
        row_domain.extend([domain] * n)
        if split == 'train':
            assignment = fold_assignment(folds, domain)
            row_fold.extend([assignment[r['conversation']] for r in rows])
        else:
            row_fold.extend([-1] * n)
        if include_doc_ids:
            docs_map = _read_candidate_docs_inline(root, split, domain, topics)
            doc_ids_all.extend([list(docs_map[t]) for t in topics])
        per_domain[domain] = {
            'features': feats, 'mask': mask, 'context': context,
            'context_mask': context_mask, 'anchors': anchors, 'anchor_mask': anchor_mask,
            'history_gate': history_gate, 'history_gate_mask': history_gate_mask,
        }
    if not per_domain:
        raise ValueError('domains 为空')
    data = {
        'features': np.concatenate([per_domain[d]['features'] for d in domains], axis=0),
        'mask': np.concatenate([per_domain[d]['mask'] for d in domains], axis=0),
        'context': np.concatenate([per_domain[d]['context'] for d in domains], axis=0),
        'context_mask': np.concatenate([per_domain[d]['context_mask'] for d in domains], axis=0),
        'anchors': np.concatenate([per_domain[d]['anchors'] for d in domains], axis=0),
        'anchor_mask': np.concatenate([per_domain[d]['anchor_mask'] for d in domains], axis=0),
        'history_gate': np.concatenate([per_domain[d]['history_gate'] for d in domains], axis=0),
        'history_gate_mask': np.concatenate([per_domain[d]['history_gate_mask'] for d in domains], axis=0),
        'columns': list(common_columns),
        'context_columns': list(common_ctx_cols or []),
        'history_gate_columns': list(common_gate_cols or []),
        'memory_columns': list(common_memory or []),
        'topics': topics_all,
        'domains': row_domain,
        'domain_names': list(domains),
        'fold': np.asarray(row_fold, dtype=np.int32),
    }
    if include_doc_ids:
        doc_mat = np.empty((len(doc_ids_all), POOL_SIZE), dtype=object)
        for ri, row_docs in enumerate(doc_ids_all):
            doc_mat[ri, :] = row_docs
        data['doc_ids'] = doc_mat
    data['feature_hash'] = fingerprint({
        'method_id': method_id, 'feature_method': feature_method, 'split': split,
        'columns': data['columns'], 'context_columns': data['context_columns'],
        'history_gate_columns': data['history_gate_columns'],
        'memory_columns': data['memory_columns'],
        'query_hashes': query_hashes, 'candidate_hashes': candidate_hashes,
        'whitelist_hashes': whitelist_hashes,
        'source_file_hashes': source_file_hashes,
        'shape': list(data['features'].shape),
    })
    data['query_hash'] = fingerprint({'query_hashes': query_hashes, 'domains': list(domains)})
    data['candidate_hash'] = fingerprint({'candidate_hashes': candidate_hashes,
                                          'domains': list(domains)})
    data['source_file_hashes'] = source_file_hashes
    return data


def _load_train_labels_all(root: Path, cfg: dict, domains: Sequence[str]) -> dict:
    out = {}
    for domain in domains:
        path = root / 'labels/train' / f'{domain}.npz'
        if not path.is_file():
            raise FileNotFoundError(f'缺少 Train 标签: {path}（先运行 labels --split train）')
        data = np.load(path, allow_pickle=True)
        rows = queries(domain, 'train', cfg)
        topics = [r['topic'] for r in rows]
        stored = [str(t) for t in data['topics'].tolist()]
        if stored != topics:
            raise ValueError(f'{path}: 标签 topics 顺序与查询表不一致')
        y = np.asarray(data['y'], dtype=np.uint8)
        R = np.asarray(data['R'], dtype=np.int32)
        H = np.asarray(data['H'], dtype=np.int32)
        if y.shape != (len(rows), POOL_SIZE):
            raise ValueError(f'{path}: y 形状错误')
        if not np.array_equal(H, y.sum(axis=1).astype(np.int32)):
            raise ValueError(f'{path}: H 与 y.sum 不一致')
        out[domain] = {'topics': topics, 'y': y, 'R': R, 'H': H}
    return out


def _slice_bundle(data: dict, index: np.ndarray, labels: dict | None = None) -> dict:
    bundle = {
        'features': np.ascontiguousarray(data['features'][index], dtype=np.float32),
        'mask': np.ascontiguousarray(data['mask'][index], dtype=bool),
        'columns': list(data['columns']),
        'context': np.ascontiguousarray(data['context'][index], dtype=np.float32),
        'context_mask': np.ascontiguousarray(data['context_mask'][index], dtype=bool),
        'context_columns': list(data['context_columns']),
        'anchors': np.ascontiguousarray(data['anchors'][index], dtype=np.float32),
        'anchor_sources': np.ascontiguousarray(data['anchors'][index], dtype=np.float32),
        'anchor_mask': np.ascontiguousarray(data['anchor_mask'][index], dtype=bool),
        'history_gate': np.ascontiguousarray(data['history_gate'][index], dtype=np.float32),
        'history_gate_mask': np.ascontiguousarray(data['history_gate_mask'][index], dtype=bool),
        'history_gate_columns': list(data['history_gate_columns']),
        'memory_columns': list(data['memory_columns']),
        'domains': np.asarray([data['domains'][int(i)] for i in index], dtype=str),
        'topics': [data['topics'][int(i)] for i in index],
        'feature_hash': data['feature_hash'],
        'query_hash': data.get('query_hash'),
        'candidate_hash': data.get('candidate_hash'),
    }
    if 'doc_ids' in data:
        bundle['doc_ids'] = data['doc_ids'][index]
    if labels is not None:
        if len(labels['y']) != len(index):
            raise ValueError('labels 长度与外折索引不一致')
        bundle['y'] = np.ascontiguousarray(labels['y'], dtype=np.uint8)
        bundle['R'] = np.ascontiguousarray(labels['R'], dtype=np.int32)
        bundle['H'] = np.ascontiguousarray(labels['H'], dtype=np.int32)
    return bundle


def _labels_for_indices(root: Path, cfg: dict, domains: Sequence[str], data: dict,
                        index: np.ndarray) -> dict:
    """只读取训练所需 A 行的 Train 标签（B 行标签不进入返回对象）。"""
    offset = {}
    acc = 0
    counts = {d: sum(1 for x in data['domains'] if x == d) for d in domains}
    for d in domains:
        offset[d] = acc
        acc += counts[d]
    by_domain: dict[str, dict[int, tuple[np.ndarray, int, int]]] = {}
    for d in domains:
        local_ids = sorted(int(i) - offset[d] for i in index if data['domains'][int(i)] == d)
        if not local_ids:
            by_domain[d] = {}
            continue
        path = root / 'labels/train' / f'{d}.npz'
        if not path.is_file():
            raise FileNotFoundError(f'缺少 Train 标签: {path}')
        npz = np.load(path, allow_pickle=True)
        y = np.asarray(npz['y'], dtype=np.uint8)
        R = np.asarray(npz['R'], dtype=np.int32)
        H = np.asarray(npz['H'], dtype=np.int32)
        if y.shape != (counts[d], POOL_SIZE):
            raise ValueError(f'{path}: y 形状错误')
        by_domain[d] = {local: (y[local], int(R[local]), int(H[local])) for local in local_ids}
    y_list, R_list, H_list = [], [], []
    for global_i in index.tolist():
        d = data['domains'][global_i]
        local = global_i - offset[d]
        row_y, r, h = by_domain[d][local]
        y_list.append(row_y)
        R_list.append(r)
        H_list.append(h)
    return {'y': np.asarray(y_list, dtype=np.uint8),
            'R': np.asarray(R_list, dtype=np.int32),
            'H': np.asarray(H_list, dtype=np.int32)}


def _labels_digest(labels: dict) -> str:
    h = hashlib.sha256()
    for key in ('y', 'R', 'H'):
        if key in labels:
            h.update(np.ascontiguousarray(labels[key]).tobytes())
    return h.hexdigest()


def _select_indices(data: dict, part: str, fold: int | None) -> np.ndarray:
    if part == 'all':
        return np.arange(len(data['topics']), dtype=np.int64)
    if fold is None:
        raise ValueError('part A/B 需要 fold')
    fold_arr = data['fold']
    if part == 'A':
        return np.flatnonzero(fold_arr != fold)
    if part == 'B':
        return np.flatnonzero(fold_arr == fold)
    raise ValueError(f'未知 part: {part}')


# --------------------------------------------------------------------------- 训练/预测适配器

def _resolve_device(cli_device: str | None, root: Path, cfg: dict) -> str:
    if cli_device:
        return cli_device
    gpus = _allocated_gpus(root, cfg)
    if gpus:
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', str(gpus[0]))
    if importlib.util.find_spec('torch') is None:
        return 'cpu'
    try:
        import torch  # type: ignore
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    except Exception:  # noqa: BLE001
        return 'cpu'


def _module_func(module_name: str, func_names: Sequence[str], required: bool = True):
    mod = _import_optional(module_name)
    if mod is not None:
        for name in func_names:
            func = getattr(mod, name, None)
            if callable(func):
                return func
    if required:
        raise RuntimeError(f'缺少子模块函数 {module_name}.{func_names}')
    return None


def _cache_key(path: Path | str) -> str:
    return str(Path(path).resolve())


def _train_setrank(bundle: dict, cfg: dict, method_id: str, seed: int, device: str,
                   save_dir: Path):
    func = _module_func('methods.joint_setrank', ('train_setrank', 'train'))
    available = {
        'bundle': bundle, 'train_bundle': bundle, 'data': bundle,
        'cfg': cfg, 'config': cfg, 'method_id': method_id, 'method': method_id,
        'loss_mode': METHOD_LOSS_MODE.get(method_id, 'ce'),
        'seed': seed, 'device': device, 'save_dir': save_dir, 'output_dir': save_dir,
    }
    model = _call_with_supported(func, available)
    if model is None:
        raise RuntimeError('train_setrank 返回 None')
    _MODEL_CACHE[_cache_key(save_dir)] = model
    return model


def _predict_setrank(model: Any, bundle: dict, method_id: str, device: str,
                     cfg: dict | None = None) -> np.ndarray:
    func = _module_func('methods.joint_setrank', ('predict_setrank', 'predict'))
    out = _call_with_supported(func, {
        'model': model, 'bundle': bundle, 'data': bundle, 'cfg': cfg, 'config': cfg,
        'method_id': method_id, 'method': method_id, 'loss_mode': METHOD_LOSS_MODE.get(method_id, 'ce'),
        'device': device,
    })
    if isinstance(out, dict):
        for key in ('scores', 'predictions', 'logits'):
            if key in out:
                out = out[key]
                break
    arr = np.asarray(out, dtype=np.float32)
    if arr.shape != (len(bundle['topics']), POOL_SIZE):
        raise ValueError(f'predict_setrank 输出形状 {arr.shape} 不符')
    if not np.isfinite(arr).all():
        raise ValueError('predict_setrank 输出含非有限值')
    return arr


def _load_setrank(save_dir: Path, cfg: dict, method_id: str, device: str, root: Path | None = None):
    key = _cache_key(save_dir)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    save_dir = Path(save_dir)
    mod = _import_optional('methods.joint_setrank')
    if mod is not None:
        for name in ('load_setrank', 'load_model', 'load'):
            func = getattr(mod, name, None)
            if callable(func):
                model = _call_with_supported(func, {
                    'save_dir': save_dir, 'model_dir': save_dir, 'path': save_dir,
                    'cfg': cfg, 'config': cfg, 'method_id': method_id, 'method': method_id,
                    'loss_mode': METHOD_LOSS_MODE.get(method_id, 'ce'), 'device': device,
                })
                if model is not None:
                    _MODEL_CACHE[key] = model
                    return model
        checkpoint_loader = getattr(mod, 'load_setrank_checkpoint', None)
        if callable(checkpoint_loader):
            candidates = sorted(save_dir.glob('setrank_*seed*.pt'))
            if not candidates:
                candidates = sorted(save_dir.glob('*.pt'))
            if len(candidates) == 1:
                loaded = checkpoint_loader(candidates[0], map_location='cpu')
                model = loaded[0] if isinstance(loaded, (tuple, list)) else loaded
                _MODEL_CACHE[key] = model
                return model
            if len(candidates) > 1:
                preferred = [p for p in candidates if method_id in p.name]
                chosen = preferred[0] if len(preferred) == 1 else candidates[0]
                loaded = checkpoint_loader(chosen, map_location='cpu')
                model = loaded[0] if isinstance(loaded, (tuple, list)) else loaded
                _MODEL_CACHE[key] = model
                return model
    raise RuntimeError(f'无法加载 SetRank 模型（缺少 methods.joint_setrank 加载函数或同进程缓存）: {save_dir}')


def _train_lgbm(bundle: dict, cfg: dict, seeds: Sequence[int], save_dir: Path):
    func = _module_func('policy.joint_gbm', ('train_lgbm', 'train_lightgbm'))
    available = {
        'bundle': bundle, 'train_bundle': bundle, 'data': bundle,
        'cfg': cfg, 'config': cfg, 'seeds': list(seeds), 'seed_list': list(seeds),
        'save_dir': save_dir, 'output_dir': save_dir,
    }
    models = _call_with_supported(func, available)
    if models is None:
        raise RuntimeError('train_lgbm 返回 None')
    _MODEL_CACHE[_cache_key(save_dir)] = models
    return models


def _predict_lgbm(models: Any, bundle: dict, cfg: dict | None = None, n_seeds: int = 3):
    func = _module_func('policy.joint_gbm', ('predict_lgbm', 'predict_lightgbm'))
    out = _call_with_supported(func, {
        'models': models, 'model_list': models, 'bundle': bundle, 'data': bundle,
        'features': bundle.get('features'), 'cfg': cfg, 'config': cfg,
    })
    if isinstance(out, dict):
        for key in ('scores', 'predictions', 'seed_scores'):
            if key in out:
                out = out[key]
                break
    return _norm_seed_scores(out, len(bundle['topics']), n_seeds, 'predict_lgbm')


def _train_gain_regressor(bundle: dict, cfg: dict, seeds: Sequence[int], device: str,
                          save_dir: Path):
    func = _module_func('policy.joint_gbm',
                        ('train_gain_regressor', 'train_gain', 'train_regressor'))
    available = {
        'bundle': bundle, 'train_bundle': bundle, 'data': bundle,
        'cfg': cfg, 'config': cfg, 'seeds': list(seeds), 'seed_list': list(seeds),
        'device': device, 'save_dir': save_dir, 'output_dir': save_dir,
    }
    models = _call_with_supported(func, available)
    if models is None:
        raise RuntimeError('train_gain_regressor 返回 None')
    _MODEL_CACHE[_cache_key(save_dir)] = models
    return models


def _predict_gain(models: Any, bundle: dict, device: str, cfg: dict | None = None,
                  n_seeds: int = 3):
    func = _module_func('policy.joint_gbm',
                        ('predict_gain', 'predict_gain_regressor', 'predict_regressor'))
    out = _call_with_supported(func, {
        'models': models, 'model_list': models, 'bundle': bundle, 'data': bundle,
        'device': device, 'cfg': cfg, 'config': cfg,
    })
    if isinstance(out, dict):
        for key in ('scores', 'predictions', 'mu', 'seed_scores'):
            if key in out:
                out = out[key]
                break
    return _norm_seed_scores(out, len(bundle['topics']), n_seeds, 'predict_gain')


def _norm_seed_scores(out: Any, n_rows: int, n_seeds: int, label: str) -> list[np.ndarray]:
    if isinstance(out, (list, tuple)):
        arrs = [np.asarray(a, dtype=np.float32) for a in out]
    else:
        arr = np.asarray(out, dtype=np.float32)
        if arr.ndim == 2:
            arrs = [arr]
        elif arr.ndim == 3:
            arrs = [arr[i] for i in range(arr.shape[0])]
        else:
            raise ValueError(f'{label} 输出维度错误: {arr.shape}')
    if len(arrs) != n_seeds:
        raise ValueError(f'{label} 需要 {n_seeds} 个种子分数，收到 {len(arrs)}')
    for a in arrs:
        if a.shape != (n_rows, POOL_SIZE):
            raise ValueError(f'{label} 单种子形状 {a.shape} 不符')
        if not np.isfinite(a).all():
            raise ValueError(f'{label} 含非有限值')
    return arrs


def _fuse_and_swap(setrank_scores: list[np.ndarray], lgbm_scores: list[np.ndarray],
                   mu_scores: list[np.ndarray], cfg: dict, doc_ids: Any = None,
                   n_rows: int = 0, topics: Any = None) -> tuple[np.ndarray, np.ndarray, Any]:
    func = _module_func('policy.joint_gbm', ('fuse_and_swap', 'fuse_and_swap_scores'))
    out = _call_with_supported(func, {
        'setrank_seed_scores': setrank_scores, 'setrank_scores': setrank_scores,
        'lgbm_seed_scores': lgbm_scores, 'lgbm_scores': lgbm_scores,
        'mu_seed_scores': mu_scores, 'mu_scores': mu_scores, 'gain_seed_scores': mu_scores,
        'cfg': cfg, 'config': cfg, 'candidate_doc_ids': doc_ids, 'doc_ids': doc_ids,
        'topics': topics,
    })
    swaps = None
    scores = order = None
    if isinstance(out, dict):
        for key in ('scores', 'final_scores', 'fused', 'fused_scores'):
            if key in out:
                scores = out[key]
                break
        for key in ('order', 'final_order', 'order_final', 'ranking'):
            if key in out:
                order = out[key]
                break
        for key in ('swaps', 'swap_log', 'selected_swaps'):
            if key in out:
                swaps = out[key]
                break
    elif isinstance(out, (tuple, list)):
        if len(out) == 3:
            scores, order, swaps = out
        elif len(out) == 2:
            scores, order = out
        elif len(out) == 1:
            scores = out[0]
        else:
            raise ValueError(f'fuse_and_swap 返回 {len(out)} 项，无法解析')
    else:
        scores = out
    scores_arr = np.asarray(scores, dtype=np.float32)
    if scores_arr.ndim == 3 and scores_arr.shape[0] == 1:
        scores_arr = scores_arr[0]
    if n_rows and scores_arr.shape != (n_rows, POOL_SIZE):
        raise ValueError(f'fuse_and_swap 分数形状错误: {scores_arr.shape}')
    if not np.isfinite(scores_arr).all():
        raise ValueError('fuse_and_swap 分数含非有限值')
    if order is None:
        order_arr = np.argsort(-scores_arr, axis=1, kind='stable')
    else:
        order_arr = np.asarray(order, dtype=np.int64)
        if order_arr.shape != scores_arr.shape:
            raise ValueError(f'fuse_and_swap order 形状错误: {order_arr.shape}')
        for i in range(order_arr.shape[0]):
            row = order_arr[i]
            if row.min() < 0 or row.max() >= POOL_SIZE or len(set(row.tolist())) != POOL_SIZE:
                raise ValueError('fuse_and_swap order 不是 150 篇置换')
    return scores_arr, order_arr, swaps


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _hash_directory(path: Path) -> dict:
    files = []
    if path.is_dir():
        for p in sorted(path.rglob('*')):
            if p.is_file() and not p.name.startswith('.'):
                files.append({'path': p.relative_to(path).as_posix(),
                              'bytes': p.stat().st_size, 'sha256': sha256_file(p)})
    elif path.is_file():
        files.append({'path': path.name, 'bytes': path.stat().st_size, 'sha256': sha256_file(path)})
    return {'path': str(path), 'files': files,
            'digest': fingerprint(files)}


def _file_record(path: Path, root: Path) -> dict:
    return {'path': path.relative_to(root).as_posix(), 'bytes': path.stat().st_size,
            'sha256': sha256_file(path)}


def _save_fold_predictions(path: Path, topics: Sequence[str], domains: Sequence[str],
                           scores: np.ndarray, order: np.ndarray,
                           extra: dict | None = None) -> Path:
    tmp = path.with_name('.' + path.name + '.tmp.npz')
    np.savez(tmp, topics=np.asarray(topics, dtype=str), domains=np.asarray(domains, dtype=str),
             scores=np.asarray(scores, dtype=np.float32),
             order=np.asarray(order, dtype=np.int64))
    os.replace(tmp, path)
    if extra is not None:
        done = path.with_name('done.json')
        record = dict(extra)
        record.update({'schema': 'joint-fold-prediction-v1',
                       'prediction_sha256': sha256_file(path),
                       'rows': int(scores.shape[0]), 'created_utc': utc_now()})
        atomic_json(done, record)
    return path


def _load_fold_predictions(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f'缺少折内预测产物: {path}')
    done_path = path.with_name('done.json')
    if not done_path.is_file():
        raise RuntimeError(f'折内预测缺少 done.json: {path}')
    done = read_json(done_path)
    if done.get('prediction_sha256') != sha256_file(path):
        raise RuntimeError(f'折内预测哈希不符: {path}')
    data = np.load(path, allow_pickle=False)
    return {'topics': [str(t) for t in data['topics'].tolist()],
            'domains': [str(d) for d in data['domains'].tolist()],
            'scores': np.asarray(data['scores'], dtype=np.float32),
            'order': np.asarray(data['order'], dtype=np.int64),
            'done': done}


# --------------------------------------------------------------------------- OOF

def _prompt_embedding_digest(root: Path, cfg: dict) -> str:
    return fingerprint({
        'bge': {'repo': cfg['bge']['repo'], 'revision': cfg['bge']['revision'],
                'query_tokens': cfg['bge']['query_tokens'], 'chunk_tokens': cfg['bge']['chunk_tokens'],
                'overlap': cfg['bge']['chunk_overlap']},
        'lighton': {'repo': cfg['lighton']['repo'], 'revision': cfg['lighton']['revision'],
                    'template': cfg['lighton']['template']},
        'hybrid': cfg['hybrid'],
    })


def _method_reuse_seed42_path(root: Path, fold: int | None) -> Path:
    if fold is None:
        return root / 'models/freeze/ndcg_gain/seed42'
    return root / 'models/oof/ndcg_gain' / f'fold{fold}' / 'seed42'


def _fold_method_step(root: Path, cfg: dict, fold: int, method_id: str,
                      features_data: dict, device: str,
                      cfg_sha: str, code_sha: str | None, base_dir: str) -> dict:
    """训练并预测一个方法的一个外折 B（或在 base_dir 下做全 Train 拟合并预测 B）。

    base_dir = 'oof' 或 'freeze'。仅把 A 标签放进训练 bundle；B bundle 不含标签。
    """
    feature_method = FEATURE_METHOD[method_id]
    part_dir = root / 'models' / base_dir / method_id
    if base_dir == 'oof':
        work_dir = part_dir / f'fold{fold}'
    else:
        work_dir = part_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    if base_dir == 'oof':
        idx_a = _select_indices(features_data, 'A', fold)
        idx_b = _select_indices(features_data, 'B', fold)
    else:
        idx_a = np.arange(len(features_data['topics']), dtype=np.int64)
        idx_b = idx_a
    if len(idx_b) == 0:
        raise RuntimeError(f'{method_id} fold{fold}: B 为空')
    # 只给训练进程 A 的标签（B 行标签不读取、不传入）
    labels_a = _labels_for_indices(root, cfg, features_data['domain_names'],
                                   features_data, idx_a)
    a_bundle = _slice_bundle(features_data, idx_a, labels=labels_a)
    b_bundle = _slice_bundle(features_data, idx_b, labels=None)
    labels_a_digest = _labels_digest(labels_a)
    include_docs = (method_id == 'joint_rerank')
    docs_b = features_data.get('doc_ids')
    docs_b_sel = docs_b[idx_b] if docs_b is not None else None
    pred_path = (work_dir / 'predictions_B.npz') if base_dir == 'oof' else None
    if base_dir == 'freeze':
        pred_path = root / 'models/freeze' / method_id / f'predict_B.npz'

    if method_id != 'joint_rerank':
        seed = 42
        save_dir = work_dir / f'seed{seed}'
        sig_payload = {
            'method_id': method_id, 'feature_method': feature_method, 'seed': seed,
            'feature_hash': features_data['feature_hash'], 'labels_A_digest': labels_a_digest,
            'cfg_sha': cfg_sha, 'code_sha': code_sha, 'base_dir': base_dir,
            'fold': fold, 'part': 'A' if base_dir == 'oof' else 'full_train',
            'embedding': _prompt_embedding_digest(root, cfg),
        }
        signature = fingerprint(sig_payload)
        done_path = work_dir / 'done.json'
        pred_target = pred_path
        if done_path.is_file() and pred_target.is_file():
            done = read_json(done_path)
            model_dir_ok = ((root / str(done.get('save_dir', ''))).is_dir()
                            if done.get('save_dir') else True)
            if (done.get('signature') == signature
                    and done.get('prediction_sha256') == sha256_file(pred_target) and model_dir_ok):
                return {'status': 'skipped', 'signature': signature,
                        'prediction_sha256': done['prediction_sha256'],
                        'model_files': done.get('model_files'),
                        'save_dir': str(save_dir.relative_to(root))}
        model = _train_setrank(a_bundle, cfg, method_id, seed, device, save_dir)
        scores = _predict_setrank(model, b_bundle, method_id, device, cfg)
        order = np.argsort(-scores, axis=1, kind='stable')
        extra = {
            'signature': signature, 'method_id': method_id, 'fold': fold,
            'seed': seed, 'feature_hash': features_data['feature_hash'],
            'labels_A_digest': labels_a_digest, 'save_dir': str(save_dir.relative_to(root)),
            'model_files': _hash_directory(save_dir), 'device': device,
            'status': 'trained', 'loss_mode': METHOD_LOSS_MODE[method_id],
        }
        if base_dir == 'oof':
            _save_fold_predictions(pred_target, b_bundle['topics'], b_bundle['domains'],
                                   scores, order, extra=extra)
            atomic_json(done_path, {**extra, 'prediction_sha256': sha256_file(pred_target),
                                    'schema': 'joint-fold-done-v1', 'created_utc': utc_now()})
        else:
            # 全 Train 重拟合：保存供 Dev 使用的模型记录（不保存 B 标签）
            tmp = pred_target.with_name('.' + pred_target.name + '.tmp.npz')
            np.savez(tmp, topics=np.asarray(b_bundle['topics'], dtype=str),
                     domains=np.asarray(b_bundle['domains'], dtype=str),
                     scores=np.asarray(scores, dtype=np.float32),
                     order=np.asarray(order, dtype=np.int64))
            os.replace(tmp, pred_target)
            atomic_json(done_path, {**extra, 'prediction_sha256': sha256_file(pred_target),
                                    'schema': 'joint-freeze-model-done-v1', 'created_utc': utc_now()})
        return {'status': 'trained', 'signature': signature, 'save_dir': str(save_dir.relative_to(root)),
                'model_files': extra['model_files']}

    # ---------------- joint_rerank：复用上一组 seed42 + 新训 43/44 + LGBM + 收益回归 + 交换
    # 1) seed42 来自 ndcg_gain 同折/同冻结模型
    seed42_dir = _method_reuse_seed42_path(root, fold if base_dir == 'oof' else None)
    reuse_pred_path = (root / 'models/oof/ndcg_gain' / f'fold{fold}' / 'predictions_B.npz'
                       if base_dir == 'oof' else root / 'models/freeze/ndcg_gain/predict_B.npz')
    if not reuse_pred_path.is_file():
        raise RuntimeError(f'joint_rerank 需要复用上一组 seed42，但找不到: {reuse_pred_path}')
    reuse_pred = _load_fold_predictions(reuse_pred_path)
    if reuse_pred['topics'] != b_bundle['topics']:
        raise RuntimeError('joint_rerank 复用的 seed42 预测与当前 B 行不一致')
    seed42_scores = reuse_pred['scores']
    sig_payload = {
        'method_id': 'joint_rerank', 'feature_method': feature_method,
        'seeds': cfg['train']['joint_seeds'],
        'lgbm': cfg['lgbm'], 'gain_regressor': cfg['gain_regressor'], 'fusion': cfg['fusion'],
        'feature_hash': features_data['feature_hash'], 'labels_A_digest': labels_a_digest,
        'cfg_sha': cfg_sha, 'code_sha': code_sha, 'base_dir': base_dir, 'fold': fold,
        'embedding': _prompt_embedding_digest(root, cfg),
        'seed42_reuse': sha256_file(reuse_pred_path),
    }
    signature = fingerprint(sig_payload)
    done_path = work_dir / 'done.json'
    if done_path.is_file() and pred_path.is_file():
        done = read_json(done_path)
        comp_dirs = done.get('component_dirs') or {}
        comp_ok = all((root / str(rel)).exists() for rel in comp_dirs.values()
                      if not str(rel).endswith('ndcg_gain/seed42') and 'ndcg_gain' not in str(rel))
        if (done.get('signature') == signature
                and done.get('prediction_sha256') == sha256_file(pred_path) and comp_ok):
            return {'status': 'skipped', 'signature': signature,
                    'prediction_sha256': done['prediction_sha256'],
                    'swaps': done.get('swaps'), 'save_dir': str(work_dir.relative_to(root))}
    # 2) seeds 43/44（与第 5 组同损失/同特征；method_id='ndcg_gain'）
    extra_seeds = [s for s in cfg['train']['joint_seeds'] if int(s) != 42]
    sr_scores = [seed42_scores]
    model_records = {'setrank_seed42_reused': str(seed42_dir.relative_to(root))}
    for seed in extra_seeds:
        save_dir = work_dir / f'setrank_seed{seed}'
        model = _train_setrank(a_bundle, cfg, 'ndcg_gain', int(seed), device, save_dir)
        sr_scores.append(_predict_setrank(model, b_bundle, 'ndcg_gain', device, cfg))
        model_records[f'setrank_seed{seed}'] = _hash_directory(save_dir)
    # 3) LightGBM LambdaRank 三 seed
    lgbm_dir = work_dir / 'lgbm'
    lgbm_models = _train_lgbm(a_bundle, cfg, cfg['lgbm']['seeds'], lgbm_dir)
    lgbm_scores = _predict_lgbm(lgbm_models, b_bundle, cfg, n_seeds=len(cfg['lgbm']['seeds']))
    model_records['lgbm'] = _hash_directory(lgbm_dir)
    # 4) 收益回归器三 seed
    gain_dir = work_dir / 'gain_regressor'
    gain_models = _train_gain_regressor(a_bundle, cfg, cfg['gain_regressor']['seeds'],
                                        device, gain_dir)
    mu_scores = _predict_gain(gain_models, b_bundle, device, cfg,
                              n_seeds=len(cfg['gain_regressor']['seeds']))
    model_records['gain_regressor'] = _hash_directory(gain_dir)
    # 5) 固定权重融合 + 选择性交换（一次应用）
    fused_scores, final_order, swaps = _fuse_and_swap(
        sr_scores, lgbm_scores, mu_scores, cfg, docs_b_sel,
        n_rows=len(b_bundle['topics']), topics=b_bundle['topics'])
    extra_seed_dirs = {}
    for seed in extra_seeds:
        extra_seed_dirs[f'setrank_seed{seed}'] = str((work_dir / f'setrank_seed{seed}').relative_to(root))
    component_dirs = {
        'setrank_seed42': str(seed42_dir.relative_to(root)),
        **extra_seed_dirs,
        'lgbm': str(lgbm_dir.relative_to(root)),
        'gain_regressor': str(gain_dir.relative_to(root)),
    }
    extra = {
        'signature': signature, 'method_id': method_id, 'fold': fold,
        'feature_hash': features_data['feature_hash'], 'labels_A_digest': labels_a_digest,
        'model_records': model_records, 'component_dirs': component_dirs,
        'swaps': _jsonable(swaps), 'device': device,
        'status': 'trained', 'loss_mode': METHOD_LOSS_MODE[method_id],
        'save_dir': str(work_dir.relative_to(root)),
    }
    if base_dir == 'oof':
        _save_fold_predictions(pred_path, b_bundle['topics'], b_bundle['domains'],
                               fused_scores, final_order, extra=extra)
        # 额外保存三类组件分数哈希/交换日志到 meta
        atomic_json(work_dir / 'swap_log.json', {'swaps': _jsonable(swaps), 'fold': fold})
        done = {**extra, 'prediction_sha256': sha256_file(pred_path),
                'schema': 'joint-fold-done-v1', 'created_utc': utc_now()}
        # model_records 内 dict 可序列化，保留
        atomic_json(done_path, done)
    else:
        tmp = pred_path.with_name('.' + pred_path.name + '.tmp.npz')
        np.savez(tmp, topics=np.asarray(b_bundle['topics'], dtype=str),
                 domains=np.asarray(b_bundle['domains'], dtype=str),
                 scores=np.asarray(fused_scores, dtype=np.float32),
                 order=np.asarray(final_order, dtype=np.int64))
        os.replace(tmp, pred_path)
        atomic_json(work_dir / 'swap_log.json', {'swaps': _jsonable(swaps), 'fold': fold})
        atomic_json(done_path, {**extra, 'prediction_sha256': sha256_file(pred_path),
                                'schema': 'joint-freeze-model-done-v1', 'created_utc': utc_now()})
    return {'status': 'trained', 'signature': signature, 'save_dir': str(work_dir.relative_to(root)),
            'swaps': swaps}


def _merge_oof_method(root: Path, cfg: dict, method_id: str) -> dict:
    folds = load_folds(root)
    n_folds = int(cfg['folds']['n'])
    out_records = {}
    all_topics_seen = set()
    for domain in cfg['domains']:
        rows = queries(domain, 'train', cfg)
        topics = [r['topic'] for r in rows]
        topic_index = {t: i for i, t in enumerate(topics)}
        assignment = fold_assignment(folds, domain)
        expected_fold = np.asarray([assignment[r['conversation']] for r in rows], dtype=np.int32)
        n = len(rows)
        scores = np.full((n, POOL_SIZE), np.nan, dtype=np.float32)
        order = np.full((n, POOL_SIZE), -1, dtype=np.int64)
        fold_arr = np.full(n, -1, dtype=np.int32)
        fold_records = {}
        for f in range(n_folds):
            pred_path = root / 'models/oof' / method_id / f'fold{f}' / 'predictions_B.npz'
            pred = _load_fold_predictions(pred_path)
            topics_f = [t for t, d in zip(pred['topics'], pred['domains']) if d == domain]
            if len(topics_f) == 0:
                continue
            expected_topics = {topics[i] for i in range(n) if expected_fold[i] == f}
            if set(topics_f) != expected_topics:
                raise ValueError(f'{method_id}/{domain}/fold{f}: B 话题集合与外折不一致')
            if len(topics_f) != len(set(topics_f)):
                raise ValueError(f'{method_id}/{domain}/fold{f}: B 存在重复话题')
            positions = np.array([i for i, (t, d) in enumerate(zip(pred['topics'], pred['domains']))
                                  if d == domain], dtype=np.int64)
            for local_pos, topic in zip(positions, topics_f):
                global_i = topic_index[topic]
                if fold_arr[global_i] != -1:
                    raise ValueError(f'{method_id}/{domain}: 话题 {topic} 被多个折重复预测')
                scores[global_i] = pred['scores'][local_pos]
                order[global_i] = pred['order'][local_pos]
                fold_arr[global_i] = f
                all_topics_seen.add((domain, topic))
            fold_records[f] = {
                'path': pred_path.relative_to(root).as_posix(),
                'sha256': sha256_file(pred_path),
                'signature': pred['done'].get('signature'),
                'model_files': pred['done'].get('model_files'),
                'save_dir': pred['done'].get('save_dir'),
                'swaps_present': 'swaps' in pred['done'],
            }
        if (fold_arr < 0).any() or np.isnan(scores).any():
            missing = [topics[i] for i in range(n) if fold_arr[i] < 0][:5]
            raise ValueError(f'{method_id}/{domain}: OOF 覆盖不完整，缺 {missing}')
        if not np.array_equal(fold_arr, expected_fold):
            raise ValueError(f'{method_id}/{domain}: OOF 折分配与外折不一致')
        if (order < 0).any():
            raise ValueError(f'{method_id}/{domain}: order 缺失')
        out_dir = root / 'oof' / method_id
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_path = out_dir / f'{domain}.npz'
        tmp = npz_path.with_name('.' + npz_path.name + '.tmp.npz')
        np.savez(tmp, scores=scores, order=order, topics=np.asarray(topics, dtype=str),
                 fold=fold_arr)
        os.replace(tmp, npz_path)
        cand_meta_path = root / 'shared/train' / domain / 'candidates.meta.json'
        cand_hash = read_json(cand_meta_path).get('candidate_hash') if cand_meta_path.is_file() else None
        meta = {
            'schema': 'joint-oof-method-domain-v1',
            'method_id': method_id, 'domain': domain, 'turns': n, 'pool_size': POOL_SIZE,
            'query_hash': fingerprint([[r['split'], r['domain'], r['conversation'], r['turn']] for r in rows]),
            'candidate_hash': cand_hash,
            'folds_hash': folds.get('hash'),
            'fold_coverage': {str(f): int((fold_arr == f).sum()) for f in range(n_folds)},
            'fold_records': fold_records,
            'npz_sha256': sha256_file(npz_path),
            'config_sha': _cfg_sha(cfg),
            'git_sha': git_sha(),
            'created_utc': utc_now(),
        }
        atomic_json(out_dir / f'{domain}.meta.json', meta)
        out_records[domain] = {'turns': n, 'sha256': sha256_file(npz_path)}
    return {'method_id': method_id, 'domains': out_records,
            'turns_total': sum(v['turns'] for v in out_records.values())}


def stage_oof(root: Path, cfg: dict, domains: Sequence[str], cfg_path: Path | str | None = None,
              dry_run: bool = False, device: str | None = None) -> dict:
    enforce_offline_env()
    if list(domains) != list(cfg['domains']):
        raise ValueError('OOF 必须覆盖配置中的全部领域')
    if dry_run:
        print('[dry-run] oof:  folds=', cfg['folds']['n'], '方法', list(METHOD_IDS))
        return {'dry_run': True}
    folds_path = root / 'folds/folds.json'
    if not folds_path.is_file():
        raise RuntimeError('缺少 folds/folds.json，先运行 folds')
    validate_folds(load_folds(root), cfg)
    expected_total = int(cfg['expected']['train_turns'])
    device_resolved = _resolve_device(device, root, cfg)
    cfg_sha = _cfg_sha(cfg, cfg_path)
    code_sha = git_sha()
    results = {}
    for fold in range(int(cfg['folds']['n'])):
        results[f'fold{fold}'] = {}
        for method_id in METHOD_IDS:
            feature_method = FEATURE_METHOD[method_id]
            features_data = _full_feature_dataset(
                root, cfg, 'train', domains, feature_method, fold,
                include_doc_ids=(method_id == 'joint_rerank'))
            _t0 = time.perf_counter()
            step = _fold_method_step(root, cfg, fold, method_id, features_data,
                                     device_resolved, cfg_sha, code_sha, 'oof')
            _secs = time.perf_counter() - _t0
            step['seconds'] = _secs
            results[f'fold{fold}'][method_id] = step
            _append_ledger(root, {
                'schema': SCHEMA, 'stage': 'oof', 'status': 'ok', 'method_id': method_id,
                'fold': fold, 'device': device_resolved,
                'seconds': _secs, 'note': step.get('status'),
            })
    merged = {}
    for method_id in METHOD_IDS:
        merged[method_id] = _merge_oof_method(root, cfg, method_id)
        if merged[method_id]['turns_total'] != expected_total:
            raise AssertionError(f'{method_id}: 合并 OOF 覆盖 {merged[method_id]["turns_total"]} != {expected_total}')
    return {'folds': results, 'merged': merged}


# --------------------------------------------------------------------------- 选型

def _compute_oof_metrics(root: Path, cfg: dict) -> dict:
    from evaluation.joint_eval import evaluate_orders  # 局部导入，避免 Dev 阶段误调用
    try:
        import pytrec_eval  # noqa: F401
        use_pytrec = True
    except Exception:  # noqa: BLE001
        use_pytrec = False
    res = evaluate_orders(root, 'train', cfg, METHOD_IDS, use_pytrec=use_pytrec)
    out = {}
    for method_id in METHOD_IDS:
        rec = res['methods'][method_id]
        flat = dict(rec['metrics'])
        out[method_id] = {
            **flat,
            'macro': flat,
            'per_domain': rec['per_domain'],
            'groups': rec['groups'],
            'coverage_decomposition': rec['coverage_decomposition'],
        }
    return {'schema': 'joint-oof-selection-v1', 'metric_source': 'pytrec_eval' if use_pytrec else 'pure-python',
            'metrics': out}


def _ensure_selection(root: Path, cfg: dict) -> dict:
    sel_path = root / 'oof/selection.json'
    if sel_path.is_file():
        sel = read_json(sel_path)
        if sel.get('schema') == 'joint-oof-selection-v1' and sel.get('recommended') in METHOD_IDS:
            return sel
    metrics = _compute_oof_metrics(root, cfg)
    scored = []
    for method_id in METHOD_IDS:
        m = metrics['metrics'][method_id]
        scored.append({
            'method_id': method_id, 'ndcg10': float(m['ndcg10']),
            'recall100': float(m['recall100']), 'mrr100': float(m['mrr100']),
            'cost_rank': COST_RANK[method_id], 'table_order': METHOD_ORDER[method_id],
        })
    scored_sorted = sorted(scored, key=lambda r: (-r['ndcg10'], r['cost_rank'], r['table_order']))
    exact_top = [r for r in scored_sorted if r['ndcg10'] == scored_sorted[0]['ndcg10']]
    selection = {
        'schema': 'joint-oof-selection-v1',
        'created_utc': utc_now(),
        'split': 'train',
        'used_labels': 'Train OOF only; 合并逐轮结果后按 11 域等权宏平均',
        'rule': '按合并 OOF 主指标 nDCG@10 降序；精确并列先外部请求数（本地均为0），再推理成本低者，再表中靠前者',
        'external_requests': {m: 0 for m in METHOD_IDS},
        'cost_rank': COST_RANK,
        'metric_source': metrics['metric_source'],
        'metrics': metrics['metrics'],
        'ranking': scored_sorted,
        'exact_top_ties': [r['method_id'] for r in exact_top],
        'recommended': scored_sorted[0]['method_id'],
        'recommended_name': METHOD_NAMES_ZH[scored_sorted[0]['method_id']],
        'note': '此选择使用 Train OOF；最高 OOF 不代表无偏盲测成绩；完整联合重排为预先指定主要研究对照。',
    }
    atomic_json(sel_path, selection)
    return selection


# --------------------------------------------------------------------------- 冻结与重拟合

def _feature_artifacts_digest(root: Path, cfg: dict, split: str) -> dict:
    records = {}
    for domain in cfg['domains']:
        base = root / 'shared' / split / domain
        rec = {}
        for name in ('candidates.jsonl', 'candidates.meta.json',
                     'base_features.npz', 'base_features.meta.json',
                     'context.npz', 'context.meta.json',
                     'features_lighton.npz', 'features_lighton.meta.json',
                     'history_features.npz', 'history_features.meta.json',
                     'history_gate.npz', 'history_gate.meta.json',
                     'prior_full_train_loo.npz', 'prior_full_train_loo.meta.json',
                     *[f'prior_fold{f}.npz' for f in range(int(cfg['folds']['n']))],
                     *[f'prior_fold{f}.meta.json' for f in range(int(cfg['folds']['n']))]):
            p = base / name
            if p.is_file():
                rec[name] = {'bytes': p.stat().st_size, 'sha256': sha256_file(p)}
        records[domain] = rec
    return {'files': records, 'digest': fingerprint(records)}


def _check_frozen(root: Path, cfg: dict, cfg_path: Path | str | None = None) -> dict:
    frozen_path = root / 'freeze/frozen.json'
    if not frozen_path.is_file():
        raise RuntimeError('尚未冻结：freeze/frozen.json 缺失，禁止生成 Dev 预测')
    sidecar = root / 'freeze/frozen.sha256'
    if not sidecar.is_file():
        raise RuntimeError('缺少 freeze/frozen.sha256，无法核验冻结清单')
    want = sidecar.read_text(encoding='utf-8').strip()
    if sha256_file(frozen_path) != want:
        raise RuntimeError('frozen.json 哈希与冻结记录不符（冻结清单被修改）')
    frozen = read_json(frozen_path)
    if frozen.get('schema') != 'joint-frozen-v1':
        raise RuntimeError('frozen.json schema 错误')
    if frozen.get('config_sha') != _cfg_sha(cfg, cfg_path):
        raise RuntimeError('冻结后配置发生变化：config_sha 不一致，拒绝继续')
    if frozen.get('git_sha') != git_sha():
        raise RuntimeError('冻结后代码发生变化：git_sha 不一致，拒绝继续')
    if frozen.get('recommended_method') not in METHOD_IDS:
        raise RuntimeError('冻结清单缺少有效推荐方法')
    return frozen


def stage_freeze(root: Path, cfg: dict, domains: Sequence[str], cfg_path: Path | str | None = None,
                 dry_run: bool = False, device: str | None = None) -> dict:
    enforce_offline_env()
    if list(domains) != list(cfg['domains']):
        raise ValueError('冻结要求全部领域')
    if dry_run and not (root / 'freeze/frozen.json').is_file():
        print('[dry-run] freeze: 写 freeze/frozen.json（只读）并全 Train 重拟合')
        return {'dry_run': True}
    folds = load_folds(root)
    validate_folds(folds, cfg)
    selection = None
    if (root / 'oof/selection.json').is_file():
        selection = read_json(root / 'oof/selection.json')
    frozen_path = root / 'freeze/frozen.json'
    if frozen_path.is_file():
        frozen = _check_frozen(root, cfg, cfg_path)
    else:
        if dry_run:
            print('[dry-run] freeze: 写 freeze/frozen.json（只读）并全 Train 重拟合')
            return {'dry_run': True}
        # 校验六组 OOF 完整
        for method_id in METHOD_IDS:
            total = 0
            for domain in domains:
                p = root / 'oof' / method_id / f'{domain}.npz'
                if not p.is_file():
                    raise RuntimeError(f'OOF 不完整，缺少 {p}')
                data = np.load(p, allow_pickle=False)
                if data['scores'].shape != (len(queries(domain, 'train', cfg)), POOL_SIZE):
                    raise RuntimeError(f'OOF 形状错误: {p}')
                total += int(data['scores'].shape[0])
            if total != int(cfg['expected']['train_turns']):
                raise RuntimeError(f'{method_id}: OOF 覆盖 {total} != {cfg["expected"]["train_turns"]}')
        selection = _ensure_selection(root, cfg)
        whitelists = {}
        for method_id in METHOD_IDS:
            feature_method = FEATURE_METHOD[method_id]
            cols = _allowed_columns(root, method_id, cfg)
            whitelists[method_id] = {
                'columns': list(cols),
                'sha256': fingerprint(list(cols)),
                'feature_source_method': feature_method,
            }
        label_records = {}
        for domain in domains:
            p = root / 'labels/train' / f'{domain}.npz'
            if not p.is_file():
                raise RuntimeError(f'缺少 Train 标签: {p}')
            label_records[domain] = {'bytes': p.stat().st_size, 'sha256': sha256_file(p)}
        oof_records = {}
        for method_id in METHOD_IDS:
            oof_records[method_id] = {}
            for domain in domains:
                p = root / 'oof' / method_id / f'{domain}.npz'
                oof_records[method_id][domain] = {
                    'bytes': p.stat().st_size, 'sha256': sha256_file(p)}
        assets_path = root / 'assets/assets.json'
        manifest_path = root / 'manifest.json'
        feature_artifacts = _feature_artifacts_digest(root, cfg, 'train')
        cfg_methods = {}
        for entry in cfg['methods']:
            mid = entry['id']
            seeds = [int(s) for s in (entry.get('seeds') or [entry.get('seed', 42)])]
            cfg_methods[mid] = {
                'name': entry['name'], 'id': mid, 'seeds': seeds,
                'modules': list(entry.get('modules', [])),
                'loss_mode': METHOD_LOSS_MODE[mid],
                'feature_whitelist': whitelists[mid]['columns'],
                'feature_whitelist_sha256': whitelists[mid]['sha256'],
                'feature_source_method': whitelists[mid]['feature_source_method'],
                'train': cfg['train'] if mid != 'joint_rerank' else {
                    **cfg['train'], 'joint_seeds': cfg['train']['joint_seeds']},
            }
        frozen = {
            'schema': 'joint-frozen-v1',
            'created_utc': utc_now(),
            'root': str(root),
            'git_sha': git_sha(),
            'config_sha': _cfg_sha(cfg, cfg_path),
            'data_revision': cfg.get('data_revision'),
            'local_only': True,
            'recommended_method': selection['recommended'],
            'recommended_name': selection.get('recommended_name'),
            'selection': {
                'path': 'oof/selection.json',
                'sha256': sha256_file(root / 'oof/selection.json'),
                'rule': selection.get('rule'),
                'used_labels': selection.get('used_labels'),
            },
            'methods': cfg_methods,
            'method_table': cfg['methods'],
            'weights': {
                'setrank_weight': cfg['fusion']['setrank_weight'],
                'lgbm_weight': cfg['fusion']['lgbm_weight'],
                'max_swaps': cfg['fusion']['max_swaps'],
                'swap_discount_top_k': cfg['fusion']['swap_discount_top_k'],
                'swap_required_seed_agreement': cfg['fusion']['swap_required_seed_agreement'],
            },
            'models': {
                'bge': {'repo': cfg['bge']['repo'], 'revision': cfg['bge']['revision'],
                        'dir': cfg['bge']['dir'], 'query_tokens': cfg['bge']['query_tokens'],
                        'chunk_tokens': cfg['bge']['chunk_tokens'],
                        'chunk_overlap': cfg['bge']['chunk_overlap']},
                'lighton': {'repo': cfg['lighton']['repo'], 'revision': cfg['lighton']['revision'],
                            'dir': cfg['lighton']['dir'], 'template': cfg['lighton']['template'],
                            'max_input_tokens': cfg['lighton']['max_input_tokens']},
            },
            'local_protocol': {
                'local_inference_only': True,
                'commercial_api': False,
                'commercial_assets_reused': False,
                'cloud_vectors_scores_features': False,
                'offline_env': {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'},
                'forbidden': ['commercial_api', 'online_embedding', 'online_rerank',
                              'remote_inference', 'cloud_cache'],
            },
            'train_fit_scope': {
                'split': 'train',
                'turns': int(cfg['expected']['train_turns']),
                'conversations': int(cfg['expected']['train_conversations']),
                'folds_hash': folds.get('hash'),
                'conversation_sets': {
                    d: {str(f): list(folds['folds'][f]['conversations'][d])
                        for f in range(int(folds['n_folds']))}
                    for d in domains},
                'label_digest': fingerprint(label_records),
                'label_files': label_records,
                'dev_prior_source': 'complete Train counts only; no Dev labels',
            },
            'feature_artifacts': feature_artifacts,
            'oof_hashes': oof_records,
            'assets_sha256': sha256_file(assets_path) if assets_path.is_file() else None,
            'manifest_sha256': sha256_file(manifest_path) if manifest_path.is_file() else None,
            'candidate': cfg['candidate'],
            'folds': cfg['folds'],
            'prior': cfg['prior'],
            'dynamic_anchor': cfg.get('dynamic_anchor', {}),
            'history': cfg.get('history', {}),
            'lgbm': cfg['lgbm'],
            'gain_regressor': cfg['gain_regressor'],
            'fusion': cfg['fusion'],
        }
        atomic_json(frozen_path, frozen)
        frozen_sha = sha256_file(frozen_path)
        (root / 'freeze/frozen.sha256').write_text(frozen_sha + '\n', encoding='utf-8')
        os.chmod(frozen_path, 0o444)
        os.chmod(root / 'freeze/frozen.sha256', 0o444)
    # 冻结后重拟合（若已完整则校验后跳过）
    refit = _refit_full(root, cfg, domains, cfg_path, dry_run, device)
    return {'frozen_sha256': sha256_file(frozen_path),
            'recommended_method': frozen['recommended_method'], 'refit': refit}


def _refit_full(root: Path, cfg: dict, domains: Sequence[str], cfg_path: Path | str | None,
                dry_run: bool, device: str | None) -> dict:
    if dry_run:
        print('[dry-run] refit: 全 Train 拟合六组模型并保存 models/freeze')
        return {'dry_run': True}
    device_resolved = _resolve_device(device, root, cfg)
    cfg_sha = _cfg_sha(cfg, cfg_path)
    code_sha = git_sha()
    model_records = {}
    for method_id in METHOD_IDS:
        feature_method = FEATURE_METHOD[method_id]
        data = _full_feature_dataset(
            root, cfg, 'train', domains, feature_method, None,
            include_doc_ids=(method_id == 'joint_rerank'))
        _t0 = time.perf_counter()
        step = _fold_method_step(root, cfg, -1, method_id, data,
                                 device_resolved, cfg_sha, code_sha, 'freeze')
        _secs = time.perf_counter() - _t0
        work_dir = root / 'models/freeze' / method_id
        done_path = work_dir / 'done.json'
        if not done_path.is_file():
            raise RuntimeError(f'重拟合缺少完成记录: {done_path}')
        done = read_json(done_path)
        rec = {
            'status': step.get('status'), 'save_dir': done.get('save_dir'),
            'save_dir_abs': str((root / done.get('save_dir', '')).resolve()) if done.get('save_dir') else None,
            'model_files': done.get('model_files'),
            'model_records': done.get('model_records'),
            'prediction_sha256': done.get('prediction_sha256'),
            'signature': done.get('signature'),
        }
        if method_id == 'joint_rerank':
            rec['component_dirs'] = done.get('component_dirs') or {
                'setrank_seed42': str(_method_reuse_seed42_path(root, None).relative_to(root)),
                'setrank_seed43': str((work_dir / 'setrank_seed43').relative_to(root)),
                'setrank_seed44': str((work_dir / 'setrank_seed44').relative_to(root)),
                'lgbm': str((work_dir / 'lgbm').relative_to(root)),
                'gain_regressor': str((work_dir / 'gain_regressor').relative_to(root)),
            }
            rec['seed42_reuse_model_dir'] = str(_method_reuse_seed42_path(root, None).relative_to(root))
        model_records[method_id] = rec
        _append_ledger(root, {
            'schema': SCHEMA, 'stage': 'refit', 'status': 'ok', 'method_id': method_id,
            'device': device_resolved, 'note': step.get('status'), 'seconds': _secs,
        })
    refit = {
        'schema': 'joint-freeze-refit-v1',
        'completed_utc': utc_now(),
        'config_sha': cfg_sha,
        'git_sha': code_sha,
        'train_turns': int(cfg['expected']['train_turns']),
        'models': model_records,
        'note': '冻结后使用全部 Train 重拟合；方法1-5 seed42，方法6种子42/43/44且种子42复用第5组模型。',
    }
    atomic_json(root / 'freeze/refit.json', refit)
    return refit


def _load_frozen_model(root: Path, cfg: dict, method_id: str, device: str, kind: str = 'setrank'):
    refit_path = root / 'freeze/refit.json'
    if not refit_path.is_file():
        raise RuntimeError('缺少 freeze/refit.json，先完成 freeze 重拟合')
    refit = read_json(refit_path)
    rec = refit.get('models', {}).get(method_id)
    if not rec:
        raise RuntimeError(f'refit.json 缺少方法 {method_id} 的模型记录')
    if kind == 'setrank':
        save_dir = Path(rec['save_dir_abs']) if rec.get('save_dir_abs') else root / rec['save_dir']
        return _load_setrank(save_dir, cfg, FEATURE_METHOD[method_id], device, root=root)
    comp = rec.get('component_dirs', {})
    if kind == 'lgbm':
        save_dir = root / comp['lgbm']
        key = _cache_key(save_dir)
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        func = _module_func('policy.joint_gbm',
                            ('load_lgbm_models', 'load_lgbm', 'load_lightgbm'), required=False)
        if func is None:
            raise RuntimeError('缺少 policy.joint_gbm.load_lgbm_models，无法加载冻结 LightGBM')
        models = _call_with_supported(func, {
            'save_dir': save_dir, 'model_dir': save_dir, 'path': save_dir,
            'cfg': cfg, 'config': cfg, 'seeds': list(cfg['lgbm']['seeds']),
            'method_id': 'joint_rerank',
        })
        _MODEL_CACHE[key] = models
        return models
    if kind == 'gain':
        save_dir = root / comp['gain_regressor']
        key = _cache_key(save_dir)
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        mod = _import_optional('policy.joint_gbm')
        func = getattr(mod, 'load_gain_regressor', None) if mod is not None else None
        if callable(func):
            # 子模块接口 load_gain_regressor(path) 单文件加载；或目录级加载。
            seeds = [int(s) for s in cfg['gain_regressor']['seeds']]
            files = []
            for seed in seeds:
                matches = sorted(save_dir.glob(f'gain_regressor_*seed{seed}.pt'))
                if len(matches) != 1:
                    raise FileNotFoundError(f'{save_dir}: 缺少或重复 seed{seed} 收益回归器文件: {matches}')
                files.append(matches[0])
            try:
                loaded = [func(p) for p in files]
                models = [x[0] if isinstance(x, (tuple, list)) else x for x in loaded]
            except TypeError:
                models = _call_with_supported(func, {
                    'save_dir': save_dir, 'model_dir': save_dir, 'path': save_dir,
                    'cfg': cfg, 'config': cfg, 'device': device, 'seeds': seeds,
                })
            _MODEL_CACHE[key] = models
            return models
        raise RuntimeError('缺少 policy.joint_gbm.load_gain_regressor，无法加载收益回归器')
    raise ValueError(f'未知模型类型 {kind}')


# --------------------------------------------------------------------------- Dev 预测与封印

def _domain_artifact_ready(root: Path, split: str, domain: str) -> dict:
    base = root / 'shared' / split / domain
    return {
        'bge_rankings': (base / 'bge_rankings.json').is_file(),
        'candidates': (base / 'candidates.jsonl').is_file() and (base / 'base_features.npz').is_file(),
        'lighton': (base / 'features_lighton.npz').is_file(),
        'history': (base / 'history_features.npz').is_file() and (base / 'history_gate.npz').is_file(),
    }


def _ensure_dev_shared(root: Path, cfg: dict, domains: Sequence[str], dry_run: bool,
                       cfg_path: Path | str | None = None) -> dict:
    status = {d: _domain_artifact_ready(root, 'dev', d) for d in domains}
    if dry_run:
        print('[dry-run] dev shared status:', status)
        return {'dry_run': True, 'status': status}
    if not all(v['bge_rankings'] for v in status.values()):
        stage_bge_search(root, cfg, 'dev', domains)
    if not all(v['candidates'] for v in status.values()):
        stage_hybrid(root, cfg, 'dev', domains)
    if not all(v['lighton'] for v in status.values()):
        stage_lighton(root, cfg, 'dev', domains, cfg_path=cfg_path)
    st2 = {d: _domain_artifact_ready(root, 'dev', d) for d in domains}
    dev_prior_exists = all((root / 'shared/dev' / d / 'prior_dev.npz').is_file() for d in domains)
    if not all(v['history'] for v in st2.values()) or not dev_prior_exists:
        stage_features(root, cfg, 'dev', domains)
    return {'status': {d: _domain_artifact_ready(root, 'dev', d) for d in domains}}


def _write_domain_predictions(root: Path, cfg: dict, method_id: str, domain: str,
                              topics: Sequence[str], scores: np.ndarray, order: np.ndarray,
                              docs_map: dict[str, list[str]], extra_meta: dict | None = None) -> tuple[Path, Path]:
    out_dir = root / 'predictions' / method_id
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f'{domain}.npz'
    tmp = npz_path.with_name('.' + npz_path.name + '.tmp.npz')
    np.savez(tmp, scores=np.asarray(scores, dtype=np.float32),
             order=np.asarray(order, dtype=np.int64),
             topics=np.asarray(topics, dtype=str))
    os.replace(tmp, npz_path)
    # TREC：前 100 篇，101-rank 严格降序
    lines = []
    for i, topic in enumerate(topics):
        pool = docs_map[topic]
        for rank, idx in enumerate(order[i, :100].tolist(), 1):
            lines.append(f'{topic} Q0 {pool[int(idx)]} {rank} {101 - rank} {method_id}')
    trec_path = out_dir / f'{domain}.trec'
    tmp_t = trec_path.with_name('.' + trec_path.name + '.tmp')
    tmp_t.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    os.replace(tmp_t, trec_path)
    meta = {
        'schema': 'joint-dev-predictions-meta-v1',
        'method_id': method_id, 'domain': domain, 'split': 'dev',
        'turns': len(topics), 'pool_size': POOL_SIZE,
        'top100_records': len(lines),
        'npz_sha256': sha256_file(npz_path), 'trec_sha256': sha256_file(trec_path),
        'created_utc': utc_now(),
    }
    if extra_meta:
        meta.update(extra_meta)
    atomic_json(out_dir / f'{domain}.meta.json', meta)
    return npz_path, trec_path


def _validate_trec_file(path: Path, expected_topics: Sequence[str], depth: int = 100) -> int:
    lines = [l for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]
    seen: dict[str, set[str]] = {}
    ranks: dict[str, int] = {}
    for line in lines:
        parts = line.split()
        if len(parts) != 6:
            raise ValueError(f'{path}: TREC 行字段数错误')
        topic, _, doc, r, sc, tag = parts
        ri = int(r)
        if float(sc) != float(101 - ri):
            raise ValueError(f'{path}: score 必须为 101-rank')
        if ranks.get(topic, 0) + 1 != ri:
            raise ValueError(f'{path}: {topic} rank 不连续')
        ranks[topic] = ri
        seen.setdefault(topic, set())
        if doc in seen[topic]:
            raise ValueError(f'{path}: {topic} 文档重复')
        seen[topic].add(doc)
    if set(ranks) != set(expected_topics):
        raise ValueError(f'{path}: topic 不匹配')
    for topic, r in ranks.items():
        if r != depth:
            raise ValueError(f'{path}: {topic} 数量 {r} != {depth}')
    return len(lines)


def seal_predictions(root: Path, cfg: dict, domains: Sequence[str]) -> dict:
    seal_path = root / 'predictions/sealed.json'
    from evaluation.joint_eval import verify_seal
    if seal_path.is_file():
        return verify_seal(root, require=True)
    files: dict[str, dict] = {}
    counts = {'by_method': {}, 'total_rows': 0, 'total_trec_records': 0}
    for method_id in METHOD_IDS:
        files[method_id] = {}
        method_rows = method_records = 0
        for domain in domains:
            rows = queries(domain, 'dev', cfg)
            topics = [r['topic'] for r in rows]
            npz_path = root / 'predictions' / method_id / f'{domain}.npz'
            trec_path = root / 'predictions' / method_id / f'{domain}.trec'
            if not npz_path.is_file() or not trec_path.is_file():
                raise RuntimeError(f'Dev 预测缺失: {method_id}/{domain}')
            data = np.load(npz_path, allow_pickle=False)
            scores = np.asarray(data['scores'])
            order = np.asarray(data['order'])
            if scores.shape != (len(topics), POOL_SIZE):
                raise ValueError(f'{npz_path}: scores 形状错误 {scores.shape}')
            if order.shape != scores.shape:
                raise ValueError(f'{npz_path}: order 形状错误')
            if not np.isfinite(scores).all():
                raise ValueError(f'{npz_path}: 非有限分数')
            rec_count = _validate_trec_file(trec_path, topics, 100)
            if rec_count != len(topics) * 100:
                raise ValueError(f'{trec_path}: 记录数错误')
            method_rows += scores.shape[0]
            method_records += rec_count
            files[method_id][f'{domain}.npz'] = _file_record(npz_path, root)
            files[method_id][f'{domain}.trec'] = _file_record(trec_path, root)
        expected_dev = int(cfg['expected']['dev_turns'])
        if method_rows != expected_dev:
            raise AssertionError(f'{method_id}: Dev 行数 {method_rows} != {expected_dev}')
        if method_records != expected_dev * 100:
            raise AssertionError(f'{method_id}: TREC 记录 {method_records} != {expected_dev * 100}')
        counts['by_method'][method_id] = {'turns': method_rows,
                                          'candidate_rows': method_rows * POOL_SIZE,
                                          'trec_records': method_records}
        counts['total_rows'] += method_rows * POOL_SIZE
        counts['total_trec_records'] += method_records
    seal = {
        'schema': 'joint-sealed-predictions-v1',
        'created_utc': utc_now(),
        'methods': list(METHOD_IDS),
        'files': files,
        'counts': counts,
        'expected': {
            'dev_turns_per_method': int(cfg['expected']['dev_turns']),
            'rows_per_method': int(cfg['expected']['dev_turns']),
            'pool_size': POOL_SIZE,
            'trec_records_per_method': int(cfg['expected']['dev_turns']) * 100,
            'trec_records_total': len(METHOD_IDS) * int(cfg['expected']['dev_turns']) * 100,
        },
        'frozen_sha256': sha256_file(root / 'freeze/frozen.json'),
        'config_sha': _cfg_sha(cfg),
        'git_sha': git_sha(),
        'note': '六组 Dev 预测全部完成并封印；此后才允许打开 Dev qrels 评测。',
    }
    if counts['total_trec_records'] != int(cfg['expected']['dev_turns']) * 100 * len(METHOD_IDS):
        raise AssertionError('Dev TREC 总记录数不符')
    atomic_json(seal_path, seal)
    os.chmod(seal_path, 0o444)
    return seal


def stage_dev(root: Path, cfg: dict, domains: Sequence[str], cfg_path: Path | str | None = None,
              dry_run: bool = False, device: str | None = None) -> dict:
    enforce_offline_env()
    if list(domains) != list(cfg['domains']):
        raise ValueError('Dev 必须覆盖全部配置领域')
    if dry_run:
        print('[dry-run] dev: 共享 Dev 检索/特征 → 六组冻结模型预测 → TREC 100 → 封印')
        return {'dry_run': True}
    frozen = _check_frozen(root, cfg, cfg_path)
    if (root / 'predictions/sealed.json').is_file():
        from evaluation.joint_eval import verify_seal
        verify_seal(root, require=True)
        return {'skipped': True, 'sealed': True}
    _ensure_dev_shared(root, cfg, domains, dry_run=False, cfg_path=cfg_path)
    refit_path = root / 'freeze/refit.json'
    if not refit_path.is_file():
        raise RuntimeError('缺少 freeze/refit.json：先运行 freeze 重拟合')
    device_resolved = _resolve_device(device, root, cfg)
    cfg_sha = _cfg_sha(cfg, cfg_path)
    # 预先按域准备候选文档映射
    docs_maps = {}
    dev_rows = {}
    for domain in domains:
        rows = queries(domain, 'dev', cfg)
        topics = [r['topic'] for r in rows]
        dev_rows[domain] = rows
        docs_maps[domain] = _read_candidate_docs_inline(root, 'dev', domain, topics)
    saved = {}
    predictions_scores: dict[str, dict[str, np.ndarray]] = {}
    for method_id in METHOD_IDS:
        feature_method = FEATURE_METHOD[method_id]
        include_docs = (method_id == 'joint_rerank')
        data = _full_feature_dataset(root, cfg, 'dev', domains, feature_method, None,
                                     include_doc_ids=include_docs)
        # 全部 Dev 行无标签 bundle
        bundle = _slice_bundle(data, np.arange(len(data['topics']), dtype=np.int64), labels=None)
        if method_id == 'joint_rerank':
            seed42_scores = []
            for domain in domains:
                p = root / 'predictions/ndcg_gain' / f'{domain}.npz'
                if not p.is_file():
                    raise RuntimeError(f'joint_rerank 需要复用第 5 组 seed42，缺少 {p}')
                arr = np.asarray(np.load(p, allow_pickle=False)['scores'], dtype=np.float32)
                seed42_scores.append(arr)
            sr_scores = [np.concatenate(seed42_scores, axis=0)]
            rec = read_json(refit_path)['models']['joint_rerank']
            comp = rec.get('component_dirs', {})
            for seed in [s for s in cfg['train']['joint_seeds'] if int(s) != 42]:
                save_dir = root / comp.get(f'setrank_seed{seed}', f'models/freeze/joint_rerank/setrank_seed{seed}')
                model = _load_setrank(save_dir, cfg, 'ndcg_gain', device_resolved, root=root)
                sr_scores.append(_predict_setrank(model, bundle, 'ndcg_gain', device_resolved))
            lgbm_models = _load_frozen_model(root, cfg, 'joint_rerank', device_resolved, kind='lgbm')
            lgbm_scores = _predict_lgbm(lgbm_models, bundle, cfg, n_seeds=len(cfg['lgbm']['seeds']))
            gain_models = _load_frozen_model(root, cfg, 'joint_rerank', device_resolved, kind='gain')
            mu_scores = _predict_gain(gain_models, bundle, device_resolved, cfg,
                                      n_seeds=len(cfg['gain_regressor']['seeds']))
            scores, order, swaps = _fuse_and_swap(
                sr_scores, lgbm_scores, mu_scores, cfg,
                data.get('doc_ids'), n_rows=len(bundle['topics']), topics=bundle['topics'])
            extra = {'swaps': _jsonable(swaps),
                     'frozen_sha256': sha256_file(root / 'freeze/frozen.json'),
                     'seed42_reused_from': 'predictions/ndcg_gain'}
        else:
            model = _load_frozen_model(root, cfg, method_id, device_resolved, kind='setrank')
            scores = _predict_setrank(model, bundle, method_id, device_resolved)
            order = np.argsort(-scores, axis=1, kind='stable')
            extra = {'frozen_sha256': sha256_file(root / 'freeze/frozen.json')}
        predictions_scores[method_id] = {}
        offset = 0
        _dev_t0 = time.perf_counter()
        for domain in domains:
            topics = [r['topic'] for r in dev_rows[domain]]
            n = len(topics)
            chunk_scores = scores[offset:offset + n]
            chunk_order = order[offset:offset + n]
            if chunk_scores.shape != (n, POOL_SIZE):
                raise AssertionError(f'{method_id}/{domain}: 预测切片形状错误')
            npz_p, trec_p = _write_domain_predictions(
                root, cfg, method_id, domain, topics, chunk_scores, chunk_order,
                docs_maps[domain], extra_meta=extra)
            predictions_scores[method_id][domain] = chunk_scores
            saved[f'{method_id}/{domain}'] = {
                'npz': npz_p.relative_to(root).as_posix(),
                'trec': trec_p.relative_to(root).as_posix(),
            }
            offset += n
        if offset != len(data['topics']):
            raise AssertionError('Dev 预测行数与查询不一致')
        _append_ledger(root, {
            'schema': SCHEMA, 'stage': 'dev-predict', 'status': 'ok',
            'method_id': method_id, 'device': device_resolved,
            'seconds': time.perf_counter() - _dev_t0,
        })
    seal = seal_predictions(root, cfg, domains)
    return {'sealed': True, 'sealed_sha256': sha256_file(root / 'predictions/sealed.json'),
            'counts': seal['counts'], 'predictions': saved}


# --------------------------------------------------------------------------- evaluate / report

def stage_evaluate(root: Path, cfg: dict, domains: Sequence[str],
                   cfg_path: Path | str | None = None, dry_run: bool = False,
                   bootstrap_repeats: int = 10000, permutation_repeats: int = 10000) -> dict:
    enforce_offline_env()
    if dry_run:
        print('[dry-run] evaluate:', _python(), 'src/evaluation/joint_eval.py --root', root,
              '--split dev')
        return {'dry_run': True}
    if not (root / 'predictions/sealed.json').is_file():
        raise RuntimeError('Dev 预测尚未封印，禁止评测')
    from evaluation.joint_eval import verify_seal
    verify_seal(root, require=True)
    # 封印后才导出 Dev 标签（独立保存，供审计）
    stage_labels(root, cfg, 'dev', domains)
    cmd = [_python(), str(REPO / 'src/evaluation/joint_eval.py'), '--root', str(root),
           '--split', 'dev', '--bootstrap-repeats', str(bootstrap_repeats),
           '--permutation-repeats', str(permutation_repeats)]
    if cfg_path is not None:
        cmd += ['--config', str(cfg_path)]
    result = _run_command(cmd, log_path=root / 'jobs/evaluate.log')
    audit_path = root / 'audit/independent_eval.json'
    if not audit_path.is_file():
        raise RuntimeError('独立评测未生成 audit/independent_eval.json')
    return {'audit': 'audit/independent_eval.json', 'result': result}


def _write_leakage_audit(root: Path, cfg: dict) -> dict:
    """生成交付用泄漏/边界检查记录（只读汇总已有产物，不参与模型/配置）。"""
    from evaluation.joint_eval import verify_seal
    source = audit_local_only(cfg)
    runtime = audit_runtime_outputs(root)
    folds = load_folds(root)
    validate_folds(folds, cfg)
    whitelist_ok = {}
    for method_id in METHOD_IDS:
        cols = _allowed_columns(root, method_id, cfg)
        whitelist_ok[method_id] = {
            'columns': cols,
            'forbidden_lighton': all(not c.startswith('lighton_') for c in cols)
            if METHOD_ORDER[method_id] < 1 else True,
            'forbidden_prior': all(c != 'prior_cond_logit_delta' for c in cols)
            if METHOD_ORDER[method_id] < 2 else True,
            'forbidden_history': all(not c.startswith('hist_') for c in cols)
            if METHOD_ORDER[method_id] < 3 else True,
        }
    seal = verify_seal(root, require=False)
    record = {
        'schema': 'joint-leakage-and-acceptance-v1',
        'created_utc': utc_now(),
        'source_audit': source,
        'runtime_output_audit': runtime,
        'folds_valid': True,
        'method_feature_whitelists': whitelist_ok,
        'dev_labels_only_after_seal': True,
        'sealed_predictions_present': bool(seal),
        'cloud_assets_excluded': True,
    }
    atomic_json(root / 'audit/leakage_checks.json', record)
    return record


def stage_report(root: Path, cfg: dict, dry_run: bool = False) -> dict:
    enforce_offline_env()
    if dry_run:
        print('[dry-run] report: 写 reports/report.json 与 reports/report.md')
        return {'dry_run': True}
    if not (root / 'audit/independent_eval.json').is_file():
        raise RuntimeError('缺少 audit/independent_eval.json，先运行 evaluate')
    _write_leakage_audit(root, cfg)
    from evaluation.joint_eval import write_report
    report = write_report(root, cfg)
    return {'report_json': 'reports/report.json', 'report_md': 'reports/report.md',
            'recommended_method': report.get('recommended_method')}


# --------------------------------------------------------------------------- all / resume

def run_all(root: Path, cfg: dict, cfg_path: Path | str | None, domains: Sequence[str],
            dry_run: bool = False, device: str | None = None,
            require_gpu: bool = True) -> dict:
    results = {}
    results['preflight'] = stage_preflight(root, cfg, cfg_path, dry_run=dry_run,
                                           require_gpu=require_gpu)
    if dry_run:
        print('[dry-run] all stages:', [
            'preflight', 'folds', 'bge-index', 'bge-search(train)', 'hybrid(train)',
            'lighton(train)', 'features(train)', 'labels(train)', 'oof', 'freeze',
            'bge-search(dev)', 'hybrid(dev)', 'lighton(dev)', 'features(dev)', 'dev',
            'evaluate', 'report'])
        stage_folds(root, cfg, dry_run=True)
        stage_bge_index(root, cfg, domains, dry_run=True)
        stage_bge_search(root, cfg, 'train', domains, dry_run=True)
        stage_hybrid(root, cfg, 'train', domains, dry_run=True)
        stage_lighton(root, cfg, 'train', domains, dry_run=True)
        stage_features(root, cfg, 'train', domains, dry_run=True)
        stage_labels(root, cfg, 'train', domains, dry_run=True)
        stage_oof(root, cfg, domains, cfg_path, dry_run=True, device=device)
        stage_freeze(root, cfg, domains, cfg_path, dry_run=True, device=device)
        stage_dev(root, cfg, domains, cfg_path, dry_run=True, device=device)
        stage_evaluate(root, cfg, domains, cfg_path, dry_run=True)
        stage_report(root, cfg, dry_run=True)
        return {'dry_run': True}
    results['folds'] = stage_folds(root, cfg)
    results['bge-index'] = stage_bge_index(root, cfg, domains)
    results['bge-search-train'] = stage_bge_search(root, cfg, 'train', domains)
    results['hybrid-train'] = stage_hybrid(root, cfg, 'train', domains)
    results['lighton-train'] = stage_lighton(root, cfg, 'train', domains, cfg_path=cfg_path)
    results['features-train'] = stage_features(root, cfg, 'train', domains)
    results['labels-train'] = stage_labels(root, cfg, 'train', domains)
    results['oof'] = stage_oof(root, cfg, domains, cfg_path, device=device)
    results['freeze'] = stage_freeze(root, cfg, domains, cfg_path, device=device)
    results['bge-search-dev'] = stage_bge_search(root, cfg, 'dev', domains)
    results['hybrid-dev'] = stage_hybrid(root, cfg, 'dev', domains)
    results['lighton-dev'] = stage_lighton(root, cfg, 'dev', domains, cfg_path=cfg_path)
    results['features-dev'] = stage_features(root, cfg, 'dev', domains)
    results['dev'] = stage_dev(root, cfg, domains, cfg_path, device=device)
    results['evaluate'] = stage_evaluate(root, cfg, domains, cfg_path)
    results['report'] = stage_report(root, cfg)
    return results


# --------------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='多源证据融合与历史感知重排：本地统一编排入口')
    p.add_argument('--root', type=Path, default=None,
                   help='运行根（默认 runs/local-only-joint-ranking-<日期>-<短提交>）')
    p.add_argument('--stage', required=True, choices=list(STAGES))
    p.add_argument('--config', type=Path, default=None)
    p.add_argument('--domains', nargs='+', default=None)
    p.add_argument('--split', default='train', choices=['train', 'dev'])
    p.add_argument('--shard', default=None,
                   help='可选分片 i/n（对支持的阶段按域分片）')
    p.add_argument('--gpu', default=None, help='可选设备/卡号覆盖（默认使用预检分配的两张卡）')
    p.add_argument('--device', default=None, help='训练/推理设备（cpu/cuda）；默认自动检测')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--resume', action='store_true',
                   help='断点续跑（等价于 stage all/resume 的默认跳过行为）')
    p.add_argument('--no-gpu-check', action='store_true', help='仅合成测试/离线预检使用')
    p.add_argument('--bootstrap-repeats', type=int, default=10000)
    p.add_argument('--permutation-repeats', type=int, default=10000)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    enforce_offline_env()
    cfg = config(args.config)
    cfg_path = Path(args.config) if args.config else None
    domains = list(args.domains) if args.domains else list(cfg['domains'])
    root = Path(args.root).expanduser() if args.root else default_root(cfg)
    stage = args.stage
    args_dict = {
        'stage': stage, 'root': str(root), 'split': args.split,
        'domains': domains, 'dry_run': args.dry_run, 'device': args.device,
    }
    if stage in ('all', 'resume'):
        with stage_ledger(root, stage, args_dict, dry_run=args.dry_run):
            result = run_all(root, cfg, cfg_path, domains, dry_run=args.dry_run,
                             device=args.device, require_gpu=not args.no_gpu_check)
        print(json.dumps({'stage': stage, 'root': str(root), 'ok': True,
                          'summary': list(result.keys()) if isinstance(result, dict) else None},
                         ensure_ascii=False))
        return 0
    with stage_ledger(root, stage, args_dict, dry_run=args.dry_run):
        if stage == 'preflight':
            result = stage_preflight(root, cfg, cfg_path, dry_run=args.dry_run,
                                     require_gpu=not args.no_gpu_check)
        elif stage == 'folds':
            result = stage_folds(root, cfg, dry_run=args.dry_run)
        elif stage == 'labels':
            result = stage_labels(root, cfg, args.split, domains, dry_run=args.dry_run)
        elif stage == 'bge-index':
            result = stage_bge_index(root, cfg, domains, dry_run=args.dry_run)
        elif stage == 'bge-search':
            result = stage_bge_search(root, cfg, args.split, domains, dry_run=args.dry_run)
        elif stage == 'hybrid':
            result = stage_hybrid(root, cfg, args.split, domains, dry_run=args.dry_run)
        elif stage == 'lighton':
            result = stage_lighton(root, cfg, args.split, domains, dry_run=args.dry_run, cfg_path=cfg_path)
        elif stage == 'features':
            result = stage_features(root, cfg, args.split, domains, dry_run=args.dry_run)
        elif stage == 'oof':
            result = stage_oof(root, cfg, domains, cfg_path, dry_run=args.dry_run, device=args.device)
        elif stage == 'freeze':
            result = stage_freeze(root, cfg, domains, cfg_path, dry_run=args.dry_run, device=args.device)
        elif stage == 'dev':
            result = stage_dev(root, cfg, domains, cfg_path, dry_run=args.dry_run, device=args.device)
        elif stage == 'evaluate':
            result = stage_evaluate(root, cfg, domains, cfg_path, dry_run=args.dry_run,
                                    bootstrap_repeats=args.bootstrap_repeats,
                                    permutation_repeats=args.permutation_repeats)
        elif stage == 'report':
            result = stage_report(root, cfg, dry_run=args.dry_run)
        else:
            raise ValueError(f'未知 stage: {stage}')
    ok = bool(result.get('ok', True)) if isinstance(result, dict) else True
    print(json.dumps({'stage': stage, 'root': str(root), 'ok': ok},
                     ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
