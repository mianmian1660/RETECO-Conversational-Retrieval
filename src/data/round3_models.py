"""第三轮模型注册表：元数据、完整性校验与本地加载。

模型权重固定在服务器 `~/models/reteco-round3/<key>/`，每个目录带一份
`verified.json`，记录 HF repo、revision、license、架构、精度、每个文件的
字节数与 SHA-256。本模块只读这些本地文件，不联网。

用法（在仓库根目录执行）：

    from data.round3_models import meta, verify, load

    info = meta('qwen3.5-4b')          # 配置字典（含本地目录）
    report = verify('qwen3.5-4b')      # 逐个文件重算 SHA-256
    torch, tokenizer, model, info = load('qwen3.5-4b', device='cuda:2')

    # 双卡分片（先用 CUDA_VISIBLE_DEVICES=2,3 限定可见卡）
    torch, tokenizer, model, info = load('qwen3.8-27b-fp8', device='auto')

命令行入口：

    python src/data/round3_models.py --list
    python src/data/round3_models.py --write-verified qwen3.5-4b
    python src/data/round3_models.py --verify qwen3.5-4b
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone

from common.base import REPO

CONFIG_PATH = Path(os.environ.get('ROUND3_MODELS_CONFIG',
                                  REPO / 'configs/round3_models.json'))
MANIFEST_NAME = 'verified.json'
SCHEMA = 'round3-model-verified-v1'


def _load_config():
    return json.loads(CONFIG_PATH.read_text(encoding='utf-8'))


def _model_dir(entry):
    root = Path(os.path.expanduser(_load_config()['root']))
    return root / entry['dir']


def _manifest_path(entry):
    return _model_dir(entry) / MANIFEST_NAME


def meta(key):
    """返回某个模型键的配置字典。

    字典包含 repo、revision、本地目录、架构、精度、权重分片清单、
    chat template 与思考开关信息。键不存在时抛出 KeyError。
    """
    config = _load_config()
    if key not in config['models']:
        raise KeyError(f'unknown round3 model key: {key}; have {sorted(config["models"])}')
    entry = dict(config['models'][key])
    entry['key'] = key
    entry['dir'] = str(_model_dir(entry))
    entry['manifest'] = str(_manifest_path(entry))
    return entry


def sha256(path):
    """返回文件的 SHA-256；8 MiB 分块读取，避免把大权重整体载入内存。"""
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _check_manifest(entry, hash_files):
    """按 verified.json 检查文件存在、字节数，可选重算 SHA-256。"""
    path = _manifest_path(entry)
    errors = []
    files_checked = 0
    bytes_checked = 0
    hashed = 0
    if not path.exists():
        return {'key': entry['key'], 'ok': False, 'manifest': str(path),
                'errors': ['verified.json missing'], 'files_checked': 0,
                'bytes_checked': 0, 'files_hashed': 0}
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest.get('repo') != entry['repo']:
        errors.append(f'repo mismatch: {manifest.get("repo")} != {entry["repo"]}')
    if manifest.get('revision') != entry['revision']:
        errors.append(f'revision mismatch: {manifest.get("revision")} != {entry["revision"]}')
    if manifest.get('schema') != SCHEMA:
        errors.append(f'schema mismatch: {manifest.get("schema")} != {SCHEMA}')
    for item in manifest.get('files', []):
        local = _model_dir(entry) / item['file']
        if not local.exists():
            errors.append(f'missing: {item["file"]}')
            continue
        size = local.stat().st_size
        if size != item['bytes']:
            errors.append(f'size mismatch: {item["file"]} {size} != {item["bytes"]}')
            continue
        files_checked += 1
        bytes_checked += size
        if hash_files:
            actual = sha256(local)
            hashed += 1
            if actual != item['sha256']:
                errors.append(f'sha256 mismatch: {item["file"]}')
    return {'key': entry['key'], 'ok': not errors, 'manifest': str(path),
            'repo': manifest.get('repo'), 'revision': manifest.get('revision'),
            'files_checked': files_checked, 'bytes_checked': bytes_checked,
            'files_hashed': hashed, 'errors': errors}


def verify(key, hash_files=True):
    """校验 verified.json 与本地文件。

    默认对每个文件重算 SHA-256，返回含 `ok`、`files_checked`、
    `bytes_checked`、`errors` 的报告；不抛异常，由调用方决定是否中止。
    """
    entry = meta(key)
    report = _check_manifest(entry, hash_files=hash_files)
    report['checked_at'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    return report


def _write_verified(key):
    """扫描本地目录，生成 verified.json（只在取数阶段使用）。

    保留已有 downloaded_at，避免重复生成时改写取证时间。
    """
    entry = meta(key)
    directory = _model_dir(entry)
    if not directory.exists():
        raise FileNotFoundError(directory)
    previous = {}
    if _manifest_path(entry).exists():
        previous = json.loads(_manifest_path(entry).read_text(encoding='utf-8'))
    files = []
    for path in sorted(directory.rglob('*')):
        if not path.is_file() or path.name == MANIFEST_NAME or path.name.endswith('.incomplete'):
            continue
        if path.name == '.gitattributes' or '.cache' in path.parts:
            continue
        relative = path.relative_to(directory).as_posix()
        files.append({'file': relative, 'bytes': path.stat().st_size, 'sha256': sha256(path)})
    manifest = {
        'schema': SCHEMA,
        'key': key,
        'repo': entry['repo'],
        'revision': entry['revision'],
        'license': entry.get('license'),
        'architecture': entry.get('architecture'),
        'model_type': entry.get('model_type'),
        'precision': entry.get('precision'),
        'quantization': entry.get('quantization'),
        'endpoint': _load_config().get('endpoint'),
        'downloaded_at': previous.get('downloaded_at') or
        datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'files': files,
    }
    temporary = _manifest_path(entry).with_suffix('.json.tmp')
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(_manifest_path(entry))
    return manifest


def _torch_dtype(name, entry, torch):
    """把配置里的 precision 映射到 from_pretrained 的 dtype 参数。

    FP8 检查点保留官方量化配置，必须用 `auto` 让 transformers 读取
    config 里的 quantization_config；其余模型统一 BF16。
    """
    if name in (None, 'auto'):
        return 'auto' if entry.get('precision') == 'fp8' else torch.bfloat16
    table = {'bf16': torch.bfloat16, 'bfloat16': torch.bfloat16,
             'fp16': torch.float16, 'float16': torch.float16,
             'fp32': torch.float32, 'float32': torch.float32}
    if name not in table:
        raise ValueError(f'unsupported dtype: {name}')
    return table[name]


def _device_map(device, torch):
    """把 device 参数转成 from_pretrained 的 device_map 与 max_memory。

    - 'cuda' / 'cuda:2' / 'cpu'：整模型放到指定设备。
    - 'auto'：accelerate 在所有可见卡间自动切分（调用前用
      CUDA_VISIBLE_DEVICES 限定 2、3 号卡）。
    - [0, 1] 或 '0,1'：按可见卡逻辑编号做双卡切分，每卡最多用 90% 显存。
    - dict：原样透传。
    """
    if device is None:
        return {'': 'cpu'}, None
    if isinstance(device, dict):
        return device, None
    if isinstance(device, (list, tuple)) or (isinstance(device, str) and ',' in device):
        indices = ([int(x) for x in device.split(',')] if isinstance(device, str)
                   else [int(x) for x in device])
        if len(indices) < 2:
            return {'': f'cuda:{indices[0]}'}, None
        max_memory = {}
        for index in indices:
            free, total = torch.cuda.mem_get_info(index)
            max_memory[index] = f'{int(total * 0.9 / (1024 ** 3))}GiB'
        return 'auto', max_memory
    return {'': device}, None


def _ensure_triton_headers():
    """为 Triton 的 CUDA 驱动编译补齐 Python.h 搜索路径。

    服务器系统 Python 未安装 python3-dev，头文件由本地解包的
    `~/.local/py310dev` 提供；缺失时 Triton 首次执行 CUDA 算子会编译失败。
    已安装系统头文件或路径不存在时不做任何改动。
    """
    version = f'python{sys.version_info.major}.{sys.version_info.minor}'
    header = Path.home() / '.local/py310dev/usr/include' / version
    if not (header / 'Python.h').exists():
        return
    for name in ('CPATH', 'C_INCLUDE_PATH'):
        parts = [p for p in os.environ.get(name, '').split(':') if p]
        if str(header) not in parts:
            os.environ[name] = ':'.join([str(header), *parts])


def load(key, device='cuda', dtype='auto', attn_implementation=None,
         trust_remote_code=False, verify_sizes=True):
    """按配置加载模型，返回 `(torch, tokenizer, model, meta)`。

    `device` 支持单卡（'cuda:2'）、双卡自动切分（'auto' 或 [0, 1]）；
    使用物理 2、3 号卡时，调用方应先设置 `CUDA_VISIBLE_DEVICES=2,3`。
    `dtype` 默认 BF16；FP8 检查点按官方 config 以 `auto` 加载。
    加载前默认只核对文件大小（`verify_sizes=True`），完整哈希用 `verify(key)`。
    """
    _ensure_triton_headers()
    import torch
    import transformers

    entry = meta(key)
    directory = Path(entry['dir'])
    if not directory.exists():
        raise FileNotFoundError(f'{key}: model directory missing: {directory}')
    if verify_sizes:
        report = _check_manifest(entry, hash_files=False)
        if not report['ok']:
            raise RuntimeError(f'{key}: verified.json check failed: {report["errors"][:5]}')

    load_class = entry.get('load_class', 'image_text_to_text')
    if load_class == 'causal_lm':
        model_class = transformers.AutoModelForCausalLM
    elif load_class == 'image_text_to_text':
        model_class = transformers.AutoModelForImageTextToText
    else:
        model_class = getattr(transformers, load_class)

    resolved_dtype = _torch_dtype(dtype, entry, torch)
    device_map, max_memory = _device_map(device, torch)
    kwargs = {'dtype': resolved_dtype, 'device_map': device_map,
              'local_files_only': True, 'trust_remote_code': trust_remote_code,
              'low_cpu_mem_usage': True}
    if max_memory is not None:
        kwargs['max_memory'] = max_memory
    if attn_implementation:
        kwargs['attn_implementation'] = attn_implementation

    started = time.time()
    model = model_class.from_pretrained(str(directory), **kwargs)
    model.eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(directory), local_files_only=True, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    elapsed = time.time() - started

    info = dict(entry)
    info['load'] = {
        'class': model_class.__name__,
        'dtype': str(resolved_dtype),
        'device_map': device_map,
        'max_memory': max_memory,
        'seconds': round(elapsed, 3),
        'parameter_bytes': sum(p.numel() * p.element_size() for p in model.parameters()),
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
    }
    return torch, tokenizer, model, info


def download(key, max_attempts=6):
    """从 HF 镜像下载一个模型并生成 verified.json。

    使用 `HF_ENDPOINT`（默认 https://hf-mirror.com）的 `snapshot_download`
    本地目录模式；遇到 429 或瞬时网络错误时按 30/60/120 秒退避重试。
    """
    import huggingface_hub

    entry = meta(key)
    directory = _model_dir(entry)
    directory.mkdir(parents=True, exist_ok=True)
    endpoint = os.environ.get('HF_ENDPOINT', _load_config().get('endpoint'))
    if endpoint:
        os.environ['HF_ENDPOINT'] = endpoint
    for attempt in range(max_attempts):
        try:
            huggingface_hub.snapshot_download(
                entry['repo'], revision=entry['revision'], local_dir=str(directory))
            break
        except Exception as exc:  # noqa: BLE001
            message = repr(exc)
            transient = any(token in message for token in
                            ('429', 'Too Many Requests', 'Connection', 'Timeout',
                             'timed out', 'Incomplete', 'rate limit'))
            if attempt == max_attempts - 1 or not transient:
                raise
            delay = (30, 60, 120)[min(attempt, 2)]
            print(f'{key}: transient download failure ({message[:160]}); '
                  f'retry {attempt + 1}/{max_attempts - 1} in {delay}s', flush=True)
            time.sleep(delay)
    if not _manifest_path(entry).exists():
        manifest = _write_verified(key)
        return {'key': key, 'downloaded': True, 'files': len(manifest['files'])}
    return {'key': key, 'downloaded': True, 'manifest': 'existing'}


def _main():
    parser = argparse.ArgumentParser(description='第三轮模型注册表工具')
    parser.add_argument('--list', action='store_true', help='列出所有模型键')
    parser.add_argument('--write-verified', metavar='KEY', help='生成 verified.json')
    parser.add_argument('--verify', metavar='KEY', help='校验单个模型（含 SHA-256）')
    parser.add_argument('--no-hash', action='store_true', help='只核对文件大小')
    parser.add_argument('command', nargs='?', choices=['download', 'verify', 'meta'])
    parser.add_argument('--all', action='store_true', help='对全部模型执行')
    parser.add_argument('--key', help='只处理指定模型键')
    args = parser.parse_args()
    config = _load_config()
    keys = list(config['models'])
    if args.key:
        keys = [args.key]
    if args.list:
        for key, entry in config['models'].items():
            print(f'{key:18} {entry["repo"]:38} {entry["revision"]}  {entry.get("precision")}')
        return
    if args.write_verified:
        manifest = _write_verified(args.write_verified)
        print(json.dumps({k: manifest[k] for k in
                          ('key', 'repo', 'revision', 'downloaded_at')}, ensure_ascii=False))
        print(f'files={len(manifest["files"])} bytes={sum(f["bytes"] for f in manifest["files"])}')
        return
    if args.verify:
        report = verify(args.verify, hash_files=not args.no_hash)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        raise SystemExit(0 if report['ok'] else 1)
    if args.command == 'download':
        targets = keys if args.all else keys[:1]
        for key in targets:
            print(json.dumps(download(key), ensure_ascii=False), flush=True)
        return
    if args.command == 'verify':
        targets = keys if args.all else keys[:1]
        failures = []
        for key in targets:
            report = verify(key, hash_files=not args.no_hash)
            print(json.dumps({'key': key, 'ok': report['ok'],
                              'bytes_checked': report['bytes_checked'],
                              'files_checked': report['files_checked'],
                              'errors': report['errors'][:20]}, ensure_ascii=False), flush=True)
            if not report['ok']:
                failures.append(key)
        raise SystemExit(1 if failures else 0)
    if args.command == 'meta':
        for key in (keys if args.all else keys[:1]):
            print(json.dumps(meta(key), ensure_ascii=False, indent=2))
        return
    parser.print_help()


if __name__ == '__main__':
    _main()
