"""3B 权重的分段并行下载（只能在服务器 上执行）。

镜像单连接拉 3B 权重容易断，这里按 64 MiB 切成区间并发下载，
每个分片可独立续传，最后拼接并按 HF 提供的 LFS ETag（SHA256）校验整体。

用法：
    python3 src/data/model_ranges.py
    python3 src/data/model_ranges.py --files model-00001-of-00003.safetensors
"""

import sys
from concurrent.futures import ThreadPoolExecutor

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO = 'BeastyZ/Qwen2.5-3B-ConvSearch-R1-TopiOCQA'
CHUNK = 64 * 1024 * 1024          # 每个分片 64 MiB
WORKERS = 16                       # 分片并发数
DEFAULT_FILES = [
    'model-00001-of-00003.safetensors',
    'model-00002-of-00003.safetensors',
    'model-00003-of-00003.safetensors',
]


def head_info(url):
    """从 HEAD 响应里读出文件总大小和 LFS 的 SHA256。"""
    headers = subprocess.check_output(['curl', '--fail', '-sI', '--retry', '3', url]).decode()
    size = int(re.search(r'x-linked-size: (\d+)', headers, re.I)[1])
    digest = re.search(r'x-linked-etag: "?([0-9a-f]{64})', headers, re.I)[1]
    return size, digest


def fetch_part(index, name, size, url, root):
    """下载第 index 个分片；已下载且长度正确则直接复用。"""
    low = index * CHUNK
    high = min(size, low + CHUNK) - 1
    part = root / f'{name}.part{index:04d}'
    expected = high - low + 1
    if part.exists() and part.stat().st_size == expected:
        return part

    subprocess.run(
        ['curl', '--fail', '-sL', '--retry', '5', '--max-time', '600',
         '-H', f'Range: bytes={low}-{high}', '-o', str(part), url],
        check=True,
    )
    assert part.stat().st_size == expected, (part, part.stat().st_size, expected)
    print(name, index, 'done', flush=True)
    return part


def assemble(name, parts, destination, root):
    """按序拼接分片，边写边算 SHA256。"""
    assembling = root / f'{name}.assembling'
    sha = hashlib.sha256()
    with assembling.open('wb') as out:
        for part in parts:
            with part.open('rb') as handle:
                while data := handle.read(8 * 1024 * 1024):
                    out.write(data)
                    sha.update(data)
    return assembling, sha.hexdigest()


def main():
    parser = argparse.ArgumentParser(description='分段下载 ConvSearch-R1 权重并校验 SHA256。')
    parser.add_argument('--files', nargs='+', default=DEFAULT_FILES, help='要下载的权重文件')
    args = parser.parse_args()

    config = json.loads(Path('configs/selective.json').read_text())
    root = Path.home() / 'models/ConvSearch-R1-TopiOCQA'
    root.mkdir(parents=True, exist_ok=True)
    endpoint = os.environ.get('MODEL_ENDPOINT', 'https://hf-mirror.com')
    base = f'{endpoint}/{REPO}/resolve/{config["model_revision"]}'

    for name in args.files:
        destination = root / name
        if destination.exists():
            continue

        url = f'{base}/{name}?download=true'
        size, digest = head_info(url)

        chunks = (size + CHUNK - 1) // CHUNK
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            parts = list(pool.map(lambda i: fetch_part(i, name, size, url, root), range(chunks)))

        assembling, actual = assemble(name, parts, destination, root)
        assert actual == digest, (actual, digest)
        assembling.replace(destination)
        for part in parts:
            part.unlink()
        print(name, 'verified', flush=True)


if __name__ == '__main__':
    main()
