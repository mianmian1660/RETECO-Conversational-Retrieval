"""全量 Track2 数据的下载入口（只能在服务器 上执行）。

按 configs/selective.json 固定的修订号下载 11 个域的语料、对话和 qrels，
带镜像回退和最小完整性检查，并把 dev 的下载锁在方案冻结之后。

关键约束：
- train 随时可下；dev 必须显式传 --freeze，且域集合要包含在冻结配置里。
- 先写 .partial，校验通过后才改名，避免半截文件被后续实验读进来。
- 直连失败且设置了 FALLBACK_PROXY 时，用同一相对路径改走 huggingface.co。

用法：
    python3 src/data/track2.py --split train
    python3 src/data/track2.py --split dev --freeze configs/frozen_selective.json
"""

import sys
from concurrent.futures import ThreadPoolExecutor

import argparse
import json
import os
from pathlib import Path
import subprocess
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MIRROR = 'https://hf-mirror.com'
DATASET = 'DataScience-UIBK/RETECO-SemEval2027'

DEFAULT_DOMAINS = [
    'biology', 'drones', 'earth_science', 'economics', 'hardware', 'law',
    'medicalsciences', 'politics', 'psychology', 'robotics', 'sustainable_living',
]


def parse_args():
    parser = argparse.ArgumentParser(description='按固定修订号下载 RETECO Track2 数据。')
    parser.add_argument('--workers', type=int, default=4, help='并发下载的域数，默认 4')
    parser.add_argument('--split', choices=['train', 'dev'], default='train', help='下载哪个划分')
    parser.add_argument('--freeze', type=Path, help='冻结配置路径；下载 dev 时必填')
    parser.add_argument('--domains', nargs='+', default=DEFAULT_DOMAINS, help='要下载的域')
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error('--workers 必须是正整数')
    return args


def curl_download(url, destination):
    """下载到 .partial 并返回它；镜像失败时按 FALLBACK_PROXY 走官方站点重试。"""
    partial = Path(f'{destination}.partial')
    command = [
        'curl', '--fail', '-sL',
        '--connect-timeout', '10', '--max-time', '180', '--retry', '2',
        '-o', str(partial), url,
    ]
    result = subprocess.run(command)
    if result.returncode and os.environ.get('FALLBACK_PROXY'):
        fallback = url.replace(MIRROR, 'https://huggingface.co')
        subprocess.run(command + ['--proxy', os.environ['FALLBACK_PROXY'], fallback], check=True)
    else:
        result.check_returncode()
    return partial


def validate(partial, name):
    """按类型做最小校验：JSON 能解析、jsonl 每行有 doc_id、qrels 每行 4 列。"""
    if name.endswith('.json'):
        json.loads(partial.read_text())
    elif name.endswith('.jsonl'):
        with partial.open() as handle:
            for line in handle:
                assert 'doc_id' in json.loads(line), f'{partial}: 缺少 doc_id'
    else:
        assert all(len(line.split()) == 4 for line in partial.read_text().splitlines()), \
            f'{partial}: qrels 每行应为 4 列'


def fetch_domain(domain, split, revision):
    """下载一个域需要的三份文件；已存在的直接跳过。"""
    root = Path.home() / 'datasets/reteco/track2_recor' / domain
    for name in ('documents.jsonl', f'benchmark_{split}.json', f'qrels_{split}.txt'):
        destination = root / name
        if destination.exists():
            continue

        # 大文件用 resolve + download=true，小文件 resolve 会 403，改走 raw。
        kind = 'resolve' if name == 'documents.jsonl' else 'raw'
        suffix = '?download=true' if name == 'documents.jsonl' else '?x=20261201'
        url = f'{MIRROR}/datasets/{DATASET}/{kind}/{revision}/track2_recor/{domain}/{name}{suffix}'

        print(domain, name, flush=True)
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = curl_download(url, destination)
        validate(partial, name)
        partial.replace(destination)

    print(domain, 'complete', flush=True)


def main():
    args = parse_args()
    config = json.loads(Path('configs/selective.json').read_text())

    if args.split == 'dev':
        assert args.freeze and args.freeze.exists(), \
            '先在扩域 train 的内部验证上冻结路线与特征，再下载 dev'
        frozen = json.loads(args.freeze.read_text())
        assert set(args.domains) <= set(frozen['domains']), 'dev 的域必须都在冻结配置里'

    # dict.fromkeys 去重，同时保留调用方给的顺序。
    domains = list(dict.fromkeys(args.domains))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda d: fetch_domain(d, args.split, config['data_revision']), domains))


if __name__ == '__main__':
    main()
