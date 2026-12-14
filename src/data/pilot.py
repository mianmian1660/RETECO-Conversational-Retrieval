"""两域试点数据的下载入口（只能在服务器 上执行）。

下载 biology / medicalsciences 两个域的完整语料、train 对话和 train qrels，
并固定到 configs/selective.json 记录的修订号。dev 数据故意不在这里下载：
只有方案冻结（configs/frozen_selective.json 落盘）之后才允许接触 dev，
对应入口是 src/data/track2.py --split dev。

用法：
    python3 src/data/pilot.py
"""

import sys
import json
import subprocess
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# 下载端点。Hugging Face 直连经常超时，默认走 hf-mirror 镜像。
MIRROR = 'https://hf-mirror.com'
DATASET = 'DataScience-UIBK/RETECO-SemEval2027'

# 每个域都要拿到这三份文件。
FILES = ('documents.jsonl', 'benchmark_train.json', 'qrels_train.txt')


def download(url, destination):
    """用 curl 把 url 下到 destination，先写 .partial 再原子改名。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    print(url, flush=True)
    partial = Path(f'{destination}.partial')
    subprocess.run(
        ['curl', '--fail', '-L', '--retry', '3', '--max-time', '300', '-o', str(partial), url],
        check=True,
    )
    partial.replace(destination)


def main():
    config = json.loads(Path('configs/selective.json').read_text())
    dataset_root = Path.home() / 'datasets/reteco'
    revision = config['data_revision']

    for domain in config['pilot_domains']:
        for name in FILES:
            base = f'{MIRROR}/datasets/{DATASET}/resolve/{revision}/track2_recor/{domain}/{name}'
            # 大文件走 resolve?download=true；小文件 resolve 常返回 403，改走 raw。
            if name == 'documents.jsonl':
                url = f'{base}?download=true'
            else:
                url = base.replace('/resolve/', '/raw/') + '?x=20261201'
            download(url, dataset_root / 'track2_recor' / domain / name)


if __name__ == '__main__':
    main()
