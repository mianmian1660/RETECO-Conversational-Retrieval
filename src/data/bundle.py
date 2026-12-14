"""官方资源的一键下载入口（只能在服务器 上执行）。

用 huggingface_hub 拉三样东西：
1. 两域试点的数据（语料、train 对话、train qrels）；
2. ConvSearch-R1 的全部权重；
3. 都固定到 configs/selective.json 里的修订号。

注意：这里刻意不下载 dev。dev 必须等方案冻结后再用
src/data/track2.py --split dev 拉取。

用法：
    python3 src/data/bundle.py
"""

import sys
import json
from pathlib import Path

from huggingface_hub import snapshot_download
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DATASET = 'DataScience-UIBK/RETECO-SemEval2027'
MODEL = 'BeastyZ/Qwen2.5-3B-ConvSearch-R1-TopiOCQA'


def main():
    config = json.loads(Path('configs/selective.json').read_text())

    pilot_patterns = [
        f'track2_recor/{domain}/{name}'
        for domain in config['pilot_domains']
        for name in ('documents.jsonl', 'benchmark_train.json', 'qrels_train.txt')
    ]
    snapshot_download(
        DATASET,
        repo_type='dataset',
        revision=config['data_revision'],
        local_dir=Path.home() / 'datasets/reteco',
        allow_patterns=pilot_patterns,
    )
    snapshot_download(
        MODEL,
        revision=config['model_revision'],
        local_dir=Path.home() / 'models/ConvSearch-R1-TopiOCQA',
    )


if __name__ == '__main__':
    main()
