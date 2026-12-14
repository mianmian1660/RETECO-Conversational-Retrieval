"""ConvSearch-R1 权重的下载入口（只能在服务器 上执行）。

按 configs/selective.json 的 model_revision 从 HF 镜像拉取整个仓库，
跳过隐藏文件、说明文档；加 --metadata-only 时只下配置和分词器，
用于先验证脚本、再拉 3B 权重。

用法：
    python3 src/data/model.py                 # 全量权重
    python3 src/data/model.py --metadata-only # 只下小文件
"""
from concurrent.futures import ThreadPoolExecutor

import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO = 'BeastyZ/Qwen2.5-3B-ConvSearch-R1-TopiOCQA'


def fetch(item, config, endpoint, root, metadata_only):
    """下载仓库里的单个文件；已存在则跳过。"""
    name = item['rfilename']
    if name.startswith('.') or name.endswith('.md'):
        return
    if metadata_only and name.endswith('.safetensors'):
        return
    destination = root / name
    if destination.exists():
        return

    url = f'{endpoint}/{REPO}/resolve/{config["model_revision"]}/{name}'
    if name.endswith('.safetensors'):
        # 走镜像的 resolve 时，大文件必须显式带上 download=true。
        url += '?download=true'
    subprocess.run(
        ['curl', '--fail', '-L', '--retry', '3',
         '--connect-timeout', '10', '--max-time', '120',
         '-o', f'{destination}.partial', url],
        check=True,
    )
    Path(f'{destination}.partial').replace(destination)


def main():
    config = json.loads(Path('configs/selective.json').read_text())
    endpoint = os.environ.get('MODEL_ENDPOINT', 'https://hf-mirror.com')
    metadata_only = '--metadata-only' in sys.argv

    # 先问仓库接口拿到文件清单，再并发下载。
    api = f'{endpoint}/api/models/{REPO}/revision/{config["model_revision"]}'
    meta = json.loads(subprocess.check_output(['curl', '--fail', '-sL', '--retry', '3', api]))

    root = Path.home() / 'models/ConvSearch-R1-TopiOCQA'
    root.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda item: fetch(item, config, endpoint, root, metadata_only),
                      meta['siblings']))


if __name__ == '__main__':
    main()
