#!/usr/bin/env bash
# 服务器首次环境准备（在计算服务器 上执行一次）。
#
# 做四件事：
#   1. 用 uv 建检索侧虚拟环境 .venv（Python 3.12，Pyserini + 官方评测依赖）；
#   2. 记录检索侧和生成侧的 pip freeze，保证环境可复查；
#   3. 下载两域试点数据；
#   4. 下载 ConvSearch-R1 权重。
#
# 生成侧复用服务器已有的 .venv-generation，不在这里重装，
# 以免改动共享环境；需要换路径时用 GENERATION_PYTHON 覆盖。
set -euo pipefail
cd "$(dirname "$0")/.."

# 运行产物、数据、模型的根目录
mkdir -p runs/setup "$HOME/datasets/reteco" "$HOME/models"

# ---- 检索侧环境：uv 自带的 Python 3.12 ----
python3 -m pip install --user uv
"$HOME/.local/bin/uv" python install 3.12
"$HOME/.local/bin/uv" venv --python 3.12 --allow-existing .venv
# 主依赖走清华镜像；pyserini 排除依赖单独装，避免解析出与 JDK 21 不兼容的旧版
"$HOME/.local/bin/uv" pip install --python .venv/bin/python --index-url https://pypi.tuna.tsinghua.edu.cn/simple huggingface_hub jdk4py gensim==4.4.0 pytrec-eval-terrier scikit-learn pyjnius tqdm
"$HOME/.local/bin/uv" pip install --python .venv/bin/python --no-deps pyserini==2.4.0

# ---- 版本留痕：两条依赖链都要能对照 ----
"$HOME/.local/bin/uv" pip freeze --python .venv/bin/python > runs/setup/pip-freeze.txt
GENERATION_PYTHON="${GENERATION_PYTHON:-.venv-generation/bin/python}"
"$GENERATION_PYTHON" -m pip freeze >runs/setup/generation-freeze.txt

# ---- 数据与权重 ----
python3 src/data/pilot.py
python3 src/data/model.py
