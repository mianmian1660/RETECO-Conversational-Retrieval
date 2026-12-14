#!/usr/bin/env bash
# 新环境复用已有Torch只读路径；新依赖仅安装到本项目专用环境。
set -euo pipefail
cd "$(dirname "$0")/.."
base="${GENERATION_PYTHON:-.venv-generation/bin/python}"
uv="$HOME/.local/bin/uv"
"$uv" venv --python "$base" --allow-existing .venv-sweep
base_site="$($base -c 'import torch,pathlib; print(pathlib.Path(torch.__file__).resolve().parents[1])')"
new_site="$(.venv-sweep/bin/python -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')"
printf '%s\n' "$base_site" >"$new_site/shared_readonly.pth"
"$uv" pip install --python .venv-sweep/bin/python --index-url https://pypi.tuna.tsinghua.edu.cn/simple numpy==1.26.4 scipy==1.13.1 gensim==4.4.0 scikit-learn==1.5.1 pytrec-eval-terrier pyjnius tqdm joblib
# 官方BM25仍由原Python3.12的.venv运行；GPU环境不加载Pyserini/JVM。
mkdir -p runs/method-sweep-20261202/setup
"$uv" pip freeze --python .venv-sweep/bin/python >runs/method-sweep-20261202/setup/environment.txt
.venv-sweep/bin/python -c 'import torch,transformers,gensim,numpy,sklearn;print(torch.__version__,transformers.__version__,gensim.__version__,numpy.__version__,sklearn.__version__)'
