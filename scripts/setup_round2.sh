#!/usr/bin/env bash
set -euo pipefail
# Execute from repository root; reuse the existing GPU environment read-only.
uv="$HOME/.local/bin/uv"
"$uv" venv --python .venv-sweep/bin/python --allow-existing .venv-round2
base_site="$(.venv-sweep/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
new_site="$(.venv-round2/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
printf '%s\n' "$base_site" > "$new_site/sweep_readonly.pth"
# Nested .pth files are not recursively processed: explicitly expose the shared base too.
base_torch="$(.venv-sweep/bin/python -c 'import torch,pathlib; print(pathlib.Path(torch.__file__).resolve().parents[1])')"
printf '%s\n' "$base_torch" >> "$new_site/sweep_readonly.pth"
"$uv" pip install --python .venv-round2/bin/python --no-deps --index-url https://pypi.tuna.tsinghua.edu.cn/simple peft==0.17.1 bitsandbytes==0.48.2 accelerate==1.11.0
experiment_root="$(.venv-sweep/bin/python -c 'import json; print(json.load(open("configs/round2_five.json"))["root"])')"
mkdir -p "$experiment_root/manifests"
"$uv" pip freeze --python .venv-round2/bin/python > "$experiment_root/manifests/training-environment.txt"
.venv-round2/bin/python -c 'import torch,peft,bitsandbytes,transformers; print(torch.__version__,peft.__version__,bitsandbytes.__version__,transformers.__version__)'
# Standalone training-curve artifacts; no dependency resolver upgrades shared Torch/NumPy.
"$uv" pip install --python .venv-round2/bin/python --no-deps --index-url https://pypi.tuna.tsinghua.edu.cn/simple matplotlib==3.9.4 contourpy==1.3.2 cycler==0.12.1 fonttools==4.55.3 kiwisolver==1.4.7 pillow==11.0.0 pyparsing==3.2.0 python-dateutil==2.9.0.post0 six==1.17.0 packaging==24.2
"$uv" pip freeze --python .venv-round2/bin/python > "$experiment_root/manifests/training-environment.txt"
