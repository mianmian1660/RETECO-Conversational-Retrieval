#!/usr/bin/env bash
set -euo pipefail
# 第三轮环境准备（在实验服务器仓库根目录执行，不 cd）：
#   - 若 .venv-round3/bin/python 已能 import torch/transformers，直接复用，不重装；
#   - 否则用系统 python3 -m venv 新建，安装 configs/round3.json 的 env.pip（默认
#     inference pins），并安装离线 pytrec_eval wheel（若存在）；不安装/覆盖 torch；
#   - 下载缺失的固定 revision 模型，生成 verified.json 并逐个校验；
#   - 运行 preflight。
#
# 用法：bash scripts/setup_round3.sh [ROOT]
#   ROOT 可用参数或环境变量；省略时新建 runs/round3-<UTC>-<sha> 并写指针。
#   SKIP_ENV=1 跳过环境安装；SKIP_DOWNLOAD=1 跳过权重下载；BASE_PY 覆盖系统解释器。
# 是否需要 GPU：preflight 只读 nvidia-smi，不占卡。

if [[ ! -f AGENTS.md || ! -d src/pipeline ]]; then
  echo "必须在仓库根目录执行（当前 $(pwd)）" >&2
  exit 2
fi
if [[ "$(uname -s)" != "Linux" ]]; then
  echo "模型下载与 preflight 只在服务器执行（当前 $(uname -s)）" >&2
  exit 2
fi

ROOT="${1:-${ROOT:-}}"
if [[ -z "$ROOT" ]]; then
  if [[ -f runs/round3-current ]]; then
    ROOT="$(cat runs/round3-current)"
  else
    PY=.venv-round3/bin/python
    [[ -x "$PY" ]] || PY=python3
    ROOT="$("$PY" src/pipeline/round3_run.py new-root)"
  fi
fi
export ROOT
echo "ROUND3 ROOT=$ROOT"
mkdir -p "$ROOT/manifests"

NEW_PY=.venv-round3/bin/python
if [[ "${SKIP_ENV:-0}" != "1" ]]; then
  if [[ -x "$NEW_PY" ]] && "$NEW_PY" -c 'import torch, transformers' >/dev/null 2>&1; then
    echo "Reusing existing .venv-round3 (torch/transformers already importable)"
  else
    BASE_PY="${BASE_PY:-python3}"
    echo "Creating .venv-round3 with $BASE_PY"
    "$BASE_PY" -m venv .venv-round3
    PINS="$("$BASE_PY" -c 'import json, os
p = "configs/round3.json"
c = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
print(" ".join(c.get("env", {}).get("pip") or ["transformers>=5.4.0", "accelerate>=1.0", "safetensors>=0.4", "sentencepiece>=0.1.99", "protobuf>=4.25"]))')"
    echo "Installing inference pins: $PINS"
    # shellcheck disable=SC2086
    "$NEW_PY" -m pip install --upgrade-strategy only-if-needed $PINS
    TORCH_SPEC="$("$BASE_PY" -c 'import json, os
p = "configs/round3.json"
c = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
print(c.get("env", {}).get("torch") or "")')"
    if [[ -n "$TORCH_SPEC" ]]; then
      echo "Installing torch per config: $TORCH_SPEC"
      # shellcheck disable=SC2086
      "$NEW_PY" -m pip install $TORCH_SPEC
    elif ! "$NEW_PY" -c 'import torch' >/dev/null 2>&1; then
      echo "WARNING: torch is not importable in the new venv; set env.torch or BASE_PY with a prebuilt torch" >&2
    fi
  fi
  WHEEL="$HOME/models/reteco-round3/wheels/pytrec_eval-0.5-cp310-cp310-linux_x86_64.whl"
  if ! "$NEW_PY" -c 'import pytrec_eval' >/dev/null 2>&1; then
    if [[ -f "$WHEEL" ]]; then
      echo "Installing offline pytrec_eval wheel: $WHEEL"
      "$NEW_PY" -m pip install "$WHEEL"
    else
      echo "WARNING: pytrec_eval missing and wheel not found at $WHEEL" >&2
    fi
  fi
  "$NEW_PY" -m pip freeze > "$ROOT/manifests/environment.txt"
  "$NEW_PY" -c 'import sys; print(sys.version.split()[0])'
  if "$NEW_PY" -c 'import torch' >/dev/null 2>&1; then
    "$NEW_PY" -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda)'
  fi
  if "$NEW_PY" -c 'import transformers' >/dev/null 2>&1; then
    "$NEW_PY" -c 'import transformers; print("transformers", transformers.__version__)'
  fi
fi

if [[ ! -x .venv-round3/bin/python ]]; then
  echo "缺少 .venv-round3/bin/python；先完成环境安装（或 SKIP_ENV=0 重跑）" >&2
  exit 2
fi

if [[ "${SKIP_DOWNLOAD:-0}" != "1" ]]; then
  echo "Downloading missing model snapshots and writing verified.json"
  "$NEW_PY" - "$ROOT" <<'PY'
import json, os, sys
from pathlib import Path

root = Path(sys.argv[1])
registry = json.load(open('configs/round3_models.json', encoding='utf-8'))
base = Path(os.path.expanduser(registry['root']))
endpoint = registry.get('endpoint')
for key, entry in registry['models'].items():
    target = base / entry['dir']
    manifest = target / 'verified.json'
    if manifest.exists():
        print(f'skip {key}: verified.json exists')
        continue
    from huggingface_hub import snapshot_download
    target.mkdir(parents=True, exist_ok=True)
    print(f'download {key}: {entry["repo"]}@{entry["revision"]} -> {target}')
    kwargs = dict(repo_id=entry['repo'], revision=entry['revision'],
                  local_dir=str(target))
    if endpoint:
        kwargs['endpoint'] = endpoint
    snapshot_download(**kwargs)
PY
  for key in $(.venv-round3/bin/python -c 'import json; print(" ".join(json.load(open("configs/round3_models.json"))["models"]))'); do
    if [[ ! -f "$HOME/models/reteco-round3/$key/verified.json" ]]; then
      .venv-round3/bin/python src/data/round3_models.py --write-verified "$key"
    fi
  done
fi

.venv-round3/bin/python src/pipeline/round3_run.py setup-models --root "$ROOT"
.venv-round3/bin/python src/pipeline/round3_run.py preflight --root "$ROOT"

echo "SETUP COMPLETE root=$ROOT"
