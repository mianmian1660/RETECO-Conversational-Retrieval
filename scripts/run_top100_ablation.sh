#!/usr/bin/env bash
# RETECO 2a 最佳方案消融：统一本地入口（shell 包装，仅 shell，不在脚本内改 cwd）。
#
# 用法（必须在仓库根目录执行）：
#   bash scripts/run_top100_ablation.sh --root runs/local-only-top100-ablation-<UTC>-<短SHA> --stage preflight --dry-run
#   bash scripts/run_top100_ablation.sh --root <RUN_ROOT> --stage preflight
#   CUDA_VISIBLE_DEVICES="" bash scripts/run_top100_ablation.sh --root <RUN_ROOT> --stage predict --batch anchors --resume
#   bash scripts/run_top100_ablation.sh --root <RUN_ROOT> --stage seal --batch anchors
#   bash scripts/run_top100_ablation.sh --root <RUN_ROOT> --stage evaluate --batch anchors
#   CUDA_VISIBLE_DEVICES=2 bash scripts/run_top100_ablation.sh --root <RUN_ROOT> --stage fit-score --ids N-random --fold 0 --device cuda --resume
#
# 做什么：离线训练/推理/评测的本地唯一入口；只做 Train OOF，不访问 Dev 标签/预测。
# 是否需要 GPU：fit-score/history 的 --device cuda 阶段需要项目分配卡（2/3），由外部 CUDA_VISIBLE_DEVICES 指定。
# 是否一次性：否；--resume 会校验签名与产物哈希后跳过已完成子任务。
set -euo pipefail

PY="${PYTHON:-.venv-round3/bin/python}"
if [[ ! -x "$PY" ]]; then
  PY="$(command -v python3)"
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export DO_NOT_TRACK=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

if [[ ! -f src/pipeline/top100_ablation.py ]]; then
  echo "错误：必须在仓库根目录执行（未找到 src/pipeline/top100_ablation.py）" >&2
  exit 1
fi

exec "$PY" src/pipeline/top100_ablation.py --config configs/top100_ablation.json "$@"
