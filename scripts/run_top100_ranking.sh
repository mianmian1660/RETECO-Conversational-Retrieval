#!/usr/bin/env bash
# 百篇候选重排十组实验：统一本地入口（shell 包装）。
#
# 用法（必须在仓库根目录执行，本脚本不改变 cwd）：
#   bash scripts/run_top100_ranking.sh --config configs/top100_ranking.json \
#        --source-root runs/local-only-joint-ranking-20261221-2f5c3c2 \
#        --root runs/local-only-top100-ranking-<日期>-<短提交> --stage preflight
#   bash scripts/run_top100_ranking.sh --config configs/top100_ranking.json \
#        --source-root runs/local-only-joint-ranking-20261221-2f5c3c2 \
#        --root runs/local-only-top100-ranking-<日期>-<短提交> --stage all --resume --budget-hours 24
#
# 做什么：仅在自有服务器本地训练/推理/评测，强制离线环境并拒绝商业 API。
# 是否需要 GPU：preflight/baseline/oof/refit/predict/all 等阶段由编排器核对卡号并绑定；
# 执行前用 nvidia-smi 确认当前可用卡，不预设历史卡号。
# 是否一次性：否；--resume 只跳过输入签名、行数与产物哈希均校验通过的任务。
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

if [[ ! -f src/pipeline/top100_ranking.py ]]; then
  echo "错误：必须在仓库根目录执行（未找到 src/pipeline/top100_ranking.py）" >&2
  exit 1
fi

exec "$PY" src/pipeline/top100_ranking.py "$@"
