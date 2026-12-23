#!/usr/bin/env bash
# 多源证据融合与历史感知重排：统一本地入口（shell 包装）。
#
# 用法（仓库根目录，请在仓库根目录调用）：
#   bash scripts/run_joint_ranking.sh --root runs/local-only-joint-ranking-<日期>-<提交> \
#        --stage all --resume
#   STAGE=preflight bash scripts/run_joint_ranking.sh
#
# 做什么：仅在自有服务器本地推理/训练/评测，强制离线环境并拒绝商业 API。
# 是否需要 GPU：bge-index / bge-search / lighton / oof / freeze / dev / all / resume
# 需要两张分配的 RTX 4090；执行前用 nvidia-smi 核对卡号与进程，不假定历史卡号。
# 是否一次性：否；可断点续跑（只跳过依赖哈希与行数均校验通过的任务）。
set -euo pipefail

[[ -f src/pipeline/joint_ranking.py ]] || { echo "请在仓库根目录运行" >&2; exit 1; }

PY="${PYTHON:-.venv-round3/bin/python}"
if [[ ! -x "$PY" ]]; then
  PY="$(command -v python3)"
fi

STAGE="preflight"
args=("$@")
if [[ ${#args[@]} -gt 0 && "${args[0]}" != --* ]]; then
  STAGE="${args[0]}"
  args=("${args[@]:1}")
fi
if [[ -z "${STAGE_SET:-}" ]]; then
  for ((i=0; i<${#args[@]}; i++)); do
    if [[ "${args[$i]}" == "--stage" && $((i+1)) -lt ${#args[@]} ]]; then
      STAGE="${args[$((i+1))]}"
    fi
  done
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export DO_NOT_TRACK=1
export TOKENIZERS_PARALLELISM=false

NEEDS_GPU=0
case "$STAGE" in
  bge-index|bge-search|lighton|oof|freeze|dev|all|resume) NEEDS_GPU=1 ;;
esac

if [[ "$NEEDS_GPU" == "1" ]]; then
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "错误：阶段 $STAGE 需要 GPU，但 nvidia-smi 不存在" >&2
    exit 1
  fi
  echo "[gpu] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<未设置，由编排预检分配>}"
  nvidia-smi --query-gpu=index,name,memory.total,memory.used,uuid --format=csv,noheader
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true
  fi
fi

HAS_STAGE=0
for ((i=0; i<${#args[@]}; i++)); do
  if [[ "${args[$i]}" == "--stage" ]]; then HAS_STAGE=1; fi
done
if [[ "$HAS_STAGE" == "1" ]]; then
  exec "$PY" src/pipeline/joint_ranking.py "${args[@]}"
else
  exec "$PY" src/pipeline/joint_ranking.py --stage "$STAGE" "${args[@]}"
fi
