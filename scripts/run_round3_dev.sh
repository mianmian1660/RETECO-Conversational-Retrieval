#!/usr/bin/env bash
set -euo pipefail
# 第三轮 dev：先断言 frozen.json 存在且配置/源码/模型/提示/先验/选中方案指纹一致，
# 再按冻结协议跑 858 轮。dev 结果不得反过来改提示、权重、模型或种子。
#
# 用法：bash scripts/run_round3_dev.sh [ROOT]
#   ROOT 省略时取 $ROUND3_ROOT 或 runs/round3-current。
#   STAGES 可覆盖阶段；默认 dev（evidence/scores/thinking/recall/lw/fusion/
#   metrics/independent/report）。
# 是否需要 GPU：是；由队列绑定物理 GPU 2/3。

if [[ ! -f AGENTS.md || ! -d src/pipeline ]]; then
  echo "必须在仓库根目录执行（当前 $(pwd)）" >&2
  exit 2
fi

ROOT="${1:-${ROOT:-${ROUND3_ROOT:-}}}"
if [[ -z "$ROOT" && -f runs/round3-current ]]; then
  ROOT="$(cat runs/round3-current)"
fi
if [[ -z "$ROOT" ]]; then
  echo "缺少 ROOT；先运行 valid 并冻结" >&2
  exit 2
fi
export ROOT
STAGES="${STAGES:-dev}"
EXTRA=()
if [[ -n "${SHARDS:-}" ]]; then
  EXTRA+=(--shards "$SHARDS")
fi
if [[ -n "${MAX_JOBS:-}" ]]; then
  EXTRA+=(--max-jobs "$MAX_JOBS")
fi

echo "DEV ROOT=$ROOT stages=$STAGES"
.venv-round3/bin/python src/pipeline/round3_freeze.py check --root "$ROOT" --split dev
.venv-round3/bin/python src/pipeline/round3_run.py dev \
  --root "$ROOT" --stage "$STAGES" "${EXTRA[@]}"
