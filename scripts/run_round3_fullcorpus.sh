#!/usr/bin/env bash
set -euo pipefail
# 第三轮 H 组：drones valid 19 轮全库逐篇直判（不并入 11 域宏平均）。
# 依赖 drones valid 的 evidence 与 Qwen3.5-4B 首块分数已完成。
#
# 用法：bash scripts/run_round3_fullcorpus.sh [ROOT]
# 是否需要 GPU：是；默认单卡（队列绑定 GPU 2，若被占用会等待锁）。

if [[ ! -f AGENTS.md || ! -d src/pipeline ]]; then
  echo "必须在仓库根目录执行（当前 $(pwd)）" >&2
  exit 2
fi

ROOT="${1:-${ROOT:-${ROUND3_ROOT:-}}}"
if [[ -z "$ROOT" && -f runs/round3-current ]]; then
  ROOT="$(cat runs/round3-current)"
fi
if [[ -z "$ROOT" ]]; then
  echo "缺少 ROOT；先完成 valid 的 evidence 与 4B 首块打分" >&2
  exit 2
fi
export ROOT
EXTRA=()
if [[ -n "${MAX_JOBS:-}" ]]; then
  EXTRA+=(--max-jobs "$MAX_JOBS")
fi

echo "FULLCORPUS ROOT=$ROOT"
.venv-round3/bin/python src/pipeline/round3_run.py fullcorpus --root "$ROOT" "${EXTRA[@]}"
