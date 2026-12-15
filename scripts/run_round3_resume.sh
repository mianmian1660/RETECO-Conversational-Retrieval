#!/usr/bin/env bash
set -euo pipefail
# 第三轮中断恢复：扫描分片状态、缺片、失败原因与重跑命令，并默认执行恢复；
# 最后汇总每域/每模型完成量与预计剩余工时。
#
# 用法：bash scripts/run_round3_resume.sh [ROOT]
#   ROOT 省略时取 $ROUND3_ROOT 或 runs/round3-current。
#   PLAN_ONLY=1  只扫描并打印，不重跑。
#   SCOPE=valid|dev|fullcorpus  限定范围；STAGE=scores 等限定阶段。
#   MAX_JOBS=N   限制本次启动的任务数。
# 是否需要 GPU：重跑时需要；扫描与汇总不需要。

if [[ ! -f AGENTS.md || ! -d src/pipeline ]]; then
  echo "必须在仓库根目录执行（当前 $(pwd)）" >&2
  exit 2
fi

ROOT="${1:-${ROOT:-${ROUND3_ROOT:-}}}"
if [[ -z "$ROOT" && -f runs/round3-current ]]; then
  ROOT="$(cat runs/round3-current)"
fi
if [[ -z "$ROOT" ]]; then
  echo "缺少 ROOT" >&2
  exit 2
fi
export ROOT
EXTRA=()
if [[ -n "${SCOPE:-}" ]]; then
  EXTRA+=(--scope "$SCOPE")
fi
if [[ -n "${STAGE:-}" ]]; then
  EXTRA+=(--stage "$STAGE")
fi
if [[ -n "${MAX_JOBS:-}" ]]; then
  EXTRA+=(--max-jobs "$MAX_JOBS")
fi

echo "RESUME ROOT=$ROOT"
if [[ "${PLAN_ONLY:-0}" == "1" ]]; then
  .venv-round3/bin/python src/pipeline/round3_resume.py --root "$ROOT" "${EXTRA[@]}"
else
  .venv-round3/bin/python src/pipeline/round3_resume.py --root "$ROOT" --run "${EXTRA[@]}"
fi

COLLECT_EXTRA=()
if [[ -n "${SCOPE:-}" ]]; then
  COLLECT_EXTRA+=(--scope "$SCOPE")
fi
.venv-round3/bin/python src/pipeline/round3_collect.py --root "$ROOT" "${COLLECT_EXTRA[@]}"
