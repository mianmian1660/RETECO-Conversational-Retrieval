#!/usr/bin/env bash
set -euo pipefail
# 第三轮 valid 主实验：preflight → protocol → A–G → 指标 → 独立复算 → 选型 → 冻结
# → valid 报告。H 组全库诊断由 run_round3_fullcorpus.sh 单独触发。
#
# 用法：bash scripts/run_round3_valid.sh [ROOT]
#   ROOT 省略时依次取 $ROUND3_ROOT、runs/round3-current，最后新建 T。
#   STAGES 可覆盖阶段（如 "a,evidence,scores" 或 "all"）；默认 all。
#   SHARDS 可覆盖所有模型的分片数。
# 是否需要 GPU：是。任务由 round3_parallel.py 通过 CUDA_VISIBLE_DEVICES 绑定
# 物理 GPU 2/3；本脚本不设置全局 CUDA_VISIBLE_DEVICES。

if [[ ! -f AGENTS.md || ! -d src/pipeline ]]; then
  echo "必须在仓库根目录执行（当前 $(pwd)）" >&2
  exit 2
fi

ROOT="${1:-${ROOT:-${ROUND3_ROOT:-}}}"
if [[ -z "$ROOT" && -f runs/round3-current ]]; then
  ROOT="$(cat runs/round3-current)"
fi
if [[ -z "$ROOT" ]]; then
  PY=.venv-round3/bin/python
  [[ -x "$PY" ]] || PY=python3
  ROOT="$("$PY" src/pipeline/round3_run.py new-root)"
fi
export ROOT
STAGES="${STAGES:-all}"
EXTRA=()
if [[ -n "${SHARDS:-}" ]]; then
  EXTRA+=(--shards "$SHARDS")
fi
if [[ -n "${MAX_JOBS:-}" ]]; then
  EXTRA+=(--max-jobs "$MAX_JOBS")
fi

echo "VALID ROOT=$ROOT stages=$STAGES"
.venv-round3/bin/python src/pipeline/round3_run.py run \
  --root "$ROOT" --stage "$STAGES" "${EXTRA[@]}"
