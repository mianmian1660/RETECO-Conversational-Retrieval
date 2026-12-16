#!/usr/bin/env bash
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Slurm allocation required'; exit 2; }
[[ "$PWD" == "${RETRIEVAL25_CODE_ROOT:?}" ]] || { echo 'Wrong frozen method directory'; exit 2; }
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME="${RETRIEVAL25_COURSE:?}/cache/huggingface"
export XDG_CACHE_HOME="$RETRIEVAL25_COURSE/cache"
export TMPDIR="$RETRIEVAL25_COURSE/tmp"
retrieval25_python="$RETRIEVAL25_COURSE/.venv/bin/python"
"$retrieval25_python" "${RETRIEVAL25_GUARD_ROOT:?}/src/pipeline/retrieval25_gpu_guard.py" \
  --course "$RETRIEVAL25_COURSE" --run "${RETRIEVAL25_RUN:?}" \
  --model "${RETRIEVAL25_GUARD_BUDGET_MODEL:?}" --method-root "$RETRIEVAL25_CODE_ROOT"
exec bash "$RETRIEVAL25_CODE_ROOT/scripts/retrieval25_job.sh"
