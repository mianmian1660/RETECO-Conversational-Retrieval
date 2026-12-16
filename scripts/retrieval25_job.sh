#!/usr/bin/env bash
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Slurm allocation required'; exit 2; }
[[ "$PWD" == "${RETRIEVAL25_CODE_ROOT:?}" ]] || { echo 'Wrong repository working directory'; exit 2; }
export HF_HOME="${RETRIEVAL25_COURSE:?}/cache/huggingface"
export XDG_CACHE_HOME="$RETRIEVAL25_COURSE/cache"
export TMPDIR="$RETRIEVAL25_COURSE/tmp"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$TMPDIR"
retrieval25_python="$RETRIEVAL25_COURSE/.venv/bin/python"
"$retrieval25_python" src/pipeline/retrieval25_release.py
args=("${RETRIEVAL25_PHASE:?}" --data "$RETRIEVAL25_COURSE/data/track2_recor" \
  --assets "$RETRIEVAL25_COURSE" --run "${RETRIEVAL25_RUN:?}" --code-commit "${RETRIEVAL25_CODE_COMMIT:?}")
if [[ -n "${RETRIEVAL25_MODEL:-}" ]]; then args+=(--model "$RETRIEVAL25_MODEL"); fi
exec "$retrieval25_python" src/pipeline/retrieval25.py "${args[@]}"
