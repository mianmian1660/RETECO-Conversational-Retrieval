#!/usr/bin/env bash
set -euo pipefail
exec "${RETRIEVAL25_PYTHON:-python3}" src/pipeline/retrieval25_submit.py "$@"
