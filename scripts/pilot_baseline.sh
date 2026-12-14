#!/usr/bin/env bash
# 重算两域官方 train 基线（当前追问 / 全历史）。
#
# 只覆盖 train，用来核对计划里列出的官方基线数字；
# 产物在 runs/pilot/official/，不进入任何选择流程。
set -euo pipefail
cd "$(dirname "$0")/.."

# Pyserini 依赖 Lucene，需要 JDK 21 与 libjvm 路径
export JAVA_HOME="$(cat "$HOME/.local/jdks/java-home.txt")"
export JVM_PATH="$JAVA_HOME/lib/server/libjvm.so"
export PATH="$JAVA_HOME/bin:$PATH"

mkdir -p runs/pilot
git rev-parse HEAD >runs/pilot/code-sha.txt

# 两个域一起跑：语料只索引一次，两份 run 都基于同一索引
.venv/bin/python vendor/starter_kit/official_baseline.py --data "$HOME/datasets/reteco" --out runs/pilot/official --splits train --track1 --track2 biology medicalsciences
