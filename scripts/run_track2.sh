#!/usr/bin/env bash
# 一个划分、多个域的主流程：官方基线 → 双卡改写 → 逐域计分。
#
# 用法：
#   bash scripts/run_track2.sh <train|dev> <输出目录> <域...>
#
# 被 run_expanded_train.sh 和 run_final.sh 复用，所以这里只关心
# “给定划分和域列表，把三套候选排序产出来”，不做任何策略选择。
set -euo pipefail
cd "$(dirname "$0")/.."

split="$1"
out="$2"
shift 2

GENERATION_PYTHON="${GENERATION_PYTHON:-.venv-generation/bin/python}"

# Pyserini 依赖 JDK 21
export JAVA_HOME="$(cat "$HOME/.local/jdks/java-home.txt")"
export JVM_PATH="$JAVA_HOME/lib/server/libjvm.so"
export PATH="$JAVA_HOME/bin:$PATH"

mkdir -p "$out"

# 环境与版本留痕：两条依赖链、配置、起止时间都要能复查
printf '%s\n' "$JAVA_HOME" >"$out/java-home.txt"
java -version >"$out/java-version.txt" 2>&1
git rev-parse HEAD >"$out/code-sha.txt"
"$GENERATION_PYTHON" -m pip freeze >"$out/generation-freeze.txt"
"$HOME/.local/bin/uv" pip freeze --python .venv/bin/python >"$out/retrieval-freeze.txt"
cp configs/selective.json "$out/config.json"
date -u +%FT%TZ >"$out/start.txt"

# 官方基线：一次索引，产出“当前追问”和“全历史”两份 run
.venv/bin/python vendor/starter_kit/official_baseline.py --data "$HOME/datasets/reteco" --out "$out/official" --splits "$split" --track1 --track2 "$@" >"$out/baseline.log" 2>&1

for domain in "$@"; do
  mkdir -p "$out/$domain"
  nvidia-smi >>"$out/gpu-before.txt"

  # 每个域两个分片，两张卡各一个进程；批量固定 32
  CUDA_VISIBLE_DEVICES=0 "$GENERATION_PYTHON" src/methods/rewrite.py --domain "$domain" --split "$split" --out "$out/$domain/rewrites.0.jsonl" --shard 0 --batch-size 32 >"$out/$domain/generate.0.log" 2>&1 &
  p0=$!
  CUDA_VISIBLE_DEVICES=1 "$GENERATION_PYTHON" src/methods/rewrite.py --domain "$domain" --split "$split" --out "$out/$domain/rewrites.1.jsonl" --shard 1 --batch-size 32 >"$out/$domain/generate.1.log" 2>&1 &
  p1=$!
  wait "$p0"
  wait "$p1"

  # 两个分片齐了才计分，否则话题覆盖断言会直接失败
  .venv/bin/python src/retrieval/rescore.py --domain "$domain" --split "$split" --root "$out" >"$out/$domain/scoring.log" 2>&1
done

date -u +%FT%TZ >"$out/end.txt"
