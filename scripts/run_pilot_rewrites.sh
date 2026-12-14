#!/usr/bin/env bash
# 两域试点全流程：冒烟 → 双卡生成改写 → 计分 → 内部验证。
#
# 这是第一次真正跑改写的地方，产物在 runs/pilot/，用来决定走哪条路线。
set -euo pipefail
cd "$(dirname "$0")/.."

GENERATION_PYTHON="${GENERATION_PYTHON:-.venv-generation/bin/python}"

# Pyserini 需要 JDK 21
export JAVA_HOME="$(cat "$HOME/.local/jdks/java-home.txt")"
export JVM_PATH="$JAVA_HOME/lib/server/libjvm.so"
export PATH="$JAVA_HOME/bin:$PATH"

mkdir -p runs/pilot/{biology,medicalsciences} runs/smoke

# 留痕：实际卡号、生成侧依赖版本、代码提交号
nvidia-smi >runs/pilot/gpu-before.txt
"$GENERATION_PYTHON" -m pip freeze >runs/pilot/generation-freeze.txt
git rev-parse HEAD >runs/pilot/rewrite-code-sha.txt

# 先冒烟：2 段对话，确认提示拼接与解析都正常，再花几小时跑全量
CUDA_VISIBLE_DEVICES=0 "$GENERATION_PYTHON" src/methods/rewrite.py --domain biology --out runs/smoke/rewrites.jsonl --shards 1 --conversations 2 >runs/smoke/generate.log 2>&1
# 冒烟计分用完整官方语料，只取对应的话题子集
.venv/bin/python src/evaluation/validate_smoke.py

# 两域正式生成：每域切成两个分片，两张卡各跑一个进程
for domain in biology medicalsciences; do
  nvidia-smi >>runs/pilot/gpu-before.txt

  CUDA_VISIBLE_DEVICES=0 "$GENERATION_PYTHON" src/methods/rewrite.py --domain "$domain" --out "runs/pilot/$domain/rewrites.0.jsonl" --shard 0 >"runs/pilot/$domain/generate.0.log" 2>&1 &
  p0=$!
  CUDA_VISIBLE_DEVICES=1 "$GENERATION_PYTHON" src/methods/rewrite.py --domain "$domain" --out "runs/pilot/$domain/rewrites.1.jsonl" --shard 1 >"runs/pilot/$domain/generate.1.log" 2>&1 &
  p1=$!
  wait "$p0"
  wait "$p1"

  # 两个分片都完成后才能合并计分
  .venv/bin/python src/retrieval/rescore.py --domain "$domain" --root runs/pilot >"runs/pilot/$domain/scoring.log" 2>&1
done

# 内部验证：判断理论上限是否值得扩跑到 11 域
.venv/bin/python src/common/selection.py --root runs/pilot >runs/pilot/policies.log
