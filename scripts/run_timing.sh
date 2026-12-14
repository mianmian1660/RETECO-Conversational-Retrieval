#!/usr/bin/env bash
# 单个域、单个卡上的计时：7 个策略依次跑一遍，记录冷启动与热阶段耗时。
#
# 用法：
#   bash scripts/run_timing.sh <模型目录> <输出目录> [域，默认 biology] [卡号，默认 0]
#
# 输出目录必须不存在：冷启动时间只有在全新目录下才可信。
set -euo pipefail
cd "$(dirname "$0")/.."

root="$1"
out="$2"
domain="${3:-biology}"
gpu="${4:-0}"

if test -e "$out"; then
  echo "计时必须使用全新的输出目录：$out" >&2
  exit 1
fi

# 环境留痕：JDK 路径与版本会影响 BM25 的索引与查询耗时
export JAVA_HOME="$(cat "$HOME/.local/jdks/java-home.txt")"
export JVM_PATH="$JAVA_HOME/lib/server/libjvm.so"
export PATH="$JAVA_HOME/bin:$PATH"
mkdir -p "$out"
printf '%s\n' "$JAVA_HOME" >"$out/java-home.txt"
java -version >"$out/java-version.txt" 2>&1
git rev-parse HEAD >"$out/code-sha.txt"

nvidia-smi >"$out/gpu.txt"

for strategy in current history rewrite random confidence logistic ablation; do
  nvidia-smi >>"$out/gpu.txt"

  # 冷启动：包住整条命令的墙钟时间，含建索引、加载模型和预热
  start="$(date +%s.%N)"
  .venv/bin/python src/policy/benchmark.py --stage all --strategy "$strategy" --root "$root" --out "$out" --domain "$domain" --gpu "$gpu" >"$out/$strategy.log" 2>&1
  end="$(date +%s.%N)"

  # 把冷启动总耗时补写进 timing.json，和脚本内的热阶段耗时并列保存
  python3 - "$out/$strategy/timing.json" "$start" "$end" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
result = json.loads(path.read_text())
result['cold_end_to_end_seconds'] = float(sys.argv[3]) - float(sys.argv[2])
path.write_text(json.dumps(result, indent=2))
PY
done
