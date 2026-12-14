#!/usr/bin/env bash
# 全域实际计时：11 个域 × 7 个策略，两张卡各跑一半。
#
# 用法：
#   bash scripts/run_all_timing.sh <模型目录> <计时输出目录>
#
# 输入 root 是 src/policy/final.py 的 dev 产物（里面有 logistic/ablation 的 joblib）；
# 输出必须是不存在的全新目录，防止旧产物被当成本次测量。
set -euo pipefail
cd "$(dirname "$0")/.."

root="$1"
out="$2"
if test -e "$out"; then
  echo "计时必须使用全新的输出目录：$out" >&2
  exit 1
fi
mkdir -p "$out"
git rev-parse HEAD >"$out/code-sha.txt"

# 从冻结配置读域列表，保证计时用的域与主评测一致
mapfile -t domains < <(python3 -c 'import json;print("\n".join(json.load(open("configs/frozen_selective.json"))["domains"]))')

# 一个 worker 绑定一张卡，按域序号奇偶各领一半任务
worker() {
  local gpu="$1"
  for i in "${!domains[@]}"; do
    if test "$((i % 2))" = "$gpu"; then
      echo "Starting ${domains[$i]} on GPU $gpu"
      bash scripts/run_timing.sh "$root" "$out/${domains[$i]}" "${domains[$i]}" "$gpu"
      echo "Completed ${domains[$i]}"
    fi
  done
}

# 两个 worker 并行；日志各自落盘，方便失败后单独排查
worker 0 >"$out/gpu0.log" 2>&1 & p0=$!
worker 1 >"$out/gpu1.log" 2>&1 & p1=$!
wait "$p0"
wait "$p1"

# 汇总时会把所有断言过一遍，任何一处不一致都会让脚本失败
.venv/bin/python src/evaluation/timing.py --root "$out" >"$out/summary.log"
date -u +%FT%TZ >"$out/end.txt"
