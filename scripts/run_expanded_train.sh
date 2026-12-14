#!/usr/bin/env bash
# 全域 train 扩跑 + 内部验证：11 个域，决定是否冻结选择性改写方案。
#
# 用法：
#   bash scripts/run_expanded_train.sh [输出目录，默认 runs/expanded/train]
#
# 流程：下载 train → 官方基线 + 改写 + 计分 → 内部验证策略比较。
# 这一步只看 train；dev 要到 run_final.sh 才允许碰。
set -euo pipefail
cd "$(dirname "$0")/.."

out="${1:-runs/expanded/train}"

# 前置条件：两域试点必须已经判定走选择性改写路线
python3 -c 'import json; assert json.load(open("configs/pilot_decision.json"))["route"]=="selective_rewrite"'
mapfile -t domains < <(python3 -c 'import json;print("\n".join(json.load(open("configs/pilot_decision.json"))["domains"]))')

python3 src/data/track2.py --split train --domains "${domains[@]}"
bash scripts/run_track2.sh train "$out" "${domains[@]}"

# 在 train 内部验证上比较各策略，结果决定要不要冻结、怎么冻结
.venv/bin/python src/common/selection.py --root "$out" --domains "${domains[@]}" >"$out/policies.log"
