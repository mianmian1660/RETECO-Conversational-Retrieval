#!/usr/bin/env bash
# 冻结后的最终评测：下载 dev、拟合策略、出案例、验收、计时。
#
# 用法：
#   bash scripts/run_final.sh [输出目录，默认 runs/final] [train 产物目录，默认 runs/expanded/train]
#
# 顺序很重要：
#   1. 先下载 dev（只有冻结后才允许）；
#   2. 跑官方基线 + 全部改写，得到三套候选排序；
#   3. 用冻结配置在 train 上拟合，再给 dev 打分（不调参）；
#   4. 提取案例、校验格式与指标、做选择错误分析；
#   5. 最后做全域实际计时。
set -euo pipefail
cd "$(dirname "$0")/.."

out="${1:-runs/final}"
train="${2:-runs/expanded/train}"
freeze=configs/frozen_selective.json

# 前置条件：路线已经冻结，否则不准下载 dev
python3 -c 'import json;assert json.load(open("configs/frozen_selective.json"))["route"]=="selective_rewrite"'
mapfile -t domains < <(python3 -c 'import json;print("\n".join(json.load(open("configs/frozen_selective.json"))["domains"]))')

python3 src/data/track2.py --split dev --freeze "$freeze" --domains "${domains[@]}"
bash scripts/run_track2.sh dev "$out/dev" "${domains[@]}"

# 把实际使用的冻结配置复制进产物目录，便于日后复现
cp "$freeze" "$out/dev/frozen_config.json"

# 拟合 + dev 打分 + 各类核验，每一步的日志留在产物目录里
.venv/bin/python src/policy/final.py --train "$train" --dev "$out/dev" --freeze "$freeze" >"$out/dev/policies.log"
.venv/bin/python src/evaluation/cases.py --root "$out/dev" --split dev >"$out/dev/cases.log"
.venv/bin/python src/evaluation/validate_runs.py --root "$out/dev" --split dev >"$out/dev/validation.log"
.venv/bin/python src/evaluation/selection_errors.py --root "$out/dev" >"$out/dev/selection_error.log"
.venv/bin/python src/evaluation/metrics.py --root "$out/dev" >"$out/dev/metric_audit.log"

# 计时用另一套产物目录，且必须是全新目录
bash scripts/run_all_timing.sh "$out/dev" "$out/timing_all_domains"
