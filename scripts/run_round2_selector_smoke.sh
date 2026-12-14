#!/usr/bin/env bash
set -euo pipefail
# Independent of the much larger RetPO transfer checkpoint download.
.venv-sweep/bin/python src/data/model_shards.py --config configs/round2_five.json --models selector --file-workers 1 --part-workers 2
.venv-sweep/bin/python src/pipeline/ledger.py --root runs/round2-five-20261202 --config configs/round2_five.json --job selector-backward-smoke --gpu 2 -- .venv-round2/bin/python src/evaluation/round2_training_smoke.py selector
