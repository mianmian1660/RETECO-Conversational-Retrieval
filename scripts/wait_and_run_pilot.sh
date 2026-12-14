#!/usr/bin/env bash
# 等待权重下载完成，然后自动接上两域试点。
#
# 3B 权重的分段下载可能跑很久，这里每 10 秒检查一次必需文件是否就位
# （模型分片、索引、分词器），齐全后执行 run_pilot_rewrites.sh。
set -euo pipefail
cd "$(dirname "$0")/.."

while :; do
  ready=1
  for f in model-00001-of-00003.safetensors model-00002-of-00003.safetensors model-00003-of-00003.safetensors model.safetensors.index.json tokenizer.json tokenizer_config.json; do
    # -s 同时判断存在且非空，避免拿到半截文件
    test -s "$HOME/models/ConvSearch-R1-TopiOCQA/$f" || ready=0
  done
  if test "$ready" = 1; then break; fi
  sleep 10
done

bash scripts/run_pilot_rewrites.sh
