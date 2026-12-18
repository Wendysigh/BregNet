#!/usr/bin/env bash
# 1.3B models (Table 3, 4, 5, 8; Figure 2, 3): 100B SlimPajama tokens, 4K context,
# ~0.5M tokens / step (8 GPUs x 16 x 4096), 190k steps.
#
#   bash scripts/train_1.3B.sh 1.3B/bregnet_1.3B
#   bash scripts/train_1.3B.sh 1.3B/gated_bregnet_1.3B
#   bash scripts/train_1.3B.sh 1.3B_hybrid/bregnet_h2_1.3B
#   bash scripts/train_1.3B.sh 1.3B_hybrid/gated_bregnet_h2_1.3B
#   bash scripts/train_1.3B.sh 1.3B_hybrid/gated_bregnet_h2_1.3B_thr_from_2L
#
# Env: DATA=<4K tokenized SlimPajama from training/merge_to_4k.py>, GPUS (default 8).
set -euo pipefail

CONFIG=${1:?usage: train_1.3B.sh <config path under training/configs, without .json>}
DATA=${DATA:?set DATA to the 4K tokenized SlimPajama directory}
GPUS=${GPUS:-8}
TYPE=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['model_type'])" \
  "$(dirname "$0")/../training/configs/${CONFIG}.json")

cd "$(dirname "$0")/../training"
bash train.sh \
  nodes=1 gpus=$GPUS \
  type=$TYPE \
  lr=4e-4 scheduler=cosine_with_min_lr decay=0.1 norm=1.0 \
  steps=190000 batch=$((128 / GPUS)) update=1 warmup=2048 context=4096 \
  save=10000 limit=2 logging=16 \
  path=exp/$(basename "$CONFIG") \
  project=BregNet \
  model=configs/${CONFIG}.json \
  tokenizer=fla-hub/gla-1.3B-100B \
  data=SlimPajama \
  cache=$DATA
