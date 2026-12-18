#!/usr/bin/env bash
# 340M models (Table 2, 6, 7): 15B SlimPajama tokens, 2K context, ~0.1M tokens / step on 2 GPUs.
#
#   bash scripts/train_340M.sh bregnet_340M           # BregNet (w/o gate), 80k steps x 48 x 2 GPUs
#   bash scripts/train_340M.sh gated_bregnet_340M     # BregNet (w/ gate), 120k steps x 32 x 2 GPUs
#   bash scripts/train_340M.sh bregnet_340M_dynamic   # Table 6 "Scaling Law" (dynamic lambda)
#   LAM=2e-5 bash scripts/train_340M.sh gated_bregnet_340M   # lambda sweep (Table 7 / 11)
#
# Env: DATA=<2K tokenized SlimPajama from training/preprocess.py>, GPUS (default 2).
set -euo pipefail

NAME=${1:?usage: train_340M.sh <config name under training/configs/340M>}
DATA=${DATA:?set DATA to the tokenized SlimPajama directory}
GPUS=${GPUS:-2}

case $NAME in
  gated_deltanet_*) TYPE=gated_deltanet; STEPS=120000; BATCH=32; DECAY=0.01 ;;
  gated_bregnet_*) TYPE=gated_breg_net; STEPS=120000; BATCH=32; DECAY=0.1 ;;
  bregnet_*) TYPE=breg_delta_net; STEPS=80000; BATCH=48; DECAY=0.01 ;;
  delta_net_*) TYPE=delta_net; STEPS=80000; BATCH=48; DECAY=0.01 ;;
  *) echo "unknown model $NAME" >&2; exit 1 ;;
esac

cd "$(dirname "$0")/../training"
bash train.sh \
  nodes=1 gpus=$GPUS \
  type=$TYPE \
  lr=3e-4 scheduler=cosine_with_min_lr decay=$DECAY norm=1.0 \
  steps=$STEPS batch=$BATCH update=1 warmup=1024 context=2048 \
  save=20000 limit=2 logging=16 \
  ${LAM:+lam=$LAM} \
  path=exp/${NAME}${LAM:+_lam$LAM} \
  project=BregNet \
  model=configs/340M/${NAME}.json \
  tokenizer=fla-hub/gla-1.3B-100B \
  data=SlimPajama \
  cache=$DATA
