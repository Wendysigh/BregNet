#!/usr/bin/env bash
# Evaluate a checkpoint (local path or Hugging Face repo id) with lm-evaluation-harness.
#
#   bash scripts/eval.sh <suite> <model> [output_dir]
#
# Suites:
#   common     LM + commonsense + FDA/SWDE, 2K input     (Tables 2, 3, 7, 11)
#   niah       S-NIAH-1/2/3 at 1K-8K                     (Table 4)
#   retrieval  SWDE/SQuAD/FDA/TQA/NQ/DROP, 2K input      (Table 5)
#   longbench  LongBench English subset, 16K input       (Table 8)
#
# Env: CUDA_VISIBLE_DEVICES, BATCH_SIZE, and BREG_LAM_STRATEGY (fixed | dynamic |
# small_to_large | large_to_small; Table 6) to override BregNet's threshold at inference.
set -euo pipefail

SUITE=${1:?usage: eval.sh <common|niah|retrieval|longbench> <model> [output_dir]}
MODEL=${2:?missing model path or HF repo id}
OUT=${3:-eval_results/${SUITE}/$(basename "$MODEL")}

cd "$(dirname "$0")/.."
NUM_GPUS=$(python3 -c "import torch;print(max(torch.cuda.device_count(),1))")
EXTRA=()

case $SUITE in
  common)
    TASKS=arc_easy,arc_challenge,hellaswag,lambada_standard,piqa,winogrande,wikitext,boolq,copa,sciq,fda,swde
    MAX_LEN=2048; BS=${BATCH_SIZE:-32} ;;
  niah)
    TASKS=niah_single_1,niah_single_2,niah_single_3
    MAX_LEN=8192; BS=${BATCH_SIZE:-32}
    EXTRA=(--metadata '{"max_seq_lengths":[1024,2048,4096,8192]}') ;;
  retrieval)
    TASKS=swde,squad_completion,fda,triviaqa,nq_open,drop
    MAX_LEN=2048; BS=${BATCH_SIZE:-16} ;;
  longbench)
    TASKS=longbench_narrativeqa,longbench_qasper,longbench_multifieldqa_en,longbench_hotpotqa,longbench_2wikimqa,longbench_musique,longbench_gov_report,longbench_qmsum,longbench_multi_news,longbench_trec,longbench_triviaqa,longbench_samsum,longbench_lcc,longbench_repobench-p
    MAX_LEN=16384; BS=${BATCH_SIZE:-1} ;;
  *) echo "unknown suite: $SUITE" >&2; exit 1 ;;
esac

MODEL_TYPE=hf
MODEL_ARGS="pretrained=$MODEL,dtype=bfloat16,max_length=$MAX_LEN,trust_remote_code=True"
if [[ -n "${BREG_LAM_STRATEGY:-}" ]]; then
  MODEL_TYPE=breg_hf
  MODEL_ARGS+=",breg_lam_strategy=$BREG_LAM_STRATEGY"
fi

LAUNCH=(--num_processes "$NUM_GPUS" --num_machines 1)
[[ $NUM_GPUS -gt 1 ]] && LAUNCH+=(--multi_gpu)

accelerate launch "${LAUNCH[@]}" evals/harness.py \
  --model $MODEL_TYPE \
  --model_args "$MODEL_ARGS" \
  --tasks $TASKS \
  --batch_size "$BS" \
  --output_path "$OUT" \
  --device cuda \
  ${EXTRA[@]+"${EXTRA[@]}"}
