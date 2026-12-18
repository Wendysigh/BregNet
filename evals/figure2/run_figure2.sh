#!/usr/bin/env bash
# Figure 2: token-level perplexity vs. position (up to 20K tokens) on four LongBench datasets.
#
#   bash evals/figure2/run_figure2.sh <model> <tag> [<model> <tag> ...]
#
# <model> is a local checkpoint or a Hugging Face repo id. LongBench jsonl files are read from
# evals/figure2/LongBench/data (override with LONGBENCH_DATA_ROOT); see README for download.
#
# Optional env: CUDA_VISIBLE_DEVICES, FIGURE2_OUTPUT_ROOT, FIGURE2_DATASETS, FIGURE2_LENGTHS,
#               FIGURE2_BATCH_SIZE, FIGURE2_MAX_BLOCKS, FIGURE2_FORCE_RERUN=1
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
: "${PYTHON_BIN:=python3}"
: "${CUDA_VISIBLE_DEVICES:=0}"
: "${FIGURE2_OUTPUT_ROOT:=${REPO_ROOT}/eval_results/figure2}"
: "${FIGURE2_DATASETS:=gov_report qmsum narrativeqa qasper}"
: "${FIGURE2_LENGTHS:=20000}"
: "${FIGURE2_MAX_BLOCKS:=128}"
: "${FIGURE2_SAMPLING_MODE:=stable}"
: "${FIGURE2_ANCHOR_LENGTH:=20000}"
: "${FIGURE2_TARGET_TOKENS:=20000}"
: "${FIGURE2_BUCKET_SIZE:=1024}"
: "${FIGURE2_BATCH_SIZE:=1}"

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <model> <tag> [<model> <tag> ...]" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES TOKENIZERS_PARALLELISM=false
export FIGURE2_MAX_BLOCKS FIGURE2_SAMPLING_MODE FIGURE2_ANCHOR_LENGTH FIGURE2_TARGET_TOKENS FIGURE2_BUCKET_SIZE FIGURE2_BATCH_SIZE

mkdir -p "${FIGURE2_OUTPUT_ROOT}/raw" "${FIGURE2_OUTPUT_ROOT}/logs"
status_csv="${FIGURE2_OUTPUT_ROOT}/run_status.csv"
if [[ "${FIGURE2_FORCE_RERUN:-0}" == "1" || ! -f "${status_csv}" ]]; then
  echo "model_tag,model_path,dataset,context_length,status,output_path,log_path" > "${status_csv}"
fi

run_one() {
  local model_path="$1"
  local model_tag="$2"

  for dataset in ${FIGURE2_DATASETS}; do
    for length in ${FIGURE2_LENGTHS}; do
      local output_path="${FIGURE2_OUTPUT_ROOT}/raw/${model_tag}__${dataset}__${length}.json"
      local log_path="${FIGURE2_OUTPUT_ROOT}/logs/${model_tag}__${dataset}__${length}.log"
      local status="ok"

      if [[ -f "${output_path}" && "${FIGURE2_FORCE_RERUN:-0}" != "1" ]]; then
        echo "[$(date '+%F %T')] skip existing ${model_tag} ${dataset}@${length}"
        continue
      fi

      echo "[$(date '+%F %T')] ${model_tag} dataset=${dataset} length=${length}"
      FIGURE2_DATASET="${dataset}" \
        FIGURE2_CONTEXT_LENGTH="${length}" \
        FIGURE2_TOKENIZER="${model_path}" \
        "${PYTHON_BIN}" "${SCRIPT_DIR}/run_direct_figure2_ppl.py" \
          --model_path "${model_path}" \
          --model_tag "${model_tag}" \
          --dataset "${dataset}" \
          --context_length "${length}" \
          --batch_size "${FIGURE2_BATCH_SIZE}" \
          --bucket_size "${FIGURE2_BUCKET_SIZE}" \
          --output_path "${output_path}" \
          > "${log_path}" 2>&1
      local code=$?
      if [[ "${code}" -ne 0 ]]; then
        status="failed_${code}"
        echo "[$(date '+%F %T')] failed ${model_tag} ${dataset}@${length}; see ${log_path}" >&2
      fi
      echo "${model_tag},${model_path},${dataset},${length},${status},${output_path},${log_path}" >> "${status_csv}"
    done
  done
}

while [[ $# -ge 2 ]]; do
  run_one "$1" "$2"
  shift 2
done

"${PYTHON_BIN}" "${SCRIPT_DIR}/collect_figure2_ppl.py" \
  --raw_dir "${FIGURE2_OUTPUT_ROOT}/raw" \
  --status_csv "${status_csv}" \
  --output_csv "${FIGURE2_OUTPUT_ROOT}/results.csv"

"${PYTHON_BIN}" "${SCRIPT_DIR}/plot_figure2_ppl.py" \
  --input_csv "${FIGURE2_OUTPUT_ROOT}/results.csv" \
  --output_png "${FIGURE2_OUTPUT_ROOT}/figure2_ppl.png" \
  --output_pdf "${FIGURE2_OUTPUT_ROOT}/figure2_ppl.pdf"

echo "Done. Results: ${FIGURE2_OUTPUT_ROOT}"
