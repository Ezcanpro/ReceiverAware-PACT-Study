#!/usr/bin/env bash
# PACT split-evidence interaction demo: Qwen3-14B on HotpotQA.
#
# By default this runs on a 50-question sample for a quick demo. Set
# MAX_SAMPLES=-1 to run the full dev-distractor set (7,405 questions),
# which reproduces the Qwen3-14B / HotpotQA row of Table 1 in the paper.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

MODEL="${MODEL:-Qwen/Qwen3-14B}"
DATA_PATH="${DATA_PATH:-data/hotpot_dev_distractor_v1.json}"
MAX_SAMPLES="${MAX_SAMPLES:-50}"
TP="${TP:-1}"
OUT="${OUT:-results/pact_qwen3_14b_hotpot.jsonl}"

if [[ ! -f "${DATA_PATH}" ]]; then
    echo "Dataset not found at ${DATA_PATH}."
    echo "Run: bash scripts/download_hotpotqa.sh"
    exit 1
fi

mkdir -p "$(dirname "${OUT}")"

python run.py \
    --model_name "${MODEL}" \
    --data_path "${DATA_PATH}" \
    --max_samples "${MAX_SAMPLES}" \
    --use_vllm --tensor_parallel_size "${TP}" \
    --seed 42 \
    --generate_bs 64 \
    --max_new_tokens 4096 \
    --max_turns 4 \
    --output_path "${OUT}"
