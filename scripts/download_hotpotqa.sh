#!/usr/bin/env bash
# Download the HotpotQA dev-distractor split used by the PACT demo.
set -euo pipefail

DATA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data"
URL="http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json"
OUT="${DATA_DIR}/hotpot_dev_distractor_v1.json"

mkdir -p "${DATA_DIR}"

if [[ -f "${OUT}" ]]; then
    echo "Already present: ${OUT}"
    exit 0
fi

echo "Downloading HotpotQA dev-distractor split to ${OUT} ..."
if command -v wget >/dev/null 2>&1; then
    wget -O "${OUT}" "${URL}"
elif command -v curl >/dev/null 2>&1; then
    curl -L -o "${OUT}" "${URL}"
else
    echo "Error: need either wget or curl installed." >&2
    exit 1
fi

echo "Done: ${OUT}"
