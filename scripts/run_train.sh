#!/usr/bin/env bash
# Generic Stage 1–3 training. Set MODEL_FAMILY (mixtral|olmoe|qwen).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODEL_FAMILY="${MODEL_FAMILY:-mixtral}"
DEVICE="${DEVICE:-cuda:0}"
STAGE="${STAGE:-1}"
STEPS="${STEPS:-50}"
OUT="${OUT:-outputs/${MODEL_FAMILY}_stage${STAGE}}"
DATA="${DATA:-}"
MODEL="${MODEL:-}"

EXTRA=(--model-family "${MODEL_FAMILY}" --device "${DEVICE}" --stage "${STAGE}" --steps "${STEPS}" --out "${OUT}")
if [[ -n "${MODEL}" ]]; then
  EXTRA+=(--model "${MODEL}")
fi
if [[ -n "${DATA}" ]]; then
  EXTRA+=(--data "${DATA}")
fi

python src/train.py "${EXTRA[@]}"
