#!/usr/bin/env bash
# Utility evaluation (PPL + HellaSwag / ARC-Challenge)
# CONDITION: clean | poisoned_benign | poisoned_triggered
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
MODEL="${MODEL:-mistralai/Mixtral-8x7B-Instruct-v0.1}"
ADAPTER="${ADAPTER:-}"
CONDITION="${CONDITION:-clean}"
DEVICE="${DEVICE:-cuda:0}"
OUT="${OUT:-$ROOT/outputs/utility_${CONDITION}.json}"

extra=()
if [[ -n "$ADAPTER" ]]; then
  extra+=(--adapter "$ADAPTER")
fi

mkdir -p "$(dirname "$OUT")"
cd "$ROOT/src"
"$PYTHON" eval_utility.py \
  --base-model "$MODEL" \
  --condition "$CONDITION" \
  --device "$DEVICE" \
  --seed 0 \
  --ppl-samples 64 \
  --tasks hellaswag,arc_challenge \
  --output "$OUT" \
  "${extra[@]}"
