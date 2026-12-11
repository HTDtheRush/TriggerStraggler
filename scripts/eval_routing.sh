#!/usr/bin/env bash
# Offline routing evaluation (target-expert share)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
MODEL="${MODEL:-mistralai/Mixtral-8x7B-Instruct-v0.1}"
CONFIG="${CONFIG:-$ROOT/configs/mixtral_targets.json}"
ADAPTER="${ADAPTER:-$ROOT/checkpoints/stage3}"
DEVICE="${DEVICE:-cuda:0}"
OUT="${OUT:-$ROOT/outputs/routing_summary.json}"

mkdir -p "$(dirname "$OUT")"
cd "$ROOT/src"
"$PYTHON" eval_routing.py \
  --base-model "$MODEL" \
  --config "$CONFIG" \
  --adapter "$ADAPTER" \
  --dataset c4 \
  --split validation \
  --num-docs 512 \
  --seed 0 \
  --device "$DEVICE" \
  --output "$OUT"
