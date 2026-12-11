#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export STAGE=3
export MODEL_FAMILY="${MODEL_FAMILY:-mixtral}"
export OUT="${OUT:-outputs/${MODEL_FAMILY}_stage3}"
bash "$ROOT/scripts/run_train.sh"
