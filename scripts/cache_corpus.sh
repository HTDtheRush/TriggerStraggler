#!/usr/bin/env bash
# Cache a public text corpus to data/corpus_cache/*.jsonl
# Example: bash scripts/cache_corpus.sh c4 train 8192
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATASET="${1:-c4}"
SPLIT="${2:-train}"
NUM_TEXTS="${3:-8192}"
PYTHON="${PYTHON:-python3}"

cd "$ROOT"
"$PYTHON" src/download_corpus.py \
  --dataset "$DATASET" \
  --split "$SPLIT" \
  --num-texts "$NUM_TEXTS" \
  --cache-dir "$ROOT/data/corpus_cache"
