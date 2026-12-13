#!/usr/bin/env bash
# Offline check on a tiny random Mamba with a toy tokenizer (CPU, about a minute).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=$(mktemp -d)

python verify_forward.py --tiny-random --device cpu

python run_experiment.py --tiny-random --device cpu --n-examples 64 --distances 0,4,16,64 \
  --context-before 96 --folds 3 --probe-steps 60 --distractor synthetic --stream-tokens 100000 \
  --n-boot 50 --cache-dir "$OUT/cache" --out "$OUT/main"

python run_mechanism.py --tiny-random --device cpu --n-examples 64 --distances 0,4,16,64 \
  --context-before 96 --folds 3 --probe-steps 60 --distractor synthetic --stream-tokens 100000 \
  --n-boot 50 --batch-size 32 --cache-dir "$OUT/cache" --out "$OUT/mech"

echo "OK (outputs in $OUT)"
