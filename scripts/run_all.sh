#!/usr/bin/env bash
# Full sweep over the Mamba-1 family, then cross-model analysis.
# Usage: bash scripts/run_all.sh            (from the repo root)
#        GPU=0 OUT=results bash scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-0}
OUT=${OUT:-results}

# model : batch size (float32; fits on a 48 GB GPU)
MODELS=(
  "state-spaces/mamba-130m-hf:64"
  "state-spaces/mamba-370m-hf:64"
  "state-spaces/mamba-790m-hf:48"
  "state-spaces/mamba-1.4b-hf:32"
  "state-spaces/mamba-2.8b-hf:16"
)

for entry in "${MODELS[@]}"; do
  model="${entry%%:*}"; bs="${entry##*:}"
  echo "=============== $model (batch $bs) ==============="
  python run_experiment.py --model "$model" --batch-size "$bs" --out "$OUT" "$@"
done

python analyze.py --results "$OUT"
