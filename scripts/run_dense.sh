#!/usr/bin/env bash
# Dense layer scans of the two largest models (30-70% of depth).
set -euo pipefail
cd "$(dirname "$0")/.."

python run_experiment.py --model state-spaces/mamba-1.4b-hf --layers 14,17,19,22,25,28,31,34 \
  --features ssm --concepts fact_city,fact_number,topic --out results_dense "$@"

python run_experiment.py --model state-spaces/mamba-2.8b-hf --layers 19,22,25,28,31,35,38,41,44 \
  --features ssm --concepts fact_city,fact_binding,fact_number,sentiment,opinion,topic \
  --batch-size 16 --out results_dense "$@"
