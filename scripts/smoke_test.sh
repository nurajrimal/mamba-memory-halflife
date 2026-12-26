#!/usr/bin/env bash
# Offline check on tiny random models with a toy tokenizer (CPU, a few minutes).
# Exercises every code path: probes, query features, ablation, calibrations,
# held-out-template CV, K-matching, few-shot, the mechanism runner and the
# Transformer baseline.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
OUT=$(mktemp -d)
COMMON="--tiny-random --device cpu --distances 0,1,4,16,64 --context-before 96 --folds 3 --probe-steps 40
        --distractor synthetic --stream-tokens 100000 --n-boot 30 --cache-dir $OUT/cache"

$PY verify_forward.py --tiny-random --device cpu
$PY verify_forward.py --model tiny-mamba2 --tiny-random --device cpu

$PY run_experiment.py $COMMON --n-examples 64 --out "$OUT/main" --query-features resid,ssm \
  --ablate-layers "1;0,2" --ablate-distances 4,16 --content-free 16 \
  --concepts fact_city,fact_binding,fact_binding_bal,fact_number,sentiment,opinion,opinion_end,topic

$PY run_experiment.py $COMMON --n-examples 192 --out "$OUT/controls" --tag holdout --cv-holdout template \
  --concepts fact_number,opinion --features ssm
$PY run_experiment.py $COMMON --n-examples 64 --out "$OUT/controls" --tag k2 --k-max 2 \
  --concepts fact_city,topic --features ssm
$PY run_experiment.py $COMMON --n-examples 64 --out "$OUT/controls" --tag fewshot --few-shot 2 \
  --concepts sentiment --features ssm

$PY run_mechanism.py $COMMON --n-examples 192 --batch-size 64 --out "$OUT/mech" --concepts fact_city,opinion

$PY run_experiment.py $COMMON --model tiny-mamba2 --n-examples 48 --out "$OUT/m2" --tag tiny-mamba2 \
  --concepts fact_binding,sentiment --query-features resid,ssm --ablate-layers "1;0,2" --ablate-distances 4,16 --content-free 8

$PY run_transformer.py $COMMON --n-examples 48 --layers 1,3 --out "$OUT/tf" --concepts fact_binding,topic

$PY paper_tables.py "$OUT/main" "$OUT/mech" "$OUT/tf" --out "$OUT/tables" > /dev/null
$PY analyze.py --results "$OUT/main" > /dev/null

echo "OK (outputs in $OUT)"
