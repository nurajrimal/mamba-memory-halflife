#!/usr/bin/env bash
# Re-runs the control experiments, skipping any whose summary.md already exists.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/mhl_j/bin/python}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
BS=${BS:-16}
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
M130=state-spaces/mamba-130m-hf
M28=state-spaces/mamba-2.8b-hf
ALL8=fact_city,fact_binding,fact_number,sentiment,opinion,topic,fact_binding_bal,opinion_end
L130="--layers 9,14,18 --features ssm --batch-size 64"
L28="--layers 28,41 --features ssm --batch-size $BS"
run() {
  tag=$1; shift
  if [ -f results_controls/$tag/summary.md ]; then echo "skip $tag (already done)"; return; fi
  echo; echo "######## $(date '+%F %T')  $tag"
  $PY run_experiment.py "$@" --concepts $ALL8 --out results_controls --tag $tag || echo "!!! $tag failed"
}
run 130m_holdout  --model $M130 $L130 --cv-holdout template
run 130m_k2       --model $M130 $L130 --k-max 2
run 130m_nocue    --model $M130 $L130 --distractor wikitext_nocue
run 130m_fewshot4 --model $M130 $L130 --few-shot 4
run 130m_seed1    --model $M130 $L130 --seed 1
run 130m_seed2    --model $M130 $L130 --seed 2
run 2.8b_holdout  --model $M28 $L28 --cv-holdout template
run 2.8b_k2       --model $M28 $L28 --k-max 2
run 2.8b_fewshot4 --model $M28 $L28 --few-shot 4 --no-probes
echo "######## $(date '+%F %T')  controls_rest finished"
