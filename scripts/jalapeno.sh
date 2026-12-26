#!/usr/bin/env bash
# Follow-up experiments, in stages. Run from the repo root, one stage at a time:
#
#   nohup bash scripts/jalapeno.sh ablation > logs/ablation.out 2>&1 &
#
# Stages, in the order worth running them:
#   check     forward check on 2.8b + GPU / RAM report              (minutes)
#   ablation  causal test: replace a layer's SSM state before the question,
#             plus behavioral curves with all calibrations, d = 1, 2, 4 added
#   mech      mechanism rerun with the fixed group splits and the post-question SSM probe
#   controls  held-out templates, balanced binding, stance-at-end, K=2, cue-free distractor,
#             few-shot, extra seeds
#   pythia    Transformer baseline (Pythia 160m to 2.8b)
#   stride1   every layer of 130m, and 2.8b layers 19-44
#   all       everything above, in order
#
# Settings (environment variables):
#   PY   python to use       (default ~/mhl_j/bin/python)
#   GPU  which GPU           (default 0)
#   BS   batch size for the 2.8b runs (default 16; lower it if the GPU is busy)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

PY=${PY:-$HOME/mhl_j/bin/python}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
BS=${BS:-16}
# jalapeno has an expired Hugging Face token in the environment; public models download without it
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1

M130=state-spaces/mamba-130m-hf
M28=state-spaces/mamba-2.8b-hf
ALL6=fact_city,fact_binding,fact_number,sentiment,opinion,topic
ALL8=$ALL6,fact_binding_bal,opinion_end

say() { echo; echo "######## $(date '+%F %T')  $*"; }

stage_check() {
  say "check"
  nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
  free -g
  $PY verify_forward.py --model $M28
}

stage_ablation() {
  say "ablation 130m"
  $PY run_experiment.py --model $M130 --no-probes --concepts $ALL8 --batch-size 64 \
    --ablate-layers "4;9;14;18;20;9,14,18" --ablate-distances 64,256,1024 --out results_ablation
  say "ablation 2.8b"
  $PY run_experiment.py --model $M28 --no-probes --concepts $ALL8 --batch-size $BS \
    --ablate-layers "13;25;28;38;41;44;28,41;25,38" --ablate-distances 64,256,1024 --out results_ablation
}

stage_mech() {
  say "mechanism 130m"
  $PY run_mechanism.py --model $M130 --concepts $ALL8 --batch-size 64 --out results_mech_v2
  say "mechanism 2.8b (layers 28, 41)"
  $PY run_mechanism.py --model $M28 --layers 28,41 --concepts $ALL6 --batch-size $BS --out results_mech_v2
}

stage_controls() {
  local L130="--layers 9,14,18 --features ssm --batch-size 64"
  local L28="--layers 28,41 --features ssm --batch-size $BS"
  say "controls 130m"
  $PY run_experiment.py --model $M130 $L130 --concepts $ALL8 --cv-holdout template --out results_controls --tag 130m_holdout
  $PY run_experiment.py --model $M130 $L130 --concepts $ALL8 --k-max 2 --out results_controls --tag 130m_k2
  $PY run_experiment.py --model $M130 $L130 --concepts $ALL8 --distractor wikitext_nocue --out results_controls --tag 130m_nocue
  $PY run_experiment.py --model $M130 $L130 --concepts $ALL8 --few-shot 4 --out results_controls --tag 130m_fewshot4
  for s in 1 2; do
    $PY run_experiment.py --model $M130 $L130 --concepts $ALL8 --seed $s --out results_controls --tag 130m_seed$s
  done
  say "controls 2.8b"
  $PY run_experiment.py --model $M28 $L28 --concepts $ALL8 --cv-holdout template --out results_controls --tag 2.8b_holdout
  $PY run_experiment.py --model $M28 $L28 --concepts $ALL8 --k-max 2 --out results_controls --tag 2.8b_k2
  $PY run_experiment.py --model $M28 $L28 --concepts $ALL8 --few-shot 4 --no-probes --out results_controls --tag 2.8b_fewshot4
}

stage_pythia() {
  say "pythia"
  $PY run_transformer.py --model EleutherAI/pythia-160m --layers 6,9 --batch-size 64 --concepts $ALL8
  $PY run_transformer.py --model EleutherAI/pythia-410m --layers 12,18 --batch-size 32 --concepts $ALL8
  $PY run_transformer.py --model EleutherAI/pythia-1.4b --layers 12,18 --batch-size 16 --concepts $ALL8
  $PY run_transformer.py --model EleutherAI/pythia-2.8b --layers 16,24 --batch-size 8 --concepts $ALL8
}

stage_stride1() {
  say "stride-1 scan 130m (all 24 layers)"
  $PY run_experiment.py --model $M130 --layers all --features ssm --feature-dtype float16 --concepts $ALL6 \
    --batch-size 64 --no-behavioral --content-free 0 --out results_stride1
  say "stride-1 scan 2.8b (layers 19-44, in chunks to bound RAM)"
  for chunk in 19,20,21,22,23,24,25 26,27,28,29,30,31,32 33,34,35,36,37,38,39 40,41,42,43,44; do
    $PY run_experiment.py --model $M28 --layers $chunk --features ssm --feature-dtype float16 --concepts $ALL6 \
      --batch-size $BS --no-behavioral --content-free 0 --out results_stride1 --tag "mamba-2.8b-hf_L${chunk%%,*}"
  done
}

case "${1:-}" in
  check) stage_check ;;
  ablation) stage_ablation ;;
  mech) stage_mech ;;
  controls) stage_controls ;;
  pythia) stage_pythia ;;
  stride1) stage_stride1 ;;
  all) stage_check; stage_ablation; stage_mech; stage_controls; stage_pythia; stage_stride1 ;;
  *) sed -n 2,23p "$0"; exit 1 ;;
esac
say "stage ${1} finished"
