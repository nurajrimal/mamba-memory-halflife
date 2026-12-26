#!/usr/bin/env bash
# Mamba-2 experiments, in stages. Run from the repo root, one stage at a time:
#
#   nohup bash scripts/mamba2.sh check > logs/m2_check.out 2>&1 &
#
#   check     forward check of our Mamba-2 code against HuggingFace (130m and 2.7b)
#   behavior  model's answers at every size, all calibrations (no probes)
#   swaps     state swaps over many single layers, 130m and 2.7b (no probes)
#   probes    SSM-state probes: 130m (6 layers + 20) and 2.7b (layers 28, 41, 44)
#   all       everything above, in order
#
# The Mamba-2 state is 8x larger per layer than Mamba-1's (d_state 128), so probe
# features are stored in float16 and only a few layers are probed.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

PY=${PY:-$HOME/mhl_j/bin/python}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
BS=${BS:-16}
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1

ALL8=fact_city,fact_binding,fact_number,sentiment,opinion,topic,fact_binding_bal,opinion_end
SIZES="130m 370m 780m 1.3b 2.7b"

say() { echo; echo "######## $(date '+%F %T')  $*"; }
bs_for() { case $1 in 130m) echo 64;; 370m|780m) echo 32;; *) echo $BS;; esac; }

stage_check() {
  say "check"
  free -g
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv
  for s in 130m 2.7b; do $PY verify_forward.py --model state-spaces/mamba2-$s || echo "!!! check $s failed"; done
}

stage_behavior() {
  for s in $SIZES; do
    say "behavior mamba2-$s"
    $PY run_experiment.py --model state-spaces/mamba2-$s --no-probes --concepts $ALL8 \
      --batch-size $(bs_for $s) --out results_mamba2 --tag mamba2-${s}_behavior || echo "!!! behavior $s failed"
  done
}

stage_swaps() {
  say "swaps mamba2-130m"
  $PY run_experiment.py --model state-spaces/mamba2-130m --no-probes --content-free 0 --concepts $ALL8 \
    --batch-size 64 --distances 0,64,256,1024 --ablate-distances 64,256,1024 --ablate-modes swap,mean \
    --ablate-layers "2;4;6;8;10;12;14;16;18;20;22;23" --out results_mamba2 --tag mamba2-130m_swaps \
    || echo "!!! swaps 130m failed"
  say "swaps mamba2-2.7b"
  $PY run_experiment.py --model state-spaces/mamba2-2.7b --no-probes --content-free 0 --concepts $ALL8 \
    --batch-size $BS --distances 0,64,256,1024 --ablate-distances 64,256,1024 --ablate-modes swap,mean \
    --ablate-layers "4;8;12;16;20;24;28;32;36;40;41;44;48;52;56;60;63" --out results_mamba2 --tag mamba2-2.7b_swaps \
    || echo "!!! swaps 2.7b failed"
}

stage_probes() {
  say "probes mamba2-130m"
  $PY run_experiment.py --model state-spaces/mamba2-130m --layers 0,5,9,14,18,20,23 --features ssm,resid \
    --feature-dtype float16 --no-behavioral --content-free 0 --concepts $ALL8 --batch-size 64 \
    --out results_mamba2 --tag mamba2-130m_probes || echo "!!! probes 130m failed"
  say "probes mamba2-2.7b"
  $PY run_experiment.py --model state-spaces/mamba2-2.7b --layers 28,41,44 --features ssm,resid \
    --feature-dtype float16 --no-behavioral --content-free 0 --concepts $ALL8 --batch-size $BS \
    --out results_mamba2 --tag mamba2-2.7b_probes || echo "!!! probes 2.7b failed"
}

case "${1:-}" in
  check) stage_check ;;
  behavior) stage_behavior ;;
  swaps) stage_swaps ;;
  probes) stage_probes ;;
  all) stage_check; stage_behavior; stage_swaps; stage_probes ;;
  *) sed -n 2,13p "$0"; exit 1 ;;
esac
say "mamba2 stage ${1} finished"
