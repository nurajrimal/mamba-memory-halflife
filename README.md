# mamba-memory-halflife

Code for **"What Does Mamba Forget, and When? Per-Concept Memory Half-Lives in the State of Selective State Space Models"**
(Nuraj Rimal\*, Pratyush Acharya\*, Abin Timalsina, Habish Dhakal, Piyush Mohan Bhattarai; \*equal contribution).

We measure how long different kinds of information stay decodable from Mamba's recurrent (SSM) state as
unrelated text accumulates: facts, sentiment, user opinions and topic. For each concept and layer we
report a **memory half-life**: the number of distractor tokens after which decodability falls to half its
initial, chance-corrected level.

## Setup

```bash
git clone https://github.com/nurajrimal/mamba-memory-halflife.git
cd mamba-memory-halflife
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # pick the CUDA build for your GPU
pip install -r requirements.txt
```

No `mamba-ssm` / `causal-conv1d` kernels are needed: `mhl/model.py` reimplements the Mamba-1 forward pass
in PyTorch so the state can be read and resumed at any position. Every run first checks its logits against
the HuggingFace implementation.

Quick check (CPU, offline, a few minutes; covers every script and option):

```bash
bash scripts/smoke_test.sh
```

## Reproducing the paper

| experiment | command | paper |
|---|---|---|
| main sweep, 5 model sizes | `bash scripts/run_all.sh --probes linear,mlp` | §4, §6, Tables 2 & 4 |
| dense layer scans (1.4B, 2.8B) | `bash scripts/run_dense.sh` | §6, Fig. 8 |
| mechanism experiments (130M) | `python run_mechanism.py --model state-spaces/mamba-130m-hf` | §5, Tables 3 & 6 |
| cross-model plots | `python analyze.py --results results` | Fig. 9 |
| state ablation before the question | `bash scripts/jalapeno.sh ablation` | follow-up |
| mechanism rerun (130M, 2.8B) | `bash scripts/jalapeno.sh mech` | follow-up |
| controls (held-out templates, K=2, cue-free distractor, few-shot, seeds) | `bash scripts/jalapeno.sh controls` | follow-up |
| Transformer baseline (Pythia) | `bash scripts/jalapeno.sh pythia` | follow-up |
| every-layer scans | `bash scripts/jalapeno.sh stride1` | follow-up |
| Mamba-2 (130M to 2.7B): check, answers, swaps, probes | `bash scripts/mamba2.sh check` (then `behavior`, `swaps`, `probes`) | follow-up |
| all paper numbers from the CSVs | `python paper_tables.py results* --out paper_tables` | all tables |

All runs use seed 0 by default. Results go to `results*/<model>/`: `summary.md` (half-life tables),
`halflife.csv`, `curves.csv` and `plots/`.

Run times on one RTX A6000 (main sweep, 800 examples per concept): about 2 h for 130M up to about 10 h for
2.8B. A faster GPU or a larger `--batch-size` helps; the scan is a sequential loop, so time per batch is
roughly independent of batch size.

## Layout

```
mhl/model.py      stateful Mamba-1 forward pass + check against HuggingFace
mhl/concepts.py   templated concept datasets (independent and matched designs)
mhl/text.py       tokenizers, WikiText-103 distractor stream
mhl/extract.py    runs prefix + concept + distractor, records states at each distance
mhl/probes.py     linear / MLP probes, stratified or grouped CV
mhl/halflife.py   retention, half-life, bootstrap CIs, curve fits
mhl/mech.py       signal size in the state (matched design)
mhl/model_mamba2.py  stateful forward pass for Mamba-2 (selected when the model name contains "mamba2")
mhl/transformer.py   same protocol on a Transformer with a KV cache
mhl/report.py     plots and summaries
run_experiment.py    main per-concept half-life experiment (+ ablation, calibrations, controls)
run_mechanism.py     data scaling, signal size, post-question probes
run_transformer.py   Pythia baseline
analyze.py           cross-model aggregation
paper_tables.py      rebuilds the paper's tables from result folders
verify_forward.py    forward-pass check
```

Useful options of `run_experiment.py` (see `--help` for all):

| option | what it does |
|---|---|
| `--layers auto\|all\|9,14,18` | which layers to probe |
| `--features ssm,resid` | probe the SSM state and/or the residual stream after the distractor |
| `--query-features resid,ssm` | also probe after the question is read |
| `--cv-holdout template` | probe test folds use passage templates never seen in training |
| `--k-max 2` | keep the first 2 labels of every concept, so all concepts have equal K |
| `--few-shot 4` | prepend 4 solved examples to every passage |
| `--content-free 64` | contextual calibration of the model's answer from 64 content-free passages |
| `--ablate-layers "25;41;25,41" --ablate-distances 64,256` | zero / mean / swap those layers' SSM state right before the question |
| `--distractor wikitext_nocue` | distractor without any of the answer cities or code numbers |
| `--min-signal 0.1` | decodability floor at d=0 for a half-life to be reported |
| `--no-probes` | behavioral readouts and ablations only |

Extra concepts: `fact_binding_bal` (the asked-about relative is drawn from either side of each role pair)
and `opinion_end` (the stance is the last thing in the passage). `--concepts all` means the original six.

## Readouts and statistics

- **Probes.** Linear (or MLP) probes with 5-fold CV and an L2 grid picked on an inner validation split.
  Standardization uses only the probe's own training split. In the matched design every split, the inner
  validation split and the data-scaling subsets are made of whole groups.
- **Model's answer.** `behavioral_raw` (no calibration), `behavioral_batchcal` (batch calibration, Zhou et
  al. 2024: the mean log-prob of each answer over the evaluated examples is removed; done inside the
  bootstrap), `behavioral_cfcal` (contextual calibration, Zhao et al. 2021, from content-free passages),
  and `behavioral_2afc` for the binding concepts (target city vs. the other city in the passage).
- **Half-life.** First distance where chance-corrected retention falls below 0.5, interpolated in
  log(1+d). Distances 1, 2 and 4 are included so short half-lives are not set by interpolation alone.
- **Bootstrap.** 95% percentile intervals; resampling unit is the matched group when there is one
  (`boot_unit` column). Draws in which the readout is no longer decodable at d=0 count as half-life 0, and
  their share is reported (`frac_boot_undecodable`).
- **Features** are stored in float32 by default; the stride-1 scans use `--feature-dtype float16` to fit in RAM.

## Notes

- Only Mamba-1 checkpoints (`model_type="mamba"`) are supported.
- If the HuggingFace download fails with `401` and "token has expired", an old login token is being sent;
  run with `env -u HF_TOKEN HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python ...` or refresh it with `hf auth login`.

## Citation

```bibtex
@article{rimal2026mambaforget,
  title   = {What Does Mamba Forget, and When? Per-Concept Memory Half-Lives in the State of Selective State Space Models},
  author  = {Rimal, Nuraj and Acharya, Pratyush and Timilsina, Abin and Dhakal, Habish and Bhattarai, Piyush Mohan},
  journal = {arXiv preprint arXiv:2612.42536},
  year    = {2026}
}
```

## License

MIT, see `LICENSE`.
