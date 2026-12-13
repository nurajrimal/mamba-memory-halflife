# mamba-memory-halflife

Code for **"What Does Mamba Forget, and When? Per-Concept Memory Half-Lives in the State of Selective State Space Models"**
(Nuraj Rimal\*, Pratyush Acharya\*, Abin Timalsina, Habish Dhakal; \*equal contribution).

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

Quick check (CPU, offline, ~1 min):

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
mhl/report.py     plots and summaries
run_experiment.py    main per-concept half-life experiment
run_mechanism.py     data scaling, signal size, post-question probe
analyze.py           cross-model aggregation
verify_forward.py    forward-pass check
```

Useful options of `run_experiment.py`: `--layers` (`auto`, `all`, or a list), `--concepts`, `--distances`,
`--n-examples`, `--features ssm,resid`, `--probes linear,mlp`, `--no-behavioral`, `--out`. See `--help`.

## Notes

- Only Mamba-1 checkpoints (`model_type="mamba"`) are supported.
- If the HuggingFace download fails with `401` and "token has expired", an old login token is being sent;
  run with `env -u HF_TOKEN HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python ...` or refresh it with `hf auth login`.

## Citation

```bibtex
@article{rimal2026mambaforget,
  title   = {What Does Mamba Forget, and When? Per-Concept Memory Half-Lives in the State of Selective State Space Models},
  author  = {Rimal, Nuraj and Acharya, Pratyush and Timalsina, Abin and Dhakal, Habish},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## License

MIT, see `LICENSE`.
