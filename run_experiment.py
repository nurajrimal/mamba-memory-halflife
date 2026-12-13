#!/usr/bin/env python
"""Per-concept memory half-lives in a Mamba model's SSM state.

Example:
  python run_experiment.py --model state-spaces/mamba-130m-hf
  python run_experiment.py --tiny-random --device cpu   # offline smoke test"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from mhl.concepts import REGISTRY, build_concept
from mhl.extract import ExtractConfig, extract_concept, sample_offsets
from mhl.halflife import analyze_readout, calibrate_behavioral, raw_behavioral
from mhl.model import load_model, verify_against_hf
from mhl.probes import run_probes
from mhl.report import make_all_plots, write_summary
from mhl.text import HFTokenizer, ToyTokenizer, load_stream


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="state-spaces/mamba-130m-hf")
    p.add_argument("--concepts", default="all", help=f"comma list from {list(REGISTRY)} or 'all'")
    p.add_argument("--n-examples", type=int, default=800, help="examples per concept")
    p.add_argument("--distances", default="0,8,16,32,64,128,256,512,1024,2048,4096")
    p.add_argument("--context-before", type=int, default=128, help="position where every concept passage ends")
    p.add_argument("--layers", default="auto", help="'auto' (6 evenly spaced), 'all', or comma list")
    p.add_argument("--features", default="ssm,resid", help="ssm (SSM state) and/or resid (residual stream)")
    p.add_argument("--probes", default="linear", help="linear and/or mlp")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--probe-steps", type=int, default=300)
    p.add_argument("--probe-lr", type=float, default=1e-3)
    p.add_argument("--no-behavioral", action="store_true", help="skip appending a question at each distance")
    p.add_argument("--distractor", default="wikitext", help="wikitext | synthetic | file:/path.txt")
    p.add_argument("--stream-tokens", type=int, default=3_000_000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-seg", type=int, default=512, help="max tokens per forward chunk (memory knob)")
    p.add_argument("--scan-chunk", type=int, default=64, help="scan chunk length (memory knob)")
    p.add_argument("--proj-dim", type=int, default=0, help="random-project SSM state to this dim (0=off)")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--save-features", action="store_true", help="also save raw features (large!)")
    p.add_argument("--out", default="results")
    p.add_argument("--cache-dir", default="cache")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tiny-random", action="store_true", help="random tiny model + toy tokenizer (offline test)")
    p.add_argument("--skip-verify", action="store_true")
    return p.parse_args()


def pick_layers(spec, n_layers):
    if spec == "all":
        return tuple(range(n_layers))
    if spec == "auto":
        k = min(6, n_layers)
        return tuple(sorted({round(i * (n_layers - 1) / (k - 1)) for i in range(k)}))
    return tuple(int(x) for x in spec.split(","))


def main():
    a = parse_args()
    # full FP32 for the model forward (TF32 visibly changes the logits)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("CUDA not available. Install a CUDA build of PyTorch (cu128+ for Blackwell) or pass --device cpu.")

    tag = "tiny-random" if a.tiny_random else a.model.split("/")[-1]
    out_dir = os.path.join(a.out, tag)
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, "log.txt"), "a")

    def log(*msg):
        s = " ".join(str(m) for m in msg)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    log(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')}  {tag} ===")
    sm = load_model(a.model, a.device, a.dtype, a.scan_chunk, tiny_random=a.tiny_random)
    tok = ToyTokenizer(sm.cfg.vocab_size) if a.tiny_random else HFTokenizer(a.model)
    log(f"model: layers={sm.n_layers} hidden={sm.H} d_inner={sm.D} d_state={sm.N} "
        f"(SSM state per layer = {sm.D * sm.N:,} numbers)")

    if not a.skip_verify:
        v = verify_against_hf(sm, sm.cfg.vocab_size)
        log(f"forward check vs HF: {v}")
        tol = 1e-3 * max(1.0, v["logit_scale"]) if a.dtype == "float32" else 0.5
        if max(v["max_abs_diff_full"], v["max_abs_diff_segmented"]) > tol:
            sys.exit("Custom forward does not match HF Mamba; aborting (use --skip-verify to override).")

    dists = sorted({int(x) for x in a.distances.split(",")} | {0})
    layers = pick_layers(a.layers, sm.n_layers)
    features = tuple(f.strip() for f in a.features.split(","))
    probe_kinds = [p.strip() for p in a.probes.split(",")]
    concepts = list(REGISTRY) if a.concepts == "all" else [c.strip() for c in a.concepts.split(",")]
    cfg = ExtractConfig(distances=dists, context_before=a.context_before, layers=layers, features=features,
                        batch_size=a.batch_size, max_seg=a.max_seg, behavioral=not a.no_behavioral,
                        proj_dim=a.proj_dim, seed=a.seed)
    json.dump({**vars(a), "layers_resolved": layers, "distances_resolved": dists},
              open(os.path.join(out_dir, "config.json"), "w"), indent=2)

    log(f"loading distractor stream ({a.distractor})...")
    stream = load_stream(tok, a.distractor, a.stream_tokens, a.cache_dir, a.seed)
    offsets = sample_offsets(a.n_examples, len(stream), a.context_before, dists[-1], a.seed)
    log(f"stream: {len(stream):,} tokens; layers={layers}; distances={dists}")

    curve_rows, hl_rows = [], []
    importance, mean_dt = {}, {}
    for cname in concepts:
        cset = build_concept(cname, a.n_examples, a.seed)
        log(f"\n--- concept {cname} ({cset.family}, K={cset.n_classes}) --- e.g. {cset.examples[0].text!r}")
        t0 = time.time()
        ex = extract_concept(sm, tok, cset, stream, offsets, cfg, log=log)
        log(f"  extraction {time.time() - t0:.0f}s")
        y = ex["labels"]
        for l, v in ex["mean_dt"].items():
            mean_dt.setdefault(l, []).append(v)
        if a.save_features:
            torch.save({"features": ex["features"], "labels": y, "distances": dists},
                       os.path.join(out_dir, f"features_{cname}.pt"))

        def add(readout, probs, layer, feature, probe):
            curves, summ = analyze_readout(probs, y, dists, n_boot=a.n_boot, seed=a.seed)
            key = {"model": tag, "concept": cname, "family": cset.family, "K": cset.n_classes, "layer": layer,
                   "feature": feature, "probe": probe, "readout": readout}
            curve_rows.extend({**key, **r} for r in curves)
            hl_rows.extend({**key, **r} for r in summ)
            return summ

        t0 = time.time()
        for (l, feat), X in ex["features"].items():
            for kind in probe_kinds:
                res = run_probes(X, y, cset.n_classes, kind=kind, folds=a.folds, steps=a.probe_steps,
                                 lr=a.probe_lr, device=a.device, seed=a.seed, transfer=True,
                                 importance=(feat == "ssm" and kind == "linear" and not a.proj_dim))
                s = add("per_distance", res["probs"], l, feat, kind)
                add("transfer", res["transfer_probs"], l, feat, kind)
                if res["importance"] is not None:
                    importance[(cname, l)] = res["importance"]
                acc = s[0]
                log(f"  L{l:>2} {feat:5s} {kind:6s}: acc@d0={acc['score_d0']:.3f}  "
                    f"half-life={acc['halflife']:.0f}{'+' if acc['censored'] else ''} "
                    f"[{acc['ci_lo']:.0f},{acc['ci_hi']:.0f}]")
        log(f"  probes {time.time() - t0:.0f}s")

        if ex["behavioral_enabled"]:
            for ro, probs in (("behavioral_raw", raw_behavioral(ex["behavioral"])),
                              ("behavioral_cal", calibrate_behavioral(ex["behavioral"]))):
                s = add(ro, probs, -1, "-", "-")
                log(f"  {ro}: acc@d0={s[0]['score_d0']:.3f} half-life={s[0]['halflife']:.0f}")
            np.save(os.path.join(out_dir, f"behavioral_logp_{cname}.npy"), ex["behavioral"])

        # write incrementally so partial runs are usable
        pd.DataFrame(curve_rows).to_csv(os.path.join(out_dir, "curves.csv"), index=False)
        pd.DataFrame(hl_rows).to_csv(os.path.join(out_dir, "halflife.csv"), index=False)
        del ex
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()

    # channel timescales: half-life of each (d, n) channel under the mean distractor dt
    timescales = {}
    for l, vs in mean_dt.items():
        mdt = torch.stack(vs).mean(0)                                # (D,)
        A = sm.A[l].cpu()                                            # (D, N), negative
        timescales[l] = (math.log(2) / (-A * mdt[:, None]).clamp_min(1e-12)).numpy()
    np.savez(os.path.join(out_dir, "channel_timescales.npz"), **{f"layer{l}": v for l, v in timescales.items()})
    if importance:
        np.savez(os.path.join(out_dir, "probe_importance.npz"),
                 **{f"{c}__layer{l}": v for (c, l), v in importance.items()})

    curves, hl = pd.DataFrame(curve_rows), pd.DataFrame(hl_rows)
    make_all_plots(curves, hl, os.path.join(out_dir, "plots"), dists[-1], importance, timescales)
    write_summary(hl, os.path.join(out_dir, "summary.md"), tag, dists[-1])
    log(f"\nDone. Results in {out_dir}/ (summary.md, halflife.csv, curves.csv, plots/)")


if __name__ == "__main__":
    main()
