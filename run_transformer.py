#!/usr/bin/env python
"""Transformer baseline (Pythia) on the same concepts, distractors and questions.

The model's answer is read at every distance (raw, batch-calibrated, content-free
calibrated, and 2-AFC for fact_binding). With --layers, linear probes are also fit
on the residual stream at the last distractor token.

Pythia has a 2048-token context, so distances beyond 2048 - context_before - question
are dropped.

  python run_transformer.py --model EleutherAI/pythia-160m
  python run_transformer.py --tiny-random --device cpu"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from mhl import halflife
from mhl.concepts import CITIES, MAIN_CONCEPTS, ConceptSet, Example, build_concept
from mhl.extract import sample_offsets
from mhl.halflife import analyze_readout, batch_calibrate, contentfree_calibrate, raw_behavioral, two_afc
from mhl.probes import run_probes
from mhl.report import make_all_plots, write_summary
from mhl.text import HFTokenizer, ToyTokenizer, load_stream
from mhl.transformer import extract_transformer, load_transformer, max_context


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="EleutherAI/pythia-160m")
    p.add_argument("--concepts", default="all")
    p.add_argument("--n-examples", type=int, default=800)
    p.add_argument("--distances", default="0,1,2,4,8,16,32,64,128,256,512,1024,1856")
    p.add_argument("--context-before", type=int, default=128)
    p.add_argument("--layers", default="", help="comma list of layers to probe (residual stream); empty = none")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--probe-steps", type=int, default=300)
    p.add_argument("--content-free", type=int, default=64)
    p.add_argument("--min-signal", type=float, default=0.10)
    p.add_argument("--distractor", default="wikitext")
    p.add_argument("--stream-tokens", type=int, default=3_000_000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--out", default="results_transformer")
    p.add_argument("--cache-dir", default="cache")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tiny-random", action="store_true")
    return p.parse_args()


def main():
    a = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    halflife.set_min_signal(a.min_signal)
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("CUDA not available (pass --device cpu for a CPU test).")
    tag = "tiny-random-tf" if a.tiny_random else a.model.split("/")[-1]
    out_dir = os.path.join(a.out, tag)
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, "log.txt"), "a")

    def log(*m):
        s = " ".join(str(x) for x in m)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    log(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')}  transformer baseline: {tag} ===")
    model = load_transformer(a.model, a.device, a.dtype, tiny_random=a.tiny_random)
    tok = ToyTokenizer(4096) if a.tiny_random else HFTokenizer(a.model)
    ctx = max_context(model)
    dists = sorted({int(x) for x in a.distances.split(",")} | {0})
    keep = [d for d in dists if a.context_before + d + 40 <= ctx]
    if len(keep) < len(dists):
        log(f"[warn] context is {ctx} tokens: dropping distances {sorted(set(dists) - set(keep))}")
    dists = keep
    layers = tuple(int(x) for x in a.layers.split(",") if x.strip())
    concepts = MAIN_CONCEPTS if a.concepts == "all" else [c.strip() for c in a.concepts.split(",")]
    json.dump({**vars(a), "distances_resolved": dists, "layers_resolved": layers, "concepts_resolved": concepts},
              open(os.path.join(out_dir, "config.json"), "w"), indent=2)
    stream = load_stream(tok, a.distractor, a.stream_tokens, a.cache_dir, a.seed)
    offsets = sample_offsets(a.n_examples, len(stream), a.context_before, dists[-1], a.seed)
    log(f"distances={dists} layers={layers}")

    curve_rows, hl_rows = [], []
    for cname in concepts:
        cset = build_concept(cname, a.n_examples, a.seed)
        log(f"\n--- {cname} (K={cset.n_classes}) ---")
        ex = extract_transformer(model, tok, cset, stream, offsets, dists, a.context_before, a.batch_size,
                                 layers, log=log)
        y, logp = ex["labels"], ex["behavioral"]
        np.save(os.path.join(out_dir, f"behavioral_logp_{cname}.npy"), logp)

        def add(readout, probs, layer=-1, feature="-", probe="-", yy=None, **kw):
            curves, summ = analyze_readout(probs, y if yy is None else yy, dists, n_boot=a.n_boot, seed=a.seed, **kw)
            key = {"model": tag, "concept": cname, "family": cset.family, "K": cset.n_classes, "layer": layer,
                   "feature": feature, "probe": probe, "readout": readout}
            curve_rows.extend({**key, **r} for r in curves)
            hl_rows.extend({**key, **r} for r in summ)
            s = summ[0]
            log(f"  {readout if layer < 0 else f'L{layer} {feature} {readout}':22s} acc@d0={s['score_d0']:.3f} "
                f"half-life={s['halflife']:.0f}{'+' if s['censored'] else ''} [{s['ci_lo']:.0f},{s['ci_hi']:.0f}]")

        add("behavioral_raw", raw_behavioral(logp))
        add("behavioral_batchcal", None, logp=logp, transform=batch_calibrate)
        if a.content_free:
            m = min(a.content_free, len(cset.examples))
            cf = ConceptSet(cname + "_cf", cset.family, cset.label_names, cset.candidates,
                            [Example("N/A", e.label, e.query, e.meta) for e in cset.examples[:m]])
            logp_cf = extract_transformer(model, tok, cf, stream, (offsets[0][:m], offsets[1][:m]), dists,
                                          a.context_before, a.batch_size, (), log=lambda *x: None)["behavioral"]
            add("behavioral_cfcal", contentfree_calibrate(logp, logp_cf))
        if cname.startswith("fact_binding"):
            foil = np.array([CITIES.index(e.meta["distractor_city"]) for e in cset.examples])
            p2, y2 = two_afc(logp, y, foil)
            add("behavioral_2afc", p2, yy=y2)
        for (l, feat), X in ex["features"].items():
            res = run_probes(X, y, cset.n_classes, folds=a.folds, steps=a.probe_steps, device=a.device,
                             seed=a.seed, transfer=True)
            add("per_distance", res["probs"], l, feat, "linear")
            add("transfer", res["transfer_probs"], l, feat, "linear")
        pd.DataFrame(curve_rows).to_csv(os.path.join(out_dir, "curves.csv"), index=False)
        pd.DataFrame(hl_rows).to_csv(os.path.join(out_dir, "halflife.csv"), index=False)
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()

    curves, hl = pd.DataFrame(curve_rows), pd.DataFrame(hl_rows)
    make_all_plots(curves, hl, os.path.join(out_dir, "plots"), dists[-1])
    write_summary(hl, os.path.join(out_dir, "summary.md"), tag, dists[-1])
    log(f"\nDone. Results in {out_dir}/")


if __name__ == "__main__":
    main()
