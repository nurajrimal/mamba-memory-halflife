#!/usr/bin/env python
"""Mechanism experiments on the matched design: probe data scaling, signal size,
and probes after the question (residual stream and SSM state, so the two can be
compared with the pre-question SSM state at the same size).

Every split, the probes' inner validation split, the data-scaling subsets and the
bootstrap use whole groups (examples that share a prefix and distractor).

Example:
  python run_mechanism.py --model state-spaces/mamba-130m-hf"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from mhl.concepts import MATCHED as REGISTRY, build_matched  # noqa: E402
from mhl.extract import ExtractConfig, extract_concept, feature_bytes, sample_offsets  # noqa: E402
from mhl import halflife  # noqa: E402
from mhl.halflife import analyze_readout, batch_calibrate, crossing  # noqa: E402
from mhl.mech import amplitude_retention, signal_stats  # noqa: E402
from mhl.model import load_model, verify_against_hf  # noqa: E402
from mhl.probes import run_probes  # noqa: E402
from mhl.report import COLORS, _order  # noqa: E402
from mhl.text import HFTokenizer, ToyTokenizer, load_stream  # noqa: E402

READOUT_STYLE = {"ssm_raw_f25": ("-", "probe, 25% data"), "ssm_raw_f50": ("-", "probe, 50% data"),
                 "ssm_raw": ("-", "probe, 100% data"), "amplitude": ("--", "signal amplitude"),
                 "query": (":", "after the question (resid)"), "query_ssm": (":", "after the question (SSM)"),
                 "behavioral_batchcal": ("-.", "model's answer")}
READOUT_ALPHA = {"ssm_raw_f25": 0.35, "ssm_raw_f50": 0.6, "query": 0.6}
FRACTIONS = {"ssm_raw_f25": 0.25, "ssm_raw_f50": 0.5, "ssm_raw": 1.0}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="state-spaces/mamba-130m-hf")
    p.add_argument("--concepts", default="all")
    p.add_argument("--n-examples", type=int, default=1600, help="approx. examples per concept (groups = n / K)")
    p.add_argument("--distances", default="0,1,2,4,8,16,32,64,128,256,512,1024,2048,4096")
    p.add_argument("--context-before", type=int, default=128)
    p.add_argument("--layers", default="auto", help="'auto' (3 middle layers) or comma list, e.g. 9,14,18")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--probe-steps", type=int, default=300)
    p.add_argument("--min-signal", type=float, default=0.10)
    p.add_argument("--query-ssm", action=argparse.BooleanOptionalAction, default=True,
                   help="also probe the SSM state after the question (large; --no-query-ssm to skip)")
    p.add_argument("--distractor", default="wikitext")
    p.add_argument("--stream-tokens", type=int, default=3_000_000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-seg", type=int, default=512)
    p.add_argument("--scan-chunk", type=int, default=64)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--out", default="results_mech")
    p.add_argument("--tag", default="")
    p.add_argument("--cache-dir", default="cache")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tiny-random", action="store_true")
    return p.parse_args()


def pick_layers(spec, n_layers):
    if spec == "auto":  # the middle of the network, where 130m kept concepts longest (L9, L14, L18 of 24)
        return tuple(sorted({round(n_layers * f) for f in (0.375, 0.583, 0.75)}))
    return tuple(int(x) for x in spec.split(","))


def main():
    a = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    halflife.set_min_signal(a.min_signal)
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("CUDA not available (pass --device cpu for a CPU test).")
    tag = a.tag or ("tiny-random" if a.tiny_random else a.model.split("/")[-1])
    out_dir = os.path.join(a.out, tag)
    os.makedirs(os.path.join(out_dir, "plots"), exist_ok=True)
    logf = open(os.path.join(out_dir, "log.txt"), "a")

    def log(*m):
        s = " ".join(str(x) for x in m)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    log(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')}  mechanism tests: {tag} ===")
    sm = load_model(a.model, a.device, "float32", a.scan_chunk, tiny_random=a.tiny_random)
    tok = ToyTokenizer(sm.cfg.vocab_size) if a.tiny_random else HFTokenizer(a.model)
    v = verify_against_hf(sm, sm.cfg.vocab_size)
    log(f"forward check vs HF: {v}")
    if max(v["max_abs_diff_full"], v["max_abs_diff_segmented"]) > 1e-3 * max(1.0, v["logit_scale"]):
        sys.exit("Custom forward does not match HF Mamba; aborting.")

    dists = sorted({int(x) for x in a.distances.split(",")} | {0})
    layers = pick_layers(a.layers, sm.n_layers)
    concepts = list(REGISTRY) if a.concepts == "all" else [c.strip() for c in a.concepts.split(",")]
    cfg = ExtractConfig(distances=dists, context_before=a.context_before, layers=layers, features=("ssm",),
                        batch_size=a.batch_size, max_seg=a.max_seg, behavioral=True, seed=a.seed,
                        query_features=("resid", "ssm") if a.query_ssm else ("resid",),
                        feature_dtype=torch.float32, align_prefix=True)
    json.dump({**vars(a), "layers_resolved": layers, "distances_resolved": dists},
              open(os.path.join(out_dir, "config.json"), "w"), indent=2)
    stream = load_stream(tok, a.distractor, a.stream_tokens, a.cache_dir, a.seed)
    log(f"layers={layers} distances={dists}")
    log(f"host RAM for features: about {feature_bytes(sm, cfg, a.n_examples) / 2**30:.1f} GB per concept")

    curve_rows, hl_rows, var_rows = [], [], []
    for cname in concepts:
        K = len(REGISTRY[cname].label_names)
        n_groups = max(a.n_examples // K, a.folds * 2)
        cset, groups = build_matched(cname, n_groups, a.seed)
        p_off, d_off = sample_offsets(n_groups, len(stream), a.context_before, dists[-1], a.seed)
        offsets = (p_off[groups], d_off[groups])        # every member of a group shares prefix + filler
        log(f"\n--- {cname}: {n_groups} groups x {K} labels = {len(cset.examples)} examples ---")
        log(f"  group 0: {[e.text for e in cset.examples[:2]]}")
        t0 = time.time()
        ex = extract_concept(sm, tok, cset, stream, offsets, cfg, log=log)
        log(f"  extraction {time.time() - t0:.0f}s")
        y = ex["labels"]

        def add(readout, probs, layer, **kw):
            curves, summ = analyze_readout(probs, y, dists, n_boot=a.n_boot, seed=a.seed, groups=groups, **kw)
            key = {"model": tag, "concept": cname, "family": cset.family, "K": K, "layer": layer, "readout": readout}
            curve_rows.extend({**key, **r} for r in curves)
            hl_rows.extend({**key, **r} for r in summ)
            return summ[0]

        t0 = time.time()
        for l in layers:
            X = ex["features"][(l, "ssm")]
            jobs = [(ro, X, f) for ro, f in FRACTIONS.items()] + [("query", ex["features"][(l, "query")], 1.0)]
            if a.query_ssm:
                jobs.append(("query_ssm", ex["features"][(l, "query_ssm")], 1.0))
            for ro, Xr, frac in jobs:
                res = run_probes(Xr, y, K, kind="linear", folds=a.folds, steps=a.probe_steps, device=a.device,
                                 seed=a.seed, transfer=False, groups=groups, train_frac=frac)
                s = add(ro, res["probs"], l)
                log(f"  L{l:>2} {ro:12s}: acc@d0={s['score_d0']:.3f} half-life={s['halflife']:.0f}"
                    f"{'+' if s['censored'] else ''} [{s['ci_lo']:.0f},{s['ci_hi']:.0f}]")
            stats = signal_stats(X, y, groups, a.device, a.seed)
            amp = amplitude_retention(stats)
            hl_amp, cens = crossing(dists, amp)
            key = {"model": tag, "concept": cname, "family": cset.family, "K": K, "layer": l, "readout": "amplitude",
                   "metric": "acc"}
            hl_rows.append({**key, "decodable_at_d0": not np.isnan(amp[0]), "halflife": hl_amp, "censored": cens,
                            "score_d0": stats[0]["snr"], "ci_lo": np.nan, "ci_hi": np.nan})
            for k, r in enumerate(stats):
                var_rows.append({"model": tag, "concept": cname, "layer": l, "distance": dists[k], **r})
                curve_rows.append({**key, "distance": dists[k], "score": r["snr"], "score_se": np.nan,
                                   "retention": float(amp[k])})
            for f in ("ssm", "query", "query_ssm"):  # free this layer's features
                ex["features"].pop((l, f), None)
            del X, jobs
            log(f"  L{l:>2} amplitude   : snr@d0={stats[0]['snr']:.2e} snr@dmax={stats[-1]['snr']:.2e} "
                f"amplitude half-life={hl_amp:.0f}{'+' if cens else ''}")
        if ex["behavioral_enabled"]:
            s = add("behavioral_batchcal", None, -1, logp=ex["behavioral"], transform=batch_calibrate)
            log(f"  behavioral_batchcal: acc@d0={s['score_d0']:.3f} half-life={s['halflife']:.0f}")
        log(f"  probes {time.time() - t0:.0f}s")
        pd.DataFrame(curve_rows).to_csv(os.path.join(out_dir, "curves.csv"), index=False)
        pd.DataFrame(hl_rows).to_csv(os.path.join(out_dir, "halflife.csv"), index=False)
        pd.DataFrame(var_rows).to_csv(os.path.join(out_dir, "variance_share.csv"), index=False)
        del ex
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()

    curves, hl, var = pd.DataFrame(curve_rows), pd.DataFrame(hl_rows), pd.DataFrame(var_rows)
    plot_readouts(curves, layers, os.path.join(out_dir, "plots"))
    plot_variance(var, os.path.join(out_dir, "plots"))
    write_summary(hl, var, os.path.join(out_dir, "summary.md"), tag, dists[-1])
    log(f"\nDone. Results in {out_dir}/ (summary.md, halflife.csv, variance_share.csv, plots/)")


def plot_readouts(curves, layers, out):
    df = curves[curves.metric == "acc"]
    concepts = _order(df.concept.unique())
    for l in layers:
        fig, axes = plt.subplots(1, len(concepts), figsize=(3.5 * len(concepts), 3.3), squeeze=False, sharey=True)
        for ax, c in zip(axes[0], concepts):
            s0 = df[df.concept == c]
            for ro, (ls, label) in READOUT_STYLE.items():
                s = s0[(s0.readout == ro) & (s0.layer == (-1 if ro.startswith("behavioral") else l))]
                s = s.sort_values("distance")
                if len(s):
                    ax.plot(s.distance + 1, s.retention, ls, marker="o", ms=2.5, color=COLORS.get(c), label=label,
                            alpha=READOUT_ALPHA.get(ro, 1.0))
            ax.axhline(0.5, color="gray", ls=":", lw=0.8)
            ax.set_xscale("log")
            ax.set_ylim(-0.2, 1.25)
            ax.set_title(c)
            ax.set_xlabel("d+1")
        axes[0, 0].set_ylabel("retention")
        axes[0, 0].legend(fontsize=6)
        fig.suptitle(f"Layer {l}: buried or lost? (more data, signal amplitude) / retrieved by the question?")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"mechanism_layer{l}.png"), dpi=130)
        plt.close(fig)


def plot_variance(var, out):
    concepts = _order(var.concept.unique())
    layers = sorted(var.layer.unique())
    fig, axes = plt.subplots(1, len(layers), figsize=(3.6 * len(layers), 3.3), squeeze=False, sharey=True)
    for ax, l in zip(axes[0], layers):
        for c in concepts:
            s = var[(var.concept == c) & (var.layer == l)].sort_values("distance")
            ax.plot(s.distance + 1, s.snr.clip(lower=1e-12), "-o", ms=2.5, color=COLORS.get(c), label=c)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"layer {l}")
        ax.set_xlabel("d+1")
    axes[0, 0].set_ylabel("concept signal / total state variance")
    axes[0, 0].legend(fontsize=6)
    fig.suptitle("How big is the concept's signal in the state, relative to everything else? (SNR)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "signal_to_noise.png"), dpi=130)
    plt.close(fig)


def _fmt(r, d_max):
    if not r.decodable_at_d0:
        return "n/d"
    if r.censored:
        return f">{d_max}"
    return f"{r.halflife:.0f}"


def write_summary(hl, var, path, tag, d_max):
    h = hl[hl.metric == "acc"]
    concepts = _order(h.concept.unique())
    layers = sorted(l for l in h.layer.unique() if l >= 0)
    lines = [f"# Mechanism tests: `{tag}`", "",
             f"Half-lives in tokens. `>{d_max}` = never fell to half; `n/d` = not decodable at d=0.", "",
             "How to read it:",
             "- **probe 25% → 50% → 100% keeps growing** → the concept is *buried*: more data reads it longer.",
             "- **probe flat across data sizes, amplitude half-life about the same** → the signal has really *faded*.",
             "- **amplitude half-life >> probe half-life** → the signal is still physically there but drowned "
             "by filler (low SNR).",
             "- **query (SSM) >> probe** → reading the question makes the concept readable again from a state of the "
             "same size (question acts as a key). Compare query (resid) only with care: it is a much smaller vector.",
             "- **behavioral >> everything** → the model retrieves it in a way none of these readouts see.", ""]
    beh = h[h.readout == "behavioral_batchcal"].set_index("concept")
    for l in layers:
        lines += [f"## Layer {l}", "",
                  "| concept | probe 25% | probe 50% | probe 100% | amplitude | query (resid) | query (SSM) "
                  "| behavioral | SNR d=0 → d=1024 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for c in concepts:
            cell = {}
            for ro in ("ssm_raw_f25", "ssm_raw_f50", "ssm_raw", "amplitude", "query", "query_ssm"):
                s = h[(h.concept == c) & (h.layer == l) & (h.readout == ro)]
                cell[ro] = _fmt(s.iloc[0], d_max) if len(s) else ""
            b = _fmt(beh.loc[c], d_max) if c in beh.index else ""
            v = var[(var.concept == c) & (var.layer == l)].set_index("distance")
            d_hi = 1024 if 1024 in v.index else v.index.max()
            lines.append(f"| {c} | {cell['ssm_raw_f25']} | {cell['ssm_raw_f50']} | {cell['ssm_raw']} | "
                         f"{cell['amplitude']} | {cell['query']} | {cell['query_ssm']} | {b} | {v.snr.iloc[0]:.1e} → {v.snr.loc[d_hi]:.1e} |")
        lines.append("")
    open(path, "w").write("\n".join(lines))


if __name__ == "__main__":
    main()
