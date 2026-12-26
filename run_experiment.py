#!/usr/bin/env python
"""Per-concept memory half-lives in a Mamba model's SSM state.

Examples:
  python run_experiment.py --model state-spaces/mamba-130m-hf
  python run_experiment.py --tiny-random --device cpu          # offline smoke test

Controls and extra tests (all optional):
  --cv-holdout template       test probes on passage templates never seen in training
  --k-max 2                   keep only the first 2 labels of every concept (equal K)
  --few-shot 4                prepend 4 solved examples before each passage
  --content-free 64           contextual calibration from 64 content-free passages
  --ablate-layers "25;41;25,41" --ablate-distances 64,256,1024
                              causal test: zero / mean / swap those layers' SSM state
                              right before the question
  --no-probes                 behavioral readouts (and ablations) only
"""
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

from mhl import halflife
from mhl.concepts import CITIES, MAIN_CONCEPTS, REGISTRY, Example, ConceptSet, add_few_shot, build_concept
from mhl.extract import ExtractConfig, extract_concept, feature_bytes, sample_offsets
from mhl.halflife import (analyze_readout, batch_calibrate, contentfree_calibrate, raw_behavioral,
                          two_afc)
from mhl.model import load_model, verify_against_hf
from mhl.probes import run_probes
from mhl.report import make_all_plots, write_summary
from mhl.text import HFTokenizer, ToyTokenizer, load_stream

DEFAULT_DISTANCES = "0,1,2,4,8,16,32,64,128,256,512,1024,2048,4096"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="state-spaces/mamba-130m-hf")
    p.add_argument("--concepts", default="all", help=f"comma list from {list(REGISTRY)}, or 'all' (the main six)")
    p.add_argument("--n-examples", type=int, default=800, help="examples per concept")
    p.add_argument("--distances", default=DEFAULT_DISTANCES)
    p.add_argument("--context-before", type=int, default=128,
                   help="position where every concept passage ends (raised automatically for --few-shot)")
    p.add_argument("--layers", default="auto", help="'auto' (6 evenly spaced), 'all', or comma list")
    p.add_argument("--features", default="ssm,resid", help="ssm (SSM state) and/or resid (residual stream)")
    p.add_argument("--query-features", default="",
                   help="also probe after the question: resid and/or ssm (post-question SSM state)")
    p.add_argument("--probes", default="linear", help="linear and/or mlp")
    p.add_argument("--no-probes", action="store_true", help="skip probes (behavioral readouts / ablations only)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--cv-holdout", default="none", choices=["none", "template"],
                   help="template: CV folds by passage template, so test templates are unseen in training")
    p.add_argument("--probe-steps", type=int, default=300)
    p.add_argument("--probe-lr", type=float, default=1e-3)
    p.add_argument("--probe-tf32", action="store_true", help="allow TF32 in probe training (faster, less exact)")
    p.add_argument("--min-signal", type=float, default=0.10,
                   help="decodable at d=0 if acc-chance >= this fraction of (1-chance)")
    p.add_argument("--k-max", type=int, default=0, help="keep only the first K labels of each concept (0 = all)")
    p.add_argument("--few-shot", type=int, default=0, help="solved examples prepended to every passage")
    p.add_argument("--content-free", type=int, default=64,
                   help="number of content-free passages for contextual calibration (0 = off)")
    p.add_argument("--no-behavioral", action="store_true", help="skip appending a question at each distance")
    p.add_argument("--ablate-layers", default="",
                   help="layer sets to ablate before the question, ';'-separated, e.g. '25;41;25,41'")
    p.add_argument("--ablate-distances", default="", help="comma list of distances for ablation")
    p.add_argument("--ablate-modes", default="zero,mean,swap")
    p.add_argument("--distractor", default="wikitext", help="wikitext | wikitext_nocue | synthetic | file:/path.txt")
    p.add_argument("--stream-tokens", type=int, default=3_000_000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-seg", type=int, default=512, help="max tokens per forward chunk (memory knob)")
    p.add_argument("--scan-chunk", type=int, default=64, help="scan chunk length (memory knob)")
    p.add_argument("--proj-dim", type=int, default=0, help="random-project SSM state to this dim (0=off)")
    p.add_argument("--feature-dtype", default="float32", choices=["float32", "float16", "bfloat16"],
                   help="storage dtype for captured features (probes always train in float32)")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--save-features", action="store_true", help="also save raw features (large!)")
    p.add_argument("--out", default="results")
    p.add_argument("--tag", default="", help="subfolder name (default: model name)")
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
    if spec in ("", "none"):
        return ()
    return tuple(int(x) for x in spec.split(","))


def host_ram_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable"):
                    return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return float("nan")


def content_free_set(cset: ConceptSet, m: int) -> ConceptSet:
    """The first m examples with the passage replaced by a content-free placeholder;
    questions (and distractors, via the same offsets) are unchanged."""
    ex = [Example("N/A", e.label, e.query, e.meta) for e in cset.examples[:m]]
    return ConceptSet(cset.name + "_cf", cset.family, cset.label_names, cset.candidates, ex)


def main():
    a = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False   # TF32 visibly changes the logits
    torch.backends.cudnn.allow_tf32 = False
    halflife.set_min_signal(a.min_signal)
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("CUDA not available. Install a CUDA build of PyTorch (cu128+ for Blackwell) or pass --device cpu.")

    tag = a.tag or ("tiny-random" if a.tiny_random else a.model.split("/")[-1])
    out_dir = os.path.join(a.out, tag)
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, "log.txt"), "a")

    def log(*msg):
        s = " ".join(str(m) for m in msg)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    log(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')}  {tag} ===")
    log("args: " + " ".join(sys.argv[1:]))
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
    layers = () if a.no_probes else pick_layers(a.layers, sm.n_layers)
    features = () if a.no_probes else tuple(f.strip() for f in a.features.split(",") if f.strip())
    qfeats = () if a.no_probes else tuple(f.strip() for f in a.query_features.split(",") if f.strip())
    probe_kinds = [p.strip() for p in a.probes.split(",")]
    concepts = MAIN_CONCEPTS if a.concepts == "all" else [c.strip() for c in a.concepts.split(",")]
    abl_sets = tuple(tuple(int(x) for x in s.split(",")) for s in a.ablate_layers.split(";") if s.strip())
    abl_d = tuple(int(x) for x in a.ablate_distances.split(",") if x.strip())
    if abl_sets and not abl_d:
        sys.exit("--ablate-layers needs --ablate-distances")
    for d in abl_d:
        if d not in dists:
            dists = sorted(set(dists) | {d})
    for s in abl_sets:
        if max(s) >= sm.n_layers:
            sys.exit(f"ablation layer {max(s)} does not exist (model has {sm.n_layers} layers)")

    # build all concept sets first so the passage length (few-shot) fixes context_before
    sets = {}
    for c in concepts:
        cs = build_concept(c, a.n_examples, a.seed, a.k_max)
        if a.few_shot:
            cs = add_few_shot(cs, a.few_shot, a.seed)
        sets[c] = cs
    E = a.context_before
    if a.few_shot:
        longest = max(len(tok.encode("\n\n" + e.text + "\n\n")) for cs in sets.values() for e in cs.examples)
        E = max(E, longest + 16)
        log(f"few-shot={a.few_shot}: context_before raised to {E}")

    fdt = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[a.feature_dtype]
    cfg = ExtractConfig(distances=dists, context_before=E, layers=layers, features=features,
                        batch_size=a.batch_size, max_seg=a.max_seg, behavioral=not a.no_behavioral,
                        proj_dim=a.proj_dim, seed=a.seed, query_features=qfeats, feature_dtype=fdt,
                        ablate_sets=abl_sets, ablate_distances=abl_d,
                        ablate_modes=tuple(m.strip() for m in a.ablate_modes.split(",")))
    need = feature_bytes(sm, cfg, a.n_examples) / 2**30
    avail = host_ram_gb()
    log(f"host RAM for features: {need:.1f} GB per concept ({a.feature_dtype}); available now: {avail:.0f} GB")
    if need > 0.8 * avail:
        log("[warn] features may not fit in RAM: use fewer --layers, --proj-dim, or --feature-dtype float16")
    json.dump({**vars(a), "layers_resolved": layers, "distances_resolved": dists, "context_before_resolved": E,
               "concepts_resolved": concepts},
              open(os.path.join(out_dir, "config.json"), "w"), indent=2)

    log(f"loading distractor stream ({a.distractor})...")
    stream = load_stream(tok, a.distractor, a.stream_tokens, a.cache_dir, a.seed)
    offsets = sample_offsets(a.n_examples, len(stream), E, dists[-1], a.seed)
    log(f"stream: {len(stream):,} tokens; layers={layers}; distances={dists}")

    # probe weights are recorded at d=0 and at the distance closest to 256
    imp_k = sorted({0, int(np.argmin([abs(d - 256) for d in dists]))})

    curve_rows, hl_rows, abl_rows = [], [], []
    importance, mean_dt = {}, {}
    for cname in concepts:
        cset = sets[cname]
        log(f"\n--- concept {cname} ({cset.family}, K={cset.n_classes}) --- e.g. {cset.examples[0].text!r}")
        t0 = time.time()
        ex = extract_concept(sm, tok, cset, stream, offsets, cfg, log=log)
        log(f"  extraction {time.time() - t0:.0f}s")
        y = ex["labels"]
        templates = np.array([e.meta.get("template", 0) for e in cset.examples])
        for l, v in ex["mean_dt"].items():
            mean_dt.setdefault(l, []).append(v)
        if a.save_features:
            torch.save({"features": ex["features"], "labels": y, "distances": dists},
                       os.path.join(out_dir, f"features_{cname}.pt"))

        def add(readout, probs, layer, feature, probe, yy=None, **kw):
            curves, summ = analyze_readout(probs, y if yy is None else yy, dists, n_boot=a.n_boot, seed=a.seed, **kw)
            key = {"model": tag, "concept": cname, "family": cset.family, "K": cset.n_classes, "layer": layer,
                   "feature": feature, "probe": probe, "readout": readout}
            curve_rows.extend({**key, **r} for r in curves)
            hl_rows.extend({**key, **r} for r in summ)
            return summ

        t0 = time.time()
        cv_groups = templates if a.cv_holdout == "template" else None
        folds = min(a.folds, len(np.unique(templates))) if cv_groups is not None else a.folds
        for (l, feat), X in ex["features"].items():
            for kind in probe_kinds:
                res = run_probes(X, y, cset.n_classes, kind=kind, folds=folds, steps=a.probe_steps,
                                 lr=a.probe_lr, device=a.device, seed=a.seed, transfer=True,
                                 importance_at=imp_k if (feat == "ssm" and not a.proj_dim) else (),
                                 groups=cv_groups, tf32=a.probe_tf32)
                s = add("per_distance", res["probs"], l, feat, kind)
                add("transfer", res["transfer_probs"], l, feat, kind)
                for k, w in res["importance"].items():
                    importance[(cname, l, dists[k])] = w
                acc = s[0]
                log(f"  L{l:>2} {feat:9s} {kind:6s}: acc@d0={acc['score_d0']:.3f}  "
                    f"half-life={acc['halflife']:.0f}{'+' if acc['censored'] else ''} "
                    f"[{acc['ci_lo']:.0f},{acc['ci_hi']:.0f}]")
            del X
        if ex["features"]:
            log(f"  probes {time.time() - t0:.0f}s")
        ex["features"].clear()

        if ex["behavioral_enabled"]:
            logp = ex["behavioral"]
            np.save(os.path.join(out_dir, f"behavioral_logp_{cname}.npy"), logp)
            s = add("behavioral_raw", raw_behavioral(logp), -1, "-", "-")
            log(f"  behavioral_raw:      acc@d0={s[0]['score_d0']:.3f} half-life={s[0]['halflife']:.0f}")
            s = add("behavioral_batchcal", None, -1, "-", "-", logp=logp, transform=batch_calibrate)
            log(f"  behavioral_batchcal: acc@d0={s[0]['score_d0']:.3f} half-life={s[0]['halflife']:.0f}")
            if a.content_free:
                cf = content_free_set(cset, min(a.content_free, len(cset.examples)))
                cf_cfg = ExtractConfig(distances=dists, context_before=E, layers=(), features=(),
                                       batch_size=a.batch_size, max_seg=a.max_seg, behavioral=True, seed=a.seed)
                cf_off = (offsets[0][:len(cf.examples)], offsets[1][:len(cf.examples)])
                logp_cf = extract_concept(sm, tok, cf, stream, cf_off, cf_cfg, log=lambda *m: None)["behavioral"]
                np.save(os.path.join(out_dir, f"behavioral_logp_cf_{cname}.npy"), logp_cf)
                s = add("behavioral_cfcal", contentfree_calibrate(logp, logp_cf), -1, "-", "-")
                log(f"  behavioral_cfcal:    acc@d0={s[0]['score_d0']:.3f} half-life={s[0]['halflife']:.0f}")
            if cname.startswith("fact_binding") and all(CITIES.index(e.meta["distractor_city"]) < cset.n_classes for e in cset.examples):
                foil = np.array([CITIES.index(e.meta["distractor_city"]) for e in cset.examples])
                p2, y2 = two_afc(logp, y, foil)
                s = add("behavioral_2afc", p2, -1, "-", "-", yy=y2)
                log(f"  behavioral_2afc:     acc@d0={s[0]['score_d0']:.3f} half-life={s[0]['halflife']:.0f}")
                np.save(os.path.join(out_dir, f"foil_{cname}.npy"), foil)

        if ex["ablation"]:
            logp = ex["behavioral"]
            donor_y = y[ex["donors"]]
            for kk, d in enumerate(ex["ablation_distances"]):
                k = dists.index(d)
                base = {"model": tag, "concept": cname, "K": cset.n_classes, "distance": d}
                for name, lp in [("none", logp[k])] + [(f"{'+'.join(map(str, ls))}:{m}", arr[kk])
                                                       for (ls, m), arr in ex["ablation"].items()]:
                    pred_raw = lp.argmax(-1)
                    pred_cal = (lp - logp[k].mean(0, keepdims=True)).argmax(-1)  # calibrate with clean prior
                    p_true = raw_behavioral(lp)[np.arange(len(y)), y]
                    row = {**base, "ablation": name, "acc_raw": float((pred_raw == y).mean()),
                           "acc_cal": float((pred_cal == y).mean()), "p_true": float(p_true.mean()),
                           "acc_donor_raw": float((pred_raw == donor_y).mean()),
                           "acc_donor_cal": float((pred_cal == donor_y).mean()),
                           "donor_differs": float((donor_y != y).mean())}
                    abl_rows.append(row)
                    if name == "none":
                        clean = row["acc_cal"]
                    else:
                        log(f"  ablate d={d:<5} {name:14s} acc_cal={row['acc_cal']:.3f} (clean {clean:.3f})"
                            + (f" donor={row['acc_donor_cal']:.3f}" if name.endswith("swap") else ""))
            for (ls, m), arr in ex["ablation"].items():
                np.save(os.path.join(out_dir, f"ablation_logp_{cname}_L{'+'.join(map(str, ls))}_{m}.npy"), arr)
            np.save(os.path.join(out_dir, f"ablation_donors_{cname}.npy"), ex["donors"])
            pd.DataFrame(abl_rows).to_csv(os.path.join(out_dir, "ablation.csv"), index=False)

        pd.DataFrame(curve_rows).to_csv(os.path.join(out_dir, "curves.csv"), index=False)
        pd.DataFrame(hl_rows).to_csv(os.path.join(out_dir, "halflife.csv"), index=False)
        del ex
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()

    timescales = {}
    for l, vs in mean_dt.items():
        mdt = torch.stack(vs).mean(0)
        A = sm.A[l].cpu()
        timescales[l] = (math.log(2) / (-A * mdt[:, None]).clamp_min(1e-12)).numpy()
    if timescales:
        np.savez(os.path.join(out_dir, "channel_timescales.npz"),
                 **{f"layer{l}": v for l, v in timescales.items()})
    if importance:
        np.savez(os.path.join(out_dir, "probe_importance.npz"),
                 **{f"{c}__layer{l}__d{d}": v for (c, l, d), v in importance.items()})

    curves, hl = pd.DataFrame(curve_rows), pd.DataFrame(hl_rows)
    if len(hl):
        make_all_plots(curves, hl, os.path.join(out_dir, "plots"), dists[-1], importance, timescales)
        write_summary(hl, os.path.join(out_dir, "summary.md"), tag, dists[-1])
    if abl_rows:
        write_ablation_summary(pd.DataFrame(abl_rows), os.path.join(out_dir, "ablation_summary.md"), tag)
    log(f"\nDone. Results in {out_dir}/")


def write_ablation_summary(df, path, tag):
    lines = [f"# State ablation before the question: `{tag}`", "",
             "acc_cal = answer accuracy (label prior removed using the clean run). "
             "For swap, donor = share of answers that match the donor example's label "
             "(the donor label differs from the true label in `donor_differs` of cases).", ""]
    for c, g in df.groupby("concept"):
        lines += [f"## {c}", "", "| distance | ablation | acc_cal | acc_raw | donor (swap) |", "|---|---|---|---|---|"]
        for _, r in g.iterrows():
            dn = f"{r.acc_donor_cal:.3f}" if r.ablation.endswith("swap") else ""
            lines.append(f"| {r.distance} | {r.ablation} | {r.acc_cal:.3f} | {r.acc_raw:.3f} | {dn} |")
        lines.append("")
    open(path, "w").write("\n".join(lines))


if __name__ == "__main__":
    main()
