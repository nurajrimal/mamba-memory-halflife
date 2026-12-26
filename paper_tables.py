#!/usr/bin/env python
"""Rebuild the paper's numbers from result folders.

  python paper_tables.py results results_dense results_mech results_transformer --out paper_tables

Every halflife.csv found under the given folders is read. Writes markdown and CSV:
  best_layer.csv/md      best-layer half-life per model x concept (SSM state, linear probe)
  transfer.csv/md        frozen d=0 probe at the same layer
  behavioral.csv/md      every behavioral readout per model x concept
  layer_profile.csv      half-life of every (model, concept, layer, feature)
  ablation.md            all ablation tables found
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

SIZE = {"130m": 130, "370m": 370, "790m": 790, "1.4b": 1400, "2.8b": 2800, "160m": 160, "410m": 410,
        "1b": 1000, "6.9b": 6900}


def size_of(tag):
    best = 0
    for k, v in SIZE.items():
        if k in str(tag):
            best = max(best, v)
    return best


def d_max_of(folder):
    cfg = os.path.join(folder, "config.json")
    if os.path.exists(cfg):
        return max(json.load(open(cfg))["distances_resolved"])
    return int(pd.read_csv(os.path.join(folder, "curves.csv"), usecols=["distance"]).distance.max())


def load(roots):
    frames = []
    for root in roots:
        for f in glob.glob(os.path.join(root, "**", "halflife.csv"), recursive=True):
            d = os.path.dirname(f)
            df = pd.read_csv(f)
            df["d_max"] = d_max_of(d)
            df["source"] = os.path.relpath(d)
            for col in ("feature", "probe"):
                if col not in df:
                    df[col] = "-"
            frames.append(df)
    if not frames:
        raise SystemExit("no halflife.csv found")
    hl = pd.concat(frames, ignore_index=True)
    hl["decodable_at_d0"] = hl.decodable_at_d0.astype(str) == "True"
    hl["censored"] = hl.censored.astype(str) == "True"
    hl["h"] = np.where(hl.censored, np.inf, hl.halflife)
    return hl


def fmt(r):
    if not r.decodable_at_d0:
        return "n/d"
    if r.censored:
        return f">{int(r.d_max)}"
    return f"{r.halflife:.0f}"


def to_md(df, path, title):
    with open(path, "w") as f:
        f.write(f"# {title}\n\n")
        f.write(df.to_markdown() if hasattr(df, "to_markdown") else df.to_string())
        f.write("\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("roots", nargs="+")
    p.add_argument("--out", default="paper_tables")
    p.add_argument("--metric", default="acc")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    hl = load(a.roots)
    hl = hl[hl.metric == a.metric]

    prof = hl[hl.readout.isin(["per_distance", "transfer"])]
    prof.to_csv(os.path.join(a.out, "layer_profile.csv"), index=False)

    main_ = prof[(prof.readout == "per_distance") & (prof.feature == "ssm") & (prof.probe == "linear")
                 & prof.decodable_at_d0]
    rows, trows = [], []
    for (m, c), g in main_.groupby(["model", "concept"]):
        r = g.sort_values(["h", "score_d0"], ascending=False).iloc[0]   # longest half-life over all layers
        rows.append({"model": m, "concept": c, "layer": int(r.layer), "halflife": fmt(r),
                     "ci": f"[{r.ci_lo:.0f}, {r.ci_hi:.0f}]", "acc_d0": round(r.score_d0, 3), "source": r.source})
        t = prof[(prof.model == m) & (prof.concept == c) & (prof.layer == r.layer) & (prof.readout == "transfer")
                 & (prof.feature == "ssm") & (prof.probe == "linear")]
        if len(t):
            trows.append({"model": m, "concept": c, "layer": int(r.layer), "transfer_halflife": fmt(t.iloc[0])})
    best = pd.DataFrame(rows)
    if len(best):
        best.to_csv(os.path.join(a.out, "best_layer.csv"), index=False)
        tab = best.pivot(index="model", columns="concept", values="halflife")
        lay = best.pivot(index="model", columns="concept", values="layer")
        tab = tab.loc[sorted(tab.index, key=size_of)]
        to_md(tab + " (L" + lay.loc[tab.index].astype(str) + ")", os.path.join(a.out, "best_layer.md"),
              "Best-layer half-life (SSM state, linear probe, tokens)")
        print(tab.to_string())
    if trows:
        tr = pd.DataFrame(trows)
        tr.to_csv(os.path.join(a.out, "transfer.csv"), index=False)
        to_md(tr.pivot(index="model", columns="concept", values="transfer_halflife"),
              os.path.join(a.out, "transfer.md"), "Frozen d=0 probe at the best layer")

    beh = hl[hl.readout.str.startswith("behavioral")].copy()
    if len(beh):
        beh["cell"] = beh.apply(lambda r: f"{fmt(r)} (acc0 {r.score_d0:.2f})", axis=1)
        beh = beh.drop_duplicates(["model", "concept", "readout", "source"])
        beh[["model", "concept", "readout", "halflife", "ci_lo", "ci_hi", "score_d0", "source"]].to_csv(
            os.path.join(a.out, "behavioral.csv"), index=False)
        to_md(beh.pivot_table(index=["model", "readout"], columns="concept", values="cell", aggfunc="first"),
              os.path.join(a.out, "behavioral.md"), "Behavioral half-lives")

    abl = []
    for root in a.roots:
        abl += glob.glob(os.path.join(root, "**", "ablation_summary.md"), recursive=True)
    if abl:
        with open(os.path.join(a.out, "ablation.md"), "w") as f:
            for path in abl:
                f.write(f"<!-- {path} -->\n" + open(path).read() + "\n\n")
    print(f"\nwrote {a.out}/")


if __name__ == "__main__":
    main()
