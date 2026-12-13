#!/usr/bin/env python
"""Aggregate results across models: python analyze.py --results results"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mhl.report import COLORS, _order  # noqa: E402

SIZE = {"130m": 130, "370m": 370, "790m": 790, "1.4b": 1400, "2.8b": 2800}


def size_of(tag):
    for k, v in SIZE.items():
        if k in tag:
            return v
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--feature", default="ssm")
    p.add_argument("--probe", default="linear")
    p.add_argument("--metric", default="acc")
    a = p.parse_args()

    frames = []
    for f in glob.glob(os.path.join(a.results, "*", "halflife.csv")):
        df = pd.read_csv(f)
        cfg = pd.read_json(os.path.join(os.path.dirname(f), "config.json"), typ="series")
        df["d_max"] = max(cfg["distances_resolved"])
        frames.append(df)
    if not frames:
        raise SystemExit(f"no halflife.csv under {a.results}/*/")
    hl = pd.concat(frames)
    hl = hl[(hl.feature == a.feature) & (hl.probe == a.probe) & (hl.readout == "per_distance")
            & (hl.metric == a.metric) & (hl.decodable_at_d0)]
    hl["h"] = np.where(hl.censored, 2 * hl.d_max, hl.halflife)
    # normalized depth so models with different layer counts are comparable
    hl["depth"] = hl.groupby("model").layer.transform(lambda s: s / max(s.max(), 1))

    med = hl.groupby(["model", "concept"]).h.median().unstack()
    med = med.loc[sorted(med.index, key=size_of), _order(med.columns)]
    d_max = int(hl.d_max.max())
    os.makedirs(os.path.join(a.results, "cross_model"), exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    for c in med.columns:
        ax.plot(range(len(med)), med[c], "-o", color=COLORS.get(c), label=c)
    ax.axhline(d_max, color="gray", ls="--", lw=0.8)
    ax.set_yscale("log")
    ax.set_xticks(range(len(med)))
    ax.set_xticklabels(med.index, rotation=20)
    ax.set_ylabel("median half-life over layers (tokens)")
    ax.set_title(f"Half-life vs model size ({a.feature}, {a.probe}); above dashed = censored")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.results, "cross_model", "halflife_vs_size.png"), dpi=130)

    fig, ax = plt.subplots(figsize=(7, 4))
    for c in _order(hl.concept.unique()):
        s = hl[hl.concept == c].groupby(pd.cut(hl[hl.concept == c].depth, 5)).h.median()
        ax.plot([iv.mid for iv in s.index], s.values, "-o", color=COLORS.get(c), label=c)
    ax.set_yscale("log")
    ax.set_xlabel("relative depth (0 = first layer, 1 = last)")
    ax.set_ylabel("median half-life across models")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.results, "cross_model", "halflife_vs_depth.png"), dpi=130)

    fmt = med.map(lambda v: f">{d_max}" if v >= 2 * d_max else f"{v:.0f}")
    with open(os.path.join(a.results, "cross_model", "summary.md"), "w") as f:
        f.write(f"# Median half-life over layers ({a.feature} state, {a.probe} probe, {a.metric})\n\n")
        f.write(fmt.to_markdown() if hasattr(fmt, "to_markdown") else fmt.to_string())
        f.write("\n")
    print(fmt.to_string())
    print(f"\nwrote {a.results}/cross_model/")


if __name__ == "__main__":
    main()
