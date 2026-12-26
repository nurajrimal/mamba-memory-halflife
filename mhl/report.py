"""Plots and markdown summaries."""
from __future__ import annotations

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CONCEPT_ORDER = ["fact_city", "fact_binding", "fact_binding_bal", "fact_number", "sentiment", "opinion",
                 "opinion_end", "topic"]
COLORS = {"fact_city": "#1f4e79", "fact_binding": "#2e86c1", "fact_binding_bal": "#5dade2",
          "fact_number": "#85c1e9", "sentiment": "#c0392b", "opinion": "#e67e22", "opinion_end": "#f5b041",
          "topic": "#27ae60"}


def _order(concepts):
    known = [c for c in CONCEPT_ORDER if c in concepts]
    return known + sorted(c for c in concepts if c not in CONCEPT_ORDER)


def _sel(df, **kw):
    for k, v in kw.items():
        df = df[df[k] == v]
    return df


def plot_retention_grid(curves, out_dir, feature="ssm", probe="linear", readout="per_distance", metric="acc"):
    df = _sel(curves, feature=feature, probe=probe, readout=readout, metric=metric)
    if df.empty:
        return
    layers = sorted(df.layer.unique())
    cols = min(3, len(layers))
    rows = math.ceil(len(layers) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.6 * rows), squeeze=False, sharey=True)
    for ax, l in zip(axes.flat, layers):
        for c in _order(df.concept.unique()):
            s = _sel(df, layer=l, concept=c).sort_values("distance")
            ax.plot(s.distance + 1, s.retention, "-o", ms=3, label=c, color=COLORS.get(c))
        ax.axhline(0.5, color="gray", ls=":", lw=1)
        ax.axhline(0, color="black", lw=0.5)
        ax.set_xscale("log")
        ax.set_title(f"layer {l}")
        ax.set_xlabel("distractor tokens after concept (d+1)")
        ax.set_ylim(-0.2, 1.25)
    for ax in axes.flat[len(layers):]:
        ax.axis("off")
    axes[0, 0].set_ylabel(f"retention ({metric})")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Retention of concept information: {feature} state, {probe} probe, {readout}")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"retention_{feature}_{probe}_{readout}_{metric}.png"), dpi=130)
    plt.close(fig)


def plot_raw_scores(curves, out_dir, feature="ssm", probe="linear"):
    df = _sel(curves, feature=feature, probe=probe, readout="per_distance", metric="acc")
    if df.empty:
        return
    concepts = _order(df.concept.unique())
    fig, axes = plt.subplots(1, len(concepts), figsize=(3.6 * len(concepts), 3.4), squeeze=False, sharey=True)
    cmap = plt.get_cmap("viridis")
    layers = sorted(df.layer.unique())
    for ax, c in zip(axes[0], concepts):
        s0 = _sel(df, concept=c)
        for i, l in enumerate(layers):
            s = _sel(s0, layer=l).sort_values("distance")
            ax.errorbar(s.distance + 1, s.score, yerr=1.96 * s.score_se, fmt="-o", ms=2, lw=1,
                        color=cmap(i / max(1, len(layers) - 1)), label=f"L{l}")
        K = int(s0.K.iloc[0]) if "K" in s0 else None
        if K:
            ax.axhline(1 / K, color="gray", ls=":", lw=1)
        ax.set_xscale("log")
        ax.set_title(c)
        ax.set_xlabel("d+1")
    axes[0, 0].set_ylabel("probe accuracy")
    axes[0, -1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"accuracy_{feature}_{probe}.png"), dpi=130)
    plt.close(fig)


def plot_halflife_bars(hl, out_dir, d_max, feature="ssm", probe="linear", readout="per_distance", metric="acc"):
    df = _sel(hl, feature=feature, probe=probe, readout=readout, metric=metric)
    if df.empty:
        return
    concepts = _order(df.concept.unique())
    layers = sorted(df.layer.unique())
    w = 0.8 / len(concepts)
    fig, ax = plt.subplots(figsize=(1.6 * len(layers) + 3, 4))
    for j, c in enumerate(concepts):
        for i, l in enumerate(layers):
            s = _sel(df, concept=c, layer=l)
            if s.empty:
                continue
            r = s.iloc[0]
            x = i + (j - len(concepts) / 2 + 0.5) * w
            if not r.decodable_at_d0:
                ax.text(x, 1.2, "×", ha="center", color=COLORS.get(c), fontsize=8)
                continue
            v = max(d_max * 1.5 if np.isinf(r.halflife) else r.halflife, 0.8)
            ax.bar(x, v, w, color=COLORS.get(c), hatch="//" if r.censored else None,
                   edgecolor="white", label=c if i == 0 else None)
            lo, hi = r.ci_lo, (d_max * 1.5 if np.isinf(r.ci_hi) else r.ci_hi)
            if not np.isnan(lo):
                ax.plot([x, x], [max(lo, 0.8), max(hi, 0.8)], color="black", lw=0.8)
    ax.axhline(d_max, color="gray", ls="--", lw=0.8)
    ax.set_ylim(0.5, d_max * 3)
    ax.text(len(layers) - 0.5, d_max * 1.05, "d_max (hatched = censored, > d_max)", ha="right", fontsize=7)
    ax.set_yscale("log")
    ax.set_xticks(range(len(layers)))
    ax.set_xticklabels([f"L{l}" for l in layers])
    ax.set_ylabel("half-life (tokens)")
    ax.set_title(f"Memory half-life per concept ({feature}, {probe}, {readout}, {metric}); × = not decodable at d=0")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"halflife_{feature}_{probe}_{readout}_{metric}.png"), dpi=130)
    plt.close(fig)


def plot_heatmaps(curves, out_dir, feature="ssm", probe="linear", metric="acc"):
    df = _sel(curves, feature=feature, probe=probe, readout="per_distance", metric=metric)
    if df.empty:
        return
    concepts = _order(df.concept.unique())
    fig, axes = plt.subplots(1, len(concepts), figsize=(3.3 * len(concepts), 3.2), squeeze=False)
    for ax, c in zip(axes[0], concepts):
        p = _sel(df, concept=c).pivot(index="layer", columns="distance", values="retention")
        im = ax.imshow(p.values, aspect="auto", vmin=0, vmax=1, cmap="magma", origin="lower")
        ax.set_xticks(range(len(p.columns)))
        ax.set_xticklabels(p.columns, rotation=90, fontsize=6)
        ax.set_yticks(range(len(p.index)))
        ax.set_yticklabels(p.index, fontsize=7)
        ax.set_title(c)
        ax.set_xlabel("d")
    axes[0, 0].set_ylabel("layer")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="retention")
    fig.savefig(os.path.join(out_dir, f"heatmap_{feature}_{probe}_{metric}.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_transfer(curves, out_dir, feature="ssm", probe="linear", metric="acc"):
    df = _sel(curves, feature=feature, probe=probe, metric=metric)
    if df.empty or "transfer" not in set(df.readout):
        return
    concepts = _order(df.concept.unique())
    fig, axes = plt.subplots(1, len(concepts), figsize=(3.4 * len(concepts), 3.2), squeeze=False, sharey=True)
    for ax, c in zip(axes[0], concepts):
        s = _sel(df, concept=c)
        best = _sel(s, readout="per_distance", distance=0).sort_values("score").layer.iloc[-1]
        for ro, ls in (("per_distance", "-"), ("transfer", "--")):
            t = _sel(s, readout=ro, layer=best).sort_values("distance")
            ax.plot(t.distance + 1, t.retention, ls, marker="o", ms=3, color=COLORS.get(c), label=ro)
        ax.axhline(0.5, color="gray", ls=":", lw=1)
        ax.set_xscale("log")
        ax.set_title(f"{c} (L{best})")
    axes[0, 0].set_ylabel("retention")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Re-trained probe vs. frozen d=0 probe (gap = representation drifts)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"transfer_{feature}_{probe}_{metric}.png"), dpi=130)
    plt.close(fig)


def plot_behavioral(curves, out_dir):
    df = curves[curves.readout.str.startswith("behavioral")]
    if df.empty:
        return
    ros = [r for r in ["behavioral_raw", "behavioral_batchcal", "behavioral_cfcal", "behavioral_2afc"]
           if r in set(df.readout)]
    fig, axes = plt.subplots(1, len(ros), figsize=(5 * len(ros), 3.6), sharey=False, squeeze=False)
    axes = axes[0]
    for ax, ro in zip(axes, ros):
        s0 = _sel(df, readout=ro, metric="acc")
        for c in _order(s0.concept.unique()):
            s = _sel(s0, concept=c).sort_values("distance")
            ax.plot(s.distance + 1, s.score, "-o", ms=3, color=COLORS.get(c), label=c)
        ax.set_xscale("log")
        ax.set_title(f"{ro}: answer accuracy")
        ax.set_xlabel("d+1")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "behavioral_accuracy.png"), dpi=130)
    plt.close(fig)


def plot_timescale_importance(importance: dict, timescales: dict, out_dir):
    """importance: {(concept, layer, distance): (D*N,)}, timescales: {layer: (D, N) channel half-life}.
    One figure per probe distance: which channels the probe trained at that distance relies on."""
    for dist in sorted({k[2] for k in importance}):
        imp_d = {(c, l): v for (c, l, d), v in importance.items() if d == dist}
        layers = sorted({l for (_, l) in imp_d})
        bins = np.logspace(0, 6, 25)
        fig, axes = plt.subplots(1, len(layers), figsize=(3.6 * len(layers), 3.3), squeeze=False, sharey=True)
        for ax, l in zip(axes[0], layers):
            hl = timescales[l].reshape(-1)
            cnt, _ = np.histogram(np.clip(hl, 1, 1e6), bins)
            ax.bar(bins[:-1], cnt / cnt.sum(), width=np.diff(bins), align="edge", color="lightgray",
                   label="all channels")
            for (c, ll), imp in imp_d.items():
                if ll != l:
                    continue
                h, _ = np.histogram(np.clip(hl, 1, 1e6), bins, weights=imp)
                ax.step(bins[:-1], h / max(h.sum(), 1e-12), where="post", color=COLORS.get(c), label=c)
            ax.set_xscale("log")
            ax.set_title(f"layer {l}")
            ax.set_xlabel("channel half-life ln2/(-A·mean dt) (tokens)")
        axes[0, 0].set_ylabel(f"share of probe weight (probe at d={dist})")
        axes[0, 0].legend(fontsize=6)
        fig.suptitle(f"State channels used by the probe trained at d={dist}, by decay timescale")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"channel_timescale_vs_probe_weight_d{dist}.png"), dpi=130)
        plt.close(fig)


def _fmt_hl(r):
    if not r.decodable_at_d0:
        return "n/d"
    if r.censored:
        return f">{int(r.d_max)}"
    hi = ">" + str(int(r.d_max)) if np.isinf(r.ci_hi) else f"{r.ci_hi:.0f}"
    return f"{r.halflife:.0f} [{r.ci_lo:.0f}, {hi}]"


def write_summary(hl, out_path, model_name, d_max):
    hl = hl.copy()
    hl["d_max"] = d_max
    lines = [f"# Memory half-life summary: `{model_name}`", "",
             "Half-life = tokens of distractor after which decodability falls to half its d=0 level "
             "(chance-corrected accuracy). 95% bootstrap CI in brackets (see boot_unit in halflife.csv). "
             f"`>{d_max}` = never fell below half within the tested range; `n/d` = not decodable even at d=0.", ""]
    for (feat, probe, ro, metric), g in hl.groupby(["feature", "probe", "readout", "metric"]):
        if metric != "acc":
            continue
        concepts = _order(g.concept.unique())
        layers = sorted(g.layer.unique())
        lines += [f"## {ro} | feature={feat} | probe={probe} | metric={metric}", "",
                  "| concept | acc@d0 (best layer) | " + " | ".join(f"L{l}" for l in layers) + " |",
                  "|---|---|" + "---|" * len(layers)]
        for c in concepts:
            s = g[g.concept == c].set_index("layer")
            acc0 = s.score_d0.max()
            cells = [_fmt_hl(s.loc[l]) if l in s.index else "" for l in layers]
            lines.append(f"| {c} | {acc0:.2f} | " + " | ".join(cells) + " |")
        lines.append("")
    # headline: median over layers of finite half-lives (censored -> d_max*2 for ranking)
    main = _sel(hl, feature="ssm", probe="linear", readout="per_distance", metric="acc")
    if not main.empty:
        main = main[main.decodable_at_d0]
        rank = main.assign(h=np.where(main.censored, 2 * d_max, main.halflife)).groupby("concept").h.median()
        lines += ["## Headline (SSM state, linear probe, median over layers)", ""]
        for c, v in rank.sort_values().items():
            lines.append(f"- **{c}**: {'>' + str(d_max) if v >= 2 * d_max else f'{v:.0f} tokens'}")
        lines.append("")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def _safe(fn, *args, **kw):
    """Plots are a convenience: a failing plot must never stop a run."""
    try:
        fn(*args, **kw)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] plot {fn.__name__} failed: {e}")
        plt.close("all")


def make_all_plots(curves, hl, out_dir, d_max, importance=None, timescales=None):
    os.makedirs(out_dir, exist_ok=True)
    feats = sorted(curves.feature.dropna().unique())
    probes = sorted(curves.probe.dropna().unique())
    for feat in feats:
        for probe in probes:
            if feat == "-" or probe == "-":
                continue
            for metric in ("acc", "info"):
                _safe(plot_retention_grid, curves, out_dir, feat, probe, "per_distance", metric)
                _safe(plot_halflife_bars, hl, out_dir, d_max, feat, probe, "per_distance", metric)
            _safe(plot_raw_scores, curves, out_dir, feat, probe)
            _safe(plot_heatmaps, curves, out_dir, feat, probe)
            _safe(plot_transfer, curves, out_dir, feat, probe)
    _safe(plot_behavioral, curves, out_dir)
    if importance and timescales:
        _safe(plot_timescale_importance, importance, timescales, out_dir)
