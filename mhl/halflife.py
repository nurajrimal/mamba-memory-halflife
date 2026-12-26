"""Retention curves, half-lives and bootstrap CIs from out-of-fold predictions."""
from __future__ import annotations

import math
import warnings

import numpy as np

# A readout counts as decodable at d=0 only if acc(0) - chance >= MIN_SIGNAL * (1 - chance)
# (or info(0) >= MIN_SIGNAL * log2 K). Set from the command line with --min-signal.
MIN_SIGNAL = 0.10


def set_min_signal(v: float):
    global MIN_SIGNAL
    MIN_SIGNAL = float(v)


def per_example_scores(probs: np.ndarray, y: np.ndarray):
    """probs (nd, n, K) -> correct (nd, n) in {0,1}, info_bits (nd, n) = log2K + log2 p(y)."""
    nd, n, K = probs.shape
    p_true = probs[:, np.arange(n), y].clip(1e-12, 1.0)
    correct = (probs.argmax(-1) == y[None]).astype(np.float32)
    info = math.log2(K) + np.log2(p_true)
    return correct, info


def retention(m: np.ndarray, K: int, metric: str):
    if metric == "acc":
        chance = 1.0 / K
        base = m[0] - chance
        ok = base >= MIN_SIGNAL * (1 - chance)
        return (m - chance) / base if ok else np.full_like(m, np.nan), bool(ok)
    base = m[0]
    ok = base >= MIN_SIGNAL * math.log2(K)
    return m / base if ok else np.full_like(m, np.nan), bool(ok)


def crossing(dists, r, level=0.5):
    """First d with r(d) < level, interpolated in log(1+d). Returns (value, censored).
    r(0) is 1 by construction; if r already drops below `level` at the first d>0 the
    result is interpolated between 0 and that d, so use small distances (1, 2, 4) to
    resolve very short half-lives."""
    if np.isnan(r).any():
        return np.nan, False
    x = np.log1p(np.asarray(dists, dtype=float))
    for i in range(1, len(r)):
        if r[i] < level:
            r0, r1 = r[i - 1], r[i]
            t = 0.0 if r0 == r1 else (r0 - level) / (r0 - r1)
            t = min(max(t, 0.0), 1.0)
            return float(np.expm1(x[i - 1] + t * (x[i] - x[i - 1]))), False
    return np.inf, True


def fit_curves(dists, r):
    """Fit r(d) with three forms; return half-lives and SSE for each. Needs scipy."""
    out = {}
    try:
        from scipy.optimize import curve_fit
    except ImportError:
        return out
    d = np.asarray(dists, dtype=float)
    if np.isnan(r).any():
        return out
    forms = {
        "exp": (lambda d, h: np.exp(-math.log(2) * d / h), [64.0], ([1e-3], [1e7])),
        "expfloor": (lambda d, h, c: (1 - c) * np.exp(-math.log(2) * d / h) + c, [64.0, 0.1],
                     ([1e-3, -0.5], [1e7, 0.99])),
        "power": (lambda d, d0, a: (1 + d / d0) ** (-a), [16.0, 0.5], ([1e-3, 1e-3], [1e7, 20.0])),
    }
    for name, (fn, p0, bounds) in forms.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p, _ = curve_fit(fn, d, r, p0=p0, bounds=bounds, maxfev=20000)
            sse = float(((fn(d, *p) - r) ** 2).sum())
            if name == "exp":
                hl = p[0]
            elif name == "expfloor":
                c = p[1]
                hl = p[0] * math.log2((1 - c) / (0.5 - c)) if c < 0.5 else np.inf
            else:
                hl = p[0] * (2 ** (1 / p[1]) - 1)
            out[name] = {"halflife": float(hl), "sse": sse, "params": [float(v) for v in p]}
        except Exception:
            pass
    return out


def _cluster_index(groups, n):
    """List of index arrays, one per cluster (single examples when groups is None)."""
    if groups is None:
        return None
    groups = np.asarray(groups)
    return [np.where(groups == g)[0] for g in np.unique(groups)]


def _resample(rng, n, clusters):
    if clusters is None:
        return rng.integers(0, n, n)
    pick = rng.integers(0, len(clusters), len(clusters))
    return np.concatenate([clusters[c] for c in pick])


def analyze_readout(probs, y, dists, n_boot=500, seed=0, groups=None, logp=None, transform=None):
    """Full analysis of one readout. Returns (curve_rows, summary_rows).

    probs      (nd, n, K) probabilities (ignored when logp/transform are given)
    groups     cluster ids for the bootstrap (resample whole clusters); None = per example
    logp, transform: if given, probs = transform(logp[:, idx]) is recomputed on every
               bootstrap draw, so that data-dependent calibration is inside the bootstrap.

    Bootstrap draws in which the readout is no longer decodable at d=0 count as a
    half-life of 0 (not dropped), and their share is reported as frac_boot_undecodable.
    """
    if transform is not None:
        probs = transform(logp)
    K = probs.shape[-1]
    n = len(y)
    clusters = _cluster_index(groups, n)
    rng = np.random.default_rng(seed)
    idx_draws = [_resample(rng, n, clusters) for _ in range(n_boot)]
    correct, info = per_example_scores(probs, y)
    if transform is not None:
        boot_scores = []
        for bi in idx_draws:
            boot_scores.append(per_example_scores(transform(logp[:, bi]), y[bi]))
    curves, summ = [], []
    for mi, (metric, per_ex) in enumerate((("acc", correct), ("info", info))):
        m = per_ex.mean(1)
        r, ok = retention(m, K, metric)
        hl, cens = crossing(dists, r)
        boots, undec = [], 0
        if ok:
            for b, bi in enumerate(idx_draws):
                pe = boot_scores[b][mi] if transform is not None else per_ex[:, bi]
                rb, okb = retention(pe.mean(1), K, metric)
                if okb:
                    boots.append(crossing(dists, rb)[0])
                else:
                    boots.append(0.0)
                    undec += 1
        boots = np.array(boots, dtype=float)
        lo, hi = (np.quantile(boots, [0.025, 0.975], method="nearest") if len(boots) else (np.nan, np.nan))
        fits = fit_curves(dists, r)
        row = {"metric": metric, "K": K, "score_d0": float(m[0]), "decodable_at_d0": ok,
               "halflife": hl, "censored": cens, "ci_lo": float(lo), "ci_hi": float(hi),
               "frac_boot_censored": float(np.isinf(boots).mean()) if len(boots) else np.nan,
               "frac_boot_undecodable": undec / len(boots) if len(boots) else np.nan,
               "boot_unit": "example" if clusters is None else "group", "min_signal": MIN_SIGNAL}
        for name, fr in fits.items():
            row[f"hl_{name}"] = fr["halflife"]
            row[f"sse_{name}"] = fr["sse"]
            if name == "expfloor":
                row["floor"] = fr["params"][1]
        summ.append(row)
        se = per_ex.std(1, ddof=1) / math.sqrt(n)
        for k, d in enumerate(dists):
            curves.append({"metric": metric, "distance": d, "score": float(m[k]), "score_se": float(se[k]),
                           "retention": float(r[k])})
    return curves, summ


# --------------------------------------------------------------------------- behavioral readouts
def _softmax(z):
    z = z - z.max(-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(-1, keepdims=True)


def raw_behavioral(logp: np.ndarray):
    return _softmax(logp)


def batch_calibrate(logp: np.ndarray):
    """Batch calibration (Zhou et al., ICLR 2024): subtract each candidate's mean
    log-prob over the evaluated examples at each distance, then renormalize.
    Uses the test examples themselves, so put it inside the bootstrap."""
    return _softmax(logp - logp.mean(axis=1, keepdims=True))


calibrate_behavioral = batch_calibrate  # old name, kept for older scripts


def contentfree_calibrate(logp: np.ndarray, logp_cf: np.ndarray):
    """Contextual calibration (Zhao et al., ICML 2021): subtract the log-prob each
    candidate gets after a content-free passage at the same distance.
    logp (nd, n, K), logp_cf (nd, m, K) from m content-free sequences."""
    prior = np.log(_softmax(logp_cf).mean(axis=1, keepdims=True).clip(1e-12))
    return _softmax(logp - prior)


def two_afc(logp: np.ndarray, y: np.ndarray, foil: np.ndarray):
    """2-alternative readout: target answer vs a per-example foil (e.g. the other city
    in fact_binding). Returns (probs (nd, n, 2), labels) with label 1 = target."""
    n = len(y)
    pair = np.stack([logp[:, np.arange(n), foil], logp[:, np.arange(n), y]], axis=-1)
    return _softmax(pair), np.ones(n, dtype=int)
