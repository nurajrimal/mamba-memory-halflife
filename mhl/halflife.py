"""Retention curves, half-lives and bootstrap CIs from out-of-fold predictions."""
from __future__ import annotations

import math
import warnings

import numpy as np

MIN_SIGNAL = 0.10  # require acc(0)-chance >= 10% of (1-chance), or info(0) >= 0.1 * log2 K, else "not decodable"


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
    """First d with r(d) < level, interpolated in log(1+d). Returns (value, censored)."""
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
                hl = p[0] * math.log2((1 - c) / (0.5 - c)) if c < 0.5 else np.inf  # where r = 0.5
            else:
                hl = p[0] * (2 ** (1 / p[1]) - 1)
            out[name] = {"halflife": float(hl), "sse": sse, "params": [float(v) for v in p]}
        except Exception:
            pass
    return out


def analyze_readout(probs: np.ndarray, y: np.ndarray, dists, n_boot: int = 500, seed: int = 0):
    """Full analysis of one readout. Returns (curve_rows, summary_rows) as lists of dicts."""
    K = probs.shape[-1]
    correct, info = per_example_scores(probs, y)
    n = len(y)
    rng = np.random.default_rng(seed)
    curves, summ = [], []
    for metric, per_ex in (("acc", correct), ("info", info)):
        m = per_ex.mean(1)
        r, ok = retention(m, K, metric)
        hl, cens = crossing(dists, r)
        boots = []
        if ok:
            for _ in range(n_boot):
                bi = rng.integers(0, n, n)
                rb, okb = retention(per_ex[:, bi].mean(1), K, metric)
                boots.append(crossing(dists, rb)[0] if okb else np.nan)
        boots = np.array(boots, dtype=float)
        boots = boots[~np.isnan(boots)]
        lo, hi = (np.quantile(boots, [0.025, 0.975], method="nearest") if len(boots) else (np.nan, np.nan))
        fits = fit_curves(dists, r)
        row = {"metric": metric, "K": K, "score_d0": float(m[0]), "decodable_at_d0": ok,
               "halflife": hl, "censored": cens, "ci_lo": float(lo), "ci_hi": float(hi),
               "frac_boot_censored": float(np.isinf(boots).mean()) if len(boots) else np.nan}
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


def calibrate_behavioral(logp: np.ndarray):
    """Contextual calibration: remove each candidate's mean log-prob at each distance
    (the model's label prior), then renormalize over candidates."""
    z = logp - logp.mean(axis=1, keepdims=True)
    z = z - z.max(-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(-1, keepdims=True)


def raw_behavioral(logp: np.ndarray):
    z = logp - logp.max(-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(-1, keepdims=True)
