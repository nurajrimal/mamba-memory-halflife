"""Signal size of a concept in the state, from the matched design."""
from __future__ import annotations

import numpy as np
import torch


def _group_mean(X: torch.Tensor, g: torch.Tensor, n_groups: int):
    s = torch.zeros(n_groups, X.shape[1], device=X.device, dtype=X.dtype).index_add_(0, g, X)
    c = torch.bincount(g, minlength=n_groups).clamp_min(1).to(X.dtype).unsqueeze(1)
    return (s / c)[g]


@torch.no_grad()
def signal_stats(X_all: torch.Tensor, y: np.ndarray, groups: np.ndarray, device: str, seed: int = 0):
    """X_all (n, nd, F) on CPU (float32 recommended). Returns one dict per distance."""
    g = torch.as_tensor(groups, device=device, dtype=torch.long)
    G = int(groups.max()) + 1
    K = int(y.max()) + 1
    rng = np.random.default_rng(seed)
    y_null = y.copy()
    for gg in np.unique(groups):
        idx = np.where(groups == gg)[0]
        y_null[idx] = rng.permutation(y_null[idx])
    rows = []
    for d in range(X_all.shape[1]):
        X = X_all[:, d].to(device=device, dtype=torch.float32)
        mu = X.mean(0, keepdim=True)
        v_tot = (X - mu).pow(2).sum(1).mean()
        gm = _group_mean(X, g, G)
        v_group = (gm - mu).pow(2).sum(1).mean()
        Xc = X - gm
        out = {"v_total": float(v_tot), "v_group": float(v_group)}
        for tag, labels in (("v_label", y), ("v_null", y_null)):
            lt = torch.as_tensor(labels, device=device, dtype=torch.long)
            m = torch.zeros(K, X.shape[1], device=device).index_add_(0, lt, Xc)
            m = m / torch.bincount(lt, minlength=K).clamp_min(1).unsqueeze(1).float()
            out[tag] = float(m[lt].pow(2).sum(1).mean())
        out["snr"] = max(out["v_label"] - out["v_null"], 0.0) / max(out["v_total"], 1e-30)
        rows.append(out)
    return rows


def amplitude_retention(rows):
    sig = np.array([max(r["v_label"] - r["v_null"], 0.0) for r in rows])
    if sig[0] <= 0:
        return np.full(len(rows), np.nan)
    return np.sqrt(sig / sig[0])
