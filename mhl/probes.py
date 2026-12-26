"""Linear / MLP probes with stratified or group-wise k-fold CV.

All L2 values in the grid are trained in one vectorized run; the best is picked on an
inner validation split. When `groups` is given (matched design), every split, the
inner validation split and training-data subsampling are done on whole groups, so
examples that share a prefix and distractor never sit on both sides of a split.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

WD_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def stratified_folds(y: np.ndarray, k: int, seed: int):
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), dtype=int)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % k
    return fold


def group_folds(groups: np.ndarray, k: int, seed: int):
    ug = np.unique(groups)
    perm = np.random.default_rng(seed).permutation(len(ug))
    gfold = dict(zip(ug[perm].tolist(), (np.arange(len(ug)) % k).tolist()))
    return np.array([gfold[g] for g in groups.tolist()])


def make_splits(y, folds, seed, groups=None, train_frac=1.0, val_frac=0.2):
    """Fixed (test, train, val) index arrays per fold, shared by every distance.
    Units are whole groups when `groups` is given, single examples otherwise."""
    fold = stratified_folds(y, folds, seed) if groups is None else group_folds(groups, folds, seed)
    units = np.arange(len(y)) if groups is None else np.asarray(groups)
    K = int(y.max()) + 1
    splits = []
    for f in range(folds):
        rng = np.random.default_rng(seed * 1009 + f)
        te = np.where(fold == f)[0]
        tr_units = np.unique(units[fold != f])
        rng.shuffle(tr_units)
        if train_frac < 1.0:
            keep = max(int(round(len(tr_units) * train_frac)), 2)
            tr_units = tr_units[:keep]
        n_va = max(int(round(len(tr_units) * val_frac)), K if groups is None else 1)
        va_units, tri_units = tr_units[:n_va], tr_units[n_va:]
        va = np.where(np.isin(units, va_units))[0]
        tri = np.where(np.isin(units, tri_units))[0]
        if len(tri) < 2 * K or len(va) < 2:
            raise ValueError("too few training examples for this fold; increase --n-examples or train_frac")
        splits.append((te, tri, va))
    return splits


class _GridProbe:
    def __init__(self, Fdim, K, G, kind, hidden, device, generator=None):
        self.kind = kind
        if kind == "linear":
            self.W = torch.zeros(G, Fdim, K, device=device, requires_grad=True)
            self.b = torch.zeros(G, 1, K, device=device, requires_grad=True)
            self.params = [self.W, self.b]
        elif kind == "mlp":
            r1 = torch.randn(G, Fdim, hidden, generator=generator) / Fdim ** 0.5
            r2 = torch.randn(G, hidden, K, generator=generator) / hidden ** 0.5
            self.W1 = r1.to(device).requires_grad_()
            self.b1 = torch.zeros(G, 1, hidden, device=device, requires_grad=True)
            self.W2 = r2.to(device).requires_grad_()
            self.b2 = torch.zeros(G, 1, K, device=device, requires_grad=True)
            self.params = [self.W1, self.b1, self.W2, self.b2]
        else:
            raise ValueError(kind)

    def __call__(self, X):  # X (n, F) -> (G, n, K)
        if self.kind == "linear":
            return torch.einsum("nf,gfk->gnk", X, self.W) + self.b
        h = torch.relu(torch.einsum("nf,gfh->gnh", X, self.W1) + self.b1)
        return torch.einsum("gnh,ghk->gnk", h, self.W2) + self.b2

    def l2(self):
        ws = [self.W] if self.kind == "linear" else [self.W1, self.W2]
        return sum(w.pow(2).sum(dim=tuple(range(1, w.dim()))) for w in ws)  # (G,)

    def select(self, g):
        sel = _GridProbe.__new__(_GridProbe)
        sel.kind = self.kind
        if self.kind == "linear":
            sel.W, sel.b = self.W[g:g + 1].detach(), self.b[g:g + 1].detach()
        else:
            sel.W1, sel.b1 = self.W1[g:g + 1].detach(), self.b1[g:g + 1].detach()
            sel.W2, sel.b2 = self.W2[g:g + 1].detach(), self.b2[g:g + 1].detach()
        return sel


def _train(Xtr, ytr, K, kind, wds, steps, lr, hidden, seed):
    G = len(wds)
    gen = torch.Generator().manual_seed(seed)
    probe = _GridProbe(Xtr.shape[1], K, G, kind, hidden, Xtr.device, generator=gen)
    wd = torch.tensor(wds, device=Xtr.device, dtype=torch.float32)
    opt = torch.optim.Adam(probe.params, lr=lr)
    yrep = ytr.repeat(G)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = probe(Xtr)
        ce = F.cross_entropy(logits.reshape(-1, K), yrep, reduction="none").view(G, -1).mean(1)
        loss = (ce + wd * probe.l2()).sum()
        loss.backward()
        opt.step()
    return probe


def run_probes(X_all: torch.Tensor, y: np.ndarray, K: int, *, kind="linear", folds=5, steps=300, lr=1e-3,
               hidden=256, wds=WD_GRID, device="cuda", seed=0, transfer=True, importance_at=(),
               groups=None, train_frac=1.0, tf32=False):
    """X_all: (n, nd, F) on CPU. Returns dict with
       probs (nd, n, K)          out-of-fold per-distance probabilities
       transfer_probs (nd, n, K) the d=0 probe applied at every d (or None)
       importance {k: (F,)}      mean squared linear weight (standardized features) at distance index k
    """
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
    n, nd, Fdim = X_all.shape
    splits = make_splits(y, folds, seed, groups=groups, train_frac=train_frac)
    yt = torch.as_tensor(y, device=device, dtype=torch.long)
    probs = np.zeros((nd, n, K), dtype=np.float32)
    tprobs = np.zeros((nd, n, K), dtype=np.float32) if transfer else None
    importance = {k: torch.zeros(Fdim, device=device) for k in importance_at} if kind == "linear" else {}
    d0_models = {}
    try:
        for d in range(nd):
            X = X_all[:, d].to(device=device, dtype=torch.float32)
            for f, (te, tri, va) in enumerate(splits):
                mu = X[tri].mean(0)
                sd = X[tri].std(0).clamp_min(1e-6)
                Xs = (X - mu) / sd
                grid = _train(Xs[tri], yt[tri], K, kind, wds, steps, lr, hidden, seed=seed * 100003 + f * 101 + d)
                with torch.no_grad():
                    va_ce = F.cross_entropy(grid(Xs[va]).reshape(-1, K), yt[va].repeat(len(wds)),
                                            reduction="none").view(len(wds), -1).mean(1)
                    best = grid.select(int(va_ce.argmin()))
                    probs[d, te] = torch.softmax(best(Xs[te])[0], -1).cpu().numpy()
                    if d == 0:
                        d0_models[f] = (mu, sd, best)
                    if d in importance:
                        importance[d] += best.W[0].pow(2).sum(-1) / folds
                    if transfer:
                        mu0, sd0, m0 = d0_models[f]
                        tprobs[d, te] = torch.softmax(m0((X[te] - mu0) / sd0)[0], -1).cpu().numpy()
                del grid
            del X
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    return {"probs": probs, "transfer_probs": tprobs,
            "importance": {k: v.cpu().numpy() for k, v in importance.items()}}
