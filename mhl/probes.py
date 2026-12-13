"""Linear / MLP probes with stratified (or grouped) k-fold CV.

All L2 values in the grid are trained in one vectorized run; the best is picked on
an inner validation split."""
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


class _GridProbe:
    def __init__(self, Fdim, K, G, kind, hidden, device):
        self.kind = kind
        if kind == "linear":
            self.W = torch.zeros(G, Fdim, K, device=device, requires_grad=True)
            self.b = torch.zeros(G, 1, K, device=device, requires_grad=True)
            self.params = [self.W, self.b]
        elif kind == "mlp":
            self.W1 = (torch.randn(G, Fdim, hidden, device=device) / Fdim ** 0.5).requires_grad_()
            self.b1 = torch.zeros(G, 1, hidden, device=device, requires_grad=True)
            self.W2 = (torch.randn(G, hidden, K, device=device) / hidden ** 0.5).requires_grad_()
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


def _train(Xtr, ytr, K, kind, wds, steps, lr, hidden):
    G = len(wds)
    probe = _GridProbe(Xtr.shape[1], K, G, kind, hidden, Xtr.device)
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
               hidden=256, wds=WD_GRID, device="cuda", seed=0, transfer=True, importance=False, groups=None,
               train_frac=1.0):
    """X_all: (n, nd, F) float16 on CPU. Returns dict with
       probs (nd, n, K) out-of-fold per-distance probabilities,
       transfer_probs (nd, n, K) d=0 probe applied at each d (or None),
       importance (F,) mean squared linear weight at d=0 on standardized features (or None)."""
    _tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True  # probes only
    n, nd, Fdim = X_all.shape
    if groups is None:
        fold = stratified_folds(y, folds, seed)
    else:  # keep each matched group entirely in one fold (no filler shared across train/test)
        ug = np.unique(groups)
        perm = np.random.default_rng(seed).permutation(len(ug))
        gfold = dict(zip(ug[perm].tolist(), (np.arange(len(ug)) % folds).tolist()))
        fold = np.array([gfold[g] for g in groups.tolist()])
    yt = torch.as_tensor(y, device=device, dtype=torch.long)
    probs = np.zeros((nd, n, K), dtype=np.float32)
    tprobs = np.zeros((nd, n, K), dtype=np.float32) if transfer else None
    imp = torch.zeros(Fdim, device=device) if (importance and kind == "linear") else None
    d0_models = {}
    rng = np.random.default_rng(seed + 1)

    for d in range(nd):
        X = X_all[:, d].to(device=device, dtype=torch.float32)
        for f in range(folds):
            te = np.where(fold == f)[0]
            tr = np.where(fold != f)[0].copy()
            rng.shuffle(tr)
            if train_frac < 1.0:  # data-scaling test: train on a subset, test set unchanged
                tr = tr[:max(int(len(tr) * train_frac), 4 * K)]
            n_va = max(len(tr) // 5, K)
            va, tri = tr[:n_va], tr[n_va:]
            mu = X[tr].mean(0)
            sd = X[tr].std(0).clamp_min(1e-6)
            Xs = (X - mu) / sd
            grid = _train(Xs[tri], yt[tri], K, kind, wds, steps, lr, hidden)
            with torch.no_grad():
                va_ce = F.cross_entropy(grid(Xs[va]).reshape(-1, K), yt[va].repeat(len(wds)),
                                        reduction="none").view(len(wds), -1).mean(1)
                g = int(va_ce.argmin())
                best = grid.select(g)
                probs[d, te] = torch.softmax(best(Xs[te])[0], -1).cpu().numpy()
                if d == 0:
                    d0_models[f] = (mu, sd, best)
                    if imp is not None:
                        imp += best.W[0].pow(2).sum(-1) / folds
                if transfer:
                    mu0, sd0, m0 = d0_models[f]
                    tprobs[d, te] = torch.softmax(m0((X[te] - mu0) / sd0)[0], -1).cpu().numpy()
            del grid
        del X
    torch.backends.cuda.matmul.allow_tf32 = _tf32
    return {"probs": probs, "transfer_probs": tprobs, "importance": None if imp is None else imp.cpu().numpy()}
