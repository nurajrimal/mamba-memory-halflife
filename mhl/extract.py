"""Run concept passages through the model and record states at each distance.

Layout: [prefix][concept passage][distractor]. Every passage ends at position E;
distance d counts distractor tokens after the passage."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class ExtractConfig:
    distances: list
    context_before: int = 128
    layers: tuple = ()
    features: tuple = ("ssm", "resid")
    batch_size: int = 32
    max_seg: int = 512
    behavioral: bool = True
    proj_dim: int = 0
    seed: int = 0
    query_features: bool = False   # also capture the residual stream at the last query token
    feature_dtype: object = None   # storage dtype for captured features (default float16)
    align_prefix: bool = False     # end every prefix at the same stream position (matched design)


def sample_offsets(n: int, stream_len: int, context_before: int, d_max: int, seed: int):
    """Per-example stream offsets; example i gets the same distractor in every concept."""
    rng = np.random.default_rng(seed)
    hi_p = stream_len - context_before - 1
    hi_d = stream_len - d_max - 1
    if hi_p <= 0 or hi_d <= 0:
        raise ValueError("Distractor stream too short; increase --stream-tokens.")
    return rng.integers(0, hi_p, size=n), rng.integers(0, hi_d, size=n)


def _projector(F: int, P: int, layer: int, device, seed: int):
    g = torch.Generator(device="cpu").manual_seed(seed * 1000 + layer)
    return (torch.randn(F, P, generator=g) / math.sqrt(P)).to(device=device, dtype=torch.float16)


@torch.no_grad()
def extract_concept(sm, tok, cset, stream: np.ndarray, offsets, cfg: ExtractConfig, log=print):
    E = cfg.context_before
    dists = list(cfg.distances)
    assert dists[0] == 0 and dists == sorted(dists), "distances must be sorted and start at 0"
    d_max = dists[-1]
    nd = len(dists)
    exs = cset.examples
    n = len(exs)
    dev = sm.device

    enc = [tok.encode("\n\n" + e.text + "\n\n") for e in exs]
    too_long = [i for i, c in enumerate(enc) if len(c) > E - 8]
    if too_long:
        raise ValueError(f"{len(too_long)} concept passages longer than context_before-8={E-8} tokens; "
                         f"raise --context-before")
    p_off, d_off = offsets

    # behavioral readout setup
    behavioral = cfg.behavioral
    cand_ids = [tok.encode(c)[0] for c in cset.candidates]
    if behavioral and len(set(cand_ids)) != len(cand_ids):
        log(f"[warn] {cset.name}: answer candidates share a first token; behavioral readout disabled")
        behavioral = False
    q_enc = [tok.encode("\n\n" + e.query) for e in exs]

    F_ssm = sm.D * sm.N
    proj = {}
    if cfg.proj_dim and "ssm" in cfg.features:
        proj = {l: _projector(F_ssm, cfg.proj_dim, l, dev, cfg.seed) for l in cfg.layers}
    fdt = cfg.feature_dtype or torch.float16
    feats = {}
    for l in cfg.layers:
        if "ssm" in cfg.features:
            feats[(l, "ssm")] = torch.empty(n, nd, cfg.proj_dim or F_ssm, dtype=fdt)
        if "resid" in cfg.features:
            feats[(l, "resid")] = torch.empty(n, nd, sm.H, dtype=fdt)
        if cfg.query_features:
            feats[(l, "query")] = torch.empty(n, nd, sm.H, dtype=fdt)
    beh = np.zeros((nd, n, len(cand_ids)), dtype=np.float32) if behavioral else None
    dt_sum = {l: torch.zeros(sm.D, device=dev, dtype=torch.float64) for l in cfg.layers}
    dt_count = 0

    t0 = time.time()
    for b0 in range(0, n, cfg.batch_size):
        idx = list(range(b0, min(n, b0 + cfg.batch_size)))
        rows = []
        for i in idx:
            pre_len = E - len(enc[i])
            if cfg.align_prefix:
                pre = stream[p_off[i] + len(enc[i]): p_off[i] + E]
            else:
                pre = stream[p_off[i]: p_off[i] + pre_len]
            dis = stream[d_off[i]: d_off[i] + d_max]
            rows.append(np.concatenate([pre, np.asarray(enc[i], dtype=np.int32), dis]))
        ids = torch.from_numpy(np.stack(rows)).long().to(dev)
        state = sm.init_state(len(idx))
        pos, last = 0, None
        for k, d in enumerate(dists):
            end = E + d
            while pos < end:
                seg_end = min(end, pos + cfg.max_seg) if pos >= E else min(end, E)
                in_distractor = pos >= E
                last = sm.forward_segment(ids[:, pos:seg_end], state, capture_layers=cfg.layers,
                                          track_dt=in_distractor)
                state = last.state
                if in_distractor:
                    for l, s in last.dt_sum.items():
                        dt_sum[l] += s.double()
                    dt_count += last.dt_count
                pos = seg_end
            for l in cfg.layers:
                cap = last.captures[l]
                if "ssm" in cfg.features:
                    x = cap["ssm"].reshape(len(idx), -1)
                    if proj:
                        x = x.half() @ proj[l]
                    feats[(l, "ssm")][idx, k] = x.to(fdt).cpu()
                if "resid" in cfg.features:
                    feats[(l, "resid")][idx, k] = cap["resid"].to(fdt).cpu()
            if behavioral or cfg.query_features:
                lp, qcap = _query_logprobs(sm, state, [q_enc[i] for i in idx], cand_ids, tok.pad_id,
                                           capture_layers=cfg.layers if cfg.query_features else ())
                if behavioral:
                    beh[k, idx] = lp
                for l, c in qcap.items():
                    feats[(l, "query")][idx, k] = c["resid"].to(fdt).cpu()
        done = idx[-1] + 1
        rate = done / (time.time() - t0)
        log(f"  {cset.name}: {done}/{n} examples  ({rate:.1f} ex/s, eta {(n - done) / rate / 60:.1f} min)")

    timescale_dt = {l: (dt_sum[l] / max(dt_count, 1)).float().cpu() for l in cfg.layers}
    return {"features": feats, "behavioral": beh, "mean_dt": timescale_dt,
            "labels": np.array([e.label for e in exs]), "behavioral_enabled": behavioral}


def _query_logprobs(sm, state, q_ids, cand_ids, pad_id, capture_layers=()):
    """Log-probs of the answer candidates' first tokens after each (right-padded) query."""
    L = max(len(q) for q in q_ids)
    arr = torch.full((len(q_ids), L), pad_id, dtype=torch.long)
    for i, q in enumerate(q_ids):
        arr[i, :len(q)] = torch.tensor(q)
    last = torch.tensor([len(q) - 1 for q in q_ids], device=sm.device)
    out = sm.forward_segment(arr.to(sm.device), state, capture_layers=capture_layers, capture_pos=last)
    h = out.hidden[torch.arange(len(q_ids), device=sm.device), last]
    logp = torch.log_softmax(sm.logits(h), dim=-1)
    return logp[:, cand_ids].cpu().numpy(), out.captures
