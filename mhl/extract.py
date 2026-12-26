"""Run concept passages through the model and record states at each distance.

Layout: [prefix][concept passage][distractor]. Every passage ends at position E;
distance d counts distractor tokens after the passage.

At each distance the question is run from a copy of the state (the stream state is
never changed by it). Optional extras at each distance:
  * query features: residual stream and/or SSM state after the last question token
  * ablations: the question is also run after zeroing, mean-replacing or swapping one
    or more layers' SSM state, to test whether those layers carry the answer.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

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
    query_features: tuple = ()      # subset of ("resid", "ssm"): captured after the last question token
    feature_dtype: object = None    # storage dtype for captured features (default float32)
    align_prefix: bool = False      # end every prefix at the same stream position (matched design)
    ablate_sets: tuple = ()         # tuples of layer indices, e.g. ((25,), (41,), (25, 41))
    ablate_distances: tuple = ()    # distances (values, must be in `distances`) at which to ablate
    ablate_modes: tuple = ("zero", "mean", "swap")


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


def feature_bytes(sm, cfg: ExtractConfig, n: int) -> int:
    """Host RAM needed for the features of one concept."""
    nd = len(cfg.distances)
    per = 0
    F_ssm = cfg.proj_dim or sm.D * sm.N
    if "ssm" in cfg.features:
        per += F_ssm
    if "resid" in cfg.features:
        per += sm.H
    if "resid" in cfg.query_features:
        per += sm.H
    if "ssm" in cfg.query_features:
        per += sm.D * sm.N
    size = torch.empty((), dtype=cfg.feature_dtype or torch.float32).element_size()
    return n * nd * per * len(cfg.layers) * size


def _index_state(state, ix):
    return [{k: v[ix] for k, v in st.items()} for st in state]


def _ablate(state, layers, mode, donor):
    """Copy of `state` with the SSM state of `layers` replaced."""
    new = list(state)
    B = state[0]["ssm"].shape[0]
    for l in layers:
        s = state[l]["ssm"]
        if mode == "zero" or (mode == "mean" and B < 2):
            r = torch.zeros_like(s)
        elif mode == "mean":  # leave-one-out batch mean, so an example never sees its own state
            r = (s.sum(0, keepdim=True) - s) / (B - 1)
        elif mode == "swap":
            r = s[donor]
        else:
            raise ValueError(mode)
        new[l] = {**state[l], "ssm": r}
    return new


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

    behavioral = cfg.behavioral
    cand_ids = [tok.encode(c)[0] for c in cset.candidates]
    if behavioral and len(set(cand_ids)) != len(cand_ids):
        log(f"[warn] {cset.name}: answer candidates share a first token; behavioral readout disabled")
        behavioral = False
    q_enc = [tok.encode("\n\n" + e.query) for e in exs]
    abl_k = [dists.index(d) for d in cfg.ablate_distances if d in dists] if behavioral else []
    if cfg.ablate_distances and len(abl_k) != len(cfg.ablate_distances) and behavioral:
        log(f"[warn] some ablation distances are not in --distances and are skipped: {cfg.ablate_distances}")

    F_ssm = sm.D * sm.N
    proj = {}
    if cfg.proj_dim and "ssm" in cfg.features:
        proj = {l: _projector(F_ssm, cfg.proj_dim, l, dev, cfg.seed) for l in cfg.layers}
    fdt = cfg.feature_dtype or torch.float32
    feats = {}
    for l in cfg.layers:
        if "ssm" in cfg.features:
            feats[(l, "ssm")] = torch.empty(n, nd, cfg.proj_dim or F_ssm, dtype=fdt)
        if "resid" in cfg.features:
            feats[(l, "resid")] = torch.empty(n, nd, sm.H, dtype=fdt)
        if "resid" in cfg.query_features:
            feats[(l, "query")] = torch.empty(n, nd, sm.H, dtype=fdt)
        if "ssm" in cfg.query_features:
            feats[(l, "query_ssm")] = torch.empty(n, nd, F_ssm, dtype=fdt)
    qlayers = cfg.layers if cfg.query_features else ()
    beh = np.zeros((nd, n, len(cand_ids)), dtype=np.float32) if behavioral else None
    abl = {(tuple(s), m): np.zeros((len(abl_k), n, len(cand_ids)), dtype=np.float32)
           for s in cfg.ablate_sets for m in cfg.ablate_modes} if abl_k else {}
    donors = np.zeros(n, dtype=np.int64)
    dt_sum = {l: torch.zeros(sm.D, device=dev, dtype=torch.float64) for l in cfg.layers}
    dt_count = 0

    t0 = time.time()
    for b0 in range(0, n, cfg.batch_size):
        idx = list(range(b0, min(n, b0 + cfg.batch_size)))
        B = len(idx)
        # swap donor: the next example in the batch (wraps around); fixed for every distance
        donor_local = torch.tensor([(j + 1) % B for j in range(B)], device=dev)
        donors[idx] = [idx[(j + 1) % B] for j in range(B)]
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
        state = sm.init_state(B)
        pos, last = 0, None
        qs = [q_enc[i] for i in idx]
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
                    x = cap["ssm"].reshape(B, -1)
                    if proj:
                        x = x.half() @ proj[l]
                    feats[(l, "ssm")][idx, k] = x.to(fdt).cpu()
                if "resid" in cfg.features:
                    feats[(l, "resid")][idx, k] = cap["resid"].to(fdt).cpu()
            if behavioral or qlayers:
                lp, qcap = query_logprobs(sm, state, qs, cand_ids, capture_layers=qlayers)
                if behavioral:
                    beh[k, idx] = lp
                for l, c in qcap.items():
                    if "resid" in cfg.query_features:
                        feats[(l, "query")][idx, k] = c["resid"].to(fdt).cpu()
                    if "ssm" in cfg.query_features:
                        feats[(l, "query_ssm")][idx, k] = c["ssm"].reshape(B, -1).to(fdt).cpu()
            if k in abl_k:
                kk = abl_k.index(k)
                for (lset, mode), arr in abl.items():
                    st2 = _ablate(state, lset, mode, donor_local)
                    arr[kk, idx] = query_logprobs(sm, st2, qs, cand_ids)[0]
        done = idx[-1] + 1
        rate = done / (time.time() - t0)
        log(f"  {cset.name}: {done}/{n} examples  ({rate:.1f} ex/s, eta {(n - done) / rate / 60:.1f} min)")

    timescale_dt = {l: (dt_sum[l] / max(dt_count, 1)).float().cpu() for l in cfg.layers}
    return {"features": feats, "behavioral": beh, "mean_dt": timescale_dt,
            "labels": np.array([e.label for e in exs]), "behavioral_enabled": behavioral,
            "ablation": abl, "ablation_distances": [dists[k] for k in abl_k], "donors": donors}


def query_logprobs(sm, state, q_ids, cand_ids, capture_layers=()):
    """Log-probs of the answer candidates' first tokens after each question.
    Questions are grouped by length and run without padding, so the captured residual
    and SSM state are exactly those after the last real question token."""
    B = len(q_ids)
    out_lp = np.zeros((B, len(cand_ids)), dtype=np.float32)
    caps = {l: {} for l in capture_layers}
    by_len = {}
    for i, q in enumerate(q_ids):
        by_len.setdefault(len(q), []).append(i)
    for L, members in by_len.items():
        ix = torch.tensor(members, device=sm.device)
        st = state if len(members) == B else _index_state(state, ix)
        arr = torch.tensor([q_ids[i] for i in members], dtype=torch.long, device=sm.device)
        out = sm.forward_segment(arr, st, capture_layers=capture_layers)
        logp = torch.log_softmax(sm.logits(out.hidden[:, -1]), dim=-1)
        out_lp[members] = logp[:, cand_ids].cpu().numpy()
        for l in capture_layers:
            for name, v in out.captures[l].items():
                if name not in caps[l]:
                    caps[l][name] = torch.empty((B,) + tuple(v.shape[1:]), dtype=v.dtype, device=v.device)
                caps[l][name][ix] = v
    return out_lp, caps
