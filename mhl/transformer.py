"""Same protocol on a Transformer (e.g. Pythia), for a baseline.

The sequence [prefix][passage][distractor] is fed incrementally with a KV cache.
At each distance the question is appended (right-padded, read at each example's last
real token), then the cache is cropped back so the next distance continues from the
clean stream. Optionally records the residual stream at the last distractor token.
"""
from __future__ import annotations

import time

import numpy as np
import torch


def load_transformer(name: str, device: str, dtype: str = "float32", tiny_random: bool = False, vocab: int = 4096):
    from transformers import AutoModelForCausalLM, GPTNeoXConfig, GPTNeoXForCausalLM
    dt = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
    if tiny_random:
        torch.manual_seed(0)
        cfg = GPTNeoXConfig(vocab_size=vocab, hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                            intermediate_size=128, max_position_embeddings=1024)
        model = GPTNeoXForCausalLM(cfg)
    else:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dt)
    model.to(device=device, dtype=dt).eval()
    return model


def _cache_kw(model):
    """Newer transformers call the argument `cache`; older ones `past_key_values`."""
    import inspect
    params = inspect.signature(model.forward).parameters
    return "cache" if "cache" in params else "past_key_values"


def _crop(cache, keep: int):
    # a negative value means "remove that many tokens" in every transformers version
    extra = cache.get_seq_length() - keep
    if extra > 0:
        cache.crop(-extra)


def max_context(model) -> int:
    return int(getattr(model.config, "max_position_embeddings", 2048))


@torch.no_grad()
def extract_transformer(model, tok, cset, stream, offsets, dists, context_before, batch_size=16,
                        layers=(), log=print):
    from transformers import DynamicCache
    E = context_before
    dev = next(model.parameters()).device
    exs = cset.examples
    n, nd = len(exs), len(dists)
    enc = [tok.encode("\n\n" + e.text + "\n\n") for e in exs]
    if max(len(c) for c in enc) > E - 8:
        raise ValueError("passage longer than context_before-8; raise --context-before")
    q_enc = [tok.encode("\n\n" + e.query) for e in exs]
    cand_ids = [tok.encode(c)[0] for c in cset.candidates]
    if len(set(cand_ids)) != len(cand_ids):
        raise ValueError(f"{cset.name}: answer candidates share a first token")
    pad = tok.pad_id
    d_max = dists[-1]
    p_off, d_off = offsets
    H = model.config.hidden_size
    logp = np.zeros((nd, n, len(cand_ids)), dtype=np.float32)
    feats = {(l, "resid"): torch.empty(n, nd, H, dtype=torch.float32) for l in layers}
    t0 = time.time()
    for b0 in range(0, n, batch_size):
        idx = list(range(b0, min(n, b0 + batch_size)))
        B = len(idx)
        rows = []
        for i in idx:
            pre = stream[p_off[i]: p_off[i] + E - len(enc[i])]
            rows.append(np.concatenate([pre, np.asarray(enc[i], dtype=np.int64), stream[d_off[i]: d_off[i] + d_max]]))
        ids = torch.from_numpy(np.stack(rows)).long().to(dev)
        L = max(len(q_enc[i]) for i in idx)
        q = torch.full((B, L), pad, dtype=torch.long)
        for j, i in enumerate(idx):
            q[j, :len(q_enc[i])] = torch.tensor(q_enc[i])
        q = q.to(dev)
        q_last = torch.tensor([len(q_enc[i]) - 1 for i in idx], device=dev)
        cache = DynamicCache()
        ck = _cache_kw(model)
        pos = 0
        for k, d in enumerate(dists):
            end = E + d
            out = None
            while pos < end:
                seg_end = min(end, pos + 1024)
                out = model(input_ids=ids[:, pos:seg_end], use_cache=True, output_hidden_states=bool(layers),
                            **{ck: cache})
                pos = seg_end
            for l in layers:  # hidden_states[0] is the embedding output, so layer l is index l+1
                feats[(l, "resid")][idx, k] = out.hidden_states[l + 1][:, -1].float().cpu()
            qo = model(input_ids=q, use_cache=True, **{ck: cache})   # the cache is extended in place
            lg = torch.log_softmax(qo.logits[torch.arange(B, device=dev), q_last].float(), -1)
            logp[k, idx] = lg[:, cand_ids].cpu().numpy()
            _crop(cache, end)
        done = idx[-1] + 1
        rate = done / (time.time() - t0)
        log(f"  {cset.name}: {done}/{n} examples ({rate:.1f} ex/s, eta {(n - done) / rate / 60:.1f} min)")
    return {"behavioral": logp, "features": feats, "labels": np.array([e.label for e in exs])}
