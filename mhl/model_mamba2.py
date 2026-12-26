"""Stateful pure-PyTorch forward pass for Mamba-2 checkpoints.

Same interface as `StatefulMamba` in model.py, so every experiment script works
unchanged. A Mamba-2 layer keeps a state of shape (heads, head_dim, d_state); we
expose it with D = heads * head_dim "channels" of N = d_state numbers, so features,
ablations and channel timescales line up with the Mamba-1 code (the decay A and the
step size dt are shared by all channels of a head).

Loads either a HuggingFace-format Mamba-2 checkpoint or an original
`state-spaces/mamba2-*` checkpoint (mamba_ssm format), which is converted on load.
"""
from __future__ import annotations

import json
import math

import torch
import torch.nn.functional as F

from .model import SegmentOutput

NEOX_TOKENIZER = "EleutherAI/gpt-neox-20b"   # tokenizer of the state-spaces Mamba-2 models


# ----------------------------------------------------------------------------- chunked SSD scan
def _segsum(x):
    """Stable segment sum: out[..., i, j] = sum_{k=j+1..i} x[..., k] for j <= i, -inf above."""
    T = x.size(-1)
    x = x[..., None].expand(*x.shape, T)
    mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=-1)
    x = x.masked_fill(~mask, 0)
    s = torch.cumsum(x, dim=-2)
    mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=0)
    return s.masked_fill(~mask, -torch.inf)


def ssd_scan(x, dt, A, B, C, chunk, D, h0):
    """Mamba-2 state space scan (same algorithm as HF's torch path).
    x (b,T,h,p)  dt (b,T,h) after softplus/clamp  A (h,)  B,C (b,T,h,n)  D (h,)  h0 (b,h,p,n)
    Returns y (b,T,h,p) and the final state (b,h,p,n), all float32."""
    b, T, h, p = x.shape
    x = x.float()
    pad = (chunk - T % chunk) % chunk
    Dres = D.float()[:, None] * x
    xd = x * dt[..., None]
    Adt = A.float()[None, None, :] * dt                        # (b,T,h)

    def chunks(t):
        if pad:
            t = F.pad(t, (0, 0) * (t.dim() - 2) + (0, pad))
        return t.reshape(b, -1, chunk, *t.shape[2:])
    xd, Adt, B, C = chunks(xd), chunks(Adt), chunks(B.float()), chunks(C.float())
    Adt = Adt.permute(0, 3, 1, 2)                               # (b,h,c,l)
    Acum = torch.cumsum(Adt, dim=-1)
    L = torch.exp(_segsum(Adt))                                 # (b,h,c,l,s)
    y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, L, xd)
    decay_states = torch.exp(Acum[..., -1:] - Acum)             # (b,h,c,l)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, decay_states, xd)
    states = torch.cat([h0[:, None].float(), states], dim=1)
    decay_chunk = torch.exp(_segsum(F.pad(Acum[..., -1], (1, 0))))   # (b,h,c+1,c+1)
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
    states, final = new_states[:, :-1], new_states[:, -1]
    y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, states, torch.exp(Acum))
    y = (y_diag + y_off).reshape(b, -1, h, p)[:, :T]
    return y + Dres, final


# ----------------------------------------------------------------------------- model wrapper
class StatefulMamba2:
    def __init__(self, hf_model, scan_chunk: int = 64):
        self.hf = hf_model.eval()
        bb = hf_model.backbone
        self.embeddings = bb.embeddings
        self.layers = bb.layers
        self.norm_f = bb.norm_f
        self.lm_head = hf_model.lm_head
        cfg = hf_model.config
        self.cfg = cfg
        self.n_layers = len(self.layers)
        self.H = cfg.hidden_size
        self.heads = cfg.num_heads
        self.P = cfg.head_dim
        self.D = self.heads * self.P            # "channels", as in Mamba-1
        self.N = cfg.state_size
        self.G = cfg.n_groups
        self.K = cfg.conv_kernel
        self.inner = int(cfg.expand * cfg.hidden_size)
        self.conv_dim = self.inner + 2 * self.G * self.N
        self.chunk = int(cfg.chunk_size)
        self.dt_limit = tuple(cfg.time_step_limit)
        self.residual_in_fp32 = bool(getattr(cfg, "residual_in_fp32", True))
        self.A_head = [(-torch.exp(l.mixer.A_log.float())).detach() for l in self.layers]   # (heads,)
        # per-channel view (D, N) so that channel timescales work as for Mamba-1
        self.A = [a.repeat_interleave(self.P)[:, None].expand(-1, self.N).contiguous() for a in self.A_head]

    @property
    def device(self):
        return self.embeddings.weight.device

    @property
    def dtype(self):
        return self.embeddings.weight.dtype

    def init_state(self, batch: int):
        dev = self.device
        return [{"conv": torch.zeros(batch, self.conv_dim, self.K - 1, device=dev, dtype=self.dtype),
                 "ssm": torch.zeros(batch, self.heads, self.P, self.N, device=dev, dtype=torch.float32)}
                for _ in range(self.n_layers)]

    def _mixer(self, l, x, st, track_dt):
        mix = self.layers[l].mixer
        b, T, _ = x.shape
        proj = mix.in_proj(x)
        gate, xBC, dt = proj.split([self.inner, self.conv_dim, self.heads], dim=-1)
        xBC = xBC.transpose(1, 2)                                            # (b, conv_dim, T)
        xfull = torch.cat([st["conv"].to(xBC.dtype), xBC], dim=2)
        new_conv = xfull[:, :, -(self.K - 1):].contiguous()
        xBC = F.silu(F.conv1d(xfull, mix.conv1d.weight, mix.conv1d.bias, groups=self.conv_dim)).transpose(1, 2)
        xs, Bm, Cm = torch.split(xBC, [self.inner, self.G * self.N, self.G * self.N], dim=-1)
        dt = F.softplus(dt.float() + mix.dt_bias.float())
        dt = torch.clamp(dt, min=self.dt_limit[0], max=self.dt_limit[1])
        rep = self.heads // self.G
        Bm = Bm.reshape(b, T, self.G, self.N).repeat_interleave(rep, dim=2)
        Cm = Cm.reshape(b, T, self.G, self.N).repeat_interleave(rep, dim=2)
        y, ssm = ssd_scan(xs.reshape(b, T, self.heads, self.P), dt, self.A_head[l], Bm, Cm,
                          min(self.chunk, max(T, 1)), mix.D, st["ssm"])
        y = mix.norm(y.reshape(b, T, self.inner), gate)
        out = mix.out_proj(y.to(x.dtype))
        dt_sum = dt.sum(dim=(0, 1)).repeat_interleave(self.P) if track_dt else None
        return out, {"conv": new_conv, "ssm": ssm}, dt_sum

    @torch.no_grad()
    def forward_segment(self, ids, state, capture_layers=(), track_dt=False) -> SegmentOutput:
        capture_layers = set(capture_layers)
        h = self.embeddings(ids)
        new_state, captures, dt_sums = [], {}, {}
        for l, layer in enumerate(self.layers):
            residual = h
            x = layer.norm(h.to(layer.norm.weight.dtype))
            if self.residual_in_fp32:
                residual = residual.to(torch.float32)
            y, st, dts = self._mixer(l, x, state[l], track_dt and l in capture_layers)
            h = residual + y
            new_state.append(st)
            if l in capture_layers:
                captures[l] = {"ssm": st["ssm"], "resid": h[:, -1].float()}
                if dts is not None:
                    dt_sums[l] = dts
        return SegmentOutput(hidden=h, state=new_state, captures=captures, dt_sum=dt_sums,
                             dt_count=ids.shape[0] * ids.shape[1] if track_dt else 0)

    @torch.no_grad()
    def logits(self, hidden):
        return self.lm_head(self.norm_f(hidden.to(self.norm_f.weight.dtype))).float()


# ----------------------------------------------------------------------------- loading
def is_mamba2(name: str) -> bool:
    return "mamba2" in name.lower() or "mamba-2" in name.lower()


def _config_from_ssm(c: dict, vocab: int):
    from transformers import Mamba2Config
    s = c.get("ssm_cfg", {}) or {}
    hidden = c["d_model"]
    expand = s.get("expand", 2)
    headdim = s.get("headdim", 64)
    return Mamba2Config(
        vocab_size=vocab, hidden_size=hidden, num_hidden_layers=c["n_layer"], state_size=s.get("d_state", 128),
        head_dim=headdim, num_heads=expand * hidden // headdim, expand=expand, n_groups=s.get("ngroups", 1),
        conv_kernel=s.get("d_conv", 4), chunk_size=s.get("chunk_size", 256), use_bias=s.get("bias", False),
        use_conv_bias=s.get("conv_bias", True), residual_in_fp32=c.get("residual_in_fp32", True),
        tie_word_embeddings=c.get("tie_embeddings", True), layer_norm_epsilon=1e-5,
        time_step_limit=tuple(s.get("dt_limit", (0.0, float("inf")))))


def _load_ssm_checkpoint(name: str, dtype):
    """Original mamba_ssm checkpoint (config.json with d_model/n_layer/ssm_cfg + pytorch_model.bin)."""
    from huggingface_hub import hf_hub_download
    from transformers import Mamba2ForCausalLM
    c = json.load(open(hf_hub_download(name, "config.json")))
    sd = torch.load(hf_hub_download(name, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    sd = {k.replace("backbone.embedding.", "backbone.embeddings."): v for k, v in sd.items()}
    vocab = sd["backbone.embeddings.weight"].shape[0]
    cfg = _config_from_ssm(c, vocab)
    model = Mamba2ForCausalLM(cfg)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if k != "lm_head.weight"]
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    if "lm_head.weight" not in sd:
        model.lm_head.weight = model.backbone.embeddings.weight
    return model.to(dtype)


def load_mamba2(name: str, device: str, dtype: str = "float32", scan_chunk: int = 64, tiny_random: bool = False):
    from transformers import Mamba2Config, Mamba2ForCausalLM
    tdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
    if tiny_random:
        torch.manual_seed(0)
        cfg = Mamba2Config(vocab_size=4096, hidden_size=64, num_hidden_layers=4, state_size=16, head_dim=16,
                           num_heads=8, expand=2, n_groups=1, conv_kernel=4, chunk_size=32,
                           tie_word_embeddings=True)
        model = Mamba2ForCausalLM(cfg)
        with torch.no_grad():   # spread the decays so the test exercises slow and fast heads
            for l in model.backbone.layers:
                l.mixer.A_log.copy_(torch.linspace(-2, 1.5, cfg.num_heads))
                l.mixer.dt_bias.copy_(torch.linspace(-4, 0, cfg.num_heads))
    else:
        try:
            model = Mamba2ForCausalLM.from_pretrained(name, dtype=tdtype)
        except Exception:
            model = _load_ssm_checkpoint(name, tdtype)
    return StatefulMamba2(model.to(device=device, dtype=tdtype).eval(), scan_chunk=scan_chunk)


def tokenizer_name(name: str) -> str:
    """The state-spaces Mamba-2 repos ship no tokenizer; they use GPT-NeoX-20B's."""
    return NEOX_TOKENIZER if name.startswith("state-spaces/") else name
