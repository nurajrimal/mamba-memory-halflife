"""Stateful pure-PyTorch forward pass for HuggingFace Mamba-1 checkpoints.

Reads the SSM state of any layer at any position and resumes from a saved state.
No custom CUDA kernels are needed. `verify_against_hf` checks the logits against
the reference implementation."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


@dataclass
class SegmentOutput:
    hidden: torch.Tensor                     # (B, T, H) output of last block (pre norm_f)
    state: list                              # new per-layer state (input state is not mutated)
    captures: dict = field(default_factory=dict)  # layer -> {"ssm": (B,D,N), "resid": (B,H)}
    dt_sum: dict = field(default_factory=dict)    # layer -> (D,) sum of dt over (B,T)
    dt_count: int = 0


class StatefulMamba:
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
        self.D = cfg.intermediate_size
        self.N = cfg.state_size
        self.K = cfg.conv_kernel
        self.R = int(cfg.time_step_rank)
        self.residual_in_fp32 = bool(getattr(cfg, "residual_in_fp32", True))
        self.scan_chunk = scan_chunk
        # Falcon-Mamba style extra norms on dt/B/C are not supported.
        if cfg.model_type != "mamba":
            raise NotImplementedError(f"Only Mamba-1 (model_type='mamba') is supported, got {cfg.model_type!r}.")
        self.A = [(-torch.exp(l.mixer.A_log.float())).detach() for l in self.layers]  # (D, N)

    @property
    def device(self):
        return self.embeddings.weight.device

    @property
    def dtype(self):
        return self.embeddings.weight.dtype

    def init_state(self, batch: int):
        dev = self.device
        return [
            {
                "conv": torch.zeros(batch, self.D, self.K - 1, device=dev, dtype=self.dtype),
                "ssm": torch.zeros(batch, self.D, self.N, device=dev, dtype=torch.float32),
            }
            for _ in range(self.n_layers)
        ]

    # ------------------------------------------------------------------ mixer
    def _mixer(self, l: int, x: torch.Tensor, st: dict, track_dt: bool):
        mix = self.layers[l].mixer
        Bsz, T, _ = x.shape
        D, N, K = self.D, self.N, self.K

        proj = mix.in_proj(x).transpose(1, 2)            # (B, 2D, T)
        xs, gate = proj.chunk(2, dim=1)                  # (B, D, T) each

        # causal depthwise conv, continuing from the stored window
        xfull = torch.cat([st["conv"].to(xs.dtype), xs], dim=2)   # (B, D, K-1+T)
        new_conv = xfull[:, :, -(K - 1):].contiguous()
        xc = F.conv1d(xfull, mix.conv1d.weight, mix.conv1d.bias, groups=D)  # (B, D, T)
        xc = mix.act(xc)

        params = mix.x_proj(xc.transpose(1, 2))          # (B, T, R+2N)
        ts, Bm, Cm = torch.split(params, [self.R, N, N], dim=-1)
        dt = F.softplus(mix.dt_proj(ts).float())         # (B, T, D)

        A = self.A[l]                                    # (D, N)
        xcT = xc.transpose(1, 2).float()                 # (B, T, D)
        ssm = st["ssm"]
        ys = []
        for s in range(0, T, self.scan_chunk):
            e = min(T, s + self.scan_chunk)
            dt_c = dt[:, s:e].transpose(0, 1)            # (t, B, D)
            dA = torch.exp(dt_c.unsqueeze(-1) * A)       # (t, B, D, N)
            dBu = (dt_c * xcT[:, s:e].transpose(0, 1)).unsqueeze(-1) * Bm[:, s:e].float().transpose(0, 1).unsqueeze(2)
            states = torch.empty_like(dA)
            prev = ssm
            for i in range(e - s):
                torch.addcmul(dBu[i], dA[i], prev, out=states[i])
                prev = states[i]
            ssm = states[-1].clone()
            ys.append(torch.einsum("tbdn,btn->btd", states, Cm[:, s:e].float()))
            del dA, dBu, states
        y = torch.cat(ys, dim=1)                         # (B, T, D)
        y = y + xcT * mix.D.float()
        y = y * mix.act(gate.transpose(1, 2).float())
        out = mix.out_proj(y.to(x.dtype))
        dt_sum = dt.sum(dim=(0, 1)) if track_dt else None
        return out, {"conv": new_conv, "ssm": ssm}, dt_sum

    # ------------------------------------------------------------------ public
    @torch.no_grad()
    def forward_segment(self, ids: torch.Tensor, state: list, capture_layers=(), track_dt: bool = False
                        ) -> SegmentOutput:
        """Run tokens `ids` (B, T) starting from `state`. Captures the SSM state and the
        residual stream of `capture_layers` at the END of the segment (after token T-1).
        There is no padding support: every row must be real tokens."""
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
    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.norm_f(hidden.to(self.norm_f.weight.dtype))).float()


@torch.no_grad()
def verify_against_hf(sm: StatefulMamba, vocab_size: int, seq_len: int = 96, batch: int = 2, seed: int = 0):
    """Compare our logits with the HF model's logits, both in one pass and when the
    sequence is split into 3 segments (tests state carry). Returns max abs diffs."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab_size, (batch, seq_len), generator=g).to(sm.device)
    ref = sm.hf(input_ids=ids, use_cache=False).logits.float()

    out = sm.forward_segment(ids, sm.init_state(batch))
    ours = sm.logits(out.hidden)

    cuts = [0, seq_len // 3, seq_len // 3 + 7, seq_len]
    state, parts = sm.init_state(batch), []
    for a, b in zip(cuts[:-1], cuts[1:]):
        o = sm.forward_segment(ids[:, a:b], state)
        state = o.state
        parts.append(sm.logits(o.hidden))
    seg = torch.cat(parts, dim=1)
    scale = ref.abs().max().item()
    return {
        "max_abs_diff_full": (ours - ref).abs().max().item(),
        "max_abs_diff_segmented": (seg - ref).abs().max().item(),
        "logit_scale": scale,
    }


def load_model(name: str, device: str, dtype: str = "float32", scan_chunk: int = 64, tiny_random: bool = False):
    """Mamba-1 by default; Mamba-2 when the name contains 'mamba2' (or 'tiny-mamba2' for a test model)."""
    from .model_mamba2 import is_mamba2, load_mamba2
    if is_mamba2(name):
        return load_mamba2(name, device, dtype, scan_chunk, tiny_random=tiny_random)
    from transformers import MambaConfig, MambaForCausalLM

    tdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
    if tiny_random:
        torch.manual_seed(0)
        cfg = MambaConfig(vocab_size=4096, hidden_size=64, num_hidden_layers=4, state_size=16,
                          intermediate_size=128, conv_kernel=4, time_step_rank=8)
        model = MambaForCausalLM(cfg)
    else:
        model = MambaForCausalLM.from_pretrained(name, dtype=tdtype) if _accepts_dtype() else \
            MambaForCausalLM.from_pretrained(name, torch_dtype=tdtype)
    model = model.to(device=device, dtype=tdtype).eval()
    return StatefulMamba(model, scan_chunk=scan_chunk)


def _accepts_dtype():
    import transformers
    major = int(transformers.__version__.split(".")[0])
    return major >= 5
