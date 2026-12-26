#!/usr/bin/env python
"""Check the stateful forward pass against HuggingFace's Mamba.

  python verify_forward.py --model state-spaces/mamba-130m-hf
  python verify_forward.py --tiny-random --device cpu"""
import argparse

import torch

from mhl.model import load_model, verify_against_hf

p = argparse.ArgumentParser()
p.add_argument("--model", default="state-spaces/mamba-130m-hf")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--tiny-random", action="store_true")
p.add_argument("--seq-len", type=int, default=256)
a = p.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False   # same settings as the experiment scripts
torch.backends.cudnn.allow_tf32 = False

sm = load_model(a.model, a.device, "float32", tiny_random=a.tiny_random)
r = verify_against_hf(sm, sm.cfg.vocab_size, seq_len=a.seq_len)
print(r)
ok = max(r["max_abs_diff_full"], r["max_abs_diff_segmented"]) < 1e-3 * max(1.0, r["logit_scale"])
print("PASS" if ok else "FAIL")
