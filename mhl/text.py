"""Tokenizers and distractor token streams."""
from __future__ import annotations

import os
import random
import re
import zlib

import numpy as np


class HFTokenizer:
    def __init__(self, name: str):
        from transformers import AutoTokenizer
        from .model_mamba2 import is_mamba2, tokenizer_name
        if is_mamba2(name):
            name = tokenizer_name(name)
        self.tok = AutoTokenizer.from_pretrained(name)
        self.name = name.replace("/", "__")
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else (self.tok.eos_token_id or 0)

    def encode(self, text: str):
        return self.tok(text, add_special_tokens=False)["input_ids"]


class ToyTokenizer:
    """Offline word-level hashing tokenizer, only for --tiny-random smoke tests."""
    PAT = re.compile(r"\n|\s?[A-Za-z']+|\s?\d+|\s?[^\sA-Za-z\d]")

    def __init__(self, vocab_size: int = 4096):
        self.V = vocab_size
        self.name = f"toy{vocab_size}"
        self.pad_id = 0

    def encode(self, text: str):
        return [zlib.crc32(p.encode()) % (self.V - 1) + 1 for p in self.PAT.findall(text)]


# --------------------------------------------------------------------------- distractors
_SYN_SUBJ = ["The committee", "A local official", "The report", "The engineer", "Our team", "The survey",
             "The new system", "A spokesperson", "The schedule", "The archive", "The museum", "The council"]
_SYN_VERB = ["reviewed", "described", "updated", "listed", "measured", "recorded", "summarized", "compared",
             "examined", "organized", "documented", "outlined"]
_SYN_OBJ = ["the budget for the next quarter", "the layout of the second floor", "several older documents",
            "the plan for the parking area", "the results of the inventory", "a set of technical drawings",
            "the timetable for the autumn term", "the main entrance and the corridor", "the cost of the repairs",
            "the history of the building", "a list of supplies", "the rules for visitors"]
_SYN_TAIL = ["in the morning", "last week", "before the meeting", "on Tuesday", "after lunch", "in detail",
             "for the second time", "without much discussion", "as planned", "at the end of the day"]


def _synthetic_text(n_sentences: int, seed: int) -> str:
    rng = random.Random(seed)
    out = []
    for i in range(n_sentences):
        out.append(f"{rng.choice(_SYN_SUBJ)} {rng.choice(_SYN_VERB)} {rng.choice(_SYN_OBJ)} {rng.choice(_SYN_TAIL)}.")
        if i % 6 == 5:
            out.append("\n")
    return " ".join(out)


def load_stream(tokenizer, source: str, n_tokens: int, cache_dir: str, seed: int = 0) -> np.ndarray:
    """A long token stream to cut prefixes and distractors from.
    source: 'wikitext' | 'wikitext_nocue' (no answer cities/numbers) | 'synthetic' | 'file:/path/to/text.txt'"""
    os.makedirs(cache_dir, exist_ok=True)
    tag = re.sub(r"[^A-Za-z0-9_.-]", "_", source)[:60]
    if source == "synthetic":  # only the synthetic stream depends on the seed
        tag += f"_s{seed}"
    path = os.path.join(cache_dir, f"stream_{tokenizer.name}_{tag}_{n_tokens}.npy")
    if os.path.exists(path):
        return np.load(path)

    ids: list[int] = []

    def feed(texts):
        buf = []
        for t in texts:
            buf.append(t)
            if len(buf) >= 256:
                ids.extend(tokenizer.encode("".join(buf)))
                buf = []
                if len(ids) >= n_tokens:
                    return True
        if buf:
            ids.extend(tokenizer.encode("".join(buf)))
        return len(ids) >= n_tokens

    if source in ("wikitext", "wikitext_nocue"):
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        if source == "wikitext":
            feed(row["text"] for row in ds if row["text"].strip())
        else:  # drop paragraphs that mention any answer city or code number
            from .concepts import CITIES, NUMBERS
            cue = re.compile(r"\b(" + "|".join(CITIES + NUMBERS) + r")\b")
            feed(row["text"] for row in ds if row["text"].strip() and not cue.search(row["text"]))
    elif source == "synthetic":
        k = 0
        while len(ids) < n_tokens:
            ids.extend(tokenizer.encode(_synthetic_text(2000, seed + k)))
            k += 1
    elif source.startswith("file:"):
        with open(source[5:], encoding="utf-8", errors="ignore") as f:
            feed(iter(f))
        if len(ids) < n_tokens:
            reps = n_tokens // max(len(ids), 1) + 1
            print(f"[warn] {source} has only {len(ids)} tokens; repeating it {reps}x")
            ids = ids * reps
    else:
        raise ValueError(f"unknown distractor source {source!r}")

    arr = np.asarray(ids[:n_tokens], dtype=np.int32)
    np.save(path, arr)
    return arr
