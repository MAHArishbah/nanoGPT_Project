"""
Small FineWeb-Edu sample for the Run 5 router-fix ablation (CPU).

Streams documents from HuggingFaceFW/fineweb-edu sample/10BT (the same source as Run 5),
GPT-2 tokenises them (<|endoftext|> before every document) and writes
data/fineweb_small/train.bin and val.bin as uint16, the format train.py reads.

$ python experiments/run5_fix_ablation/prep_data.py [--train-tokens 40000000] [--val-tokens 1000000]
"""

import argparse
from pathlib import Path

import numpy as np
import tiktoken
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "fineweb_small"


def main(train_tokens: int, val_tokens: int) -> None:
    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token
    OUT.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    # validation first (so it never overlaps train), then train
    targets = [("val.bin", val_tokens), ("train.bin", train_tokens)]
    it = iter(ds)
    for name, budget in targets:
        buf, n = [], 0
        while n < budget:
            doc = next(it)
            ids = np.array([eot] + enc.encode_ordinary(doc["text"]), dtype=np.uint16)
            buf.append(ids)
            n += ids.size
        arr = np.concatenate(buf)[:budget]
        tmp = OUT / (name + ".tmp")
        arr.tofile(tmp)
        tmp.replace(OUT / name)  # only a complete file ever has the final name
        print(f"wrote {OUT / name}: {arr.size:,} tokens", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tokens", type=int, default=40_000_000)
    ap.add_argument("--val-tokens", type=int, default=1_000_000)
    a = ap.parse_args()
    main(a.train_tokens, a.val_tokens)
