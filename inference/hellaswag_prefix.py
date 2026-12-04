"""
HellaSwag through the engine, with and without prefix caching.

$ python -m inference.hellaswag_prefix --ckpt "out/Modern arch/best.pt" --limit 50

Each example is one context with four endings, i.e. four prompts sharing a prefix. Scoring them is
prompt scoring only (max_tokens=0, prompt_logprobs_from = context length). With prefix caching the
context's full blocks are computed for the first ending and reused by the other three.

Endings are submitted in two waves per batch of examples: ending 0 of every example first, then
endings 1-3. (Requests admitted in the same step cannot share blocks yet: a block is published only
once its K/V are computed.)

Checks: the engine's predictions must equal hellaswag.py's score_example on every example, and the
per-ending losses must agree to float precision; reports the prompt tokens actually computed.
"""

import argparse
import time
from contextlib import nullcontext
from pathlib import Path

import tiktoken
import torch
import torch.nn.functional as F

from hellaswag import load_examples, render_example, score_example
from inference.benchmark import load_model
from inference.config import EngineConfig, SamplingParams
from inference.engine import LLMEngine

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def split_example(tokens, mask):
    """(context, [ending tokens] * 4) from render_example's padded rows."""
    ctx_len = int(mask[0].nonzero()[0])
    ctx = tokens[0, :ctx_len].tolist()
    endings = [tokens[i, ctx_len:ctx_len + int(mask[i].sum())].tolist() for i in range(4)]
    return ctx, endings


@torch.no_grad()
def reference_losses(model, tokens, mask):
    """Per-ending mean loss exactly as hellaswag.score_example computes it (float32, no autocast)."""
    logits, _ = model(tokens, targets=tokens)
    losses = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1),
                             reduction="none").view(4, -1) * mask[:, 1:]
    return losses.sum(1) / mask[:, 1:].sum(1)


def run_engine(model, examples, prefix_caching, block_size, batch):
    engine = LLMEngine(model, EngineConfig(block_size=block_size, enable_prefix_caching=prefix_caching,
                                           max_num_seqs=4 * batch, max_num_batched_tokens=4096))
    mean_losses, sum_losses = [], []
    t0 = time.perf_counter()
    for b in range(0, len(examples), batch):
        chunk = examples[b:b + batch]
        params = [SamplingParams(max_tokens=0, prompt_logprobs_from=len(ctx)) for ctx, _ in chunk]
        first = engine.generate([ctx + ends[0] for ctx, ends in chunk], params)
        rest = engine.generate([ctx + e for ctx, ends in chunk for e in ends[1:]],
                               [p for p in params for _ in range(3)])
        for i in range(len(chunk)):
            outs = [first[i]] + rest[3 * i:3 * i + 3]
            sums = torch.tensor([-sum(o.prompt_logprobs) for o in outs])
            lens = torch.tensor([len(o.prompt_logprobs) for o in outs])
            sum_losses.append(sums)
            mean_losses.append(sums / lens)
    wall = time.perf_counter() - t0
    s = engine.stats
    return mean_losses, sum_losses, wall, s["prompt_tokens"], s["prompt_tokens_computed"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8, help="examples per wave")
    ap.add_argument("--data-dir", default="data/hellaswag")
    args = ap.parse_args()

    model = load_model(args.ckpt, args.device, torch.float32)  # float32: endings can be close
    enc = tiktoken.get_encoding("gpt2")
    raw = load_examples(PROJECT_ROOT / args.data_dir, args.limit)
    rendered = [render_example(ex, enc) for ex in raw]
    assert all(t.size(1) <= model.config.block_size for t, _, _ in rendered), "an example exceeds the context"
    examples = [split_example(t, m) for t, m, _ in rendered]
    labels = [label for _, _, label in rendered]

    print(f"{len(examples)} examples, {args.device}, block size {args.block_size}")
    t0 = time.perf_counter()
    ref_preds, ref_means = [], []
    for t, m, _ in rendered:
        t, m = t.to(args.device), m.to(args.device)
        ref_preds.append(score_example(model, t, m, model.config.block_size, nullcontext())[1])
        ref_means.append(reference_losses(model, t, m).cpu())
    ref_wall = time.perf_counter() - t0
    ref_acc = sum(p == y for p, y in zip(ref_preds, labels)) / len(labels)
    print(f"hellaswag.py score_example: acc_norm {ref_acc:.4f} | {ref_wall:.1f} s")

    for caching in (False, True):
        means, sums, wall, total, computed = run_engine(model, examples, caching, args.block_size, args.batch)
        preds = [int(m.argmin()) for m in means]
        agree = sum(p == r for p, r in zip(preds, ref_preds))
        max_diff = max(float((m - r).abs().max()) for m, r in zip(means, ref_means))
        acc = sum(p == y for p, y in zip(preds, labels)) / len(labels)
        print(f"engine, prefix caching {'on ' if caching else 'off'}: acc_norm {acc:.4f} | predictions equal "
              f"{agree}/{len(preds)} | max |loss diff| {max_diff:.2e} | prompt tokens computed "
              f"{computed:,}/{total:,} ({computed / total:.0%}) | {wall:.1f} s")


if __name__ == "__main__":
    main()
