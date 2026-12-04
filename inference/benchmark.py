"""
Benchmark: the current GPT.generate (one request at a time) vs the engine (all requests together).

$ python -m inference.benchmark --ckpt "out/Modern arch/best.pt" --num-prompts 16 --max-tokens 64
$ python -m inference.benchmark --random-model --device cpu                      # no checkpoint needed
$ python -m inference.benchmark --ckpt ... --shared-prefix 256                    # prefix caching at work
$ python -m inference.benchmark --ckpt target.pt --draft-ckpt draft.pt --spec-tokens 4   # speculative

All requests arrive at t=0 (an offline batch), so each request's latencies include its queueing:
  TTFT  time to first token: arrival -> first generated token
  TPOT  time per output token after the first: (finish - first token) / (outputs - 1)
  throughput  all generated tokens / wall time
Every run first checks that the engine's greedy output equals GPT.generate's on a few prompts.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from inference.config import EngineConfig, SamplingParams
from inference.engine import LLMEngine
from model import GPT, GPTConfig, KVCache

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EOT = 50256


def load_model(ckpt: str, device: str, dtype: torch.dtype) -> GPT:
    path = Path(ckpt) if Path(ckpt).is_absolute() else PROJECT_ROOT / ckpt
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT.from_checkpoint(checkpoint)
    return model.to(device=device, dtype=dtype).eval()


def random_model(device: str, dtype: torch.dtype) -> GPT:
    torch.manual_seed(0)
    cfg = GPTConfig(n_layer=4, n_head=4, n_embd=256, norm="rmsnorm", mlp="swiglu", pos_emb="rope")
    return GPT(cfg).to(device=device, dtype=dtype).eval()


def make_prompts(n, min_len, max_len, shared_prefix, vocab, seed):
    g = torch.Generator().manual_seed(seed)
    prefix = torch.randint(0, vocab, (shared_prefix,), generator=g).tolist()
    out = []
    for _ in range(n):
        length = int(torch.randint(min_len, max_len + 1, (1,), generator=g))
        out.append(prefix + torch.randint(0, vocab, (length,), generator=g).tolist())
    return out


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


# ---------------------------------------------------------------- baseline: GPT.generate, timed per token


@torch.inference_mode()
def generate_timed(model: GPT, prompt: list[int], max_new: int, temperature: float, top_k):
    """The cached path of GPT.generate, step by step, recording when each token is produced."""
    device = next(model.parameters()).device
    idx = torch.tensor([prompt], device=device)
    kv = KVCache(model.config.n_layer)
    times, out = [], []
    logits, _ = model(idx, kv_cache=kv)
    for i in range(max_new):
        if i:
            logits, _ = model(idx[:, -1:], kv_cache=kv)
        logits = logits[:, -1, :]
        if temperature == 0:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(torch.softmax(logits, -1), 1)
        idx = torch.cat((idx, nxt), dim=1)
        out.append(int(nxt))  # .item() syncs, so the timestamp is real
        times.append(time.perf_counter())
    return out, times


def run_baseline(model, prompts, params):
    t0 = time.perf_counter()
    ttft, tpot, n_out = [], [], 0
    for p in prompts:
        out, times = generate_timed(model, p, params.max_tokens, params.temperature, params.top_k)
        ttft.append(times[0] - t0)
        if len(times) > 1:
            tpot.append((times[-1] - times[0]) / (len(times) - 1))
        n_out += len(out)
    return dict(wall=time.perf_counter() - t0, ttft=ttft, tpot=tpot, out_tokens=n_out)


def run_engine(engine: LLMEngine, prompts, params):
    sync(engine.runner.device)
    t0 = time.perf_counter()
    rids = [engine.add_request(p, params) for p in prompts]
    for r in rids:  # an offline batch: everyone arrived at t0
        engine.seqs[r].arrival_time = t0
    while engine.has_unfinished():
        engine.step()
    sync(engine.runner.device)
    wall = time.perf_counter() - t0
    outs = [engine.get_output(r) for r in rids]
    ttft = [o.first_token_time - o.arrival_time for o in outs]
    tpot = [(o.finish_time - o.first_token_time) / (len(o.output_ids) - 1) for o in outs if len(o.output_ids) > 1]
    return dict(wall=wall, ttft=ttft, tpot=tpot, out_tokens=sum(len(o.output_ids) for o in outs),
                preemptions=engine.scheduler.num_preemptions, **engine.stats)


def check_greedy(model, engine_factory, prompts, max_new=16):
    """Engine greedy output must equal GPT.generate(top_k=1) token for token."""
    params = SamplingParams(max_tokens=max_new, temperature=0)
    outs = engine_factory().generate(prompts, params)
    bad = 0
    for p, o in zip(prompts, outs):
        idx = torch.tensor([p], device=next(model.parameters()).device)
        ref = model.generate(idx, max_new, top_k=1)[0, len(p):].tolist()
        bad += ref != o.output_ids
    return len(prompts) - bad, len(prompts)


def summary(name, r):
    ms = lambda xs: 1000 * statistics.mean(xs) if xs else float("nan")
    p = lambda xs, q: 1000 * statistics.quantiles(xs, n=100)[q - 1] if len(xs) > 1 else ms(xs)
    row = dict(mode=name, wall_s=round(r["wall"], 2), out_tokens=r["out_tokens"],
               throughput_tok_s=round(r["out_tokens"] / r["wall"], 1),
               ttft_mean_ms=round(ms(r["ttft"]), 1), ttft_p50_ms=round(p(r["ttft"], 50), 1),
               ttft_p90_ms=round(p(r["ttft"], 90), 1), tpot_mean_ms=round(ms(r["tpot"]), 2))
    for k in ("prompt_tokens", "prompt_tokens_computed", "preemptions", "spec_proposed", "spec_accepted"):
        if k in r:
            row[k] = r[k]
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="", help="checkpoint (best.pt / ckpt.pt from train.py)")
    ap.add_argument("--random-model", action="store_true", help="use a small random model instead of a checkpoint")
    ap.add_argument("--draft-ckpt", default="", help="draft model checkpoint, enables speculative decoding")
    ap.add_argument("--spec-tokens", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16"])
    ap.add_argument("--num-prompts", type=int, default=16)
    ap.add_argument("--min-prompt-len", type=int, default=32)
    ap.add_argument("--max-prompt-len", type=int, default=256)
    ap.add_argument("--shared-prefix", type=int, default=0, help="tokens every prompt starts with")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--max-num-seqs", type=int, default=64, help="capped at --num-prompts")
    ap.add_argument("--kv-cache-gb", type=float, default=0.0,
                    help="KV pool size; 0: room for max-num-seqs sequences of (prompt + max tokens)")
    ap.add_argument("--max-batched-tokens", type=int, default=2048)
    ap.add_argument("--no-prefix-caching", action="store_true")
    ap.add_argument("--no-chunked-prefill", action="store_true")
    ap.add_argument("--skip-baseline", action="store_true")
    ap.add_argument("--check-prompts", type=int, default=4, help="prompts in the greedy-equality check (0: skip)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="", help="write the results as JSON here")
    args = ap.parse_args()

    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}.get(
        args.dtype, torch.bfloat16 if args.device.startswith("cuda") else torch.float32)
    torch.set_float32_matmul_precision("high")
    if args.random_model:
        model = random_model(args.device, dtype)
    elif args.ckpt:
        model = load_model(args.ckpt, args.device, dtype)
    else:
        ap.error("give --ckpt or --random-model")
    draft = load_model(args.draft_ckpt, args.device, dtype) if args.draft_ckpt else None
    k = args.spec_tokens if draft is not None else 0
    ctx = model.config.block_size
    if args.shared_prefix + args.max_prompt_len + args.max_tokens > ctx:
        ap.error(f"shared prefix + prompt + max tokens must fit the model's context ({ctx})")

    max_seqs = min(args.max_num_seqs, args.num_prompts)
    # default pool: every running sequence can reach its full length (prompt + max tokens), plus a margin
    # so one full-context sequence always fits; no more, so a 124M model fits in a laptop's RAM
    seq_len = args.shared_prefix + args.max_prompt_len + args.max_tokens + k
    blocks = max_seqs * -(-seq_len // args.block_size) + -(-(ctx + k) // args.block_size)
    cfg = EngineConfig(block_size=args.block_size, max_num_seqs=max_seqs,
                       num_blocks=0 if args.kv_cache_gb else blocks, kv_cache_gb=args.kv_cache_gb,
                       max_num_batched_tokens=max(args.max_batched_tokens, 1 + k),
                       enable_prefix_caching=not args.no_prefix_caching,
                       enable_chunked_prefill=not args.no_chunked_prefill, num_spec_tokens=k)
    if args.no_chunked_prefill:
        cfg.max_num_batched_tokens = max(cfg.max_num_batched_tokens, ctx)
    factory = lambda: LLMEngine(model, cfg, draft_model=draft)
    vocab = min(model.config.vocab_size, EOT)
    prompts = make_prompts(args.num_prompts, args.min_prompt_len, args.max_prompt_len, args.shared_prefix,
                           vocab, args.seed)
    params = SamplingParams(max_tokens=args.max_tokens, temperature=args.temperature, top_k=args.top_k, seed=args.seed)

    print(f"model: {model.config.n_layer}L {model.config.n_embd}d {model.config.mlp}, {dtype}, {args.device}"
          + (f" | draft: {draft.config.n_layer}L {draft.config.n_embd}d, k={k}" if draft is not None else ""))
    print(f"workload: {args.num_prompts} prompts of {args.shared_prefix}+[{args.min_prompt_len}, {args.max_prompt_len}]"
          f" tokens, {args.max_tokens} new tokens each, temperature {args.temperature}")
    if args.check_prompts:
        ok, n = check_greedy(model, factory, prompts[:args.check_prompts])
        print(f"greedy equality with GPT.generate: {ok}/{n} prompts identical")

    # warm-up (allocator, kernels), not timed
    LLMEngine(model, cfg, draft_model=draft).generate(prompts[:2], SamplingParams(max_tokens=4, temperature=0))

    rows = []
    if not args.skip_baseline:
        rows.append(summary("generate (sequential)", run_baseline(model, prompts, params)))
    rows.append(summary("engine", run_engine(factory(), prompts, params)))

    cols = list(dict.fromkeys(c for r in rows for c in r))
    widths = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    print("\n" + "  ".join(c.ljust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r.get(c, "")).ljust(widths[c]) for c in cols))
    if len(rows) == 2:
        b, e = rows
        print(f"\nengine vs generate: throughput x{e['throughput_tok_s'] / b['throughput_tok_s']:.2f}, "
              f"mean TTFT x{b['ttft_mean_ms'] / e['ttft_mean_ms']:.2f} lower")
    if "spec_proposed" in rows[-1] and rows[-1]["spec_proposed"]:
        print(f"speculative acceptance rate: {rows[-1]['spec_accepted'] / rows[-1]['spec_proposed']:.1%}")
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
