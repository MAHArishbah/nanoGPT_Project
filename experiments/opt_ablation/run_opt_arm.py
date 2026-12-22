"""
Optimizer ablation for Run 5: Muon vs GGN-Muon, on a scaled-down Run 5 trained with the
production train.py (bf16 + torch.compile on Colab).

GGN arm = the GPU version from experiments/curvature_opt/colab_gpu_benchmark.py
(GGNMuonMatrixGPU via build_ggn_muon_gpu_optimizer: zero-sync step, bf16 polar, beta_ggn 0.95,
power 0.25, reg 1e-2, update_freq 10, subsample 256, layer_eos, row_norm, jl_rank 16, nesterov),
i.e. the optimizer Run 5 would actually train with. Its hooks can't run inside the compiled model, so,
exactly like the benchmark's "Compile-Pure Tap", on tap steps (step 1 and every --ggn-tap steps) the
LAST micro-batch runs on the uncompiled model with stat capture on; every other micro-batch runs
compiled. This is done by wrapping what train.py's torch.compile returns; no project file changes.

Arms (everything else identical: data, seed, init, r sequence, model, schedule, AdamW part):
  MUON_B95 : production Muon, momentum 0.95, muon_lr 0.02 (current Run 5 setting)
  MUON_B85 : production Muon, momentum 0.85, muon_lr 0.015 (control: GGN's momentum/LR)
  GGN_B85  : GGN-Muon GPU, momentum 0.85, muon_lr 0.015, tap every --ggn-tap steps

Model: the Run 5 restart architecture scaled down: 6 blocks looped 2/3/1, n_embd 256, 16 experts
top-2 + 1 shared, dense block 0, planned Run 5 balancing (softmax router, aux 0.01, z-loss 0.001),
rmsnorm, rope, qk_norm, value_residual, WSD, r_train 1-4, bptt 2, router weight decay on.

$ python experiments/opt_ablation/run_opt_arm.py GGN_B85 --device cuda --dtype bfloat16 --compile --ggn-tap 10
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "curvature_opt"))

import train  # noqa: E402
from config import TrainConfig  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"

ARMS = {
    "MUON_B95": dict(opt="muon", muon_momentum=0.95, muon_lr=0.02),
    "MUON_B85": dict(opt="muon", muon_momentum=0.85, muon_lr=0.015),
    "GGN_B85": dict(opt="ggn", muon_momentum=0.85, muon_lr=0.015),
}

_GGN = {}  # holds the GGN optimizer (set when train.py builds it, before it compiles the model)


def build_ggn_checked(*args, **kwargs):
    """build_ggn_muon_gpu_optimizer + a per-tap-step check that its hooks collected statistics."""
    from colab_gpu_benchmark import build_ggn_muon_gpu_optimizer

    if _GGN.get("no_tf32"):
        # train.py turned TF32 on just before building the optimizer; full fp32 matmuls instead
        # (GGN's fp32 Newton-Schulz inverse roots run under TF32 otherwise)
        torch.set_float32_matmul_precision("highest")
        print("[ggn] TF32 matmuls OFF (float32 matmul precision 'highest')", flush=True)
    combined = build_ggn_muon_gpu_optimizer(*args, **kwargs)
    ggn = combined.ggn_opt
    _GGN["opt"] = ggn
    # GGN's forward hooks run inside train.py's bf16 autocast, which turns their x.mT @ x covariance
    # into a bf16 matmul (the CPU prototype computed it in fp32). Run the hooks with autocast off.
    ggn_hook_ids = {h.id for h in ggn._hooks}
    wrapped = 0
    for mod in args[0].modules():
        for hid, fn in list(mod._forward_hooks.items()):
            if hid in ggn_hook_ids:
                def fp32_hook(m, inp, out, _fn=fn):
                    with torch.autocast(device_type=inp[0].device.type, enabled=False):
                        return _fn(m, inp, out)
                mod._forward_hooks[hid] = fp32_hook
                wrapped += 1
    print(f"[ggn] {wrapped} GGN forward hooks run with autocast OFF (fp32 covariances)", flush=True)
    n = sum(len(g["params"]) for g in ggn.param_groups)
    names = {id(p): name for name, p in args[0].named_parameters()}
    orig_step = ggn.step
    t = [0]
    reported = [False]

    def nan_trace(stage):
        """--debug-nan: per step, the largest preconditioner / momentum / weight values, and the
        first non-finite tensor (param name + state key) the first time one appears."""
        worst = {"grad": 0.0, "A_inv": 0.0, "B_inv": 0.0, "M": 0.0, "weight": 0.0}
        bad = None
        full = fallback = 0  # full-matrix inverse roots, and how many the guard replaced with I
        for g in ggn.param_groups:
            for p in g["params"]:
                st = ggn.state.get(p, {})
                for key in ("A_inv", "B_inv"):
                    m = st.get(key)
                    if torch.is_tensor(m) and m.ndim == 2 and m.size(0) == m.size(1) and p.ndim == 2:
                        full += 1
                        fallback += bool(torch.equal(m, torch.eye(m.size(0), device=m.device, dtype=m.dtype)))
                items = [("grad", p.grad), ("weight", p.data)] + [(k, st.get(k)) for k in ("A_inv", "B_inv", "M")]
                for key, ten in items:
                    if ten is None or not torch.is_tensor(ten):
                        continue
                    if not torch.isfinite(ten).all():
                        bad = bad or f"{names.get(id(p), '?')} {tuple(p.shape)} {key}"
                    else:
                        worst[key] = max(worst[key], ten.float().abs().max().item())
        print(f"[nan-trace] step {t[0]} {stage}: " + " ".join(f"{k} {v:.3g}" for k, v in worst.items())
              + f" | identity fallback {fallback}/{full} full-matrix roots"
              + (f" | FIRST NON-FINITE: {bad}" if bad else ""), flush=True)
        if bad:
            reported[0] = True

    def checked_step(closure=None):
        t[0] += 1
        debug = _GGN.get("debug_nan") and not reported[0] and t[0] <= 40
        if debug:
            nan_trace("before step")
        tap = _GGN["tap"]
        is_tap = t[0] == 1 or t[0] % tap == 0
        if is_tap and (t[0] <= 3 * tap or t[0] % 100 == 0):
            ca = [v[1] for v in ggn._ggn_a_acc.values()]
            cb = [v[1] for v in ggn._ggn_b_acc.values()]
            print(
                f"[ggn hooks] opt step {t[0]} (tap): A stats {len(ca)}/{n} params "
                f"(calls {min(ca, default=0)}-{max(ca, default=0)}), B stats {len(cb)}/{n} params "
                f"(calls {min(cb, default=0)}-{max(cb, default=0)})"
                + ("" if len(ca) == n and len(cb) == n else "  <-- WARNING: missing stats on a tap step"),
                flush=True,
            )
        elif not is_tap and (ggn._ggn_a_acc or ggn._ggn_b_acc):
            print(f"[ggn hooks] opt step {t[0]}: WARNING stats captured on a non-tap step", flush=True)
        out = orig_step(closure)
        if debug and not reported[0]:
            nan_trace("after step")
        return out

    ggn.step = checked_step
    return combined


class TapRouter:
    """Stands in for the compiled model in train.py. Training micro-batches run compiled, except the
    last micro-batch of each tap step, which runs on the uncompiled model with GGN capture on (the
    benchmark's Compile-Pure Tap). Eval/no-grad calls always run compiled. Everything else
    (train/eval, parameters, ...) goes to the compiled module."""

    def __init__(self, compiled, raw, grad_accum, tap):
        self._compiled, self._raw = compiled, raw
        self._grad_accum, self._tap = grad_accum, tap
        self._calls = 0
        self.taps = 0

    def __call__(self, *args, **kwargs):
        if not (self._raw.training and torch.is_grad_enabled()):
            return self._compiled(*args, **kwargs)
        micro = self._calls % self._grad_accum
        step = self._calls // self._grad_accum + 1  # 1-based optimizer step
        self._calls += 1
        if micro == self._grad_accum - 1 and (step == 1 or step % self._tap == 0):
            self.taps += 1
            _GGN["opt"].set_capture(True)
            try:
                return self._raw(*args, **kwargs)  # eager: forward hooks capture, grad hooks fire in backward
            finally:
                _GGN["opt"].set_capture(False)
        return self._compiled(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._compiled, name)


def make_config(arm: str, steps: int, device: str = "cpu", seed: int = 1337, out_dir: str = "",
                dtype: str = "float32", compile_model: bool = False, log_interval: int = 10) -> TrainConfig:
    a = ARMS[arm]
    return replace(
        TrainConfig(),
        out_dir=out_dir or str(OUT / arm),
        seed=seed,
        log_interval=log_interval, eval_interval=100, eval_iters=10, ckpt_interval=500,
        init_from="scratch", wandb_log=False,
        data_dir="data", dataset="fineweb_small", train_files="train.bin",
        batch_size=8, block_size=256, total_batch_size=16 * 256,  # 4,096 tokens/step, 2 micro-batches
        n_layer=6, n_head=4, n_embd=256,
        loop="add", loop_prelude=2, loop_recur=3, loop_coda=1, loop_r_infer=2,
        max_iters=steps, wsd_decay_start=int(0.8 * steps),
        lawa_interval=0, save_stable_ckpt=False,
        router_diag=True, router_diag_seqs=8,
        device=device, dtype=dtype, compile=compile_model, backend="gloo",
        # planned Run 5 balancing (Run 4's), dense block 0
        moe_balance="aux_loss", moe_router="softmax", moe_dense_layers=1,
        moe_router_center=False, moe_aux_sigmoid_p=False, moe_bias_center=False,
        moe_aux_loss_coef=0.01, moe_z_loss_coef=0.001,
        optimizer="muon", muon_momentum=a["muon_momentum"], muon_lr=a["muon_lr"],
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=sorted(ARMS))
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--device", default="cpu")  # 'cuda' on Colab
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out-dir", default="")  # default: experiments/opt_ablation/out/<ARM>
    ap.add_argument("--dtype", default="float32")  # 'bfloat16' on Colab (production)
    ap.add_argument("--compile", action="store_true")  # torch.compile on Colab (production)
    ap.add_argument("--compile-backend", default="")  # '' = default (inductor); 'eager' for CPU checks
    ap.add_argument("--ggn-tap", type=int, default=10)  # GGN stats every N steps (benchmark tap_freq)
    ap.add_argument("--log-interval", type=int, default=10)
    ap.add_argument("--debug-nan", action="store_true")  # GGN: trace preconditioner/weights per step
    ap.add_argument("--no-tf32", action="store_true")  # GGN: full-fp32 matmuls (diagnostic)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cfg = make_config(args.arm, args.steps, device=args.device, seed=args.seed, out_dir=args.out_dir,
                      dtype=args.dtype, compile_model=args.compile, log_interval=args.log_interval)
    is_ggn = ARMS[args.arm]["opt"] == "ggn"
    router = None
    if is_ggn:
        if not args.compile:
            raise SystemExit("GGN arm needs --compile (the tap runs through the compile wrapper)")
        _GGN["tap"] = args.ggn_tap
        _GGN["debug_nan"] = args.debug_nan
        _GGN["no_tf32"] = args.no_tf32
        train.build_muon_optimizer = build_ggn_checked
    orig_compile = torch.compile
    grad_accum = cfg.total_batch_size // (cfg.batch_size * cfg.block_size)

    def patched_compile(model, *a, **k):
        global router
        if args.compile_backend:
            k["backend"] = args.compile_backend
        compiled = orig_compile(model, *a, **k)
        if not is_ggn:
            return compiled
        router = TapRouter(compiled, model, grad_accum, args.ggn_tap)
        return router

    torch.compile = patched_compile
    print(
        f"=== arm {args.arm}: {ARMS[args.arm]} | steps {args.steps} | device {args.device} | "
        f"dtype {args.dtype} | compile {args.compile}{'/' + args.compile_backend if args.compile_backend else ''} | "
        f"seed {args.seed} | threads {args.threads}"
        + (f" | GGN GPU, tap every {args.ggn_tap} steps (last micro-batch eager)" if is_ggn else ""),
        flush=True,
    )
    train.main(cfg)
    if router is not None:
        print(f"[ggn hooks] total tap micro-batches: {router.taps}", flush=True)
    if torch.cuda.is_available():
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
