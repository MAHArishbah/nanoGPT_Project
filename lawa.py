"""
LAWA (Latest Weight Averaging) evaluation and export tool.

Loads the newest k fp32 snapshots from <out_dir>/lawa/snap_*.pt, averages every parameter
uniformly in fp32 while taking buffers (e.g. MoE expert_bias) from the newest snapshot,
evaluates both the newest (raw) snapshot and the LAWA model on the exact same validation
batches as train.py's estimate_loss, and optionally writes <out_dir>/lawa.pt in best.pt's
format so sample.py and hellaswag.py can load it unchanged.

Usage:
    python lawa.py --out_dir=<dir> [--k=5] [--eval_iters=40] [--batch_size=32] [--write]
"""

import argparse
from pathlib import Path

import torch

from dataset import build_dataloaders
from model import GPT, GPTConfig
from train import PROJECT_ROOT, estimate_loss, get_autocast_context, resolve_device, save_checkpoint


def load_lawa_snapshots(out_dir: Path, k: int = 5):
    """Return paths of the newest k snapshots in out_dir/lawa, sorted oldest -> newest."""
    lawa_dir = out_dir / "lawa"
    snaps = sorted(lawa_dir.glob("snap_*.pt"))
    if not snaps:
        raise FileNotFoundError(f"no LAWA snapshots found in {lawa_dir}")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    return snaps[-k:]


def average_lawa_snapshots(snap_paths: list[Path]):
    """Average parameters uniformly in fp32 across snap_paths; take buffers from the newest snapshot.

    Returns (avg_state_dict, newest_snapshot_dict, lawa_steps).
    """
    snaps = [torch.load(p, map_location="cpu", weights_only=True) for p in snap_paths]
    newest = snaps[-1]
    lawa_steps = [int(s["iter_num"]) for s in snaps]

    # build a meta model to identify buffer keys vs parameter keys (handles tied weights cleanly)
    with torch.device("meta"):
        meta_model = GPT(GPTConfig(**newest["model_args"]))
    buffer_names = {name for name, _ in meta_model.named_buffers()}

    avg_sd = {}
    n = len(snaps)
    for key, val in newest["model"].items():
        if key in buffer_names or not val.is_floating_point():
            # buffers (e.g. MoE expert_bias) come directly from the newest snapshot, not averaged
            avg_sd[key] = val.clone()
        else:
            acc = snaps[0]["model"][key].float().clone()
            for s in snaps[1:]:
                acc.add_(s["model"][key].float())
            acc.div_(n)
            avg_sd[key] = acc
    return avg_sd, newest, lawa_steps


def run_lawa(
    out_dir: Path,
    k: int = 5,
    eval_iters: int | None = None,
    batch_size: int | None = None,
    data_dir: str | None = None,
    device: str = "auto",
    dtype: str | None = None,
    write: bool = False,
):
    """Evaluate raw (newest snapshot) vs LAWA average on the validation split; optionally write lawa.pt."""
    out_dir = Path(out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir

    snap_paths = load_lawa_snapshots(out_dir, k=k)
    avg_sd, newest, lawa_steps = average_lawa_snapshots(snap_paths)
    run_cfg = newest["config"]

    dev = resolve_device(device)
    dev_type = "cuda" if dev.startswith("cuda") else "cpu"
    use_dtype = dtype or run_cfg.get("dtype", "float32")
    if dev_type == "cpu" and use_dtype == "bfloat16":
        use_dtype = "float32"
    ctx = get_autocast_context(dev_type, use_dtype)

    bs = batch_size if batch_size is not None else int(run_cfg["batch_size"])
    ei = eval_iters if eval_iters is not None else int(run_cfg["eval_iters"])
    ddir = data_dir if data_dir is not None else run_cfg["data_dir"]
    data_path = Path(ddir) / run_cfg["dataset"]
    if not data_path.is_absolute():
        data_path = PROJECT_ROOT / data_path

    _, val_loader, _, _ = build_dataloaders(
        data_path,
        int(run_cfg["block_size"]),
        bs,
        float(run_cfg["val_fraction"]),
        int(run_cfg["seed"]),
        rank=0,
        world_size=1,
        num_workers=0,
        pin_memory=dev_type == "cuda",
        train_files=run_cfg.get("train_files", "train_1ep.bin"),
    )

    model = GPT.from_checkpoint({"model": newest["model"], "model_args": newest["model_args"]}).to(dev)
    raw_metrics = estimate_loss(model, {"val": val_loader}, ei, ctx, dev)
    raw_val = raw_metrics["val"]

    model.load_state_dict(avg_sd)
    lawa_metrics = estimate_loss(model, {"val": val_loader}, ei, ctx, dev)
    lawa_val = lawa_metrics["val"]

    print(f"LAWA snapshots ({len(lawa_steps)}): steps {lawa_steps}")
    print(f"newest snapshot (step {newest['iter_num']}) raw val loss : {raw_val:.5f}")
    print(f"LAWA averaged val loss                : {lawa_val:.5f} (delta {lawa_val - raw_val:+.5f})")

    out_path = None
    if write:
        out_path = out_dir / "lawa.pt"
        payload = {
            "model": avg_sd,
            "model_args": newest["model_args"],
            "config": run_cfg,
            "epoch": newest.get("epoch", 0),
            "iter_num": newest["iter_num"],
            "val_loss": lawa_val,
            "lawa_steps": lawa_steps,
        }
        save_checkpoint(payload, out_path)
        print(f"wrote {out_path}")

    return {"raw_val_loss": raw_val, "lawa_val_loss": lawa_val, "lawa_steps": lawa_steps, "out_path": out_path}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Average the newest LAWA snapshots and evaluate val loss.")
    ap.add_argument("--out_dir", required=True, help="Training out_dir containing lawa/snap_*.pt")
    ap.add_argument("--k", type=int, default=5, help="Number of newest snapshots to average (default: 5)")
    ap.add_argument("--eval_iters", type=int, default=None, help="Validation batches to average (default: from config)")
    ap.add_argument("--batch_size", type=int, default=None, help="Validation micro-batch size (default: from config)")
    ap.add_argument("--data_dir", type=str, default=None, help="Override data_dir from snapshot config")
    ap.add_argument("--device", type=str, default="auto", help="Device: auto, cpu, cuda, ...")
    ap.add_argument("--dtype", type=str, default=None, help="Autocast dtype: bfloat16 or float32")
    ap.add_argument("--write", action="store_true", help="Write averaged checkpoint to <out_dir>/lawa.pt")
    args = ap.parse_args(argv)
    run_lawa(
        out_dir=Path(args.out_dir),
        k=args.k,
        eval_iters=args.eval_iters,
        batch_size=args.batch_size,
        data_dir=args.data_dir,
        device=args.device,
        dtype=args.dtype,
        write=args.write,
    )


if __name__ == "__main__":
    main()
