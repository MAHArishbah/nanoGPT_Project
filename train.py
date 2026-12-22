"""
Train a GPT model on a text dataset, evaluating and checkpointing every eval_interval
optimizer steps and at the end of every epoch. A resumed run continues from the exact step
of its checkpoint, also in the middle of an epoch.

Single GPU or CPU:
$ python train.py

Several GPUs on one machine (DDP), e.g. 4:
$ torchrun --standalone --nproc_per_node=4 train.py

Several machines: run torchrun on each with --nnodes, --node_rank, --master_addr and
--master_port (prefix NCCL_IB_DISABLE=1 if the cluster has no Infiniband).

Every setting lives in config/train_config.py.
"""

import math
import os
import sys
import time
import dataclasses
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import numpy as np
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from config import TrainConfig
from dataset import build_dataloaders
# from model import GPT, GPTConfig, moe_shared_hidden_size
from model import GPT, GPTConfig, MoEMLP, moe_shared_hidden_size
from moe_diag import block_role, collect_router_stats
from muon import build_muon_optimizer

 # ---------------------------------------------------------------- Globals

PROJECT_ROOT = Path(__file__).resolve().parent

# config keys that define the model architecture (the fields of GPTConfig)
# MODEL_ARG_KEYS = ("n_layer", "n_head", "n_embd", "block_size", "bias", "vocab_size", "dropout","norm","mlp","pos_emb")
MODEL_ARG_KEYS = tuple(f.name for f in dataclasses.fields(GPTConfig))
# config keys that may change between a run and its resume,fields only affecting I/O, logging,
# h/w , how long training runs. Every other key must match.
# RESUME_MAY_DIFFER = {
#     "out_dir", "data_dir", "log_interval", "eval_interval", "eval_iters", "eval_only",
#     "wandb_log", "wandb_project", "wandb_run_name", "max_epochs",
#     "num_workers", "backend", "device", "dtype", "compile",
# }
# ckpt_interval only changes how often we save; train_files only names the files, and a real data
# change is still caught by data_stats (the token counts)
RESUME_MAY_DIFFER = {
    "out_dir", "data_dir", "log_interval", "eval_interval", "eval_iters", "eval_only",
    "wandb_log", "wandb_project", "wandb_run_name", "max_epochs",
    "num_workers", "backend", "device", "dtype", "compile",
    "ckpt_interval", "train_files",
    # "wsd_decay_start", "max_iters",
    # "wsd_decay_start", "max_iters", "stop_at_step",
    # "wsd_decay_start", "max_iters", "stop_at_step", "save_stable_ckpt", "wandb_fresh_run",
    # "wsd_decay_start", "max_iters", "stop_at_step", "save_stable_ckpt", "wandb_fresh_run",
    # "lawa_interval", "lawa_k", "moe_bias_update_rate",
    "wsd_decay_start", "max_iters", "stop_at_step", "save_stable_ckpt", "wandb_fresh_run",
    # "lawa_interval", "lawa_k", "moe_bias_update_rate", "moe_bias_center",
    # "router_diag", "router_diag_seqs",
    "lawa_interval", "lawa_k", "moe_bias_update_rate", "moe_bias_center",
    "moe_aux_loss_coef", "router_diag", "router_diag_seqs",
}
# defaults for training fields added after older checkpoints were saved, so old checkpoints
# still resume cleanly with default settings (and refuse e.g. switching to optimizer='muon')
LEGACY_TRAIN_DEFAULTS = {
    "optimizer": "adamw",
    "muon_lr": 0.02,
    "muon_momentum": 0.95,
    "muon_weight_decay": 0.01,
    "muon_ns_steps": 5,
    "lr_schedule": "cosine",
    "wsd_decay_frac": 0.2,
    "wsd_decay_start": 0,
    "max_iters": 0,
    "stop_at_step": 0,
    "moe_bias_update_rate": 0.001,
    "moe_bias_center": False,
    "router_diag": True,
    "router_diag_seqs": 8,
    "router_weight_decay": False,
    "save_stable_ckpt": True,
    "wandb_fresh_run": False,
    "loop_r_train": "1,2,3,4",
    "loop_bptt": 2,
    "lawa_interval": 0,
    "lawa_k": 5,
}
 # ---------------------------------------------------------------- util functions

def resolve_device(name):
    """Turn the 'auto' device setting into 'cuda' or 'cpu' any other value is returned unchanged."""
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


@torch.no_grad()
# def update_expert_bias(raw_model, load_accum, rate, ddp=None):
def update_expert_bias(raw_model, load_accum, rate, ddp=None, center=False):
    """Update each MoE layer's DeepSeek-V3 expert_bias in place once per optimizer step.

    Under DDP, all-reduces load_accum across ranks first so every rank applies the identical
    update. Runs in place on raw_model's buffers so torch.compile never recompiles.
    When center=True, subtracts each layer's mean bias (no effect on top-k; keeps logs readable).
    sft.py and dpo.py never call this helper, so expert_bias stays frozen during fine-tuning.
    """
    if ddp is None:
        ddp = dist.is_available() and dist.is_initialized()
    loads = load_accum.clone() if ddp else load_accum
    if ddp:
        dist.all_reduce(loads, op=dist.ReduceOp.SUM)
    moe_layers = [m for m in raw_model.modules() if isinstance(m, MoEMLP) and hasattr(m, "expert_bias")]
    assert len(moe_layers) == loads.size(0), f"expected {len(moe_layers)} aux_free MoE layers, got {loads.size(0)}"
    for i, mlp in enumerate(moe_layers):
        mean = loads[i].mean()
        mlp.expert_bias.add_(rate * torch.sign(mean - loads[i]))
        if center:
            mlp.expert_bias.sub_(mlp.expert_bias.mean())
    return loads


def setup_distributed(cfg):
    """Initialise DDP when launched by torchrun, and pick this process's device.Mehtod called once in each process ( as each process is on one GPU), 
    so once per GPU.

    Returns (ddp, rank, local_rank, world_size, device). Without torchrun there is a
    single process with rank 0 and world size 1.
    """
    device = resolve_device(cfg.device)
    ddp = int(os.environ.get("RANK", -1)) != -1  # torchrun --nproc_per_node=4 train.py sets RANK,LOCAL_RANK,WORLD_SIZE for every process it starts
    if not ddp:
        return False, 0, 0, 1, device
    dist.init_process_group(backend=cfg.backend)
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if device.startswith("cuda"):
        # one GPU per process, picked by the process's rank on this machine
        device = f"cuda:{local_rank}"
        torch.cuda.set_device(device)
    return True, rank, local_rank, world_size, device


def cleanup_distributed(ddp):
    """Wait until every DDP process is done, then shut the process group down."""
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


def get_autocast_context(device_type, dtype):
    """Return the mixed-precision context used around forward passes.

    bfloat16 has the same exponent range as float32, so unlike float16 it needs no
    GradScaler. GPUs without bfloat16 support fall back to plain float32.
    """
    if dtype == "bfloat16" and device_type == "cuda" and not torch.cuda.is_bf16_supported():
        print("WARNING: this GPU does not support bfloat16, falling back to float32")
        dtype = "float32"
    if dtype == "float32":
        return nullcontext()
    if dtype == "bfloat16":
        return torch.autocast(device_type=device_type, dtype=torch.bfloat16)
    raise ValueError(f"unsupported dtype {dtype!r}, use 'bfloat16' or 'float32'")


def wsd_decay_start_step(cfg, warmup_iters, lr_decay_iters):
    """Return the optimizer step where WSD switches from stable to linear decay.

    Shared by get_lr_and_phase, the startup printout and the pre-decay checkpoint trigger so they
    can never disagree.
    """
    wsd_start = getattr(cfg, "wsd_decay_start", 0)
    if wsd_start > 0:
        return wsd_start
    wsd_frac = getattr(cfg, "wsd_decay_frac", 0.2)
    return max(warmup_iters, lr_decay_iters - int(wsd_frac * lr_decay_iters))


def get_lr_and_phase(it, cfg, warmup_iters, lr_decay_iters):
    """Return (lr, phase) for optimizer step it. phase is 'warmup', 'stable' or 'decay'.

    Supports 'cosine' (default: linear warmup then cosine decay to min_lr) and 'wsd'
    (linear warmup, constant learning_rate, then linear decay to min_lr over the last
    wsd_decay_frac of steps, or starting at wsd_decay_start when > 0).
    """
    schedule = getattr(cfg, "lr_schedule", "cosine")
    if schedule not in ("cosine", "wsd"):
        raise ValueError(f"unknown lr_schedule {schedule!r}, use 'cosine' or 'wsd'")
    # linear warmup (shared by cosine and wsd)
    if it < warmup_iters:
        return cfg.learning_rate * (it + 1) / (warmup_iters + 1), "warmup"
    if schedule == "wsd":
        # wsd_start = getattr(cfg, "wsd_decay_start", 0)
        # if wsd_start > 0:
        #     decay_start = wsd_start
        # else:
        #     wsd_frac = getattr(cfg, "wsd_decay_frac", 0.2)
        #     decay_start = max(warmup_iters, lr_decay_iters - int(wsd_frac * lr_decay_iters))
        decay_start = wsd_decay_start_step(cfg, warmup_iters, lr_decay_iters)
        if it < decay_start:
            return cfg.learning_rate, "stable"
        if it >= lr_decay_iters:
            return cfg.min_lr, "decay"
        decay_ratio = (it - decay_start) / max(1, lr_decay_iters - decay_start)
        coeff = 1.0 - decay_ratio  # goes linearly from 1 to 0
        return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr), "decay"
    # cosine decay (default): unchanged from original get_lr
    # past the decay window, hold at the minimum
    if it > lr_decay_iters:
        return cfg.min_lr, "decay"
    # cosine decay from learning_rate down to min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # goes from 1 to 0
    return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr), "decay"


def get_lr(it, cfg, warmup_iters, lr_decay_iters):
    """Learning rate for optimizer step it: linear warmup, then cosine or WSD decay down to min_lr."""
    return get_lr_and_phase(it, cfg, warmup_iters, lr_decay_iters)[0]


# @torch.no_grad()
# def estimate_loss(model, loaders, eval_iters, ctx, device):
#     """Average the loss over up to eval_iters batches of each split, with dropout off.

#     loaders maps a split name ('train', 'val') to its DataLoader. Returns {split: mean loss}.
#     """
#     out = {}
#     model.eval()
#     for split, loader in loaders.items():
#         n_batches = min(eval_iters, len(loader))
#         losses = torch.zeros(n_batches)
#         for k, (X, Y) in zip(range(n_batches), loader):
#             X, Y = X.to(device, non_blocking=True), Y.to(device, non_blocking=True)
#             with ctx:
#                 _, loss = model(X, Y)
#             losses[k] = loss.item()
#         out[split] = losses.mean().item()
#     model.train()
#     return out
@torch.no_grad()
def estimate_loss(model, loaders, eval_iters, ctx, device):
    """Average the loss and next-token accuracy over up to eval_iters batches of each split, with dropout off.

    loaders maps a split name ('train', 'val') to its DataLoader. Returns {split: mean loss} plus
    {split + '_acc': top-1 accuracy, split + '_top5': top-5 accuracy}, the accuracies as fractions.
    """
    out = {}
    model.eval()
    for split, loader in loaders.items(): #evaluating on both to get sense of under/overfitting
        n_batches = min(eval_iters, len(loader))
        losses, accs, top5s = torch.zeros(n_batches), torch.zeros(n_batches), torch.zeros(n_batches)
        for k, (X, Y) in zip(range(n_batches), loader):# another iter on train loader , persistent_workers have to be false in daatset code else training will resume for 21st batch
            X, Y = X.to(device, non_blocking=True), Y.to(device, non_blocking=True)
            with ctx:
                logits, loss = model(X, Y) #logits( B,T,V)
            losses[k] = loss.item()
            top5 = logits.topk(5, dim=-1).indices  # (B, T, 5), most likely token first
            accs[k] = (top5[..., 0] == Y).float().mean().item()
            top5s[k] = (top5 == Y.unsqueeze(-1)).any(dim=-1).float().mean().item()
        out[split] = losses.mean().item() #all batches have same size , so valid
        out[f"{split}_acc"] = accs.mean().item()
        out[f"{split}_top5"] = top5s.mean().item()
    model.train()
    return out



def save_checkpoint(obj, path):
    """Save obj to path atomically: write a temporary file, then swap it into place.

  Atomic write . 
    """
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def save_lawa_snapshot(raw_model, model_args, run_config, epoch, iter_num, out_dir, lawa_k):
    """Save an fp32 LAWA snapshot (parameters + buffers) atomically and prune beyond the newest lawa_k."""
    lawa_dir = out_dir / "lawa"
    lawa_dir.mkdir(parents=True, exist_ok=True)
    # preserve shared storage (tied wte/lm_head) so snapshots don't store the 51.5M embedding table twice
    seen = {}
    snap_sd = {}
    for k, v in raw_model.state_dict().items():
        storage_key = (v.data_ptr(), v.shape, v.stride(), v.dtype)
        if storage_key not in seen:
            seen[storage_key] = v.detach().cpu().float() if v.is_floating_point() else v.detach().cpu()
        snap_sd[k] = seen[storage_key]
    snap = {
        "model": snap_sd,
        "model_args": model_args,
        "config": run_config,
        "epoch": epoch,
        "iter_num": iter_num,
    }
    snap_path = lawa_dir / f"snap_{iter_num:06d}.pt"
    save_checkpoint(snap, snap_path)
    snaps = sorted(lawa_dir.glob("snap_*.pt"))
    if len(snaps) > lawa_k:
        for old in snaps[:-lawa_k]:
            old.unlink()
    return snap_path


def load_resume_checkpoint(ckpt_path, device):
    """Load the rolling checkpoint that train.py writes at every evaluation."""
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"init_from='resume' but there is no checkpoint at {ckpt_path}; train with init_from='scratch' first"
        )
    print(f"resuming training from {ckpt_path}")
    # weights_only=True only unpickles tensors and plain Python types, never arbitrary objects, security wise important
    return torch.load(ckpt_path, map_location=device, weights_only=True)


def verify_resume_config(checkpoint, run_config, data_stats):
    """Make sure the current settings match the ones the checkpoint was trained with.

    Checks the model architecture, every setting outside RESUME_MAY_DIFFER and the
    dataset's token counts. Allowed differences are printed; any other difference
    raises a ValueError listing all of them, so a resume never quietly turns into a
    different run.
    """
    mismatches = []
    # saved_args = {"norm": "layernorm", "mlp": "gelu","pos_emb": "learned",**checkpoint["model_args"]} # norm ,mlp,pos emb were added later so in order to avoid clash with already created chkpts
    # every GPTConfig field added after a checkpoint was written (norm, mlp, pos_emb, the MoE fields...)
    # is back-filled with its default, which is what that older model effectively used
    gpt_defaults = {f.name: f.default for f in dataclasses.fields(GPTConfig)}
    saved_args = {**gpt_defaults, **checkpoint["model_args"]}
    # a GPT-2-initialised run takes its architecture from the pretrained weights, not from the config;
    # only block_size (cropped) and dropout (overridden) come from the config
    pretrained = checkpoint["config"].get("init_from", "").startswith("gpt2")
    for key in MODEL_ARG_KEYS:
        if pretrained and key not in ("block_size", "dropout"):
            continue
        saved = saved_args[key]
        if saved != run_config[key]:
            # mismatches.append(f"{key}: checkpoint={saved!r}, current={run_config[key]!r}")
            if key in RESUME_MAY_DIFFER:
                print(f"note: {key} changed since the checkpoint: {saved!r} -> {run_config[key]!r}")
            else:
                mismatches.append(f"{key}: checkpoint={saved!r}, current={run_config[key]!r}")

    saved_config = {**LEGACY_TRAIN_DEFAULTS, **checkpoint["config"]}
    for key in sorted(set(saved_config) | set(run_config)):
        # model keys were compared above, and init_from is always 'resume' at this point
        if key in MODEL_ARG_KEYS or key == "init_from":
            continue
        old, new = saved_config.get(key, "<missing>"), run_config.get(key, "<missing>")
        if old == new:
            continue
        if key in RESUME_MAY_DIFFER:
            print(f"note: {key} changed since the checkpoint: {old!r} -> {new!r}")
        elif key == "optimizer":
            mismatches.append(
                f"optimizer: checkpoint={old!r}, current={new!r} "
                f"(cannot load optimizer state saved with a different optimizer)"
            )
        else:
            mismatches.append(f"{key}: checkpoint={old!r}, current={new!r}")

    if checkpoint["data_stats"] != data_stats:
        mismatches.append(f"dataset token counts: checkpoint={checkpoint['data_stats']}, current={data_stats}")

    if mismatches:
        raise ValueError(
            "cannot resume, conflict in checkpoint config and current config:\n  "
            + "\n  ".join(mismatches)
            + "\n update these in config/train_config.py or start a new run with init_from='scratch' for current run config"
        )
 # ---------------------------------------------------------------- Main Method

def main(cfg):

 # ---------------------------------------------------------------- Setup

    """Train the model described by cfg, evaluating and checkpointing every cfg.eval_interval steps and after every epoch."""
    ddp, rank, local_rank, world_size, device = setup_distributed(cfg)
    master_process = rank == 0  # only rank 0 evaluates, logs and writes checkpoints
    device_type = "cuda" if device.startswith("cuda") else "cpu"

    # gradient accumulation: micro-batches on every rank add up to total_batch_size tokens per step
    tokens_per_micro_step = cfg.batch_size * cfg.block_size * world_size #batch here is micro batch, tokens in one loader batch
    if cfg.total_batch_size % tokens_per_micro_step != 0:
        raise ValueError(
            f"total_batch_size ({cfg.total_batch_size}) must be divisible by "
            f"batch_size * block_size * world_size ({tokens_per_micro_step})"
        )
    grad_accum_steps = cfg.total_batch_size // tokens_per_micro_step
    # eval_interval 0 evaluates (and so checkpoints) only at epoch ends, where ckpt_interval doesn't matter
    if cfg.ckpt_interval > 0 and cfg.eval_interval > 0 and cfg.ckpt_interval % cfg.eval_interval != 0:
        raise ValueError(f"ckpt_interval ({cfg.ckpt_interval}) must be a multiple of eval_interval ({cfg.eval_interval})")

    out_dir = PROJECT_ROOT / cfg.out_dir
    # ckpt_path = out_dir / "ckpt.pt"  # latest evaluation, overwritten at every evaluation; used to resume
    # best_path = out_dir / "best.pt"  # weights of the evaluation with the lowest val loss; used by sample.py
    ckpt_path = out_dir / "ckpt.pt"  # latest checkpoint (every ckpt_interval steps, or every eval if 0); used to resume
    best_path = out_dir / "best.pt"  # weights of the checkpointed evaluation with the lowest val loss; used by sample.py
    if master_process:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"tokens per optimizer step: {cfg.total_batch_size:,} = {grad_accum_steps} grad accum steps "
            f"x {world_size} process(es) x {cfg.batch_size} sequences x {cfg.block_size} tokens"
        )

    torch.manual_seed(cfg.seed + rank)  # each DDP process gets its own seed (for dropout)
    torch.set_float32_matmul_precision("high")  # TF32 matmuls on Ampere and newer GPUs
    torch.backends.cudnn.allow_tf32 = True
    ctx = get_autocast_context(device_type, cfg.dtype) #torch autocast

    # ---------------------------------------------------------------- data
    # data_stats (token counts per split) is stored in the checkpoint so a resume can detect a changed dataset
    train_loader, val_loader, train_sampler, data_stats = build_dataloaders(
        PROJECT_ROOT / cfg.data_dir / cfg.dataset,
        cfg.block_size,
        cfg.batch_size,
        cfg.val_fraction,
        cfg.seed,
        rank=rank,
        world_size=world_size,
        num_workers=cfg.num_workers,
        pin_memory=device_type == "cuda",
        train_files=cfg.train_files,  # file name or glob of the train shards, e.g. 'train_*.bin'
    ) #remember to set train_sampler.set_epoch(epoch) in training loop
    # print(data_stats)
    
    # micro-batches left over at the end of an epoch, too few for a full step, are skipped
    steps_per_epoch = len(train_loader) // grad_accum_steps #len of train loader is number of micro batches in epoch
    if steps_per_epoch == 0:
        raise ValueError(
            f"the train split has {len(train_loader)} micro-batches per process, fewer than the "
            f"{grad_accum_steps} needed for one optimizer step; lower total_batch_size or use more data"
        )
    if cfg.optimizer not in ("adamw", "muon"):
        raise ValueError(f"unknown optimizer {cfg.optimizer!r}, use 'adamw' or 'muon'")
    if cfg.lr_schedule not in ("cosine", "wsd"):
        raise ValueError(f"unknown lr_schedule {cfg.lr_schedule!r}, use 'cosine' or 'wsd'")
    if cfg.moe_balance not in ("aux_loss", "aux_free"):
        raise ValueError(f"unknown moe_balance {cfg.moe_balance!r}, use 'aux_loss' or 'aux_free'")
    if cfg.moe_balance == "aux_free" and cfg.mlp != "moe":
        raise ValueError("moe_balance='aux_free' requires mlp='moe'")
    if cfg.moe_router not in ("softmax", "sigmoid"):
        raise ValueError(f"unknown moe_router {cfg.moe_router!r}, use 'softmax' or 'sigmoid'")
    if cfg.moe_router == "sigmoid" and (cfg.mlp != "moe" or cfg.moe_balance != "aux_free"):
        raise ValueError("moe_router='sigmoid' requires mlp='moe' and moe_balance='aux_free'")
    if not (0 <= cfg.moe_dense_layers < cfg.n_layer):
        raise ValueError(
            f"moe_dense_layers ({cfg.moe_dense_layers}) must satisfy 0 <= moe_dense_layers < n_layer ({cfg.n_layer})"
        )
    if cfg.moe_dense_layers > 0 and cfg.mlp != "moe":
        raise ValueError("moe_dense_layers > 0 requires mlp='moe'")
    if cfg.moe_router_center and (cfg.mlp != "moe" or cfg.moe_router != "sigmoid"):
        raise ValueError("moe_router_center=True requires mlp='moe' and moe_router='sigmoid'")
    if cfg.moe_aux_sigmoid_p and (cfg.mlp != "moe" or cfg.moe_router != "sigmoid"):
        raise ValueError("moe_aux_sigmoid_p=True requires mlp='moe' and moe_router='sigmoid'")
    if cfg.loop not in ("none", "add"):
        raise ValueError(f"unknown loop {cfg.loop!r}, use 'none' or 'add'")
    r_train_list = None
    if cfg.loop == "add":
        if cfg.loop_prelude + cfg.loop_recur + cfg.loop_coda != cfg.n_layer:
            raise ValueError(
                f"loop_prelude ({cfg.loop_prelude}) + loop_recur ({cfg.loop_recur}) + "
                f"loop_coda ({cfg.loop_coda}) must equal n_layer ({cfg.n_layer})"
            )
        if cfg.loop_recur < 1:
            raise ValueError(f"loop_recur ({cfg.loop_recur}) must be >= 1 when loop='add'")
        if cfg.loop_r_infer < 1:
            raise ValueError(f"loop_r_infer ({cfg.loop_r_infer}) must be >= 1 when loop='add'")
        if cfg.moe_dense_layers > cfg.loop_prelude:
            raise ValueError(
                f"moe_dense_layers ({cfg.moe_dense_layers}) must be <= loop_prelude ({cfg.loop_prelude}) "
                f"when loop='add'"
            )
        r_train_list = [int(x.strip()) for x in cfg.loop_r_train.split(",") if x.strip()]
        if not r_train_list or any(r < 1 for r in r_train_list):
            raise ValueError(f"loop_r_train ({cfg.loop_r_train!r}) must list positive integers")
        if cfg.loop_bptt < 1:
            raise ValueError(f"loop_bptt ({cfg.loop_bptt}) must be >= 1 when loop='add'")
    if cfg.lawa_interval > 0 and cfg.lawa_k < 1:
        raise ValueError(f"lawa_k ({cfg.lawa_k}) must be >= 1 when lawa_interval > 0")

    total_iters = cfg.max_iters if cfg.max_iters > 0 else cfg.max_epochs * steps_per_epoch
    num_epochs = math.ceil(total_iters / steps_per_epoch) if cfg.max_iters > 0 else cfg.max_epochs
    warmup_iters = int(cfg.warmup_frac * total_iters)
    if cfg.lr_schedule == "wsd" and cfg.wsd_decay_start > 0 and cfg.wsd_decay_start >= total_iters:
        raise ValueError(
            f"wsd_decay_start ({cfg.wsd_decay_start}) must be less than total_iters ({total_iters}), "
            f"otherwise the WSD decay phase would never run"
        )
    wsd_decay_step = wsd_decay_start_step(cfg, warmup_iters, total_iters) if cfg.lr_schedule == "wsd" else None
    if master_process:
        print(f"train tokens: {data_stats['train_tokens']:,} | val tokens: {data_stats['val_tokens']:,}")
        sched_info = cfg.lr_schedule
        if cfg.lr_schedule == "wsd":
            # decay_start = (
            #     cfg.wsd_decay_start
            #     if cfg.wsd_decay_start > 0
            #     else max(warmup_iters, total_iters - int(cfg.wsd_decay_frac * total_iters))
            # )
            # sched_info = f"wsd (decay from step {decay_start})"
            sched_info = f"wsd (decay from step {wsd_decay_step})"
        stop_info = f", stop_at_step={cfg.stop_at_step}" if cfg.stop_at_step > 0 else ""
        # print(
        #     f"1 epoch = {len(train_loader)} micro-batches per process = {steps_per_epoch} optimizer steps; "
        #     f"Total {total_iters} steps ({warmup_iters} warmup, schedule={sched_info})"
        # )
        print(
            f"1 epoch = {len(train_loader)} micro-batches per process = {steps_per_epoch} optimizer steps; "
            f"Total {total_iters} steps ({warmup_iters} warmup, schedule={sched_info}{stop_info})"
        )
    # import sys; sys.exit(0)
    # ---------------------------------------------------------------- model
    run_config = asdict(cfg)  # the whole train conifg ,the settings stored in every checkpoint and sent to wandb
    model_args = {k: getattr(cfg, k) for k in MODEL_ARG_KEYS} # the archt fields only, Note:use getattr whenever the attribute name is only known while the program run
    start_epoch, iter_num = 0, 0 #iternum- step counter acrros all epochs and resumes.
    best_val_loss, best_epoch, best_iter = float("inf"), -1, -1
    wandb_run_id = None
    checkpoint = None
    if cfg.init_from == "scratch":
        if master_process:
            print("initializing a new model from scratch")
        model = GPT(GPTConfig(**model_args))
    elif cfg.init_from == "resume":
        checkpoint = load_resume_checkpoint(ckpt_path, device)
        verify_resume_config(checkpoint, run_config, data_stats)
        saved_aux_coef = checkpoint["model_args"].get("moe_aux_loss_coef", GPTConfig.moe_aux_loss_coef)
        if saved_aux_coef != cfg.moe_aux_loss_coef:
            if master_process:
                print(f"moe_aux_loss_coef: {saved_aux_coef} -> {cfg.moe_aux_loss_coef} (resume override)")
            checkpoint["model_args"] = {**checkpoint["model_args"], "moe_aux_loss_coef": cfg.moe_aux_loss_coef}
        model = GPT.from_checkpoint(checkpoint)
        iter_num = checkpoint["iter_num"]
        # continue in the epoch the checkpoint was saved in, or in the next one if it was saved at an epoch's end
        start_epoch = iter_num // steps_per_epoch
        best_val_loss = checkpoint["best_val_loss"]
        best_epoch = checkpoint["best_epoch"]
        # checkpoints from before eval_interval existed only evaluated at the end of an epoch
        best_iter = checkpoint.get("best_iter", (best_epoch + 1) * steps_per_epoch)
        # wandb_run_id = checkpoint["wandb_run_id"]
        wandb_run_id = None if cfg.wandb_fresh_run else checkpoint["wandb_run_id"]
        if master_process:
            print(
                f"resuming at epoch {start_epoch}, step {iter_num} "
                f"(best val loss {best_val_loss:.4f} at step {best_iter})"
            )
    elif cfg.init_from.startswith("gpt2"):
        if master_process:
            print(f"initializing from OpenAI GPT-2 weights: {cfg.init_from}")
        model = GPT.from_pretrained(cfg.init_from, dict(dropout=cfg.dropout))
        if cfg.block_size > model.config.block_size:
            raise ValueError(f"block_size {cfg.block_size} is larger than {cfg.init_from}'s {model.config.block_size}")
        # the architecture comes from the pretrained model, not from cfg
        model_args = {k: getattr(model.config, k) for k in MODEL_ARG_KEYS}
    else:
        raise ValueError(f"unknown init_from {cfg.init_from!r}")
    # shorten the context if the config asks for less than the model supports (GPT-2 has 1024)
    if cfg.block_size < model.config.block_size:
    # if cfg.block_size < model_args['block_size']: #changed to stay true to the model loaded, in case block size is removed from global model_arg_keys
        model.crop_block_size(cfg.block_size)
        model_args["block_size"] = cfg.block_size
    run_config.update(model_args)  # checkpoints record the real architecture
    model.to(device)

    if cfg.optimizer == "muon":
        # optimizer = build_muon_optimizer(
        #     model,
        #     cfg.weight_decay,
        #     cfg.learning_rate,
        #     (cfg.beta1, cfg.beta2),
        #     device_type,
        #     muon_lr=cfg.muon_lr,
        #     muon_momentum=cfg.muon_momentum,
        #     muon_weight_decay=cfg.muon_weight_decay,
        #     muon_ns_steps=cfg.muon_ns_steps,
        # )
        optimizer = build_muon_optimizer(
            model,
            cfg.weight_decay,
            cfg.learning_rate,
            (cfg.beta1, cfg.beta2),
            device_type,
            muon_lr=cfg.muon_lr,
            muon_momentum=cfg.muon_momentum,
            muon_weight_decay=cfg.muon_weight_decay,
            muon_ns_steps=cfg.muon_ns_steps,
            router_weight_decay=cfg.router_weight_decay,
        )
        opt_name = "Muon + AdamW"
    else:
        # optimizer = model.configure_optimizers(cfg.weight_decay, cfg.learning_rate, (cfg.beta1, cfg.beta2), device_type)
        optimizer = model.configure_optimizers(
            cfg.weight_decay,
            cfg.learning_rate,
            (cfg.beta1, cfg.beta2),
            device_type,
            router_weight_decay=cfg.router_weight_decay,
        )
        opt_name = "AdamW (fused)" if optimizer.defaults.get("fused") else "AdamW"
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])  # restores optimizer state (AdamW, or Muon + AdamW)
    checkpoint = None  # free the memory held by the loaded checkpoint

    raw_model = model  # the plain module: clean state_dict keys for saving, and estimate_mfu
    if cfg.compile:
        if model_args["loop"] == "add":
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 16)
            if master_process:
                print(
                    f"loop='add' with torch.compile: cache_size_limit={torch._dynamo.config.cache_size_limit} "
                    f"(expects one compile per distinct r plus eval)"
                )
        if master_process:
            print("compiling the model... (takes a minute)")
        model = torch.compile(model) #assignment is necesary , doesnt work otherwise as torch.compile returns a new object wraped around
    # evaluation runs on rank 0 alone, so it uses the model without the DDP wrapper;
    # a DDP forward pass may start collective ops that the other ranks would never join
    eval_model = model
    if ddp:
        model = DDP(model, device_ids=[local_rank] if device_type == "cuda" else None)
    eval_loaders = {"train": train_loader, "val": val_loader}

    if cfg.eval_only:
        if master_process:
            losses = estimate_loss(eval_model, eval_loaders, cfg.eval_iters, ctx, device)
            print(f"eval only: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        cleanup_distributed(ddp)
        return
    if iter_num >= total_iters:
        if master_process:
            print(
                f"nothing to do: all {total_iters} steps are done "
                f"(raise max_epochs or max_iters in train config to keep training)"
            )
        cleanup_distributed(ddp)
        return
    if 0 < cfg.stop_at_step <= iter_num:
        if master_process:
            print(
                f"nothing to do before stop_at_step={cfg.stop_at_step} "
                f"(checkpoint is already at step {iter_num}); raise stop_at_step or set it to 0 to continue"
            )
        cleanup_distributed(ddp)
        return

    # ---------------------------------------------------------------- logging
    aux_free = model_args["mlp"] == "moe" and model_args["moe_balance"] == "aux_free"
    looped = model_args["loop"] == "add"
    moe_block_indices = [i for i, b in enumerate(raw_model.transformer.h) if getattr(b, "is_moe", False)]
    n_moe_layers = len(moe_block_indices)
    if model_args["mlp"] == "moe":
        shared_tag = f"+{model_args['moe_shared_experts']}s" if model_args["moe_shared_experts"] > 0 else ""
        mlp_tag = f"moe{model_args['n_expert']}x{model_args['n_expert_active']}{shared_tag}"
    else:
        mlp_tag = model_args["mlp"]
    arch = f"{model_args['norm']}-{mlp_tag}-{model_args['pos_emb']}"
    if master_process:
        extras = []
        if model_args["qk_norm"]:
            extras.append("qk_norm")
        if model_args["value_residual"]:
            extras.append("value_residual")
        if model_args["mlp"] == "moe":
            extras.append(model_args["moe_balance"])
            if model_args["moe_router"] != "softmax":
                extras.append(model_args["moe_router"])
            if model_args["moe_router_center"]:
                extras.append("router_center")
            if model_args["moe_dense_layers"] > 0:
                extras.append(f"d{model_args['moe_dense_layers']}")
        if looped:
            extras.append(f"loop{model_args['loop_prelude']}x{model_args['loop_recur']}x{model_args['loop_coda']}")
        extra_str = f" ({', '.join(extras)})" if extras else ""
        print(f"arch: {model_args['n_layer']}L-{model_args['n_embd']}d-{arch}{extra_str} | optimizer: {opt_name}")

    use_wandb = cfg.wandb_log and master_process
    if use_wandb:
        import wandb

        n_params = raw_model.get_num_params()
        if not cfg.decay_lr:
            lr_sched_desc = "constant"
        elif cfg.lr_schedule == "wsd":
            lr_sched_desc = "linear warmup + stable + linear decay (WSD) to min_lr, per step"
        else:
            lr_sched_desc = "linear warmup + cosine decay to min_lr, per step"
        # shown in W&B but kept out of run_config: run_config goes into checkpoints and is compared
        # on resume, and these may change (a resumed run can land on another GPU)
        wandb_extra = {
            # model
            "arch": arch,
            "num_params": n_params,  # without the position table, like the printout
            "num_params_total": raw_model.get_num_params(non_embedding=False),
            "head_size": model_args["n_embd"] // model_args["n_head"],
            # "mlp_hidden_dim":4 *model_args["n_embd"], #changed to accomodate swiglu's 8/3
            "mlp_hidden_dim": raw_model.get_parameter("transformer.h.0.mlp.c_proj.weight").shape[1], #1 is true as pytorch stores nn.linear weight transposed ( out ,in ) as oppsoed to how we create it
            "weight_tying": True,  # wte and lm_head share one matrix
            "attention": "flash (scaled_dot_product_attention)"
            if hasattr(torch.nn.functional, "scaled_dot_product_attention")
            else "manual",
            # data
            "tokenizer": "GPT-2 BPE (tiktoken)",
            "train_tokens": data_stats["train_tokens"],
            "val_tokens": data_stats["val_tokens"],
            # optimisation, derived from the settings
            "optimizer": opt_name,
            "lr_schedule": lr_sched_desc,
            "grad_accum_steps": grad_accum_steps,
            "world_size": world_size,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_iters,
            "warmup_steps": warmup_iters,
            "tokens_total": total_iters * cfg.total_batch_size,
            # "tokens_per_param": total_iters * cfg.total_batch_size / n_params,  # Chinchilla-optimal is ~20
            # MoE: per *active* parameter, the ones a token pays FLOPs for (same as num_params when dense)
            "tokens_per_param": total_iters * cfg.total_batch_size / raw_model.get_num_active_params(),  # Chinchilla-optimal is ~20
            "num_params_active": raw_model.get_num_active_params(),
            "n_expert": model_args["n_expert"] if model_args["mlp"] == "moe" else 0,
            "n_expert_active": model_args["n_expert_active"] if model_args["mlp"] == "moe" else 0,
            "moe_shared_experts": model_args["moe_shared_experts"] if model_args["mlp"] == "moe" else 0,
            "moe_shared_hidden": (
                moe_shared_hidden_size(raw_model.config)
                if (model_args["mlp"] == "moe" and model_args["moe_shared_experts"] > 0)
                else 0
            ),
            "capacity_factor": model_args["capacity_factor"] if model_args["mlp"] == "moe" else 0,
            # system
            "device_name": torch.cuda.get_device_name(device) if device_type == "cuda" else "cpu",
            "torch_version": torch.__version__,
            "matmul_precision": "high (TF32)",
        }
        tags = [model_args["norm"], mlp_tag, model_args["pos_emb"], cfg.optimizer, cfg.lr_schedule]
        if model_args["qk_norm"]:
            tags.append("qk_norm")
        if model_args["value_residual"]:
            tags.append("value_residual")
        if model_args["mlp"] == "moe":
            tags.append(model_args["moe_balance"])
            if model_args["moe_router"] != "softmax":
                tags.append(model_args["moe_router"])
        if looped:
            tags.append("loop_add")
        # a resumed run reuses the stored run id unless wandb_fresh_run is True
        # run = wandb.init(
        #     project=cfg.wandb_project,
        #     # an empty wandb_run_name gets one from the architecture, e.g. "12L-1024d-rmsnorm-moe8x2+1s-rope"
        #     name=cfg.wandb_run_name or f"{model_args['n_layer']}L-{model_args['n_embd']}d-{arch}",# if config run name empty
        #     tags=tags,
        #     config=run_config,
        #     id=wandb_run_id,
        #     resume="allow",
        # )
        wandb_init_kwargs = dict(
            project=cfg.wandb_project,
            # an empty wandb_run_name gets one from the architecture, e.g. "12L-1024d-rmsnorm-moe8x2+1s-rope"
            name=cfg.wandb_run_name or f"{model_args['n_layer']}L-{model_args['n_embd']}d-{arch}",# if config run name empty
            tags=tags,
            config=run_config,
            resume="allow",
        )
        if wandb_run_id is not None:
            wandb_init_kwargs["id"] = wandb_run_id
        run = wandb.init(**wandb_init_kwargs)
        run.config.update(wandb_extra, allow_val_change=True) #added separately as wandb throws error if init config changes
        wandb_run_id = run.id
        # plot every metric against the optimizer step
        wandb.define_metric("iter")
        wandb.define_metric("train/*", step_metric="iter")
        wandb.define_metric("eval/*", step_metric="iter")
        wandb.define_metric("router/*", step_metric="iter")
        wandb.define_metric("sys/*", step_metric="iter")
        # the runs table shows each run's lowest val loss instead of its latest
        wandb.define_metric("eval/val_loss", step_metric="iter", summary="min")

    # fixed diagnostic batch for MoE router health table (master only, zero RNG)
    diag_idx = None
    if cfg.router_diag and model_args["mlp"] == "moe" and master_process and cfg.router_diag_seqs > 0:
        val_ds = val_loader.dataset
        n_diag = min(cfg.router_diag_seqs, len(val_ds))
        if n_diag > 0:
            diag_idx = torch.stack([val_ds[i][0] for i in range(n_diag)]).to(device)

    # ---------------------------------------------------------------- training loop
    # looped transformer r sampler: identical seed on every DDP rank so all ranks use the same r;
    # on resume, fast-forward iter_num draws so the r sequence continues identically across pauses
    loop_rng = None
    if looped:
        loop_rng = np.random.default_rng(cfg.seed + 424242)
        for _ in range(iter_num):
            loop_rng.choice(r_train_list)
    t0 = time.time()
    local_iter_num = 0  # steps taken by this process; MFU is skipped for the first few
    running_mfu = -1.0
    paused = False
    for epoch in range(start_epoch, num_epochs):
        train_sampler.set_epoch(epoch)  # new shuffle each epoch, fixed by (seed, epoch)
        # batches = iter(train_loader)
        # steps of this epoch that are already done: non-zero only right after a mid-epoch resume.
        # The batch order is fixed by (seed, epoch), so skipping those batches continues exactly
        # where the checkpoint left off
        done_steps = iter_num - epoch * steps_per_epoch #number of steps done in this epoch
        # if done_steps > 0:
        #     if master_process:
        #         print(f"skipping the {done_steps} steps of epoch {epoch} that the checkpoint already trained on")
        #     for _ in range(done_steps * grad_accum_steps):#skipping batches done this epoch
        #         next(batches)
        #     t0 = time.time()  # keep the skipping out of the first step's timing
        # the sampler jumps over the samples already trained on instead of loading and discarding
        # every batch (that took minutes at step 10k and grows with the step count)
        if done_steps > 0:
            if master_process:
                print(f"skipping the {done_steps} steps of epoch {epoch} that the checkpoint already trained on")
            train_sampler.set_start(done_steps * grad_accum_steps * cfg.batch_size)
        batches = iter(train_loader)
        for _ in range(done_steps, steps_per_epoch):
            # set the learning rate for this step (each group scales its own base_lr by the same factor)
            if cfg.decay_lr:
                lr, lr_phase = get_lr_and_phase(iter_num, cfg, warmup_iters, total_iters)
            else:
                lr, lr_phase = cfg.learning_rate, "constant"
            lr_mult = lr / cfg.learning_rate if cfg.learning_rate > 0 else 0.0
            for param_group in optimizer.param_groups:
                base_lr = param_group.get("base_lr")
                param_group["lr"] = lr if base_lr is None else base_lr * lr_mult

            
            loss_accum = torch.zeros((), device=device) # loss over all tokens in one opt step
            # MoE router stats over the step (all zero for dense models): aux_loss, lb_loss, z_loss, drop_frac
            aux_accum = {k: torch.zeros((), device=device) for k in ("aux_loss", "lb_loss", "z_loss", "drop_frac")}
            drop_per_block_accum = torch.zeros(n_moe_layers, device=device) if n_moe_layers > 0 else None
            load_accum = torch.zeros(n_moe_layers, model_args["n_expert"], device=device) if aux_free else None
            # draw r ONCE per optimizer step (all micro-steps and all DDP ranks share this r)
            r_step = int(loop_rng.choice(r_train_list)) if looped else None
            # forward and backward over grad_accum_steps micro-batches; gradients add up in .grad
            for micro_step in range(grad_accum_steps):
                X, Y = next(batches)
                X, Y = X.to(device, non_blocking=True), Y.to(device, non_blocking=True) #need pin memory true , hence the tru if cuda while calling dataloader method
                if ddp:
                    # all-reduce gradients across ranks only on the last micro-step
                    model.require_backward_grad_sync = micro_step == grad_accum_steps - 1
                # with ctx:
                #     _, loss = model(X, Y)
                # # scale so the summed gradients equal the gradient of the mean loss over the full batch
                # loss = loss / grad_accum_steps
                # loss_accum += loss.detach()
                # loss.backward()
                with ctx:
                    # _, loss, aux = model(X, Y, return_aux=True)
                    if looped:
                        _, loss, aux = model(X, Y, return_aux=True, loop_r=r_step, loop_bptt=cfg.loop_bptt)
                    else:
                        _, loss, aux = model(X, Y, return_aux=True)
                # scale so the summed gradients equal the gradient of the mean loss over the full batch
                loss = loss / grad_accum_steps
                loss_accum += loss.detach()  # logged loss stays the plain cross-entropy, comparable to dense runs
                for k in aux_accum:
                    aux_accum[k] += aux[k].detach() / grad_accum_steps
                if drop_per_block_accum is not None:
                    drop_per_block_accum += aux["drop_per_block"].detach() / grad_accum_steps
                if aux_free:
                    load_accum += aux["expert_load"].detach()
                # the router's balancing losses are trained together with the LM loss
                (loss + aux["aux_loss"] / grad_accum_steps).backward()
            if ddp:
                # average the logged loss over ranks (gloo has no AVG op, so sum and divide)
                dist.all_reduce(loss_accum, op=dist.ReduceOp.SUM)
                loss_accum /= world_size

            # clip the global gradient norm (an infinite limit just measures it), then update
            max_norm = cfg.grad_clip if cfg.grad_clip > 0.0 else float("inf")
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)  # release gradient memory until the next backward
            if aux_free:
                # global_load = update_expert_bias(raw_model, load_accum, cfg.moe_bias_update_rate, ddp=ddp)
                global_load = update_expert_bias(
                    raw_model, load_accum, cfg.moe_bias_update_rate, ddp=ddp, center=cfg.moe_bias_center
                )

            # timing and logging
            if device_type == "cuda":
                torch.cuda.synchronize()  # wait for queued GPU work so the timing is real
            t1 = time.time()
            dt = t1 - t0
            t0 = t1
            if iter_num % cfg.log_interval == 0 and master_process:
                lossf = loss_accum.item()
                normf = norm.item()
                if local_iter_num >= 5:  # skip the first steps (compilation, warm-up) when measuring MFU
                    # mfu = raw_model.estimate_mfu(cfg.batch_size * grad_accum_steps, dt)
                    mfu = (
                        raw_model.estimate_mfu(
                            cfg.batch_size * grad_accum_steps, dt, loop_r=r_step, loop_bptt=cfg.loop_bptt
                        )
                        if looped else raw_model.estimate_mfu(cfg.batch_size * grad_accum_steps, dt)
                    )
                    running_mfu = mfu if running_mfu == -1.0 else 0.9 * running_mfu + 0.1 * mfu
                tokens_per_sec = cfg.total_batch_size / dt
                mfu_str = f"{running_mfu * 100:.2f}%" if running_mfu >= 0 else "n/a"
                # print(
                #     f"epoch {epoch} | step {iter_num} | loss {lossf:.4f} | lr {lr:.4e} | norm {normf:.4f} | "
                #     f"dt {dt * 1000:.2f}ms | tok/s {tokens_per_sec:,.0f} | mfu {mfu_str}"
                # )
                moe_str = (
                    f" | lb {aux_accum['lb_loss'].item():.3f} | drop {aux_accum['drop_frac'].item() * 100:.1f}%"
                    if model_args["mlp"] == "moe" else ""
                )
                drop_vals = None
                if drop_per_block_accum is not None:
                    drop_vals = drop_per_block_accum.tolist()
                    worst_pos = max(range(len(drop_vals)), key=lambda j: drop_vals[j])
                    worst_drop = drop_vals[worst_pos]
                    worst_drop_layer = moe_block_indices[worst_pos]
                    moe_str += f" | drop max {worst_drop * 100:.1f}% (L{worst_drop_layer})"
                if aux_free:
                    absmax = max(m.expert_bias.abs().max().item() for m in raw_model.modules() if isinstance(m, MoEMLP))
                    load_ratio = (global_load.max(dim=-1).values / global_load.mean(dim=-1).clamp_min(1e-9)).max().item()
                    moe_str += f" | bias {absmax:.3f} | load max/mean {load_ratio:.2f}"
                loop_str = f" | r {r_step}" if looped else ""
                # print(
                #     f"epoch {epoch} | step {iter_num} | loss {lossf:.4f} | lr {lr:.4e} ({lr_phase}) | norm {normf:.4f} | "
                #     f"dt {dt * 1000:.2f}ms | tok/s {tokens_per_sec:,.0f} | mfu {mfu_str}{moe_str}"
                # )
                print(
                    f"epoch {epoch} | step {iter_num} | loss {lossf:.4f} | lr {lr:.4e} ({lr_phase}) | norm {normf:.4f} | "
                    f"dt {dt * 1000:.2f}ms | tok/s {tokens_per_sec:,.0f} | mfu {mfu_str}{loop_str}{moe_str}"
                )
                if use_wandb:
                    metrics = {
                        "iter": iter_num,
                        "epoch": epoch,
                        "train/step_loss": lossf,
                        "train/perplexity": math.exp(lossf),
                        "train/lr": lr,
                        "train/lr_phase": lr_phase,
                        "train/grad_norm": normf,  # measured before clipping
                        "train/grad_clipped": float(0.0 < cfg.grad_clip < normf),  # 1 when clipping kicked in
                        "train/tokens_seen": (iter_num + 1) * cfg.total_batch_size,
                        "train/tokens_per_sec": tokens_per_sec,
                        "train/step_time_ms": dt * 1000,
                    }
                    if cfg.optimizer == "muon":
                        metrics["train/muon_lr"] = cfg.muon_lr * lr_mult
                    if looped:
                        metrics["train/loop_r"] = r_step
                    if model_args["mlp"] == "moe":
                        metrics.update({f"train/{k}": v.item() for k, v in aux_accum.items()})
                    if drop_vals is not None:
                        metrics["train/drop_max"] = worst_drop
                        metrics["train/drop_max_layer"] = worst_drop_layer
                        for b_idx, d_val in zip(moe_block_indices, drop_vals):
                            metrics[f"train/drop/L{b_idx}"] = d_val
                    if aux_free:
                        metrics["train/expert_bias_absmax"] = absmax
                        metrics["train/load_max_over_mean"] = load_ratio
                    if running_mfu >= 0:
                        metrics["train/mfu"] = running_mfu * 100  # as a percentage
                    if device_type == "cuda":
                        metrics["sys/gpu_mem_peak_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
                    wandb.log(metrics)

            iter_num += 1
            local_iter_num += 1

            # LAWA snapshot (prototype: step >= warmup and step % interval == 0, master only, fp32)
            if cfg.lawa_interval > 0 and master_process and iter_num >= warmup_iters and iter_num % cfg.lawa_interval == 0:
                snap_path = save_lawa_snapshot(raw_model, model_args, run_config, epoch, iter_num, out_dir, cfg.lawa_k)
                print(f"saved LAWA snapshot {snap_path.name} (keeping newest {cfg.lawa_k})")
                t0 = time.time()  # keep snapshot I/O out of the next step's timing

            # evaluate, log and checkpoint every eval_interval steps, at epoch ends, at max_iters, at stop_at_step, and at WSD decay start (rank 0 only)
            end_of_epoch = iter_num == (epoch + 1) * steps_per_epoch #if we are at last step in epoch
            end_of_training = iter_num >= total_iters
            pause_now = 0 < cfg.stop_at_step <= iter_num
            save_stable_now = cfg.save_stable_ckpt and wsd_decay_step is not None and iter_num == wsd_decay_step
            # if end_of_epoch or end_of_training or (cfg.eval_interval > 0 and iter_num % cfg.eval_interval == 0):
            # if end_of_epoch or end_of_training or pause_now or (cfg.eval_interval > 0 and iter_num % cfg.eval_interval == 0):
            if end_of_epoch or end_of_training or pause_now or save_stable_now or (cfg.eval_interval > 0 and iter_num % cfg.eval_interval == 0):
                if master_process:
                    losses = estimate_loss(eval_model, eval_loaders, cfg.eval_iters, ctx, device) # evalmodel copies the reference of the model,as is the case with all python assignments
                    # is_best = losses["val"] < best_val_loss
                    # if is_best:
                    #     best_val_loss, best_epoch, best_iter = losses["val"], epoch, iter_num
                    # checkpoint only every ckpt_interval steps (0: at every eval, the old behaviour): a ~6 GB
                    # MoE ckpt.pt every 100 steps would hit Drive's 750 GB/day upload cap
                    # save_now = end_of_epoch or end_of_training or cfg.ckpt_interval <= 0 or iter_num % cfg.ckpt_interval == 0
                    # save_now = end_of_epoch or end_of_training or pause_now or cfg.ckpt_interval <= 0 or iter_num % cfg.ckpt_interval == 0
                    save_now = end_of_epoch or end_of_training or pause_now or save_stable_now or cfg.ckpt_interval <= 0 or iter_num % cfg.ckpt_interval == 0
                    # best only counts checkpointed evals, so best_val_loss always matches the weights in best.pt
                    is_best = save_now and losses["val"] < best_val_loss
                    if is_best:
                        best_val_loss, best_epoch, best_iter = losses["val"], epoch, iter_num
                    if pause_now and not end_of_training:
                        label = f"step {iter_num} paused"
                    elif end_of_training and not end_of_epoch:
                        label = f"step {iter_num} done"
                    elif end_of_epoch:
                        label = f"epoch {epoch} done"
                    else:
                        label = f"step {iter_num} eval"
                    print(
                        f"{label}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f} "
                        f"(best {best_val_loss:.4f} at step {best_iter})"
                    )
                    router_wandb = {}
                    if diag_idx is not None:
                        was_training = raw_model.training
                        raw_model.eval()
                        try:
                            records = collect_router_stats(
                                raw_model,
                                diag_idx,
                                loop_r=model_args["loop_r_infer"] if looped else None,
                                gamma=cfg.moe_bias_update_rate,
                                ctx=ctx,
                            )
                        finally:
                            raw_model.train(was_training)
                        by_block = {}
                        for b_idx, _p, st in records:
                            by_block.setdefault(b_idx, []).append(st)
                        per_block = {
                            b_idx: {k: sum(d[k] for d in ds) / len(ds) for k in ds[0]}
                            for b_idx, ds in sorted(by_block.items())
                        }
                        if per_block:
                            for b_idx, st in per_block.items():
                                print(
                                    f"router L{b_idx:2d} {block_role(raw_model.config, b_idx)} | "
                                    f"logit_mean {st['logit_mean']:+.2f} std {st['logit_std']:.2f} sat {st['sat_pct']:.1f}% | "
                                    f"s {st['mean_s']:.2f} top1 {st['top1_s']:.2f} sens {st['sens']:.2f} | "
                                    f"marg {st['margin_med']:.3f} <2g {st['small_pct']:.1f}% | "
                                    f"bmarg {st['bmargin_med']:.3f} <2g {st['bsmall_pct']:.1f}% | "
                                    f"load {st['load_max_mean']:.2f}/{st['load_min_mean']:.2f} | "
                                    f"capdrop {st['capdrop_pct']:.1f}% (1st {st['capdrop_first']:.1f}%) | "
                                    f"bias spread {st['bias_spread']:.3f}"
                                )
                                for mk in (
                                    "logit_mean", "logit_std", "sat_pct", "mean_s", "top1_s",
                                    "sens", "margin_med", "small_pct", "bmargin_med", "bsmall_pct",
                                    "load_max_mean", "capdrop_pct", "bias_spread",
                                ):
                                    router_wandb[f"router/L{b_idx}/{mk}"] = st[mk]
                            min_s_b = min(per_block, key=lambda i: per_block[i]["mean_s"])
                            min_m_b = min(per_block, key=lambda i: per_block[i]["margin_med"])
                            max_sm_b = max(per_block, key=lambda i: per_block[i]["small_pct"])
                            min_bm_b = min(per_block, key=lambda i: per_block[i]["bmargin_med"])
                            max_bsm_b = max(per_block, key=lambda i: per_block[i]["bsmall_pct"])
                            max_ld_b = max(per_block, key=lambda i: per_block[i]["load_max_mean"])
                            max_cd_b = max(per_block, key=lambda i: per_block[i]["capdrop_pct"])
                            print(
                                f"router worst | min mean_s {per_block[min_s_b]['mean_s']:.2f} (L{min_s_b}) | "
                                f"min marg {per_block[min_m_b]['margin_med']:.3f} (L{min_m_b}) | "
                                f"min bmarg {per_block[min_bm_b]['bmargin_med']:.3f} (L{min_bm_b}) | "
                                f"max <2g {per_block[max_sm_b]['small_pct']:.1f}% (L{max_sm_b}) | "
                                f"max load {per_block[max_ld_b]['load_max_mean']:.2f} (L{max_ld_b}) | "
                                f"max capdrop {per_block[max_cd_b]['capdrop_pct']:.1f}% (L{max_cd_b})"
                            )
                            router_wandb["router/min_mean_s"] = per_block[min_s_b]["mean_s"]
                            router_wandb["router/min_margin_med"] = per_block[min_m_b]["margin_med"]
                            router_wandb["router/min_bmargin_med"] = per_block[min_bm_b]["bmargin_med"]
                            router_wandb["router/max_small_pct"] = per_block[max_sm_b]["small_pct"]
                            router_wandb["router/max_bsmall_pct"] = per_block[max_bsm_b]["bsmall_pct"]
                            router_wandb["router/max_load_max_mean"] = per_block[max_ld_b]["load_max_mean"]
                            router_wandb["router/max_capdrop_pct"] = per_block[max_cd_b]["capdrop_pct"]
                    if use_wandb:
                        eval_metrics = {
                            "iter": iter_num,
                            "epoch": epoch,
                            "eval/train_loss": losses["train"],
                            "eval/val_loss": losses["val"],
                            "eval/val_perplexity": math.exp(losses["val"]),
                            "eval/train_acc": 100 * losses["train_acc"],
                            "eval/val_acc": 100 * losses["val_acc"],
                            "eval/val_top5_acc": 100 * losses["val_top5"],
                            "eval/overfit_gap": losses["val"] - losses["train"],
                            "eval/best_val_loss": best_val_loss,
                            "eval/best_epoch": best_epoch,
                            "eval/best_step": best_iter,
                        }
                        eval_metrics.update(router_wandb)
                        wandb.log(eval_metrics)

                    if not save_now:
                        t0 = time.time()  # keep evaluation out of the next step's timing
                        continue
                    checkpoint = {
                        "model": raw_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "model_args": model_args,
                        "config": run_config,
                        "data_stats": data_stats,
                        "epoch": epoch,  # the epoch in progress (finished, if iter_num is at its end)
                        "iter_num": iter_num,  # optimizer steps done; a resume continues from here
                        "val_loss": losses["val"],
                        "best_val_loss": best_val_loss,
                        "best_epoch": best_epoch,
                        "best_iter": best_iter,
                        "wandb_run_id": wandb_run_id,
                    }
                    if is_best:
                        # best.pt holds what sample.py needs: weights and architecture, no optimizer state
                        best = {k: checkpoint[k] for k in ("model", "model_args", "config", "epoch", "iter_num", "val_loss")}
                        save_checkpoint(best, best_path)
                    save_checkpoint(checkpoint, ckpt_path)
                    print(f"saved {ckpt_path.name}{' and ' + best_path.name if is_best else ''} to {out_dir}")
                    if save_stable_now:
                        stable_path = out_dir / f"ckpt_stable_{iter_num}.pt"
                        if stable_path.exists():
                            print(f"note: stable checkpoint {stable_path.name} already exists, skipping overwrite")
                        else:
                            save_checkpoint(checkpoint, stable_path)
                            print(f"saved stable (pre-decay) checkpoint {stable_path.name}")
                    checkpoint = None
                t0 = time.time()  # keep evaluation and checkpointing out of the next step's timing
            # if end_of_training:
            #     break
            if end_of_training or pause_now:
                if pause_now and not end_of_training:
                    paused = True
                break
        # if iter_num >= total_iters:
        if iter_num >= total_iters or paused:
            break

    if master_process:
        if paused:
            print(
                f"paused at step {iter_num} of {total_iters}. "
                f"To continue: init_from='resume' with stop_at_step=0 (or a later step)."
            )
        else:
            print(f"training finished: best val loss {best_val_loss:.4f} at step {best_iter} (epoch {best_epoch})")
    if use_wandb:
        wandb.finish()
    cleanup_distributed(ddp)


def parse_overrides(cfg, argv):
    """--key=value command-line overrides, cast to the type of the field's default."""
    for arg in argv:
        if not arg.startswith("--") or "=" not in arg:
            raise SystemExit(f"expected --key=value, got {arg!r}")
        key, val = arg[2:].split("=", 1)
        if not hasattr(cfg, key):
            raise SystemExit(f"unknown setting {key!r}")
        default = getattr(cfg, key)
        if isinstance(default, bool):
            low = val.lower()
            if low in ("1", "true", "yes"):
                val = True
            elif low in ("0", "false", "no"):
                val = False
            else:
                raise SystemExit(f"invalid boolean value for {key}: {val!r}")
        elif isinstance(default, (int, float)):
            val = type(default)(val)
        cfg = dataclasses.replace(cfg, **{key: val})
    return cfg


if __name__ == "__main__":
    main(parse_overrides(TrainConfig(), sys.argv[1:]))
