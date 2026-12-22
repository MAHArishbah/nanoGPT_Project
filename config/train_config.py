"""
Settings for train.py.

Edit the defaults here to change a run. The defaults reproduce the notebook:
GPT-2 small (124M) trained on data/shakespeare_input.txt with ~0.5M tokens per
optimizer step. That dataset is ~1.25M training tokens, so one epoch is 2 optimizer
steps and 25 epochs give the notebook's 50 steps.
"""

from dataclasses import dataclass


@dataclass
class TrainConfig:
    """Every setting used by train.py. Relative paths are resolved from the project root."""

    # I/O
    # out_dir: str = "/content/drive/MyDrive/nanogpt_out/fineweb_modern_1ep"  # ckpt.pt (latest evaluation) and best.pt (lowest val loss) are written here
    # out_dir: str = "/content/drive/MyDrive/nanogpt_out/fineweb_moe_1024d_8x2"  # Run 4: ckpt.pt (latest checkpoint) and best.pt (lowest checkpointed val loss)
    out_dir: str = "/content/drive/MyDrive/nanogpt_out/fineweb_moe_1024d_run5"  # Run 5: fresh out_dir so Run 4's checkpoints are never overwritten
    log_interval: int = 10  # print and log training metrics every N optimizer steps
    eval_interval: int = 100  # also evaluate and checkpoint every N optimizer steps; 0: only at the end of each epoch
    # eval_iters: int = 20  # max batches per split that estimate_loss averages over
    eval_iters: int = 40  # max batches per split that estimate_loss averages over; 40 x 32 = the same first 1,280 val sequences as runs 1-3 (20 x 64)
    # ckpt_interval: int = 500  # write ckpt.pt / best.pt every N steps (a multiple of eval_interval) and at each epoch end; 0: at every evaluation
    ckpt_interval: int = 300  # Run 5: write ckpt.pt / best.pt every 300 steps (multiple of eval_interval=100)
    eval_only: bool = False  # if True, evaluate once and exit without training
    # init_from: str = "resume"  # 'scratch', 'resume' (from out_dir/ckpt.pt) or 'gpt2', 'gpt2-medium', ...
    init_from: str = "scratch"  # 'scratch', 'resume' (from out_dir/ckpt.pt) or 'gpt2', 'gpt2-medium', ... Run 5: switch to 'resume' from session 2 on

    # wandb logging
    wandb_log: bool = True
    wandb_project: str = "nanogpt"
    # wandb_run_name: str = "12L-768d-rmsnorm-swiglu-rope-1ep-7.4B"# empty: named from the architecture, e.g. "12L-768d-rmsnorm-swiglu-rope"
    # wandb_run_name: str = "12L-1024d-moe8x2-rope-1ep-15B"# empty: named from the architecture, e.g. "12L-768d-rmsnorm-swiglu-rope"
    # wandb_run_name: str = "12L-1024d-moe16x2+1s-muon-wsd-9B"  # Run 5
    # wandb_run_name: str = "12L-1024d-moe16x2+1s-af-muon-wsd-9B"  # Run 5
    # wandb_run_name: str = "12L-1024d-moe16x2+1s-af-muon-wsd-15B"  # Run 5: 15B tokens (all 20 shards, ~28.6k steps)
    # wandb_run_name: str = "12L-1024d-moe16x2+1s-afsig-muon-wsd-15B"  # Run 5: 15B tokens (all 20 shards, ~28.6k steps)
    # wandb_run_name: str = "14L-1024d-loop3x8x3-moe16x2+1s-afsig-muon-wsd-15B"  # Run 5: 15B tokens (all 20 shards, ~28.6k steps)
    # wandb_run_name: str = "14L-1024d-loop3x8x3-d1-moe16x2+1s-afsigc-muon-wsd-15B"  # Run 5 restart: dense L0 + centered sigmoid + gamma 0.003
    # wandb_run_name: str = "14L-1024d-loop3x8x3-d1-moe16x2+1s-afsigc-aux1e-3-muon-wsd-15B"  # Run 5 restart: dense L0 + centered sigmoid + backup aux 1e-3 + gamma 0.003
    wandb_run_name: str = "14L-1024d-loop3x8x3-d1-moe16x2+1s-aux1e-2-z1e-3-muon-b085-lr015-wsd-15B"  # Run 5 final: Run 4 softmax+aux+z + Muon b0.85/lr0.015
    wandb_fresh_run: bool = False  # on resume, start a NEW W&B run instead of continuing the checkpoint's


    # data
    data_dir: str = "/content/data"
    # dataset: str = "fineweb"  # text file inside data_dir
    dataset: str = "fineweb15b"  # folder (or text file) inside data_dir
    train_files: str = "train_*.bin"  # train file name or glob inside the dataset folder; 'train_1ep.bin' for runs 1-3
    val_fraction: float = 0.1  # the last 10% of tokens form the validation split
    # batch_size: int = 64  # micro-batch size: sequences per forward/backward pass
    batch_size: int = 32  # Run 4: 1024d + 8 experts, confirm with the A100 benchmark (try 64 if memory allows): sequences per forward/backward passepoc
    block_size: int = 1024  # context length in tokens
    total_batch_size: int = 524288  # tokens per optimizer step (2**19, ~0.5M as in the GPT-3 paper)
    num_workers: int = 0  # DataLoader worker processes; 0 loads batches in the main process

    # model
    # n_layer: int = 12
    n_layer: int = 14  # Run 5: 14 unique blocks (prelude 3 + recur 8 + coda 3)
    # n_head: int = 12
    # n_embd: int = 768
    n_head: int = 16  # head size stays 64
    n_embd: int = 1024
    vocab_size: int = 50304  # GPT-2's 50257 tokens padded up to a multiple of 64
    dropout: float = 0.0  # for pretraining 0 is good, for finetuning try 0.1+
    bias: bool = True  # bias inside LayerNorm and Linear layers, like GPT-2
    norm: str = "rmsnorm"  # 'layernorm' (like GPT-2) or 'rmsnorm'
    # mlp: str = "swiglu"  # 'gelu' (like GPT-2) or 'swiglu'
    mlp: str = "moe"  # 'gelu' (like GPT-2), 'swiglu' or 'moe' (mixture of SwiGLU experts)
    pos_emb: str = "rope"  # 'learned' (like GPT-2) or 'rope'
    # qk_norm: bool = False  # RMSNorm on q and k per head (learnable gain) before RoPE
    qk_norm: bool = True  # Run 5: RMSNorm on q and k per head (learnable gain) before RoPE
    # value_residual: bool = False  # mix each layer's values with layer 0's values via a learnable scalar v_lambda
    value_residual: bool = True  # Run 5: mix each layer's values with layer 0's values via a learnable scalar v_lambda
    # mixture of experts (used when mlp == 'moe'): ~498M total, ~201M active parameters at 12L/1024d
    # n_expert: int = 8
    n_expert: int = 16  # Run 5: 16 routed experts (top-2) + 1 shared expert
    n_expert_active: int = 2  # top-k routing
    moe_hidden: int = 0  # 0: auto, dense SwiGLU hidden / n_expert_active -> 1344 (halved if moe_shared_experts > 0 -> 704)
    # moe_shared_experts: int = 0  # dense SwiGLU experts every token runs through (added to routed output); 0: off
    moe_shared_experts: int = 1  # Run 5: 1 dense SwiGLU shared expert every token runs through
    moe_shared_hidden: int = 0  # 0: auto, half of dense SwiGLU hidden -> 1408 at 1024d
    capacity_factor: float = 1.25  # training-time expert capacity; evaluation never drops tokens
    # moe_balance: str = "aux_loss"  # 'aux_loss' (Switch load-balancing loss) or 'aux_free'
                                     # (DeepSeek-V3: per-expert selection bias, updated every optimizer step)
    # moe_balance: str = "aux_free"  # Run 5: DeepSeek-V3 auxiliary-loss-free load balancing
    moe_balance: str = "aux_loss"  # Run 5 final: Run 4 Switch load-balancing loss
    # moe_router: str = "softmax"  # router scores: 'softmax' (current) or 'sigmoid' (DeepSeek-V3 / my stack_exp.py prototype)
    # moe_router: str = "sigmoid"  # Run 5: DeepSeek-V3 / stack_exp.py sigmoid router
    moe_router: str = "softmax"  # Run 5 final: Run 4 softmax router
    # moe_dense_layers: int = 0  # the first k blocks use a dense SwiGLU MLP instead of MoE
                                 # (DeepSeek-V3 first_k_dense; stack_exp.py prototype: layer 0 dense)
    moe_dense_layers: int = 1  # Run 5 restart: layer 0 dense SwiGLU (as in prototype & DeepSeek-V3)
    # moe_router_center: bool = False  # sigmoid router only: subtract each token's mean logit (over experts) before the sigmoid
    # moe_router_center: bool = True  # Run 5 restart: per-token logit centring holds mean s near 0.5
    moe_router_center: bool = False  # Run 5 final: off for softmax router (centring is sigmoid-only)
    # moe_aux_sigmoid_p: bool = False  # sigmoid router only: lb_loss uses normalised sigmoid scores s / sum(s) for P_e (DeepSeek-V3), not softmax
    # moe_aux_sigmoid_p: bool = True  # Run 5 restart: DeepSeek-V3 normalised sigmoid scores for lb_loss
    moe_aux_sigmoid_p: bool = False  # Run 5 final: off for softmax router
    # moe_bias_update_rate: float = 0.001  # gamma: per-step bias change for aux_free balancing
    # moe_bias_update_rate: float = 0.01  # Run 5: gamma: per-step bias change (stack_exp.py prototype default)
    moe_bias_update_rate: float = 0.003  # Run 5 restart: finer gamma matched to centred score margins
    # moe_bias_center: bool = False  # after each aux-free bias update, subtract each layer's bias mean (top-k unchanged; readable logs)
    # moe_bias_center: bool = True  # Run 5 restart: keep logged expert_bias centred around 0
    moe_bias_center: bool = False  # Run 5 final: off in aux_loss mode
    router_diag: bool = True  # router health table at every eval (MoE only)
    router_diag_seqs: int = 8  # sequences of the fixed val batch it uses
    # moe_aux_loss_coef: float = 0.01  # load-balancing loss weight
    # moe_aux_loss_coef: float = 1e-4  # Run 5: tiny safety-net balancing loss alongside aux_free (DeepSeek-V3)
    # moe_aux_loss_coef: float = 0.0  # Run 5: no aux loss (matches stack_exp.py prototype)
    # moe_aux_loss_coef: float = 1e-3  # Run 5 restart: light backup balance loss (Wang et al. 2024 baseline value)
    moe_aux_loss_coef: float = 0.01  # Run 5 final: Run 4 Switch load-balancing loss weight
    # moe_z_loss_coef: float = 0.001  # router z-loss weight
    # moe_z_loss_coef: float = 0.0  # Run 5: no z-loss (matches stack_exp.py prototype)
    moe_z_loss_coef: float = 0.001  # Run 5 final: Run 4 router z-loss weight
    # looped transformer (additive re-injection, run6_ablation.py --loop add)
    # loop: str = "none"  # 'none' or 'add' (looped transformer, additive re-injection; run6_ablation.py --loop add)
    loop: str = "add"  # Run 5: looped transformer with additive re-injection
    # loop_prelude: int = 0  # blocks run once before the loop
    loop_prelude: int = 3  # Run 5: 3 prelude blocks
    # loop_recur: int = 0  # blocks repeated r times
    loop_recur: int = 8  # Run 5: 8 recurrent blocks repeated r times
    # loop_coda: int = 0  # blocks run once after the loop
    loop_coda: int = 3  # Run 5: 3 coda blocks
    loop_r_infer: int = 2  # r used whenever forward() isn't given one: validation, HellaSwag, sampling, SFT, inference
    loop_r_train: str = "1,2,3,4"  # r drawn uniformly per optimizer step (prototype --r-train)
    loop_bptt: int = 2  # backprop through only the last loop_bptt loops (prototype --bptt)


    # optimizer ('adamw' or 'muon')
    # optimizer: str = "adamw"  # 'adamw' (all params) or 'muon' (Muon on block >=2D weights + AdamW on the rest)
    optimizer: str = "muon"  # Run 5: Muon on block >=2D weights + AdamW on the rest
    # learning_rate: float = 6e-4  # max learning rate, GPT-3 paper value for the 124M model
    learning_rate: float = 4e-4  # Run 4: ~200M active params, between GPT-3's 125M (6e-4) and 350M (3e-4)
    # muon_lr: float = 0.02  # Muon base learning rate for block matrices (scaled by the same schedule multiplier as learning_rate)
    muon_lr: float = 0.015  # Run 5 final: winning Muon lr from 3-seed ablation
    # muon_momentum: float = 0.95  # Muon Nesterov momentum
    muon_momentum: float = 0.85  # Run 5 final: winning Muon momentum from 3-seed ablation (-0.085 val vs 0.95)
    muon_weight_decay: float = 0.01  # decoupled weight decay on Muon parameters (prevents norm growth on long runs)
    muon_ns_steps: int = 5  # Newton-Schulz orthogonalisation steps
    max_epochs: int = 1 # one epoch is one full pass over the training split
    max_iters: int = 0  # 0: derived from max_epochs * steps_per_epoch; >0: stop training at this optimizer step
    weight_decay: float = 0.1
    # router_weight_decay: bool = False  # True: MoE router weights get weight_decay like other 2-D AdamW weights (as in the prototype)
    router_weight_decay: bool = True  # Run 5: MoE router weights get weight_decay like other 2-D AdamW weights (stack_exp.py prototype)
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0  # clip the global gradient norm at this value, 0.0 disables clipping

    # learning rate schedule: 'cosine' (linear warmup + cosine decay) or 'wsd' (warmup + stable + linear decay)
    decay_lr: bool = True  # if False, learning_rate is used for every step
    # lr_schedule: str = "cosine"  # 'cosine' or 'wsd'
    lr_schedule: str = "wsd"  # Run 5: warmup-stable-decay
    # warmup_frac: float = 0.05  # fraction of all optimizer steps spent warming up
    # min_lr: float = 6e-5  # ~= learning_rate / 10 per Chinchilla
    warmup_frac: float = 0.025  # fraction of all optimizer steps spent warming up (~715 of ~28.6k)
    # min_lr: float = 4e-5  # ~= learning_rate / 10 per Chinchilla
    min_lr: float = 0.0  # Run 5: WSD linear decay to 0.0
    wsd_decay_frac: float = 0.2  # fraction of total steps spent in WSD linear decay (when wsd_decay_start == 0)
    # wsd_decay_start: int = 0  # 0: auto (last wsd_decay_frac of steps); >0: start WSD decay at this step (also for early cooldown)
    # wsd_decay_start: int = 13780  # Run 5: pinned at 80% of ~17,226 steps (1 epoch over 9B tokens)
    wsd_decay_start: int = 22880  # Run 5: provisional 80% of ~28,600 steps (15B over train_0000..0019); set to int(0.8 x the step count printed at startup) after session 1 (in RESUME_MAY_DIFFER)
    save_stable_ckpt: bool = True  # wsd only: also keep out_dir/ckpt_stable_<step>.pt at the decay start
    # lawa_interval: int = 0  # 0: off; >0: save a LAWA snapshot every N optimizer steps from the end of warmup on
    lawa_interval: int = 950  # Run 5: save an fp32 LAWA snapshot every 950 steps from end of warmup on
    lawa_k: int = 5  # snapshots kept (oldest deleted)
    stop_at_step: int = 0  # 0: off; >0: evaluate, write ckpt.pt and exit after this optimizer step.
                           # Never affects total_iters, warmup or the LR schedule; for splitting a run across sessions.

    # DDP
    backend: str = "nccl"  # 'nccl' for GPUs, 'gloo' for CPU

    # system
    device: str = "auto"  # 'auto' (cuda if available, else cpu), 'cpu', 'cuda', 'cuda:0', ...
    dtype: str = "bfloat16"  # 'bfloat16' (autocast) or 'float32'
    compile: bool = True  # torch.compile the model (needs Triton, i.e. Linux + GPU in practice)
    seed: int = 1337
