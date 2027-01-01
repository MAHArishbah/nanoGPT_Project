# nanogpt_project

A GPT-2 (124M) language model trained from scratch in PyTorch, with a resumable training script, HellaSwag evaluation and sampling. The model can switch between GPT-2-style blocks and LLaMA-style blocks (RMSNorm, SwiGLU, RoPE), and between a dense MLP and a mixture of experts. Run 4 scales it up to a 498M-parameter MoE (201M active per token) trained on 9B tokens, reaching val loss 2.830 and HellaSwag 35.8%. Run 5, a looped MoE (625.1M parameters, 231.5M active) on 15B tokens, is training now. Its design came from the small ablations in `experiments/`, and it is on its third launch: the first two failed on expert load balancing.
Built following Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) and his [build-nanogpt](https://github.com/karpathy/build-nanogpt) GPT-2 (124M) reproduction, then extended with LLaMA-style blocks, resumable mid-epoch checkpoints, KV-cache and the data-repetition experiment below.


## Experiment: what helps a 124M model at a fixed compute budget?

<!-- VALIDATION LOSS PLOT: replace the line below with the image, e.g. ![Validation loss](results/val_loss.png) -->
<img width="1289" height="495" alt="image" src="https://github.com/user-attachments/assets/2341d1e9-085b-43ab-a21a-76580a1ca734" />


Three runs with the same compute (14,190 optimizer steps × 524,288 tokens = **7.44B tokens**) changed one thing at a time:

1. **Block design:** GPT-2-style → LLaMA-style blocks, with the same data.
2. **Data freshness:** 2.48B unique tokens seen 3 times → 7.44B unique tokens seen once, with the same blocks.

### Shared setup

| | |
|---|---|
| data | FineWeb-Edu `sample-10BT`, GPT-2 BPE; the **validation set (10M tokens) is byte-identical across all runs** |
| model | 12 layers, 12 heads, 768 wide, context 1,024, vocab 50,304 (GPT-2's 50,257 padded to a multiple of 64) |
| batch | 524,288 tokens per optimizer step (2^19) |
| optimizer | AdamW (0.9, 0.95), weight decay 0.1, grad clip 1.0 |
| LR schedule | max 6e-4, 5% linear warmup, cosine decay to 6e-5 |
| precision | bf16 autocast, `torch.compile`, 1 × A100 (Colab) |
| seed | 1337, a single seed per run |
| val loss | every 100 steps, on the same 20 fixed val batches (~1.3M tokens) |
| HellaSwag | full validation set (10,042 examples), `acc_norm` = token-length-normalized (llm.c convention) |

### Scorecards

**Run 1: Baseline (GPT-2-style, 3 epochs)**

| metric | value |
|---|---|
| architecture | GPT-2 124M (LayerNorm, GELU, learned positions) |
| parameters | 124,475,904 |
| data | FineWeb-Edu, 2.48B unique × 3 epochs = 7.44B tokens |
| steps | 14,190 |
| final train loss | 3.0331 |
| val loss | **3.0931** (perplexity 22.05) |
| HellaSwag acc_norm | 0.3014 |
| HellaSwag acc | 0.2894 |
| MFU | 56.3% |
| ms / step | 2,546 |
| training time | 10 h 31 min (wall clock) |

**Run 2: LLaMA-style blocks, 3 epochs**

| metric | value |
|---|---|
| architecture | RMSNorm, SwiGLU, RoPE (bias kept on) |
| parameters | 123,682,560 (−793,344 vs baseline: no learned position table) |
| data | FineWeb-Edu, 2.48B unique × 3 epochs = 7.44B tokens (same as Run 1) |
| steps | 14,190 |
| final train loss | 2.9935 |
| val loss | **3.0548** (perplexity 21.22) |
| HellaSwag acc_norm | 0.3042 |
| HellaSwag acc | 0.2900 |
| MFU | 51.9% |
| ms / step | 2,770 |
| training time | ~10.9 h (step time only, evals excluded) |

**Run 3: LLaMA-style blocks, 1 epoch of fresh data**

| metric | value |
|---|---|
| architecture | RMSNorm, SwiGLU, RoPE (same as Run 2) |
| parameters | 123,682,560 |
| data | FineWeb-Edu, 7.44B unique × 1 epoch = 7.44B tokens (~60 tokens per parameter) |
| steps | 14,190 (crashed near step 10,000, resumed from the checkpoint) |
| final train loss | 3.0240 |
| val loss | **3.0462** (perplexity 21.04) |
| HellaSwag acc_norm | 0.3056 |
| HellaSwag acc | 0.2891 |
| MFU | 56.4% |
| ms / step | 2,546 |
| training time | ~10.0 h (step time only; evals, crash and resume excluded) |

### Side by side

| run | val loss | Δ vs baseline | train − val gap | val top-5 acc | HellaSwag acc_norm |
|---|---|---|---|---|---|
| 1. GPT-2-style, 3 epochs | 3.0931 | — | −0.060 | 63.87% | 0.3014 |
| 2. LLaMA-style, 3 epochs | 3.0548 | −0.0383 | −0.061 | 64.40% | 0.3042 |
| 3. LLaMA-style, 1 epoch | **3.0462** | **−0.0469** | −0.022 | **64.51%** | 0.3056 |

### Findings

1. **LLaMA-style blocks gave the largest improvement.** Val loss fell by 0.038 nats (−3.8% perplexity), with 0.8M fewer parameters. Run 2 matched the baseline's *final* val loss at about step 10,800 of 14,190, so the same quality took ~24% less compute. The switch changes three components (norm, MLP, position encoding), so the gain can't be credited to any one of them, such as RoPE alone.
2. **Fresh data beat repeated data, but only slightly.** At equal compute, 7.44B unique tokens beat 2.48B tokens × 3 epochs by 0.009 nats (−0.9% perplexity), about a quarter of the block-design gain. This matches Muennighoff et al. (2023), *Scaling Data-Constrained Language Models*: up to about 4 epochs, repeated tokens are worth almost as much as fresh ones.
3. **The train − val gap shows memorization.** In the 3-epoch runs, the final train loss is measured on text the model has already seen twice, and it sits 0.06 below val. In the 1-epoch run, every training batch is new, and the gap shrinks to 0.02, which is ordinary sampling noise between two text sets. Repetition made the models fit the training text better without making them better on new text.
4. **HellaSwag can't tell these models apart.** All three are within 0.42 percentage points of each other, while the standard error at 10,042 examples is about 0.46 pp. Its ranking matches the val loss ranking, but no gap is significant. At 124M parameters these models sit near HellaSwag's floor. For reference, OpenAI's GPT-2 124M scores ~0.2955.
5. **Throughput differs between runs of the same architecture.** Run 3 reached 56.4% MFU with the same blocks as Run 2 (51.9%), so the per-step speed gap between Runs 1 and 2 is not caused by the architecture alone.
6. **Samples don't rank the models.** All three write fluent text with confident factual errors and repetition loops, as is normal at this size. Single random samples vary too much to compare models this close; val loss does.

### Limitations

- One seed per run, so there are no error bars on val loss.
- Val loss uses ~1.3M tokens (20 batches) of the 10M-token val set. The 0.009 difference between Runs 2 and 3 should be confirmed on the full `val.bin`.
- HellaSwag is the only downstream benchmark, and it has almost no resolving power at 124M.

### Reproduce

| setting in `config/train_config.py` | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| `norm` / `mlp` / `pos_emb` | `layernorm` / `gelu` / `learned` | `rmsnorm` / `swiglu` / `rope` | `rmsnorm` / `swiglu` / `rope` |
| `max_epochs` | 3 | 3 | 1 |
| training data | `train.bin` (2.48B tokens) | `train.bin` | `train_1ep.bin` (7.44B tokens) |

1. **Data:** `python prepare_fineweb.py`. `TOKENS_PER_PARAM = 20` gives the 2.48B-token file, and `60` gives the 7.44B-token file. Set `train_files` in `config/train_config.py` (or `--train_files=train.bin` / `train_1ep.bin`) to select the file.
2. **Train:** `python -u train.py`, with a new `out_dir` and `wandb_run_name` per run.
3. **Evaluate:** `python hellaswag.py --ckpt <out_dir>/best.pt`. Probe generations come from `Test_files/prompts.py`.

## Run 4: scaling up with a mixture of experts

Runs 1–3 showed LLaMA-style blocks and fresh data both help at 124M. Run 4 keeps those two choices and adds capacity: a wider model whose every MLP is a mixture of experts (MoE), trained once over 9.03B fresh tokens.

![Run 4 training curves (W&B)](results/run4_wandb.png)

*Top: validation loss, training throughput, training loss. Bottom: gradient norm, learning rate, perplexity / top-5. x-axis: optimizer step.*

What the curves show:
- **Smooth losses, no spikes.** Val and train loss fall together for the whole run, with no divergence or loss spikes after warmup.
- **The gradient norm settled within the first ~1k steps.** It spiked briefly during warmup, as is normal, then stayed flat and low (~0.2 late in training).
- **The LR schedule ran as configured:** linear warmup to 4e-4 over 430 steps, then cosine decay to 4e-5 at step 17,226.
- **Throughput jumped at step ~13,000.** Training resumed there on a different GPU: ~105k tokens/s on the A100, ~150k tokens/s on the RTX PRO 6000 (G4). The short dips are session restarts and `torch.compile` warmup.

### What changed vs Run 3

| | Run 3 | Run 4 |
|---|---|---|
| width / heads | 768 / 12 | **1,024 / 16** (head size 64 in both) |
| MLP | dense SwiGLU (hidden 2,048) | **MoE: 8 SwiGLU experts (hidden 1,344 each), top-2 routing** |
| parameters, total | 123.7M | **498.4M** |
| parameters used per token | 123.7M | **201.1M** |
| training data | 7.44B tokens, FineWeb-Edu `sample-10BT` | **9.03B tokens**, FineWeb-Edu `sample-100BT` (12 shards) |
| tokens per active parameter | ~60 | ~45 |
| LR | 6e-4 → 6e-5, 5% warmup | 4e-4 → 4e-5, 2.5% warmup |
| micro-batch × grad accum | 64 × 8 | 32 × 16 (still 524,288 tokens per step) |
| GPU | A100 | A100, then RTX PRO 6000 Blackwell (Colab "G4") |

Everything else is shared with Runs 1–3: 12 layers, context 1,024, the AdamW settings, bf16 + `torch.compile`, seed 1337, one epoch. **The val loss is directly comparable:** Run 4 uses the same `val.bin` byte for byte, with its documents excluded from the training shards, and evaluates the same first 1,280 val sequences (40 batches × 32 vs 20 × 64).

**How the MoE layer works** (`MoEMLP` in `model.py`):
- A linear router scores the 8 experts for every token. The token goes to its top 2, and their outputs are mixed with the renormalised router probabilities.
- The expert hidden size is set so that 2 experts cost about the same as one dense SwiGLU: dense hidden 2,752 / 2 = 1,376, floored to a multiple of 64 → 1,344. So a token costs about the same compute as in a dense 1024-wide model, while the layer holds 4× the parameters.
- Training uses a fixed capacity per expert (1.25 × its fair share of tokens), so every tensor shape is static, which keeps `torch.compile` fast. Assignments over capacity skip the MLP and pass through the residual connection. Evaluation never drops tokens.
- Two auxiliary losses keep routing healthy:
  - a load-balancing loss (weight 0.01, Switch Transformer style), so all experts get used;
  - a router z-loss (weight 0.001, ST-MoE), which keeps the router logits small.

### Scorecard

**Run 4: MoE 8 × top-2, 1024 wide, 1 epoch of 9B tokens**

| metric | value |
|---|---|
| architecture | RMSNorm, RoPE, MoE of SwiGLU experts (8 experts, top-2, capacity factor 1.25) |
| parameters | 498.38M total, **201.11M active per token** |
| data | FineWeb-Edu `sample-100BT`, 9.03B unique tokens × 1 epoch |
| steps | 17,226 (430 warmup) |
| final train loss | 2.7783 |
| val loss | **2.8297** (perplexity 16.94) |
| val top-5 next-token accuracy | 67.33% |
| HellaSwag acc_norm | **0.3577** |
| HellaSwag acc | 0.3145 |
| routing balance (load-balancing loss, 1.0 = perfectly even) | ~1.00 late in training |
| tokens dropped by expert capacity | 0.2–0.4% late in training |
| throughput, A100 (steps 0 – ~13,000) | ~5.0 s/step (~105k tokens/s, ~48% MFU) |
| throughput, RTX PRO 6000 (G4) (steps ~13,000 – 17,226) | ~3.5 s/step (~150k tokens/s) |
| training time | 26 h 10 min wall clock (W&B runtime, including evals, checkpoints and restarts); ~22 h of step time, over several Colab sessions, each resuming from `ckpt.pt` |

### Run 3 vs Run 4

| run | params (active) | tokens | val loss | perplexity | val top-5 acc | train − val gap | HellaSwag acc_norm |
|---|---|---|---|---|---|---|---|
| 3. LLaMA-style, 768 wide, dense | 124M | 7.44B | 3.0462 | 21.04 | 64.51% | −0.022 | 0.3056 |
| 4. LLaMA-style, 1024 wide, MoE 8 × 2 | 498M (201M) | 9.03B | **2.8297** | **16.94** | **67.33%** | −0.051 | **0.3577** |
| difference | 4.0× (1.6×) | 1.21× | −0.217 | −19.5% | +2.8 pp | | **+5.2 pp** |

For reference, OpenAI's GPT-2 124M scores ~0.2955 on HellaSwag with this scoring, and GPT-2 350M scores in the high 0.30s.

### Findings

1. **Val loss fell by 0.217 nats** (perplexity −19.5%), about 4.6× the whole gain from Run 1 to Run 3. Several things changed at once: compute per token (1.6×), total parameters (4×), data (1.21×) and LR. So the gain can't be credited to MoE alone. There is no dense 1024-wide control run.
2. **HellaSwag finally separates models.** +5.2 percentage points over Run 3, where Runs 1–3 were all within 0.42 pp of each other. The standard error per model at 10,042 examples is ~0.48 pp, so this gap is far outside the noise. At ~200M active parameters the model has moved off HellaSwag's floor.
3. **Routing stayed healthy for the whole run.** The load-balancing loss settled at ~1.00, its minimum when every expert gets an equal share, and late in training only 0.2–0.4% of expert assignments overflowed capacity. No expert collapsed.
4. **MoE is slower per step than its FLOP count suggests.** The router, the scatter of tokens into per-expert batches and the gather back all add work that dense layers don't have. One fix made skewed routing much cheaper. Each dropped assignment now gets its own trash row. With one shared trash row, the backward pass sent tens of thousands of atomic adds to that single row. In a micro-benchmark, that cut a skewed-routing step from 26.2 to 13.9 ms. The full model ran at ~48% MFU on an A100.
5. **The newer GPU was cheaper per token.** The RTX PRO 6000 Blackwell ran ~1.43× the A100's tokens/s (150k vs 105k), and cost slightly fewer Colab compute units per hour (12.35 vs ~13), so a token cost about a third less. The `mfu` column in the logs is computed against the A100's peak, so it overstates the G4's MFU.
6. **The train − val gap is wider than Run 3's, even though both saw every token once.** It's −0.051 vs −0.022. Two explanations fit:
   - The 4× larger model may keep more of text it has seen only once.
   - The training text comes from `sample-100BT` and the val text from `sample-10BT`, and the two samples may differ slightly in difficulty.

   Evaluating on one of the 8 shards Run 4 never trained on would tell these apart.
7. **The token budget was set by compute, not data.** `prepare_fineweb_shards.py` wrote ~15B tokens, but the Colab budget covered ~31 A100-hours, so the run used the first 12 of 20 shards (9.03B tokens, ~45 tokens per active parameter).

### Where the runs sit on a scaling law

![Scaling law: the Chinchilla law calibrated on Run 3, with Run 5 projections (left); val loss of every run during training (right)](results/scaling_law.png)

The left panel uses the Chinchilla law, L(N, D) = E + A·N^−0.34 + B·D^−0.28 (Hoffmann et al., 2022). Its constants were fitted on other data with another tokenizer, so only E is changed, shifted so that Run 3 sits on its curve. Without the shift, the law predicts 3.116 for Run 3, against 3.046 measured.

- **The MoE performs like a ~289M dense model.** A dense model with Run 4's 201M active parameters should reach ~2.88 on 9.03B tokens. Run 4 reached 2.830, which needs ~1.4× more dense parameters.
- **Run 5's baseline:** along Run 4's curve, 15B tokens give ~2.74, and 30B give ~2.64. These are what Run 4's recipe alone would reach with more data. Run 5 adds 16 experts plus a shared expert, a looped middle section, Muon, WSD, QK-Norm and the value residual, so it should land at or below them.
- **Each doubling of data buys less:** going from 15B to 30B tokens would cost about as much compute again for ~0.10 nats.
- The Besiroglu et al. (2024) refit of the same law gives the same projections within 0.02.

These are estimates. They come from one seed per run, and the law's shape is borrowed, with one calibration point. Runs 1–4 used a cosine schedule. Run 5 uses WSD, which sits above a cosine curve until its final linear decay, so Run 5's mid-run losses aren't comparable to the projections.

Redraw with `python plot_scaling_law.py` (fetches the curves from W&B) or `python plot_scaling_law.py --offline` (uses `results/scaling_curves.json`).

### Limitations

- One seed, and no dense control at 1024 wide, so the MoE's own contribution is not isolated.
- As in Runs 1–3, val loss uses ~1.3M tokens of the 10M-token val set.
- HellaSwag is still the only downstream benchmark.

### Reproduce

1. **Data** (on Colab; writes one shard per source parquet file and copies each to Drive as soon as it's done):
   ```
   python prepare_fineweb_shards.py --drive-dir /content/drive/MyDrive/nanogpt_data/fineweb15b \
         --old-val /content/drive/MyDrive/nanogpt_data/fineweb/val.bin
   ```
   Copy the first 12 shards (`train_0000.bin` … `train_0011.bin`) and `val.bin` to `/content/data/fineweb15b`. `train.py` reads every file matching `train_files = "train_*.bin"`.
2. **Train:** the defaults in `config/train_config.py` are now Run 5's. Earlier values are kept as comments above the lines that changed, and the tables above list Run 4's settings. Run 4 used `ckpt_interval = 300`. From the second session on, set `init_from = "resume"`.
3. **Evaluate:** `python hellaswag.py --ckpt <out_dir>/best.pt` (~6 min on the G4). The result is in `results/hellaswag_moe.json`.

---

## Run 5: a looped MoE on 15B tokens *(training now)*

Run 5 keeps Run 4's data, width, MoE backbone and load balancing, and changes the block stack, the expert layout and the optimizer. Every change was first tested in the small ablations below. The current launch (W&B run `dvvwhhaj`) started on 2026-12-22 and runs over several Colab sessions; results will be added when it finishes. As of 2027-01-01 (session 3) it is at step 7,300 of 28,610, with val loss 2.883 and clean routing: 0.2–0.9% of tokens dropped, balance loss 1.00–1.01, where 1.0 means perfectly even. Two earlier launches, with auxiliary-loss-free balancing, were stopped when routing collapsed: see [Two failed launches](#two-failed-launches-auxiliary-loss-free-balancing).

### What changed vs Run 4

| | Run 4 | Run 5 |
|---|---|---|
| unique blocks | 12 | **14** |
| depth per token | 12 | **looped: 3 prelude + 8 recurrent × r + 3 coda.** Training draws r ∈ {1, 2, 3, 4} per step (14–38 block passes); eval and inference use r = 2 (22) |
| MLP | MoE in every block: 8 experts (hidden 1,344), top-2 | **block 0: dense SwiGLU (hidden 2,752); blocks 1–13: MoE with 16 routed experts (hidden 704), top-2, + 1 shared expert (hidden 1,408)** |
| router | softmax, load-balancing loss 0.01 + z-loss 0.001, no weight decay | softmax, load-balancing loss 0.01 + z-loss 0.001 (unchanged), **weight decay 0.1 on the router** |
| attention | standard | **QK-Norm, value residual** |
| optimizer | AdamW | **Muon** (momentum 0.85, lr 0.015) on block matrices, AdamW (lr 4e-4) on the rest |
| LR schedule | cosine 4e-4 → 4e-5, 430 warmup steps | **WSD:** 715 warmup steps, constant LR, linear decay to 0 from step 22,888 |
| weight averaging | none | **LAWA** snapshots (fp32, every 950 steps, newest 5 kept) |
| parameters, total / active | 498.4M / 201.1M | **625.1M / 231.5M** |
| tokens | 9.03B (12 shards) | **15.0B** (all 20 shards, 28,610 steps) |

Context, batch (524,288 tokens per step, micro-batch 32), seed and the val set are unchanged, so val losses stay comparable with Runs 1–4.

**How the loop works** (`loop="add"` in `model.py`). Blocks 0–2 run once and give `e`. Blocks 3–10 then run r times, each pass starting from `h = inj_norm(h + e)`, so the input is re-injected every time. Blocks 11–13 run once on the result. Gradients flow through the last 2 passes only (`loop_bptt = 2`); earlier passes run without gradients. So r = 3 and r = 4 cost extra forward passes but no extra activation memory, and the average training step costs about the same as an r = 2 step. In the KV cache, every pass gets its own layer slot: 3 + 8·r + 3 slots, i.e. 22 at r = 2.

### The ablations behind it

The first two ablations train a small character-level model on Shakespeare on a CPU (192 wide, 4 blocks unless stated, 300 steps, 2–6M parameters), 3 seeds per arm, and compare final val loss with paired t-tests on the same seeds. The later router and optimizer tests are [further down](#two-failed-launches-auxiliary-loss-free-balancing). The code and every result file are in `experiments/`.

**1. The stack** (`experiments/stack_ablation/`): which changes help together?

| arm | change | val loss | vs baseline |
|---|---|---|---|
| A | baseline (AdamW, cosine) | 1.8802 | |
| B | + QK-Norm + value residual | 1.8108 | −0.069 |
| M | + Muon + WSD | 1.8196 | −0.061 |
| C | B + Muon + WSD | 1.7080 | −0.172 |
| E | C + ReLU² MLP (same params) | 1.7292 | −0.151 (worse than C) |
| **D** | **C + MoE** (sigmoid router, aux-free balancing) | **1.6919** | **−0.188** |

**2. Run 6** (`experiments/run6_ablation/`): what to add on top of D? Arm D reproduces the stack ablation's D exactly.

| arm | change on top of D | val loss | vs D | t |
|---|---|---|---|---|
| D | 4 blocks | 1.6919 | | |
| D5 | 5 blocks | 1.6772 | −0.015 | −2.1 |
| D7 | 7 blocks | 1.6574 | −0.035 | −8.3 |
| G | head-wise sigmoid gate on attention | 1.6884 | −0.004 | −1.0 |
| R1 | Muon with RMS-matched step size, lr 1e-3 | 1.7418 | +0.050 | +28.4 |
| R3 | Muon with RMS-matched step size, lr 3e-3 | 1.6919 | 0.000 | 0.0 |
| Lcat | 4 blocks looped 1/2/1, concat injection | 1.6855 | −0.006 | −1.7 |
| Ladd | 4 blocks looped 1/2/1, additive injection | 1.6838 | −0.008 | −2.6 |
| L5cat | 5 blocks looped 1/3/1, concat injection | 1.6679 | −0.024 | −18.7 |
| **L5add** | **5 blocks looped 1/3/1, additive injection** | **1.6649** | **−0.027** | **−9.2** |

What this decided:
- **More unique blocks and looping both help, and they stack.** L5add beats D5 (−0.012, t = −3.0) and Ladd (−0.019, t = −9.5). Run 5 scales L5add's 1/3/1 split up to 3/8/3 over 14 blocks.
- **Additive vs concat injection is a tie** (L5cat − L5add = +0.003, t = +1.2). Additive needs no extra parameters, so Run 5 uses it.
- **r = 2 is enough at inference.** Every looped arm gained from r = 1 to r = 2 (−0.004 to −0.007) and nothing beyond (r = 4 and r = 8 within 0.0002 of r = 2).
- **Plain depth still wins per unit of compute.** D7 (7 blocks, no loop, 7 block passes per token) beat every looped arm, including L5add with 9.5 passes on average. Looping buys depth without more parameters, not free quality.
- **No gated attention or RMS-scaled Muon:** neither beat D.
- **LAWA beats EMA, but neither beats the final weights after the decay.** At step 240 (before the WSD decay) LAWA was 0.034–0.041 below the raw weights and EMA 0.020–0.031 below (every arm except R1). After the decay (step 300) both were slightly worse than raw (+0.000 to +0.005, except R1). Run 5 therefore saves LAWA snapshots, and `lawa.py` decides at the end which weights to keep.

Caveat: these are 2–6M-parameter character models on 300 steps. They rank the options; they don't predict Run 5's gains.

### Two failed launches: auxiliary-loss-free balancing

The stack ablation's MoE used DeepSeek-V3's **auxiliary-loss-free** balancing: no balancing loss; instead a per-expert bias is added to the router scores for the top-k selection only, and nudged by ±γ every optimizer step toward the mean load. Run 5 tried it twice at full scale. Both times balance failed around steps 400–770, as warmup approached the peak LR, and the run was stopped and restarted from scratch.

| launch | model | balancing | what happened |
|---|---|---|---|
| 1 (2026-12-19) | 12 blocks, no loop, MoE in every block (569.3M / 206.0M) | softmax router, aux-free bias γ = 0.001, aux loss 1e-4 | From step ~600 the busiest expert's load rose from 5.4× to 8.0× the mean (8 = every token in a layer sending one of its two picks to the same expert); dropped tokens 3% → 8%, and the bias grew linearly without catching up. Val 3.632 at step 700. |
| 2 (2026-12-21) | looped 14 blocks, MoE in every block (655.6M / 231.7M) | **sigmoid** router as in the stack ablation, aux-free bias γ = 0.01, no aux losses | Balanced through step ~400, then degraded (busiest expert up to 5.7× the mean). Stopped at step ~620, val 3.69 at step 600. |
| **3 (2026-12-22, running)** | looped 14 blocks, **block 0 dense** (625.1M / 231.5M) | **Run 4's: softmax router, aux loss 0.01, z-loss 0.001** | Step 100: 3.2% dropped, lb 1.014, every layer ≤ 1.9× the mean. |

**Why launch 2 failed.** A diagnostic on its step-300 and step-600 checkpoints showed the router logits of every layer sliding down together, with their spread unchanged. In block 0 the mean sigmoid score fell from 0.106 to 0.037, the share of logits beyond ±3 rose from 7% to 85%, and the median gap between each token's 2nd and 3rd expert score shrank from 0.013 to 0.003, below 2γ for 94% of tokens. A bias step of 0.01 was then larger than the score differences it was meant to tip, so the bias rather than the router decided routing, and block 0 dropped 28% of its assignments. The recurrent blocks followed about 300 steps behind. Router weight decay was ruled out (router norms grew 7–15%). The stack ablation never showed this: it ran only 300 steps, and its block 0 was dense.

**Trying to fix the router** (`experiments/run5_fix_ablation/`). Production `train.py` on a small proxy of Run 5 on a laptop CPU: 6 blocks × 256 wide, looped 2/3/1, 16 routed experts top-2 + 1 shared, a 40M-token FineWeb-Edu sample, 2,000 steps × 4,096 tokens.

| arm | router | result |
|---|---|---|
| OLD | launch 2's (sigmoid, γ 0.01, MoE in every block) | Finished, val 5.2877. Stayed balanced (1–2% dropped) but drifted the same way: recurrent and coda logit means ≈ −1.2, mean score 0.24, \|bias\| 0.59 → 1.96. The proxy shows the drift but not the collapse within 2,000 steps. |
| NEW, γ 0.003 | logits centred per token before the sigmoid, block 0 dense, aux loss 1e-3, γ 0.003 | Centring held the mean score at 0.5, but the router sharpened by widening its logit spread and γ 0.003 could not keep up: by step ~270 the recurrent blocks dropped 10–15% (worst layer 38%). Stopped. |
| NEW, γ 0.01 | as above, γ 0.01 | Balanced up to step 250 (1.5–3% dropped), then the laptop ran out of memory. |

Val at step 200 was the same for all three (6.690–6.699). No aux-free variant was proven over a long run, so launch 3 goes back to Run 4's softmax + auxiliary loss, which held for 9B tokens. It keeps block 0 dense and the router weight decay. The aux-free, sigmoid and centring code stays in the repo as opt-in switches.

### The optimizer: GGN-Muon vs Muon

**GGN-Muon** (`experiments/curvature_opt/`) is a research prototype that adds curvature to Muon. Per weight matrix it keeps two Kronecker factors of the Gauss–Newton matrix, as in K-FAC: the input-activation covariance A (forward hooks) and the output-gradient covariance B (backward hooks). It whitens the momentum as B<sup>−1/4</sup> M A<sup>−1/4</sup> before Muon's Newton–Schulz orthogonalisation, with the inverse fourth roots computed by a coupled Newton–Schulz iteration and refreshed every 10 steps. On tiny models it won: 1.6687 ± 0.0062 vs 1.6830 ± 0.0052 for Muon at the same momentum (char-level Shakespeare, 4 blocks × 96 wide, 500 steps, 3 seeds), and 1.5359 vs 1.5678 on a 1.2M-parameter model with Run 5's switches (2,000 steps, 1 seed). In that second test, though, GGN used momentum 0.85 and lr 0.015 while Muon used 0.95 and 0.02.

**Test at production settings** (`experiments/opt_ablation/`): the router-fix proxy above with Run 5's final balancing, on a Colab A100 with bf16 and `torch.compile`, 2,000 steps. Three arms separate the optimizer from the momentum change:

| arm | optimizer | momentum, Muon lr | seeds | final val loss | dropped | lb | step time |
|---|---|---|---|---|---|---|---|
| MUON_B95 (launch 2's setting) | Muon | 0.95, 0.02 | 3 | 5.3053 ± 0.0163 | 16.5–17.3% | 1.085 | 171 ms |
| **MUON_B85** | Muon | 0.85, 0.015 | 3 | **5.2207 ± 0.0103** | 5.5–6.8% | 1.021 | 171 ms |
| GGN_B85 | GGN-Muon | 0.85, 0.015 | 1 | 5.2307 (seed 1337; MUON_B85: 5.2322) | 7.2% | 1.024 | 256 ms |

Dropped and lb are averages from step 200 on (the proxy's 4,096-token steps drop far more than Run 5's 524,288-token steps). Step times are from the seed-1337 runs, which shared the GPU; seeds 1338–1339 ran two at a time at 120 ms per step.

What this decided:
- **No GGN-Muon.** On the same seed it matched Muon at the same momentum (−0.0015) but took 50% longer per step with statistics collected every step. In GGN's time for 2,000 steps, Muon would have run ~3,000. A separate speed benchmark at Run 5's full size measured +19% per step even with statistics every 10 steps (944 vs 793 ms).
- **GGN's 2,000-step win on the 1.2M model came from the momentum.** Muon at 0.85 / 0.015 beat 0.95 / 0.02 on every seed (−0.085 ± 0.017) and dropped about a third as many tokens. Run 5 uses 0.85 / 0.015. Momentum and learning rate changed together, so which of the two matters was not separated.
- **Making GGN run under `torch.compile`:** hooks don't fire inside a compiled graph, so the statistics came from one micro-batch per step run through the uncompiled model. The first GPU run went NaN at its first refresh (step 10) for two reasons. Under bf16 autocast the covariance `xᵀx` was computed in bf16 even after `.float()`. And the Newton–Schulz polynomial 3I − 3A + A² is only neutrally stable (slope −1 at the fixed point), so its error oscillates instead of shrinking. Computing the hooks in fp32 with autocast off and using the inverse-square-root cubic (15I − 10A + 3A²) / 8 (slope 0) fixed it.

Caveat: a 6-block, 256-wide model on 8M tokens. The best momentum depends on batch size and run length, so Run 5's router table is watched through the end of warmup.

### Cost

Measured on Colab: 8.9 s per step on an A100 80 GB at micro-batch 32 (~43% MFU; peak memory 61 GiB on launch 2). By r: 6.1 s (r = 1), 9.0 s (2), 9.9 s (3), 10.8 s (4). The whole run is 28,610 steps (~71 A100-hours of step time), so it runs over several sessions with `stop_at_step` (see [Splitting a run across sessions or months](#splitting-a-run-across-sessions-or-months)).

---

## Code

### Layout

```
nanogpt_project/
├── model.py              GPT model: GPTConfig, attention (QK-Norm, Value Residual, KV cache), dense MLPs, MoE (routed + shared experts, softmax or sigmoid router), looped blocks, generate()
├── muon.py               Muon optimizer (Newton-Schulz 5, 2-D and batched 3-D ExpertLinear weights) + Muon/AdamW wrapper
├── dataset.py            token files, shard globs or a text file (GPT-2 BPE), train/val split, resumable DataLoaders
├── train.py              training loop: bf16 autocast, grad accumulation, DDP, W&B, checkpoints, resume, LAWA snapshots
├── lawa.py               average the newest LAWA snapshots, compare val loss with the raw weights, optionally write lawa.pt
├── moe_diag.py           MoE router health stats (logit mean/spread, scores, margins, load, capacity drops) for train.py's eval table
├── router_diag.py        the same router table for saved checkpoints, on CPU: python router_diag.py --ckpt <ckpt.pt> --val <val.bin>
├── sample.py             generate text from a checkpoint or from OpenAI GPT-2 weights
├── hellaswag.py          HellaSwag accuracy of a checkpoint (acc and acc_norm)
├── prepare_fineweb.py    download and tokenize FineWeb-Edu into data/fineweb/ (Runs 1–3)
├── prepare_fineweb_shards.py  Run 4 data: ~15B tokens as train_XXXX.bin shards, same val.bin
├── plot_scaling_law.py   results/scaling_law.png: Chinchilla law calibrated on Run 3 + every run's val curve (from W&B)
├── config/
│   ├── train_config.py   every setting for train.py (TrainConfig)
│   └── sample_config.py  every setting for sample.py (SampleConfig)
├── inference/            vLLM-style engine: paged KV cache (also for looped models), continuous batching, chunked prefill,
│                         prefix caching, speculative decoding, low-memory KV slabs and weight streaming;
│                         benchmark.py, hellaswag_prefix.py
├── experiments/          ablations behind Run 5: stack_ablation/, run6_ablation/ (architecture), run5_fix_ablation/ (router),
│                         curvature_opt/ (GGN-Muon prototype), opt_ablation/ (GGN-Muon vs Muon on Colab)
├── Test_files/           prompts.py (probe prompts), smokeTest.py, test_kv.py, moe_bench.py
├── unitTests/            pytest suite for model, train, inference (incl. exact match with the Run 6 loop prototype)
├── results/              HellaSwag JSONs, probe generations, plots (val_loss.png, scaling_law.png + scaling_curves.json)
└── requirements.txt
```

### Setup

```
pip install -r requirements.txt
wandb login            # or set wandb_log = False in config/train_config.py
```

### Train

All settings live in `config/train_config.py` and can also be overridden on the command line with `--key=value`.

```
python train.py                                         # one GPU, or CPU
torchrun --standalone --nproc_per_node=4 train.py       # 4 GPUs on one machine (DDP)
```

`train.bin` / `val.bin` are memory-mapped, so they never load into RAM. On Colab, copy them to local disk (`/content/data`), because reading a memory map over Drive is slow. Keep `num_workers = 0`. `compile = True` needs Linux with an NVIDIA GPU.

```
for epoch in range(start_epoch, max_epochs):          # one pass over the training data
    for step in range(done_steps, steps_per_epoch):   # one optimizer update; iter_num += 1
        for micro_step in range(grad_accum_steps):    # one micro-batch of batch_size × block_size tokens
            forward + backward (gradients add up)
        clip gradients, optimizer.step()
        log every log_interval steps; evaluate + checkpoint every eval_interval steps and at the end of each epoch
```

| variable | meaning | Run 3, 1 GPU |
|---|---|---|
| `batch_size` × `block_size` | tokens per micro-batch | 64 × 1,024 |
| `total_batch_size` | tokens per optimizer step | 524,288 |
| `grad_accum_steps` | `total_batch_size / (batch_size × block_size × world_size)` | 8 |
| `steps_per_epoch` | full optimizer steps in one pass | 14,190 |
| `warmup_iters` | `warmup_frac × total_iters` | 709 |
| `iter_num` | steps done across epochs and resumes; drives the LR schedule, logging and resume | — |

### Checkpoints

Every `ckpt_interval` steps (0: at every evaluation) and at the end of every epoch, rank 0 writes to `out_dir`:

| file | written | contents | size (124M) | size (Run 4) | size (Run 5) | used by |
|---|---|---|---|---|---|---|
| `ckpt.pt` | every checkpoint, overwritten | weights + optimizer state + config, step, best val loss, W&B run id | ~1.4 GB | ~6.0 GB | ~5.4 GB | resuming |
| `best.pt` | when a checkpointed val loss reaches a new low | weights + architecture + config, step, val loss | ~475 MB | ~2.0 GB | ~2.6 GB | `sample.py`, `hellaswag.py` |
| `ckpt_stable_<step>.pt` | once, at the WSD decay start | a copy of `ckpt.pt` | | | ~5.4 GB | continuing past the planned tokens |
| `lawa/snap_<step>.pt` | every `lawa_interval` steps after warmup; newest `lawa_k` kept | fp32 weights + architecture | | | ~2.6 GB each | `lawa.py` |

Runs 1–3 checkpointed at every evaluation. Run 4 checkpointed every 300 steps, because a 6 GB `ckpt.pt` every 100 steps would hit Google Drive's 750 GB/day upload limit. "Best" only counts checkpointed evaluations, so the val loss stored in `best.pt` always belongs to the weights in it.

**One file per checkpoint.** Each `.pt` file is a single `torch.save` of a dict that holds both the architecture (`model_args`, the `GPTConfig` fields) and the weights (`model`, the state dict). Hugging Face instead splits these into two files (`config.json` + `model.safetensors`). Loading with `GPT.from_checkpoint` builds the model from `model_args`, then loads the state dict with `weights_only=True`. The GPT class code is still required. `best.pt` is smaller because it has no optimizer moments, and the tied `wte`/`lm_head` weight is stored once.

Every save goes to a temporary file first and is then renamed, so a crash mid-save leaves the previous checkpoint intact.

### Architecture & training switches (opt-in)

These switches sit on top of Run 4's architecture. Each one defaults to off / unchanged in `GPTConfig` and in the legacy defaults used for old checkpoints, so Run 4 checkpoints load and resume exactly as before. `config/train_config.py` turns them on for Run 5.

| setting | default | what it enables |
|---|---|---|
| `qk_norm` | `False` | Per-head RMSNorm (learnable gain of size `head_size`) on `q` and `k` before RoPE and KV caching. |
| `value_residual` | `False` | [Value Residual](https://arxiv.org/abs/2410.17897): layer 0 exposes `v1`; layers > 0 mix `v = v_lambda * v + (1 - v_lambda) * v1` (learnable `v_lambda`, init `0.5`, no weight decay) before attention / KV cache. |
| `moe_shared_experts`, `moe_shared_hidden` | `0`, `0` | Adds dense SwiGLU shared expert(s) to every `MoEMLP` whose output is added to the routed output (including for capacity-dropped tokens). With hidden sizes at `0` (auto), shared hidden = dense SwiGLU / 2 and routed `moe_hidden` = dense SwiGLU / (2 × `n_expert_active`), both rounded to a multiple of 64 (at 1024d top-2: shared 1,408, routed 704 → 361.58M total, 205.87M active at 8 experts; 569.30M total, 205.97M active at 16 experts). |
| `moe_balance`, `moe_bias_update_rate` | `"aux_loss"`, `0.001` | `moe_balance="aux_free"` enables DeepSeek-V3 auxiliary-loss-free load balancing: a persistent float32 `expert_bias` buffer steers top-k selection only and is nudged by `±moe_bias_update_rate` (γ) toward the mean load once per optimizer step (all-reduced across DDP ranks). The load is summed over every pass of a looped block. Frozen during SFT/DPO. Auxiliary and z-loss terms whose coefficient is 0 are skipped. |
| `moe_router` | `"softmax"` | `"sigmoid"` scores each expert with an independent sigmoid (DeepSeek-V3); the bias is added for selection only, and the mixing weights are the selected sigmoid scores renormalised to sum to 1. With `"softmax"` the mixing weights are the renormalised softmax probabilities. |
| `router_weight_decay` | `False` | `True` applies weight decay to the MoE router weights like other 2-D AdamW weights (as in the stack ablation). |
| `moe_dense_layers` | `0` | The first k blocks use a dense SwiGLU MLP instead of MoE (DeepSeek-V3's `first_k_dense`). In a looped model they must sit in the prelude (`moe_dense_layers <= loop_prelude`). |
| `moe_router_center`, `moe_aux_sigmoid_p` | `False`, `False` | Sigmoid router only. `moe_router_center` subtracts each token's mean logit over the experts before the sigmoid, so a common drift of all logits can't push the scores towards 0 or 1. `moe_aux_sigmoid_p` makes the load-balancing loss use the normalised sigmoid scores s / Σs as the expert probabilities (DeepSeek-V3) instead of a softmax. |
| `moe_bias_center` | `False` | aux-free only: after each bias update, subtract each layer's mean bias (top-k selection unchanged; keeps the logged bias readable). |
| `router_diag`, `router_diag_seqs` | `True`, `8` | At every evaluation, prints a router health table with one row per MoE block (averaged across passes for looped blocks) on `router_diag_seqs` fixed val sequences: logit mean and spread, saturation, mean and top score, 2nd-vs-3rd score margin, busiest/least-used expert load vs the mean, capacity drops. Reads weights only; changes no state or RNG. `router_diag.py` prints the same stats per `(block, pass)` for a saved checkpoint. |
| `loop`, `loop_prelude`, `loop_recur`, `loop_coda` | `"none"`, `0`, `0`, `0` | `loop="add"` makes a looped transformer: `loop_prelude` blocks run once, the next `loop_recur` blocks run r times with additive re-injection `h = inj_norm(h + e)` before each pass, and the last `loop_coda` blocks run once. Prelude + recur + coda must equal `n_layer`. |
| `loop_r_train`, `loop_bptt`, `loop_r_infer` | `"1,2,3,4"`, `2`, `2` | Training draws r from `loop_r_train` once per optimizer step (same r on every DDP rank, seeded, and the sequence continues exactly after a resume) and backpropagates through the last `loop_bptt` passes only. Every other use (val loss, HellaSwag, `sample.py`, the inference engine) runs `loop_r_infer` passes unless told otherwise. |
| `lawa_interval`, `lawa_k` | `0`, `5` | `lawa_interval > 0` saves an fp32 snapshot of the weights to `out_dir/lawa/` every `lawa_interval` steps once warmup is over, keeping the newest `lawa_k`. See [LAWA](#lawa-latest-weight-averaging). |
| `optimizer`, `muon_lr`, `muon_momentum`, `muon_weight_decay`, `muon_ns_steps` | `"adamw"`, `0.02`, `0.95`, `0.01`, `5` | `optimizer="muon"` uses [Muon](https://kellerjordan.github.io/posts/muon/) (Nesterov momentum + 5-step quintic Newton–Schulz orthogonalisation, splitting fused QKV `c_attn` and fused SwiGLU/MoE gate+up `c_fc` matrices so each projection is orthogonalised separately, with decoupled weight decay `0.01` for long-run stability) on all ≥2-D weights inside transformer blocks and AdamW on embeddings, norms, biases, QK-norm gains, `v_lambda`, and MoE routers. Both optimizer states are saved in `ckpt.pt`. |
| `lr_schedule`, `wsd_decay_frac`, `wsd_decay_start`, `max_iters`, `save_stable_ckpt`, `stop_at_step` | `"cosine"`, `0.2`, `0`, `0`, `True`, `0` | `lr_schedule="wsd"` runs linear warmup → constant `learning_rate` → linear decay to `min_lr` over the last `wsd_decay_frac` of steps (or starting at `wsd_decay_start`). `save_stable_ckpt=True` automatically snapshots `ckpt_stable_<step>.pt` right at the decay start (never overwritten). `stop_at_step > 0` pauses cleanly without touching `total_iters` or the LR schedule; `max_iters > 0` stops training and sets the schedule horizon. The current phase (`warmup` / `stable` / `decay`) is logged in stdout and W&B. |
| `wandb_fresh_run` | `False` | On resume, starts a new W&B run instead of continuing the checkpoint's stored run ID (useful for cooldown branches). |

**Run 5:** `config/train_config.py` is configured for Run 5 over all 20 shards (`train_0000..0019`, 15.0B tokens, 28,610 optimizer steps at 524,288 tokens/step):

```
14L / 1024d, loop="add" 3/8/3, loop_r_train="1,2,3,4", loop_bptt=2, loop_r_infer=2,
moe16x2+1s with block 0 dense: moe_dense_layers=1 (625.11M total, 231.50M active),
qk_norm=True, value_residual=True, capacity_factor=1.25,
moe_balance="aux_loss", moe_router="softmax", moe_aux_loss_coef=0.01, moe_z_loss_coef=0.001,
router_weight_decay=True, router_diag=True,
optimizer="muon", muon_momentum=0.85, muon_lr=0.015, muon_weight_decay=0.01, learning_rate=4e-4,
lr_schedule="wsd", warmup_frac=0.025, min_lr=0.0, lawa_interval=950, lawa_k=5
```

The settings of the two failed launches are kept as comments above the lines that changed (launch 2: `moe_balance="aux_free"`, `moe_router="sigmoid"`, γ 0.01, no aux losses, no dense block, Muon 0.95 / 0.02).

The config's `wsd_decay_start = 22880` was set before the exact step count was known. Pass `--wsd_decay_start=22888` (`int(0.8 × 28,610)`) in every session; `wsd_decay_start` may change on resume.

**Pre-decay stable checkpoint (`ckpt_stable_<step>.pt`):** With `lr_schedule="wsd"` and `save_stable_ckpt=True`, when training reaches the decay start step, `train.py` saves an extra permanent copy `out_dir/ckpt_stable_<step>.pt` (never overwritten on later resumes). This preserves the un-decayed, full-LR trunk checkpoint as the starting point for future continued pretraining.

**Early cooldown / branching a cooldown from a checkpoint:** To branch a short cooldown off a stable-phase checkpoint (e.g. a January deliverable while the main run continues later), copy `ckpt.pt` into a separate `<branch dir>` and resume there with an earlier `wsd_decay_start`, a smaller `max_iters`, a fresh W&B run, and `save_stable_ckpt=False`:

```bash
python -u train.py \
  --init_from=resume \
  --out_dir=<branch dir> \
  --wsd_decay_start=<step> \
  --max_iters=<step + N> \
  --wandb_fresh_run=True \
  --save_stable_ckpt=False
```

The branch linearly decays both AdamW and Muon LRs to `min_lr` over those `N` steps, logs to its own W&B run, saves its final checkpoint, and leaves the main run's directory and W&B run untouched.

#### LAWA (latest weight averaging)

LAWA averages the last few checkpoints of a run, which smooths out the noise of the final optimizer steps. In the Run 6 ablation it beat EMA before the LR decay, but after a WSD decay the raw weights were as good or better, so Run 5 keeps both and decides at the end:

```
python lawa.py --out_dir <out_dir>            # val loss of the newest snapshot vs the average of the newest 5
python lawa.py --out_dir <out_dir> --write    # also write <out_dir>/lawa.pt (best.pt format: sample.py, hellaswag.py)
```

Only the parameters are averaged; buffers such as `expert_bias` come from the newest snapshot. Both models are scored on the same val batches (`--k`, `--eval_iters` and `--batch_size` can be changed).

#### Splitting a run across sessions or months

To pause a long WSD run cleanly when compute units run out and resume it later on the remaining tokens of the same epoch:

- **Pin `wsd_decay_start` and keep `max_iters = 0`.** Never use `max_iters` as a pause—`max_iters` changes `total_iters`, which shifts `warmup_iters` and the automatic WSD decay start.
- **Use `stop_at_step` for each session's stop point.** `stop_at_step` evaluates, saves `ckpt.pt`, and exits without touching `total_iters` or the LR schedule:
  ```bash
  python -u train.py --init_from=resume --stop_at_step=13700
  ```
- **Resume the next session with `stop_at_step = 0`** (or a later step) and `init_from = "resume"`.
- **Keep everything else identical between sessions:** do not change the code, data shards, `seed`, or batch sizes (`batch_size`, `total_batch_size`, `block_size`).
- **Back up `ckpt.pt` before a long gap**, e.g. copy `ckpt.pt` to `ckpt_step13700_backup.pt` in Drive so a bad restart cannot overwrite your progress.
- **Expect higher val loss while paused in the stable phase:** a checkpoint paused before WSD cooldown has not decayed its LR yet, so its val loss will look worse than the final cooled-down model's will.

#### Continuing beyond 15B *(not implemented yet)*

To extend pretraining past the 15B Run 5 epoch on new shards, start from the preserved pre-decay trunk `ckpt_stable_<step>.pt` (not the post-cooldown `ckpt.pt`) using a future `init_from="continue"` mode on the new shards at the same constant peak LR (no re-warmup), then run a fresh cooldown at the new end of training.

### Resume after a crash

Set `init_from = "resume"` and run `train.py` again. Training continues from the step of the last checkpoint, with the same LR schedule, optimizer state, data order and W&B run. The already-trained batches of the current epoch are skipped, which takes a few minutes of silence after the "skipping" line.

The config is first compared with the one saved in the checkpoint. Any difference in architecture (including every `loop_*` setting and `moe_router`), data, batch sizes, optimizer or LR schedule stops the resume with a list of every mismatch. These settings may change: `out_dir`, `data_dir`, `log_interval`, `eval_interval`, `eval_iters`, `eval_only`, `wandb_*`, `wandb_fresh_run`, `max_epochs`, `max_iters`, `wsd_decay_start`, `save_stable_ckpt`, `stop_at_step`, `num_workers`, `backend`, `device`, `dtype`, `compile`, `ckpt_interval`, `train_files`, `lawa_interval`, `lawa_k`, `moe_bias_update_rate`, `moe_bias_center`, `moe_aux_loss_coef`, `router_diag`, `router_diag_seqs`. A looped run also continues the same sequence of r values. The number of GPUs may change too: a single-GPU checkpoint resumes under `torchrun`. Changing `max_epochs` also stretches the cosine schedule.

### Sample and evaluate

```
python sample.py                                  # settings in config/sample_config.py
python hellaswag.py --ckpt out/best.pt            # ~2 min on an A100 for the full 10,042 examples
```

`sample.py` loads `out_dir/best.pt` by default, or OpenAI weights with `init_from = "gpt2"` (needs `transformers`). `generate()` uses a KV cache, so each new token runs attention only for itself. Looped models run `loop_r_infer` passes (2 for Run 5).

For batched serving, `inference/` is a vLLM-style engine: a paged KV cache, continuous batching, chunked prefill, prefix caching and speculative decoding. Its greedy output matches `GPT.generate` token for token (tested, including looped MoE models, where each loop pass gets its own KV slots).

```
python -m inference.benchmark --ckpt <out_dir>/best.pt --num-prompts 16 --max-tokens 64
python -m inference.hellaswag_prefix --ckpt <out_dir>/best.pt --limit 50
```

`EngineConfig.loop_r` overrides the number of passes for a looped model (0: `loop_r_infer`).

#### Engine memory use

The engine holds only the memory it is using at the moment, without changing the outputs. On CPU, every attention path below matches `GPT.forward`, and the generated tokens are the same. The CUDA paths (the slab release and the Triton kernel) have not yet been tested on a GPU.

- **KV cache in slabs.** KV memory is allocated on demand, in slabs of `kv_slab_blocks` blocks (default 32), and a slab is handed back as soon as it is empty. On Linux CPU this uses anonymous mmap and `MADV_DONTNEED`; on CUDA, tensors are allocated as needed and `torch.cuda.empty_cache()` runs when the engine is idle. Attention reads the blocks where they are, with no gather copy. A run of blocks that sit next to each other in one slab goes straight to SDPA. Otherwise an online-softmax pass (as in FlashDecoding) works across the runs. Batched decode on CUDA uses a Triton kernel when `triton` is installed.
- **Bounded prefix cache.** When a request finishes, its full blocks stay cached in two LRU lists:
  - *protected* holds blocks that have been reused, up to `max_resident_free_blocks` (default 128);
  - *probation* holds blocks never reused, up to `max_probation_blocks` (default `-1`, meaning `max_model_len // block_size`), so a follow-up turn in a chat still hits the cache.

  An evicted block's memory is returned at once, and its hash is kept in a *ghost* list. If the same prefix comes back, its block goes straight to protected.
- **Smaller activations.** The forward pass runs in chunks of 256 tokens, with the MLP and the residual adds done in place. `lm_head` runs only on the rows that are sampled or scored, in vocabulary chunks of 4,096. Prompt log-probs are computed 128 rows at a time. Environment variables change these chunk sizes: `NANOGPT_TOKEN_CHUNK`, `NANOGPT_VOCAB_CHUNK` and `NANOGPT_SCORE_CHUNK`.
- **Weight streaming** (`weight_streaming`). This only applies on Linux CPU, when the weights are memory-mapped from a checkpoint file and never modified (checked in `/proc/self/smaps`). In that case the engine lets the OS drop their pages and read them back from the file when needed:
  - `'idle'` drops them between requests;
  - `'layer'` drops them after every sub-layer;
  - `'auto'` (the default) picks `'idle'` in that setup and `'off'` everywhere else.

  On CUDA, `'layer'` keeps the weights in pinned CPU memory and moves one layer at a time to the GPU. When no requests are left, the engine also calls `malloc_trim` on Linux.

### Notes

- GPUs without bfloat16 (V100, T4) fall back to float32. There is no float16 mode, because it would need a GradScaler.
- HellaSwag data comes from the `Rowan/hellaswag` Hugging Face mirror. The validation file is sorted by source, so `--limit` gives a biased subset; score the full set.
- `model.forward(idx)` without targets returns only the last position's logits; pass targets to score whole sequences.

## Mechanistic interpretability

`interpretability/` dissects the trained checkpoints from embeddings up to full circuits, starting with **Run 3** (`12L × 12H × 768d`, `123.68M` params, `val_loss = 3.0462`) as a dense baseline before comparing against **Run 4** (MoE) and **Run 5** (looped MoE + QK-Norm + Value Residual).

- **Plan:** [`interpretability/roadmap.md`](interpretability/roadmap.md) (Run 3 Levels 0–6 + Run 4 / Run 5 extensions)
- **Findings & figures (Levels 0–2):** [`interpretability/run3_levels0_to_2_findings.md`](interpretability/run3_levels0_to_2_findings.md)

| Level | Scope | Status | Notebook |
|---|---|---|---|
| **Level 0** | Embeddings & unembedding (`wte` / `lm_head`, padded rows `50257..50303`, SVD & effective rank, linear offsets & analogies) | Done (exploratory) | [`interpretability/embeddings.ipynb`](interpretability/embeddings.ipynb) |
| **Level 1** | Block-by-block macro anatomy (residual norms, Logit Lens, frozen-RMS DLA, massive activations at `ch 236`, 24-subblock mean ablations) | Done (exploratory) | [`interpretability/level1_macro_anatomy.ipynb`](interpretability/level1_macro_anatomy.ipynb) |
| **Level 2** | All 144 attention heads (head atlas, sinks & token-0 Value suppression, 32-band RoPE, OV copying eigenvalues, per-head DLA, causal ablations, IOI/induction patching & 1-pass gradient AtP) | Done (exploratory) | [`interpretability/level2_attention_heads.ipynb`](interpretability/level2_attention_heads.ipynb) |
| **Level 3** | SwiGLU MLPs & individual neurons (`12 × 2,048 = 24,576` neurons) | Planned | — |
| **Level 4** | TopK + AuxK Sparse Autoencoders (SAEs) & SwiGLU Transcoders | Planned | — |
| **Level 5** | End-to-end circuit synthesis (path patching, backup heads, Q/K/V-composition) | Planned | — |
| **Level 6** | Statistical validation (~100k-token ablations & Logit Lens with bootstrap CIs, 50–100 prompt factual/IOI suites, mismatched-pair offset null, pos-0-preserving ablations, direct `W_K`/`W_V` weight check on `ch 236`, cited plain-prose rewrite) | Planned | — |

*Note: Levels 0–2 results currently come from small-sample CPU runs (`512–2,048` val tokens and single factual/IOI probes); Level 6 covers large-scale validation with confidence intervals.*

## Credits

- **Andrej Karpathy:** [nanoGPT](https://github.com/karpathy/nanoGPT) and [build-nanogpt](https://github.com/karpathy/build-nanogpt), the base for the model, training loop and GPT-2 124M setup; [llm.c](https://github.com/karpathy/llm.c) for the HellaSwag `acc_norm` convention.
- **Data:** [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (Hugging Face); [HellaSwag](https://arxiv.org/abs/1905.07830) (Zellers et al., 2019), via the `Rowan/hellaswag` mirror.
- **Architecture:** GPT-2 (Radford et al., 2019); LLaMA-style blocks from [LLaMA](https://arxiv.org/abs/2302.13971) (Touvron et al., 2023): [RMSNorm](https://arxiv.org/abs/1910.07467) (Zhang & Sennrich, 2019), [SwiGLU](https://arxiv.org/abs/2002.05202) (Shazeer, 2020), [RoPE](https://arxiv.org/abs/2104.09864) (Su et al., 2021).
- **Training setup:** hyperparameters from [GPT-3](https://arxiv.org/abs/2005.14165) (Brown et al., 2020); token budget from [Chinchilla](https://arxiv.org/abs/2203.15556) (Hoffmann et al., 2022).
- **Data repetition:** [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264) (Muennighoff et al., 2023).
- **Run 5 architecture and training:** QK-Norm ([Henry et al., 2020](https://arxiv.org/abs/2010.04245)); [Value Residual Learning](https://arxiv.org/abs/2410.17897) (Zhou et al., 2024); shared experts and a dense first block from [DeepSeek-V3](https://arxiv.org/abs/2412.19437) (DeepSeek-AI, 2024), whose auxiliary-loss-free balancing ([Wang et al., 2024](https://arxiv.org/abs/2408.15664)) and sigmoid routing the failed launches used; [Muon](https://kellerjordan.github.io/posts/muon/) (Keller Jordan, 2024); GGN-Muon's Kronecker-factored curvature from [K-FAC](https://arxiv.org/abs/1503.05671) (Martens & Grosse, 2015) and [Shampoo](https://arxiv.org/abs/1802.09568) (Gupta et al., 2018); WSD schedule ([MiniCPM](https://arxiv.org/abs/2404.06395), Hu et al., 2024); looped / recurrent-depth transformers ([Geiping et al., 2025](https://arxiv.org/abs/2502.05171)); [LAWA](https://arxiv.org/abs/2209.14981) (Kaddour, 2022).
- **Mixture of experts:** top-k routing from [Outrageously Large Neural Networks](https://arxiv.org/abs/1701.06538) (Shazeer et al., 2017); load-balancing loss and capacity factor from [Switch Transformers](https://arxiv.org/abs/2101.03961) (Fedus et al., 2021); router z-loss from [ST-MoE](https://arxiv.org/abs/2202.08906) (Zoph et al., 2022); 8 SwiGLU experts with top-2 routing as in [Mixtral](https://arxiv.org/abs/2401.04088) (Jiang et al., 2024).
