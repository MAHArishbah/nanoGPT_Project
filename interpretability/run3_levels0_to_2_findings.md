# Mechanistic Interpretability Report — Run 3 (Levels 0, 1 & 2)

> **Project:** `nanoGPT_Project`  
> **Target Model (Run 3):** `12L × 12H × 768d` (`123.68M` params), `RMSNorm`, `SwiGLU` (`d_ff = 2048`), `RoPE`, `bias = True`, weight-tied `wte`/`lm_head` (`vocab_size = 50,304`: `50,257` real GPT-2 BPE tokens + `47` padding rows).  
> **Checkpoint:** `out/Modern arch 1ep 7b/best.pt` (`wandb_run_name = 12L-768d-rmsnorm-swiglu-rope-1ep-7.4B`, `iter = 14,100` ≈ `7.39B` FineWeb-Edu tokens, `val_loss = 3.0462`).  
> **Source Notebooks:** [`embeddings.ipynb`](embeddings.ipynb) (Level 0) · [`level1_macro_anatomy.ipynb`](level1_macro_anatomy.ipynb) (Level 1) · [`level2_attention_heads.ipynb`](level2_attention_heads.ipynb) (Level 2)

---

## Table of Contents

1. [Executive Summary — Unified Mechanistic Picture of Run 3](#1-executive-summary--unified-mechanistic-picture-of-run-3)
2. [Level 0 — Embeddings & Unembedding (`wte` / `lm_head`)](#2-level-0--embeddings--unembedding-wte--lm_head)
   - [0.1 Bus Interfaces, Weight Tying & `ln_f` Scaling](#01-bus-interfaces-weight-tying--ln_f-scaling)
   - [0.2 Embedding Norms, Ghost-Token Collapse & Automatic Glitch-Token Discovery](#02-embedding-norms-ghost-token-collapse--automatic-glitch-token-discovery)
   - [0.3 Anisotropy, SVD Spectrum & Effective Rank](#03-anisotropy-svd-spectrum--effective-rank)
   - [0.4 Semantic & Morphological Geometry (Testing the LRH & 2D Maps)](#04-semantic--morphological-geometry-testing-the-lrh--2d-maps)
3. [Level 1 — Block-by-Block Macro Anatomy (`Layers 0 → 11`)](#3-level-1--block-by-block-macro-anatomy-layers-0--11)
   - [1.1 Forward-Pass Hook Verification & Exact 25-Term Bus Identity](#11-forward-pass-hook-verification--exact-25-term-bus-identity)
   - [1.2 Residual Stream Dynamics, `c_proj` Growth & 3 Macro Phases](#12-residual-stream-dynamics-c_proj-growth--3-macro-phases)
   - [1.3 Logit Lens & Frozen-RMS Exact Direct Logit Attribution](#13-logit-lens--frozen-rms-exact-direct-logit-attribution)
   - [1.4 Massive Activations & Attention-Sink Hardware (`Channel 236`)](#14-massive-activations--attention-sink-hardware-channel-236)
   - [1.5 24-Subblock Causal Mean-Ablation Curve (`12 Attn + 12 MLP`)](#15-24-subblock-causal-mean-ablation-curve-12-attn--12-mlp)
4. [Level 2 — Every Attention Head (`12 × 12 = 144` Heads)](#4-level-2--every-attention-head-12--12--144-heads)
   - [2.1 Exact 144-Head Extractor Calibration & `c_proj.bias`](#21-exact-144-head-extractor-calibration--c_projbias)
   - [2.2 Complete `12 × 12` Head Atlas & Live Attention Pattern Maps](#22-complete-12--12-head-atlas--live-attention-pattern-maps)
   - [2.3 Token-0 Value-Norm Suppression & 32-Band RoPE Frequency Fingerprints](#23-token-0-value-norm-suppression--32-band-rope-frequency-fingerprints)
   - [2.4 OV Copying Eigenvalues & Cracking `A10`'s `" Tokyo"` Circuit](#24-ov-copying-eigenvalues--cracking-a10s--tokyo-circuit)
   - [2.5 `12 × 12` Causal Head Mean-Ablation & Redundancy](#25-12--12-causal-head-mean-ablation--redundancy)
   - [2.6 Activation Patching vs. 1-Backward-Pass Gradient AtP (IOI & Induction)](#26-activation-patching-vs-1-backward-pass-gradient-atp-ioi--induction)
5. [Master Scorecard, Cross-Run Baselines (Run 4 & Run 5) & Next Up (Level 3)](#5-master-scorecard-cross-run-baselines-run-4--run-5--next-up-level-3)

---

## 1. Executive Summary — Unified Mechanistic Picture of Run 3

Across Levels 0–2, we mapped Run 3 from raw token embeddings (`50,304 × 768`), through all 12 Pre-Norm residual blocks (`24` subblocks), down to every single one of its `144` individual attention heads. Rather than isolated quirks, **seven interlocking mechanisms** emerged as one coherent machine:

| # | Mechanistic Discovery | Key Quantitative Evidence | Health Verdict |
|---|---|---|---|
| **1** | **Full-Rank Embeddings + Virtual Bias Wire** | `W_pad` (47 ghost rows) collapsed onto $-\bar{h}$ (`cos = 0.957`, `norm = 1.175`); centering drops random-pair cosine `+0.184 → -0.0002`, revealing `erank = 742.7/768`, `PR = 298.5/768`, `619` dims for 90% var, **7/7 classic analogies at Rank #1**. | **Very Healthy** (no collapse; ~300 unseen BPE glitch tokens isolated cleanly) |
| **2** | **`MLP_0` Extended Re-Embedding Bottleneck** | `wte` self-predicts at `100%` (`CE = 60.7`) due to weight tying; `MLP_0` blasts `7.55×` input norm orthogonally (`cos = +0.065`) to launch internal working space. Mean-ablating `MLP_0` alone costs **`+5.4170` nats** (`PPL 35 → 7,813`). | **Normal & Crucial** (causally proves why Run 5 uses `moe_dense_layers = 1`) |
| **3** | **Self-Cleaning Massive-Activation Sink Hardware** | 4 channels (`ch 236 = +311.9 [51%]`, `244`, `761`, `117`) carry `86.8%` of `pos=0` energy (up to `813×` median). Written purely by **`MLP_2/3/4`** (`+42, +45, +216`), held flat across `L5–L9`, and **surgically erased by `MLP_11` (`-282.8`)** on `pos=0`, `<|endoftext|>`, and `'.'`. | **Textbook Pre-Norm/RoPE Behavior** |
| **4** | **Unified Induction + Sink + Value-Suppression Circuit** | Top-4 Sink heads (`0.48–0.61`) = Top-4 Induction heads (`L5H0, L5H11, L6H10, L8H9`, `0.46–0.87`), composed on top of `L4H8` (Prev-Token `0.71`) & `L4H1/L4H9` (Duplicate `0.62/0.51`). Random-repeat PPL drops **`526,912 → 2.74`**. Sink heads crush `||v_0 W_O||` to **`6–10%`** (`r = -0.77`) as a silent no-op parking brake. | **Excellent** (watchpoint: heavy reliance on 1 primary Prev-Token head `L4H8`) |
| **5** | **Clean 32-Band RoPE & 4-Band OV Depth Structure** | Induction heads run **`94%+` slow RoPE** (distance-invariant); `L4H8` runs `48.8%` fast RoPE (`18%` in Pair 0). In OV eigenvalues: `L1–L2` are `96%` **Anti-Copiers**, `L3–L9` mixed, `L10–L11` `100%` **Pure Copiers** (`+0.95..+0.999`). | **Very Healthy** |
| **6** | **Factual Recall + Cross-Task Anti-Copying Suppression** | On `"capital of France is Paris, ... Japan is"`, **one single head `L10H07`** (`OV=+0.97`, attends `98.1%` to `' Japan'`) writes **`+4.971`** (95% of `A10`). Meanwhile anti-copier **`L08H00`** (`OV=-0.59`) suppresses `' Paris'` (`+1.065`) in Factual Recall **AND** solves **`69.1%`** of IOI alongside **`L09H04`** (`OV=-0.99`, `+38.0%`). | **Remarkably Clean** (reuses general suppressor heads across tasks) |
| **7** | **Exact Linear Gradient Attribution & Healthy Grad Flow** | 1-backward-pass Gradient Attribution Patching matches 144-forward-pass Exact IOI Patching at **`r = +0.9948`**. Backward gradient norm `||∂m/∂y||` flows smoothly `L11 (0.59) → L1 (1.70) → L0 (6.59)` with **zero vanishing gradients**. | **Excellent** (unlocks fast Level 3–5 neuron & edge attribution) |

---

## 2. Level 0 — Embeddings & Unembedding (`wte` / `lm_head`)

*Notebook: [`interpretability/embeddings.ipynb`](embeddings.ipynb)*

### Theory Foundation
- **Residual Stream as a Shared Communication Bus:** Every Pre-Norm block reads a normalized copy and adds its update onto the same `768`-D vector: $x_{12} = x_0 + \sum_{l=0}^{11} a_l + \sum_{l=0}^{11} m_l$. `wte` is the write-in interface ($x_0 = W_E[\text{tok}]$) and `lm_head` is the read-out interface ($\text{logits} = \text{ln\_f}(x_{12}) W_U^\top$).
- **Linear Representation Hypothesis (LRH):** Concepts, grammar, and facts are encoded as linear directions in $\mathbb{R}^{768}$ that compose via vector addition and read out via dot products.
- **Weight Tying (`wte.weight = lm_head.weight`):** One `(50304, 768)` matrix serves both input representation and next-token prediction — creating geometric tension because a token almost never predicts itself next.
- **Padded Vocab Rows (`50257..50303`):** GPT-2 BPE has `50,257` real tokens (`0..50256`, with `<|endoftext|>` at `50256`). Rows `50257..50303` (`47` ghost rows) pad `vocab_size` to a multiple of `64` (`50304`) for GPU Tensor Core efficiency. They never appear as inputs, yet receive negative softmax gradient pressure $\frac{\partial \mathcal{L}}{\partial w_k} = p_k h$ (where $h = \text{ln\_f}(x_{12})$) on every training step.

---

### 0.1 Bus Interfaces, Weight Tying & `ln_f` Scaling

| Tensor / Property | Value | Interpretation |
|---|---|---|
| `W_E` shape / dtype / tied? | `(50304, 768)` / `float32` / `True` (`data_ptr()` match) | Exact tied embedding/unembedding matrix |
| Real vs. Padded rows | `50,257` real (`0..50256`) \| `47` padded (`50257..50303`) | `<\|endoftext\|>` is real ID `50256` |
| `W_real` element stats | `mean=+0.000114`, `std=0.038733`, `min=-0.3107`, `max=+0.3285` | Grew ~1.9× from init $\mathcal{N}(0, 0.02^2)$ |
| `W_pad` element stats | `mean=+0.000532`, `std=0.042382`, `min=-0.3025`, `max=+0.2651` | **Larger std than real tokens!** |
| `ln_f.weight` ($\gamma_f$) | `mean=+2.1692`, `std=0.1376`, `min=+1.4845`, `max=+2.4366` | Doubled from `1.0` init; smooth uniform gain |

- **Why `W_pad` grew larger than `W_real` despite `weight_decay = 0.1`:** Because `lm_head` has `bias=False`, shrinking $w_k \to 0$ gives $\text{logit}_k = 0$, which would *beat* thousands of unlikely real tokens with negative logits (`-5` to `-12`) and steal probability mass. Cross-entropy therefore pushes all 47 ghost rows strongly along $-\bar{h}$, overpowering weight decay.
- **Why `ln_f.weight` more than doubled (`1.0 → 2.17`):** In `configure_optimizers`, 2D `W_U` receives `weight_decay = 0.1` while 1D `ln_f.weight` receives `0.0`. AdamW offloads a ~2.17× global logit sharpness (inverse temperature) onto decay-free `ln_f.weight`. Its tight spread (`std/mean ≈ 6%`) confirms uniform channel scaling with no collapsed/exploded channels.

---

### 0.2 Embedding Norms, Ghost-Token Collapse & Automatic Glitch-Token Discovery

![Level 0 Fig 1: Embedding L2 Norm Distribution & Ghost-Token Direction Alignment](figures/level0_fig1_norms_pad.png)

| Metric | Value | Notes |
|---|---|---|
| Expected init L2 norm ($0.02\sqrt{768}$) | `0.5543` | Tight Gaussian shell at step 0 (`±0.014`) |
| `W_real` L2 norm | `mean=1.0660`, `std=0.1262`, `min=0.6758`, `median=1.0520`, `max=1.6741` | Healthy, compact ~2× growth from init |
| `W_pad` L2 norm (`47` ghost rows) | `mean=1.1746`, `std=0.0052`, `min=1.1650`, `max=1.1877` | Razor-thin spike (red bar, left plot) |
| EOS (`50256`) L2 norm | `1.0571` | Completely normal real token |
| `W_pad` off-diagonal pairwise cosine | `mean=0.957335`, `min=0.950003`, `max=0.964319` | 47 random vectors collapsed onto 1 direction ($-\bar{h}$) |
| Real tokens `cos(w_i, pad_dir)` | `mean=+0.4018`, `std=0.1590`, `min=-0.6895`, `max=+0.9813` | 99% of vocab leans into the $-\bar{h}$ frequency cone |

| Category | Representative Tokens (ID, Norm / Cosine) | Mechanistic Explanation |
|---|---|---|
| **Smallest Norms (`0.68–0.69`)** | `' 170'` (0.676), `' 34'` (0.681), `' 33'` (0.682), `' 47'` (0.686), `' 250'` (0.687), `' 57'` (0.688), `' 42'` (0.694) | Multi-digit numbers appear in high-entropy interchangeable contexts; smaller norms prevent overconfident wrong logits. |
| **Largest Norms (`1.48–1.67`)** | `'selves'` (1.674), `'lessly'` (1.552), `'ingly'` (1.549), `'liest'` (1.516), `'lihood'` (1.512), `'ably'` (1.505), `'ly'` (1.499), `'s'` (1.490) | No-space word-continuation suffixes are near-deterministic (`"them" → "selves"`), requiring large `||w_i||` for sharp positive/negative logit swings. |
| **Most Aligned with `W_pad` (`cos ≈ +0.98`, `norm ≈ 1.17`)** | `'}{'` (+0.981), `' attRot'` (+0.981), `'\x1c'` (+0.980), `b'\xf2'` (+0.980), `'覚醒'` (+0.980), `' externalToEVAOnly'` (+0.980), `'SpaceEngineers'` (+0.980), `' petertodd'` (+0.980) | **Automatic discovery of ~300+ unseen/glitch BPE tokens** absent from FineWeb-Edu (distinct spike at `+0.98` in right plot & shoulder at `1.17` in left plot!). |
| **Most Opposite to `W_pad` (aligned with $+\bar{h}$)** | `','` (-0.690), `' in'` (-0.650), `' and'` (-0.646), `'.'` (-0.645), `' ('` (-0.636), `'\n'` (-0.589), `'-'` (-0.582), `' the'` (-0.569), `' a'` (-0.561), `' to'` (-0.553) | Ultra-high-frequency English tokens aligned with $+\bar{h}$ to get positive default prior logits. |

- **The "Virtual Bias Wire" Mechanism:** Because `lm_head` has no bias vector $b$, Run 3 sacrifices 1 of its 768 dimensions ($\bar{h}$) so that $\text{logit}_i = (\bar{h} + \Delta h_{\text{ctx}}) \cdot w_i = \underbrace{\bar{h}\cdot w_i}_{\text{virtual bias } b_i} + \Delta h_{\text{ctx}}\cdot w_i$. Common tokens align with $+\bar{h}$, while 99% of rare tokens lean into a cone toward $-\bar{h}$ (`pad_dir`, `mean cos = +0.4018`) to stay negative by default.

---

### 0.3 Anisotropy, SVD Spectrum & Effective Rank

![Level 0 Fig 2: SVD Spectrum, Cumulative Variance Explained & Random-Pair Cosine Similarity](figures/level0_fig2_svd_anisotropy.png)

| Anisotropy Metric | Value | Interpretation |
|---|---|---|
| `cos(W_mean, pad_dir)` | `+0.936714` | Mean embedding vector points directly along the ghost-token virtual bias wire |
| `||W_mean||_2` vs. mean token norm | `0.4637` vs `1.0660` (`43.5%`) | ~100× larger than random zero-mean expectation (`0.0048`) |
| Random-pair cosine (**RAW**, 20k pairs) | `mean=+0.1843`, `std=0.1099` | Matches theoretical cone shift $(0.4637/1.0660)^2 \approx 0.189$ |
| Random-pair cosine (**CENTERED**) | `mean=-0.0002`, `std=0.0582` | **Anisotropy vanishes completely** (`std` matches $1/\sqrt{\text{PR}} = 1/\sqrt{298.5} = 0.0579$!) |

| Matrix (`50257 × 768`) | $\sigma_1$ | $\sigma_2$ | $\sigma_{768}$ | Entropy Rank (`erank`) | Participation Ratio (`PR`) | Dims for 50% / 90% / 95% Var |
|---|---:|---:|---:|---:|---:|---|
| **Raw `W_real`** | `112.97` | `18.94` | `2.34` | `723.2 / 768` | `20.2 / 768` | `149 / 591 / 671` |
| **Centered (`W_real - W_mean`)** | `44.75` | `18.84` | `2.33` | **`742.7 / 768`** | **`298.5 / 768`** | **`227 / 619 / 687`** |
| **Matched Random Gaussian** | `8.78` | `8.78` | `6.88` | `766.5 / 768` | `756.5 / 768` | `344 / 674 / 720` |

- **Top Singular Vector Alignments:** `|cos(raw V_1, mean_dir)| = 0.999660` (raw $\sigma_1 = 112.97$ alone holds ~22% energy and is purely the mean shift); `|cos(cen V_1, pad_dir)| = 0.946502` (even after centering, the 6-order-of-magnitude Zipf unigram frequency *spread* remains `PC1` at `4.25%` variance!).
- **Top 3 Centered Principal Components:**
  - **`PC1` (`4.25%` var):** Rare/glitch (`' Mourinho'`, `' Javascript'`, `'InstoreAndOnline'`, `' srfAttach'`, `'\x1d'`) vs. ultra-frequent (`','`, `' and'`, `'-'`, `' ('`, `'.'`, `'\n'`, `' in'`, `' the'`).
  - **`PC2` (`0.75%` var):** Pop-culture/consumer web (`' Craigslist'`, `' Adidas'`, `' Airbnb'`, `' Joker'`, `' Eminem'`) vs. technical/code (`'CVE'`, `'inline'`, `'Tokens'`, `'JSON'`).
  - **`PC3` (`0.53%` var):** Informal/forum slang (`'Spoiler'`, `'Untitled'`, `'Fuck'`, `'Screenshot'`, `'Nintendo'`) vs. short 1–2 char subwords (`'A'`, `'m'`, `'d'`, `'us'`, `'in'`).
- **Verdict — Good or Bad?** **Very healthy.** Zero dead dimensions (`s768 = 2.33`), `erank = 96.7%` of full rank, and `619/768` dims needed for 90% variance confirm rich, non-collapsed 768-D representation.

---

### 0.4 Semantic & Morphological Geometry (Testing the LRH & 2D Maps)

![Level 0 Fig 3: Linear Representation Hypothesis Consistency Bar Chart](figures/level0_fig3_linear_offsets.png)

![Level 0 Fig 4: Real 2D PCA Semantic Maps of Run 3 wte Embeddings](figures/level0_fig4_semantic_map_2d.png)

- **Selected Centered Nearest Neighbors:**
  - **`' Paris'`:** `'Paris'` (0.59), `' London'` (0.50), `' French'` (0.48), `' France'` (0.46), `' Berlin'` (0.43), `' Montreal'` (0.41), `' Vienna'` (0.39).
  - **`' 42'`:** **`' 43'` (0.84), `' 41'` (0.83), `' 44'` (0.80)**, `' 52'` (0.78), `' 46'` (0.77) — approximate number line directly inside `wte`!
  - **`' gravity'`:** `' Gravity'` (0.66), `' gravitational'` (0.41), `'gravity'` (0.41), `' grav'` (0.31), `'ravity'` (0.27), `' friction'` (0.26), `' weight'` (0.25).
  - **`' DNA'`:** `'DNA'` (0.54), `' genetic'` (0.54), `' RNA'` (0.48), `' genome'` (0.44), `' gene'` (0.44), `' genes'` (0.43).
  - **`' def'`:** `' Def'` (0.47), `' st'` (0.45), `' un'` (0.41), `' inf'` (0.41), `' de'` (0.41) — **corpus fingerprint:** FineWeb-Edu has little Python, so `' def'` clusters with English prefixes rather than `' return'`/`' class'`.
  - **`' petertodd'`:** `' guiName'` (0.92), `'}{'` (0.92), `'channelAvailability'` (0.92), `'\x19'` (0.92), `'龍契士'` (0.91) — unseen glitch tokens form a tight `0.92` trash-bin cluster even after centering.

- **Linear Direction Consistency (`random baseline = 0.000 ± 0.058`):**

| Transformation (`n = 6` pairs each) | Mean Pairwise Cosine | Min / Max | Signal Strength |
|---|---:|---|---:|
| Past tense (`' wed' - ' w'`) | **`+0.392`** | `+0.337 / +0.461` | `6.8σ` |
| Country $\to$ Capital | **`+0.344`** | `+0.218 / +0.468` | `5.9σ` |
| Plural (`' ws' - ' w'`) | **`+0.327`** | `+0.216 / +0.576` | `5.6σ` |
| Leading space (`' w' - 'w'`) | **`+0.267`** | `+0.198 / +0.366` | `4.6σ` |
| Capitalization (`' W' - ' w'`) | **`+0.196`** | `+0.077 / +0.431` | `3.4σ` |

- **7 / 7 Classic Linear Vector Analogies Hit Rank #1 in Static Layer-0 `wte`:**
  1. `' king' - ' man' + ' woman'` $\to$ **`' queen'` (0.52)** (`' princess'` 0.38, `' kings'` 0.36)
  2. `' Paris' - ' France' + ' Japan'` $\to$ **`' Tokyo'` (0.49)** (`' Japanese'` 0.48)
  3. `' Paris' - ' France' + ' Germany'` $\to$ **`' Berlin'` (0.50)** (`' German'` 0.48)
  4. `' bigger' - ' big' + ' small'` $\to$ **`' smaller'` (0.74)** (`' larger'` 0.71)
  5. `' walked' - ' walk' + ' play'` $\to$ **`' played'` (0.61)** (`' plays'` 0.58)
  6. `' dogs' - ' dog' + ' cat'` $\to$ **`' cats'` (0.72)** (`' Cat'` 0.58)
  7. `' Water' - ' water' + ' time'` $\to$ **`' Time'` (0.79)** (`'Time'` 0.57)
- **2D Real PCA Maps (Fig 4):** Unsupervised 2D PCA (`30.9%` local var) cleanly separates `FRUIT`, `ROYALTY`, `PEOPLE`, and `CITIES` with dead-parallel `man → woman` and `king → queen` arrows (`768-D cos = +0.38`). Right panel (`34.5%` var) cleanly separates `COUNTRIES` (left) from `CAPITALS` (right) with 6 parallel rightward arrows — and even separates Europe (top/middle) from `Japan → Tokyo` (bottom)!

---

## 3. Level 1 — Block-by-Block Macro Anatomy (`Layers 0 → 11`)

*Notebook: [`interpretability/level1_macro_anatomy.ipynb`](level1_macro_anatomy.ipynb)*

### 1.1 Forward-Pass Hook Verification & Exact 25-Term Bus Identity
- Evaluated on `B = 8 × T = 256` (`2,048` real FineWeb-Edu validation tokens from `data/fineweb_small/val.bin`, `batch CE loss = 3.4963`, `PPL = 32.99`; higher than `3.0462` due to shorter 256-token context vs 1024).
- **Exact Bus Identity Verified:** $x_{12} = x_0 + \sum_{l=0}^{11} a_l + \sum_{l=0}^{11} m_l$ matched `resid_post[11]` with **`max error = 4.39e-05`** across all `(8, 256, 768)` activations.

---

### 1.2 Residual Stream Dynamics, `c_proj` Growth & 3 Macro Phases

![Level 1 Fig 1: Residual Stream Norms, Update Ratios/Cosine Alignment & 13x13 Similarity Heatmap](figures/level1_fig1_residual_dynamics.png)

- **`c_proj` Trained Weight Growth vs. Init (`0.02 / sqrt(24) = 0.00408`):**
  - `attn.c_proj.weight` std: `min=0.0104`, `mean=0.0292`, `max=0.0444` (**`7.2×` init**)
  - `mlp.c_proj.weight` std: `min=0.0277`, `mean=0.0304`, `max=0.0327` (**`7.4×` init**)

| Layer | `resid` (`pos≥1`) | `resid` (`pos=0`) | `attn` (`pos≥1`) | `mlp` (`pos≥1`) | `||a||/||x||` | `||m||/||x||` | `cos(a, x)` | `cos(m, x)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`wte`** | `1.05` | `1.06` | — | — | — | — | — | — |
| **`L00`** | `8.97` | `9.80` | `0.60` | **`8.79`** | `0.579` | **`7.548`** | `+0.019` | `+0.065` |
| **`L01`** | `12.08` | `20.74` | `1.93` | `4.11` | `0.251` | `0.460` | `+0.254` | **`+0.463`** |
| **`L02`** | `17.51` | `71.60` | `2.54` | `6.51` | `0.226` | `0.492` | `+0.259` | **`+0.517`** |
| **`L03`** | `21.83` | `130.46` | `4.92` | `6.43` | `0.320` | `0.356` | `+0.124` | `+0.302` |
| **`L04`** | `25.94` | **`433.08`** | `6.49` | `7.76` | `0.329` | `0.315` | `+0.092` | `+0.049` |
| **`L05`** | `30.58` | **`437.68`** | `5.92` | `9.58` | `0.269` | `0.393` | `+0.090` | `+0.167` |
| **`L06`** | `36.70` | **`439.93`** | `7.60` | `11.90` | `0.275` | `0.393` | `+0.158` | `+0.134` |
| **`L07`** | `44.41` | **`442.44`** | `9.92` | `14.16` | `0.299` | `0.382` | `+0.212` | `+0.119` |
| **`L08`** | `56.25` | **`441.84`** | `13.15` | `19.04` | `0.320` | `0.406` | `+0.275` | `+0.147` |
| **`L09`** | `68.19` | **`434.73`** | `13.34` | `24.14` | `0.249` | `0.414` | `+0.221` | `+0.104` |
| **`L10`** | `95.31` | **`402.38`** | `28.98` | `39.92` | `0.439` | `0.484` | `+0.375` | `+0.052` |
| **`L11`** | **`138.85`** | **`76.84`** | `43.18` | **`70.23`** | `0.461` | **`0.587`** | `+0.362` | `+0.034` |

- **Key Takeaways:**
  1. **132× Exponential Growth on Normal Tokens (`1.05 → 138.85`):** Smooth Pre-Norm accumulation across `L0..L11`.
  2. **Three Macro Phases in `13 × 13` Heatmap:** (a) **`wte → L0` Re-Embedding** (`wte` row/col pitch black `cos < 0.15`; `MLP_0` fires `7.55×` input norm orthogonally to break weight tying); (b) **`L0 → L9` Smooth Iterative Refinement** (bright diagonal `cos ≈ 0.90–0.96`, steady 25–41% updates); (c) **`L10 → L11` Readout Surge** (`MLP_11` writes `70.2` at `cos = +0.034`, rotating internal representations back into tied `W_U` vocabulary space).
  3. **Massive Activations Caught on `pos = 0`:** Rockets `9.8 → 433.1` (`L4`, 17× normal), plateaus at `~435–442` across `L4–L9`, and **actively self-erases in `L11` (`402.4 → 76.8`)** right before `ln_f`.

---

### 1.3 Logit Lens & Frozen-RMS Exact Direct Logit Attribution

![Level 1 Fig 2: Logit Lens Val Loss/Entropy, Frozen-RMS DLA & Token-by-Layer Heatmap](figures/level1_fig2_logit_lens.png)

| Layer | Val Batch CE Loss | Perplexity | Entropy (nats) | Prompt Final Token (`' is'`) Top Predictions |
|---|---:|---:|---:|---|
| **`wte`** | `60.727` | `4.85e8` | `0.000` | `' is'` (`100.0%`) — *pure weight-tying self-echo!* |
| **`L0`** | `10.698` | `44,261.0` | `3.774` | `' usually'` (7.4%), `' not'` (5.3%), `' still'` (3.2%) |
| **`L1`** | `8.914` | `7,434.2` | `5.139` | — |
| **`L2`** | `7.916` | `2,740.8` | `5.528` | — |
| **`L3`** | `7.457` | `1,732.3` | `5.406` | `' not'` (12.9%), `' also'` (4.7%), `' now'` (4.7%) |
| **`L6`** | `6.479` | `651.5` | `4.103` | `' not'` (25.0%), `' also'` (19.5%), `' one'` (5.6%) |
| **`L8`** | `5.650` | `284.2` | `2.857` | `' the'` (19.0%), `' also'` (10.3%), `' H'` (8.8%) |
| **`L9`** | `5.218` | `184.6` | `2.266` | `' Washington'` (7.2%), `' San'` (4.9%), `' London'` (4.7%) — *capital category wakes up!* |
| **`L10`** | `4.350` | `77.5` | **`2.166`** | **`' Tokyo'` (78.2%)**, `' Japan'` (5.3%), `' H'` (1.6%) — **`A10` fires `+5.25`!** |
| **`L11`** | **`3.497`** | **`33.0`** | **`3.429`** | **`' Tokyo'` (73.2%)**, `' Osaka'` (2.0%), `' Kyoto'` (1.9%), `' Hiroshima'` (1.0%) |

- **Exact Frozen-RMS Linearity Verified:** Freezing the single final scalar $s = \text{RMS}(x_{12})$ decomposed `logit(' Tokyo') = +14.3333` across all 25 terms (`wte`, `A0..A11`, `M0..M11`) with sum **`+14.3333` (`diff = 1.59e-07`)**.
- **Final-Layer Calibration Paradox (`L10 → L11`):** Validation perplexity halves (`77.5 → 33.0`) while entropy *rises* (`2.17 → 3.43`). `L11` trims overconfident peaks (`' Tokyo' 78% → 73%`) and spreads calibrated mass across semantically valid alternatives (`' Osaka'`, `' Kyoto'`, `' Hiroshima'`, `' Yok'`).
- **Heatmap Insights:** Repeated `' capital'` (col 9) locks onto `' of'` (`94–100%`) at `L5` (5 layers earlier than col 1 — induction!), while col 0 (`'The'`) collapses to `0%` gibberish across `L8–L10` due to the `440`-norm sink beacon until `L11` erases it.

---

### 1.4 Massive Activations & Attention-Sink Hardware (`Channel 236`)

![Level 1 Fig 3: 768 Channels at pos=0, Layer x Position Heatmap & Channel 236 Writer/Eraser Audit](figures/level1_fig3_massive_activations.png)

- **4 Dedicated Channels Out of 768 Hold `86.8%` of `pos=0`'s Entire $L_2^2$ Energy (at `L05`):**

| Channel | Mean at `pos=0` (`L05`) | Std Across 8 Seqs | Share of Total `pos=0` Energy |
|---|---:|---:|---:|
| **`ch 236`** | **`+311.86`** | `33.01` | **`51.0%`** (peaks up to **`812.7×` median** on `'<\|endoftext\|>'`!) |
| **`ch 244`** | **`+165.34`** | `25.20` | **`14.5%`** |
| **`ch 761`** | **`+157.79`** | `7.24` | **`12.9%`** (<5% variance across totally different documents!) |
| **`ch 117`** | **`-126.66`** | `16.45` | **`8.4%`** |
| `ch 668` | `-64.06` | `2.91` | `2.1%` |

- **100% MLP-Driven Write $\to$ Hold $\to$ Self-Erase Lifecycle (`Channel 236` at `pos=0`):**

| Phase | Layer(s) | `attn_out` Write | `mlp_out` Write | Cumulative `resid_post` |
|---|---|---:|---:|---:|
| Pre-ignition | `wte, L00, L01` | `+0.02, +0.47` | `+0.49, +3.22` | `-0.00 → +0.50 → +4.20` |
| **IGNITE** | **`L02, L03, L04`** | `+0.68, -0.44, +0.55` | **`+42.28, +44.95, +216.25`** | `+47.16 → +91.68 → +308.48` |
| **HOLD** | **`L05 → L09`** | `+0.16 .. +0.99` | `+2.68 → -3.56` | **`+311.86 → +317.49 → +314.08`** |
| Taper & **ERASE** | **`L10 → L11`** | `-1.47, -3.87` | `-18.74`, **`-282.84`** | `+293.88 →` **`+7.17`** |

- **Mid-Sequence Delimiter Triggers:** Beyond `pos=0`, `ch 236` also blazes (`318–342`) on mid-sequence **`'<|endoftext|>'`** (`pos 110, 78, 247`) and **periods `'.'`** (`pos 1, 11, 23, 7, 20`) — creating local RoPE-friendly sink parking spots throughout long documents (the 3 bright yellow vertical beams at `pos 0, 17, 43` in Seq 0, all switching on at `L2` and off at `L11`).

---

### 1.5 24-Subblock Causal Mean-Ablation Curve (`12 Attn + 12 MLP`)

![Level 1 Fig 4: 24-Subblock Causal Mean-Ablation Impact & 2x12 Heatmap](figures/level1_fig4_causal_ablation_24.png)

*Clean baseline CE loss (`B=4, T=256, pos>=1`): `3.5464` (`PPL = 34.7`).*

| Layer | `Δloss` (Attn Mean-Ablated) | `Δloss` (MLP Mean-Ablated) | Key Mechanistic Role |
|---|---:|---:|---|
| **`L00`** | `+0.1529` | **`+5.4170`** | **#1 Bottleneck (`MLP_0`):** Extended re-embedding (`PPL 35 → 7,813`!) |
| `L01` | `+0.0336` | `+0.1168` | Broad context / early amplification |
| `L02` | `+0.0277` | `+0.1589` | Starts `ch 236` sink (`+42`) & anti-copying |
| **`L03`** | **`+0.2492`** | `+0.1071` | **#1 Causal Attention Layer** (local/prev-token backbone `L3H3/7/9`) |
| **`L04`** | **`+0.1936`** | `+0.1472` | **#2 Causal Attention Layer** (`L4H8` prev-token, `L4H1/9` dup) + `MLP_4` sink (`+216`) |
| `L05` | `+0.1141` | `+0.1801` | Primary Induction (`L5H0/11`) & Anti-Copying (`L5H9`) |
| `L06–L10` | `+0.0628 .. +0.1255` | `+0.1399 .. +0.1829` | Distributed refinement, backup induction, suppression & factual retrieval |
| **`L11`** | `+0.0327` | **`+0.4779`** | **#2 Bottleneck (`MLP_11`):** Final vocab rotation, calibration & `ch 236` erasure (`-283`) |

- **Direct Architectural Validation for Run 5:** `MLP_0` (`+5.4170` nats, **11× larger** than any other subblock) causally proves why DeepSeek-V3 and Run 5 keep Block 0 dense (`moe_dense_layers = 1`) instead of routing it through sparse MoE experts.

---

## 4. Level 2 — Every Attention Head (`12 × 12 = 144` Heads)

*Notebook: [`interpretability/level2_attention_heads.ipynb`](level2_attention_heads.ipynb)*

### 2.1 Exact 144-Head Extractor Calibration & `c_proj.bias`
- Manual `c_attn` $\to$ `apply_rope` $\to$ causal `softmax(QK^T / sqrt(64))` $\to$ `A @ V` $\to$ $\sum_{h=0}^{11} z_h (W_O^h)^\top + b_O$ matched fused `F.scaled_dot_product_attention` across all 144 heads (`B=4, T=128`, `CE loss = 3.6137`) to **`max error = 1.14e-05`**.
- `c_proj.bias` L2 norms stayed well-behaved across depth: `min=0.396` (`L0`), `mean=0.653`, `max=1.048` (`L11`) — significant fraction of `L0` attention output (`0.40` vs `0.60`), negligible (`2–3%`) at `L10–L11` (`0.85–1.05` vs `29–43`).

---

### 2.2 Complete `12 × 12` Head Atlas & Live Attention Pattern Maps

![Level 2 Fig 1: Complete 5-Panel 12x12 Attention Head Atlas](figures/level2_fig1_head_atlas.png)

![Level 2 Fig 2: Live T x T Attention Pattern Heatmaps for Top Specialist Heads](figures/level2_fig2_live_attention_maps.png)

- **Repeated-Random-Token Induction Test (`[BOS, R40, R40]`, `8` sequences):**
  - 1st-half CE loss (unpredictable random): **`13.1748` (`PPL = 526,912.3`)**
  - 2nd-half CE loss (repeated copy): **`1.0076` (`PPL = 2.74`)** — **12.17-nat drop!**

| Head Category (Average Softmax Weight $\in [0,1]$) | Top-6 Heads Out of 144 | Threshold Count |
|---|---|---|
| **Attention-Sink (`pos 0`)** | **`L05H11` (0.610), `L05H00` (0.566), `L06H10` (0.511), `L08H09` (0.482)**, `L06H09` (0.456), `L09H11` (0.440) | `3/144` (`>0.50`) |
| **Induction (`t - K + 1`)** | **`L05H00` (0.866), `L05H11` (0.771), `L06H10` (0.538), `L08H09` (0.462)**, `L08H08` (0.459), `L08H04` (0.332) | `6/144` (`>0.30`) |
| **Previous-Token (`t - 1`)** | **`L04H08` (0.708)**, `L10H09` (0.352), `L03H03` (0.340), `L07H00` (0.328), `L06H11` (0.321), `L04H04` (0.320) | `6/144` (`>0.30`) |
| **Duplicate-Token (`t - K`)** | **`L04H01` (0.621), `L04H09` (0.509)**, `L02H01` (0.173), `L03H05` (0.126), `L06H09` (0.087), `L08H08` (0.067) | `2/144` (`>0.20`) |
| **Highest Entropy (Bag-of-Words)** | `L00H05` (0.933), `L00H11` (0.922), `L01H01` (0.915), `L00H02` (0.914), `L00H10` (0.897), `L00H06` (0.890) | `L0–L1` wide topic |
| **Lowest Entropy (Sharpest)** | `L05H11` (0.168), `L04H08` (0.254), `L05H00` (0.275), `L08H09` (0.303), `L06H10` (0.309), `L10H01` (0.351) | `L4–L10` pointers |

- **Landmark Finding — Attention-Sink Heads = Idle Induction Heads:** The Top-4 Sink heads and Top-4 Induction heads are **literally the exact same 4 heads (`L05H00`, `L05H11`, `L06H10`, `L08H09`)**. In Fig 2 (`L5H0` green heatmap), rows `0..40` (no earlier match) park ~95% attention on `pos=0` as an off-switch; at row `41`, `pos=0` instantly turns pure white as `L5H0` snaps onto `t - 39` (`0.87`)! This unifies Level 1's `MLP_4` `+216` sink blast, Level 1's `L5` Logit Lens induction jump, and Level 1's `L4` Attention causal peak (`L4H8` prev-token + `L4H1/L4H9` duplicate feeding `L5H0/L5H11`).

---

### 2.3 Token-0 Value-Norm Suppression & 32-Band RoPE Frequency Fingerprints

![Level 2 Fig 3: Value-Norm Suppression Scatter, 12x12 RoPE High-Freq Heatmap & 32-Band Fingerprint](figures/level2_fig3_v0_suppression_rope.png)

- **Value-Norm Suppression Confirmed Across All 144 Heads:**
  - `Pearson r(sink_score, ||v_0|| / ||v_rest||) = -0.7697`
  - `Pearson r(sink_score, ||v_0 W_O|| / ||v_rest W_O||) = -0.6927`
  - Global median `||v_0 W_O|| / ||v_rest W_O|| = 0.277` (`min = 0.064`, `max = 2.484` in `L0`).
  - Sink heads place `ch 236/244/761/117` in the nullspace of `W_V`, shrinking `pos=0`'s residual write **10×–15×** so parking on `pos=0` is a silent no-op:

| Head | Role | Sink Score | `||v_0|| / ||v_rest||` | `||v_0 W_O|| / ||v_rest W_O||` | RoPE High-Freq (`0..15`) | RoPE Low-Freq (`16..31`) |
|---|---|---:|---:|---:|---:|---:|
| **`L05H11`** | #1 Sink / #2 Induction | `0.610` | `0.083` | **`0.099`** | **`5.4%`** *(min of 144!)* | **`94.6%`** |
| **`L05H00`** | #2 Sink / #1 Induction | `0.566` | `0.227` | `0.314` | **`6.0%`** | **`94.0%`** |
| **`L06H10`** | #3 Sink / #3 Induction | `0.511` | `0.077` | **`0.075`** | `10.3%` | `89.7%` |
| **`L08H09`** | #4 Sink / #4 Induction | `0.482` | `0.082` | **`0.086`** | `14.3%` | `85.7%` |
| **`L09H11`** | #6 Sink | `0.440` | **`0.066`** | **`0.064`** *(15.6× quieter!)* | `15.2%` | `84.8%` |
| **`L04H08`** | #1 Previous-Token (`0.71`) | `0.010` | — | — | **`48.8%`** *(18% in Pair 0!)* | `51.2%` *(24% in Pair 22)* |
| **`L04H01`** | #1 Duplicate-Token (`0.62`) | — | — | — | `26.4%` | **`73.6%`** |
| **`L00H00`** | Max High-Freq Head | — | — | — | **`49.9%`** *(max of 144)* | `50.1%` |

- **RoPE Frequency Specialization (`r(prev_score, High-Freq) = +0.5340`, global mean High-Freq = `30.8%`):** Induction heads zero out fast RoPE pairs `0..15` (`94%+` slow bands) to remain distance-invariant across 1024 tokens, while Previous-Token `L4H8` packs `18%` of its QK energy into Pair `0` (fastest clock) + a slow Pair `22` (`24%`) anti-aliasing envelope.

---

### 2.4 OV Copying Eigenvalues & Cracking `A10`'s `" Tokyo"` Circuit

![Level 2 Fig 4: 12x12 OV Copying Score, Per-Head Tokyo DLA & L10H07 Live Attention Pattern](figures/level2_fig4_ov_copy_dla_tokyo.png)

- **4 Stark Depth Bands in OV Copying Eigenvalue Score ($\sum \text{Re}(\lambda_k) / \sum |\lambda_k| \in [-1, +1]$):**
  - Global stats: `min = -0.997`, `mean = +0.187`, `max = +0.999`.
  - **`L0` (`12/12` blue):** Positive copying right out of `wte`.
  - **`L1–L2` (`23/24` dark crimson red, down to `L02H01 = -0.979`):** Near-universal **Anti-Copiers** suppressing verbatim repetition under weight tying.
  - **`L3–L9` (mixed):** Blue Induction copiers (`L5H0 +0.748`, `L5H11 +0.835`, `L6H10 +0.763`, `L8H8 +0.945`) working alongside pure Red Anti-Copiers (`L5H9 -0.997`, `L9H4 -0.991`, `L6H6 -0.975`, `L7H6 -0.970`, `L9H0 -0.967`, `L8H0 -0.59`).
  - **`L10–L11` (`24/24` dark navy blue, `+0.95` to `+0.999`):** 100% pure **Readout / Mover Copiers** (`L11H07 +0.999`, `L11H09 +0.999`, `L10H10 +0.996`, `L10H06 +0.995`, `L10H11 +0.995`).

- **Cracking `A10`'s `+5.25` Skyscraper (`"The capital of France is Paris, and the capital of Japan is"` $\to$ `' Tokyo' - ' Paris'`):**
  - Layer 10 sum: **`+5.2322`** (`12 heads = +5.2818`, `b_O = -0.0497`).

| Rank | Head | `ΔLogit (' Tokyo' - ' Paris')` | OV Copy Score | Top Attention Targets From Final Token (`12: ' is'`) | Mechanistic Role |
|---|---|---:|---:|---|---|
| **#1** | **`L10H07`** | **`+4.971`** *(95% of `A10`!)* | **`+0.97`** | **`11:' Japan'` (98.1%)**, `3:' France'` (1.1%) | **Subject-Attribute Mover:** Also attends `~98%` to `3:' France'` at `4:' is'`! Copies MLP-enriched capital attribute straight to readout. |
| **#2** | **`L08H00`** | **`+1.065`** | **`-0.59`** | **`5:' Paris'` (83.4%)**, `3:' France'` (6.1%) | **Distractor Suppressor:** Attends `83.4%` to `' Paris'` with *negative* OV circuit, actively subtracting `' Paris'` from the logits! |
| **#3** | **`L11H04`** | **`+0.905`** | **`+0.96`** | **`11:' Japan'` (37.8%)**, `0:'The'` (22.1%) | Backup Subject-Attribute Mover |
| **#4** | `L10H04` | `+0.613` | `+0.99` | — | Backup Mover |
| Neg #1 | `L11H07` | `-0.548` | `+0.999` | — | Mild calibration / `' Paris'` copier |

---

### 2.5 `12 × 12` Causal Head Mean-Ablation & Redundancy

![Level 2 Fig 5: 12x12 Causal Head Mean-Ablation Heatmap & Ranked Pareto Curve](figures/level2_fig5_head_ablation_144.png)

*Baseline CE loss (`B=4, T=128, pos>=1`): `3.6159`. Distribution across 144 heads: `mean = +0.0024`, `median = +0.0007`, `max = +0.0414`; `71.5%` (`103/144`) have `Δloss < 0.005`; only `4.9%` (`7/144`) exceed `+0.020`.*

| Rank | Head | `Δ CE Loss` | Sink | Prev | OV Copy | Head Family |
|---|---|---:|---:|---:|---:|---|
| **#1** | **`L03H03`** | **`+0.0414`** | `0.14` | `0.34` | `+0.05` | Local / Previous-Token Backbone (`L03` sum = `+0.1134`, #1 layer!) |
| **#2** | **`L09H08`** | **`+0.0301`** | `0.35` | `0.06` | `+0.90` | Late Pure Copier |
| **#3** | **`L04H08`** | **`+0.0282`** | `0.01` | **`0.71`** | `+0.36` | Lone Dominant Previous-Token Head (confirmed Cell 2 watchpoint!) |
| **#4** | `L01H06` | `+0.0271` | `0.03` | `0.15` | `-0.42` | Early Anti-Copier |
| **#5** | `L03H07` | `+0.0260` | `0.18` | `0.28` | `+0.23` | Local / Prev-Token (`L03`) |
| **#6** | `L03H09` | `+0.0212` | `0.14` | `0.18` | `-0.04` | Local / Prev-Token (`L03`) |
| **#7** | `L05H01` | `+0.0202` | `0.24` | `0.17` | `+0.63` | Mid Copier |
| **#8** | `L08H02` | `+0.0180` | `0.26` | `0.19` | `+0.92` | Mid/Late Pure Copier |
| **#9** | `L07H08` | `+0.0174` | `0.26` | `0.09` | `-0.51` | Mid Anti-Copier |
| **#10** | **`L05H09`** | **`+0.0166`** | `0.24` | `0.05` | **`-1.00`** | **#1 Strongest Anti-Copier in Run 3 — causally vital on prose!** |
| **#11** | **`L09H04`** | **`+0.0164`** | `0.34` | `0.05` | **`-0.99`** | **#2 Strongest Anti-Copier in Run 3 — causally vital on prose & IOI!** |
| **#12** | `L05H02` | `+0.0152` | `0.29` | `0.18` | `+0.89` | Mid Copier |

- **Proof of Head-Level Redundancy:** Single-head ablation sum in `L00` is `-0.0034`, yet full-layer `L00` Attention ablation in Level 1 cost `+0.1529` — direct proof of super-additive backup among `L00`'s 12 wide heads. Similarly, `L5H0`/`L5H11` show `~0.000–0.003` individually because 6 induction heads back each other up (and small negative jitter down to `-0.0179` on 508 tokens reflects short-sample variance, even for genuine factual movers like `L11H04`).

---

### 2.6 Activation Patching vs. 1-Backward-Pass Gradient AtP (IOI & Induction)

![Level 2 Fig 6: IOI Exact Patching, 1-Backward-Pass Gradient AtP & Induction Patching Heatmaps](figures/level2_fig6_ioi_induction_patching.png)

- **Task A — IOI (`"When Mary and John went to the store, John/Mary gave a drink to"`):**
  - Clean `logit(' Mary' - ' John') = +2.242` \| Corrupted `= -1.071` \| Total swing `= +3.314`.
  - **Exact 144-Forward-Pass Patching vs. 1-Backward-Pass Gradient AtP (`y.register_hook` on `c_proj` input):**
    - **`Pearson r = +0.9948` across all 144 heads!!** (Near-exact match at 144× speed!)

| Rank | Head | Exact IOI Patch | 1-Pass Gradient AtP | OV Copy Score | Role in Run 3's IOI Circuit |
|---|---|---:|---:|---:|---|
| **#1** | **`L08H00`** | **`+0.691`** | **`+0.724`** | **`-0.59`** | **Primary Direct Subject Suppressor** (same head that suppressed `' Paris'`!) |
| **#2** | **`L09H04`** | **`+0.380`** | **`+0.367`** | **`-0.991`** | **Secondary Direct Subject Suppressor** (`#2` anti-copier in Run 3!) |
| #3 | `L05H00` | `+0.189` | `+0.137` | `+0.748` | #1 Induction Head (early name routing) |
| #4 | `L09H05` | `+0.112` | `+0.172` | `+0.90+` | Late Name-Mover |
| #5 | `L07H09` | `+0.106` | `+0.101` | — | Mid S-Inhibition / Routing |
| #6 | `L09H01` | `+0.104` | `+0.102` | — | Late Name-Mover |
| #7 | `L10H11` | `+0.083` | `+0.080` | `+0.995` | Late Pure Copier / Name-Mover |
| #8 | `L11H09` | `+0.056` | `+0.057` | `+0.999` | Late Pure Copier / Name-Mover |

- **Healthy Backward Gradient Flow (`||∂m / ∂y_l||` from `L11 → L0`):**
  - `L11: 0.59` $\to$ `L10: 0.76` $\to$ `L9: 1.03` $\to$ `L8: 1.14` $\to$ `L7: 1.39` $\to$ `L6: 1.42` $\to$ `L5: 1.56` $\to$ `L4: 1.61` $\to$ `L3: 1.77` $\to$ `L2: 1.82` $\to$ `L1: 1.70` $\to$ **`L0: 6.59`**.
  - **Zero vanishing gradients:** Smooth backward growth `0.59 → 1.70` follows Pre-Norm `1 / RMS(x)` Jacobian scaling; the 4× jump at `L0` (`6.59`) reflects `MLP_0`'s `7.55×` Jacobian amplification.

- **Task B — Pure Induction Patching (`[BOS, R18, ' banana', ' planet'/' violin', R18, ' banana']`):**
  - Clean `logit(' planet' - ' violin') = +22.950` \| Corrupted `= -15.721` \| **Total swing = `+38.671` logits!**
  - **Distributed 8-Head Causal Team:** `L05H11 (+0.188)` · `L11H07 (+0.149, OV=+0.999)` · `L09H06 (+0.126)` · `L08H04 (+0.092)` · `L11H09 (+0.085, OV=+0.999)` · `L06H10 (+0.068)` · `L08H08 (+0.058)` · `L11H04 (+0.033)`.

---

## 5. Master Scorecard, Cross-Run Baselines (Run 4 & Run 5) & Next Up (Level 3)

### Run 3 Architectural Health Scorecard (Levels 0–2)
- **Strengths:** Full-rank embeddings (`erank = 743/768`, 7/7 Layer-0 analogies); clean, non-vanishing gradient flow; textbook self-cleaning massive-activation sinks with 10×–15× Value suppression (`r = -0.77`); sharp 32-band RoPE specialization; razor-sharp 4-band OV depth hierarchy; strong redundant induction (`PPL 526,912 → 2.74`, `+38.7` logit swing); cross-task reuse of anti-copying suppressors (`L08H00`, `L09H04`); near-exact 1-pass linear attribution (`r = 0.9948`).
- **Compact-Model Bottlenecks / Watchpoints (Expected at 124M):** Heavy reliance on one primary Previous-Token head (`L4H8 = 0.71`, `#3` causal head), concentrated factual mover (`L10H07 = 95%` of `A10`), and 2-head IOI concentration (`L08H00 + L09H04`).

### Concrete Predictions to Test Later on Run 4 (MoE) & Run 5 (Looped MoE + QK-Norm + Value Residual)
1. **Run 5 `moe_dense_layers = 1`:** Already causally vindicated by Run 3's `MLP_0` (`+5.42` nats). Check whether Run 4 (which used MoE at `L0`!) shows routed load imbalance or higher `L0` fragility compared to Run 5.
2. **Run 5 `qk_norm = True`:** Test whether per-head `q_norm`/`k_norm` before RoPE dampens massive-activation magnitudes (`ch 236`) or alters the `94%` slow-RoPE induction fingerprint.
3. **Run 5 `value_residual = True` (`v1`):** In Run 3, `L0` heads had **unsuppressed** `||v_0||` (`1.0–2.5×`) while `L5–L11` sink heads suppressed `||v_0||` to `0.06–0.10×`. Measure how Run 5's `v_lambda` balances the `v1` highway against Token-0 Value-Norm Suppression!
4. **Run 5 `loop = "add"` (`3` prelude / `8` recur / `3` coda):** Run 3 naturally split into `L0–L2` (re-embedding + 96% OV anti-copying), `L3–L9` (mixed induction/suppression), and `L10–L11` (100% OV pure copying + `ch 236` erasure + calibration) — lining up uncannily with Run 5's `3 / 8 / 3` architecture!

### Next Session — Level 3: SwiGLU MLPs & Individual Neurons (`12 × 2,048 = 24,576` Neurons)
Create `interpretability/level3_mlp_neurons.ipynb` to uncover:
- Exact SwiGLU bilinear gating mechanics (`SiLU(x W_gate) * (x W_up)` $\to$ `W_out`).
- **Exact neuron IDs** inside `MLP_2/3/4` and `MLP_11` that write (`+216`) and erase (`-283`) **`Channel 236`**, plus **`L11` Entropy / Calibration Neurons**.
- Direct vocabulary projections ($w^{\text{out}}_j W_U^\top$), max-activating FineWeb-Edu contexts (monosemantic vs. polysemantic superposition — bridging directly to **Level 4 TopK SAEs**!), 1-backward-pass neuron attribution, and causal neuron clamping!
