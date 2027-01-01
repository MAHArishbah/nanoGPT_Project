# Mechanistic Interpretability Roadmap — `nanoGPT_Project`

**Mode:** Theory revision + hands-on experiment together at every level, progressing one level at a time.  
**Model progression:**
1. **Run 3 (Current):** `12L × 12H × 768d`, RMSNorm, SwiGLU (`d_ff = 2048`), RoPE, tied `wte`/`lm_head`, dense MLP, 7.44B FineWeb-Edu tokens (`out/Modern arch 1ep 7b/best.pt`, `iter=14,100`, `val_loss=3.0462`).
2. **Run 4:** `12L × 16H × 1024d`, 8×top-2 SwiGLU MoE, 9B tokens (`fineweb_moe_1024d_8x2/best.pt`).
3. **Run 5:** `14L (3/8/3 looped, loop="add") × 16H × 1024d`, QK-Norm, Value Residual (`v1` + `v_lambda`), Dense Block 0 + 16×top-2 + 1 shared SwiGLU MoE, Muon + WSD (`fineweb_moe_1024d_run5/best.pt`).

---

## Run 3 Curriculum (Level 0 → Level 6)

- [x] **Level 0 — Embeddings & Unembedding (`wte` / `lm_head`)** → [`embeddings.ipynb`](embeddings.ipynb)
  - *Theory:* Linear representation hypothesis, weight tying, embedding anisotropy & effective rank, residual stream as a shared communication bus.
  - *Hands-On:* SVD spectrum of `wte.weight`, nearest-neighbor semantic/morphological geometry, norm distribution (including padded vocab rows `50257..50303`), 2D PCA semantic maps.

- [x] **Level 1 — Block-by-Block Macro Anatomy (Layers 0 → 11)** → [`level1_macro_anatomy.ipynb`](level1_macro_anatomy.ipynb)
  - *Theory:* Pre-norm residual stream dynamics, RMSNorm linearization (freezing scalar RMS), Logit Lens, massive activations & attention-sink origin.
  - *Hands-On:* Layerwise residual/attn/MLP norms, Logit Lens entropy & top-5 evolution, massive-activation channel scan across positions (`ch 236/244/761/117`), 24-subblock (`12 attn + 12 mlp`) mean-ablation $\Delta\text{loss}$ curve.

- [x] **Level 2 — Every Attention Head (`12 × 12 = 144` Heads)** → [`level2_attention_heads.ipynb`](level2_attention_heads.ipynb)
  - *Theory:* QK vs. OV circuit decomposition, RoPE frequency bands, attention sinks vs. Value norm suppression, Direct Logit Attribution (splitting `c_proj`), activation patching vs. ablation & 1-backward-pass Gradient AtP.
  - *Hands-On:* Automated `12 × 12` head atlas (sink, previous-token, duplicate-token, induction, entropy), token-0 Value norm check, RoPE 32-band frequency profile, OV copying eigenvalues, per-head DLA, `12 × 12` causal ablation, IOI/induction patching & Gradient AtP (`r = +0.9948`).

- [ ] **Level 3 — Every SwiGLU MLP & Individual Neurons (`12 × 2,048 = 24,576` Neurons)**
  - *Theory:* Key-value memory view of MLPs, how SwiGLU's three vectors (`w_gate`, `w_up`, `w_out`) differ from ReLU/GELU, monosemanticity vs. polysemanticity, entropy/confidence neurons.
  - *Hands-On:* Sparsity/kurtosis/output-norm screening, direct vocab projection ($w^{\text{out}}_j W_U$), max-activating FineWeb-Edu context microscope, causal neuron clamping/ablation.

- [ ] **Level 4 — Sparse Autoencoders (SAEs) & Transcoders**
  - *Theory:* Superposition, why TopK + AuxK beats classic L1 SAEs, evaluation metrics ($L_0$, $R^2$, dead %, CE loss recovered), head-to-feature attribution, SwiGLU Transcoders.
  - *Hands-On:* Train a TopK SAE on mid/late `resid_post` (small CPU prototype here + full-scale Colab GPU script), inspect max-activating features & decoder vocab projections, map heads → SAE features, verify causal feature steering.

- [ ] **Level 5 — End-to-End Circuit Synthesis**
  - *Theory:* Path Patching (isolating edges vs. nodes), backup heads & self-repair, multi-layer composition (Q-, K-, and V-composition).
  - *Hands-On:* Trace complete causal circuits on Run 3 (Induction, IOI Name-Moving, Factual Recall, Syntactic Agreement) and save standardized benchmark outputs for Run 4 & Run 5 comparisons.

- [ ] **Level 6 — Statistical Rigor, Large-Scale Validation & Publication-Grade Report Rewrite**
  - *Scale up evaluation (~100k tokens, Colab GPU / batched):* Rerun 24-subblock ablations, 144-head ablations, and Logit Lens across **~100,000 tokens sampled from many distinct FineWeb-Edu documents**, reporting **bootstrap confidence intervals (95% CI)** on every curve and ranking.
  - *Multi-prompt circuit benchmarks:* Replace single-prompt probes with **50–100 diverse prompts** each for **Factual Recall** (diverse country–capital / entity–attribute pairs) and **IOI** (diverse names, objects, templates, and ABBA/BABA orders), reporting mean, median, and 95% CI across prompts.
  - *Proper null distribution for linear offsets:* Replace the global random-pair cosine baseline with a **mismatched-pair difference null** (pairwise cosine of difference vectors $w_{a_i} - w_{b_j}$ formed by randomly pairing mismatched tokens from the same vocabulary/POS pool, plus permutation p-values).
  - *Position-0-preserving mean ablations:* Rerun all subblock and head mean ablations while **leaving position `0` untouched** (ablating only `pos >= 1`), and compare directly against all-position ablation to cleanly separate normal token computation from disrupting the `pos=0` massive-activation sink.
  - *Direct mechanistic test of the `W_K` / `W_V` claim on `ch 236`:* Explicitly measure the column norms and subspace projections of `W_K` and `W_V` (and `W_V W_O`) onto `ch 236, 244, 761, 117` across all 144 heads and correlate with `sink_score` and `||v_0|| / ||v_rest||` — **keep the mechanistic claim only if directly confirmed in the weights, otherwise delete it**.
  - *Report rewrite (plain scientific prose + citations):* Rewrite [`run3_levels0_to_2_findings.md`](run3_levels0_to_2_findings.md) (expanded through Levels 0–5) into sober, plain empirical statements of the form **`"we observe X (n=…, 95% CI …)"`**, removing hype/editorializing and adding proper literature citations for every known phenomenon (e.g., Gao et al. 2019; Ethayarajh 2019; Roy & Vetterli 2007; Michel et al. 2019; nostalgebraist 2020; Elhage et al. 2021; Olsson et al. 2022; Wang et al. 2022; Geva et al. 2023; Syed et al. 2023; Sun et al. 2024; Xiao et al. 2024).

---

## Extensions Once Run 3 Is Complete

- **Run 4 (MoE):** Shared-vs-routed (when applicable) and per-expert DLA, PMI token/concept specialization per expert, router geometry & co-activation, free vs. frozen-routing causal patching, SAE features vs. expert routing.
- **Run 5 (Looped MoE + QK-Norm + Value Residual):**
  - Virtual-layer indexing `(block_idx, pass_idx)` (`22` virtual layers at `r=2`, `38` at `r=4`).
  - `v_lambda` & split Local-V vs. Layer-0 `v1` highway DLA + separating `a_0` vs. `v1` ablations.
  - Attention sinks & RoPE frequency fingerprints under per-head QK-Norm.
  - **Coda Lens** across $r = 0, 1, 2, 3, 4$ + frozen-RMS attribution across `inj_norm(h + e)`.
  - Cross-pass attention role-switching & **cross-pass expert transition matrices** $P(e_{\text{pass } 2} \mid e_{\text{pass } 1})$.
  - Shared cross-pass SAE tracking feature evolution across loop iterations.
