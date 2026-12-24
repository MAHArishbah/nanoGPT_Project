# flow_research_v2 — research log

Flow matching / score matching / probability-flow ideas for the Run 5 looped MoE, tested on a Tier-1
harness that mirrors the **current** Run 5 recipe. All code lives in this folder; production files are
untouched.

## Setup

- **Hardware:** CPU only (i5-1135G7, 4 cores / 8 threads, WSL VM ~7.8 GB). Runs go in WSL
  (`~/.ml_researcher/lab_venv`, torch 2.16 CPU), 3 at a time, 2 threads each (`runq.py`, `queue.txt`).
  Each run takes ~1.2 GB RAM, so 3 is the safe maximum.
- **Tier 1 harness (`r5h.py`):** 5L looped MoE 1/3/1, 192d, 4 heads, char-level Shakespeare, block 128,
  batch 16, 300 steps. MoE = production `MoEMLP` softmax/aux branch (fp32 router, top-2 renormalised,
  capacity 1.25 with choice-major dropping in training, dropless eval, 8 routed experts h/4 + 1 shared h/2,
  dense block 0). Loss = CE + 0.01·Switch lb + 0.001·z, averaged over every MoE call. Muon = production
  `muon.py` (Nesterov 0.85, lr 0.015, wd 0.01, QKV split, layout-aware scale, 3-D experts). AdamW 1e-3
  (router decayed), WSD (warmup 8 %, decay last 20 %), clip 1.0, EMA 0.98, LAWA 5×10 steps. Loop `add`,
  r_train {1,2,3,4}, bptt 2. Same params as old L5add (4,003,108).
  Known harness deviations from production, kept from the prototype protocol: dropout 0.05, AdamW lr 1e-3,
  warmup 8 % (production 2.5 %), fp32 on CPU.
- **Verification bar:** self-check (causal prefix diff < 1e-5 at r 1/2/4/8, finite loss/grads, param
  count), Stage A (seed 1337), Stage B (seeds 1337-1339, paired |t| ≥ 2.5 at r=4 or r=2, healthy MoE),
  Stage C (FineWeb small).
- `analyze.py` prints the leaderboard; `phase0.py` the loop/routing diagnostics.

## Leaderboard (Tier 1, final step 300, val NLL; Δ vs R5_BASE paired)

_(updated after each run)_

## Experiments

### E0 — R5_BASE (Tier 1 baseline, current Run 5 recipe) — DONE 2026-12-23

3 seeds, final step 300 (val NLL):

| seed | r1 | r2 | r4 | r8 | EMA r2/r4 | LAWA r2/r4 | step240 r4 | load max/mean | drop | lb | z | H_router |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1337 | 1.67072 | 1.64967 | 1.65008 | 1.65668 | 1.667 / 1.66123 | 1.65482 / 1.6554 | 1.74542 | 1.288 | 0.81 % | 1.018 | 0.781 | 1.830 |
| 1338 | 1.67229 | 1.65199 | 1.64997 | 1.65170 | 1.66584 / 1.65802 | 1.65718 / 1.6541 | 1.74184 | 1.229 | 0.37 % | 1.012 | 0.741 | 1.798 |
| 1339 | 1.67648 | 1.65750 | 1.65774 | 1.66190 | 1.66835 / 1.66299 | 1.66148 / 1.66139 | 1.74601 | 1.270 | 0.45 % | 1.018 | 0.823 | 1.787 |
| mean | 1.67316 | 1.65305 | 1.65260 | 1.65676 | — / 1.66075 | — / 1.65696 | 1.74442 | 1.262 | 0.54 % | 1.016 | 0.781 | 1.805 |

- The current recipe beats the old sigmoid aux-free L5add (1.66487 at r=4) by ~0.012 on the same seeds/data.
- Test-time scaling: r1→r2 helps (−0.020), r2→r4 flat (−0.0005), r4→r8 **hurts** (+0.0042 mean, every seed).
- EMA/LAWA at step 300 are worse than raw (as in run6); they help at step 240.
- Train throughput ~333 tok/s per run with 3 runs in parallel (swap pressure); wall ~58 min of which ~25 min
  was evaluation. Later runs use `--eval-interval 150` (evaluation never touches the training RNG, so results
  are unchanged; only the curve is coarser).

### Phase 0 — loop dynamics of R5_BASE (seed 1337, `phase0.py`, one val batch)

| r | per-step velocity ‖h_{i+1}−h_i‖ | ratio ‖v_{i+1}‖/‖v_i‖ | cos(v_i, v_{i+1}) | one-step gain (finite diff.) | batch CE |
|---|---|---|---|---|---|
| 2 | 16.5, 5.17 | 0.31 | 0.53 | 0.49, 0.42 | 1.6254 |
| 4 | 16.5, 5.17, 2.33, 1.23 | 0.31, 0.45, 0.53 | 0.53, 0.65, 0.77 | ~0.42-0.49 | 1.6177 |
| 8 | … 0.72, 0.49, 0.34, 0.27 | 0.59 → 0.80 | 0.78 → 0.60 | ~0.42-0.48 | 1.6194 |

‖h‖ stays at ~25.4 after step 1. Routing across loop steps (recurrent layers 1-3): top-1 flip rate between
consecutive steps 7-10 % (step 0→1), 2-4 % (1→2), 1-2 % (2→3), <1 % after; top-2 overlap 0.85 → 0.98;
router KL between steps 0.01 → 1e-4; expert usage entropy flat (0.985-0.997 of max), mean max prob ~0.33-0.38.
Grad norms (r=4, bptt 2): recur 0.19, prelude 0.17, coda 0.11, routers 0.03-0.04, wte 0.29.

**Diagnosis.** The Run 5 add loop is a strongly contractive fixed-point iteration (gain ≈ 0.45 < 1 per step):
by r=4 the state has moved 1.2/16.5 of the first step and the routing is frozen (≤1 % flips). Extra loops
therefore do almost nothing (r2≈r4), and r=8 drives h further toward the fixed point h*, which the coda
never saw in training (r ≤ 4), so r=8 is slightly worse. Two routes to real test-time scaling follow:
(1) make later steps compute something different (time-/step-conditioned routing or dynamics, less
contraction), or (2) make the fixed point itself the training target (so more steps can only help).

### E1 — ODEF (ODE_FLOW: dt=1/r Euler residual + TimeFiLM) on the current recipe — Stage A PASS-ish, Stage B running

Hypothesis: the dense win (t=−6.80) shrank on the OLD MoE recipe; on the current softmax/aux recipe it may
transfer. Self-check: causal diff 0, +111,169 params (4,114,277). Seed 1337 final:
r1 1.65930 / r2 1.64623 / r4 1.64566 / r8 1.64649 (Δ vs R5_BASE 1337: −0.0114 / −0.0034 / −0.0044 / −0.0102);
EMA r4 1.65265, LAWA r4 1.65225; load 1.272, drop 0.92 %, H_router 1.917; learned softplus(ode_scale) 1.862.
**r=8 no longer degrades** (r4→r8 +0.0008 vs +0.0066 for the base on this seed). Decision: ITERATE → Stage B
(seeds 1338/1339 queued).

### E2 — ODEP (ODE_PURE: dt=1/r + scalar scale, no FiLM) — Stage A FAIL

Seed 1337: r1 1.67244 / r2 1.65310 / r4 1.65184 / r8 1.65304 (Δ +0.0017 at r4, −0.0036 at r8); load 1.402,
drop 2.24 % (4× the base), learned scale 1.861. Flat at r2/r4 with worse balance. REJECT as a standalone arm;
its r8 robustness is shared with ODEF.

### Phase 0 — ODEF / ODEP dynamics (seed 1337)

| arm | r | ‖v_i‖ per step | cos(v_i,v_{i+1}) | one-step gain | ‖h‖ path | top-1 flip / step |
|---|---|---|---|---|---|---|
| ODEF | 4 | 3.88, 3.88, 3.99, 3.91 | 0.98-0.99 | 1.04-1.06 | 7.6 → 18.0 | 6-9 % |
| ODEF | 8 | ~1.9-1.97 each | 0.99-1.00 | 1.01-1.03 | 6.3 → 17.8 | 3-5 % |
| ODEP | 4 | 4.29, 4.32, 4.18, 4.02 | 0.97-0.99 | 1.03-1.08 | 8.1 → 19.3 | 5-9 % |

Grad norm on ode_scale ~1e-3 (it never moves from ~2.0); time_film grad 0.016; FiLM |scale| falls from
0.36 at early t to 0.17 at t→1.

**Diagnosis (why ODE behaves so differently from add).** The ODE loops are *not* contractive (gain ≈ 1):
each step adds an almost constant, almost parallel velocity (cos 0.98-0.99), so the learned flow is an
almost straight line from e to h(1) ≈ e + v. Euler is then nearly exact at any r, which is why r=8 matches
r=4 (step-size consistency) and why routing keeps changing smoothly (no freeze). But it also means extra
steps cannot add information: the trajectory is already "rectified". ODEF's gain is mainly at r=1 and r=8;
FiLM supplies the only step-dependence (strongest early). In MoE the routing is already time-varying along a
straight path, which may explain why FiLM helps less than in the dense model.

### E3 — RT (add loop + router-only time conditioning) — Stage A FAIL

Hypothesis: Phase 0 showed routing freezes after loop step ~3; a zero-init per-layer map t → E router-logit
shift (+408 params) lets experts specialise by loop step without touching the residual stream, so r>2
should start to help. Self-check PASS (diff 0). Seed 1337: r1 1.67364 / r2 1.65125 / r4 1.64972 / r8 1.65479
(Δ +0.0016 / −0.0004 / −0.0019 at r2/r4/r8); load 1.265, drop 0.64 %. Flat; r8 still degrades (+0.005 vs r4).
**Diagnosis:** shifting router logits by step does not change the contraction of the add map; the state still
collapses to the fixed point, so routing differences are applied to an almost unchanged input. REJECT.

### E4 — ODERT (ODE_PURE + router-only time conditioning) — Stage A FAIL

Hypothesis: FiLM perturbs the residual stream that routers read; putting time into router logits only should
keep ODEF's benefit with ~0.4k params instead of 111k. Seed 1337: r1 1.66961 / r2 1.65228 / r4 1.65134 /
r8 1.65260 (Δ +0.0026 / +0.0013 / −0.0041 at r2/r4/r8); load 1.403, drop 2.06 % (like ODEP). It behaves
like ODEP, not ODEF. **Diagnosis:** ODEF's gain does not come through routing; the time signal has to reach
the dense computation (attention + shared expert) through the residual stream. REJECT.

### E5 — KM (Krasnoselskii-Mann relaxed fixed point, h ← h + σ(a_c)(F(h) − h)) — Stage A FAIL

Hypothesis: damping the contractive add map (α≈0.88 init, per channel) keeps the iteration moving for more
steps and gives monotone r-scaling. Seed 1337: r1 1.67853 / r2 1.65620 / r4 1.65553 / r8 1.66329, worse at
every r (Δ +0.0065 / +0.0055 / +0.0066). **Diagnosis:** the add loop's full replacement h ← F(h) is what the
coda is tuned to; relaxation only slows convergence toward the same fixed point and makes r=1 worse, and r8
still drifts (+0.0078 vs r4). REJECT.

### E1 (cont.) — ODEF Stage B (3 paired seeds) — **VERIFIED at r=2 (marginal) → FRONTIER_1 pending FineWeb**

| seed | r1 | r2 | r4 | r8 | LAWA r4 | load | drop | Δr2 | Δr4 | Δr8 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1337 | 1.65930 | 1.64623 | 1.64566 | 1.64649 | 1.65225 | 1.272 | 0.92 % | −0.00344 | −0.00442 | −0.01019 |
| 1338 | 1.65897 | 1.64725 | 1.64735 | 1.64843 | 1.65198 | 1.346 | 1.68 % | −0.00474 | −0.00262 | −0.00327 |
| 1339 | 1.66121 | 1.64559 | 1.64435 | 1.64477 | 1.64839 | 1.324 | 1.59 % | −0.01191 | −0.01339 | −0.01713 |
| mean | 1.65983 | 1.64636 | 1.64579 | 1.64656 | 1.65087 | 1.314 | 1.40 % | **−0.00670 (t −2.54)** | −0.00681 (t −2.04) | −0.01020 (t −2.55) |

r1: −0.01333 vs base (every seed). Wins on every seed at every r. It clears the |t| ≥ 2.5 bar at the Run 5
inference setting r=2 (and at r=8), not at r=4 (t −2.04, the 1339 seed dominates the variance).
MoE health: no collapse, but load max/mean 1.314 vs 1.262 and drop 1.40 % vs 0.54 % (≈2.6×) — worth watching.
Cost: +111,169 params (+2.8 %, all in TimeFiLM: 192→192→384 MLP on a sinusoidal t), FLOPs negligible (one
tiny MLP per loop step on a (1,)-shaped time, plus an elementwise FiLM); gain per param ≈ 6.0e-8 NLL/param.
Measured tok/s is not comparable across arms here (runs share a contended CPU); a dedicated timing run is
TODO. learned softplus(ode_scale) 1.858-1.862 on every seed.
Decision: **PROMOTE TO FRONTIER_1 (provisional)**; Tier 2 FineWeb (600 steps, batch 8, block 128, 3 seeds vs
base) queued. Follow-ups: ADDFILM (is it FiLM alone?), ODEFB32 (32-dim bottleneck FiLM, +13.7k params).

### E6 — SDE (Euler-Maruyama loop, learned g(t)·rms(h)·√dt noise, drift-only eval) — Stage A FAIL

Seed 1337: r1 1.67298 / r2 1.65459 / r4 1.65313 / r8 1.65427 (Δ +0.0049 / +0.0031 / −0.0024); load 1.306,
drop 1.21 %. Learned g stayed ≈ softplus(−3.12 − 0.12 t) ≈ 0.04 (the optimiser shrinks it). It is ODEP plus
noise and lands slightly worse than ODEP at r2. **Diagnosis:** with a straight, non-contractive flow, the
training noise is a train/eval mismatch (eval is the drift only) with no regularisation benefit at 300
steps; the model learns to turn it down. Same conclusion as the dense SDE_FLOW. REJECT (noise-as-regulariser
direction closed for this regime; a Langevin *corrector* with a learned score remains untested).

### E7 — ODEPC (ODE_PURE with per-channel step sizes) — Stage A FLAT

Seed 1337: r1 1.66802 / r2 1.64923 / r4 1.64871 / r8 1.65060 (Δ −0.0004 / −0.0014 / −0.0061); load 1.281,
drop 0.89 %. Better than ODEP (and healthier routing) but far below the bar at r2/r4. KEEP FOR COMPOUNDING
(per-channel dt might stack with FiLM), not promoted.

### Infra note
The first queue process was killed at 19:20 UTC and took its children with it (same WSL session), so
ODEFP/RTR8/ADDFILM restarted from step 0. `runq.py` now starts runs in their own session, weighs FineWeb runs
1.5 in a RAM budget of 3, and never relaunches a run whose log exists.

### E8 — ADDFILM (Run 5 add loop + TimeFiLM on the injected state, no ODE) — Stage A STRONG PASS → Stage B

Hypothesis (from E1-E4): ODEF's gain comes from FiLM time conditioning reaching the residual stream, not from
the ODE residual form (ODEP/ODEPC/ODERT were flat). So FiLM on the production add loop should keep the gain.
u_i = FiLM(inj_norm(h + e), t_i), h ← recur(u_i), t_i = (i + 0.5)/r, zero-init FiLM (identical to the base at
init). Self-check PASS (diff 0), +111,168 params. Seed 1337: **r1 1.64441 / r2 1.63335 / r4 1.63393 /
r8 1.63866 (Δ −0.0263 / −0.0163 / −0.0162 / −0.0180)**, EMA r4 1.64578, LAWA r4 1.63929; load 1.235, drop
0.61 % (healthier than ODEF, ≈ base). 2.4× ODEF's single-seed gain. r8 still degrades vs r4 (+0.0047), so the
fixed-point drift remains; FiLM makes every iterate better, not the scaling.
Decision: ITERATE → Stage B (1338/1339 running).

### E9 — ODEFP (ODE_PURE + RNODE/Fokker-Planck regulariser, λ_k = λ_j = 0.01) — Stage A FAIL (harmful)

Seed 1337: r2 1.68497 / r4 1.68496 (Δ +0.035); **load 2.36, drop 17.5 %** (routing badly unbalanced).
**Diagnosis:** at λ = 0.01 the kinetic + Jacobian penalty is comparable to the CE gradient on the recurrent
core; minimising ‖J_v ε‖² rewards a recurrent core whose output ignores its input, which the cheapest way
is to concentrate tokens on a few experts (router collapse) and shrink the velocity. Possible retry at
λ ≤ 1e-3; low priority since ODE-form arms are dominated by ADDFILM.

### E10 — RTR8 (add loop, r_train {1,2,3,4,6,8}, bptt 2) — Stage A MIXED

Seed 1337: r1 1.68091 / r2 1.65109 / r4 1.64392 / r8 1.64522 (Δ +0.010 / +0.0014 / −0.0062 / −0.0115).
Training on longer no-grad prefixes makes deep inference better and fixes most of the r8 drift, but r1/r2
get worse and training costs ~1.4× the forward compute of the base. Not a win at the Run 5 inference r=2.
KEEP FOR COMPOUNDING (a candidate for an "r=4 inference" variant of FRONTIER).

### E8 (cont.) — ADDFILM seed 1339 + mechanism controls (seed 1337)

ADDFILM 1339: r1 1.65330 / r2 1.64303 / r4 1.64429 / r8 1.64849; load 1.292, drop 0.89 %. Two seeds so far:
Δr2 −0.01539 (t −16.6), Δr4 −0.01480 (t −11.0), Δr8 −0.01571 (t −6.8). Seed 1338 rerunning (lost to the
mount failure).

| arm (seed 1337) | what changes | r1 | r2 | r4 | r8 | Δr2 | load / drop |
|---|---|---|---|---|---|---|---|
| ADDFILM | FiLM(t=(i+.5)/r) | 1.64441 | 1.63335 | 1.63393 | 1.63866 | −0.01632 | 1.235 / 0.61 % |
| ADDFILM_ABS | FiLM(t=(i+.5)/4), r-independent step clock | 1.64413 | 1.63403 | 1.63424 | 1.63920 | −0.01564 | 1.236 / 0.36 % |
| ADDFILM_TC | FiLM(t=0.5) constant: a learned *static* scale+shift | 1.64926 | 1.63714 | 1.63822 | 1.63887 | −0.01253 | 1.323 / 1.18 % |
| ODEFB32 | ODE_FLOW with a 32-d FiLM MLP | 1.67047 | 1.65280 | 1.65110 | 1.65156 | +0.00313 | 1.283 / 0.91 % |

**Diagnosis.** About 3/4 of ADDFILM's gain survives with a *time-independent* FiLM (TC), so the main
mechanism is not flow-time conditioning; it is a learned scale + shift on the injected state (inj_norm has a
gain but no shift, and the FiLM output layer gives the affine a fast, AdamW-driven parameterisation). The
time-dependent part adds the remaining ~0.004 on this seed. Step clock (mid vs abs) does not matter. The
small-FiLM ODE arm loses ODEF's gain, so ODEF's 111k-param MLP mattered there too.
Next controls: ADDAFF (direct 1-D scale + shift, 384 params, no MLP) and ADDSHIFT (shift only, 192 params).
Tier 2 FineWeb now gates ADDFILM instead of ODEF (ADDFILM dominates ODEF on every seed so far).

### E8 — ADDFILM Stage B — **VERIFIED WIN → FRONTIER_1** (supersedes ODEF)

| seed | r1 | r2 | r4 | r8 | LAWA r4 | load | drop | Δr2 | Δr4 | Δr8 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1337 | 1.64441 | 1.63335 | 1.63393 | 1.63866 | 1.63929 | 1.235 | 0.61 % | −0.01632 | −0.01615 | −0.01802 |
| 1338 | 1.64854 | 1.63681 | 1.63673 | 1.63939 | 1.64121 | 1.286 | 0.84 % | −0.01518 | −0.01324 | −0.01231 |
| 1339 | 1.65330 | 1.64303 | 1.64429 | 1.64849 | 1.64561 | 1.292 | 0.89 % | −0.01447 | −0.01345 | −0.01341 |
| mean | 1.64875 | 1.63773 | 1.63832 | 1.64218 | 1.64204 | 1.271 | 0.78 % | **−0.01532 (t −28.4)** | **−0.01428 (t −15.2)** | −0.01458 (t −8.3) |

r1: −0.0244. Every seed, every r. MoE healthy (load 1.271 vs 1.262, drop 0.78 % vs 0.54 %, router entropy
1.853 vs 1.805). +111,168 params (+2.8 %), negligible FLOPs; gain per param 1.4e-7 NLL/param (2.3× ODEF).
Still has the add loop's r4→r8 drift (+0.0039). vs ODEF (paired, 3 seeds) it is better at r1/r2/r4.
ADDFILM_B32 (32-d FiLM MLP, +13.7k params) keeps −0.0135 at r2 on seed 1337 (88 % of the gain at 12 % of
the params) → candidate cheaper production form.
Decision: **FRONTIER_1 = ADDFILM**. Tier 2 FineWeb running. Next on top of it: ADDAFF / ADDSHIFT controls,
FDSM (frontier + training-only latent DSM head, λ 0.1, σ 0.3·rms), FRTR8 (frontier + r_train up to 8).

### E11 — ADDAFF / ADDSHIFT (direct 1-D scale+shift on the injected state) — Stage A FAIL, mechanism clue

Seed 1337: ADDAFF r2 1.65000 / r4 1.64846 (Δ +0.0003 / −0.0016); ADDSHIFT r2 1.65185 / r4 1.65107
(Δ +0.0022 / +0.0010). Both ≈ base, whereas ADDFILM_TC (the *same function class*: a static scale+shift,
but produced by the zero-init FiLM MLP from a constant input) gave −0.0125.
**Diagnosis:** the function class is not what matters; the parameterisation is. Through the MLP, the scale
and shift are W₂·a + b₂ with a 192-d hidden a, so AdamW (≤1e-3 per weight per step) can move each output
by up to ~|a|₁·1e-3 per step, i.e. ~tens of times faster than a directly parameterised 1-D vector, and the
hidden layer also gives the update a low-rank, correlated structure. Prediction: the direct affine with a
10-30× learning rate should recover most of the TC gain (ADDAFF_LR10 / ADDAFF_LR30 queued). If it does, the
production change is ~384 params + one LR multiplier instead of a 111k-param MLP.

### Tier 2 — FW_BASE seed 1337 (FineWeb-Edu small, BPE, 600 steps × 8 × 128 tokens)
r1 6.61745 / r2 6.61070 / r4 6.61018 / r8 6.61004; load 1.604, drop 3.5 % (much higher than Shakespeare);
13.65M params (9.66M in the tied embedding). FW_ADDFILM_1337 running.

### E12 — FDSM (FRONTIER_1 + training-only latent denoising score matching) — Stage A PASS → Stage B

Formulation: at the loop output h (before the coda), h̃ = h + σε with σ = 0.3·rms(h) (detached), a
training-only head s_φ (192→384→192 MLP on rms_norm(h̃)) predicts −ε (σ·score, Tweedie/DSM objective);
loss += 0.1·E‖s_φ(h̃) + ε‖². The gradient also flows into h, rewarding loop outputs whose local density is
easy to denoise. Head is dropped at inference (+148k train-only params, 0 inference params/FLOPs).
Self-check PASS (diff 0; infer params 4,114,276 = ADDFILM).
Seed 1337 vs ADDFILM 1337: r1 1.63496 (−0.0095) / r2 1.63064 (−0.0027) / r4 1.63030 (−0.0036) /
r8 1.63037 (−0.0083); vs R5_BASE: r2 −0.0190, r4 −0.0198, r8 −0.0263. load 1.339, drop 1.30 % (higher
than ADDFILM's 0.61 % on this seed). **The r4→r8 drift is gone (+0.00007)**, and r1 nearly matches r2:
the DSM term makes the loop output a stable, well-separated point so every loop depth decodes well.
Decision: ITERATE → Stage B vs FRONTIER_1 (1338/1339 queued) + DSM on the plain base (additivity) + λ 0.3.

### E13 — FRTR8 (FRONTIER_1 + r_train {1,2,3,4,6,8}) — Stage A MIXED
Seed 1337 vs ADDFILM: r1 +0.0067 / r2 +0.0016 / r4 −0.0013 / r8 −0.0043, ~1.2-1.4× train forward cost.
Same pattern as RTR8 on the base: buys deep-r quality with shallow-r quality. Not promoted.

### E11 (cont.) — direct affine with a faster learning rate — mechanism CONFIRMED

| arm (seed 1337) | params added | r1 | r2 | r4 | r8 | Δr2 vs base | load / drop |
|---|---|---|---|---|---|---|---|
| ADDAFF (lr ×1) | 384 | 1.67354 | 1.65000 | 1.64846 | 1.65350 | +0.0003 | 1.306 / 1.03 % |
| ADDAFF_LR10 | 384 | 1.66243 | 1.64250 | 1.64341 | 1.64598 | −0.0072 | 1.287 / 1.11 % |
| ADDAFF_LR30 | 384 | 1.65274 | 1.63881 | 1.63976 | 1.64089 | −0.0109 | 1.353 / 1.54 % |
| ADDFILM_TC (static FiLM) | 111k | 1.64926 | 1.63714 | 1.63822 | 1.63887 | −0.0125 | 1.323 / 1.18 % |
| ADDFILM (time FiLM) | 111k | 1.64441 | 1.63335 | 1.63393 | 1.63866 | −0.0163 | 1.235 / 0.61 % |

The gain grows monotonically with the affine's learning rate: a per-channel scale + shift on the injected
state, trained 30× faster than the rest of AdamW, recovers ~2/3 of ADDFILM's gain with 384 parameters. So the
injection point of the looped core is badly under-trained at the default LR (its gain/offset must move far
from identity early, and 1-D AdamW params at lr 1e-3 move ≤0.3 in 300 steps). Time-dependence adds the rest.
ADDAFF_LR100 queued to find the top of the curve.

### Tier 2 — first FineWeb pair (seed 1337): ADDFILM does NOT transfer yet
FW_ADDFILM 1337: r1 6.62453 / r2 6.61746 / r4 6.61741 / r8 6.61753 vs FW_BASE 6.61745 / 6.61070 / 6.61018 /
6.61004 → **Δr2 +0.0068, Δr4 +0.0072** (worse), though routing is healthier (load 1.458 vs 1.604, drop 2.8 %
vs 3.5 %). One seed only; seeds 1338/1339 queued. Caveat: at 600 × 1k tokens the BPE model is still at
loss ≈ 6.6 (early, embedding-dominated regime), so Tier 2 here tests "does it hurt early BPE training"
more than the converged effect.

### E12 (cont.) — FDSM Stage B vs FRONTIER_1 — NOT VERIFIED (consistent but below the bar); KEEP FOR COMPOUNDING

| seed | r1 | r2 | r4 | r8 | load / drop | r4→r8 (FDSM / ADDFILM) |
|---|---|---|---|---|---|---|
| 1337 | 1.63496 | 1.63064 | 1.63030 | 1.63037 | 1.339 / 1.30 % | +0.00007 / +0.00473 |
| 1338 | 1.63978 | 1.63588 | 1.63601 | 1.63630 | 1.385 / 1.95 % | +0.00029 / +0.00266 |
| 1339 | 1.63618 | 1.63162 | 1.63180 | 1.63244 | 1.268 / 0.65 % | +0.00064 / +0.00420 |

Paired vs ADDFILM: r1 −0.01178 (t −4.40), r2 −0.00502 (t −1.55), r4 −0.00561 (t −1.59), r8 −0.00914
(t −2.43). Wins on every seed at every r, and it cuts the r4→r8 drift by ~10× on every seed, but it misses
|t| ≥ 2.5 at r2/r4 (seed 1338: −0.0009 at r2) and pushes MoE load up (1.331 vs 1.271, drop 1.30 % vs 0.78 %).
vs R5_BASE: r2 −0.0203 (t −7.0), r4 −0.0199 (t −5.8), r8 −0.0237 (t −5.6).
**DSM on the plain base (DSM_1337) is clearly harmful:** r2 1.66381 (+0.0108 vs base 1337), r4 +0.0130.
So the DSM term only helps when the injection has a fast affine/FiLM to absorb it — consistent with the
E11 picture that the loop input statistics are the bottleneck: DSM changes what the loop output should look
like, and without a fast-moving injection the coda/core pay for it.
Decision: not promoted. FDSM03 (λ 0.3) running. FRONTIER_1 stays ADDFILM.

### E12b — FDSM03 (λ_DSM 0.3) — Stage A FAIL (routing collapse)
Seed 1337: r2 1.65549 / r4 1.65549 (+0.022 vs ADDFILM), **load 1.763, drop 10.0 %**; r1≈r2≈r4≈r8 (the loop
output is pinned so hard that depth stops mattering). λ 0.1 is near the top of the usable range.

### E11b — ADDAFF_LR100 — past the optimum
Seed 1337: r2 1.64594 (Δ −0.0037 vs base) vs LR30 −0.0109 and LR10 −0.0072 → LR multiplier optimum ≈ 30.
Queued: ADDAFF_LR30 Stage B (1338/1339) as the 384-param production candidate, and ADDTAFF30 (time-dependent
affine from a 16-d sinusoidal t through one linear map, ~6.5k params, fast LR) to recover the time part.

### Tier 2 update — FineWeb seeds 1337+1338: ADDFILM is worse
FW_BASE mean r2 6.57990 / r4 6.57925; FW_ADDFILM 6.58422 / 6.58437 → Δr2 +0.0043 (t +1.8), Δr4 +0.0051
(t +2.4), Δr8 +0.0055 (t +2.7), both seeds worse; routing is healthier with FiLM (load 1.442 vs 1.525, drop
2.5 % vs 3.1 %). Seed 1339 pair running. Working hypothesis: the Tier-1 gain is an *optimisation-speed*
effect specific to the injection point in a short (300-step) run, which does not carry over to the BPE
regime. Test queued: Tier 1 at 900 steps (L900_BASE vs L900_ADDFILM, seed 1337) — if the gap shrinks with
training length, the effect is early-training acceleration, not a better converged model.

### Stage C — ADDFILM on FineWeb (3 seeds) — **FAIL: does not transfer** → FRONTIER_1 demoted to "Tier-1 only"

| seed | FW_BASE r2 / r4 | FW_ADDFILM r2 / r4 | Δr2 | Δr4 |
|---|---|---|---|---|
| 1337 | 6.61070 / 6.61018 | 6.61746 / 6.61741 | +0.00676 | +0.00723 |
| 1338 | 6.54910 / 6.54832 | 6.55097 / 6.55132 | +0.00187 | +0.00300 |
| 1339 | 6.55404 / 6.55382 | 6.55516 / 6.55529 | +0.00112 | +0.00147 |
| mean | 6.57128 / 6.57077 | 6.57453 / 6.57467 | **+0.00325 (t +1.84)** | **+0.00390 (t +2.26)**, r8 +0.0043 (t +2.55) |

Worse on every seed; routing is healthier (load 1.454 vs 1.557, drop 2.7 % vs 3.5 %). So the large
Shakespeare gain (t −28) is harness-specific. Together with E11 (the gain is a learning-rate effect at the
injection point) the most likely reading is that, on 300-step char-level training, the injection gain/offset
is the slowest-adapting part of the model and FiLM/fast-affine fixes that; on BPE data the bottleneck is
elsewhere (the 9.7M-param embedding dominates) and FiLM's extra fast degrees of freedom just add noise.
**Status: no verified frontier that passes Tier 2.** ADDFILM stays the Tier-1 reference; L900 (Tier 1 at 3×
steps) will tell whether the Tier-1 effect is early-training acceleration.

### E14 — ADDTAFF30 (linear-in-sinusoidal-t affine, fast LR ×30) — Stage A FAIL (unstable)
Seed 1337: r2 1.70123 (+0.048 vs base). A fast LR on the 16-d sinusoidal features (which include high
frequencies) makes the per-step affine jump between steps; the hidden SiLU layer + normal LR in FiLM is what
keeps the time path smooth. REJECT.

## Track 4 — hybrid blocks (transformer / SSM / diffusion) and their plumbing (user request 2026-12-23)

Screened directly on FineWeb (Tier 2 protocol, seed 1337 first, vs FW_BASE 1337: r2 6.61070, r4 6.61018).
New code in `r5h.py`:
- `SSM`: Mamba-2-style selective SSM mixer in SSD form (in_proj → x, z, B, C, dt; causal depthwise conv4 on
  x; per-head scalar decay a_t = exp(−exp(A_log)·dt_t); y = masked-decay(C·Bᵀ)·dt·x + D·x; y·silu(z) → RMSNorm
  → c_proj). Exact causal (self-check diff 0 at r 1/2/4/8). in_proj/c_proj on Muon, conv/A/dt/D on AdamW.
- Per-layer mixer via `--opt mixers=...` (a = attention, s = SSM, p = parallel attention + SSM summed,
  Hymba-style). MoE/dense MLPs unchanged. Attention value-residual takes its v1 from the first attention layer
  when the prelude is an SSM.
- `diff` loop: diffusion-style denoising core — loop step i sees Gaussian noise σ_i = σ_max·(1 − (i+1)/r) on
  its input in training (annealed to 0 at the last step), with FiLM on σ telling it the noise level; eval is
  noise-free.

Plumbing arms (where the SSM sits relative to the loop):

| arm | mixers (prelude / core×3 / coda) | plumbing question | params |
|---|---|---|---|
| FW_HY_SPRE | s / a a a / a | SSM front-end builds e (the loop's injection) | 3.97M (Tier-1 size) |
| FW_HY_SMID | a / a s a / a | SSM interleaved inside the recurrent core (Jamba-style), so it runs r times | 3.97M |
| FW_HY_PAR | a / p p p / a | attention ∥ SSM in every loop block (parallel heads on the same input) | 4.36M |
| FW_HY_SCORE | a / s s s / a | the whole recurrent core is SSM; attention only outside the loop | 3.92M |
| FW_HY_SCODA | a / a a a / s | SSM read-out after the loop | 3.97M |
| FW_DIFF | add loop + annealed noise + σ-FiLM | loop as a diffusion denoiser | 4.11M |

### E11c — ADDAFF_LR30 Stage B (Tier 1) — VERIFIED on Tier 1 (FineWeb pending)
3 seeds: r1 1.65274 / r2 1.63986 / r4 1.64018 / r8 1.64085 → Δr2 −0.01319 (t −6.7), Δr4 −0.01242
(t −5.1), Δr8 −0.01591 (t −5.7); load 1.280, drop 0.75 %. **384 params** (per-channel scale + shift on the
loop input, AdamW at 30× lr) give 86 % of ADDFILM's Tier-1 gain (−0.0153) at 0.35 % of its params.
Given ADDFILM failed Tier 2, this needs FW_ADDAFF30 before any claim (queued).

## Track 5 — block diffusion (semi-AR) and AR-vs-diffusion at a matched metric (user request 2026-12-23)

`bd.py`: user's option 1. Backbone = r5h looped MoE trunk run causally on the clean sequence (any mixers,
e.g. `a,s,s,s,a` = attention prelude/coda around an all-SSM recurrent core). **State handoff = commit:** a
token in active block b only sees backbone states of positions < bK (the SSM state and attention KV of
committed blocks), exactly what generation would have after committing block b−1. **Diffusion head:** 2
AdaLN(t)-conditioned blocks over the noisy block ([MASK] with prob t), **staircase mask** over
[context states ; noisy tokens] (context < block start, bidirectional inside the block; `--head-mask causal`
= causal inside the block as the mask ablation). Tied lm_head. **Objective/metric:** MDLM continuous-time
ELBO with α_t = 1 − t: per block (1/t)·Σ_masked CE; its expectation upper-bounds −log p(block | past), so
the per-token bound is directly comparable with AR NLL. Eval = unbiased MC with 4 stratified t per block
(backbone run once). **K=1 reduces exactly to AR** (same params/FLOPs, objective = exact NLL), so
`BD_*_K1` is the matched AR control for every `BD_*_K4/K16` arm.
Self-checks: block-causal leak test diff 0 (changing later blocks leaves earlier blocks' terms unchanged),
finite grads. Params: Tier-1 size 5.19M (backbone 4.00M + head 1.19M); FineWeb 14.75M.
Not built yet: the S-step generation loop itself (not needed for the likelihood comparison); options 2
(MAR-style continuous diffusion head) and 3 (MDLM with bidirectional SSM) follow after option 1's screen.

| arm (FineWeb, seed 1337) | backbone | K | head mask | question |
|---|---|---|---|---|
| FW_BD_HY_K4 | a,s,s,s,a | 4 | staircase | main design |
| FW_BD_HY_K1 | a,s,s,s,a | 1 | — | matched AR control (same params/FLOPs) |
| FW_BD_TF_K4 / FW_BD_TF_K1 | all attention | 4 / 1 | staircase | SSM-hybrid vs pure transformer backbone |
| FW_BD_HY_K4CI | a,s,s,s,a | 4 | causal inside block | masking plumbing |
| FW_BD_HY_K16 | a,s,s,s,a | 16 | staircase | block size |

### E15 — L900: Tier 1 at 3× training length (seed 1337) — **the FiLM gain is early-training acceleration only**

| step (of 900) | L900_BASE r2 | L900_ADDFILM r2 | Δ |
|---|---|---|---|
| 300 (peak LR) | 1.71102 | 1.69915 | −0.0119 |
| 600 | 1.57200 | 1.57207 | +0.0001 |
| 720 (decay start) | 1.54204 | 1.53935 | −0.0027 |
| 900 (final) | 1.46112 | 1.46273 | **+0.0016** (r4 +0.0009, r8 +0.0031) |

At 900 steps the base has caught up and is marginally ahead. Combined with E11 (the gain is a learning-rate
effect at the loop input) and the FineWeb failure, ADDFILM / fast-affine make the injection adapt sooner but
do not improve the trained model. **Methodology consequence:** the 300-step Tier-1 harness rewards
optimisation-speed tricks; any future Tier-1 screen must be checked at ≥900 steps (or go straight to FineWeb)
before it counts. All Tier-1 "wins" in this log (ODEF, ADDFILM, ADDAFF_LR30, FDSM) are therefore unconfirmed
as model improvements. Note r8 > r4 again at 900 steps for both arms (1.46098 vs 1.46111 base: flat).

### E16 — first block-diffusion pair on FineWeb (seed 1337, hybrid a,s,s,s,a backbone + 2-layer head)

| arm | K | val NLL bound r2 / r4 (step 300) | step 600 r2 / r4 | drop | train s |
|---|---|---|---|---|---|
| FW_BD_HY_K4 | 4 | 7.68703 / 7.68649 | **7.39931 / 7.39945** | 4.0 % | 1690 |
| FW_BD_HY_K1 | 1 (AR-equivalent) | 7.44879 / 7.45092 | **7.12830 / 7.12870** | 4.3 % | 1460 |
| FW_BASE (plain AR r5h, ref.) | — | — | 6.61070 / 6.61018 | 3.5 % | — |

- Block diffusion at K=4 costs **+0.271 nats/token** over its matched K=1 control at equal params/FLOPs.
- But the K=1 control itself is 0.52 worse than plain AR: with the MDLM estimator, K=1 trains on the exact
  AR target only through a masked-with-prob-t, (1/t)-weighted Monte Carlo — on average half the tokens give no
  gradient and the rest are re-weighted, a very high-variance estimator of the same loss. So at 600 steps the
  comparison is dominated by estimator variance, not by the diffusion factorisation itself.
- Fix queued: **K1T1** (K=1 trained at t ≡ 1 = exact AR loss in the identical BD architecture, the right
  matched AR control) and **K4CLIP** (train t ∈ [0.3, 0.8], the BD3-LM clipped-schedule variance reduction;
  eval keeps the full unbiased bound). Running now: transformer-backbone pair TF_K4 / TF_K1 (same estimator as
  the hybrid pair, for the SSM-vs-attention backbone question).

### E17 — transformer-backbone pair + exact-AR control (FineWeb, seed 1337, 600 steps)

| arm | backbone | K | train t | bound r2 / r4 | drop |
|---|---|---|---|---|---|
| FW_BD_TF_K4 | transformer | 4 | U(0,1) | 7.31765 / 7.31730 | 4.7 % |
| FW_BD_TF_K1 | transformer | 1 | U(0,1) | 6.99763 / 6.99767 | 3.2 % |
| FW_BD_HY_K4 | a,s,s,s,a | 4 | U(0,1) | 7.39931 / 7.39945 | 4.0 % |
| FW_BD_HY_K1 | a,s,s,s,a | 1 | U(0,1) | 7.12830 / 7.12870 | 4.3 % |
| **FW_BD_HY_K1T1** | a,s,s,s,a | 1 | ≡ 1 (exact AR loss) | **6.68988 / 6.68994** | 0.7 % |
| FW_BASE (plain AR r5h) | transformer | — | — | 6.61070 / 6.61018 | 3.5 % |

Findings (1 seed, screen only):
1. **Estimator variance dominated the earlier gap.** The same hybrid K=1 model trained with the exact loss
   (t ≡ 1) is 0.44 nats better than when trained with the MDLM masked-ELBO estimator. Any K>1 comparison must
   use a variance-reduced schedule (K4CLIP running).
2. **Hybrid 1:3 attention:SSM backbone loses to the pure transformer** under the identical estimator:
   −0.08 (K4) and −0.13 (K1) in favour of TF. So at this scale the answer to "does a 1:3 backbone + 2-layer
   diffusion head beat a pure causal transformer?" is **no** so far.
3. Even the best BD-architecture arm (HY_K1T1, exact AR) is +0.08 over plain AR FW_BASE; FW_HY_SCORE (hybrid AR,
   no head) will separate the backbone cost from the extra-head cost.
4. K=4 vs K=1 at the same estimator: +0.32 (TF), +0.27 (HY) — the parallel-decoding price at 600 steps.

### E18 — schedule clipping and the in-block mask (hybrid backbone, FineWeb seed 1337)

| arm | change vs FW_BD_HY_K4 | bound r2 | Δ vs HY_K4 | drop |
|---|---|---|---|---|
| FW_BD_HY_K4 | — | 7.39931 | — | 4.0 % |
| **FW_BD_HY_K4CLIP** | train t ∈ [0.3, 0.8] | **7.16998** | **−0.229** | 1.9 % |
| FW_BD_HY_K4CI | causal mask inside the active block | 7.48531 | +0.086 | 5.4 % |

- Clipped mask rates cut the K=4 bound by 0.23 nats (eval stays the full unbiased bound), confirming estimator
  variance as the main BD handicap. K4CLIP now sits only +0.04 above the unclipped K=1 control, but still
  +0.48 above the exact-AR K1T1 (6.690).
- **Bidirectional attention inside the block helps** (causal-inside is 0.09 worse): the staircase mask is the
  right plumbing; the model does use the other tokens of the noisy window.
- Queued: TF_K4CLIP and TF_K1T1 (transformer backbone was better in E17) so the final BD vs AR answer is on
  the stronger backbone.

### E19 — block diffusion verdict at 600 steps (FineWeb, seed 1337) + first SSM plumbing screen

| arm | backbone | K | train t | NLL (bound) r2 | Δ vs FW_BASE 6.61070 |
|---|---|---|---|---|---|
| FW_BD_TF_K1T1 | transformer | 1 | ≡1 (exact AR) | 6.65497 | +0.044 (cost of the extra 2-layer head path) |
| FW_BD_HY_K1T1 | a,s,s,s,a | 1 | ≡1 | 6.68988 | +0.079 |
| FW_BD_TF_K4CLIP | transformer | 4 | [0.3,0.8] | 7.12423 | +0.514 |
| FW_BD_HY_K4CLIP | a,s,s,s,a | 4 | [0.3,0.8] | 7.16998 | +0.559 |
| FW_BD_HY_K4 | a,s,s,s,a | 4 | U(0,1) | 7.39931 | +0.789 |
| FW_BD_HY_K16 | a,s,s,s,a | 16 | U(0,1) | 7.40338 | +0.793 |
| FW_HY_SPRE (AR, SSM prelude) | s,a,a,a,a | — | — | 6.61178 | +0.001 (flat) |

Verdict for the user's option-1 question (1 seed, 600 steps, ~15M params):
- **No: a 1:3 attention:SSM backbone + 2-layer block-diffusion head does not beat a pure causal transformer.**
  On a matched per-token NLL (exact for AR, ELBO upper bound for BD), the best block-diffusion arm
  (TF_K4CLIP) is +0.47 nats over its exact-AR twin and +0.51 over plain AR. The SSM hybrid costs a further
  0.035–0.05 in every pairing.
- K=16 ≈ K=4 (unclipped): once the model must predict >1 token in parallel, the block size barely matters at
  this scale; the jump is K=1→K=4.
- This matches the literature: BD3-LM closes most but not all of the gap to AR only with long training;
  the benefit of BD is parallel decoding speed, not likelihood.

## Track 6 — options 2 (MAR head) and 3 (MDLM), built 2026-12-24

**Option 3, `mdlm.py`:** the r5h trunk with `opts bidir=1`, so attention has no causal mask. Each SSM mixer becomes Hydra-lite bidirectional: a forward scan plus a scan of the reversed input, with shared parameters, summed. There is AdaLN timestep conditioning (scale/shift/gate, zero-init) on both sub-layers of every block. The loss is the MDLM continuous-time ELBO, (1/t)·Σ over masked tokens of CE, divided by T. Its value is an upper bound on per-token NLL, so it is directly comparable to AR NLL. Eval uses 8 stratified t samples.
- r5h changes are opt-in only: the `bidir` flag, `Block.cond`/`ada` hooks, and `.ada.` params routed to AdamW. The default forward was verified bit-identical to the previous r5h for the a / a,s,s,s,a / a,p,p,p,a mixers.
- Self-checks: the clean token at masked positions does not leak; perturbing the last token changes the first position's term (bidirectionality is on); AdaLN receives gradient.

**Option 2, `mar.py`:** a causal r5h backbone produces z_j. A MAR-style MLP head (3 AdaLN residual blocks, conditioned on z_j + t_emb) denoises the next token's continuous latent y = rms_norm(wte[x_{j+1}]) (stop-grad) along the rectified-flow path x_τ = (1−τ)ε + τy, with 4 τ per token.
- Parameterisations: `--param v` (velocity y−ε) or `--param eps` (noise).
- Readout is softmax(s·W·ŷ) over the tied embeddings. It is trained by CE on the one-step clean estimate (`--ce-lam`; 0 means pure MAR, where CE only trains s).
- Metric: −log of the mean over M=4 sampled 8-step Euler ODE trajectories of p(target). In expectation this over-estimates the decoder's NLL, so it is conservative and comparable.
- Head adds 1.01M params. Causal prefix check diff is 0, and init NLL is 10.94 (ln V = 10.83).

Queued FineWeb arms (seed 1337, 600 steps): MDLM_TF, MDLM_HY (bidirectional a,s,s,s,a), MDLM_TF_NOADA, MAR_V, MAR_EPS, MAR_V_CE0.

### E20: SSM plumbing screens on FineWeb (AR, add loop, seed 1337, 600 steps; FW_BASE r2/r4 = 6.61070 / 6.61018)

| arm | mixers | r2 | r4 | Δr2 | Δr4 | train s |
|---|---|---|---|---|---|---|
| FW_HY_SPRE | s,a,a,a,a (SSM prelude) | 6.61178 | 6.61219 | +0.0011 | +0.0020 | 1264 |
| FW_HY_PAR | a,p,p,p,a (parallel attn+SSM in loop) | 6.61287 | 6.61185 | +0.0022 | +0.0017 | 1456 |
| FW_HY_SMID | a,a,s,a,a | 6.61861 | 6.61877 | +0.0079 | +0.0086 | 1253 |
| FW_HY_SCODA | a,a,a,a,s | 6.62292 | 6.62251 | +0.0122 | +0.0123 | 1116 |
| FW_HY_SCORE | a,s,s,s,a (1:3 loop) | 6.66069 | 6.66058 | +0.0500 | +0.0504 | 1110 |

- No SSM placement beats pure attention at this scale. Replacing loop attention with SSM costs the most (SCORE +0.05). Parallel Hymba-style plumbing and an SSM prelude are about neutral, and PAR is 15 % slower. Not promoted.
- This separates the block-diffusion costs. The hybrid backbone alone costs +0.050 (SCORE). The BD extra head path costs a further +0.029 (HY_K1T1 6.690 vs SCORE 6.661) for the hybrid and +0.044 for the transformer.

### E21: first MDLM and MAR arms (FineWeb, seed 1337, 600 steps)

| arm | metric | step 300 r2 | step 600 r2 / r4 | Δ vs FW_BASE | drop |
|---|---|---|---|---|---|
| FW_MDLM_TF (bidirectional attn, AdaLN) | ELBO bound | 7.46037 | **7.15349 / 7.15565** | +0.543 | 6.9 % |
| FW_MAR_V (velocity head, one-step CE) | sampled NLL (M=4, 8 steps) | 8.23188 | 8.73134 / 8.73096 | +2.12 | 2.4 % |

- **MDLM** reaches 7.15. That is about the same as the best block-diffusion arm (BD_TF_K4CLIP 7.12) and better than unclipped BD K=4 (7.32). Full-sequence masked diffusion and K=4 block diffusion pay a similar price at 600 steps, about +0.5 nats over AR. Router drop is high (6.9 %).
- **MAR_V gets worse with training** (8.23 at step 300, 8.73 at step 600), while its train one-step CE is about 1.9, far below AR.
  - Diagnosis: the one-step estimate ŷ = x_τ + (1−τ)v̂ contains y itself as τ→1. So CE on it is easy, and it pushes the readout temperature s up.
  - Sampled endpoints from noise are far less accurate, so the over-sharp readout gets punished more and more.
  - This is a train/eval mismatch, not a metric bug.
- Fix queued: **FW_MAR_V_ODECE** puts the CE on the actual 8-step sampled endpoint, so training optimises exactly what is scored. MAR_EPS (same one-step CE) and MAR_V_CE0 (pure MAR) are still in the queue as references.

### E22: MDLM hybrid, MAR parameterisation, and training through the sampler (FineWeb, seed 1337, 600 steps)

| arm | step 300 r2 | step 600 r2 / r4 | Δ vs FW_BASE 6.6107 | drop | train s |
|---|---|---|---|---|---|
| FW_MDLM_HY (bidirectional a,s,s,s,a) | 7.70021 | 7.45582 / 7.45590 | +0.845 | 9.1 % | 1247 |
| FW_MAR_EPS (noise prediction, one-step CE) | 7.92870 | 7.92251 / 7.92355 | +1.31 | 2.1 % | 1588 |
| **FW_MAR_V_ODECE** (velocity, CE through the 8-step sampler) | 7.14789 | **6.82789 / 6.82723** | **+0.217** | 2.5 % | 2042 |

- **CE through the sampler fixes MAR:** 8.73 → 6.83, so the one-step-CE miscalibration (E21) was the whole problem. MAR_V_ODECE is the best non-AR arm of the project, at +0.22 vs AR compared with +0.51 for the best block diffusion and +0.54 for MDLM. It is still worse than AR, and 22 % slower per step.
- Noise prediction with one-step CE plateaus (7.93 → 7.92). It avoids the velocity arm's degradation but is still far off.
- The bidirectional SSM hybrid hurts MDLM a lot (+0.30 vs TF MDLM), with high router drop (9 %). That is consistent with E17/E20: at this scale, SSM mixers lose to attention everywhere.
- Pending: MDLM_TF_NOADA (is AdaLN needed?) and MAR_V_CE0 (pure MAR reference).

### E23: AdaLN ablation for MDLM, pure MAR, and the latent diffusion loop (FineWeb, seed 1337)

| arm | r2 | Δ vs reference | note |
|---|---|---|---|
| FW_MDLM_TF_NOADA | 7.16822 | +0.015 vs MDLM_TF (7.15349) | AdaLN helps slightly; one seed, under the noise bar |
| FW_MAR_V_CE0 (pure MAR: FM only, CE trains only s) | 9.87831 (step 300: 9.34) | +3.27 vs AR | fails; gets worse with training, like MAR_V |
| FW_DIFF (annealed-noise latent loop, AR) | 6.61662 | +0.006 vs FW_BASE | flat or worse; not promoted |

- Pure flow matching on embedding latents does not yield a usable token distribution at this scale. The head reaches a decent FM loss but its samples fall between embeddings. This is the known failure mode of continuous diffusion for discrete text without a rounding/CE signal (cf. Diffusion-LM).
- Queued: MAR_V_ODECE with 1 and 16 sampler steps (train = eval). This tests whether more denoising steps actually help (test-time scaling) or whether the 8-step head is just a noisy AR head.

### E24: last FineWeb Stage-A screens + MAR sampler steps (seed 1337, 600 steps; FW_BASE r2/r4 6.61070 / 6.61018)

| arm | r2 | r4 | r8 | Δr2 | Δr4 | verdict |
|---|---|---|---|---|---|---|
| **FW_ADDAFF30** (fast affine loop-step conditioning, 384 params, lr ×30) | 6.60428 | 6.60351 | 6.60347 | **−0.0064** | **−0.0067** | Stage A pass → 3 seeds + 1500-step check |
| FW_ODEF (ODE_FLOW loop) | 6.61241 | 6.61118 | 6.61094 | +0.0017 | +0.0010 | flat |
| FW_FDSM (FiLM + latent DSM 0.1) | 6.61320 | 6.61350 | 6.61376 | +0.0025 | +0.0033 | flat/worse |
| FW_ADDFILM (ref, from E15) | 6.61746 | 6.61741 | | +0.0068 | +0.0072 | fail |

MAR head, number of sampler steps (train = eval, CE through the sampler):

| steps S | 1 | 8 | 16 |
|---|---|---|---|
| sampled NLL r2 | **6.77456** | 6.82789 | 6.83647 |

- **More denoising steps make the MAR head worse.** S=1 is a single head pass on pure noise, so it is just a noisy AR head, and it is the best. The flow/diffusion part adds nothing on top of the AR backbone here. Option 2's remaining +0.16 vs AR is the cost of the noise input and the cosine readout.
- ADDAFF30 is the only FineWeb candidate so far that beats the baseline. Given the Shakespeare L900 finding (fast affine and FiLM help early, then fade), it is being checked with seeds 1338/1339 at 600 steps and with a 1500-step paired run against a 1500-step base.

### E25: FW_ADDAFF30 Stage B on FineWeb (3 paired seeds, 600 steps)

| seed | Δr2 | Δr4 |
|---|---|---|
| 1337 | −0.00642 | −0.00667 |
| 1338 | −0.00872 | −0.00805 |
| 1339 | −0.00056 | −0.00047 |
| **mean (t, n=3)** | **−0.00523 (t −2.15)** | **−0.00506 (t −2.17)** |

MoE health matches the base: load 1.541 vs 1.557, drop 3.8 % vs 3.5 %. The arm adds 384 params and no measurable overhead.
- **Stage B not passed:** |t| = 2.15 is below the 2.5 bar, and seed 1339 shows no gain. The sign is consistent (3/3 negative), so power is being increased with seeds 1340/1341 for both arms, alongside the 1500-step pair (running).

### E26: FRONTIER_1 = ADDAFF30 (verified on FineWeb)

**5 paired seeds, 600 steps:**

| seed | 1337 | 1338 | 1339 | 1340 | 1341 | mean | t (n=5) |
|---|---|---|---|---|---|---|---|
| Δr2 | −0.00642 | −0.00872 | −0.00056 | −0.01211 | −0.00736 | **−0.00703** | **−3.73** |
| Δr4 | −0.00667 | −0.00805 | −0.00047 | −0.01135 | −0.00687 | **−0.00668** | **−3.79** |

**1500-step paired run (seed 1337; each arm has its own 1500-step WSD schedule):**

| step | 300 | 600 | 900 | 1200 | 1500 |
|---|---|---|---|---|---|
| Δr2 | −0.0185 | −0.0220 | −0.0108 | −0.0138 | **−0.0123** |

Final r2: 6.28471 vs 6.29699.
- **Stage B passed:** |t| > 2.5 at r2 and r4, with 5/5 seeds negative. MoE health matches the base, and the arm adds 384 params and zero FLOPs. Unlike the Shakespeare L900 result, **the gain persists at 2.5× the training length** (−0.012 at 1500 steps). The second 1500-step seed (1338) is queued.
- **What it is:** u = inj_norm(h + e) ⊙ (1 + s) + b, with s and b in R^C zero-init and trained by AdamW at 30× the base LR. inj_norm already has a learnable gain, so s only reparameterises it, and b adds the shift RMSNorm lacks.
- **Hypothesis:** the gain comes from fast adaptation of the loop-injection scale/offset, not from the parameterisation. Diagnostic arms queued:
  - INJLR30: no new params, inj_norm.weight in the 30× group.
  - SHIFT30: bias only.
  - SCALE30: scale only.
  - NORMLR30: every RMSNorm gain at 30×. This tests whether all norm gains are simply under-trained at LR 1e-3.
- r5h change (opt-in only): `opts fast_names` routes the named params into the fast AdamW group.

## Track 7: hybrid combinations (user request, 2026-12-24). Queued after the E26 ablations.
FineWeb, seed 1337, 600 steps. Each arm is compared with its parent.
- FRONTIER_1 (add_aff, aff_lr 30) + SSM: AFF_SPRE (s,a,a,a,a), AFF_PAR (a,p,p,p,a), AFF_SPAR (s,p,p,p,a).
- MAR 1-step CE-through-sampler head: + FRONTIER_1, + parallel attention+SSM, + SSM prelude.
- Block diffusion K4CLIP and MDLM: each with + parallel attention+SSM and + FRONTIER_1.
All configs pass their self-checks (causality / block-causality / bidirectionality, finite grads).

### E27: why FRONTIER_1 works, and a bigger effect (FineWeb, seed 1337, 600 steps; FW_BASE r2 6.61070)

| arm | what is fast (AdamW lr ×30) | r2 | r4 | Δr2 |
|---|---|---|---|---|
| FW_ADDAFF30 (FRONTIER_1) | new scale s + new shift b on the injection | 6.60428 | 6.60351 | −0.0064 |
| **FW_ADDSHIFT30** | new shift b only | **6.60414** | 6.60330 | **−0.0066** |
| FW_ADDSCALE30 | new scale s only | 6.61274 | 6.61183 | +0.0020 |
| FW_INJLR30 | existing inj_norm gain, no new params | 6.61094 | 6.61025 | +0.0002 |
| **FW_NORMLR30** | **every RMSNorm gain** (ln_1, ln_2, inj_norm, ln_f), no new params | **6.59304** | **6.59288** | **−0.0177** |

- **FRONTIER_1 is entirely the shift.** A learned bias on the loop injection, which RMSNorm cannot express, gives the full gain. Scale, or a fast LR on the existing injection gain, gives nothing.
- **A separate, larger effect:** putting every norm gain in a 30× LR group gives −0.018 with zero new params, which is 2.7× FRONTIER_1. Interpretation: at AdamW 1e-3 with WSD over 600 steps, RMSNorm gains (init 1) barely move from 1. Production trains them in the same 1e-3 AdamW group as embeddings, so they are effectively frozen early in training.
- Queued with priority: NORMLR30 seeds 1338–1341 (Stage B), NORMSHIFT30 (both mechanisms combined), and an LR sweep at ×10 and ×100.

## E28 — NORMLR30 Stage B PASSED → FRONTIER_2 (2026-12-24)
All RMSNorm gains (ln_1, ln_2, inj_norm, ln_f) in a fast AdamW group at 30× lr; no new params, no compute overhead.
5 paired seeds (1337–1341), 600 steps FineWeb:
- Δr2 per seed: −0.01766, −0.02649, −0.01061, −0.03138, −0.02677 → mean **−0.02258, t −6.06**
- Δr4: mean **−0.02182, t −6.22**
That is 3.2× the FRONTIER_1 effect (−0.0070). Promoted to FRONTIER_2.
FRONTIER_1 (ADDAFF30) at 1500 steps, seed 1338: r2 6.23115 vs base 6.25178 → **Δ −0.0206** (seed 1337: −0.0123). The gap grows with training, it does not wash out.
Next: 1500-step NORMLR30 seeds 1337/1338; NORMSHIFT30 (norms + shift), NORMLR10/100 sweep running; then Track 7 hybrid combos.

## E29 — Mid-run switch test design (Run 5 is already 2700 steps in) (2026-12-24)
The user can't restart Run 5, so the norm LR change can only land at a resume. r5h.py additions (all opt-in, default path verified bit-identical):
- `switch_step=N`: the fast group trains at the base lr until step N, then at lr×aff_lr. Same AdamW moments, same batches and r sequence, so this equals "resume from the step-N checkpoint with the new LR and the optimizer state kept". (Production note: a new param group changes the optimizer state_dict layout, so production would load the state, then split the norm params into a new group.)
- `switch_ramp=R`: linear ramp of the multiplier from 1× to the target over R steps.
- `trace_from/trace_to`: per-step train CE, MoE load max/mean, lb, drop, router entropy. Default window is sw−20..sw+150.
- `evals_at`: extra val evals. Defaults are sw+30 and sw+100.
- `stop_at`: end early without changing the LR schedule. Used for cheap baseline traces.
- Check (Shakespeare, 60 steps): switch_step=1000 gives the same values as the baseline to 5 dp. With switch_step=40 the curve is identical up to step 39, then diverges (2.311 vs 2.338).
Switch points, harness 1500 steps (warmup 120, decay at 1200):
- A = step 225. That is ~9% of the stable phase, matching Run 5 at step 2700 ((2700−715)/(22888−715) = 9%).
- B = step 600 (44% of the stable phase), standing in for a later resume.
Arms: SWA30 and SWB30 on seeds 1337/1338/1339 against FW1500_BASE (BASE_1339 is new), plus SWB30R (100-step ramp) and SWB10 on seed 1337. Paired baseline traces come from FW750_BTRACE (stop_at 750).
Caveat: the harness AdamW lr is 1e-3 while production is 4e-4, and Run 5 runs ~19× more steps. Norm gains in Run 5 have far more total movement available, so the gain could be short-horizon. FW1500_NORMLR30 vs the 600-step Δ tests that.
Also added (opt-in, unused here; the published-tricks track moved to a cloud thread): Polar Express NS (`polar`), NorMuon (`normuon`), cautious WD on Muon (`cwd`), 1-sqrt cooldown (`cooldown=sqrt`), logit softcap (`softcap=C`), all gated by `tricks_from`.
