# CM3 — Predictive Latent Architecture (Proposed)

**Status:** proposed design + lightweight CPU reference implementation. **Not frozen.** Do not claim novelty before completing the literature audit below.  
**Budget ceiling for a future pilot:** ₹250, reusing cached representations where possible.  
**Scientific vs systems:** Representation-science endpoints (KL, \(D_k\), CKA, anti-collapse) are distinct from end-to-end drafting latency claims.

---

## 1. Research question

Can an adapter trained to **predict future computational representations** outperform conventional representation matching under **equivalent computational budgets**, with **identical accessible information at inference**, **no future-token leakage**, and a **frozen target**?

---

## 2. Conditions (A–F)

| ID | Condition | Train target | Inference inputs |
|---|---|---|---|
| **A** | MSE hidden-state prediction | \(\|z - R_k^T\|^2\) (or final-norm state) | Source features from current prefix only |
| **B** | Output-distribution KL | \(\mathrm{KL}(p_T\|q)\) through frozen upper blocks / head | Same |
| **C** | JEPA-inspired predictive latent | Predict **target latent** (EMA/stop-grad encoder of future *target* states computed offline on true prefixes — **not** on draft tokens) | Same; predictor never sees future tokens |
| **D** | Combined latent + functional | Weighted C + B | Same |
| **E** | Native source baseline | — | Source logits |
| **F** | Parameter-matched conventional draft head | KL or CE to target tokens with same param count as C/D | Source features → vocab (no target upper blocks) |

**Single-layer vs multi-layer source features:** both allowed as a predeclared factor; multi-layer concatenation must match parameter budgets via reduced width or low-rank factors.

**Anti-collapse (required for C/D):** track predictor output variance, cosine to EMA target, and a variance floor / VICReg-style penalty if variance collapses. Collapse ⇒ fail the run, do not interpret as positive.

---

## 3. Leakage and information rules

1. At inference, adapters may use only **already-observed prefix** source states (and optionally previously accepted tokens after verification — standard draft cache).  
2. Offline labels for C may use target states on the **true prefix** (teacher-forced representation labels). That is supervision leakage into *training*, not into *inference*.  
3. Never train on target states computed from **unverified draft tokens** if claiming deployable drafting.  
4. Target model weights stay frozen.  
5. Speculative verification, if measured, must use **exact** target forward on the draft prefix (Leviathan/Chen semantics): accept with \(\min(1, p/q)\); reject resample from \((p-q)_+\). Cosine agreement is not a verifier.

---

## 4. FLOP accounting

### Training
Per step, log: source forward FLOPs (shared), label extraction FLOPs (target forward — training-only), adapter FLOPs, and which of these count toward the **matched budget**. Fair comparisons equalize **adapter training FLOPs** and **trainable parameter count**; disclose target-label FLOPs separately.

### Inference
For a draft of length γ with acceptance rate α (estimated):

\[
C_{\mathrm{draft}} = C_{\mathrm{src}} + C_{\mathrm{adapter}}
\]
\[
C_{\mathrm{verify}} ≈ C_{\mathrm{target\_prefill\_or\_extend}}(\text{accepted}+\text{bonus})
\]

Break-even vs target-only decoding for expected tokens/call \(R\):

\[
\frac{C_{\mathrm{target\_only}}}{R_{\mathrm{target}}} > \frac{C_{\mathrm{draft}} + C_{\mathrm{verify}}}{R_{\mathrm{spec}}}
\]

Include **all target upper-layer execution** in \(C_{\mathrm{verify}}\) when the draft is verified by the full target (standard speculative decoding). If using stitch-through-upper-layers as the proposal \(q\), those upper-layer FLOPs belong in **draft** cost, not as free.

**Do not** convert a positive offline \(D_k\) into a latency claim without the latency protocol in §7.

---

## 5. Literature audit checklist (before novelty claims)

Compare proposed CM3 against at least:
- **EAGLE / EAGLE-2 / EAGLE-3** — feature-level autoregression, dynamic trees, multi-layer features, rollout-aware training; EAGLE-3 relaxes feature-regression constraints  
- **Medusa / Lookahead** — multi-head / n-gram drafting  
- **Tandem** — small model attending to large states  
- **I-JEPA** — predictive latent training analogy (vision); not a token verifier  
- **Chen et al. NeurIPS 2025 stitching** — affine cross-scale transfer (CM prior art)  
- Speculative decoding (Leviathan et al.) — verification semantics  

Until this audit is written up with a comparison table (direction of information flow, frozen modules, whether target runs before drafting), CM3 is **architectural exploration**, not a novelty claim.

---

## 6. Pilot design (₹250 ceiling)

**Hardware:** JarvisLabs A100 40GB @ ₹84.24/h + 18% GST = **₹99.40/h** compute; storage ₹1.30/h per 100 GB (checked 2026-12-15).  
**₹250 ≈ 2.3 h** compute + storage margin → tiny pilot only.

Recommended pilot (PENDING-PI):
- Reuse **Pythia-70m → 410m** cached protocol; prefer regenerating only needed residual dumps once  
- Depths: predeclared `{18, 24}` only (no peeking)  
- Seeds: `{0,1}` paired  
- Conditions: A, B, C, E (F if param-match fits time)  
- Metrics: geometric similarity, linear CKA, held-out \(R^2\), target KL, native-source KL, top-1 agreement, draft-acceptance **estimates**, anti-collapse stats  
- Config: `configs/CM3_predictive_latent.yaml`  
- Code: `xscale/cm3_predictive.py` (CPU reference; GPU later)

If infeasible under ₹250 with full 410m: run CPU/tiny synthetic + one GPU hour on 70m→160m only, and report as **architecture smoke**, not a confirmatory study.

---

## 7. End-to-end latency measurement plan (systems; separate from representation science)

Only after a condition beats native source on **on-policy overlap** (not merely offline KL):
1. Fix hardware, dtype, batch=1 and a small batch sweep  
2. Baselines: target-only; native source draft (E); best adapter draft  
3. Warmup; CUDA synchronize; randomized order; ≥3 timed repetitions  
4. Report p50/p95 latency, accepted tokens/call, memory, draft vs verify time split  
5. Claim acceleration **only** if end-to-end latency beats the best applicable baseline with uncertainty  

X3 already shows formula error and preserves the **negative drafting** lesson for stitched proposals that lose to native source.

---

## 8. Relation to E1 negatives

E1 established \(G<0\) for affine stitches. CM3 asks whether a **different objective** (predictive latent) changes that under matched budgets. A null result is informative for RQ3. A positive offline KL that still loses to native source (E) remains a representation finding, not a systems win.
