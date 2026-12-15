# C4 — Native-Source Gap Diagnosis (CPU-first feasibility)

**Status:** proposed analysis — **no new GPU spend authorised** for C4 at this stage.  
**Existing design:** `configs/C4_native_gap.yaml`, `xscale/c4_methods.py` (ready, not executed on GPU).  
**This note:** what we can already conclude from frozen E1 caches, and which tests still need GPU.

---

## 1. Phenomenon (verified from `results/E1`)

Define \(G = \mathrm{KL}(p_T\|p_S) - \mathrm{KL}(p_T\|q_k)\). Positive \(G\) would mean the stitch beats the native source.

| Observation | Evidence |
|---|---|
| \(G < 0\) for **all 16** primary source×depth KL cells (70m/160m/410m-deduped/410m-seed1 × k∈{6,12,18,24}, seed 0) | Raw recomputation 2026-12-15 |
| Best small-source stitch still far from source: 70m k18 stitch KL≈1.535 vs source≈0.830; 160m k18≈1.033 vs 0.474 | seed-0 cells |
| Train-to-source terminal maps (`klsrc`) still have large KL to source: **0.890** (70m), **0.711** (160m), **0.483** (410m-deduped) | `*_k24_klsrc_s0.json` |
| Identity maps catastrophically fail even at equal width | `id` cells |
| Self-stitches from random early layers are poor; deeper self-KL climbs | `self*` cells |

**Implication:** Failure is not only “wrong depth.” Even a map *optimized to imitate the source through the target head* cannot recover the source distribution. That implicates the **source→target head/norm interface** and/or **capacity/underfitting**, not merely injection depth.

---

## 2. Hypotheses ranked by CPU feasibility

| # | Hypothesis | CPU / cached test | Needs GPU? | Existing artifacts |
|---|---|---|---|---|
| H1 | **Output-head mismatch** — target `lm_head` cannot express source logits from mapped residuals | Compare `klsrc` KL(source‖q) vs KL(target‖q); rank correlation of source vs stitch logits on cached eval if maps regenerated | Full C4 calibrated/lowrank needs GPU | `klsrc` JSONs; maps not in git |
| H2 | **Residual scale / LN mismatch** — post-map activations hit wrong scale for target LN | Offline: compare residual RMS of mapped vs native \(R_k\) if c5 tensors exist; otherwise regenerate on CPU for 70m self / tiny budgets | Optional GPU for full depth sweep | Partial: R²/CKA in JSON; no full tensors in git |
| H3 | **Training objective mismatch** — KL-to-target pulls away from source | Already: `kl` vs `klsrc` vs `mse` cells | No | E1 tables H-objective |
| H4 | **Underfitting / map capacity** — affine insufficient | CPU: ridge vs longer Adam already in R1; low-rank + nonlinear needs GPU for fair KL eval through 410m | Yes for C4 `native_lowrank` / nonlinear | R1 long cells |
| H5 | **Calibrated native source** closes part of gap via temperature | Closed-form/grid τ on **existing** source & target logit streams if re-extracted; or small CPU recompute on 70m | Preferred CPU; GPU optional | Design in `c4_methods.calibrated_source` |
| H6 | **Zero-init low-rank logit correction** on native source | Requires training + target KL eval → GPU for 410m at full protocol | **Yes** (C4 phase) | Code ready; not run |
| H7 | **Spurious pairing** — any structured map helps | Shuffled pairing control | GPU for fair stitch control; CPU smoke on tiny models done in unit tests | `make_shuffled_permutation` |
| H8 | **Equal-size / width controls** | Already negative for siblings | No | E1 equal-size cells |

---

## 3. What existing cached results already say

1. **Head interface is implicated (H1):** `klsrc` KL to source remains 0.48–0.89 nats after dedicated training. A perfect affine residual→target-head path would drive this near 0 if the head were an invertible linear read of the source final state in the target basis. Residual nonzero ⇒ either non-affine need, norm nonlinearity, or irreducible head mismatch.
2. **Objective matters (H3):** At k=12, KL-trained maps beat MSE by factor ~1.30–1.35 — but still lose to native source. Better functional fit ≠ beating source.
3. **Geometry ≠ function (RQ link):** High terminal CKA/\(R^2\) coexists with worse functional KL than interior depths for small sources — so “make it more similar” is the wrong sole objective for usability.
4. **Shuffled / identity (H7):** Identity equal-width maps explode KL; any positive C4 stitch must beat shuffled control, not merely beat identity.

---

## 4. Feasibility matrix (authorised now vs later)

### Authorised now (CPU / no new spend)
- Offline digestion of all `klsrc`, `mse`, `kl`, `id`, self cells → gap tables (script: `xscale/analyze_c4_cached.py`)
- Tiny-model unit tests of calibrated temperature and low-rank zero-init algebra (already partially covered)
- Analytical break-even: even if G became slightly positive, drafting requires acceptance gain covering upper-layer verify cost (see CM3 doc)
- Literature comparison notes for head-stitch / ventriloquist-style readouts (no novelty claim)

### Requires additional GPU (not authorised now)
- Full `calibrated_source` / `native_lowrank` / `shuffled_control` matrix in `configs/C4_native_gap.yaml` (option_12 ≈ ₹302; option_36 ≈ ₹906)
- Nonlinear maps through frozen 410m upper blocks at E1 protocol
- Regeneration of full logit streams for all eval sequences if maps cannot be refit on CPU within time

### Optional cheap CPU recompute (still no cloud GPU)
- Re-fit `klsrc` for `70m→410m` k=24 on local CPU to recover maps and inspect residual logit error structure (hours, not ₹ cloud) — PI call

---

## 5. Decision rule for later C4 GPU (when authorised)

Run `option_12` first (seed 0):
1. If **calibrated_source** alone closes most of G → primarily calibration / sharpness.  
2. If only **native_lowrank** helps → preserving native logits + small correction is the right inductive bias; report as engineering finding, not proof that the head caused all loss.  
3. If **shuffled_control** matches stitch → functional gains were spurious.  
4. If none approach native source → gap is structural; CM3 predictive objectives become higher priority than deeper stitching.

---

## 6. Cheapest separating diagnostic (ordered)

Run offline first (`analyze_c4_cached`); escalate only as needed:

| Step | Separates | Cost |
|---|---|---|
| 1. Read `klsrc` KL(source‖q) | Head/norm mismatch vs “map never tried to match source” | ₹0 |
| 2. Compare mse / kl / 600-step | Inadequate optimization vs structural | ₹0 |
| 3. Identity & equal-size cells | Incompatible geometry / width | ₹0 |
| 4. CPU temperature calibration on re-extracted logits | Sharpness vs representation | local CPU |
| 5. Residual RMS mapped vs native (need maps) | Scale / LN mismatch | local CPU or GPU |
| 6. `native_lowrank` / shuffled (C4 config) | Affine capacity vs spurious fit | GPU when authorised |

**Proceed to a new drafting architecture only if** steps 1–4 show the gap is not merely calibration/underfit **and** a proposal beats native source on on-policy overlap (see SCIENTIFIC_REVIEW_v1.1.md §C).

---

## 7. Commands (CPU diagnosis only)

```bash
# Offline gap tables from frozen E1 JSON (no model download required)
uv run python -m xscale.analyze_c4_cached --out runs/c4_cached_cpu/gap_report.md

# Unit-level C4 helpers (no HF weights)
uv run pytest tests/test_models_and_guards.py -k shuffled
uv run pytest tests/test_cm3_cpu.py -k c4
```
