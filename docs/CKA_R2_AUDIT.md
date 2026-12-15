# CKA / R² Implementation Audit (C0+C1 freeze support)

**Status:** Review for proposed C0+C1 freeze — not a scientific result.  
**Code:** `xscale.common.linear_cka`, `xscale.run_cell` eval block, `xscale.analyze_c5` offline variants.

---

## 1. What is computed

| Metric | Definition in code | Tokens |
|--------|--------------------|--------|
| `r2_heldout` | \(1 - \|Y-P\|^2 / \|Y-\bar Y\|^2\) on **eval** activations | All eval positions (excl. anchor) |
| `r2_dim_mean` | Mean per-dimension R² on eval | Same |
| `cka` | Linear CKA(`X`, `Y`) raw source vs target residual | Subsample 4000 tokens, fixed RNG seed 0 |
| `cka_mapped` | Linear CKA(`P`, `Y`) mapped vs target | Same subsample |
| `cka_post_norm` / `cka_mapped_post_norm` | vs final LN/RMS state | Same |

Fit tokens are **not** used in these eval metrics. The affine map is frozen before eval.

---

## 2. Leakage checklist

| Risk | Status | Notes |
|------|--------|-------|
| Train/eval document overlap | **Mitigated** | Pile fit `[0,5000)`, eval `[5000,10000)` |
| Fitting map on eval KL then reporting that KL as held-out | **Mitigated** | Map fit uses `fit` only; eval loop is `torch.no_grad` on frozen map |
| CKA/R² on fit set labeled as held-out | **Mitigated** | Eval block uses `evs` eval sequences |
| Future-token features in map inputs | **Mitigated for stitch** | Teacher-forced residuals on true prefix; no gold future tokens as map *inputs* |
| Selecting depth by max CKA then claiming unbiased D_k | **Forbidden by design** | C1 depths predeclared `{12,16}`; use `prespecified_geo_func_contrast` |
| Wiki “transfer” contaminated by pile fit | **Independent corpus** | WikiText-103 test is separate HF revision |

**Genuine independent transfer test for C1:** primary D12 on held-out **pile eval**; WikiText is a **domain-shift** check, not a second fit. Do not pool pile+wiki for the primary endpoint.

---

## 3. Finite-sample bias

- **Linear CKA** with \(n=4000\) tokens is a biased estimator of population HSIC ratios when dimensions are large relative to \(n\) (Pythia widths: 160m \(d=768\), 1b \(d=2048\)). Debiasing is **not** applied; report as descriptive similarity, not a calibrated population parameter.
- **Whitened CKA** (`analyze_c5.whitened_cka`) reduces scale domination but adds regularization (`eps=1e-4`); still finite-sample biased.
- **R²** on high-\(d\) residuals with affine maps can look optimistic if compared across mismatched widths without ridge; we log both pooled and per-dim means.
- Offline ridge **refit** R² in `analyze_c5` is diagnostic only — **not** the primary C1 endpoint.

---

## 4. Shared-token effects

- CKA subsample uses the **same** token index permutation (seed 0) for X, Y, P — correct for paired comparison, but tokens are **not** independent (within-sequence temporal dependence). Effective sample size ≪ 4000.
- Sequence-level KL means average within-sequence positions then across sequences — dependence remains; bootstrap CIs are sequence-stratified in E1 analysis.
- **Do not** treat CKA token subsample uncertainty as seed-level uncertainty.

---

## 5. Geometry–function claims (rules)

1. **Primary C1 endpoint is D12**, not CKA or R².  
2. Geometry may be summarized at the **same predeclared depths** as function.  
3. Dissociation claims must use `xscale.dissociation.prespecified_geo_func_contrast(geometric_k=16, functional_k=12)`, **not** post-hoc `argmax_k CKA` vs `argmin_k KL` over an open sweep.  
4. Peak markers in `analyze_c5` (`peak_cka_k`, `dissociated_peak`) are **exploratory** when depths > predeclared pair; for C1 with only `{12,16}` they coincide with the prespecified contrast.

---

## 6. Residual risks accepted for C0+C1

- No unbiased CKA estimator.  
- Shared within-sequence tokens inflate confidence if misread as IID.  
- Teacher-forced eval understates on-policy drafting error (explicitly not a latency/specdec claim).

---

## 7. Verdict for freeze

Safe to freeze **metric definitions and evaluation splits** as implemented, with the scientific constraints above. C0 must still pass hash+tolerance parity before any C1 spend.
