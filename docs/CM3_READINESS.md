# CM3 Readiness — Predictive Latent Architecture

**Status:** CPU reference + feasibility design ready; **GPU pilot not authorised**.  
**Ceiling (exploratory):** ₹250 all-in if PI later approves.  
**Does not modify C0+C1 science or launcher.**

---

## Full commit SHA

`0ad6323270ed42186c0730be25fa3c65607de4c1` (CM3 mapping + readiness on `prep/v1.1`)

---

## Implementation status

| Component | State |
|-----------|--------|
| CPU reference `xscale/cm3_predictive.py` | Ready (conditions A–F + multilayer) |
| Programme A–F ↔ internal ID map | `PROGRAMME_CONDITION_MAP` + YAML |
| Anti-collapse / stop-grad / no future leak | Encoded in CPU pilot + YAML constraints |
| Config `configs/CM3_predictive_latent.yaml` | Proposed; not frozen |
| Speculative on-policy eval design | Documented in `docs/CM3_predictive_latent.md` |
| GPU campaign matrix | Dry-run only via `run_campaign` |

---

## Programme ↔ internal mapping

| Programme (brief) | Internal ID |
|-------------------|-------------|
| A Native source drafting | `E_native_source` |
| B Token-level distillation | `F_draft_head` |
| C Hidden-state MSE | `A_mse_hidden` |
| D Distribution KL | `B_kl_output` |
| E JEPA-inspired latent prediction | `C_jepa_latent` |
| F Combined latent + token | `D_combined` |

---

## Scientific assumptions

1. Matched parameter budgets, training examples, and optimisation steps across adapter conditions.
2. Causal information only — no future-token leakage into predictors.
3. Stop-gradient on target latents where JEPA-style prediction applies.
4. Representation collapse monitored via predictor/target std + cosine-to-EMA.
5. **Estimated acceptance ≠ measured speedup**; verify cost and adapter FLOPs counted separately.
6. **C4 gate:** expensive CM3 GPU is justified only if C4 steps 1–7 show a structural (not calibration/underfit) native-source gap that predictive objectives could address.

---

## C4 → CM3 justification (pre-GPU)

| C4 finding (cached / CPU) | Implication for CM3 |
|---------------------------|---------------------|
| Native beats stitch on all primary E1 cells | Pure affine MSE/KL matching is insufficient |
| Temperature τ may close part of KL | Prefer calibration before new architecture |
| Underfit / long cells already present | Rule out training budget before JEPA GPU |
| Residual scale / head mismatch | Cheap corrections first (C4 ladder 2–6) |

**Recommendation:** Do **not** spend the ₹250 CM3 pilot until C4 option_12 (or cheaper subset) is PI-authorised and shows residual structural gap after calibration/scale/capacity checks.

---

## Experiment card (GPU later)

| Field | Value |
|-------|-------|
| Gate | CM3 exploratory |
| Pair | Pythia-70m → 410m (reuse caches where possible) |
| Depths | 18, 24 (pilot) |
| Seeds | 0, 1 |
| Pilot conditions | A, B, C, E (internal) ≡ programme C, D, E, A |
| Primary | Held-out KL / agreement vs native source |
| Secondary | Anti-collapse; estimated accept; design-only latency |
| Ceiling | ₹250 exploratory |

---

## Compute / storage

| Item | Estimate |
|------|----------|
| CPU reference | 0 GPU-h |
| Reuse cached reps | Preferred |
| Exploratory GPU | ≤ 2.0 h science + ops under ₹250 @ ₹99.40/h |
| Storage | ≤ 100 GB planned |

`dual_cost_table(2.0, 50)` ≈ ₹199 science + storage — stays under ₹250 with tight ops.

---

## Dry-run commands

```bash
uv run python -m xscale.cm3_predictive --steps 50 --seed 0
uv run python -m xscale.run_campaign configs/CM3_predictive_latent.yaml --dry-run --show-cells
uv run pytest tests/test_cm3_cpu.py -q
```

## Launch (not authorised)

```bash
# PENDING-PI — only after C4 structural-gap gate
uv run python -m xscale.run_campaign configs/CM3_predictive_latent.yaml \
  --device cuda --dtype float32 --run_id cm3_pilot_v1_1
```

---

## Remaining blockers

1. PI authorisation and C4 structural-gap gate.  
2. Literature audit before novelty claims (`docs/CM3_predictive_latent.md`).  
3. On-policy speculative generation eval harness not yet GPU-wired (design only).  
4. No automatic start after C1 or CM2.
