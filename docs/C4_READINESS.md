# C4 Readiness — Native-Source Gap Ladder

**Status:** CPU ladder ready; **GPU C4 not authorised**.  
**Does not modify C0+C1 science or launcher.**  
**Branch:** `prep/v1.1`

---

## Full commit SHA

Filled at commit time (see git history for `docs/C4_READINESS.md` / `xscale/c4_ladder.py`).

---

## Implementation status

| Step | Intervention | Status | Incremental GPU | Cum. ₹ @99.40 |
|------|--------------|--------|----------------:|---------------:|
| 1 | Cached E1 gap (`analyze_c4_cached`) | Ready | 0 | 0 |
| 2 | Temperature calibration (calib-only τ) | CPU in `c4_ladder` | 0 | 0 |
| 3 | Output-head mismatch (`klsrc` digest) | Cached | 0 | 0 |
| 4 | Hidden-state RMS / scale correction | CPU synthetic + protocol | 0* | 0 |
| 5 | Low-rank adapter algebra | CPU probe | 0 | 0 |
| 6 | Capacity-matched nonlinear MLP probe | CPU smoke | 0 | 0 |
| 7 | Convergence / underfit (R1 long cells) | Cached | 0 | 0 |
| 8 | Shuffled baselines | Code ready; GPU later | ~1.0 h | ~99.40 |
| 9 | Native-source comparison / `option_12` | Config ready | 3.0 h | ~298.20 |
| 10 | `option_36` seeds (if needed) | Config ready | +6.0 h | ~894.60 |

\*Needs real maps/tensors for production claim; synthetic proves method.

---

## Scientific assumptions

- \(G = \mathrm{KL}(p_T\|p_S)-\mathrm{KL}(p_T\|q)\); native wins when \(G<0\).
- τ fit on **calibration** logits only; frozen before untouched eval.
- Closing G on teacher-forced KL ≠ drafting speedup.
- Measure which intervention closes the gap on **untouched** evaluation examples.
- CM3 predictive architecture justified only if steps 1–7 show structural (not calibration/underfit) gap.

---

## Experiment card (GPU later)

| Field | Value |
|-------|-------|
| Config | `configs/C4_native_gap.yaml` `option_12` |
| Methods | calibrated_source, native_lowrank, shuffled_control |
| Sources | 70m, 160m → 410m; k∈{18,24}; seed 0 |
| Primary | ΔG on held-out eval vs native source |
| Ceiling | billing.yaml; option_12 ≈ 3.0 h @ ₹99.40 + storage |

---

## Storage

| Item | Note |
|------|------|
| Cached E1 | Already in repo `results/E1` |
| Fresh C4 GPU | Prefer reuse of maps; ≤100 GB if regenerating |

---

## Dry-run / CPU commands

```bash
uv run python -m xscale.analyze_c4_cached --out runs/c4_cached_cpu/gap_report.md
uv run python -m xscale.c4_ladder
uv run python -m xscale.c4_ladder --out runs/c4_ladder_cpu/summary.json
uv run python -m xscale.run_campaign configs/C4_native_gap.yaml --option option_12 --dry-run --show-cells
uv run pytest tests/test_c4_ladder.py tests/test_cm3_cpu.py -q
```

## Launch (not authorised)

```bash
# PENDING-PI only — cheapest decisive GPU subset first (step 8) before full option_12
uv run python -m xscale.run_campaign configs/C4_native_gap.yaml --option option_12 --device cuda --dtype float32 --run_id c4_option12_v1_1
```

---

## Remaining blockers

1. PI authorisation for any C4 GPU.  
2. Real residual tensors for RMS correction claims.  
3. Do not start C4 automatically after CM2 or C1.
