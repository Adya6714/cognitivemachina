# Scientific Review — Cognitive Machina v1.1

**Branch:** `prep/v1.1`  
**Base reviewed:** `444994e` + this follow-up commit  
**Constraints:** No GPU execution; no model-weight downloads; no automatic preregistration freeze.

---

## Adopted scientific decisions (proposed, not frozen)

| # | Decision | Encoding |
|---|---|---|
| 1 | Primary framing: **similarity vs functional usability** | README, PROGRAMME_INTEGRATION, this review |
| 2 | Preserve X3 speculative decoding + negative native-source comparisons | FINDINGS_INVENTORY; do not claim speed-up |
| 3 | C0+C1 planning ceiling **₹320** | `configs/C0_parity.yaml`, `C1_160m_1b.yaml` `combined_c0_c1_ceiling_inr` |
| 4 | CM2 = **Qwen3-0.6B → Qwen3-1.7B** | `CM2_qwen3_reduced.yaml` `option_1_7b`; C3 `option_4b` deferred |
| 5 | Defer C6 and C7 | C3/notes; plan_v1.1 unchanged historically |
| 6 | CM3 remains exploratory | `CM3_predictive_latent.md` + go/no-go below |
| 7 | Programme integration; independent repos | `PROGRAMME_INTEGRATION.md`, S7 bridge |

**Freeze documents (still proposed):** `prereg/v1.1_proposed.md` — update notes only; **do not freeze** without explicit PI action.

---

## A. Production audit — C0+C1 executability

| Check | Verdict | Evidence / gap |
|---|---|---|
| Tokenizer identity | **PASS (wired)** | `verify_tokenizers_identical` before campaign cells; Pythia family identical by construction |
| Model revisions | **PASS (wired)** | `configs/revisions.yaml` + manifest `model_revisions` |
| Data availability & hash provenance | **PASS (wired)** | Pinned dataset SHAs; C0 checks `fit_hash`/`eval_hash` vs frozen E1 |
| Numerical parity | **PASS (harness)** | `xscale/parity.py`; CUDA dirty-tree guard |
| Fit/eval disjointness | **PASS** | Pile fit docs 0–4999; eval 5000–9999; wiki test |
| Optimization budgets | **PASS** | Shared defaults steps=200, lr=3e-3, batch=8 |
| Paired seeds | **PASS** | C1 seeds `[0,1,2]` identical fit sampling seeds |
| Intermediate & terminal injection | **PASS** | `k` and `k=L` via `run_upper`; pos-0 target residual preserved |
| Activation normalization | **PASS (partial)** | Source uses final LN/RMS; map scale-aware; CKA post-norm logged |
| Native-source baselines | **PASS** | Always logged when source model present |
| Target readout baselines | **PASS** | Terminal k=L cells |
| Causal masking | **PASS** | HF causal path / `create_causal_mask` in skip utility |
| Deadline/budget enforcement | **PASS (new)** | `budget_ceiling_inr` preflight + live pause |
| Verified archive retrieval | **PASS** | `scripts/pull_runs.sh` + `verify_run.py` SHA256 |
| Automatic pause | **PASS (new)** | Parity fail / cell fail / budget → `PAUSED.json` |
| Failure recovery | **PASS (new)** | `--run_id` resume skips existing cell JSONs |

**C0+C1 readiness verdict:** **EXECUTABLE from clean deployment** after PI freeze of tolerances + clean git tree + `uv sync --frozen`. Combined dry-run ≈ ₹302 under revised ₹320 ceiling (catalogue+GST mode).

**Control wiring audit:** Stitch, shuffled_control, calibrated_source, native_lowrank all dispatched in `run_cell.py`. CM2 shuffled controls are now **required expandable cells** via `required_controls` in `run_campaign.py` (not metadata-only).

---

## B. CM2 controls & dissociation

- Selected config: `configs/CM2_qwen3_reduced.yaml` → **14 cells** (12 stitch + 2 shuffled).  
- Dry-run includes shuffled forward cost in `estimated_gpu_hours: 4.7`.  
- Metrics wired from held-out eval in `run_cell.py`: CKA, R², target KL, native-source KL, top-1 agreement, draft_accept_estimate (=1−TV).  
- Formal test: `xscale/dissociation.py` (seed-level votes + Wilcoxon); warns against post-hoc depth selection and against treating seeds as model replications.

---

## C. Native-source gap — cheapest separating diagnostic

Priority order (CPU / cached first):

1. **klsrc residual** (already in E1): KL(source‖q) ≫ 0 ⇒ head/norm interface or capacity — not depth alone.  
2. **Objective / budget**: mse vs kl vs 600-step — separates underfit from structural gap.  
3. **RMS / scale** of mapped vs native R_k (needs map tensors; regenerate on CPU if authorised locally).  
4. **Calibrated temperature** on source logits (cheap; no upper blocks).  
5. **Zero-init low-rank logit correction** (GPU when authorised).  

**Evidence that would justify a new drafting architecture (CM3/systems):**  
On-policy overlap of proposal \(q\) **beats native source** on held-out prompts with paired seeds, after calibrated/low-rank controls fail to close the gap, **and** break-even latency accounting includes full target verify cost. Offline \(D_k>0\) alone is insufficient.

---

## D. CM3 audit & go/no-go

See `docs/CM3_predictive_latent.md` § go/no-go. CPU reference verifies no future-token inputs, anti-collapse, matched param/FLOP logging, native baseline E, break-even with verify cost. **No speedup claims from KL/acceptance alone.**

**Go:** pilot beats native source on teacher-forced acceptance *and* on-policy overlap under matched budgets without collapse.  
**No-go:** loses to native source, collapses, or only wins via future-token leakage / unmatched FLOPs.

---

## E. S7 bridge

Proposed in `docs/S7_BRIDGE_STUDY.md` — independent schema records; wrong/shuffled/no-transfer controls; anti-bypass scrubbing.

---

## F. Billing

| Item | Finding |
|---|---|
| Catalogue A100 40GB | ₹84.24/h ([jarvislabs.ai/in](https://jarvislabs.ai/in), 2026-12-15) |
| Taxes | FAQ: “Storage and any applicable taxes are additional.” |
| CM default | Treat catalogue as **GST-exclusive** → billed ₹99.40/h |
| CR ₹84.24 “GST-inclusive” | **Conflicts** with FAQ; do not assume — configure via `configs/billing.yaml` / env |
| Configurability | `CM_GST_INCLUDED_IN_CATALOGUE`, `CM_COMPUTE_BASE_INR_PER_HOUR`, `CM_GPU` |

Revised estimates (default catalogue+GST mode, 100 GB storage):

| Workload | GPU | Hours | Compute | Storage | Total |
|---|---|---|---|---|---|
| C0+C1 | A100 40GB | 3.0 | ₹298.20 | ₹3.90 | **₹302.10** (≤₹320) |
| CM2 selected | A100 40GB | 4.7 | ₹467.18 | ₹6.11 | **₹473.29** (≤₹500) |
| C0+C1 | A30 | 3.0×(scale) | use dry-run with `CM_GPU=A30` | | lower compute, may be slower wall |

Spot A100 40GB catalogue ₹74.52/h → billed ≈ ₹87.93/h if GST exclusive.

---

## Proposed freeze pack (not activated)

1. `prereg/v1.1_proposed.md` (still proposed)  
2. `configs/C0_parity.yaml` tolerances  
3. `configs/C1_160m_1b.yaml` depths/seeds  
4. `configs/CM2_qwen3_reduced.yaml` option_1_7b  

Freeze only on explicit PI command.
