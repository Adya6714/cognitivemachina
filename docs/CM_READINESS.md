# CM Production Readiness Pack (`prep/v1.1`)

**Status:** implementation + documentation ready; scientific specs remain **proposed / PENDING-PI** (not auto-frozen).  
**Constraint:** Do not start GPUs from this pack until PI approval. Do not modify frozen v1.0 results or preregistrations.

Companion docs: [`FINDINGS_INVENTORY.md`](FINDINGS_INVENTORY.md), [`C4_DIAGNOSIS.md`](C4_DIAGNOSIS.md), [`CM3_predictive_latent.md`](CM3_predictive_latent.md), [`PROGRAMME_INTEGRATION.md`](PROGRAMME_INTEGRATION.md), [`RUNBOOK.md`](RUNBOOK.md), [`PRODUCTION_OPS_C0_C1.md`](PRODUCTION_OPS_C0_C1.md), [`CKA_R2_AUDIT.md`](CKA_R2_AUDIT.md), [`../prereg/v1.1_proposed.md`](../prereg/v1.1_proposed.md), [`../prereg/C0_C1_FREEZE_PACK_proposed.md`](../prereg/C0_C1_FREEZE_PACK_proposed.md).

**Ops:** Mac launcher `scripts/jl_c0_c1_orchestrate.py` + ledger `xscale/ops_ledger.py`. `PAUSED.json` ≠ `jl pause`. Budget/deadline persist across resume; cell skip requires provenance validation. Does **not** auto-start CM2.

---

## 1. C0 + C1 readiness

### C0 — CPU/GPU parity
| Item | State |
|---|---|
| Reference cells | `S70m_T410m_k12_mse_s0`, `S70m_T410m_k18_kl_s0`, `S160m_T410m_k24_kl_s0` |
| Pinned revisions | `configs/revisions.yaml` |
| Expected hashes | fit `33b5f0a95158`; pile `3f34b72b713e`; wiki `93c29737f75a` (verified in frozen JSON) |
| Tolerances | MSE `\|ΔKL\|≤1e-3` (CPU) / rel≤1e-3 (GPU); KL rel≤2% + per-seq within seed-0 bootstrap CI |
| Known soft failures | CPU thread 3 vs 4 → float noise (not bit-exact); treat as tolerance, not data drift |
| Harness | `xscale/parity.py`; dirty-tree CUDA guard in `xscale/manifest.py` |
| Local CPU check (done historically) | MSE cell ΔKL ≈ 4e-5 within 1e-3 |

### C1 — 160m → 1b
| Item | State |
|---|---|
| Pair | Pythia-160m → Pythia-1b |
| Depths | **k=12** (¾) and **k=16** (readout) — prospective; **do not retune from eval** |
| Seeds | paired `{0,1,2}` |
| Objective | `kl`, same fit sets / optimizer as E1 |
| Primary metric | **D12** (and D16); Gate CM-G1 |
| Config | `configs/C1_160m_1b.yaml` |

### Budget C0+C1 (JarvisLabs A100 40GB) — **₹350 all-inclusive**
| Component | Hours | Notes |
|---|---|---|
| C0 | 1.0 | parity |
| C1 | 2.0 | 160m→1b k=12/16 × 3 seeds |
| Ops overhead | 0.35 | resume + deploy + pull + pause |
| **All-in** | **3.35** | + actual storage GB |

\*Planning rate ₹99.40/h (`configs/billing.yaml`). Ceiling **₹350** includes provisioning/storage/collection/pause — do not exclude ops to fit. Prefer fresh 100GB; 150/350GB isolated reuse requires PI + no CR venv/cache modification.

---

## 2. CM2 Qwen3 readiness (0.6B → 1.7B)

| Item | State |
|---|---|
| Source / target | `Qwen/Qwen3-0.6B` → `Qwen/Qwen3-1.7B` |
| Revisions | pinned in `configs/revisions.yaml` |
| Depths (L=28) | predeclared relative 0.25/0.50/0.75/1.00 → **k=7,14,21,28** |
| Seeds | `{0,1,2}` paired |
| Metrics | geometry, CKA, R², target KL, native-source KL, agreement, draft-accept estimates |
| Controls | **required** shuffled_control cells (k=21,28 seed 0) + native source + terminal readout |
| Configs | `configs/CM2_qwen3_reduced.yaml` `option_1_7b` (14 cells) |
| Tokenizer | must pass `verify_tokenizers_identical` before any cell |
| Cost | ~4.7 h → **≈₹473** (under ₹500; includes shuffled forwards) |

Equal-size Qwen sibling not in reduced study — document as limitation.

---

## 3. C4 diagnosis (no new spend)

See [`C4_DIAGNOSIS.md`](C4_DIAGNOSIS.md). Offline analyzer: `xscale/analyze_c4_cached.py`. GPU C4 **not authorised**.

---

## 4. CM3 proposal

See [`CM3_predictive_latent.md`](CM3_predictive_latent.md). CPU reference: `xscale/cm3_predictive.py`. Future pilot ≤ ₹250.

---

## 5. Updated compute rates (2026-12-15)

| Item | Rate |
|---|---|
| A100 40GB on-demand | ₹84.24/h + 18% GST = **₹99.40/h** ([jarvislabs.ai](https://jarvislabs.ai/in)) |
| A100 40GB spot (list) | ₹74.52/h + GST ≈ **₹87.93/h** (preemptible) |
| A100 80GB on-demand | ₹140.94/h + GST ≈ **₹166.31/h** (C7 only if approved) |
| Storage | **₹1.30/h per 100 GB** |

These match the rates already coded in `xscale/manifest.py`.

---

## 6. Exact commands (future execution — do not run GPU now)

### Local CPU (safe now)
```bash
cd /path/to/cognitivemachina   # branch prep/v1.1
uv sync --frozen --group dev
make lint
make test
uv run python -m xscale.run_campaign --all --dry-run
uv run python -m xscale.run_campaign configs/CM2_qwen3_reduced.yaml --dry-run --show-cells
uv run python -m xscale.run_campaign configs/CM3_predictive_latent.yaml --dry-run
uv run python -m xscale.analyze_c4_cached --out runs/c4_cached_cpu/gap_report.md
uv run python -m xscale.cm3_predictive --out runs/cm3_cpu_reference/summary.json --steps 50
# Optional: tokenizer-only Qwen check (downloads tokenizer files, not full weights)
uv run python -c 'from xscale.common import verify_tokenizers_identical as v; print(v("qwen3-0.6b","qwen3-1.7b"))'
```

### After PI approval — C0 then C1 (GPU)
```bash
git status --short   # must be empty for --device cuda
uv run python -m xscale.parity --device cuda --dtype float32 --out_dir runs/c0_parity
# STOP unless parity_report.json status PASS
uv run python -m xscale.run_campaign configs/C1_160m_1b.yaml \
  --device cuda --dtype float32 --run_id c1_v1_1
./scripts/pull_runs.sh <user>@<host> <remote_repo> c1_v1_1
uv run python scripts/verify_run.py --verify runs/c1_v1_1
uv run python -m xscale.analyze_c5 runs/c1_v1_1
```

### After PI approval — CM2 Qwen
```bash
uv run python -m xscale.run_campaign configs/C3_qwen3.yaml \
  --option option_1_7b --device cuda --dtype bfloat16 --run_id cm2_qwen_1_7b
# or configs/CM2_qwen3_reduced.yaml once runner wiring for shuffled optional cells is approved
```

Full session steps: [`RUNBOOK.md`](RUNBOOK.md).

---

## 7. Open PI decisions

| ID | Decision | Recommendation |
|---|---|---|
| **CM1** | Reframe headline to similarity-vs-function; X3/drafting appendix | Approve if Gate CM-G2 path is intended |
| **CM2** | Qwen3-1.7B vs 4B | **1.7B** for ₹500 ceiling (`CM2_qwen3_reduced`) |
| **CM3** | Optional C6/C7 vs hold; schedule predictive pilot | Hold C6/C7; CPU CM3 reference now; GPU pilot after C1 |
| **CM4** | Order vs Computational Reasoning | C0/C1 on idle GPU; no cross-gates |
| **C0 tolerances** | Confirm | Keep as in `C0_parity.yaml` |
| **C2 layout** | 24 vs 48 | `option_24` if pursued |
| **C4 layout** | 12 vs 36; **spend authorised?** | CPU diagnosis only until authorised; then `option_12` |
| **C0+C1 ₹302 vs ₹300** | Accept overage / spot / storage trim | Accept ₹302 or spot |
| **Freeze v1.1 prereg?** | When | Only after explicit PI freeze — **not automatic** |

---

## 8. Tests / lint (this pack)

```bash
make lint
make test
```

Expected: ruff clean; pytest `not heavy and not gpu` includes CM3/C4 cached tests.
