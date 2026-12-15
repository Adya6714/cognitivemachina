# cognitivemachina — Cross-Scale Latent Stitching & Similarity-vs-Function Evaluation

**Repository state (`prep/v1.1`):** GPU-ready code, pinned revisions, C0 parity harness, C4 diagnostic methods, C5 offline analyzer, proposed C0–C4 / CM2 / CM3 configs, programme-integration docs, and CPU smoke tests are prepared and awaiting PI decisions (`CM1–CM4`) before any GPU spend. Cognitive Machina is the representation-transfer track of the broader Computational Reasoning programme (see `docs/PROGRAMME_INTEGRATION.md`) — results are **not** pooled across programmes. Existing v1.0 CPU results (`results/`, `replication/results/`) and frozen v1.0 preregistrations (`docs/05_preregistration_E1.md`, `07_preregistration_X3.md`, `11_preregistration_R1.md`) are untouched. **Do not claim speculative-decoding speed-up**; X3 negatives are preserved.

---

## Setup (`uv`, Python 3.13)

```bash
uv sync --frozen --group dev
```

Available Makefile targets:
- `make lint` — `ruff check` across `xscale/`, `tests/`, `scripts/`
- `make test` — CPU unit tests & real `EleutherAI/pythia-70m` end-to-end smoke suite (`-m "not heavy and not gpu"`)
- `make test-heavy` — slow CPU integration tests (`<= 410m`)
- `make test-gpu` — CUDA GPU parity & Qwen3 `bfloat16` self-injection tests

---

## Quick Usage

### 1. Dry-run C0–C4 campaigns & cost estimates (`₹99.40/h` compute incl. 18% GST + `₹1.30/h per 100 GB` storage)
```bash
uv run python -m xscale.run_campaign --all --dry-run
```

### 2. Run C0 parity check (CPU or CUDA)
```bash
uv run python -m xscale.parity --cells S70m_T410m_k12_mse_s0 --device cpu
```
Local CPU parity on `S70m_T410m_k12_mse_s0` verified exact `fit_hash` (`33b5f0a95158`), exact `eval_hash` (`pile`: `3f34b72b713e`, `wiki`: `93c29737f75a`), exact FLOPs, and Pile stitched KL `2.060702` vs. reference `2.060661` (`|ΔKL| = 4.08e-5`, within `1e-3`).

### 3. Run a single cell, offline C5 analysis, and SHA256 verification
```bash
uv run python -m xscale.run_cell --src self:2 --tgt 70m --k 4 --obj kl --device cpu --run_id demo
uv run python -m xscale.analyze_c5 runs/demo
uv run python scripts/verify_run.py --generate runs/demo
uv run python scripts/verify_run.py --verify runs/demo
```

### 4. GPU execution
See [`docs/RUNBOOK.md`](docs/RUNBOOK.md) for the step-by-step JarvisLabs A100 40GB workflow. Note: `--device cuda` refuses to run on a dirty git working tree.

---

## Repository Layout

| Path | Contents |
|---|---|
| `pyproject.toml`, `uv.lock`, `Makefile` | Locked Python 3.13 environment (`torch 2.15`, `transformers 5.24.1`, `datasets 5.2.0`) |
| `configs/revisions.yaml` | Pinned 40-char HF commit SHAs for Pythia, Qwen3, Pile-10k, and WikiText-103 |
| `configs/C0_*.yaml` .. `C4_*.yaml` | `status: proposed` campaign configs for C0–C4 with `--dry-run` cost/cell tables |
| `prereg/v1.1_proposed.md` | Proposed v1.1 preregistration (`status: proposed, PENDING-PI`) with `CM-G1` & `CM-G2` |
| `docs/plan_v1.1.md` | Completion plan v1.1 (C0–C7 roadmap & budget) |
| `docs/FINDINGS_INVENTORY.md` | Verified inventory of all completed experiments + inconsistencies |
| `docs/PROGRAMME_INTEGRATION.md` | RQ1–RQ4 mapping + common representation-analysis interface |
| `docs/C4_DIAGNOSIS.md` | Native-source gap CPU diagnosis (no new C4 GPU spend) |
| `docs/CM3_predictive_latent.md` | Proposed predictive-latent architecture (not frozen) |
| `docs/CM_READINESS.md` | C0/C1/CM2 readiness, commands, compute, open PI decisions |
| `schemas/representation_analysis.schema.json` | Shared logical schema for CM and Computational Reasoning |
| `docs/RUNBOOK.md` | JarvisLabs A100 40GB session runbook & pull/verify steps |
| `xscale/common.py`, `ridge.py` | Device/dtype-agnostic Pythia (`GPTNeoX`) & Qwen3 model wrappers, tokenizer checks, float64 Ridge solver |
| `xscale/run_cell.py`, `c4_methods.py` | Cell runner (`stitch`, `calibrated_source`, `native_lowrank`, `shuffled_control`) + structured `runs/<run_id>/` logging |
| `xscale/manifest.py`, `parity.py` | Clean-tree GPU guard, `manifest.json` cost/revision logger, C0 data-drift & tolerance harness |
| `xscale/run_campaign.py` | Campaign config expander, `--dry-run` cost printer, and sequential phase runner |
| `xscale/analyze_c5.py` | Zero-GPU offline C5 analyzer (CKA variants, R², functional curves, seed-level CIs, CM-G1/CM-G2 tables) |
| `scripts/verify_run.py`, `pull_runs.sh` | Remote SHA256 generation, `rsync` transfer, and local checksum verification |
| `tests/` | Unit tests and CPU end-to-end smoke suite (with `@pytest.mark.heavy` and `@pytest.mark.gpu`) |
| `results/`, `replication/` | Frozen v1.0 CPU study outputs (79 E1 cells, X3, independent `70m->160m` replication) |
| `runs/` | Gitignored per-run outputs (`manifest.json`, `cells/`, `maps/`, `c5/`, `logs/`, `analysis/`, `SHA256SUMS`) |

---

## Where Results Live

- **v1.0 CPU study (frozen):** raw per-cell JSONs in [`results/E1/`](results/E1/), summary tables in [`results/E1_tables.md`](results/E1_tables.md) and [`results/X3_tables.md`](results/X3_tables.md), independent replication in [`replication/REPORT.md`](replication/REPORT.md) and [`replication/results/`](replication/results/).
- **v1.1 runs (local, gitignored):** written under `runs/<run_id>/` with SHA256 checksums and offline C5 outputs in `runs/<run_id>/analysis/{c5_summary.json,c5_tables.md}`.

---

## Open PI Decisions (`PENDING-PI`)

1. **CM1:** Approve reframed similarity-vs-function headline (X3 / drafting moved to appendix).
2. **CM2:** Choose C3 Qwen3 target (`Qwen/Qwen3-1.7B` vs. `Qwen/Qwen3-4B`; both supported in `configs/C3_qwen3.yaml`).
3. **CM3:** Approve or defer optional C6 (upper-layer component patching) and C7 (`Pythia-6.9b` on A100 80GB).
4. **CM4:** Execution order relative to Computational Reasoning / RC.
5. **C0 / C2 / C4 options:** Confirm proposed C0 tolerances, C2 layout (`24` cells recommended vs. `48` cells), and C4 layout (`12` cells seed 0 vs. `36` cells 3 seeds).
6. **C0+C1 budget:** Dry-run total ≈ ₹302.10 vs ₹300 ceiling (storage overage) — accept, spot, or trim volume.
7. **Freeze:** Do **not** auto-freeze `prereg/v1.1_proposed.md`; freeze only on explicit PI action.

See [`docs/CM_READINESS.md`](docs/CM_READINESS.md) for exact future GPU commands.
