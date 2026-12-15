# Repository Audit — `cognitivemachina` (`prep/v1.1`)

> **Follow-up (2026-12-15):** Verified findings inventory, programme integration, C4 CPU diagnosis, and CM3 proposal are in `docs/FINDINGS_INVENTORY.md`, `docs/PROGRAMME_INTEGRATION.md`, `docs/C4_DIAGNOSIS.md`, `docs/CM3_predictive_latent.md`, and `docs/CM_READINESS.md`. This file remains the 2026-12-07 scaffolding audit.

- **Audit date:** 2026-12-07
- **Base commit audited:** `e3a67f6` on `main` (`origin`: `https://github.com/Adya6714/cognitivemachina.git`)
- **Worktree / branch:** `/Users/adya/cognitivemachina-prep-v1.1` on `prep/v1.1` (`main` untouched)
- **Authoritative plan reviewed:** `docs/plan_v1.1.md` (copied verbatim from untracked `docs/cognitivemachina_plan_v1.1.md` in primary checkout; SHA-256 `da647811b4fd180e879f8eae77d578e6dea1d6b0884f0b8fac7975815b1cf111`)

---

## 1. What Exists

### 1.1 Repo Root & Packaging
- **`.gitignore`**: Ignores `__pycache__/`, `*.pt`, `runs/`, `replication/cache/`. Does **not** ignore `.env`, `.venv/`, `.pytest_cache/`, or `.ruff_cache/`.
- **`requirements.txt`**: Pins `torch==2.15.0`, `transformers==5.24.1`, `datasets==5.2.0`, `numpy==2.5.3`, `matplotlib==3.11.2`, `scipy==1.18.1` (targeting a Python 3.13.18 CPU container).
- **Missing root build/test files**: No `pyproject.toml`, no `uv.lock`, no `Makefile`, no `configs/`, no `prereg/`, no `tests/`, no linter config (`ruff`), no `pyyaml` dependency.
- **`README.md`**: Documents the November 2026 CPU-only E1 + X3 setup (`pip install -r requirements.txt`, 4 CPU cores, 15 GB RAM, `docs/00..07`).

### 1.2 Code (`xscale/` — 18 files)
- **`xscale/common.py`** (194 lines):
  - `PYTHIA` registry: `70m`, `160m`, `410m`, `1b`, `1.4b`, `410m-deduped`, `160m-deduped`, `410m-seed1`. Missing `2.8b`, `6.9b`, and all Qwen3 models.
  - `BOS_ID = 0` and global `torch.set_grad_enabled(False)` executed at import time.
  - `load(name, revision=None)` hardcodes `dtype=torch.float32` on CPU with no `--device`, `--dtype`, or pinned revision table.
  - `tokenizer(name="70m")` defaults to Pythia-70m; `make_sequences()` ignores model family and always calls `tokenizer()` with `"70m"`.
  - `make_sequences()` loads `NeelNanda/pile-10k` and `Salesforce/wikitext` (`wikitext-103-raw-v1`) with no pinned dataset revisions; `seq_hash()` calls `x.numpy().tobytes()` (CPU-only).
  - `residuals()`, `sliced()`, `run_upper()`, `run_skip()` are hardcoded to GPT-NeoX internals (`m.gpt_neox.layers`, `m.gpt_neox.final_layer_norm`, `m.gpt_neox.rotary_emb`, `m.lm_head`). `run_skip()` creates `pos = torch.arange(H.shape[1]).unsqueeze(0)` without `device=H.device`.
  - `block_flops_per_token()` assumes GPT-NeoX 2-matrix MLP and MHA without GQA (`num_key_value_heads`) or SwiGLU (`3 * d * dff`).
- **`xscale/ridge.py`** (50 lines):
  - `RidgeAcc` allocates float64 accumulators on CPU with no `device` parameter (raises device-mismatch errors if passed CUDA tensors) and casts solved `(W, b)` unconditionally to `.float()`.
- **`xscale/run_cell.py`** (177 lines):
  - Fits affine map `W0, b0` (Ridge) + KL/MSE/identity fine-tuning (`M, c` with `AdamW`), evaluates on `pile` and `wiki`, writes JSON (`--out`), one map checkpoint (`runs/E1/<name>.pt`), and appends text to `logs/progress_<name>.txt` (assumes `logs/` exists).
  - Hardcodes CPU `torch.set_num_threads(...)` and `torch.set_flush_denormal(True)`. Historical runs used 3 or 4 CPU threads (`docs/00_decision_log.md` entries 19–22, deviation D4), and thread count is not recorded in result JSONs — so CPU parity checks must expect float-level differences, not bit-exact equality.
  - Hardcodes `S.gpt_neox.final_layer_norm(R[LS])` for source extraction.
  - Lacks `--device`, `--dtype`, pinned revisions, run manifests, dirty-tree guards, dev/validation curves, C4 arms, and offline C5 state export.
  - Computes `r2_heldout` and `cka` once for the single `(src, tgt, k)` cell on 4,000 subsampled tokens (`torch.Generator().manual_seed(0)` on CPU) and discards representations/covariances.
  - Latent bug on line 111: if `--train_to source` is used with `--src self:*`, `source(ids_b)` would be called without `RT` and crash (never triggered in E1); re-running `S` on every step in `--train_to source` is also slow.
- **`xscale/test_injection.py`** (21 lines): Standalone script checking self-injection parity for `70m` and `160m` on CPU; not a `pytest` suite.
- **`xscale/diag_single_pos.py`** (54 lines): CPU-hardcoded single-position logit check reading `runs/E1/{name}.pt` (`runs/` is gitignored and absent locally; requires regenerated maps).
- **`xscale/analyse_E1.py`** (237 lines) & **`xscale/figures_E1.py`** (111 lines): E1-specific parser (hardcoded `tgt="410m"` / 410m regex / 1b partial table) writing `results/E1_summary.json`, `results/E1_tables.md`, and `figures/fig1..4.png`.
- **`xscale/specdec_x3.py`** (100 lines) & **`xscale/analyse_X3.py`** (56 lines): X3 speculative sampling script (CPU, `70m -> 410m`) and table generator.
- **`xscale/pilot.py`**, **`xscale/pilot_kl.py`**: Early CPU pilot scripts.
- **`xscale/queue_E1.sh`**, **`queue_E1_v2.sh`**, **`queue_E1_A8.sh`**, **`queue_E1_fill.sh`**, **`queue_R1.sh`**, **`budget_cut_1b.sh`**: Historical CPU bash queues.
- **`xscale/make_pdf.js`**: Playwright HTML-to-PDF script for `report/executive_summary.html`.

### 1.3 Independent Replication (`replication/`)
- Contains Agent 10's standalone replication (`stitch_rep.py`, `analyze.py`, `run_queue.sh`, `pilot.sh`, `README.md`, `REPORT.md`), 6 cell JSONs + `summary_S70m_T160m.json` in `replication/results/`, and 8 logs in `replication/logs/`.
- `replication/analyze.py`, `run_queue.sh`, and `pilot.sh` hardcode `/home/user/cognitivemachina/replication` (fixed via path variables without touching `replication/results/`).

### 1.4 Results, Logs, Figures, and Report (DO NOT ALTER `results/`)
- **`results/E1/`**: 79 per-cell JSON files covering `S:70m`, `S:160m`, `S:410m-deduped`, `S:410m-seed1`, and `self:0..2` into `410m`, plus partial `1b` arm (`S:160m -> 1b` at `k ∈ {4, 8, 16}`, `kl`, `seed 0`).
- **`results/E1_diag/`**: 4 single-position diagnostic JSONs (`70m`, `160m`, `410m-deduped`, `410m-seed1` at `k=12`).
- **`results/X3/`**: `specdec_70m_410m.json`.
- **`results/` summaries**: `E1_summary.json`, `E1_tables.md`, `X3_summary.json`, `X3_tables.md`.
- **`logs/`**: 60 historical queue/pilot/progress logs; **`figures/`**: 4 PNGs; **`report/`**: `executive_summary.html`, `executive_summary.pdf`.

### 1.5 Documentation (`docs/`)
- **Frozen preregistrations (MUST NOT BE EDITED):**
  - `docs/05_preregistration_E1.md` (E1 + amendments A1–A8)
  - `docs/07_preregistration_X3.md` (X3 speculative sampling)
  - `docs/11_preregistration_R1.md` (R1 600-step convergence check)
- **Historical log / theory / audit trail:**
  - `docs/00_decision_log.md` (Decisions #1–#27, through 2026-11-25)
  - `docs/01_candidate_questions.md`, `docs/02_literature_matrix.md`, `docs/03_theory.md`, `docs/04_ranking.md`
  - `docs/06_adversarial_review_design.md`, `docs/08_results_X3.md`, `docs/10_adversarial_review_results.md`
  - `docs/14_research_briefing.md` (Dec 4, 2026 scientific audit & follow-up recommendations)
  - `docs/plan_v1.1.md` (authoritative v1.1 GPU completion plan)
- **Superseded v1.0 status/synthesis docs (kept in place in `docs/` to preserve HTML/doc links, marked with a one-line superseded banner):**
  - `docs/09_main_report.md`, `docs/12_final_deliverables.md`, `docs/13_agents_and_timeline.md`, `docs/STUDY_GUIDE.md`.

---

## 2. What Is Stale

1. **`README.md`** (replaced with accurate v1.1 README in Step 8):
   - States `pip install -r requirements.txt`, CPU-only 4 cores / 15 GB RAM, E1+X3 framing, and references only `docs/00..07`.
2. **Superseded docs kept in place with one-line banner (`> Superseded by v1.1 plan (7 Dec 2026)` — NOT moved to `docs/archive/`, preserving links in `report/executive_summary.html` and docs):**
   - `docs/09_main_report.md` — v1.0 CPU-only report (2026-11-25) with pre-reframe headline and pre-v1.1 next experiments.
   - `docs/12_final_deliverables.md` — v1.0 workshop deliverables summary (2026-11-25); D8 roadmap superseded by `docs/plan_v1.1.md` C0–C7.
   - `docs/13_agents_and_timeline.md` — Nov 26, 2026 status snapshot referencing `claude/research-programme` and closed Nov-25 runs.
   - `docs/STUDY_GUIDE.md` — Nov 25, 2026 study guide mixing interim 33-cell numbers, workshop framing, and superseded D8 plan.
3. **Stale paths, missing local checkpoints, and non-existent branch names:**
   - `replication/analyze.py`, `run_queue.sh`, `pilot.sh` hardcode `/home/user/cognitivemachina/replication` (fixed via path variables only).
   - `runs/E1/*.pt` referenced by `diag_single_pos.py` is gitignored and absent locally (marked `"needs regenerated maps"` in `docs/RUNBOOK.md`).
   - `docs/13_agents_and_timeline.md` and `report/executive_summary.html` reference branch `claude/research-programme`, which does not exist locally.

---

## 3. Alignment & Contradictions with `docs/plan_v1.1.md`

1. **Branch naming:** Old docs cite `claude/research-programme` rather than `prep/v1.1` → `main`.
2. **Headline framing (Decision CM1 — PENDING-PI):** Existing docs (`09`, `12`, `STUDY_GUIDE`, `README`) center on usability + drafting (`EX` dissociation treated as a side result) and conclude workshop scope (`≤1b`, 1 family). `plan_v1.1` proposes reframing around Direction 10 (similarity vs. function dissociation with depth), moving X3/drafting to an appendix, and targeting a complete main paper.
3. **Second model family (`00_decision_log.md` #5 & `12_final_deliverables.md` D8 vs `plan_v1.1` C3):**
   - Consistent with Decision #5's reasoning: #5 rejected Qwen/SmolLM at the time because sizes within those families used *different tokenizers*. Qwen3 0.6B, 1.7B, and 4B share one tokenizer, so C3 preserves Decision #5's logic; **C3 must verify that the tokenizers are identical before running any cell**.
   - `12_final_deliverables.md` D8 #2 proposed `SmolLM2` + `X2` checkpoints; `plan_v1.1` omits both from C0–C5.
4. **C4 vs D8 #1 vs `14_research_briefing.md`:** D8 #1 proposed multi-block adapters + unrelated-model blocks (closer to optional C6), whereas `plan_v1.1` C4 tests calibrated source, native logits + zero-init low-rank correction, and shuffled-pairing control (matching `14_research_briefing.md` #3; items 4–6 of `14_research_briefing.md` go beyond C0–C5).
5. **Compute model & cost rates:** v1.0 assumed 4-core CPU `float32`; `plan_v1.1` uses JarvisLabs A100 40GB (`₹84.24/h + 18% GST = ₹99.40/h` compute plus `₹1.30/h per 100 GB` storage), `uv`, GPU parity, manifests, `rsync` + sha256 verification.
6. **Dataset parity risk & thread non-determinism:**
   - **Unpinned datasets:** `NeelNanda/pile-10k` and `Salesforce/wikitext` were loaded without pinned revisions. Before attributing any C0 failure to code/GPU drift, the parity harness must rebuild fit & eval sequences and verify `fit_hash` (`33b5f0a95158`) and eval hashes (`pile`: `3f34b72b713e`, `wiki`: `93c29737f75a`). A mismatch indicates `"data drift"`, not `"code drift"`.
   - **CPU thread count:** Old cells ran with 3 or 4 CPU threads (not stored in result JSONs), so CPU parity must expect float-level differences rather than bit-exact equality.
7. **Option space & ambiguities in `plan_v1.1` (kept parameterized & marked `PENDING-PI`):**
   - **C0 reference cells & tolerances (PENDING-PI):** `S70m_T410m_k12_mse_s0` (ridge, no optimizer noise), `S70m_T410m_k18_kl_s0`, `S160m_T410m_k24_kl_s0`. Tolerances: CPU MSE `|ΔKL| ≤ 1e-3` + identical fit/eval hashes; GPU MSE `rel ΔKL ≤ 1e-3`; GPU KL within `2%` of stored KL and every per-sequence difference inside the cell's seed-0 bootstrap CI. Any failure blocks GPU spend.
   - **C2 cell count (PENDING-PI):** Support both `24` cells (1 source/target: `160m->1.4b`, `410m->2.8b`, 4 depths, 3 seeds; recommended to match ~₹790) and `48` cells (`70m` and `160m` into `1.4b` and `2.8b`, 4 depths, 3 seeds).
   - **C3 target (CM2, PENDING-PI):** Support both `Qwen/Qwen3-1.7B` and `Qwen/Qwen3-4B` from `Qwen/Qwen3-0.6B` (4 depths, 3 seeds).
   - **C4 12-cell layout (PENDING-PI):** `3 methods (calibrated_source, native_lowrank, shuffled_control) × 2 sources (70m, 160m) × 2 depths (18, 24)` on target `410m`, `seed=0`.
   - **Pooled vs seed-0 numbers:** C0 parity compares strictly against individual seed-0 JSONs (`0.830` source KL, not pooled `0.847`).

---

## 4. What Is Missing for C0–C5

- **Step 1 (Environment):** `pyproject.toml`, committed `uv.lock`, `Makefile` (`test`, `test-heavy`, `test-gpu`, `lint`), `.gitignore` additions (`.env`, `.venv/`, caches), pinned HF model & dataset revisions.
- **Step 2 (Device-agnostic & multi-family code):** `--device {cpu,cuda}`, `--dtype {float32,bfloat16,float16}`, deterministic seeding, device-safe `RidgeAcc` & `run_skip`, removal of global `set_grad_enabled(False)` and CPU-hardcoded paths, Pythia `2.8b`/`6.9b` + Qwen3 architecture/tokenizer/FLOP abstraction + identical-tokenizer check, path-variable cleanup in `replication/`.
- **Step 3 (C0 parity harness):** CLI running the 3 reference cells, verifying `fit_hash`/`eval_hash` first (data drift vs code drift) and checking CPU/GPU tolerances, plus CPU execution of `S70m_T410m_k12_mse_s0`.
- **Step 4 (Run manifest):** Per-run `manifest.json` recording git commit, dirty flag (refusing CUDA runs if dirty), config hash, model & dataset revisions, seeds, device, dtype, start/end timestamps, GPU seconds, compute INR (`₹99.40/h`) + storage INR (`₹1.30/h per 100 GB`).
- **Step 5 (Logging & offline C5):** Structured `runs/<run_id>/` logs saving dev/eval curves + held-out representations/covariances so C5 computes CKA, R² (pooled & per-dim), and functional curves offline without GPU; `rsync` pull helper + `sha256` verify script.
- **Step 6 (Campaign configs):** Proposed YAMLs for C0, C1, C2 (`24` & `48` options), C3 (CM2 `1.7B` & `4B` options), C4 (`12`-cell layout), each with `--dry-run` printing cell counts, GPU hours, compute INR, storage INR, and total INR.
- **Step 7 (Smoke & GPU tests):** `pytest` suite with fast Pythia-70m CPU end-to-end smoke test (fit, inject, eval, log, C5 metrics) and `@pytest.mark.gpu` skips for `>1b`/CUDA tests.
- **Step 8 (Docs & proposed prereg):** Accurate `README.md`, `docs/RUNBOOK.md`, `prereg/v1.1_proposed.md` (`status: proposed, PENDING-PI` for C1–C4, CM-G1, CM-G2, tolerances, C2/C4 layouts), and one-line superseded banners on `09`, `12`, `13`, `STUDY_GUIDE`.
