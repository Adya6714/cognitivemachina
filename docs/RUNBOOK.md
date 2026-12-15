# JarvisLabs A100 40GB Execution Runbook (`v1.1`)

> **Pre-flight rule:** Do **not** launch a GPU instance until the PI has approved [`prereg/v1.1_proposed.md`](../prereg/v1.1_proposed.md) (`CM1–CM4`, `C0` tolerances, `C2` & `C4` layouts) and the approved commit is pushed to the remote branch. Never put tokens or API keys inside git-tracked files or `.env` committed to the repo.
>
> Readiness pack (commands, budgets, CM2/CM3): [`CM_READINESS.md`](CM_READINESS.md). Findings inventory: [`FINDINGS_INVENTORY.md`](FINDINGS_INVENTORY.md). **C4 GPU spend is not authorised** until PI approval — use CPU cached diagnosis first (`xscale/analyze_c4_cached.py`).

---

## 0. Billing & Budget Reference
- **Default hardware:** JarvisLabs **A100 40GB**
- **Compute rate:** ₹84.24/h + 18% GST = **₹99.40/h**
- **Storage rate:** **₹1.30/h per 100 GB** (billed continuously while instance/storage exists — delete immediately after phase rsync & verify)
- Check dry-run estimates locally before provisioning:
  ```bash
  uv run python -m xscale.run_campaign --all --dry-run
  ```

---

## 1. Local Pre-Flight (Before Provisioning GPU)
1. Confirm clean git tree on the approved commit and verify CPU lint + tests pass:
   ```bash
   git status --short
   make lint
   make test
   ```
2. Confirm primary `main` checkout is clean and you are deploying the approved `prep/v1.1` (or tagged) commit.
3. Verify local destination disk has enough space (`~1–5 GB` per phase for `runs/<run_id>/`).

---

## 2. Create Instance & Set Up Environment
1. Provision a **JarvisLabs A100 40GB** instance with at least `100 GB` storage (use `A100 80GB` only if PI approves optional C7).
2. SSH into the instance and clone the repo at the exact approved commit:
   ```bash
   git clone <REPO_URL> cognitivemachina
   cd cognitivemachina
   git checkout <APPROVED_BRANCH_OR_COMMIT>
   git status --short   # MUST be empty; --device cuda refuses dirty trees
   ```
3. Sync the exact locked Python 3.13 environment with `uv`:
   ```bash
   uv sync --frozen --group dev
   ```
   (If `uv` is not pre-installed: `curl -LsSf https://astral.sh/uv/install.sh | sh`.)
4. Sanity-check CUDA visibility:
   ```bash
   uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```

---

## 3. Pre-Download Pinned Models & Datasets
Pre-cache the exact HF commit SHAs from [`configs/revisions.yaml`](../configs/revisions.yaml) so downloads do not stall mid-phase.

For **C0 / C1** (`70m`, `160m`, `410m`, `1b` + datasets):
```bash
uv run python -c '
from xscale.common import load, make_sequences, tokenizer
for m in ["70m", "160m", "410m", "1b"]:
    tokenizer(m)
    load(m, device="cpu")
tok = tokenizer("410m")
make_sequences("pile", 512, 128, "fit", seed=0, tok=tok)
make_sequences("wiki", 64, 128, "eval", seed=100, tok=tok)
print("Pre-download complete.")
'
```
For **C2** (`1.4b`, `2.8b`) or **C3** (`qwen3-0.6b`, `qwen3-1.7b` or `qwen3-4b`), substitute the phase's model keys from `configs/revisions.yaml` (`"1.4b"`, `"2.8b"`, `"qwen3-0.6b"`, `"qwen3-1.7b"`, `"qwen3-4b"`).
> If disk space is tight across C2/C3, pull finished `runs/` locally and clear unused HF model blobs from `~/.cache/huggingface/hub/` between phases rather than expanding volume size.

---

## 4. Run GPU Verification Tests
Run the GPU-marked pytest suite (`make test-gpu` runs C0 parity check on CUDA and Qwen3 `bfloat16` self-injection + tokenizer check when CUDA is present, or run individually):
```bash
uv run pytest tests/test_models_and_guards.py tests/test_parity_and_manifest.py
```

---

## 5. Run C0 Parity First (Hard Stop Rule)
Run the 3-cell C0 parity harness against [`results/E1/`](../results/E1/):
```bash
uv run python -m xscale.parity --device cuda --dtype float32 --out_dir runs/c0_parity
```
Inspect `runs/c0_parity/parity_report.json`:
- Verify `"status": "PASS"` and `"passed": true`.
- Verify all `fit_hash` (`33b5f0a95158`) and `eval_hash` (`pile: 3f34b72b713e`, `wiki: 93c29737f75a`) match identically (`DATA_DRIFT` absent).
- Verify CPU/GPU tolerances:
  - MSE (`S70m_T410m_k12_mse_s0`): GPU `rel_diff <= 1e-3`
  - KL (`S70m_T410m_k18_kl_s0`, `S160m_T410m_k24_kl_s0`): `rel_diff <= 0.02` and every per-sequence diff inside centered seed-0 bootstrap CI.

**STOP RULE:** If C0 reports `DATA_DRIFT` or fails any numerical tolerance:
1. Pull `runs/c0_parity` back to local disk (`scripts/pull_runs.sh`).
2. **Delete the JarvisLabs instance immediately.**
3. Debug locally before spending any C1–C4 GPU hours.

---

## 6. Run Approved Phases (`C1–C4`)
Run one phase at a time with explicit `--run_id` and PI-approved `--option`:

- **C1 (6 cells, ~2h, ~Rs 201.40):**
  ```bash
  uv run python -m xscale.run_campaign configs/C1_160m_1b.yaml \
    --device cuda --dtype float32 --run_id c1_v1_1
  ```
- **C2 (24 or 48 cells, ~8h / ~16h):**
  ```bash
  uv run python -m xscale.run_campaign configs/C2_large_pythia.yaml \
    --option option_24 --device cuda --dtype float32 --run_id c2_v1_1
  # or --option option_48 if approved by PI
  ```
- **C3 (12 cells, Qwen3, ~4h / ~5h, `bfloat16`):**
  ```bash
  uv run python -m xscale.run_campaign configs/C3_qwen3.yaml \
    --option option_1_7b --device cuda --dtype bfloat16 --run_id c3_v1_1
  # or --option option_4b if CM2 selects Qwen3-4B
  ```
- **C4 (12 or 36 cells, native-gap diagnosis, ~3h / ~9h):**
  ```bash
  uv run python -m xscale.run_campaign configs/C4_native_gap.yaml \
    --option option_12 --device cuda --dtype float32 --run_id c4_v1_1
  # or --option option_36 if approved by PI
  ```

Each campaign run automatically writes:
- `runs/<run_id>/manifest.json` (git commit, config hash, pinned revisions, timings, INR cost)
- `runs/<run_id>/cells/*.json` (per-cell metrics & per-sequence arrays)
- `runs/<run_id>/maps/*.pt` (fitted maps)
- `runs/<run_id>/c5/*.pt` (subsampled tensors for offline C5 geometry checks)
- `runs/<run_id>/analysis/c5_summary.json` and `c5_tables.md`
- `runs/<run_id>/SHA256SUMS`

---

## 7. Rsync Back & Verify Checksums (Local Machine)
From your **local laptop**, pull each completed run directory and verify integrity before touching the instance:
```bash
./scripts/pull_runs.sh <user>@<host> <remote_repo_path> <run_id> [ssh_port]
```
For example:
```bash
./scripts/pull_runs.sh root@ssh.jarvislabs.ai /root/cognitivemachina c1_v1_1 22
```
Confirm verification passes locally:
```bash
uv run python scripts/verify_run.py --verify runs/c1_v1_1
```
Then you can re-run or extend C5 offline anytime on CPU with zero GPU spend:
```bash
uv run python -m xscale.analyze_c5 runs/c1_v1_1
```

---

## 8. Delete the Instance
1. Confirm `SHA256 VERIFY OK` locally for every phase run (`manifest.json`, `cells/`, `maps/`, `c5/`, `analysis/`).
2. **Delete the JarvisLabs instance and its volume** from the JarvisLabs dashboard immediately so compute (`₹99.40/h`) and storage (`₹1.30/h per 100 GB`) billing stops.

---

## Legacy Script Note (`diag_single_pos.py`)
- `xscale/diag_single_pos.py` (v1.0 Amendment A7 single-position diagnostic) **needs regenerated maps**: the original v1.0 `runs/E1/*.pt` map checkpoints are not stored in git. Pass `--maps_dir runs/<run_id>/maps` (or regenerate the required map checkpoints first) before invoking `diag_single_pos.py`.
