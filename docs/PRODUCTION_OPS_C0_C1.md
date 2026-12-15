# Production ops — C0+C1 Mac-side JarvisLabs launcher

**No automatic GPU start.** Default is plan/dry-run.  
**PAUSED.json** stops research cells only; **`jl pause`** stops GPU billing (issued after verified local pull).

## Prerequisites

- Branch `prep/v1.1`, clean tree for `--execute --live`
- `jl` CLI authenticated (`jl list --json`)
- Dedicated CM instance preferred; CR `rc-e4`/`rc-s5` refused unless `allow_reuse_cr_instance: true`
- Never modify CR `.venv`; remote uses `/tmp/cognitivemachina_c0c1` + isolated `uv`
- Account **actual** `storage_gb` (CR 611230 = 350GB)

## Plan (cost scenarios, no GPU)

```bash
cd /path/to/cognitivemachina   # prep/v1.1 worktree
uv run python scripts/jl_c0_c1_orchestrate.py --plan
# or with known disk:
uv run python scripts/jl_c0_c1_orchestrate.py --plan --storage-gb 350
```

Prints catalogue **ex-GST**, catalogue **+GST**, and **conservative ₹99.40/h** totals vs ₹320 ceiling.

## Dry orchestration (no jl resume)

```bash
uv run python scripts/jl_c0_c1_orchestrate.py --execute
```

## Live orchestration (PI-approved only)

```bash
# Bind explicit instance + GPU SKU
uv run python scripts/jl_c0_c1_orchestrate.py --execute --live \
  --machine-id <ID> --gpu A100 --storage-gb <GB_FROM_jl_list>
```

Sequence: validate env → `jl resume <ID> -g A100` → isolated deploy → C0 → pull/verify → **refuse C1 unless C0 PASS** → C1 → pull/verify → `jl pause` → **stop (no CM2)**.

## Monitoring

```bash
jl list --json
jl status <ID>          # if available
tail -f runs/_ops/c0_c1/ledger.json
ls runs/_ops/c0_c1/diagnostics/
# After pull:
uv run python scripts/verify_run.py --verify runs/c0_parity_v1_1
uv run python scripts/verify_run.py --verify runs/c1_160m_1b_v1_1
```

## Manual pause (emergency)

```bash
jl pause <ID> -y
```

## Resume without duplicate cells

Re-run the same `--run_id`. Campaign validates cell SHA256, config fingerprint, model revisions, fit_hash presence, and code provenance before skip. Ledger `spent` is **not** reset.

## Campaign-only (already on resumed GPU)

```bash
uv run python -m xscale.run_campaign configs/C0_parity.yaml --device cuda --dtype float32 --run_id c0_parity_v1_1
# only after C0 PASS:
uv run python -m xscale.run_campaign configs/C1_160m_1b.yaml --device cuda --dtype float32 --run_id c1_160m_1b_v1_1
```
