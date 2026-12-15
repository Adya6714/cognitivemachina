# Production ops — C0+C1 Mac-side JarvisLabs launcher

**No automatic GPU start.** Default is plan / dry-run (no ledger writes, no deadline).  
**PAUSED.json** ≠ **`jl pause`**. Resume may allocate a **new machine_id**.

## Ceiling

**₹350 all-inclusive** (C0 + C1 + resume/deploy/pull/pause overhead + actual storage).  
Do not exclude ops to fit the budget.

## Instances (do not modify CR)

| ID | Name | GPU | Storage | Note |
|----|------|-----|---------|------|
| 611230 | rc-e4 | A30 | 350GB | CR caches; isolated `/tmp` only if PI allows |
| 609620 | rc-s5 | A30 | 150GB | contents unknown; isolated `/tmp` only if PI allows |
| (none assumed) | cm-* | A100 | 100GB | Preferred **fresh** deploy when creatable |

## Plan

```bash
uv run python scripts/jl_c0_c1_orchestrate.py --plan --storage-gb 100
uv run python scripts/jl_c0_c1_orchestrate.py --plan --scenario fresh_100
uv run python scripts/jl_c0_c1_orchestrate.py --plan --scenario existing_150
uv run python scripts/jl_c0_c1_orchestrate.py --plan --scenario existing_350
```

## Dry execute (no jl, no ledger mutation)

```bash
uv run python scripts/jl_c0_c1_orchestrate.py --execute --machine-id <PAUSED_ID>
```

## Live (PI-approved only)

Repo is currently **public**; still prefer bundle so no credentials appear in argv/logs:

```bash
uv run python scripts/jl_c0_c1_orchestrate.py --execute --live --bundle \
  --machine-id <PAUSED_ID> --gpu A100 --storage-gb <GB_FROM_jl_list>
```

Flow: parse `jl resume --json` → new ID → poll ready → validate name/storage/region/GPU → bind ledger → isolated deploy → C0 → pull → **gate on downloaded parity_report** → C1 → pull → `jl pause` **new ID** → verify Paused → stop (no CM2).

## Failure handling

| Kind | Auto-pause? | Why |
|------|-------------|-----|
| `compute_failure` / `bootstrap_failure` / `parity_not_pass` | Yes | No at-risk `/tmp` science, or already pulled |
| `transfer_failure` / `verification_failure` | **No** | Outputs may exist only under ephemeral `/tmp/...` |

On transfer/verify failure the launcher:
1. Flushes **actual** elapsed GPU seconds into the ledger (not phase estimates)
2. **Preserves** the spending deadline
3. Prints a billing alert + exact `pull_runs.sh` / `verify_run.py` / `jl pause` recovery commands
4. Leaves the instance **RUNNING** until the operator verifies local preservation

Never leave an idle billing GPU after compute/bootstrap failure without a pause attempt.
