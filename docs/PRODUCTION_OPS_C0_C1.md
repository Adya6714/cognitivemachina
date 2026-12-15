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

Bootstrap / parity / SSH failure → diagnostics + `jl pause` on the **current** bound ID. Never leave an idle billing GPU without explicit pause attempt.
