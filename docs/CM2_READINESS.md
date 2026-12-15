# CM2 Readiness Report — Qwen3-0.6B → 1.7B

**Status:** implementation ready for PI review; **not scientifically frozen**; **no GPU launch**.  
**Freeze pack:** [`prereg/CM2_FREEZE_PACK_proposed.md`](../prereg/CM2_FREEZE_PACK_proposed.md)  
**Does not auto-start after C1.**  
**Branch:** `prep/v1.1`

## Full commit SHA

`753cc5d20174c0dcee0019eeba623d57598daaab` (CM2 production pack on `prep/v1.1`)

---

## Implementation status

| Component | State |
|-----------|--------|
| Campaign YAML `option_1_7b` (14 cells) | Ready |
| Pinned revisions | `configs/revisions.yaml` |
| Tokenizer gate | `verify_tokenizers_identical` in campaign + remote launcher |
| Shuffled controls | Executable required_controls (k=21,28 s0) |
| Metrics (CKA, R², KL, native, agreement) | Wired in `run_cell` |
| Prespecified geo/func contrast | `xscale.dissociation` + `cm2_preflight` |
| CPU preflight (no downloads) | `xscale/cm2_preflight.py` |
| Ops launcher | `scripts/jl_cm2_orchestrate.py` + `configs/jl_cm2.yaml` |
| Recovery / actual billing / resume-ID | Reused from hardened C0+C1 stack (launcher file untouched) |

---

## Scientific assumptions

1. Instruct-matched Qwen3 pair; identical tokenizers.
2. Raw pile/wiki windows — **no chat template** in fit/eval.
3. Predeclared depths only `{7,14,21,28}`; no post-hoc depth selection.
4. Fitting seeds estimate map-fit variance only (N=1 family until Gate CM-G2).
5. Draft-accept metrics are teacher-forced estimates, not measured latency.

---

## Experiment card

| Field | Value |
|-------|-------|
| Gate | CM-G2 |
| Source → target | Qwen3-0.6B → Qwen3-1.7B |
| Depths | 7, 14, 21, 28 |
| Seeds | 0, 1, 2 paired |
| Cells | 12 stitch + 2 shuffled = 14 |
| Primary analyses | Depth KL/CKA/R² curves; seed-level dissociation; D_k vs k=28; G vs native |
| dtype | bfloat16 |
| Ceiling | ₹500 all-inclusive |

---

## Compute / storage

| Item | Estimate |
|------|----------|
| Science GPU hours | 4.7 |
| Ops overhead | **0.25** (resume/deploy/pull/pause) |
| All-in hours | 4.95 |
| Storage | 100 GB planned (set actual from `jl list`) |
| Conservative @ ₹99.40/h + storage | **≈₹498.47** (within ₹500) |

Run: `uv run python -m xscale.cm2_preflight` — refuse launch if actual storage pushes all-in over ceiling.

Model download ≈ **1.2 + 3.4 GB**. Isolated root `/tmp/cognitivemachina_cm2`. A100 40GB bf16: fits (estimate).

---

## Dry-run commands

```bash
uv run python -m xscale.cm2_preflight
uv run python -m xscale.run_campaign configs/CM2_qwen3_reduced.yaml --option option_1_7b --dry-run --show-cells
uv run python scripts/jl_cm2_orchestrate.py --plan --storage-gb 100
uv run python scripts/jl_cm2_orchestrate.py --execute --machine-id <ID>   # dry
```

## Launch commands (PI-approved only — do not run now)

```bash
uv run python scripts/jl_cm2_orchestrate.py --execute --live --bundle \
  --machine-id <PAUSED_ID> --gpu A100 --storage-gb <GB>
```

---

## Remaining blockers

1. PI freeze signature on CM2 pack.  
2. All-inclusive overhead may need PI confirmation vs ₹500.  
3. Clean git tree + dedicated `cm-*` instance.  
4. First-time HF download of Qwen weights on instance (operator-controlled).  
5. C0+C1 not a hard scientific prerequisite, but programme may sequence after C1 by policy.
