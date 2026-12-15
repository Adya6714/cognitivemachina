# S7 Readiness — Computational-State Bridge Interface

**Status:** CPU export contract + alignment/functional harness ready; **no GPU**; **no cross-repo runtime dependency**.  
**Design study:** [`docs/S7_BRIDGE_STUDY.md`](S7_BRIDGE_STUDY.md)

---

## Full commit SHA

`a53cd97226a286675449fecefc259924214fa8c9` (S7 bridge introduction on `prep/v1.1`)

---

## Implementation status

| Component | State |
|-----------|--------|
| CR export contract | `xscale/s7_bridge.py` → `cr_export_contract()` |
| Required fields + causal probe gate | Ready |
| CPU linear CKA / ridge R² alignment | Ready |
| Minimal functional transfer harness | Ready (ridge probe + shuffle control) |
| Claim policy | No computation-transfer claim without causal probe beat |
| Schema reuse | Aligns with `schemas/representation_analysis.schema.json` conceptually |
| Cross-repo imports | **None** |

---

## Scientific assumptions

1. Geometric alignment (CKA/R²) alone does **not** establish transfer of computation.
2. A causal downstream-use test (probe / arithmetic outcome) is mandatory for any transfer claim.
3. Wrong-state and shuffled controls must fail if the effect is causal (`S7_BRIDGE_STUDY` T2/T3).
4. CM and CR remain independently executable; file export/import only.

---

## What CR S1/S2 must export

Exact contract from `cr_export_contract()`:

| File | Role |
|------|------|
| `manifest.json` | schema_version, experiment_id, model_id, revision, layer_index, token_positions, dtype/shape, sequence_ids, prompt_hashes, representation pointer, **causal_probe_spec** |
| `representations.npz` | `H` [N,D], `sequence_ids`, `token_positions` |
| `prompts.jsonl` | sequence_id, prompt_text_hash, optional text |
| `causal_probe.json` | probe_type, labels, train/eval ids, metric, no-future-leakage attestation |
| Optional `logits.npz` / tokenizer fingerprint | For KL pairing with CM |

Without `causal_probe_spec`, only geometric alignment is reportable.

---

## Experiment card (CPU smoke)

| Field | Value |
|-------|-------|
| Harness | `xscale/s7_bridge.py` |
| Metrics | linear CKA, ridge R², mean cosine; functional eval R² vs shuffle |
| Claim gate | `delta_vs_shuffle > 0.05` |
| GPU | None |

---

## Compute / storage

| Item | Estimate |
|------|----------|
| CPU smoke | 0 GPU-h |
| Future GPU vignette | PI ceiling TBD; not started from this pack |

---

## Dry-run commands

```bash
uv run python -m xscale.s7_bridge --export-contract-only --out runs/s7_cpu_smoke/contract.json
uv run python -m xscale.s7_bridge --out runs/s7_cpu_smoke/summary.json
uv run pytest tests/test_s7_bridge.py -q
```

## Launch

No GPU launch path in this pack.

---

## Remaining blockers

1. CR side must emit export files conforming to the contract.  
2. Full vignette GPU (T0–T4) awaits PI + family choice (Pythia vs Qwen).  
3. Do not claim computation transfer from alignment metrics alone.
