# C0 + C1 Proposed Freeze Pack (PI review required)

**Status:** PROPOSED — not auto-frozen. No scientific freeze until PI signs.  
**Scope:** C0 parity and C1 Pythia 160M→1B only. CM2 out of scope (no auto-start).  
**Branch:** `prep/v1.1`  
**All-inclusive budget ceiling:** **₹350** (science + provisioning + storage + collection + pause).

---

## 1. Exact C0 reference cells

| cell_id | src | tgt | k | obj | method | seed | Reference JSON |
|---------|-----|-----|---|-----|--------|------|----------------|
| `S70m_T410m_k12_mse_s0` | S:70m | 410m | 12 | mse | stitch | 0 | `results/E1/S70m_T410m_k12_mse_s0.json` |
| `S70m_T410m_k18_kl_s0` | S:70m | 410m | 18 | kl | stitch | 0 | `results/E1/S70m_T410m_k18_kl_s0.json` |
| `S160m_T410m_k24_kl_s0` | S:160m | 410m | 24 | kl | stitch | 0 | `results/E1/S160m_T410m_k24_kl_s0.json` |

Config: `configs/C0_parity.yaml` · run_id: `c0_parity_v1_1`

### Fitting-data hashes

| fit_hash | pile eval_hash | wiki eval_hash |
|----------|----------------|----------------|
| `33b5f0a95158` | `3f34b72b713e` | `93c29737f75a` |

### Proposed C0 tolerances (accepted in principle; PENDING-PI final sign-off)

| Check | Tolerance |
|-------|-----------|
| CPU MSE \|ΔKL\| | ≤ `1.0e-3` |
| GPU MSE relative ΔKL | ≤ `1.0e-3` |
| GPU KL relative | ≤ `0.02` |
| Per-sequence Δ vs seed-0 bootstrap CI | required |
| fit/eval hashes | exact |

**Stop:** C0 fail → refuse C1. Gate uses **downloaded** `parity_report.json`, not stale ledger alone.

---

## 2. C1 design

| Item | Spec |
|------|------|
| Pair | Pythia **160M → 1B** |
| Depths | **k=12** vs **k=16** (predeclared) |
| Seeds | `{0,1,2}` paired |
| Primary | **D12** = KL(q₁₆) − KL(q₁₂); positive ⇒ interior beats terminal readout |
| Objective | `kl`; Ridge init + Adam affine (`lr=3e-3`, `steps=200`, `batch=8`) |
| Fit/eval | n_fit=512, n_eval=64, seq=128; pile held-out + wiki transfer |
| Config | `configs/C1_160m_1b.yaml` · run_id: `c1_160m_1b_v1_1` |

Prespecified geo/func contrast: `geometric_k=16`, `functional_k=12` — **no** post-hoc peak selection.

---

## 3. Model / dataset revisions

From `configs/revisions.yaml`: 70m / 160m / 410m / 1b pins; pile `127bfedc…`; wiki `b08601e0…`.

---

## 4. Outcomes & stop rules

Positive / null / negative D12 as previously specified. Stops: dirty tree; C0 fail; budget/deadline; unrelated instance after resume; provenance fail on skip; **no CM2 auto-start**.

---

## 5. Ops binding (not science freeze)

- Ceiling **₹350 all-inclusive** @ ₹99.40/h planning + actual storage.  
- Resume may change machine_id; ledger lineage + continuity (name/storage/region).  
- Deploy: isolated `/tmp/cognitivemachina_c0c1`; prefer `--bundle` (no secrets in shell).  
- Do not modify CR 611230/609620 venvs or caches.  
- Scenarios: fresh 100GB · existing 150GB · existing 350GB isolated.

See `docs/PRODUCTION_OPS_C0_C1.md`, `docs/CKA_R2_AUDIT.md`.

---

## 6. PI signature

```
PI name: ____________________  Date: __________
Approve C0 tolerances? [ ] Y [ ] N
Approve C1 D12 + k∈{12,16} + seeds{0,1,2}? [ ] Y [ ] N
Approve ₹350 all-inclusive ceiling? [ ] Y [ ] N
Freeze commit SHA: ____________________
```
