# C0 + C1 Proposed Freeze Pack (PI review required)

**Status:** PROPOSED — not auto-frozen. No preregistration freeze until PI signs.  
**Scope:** C0 parity and C1 Pythia 160M→1B only. CM2/C6/C7/CM3 out of scope.  
**Branch:** `prep/v1.1`  
**Combined budget ceiling:** ₹320 (conservative planning). CM2 remains separate ≤ ₹500 and is **not** auto-started.

---

## 1. Exact C0 reference cells

| cell_id | src | tgt | k | obj | method | seed | Reference JSON |
|---------|-----|-----|---|-----|--------|------|----------------|
| `S70m_T410m_k12_mse_s0` | S:70m | 410m | 12 | mse | stitch | 0 | `results/E1/S70m_T410m_k12_mse_s0.json` |
| `S70m_T410m_k18_kl_s0` | S:70m | 410m | 18 | kl | stitch | 0 | `results/E1/S70m_T410m_k18_kl_s0.json` |
| `S160m_T410m_k24_kl_s0` | S:160m | 410m | 24 | kl | stitch | 0 | `results/E1/S160m_T410m_k24_kl_s0.json` |

Config: `configs/C0_parity.yaml` · runner: `xscale.parity.run_parity` · run_id (ops): `c0_parity_v1_1`

### Fitting-data hashes (must match)

| cell | fit_hash | pile eval_hash | wiki eval_hash |
|------|----------|----------------|----------------|
| all three (same fit/eval draws at seed 0, n_fit=512, n_eval=64, seq=128) | `33b5f0a95158` | `3f34b72b713e` | `93c29737f75a` |

`require_exact_data_hashes: true`

---

## 2. Numerical tolerances (C0)

From `configs/C0_parity.yaml` (PENDING-PI confirmation of absolute levels):

| Check | Tolerance |
|-------|-----------|
| CPU MSE \|ΔKL\| | ≤ `1.0e-3` |
| GPU MSE relative ΔKL | ≤ `1.0e-3` |
| GPU KL relative | ≤ `0.02` (2%) |
| Per-sequence Δ vs seed-0 bootstrap CI | required (`require_seq_diff_within_seed0_ci: true`) |
| fit_hash / eval_hash | exact match |

**Stop rule:** Any C0 failure → write `PAUSED.json` with `C0_PARITY_FAILED`; **refuse C1**. Mac orchestrator also refuses C1 unless ledger `c0_status == PASS`.

---

## 3. Dataset hashes / pinned revisions

From `configs/revisions.yaml`:

| Resource | repo_id | revision |
|----------|---------|----------|
| pile (fit docs [0,5000), eval [5000,10000)) | NeelNanda/pile-10k | `127bfedcd5047750df5ccf3a12979a47bfa0bafa` |
| wiki (WikiText-103 test) | Salesforce/wikitext | `b08601e04326c79dfdd32d625aee71d232d685c3` |

Sequence construction: one window per document; fit and eval are disjoint pile index ranges (`xscale.common.make_sequences`).

---

## 4. Model revisions (C0 + C1)

| Short | repo_id | revision |
|-------|---------|----------|
| 70m | EleutherAI/pythia-70m | `a39f36b100fe8a5377810d56c3f4789b9c53ac42` |
| 160m | EleutherAI/pythia-160m | `50f5173d932e8e61f858120bcb800b97af589f46` |
| 410m | EleutherAI/pythia-410m | `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f` |
| 1b | EleutherAI/pythia-1b | `f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2` |

C1 pair: **S:160m → 1b** (L=16 layers).

---

## 5. D12 definition and sign

For target with terminal depth \(L=16\):

\[
D_{12} = \mathrm{KL}(p_T \| q_{16}) - \mathrm{KL}(p_T \| q_{12})
\]

- **Positive \(D_{12}\)** ⇒ interior three-quarter depth (k=12) beats terminal readout (k=16).  
- **Prospective primary endpoint** for C1 / Gate CM-G1.  
- Report D12 (and D16≡0 by definition vs itself) **whichever way it falls**.  
- Separately log \(G = \mathrm{KL}(p_T\|p_S) - \mathrm{KL}(p_T\|q_k)\) (native-source comparison); do not conflate \(G\) with \(D_k\).

Implementation helper: `xscale.dissociation.d_k(kl_terminal, kl_interior)`.

---

## 6. k=12 / k=16 paired fitting design

| Item | Spec |
|------|------|
| Depths | **Predeclared** `{12, 16}` only — no post-hoc depth search |
| Pairing | Same fit sequences per seed across both depths |
| Seeds | `{0, 1, 2}` (three paired fitting seeds) |
| Cells | 6 stitch cells: `S160m_T1b_k{12,16}_kl_s{0,1,2}` |
| Config | `configs/C1_160m_1b.yaml` · run_id (ops): `c1_160m_1b_v1_1` |

**Do not** retune layer selection from observed evaluation results.

---

## 7. Fitting objective and optimizer

| Item | Spec |
|------|------|
| Objective | `kl` — minimize \(\mathrm{KL}(p_T \| p_{\mathrm{stitched}})\) |
| Init | Ridge onto target residual \(R_k\) (`lambda_rel = 1e-3`, float64 closed form) |
| Fine-tune | Scale-aware affine `(M, c)` through frozen target blocks `k..L` |
| Optimizer | Adam, `lr = 3e-3`, `steps = 200`, `batch_size = 8` |
| Fit / eval size | `n_fit=512`, `n_eval=64`, `seq=128` |
| Method | `stitch` |

Matches E1 defaults; see `xscale/run_cell.py`.

---

## 8. Held-out sequence evaluation

- **Fit:** pile docs `[0, 5000)` with seed-specific permutation.  
- **Eval (primary):** pile docs `[5000, 10000)` — **genuine held-out documents** (not positions from fit docs).  
- **Transfer check:** WikiText-103 test (domain shift).  
- Metrics on positions predicting tokens `2..T-1` (exclude position-0 anchor).  
- Map is **not** refit on eval tokens; R²/CKA use eval activations under the frozen fitted map.

---

## 9. Native-source comparison

For each cell and split, log:

- `target_kl` = \(\mathrm{KL}(p_T \| q_k)\)
- `native_source_kl` = \(\mathrm{KL}(p_T \| p_S)\)
- Agreement / draft-accept **estimates** (teacher-forced; not latency claims)

Primary C1 claim uses **D12** (readout comparator), not “beats native source.” Native-source wins remain expected from E1 (\(G<0\)).

---

## 10. Sequence-level vs fit-seed uncertainty

| Unit | What it estimates | Use |
|------|-------------------|-----|
| Sequence bootstrap (within a fixed map) | Eval-document uncertainty | Secondary / within-seed CIs |
| Fit seeds `{0,1,2}` | Map-fit variance | **Primary** for D12 sign/robustness |

Fitting seeds are **not** independent model replications or independent families (`dissociation.seed_level_dissociation`).

---

## 11. Outcomes (prespecified)

| Outcome | Criterion (Pile, seed-level) |
|---------|------------------------------|
| **Positive** | Mean \(D_{12} > 0\) and seed-level support consistent with CM-G1 (CI / sign across seeds as implemented in analyze) |
| **Null** | \(D_{12}\) CI includes 0 / mixed seed signs — narrows interior-depth claim toward 410m-target evidence |
| **Negative** | Mean \(D_{12} < 0\) with seed-level support — terminal readout preferred functionally at this pair |

Geometric–functional **dissociation** requires the **prespecified** contrast (`prespecified_geo_func_contrast` with `geometric_k=16`, `functional_k=12`), **not** post-hoc argmax CKA vs argmin KL over a larger sweep.

---

## 12. Stop rules

1. Dirty git tree → refuse GPU / refuse `--execute --live`.  
2. C0 parity fail → refuse C1.  
3. Projected cell/phase exceeds remaining **conservative** budget or persistent deadline → stop before launch; `jl pause` after diagnostics.  
4. Instance ID change vs ledger → refuse.  
5. CR instance names (`rc-e4`, `rc-s5`) refused unless `allow_reuse_cr_instance: true`; never modify CR `.venv`.  
6. Provenance validation fail on resume skip → refuse skip (re-run or abort).  
7. **Do not** auto-start CM2 after C0+C1.

---

## 13. Prespecified geometric vs functional contrast

```text
geometric_k = 16   # terminal readout — geometric similarity often peaks here
functional_k = 12  # three-quarter depth — prospective D12 optimum
```

Report per seed: whether CKA prefers 16 while KL prefers 12, and \(D_{12}\).  
**Forbidden:** claim dissociation by selecting peaks after seeing the depth curve.

---

## 14. File hashes (SHA-256)

Pre-commit digests (re-verify after the freeze commit SHA is known; content of this pack file itself will change if edited post-hash).

| SHA-256 | Path |
|---------|------|
| `a1eaa100dab150ac79ed97c90feec20388df46b9d84ede688e6b146e9a2368f4` | `configs/C0_parity.yaml` |
| `182bdbdd39d59a5c87b947f1a9dc9b7a10d9467b0fda401d22f35c5df4872491` | `configs/C1_160m_1b.yaml` |
| `9bd6591c99aa7fec19a4475a67bbebe98fc30f7ee4adbc763493e53e39024937` | `configs/jl_c0_c1.yaml` |
| `315d132e05dc77ef3fac60b4fcc51cf342c4a9f286ccb65a7b3b3db7adad6848` | `configs/billing.yaml` |
| `ed20c442c7827b6d56d41201c0dfd416127bfc2e68cf1c010a7527aed64956fc` | `configs/revisions.yaml` |
| `2198d47f8e9e85f4d78cb472d78065b9597f499e8175027edae9695c33198fff` | `xscale/parity.py` |
| `be5ae597f067a2eaada2339aa626b4be5f988232f795067006f6d292102d5b2c` | `xscale/run_cell.py` |
| `ae8487ff6b350821fd7f9b237b644311c06e238effb389ba5451871ee1c9e4e2` | `xscale/run_campaign.py` |
| `6d9351ec9050bb08ec06ad2af75817ac3aadd0730d6b2e77a767f7ac942576e7` | `xscale/ops_ledger.py` |
| `b8dd4917b29c2f86d9c97f216221745415940a896242d8bddd7135ba9b3a665f` | `xscale/dissociation.py` |
| `54c5a3227fd8abd1ef648be59903f76b603cb004b5f0188706fa10ccc99aecb7` | `xscale/common.py` |
| `046bae20031f947349ce3a4f722dd379b87154d1e63810f78b567b075de25097` | `xscale/analyze_c5.py` |
| `3c97425a250300b5e3bf4d609e661ede3a414f995242bd2068d5c59eedaa29c6` | `scripts/jl_c0_c1_orchestrate.py` |
| `9a9fa7a4f77a225f0de024797a439d849a3515720949b8618e1bb529be4e0382` | `docs/CKA_R2_AUDIT.md` |
| `054d1b77bd0b4319144bcc4b7a3af85b037f284c351fa224c63c2610ac357e70` | `results/E1/S70m_T410m_k12_mse_s0.json` |
| `86d42e5d7334b293f1130757f8b8d6e3f0df9c79a73c6c850850402d02919ac4` | `results/E1/S70m_T410m_k18_kl_s0.json` |
| `485b20bb52a2b1f1a12c515ae4c5244ed1d5b330b42d54d0fa16710748c00861` | `results/E1/S160m_T410m_k24_kl_s0.json` |

**Cost note (ops, not science freeze):** science-only C0+C1 @ 100GB ≈ ₹302.10 conservative (within ₹320). Reusing CR **350GB** disk pushes with-ops overhead over ceiling — prefer dedicated ≤100GB CM volume.

---

## 15. PI signature block (blank)

```
PI name: ____________________
Date: ____________________
Approve C0 tolerances? [ ] Y [ ] N
Approve C1 D12 primary + k∈{12,16} + seeds{0,1,2}? [ ] Y [ ] N
Approve ₹320 combined ceiling @ ₹99.40/h planning? [ ] Y [ ] N
Freeze commit SHA: ____________________
```
