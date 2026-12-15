# CM2 Proposed Freeze Pack — Qwen3-0.6B → 1.7B (PI review required)

**Status:** PROPOSED — not auto-frozen.  
**Branch:** `prep/v1.1`  
**Config:** `configs/CM2_qwen3_reduced.yaml` · option `option_1_7b`  
**All-inclusive ceiling:** **₹500** (science + provisioning + storage + collection + pause).  
**Ops:** `configs/jl_cm2.yaml` · `scripts/jl_cm2_orchestrate.py`  
**Does not auto-start after C1.**

---

## 1. Pair and revisions

| Role | Short | HF repo | Revision (pinned) |
|------|-------|---------|-------------------|
| Source | qwen3-0.6b | Qwen/Qwen3-0.6B | `c1899de289a04d12100db370d81485cdf75e47ca` |
| Target | qwen3-1.7b | Qwen/Qwen3-1.7B | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |

Family: Qwen3 (L=28). Instruct-matched pair; do not mix base/instruct.

---

## 2. Experimental cells (14)

| Class | Spec | Count |
|-------|------|------:|
| Stitch | k∈{7,14,21,28} × seeds{0,1,2} | 12 |
| Shuffled control | k∈{21,28} × seed 0 | 2 |
| **Total** | | **14** |

Relative depths: 0.25 / 0.50 / 0.75 / 1.00 of L=28.

---

## 3. Tokenizer / input alignment

- `verify_tokenizers_identical(qwen3-0.6b, qwen3-1.7b)` **required** before any cell.
- Fit/eval use **raw** pile/wiki windows with shared `prefix_token_id` (pad/bos).
- **Chat templates disabled** for CM2 fit/eval (avoids template mismatch masquerading as representation failure).

---

## 4. Data, leakage, optimizer

| Item | Spec |
|------|------|
| Fit | pile docs `[0,5000)`, n_fit=512, seq=128, seed-paired |
| Eval | pile `[5000,10000)` held-out; wiki domain-shift |
| Map | Frozen at eval; no train/eval document overlap |
| Objective | `kl` — KL(p_T ‖ q) |
| Init | Ridge λ_rel=1e-3 float64 |
| Fine-tune | Adam lr=3e-3, steps=200, batch=8 |
| dtype | bfloat16 (GPU) |

---

## 5. Metrics and orientation

| Metric | Definition |
|--------|------------|
| `target_kl` | mean KL(p_T ‖ q_stitched) |
| `native_source_kl` | mean KL(p_T ‖ p_S) |
| `D_k` | KL(q_28) − KL(q_k); positive ⇒ interior beats terminal |
| `G` | native_source_kl − target_kl |
| CKA / R² | held-out activations; map frozen |
| Agreement / draft_accept_estimate | teacher-forced; not latency claims |

Per-sequence metrics retained in cell JSON. Paired seed comparisons are primary uncertainty for map-fit.

---

## 6. Baselines and controls

- Native source (always logged).
- Terminal readout: k=28 stitch.
- Shuffled pairing control at **prespecified** k=21,28 seed 0.
- Prespecified geo/func contrast: geometric_k=28 vs functional_k=21 (and seed-level argmax CKA vs argmin KL over **only** {7,14,21,28}).
- **Forbidden:** post-hoc best-depth selection then claiming unbiased D_k.

---

## 7. Ops / recovery

- Isolated `/tmp/cognitivemachina_cm2`; prefer `--bundle`.
- Resume ID transition, actual elapsed billing, no auto-pause on transfer/verify failures (same hardened stack as C0+C1).
- A100 40GB bf16 preflight; model download ≈ 1.2 + 3.4 GB.

---

## 8. Outcomes (Gate CM-G2)

Report depth curves and seed-level dissociation whichever way they fall. Equal-size Qwen sibling absent — limitation.

---

## 9. PI signature

```
PI name: ____________  Date: ________
Approve CM2 0.6B→1.7B 14-cell design? [ ] Y [ ] N
Approve ₹500 all-inclusive ceiling? [ ] Y [ ] N
Approve chat-template-off / raw-window protocol? [ ] Y [ ] N
Freeze commit SHA: ____________________
```
