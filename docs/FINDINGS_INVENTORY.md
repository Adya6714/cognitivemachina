# Cognitive Machina — Existing Research Findings Inventory

**Branch:** `prep/v1.1`  
**Audit date:** 2026-12-15  
**Scope:** Completed v1.0 CPU experiments only. Frozen results under `results/` and `replication/results/` were not modified. Numerical claims below were recomputed from raw per-cell JSON.

**Provenance rule:** Keep Cognitive Machina identity separate from Computational Reasoning. Do not pool results across programmes. Do not claim speculative-decoding speed-up.

---

## 0. Cell census (E1)

| Bucket | Count | Notes |
|---|---|---|
| Primary cross-scale KL/MSE/id/klsrc into 410m | 61 | Sources `70m`, `160m`, `410m-deduped`, `410m-seed1` |
| Self-injection controls | 13 | `self0`/`self1`/`self2` into 410m |
| 600-step R1 long fits (`*_long`) | 6 | Same cells with `steps=600` |
| Partial 1b arm | 3 | `160m→1b` at `k∈{4,8,16}`, seed 0 only |
| **Total `results/E1/*.json`** | **79** | Matches README / plan |

Pinned evaluation hashes (all C0 reference cells):
- `fit_hash = 33b5f0a95158`
- `eval_hash(pile) = 3f34b72b713e`
- `eval_hash(wiki) = 93c29737f75a`

---

## 1. Experiment reports

### 1.1 E1 — Cross-scale affine state injection (main study)

| Field | Value |
|---|---|
| **Research question** | When a smaller Pythia final state is affinely mapped into a frozen larger model at depth \(k\) and upper blocks run, is the result closer to the larger model than a terminal linear read-out? Secondary: does geometric similarity track functional usability? |
| **Model pairs** | Sources: `EleutherAI/pythia-{70m,160m,410m-deduped,410m-seed1}`; Target: `EleutherAI/pythia-410m` (L=24). Partial arm: `160m → pythia-1b` (L=16). |
| **Injection layers** | Primary: \(k ∈ \{6,12,18,24\}\) on 410m. 1b arm: \(k ∈ \{4,8,16\}\) (three-quarter depth \(k=12\) **missing** — budget cut). |
| **Fitting objective** | Primary: KL-trained affine after ridge init (`obj=kl`, Adam 200 steps, lr=3e-3, batch=8). Controls: MSE ridge-only (`mse`), identity (`id`), train-to-source (`klsrc`). |
| **Seeds** | Prospective multi-seed for key KL cells: seeds `{0,1,2}` at \(k∈\{12,18,24\}\) for 70m/160m/410m-deduped. Other cells seed 0 only. |
| **Train / eval data** | Fit: Pile-10k docs 0–4999, `n_fit=512`, `seq=128`. Eval: Pile docs 5000–9999 + WikiText-103 test, `n_eval=64`, `seq=128`, eval seed = `100+fit_seed`. |
| **Main result (verified)** | **70m→410m \(D_{18}\)** = +0.136 nats/token; seed-level 95% t CI **[0.074, 0.198]**; WikiText mean +0.111, seed t CI **[0.062, 0.160]**. **160m→410m \(D_{18}\)** = +0.072; seed t CI **[0.015, 0.129]**; WikiText mean +0.038, seed t CI **[−0.016, 0.091]**. Equal-size siblings: \(D_{18} < 0\). **Native source wins all 16 primary source×depth KL cells** (\(G = \mathrm{KL}_\mathrm{src}-\mathrm{KL}_\mathrm{stitch} < 0\)). |
| **CIs** | Sequence bootstrap (pooled) and seed-level Student-t (map-fit variance). Primary claim uses seed-level t CI. |
| **Limitations** | One family; targets ≤1b; 1b three-quarter depth missing; CPU float32 / thread non-determinism; datasets were unpinned at v1.0 run time (hashes recorded); drafts never beat native source; geometry vs function is correlational across depths, not a causal isolation of size. |
| **Result paths** | `results/E1/*.json`, `results/E1_summary.json`, `results/E1_tables.md`, `docs/09_main_report.md` |
| **Prospective vs post-hoc** | Core E1 design + amendments A1–A7 prospective (`docs/05_preregistration_E1.md`). Amendment **A8 post-result, disclosed**. Seed-level t intervals and WikiText robustness analyses are robustness checks on prospective cells. |

**Verified raw recomputation (2026-12-15):**

| Claim in reports/plan | Raw recomputation | Match |
|---|---|---|
| 70m \(D_{18}\) = 0.136 [0.074, 0.198] | 0.136080 [0.073816, 0.198343] | Yes |
| 70m Wiki \(D_{18}\) = 0.111 [0.062, 0.160] | 0.111095 [0.062367, 0.159824] | Yes |
| 160m \(D_{18}\) = 0.072 [0.015, 0.129] | 0.071736 [0.014808, 0.128664] | Yes |
| 600-step 70m \(D_{18}\) ≈ 0.121 | 0.120501 | Yes |
| 600-step 160m \(D_{18}\) ≈ 0.071 | 0.070904 | Yes |
| Native source beats stitch 16/16 | 16/16 with \(G<0\) | Yes |
| klsrc KL(source‖readout): 0.89 / 0.71 / 0.48 | 0.890 / 0.711 / 0.483 | Yes |
| 1b \(D_8\) ≈ 0.008 | 0.008129 | Yes |

**Side result P3 (H-dissociation):** For 70m and 160m, CKA and R² peak at terminal \(k=24\) while KL is minimized at interior \(k=18\). For equal-size siblings, functional optimum is terminal. Evidence category: **preliminary**.

---

### 1.2 R1 — 600-step convergence check

| Field | Value |
|---|---|
| **Research question** | Does the positive \(D_{18}\) survive longer fits (600 Adam steps)? |
| **Model pair** | Same as E1; long cells for 70m/160m/410m-deduped at selected depths |
| **Injection layers** | 70m: k=12,18,24; 160m: k=18,24; 410m-deduped: k=12 |
| **Objective** | `kl`, steps=600 |
| **Seeds** | seed 0 |
| **Data** | Same fit/eval protocol as E1 |
| **Main result** | \(D_{18}\) remains positive for 70m (0.121) and 160m (0.071). Maps not shown to have converged. |
| **CI** | Sequence bootstrap on seed-0 only |
| **Limitations** | Single seed; still under-trained relative to full convergence; not a learning-curve study |
| **Paths** | `results/E1/*_long.json`, `docs/11_preregistration_R1.md` |
| **Prospective?** | Yes (R1 prereg) |

---

### 1.3 Partial 1b arm (budget-cut)

| Field | Value |
|---|---|
| **Research question** | Does the three-quarter-depth effect transfer to a larger target? |
| **Pair** | `160m → 1b` |
| **Layers** | k=4, 8, 16 only (**k=12 omitted**) |
| **Objective / seeds** | `kl`, seed 0 |
| **Main result** | At k=8, \(D_8 ≈ +0.008\) with CI crossing 0. Terminal and shallow depths do not establish the cross-target claim. |
| **Limitations** | Decisive cell missing; single seed; no paired optimizer comparison at k=12 |
| **Paths** | `results/E1/S160m_T1b_k{4,8,16}_kl_s0.json` |
| **Prospective?** | Prospective design; incomplete execution (budget cut). **C1 on `prep/v1.1` is the completion of this arm.** |

---

### 1.4 X3 — Speculative decoding acceptance formula audit

| Field | Value |
|---|---|
| **Research question** | How wrong is the i.i.d. speculative-decoding formula for a real 70m→410m drafter (path-shift vs dependence)? |
| **Pair** | Native `pythia-70m` drafter, `pythia-410m` verifier (no stitch) |
| **Injection** | N/A (token-level draft/verify) |
| **Objective** | N/A |
| **Seeds** | One sampling seed per draft length γ |
| **Data** | 48 prompts × 96 target tokens |
| **Main result (verified)** | Realised tokens/call R = 2.000 / 2.301 / 2.470 for γ=2/4/8. Teacher-forced \(\bar\alpha_\mathrm{TF}=0.6238\) [0.6006, 0.6500]. Total formula error e1 ≈ +0.6% / +4.6% / +6.1%. Dependence residual e2 CIs cover 0. |
| **Limitations** | One seed confounds seed×γ; no timed target-only baseline; CPU; analysis uses call-weighted means vs script prompt-weighted logs |
| **Paths** | `results/X3/specdec_70m_410m.json`, `results/X3_summary.json`, `results/X3_tables.md`, `docs/07_preregistration_X3.md`, `docs/08_results_X3.md` |
| **Prospective?** | Yes |
| **Interpretation for programme** | Useful negative/near-null systems result. **Preserve.** Do **not** claim speculative decoding speed-up. Drafting appendix only under CM1 reframing. |

---

### 1.5 Independent replication (Agent 10)

| Field | Value |
|---|---|
| **Research question** | Do C1 (interior \(D_k>0\)) and C2 (native source wins) replicate under a separate implementation? |
| **Pair** | `70m → 160m` (L=12) — different target than E1 |
| **Layers** | k ∈ {3,6,9,12} |
| **Objective** | Affine with σ-scaled Adam correction; 150 steps; lr=1e-4 |
| **Seeds** | k=9,12: seeds 7 & 8; k=3,6: seed 7 only |
| **Data** | Fit on WikiText-103 train windows; eval WikiText-val + Pile≥5000 (n=128 each) — **different from E1** |
| **Main result** | **C1 replicates** most clearly at k=9: WikiText \(D_9=+0.254\) [0.196, 0.320]; Pile mean +0.972 [0.458, 1.627] (heavy terminal tail). **C2 replicates:** every stitch worse than native source. |
| **Limitations** | One pair; under-trained (150 steps); fit domain ≠ Pile eval; separate code paths; catastrophic k=12 tails inflate mean D on Pile |
| **Paths** | `replication/REPORT.md`, `replication/results/*.json`, `replication/results/summary_S70m_T160m.json` |
| **Prospective?** | Independent confirmatory study reading E1 prereg only |

---

### 1.6 Diagnostics (A7 single-position)

| Field | Value |
|---|---|
| **Question** | Does single-position injection reproduce full-sequence stitch behaviour? |
| **Paths** | `results/E1_diag/*_singlepos.json` |
| **Status** | Completed for 70m/160m/410m-deduped/410m-seed1 at k=12. Map checkpoints not in git (`runs/` ignored) — regeneration needed for re-run. |

---

## 2. Inconsistencies (code / reports / plans)

| Issue | Detail | Severity |
|---|---|---|
| Headline framing | v1.0 docs (`09`, `12`, `STUDY_GUIDE`, historical README) centre usability/drafting; `plan_v1.1` proposes similarity-vs-function (CM1 PENDING-PI) | Narrative — pending PI |
| Branch names | Old docs cite `claude/research-programme`; active research branch is `prep/v1.1` | Doc hygiene |
| Second family | Decision #5 rejected Qwen when tokenizers differed; Qwen3 sizes share a tokenizer — C3/CM2 preserves the *reason* for #5 | Resolved in plan |
| D8 roadmap vs plan | `12_final_deliverables` D8 proposed SmolLM2/X2; plan uses Qwen3 + C4 methods from briefing #3 | Plan supersedes |
| Inference unit | Sequence-bootstrap CIs are tighter than seed-level t CIs; reports sometimes juxtapose both without restating the unit | Scientific reporting |
| Dataset pinning | v1.0 ran without pinned HF dataset SHAs; hashes recorded. v1.1 pins revisions in `configs/revisions.yaml` | Mitigated going forward |
| Thread count | Historical cells used 3 or 4 CPU threads; not logged in JSON → float-level parity only | C0 design aware |
| X3 timing | Script vs analysis mean weighting differ | Documented in briefing |
| `plan_v1.1` novelty | Rates finding incremental vs Chen et al. NeurIPS 2025 stitching; CM3 must not claim novelty before literature audit | Binding |

No numerical contradictions found between `E1_tables.md` headline D/seed-t claims and raw JSON recomputation.

---

## 3. Unresolved scientific questions

1. Does three-quarter-depth \(D_k>0\) hold for **160m→1b** at k=12? (C1 / Gate CM-G1)
2. Does geometric-vs-functional depth dissociation replicate in a **second family** (Qwen3)? (CM2 / Gate CM-G2)
3. Why does every stitch lose to the **native source**? Head mismatch vs underfit vs residual scale vs objective? (C4 diagnosis; CPU analysis first)
4. Are geometric similarity, linear decodability, and functional usability **distinct** properties under matched budgets? (programme central question)
5. Can a **predictive latent** adapter (CM3) beat conventional representation matching under equal accessible information and FLOPs — without claiming systems speed-up until verified?
6. Which upper-layer components read the injected state? (optional C6)
7. Does the depth effect survive larger Pythia targets (1.4b/2.8b/6.9b)? (C2/C7)

---

## 4. Evidence labels (programme convention)

| Finding | Label |
|---|---|
| 70m→410m interior \(D_{18}>0\) (seed-level) | preliminary |
| 160m→410m \(D_{18}>0\) (Pile seed-level; Wiki CI crosses 0) | preliminary / domain-sensitive |
| Native source beats all stitches | established within this design |
| Equal-size siblings: no interior win | preliminary |
| Geometry peaks terminal; function interior (small sources) | preliminary |
| X3 formula error 0.6–6%; no drafting speed-up | established (this setup) |
| Independent 70m→160m interior win at k=9 | reproduction |
| 160m→1b three-quarter depth | **untested** (hypothesis) |
