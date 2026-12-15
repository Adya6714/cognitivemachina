# Cognitive Machina within the Computational Reasoning Programme

**Status:** proposed documentation — does **not** freeze scientific specifications.  
**Rule:** Repositories remain independently executable. No cross-repository runtime imports, shared checkpoints as hard dependencies, or pooled statistical claims.

Cognitive Machina (CM) is the **representation-transfer and architecture** track. Computational Reasoning (CR) asks related questions about computational representations on its own objects. The programmes may cite each other; they do not share budgets, gates, or result pools.

---

## 1. Central CM question

Are the following **distinct** properties of neural representations?

1. **Geometric similarity** — e.g. linear CKA between source and target states  
2. **Decodable alignment** — e.g. held-out \(R^2\) of a linear map  
3. **Functional usability** — e.g. target KL after injection through frozen upper blocks (\(D_k\), agreement)

Existing CM evidence (preliminary): for small→large Pythia pairs, CKA/\(R^2\) peak at the terminal read-out while functional KL is often best at an interior depth. Equal-size siblings do not show that dissociation. Native source predictions still beat every stitch.

---

## 2. Mapping onto programme RQs

| Programme RQ | CM contribution | CM experiment surface | Must not do |
|---|---|---|---|
| **RQ1 — Computational representation** | Characterise source/target residuals, norms, CKA, \(R^2\), layer metadata | E1 geometry columns; C5 offline analyzer; CM2 geometry suite | Treat CKA as a proxy for usability |
| **RQ2 — Computational transformation and use** | Affine (and proposed predictive) maps; frozen upper-block re-execution; objective comparison (MSE vs KL vs predictive) | E1/C1/CM2 stitches; CM3 adapters A–D | Claim deployment speed-up from offline KL alone |
| **RQ3 — Failure of functional transfer** | Native-source gap \(G<0\); klsrc residual; equal-size negatives; shuffled controls | E1 negatives; C4 methods; CM2 controls | Pool failures with CR task failures |
| **RQ4 — Reliability and efficient architectural improvement** | Seed-level uncertainty; parity/data-drift guards; FLOP accounting; drafting break-even *theory* vs measured latency | C0 parity; manifests; CM3 break-even + latency plan; X3 as systems appendix | Claim speculative decoding speed-up; auto-freeze new preregs |

**Identity retention:** All CM claims keep the Cognitive Machina study ID, prereg IDs (E1/X3/R1; proposed v1.1), and frozen v1.0 result trees. Speculative decoding (X3) remains a **preserved negative/near-null systems appendix**, not a headline speed claim.

---

## 3. Common representation-analysis interface

Both CM and CR should emit the same **logical** record types. Implementation may differ; schemas live in-repo so each project stays runnable alone.

Canonical schema: [`schemas/representation_analysis.schema.json`](../schemas/representation_analysis.schema.json)

### 3.1 Activation metadata
- `model_repo_id`, `model_revision` (40-char SHA), `family`, `dtype`, `device`
- `layer_index`, `layer_role` (`residual_in` | `residual_out` | `final_norm` | `logits`)
- `position_policy` (e.g. metrics on positions ≥1; position-0 prefix anchor)
- `tensor_hash` / subsample seed for offline geometry

### 3.2 Cross-validation protocols
- Fit / dev / eval split IDs and document index ranges
- `fit_hash`, `eval_hash` (CM: 12-hex sequence hashes)
- Seed list; paired seeds across methods
- Unit of inference declared: `sequence` | `token` | `fit_run`

### 3.3 Representation alignment
- Linear CKA (raw, post-norm, optional ZCA-whitened)
- Held-out \(R^2\) (pooled and optional per-dimension)
- Map class: `affine` | `low_rank` | `mlp` | `predictive_latent`
- Parameter count and training FLOPs

### 3.4 Functional metrics
- `KL(p_T ‖ q)`, `KL(p_T ‖ p_S)`, `D_k`, `G`, top-1 agreement, CE
- Draft acceptance *estimates* (teacher-forced / path) labelled as estimates until on-policy verify
- Native-source and target-readout baselines mandatory when claiming transfer

### 3.5 Causal intervention metadata
- Intervention type: `inject_residual` | `replace_logits` | `temperature` | `lowrank_correct` | `shuffle_pair`
- Frozen modules list; trainable parameter names
- Anti-collapse diagnostics when using latent predictors (variance floors, predictor-std, EMA targets)

### 3.6 Provenance
- Git commit, dirty flag, config hash
- Tokenizer: vocab size, special IDs, identical-tokenizer verification blob
- Cost accounting (optional): GPU hours, INR rates

### 3.7 Independence
- CM writes records under `runs/<run_id>/`  
- CR implements the same JSON Schema in its own tree  
- Shared *meaning*, not shared Python packages at runtime

---

## 4. What transfers conceptually (not statistically)

| Concept | CM object | Likely CR analogue |
|---|---|---|
| Geometric vs functional dissociation | Depth curves for CKA vs \(D_k\) | Representation similarity vs task-usable features |
| Native baseline dominance | Source logits beat stitches | Unadapted base policy vs transformed features |
| Matched budgets | Equal Adam steps / param counts | Equal compute comparisons across transforms |
| Verification semantics | Speculative accept/reject with exact target | Any claim that uses must match the verifier distribution |

---

## 5. Open integration decisions (PENDING-PI)

1. Whether CM headline reframes to similarity-vs-function (CM1) while CR retains its own headline.  
2. Whether CM2 locks Qwen3-0.6B→1.7B as the second-family test for Gate CM-G2.  
3. Whether CM3 predictive-latent pilot is scheduled after C1 or after C4 CPU diagnosis.  
4. Citation language: mutual citation without joint significance testing.
