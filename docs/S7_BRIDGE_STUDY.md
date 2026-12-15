# S7 — Cross-Model Computational State Transfer (Proposed Bridge Study)

**Status:** proposed design only — **not frozen**, no GPU execution authorised here.  
**Coordination:** Conceptual bridge with Computational Reasoning (CR). Repositories remain independently executable; no cross-repo runtime imports or shared checkpoints as hard dependencies.

---

## 1. Research question

Can a representation transferred from a *source* model that solved a computational episode be **used** by a *receiver* model to compute a **new downstream arithmetic outcome**, under controls that block bypass via the original program text?

This extends Cognitive Machina’s RQ2/RQ3 (transformation/use and failure of functional transfer) into CR’s computational-representation setting without pooling statistics.

---

## 2. Minimal vignette (examples)

Each item is a short program-like prefix with:

| Element | Example |
|---|---|
| Correct current variable value | `x = 7` (active binding) |
| Inactive competing assignment | earlier `x = 3` overwritten, or shadowed binding |
| Execution condition | `if flag: ...` with `flag` true/false |
| New downstream arithmetic | `y = x + 5` → ask for `y` |

**Transfer test:** Source model processes the full episode; extract a designated residual / final-norm state at a predeclared layer. Map into receiver. Receiver must answer the downstream query **without** being given the full original program (receiver sees only a scrubbed template or a fixed scaffold plus the injected state).

---

## 3. Conditions (predeclared)

| ID | Condition |
|---|---|
| T0 | No-transfer: receiver scaffold only |
| T1 | Transfer correct source state (affine / learned map; frozen receiver upper blocks or head as specified) |
| T2 | Matched **wrong-state**: inject source state from a counterfactual episode with swapped variable value |
| T3 | **Shuffled-state**: permute source states across items (pairing broken) |
| T4 | Oracle text: full program to receiver (ceiling; not a transfer claim) |

Primary endpoint: accuracy / exact numeric match on the new outcome. Secondary: KL to oracle receiver distribution; agreement with source’s own answer.

---

## 4. Anti-bypass rules

1. Receiver input must not contain the complete original program when claiming transfer.  
2. Scrubbed scaffolds may include syntax placeholders but not the critical numerals.  
3. Leakage audit: train a probe from scaffold tokens alone; if probe solves the task, redesign scaffolds.  
4. Wrong-state and shuffled controls must fail if transfer is causal.

---

## 5. Interface to CM / CR

Emit [`schemas/representation_analysis.schema.json`](../schemas/representation_analysis.schema.json) records with:
- activation metadata (layer, revision, tokenizer)
- intervention type `inject_residual` / `shuffle_pair`
- functional metrics on the arithmetic outcome
- study_id `cognitivemachina:S7` vs `computational-reasoning:S7` independently

---

## 6. Scale and budget (exploratory)

CPU/tiny toy programs first. Any GPU pilot reuses CM billing (`configs/billing.yaml`) and stays under a PI-set ceiling. Do not start GPUs from this document alone.

---

## 7. Open PI decisions

1. Toy synthetic programs vs natural-language word problems.  
2. Same-family Pythia vs Qwen3 receiver.  
3. Whether S7 waits for CM2 Gate CM-G2.
