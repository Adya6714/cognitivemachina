# cognitivemachina completion plan (from RC Final Research Design v1.1, 6 Dec 2026)

Status: proposed. Decisions CM1 to CM4 are PENDING-PI.


cognitivemachina becomes a completed paper by closing three gaps in an otherwise replicated CPU study and re-centring it on its similarity-versus-function finding. It has its own Rs 10,000 of credits and never draws on the RC budget. All numbers below are read from the repository's results files (github.com/Adya6714/cognitivemachina, `results/E1_tables.md`, `docs/09_main_report.md`, `docs/12_final_deliverables.md`); none was re-run here.

### What exists

- Question: when a smaller Pythia model's final state is affinely mapped into a frozen larger model at depth k and the remaining blocks run, is the result closer to the larger model than reading it out through the head? Sources 70m, 160m, 410m-deduped, 410m-seed1; target 410m; reduced 160m to 1b arm. CPU only (4 cores), 79 cells.
- Main result (repo label: preliminary): for 70m into 410m, injecting at depth 18 of 24 beats the head read-out, D18 = +0.136 nats per token, 3-seed interval \[0.074, 0.198\]; WikiText +0.111 \[0.062, 0.160\]; 600-step maps +0.121. 160m: D18 = +0.072 \[0.015, 0.129\]. An independent reimplementation reproduces it for 70m into 160m at depth 9 of 12.
- Negatives: equal-size siblings never benefit; no stitch beats the small model's own predictions (16 of 16), so there is no drafting speed-up; the speculative-decoding formula is off by only 0.6 to 6% (X3).
- Side result P3: CKA and R-squared peak at the read-out depth for every pair, while the functional optimum for small sources is interior.
- Repo's own novelty rating: new design, incremental finding. Chen et al. (NeurIPS 2025) stitched across Pythia scales first.

### Gaps that stop it being a complete paper

- The decisive cell is missing: 160m into 1b at three-quarter depth (k = 12) was dropped in a budget cut, so the cross-target prediction is untested.
- One model family, targets no larger than 1b.
- The native-source gap is unexplained: the read-out trained to reproduce the source still has KL of 0.48 to 0.89.

### Reframed headline (PENDING-PI)

- Lead with the Direction 10 result: across scales and two families, geometric similarity (CKA, R-squared) peaks at the read-out depth while functional usability peaks in the interior. The depth effect becomes the evidence, not the headline.
- This is the same question RC asks in Direction 10 (functional versus geometric correspondence), on a different object. The two papers can cite each other; they do not share claims or budget.

### Completion plan

| Phase | Work | Cells | A100 40GB hours (est.) | Rs with GST (est.) |
| --- | --- | --- | --- | --- |
| C0 | Port the CPU code to GPU; re-run 3 existing cells and require identical numbers within tolerance | 3 | 1 | 100 |
| C1 | 160m into 1b at k = 12 and 16, 3 paired seeds, same fit sets and optimizer | 6 | 2 | 200 |
| C2 | Larger targets: Pythia 1.4b and 2.8b, 2 sources, 4 depths, 3 seeds | 24 | 8 | 790 |
| C3 | Second family: Qwen3-0.6B into Qwen3-1.7B or 4B (shared tokenizer), 4 depths, 3 seeds | 12 | 5 | 500 |
| C4 | Native-gap diagnosis: calibrated source; native logits plus zero-initialised low-rank correction; shuffled-pairing control | 12 | 3 | 300 |
| C5 | CKA, R-squared and functional curves for every cell | offline from logs | 0 | 0 |
| C6 (optional) | Patch the target's upper layers to find which components read the injected state | about 10 | 3 | 300 |
| C7 (optional) | Pythia-6.9b target on A100 80GB, best depth only, 3 seeds | 3 | 4 (80GB) | 670 |
| Buffer | 50% |  | 11 | 1,090 |
| **Total** |  |  | **about 37** | **about Rs 3,950** |

That leaves about Rs 6,000 of the cognitivemachina credits unspent; extra seeds or a third family come from there only after C1 to C4 report.

### Gates and rules

- Gate CM-G1 (after C1): report D12 and D16 for 160m into 1b whichever way they fall. A null at three-quarter depth narrows the claim to the 410m target and is written as such.
- Gate CM-G2 (after C2 and C3): the similarity-versus-function dissociation must appear in both families to become the headline; otherwise the paper is a Pythia depth study.
- Same rules as RC: frozen pre-registration before new cells (the repo already uses this, amendments A1 to A8); one GPU pass with full logs; logs to local disk; delete instances after each phase; JarvisLabs A100 40GB by default.
- Drop the drafting angle from the headline; keep X3 and the negative drafting result as an appendix.

### Decisions for the PI

- CM1: approve the reframed headline (similarity versus function).
- CM2: second family Qwen3 0.6B into 1.7B or into 4B.
- CM3: run optional C6 and C7, or hold the money.
- CM4: order of work against RC. Recommended: C0 and C1 run on idle GPU time while RC waits on E0 analysis; neither programme's gates depend on the other.
