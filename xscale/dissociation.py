"""Predeclared geometric-vs-functional dissociation tests.

Scientific rules
----------------
* Depths must be predeclared; never choose the best eval depth and then claim an
  unbiased effect at that depth.
* Fitting seeds estimate map-fit uncertainty — they are NOT independent model
  replications or independent families.
* Sequence bootstrap estimates evaluation-document uncertainty within a fit.
* Report both units separately.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


def peak_depths(
    depths: list[int],
    cka: list[float],
    r2: list[float],
    kl: list[float],
) -> dict[str, int]:
    if not depths:
        raise ValueError("empty depths")
    return {
        "peak_cka_k": int(depths[int(np.argmax(cka))]),
        "peak_r2_k": int(depths[int(np.argmax(r2))]),
        "best_function_k": int(depths[int(np.argmin(kl))]),
    }


def seed_level_dissociation(
    per_seed: list[dict[str, Any]],
    *,
    predeclared_depths: list[int] | None = None,
) -> dict[str, Any]:
    """Each element of per_seed: {seed, depths, cka, r2, kl} at the same predeclared depths.

    Primary statistic: fraction of fitting seeds for which best_function_k != peak_cka_k.
    Secondary: Wilcoxon signed-rank on (peak_cka_k - best_function_k) if n_seeds >= 3
    and not all differences zero.
    """
    if not per_seed:
        return {"n_seeds": 0, "dissociated_fraction": None, "votes": []}

    votes = []
    deltas = []
    for row in per_seed:
        depths = list(row["depths"])
        if predeclared_depths is not None and depths != list(predeclared_depths):
            raise ValueError(
                f"Depth set {depths} differs from predeclared {predeclared_depths}; "
                "refusing post-hoc depth selection."
            )
        peaks = peak_depths(depths, row["cka"], row["r2"], row["kl"])
        dissoc = peaks["best_function_k"] != peaks["peak_cka_k"]
        votes.append(
            {
                "seed": int(row["seed"]),
                **peaks,
                "dissociated": dissoc,
            }
        )
        deltas.append(float(peaks["peak_cka_k"] - peaks["best_function_k"]))

    n = len(votes)
    frac = float(sum(1 for v in votes if v["dissociated"]) / n)
    wilcoxon: dict[str, Any] | None = None
    if n >= 3 and any(d != 0 for d in deltas):
        # Alternative: geometric peak deeper than functional optimum (positive delta)
        stat = stats.wilcoxon(deltas, alternative="greater", zero_method="wilcox")
        wilcoxon = {
            "statistic": float(stat.statistic),
            "pvalue": float(stat.pvalue),
            "alternative": "greater",
            "interpretation": "H1: peak_cka_k > best_function_k across fitting seeds",
        }

    return {
        "n_seeds": n,
        "dissociated_fraction": frac,
        "votes": votes,
        "delta_peak_cka_minus_best_kl": deltas,
        "wilcoxon_seed_level": wilcoxon,
        "uncertainty_unit": "fit_run",
        "not_model_replication": True,
        "note": "Fitting seeds estimate map-fit variance only; do not claim independent model replication.",
    }


def sequence_level_ci_note() -> str:
    return (
        "Sequence bootstrap CIs (within a fixed fitted map) estimate evaluation-document "
        "uncertainty only. They understate map-fit variance; prefer seed-level intervals "
        "when claiming robustness of D_k or dissociation."
    )


def analyze_curve_group(
    cells_by_seed: dict[int, dict[int, dict[str, Any]]],
    *,
    predeclared_depths: list[int],
    split: str = "pile",
) -> dict[str, Any]:
    """cells_by_seed[seed][k] -> cell JSON with eval[split].{cka,r2_heldout,per_seq.stitched.kl}."""
    per_seed = []
    for seed, by_k in sorted(cells_by_seed.items()):
        depths = sorted(by_k.keys())
        if depths != list(predeclared_depths):
            # Allow subset only if all predeclared present
            if not set(predeclared_depths).issubset(set(depths)):
                continue
            depths = list(predeclared_depths)
        cka, r2, kl = [], [], []
        for k in depths:
            ev = by_k[k]["eval"][split]
            cka.append(float(ev.get("cka") or 0.0))
            r2.append(float(ev.get("r2_heldout") or 0.0))
            kl_list = ev["per_seq"]["stitched"]["kl"]
            kl.append(float(np.mean(kl_list)))
        per_seed.append({"seed": seed, "depths": depths, "cka": cka, "r2": r2, "kl": kl})

    return {
        "split": split,
        "predeclared_depths": list(predeclared_depths),
        "seed_level": seed_level_dissociation(per_seed, predeclared_depths=predeclared_depths),
        "sequence_ci_note": sequence_level_ci_note(),
    }
