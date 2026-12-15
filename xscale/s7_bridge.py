#!/usr/bin/env python3
"""S7 bridge: Computational Reasoning → Cognitive Machina transfer interface.

CPU-only. No runtime dependency on the CR repository.
Does not claim transfer of computation without a causal downstream-use test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Reuse CM functional-transfer metric schemas conceptually (not CR imports).
REQUIRED_EXPORT_FIELDS = (
    "schema_version",
    "experiment_id",
    "model_id",
    "revision",
    "layer_index",
    "token_positions",
    "hidden_dtype",
    "hidden_shape",
    "sequence_ids",
    "prompt_hashes",
    "representation",  # path or inline array metadata
    "causal_probe_spec",  # required for any transfer claim
)


@dataclass
class AlignmentResult:
    n: int
    cka_linear: float
    r2: float
    mean_cosine: float
    passed_cpu_smoke: bool


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Centered linear CKA (CPU)."""
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    xtx = x.T @ x
    yty = y.T @ y
    xty = x.T @ y
    num = (xty ** 2).sum()
    den = np.sqrt((xtx ** 2).sum() * (yty ** 2).sum())
    return float(num / den) if den > 0 else 0.0


def ridge_r2(x: np.ndarray, y: np.ndarray, ridge: float = 1e-3) -> float:
    """Held-out style R² via ridge on full set (smoke only — use true holdout in production)."""
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    n, d = x.shape
    xtx = x.T @ x + ridge * np.eye(d)
    w = np.linalg.solve(xtx, x.T @ y)
    pred = x @ w
    ss_res = ((y - pred) ** 2).sum()
    ss_tot = ((y - y.mean(axis=0)) ** 2).sum()
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def mean_cosine(x: np.ndarray, y: np.ndarray) -> float:
    xn = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
    yn = y / (np.linalg.norm(y, axis=1, keepdims=True) + 1e-12)
    return float((xn * yn).sum(axis=1).mean())


def validate_export_manifest(manifest: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    for f in REQUIRED_EXPORT_FIELDS:
        if f not in manifest:
            errors.append(f"missing_field:{f}")
    if manifest.get("causal_probe_spec") in (None, {}, ""):
        errors.append("causal_probe_spec_required_for_transfer_claim")
    return errors


def cr_export_contract() -> Dict[str, Any]:
    """Exact data Computational Reasoning S1/S2 must export for S7 ingestion."""
    return {
        "schema_version": "s7.export.v1",
        "purpose": "Bridge CR computational-state reps into CM functional-transfer harness",
        "no_runtime_cross_repo_dependency": True,
        "required_files": [
            {
                "name": "manifest.json",
                "fields": list(REQUIRED_EXPORT_FIELDS),
            },
            {
                "name": "representations.npz",
                "arrays": ["H", "sequence_ids", "token_positions"],
                "notes": "H shape [N, D]; aligned to sequence_ids",
            },
            {
                "name": "prompts.jsonl",
                "fields": ["sequence_id", "prompt_text_hash", "prompt_text_optional"],
            },
            {
                "name": "causal_probe.json",
                "fields": [
                    "probe_type",
                    "label_field",
                    "train_ids",
                    "eval_ids",
                    "metric",
                    "no_future_leakage_attestation",
                ],
                "notes": "Without this, only geometric alignment is reportable — not computation transfer.",
            },
        ],
        "optional_files": [
            {"name": "logits.npz", "arrays": ["logits"], "notes": "For KL / acceptance pairing with CM"},
            {"name": "tokenizer_fingerprint.json", "fields": ["vocab_sha256", "model_type"]},
        ],
        "cm_ingestion": {
            "align_metric": "linear_cka + ridge_r2 on matched positions",
            "functional_metric": "causal_probe accuracy / MSE on held-out eval_ids only",
            "claim_policy": "Do not claim transfer of computation without causal_probe improvement vs shuffle control",
        },
    }


def cpu_alignment_test(
    h_src: np.ndarray,
    h_tgt: np.ndarray,
    *,
    cka_min: float = 0.05,
) -> AlignmentResult:
    assert h_src.shape[0] == h_tgt.shape[0]
    # Project to common dim via PCA-less truncate/pad for smoke
    d = min(h_src.shape[1], h_tgt.shape[1])
    xs, yt = h_src[:, :d], h_tgt[:, :d]
    cka = linear_cka(xs, yt)
    r2 = ridge_r2(xs, yt)
    cos = mean_cosine(xs, yt)
    return AlignmentResult(
        n=xs.shape[0],
        cka_linear=cka,
        r2=r2,
        mean_cosine=cos,
        passed_cpu_smoke=cka >= cka_min or r2 > 0.0,
    )


def functional_transfer_harness(
    h_src: np.ndarray,
    labels: np.ndarray,
    train_idx: Sequence[int],
    eval_idx: Sequence[int],
    *,
    ridge: float = 1e-2,
) -> Dict[str, Any]:
    """Minimal causal downstream-use test: predict labels from source reps.

    This is the gate for any 'computation transfer' language.
    """
    train_idx = list(train_idx)
    eval_idx = list(eval_idx)
    x_tr, y_tr = h_src[train_idx], labels[train_idx]
    x_ev, y_ev = h_src[eval_idx], labels[eval_idx]
    # Ridge regression / classification via least squares on one-hot if needed
    if y_tr.ndim == 1:
        y_tr_m = y_tr.reshape(-1, 1).astype(np.float64)
        y_ev_m = y_ev.reshape(-1, 1).astype(np.float64)
    else:
        y_tr_m = y_tr.astype(np.float64)
        y_ev_m = y_ev.astype(np.float64)
    d = x_tr.shape[1]
    w = np.linalg.solve(x_tr.T @ x_tr + ridge * np.eye(d), x_tr.T @ y_tr_m)
    pred = x_ev @ w
    ss_res = ((y_ev_m - pred) ** 2).sum()
    ss_tot = ((y_ev_m - y_ev_m.mean(axis=0)) ** 2).sum()
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    # Shuffle control on labels
    rng = np.random.default_rng(0)
    y_shuf = y_tr_m.copy()
    rng.shuffle(y_shuf)
    w_s = np.linalg.solve(x_tr.T @ x_tr + ridge * np.eye(d), x_tr.T @ y_shuf)
    pred_s = x_ev @ w_s
    ss_res_s = ((y_ev_m - pred_s) ** 2).sum()
    r2_s = float(1.0 - ss_res_s / ss_tot) if ss_tot > 0 else 0.0

    return {
        "eval_r2": r2,
        "shuffle_eval_r2": r2_s,
        "delta_vs_shuffle": r2 - r2_s,
        "n_train": len(train_idx),
        "n_eval": len(eval_idx),
        "transfer_claim_allowed": (r2 - r2_s) > 0.05,
        "note": "transfer_claim_allowed only if causal probe beats shuffle by >0.05 R²",
    }


def run_cpu_smoke(seed: int = 0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n, d = 64, 32
    # Linked reps + label from linear probe of src
    h_src = rng.normal(size=(n, d))
    w_true = rng.normal(size=(d, 1))
    labels = (h_src @ w_true).ravel() + 0.1 * rng.normal(size=n)
    h_tgt = h_src @ rng.normal(size=(d, d)) * 0.5 + 0.1 * rng.normal(size=(n, d))
    align = cpu_alignment_test(h_src, h_tgt)
    idx = np.arange(n)
    train, ev = idx[:48], idx[48:]
    func = functional_transfer_harness(h_src, labels, train, ev)
    return {
        "status": "cpu_smoke_ok",
        "export_contract": cr_export_contract(),
        "alignment": asdict(align),
        "functional": func,
        "claim_policy": "No computation-transfer claim without functional.transfer_claim_allowed",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="S7 bridge CPU harness")
    ap.add_argument("--out", type=str, default="runs/s7_cpu_smoke/summary.json")
    ap.add_argument("--export-contract-only", action="store_true")
    args = ap.parse_args()
    if args.export_contract_only:
        out = cr_export_contract()
    else:
        out = run_cpu_smoke()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"wrote": str(path), "status": out.get("status", "contract")}, indent=2))


if __name__ == "__main__":
    main()
