"""C0 parity harness: verifies dataset hashes (data drift vs code drift) and re-runs reference
E1 cells from results/E1/ against stated numerical tolerances (status: proposed, PENDING-PI)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, ".")
from xscale.common import (
    default_device,
    make_sequences,
    parse_device,
    save_json,
    seq_hash,
    tokenizer,
)
from xscale.manifest import (
    build_manifest,
    collect_revisions,
    enforce_clean_tree_for_gpu,
    utc_now_iso,
    write_manifest,
)
from xscale.run_cell import run_cell

DEFAULT_CELLS = [
    "S70m_T410m_k12_mse_s0",
    "S70m_T410m_k18_kl_s0",
    "S160m_T410m_k24_kl_s0",
]


def load_reference(cell_name: str, results_dir: str = "results/E1") -> dict[str, Any]:
    path = os.path.join(results_dir, f"{cell_name}.json")
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def bootstrap_mean_ci(values: list[float], n_boot: int = 10000, seed: int = 12345) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def check_data_drift(
    cell_names: list[str],
    results_dir: str = "results/E1",
    dataset_rev: str | None = None,
    use_pinned: bool = True,
) -> dict[str, Any]:
    """Rebuild fit & eval sequences for the given reference cells and check fit_hash & eval_hash."""
    checked_keys: dict[tuple[str, int, int, int, int], dict[str, Any]] = {}
    failures = []

    for cell in cell_names:
        ref = load_reference(cell, results_dir=results_dir)
        a = ref["args"]
        key = (a["tgt"], int(a["n_fit"]), int(a["n_eval"]), int(a["seq"]), int(a["seed"]))
        if key not in checked_keys:
            tok = tokenizer(a["tgt"], use_pinned=use_pinned)
            fit = make_sequences(
                "pile",
                int(a["n_fit"]),
                int(a["seq"]),
                "fit",
                seed=int(a["seed"]),
                tok=tok,
                dataset_revision=dataset_rev,
                use_pinned=use_pinned,
            )
            ev_pile = make_sequences(
                "pile",
                int(a["n_eval"]),
                int(a["seq"]),
                "eval",
                seed=100 + int(a["seed"]),
                tok=tok,
                dataset_revision=dataset_rev,
                use_pinned=use_pinned,
            )
            ev_wiki = make_sequences(
                "wiki",
                int(a["n_eval"]),
                int(a["seq"]),
                "eval",
                seed=100 + int(a["seed"]),
                tok=tok,
                dataset_revision=dataset_rev,
                use_pinned=use_pinned,
            )
            checked_keys[key] = {
                "fit_hash": seq_hash(fit),
                "pile_eval_hash": seq_hash(ev_pile),
                "wiki_eval_hash": seq_hash(ev_wiki),
            }

        got = checked_keys[key]
        exp_fit = ref["fit_hash"]
        exp_pile = ref["eval"]["pile"]["eval_hash"]
        exp_wiki = ref["eval"]["wiki"]["eval_hash"]
        if got["fit_hash"] != exp_fit or got["pile_eval_hash"] != exp_pile or got["wiki_eval_hash"] != exp_wiki:
            failures.append(
                {
                    "cell": cell,
                    "status": "DATA_DRIFT",
                    "expected": {"fit": exp_fit, "pile": exp_pile, "wiki": exp_wiki},
                    "got": got,
                }
            )

    return {
        "passed": len(failures) == 0,
        "status": "OK" if len(failures) == 0 else "DATA_DRIFT",
        "failures": failures,
    }


def evaluate_cell_parity(
    cell_name: str,
    ref: dict[str, Any],
    new: dict[str, Any],
    device: str,
) -> dict[str, Any]:
    """Compare one re-run cell against its reference JSON under PENDING-PI C0 tolerances."""
    # 1. Data-drift guard
    hash_match = (
        new["fit_hash"] == ref["fit_hash"]
        and new["eval"]["pile"]["eval_hash"] == ref["eval"]["pile"]["eval_hash"]
        and new["eval"]["wiki"]["eval_hash"] == ref["eval"]["wiki"]["eval_hash"]
    )
    if not hash_match:
        return {
            "cell": cell_name,
            "passed": False,
            "failure_kind": "DATA_DRIFT",
            "reason": "fit_hash or eval_hash mismatch against stored reference JSON",
        }

    # 2. FLOPs guard
    flops_match = new["flops"] == ref["flops"]

    obj = ref["args"]["obj"]
    ref_seq = ref["eval"]["pile"]["per_seq"]["stitched"]["kl"]
    new_seq = new["eval"]["pile"]["per_seq"]["stitched"]["kl"]
    ref_mean = float(np.mean(ref_seq))
    new_mean = float(np.mean(new_seq))
    abs_diff = abs(new_mean - ref_mean)
    rel_diff = abs_diff / max(abs(ref_mean), 1e-12)

    ref_src_kl = float(np.mean(ref["eval"]["pile"]["per_seq"]["source"]["kl"]))
    new_src_kl = float(np.mean(new["eval"]["pile"]["per_seq"]["source"]["kl"]))

    ci_lo, ci_hi = bootstrap_mean_ci(ref_seq)
    centered_lo = ci_lo - ref_mean
    centered_hi = ci_hi - ref_mean
    seq_diffs = np.asarray(new_seq, dtype=np.float64) - np.asarray(ref_seq, dtype=np.float64)
    max_seq_abs_diff = float(np.max(np.abs(seq_diffs)))
    min_seq_diff = float(np.min(seq_diffs))
    max_seq_diff = float(np.max(seq_diffs))
    all_seq_in_ci = bool(np.all((seq_diffs >= centered_lo) & (seq_diffs <= centered_hi)))
    mean_in_ci = bool(ci_lo <= new_mean <= ci_hi)

    if obj == "mse":
        if device == "cpu":
            tol_desc = "CPU MSE: |new_kl - ref_kl| <= 1e-3 and identical hashes (PENDING-PI)"
            kl_pass = abs_diff <= 1e-3
        else:
            tol_desc = "GPU MSE: |new_kl - ref_kl| / |ref_kl| <= 1e-3 and identical hashes (PENDING-PI)"
            kl_pass = rel_diff <= 1e-3
    else:
        tol_desc = (
            "KL: |new_kl - ref_kl| / |ref_kl| <= 0.02 and every per-sequence diff inside "
            "centered seed-0 95% bootstrap CI (PENDING-PI)"
        )
        kl_pass = (rel_diff <= 0.02) and mean_in_ci and all_seq_in_ci

    passed = bool(hash_match and flops_match and kl_pass)
    return {
        "cell": cell_name,
        "obj": obj,
        "device": device,
        "passed": passed,
        "failure_kind": None if passed else "CODE_OR_NUMERICAL_DRIFT",
        "tolerance": tol_desc,
        "hash_match": hash_match,
        "flops_match": flops_match,
        "pile": {
            "ref_stitched_kl": ref_mean,
            "new_stitched_kl": new_mean,
            "abs_diff": abs_diff,
            "rel_diff": rel_diff,
            "ref_source_kl": ref_src_kl,
            "new_source_kl": new_src_kl,
            "ref_r2": float(ref["eval"]["pile"]["r2_heldout"]),
            "new_r2": float(new["eval"]["pile"]["r2_heldout"]),
            "ref_cka": float(ref["eval"]["pile"]["cka"]),
            "new_cka": float(new["eval"]["pile"]["cka"]),
            "seed0_boot_ci": [ci_lo, ci_hi],
            "centered_boot_ci": [centered_lo, centered_hi],
            "mean_in_seed0_ci": mean_in_ci,
            "min_seq_diff": min_seq_diff,
            "max_seq_diff": max_seq_diff,
            "max_seq_abs_diff": max_seq_abs_diff,
            "all_seq_diffs_in_seed0_ci": all_seq_in_ci,
        },
        "wiki": {
            "ref_stitched_kl": float(np.mean(ref["eval"]["wiki"]["per_seq"]["stitched"]["kl"])),
            "new_stitched_kl": float(np.mean(new["eval"]["wiki"]["per_seq"]["stitched"]["kl"])),
        },
    }


def run_parity(
    cells: list[str] | None = None,
    device: str | None = None,
    dtype: str = "float32",
    results_dir: str = "results/E1",
    out_dir: str = "runs/c0_parity",
    threads: int = 4,
    hash_only: bool = False,
    dataset_rev: str | None = None,
    no_pinned_revisions: bool = False,
) -> dict[str, Any]:
    cell_list = cells or list(DEFAULT_CELLS)
    dev = parse_device(device or default_device())
    use_pinned = not no_pinned_revisions
    git_state = enforce_clean_tree_for_gpu(dev)
    start_utc = utc_now_iso()
    t0 = time.time()

    drift = check_data_drift(
        cell_list,
        results_dir=results_dir,
        dataset_rev=dataset_rev,
        use_pinned=use_pinned,
    )
    if not drift["passed"]:
        report = {
            "status": "DATA_DRIFT",
            "passed": False,
            "device": dev.type,
            "dtype": dtype,
            "data_drift": drift,
            "cells": [],
            "seconds": round(time.time() - t0, 2),
        }
        save_json(report, os.path.join(out_dir, "parity_report.json"))
        return report

    if hash_only:
        report = {
            "status": "HASH_OK",
            "passed": True,
            "device": dev.type,
            "dtype": dtype,
            "data_drift": drift,
            "cells": [],
            "seconds": round(time.time() - t0, 2),
        }
        save_json(report, os.path.join(out_dir, "parity_report.json"))
        return report

    os.makedirs(out_dir, exist_ok=True)
    cell_reports = []
    all_passed = True

    for cell in cell_list:
        ref = load_reference(cell, results_dir=results_dir)
        ra = ref["args"]
        out_json = os.path.join(out_dir, f"{cell}.json")
        out_pt = os.path.join(out_dir, f"{cell}.pt")
        out_log = os.path.join(out_dir, f"{cell}.progress.txt")
        ns = argparse.Namespace(
            src=ra["src"],
            tgt=ra["tgt"],
            k=int(ra["k"]),
            obj=ra["obj"],
            train_to=ra.get("train_to", "target"),
            seed=int(ra["seed"]),
            n_fit=int(ra["n_fit"]),
            n_eval=int(ra["n_eval"]),
            seq=int(ra["seq"]),
            steps=int(ra["steps"]),
            lr=float(ra["lr"]),
            batch_size=8,
            device=dev.type,
            dtype=dtype,
            src_rev=None,
            tgt_rev=None,
            dataset_rev=dataset_rev,
            no_pinned_revisions=no_pinned_revisions,
            threads=threads,
            deterministic=False,
            map_out=out_pt,
            progress_log=out_log,
            out=out_json,
        )
        new = run_cell(ns)
        comp = evaluate_cell_parity(cell, ref, new, device=dev.type)
        cell_reports.append(comp)
        if not comp["passed"]:
            all_passed = False

    elapsed = round(time.time() - t0, 2)
    end_utc = utc_now_iso()
    model_revs, dataset_revs = collect_revisions(
        ["70m", "160m", "410m"], dataset_rev=dataset_rev, use_pinned=use_pinned
    )
    manifest = build_manifest(
        run_id="c0_parity",
        phase="C0_parity",
        config_obj={
            "cells": cell_list,
            "device": dev.type,
            "dtype": dtype,
            "threads": threads,
            "hash_only": hash_only,
        },
        model_revisions=model_revs,
        dataset_revisions=dataset_revs,
        seeds=[0],
        device=dev.type,
        dtype=dtype,
        start_time_utc=start_utc,
        end_time_utc=end_utc,
        wall_seconds=elapsed,
        gpu_seconds=elapsed if dev.type == "cuda" else 0.0,
        git_state=git_state,
        cells=[{"cell": c["cell"], "passed": c["passed"]} for c in cell_reports],
    )
    write_manifest(manifest, os.path.join(out_dir, "manifest.json"))

    report = {
        "status": "PASS" if all_passed else "FAIL",
        "passed": all_passed,
        "device": dev.type,
        "dtype": dtype,
        "data_drift": drift,
        "cells": cell_reports,
        "manifest": manifest,
        "seconds": elapsed,
    }
    save_json(report, os.path.join(out_dir, "parity_report.json"))
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="C0 parity harness against results/E1 reference cells")
    p.add_argument("--cells", nargs="+", default=list(DEFAULT_CELLS))
    p.add_argument("--device", choices=["cpu", "cuda"], default=default_device())
    p.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    p.add_argument("--results_dir", default="results/E1")
    p.add_argument("--out_dir", default="runs/c0_parity")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--hash_only", action="store_true")
    p.add_argument("--dataset_rev", default=None)
    p.add_argument("--no_pinned_revisions", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    report = run_parity(
        cells=a.cells,
        device=a.device,
        dtype=a.dtype,
        results_dir=a.results_dir,
        out_dir=a.out_dir,
        threads=a.threads,
        hash_only=a.hash_only,
        dataset_rev=a.dataset_rev,
        no_pinned_revisions=a.no_pinned_revisions,
    )
    print(f"\n=== C0 PARITY STATUS: {report['status']} ({report['device']}/{report['dtype']}) ===")
    if not report["data_drift"]["passed"]:
        print("DATA_DRIFT detected! Failures:", json.dumps(report["data_drift"]["failures"], indent=2))
        return 2
    for c in report["cells"]:
        p = c["pile"]
        print(
            f"  {c['cell']}: {'PASS' if c['passed'] else 'FAIL'} | "
            f"KL ref={p['ref_stitched_kl']:.6f} new={p['new_stitched_kl']:.6f} "
            f"|abs|={p['abs_diff']:.6e} rel={p['rel_diff']:.6e} "
            f"max|seq_diff|={p['max_seq_abs_diff']:.6e}"
        )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
