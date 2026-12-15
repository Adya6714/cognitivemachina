"""Offline C4 native-gap diagnosis from frozen E1 JSON (CPU, no model download / no GPU)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _mean_kl(cell: dict[str, Any], split: str = "pile", who: str = "stitched") -> float:
    return float(np.mean(cell["eval"][split]["per_seq"][who]["kl"]))


def _mean_metric(cell: dict[str, Any], split: str, who: str, metric: str) -> float:
    return float(np.mean(cell["eval"][split]["per_seq"][who][metric]))


def analyze_native_gap(results_dir: Path) -> dict[str, Any]:
    rows = []
    sources = ["S70m", "S160m", "S410m-deduped", "S410m-seed1"]
    for src in sources:
        for k in [6, 12, 18, 24]:
            path = results_dir / f"{src}_T410m_k{k}_kl_s0.json"
            if not path.exists():
                continue
            cell = json.loads(path.read_text())
            stitch = _mean_kl(cell)
            src_kl = _mean_kl(cell, who="source")
            rows.append(
                {
                    "src": src[1:] if src.startswith("S") else src,
                    "k": k,
                    "obj": "kl",
                    "stitch_kl": stitch,
                    "source_kl": src_kl,
                    "G": src_kl - stitch,
                    "cka": cell["eval"]["pile"].get("cka"),
                    "r2": cell["eval"]["pile"].get("r2_heldout"),
                    "path": str(path),
                }
            )

    klsrc_rows = []
    for src in ["S70m", "S160m", "S410m-deduped"]:
        path = results_dir / f"{src}_T410m_k24_klsrc_s0.json"
        if not path.exists():
            continue
        cell = json.loads(path.read_text())
        klsrc_rows.append(
            {
                "src": src[1:],
                "kl_to_source": _mean_metric(cell, "pile", "stitched", "kl_to_source"),
                "kl_to_target": _mean_kl(cell),
                "path": str(path),
            }
        )

    hobj = []
    for src in ["S70m", "S160m", "S410m-deduped", "S410m-seed1"]:
        pm = results_dir / f"{src}_T410m_k12_mse_s0.json"
        pk = results_dir / f"{src}_T410m_k12_kl_s0.json"
        if not (pm.exists() and pk.exists()):
            continue
        mse = _mean_kl(json.loads(pm.read_text()))
        kl = _mean_kl(json.loads(pk.read_text()))
        hobj.append({"src": src[1:], "kl_mse": mse, "kl_kl": kl, "ratio": mse / kl})

    n_neg = sum(1 for r in rows if r["G"] < 0)
    return {
        "n_primary_cells": len(rows),
        "native_beats_stitch": n_neg,
        "native_beats_stitch_all": n_neg == len(rows) and len(rows) > 0,
        "gap_rows": rows,
        "klsrc_rows": klsrc_rows,
        "objective_k12": hobj,
        "cheapest_separating_order": [
            "1_klsrc_head_interface",
            "2_mse_vs_kl_vs_600step_optimization",
            "3_identity_equal_size_geometry",
            "4_temperature_calibration_cpu",
            "5_residual_rms_scale",
            "6_native_lowrank_or_shuffled_gpu",
        ],
        "justify_new_drafting_architecture_if": [
            "steps_1_to_4_do_not_close_native_gap",
            "proposal_beats_native_source_on_policy_overlap",
            "break_even_includes_target_verify_cost",
        ],
        "cpu_feasible_next": [
            "calibrated temperature grid if source/target logits re-extracted on CPU",
            "inspect residual RMS once maps regenerated",
            "do not run C4 GPU until PI authorises spend",
        ],
        "gpu_required": [
            "calibrated_source full protocol",
            "native_lowrank zero-init correction",
            "shuffled_control stitch",
            "nonlinear maps through 410m upper blocks",
        ],
    }


def to_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# C4 cached native-gap report (CPU)",
        "",
        f"Primary KL cells: {report['n_primary_cells']}; "
        f"native beats stitch in {report['native_beats_stitch']}/{report['n_primary_cells']}.",
        "",
        "## G = KL_source − KL_stitch (seed 0)",
        "",
        "| source | k | stitch KL | source KL | G | CKA | R² |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in report["gap_rows"]:
        lines.append(
            f"| {r['src']} | {r['k']} | {r['stitch_kl']:.3f} | {r['source_kl']:.3f} | "
            f"{r['G']:.3f} | {r['cka']:.3f} | {r['r2']:.3f} |"
        )
    lines += ["", "## Train-to-source terminal maps (`klsrc`)", "", "| source | KL(src‖q) | KL(tgt‖q) |", "|---|---|---|"]
    for r in report["klsrc_rows"]:
        lines.append(f"| {r['src']} | {r['kl_to_source']:.3f} | {r['kl_to_target']:.3f} |")
    lines += ["", "## Objective comparison at k=12", "", "| source | MSE KL | KL KL | ratio |", "|---|---|---|---|"]
    for r in report["objective_k12"]:
        lines.append(f"| {r['src']} | {r['kl_mse']:.3f} | {r['kl_kl']:.3f} | {r['ratio']:.2f} |")
    lines += [
        "",
        "## GPU still required",
        "",
        *[f"- {x}" for x in report["gpu_required"]],
        "",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", type=str, default="results/E1")
    ap.add_argument("--out", type=str, default="runs/c4_cached_cpu/gap_report.md")
    ap.add_argument("--json_out", type=str, default="runs/c4_cached_cpu/gap_report.json")
    args = ap.parse_args()
    report = analyze_native_gap(Path(args.results_dir))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(to_markdown(report), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out} and {args.json_out}")
    print(f"native_beats_stitch_all={report['native_beats_stitch_all']}")


if __name__ == "__main__":
    main()
