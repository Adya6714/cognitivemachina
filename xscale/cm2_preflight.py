"""CM2 Qwen3-0.6B→1.7B scientific/ops preflight (CPU, no weight downloads).

Validates config expansion, pinned revisions, dissociation design, and
all-inclusive budget accounting without contacting Hugging Face.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from xscale.dissociation import d_k, prespecified_geo_func_contrast
from xscale.ops_ledger import dual_cost_table
from xscale.revisions import get_model_spec
from xscale.run_campaign import load_campaign_config, resolve_option_specs

REPO = Path(__file__).resolve().parents[1]

# Approximate safetensors footprint (GB) for disk preflight — not a download.
MODEL_DISK_GB = {
    "qwen3-0.6b": 1.2,
    "qwen3-1.7b": 3.4,
}
# Rough A100-40GB bf16 residency estimate (weights + activations headroom)
MODEL_VRAM_GB_BF16 = {
    "qwen3-0.6b": 1.5,
    "qwen3-1.7b": 4.0,
}


def load_cm2(path: str | Path = "configs/CM2_qwen3_reduced.yaml") -> dict[str, Any]:
    return load_campaign_config(path)


def pinned_pair() -> dict[str, Any]:
    src = get_model_spec("qwen3-0.6b")
    tgt = get_model_spec("qwen3-1.7b")
    return {
        "src": {"name": "qwen3-0.6b", **src},
        "tgt": {"name": "qwen3-1.7b", **tgt},
        "require_identical_tokenizers": True,
        "input_alignment": (
            "Raw pile/wiki windows with shared prefix_token_id (pad/bos); "
            "NOT chat-template multi-turn formatting. Identical tokenizer "
            "encodings verified by verify_tokenizers_identical before any cell."
        ),
        "chat_template_policy": "disabled_for_cm2_fit_eval",
    }


def expand_option_1_7b(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_cm2()
    specs = resolve_option_specs(cfg, option="option_1_7b")
    assert len(specs) == 1
    sp = specs[0]
    cells = sp["cells"]
    stitch = [c for c in cells if c.get("method", "stitch") == "stitch"]
    shuffled = [c for c in cells if c.get("method") == "shuffled_control"]
    depths = sorted({int(c["k"]) for c in stitch})
    seeds = sorted({int(c["seed"]) for c in stitch})
    return {
        "n_cells": len(cells),
        "n_stitch": len(stitch),
        "n_shuffled": len(shuffled),
        "depths": depths,
        "seeds": seeds,
        "cell_ids": [c["cell_id"] for c in cells],
        "shuffled_cell_ids": [c["cell_id"] for c in shuffled],
        "cost": sp["cost"],
        "within_ceiling": sp["within_ceiling"],
        "budget_ceiling_inr": sp["budget_ceiling_inr"],
    }


def validate_scientific_design(exp: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if exp["n_cells"] != 14:
        errs.append(f"expected 14 cells, got {exp['n_cells']}")
    if exp["n_stitch"] != 12:
        errs.append(f"expected 12 stitch cells, got {exp['n_stitch']}")
    if exp["n_shuffled"] != 2:
        errs.append(f"expected 2 shuffled controls, got {exp['n_shuffled']}")
    if exp["depths"] != [7, 14, 21, 28]:
        errs.append(f"depths must be predeclared [7,14,21,28], got {exp['depths']}")
    if exp["seeds"] != [0, 1, 2]:
        errs.append(f"seeds must be [0,1,2], got {exp['seeds']}")
    sh_ks = sorted({int(cid.split("_k")[1].split("_")[0]) for cid in exp["shuffled_cell_ids"]})
    if sh_ks != [21, 28]:
        errs.append(f"shuffled controls must be at k=21,28, got {sh_ks}")
    return errs


def kl_orientation_note() -> str:
    return (
        "target_kl := mean KL(p_T || q_stitched) on held-out tokens (positions predicting 2..T-1). "
        "native_source_kl := mean KL(p_T || p_S). "
        "D_k := KL(q_L) - KL(q_k) with L=28; positive ⇒ interior beats terminal readout. "
        "G := native_source_kl - target_kl; positive ⇒ stitch beats native source."
    )


def disk_vram_preflight(storage_gb: float = 100.0) -> dict[str, Any]:
    models = MODEL_DISK_GB["qwen3-0.6b"] + MODEL_DISK_GB["qwen3-1.7b"]
    # uv env + repo + run JSON/maps headroom
    overhead = 8.0
    need = models + overhead
    vram = MODEL_VRAM_GB_BF16["qwen3-0.6b"] + MODEL_VRAM_GB_BF16["qwen3-1.7b"] + 6.0  # activations
    return {
        "model_download_gb_approx": MODEL_DISK_GB,
        "models_total_gb_approx": models,
        "recommended_free_disk_gb": need,
        "planned_storage_gb": storage_gb,
        "disk_ok_if_free_ge": need,
        "a100_40gb_vram_estimate_gb": vram,
        "a100_40gb_fits_bf16": vram < 38.0,
        "dtype_default": "bfloat16",
        "note": "Sizes are approximate catalogue footprints; confirm with `du` after first download.",
    }


def all_inclusive_cost(
    gpu_hours: float = 4.7,
    overhead_h: float = 0.25,
    storage_gb: float = 100.0,
    ceiling: float = 500.0,
) -> dict[str, Any]:
    total_h = gpu_hours + overhead_h
    costs = dual_cost_table(total_h, storage_gb, storage_hours=total_h)
    return {
        "gpu_hours_science": gpu_hours,
        "ops_overhead_hours": overhead_h,
        "gpu_hours_all_inclusive": total_h,
        "storage_gb": storage_gb,
        "costs": costs,
        "ceiling_inr": ceiling,
        "within_ceiling": costs["conservative_planning"]["total_inr"] <= ceiling,
    }


def dissociation_contract() -> dict[str, Any]:
    """Prespecified geometric vs functional contrast — no post-hoc depth selection."""
    depths = [7, 14, 21, 28]
    # Dummy seeds only to document API; real analysis uses run cells
    demo = [
        {
            "seed": 0,
            "depths": depths,
            "cka": [0.2, 0.3, 0.4, 0.55],
            "r2": [0.1, 0.2, 0.3, 0.4],
            "kl": [1.2, 1.0, 0.85, 0.95],
        }
    ]
    # Primary functional preference often interior; geometric often terminal — contrast pair
    contrast = prespecified_geo_func_contrast(
        demo, geometric_k=28, functional_k=21, predeclared_depths=depths
    )
    return {
        "predeclared_depths": depths,
        "primary_functional_endpoint": "argmin KL among predeclared depths (seed-level)",
        "geometric_summary": "argmax CKA among predeclared depths (seed-level)",
        "prespecified_pair_contrast": {
            "geometric_k": 28,
            "functional_k": 21,
            "rule": contrast["rule"],
            "demo_mean_D": contrast["mean_D"],
            "d_k_definition": "d_k(kl_terminal, kl_interior) = KL(q_L)-KL(q_k)",
            "example_D21": d_k(0.95, 0.85),
        },
        "forbidden": "Do not choose best eval depth then claim unbiased effect at that depth.",
        "uncertainty_units": ["fit_run", "evaluation_sequence"],
        "not_model_replication": True,
    }


def build_report() -> dict[str, Any]:
    cfg = load_cm2()
    exp = expand_option_1_7b(cfg)
    errs = validate_scientific_design(exp)
    return {
        "phase": "CM2",
        "option": "option_1_7b",
        "status": cfg.get("status"),
        "pair": pinned_pair(),
        "experiment": exp,
        "design_errors": errs,
        "design_ok": len(errs) == 0,
        "kl_orientation": kl_orientation_note(),
        "leakage_rules": {
            "fit_docs": "pile [0,5000)",
            "eval_docs": "pile [5000,10000) held-out; wiki domain-shift",
            "map_frozen_at_eval": True,
            "no_chat_template_in_fit_eval": True,
        },
        "optimizer": {
            "obj": "kl",
            "ridge_lambda_rel": 1e-3,
            "adam_lr": 3e-3,
            "steps": 200,
            "batch_size": 8,
            "n_fit": 512,
            "n_eval": 64,
            "seq": 128,
        },
        "baselines": {
            "native_source": "eval.*.native_source_kl always logged",
            "terminal_readout": "k=28 stitch cells",
            "shuffled_control": "k=21,28 seed 0 required executable cells",
        },
        "disk_vram": disk_vram_preflight(float(cfg.get("estimated_storage_gb", 100))),
        "all_inclusive_cost": all_inclusive_cost(
            gpu_hours=float(cfg["options"]["option_1_7b"]["estimated_gpu_hours"]),
            overhead_h=0.25,
            storage_gb=float(cfg["options"]["option_1_7b"].get("estimated_storage_gb", 100)),
            ceiling=float(cfg["options"]["option_1_7b"].get("budget_ceiling_inr", 500)),
        ),
        "dissociation": dissociation_contract(),
        "do_not_auto_start_after_c1": True,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="CM2 CPU preflight (no downloads)")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    rep = build_report()
    text = json.dumps(rep, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    if args.json or args.out:
        print(text)
    else:
        print(f"CM2 design_ok={rep['design_ok']} cells={rep['experiment']['n_cells']} "
              f"all_in_Rs={rep['all_inclusive_cost']['costs']['conservative_planning']['total_inr']:.2f} "
              f"ceiling={rep['all_inclusive_cost']['ceiling_inr']}")
        if rep["design_errors"]:
            for e in rep["design_errors"]:
                print("ERROR:", e)
            return 1
    return 0 if rep["design_ok"] and rep["all_inclusive_cost"]["within_ceiling"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
