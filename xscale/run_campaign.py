"""Campaign runner and cost/cell dry-run estimator for C0-C4 YAML configs.

Supports:
  uv run python -m xscale.run_campaign configs/C2_large_pythia.yaml --dry-run
  uv run python -m xscale.run_campaign --all --dry-run
  uv run python -m xscale.run_campaign configs/C1_160m_1b.yaml --device cuda --dtype float32
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import yaml

from xscale.analyze_c5 import analyze_run
from xscale.common import parse_device, parse_dtype, verify_tokenizers_identical
from xscale.manifest import (
    DEFAULT_STORAGE_GB,
    build_manifest,
    collect_revisions,
    enforce_clean_tree_for_gpu,
    estimate_cost,
    make_run_id,
    utc_now_iso,
    write_manifest,
)
from xscale.run_cell import default_cell_id, run_cell


def load_campaign_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML campaign config: {path}")
    return data


def _expand_matrix(matrix: dict[str, Any], defaults: dict[str, Any]) -> list[dict[str, Any]]:
    methods = matrix.get("methods") or [defaults.get("method", "stitch")]
    seeds = matrix.get("seeds") or [0]
    pairs = matrix.get("pairs") or []
    cells: list[dict[str, Any]] = []
    for pair in pairs:
        src = pair["src"]
        tgt = pair["tgt"]
        depths = pair["depths"]
        for method in methods:
            for k in depths:
                for seed in seeds:
                    cell = dict(defaults)
                    cell.update(
                        {
                            "src": src,
                            "tgt": tgt,
                            "k": int(k),
                            "obj": pair.get("obj", defaults.get("obj", "kl")),
                            "method": method,
                            "seed": int(seed),
                        }
                    )
                    cell["cell_id"] = default_cell_id(
                        cell["src"], cell["tgt"], cell["k"], cell["obj"], cell["seed"], method=method
                    )
                    cells.append(cell)
    return cells


def resolve_option_specs(cfg: dict[str, Any], option: str | None = None) -> list[dict[str, Any]]:
    """Return list of resolved option summaries (either selected option or all options)."""
    defaults = dict(cfg.get("defaults") or {})
    if "options" in cfg:
        opts = cfg["options"]
        if option is not None:
            if option not in opts:
                raise KeyError(f"Unknown option {option!r}; available: {list(opts.keys())}")
            keys = [option]
        else:
            keys = list(opts.keys())
        out = []
        for key in keys:
            spec = opts[key]
            cells = (
                [dict(defaults, **c) for c in spec["cells"]]
                if "cells" in spec
                else _expand_matrix(spec["matrix"], defaults)
            )
            gpu_hours = float(spec.get("estimated_gpu_hours", cfg.get("estimated_gpu_hours", 0.0)))
            storage_gb = float(spec.get("estimated_storage_gb", cfg.get("estimated_storage_gb", DEFAULT_STORAGE_GB)))
            cost = estimate_cost(gpu_hours=gpu_hours, storage_gb=storage_gb)
            out.append(
                {
                    "option": key,
                    "label": spec.get("label", key),
                    "status": spec.get("status", cfg.get("status", "proposed")),
                    "n_cells": len(cells),
                    "cells": cells,
                    "cost": cost,
                }
            )
        return out

    if "cells" in cfg:
        cells = []
        for c in cfg["cells"]:
            merged = dict(defaults, **c)
            merged.setdefault(
                "cell_id",
                default_cell_id(
                    merged["src"],
                    merged["tgt"],
                    int(merged["k"]),
                    merged["obj"],
                    int(merged.get("seed", 0)),
                    method=merged.get("method", "stitch"),
                ),
            )
            cells.append(merged)
    elif "matrix" in cfg:
        cells = _expand_matrix(cfg["matrix"], defaults)
    else:
        raise ValueError(f"Campaign config {cfg.get('phase')} missing cells/matrix/options")

    gpu_hours = float(cfg.get("estimated_gpu_hours", 0.0))
    storage_gb = float(cfg.get("estimated_storage_gb", DEFAULT_STORAGE_GB))
    return [
        {
            "option": "default",
            "label": cfg.get("description", cfg.get("phase", "")),
            "status": cfg.get("status", "proposed"),
            "n_cells": len(cells),
            "cells": cells,
            "cost": estimate_cost(gpu_hours=gpu_hours, storage_gb=storage_gb),
        }
    ]


def format_dry_run(config_paths: list[str | Path], option: str | None = None, show_cells: bool = False) -> str:
    lines: list[str] = []
    min_hours = 0.0
    min_total = 0.0
    max_hours = 0.0
    max_total = 0.0
    min_cells = 0
    max_cells = 0

    for p in config_paths:
        cfg = load_campaign_config(p)
        phase = cfg.get("phase", Path(p).stem)
        status = cfg.get("status", "proposed")
        pending = cfg.get("pending_pi") or []
        pending_tag = f" | PENDING-PI: {', '.join(pending)}" if pending else ""
        lines.append(f"=== {phase} ({p}) | status: {status}{pending_tag} ===")
        specs = resolve_option_specs(cfg, option=option)
        for sp in specs:
            c = sp["cost"]
            lines.append(
                f"  [{sp['option']}] {sp['label']}\n"
                f"    cells={sp['n_cells']} | est_gpu_hours={c['gpu_hours']:.2f}h "
                f"| compute=Rs {c['compute_inr']:.2f} (@ Rs {c['compute_inr_per_hour']:.2f}/h incl GST) "
                f"| storage=Rs {c['storage_inr']:.2f} (@ Rs {c['storage_inr_per_100gb_hour']:.2f}/h/100GB) "
                f"| total=Rs {c['total_inr']:.2f}"
            )
            if show_cells:
                lines.append("    cell_ids: " + ", ".join(cell["cell_id"] for cell in sp["cells"]))
        min_sp = min(specs, key=lambda s: s["cost"]["total_inr"])
        max_sp = max(specs, key=lambda s: s["cost"]["total_inr"])
        min_hours += min_sp["cost"]["gpu_hours"]
        max_hours += max_sp["cost"]["gpu_hours"]
        min_total += min_sp["cost"]["total_inr"]
        max_total += max_sp["cost"]["total_inr"]
        min_cells += min_sp["n_cells"]
        max_cells += max_sp["n_cells"]

    if len(config_paths) > 1:
        lines.append("")
        lines.append("=== Combined C0-C4 Summary ===")
        lines.append(
            f"  Min/recommended total: cells={min_cells} | gpu_hours={min_hours:.2f}h | total=Rs {min_total:.2f} "
            f"(with 50% buffer: Rs {min_total * 1.5:.2f})"
        )
        lines.append(
            f"  Max/expanded total:    cells={max_cells} | gpu_hours={max_hours:.2f}h | total=Rs {max_total:.2f} "
            f"(with 50% buffer: Rs {max_total * 1.5:.2f})"
        )
    return "\n".join(lines)


def run_campaign(
    config_path: str | Path,
    *,
    option: str | None = None,
    device: str | None = None,
    dtype: str | None = None,
    run_id: str | None = None,
    c5_max_tokens: int = 2048,
    no_c5_tensors: bool = False,
) -> dict[str, Any]:
    cfg = load_campaign_config(config_path)
    if "options" in cfg and option is None:
        raise ValueError(
            f"{config_path} defines PENDING-PI options {list(cfg['options'].keys())}. "
            "Pass --option <name> explicitly to run."
        )
    specs = resolve_option_specs(cfg, option=option)
    assert len(specs) == 1
    chosen = specs[0]
    cells = chosen["cells"]

    dev = parse_device(device or cfg.get("device_default", "cpu"))
    dt_str = dtype or cfg.get("dtype_default", "float32")
    parse_dtype(dt_str)
    git_state = enforce_clean_tree_for_gpu(dev)

    phase = cfg.get("phase", Path(config_path).stem)
    rid = run_id or make_run_id(phase.lower())
    run_dir = Path("runs") / rid
    run_dir.mkdir(parents=True, exist_ok=True)

    # Pre-verify identical tokenizers for all S:<model> -> <tgt> pairs before running any cell.
    verified_pairs: dict[str, Any] = {}
    for cell in cells:
        src = cell["src"]
        if src.startswith("S:"):
            src_name = src[2:]
            pair_key = f"{src_name}->{cell['tgt']}"
            if pair_key not in verified_pairs:
                verified_pairs[pair_key] = verify_tokenizers_identical(src_name, cell["tgt"])

    if cfg.get("runner") == "parity":
        from xscale.parity import run_parity

        parity_cells = [c["cell_id"] for c in cells]
        rep = run_parity(
            cells=parity_cells,
            device=dev.type,
            dtype=dt_str,
            out_dir=str(run_dir),
        )
        return rep

    start_utc = utc_now_iso()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()

    cell_records: list[dict[str, Any]] = []
    model_names: list[str] = []
    seeds: set[int] = set()
    for cell in cells:
        model_names.extend([cell["src"], cell["tgt"]])
        seeds.add(int(cell["seed"]))
        ns = SimpleNamespace(
            src=cell["src"],
            tgt=cell["tgt"],
            k=int(cell["k"]),
            obj=cell["obj"],
            method=cell.get("method", "stitch"),
            lowrank_r=int(cell.get("lowrank_r", 64)),
            train_to=cell.get("train_to", "target"),
            seed=int(cell["seed"]),
            n_fit=int(cell.get("n_fit", 512)),
            n_eval=int(cell.get("n_eval", 64)),
            seq=int(cell.get("seq", 128)),
            steps=int(cell.get("steps", 200)),
            lr=float(cell.get("lr", 3e-3)),
            batch_size=int(cell.get("batch_size", 8)),
            device=dev.type,
            dtype=dt_str,
            src_rev=cell.get("src_rev"),
            tgt_rev=cell.get("tgt_rev"),
            dataset_rev=cell.get("dataset_rev"),
            no_pinned_revisions=bool(cell.get("no_pinned_revisions", False)),
            threads=int(os.environ.get("E1_THREADS", "4")),
            deterministic=bool(cell.get("deterministic", False)),
            run_id=rid,
            run_dir=str(run_dir),
            cell_id=cell["cell_id"],
            phase=phase,
            manifest_out=str(run_dir / "manifest.cell_tmp.json"),
            storage_gb=float(cfg.get("estimated_storage_gb", DEFAULT_STORAGE_GB)),
            c5_max_tokens=c5_max_tokens,
            no_c5_tensors=no_c5_tensors,
            map_out=None,
            c5_out=None,
            progress_log=None,
            out=None,
        )
        res = run_cell(ns)
        cell_records.append(
            {
                "cell_id": res["cell_id"],
                "src": cell["src"],
                "tgt": cell["tgt"],
                "k": int(cell["k"]),
                "obj": cell["obj"],
                "method": cell.get("method", "stitch"),
                "seed": int(cell["seed"]),
                "seconds": res.get("seconds"),
                "out": res["args"]["out"],
            }
        )

    tmp_m = run_dir / "manifest.cell_tmp.json"
    if tmp_m.exists():
        tmp_m.unlink()

    if dev.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.time() - t0
    gpu_s = wall_s if dev.type == "cuda" else 0.0
    end_utc = utc_now_iso()

    model_revs, dataset_revs = collect_revisions(list(dict.fromkeys(model_names)))
    manifest = build_manifest(
        run_id=rid,
        phase=phase,
        config_obj={"config_path": str(config_path), "option": chosen["option"], "cells": cells},
        model_revisions=model_revs,
        dataset_revisions=dataset_revs,
        seeds=sorted(seeds),
        device=dev.type,
        dtype=dt_str,
        start_time_utc=start_utc,
        end_time_utc=end_utc,
        wall_seconds=wall_s,
        gpu_seconds=gpu_s,
        git_state=git_state,
        storage_gb=float(cfg.get("estimated_storage_gb", DEFAULT_STORAGE_GB)),
        cells=cell_records,
        extra={"tokenizer_verified": verified_pairs, "config_status": cfg.get("status", "proposed")},
    )
    write_manifest(manifest, run_dir / "manifest.json")

    analysis = analyze_run(run_dir)
    from scripts.verify_run import generate_checksums

    generate_checksums(run_dir)
    return {"run_id": rid, "run_dir": str(run_dir), "manifest": manifest, "analysis": analysis}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Dry-run or execute C0-C4 YAML campaign configs.")
    p.add_argument("config", nargs="?", default=None, help="Path to configs/C*.yaml")
    p.add_argument("--all", action="store_true", help="Inspect all C0-C4 configs (with --dry-run)")
    p.add_argument("--option", default=None, help="Select option key for PENDING-PI multi-option configs")
    p.add_argument("--dry-run", action="store_true", help="Print cell counts and INR cost estimates only")
    p.add_argument("--show-cells", action="store_true", help="Print expanded cell IDs in --dry-run")
    p.add_argument("--device", choices=["cpu", "cuda"], default=None)
    p.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default=None)
    p.add_argument("--run_id", default=None)
    p.add_argument("--c5_max_tokens", type=int, default=2048)
    p.add_argument("--no_c5_tensors", action="store_true")
    args = p.parse_args(argv)

    if args.all:
        # C0–C4 only (exclude CM2_/CM3_ proposed extensions from combined budget rollup)
        paths = sorted(
            p for p in Path("configs").glob("C*.yaml") if p.name[:2] in {"C0", "C1", "C2", "C3", "C4"}
        )
        if not args.dry_run:
            raise SystemExit("--all is only supported with --dry-run (run phases one at a time).")
        print(format_dry_run(paths, option=args.option, show_cells=args.show_cells))
        return

    if not args.config:
        p.error("Provide a config YAML path or --all --dry-run")

    if args.dry_run:
        print(format_dry_run([args.config], option=args.option, show_cells=args.show_cells))
        return

    res = run_campaign(
        args.config,
        option=args.option,
        device=args.device,
        dtype=args.dtype,
        run_id=args.run_id,
        c5_max_tokens=args.c5_max_tokens,
        no_c5_tensors=args.no_c5_tensors,
    )
    print(f"Completed run {res['run_id']} -> {res['run_dir']}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
