"""Campaign runner and cost/cell dry-run estimator for C0-C4 YAML configs.

Supports:
  uv run python -m xscale.run_campaign configs/C2_large_pythia.yaml --dry-run
  uv run python -m xscale.run_campaign --all --dry-run
  uv run python -m xscale.run_campaign configs/C1_160m_1b.yaml --device cuda --dtype float32
"""
from __future__ import annotations

import argparse
import json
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
    git_info,
    make_run_id,
    utc_now_iso,
    write_manifest,
)
from xscale.ops_ledger import (
    default_ledger_path,
    load_ledger,
    register_completed_cell,
    save_ledger,
    validate_resumable_cell,
)
from xscale.revisions import get_model_spec
from xscale.run_cell import default_cell_id, run_cell


def _expected_model_revisions(cell: dict[str, Any]) -> dict[str, Any]:
    """Pinned revisions for src/tgt used in provenance validation."""
    out: dict[str, Any] = {}
    for key, raw in (("src", cell["src"]), ("tgt", cell["tgt"])):
        name = raw[2:] if isinstance(raw, str) and raw.startswith("S:") else raw
        try:
            out[key] = get_model_spec(str(name))
        except KeyError:
            out[key] = {"name": name, "revision": cell.get(f"{key}_rev")}
    return out


def _cell_config_fingerprint(cell: dict[str, Any]) -> str:
    import hashlib
    import json as _json

    payload = {
        "src": cell["src"],
        "tgt": cell["tgt"],
        "k": int(cell["k"]),
        "obj": cell["obj"],
        "method": cell.get("method", "stitch"),
        "seed": int(cell["seed"]),
        "n_fit": int(cell.get("n_fit", 512)),
        "n_eval": int(cell.get("n_eval", 64)),
        "seq": int(cell.get("seq", 128)),
        "steps": int(cell.get("steps", 200)),
        "lr": float(cell.get("lr", 3e-3)),
        "batch_size": int(cell.get("batch_size", 8)),
    }
    return hashlib.sha256(_json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def _validate_skip_or_raise(
    *,
    ledger: dict[str, Any],
    run_id: str,
    cell: dict[str, Any],
    out_path: Path,
    git_commit: str | None,
) -> None:
    """Fail closed before skipping a resumed cell."""
    ok, errors = validate_resumable_cell(
        ledger,
        run_id=run_id,
        cell_id=cell["cell_id"],
        cell_path=out_path,
        expected_config_hash=_cell_config_fingerprint(cell),
        expected_git_commit=git_commit,
        expected_model_revisions=_expected_model_revisions(cell),
        expected_fit_hash=None,  # content fit_hash presence checked below
    )
    prev = json.loads(out_path.read_text(encoding="utf-8"))
    # Configuration: args must match the scheduled cell
    args = prev.get("args") or {}
    for field, expect in (
        ("src", cell["src"]),
        ("tgt", cell["tgt"]),
        ("k", int(cell["k"])),
        ("obj", cell["obj"]),
        ("seed", int(cell["seed"])),
    ):
        got = args.get(field, prev.get(field))
        if got is not None and got != expect:
            errors.append(f"config field {field}: cell={got} scheduled={expect}")
    method_got = args.get("method", prev.get("method", "stitch"))
    if method_got != cell.get("method", "stitch"):
        errors.append(f"method mismatch: cell={method_got} scheduled={cell.get('method', 'stitch')}")
    if not prev.get("fit_hash"):
        errors.append("missing fit_hash (fitting-data provenance)")
    # Model revisions if recorded in cell
    cell_revs = prev.get("revisions") or {}
    expected = _expected_model_revisions(cell)
    for side in ("src", "tgt"):
        want = (expected.get(side) or {}).get("revision")
        got = cell_revs.get(side)
        if want and got and want != got:
            errors.append(f"revision {side}: cell={got} pinned={want}")
    if not ok or errors:
        raise RuntimeError(
            f"Refuse to skip resumed cell {cell['cell_id']}: provenance validation failed: "
            + "; ".join(errors)
        )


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


def _merge_required_controls(cells: list[dict[str, Any]], spec: dict[str, Any], defaults: dict[str, Any]) -> list[dict[str, Any]]:
    """Append executable required_controls (matrix and/or cells) — not metadata-only."""
    out = list(cells)
    controls = spec.get("required_controls") or {}
    if not controls and "required_controls" in defaults:
        controls = defaults.get("required_controls") or {}
    if "cells" in controls:
        for c in controls["cells"]:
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
            out.append(merged)
    if "matrix" in controls:
        out.extend(_expand_matrix(controls["matrix"], defaults))
    # Deduplicate by cell_id while preserving order
    seen: set[str] = set()
    uniq: list[dict[str, Any]] = []
    for c in out:
        cid = c["cell_id"]
        if cid in seen:
            continue
        seen.add(cid)
        uniq.append(c)
    return uniq


def _resolve_cells_from_spec(spec: dict[str, Any], defaults: dict[str, Any]) -> list[dict[str, Any]]:
    if "cells" in spec:
        cells = []
        for c in spec["cells"]:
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
    elif "matrix" in spec:
        cells = _expand_matrix(spec["matrix"], defaults)
    else:
        raise ValueError("Campaign option/spec missing cells/matrix")
    return _merge_required_controls(cells, spec, defaults)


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
            cells = _resolve_cells_from_spec(spec, defaults)
            gpu_hours = float(spec.get("estimated_gpu_hours", cfg.get("estimated_gpu_hours", 0.0)))
            storage_gb = float(spec.get("estimated_storage_gb", cfg.get("estimated_storage_gb", DEFAULT_STORAGE_GB)))
            cost = estimate_cost(gpu_hours=gpu_hours, storage_gb=storage_gb)
            ceiling = spec.get("budget_ceiling_inr", cfg.get("budget_ceiling_inr"))
            out.append(
                {
                    "option": key,
                    "label": spec.get("label", key),
                    "status": spec.get("status", cfg.get("status", "proposed")),
                    "n_cells": len(cells),
                    "cells": cells,
                    "cost": cost,
                    "budget_ceiling_inr": ceiling,
                    "within_ceiling": None if ceiling is None else cost["total_inr"] <= float(ceiling),
                }
            )
        return out

    if "cells" in cfg or "matrix" in cfg:
        cells = _resolve_cells_from_spec(cfg, defaults)
    else:
        raise ValueError(f"Campaign config {cfg.get('phase')} missing cells/matrix/options")

    gpu_hours = float(cfg.get("estimated_gpu_hours", 0.0))
    storage_gb = float(cfg.get("estimated_storage_gb", DEFAULT_STORAGE_GB))
    cost = estimate_cost(gpu_hours=gpu_hours, storage_gb=storage_gb)
    ceiling = cfg.get("budget_ceiling_inr")
    return [
        {
            "option": "default",
            "label": cfg.get("description", cfg.get("phase", "")),
            "status": cfg.get("status", "proposed"),
            "n_cells": len(cells),
            "cells": cells,
            "cost": cost,
            "budget_ceiling_inr": ceiling,
            "within_ceiling": None if ceiling is None else cost["total_inr"] <= float(ceiling),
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
            ceil = sp.get("budget_ceiling_inr")
            ceil_tag = ""
            if ceil is not None:
                ok = sp.get("within_ceiling")
                ceil_tag = f" | ceiling=Rs {float(ceil):.2f} ({'OK' if ok else 'OVER'})"
            mode = c.get("billing_mode", "catalogue_plus_gst")
            lines.append(
                f"  [{sp['option']}] {sp['label']}\n"
                f"    cells={sp['n_cells']} | est_gpu_hours={c['gpu_hours']:.2f}h "
                f"| compute=Rs {c['compute_inr']:.2f} (@ Rs {c['compute_inr_per_hour']:.2f}/h; {mode}) "
                f"| storage=Rs {c['storage_inr']:.2f} (@ Rs {c['storage_inr_per_100gb_hour']:.2f}/h/100GB) "
                f"| total=Rs {c['total_inr']:.2f}{ceil_tag}"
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
    resume: bool = True,
    enforce_budget: bool = True,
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
    ceiling = chosen.get("budget_ceiling_inr")
    if enforce_budget and ceiling is not None and chosen.get("within_ceiling") is False:
        raise RuntimeError(
            f"Estimated campaign total Rs {chosen['cost']['total_inr']:.2f} exceeds "
            f"budget_ceiling_inr=Rs {float(ceiling):.2f}. Refuse to start. "
            "Lower scope, switch GPU/billing mode, or raise the ceiling explicitly."
        )

    dev = parse_device(device or cfg.get("device_default", "cpu"))
    dt_str = dtype or cfg.get("dtype_default", "float32")
    parse_dtype(dt_str)
    git_state = enforce_clean_tree_for_gpu(dev)

    phase = cfg.get("phase", Path(config_path).stem)
    rid = run_id or make_run_id(phase.lower())
    run_dir = Path("runs") / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    pause_path = run_dir / "PAUSED.json"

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
        # Automatic pause: parity failure blocks downstream phases
        if not rep.get("passed", rep.get("status") == "PASS"):
            pause = {
                "status": "PAUSED",
                "reason": "C0_PARITY_FAILED",
                "parity_status": rep.get("status"),
                "run_id": rid,
                "time_utc": utc_now_iso(),
            }
            pause_path.write_text(json.dumps(pause, indent=2), encoding="utf-8")
            raise RuntimeError(
                f"C0 parity failed (status={rep.get('status')}). Wrote {pause_path}. "
                "Do not start C1–CM2 until parity PASS."
            )
        return rep

    start_utc = utc_now_iso()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()

    # Persistent ops ledger for this run_id — spent totals must not reset on resume
    ledger_path = Path(os.environ.get("CM_OPS_LEDGER", str(default_ledger_path(Path("runs/_ops") / rid))))
    ledger = load_ledger(ledger_path)
    if ledger.get("run_id") and ledger["run_id"] != rid:
        raise RuntimeError(
            f"Ops ledger at {ledger_path} belongs to run_id={ledger['run_id']}, not {rid}. "
            "Refuse to continue (would mix budget accounting)."
        )
    ledger["run_id"] = rid
    # Preserve existing spent; only set ceiling if missing
    if ceiling is not None and ledger.get("budget_ceiling_inr") is None:
        ledger["budget_ceiling_inr"] = float(ceiling)
    gstate = git_info()
    git_commit = gstate.get("git_commit")
    save_ledger(ledger, ledger_path)

    cell_records: list[dict[str, Any]] = []
    model_names: list[str] = []
    seeds: set[int] = set()
    skipped = 0
    for cell in cells:
        model_names.extend([cell["src"], cell["tgt"]])
        seeds.add(int(cell["seed"]))
        cell_id = cell["cell_id"]
        out_path = run_dir / "cells" / f"{cell_id}.json"
        if resume and out_path.exists():
            _validate_skip_or_raise(
                ledger=ledger,
                run_id=rid,
                cell=cell,
                out_path=out_path,
                git_commit=git_commit,
            )
            skipped += 1
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            register_completed_cell(
                ledger,
                run_id=rid,
                cell_id=cell_id,
                cell_path=out_path,
                config_hash=_cell_config_fingerprint(cell),
                git_commit=git_commit,
                model_revisions=_expected_model_revisions(cell),
                fit_hash=prev.get("fit_hash"),
                eval_hashes={
                    sp: (prev.get("eval") or {}).get(sp, {}).get("eval_hash")
                    for sp in ("pile", "wiki")
                },
            )
            save_ledger(ledger, ledger_path)
            cell_records.append(
                {
                    "cell_id": cell_id,
                    "src": cell["src"],
                    "tgt": cell["tgt"],
                    "k": int(cell["k"]),
                    "obj": cell["obj"],
                    "method": cell.get("method", "stitch"),
                    "seed": int(cell["seed"]),
                    "seconds": prev.get("seconds"),
                    "out": str(out_path),
                    "resumed": True,
                    "provenance_validated": True,
                }
            )
            continue

        # Runtime + per-cell projected budget guard (refuse to START a cell that would blow the ceiling).
        # A running cell is atomic; on failure we write PAUSED.json so resume does not re-run completed cells.
        if enforce_budget and ceiling is not None and dev.type == "cuda":
            elapsed_h = (time.time() - t0) / 3600.0
            storage_gb = float(cfg.get("estimated_storage_gb", DEFAULT_STORAGE_GB))
            per_cell_s = float(
                cell.get("estimated_seconds")
                or cfg.get("estimated_seconds_per_cell")
                or 1200.0
            )
            projected_h = elapsed_h + per_cell_s / 3600.0
            live = estimate_cost(gpu_hours=elapsed_h, storage_gb=storage_gb, wall_hours=elapsed_h)
            projected = estimate_cost(
                gpu_hours=projected_h, storage_gb=storage_gb, wall_hours=projected_h
            )
            if live["total_inr"] > float(ceiling) or projected["total_inr"] > float(ceiling):
                pause = {
                    "status": "PAUSED",
                    "reason": "BUDGET_CEILING_OR_PROJECTED_CELL",
                    "spent_estimate_inr": live["total_inr"],
                    "projected_with_next_cell_inr": projected["total_inr"],
                    "projected_cell_seconds": per_cell_s,
                    "ceiling_inr": float(ceiling),
                    "completed_cells": len(cell_records),
                    "next_cell_id": cell_id,
                    "run_id": rid,
                    "time_utc": utc_now_iso(),
                    "note": "Partial/failed cells do not auto-retry; resume skips completed JSON only after provenance checks.",
                }
                pause_path.write_text(json.dumps(pause, indent=2), encoding="utf-8")
                raise RuntimeError(
                    f"Automatic pause: live Rs {live['total_inr']:.2f} / projected Rs {projected['total_inr']:.2f} "
                    f"vs ceiling Rs {float(ceiling):.2f}. Wrote {pause_path}."
                )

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
            cell_id=cell_id,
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
        try:
            res = run_cell(ns)
        except Exception as exc:
            pause = {
                "status": "PAUSED",
                "reason": "CELL_FAILURE",
                "error": repr(exc),
                "failed_cell_id": cell_id,
                "completed_cells": len(cell_records),
                "run_id": rid,
                "time_utc": utc_now_iso(),
                "recovery": "Re-run same --run_id with resume=True to skip completed cells.",
            }
            pause_path.write_text(json.dumps(pause, indent=2), encoding="utf-8")
            raise RuntimeError(
                f"Cell {cell_id} failed; automatic pause written to {pause_path}. "
                "Resume with the same --run_id after fixing the fault."
            ) from exc
        out_written = Path(res["args"]["out"])
        register_completed_cell(
            ledger,
            run_id=rid,
            cell_id=res["cell_id"],
            cell_path=out_written,
            config_hash=_cell_config_fingerprint(cell),
            git_commit=git_commit,
            model_revisions=_expected_model_revisions(cell),
            fit_hash=res.get("fit_hash"),
            eval_hashes={
                sp: (res.get("eval") or {}).get(sp, {}).get("eval_hash") for sp in ("pile", "wiki")
            },
        )
        save_ledger(ledger, ledger_path)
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
                "resumed": False,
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
        extra={
            "tokenizer_verified": verified_pairs,
            "config_status": cfg.get("status", "proposed"),
            "budget_ceiling_inr": ceiling,
            "skipped_resumed_cells": skipped,
        },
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
    p.add_argument("--no-resume", action="store_true", help="Re-run cells even if cell JSON already exists")
    p.add_argument(
        "--no-enforce-budget",
        action="store_true",
        help="Skip pre-flight / live budget ceiling enforcement (not recommended)",
    )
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
        resume=not args.no_resume,
        enforce_budget=not args.no_enforce_budget,
    )
    print(f"Completed run {res['run_id']} -> {res['run_dir']}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
