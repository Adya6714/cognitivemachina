"""Run manifest, git clean-tree guard for GPU runs, config hashing, and JarvisLabs cost accounting."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from xscale.revisions import get_dataset_spec, get_model_spec

COMPUTE_BASE_INR_PER_HOUR = 84.24
GST_RATE = 0.18
COMPUTE_INR_PER_HOUR = round(COMPUTE_BASE_INR_PER_HOUR * (1.0 + GST_RATE), 2)  # Rs 99.40/h incl. GST
STORAGE_INR_PER_100GB_PER_HOUR = 1.30
DEFAULT_STORAGE_GB = 100.0


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_config_hash(config_obj: Any) -> str:
    payload = json.dumps(config_obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def estimate_cost(
    gpu_hours: float,
    storage_gb: float = DEFAULT_STORAGE_GB,
    wall_hours: float | None = None,
) -> dict[str, float]:
    """Estimate JarvisLabs A100 40GB compute (Rs 99.40/h incl. 18% GST) and storage (Rs 1.30/h per 100 GB)."""
    billed_storage_hours = gpu_hours if wall_hours is None else wall_hours
    compute_inr = gpu_hours * COMPUTE_INR_PER_HOUR
    storage_inr = billed_storage_hours * STORAGE_INR_PER_100GB_PER_HOUR * (storage_gb / 100.0)
    return {
        "gpu_hours": round(gpu_hours, 6),
        "compute_base_inr_per_hour": COMPUTE_BASE_INR_PER_HOUR,
        "gst_rate": GST_RATE,
        "compute_inr_per_hour": COMPUTE_INR_PER_HOUR,
        "storage_inr_per_100gb_hour": STORAGE_INR_PER_100GB_PER_HOUR,
        "storage_gb": float(storage_gb),
        "compute_inr": round(compute_inr, 4),
        "storage_inr": round(storage_inr, 4),
        "total_inr": round(compute_inr + storage_inr, 4),
    }


def git_info(repo_root: str | Path | None = None) -> dict[str, Any]:
    cwd = str(repo_root or Path(__file__).resolve().parent.parent)
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        )
        dirty = bool(status.strip())
    except Exception:
        commit = "unknown"
        branch = "unknown"
        dirty = True
    return {"git_commit": commit, "git_branch": branch, "dirty": dirty}


def enforce_clean_tree_for_gpu(device: str | torch.device, repo_root: str | Path | None = None) -> dict[str, Any]:
    """Refuse GPU runs if git working tree is dirty."""
    info = git_info(repo_root=repo_root)
    dev_type = device.type if isinstance(device, torch.device) else str(device)
    if dev_type == "cuda" and info["dirty"]:
        raise RuntimeError(
            "Refusing GPU (--device cuda) run on a dirty git working tree "
            f"(commit={info['git_commit']}, branch={info['git_branch']}). "
            "Commit or stash all changes before starting GPU runs."
        )
    return info


def collect_revisions(
    model_names: list[str],
    src_rev: str | None = None,
    tgt_rev: str | None = None,
    dataset_rev: str | None = None,
    use_pinned: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    models_out: dict[str, Any] = {}
    for name in model_names:
        clean_name = name[2:] if name.startswith("S:") else name
        if clean_name.startswith("self:"):
            continue
        try:
            spec = get_model_spec(clean_name)
            models_out[clean_name] = {
                "repo_id": spec["repo_id"],
                "revision": spec["revision"] if use_pinned else None,
            }
        except KeyError:
            models_out[clean_name] = {"repo_id": clean_name, "revision": None}
    if src_rev is not None and model_names:
        s0 = model_names[0][2:] if model_names[0].startswith("S:") else model_names[0]
        if s0 in models_out:
            models_out[s0]["revision"] = src_rev
    if tgt_rev is not None and len(model_names) >= 2:
        t0 = model_names[1]
        if t0 in models_out:
            models_out[t0]["revision"] = tgt_rev

    datasets_out: dict[str, Any] = {}
    for sp in ("pile", "wiki"):
        spec = get_dataset_spec(sp)
        datasets_out[sp] = {
            "repo_id": spec["repo_id"],
            "config": spec["config"],
            "split": spec["split"],
            "revision": dataset_rev if dataset_rev is not None else (spec["revision"] if use_pinned else None),
        }
    return models_out, datasets_out


def build_manifest(
    *,
    run_id: str,
    phase: str,
    config_obj: Any,
    model_revisions: dict[str, Any],
    dataset_revisions: dict[str, Any],
    seeds: list[int],
    device: str,
    dtype: str,
    start_time_utc: str,
    end_time_utc: str,
    wall_seconds: float,
    gpu_seconds: float,
    git_state: dict[str, Any] | None = None,
    storage_gb: float = DEFAULT_STORAGE_GB,
    cells: list[dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    g = git_state or git_info()
    gpu_hours = gpu_seconds / 3600.0
    wall_hours = wall_seconds / 3600.0
    cost = estimate_cost(gpu_hours=gpu_hours, storage_gb=storage_gb, wall_hours=wall_hours if device == "cuda" else 0.0)
    gpu_name = None
    if device == "cuda" and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
    manifest: dict[str, Any] = {
        "schema_version": "1.1",
        "run_id": run_id,
        "phase": phase,
        "git_commit": g["git_commit"],
        "git_branch": g["git_branch"],
        "dirty": bool(g["dirty"]),
        "config_hash": canonical_config_hash(config_obj),
        "config": config_obj,
        "model_revisions": model_revisions,
        "dataset_revisions": dataset_revisions,
        "seeds": list(seeds),
        "device": device,
        "gpu_name": gpu_name,
        "dtype": dtype,
        "start_time": start_time_utc,
        "end_time": end_time_utc,
        "wall_seconds": round(wall_seconds, 3),
        "gpu_seconds": round(gpu_seconds, 3),
        "estimated_rupees": round(cost["compute_inr"], 4),
        "estimated_total_rupees": round(cost["total_inr"], 4),
        "cost_breakdown": cost,
        "cells": cells or [],
    }
    if extra:
        manifest.update(extra)
    return manifest


def write_manifest(manifest: dict[str, Any], path: str | Path) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    return str(p)


def make_run_id(prefix: str = "run") -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    pid = os.getpid()
    return f"{prefix}_{ts}_{pid}"
