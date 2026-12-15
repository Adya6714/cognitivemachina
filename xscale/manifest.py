"""Run manifest, git clean-tree guard for GPU runs, config hashing, and configurable JarvisLabs cost accounting."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml

from xscale.revisions import get_dataset_spec, get_model_spec

_REPO_ROOT = Path(__file__).resolve().parent.parent
_BILLING_PATH = _REPO_ROOT / "configs" / "billing.yaml"


def _load_billing() -> dict[str, Any]:
    raw: dict[str, Any] = {}
    if _BILLING_PATH.exists():
        with open(_BILLING_PATH, encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
            if isinstance(loaded, dict):
                raw = loaded
    gpu_key = os.environ.get("CM_GPU", raw.get("default_gpu", "A100_40GB"))
    gpus = raw.get("gpus") or {}
    gpu = gpus.get(gpu_key) or {"catalogue_inr_per_hour": 84.24}
    base = float(
        os.environ.get(
            "CM_COMPUTE_BASE_INR_PER_HOUR",
            gpu.get("catalogue_inr_per_hour", 84.24),
        )
    )
    gst_rate = float(os.environ.get("CM_GST_RATE", raw.get("gst_rate", 0.18)))
    # 0/false => catalogue exclusive (default); 1/true => catalogue already GST-inclusive
    env_incl = os.environ.get("CM_GST_INCLUDED_IN_CATALOGUE")
    if env_incl is None:
        gst_included = bool(raw.get("gst_included_in_catalogue", False))
    else:
        gst_included = env_incl.strip().lower() in {"1", "true", "yes", "y"}
    storage_per_gb = float(
        os.environ.get(
            "CM_STORAGE_INR_PER_GB_PER_HOUR",
            raw.get("storage_inr_per_gb_per_hour", 0.0130),
        )
    )
    billed = base if gst_included else round(base * (1.0 + gst_rate), 2)
    return {
        "provider": raw.get("provider", "JarvisLabs"),
        "gpu_key": gpu_key,
        "catalogue_inr_per_hour": base,
        "gst_rate": gst_rate,
        "gst_included_in_catalogue": gst_included,
        "compute_inr_per_hour": billed,
        "storage_inr_per_gb_per_hour": storage_per_gb,
        "storage_inr_per_100gb_hour": round(storage_per_gb * 100.0, 4),
        "default_storage_gb": float(raw.get("default_storage_gb", 100.0)),
        "spot_catalogue_inr_per_hour": gpu.get("spot_catalogue_inr_per_hour"),
        "billing_config_path": str(_BILLING_PATH),
        "checked_date": raw.get("checked_date"),
        "catalogue_source": raw.get("catalogue_source"),
    }


_BILLING = _load_billing()

COMPUTE_BASE_INR_PER_HOUR = float(_BILLING["catalogue_inr_per_hour"])
GST_RATE = float(_BILLING["gst_rate"])
COMPUTE_INR_PER_HOUR = float(_BILLING["compute_inr_per_hour"])
STORAGE_INR_PER_100GB_PER_HOUR = float(_BILLING["storage_inr_per_100gb_hour"])
DEFAULT_STORAGE_GB = float(_BILLING["default_storage_gb"])


def reload_billing() -> dict[str, Any]:
    """Reload billing YAML / env overrides (for tests)."""
    global _BILLING, COMPUTE_BASE_INR_PER_HOUR, GST_RATE, COMPUTE_INR_PER_HOUR
    global STORAGE_INR_PER_100GB_PER_HOUR, DEFAULT_STORAGE_GB
    _BILLING = _load_billing()
    COMPUTE_BASE_INR_PER_HOUR = float(_BILLING["catalogue_inr_per_hour"])
    GST_RATE = float(_BILLING["gst_rate"])
    COMPUTE_INR_PER_HOUR = float(_BILLING["compute_inr_per_hour"])
    STORAGE_INR_PER_100GB_PER_HOUR = float(_BILLING["storage_inr_per_100gb_hour"])
    DEFAULT_STORAGE_GB = float(_BILLING["default_storage_gb"])
    return dict(_BILLING)


def billing_snapshot() -> dict[str, Any]:
    return dict(_BILLING)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_config_hash(config_obj: Any) -> str:
    payload = json.dumps(config_obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def estimate_cost(
    gpu_hours: float,
    storage_gb: float | None = None,
    wall_hours: float | None = None,
    *,
    compute_inr_per_hour: float | None = None,
    storage_inr_per_100gb_hour: float | None = None,
) -> dict[str, float | str | bool | None]:
    """Estimate JarvisLabs compute + storage. Rates come from configs/billing.yaml / env."""
    snap = billing_snapshot()
    rate = float(compute_inr_per_hour if compute_inr_per_hour is not None else snap["compute_inr_per_hour"])
    stor_rate = float(
        storage_inr_per_100gb_hour
        if storage_inr_per_100gb_hour is not None
        else snap["storage_inr_per_100gb_hour"]
    )
    sg = float(storage_gb if storage_gb is not None else snap["default_storage_gb"])
    billed_storage_hours = gpu_hours if wall_hours is None else wall_hours
    compute_inr = gpu_hours * rate
    storage_inr = billed_storage_hours * stor_rate * (sg / 100.0)
    return {
        "gpu_hours": round(gpu_hours, 6),
        "gpu_key": snap["gpu_key"],
        "compute_base_inr_per_hour": float(snap["catalogue_inr_per_hour"]),
        "gst_rate": float(snap["gst_rate"]),
        "gst_included_in_catalogue": bool(snap["gst_included_in_catalogue"]),
        "compute_inr_per_hour": rate,
        "storage_inr_per_100gb_hour": stor_rate,
        "storage_gb": sg,
        "compute_inr": round(compute_inr, 4),
        "storage_inr": round(storage_inr, 4),
        "total_inr": round(compute_inr + storage_inr, 4),
        "billing_mode": "catalogue_gst_inclusive" if snap["gst_included_in_catalogue"] else "catalogue_plus_gst",
        "checked_date": snap.get("checked_date"),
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
    storage_gb: float | None = None,
    cells: list[dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    g = git_state or git_info()
    gpu_hours = gpu_seconds / 3600.0
    wall_hours = wall_seconds / 3600.0
    sg = float(storage_gb if storage_gb is not None else DEFAULT_STORAGE_GB)
    cost = estimate_cost(gpu_hours=gpu_hours, storage_gb=sg, wall_hours=wall_hours if device == "cuda" else 0.0)
    gpu_name = None
    if device == "cuda" and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
    manifest: dict[str, Any] = {
        "schema_version": "1.1.1",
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
        "estimated_rupees": round(float(cost["compute_inr"]), 4),
        "estimated_total_rupees": round(float(cost["total_inr"]), 4),
        "cost_breakdown": cost,
        "billing": billing_snapshot(),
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
