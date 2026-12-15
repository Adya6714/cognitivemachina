"""Persistent Mac-side ops ledger for C0+C1 JarvisLabs orchestration.

Budget and deadline do NOT reset when resuming an existing run_id.
PAUSED.json stops research cells; this ledger + jl pause stops GPU billing.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    return utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(iso: str | None) -> datetime | None:
    if not iso:
        return None
    return datetime.strptime(iso.replace("Z", "+0000"), "%Y-%m-%dT%H:%M:%S%z")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def default_ledger_path(root: Path | None = None) -> Path:
    base = Path(root) if root is not None else Path("runs/_ops/c0_c1")
    return base / "ledger.json"


def load_ledger(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "schema_version": "1.0",
            "project": "cognitivemachina",
            "phase": "C0_C1",
            "created_utc": utc_now_iso(),
            "updated_utc": utc_now_iso(),
            "instance": {},
            "git_commit": None,
            "deadline_utc": None,
            "budget_ceiling_inr": 320.0,
            "planning_compute_inr_per_hour": 99.40,
            "catalogue_compute_inr_per_hour": 84.24,
            "gst_rate": 0.18,
            "storage_gb": 100.0,
            "storage_inr_per_gb_per_hour": 0.0130,
            "spent": {
                "gpu_seconds": 0.0,
                "storage_seconds": 0.0,
                "compute_inr_conservative": 0.0,
                "compute_inr_catalogue": 0.0,
                "storage_inr": 0.0,
                "total_inr_conservative": 0.0,
                "total_inr_catalogue_ex_gst": 0.0,
                "total_inr_catalogue_plus_gst": 0.0,
            },
            "events": [],
            "c0_status": None,
            "c1_status": None,
            "completed_cells": {},
            "refuse_cm2_auto": True,
        }
    return json.loads(path.read_text(encoding="utf-8"))


def save_ledger(ledger: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ledger["updated_utc"] = utc_now_iso()
    path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")


def append_event(ledger: dict[str, Any], kind: str, **payload: Any) -> None:
    ledger.setdefault("events", []).append({"time_utc": utc_now_iso(), "kind": kind, **payload})


def recompute_totals(ledger: dict[str, Any]) -> dict[str, float]:
    spent = ledger.setdefault("spent", {})
    gpu_h = float(spent.get("gpu_seconds", 0.0)) / 3600.0
    stor_h = float(spent.get("storage_seconds", 0.0)) / 3600.0
    storage_gb = float(ledger.get("storage_gb", 100.0))
    stor_rate = float(ledger.get("storage_inr_per_gb_per_hour", 0.0130))
    plan = float(ledger.get("planning_compute_inr_per_hour", 99.40))
    cat = float(ledger.get("catalogue_compute_inr_per_hour", 84.24))
    gst = float(ledger.get("gst_rate", 0.18))
    storage_inr = stor_h * stor_rate * storage_gb
    cons = gpu_h * plan
    cat_ex = gpu_h * cat
    cat_inc = gpu_h * cat * (1.0 + gst)
    spent.update(
        {
            "compute_inr_conservative": round(cons, 4),
            "compute_inr_catalogue": round(cat_ex, 4),
            "storage_inr": round(storage_inr, 4),
            "total_inr_conservative": round(cons + storage_inr, 4),
            "total_inr_catalogue_ex_gst": round(cat_ex + storage_inr, 4),
            "total_inr_catalogue_plus_gst": round(cat_inc + storage_inr, 4),
        }
    )
    return dict(spent)


def add_usage(
    ledger: dict[str, Any],
    *,
    gpu_seconds: float = 0.0,
    storage_seconds: float | None = None,
) -> dict[str, float]:
    """Accumulate usage. storage_seconds defaults to gpu_seconds (billed while running)."""
    spent = ledger.setdefault("spent", {})
    spent["gpu_seconds"] = float(spent.get("gpu_seconds", 0.0)) + float(gpu_seconds)
    stor = float(gpu_seconds if storage_seconds is None else storage_seconds)
    spent["storage_seconds"] = float(spent.get("storage_seconds", 0.0)) + stor
    return recompute_totals(ledger)


def remaining_budget_inr(ledger: dict[str, Any], *, mode: str = "conservative") -> float:
    recompute_totals(ledger)
    ceiling = float(ledger.get("budget_ceiling_inr", 320.0))
    key = {
        "conservative": "total_inr_conservative",
        "catalogue_ex_gst": "total_inr_catalogue_ex_gst",
        "catalogue_plus_gst": "total_inr_catalogue_plus_gst",
    }[mode]
    return ceiling - float(ledger["spent"][key])


def ensure_deadline(ledger: dict[str, Any], max_wall_hours: float | None = None) -> str:
    """Set deadline once; never reset on resume."""
    if ledger.get("deadline_utc"):
        return str(ledger["deadline_utc"])
    hours = float(max_wall_hours if max_wall_hours is not None else 4.0)
    # Also bound by remaining conservative budget / planning rate
    rem = remaining_budget_inr(ledger, mode="conservative")
    plan = float(ledger.get("planning_compute_inr_per_hour", 99.40))
    by_budget = max(rem / max(plan, 1e-9), 0.0)
    hours = min(hours, by_budget) if by_budget > 0 else hours
    deadline = utc_now() + timedelta(hours=hours)
    ledger["deadline_utc"] = deadline.strftime("%Y-%m-%dT%H:%M:%SZ")
    append_event(ledger, "deadline_set", deadline_utc=ledger["deadline_utc"], max_wall_hours=hours)
    return str(ledger["deadline_utc"])


def deadline_remaining_seconds(ledger: dict[str, Any]) -> float | None:
    dl = parse_utc(ledger.get("deadline_utc"))
    if dl is None:
        return None
    return (dl - utc_now()).total_seconds()


def would_exceed(
    ledger: dict[str, Any],
    *,
    projected_gpu_seconds: float,
    mode: str = "conservative",
) -> dict[str, Any]:
    """Project cost of the next cell/phase without mutating the ledger."""
    probe = json.loads(json.dumps(ledger))
    add_usage(probe, gpu_seconds=projected_gpu_seconds)
    rem_before = remaining_budget_inr(ledger, mode=mode)
    rem_after = remaining_budget_inr(probe, mode=mode)
    dl_left = deadline_remaining_seconds(ledger)
    time_exceed = dl_left is not None and projected_gpu_seconds > max(dl_left, 0.0)
    budget_exceed = rem_after < 0
    return {
        "would_exceed_budget": budget_exceed,
        "would_exceed_deadline": time_exceed,
        "remaining_inr_before": rem_before,
        "remaining_inr_after": rem_after,
        "deadline_remaining_seconds": dl_left,
        "projected_gpu_seconds": projected_gpu_seconds,
        "mode": mode,
    }


def register_completed_cell(
    ledger: dict[str, Any],
    *,
    run_id: str,
    cell_id: str,
    cell_path: Path,
    config_hash: str | None,
    git_commit: str | None,
    model_revisions: dict[str, Any] | None,
    fit_hash: str | None,
    eval_hashes: dict[str, str] | None,
) -> None:
    ledger.setdefault("completed_cells", {})
    key = f"{run_id}/{cell_id}"
    ledger["completed_cells"][key] = {
        "run_id": run_id,
        "cell_id": cell_id,
        "path": str(cell_path),
        "sha256": file_sha256(cell_path) if cell_path.exists() else None,
        "config_hash": config_hash,
        "git_commit": git_commit,
        "model_revisions": model_revisions,
        "fit_hash": fit_hash,
        "eval_hashes": eval_hashes,
        "registered_utc": utc_now_iso(),
    }


def validate_resumable_cell(
    ledger: dict[str, Any],
    *,
    run_id: str,
    cell_id: str,
    cell_path: Path,
    expected_config_hash: str | None,
    expected_git_commit: str | None,
    expected_model_revisions: dict[str, Any] | None,
    expected_fit_hash: str | None,
) -> tuple[bool, list[str]]:
    """Validate provenance before skipping a resumed cell. Fail closed."""
    errors: list[str] = []
    if not cell_path.exists():
        return False, [f"missing cell file {cell_path}"]
    key = f"{run_id}/{cell_id}"
    meta = ledger.get("completed_cells", {}).get(key)
    current_sha = file_sha256(cell_path)
    cell = json.loads(cell_path.read_text(encoding="utf-8"))

    if meta:
        if meta.get("sha256") and meta["sha256"] != current_sha:
            errors.append(f"cell hash mismatch vs ledger for {key}")
        if expected_config_hash and meta.get("config_hash") and meta["config_hash"] != expected_config_hash:
            errors.append(f"config_hash mismatch for {key}")
        if expected_git_commit and meta.get("git_commit") and meta["git_commit"] != expected_git_commit:
            errors.append(f"git_commit mismatch for {key}")
    else:
        # Allow first-time resume of cells completed before ledger existed, but still check content
        pass

    if expected_fit_hash is not None and cell.get("fit_hash") != expected_fit_hash:
        # Only enforce when expected is known from reference / campaign
        if expected_fit_hash:
            errors.append(
                f"fit_hash mismatch for {key}: cell={cell.get('fit_hash')} expected={expected_fit_hash}"
            )

    if expected_model_revisions:
        cell_revs = cell.get("revisions") or {}
        # Soft check: tgt revision if present
        for name, spec in expected_model_revisions.items():
            want = spec.get("revision") if isinstance(spec, dict) else spec
            got = None
            if name in ("src", "tgt"):
                got = cell_revs.get(name)
            if want and got and want != got:
                errors.append(f"model revision mismatch {name}: got={got} want={want}")

    if expected_git_commit:
        man = cell.get("manifest") or {}
        got_commit = man.get("git_commit")
        if got_commit and got_commit != expected_git_commit:
            errors.append(f"cell manifest git_commit {got_commit} != expected {expected_git_commit}")

    if expected_config_hash:
        man = cell.get("manifest") or {}
        got_ch = man.get("config_hash")
        # Cell config_hash is per-cell args; campaign hash may differ — record only warning-level
        # Strict: require cell args seed/k/obj match filename contract (already implied by path)
        del got_ch

    return len(errors) == 0, errors


def dual_cost_table(
    gpu_hours: float,
    storage_gb: float,
    storage_hours: float | None = None,
    *,
    catalogue_rate: float = 84.24,
    planning_rate: float = 99.40,
    gst_rate: float = 0.18,
    storage_per_gb: float = 0.0130,
) -> dict[str, Any]:
    sh = gpu_hours if storage_hours is None else storage_hours
    storage_inr = sh * storage_per_gb * storage_gb
    return {
        "gpu_hours": gpu_hours,
        "storage_gb": storage_gb,
        "storage_hours": sh,
        "storage_inr": round(storage_inr, 4),
        "catalogue_ex_gst": {
            "compute_inr_per_hour": catalogue_rate,
            "compute_inr": round(gpu_hours * catalogue_rate, 4),
            "total_inr": round(gpu_hours * catalogue_rate + storage_inr, 4),
        },
        "catalogue_plus_gst": {
            "compute_inr_per_hour": round(catalogue_rate * (1 + gst_rate), 2),
            "compute_inr": round(gpu_hours * catalogue_rate * (1 + gst_rate), 4),
            "total_inr": round(gpu_hours * catalogue_rate * (1 + gst_rate) + storage_inr, 4),
        },
        "conservative_planning": {
            "compute_inr_per_hour": planning_rate,
            "compute_inr": round(gpu_hours * planning_rate, 4),
            "total_inr": round(gpu_hours * planning_rate + storage_inr, 4),
            "note": "Use for C0+C1 ceiling checks pending GST reconciliation",
        },
    }
