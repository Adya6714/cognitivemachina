#!/usr/bin/env python3
"""Mac-side JarvisLabs orchestrator for CM2 (Qwen3-0.6B→1.7B).

Reuses hardened C0+C1 recovery, billing clock, resume-ID transition, and
transfer/verify no-auto-pause rules **without modifying** the C0+C1 launcher.

Default: plan/dry-run. Pass `--execute --live` only after PI approval.
Does NOT auto-start after C1. Ceiling ₹500 all-inclusive.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xscale.cm2_preflight import build_report  # noqa: E402
from xscale.manifest import git_info  # noqa: E402
from xscale.ops_ledger import (  # noqa: E402
    default_ledger_path,
    ensure_deadline,
    load_ledger,
    remaining_budget_inr,
    save_ledger,
    would_exceed,
)
from xscale.orch_recovery import (  # noqa: E402
    FAILURE_BOOTSTRAP,
    FAILURE_COMPUTE,
    OrchestrationError,
)


def _load_c0c1():
    spec = importlib.util.spec_from_file_location(
        "jl_c0_c1_orchestrate", ROOT / "scripts" / "jl_c0_c1_orchestrate.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_ops_config(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid ops config: {path}")
    return cfg


def cmd_plan(cfg: dict[str, Any], ledger: dict[str, Any]) -> int:
    rep = build_report()
    storage = float(
        (cfg.get("ops") or {}).get("actual_storage_gb")
        or (cfg.get("ops") or {}).get("planned_storage_gb")
        or 100
    )
    # Recompute all-in at actual storage
    from xscale.cm2_preflight import all_inclusive_cost

    hours = float(cfg["phases"]["CM2"]["estimated_gpu_hours"])
    oh = float((cfg.get("ops") or {}).get("ops_overhead_hours", 0.25))
    cost = all_inclusive_cost(hours, oh, storage, float(cfg["ops"]["combined_budget_ceiling_inr"]))
    rem = remaining_budget_inr(ledger) if (ledger.get("spent") or {}).get("gpu_seconds") else cost["ceiling_inr"]
    out = {
        "phase": "CM2",
        "preflight": rep,
        "ops_cost": cost,
        "ledger_spent": ledger.get("spent"),
        "remaining_conservative_inr": rem,
        "do_not_auto_start_after_c1": True,
    }
    print(json.dumps(out, indent=2))
    cons = cost["costs"]["conservative_planning"]["total_inr"]
    print(
        f"\nCM2 ALL-INCLUSIVE conservative Rs {cons:.2f} vs ceiling Rs {cost['ceiling_inr']:.2f}: "
        f"{'OK' if cost['within_ceiling'] else 'OVER'}"
    )
    print("Catalogue ex-GST:", cost["costs"]["catalogue_ex_gst"]["total_inr"])
    print("Catalogue +GST:", cost["costs"]["catalogue_plus_gst"]["total_inr"])
    print("Model download approx GB:", rep["disk_vram"]["model_download_gb_approx"])
    print("NOTE: Does NOT auto-start after C1. Prefer --bundle deploy.")
    return 0 if cost["within_ceiling"] and rep["design_ok"] else 1


def cmd_execute(cfg: dict[str, Any], ledger: dict[str, Any], ledger_path: Path, *, dry_run: bool, use_bundle: bool) -> int:
    c0c1 = _load_c0c1()
    handle = c0c1.handle_orchestration_failure
    BillingClock = c0c1.BillingClock
    resume_and_bind = c0c1.resume_and_bind
    safe_pause = c0c1.safe_pause
    ssh_run = c0c1.ssh_run
    push_git_bundle = c0c1.push_git_bundle
    pull_and_verify = c0c1.pull_and_verify
    collect_diagnostics = c0c1.collect_diagnostics
    remote_bootstrap_script = c0c1.remote_bootstrap_script
    project_env_checks = c0c1.project_env_checks

    # Preflight (CPU)
    rep = build_report()
    if not rep["design_ok"]:
        print("ERROR: CM2 design preflight failed:", rep["design_errors"])
        return 2
    if not rep["disk_vram"]["a100_40gb_fits_bf16"]:
        print("ERROR: VRAM preflight failed for A100 40GB bf16 estimate")
        return 2

    errs = project_env_checks({**cfg, "git_branch": cfg.get("git_branch", "prep/v1.1")})
    # CM project check uses cognitivemachina markers — OK
    mid = (cfg.get("instance") or {}).get("machine_id")
    if mid is None and not dry_run:
        errs.append("instance.machine_id required for --live")
    if errs and not dry_run:
        for e in errs:
            print(f"ERROR: {e}")
        return 2
    for e in errs:
        print(f"WARN/DRY: {e}")

    g = git_info(ROOT)
    commit = cfg.get("required_commit") or g["git_commit"]
    ops = cfg.get("ops") or {}
    work = json.loads(json.dumps(ledger))
    work["git_commit"] = commit
    work["phase"] = "CM2"
    work["budget_ceiling_inr"] = float(ops.get("combined_budget_ceiling_inr", 500.0))
    work["planning_compute_inr_per_hour"] = float(ops.get("planning_compute_inr_per_hour", 99.40))
    work["storage_gb"] = float(ops.get("actual_storage_gb") or ops.get("planned_storage_gb") or 100)
    persist = ledger_path if not dry_run else None
    prior_deadline = work.get("deadline_utc")
    if not dry_run:
        ensure_deadline(work, max_wall_hours=float(ops.get("max_wall_hours", 6.0)))
        if prior_deadline:
            from xscale.ops_ledger import append_event

            append_event(work, "deadline_preserved_on_resume", deadline_utc=prior_deadline)
        save_ledger(work, ledger_path)
    else:
        print("[dry-run] skipping deadline/ledger persistence")

    # Projection: science hours + overhead (planning only); ledger uses actual elapsed
    rem_s = (float(cfg["phases"]["CM2"]["estimated_gpu_hours"]) + float(ops.get("ops_overhead_hours", 0.25))) * 3600.0
    proj = would_exceed(work, projected_gpu_seconds=rem_s)
    if proj["would_exceed_budget"] or proj["would_exceed_deadline"]:
        collect_diagnostics(work, persist, "CM2_PRECHECK_EXCEED", proj)
        print("ERROR: CM2 all-inclusive remaining work exceeds budget/deadline")
        return 3

    if mid is None:
        print("[dry-run] no machine_id; plan-only path complete")
        return 0

    old_id = int(mid)
    gpu = str((cfg.get("instance") or {}).get("gpu_sku") or "A100")
    live_id = old_id
    gpu_running = False
    clock = BillingClock()
    remote_repo = str(cfg["remote"]["repo_root"])
    run_id = cfg["phases"]["CM2"]["run_id"]
    camp = cfg["phases"]["CM2"]["config"]
    option = cfg["phases"]["CM2"]["option"]
    dtype = cfg["phases"]["CM2"].get("dtype", "bfloat16")

    # Adapt bootstrap: isolated CM2 root; disable heavy predownload by default
    bootstrap_cfg = {
        "remote": {
            **cfg["remote"],
            "predownload_models_on_bootstrap": cfg["remote"].get("predownload_models_on_bootstrap", False),
            "predownload_models": cfg["remote"].get("predownload_models") or [],
        }
    }

    phase_cmd = f"""set -euo pipefail
cd {remote_repo!r}
git checkout {commit!r}
export PATH="$HOME/.local/bin:$PATH"
# Tokenizer gate before any cell
uv run python - <<'PY'
from xscale.common import verify_tokenizers_identical
print(verify_tokenizers_identical("qwen3-0.6b", "qwen3-1.7b"))
PY
uv run python -m xscale.run_campaign {camp} --option {option} --device cuda --dtype {dtype} --run_id {run_id}
uv run python scripts/verify_run.py --generate runs/{run_id}
"""

    try:
        live_id, inst = resume_and_bind(cfg, work, persist, old_id=old_id, gpu=gpu, dry_run=dry_run)
        gpu_running = not dry_run
        if gpu_running:
            clock.start()
            work["gpu_session_open"] = True
            if persist:
                save_ledger(work, persist)
        if inst.get("storage_gb") is not None:
            work["storage_gb"] = float(inst["storage_gb"])
            if persist:
                save_ledger(work, persist)
            # Re-check ceiling with actual storage
            from xscale.cm2_preflight import all_inclusive_cost

            cost = all_inclusive_cost(
                float(cfg["phases"]["CM2"]["estimated_gpu_hours"]),
                float(ops.get("ops_overhead_hours", 0.25)),
                float(work["storage_gb"]),
                float(work["budget_ceiling_inr"]),
            )
            # Also account prior spend
            if remaining_budget_inr(work) < 0 or not cost["within_ceiling"]:
                # tighter: if already spent + projected science would exceed
                proj2 = would_exceed(work, projected_gpu_seconds=rem_s)
                if proj2["would_exceed_budget"]:
                    collect_diagnostics(work, persist, "CM2_STORAGE_EXCEED", {"cost": cost, "proj": proj2})
                    clock.flush(work, persist, reason="storage_exceed")
                    if gpu_running:
                        safe_pause(live_id, dry_run=False, ledger=work, ledger_path=persist)
                    return 3

        try:
            if use_bundle and not dry_run:
                push_git_bundle(live_id, dry_run=False)
            ssh_run(live_id, remote_bootstrap_script(bootstrap_cfg, commit, use_bundle=use_bundle), dry_run=dry_run)
            clock.flush(work, persist, reason="cm2_bootstrap_ok")
        except Exception as exc:
            return handle(
                OrchestrationError(
                    FAILURE_BOOTSTRAP, f"CM2 bootstrap failed: {exc}",
                    machine_id=live_id, remote_repo=remote_repo, detail={"error": repr(exc)},
                ),
                ledger=work, ledger_path=persist, machine_id=live_id,
                gpu_running=gpu_running, clock=clock, dry_run=dry_run,
            )

        try:
            try:
                ssh_run(live_id, phase_cmd, dry_run=dry_run)
            except Exception as exc:
                raise OrchestrationError(
                    FAILURE_COMPUTE,
                    f"CM2 remote compute failed: {exc}",
                    phase="CM2",
                    run_id=run_id,
                    machine_id=live_id,
                    remote_repo=remote_repo,
                    detail={"error": repr(exc)},
                ) from exc
            clock.flush(work, persist, reason="cm2_compute_done")
            pull_and_verify(cfg, live_id, run_id, dry_run=dry_run, phase="CM2")
            clock.flush(work, persist, reason="cm2_pull_verify_ok")
        except OrchestrationError as exc:
            return handle(
                exc, ledger=work, ledger_path=persist, machine_id=live_id,
                gpu_running=gpu_running, clock=clock, dry_run=dry_run,
            )

        if not dry_run:
            work["cm2_status"] = "COMPLETE"
            if persist:
                save_ledger(work, persist)

        if ops.get("pause_instance_after_verified_pull", True):
            clock.flush(work, persist, reason="cm2_pre_pause")
            safe_pause(live_id, dry_run=dry_run, ledger=work, ledger_path=persist, verify=not dry_run)
            work["gpu_session_open"] = False
            if persist:
                save_ledger(work, persist)

        print("STOP: CM2 orchestration complete. No further phases auto-started.")
        return 0
    except OrchestrationError as exc:
        return handle(
            exc, ledger=work, ledger_path=persist, machine_id=live_id,
            gpu_running=gpu_running, clock=clock, dry_run=dry_run,
        )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Mac-side JarvisLabs orchestrator for CM2")
    p.add_argument("--config", default=str(ROOT / "configs" / "jl_cm2.yaml"))
    p.add_argument("--plan", action="store_true")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--live", action="store_true")
    p.add_argument("--bundle", action="store_true")
    p.add_argument("--machine-id", type=int, default=None)
    p.add_argument("--gpu", default=None)
    p.add_argument("--storage-gb", type=float, default=None)
    args = p.parse_args(argv)

    cfg = load_ops_config(Path(args.config))
    if args.machine_id is not None:
        cfg.setdefault("instance", {})["machine_id"] = args.machine_id
    if args.gpu is not None:
        cfg.setdefault("instance", {})["gpu_sku"] = args.gpu
    if args.storage_gb is not None:
        cfg.setdefault("ops", {})["actual_storage_gb"] = args.storage_gb

    ledger_dir = Path(cfg.get("ops", {}).get("ledger_dir", "runs/_ops/cm2"))
    if not ledger_dir.is_absolute():
        ledger_dir = ROOT / ledger_dir
    ledger_path = default_ledger_path(ledger_dir)
    ledger = load_ledger(ledger_path)

    if args.plan or not args.execute:
        if not args.execute:
            print("Mode: plan/dry (pass --execute [--live] for orchestration)")
        return cmd_plan(cfg, ledger)

    dry_run = not args.live
    if dry_run:
        print("Mode: execute dry-run (no jl, no ledger writes). Pass --live for real ops.")
    return cmd_execute(cfg, ledger, ledger_path, dry_run=dry_run, use_bundle=args.bundle)


if __name__ == "__main__":
    raise SystemExit(main())
