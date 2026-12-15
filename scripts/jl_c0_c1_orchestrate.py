#!/usr/bin/env python3
"""Mac-side JarvisLabs orchestrator for Cognitive Machina C0+C1.

PAUSED.json stops research cells; this tool issues `jl pause` after verified local
preservation to stop GPU billing.

Default mode is dry-run (no jl resume / no remote execution). Pass --execute to
perform real orchestration (still refused if scientific freeze / instance binding
is incomplete).

Does NOT auto-start CM2.
Does NOT modify CR virtualenvs.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xscale.manifest import git_info  # noqa: E402
from xscale.ops_ledger import (  # noqa: E402
    add_usage,
    append_event,
    default_ledger_path,
    dual_cost_table,
    ensure_deadline,
    load_ledger,
    remaining_budget_inr,
    save_ledger,
    utc_now_iso,
    would_exceed,
)


def load_ops_config(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid ops config: {path}")
    return cfg


def run_cmd(
    cmd: list[str],
    *,
    check: bool = True,
    capture: bool = True,
    dry_run: bool = False,
) -> subprocess.CompletedProcess[str]:
    printable = " ".join(shlex.quote(c) for c in cmd)
    if dry_run:
        print(f"[dry-run] {printable}")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    print(f"[exec] {printable}")
    return subprocess.run(cmd, check=check, text=True, capture_output=capture)


def jl_list_json() -> list[dict[str, Any]]:
    cp = subprocess.run(["jl", "list", "--json"], check=True, text=True, capture_output=True)
    return json.loads(cp.stdout)


def find_instance(machine_id: int, instances: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    rows = instances if instances is not None else jl_list_json()
    for row in rows:
        if int(row["machine_id"]) == int(machine_id):
            return row
    raise KeyError(f"Instance {machine_id} not found in `jl list`")


def validate_instance_binding(cfg: dict[str, Any], ledger: dict[str, Any], inst: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    icfg = cfg.get("instance") or {}
    mid = int(inst["machine_id"])
    name = str(inst.get("name") or "")
    refuse = set(icfg.get("refuse_cr_names") or [])
    if name in refuse and not icfg.get("allow_reuse_cr_instance", False):
        errs.append(
            f"Instance {mid} name={name!r} is a CR instance. "
            "Set instance.allow_reuse_cr_instance=true explicitly OR use a dedicated cm-* instance. "
            "Never modify the CR virtualenv; use remote.repo_root isolation."
        )
    expected = (ledger.get("instance") or {}).get("machine_id")
    if icfg.get("refuse_if_instance_id_changed", True) and expected is not None and int(expected) != mid:
        errs.append(
            f"Instance ID changed: ledger expects {expected}, got {mid}. "
            "Refuse to continue with silent ID swap."
        )
    want_gpu = str(icfg.get("gpu_sku") or "").upper()
    got_gpu = str(inst.get("gpu_type") or "").upper()
    # A100 catalogue is 40GB; jl reports "A100"
    if want_gpu and got_gpu and want_gpu not in got_gpu and got_gpu not in want_gpu:
        # Allow resume-with-swap: warn only if not matching after resume plan
        errs.append(f"GPU SKU mismatch: config wants {want_gpu}, instance has {got_gpu}")
    return errs


def project_env_checks(cfg: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    g = git_info(ROOT)
    if g["git_branch"] != cfg.get("git_branch", "prep/v1.1"):
        errs.append(f"Local branch {g['git_branch']} != required {cfg.get('git_branch')}")
    req = cfg.get("required_commit")
    if req and g["git_commit"] != req:
        errs.append(f"Local commit {g['git_commit']} != required_commit {req}")
    if g["dirty"]:
        errs.append("Local git tree is dirty; refuse --execute until clean")
    # Ensure we are in cognitivemachina, not a CR checkout
    if (ROOT / "xscale" / "run_campaign.py").exists() is False:
        errs.append("Not a Cognitive Machina checkout (missing xscale/run_campaign.py)")
    return errs


def estimate_deployment(cfg: dict[str, Any], storage_gb: float) -> dict[str, Any]:
    c0_h = float(cfg["phases"]["C0"]["estimated_gpu_hours"])
    c1_h = float(cfg["phases"]["C1"]["estimated_gpu_hours"])
    # provisioning / collection overhead (resume, sync, pull, pause) — advisory buffer only
    overhead_h = float((cfg.get("ops") or {}).get("ops_overhead_hours", 0.15))
    science_h = c0_h + c1_h
    total_h = science_h + overhead_h
    ops = cfg.get("ops") or {}
    rate_kwargs = dict(
        catalogue_rate=float(ops.get("catalogue_compute_inr_per_hour", 84.24)),
        planning_rate=float(ops.get("planning_compute_inr_per_hour", 99.40)),
        gst_rate=float(ops.get("gst_rate", 0.18)),
        storage_per_gb=float(ops.get("storage_inr_per_gb_per_hour", 0.0130)),
    )
    science_costs = dual_cost_table(science_h, storage_gb, storage_hours=science_h, **rate_kwargs)
    with_ops = dual_cost_table(total_h, storage_gb, storage_hours=total_h, **rate_kwargs)
    ceiling = float(ops.get("combined_budget_ceiling_inr", 320.0))
    return {
        "gpu_hours_science": science_h,
        "gpu_hours_with_ops": total_h,
        "breakdown_hours": {"C0": c0_h, "C1": c1_h, "ops_overhead": overhead_h},
        "costs_science_only": science_costs,
        "costs_with_ops_overhead": with_ops,
        # Back-compat key used by older printers/tests: science-only for ceiling
        "costs": science_costs,
        "ceiling_inr": ceiling,
        "science_within_ceiling": science_costs["conservative_planning"]["total_inr"] <= ceiling,
        "with_ops_within_ceiling": with_ops["conservative_planning"]["total_inr"] <= ceiling,
    }


def remote_bootstrap_script(cfg: dict[str, Any], commit: str) -> str:
    remote = cfg["remote"]
    root = remote["repo_root"]
    models = remote.get("predownload_models") or []
    models_py = ", ".join(repr(m) for m in models)
    return f"""set -euo pipefail
REPO={shlex.quote(root)}
mkdir -p "$REPO"
if [ ! -d "$REPO/.git" ]; then
  git clone https://github.com/Adya6714/cognitivemachina.git "$REPO"
fi
cd "$REPO"
git fetch --all --tags
git checkout {shlex.quote(commit)}
git rev-parse HEAD
git status --short
# Isolated uv environment — do not touch CR .venv
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv sync --frozen --group dev
python - <<'PY'
from xscale.common import load, tokenizer, make_sequences
for m in [{models_py}]:
    tokenizer(m)
    load(m, device="cpu")
tok = tokenizer("410m")
make_sequences("pile", 8, 128, "fit", seed=0, tok=tok)
make_sequences("wiki", 4, 128, "eval", seed=100, tok=tok)
print("Predownload OK")
PY
df -h "$REPO" || true
df -h /home || true
df -h /tmp || true
"""


def build_remote_phase_cmd(cfg: dict[str, Any], phase: str, commit: str) -> str:
    remote = cfg["remote"]["repo_root"]
    p = cfg["phases"][phase]
    run_id = p["run_id"]
    config = p["config"]
    if phase == "C0":
        return f"""set -euo pipefail
cd {shlex.quote(remote)}
git checkout {shlex.quote(commit)}
git status --short
export PATH="$HOME/.local/bin:$PATH"
uv run python -m xscale.run_campaign {shlex.quote(config)} --device cuda --dtype float32 --run_id {shlex.quote(run_id)}
test -f runs/{run_id}/parity_report.json || test -f runs/{run_id}/manifest.json
uv run python scripts/verify_run.py --generate runs/{run_id}
"""
    return f"""set -euo pipefail
cd {shlex.quote(remote)}
git checkout {shlex.quote(commit)}
# Refuse C1 unless C0 PASS artifact exists locally on instance
python - <<'PY'
import json,sys
from pathlib import Path
p=Path("runs/{cfg['phases']['C0']['run_id']}")
# Prefer parity_report if present
cands=[p/"parity_report.json", p/"manifest.json"]
ok=False
for c in cands:
    if c.exists():
        d=json.loads(c.read_text())
        if d.get("status")=="PASS" or d.get("passed") is True:
            ok=True
            break
        if "parity" in str(c):
            ok = d.get("status")=="PASS"
if not ok:
    # also accept ops marker
    marker=Path("runs/_ops/c0_c1/C0_PASS")
    if not marker.exists():
        raise SystemExit("REFUSE C1: C0 parity PASS not found on instance")
print("C0 PASS gate OK")
PY
export PATH="$HOME/.local/bin:$PATH"
uv run python -m xscale.run_campaign {shlex.quote(config)} --device cuda --dtype float32 --run_id {shlex.quote(run_id)}
uv run python scripts/verify_run.py --generate runs/{run_id}
"""


def ssh_run(machine_id: int, script: str, *, dry_run: bool) -> None:
    # jl ssh does not take a remote command reliably across versions; use printed SSH.
    if dry_run:
        print("[dry-run] would SSH to instance and run remote script:")
        print(script)
        return
    cp = subprocess.run(
        ["jl", "ssh", str(machine_id), "--print-command", "--json"],
        check=True,
        text=True,
        capture_output=True,
    )
    info = json.loads(cp.stdout)
    # Expected keys vary; fall back to parsing print-command text
    ssh_cmd = info.get("ssh_command") or info.get("command")
    if not ssh_cmd:
        cp2 = subprocess.run(
            ["jl", "ssh", str(machine_id), "--print-command"],
            check=True,
            text=True,
            capture_output=True,
        )
        ssh_cmd = cp2.stdout.strip()
    # Wrap script via bash -s
    full = f"{ssh_cmd} bash -s"
    print(f"[exec-ssh] {full}")
    subprocess.run(full, shell=True, input=script, text=True, check=True)


def pull_and_verify(cfg: dict[str, Any], machine_id: int, run_id: str, *, dry_run: bool) -> None:
    remote_repo = cfg["remote"]["repo_root"]
    if dry_run:
        print(f"[dry-run] would pull runs/{run_id} from instance {machine_id} and verify SHA256")
        return
    # Obtain SSH target
    cp = subprocess.run(
        ["jl", "ssh", str(machine_id), "--print-command"],
        check=True,
        text=True,
        capture_output=True,
    )
    ssh_cmd = cp.stdout.strip()
    # Expect: ssh -p PORT user@host
    parts = shlex.split(ssh_cmd)
    if "ssh" not in parts[0]:
        raise RuntimeError(f"Unexpected ssh command: {ssh_cmd}")
    # Reuse pull_runs with parsed host
    # Format often: ssh -p 123 user@host
    port = "22"
    target = None
    if "-p" in parts:
        i = parts.index("-p")
        port = parts[i + 1]
    for p in parts:
        if "@" in p:
            target = p
    if not target:
        raise RuntimeError(f"Could not parse SSH target from: {ssh_cmd}")
    env = os.environ.copy()
    env["SSH_PORT"] = port
    subprocess.run(
        ["bash", str(ROOT / "scripts" / "pull_runs.sh"), target, run_id, remote_repo, "runs"],
        check=True,
        cwd=str(ROOT),
        env=env,
    )


def collect_diagnostics(ledger: dict[str, Any], ledger_path: Path, reason: str, detail: dict[str, Any]) -> Path:
    diag_dir = ledger_path.parent / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    path = diag_dir / f"diag_{utc_now_iso().replace(':', '')}.json"
    payload = {"reason": reason, "time_utc": utc_now_iso(), "ledger_snapshot": ledger, "detail": detail}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    append_event(ledger, "diagnostics", path=str(path), reason=reason)
    save_ledger(ledger, ledger_path)
    print(f"[diag] wrote {path}")
    return path


def cmd_plan(cfg: dict[str, Any], ledger: dict[str, Any]) -> int:
    storage = float(
        (cfg.get("ops") or {}).get("actual_storage_gb")
        or (cfg.get("ops") or {}).get("planned_storage_gb")
        or 100
    )
    est = estimate_deployment(cfg, storage)
    print(
        json.dumps(
            {
                "estimate": est,
                "ledger_spent": ledger.get("spent"),
                "remaining_conservative_inr": remaining_budget_inr(ledger),
            },
            indent=2,
        )
    )
    ceiling = est["ceiling_inr"]
    sci = est["costs_science_only"]["conservative_planning"]["total_inr"]
    ops_t = est["costs_with_ops_overhead"]["conservative_planning"]["total_inr"]
    print(
        f"\nScience-only (C0+C1) conservative Rs {sci:.2f} vs ceiling Rs {ceiling:.2f}: "
        f"{'OK' if est['science_within_ceiling'] else 'OVER'}"
    )
    print(
        f"With ops overhead conservative Rs {ops_t:.2f}: "
        f"{'OK' if est['with_ops_within_ceiling'] else 'OVER (trim overhead / storage; science may still be OK)'}"
    )
    print("Catalogue ex-GST (science):", est["costs_science_only"]["catalogue_ex_gst"]["total_inr"])
    print("Catalogue +GST (science):", est["costs_science_only"]["catalogue_plus_gst"]["total_inr"])
    print("Catalogue ex-GST (with ops):", est["costs_with_ops_overhead"]["catalogue_ex_gst"]["total_inr"])
    print("Catalogue +GST (with ops):", est["costs_with_ops_overhead"]["catalogue_plus_gst"]["total_inr"])
    print("NOTE: Do not assume CR 350GB disk is free; prefer dedicated CM volume or isolated /tmp path.")
    print("NOTE: Launcher will NOT auto-start CM2.")
    return 0 if est["science_within_ceiling"] else 1


def cmd_execute(cfg: dict[str, Any], ledger: dict[str, Any], ledger_path: Path, *, dry_run: bool) -> int:
    errs = project_env_checks(cfg)
    icfg = cfg.get("instance") or {}
    mid = icfg.get("machine_id")
    if mid is None:
        errs.append("instance.machine_id is required for execute (explicit ID)")
    if errs and not dry_run:
        for e in errs:
            print(f"ERROR: {e}")
        return 2
    for e in errs:
        print(f"WARN/DRY: {e}")

    g = git_info(ROOT)
    commit = cfg.get("required_commit") or g["git_commit"]
    ledger["git_commit"] = commit
    ops = cfg.get("ops") or {}
    ledger["budget_ceiling_inr"] = float(ops.get("combined_budget_ceiling_inr", 320.0))
    ledger["planning_compute_inr_per_hour"] = float(ops.get("planning_compute_inr_per_hour", 99.40))
    ledger["catalogue_compute_inr_per_hour"] = float(ops.get("catalogue_compute_inr_per_hour", 84.24))
    storage_gb = float(ops.get("actual_storage_gb") or ops.get("planned_storage_gb") or 100)
    ledger["storage_gb"] = storage_gb
    ensure_deadline(ledger, max_wall_hours=float(ops.get("max_wall_hours", 4.0)))
    save_ledger(ledger, ledger_path)

    # Pre-check remaining budget for full remaining work
    rem_h = float(cfg["phases"]["C0"]["estimated_gpu_hours"]) + float(cfg["phases"]["C1"]["estimated_gpu_hours"])
    if ledger.get("c0_status") == "PASS":
        rem_h = float(cfg["phases"]["C1"]["estimated_gpu_hours"])
    proj = would_exceed(ledger, projected_gpu_seconds=rem_h * 3600.0, mode="conservative")
    if proj["would_exceed_budget"] or proj["would_exceed_deadline"]:
        collect_diagnostics(ledger, ledger_path, "PRECHECK_EXCEED", proj)
        print("ERROR: projected remaining work exceeds budget/deadline; refuse launch")
        print(json.dumps(proj, indent=2))
        return 3

    if mid is None:
        print("[dry-run] no machine_id; skipping jl resume")
        return 0

    mid = int(mid)
    gpu = str(icfg.get("gpu_sku") or "A100")

    # Resume with explicit GPU SKU
    if not dry_run:
        inst_before = None
        try:
            rows = jl_list_json()
            inst_before = find_instance(mid, rows)
        except Exception as exc:
            collect_diagnostics(ledger, ledger_path, "LIST_FAILED", {"error": repr(exc)})
            raise
        bind_errs = validate_instance_binding(cfg, ledger, inst_before)
        if bind_errs:
            collect_diagnostics(ledger, ledger_path, "INSTANCE_BIND_REFUSED", {"errors": bind_errs, "instance": inst_before})
            for e in bind_errs:
                print(f"ERROR: {e}")
            return 4
        if inst_before.get("status") == "Paused":
            run_cmd(["jl", "resume", str(mid), "-g", gpu, "-y", "--json"], dry_run=False)
        inst = find_instance(mid)
        # Detect changed identity after resume
        ledger_inst = ledger.get("instance") or {}
        if ledger_inst.get("machine_id") and int(ledger_inst["machine_id"]) != mid:
            collect_diagnostics(ledger, ledger_path, "INSTANCE_ID_CHANGED", {"ledger": ledger_inst, "now": inst})
            print("ERROR: instance ID changed vs ledger")
            return 4
        ledger["instance"] = {
            "machine_id": mid,
            "name": inst.get("name"),
            "gpu_type": inst.get("gpu_type"),
            "storage_gb": inst.get("storage_gb"),
            "region": inst.get("region"),
        }
        # Prefer actual storage from instance for billing
        if inst.get("storage_gb"):
            ledger["storage_gb"] = float(inst["storage_gb"])
        append_event(ledger, "resumed", instance=ledger["instance"])
        save_ledger(ledger, ledger_path)
    else:
        run_cmd(["jl", "resume", str(mid), "-g", gpu, "-y", "--json"], dry_run=True)
        ledger["instance"] = {"machine_id": mid, "gpu_type": gpu, "storage_gb": storage_gb}
        save_ledger(ledger, ledger_path)

    # Bootstrap remote isolated checkout
    try:
        ssh_run(mid, remote_bootstrap_script(cfg, commit), dry_run=dry_run)
    except Exception as exc:
        collect_diagnostics(ledger, ledger_path, "BOOTSTRAP_FAILED", {"error": repr(exc)})
        if not dry_run:
            run_cmd(["jl", "pause", str(mid), "-y"], check=False, dry_run=False)
        raise

    # C0
    if ledger.get("c0_status") != "PASS":
        c0_h = float(cfg["phases"]["C0"]["estimated_gpu_hours"])
        proj = would_exceed(ledger, projected_gpu_seconds=c0_h * 3600.0)
        if proj["would_exceed_budget"] or proj["would_exceed_deadline"]:
            collect_diagnostics(ledger, ledger_path, "C0_EXCEED", proj)
            if not dry_run:
                run_cmd(["jl", "pause", str(mid), "-y"], check=False, dry_run=False)
            return 5
        try:
            ssh_run(mid, build_remote_phase_cmd(cfg, "C0", commit), dry_run=dry_run)
            pull_and_verify(cfg, mid, cfg["phases"]["C0"]["run_id"], dry_run=dry_run)
            if not dry_run:
                # Inspect local parity report
                pr = ROOT / "runs" / cfg["phases"]["C0"]["run_id"] / "parity_report.json"
                status = None
                if pr.exists():
                    status = json.loads(pr.read_text()).get("status")
                ledger["c0_status"] = status or "UNKNOWN"
                add_usage(ledger, gpu_seconds=c0_h * 3600.0)
                append_event(ledger, "c0_finished", status=ledger["c0_status"])
                save_ledger(ledger, ledger_path)
                if ledger["c0_status"] != "PASS":
                    collect_diagnostics(ledger, ledger_path, "C0_NOT_PASS", {"status": ledger["c0_status"]})
                    run_cmd(["jl", "pause", str(mid), "-y"], check=False, dry_run=False)
                    print("REFUSE C1: C0 parity did not PASS")
                    return 6
                (ledger_path.parent / "C0_PASS").write_text(utc_now_iso() + "\n", encoding="utf-8")
            else:
                print("[dry-run] assume C0 would be evaluated after pull")
        except Exception as exc:
            collect_diagnostics(ledger, ledger_path, "C0_FAILED", {"error": repr(exc)})
            if not dry_run:
                run_cmd(["jl", "pause", str(mid), "-y"], check=False, dry_run=False)
            raise
    else:
        print("C0 already PASS in ledger; skipping C0 re-run")

    # C1 gate
    if not ops.get("require_c0_pass_before_c1", True):
        print("WARNING: require_c0_pass_before_c1 disabled")
    elif ledger.get("c0_status") != "PASS" and not dry_run:
        print("REFUSE C1: C0 status is not PASS")
        if not dry_run:
            run_cmd(["jl", "pause", str(mid), "-y"], check=False, dry_run=False)
        return 6

    c1_h = float(cfg["phases"]["C1"]["estimated_gpu_hours"])
    proj = would_exceed(ledger, projected_gpu_seconds=c1_h * 3600.0)
    if proj["would_exceed_budget"] or proj["would_exceed_deadline"]:
        collect_diagnostics(ledger, ledger_path, "C1_EXCEED", proj)
        if not dry_run:
            run_cmd(["jl", "pause", str(mid), "-y"], check=False, dry_run=False)
        print("REFUSE C1 launch: would exceed remaining budget/deadline")
        return 5

    try:
        ssh_run(mid, build_remote_phase_cmd(cfg, "C1", commit), dry_run=dry_run)
        pull_and_verify(cfg, mid, cfg["phases"]["C1"]["run_id"], dry_run=dry_run)
        if not dry_run:
            add_usage(ledger, gpu_seconds=c1_h * 3600.0)
            ledger["c1_status"] = "COMPLETE"
            append_event(ledger, "c1_finished")
            save_ledger(ledger, ledger_path)
    except Exception as exc:
        collect_diagnostics(ledger, ledger_path, "C1_FAILED", {"error": repr(exc)})
        if not dry_run:
            run_cmd(["jl", "pause", str(mid), "-y"], check=False, dry_run=False)
        raise

    # Pause GPU after verified local preservation
    if ops.get("pause_instance_after_verified_pull", True):
        run_cmd(["jl", "pause", str(mid), "-y"], dry_run=dry_run)
        append_event(ledger, "jl_paused_after_verify", machine_id=mid)
        save_ledger(ledger, ledger_path)

    if ops.get("do_not_auto_start_cm2", True):
        print("STOP: C0+C1 orchestration complete. CM2 is NOT started automatically.")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Mac-side JarvisLabs orchestrator for CM C0+C1")
    p.add_argument("--config", default=str(ROOT / "configs" / "jl_c0_c1.yaml"))
    p.add_argument("--plan", action="store_true", help="Print dual-scenario cost plan and exit")
    p.add_argument("--execute", action="store_true", help="Run orchestration (default still dry-run unless --live)")
    p.add_argument("--live", action="store_true", help="Actually call jl resume/pause and SSH (requires --execute)")
    p.add_argument("--machine-id", type=int, default=None, help="Override instance.machine_id")
    p.add_argument("--gpu", default=None, help="Override GPU SKU for jl resume -g")
    p.add_argument("--storage-gb", type=float, default=None, help="Override actual storage_gb for billing")
    args = p.parse_args(argv)

    cfg = load_ops_config(Path(args.config))
    if args.machine_id is not None:
        cfg.setdefault("instance", {})["machine_id"] = args.machine_id
    if args.gpu is not None:
        cfg.setdefault("instance", {})["gpu_sku"] = args.gpu
    if args.storage_gb is not None:
        cfg.setdefault("ops", {})["actual_storage_gb"] = args.storage_gb

    ledger_dir = Path(cfg.get("ops", {}).get("ledger_dir", "runs/_ops/c0_c1"))
    if not ledger_dir.is_absolute():
        ledger_dir = ROOT / ledger_dir
    ledger_path = default_ledger_path(ledger_dir)
    ledger = load_ledger(ledger_path)

    if args.plan or (not args.execute):
        if not args.execute:
            print("Mode: plan/dry (pass --execute [--live] to orchestrate)")
        return cmd_plan(cfg, ledger)

    dry_run = not args.live
    if dry_run:
        print("Mode: execute dry-run (no jl resume/pause). Pass --live for real GPU orchestration.")
    return cmd_execute(cfg, ledger, ledger_path, dry_run=dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
