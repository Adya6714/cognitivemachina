#!/usr/bin/env python3
"""Mac-side JarvisLabs orchestrator for Cognitive Machina C0+C1.

PAUSED.json stops research cells; this tool issues `jl pause` after verified local
preservation to stop GPU billing.

JarvisLabs may allocate a **new machine_id on resume**. Always parse `jl resume --json`,
poll until the resolved instance is ready, validate continuity (name/storage/region/GPU),
and bind the new ID atomically in the ledger before SSH/pull/pause.

Default is dry-run: never mutates the live ledger, never sets a live deadline, never
calls jl resume/pause. Pass `--execute --live` for real orchestration.

Does NOT auto-start CM2. Does NOT modify CR virtualenvs or model caches.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xscale.jl_instance import (  # noqa: E402
    extract_machine_id,
    identity_fingerprint,
    parse_resume_json,
    resolve_post_resume,
    wait_until_paused,
)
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
from xscale.orch_recovery import (  # noqa: E402
    FAILURE_BOOTSTRAP,
    FAILURE_COMPUTE,
    FAILURE_MISSING_OUTPUTS,
    FAILURE_PARITY,
    FAILURE_TRANSFER,
    FAILURE_VERIFICATION,
    OrchestrationError,
    format_billing_alert,
    is_ephemeral_remote_root,
    manual_recovery_commands,
    should_auto_pause,
)

# Injectable hooks for unit tests (no real jl / SSH)
_JL_LIST: Callable[[], list[dict[str, Any]]] | None = None
_JL_RUN: Callable[..., subprocess.CompletedProcess[str]] | None = None
_SLEEP: Callable[[float], None] | None = None
_TIME: Callable[[], float] | None = None


def _now() -> float:
    return _TIME() if _TIME is not None else time.time()


class BillingClock:
    """Accumulate *actual* wall-clock GPU session time into the ledger.

    Does not substitute estimated phase durations. Failed attempts and overhead
    between resume and pause are included when flushed.
    """

    def __init__(self) -> None:
        self.started_at: float | None = None
        self.last_flush_at: float | None = None
        self.total_flushed_s: float = 0.0

    def start(self) -> None:
        now = _now()
        self.started_at = now
        self.last_flush_at = now

    def flush(
        self,
        ledger: dict[str, Any],
        ledger_path: Path | None,
        *,
        reason: str,
    ) -> float:
        if self.last_flush_at is None:
            return 0.0
        now = _now()
        delta = max(0.0, now - self.last_flush_at)
        self.last_flush_at = now
        if delta <= 0.0:
            return 0.0
        add_usage(ledger, gpu_seconds=delta)
        self.total_flushed_s += delta
        ledger["billing_session"] = {
            "started_at_epoch": self.started_at,
            "last_flush_epoch": now,
            "total_flushed_seconds": self.total_flushed_s,
            "last_flush_reason": reason,
            "note": "actual elapsed wall time while GPU session open; not phase estimates",
        }
        append_event(
            ledger,
            "billing_flush",
            reason=reason,
            delta_seconds=round(delta, 3),
            total_flushed_seconds=round(self.total_flushed_s, 3),
        )
        if ledger_path is not None:
            save_ledger(ledger, ledger_path)
        return delta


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
        return subprocess.CompletedProcess(cmd, 0, stdout="{}", stderr="")
    print(f"[exec] {printable}")
    if _JL_RUN is not None:
        return _JL_RUN(cmd, check=check, capture=capture)
    return subprocess.run(cmd, check=check, text=True, capture_output=capture)


def jl_list_json() -> list[dict[str, Any]]:
    if _JL_LIST is not None:
        return _JL_LIST()
    cp = subprocess.run(["jl", "list", "--json"], check=True, text=True, capture_output=True)
    return json.loads(cp.stdout)


def find_instance(machine_id: int, instances: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    rows = instances if instances is not None else jl_list_json()
    for row in rows:
        if int(row["machine_id"]) == int(machine_id):
            return row
    raise KeyError(f"Instance {machine_id} not found in `jl list`")


def validate_pre_resume_binding(cfg: dict[str, Any], ledger: dict[str, Any], inst: dict[str, Any]) -> list[str]:
    """Validate before resume. ID continuity across resume is handled separately."""
    errs: list[str] = []
    icfg = cfg.get("instance") or {}
    mid = int(inst["machine_id"])
    name = str(inst.get("name") or "")
    refuse = set(icfg.get("refuse_cr_names") or [])
    if name in refuse and not icfg.get("allow_reuse_cr_instance", False):
        errs.append(
            f"Instance {mid} name={name!r} is a CR-named instance. "
            "Set instance.allow_reuse_cr_instance=true explicitly for isolated-path reuse only. "
            "Never modify the CR virtualenv or model caches."
        )
    # Ledger may already hold a previous (possibly different) ID from an earlier resume chain
    bound = (ledger.get("instance") or {}).get("machine_id")
    lineage = list((ledger.get("instance") or {}).get("id_lineage") or [])
    if bound is not None and int(bound) != mid and mid not in {int(x) for x in lineage}:
        # Allow starting from the currently paused ID if ledger lineage includes it OR name matches
        led_name = (ledger.get("instance") or {}).get("name")
        if led_name and led_name == name:
            pass  # same logical instance paused under old id bookkeeping
        elif icfg.get("refuse_unrelated_instance", True):
            errs.append(
                f"Paused instance {mid} is not in ledger lineage {lineage}+[{bound}] "
                f"and name {name!r} != ledger name {led_name!r}"
            )
    want_gpu = str(icfg.get("gpu_sku") or "").upper()
    got_gpu = str(inst.get("gpu_type") or "").upper()
    # Pre-resume GPU may be A30 while we resume -g A100; that is intentional swap
    if icfg.get("require_gpu_match_before_resume") and want_gpu and got_gpu:
        if want_gpu not in got_gpu and got_gpu not in want_gpu:
            errs.append(f"GPU SKU mismatch before resume: config wants {want_gpu}, instance has {got_gpu}")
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
        errs.append("Local git tree is dirty; refuse --execute --live until clean")
    if (ROOT / "xscale" / "run_campaign.py").exists() is False:
        errs.append("Not a Cognitive Machina checkout (missing xscale/run_campaign.py)")
    return errs


def estimate_deployment(cfg: dict[str, Any], storage_gb: float) -> dict[str, Any]:
    """All-inclusive estimate: C0 + C1 + provisioning/collection/pause overhead + storage."""
    c0_h = float(cfg["phases"]["C0"]["estimated_gpu_hours"])
    c1_h = float(cfg["phases"]["C1"]["estimated_gpu_hours"])
    overhead_h = float((cfg.get("ops") or {}).get("ops_overhead_hours", 0.35))
    science_h = c0_h + c1_h
    total_h = science_h + overhead_h
    ops = cfg.get("ops") or {}
    rate_kwargs = dict(
        catalogue_rate=float(ops.get("catalogue_compute_inr_per_hour", 84.24)),
        planning_rate=float(ops.get("planning_compute_inr_per_hour", 99.40)),
        gst_rate=float(ops.get("gst_rate", 0.18)),
        storage_per_gb=float(ops.get("storage_inr_per_gb_per_hour", 0.0130)),
    )
    all_in = dual_cost_table(total_h, storage_gb, storage_hours=total_h, **rate_kwargs)
    science_only = dual_cost_table(science_h, storage_gb, storage_hours=science_h, **rate_kwargs)
    ceiling = float(ops.get("combined_budget_ceiling_inr", 350.0))
    return {
        "gpu_hours_science": science_h,
        "gpu_hours_all_inclusive": total_h,
        "breakdown_hours": {
            "C0": c0_h,
            "C1": c1_h,
            "ops_overhead": overhead_h,
            "note": "ops_overhead includes resume, deploy, collection, pause",
        },
        "storage_gb": storage_gb,
        "costs_all_inclusive": all_in,
        "costs_science_only": science_only,  # diagnostic only — ceiling uses all-inclusive
        "costs": all_in,
        "ceiling_inr": ceiling,
        "all_inclusive_within_ceiling": all_in["conservative_planning"]["total_inr"] <= ceiling,
        "scenarios": deployment_scenarios(cfg, rate_kwargs, ceiling),
    }


def deployment_scenarios(
    cfg: dict[str, Any],
    rate_kwargs: dict[str, float],
    ceiling: float,
) -> dict[str, Any]:
    """Compatible deployment options — do not assume a 100GB machine already exists."""
    c0 = float(cfg["phases"]["C0"]["estimated_gpu_hours"])
    c1 = float(cfg["phases"]["C1"]["estimated_gpu_hours"])
    oh = float((cfg.get("ops") or {}).get("ops_overhead_hours", 0.35))
    hours = c0 + c1 + oh
    out = {}
    for key, gb, note in (
        ("fresh_100gb", 100.0, "Create new CM instance with 100GB; preferred if available"),
        ("existing_150gb_609620", 150.0, "Paused 609620 rc-s5 — DO NOT MODIFY without PI; isolated /tmp only"),
        ("existing_350gb_611230", 350.0, "Paused 611230 rc-e4 — DO NOT MODIFY CR venv/caches; isolated /tmp only"),
    ):
        costs = dual_cost_table(hours, gb, storage_hours=hours, **rate_kwargs)
        out[key] = {
            "storage_gb": gb,
            "gpu_hours_all_inclusive": hours,
            "costs": costs,
            "within_ceiling": costs["conservative_planning"]["total_inr"] <= ceiling,
            "note": note,
        }
    return out


def bind_instance_atomic(ledger: dict[str, Any], ledger_path: Path | None, inst: dict[str, Any], *, old_id: int | None) -> None:
    """Atomically record current machine binding + lineage. Skip disk write if ledger_path is None (dry-run)."""
    mid = int(inst["machine_id"])
    prev = dict(ledger.get("instance") or {})
    lineage = list(prev.get("id_lineage") or [])
    if old_id is not None and int(old_id) not in lineage:
        lineage.append(int(old_id))
    if mid not in lineage:
        lineage.append(mid)
    ledger["instance"] = {
        **identity_fingerprint(inst),
        "machine_id": mid,
        "id_lineage": lineage,
        "previous_machine_id": old_id,
        "bound_utc": utc_now_iso(),
    }
    if inst.get("storage_gb") is not None:
        ledger["storage_gb"] = float(inst["storage_gb"])
    append_event(
        ledger,
        "instance_bound",
        old_id=old_id,
        new_id=mid,
        fingerprint=identity_fingerprint(inst),
    )
    if ledger_path is not None:
        save_ledger(ledger, ledger_path)


def safe_pause(
    machine_id: int,
    *,
    dry_run: bool,
    ledger: dict[str, Any] | None = None,
    ledger_path: Path | None = None,
    verify: bool = True,
) -> dict[str, Any] | None:
    """Pause by current ID and optionally verify Paused status. Never leaves failure unlogged."""
    run_cmd(["jl", "pause", str(machine_id), "-y", "--json"], check=False, dry_run=dry_run)
    if dry_run:
        print(f"[dry-run] would verify paused state for {machine_id}")
        return {"machine_id": machine_id, "status": "Paused", "dry_run": True}
    if not verify:
        return None
    sleep_fn = _SLEEP or __import__("time").sleep
    try:
        inst = wait_until_paused(machine_id, list_fn=jl_list_json, sleep_fn=sleep_fn)
    except Exception as exc:
        if ledger is not None and ledger_path is not None:
            collect_diagnostics(ledger, ledger_path, "PAUSE_VERIFY_FAILED", {"machine_id": machine_id, "error": repr(exc)})
        raise
    if ledger is not None:
        append_event(ledger, "jl_paused_verified", machine_id=machine_id, status=inst.get("status"))
        if ledger_path is not None:
            save_ledger(ledger, ledger_path)
    return inst


def read_c0_parity_status(run_dir: Path) -> str | None:
    """Read C0 status from downloaded artifacts only (never trust stale ledger alone for gating)."""
    pr = run_dir / "parity_report.json"
    if pr.exists():
        d = json.loads(pr.read_text(encoding="utf-8"))
        if d.get("status"):
            return str(d["status"])
        if d.get("passed") is True:
            return "PASS"
        if d.get("passed") is False:
            return "FAIL"
    man = run_dir / "manifest.json"
    if man.exists():
        d = json.loads(man.read_text(encoding="utf-8"))
        if d.get("status"):
            return str(d["status"])
        if d.get("parity_status"):
            return str(d["parity_status"])
    return None


def remote_bootstrap_script(cfg: dict[str, Any], commit: str, *, use_bundle: bool) -> str:
    """Deploy without embedding secrets. Prefer git bundle transferred out-of-band."""
    remote = cfg["remote"]
    root = remote["repo_root"]
    # Models: reuse HF cache if present; do not wipe CR caches. Predownload optional.
    do_pre = bool(remote.get("predownload_models_on_bootstrap", False))
    models = remote.get("predownload_models") or []
    models_py = ", ".join(repr(m) for m in models)
    bundle_note = ""
    if use_bundle:
        clone_block = """
# Expect cognitivemachina.bundle already uploaded next to REPO (no tokens in argv)
if [ ! -d "$REPO/.git" ]; then
  mkdir -p "$REPO"
  git clone "$REPO/../cognitivemachina.bundle" "$REPO"
fi
"""
        bundle_note = "# deploy_mode=git_bundle"
    else:
        # Public HTTPS clone — no credentials. If private, operator must use --bundle.
        clone_block = """
if [ ! -d "$REPO/.git" ]; then
  GIT_TERMINAL_PROMPT=0 git clone --branch prep/v1.1 --single-branch \\
    https://github.com/Adya6714/cognitivemachina.git "$REPO" \\
    || { echo "CLONE_FAILED: repo may be private; re-run with --bundle"; exit 42; }
fi
"""
    pre_py = ""
    if do_pre:
        pre_py = f"""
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
"""
    return f"""set -euo pipefail
{bundle_note}
REPO={shlex.quote(root)}
mkdir -p "$(dirname "$REPO")"
# Never touch CR home venvs
{clone_block}
cd "$REPO"
git fetch --all --tags 2>/dev/null || true
git checkout {shlex.quote(commit)}
git rev-parse HEAD
git status --short
# Isolated uv env under repo — do not modify CR .venv
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv sync --frozen --group dev
{pre_py}
df -h "$REPO" || true
df -h /tmp || true
# Do not df/wipe /home CR caches
"""


def build_remote_phase_cmd(cfg: dict[str, Any], phase: str, commit: str) -> str:
    remote = cfg["remote"]["repo_root"]
    p = cfg["phases"][phase]
    run_id = p["run_id"]
    config = p["config"]
    # Per-cell budget enforcement lives in run_campaign; remote still uses same run_id for resume
    return f"""set -euo pipefail
cd {shlex.quote(remote)}
git checkout {shlex.quote(commit)}
export PATH="$HOME/.local/bin:$PATH"
uv run python -m xscale.run_campaign {shlex.quote(config)} --device cuda --dtype float32 --run_id {shlex.quote(run_id)}
uv run python scripts/verify_run.py --generate runs/{run_id}
"""


def ssh_run(machine_id: int, script: str, *, dry_run: bool) -> None:
    if dry_run:
        print(f"[dry-run] would SSH to instance {machine_id} and run remote script ({len(script)} chars)")
        return
    cp = run_cmd(["jl", "ssh", str(machine_id), "--print-command"], dry_run=False)
    ssh_cmd = (cp.stdout or "").strip()
    if not ssh_cmd:
        raise RuntimeError("Empty jl ssh --print-command output")
    full = f"{ssh_cmd} bash -s"
    # Do not print script contents that might include paths with credentials
    print(f"[exec-ssh] {ssh_cmd} bash -s  <remote-script>")
    subprocess.run(full, shell=True, input=script, text=True, check=True)


def push_git_bundle(machine_id: int, *, dry_run: bool) -> Path | None:
    """Create a local git bundle (no secrets) and note upload path for SSH side."""
    bundle = ROOT / "runs" / "_ops" / "c0_c1" / "cognitivemachina.bundle"
    if dry_run:
        print(f"[dry-run] would git bundle create {bundle} HEAD")
        return bundle
    bundle.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "bundle", "create", str(bundle), "HEAD"],
        check=True,
        cwd=str(ROOT),
    )
    # Transfer via jl ssh + cat redirection would expose nothing if we use scp from print-command
    cp = run_cmd(["jl", "ssh", str(machine_id), "--print-command"], dry_run=False)
    ssh_cmd = (cp.stdout or "").strip()
    parts = shlex.split(ssh_cmd)
    port = "22"
    target = None
    if "-p" in parts:
        port = parts[parts.index("-p") + 1]
    for p in parts:
        if "@" in p:
            target = p
    if not target:
        raise RuntimeError(f"Cannot parse SSH target from {ssh_cmd!r}")
    remote_parent = "/tmp"
    subprocess.run(
        ["scp", "-P", port, str(bundle), f"{target}:{remote_parent}/cognitivemachina.bundle"],
        check=True,
    )
    print(f"[bundle] uploaded to {target}:{remote_parent}/cognitivemachina.bundle (no tokens)")
    return bundle


def _ssh_target(machine_id: int) -> tuple[str, str]:
    """Return (user@host, port) from jl ssh --print-command."""
    cp = run_cmd(["jl", "ssh", str(machine_id), "--print-command"], dry_run=False)
    ssh_cmd = (cp.stdout or "").strip()
    parts = shlex.split(ssh_cmd)
    port = "22"
    target = None
    if "-p" in parts:
        port = parts[parts.index("-p") + 1]
    for p in parts:
        if "@" in p:
            target = p
    if not target:
        raise OrchestrationError(
            FAILURE_TRANSFER,
            f"Could not parse SSH target from: {ssh_cmd}",
            machine_id=machine_id,
        )
    return target, port


def pull_run(
    cfg: dict[str, Any],
    machine_id: int,
    run_id: str,
    *,
    dry_run: bool,
    phase: str | None = None,
) -> None:
    """Pull remote runs/<run_id>/ only. Raises TRANSFER_FAILURE on rsync/SSH errors."""
    remote_repo = cfg["remote"]["repo_root"]
    if dry_run:
        print(f"[dry-run] would pull runs/{run_id} from instance {machine_id}")
        return
    try:
        target, port = _ssh_target(machine_id)
        env = os.environ.copy()
        env["SSH_PORT"] = port
        # pull_runs.sh also verifies; catch and reclassify below if needed
        subprocess.run(
            ["bash", str(ROOT / "scripts" / "pull_runs.sh"), target, run_id, remote_repo, "runs"],
            check=True,
            cwd=str(ROOT),
            env=env,
        )
    except OrchestrationError:
        raise
    except Exception as exc:
        raise OrchestrationError(
            FAILURE_TRANSFER,
            f"Scientific transfer failed for {run_id}: {exc}",
            phase=phase,
            run_id=run_id,
            machine_id=machine_id,
            remote_repo=remote_repo,
            detail={"error": repr(exc)},
        ) from exc


def verify_local_run(run_id: str, *, phase: str | None = None, machine_id: int | None = None, remote_repo: str | None = None) -> None:
    """Verify local SHA256SUMS. Raises VERIFICATION_FAILURE on mismatch/missing sums."""
    from scripts.verify_run import verify_checksums

    run_dir = ROOT / "runs" / run_id
    if not run_dir.exists():
        raise OrchestrationError(
            FAILURE_MISSING_OUTPUTS,
            f"Local run dir missing after transfer: {run_dir}",
            phase=phase,
            run_id=run_id,
            machine_id=machine_id,
            remote_repo=remote_repo,
        )
    ok, errors = verify_checksums(run_dir)
    if not ok:
        raise OrchestrationError(
            FAILURE_VERIFICATION,
            f"Checksum verification failed for {run_id}: {'; '.join(errors)}",
            phase=phase,
            run_id=run_id,
            machine_id=machine_id,
            remote_repo=remote_repo,
            detail={"errors": errors},
        )


def pull_and_verify(cfg: dict[str, Any], machine_id: int, run_id: str, *, dry_run: bool, phase: str | None = None) -> None:
    """Pull then verify as separate steps with distinct failure kinds."""
    remote_repo = cfg["remote"]["repo_root"]
    if dry_run:
        print(f"[dry-run] would pull+verify runs/{run_id} from instance {machine_id}")
        return
    # Split pull_runs.sh (which verifies) into pull via rsync-only then verify, when possible.
    # pull_runs.sh verifies; if it fails, classify by whether local tree appeared.
    try:
        pull_run(cfg, machine_id, run_id, dry_run=False, phase=phase)
    except OrchestrationError as exc:
        # If pull_runs failed during verify stage, local files may exist — reclassify
        run_dir = ROOT / "runs" / run_id
        if run_dir.exists() and (run_dir / "SHA256SUMS").exists():
            try:
                verify_local_run(run_id, phase=phase, machine_id=machine_id, remote_repo=remote_repo)
            except OrchestrationError:
                raise
            # verify passed somehow after pull_runs error — treat as transfer noise
            return
        if run_dir.exists() and any(run_dir.iterdir()):
            # Partial pull — verification path
            raise OrchestrationError(
                FAILURE_VERIFICATION,
                f"Transfer/verify pipeline failed with partial local tree for {run_id}: {exc}",
                phase=phase,
                run_id=run_id,
                machine_id=machine_id,
                remote_repo=remote_repo,
                detail=exc.detail,
            ) from exc
        raise
    verify_local_run(run_id, phase=phase, machine_id=machine_id, remote_repo=remote_repo)


def emit_preserve_alert(
    err: OrchestrationError,
    ledger: dict[str, Any],
    ledger_path: Path | None,
) -> None:
    """Print prominent billing alert + recovery commands; keep deadline; do not pause."""
    remote = err.remote_repo or "/tmp/cognitivemachina_c0c1"
    mid = int(err.machine_id or (ledger.get("instance") or {}).get("machine_id") or 0)
    run_id = err.run_id or "UNKNOWN"
    spent = (ledger.get("spent") or {}).get("total_inr_conservative")
    alert = format_billing_alert(
        machine_id=mid,
        kind=err.kind,
        deadline_utc=ledger.get("deadline_utc"),
        spent_total_inr=float(spent) if spent is not None else None,
        remote_repo=remote,
        run_id=run_id,
    )
    print(alert)
    cmds = manual_recovery_commands(
        machine_id=mid, run_id=run_id, remote_repo=remote, kind=err.kind
    )
    print("MANUAL RECOVERY COMMANDS (exact):")
    for line in cmds:
        print(line)
    append_event(
        ledger,
        "preserve_outputs_no_auto_pause",
        failure_kind=err.kind,
        machine_id=mid,
        run_id=run_id,
        deadline_utc=ledger.get("deadline_utc"),
        ephemeral=is_ephemeral_remote_root(remote),
        recovery_commands=cmds,
    )
    if ledger_path is not None:
        save_ledger(ledger, ledger_path)
    collect_diagnostics(
        ledger,
        ledger_path,
        f"NO_AUTO_PAUSE_{err.kind.upper()}",
        {"error": str(err), "detail": err.detail, "recovery_commands": cmds},
    )


def handle_orchestration_failure(
    err: OrchestrationError | Exception,
    *,
    ledger: dict[str, Any],
    ledger_path: Path | None,
    machine_id: int,
    gpu_running: bool,
    clock: BillingClock | None,
    dry_run: bool,
) -> int:
    """Classify, flush actual billing, pause only when safe."""
    if clock is not None and gpu_running and not dry_run:
        clock.flush(ledger, ledger_path, reason="failure_flush")

    if isinstance(err, OrchestrationError):
        kind = err.kind
        collect_diagnostics(
            ledger,
            ledger_path,
            kind.upper(),
            {"message": str(err), "phase": err.phase, "run_id": err.run_id, "detail": err.detail},
        )
        if not should_auto_pause(kind):
            emit_preserve_alert(err, ledger, ledger_path)
            print(
                f"REFUSING auto-pause ({kind}): remote outputs under ephemeral storage. "
                "Deadline PRESERVED. GPU remains RUNNING until operator recovers."
            )
            return 10 if kind == FAILURE_TRANSFER else 11
        # Safe to pause (compute/bootstrap/missing/parity)
        if gpu_running and not dry_run:
            safe_pause(machine_id, dry_run=False, ledger=ledger, ledger_path=ledger_path)
        return {
            FAILURE_COMPUTE: 7,
            FAILURE_MISSING_OUTPUTS: 8,
            FAILURE_BOOTSTRAP: 9,
            FAILURE_PARITY: 6,
        }.get(kind, 1)

    collect_diagnostics(ledger, ledger_path, "UNCLASSIFIED_FAILURE", {"error": repr(err)})
    if gpu_running and not dry_run:
        safe_pause(machine_id, dry_run=False, ledger=ledger, ledger_path=ledger_path)
    return 1


def collect_diagnostics(ledger: dict[str, Any], ledger_path: Path | None, reason: str, detail: dict[str, Any]) -> Path | None:
    if ledger_path is None:
        print(f"[diag-dry] {reason}: {json.dumps(detail)[:500]}")
        return None
    diag_dir = ledger_path.parent / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    path = diag_dir / f"diag_{utc_now_iso().replace(':', '')}.json"
    payload = {"reason": reason, "time_utc": utc_now_iso(), "ledger_snapshot": ledger, "detail": detail}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    append_event(ledger, "diagnostics", path=str(path), reason=reason)
    save_ledger(ledger, ledger_path)
    print(f"[diag] wrote {path}")
    return path


def projected_remaining_seconds(cfg: dict[str, Any], ledger: dict[str, Any]) -> float:
    """All-inclusive remaining work: unpaid phases + ops overhead share."""
    ops = cfg.get("ops") or {}
    oh = float(ops.get("ops_overhead_hours", 0.35)) * 3600.0
    c0 = float(cfg["phases"]["C0"]["estimated_gpu_hours"]) * 3600.0
    c1 = float(cfg["phases"]["C1"]["estimated_gpu_hours"]) * 3600.0
    # Always include remaining overhead for pause/collection if any science remains
    if ledger.get("c1_status") == "COMPLETE":
        return 0.0
    if read_local_c0_pass(cfg) or ledger.get("c0_status") == "PASS":
        # Still need C1 + collection/pause slice of overhead
        return c1 + oh * 0.5
    return c0 + c1 + oh


def read_local_c0_pass(cfg: dict[str, Any]) -> bool:
    run_id = cfg["phases"]["C0"]["run_id"]
    status = read_c0_parity_status(ROOT / "runs" / run_id)
    return status == "PASS"


def cmd_plan(cfg: dict[str, Any], ledger: dict[str, Any]) -> int:
    storage = float(
        (cfg.get("ops") or {}).get("actual_storage_gb")
        or (cfg.get("ops") or {}).get("planned_storage_gb")
        or 100
    )
    est = estimate_deployment(cfg, storage)
    # Include previously incurred spend in remaining headroom
    rem = remaining_budget_inr(ledger) if ledger.get("spent") else float(est["ceiling_inr"])
    print(
        json.dumps(
            {
                "estimate": est,
                "ledger_spent": ledger.get("spent"),
                "remaining_conservative_inr": rem,
                "ceiling_mode": "all_inclusive",
            },
            indent=2,
        )
    )
    ceiling = est["ceiling_inr"]
    all_in = est["costs_all_inclusive"]["conservative_planning"]["total_inr"]
    print(
        f"\nALL-INCLUSIVE conservative Rs {all_in:.2f} vs ceiling Rs {ceiling:.2f}: "
        f"{'OK' if est['all_inclusive_within_ceiling'] else 'OVER'}"
    )
    print("Catalogue ex-GST (all-in):", est["costs_all_inclusive"]["catalogue_ex_gst"]["total_inr"])
    print("Catalogue +GST (all-in):", est["costs_all_inclusive"]["catalogue_plus_gst"]["total_inr"])
    print("\nDeployment scenarios:")
    for k, sc in est["scenarios"].items():
        flag = "OK" if sc["within_ceiling"] else "OVER"
        print(
            f"  [{flag}] {k}: storage={sc['storage_gb']}GB "
            f"conservative=Rs {sc['costs']['conservative_planning']['total_inr']:.2f} — {sc['note']}"
        )
    print("NOTE: Do not modify CR instances 611230/609620 venvs or caches.")
    print("NOTE: Launcher will NOT auto-start CM2.")
    print("NOTE: Repo visibility checked at authoring time; use --bundle if clone fails.")
    return 0 if est["all_inclusive_within_ceiling"] else 1


def resume_and_bind(
    cfg: dict[str, Any],
    ledger: dict[str, Any],
    ledger_path: Path | None,
    *,
    old_id: int,
    gpu: str,
    dry_run: bool,
) -> tuple[int, dict[str, Any]]:
    """Resume old_id, parse new ID, poll ready, validate continuity, bind ledger."""
    if dry_run:
        # Never call live jl / never mutate ledger on dry-run
        storage = float(
            (cfg.get("ops") or {}).get("actual_storage_gb")
            or (cfg.get("ops") or {}).get("planned_storage_gb")
            or 100
        )
        print(f"[dry-run] jl resume {old_id} -g {gpu} -y --json  (live may allocate a NEW machine_id)")
        print("[dry-run] would poll jl list --json until ready; validate name/storage/region/GPU")
        print("[dry-run] would bind new ID atomically in ledger (skipped in dry-run)")
        inst = {
            "machine_id": int(old_id),
            "name": "dry-run-instance",
            "storage_gb": storage,
            "region": "dry-run",
            "gpu_type": gpu,
            "status": "Running",
        }
        return int(old_id), inst

    before = find_instance(old_id)
    bind_errs = validate_pre_resume_binding(cfg, ledger, before)
    if bind_errs:
        collect_diagnostics(ledger, ledger_path, "INSTANCE_BIND_REFUSED", {"errors": bind_errs, "instance": before})
        raise RuntimeError("; ".join(bind_errs))

    status = str(before.get("status") or "")
    resume_payload: dict[str, Any] = {}
    if status.lower() == "paused" or status in {"Paused", "PAUSED"}:
        cp = run_cmd(["jl", "resume", str(old_id), "-g", gpu, "-y", "--json"], dry_run=False)
        resume_payload = parse_resume_json(cp.stdout or "{}")
        print(f"[resume] parsed machine_id={extract_machine_id(resume_payload)} from JSON")
    else:
        # Already running — still re-resolve
        resume_payload = {"machine_id": old_id}

    sleep_fn = _SLEEP or __import__("time").sleep
    inst = resolve_post_resume(
        old_id=old_id,
        before=before,
        resume_payload=resume_payload,
        list_fn=jl_list_json,
        sleep_fn=sleep_fn,
    )
    new_id = int(inst["machine_id"])
    if new_id != old_id:
        print(f"[resume] machine_id transition {old_id} -> {new_id} (validated continuity)")
    # Post-resume GPU check against requested SKU
    want = str((cfg.get("instance") or {}).get("gpu_sku") or "").upper()
    got = str(inst.get("gpu_type") or "").upper()
    if want and got and want not in got and got not in want:
        raise RuntimeError(f"After resume GPU {got!r} does not match requested {want!r}")

    bind_instance_atomic(ledger, ledger_path, inst, old_id=old_id)
    return new_id, inst


def cmd_execute(
    cfg: dict[str, Any],
    ledger: dict[str, Any],
    ledger_path: Path | None,
    *,
    dry_run: bool,
    use_bundle: bool = False,
) -> int:
    """Execute orchestration. dry_run=True: no ledger writes, no deadline, no jl side effects."""
    errs = project_env_checks(cfg)
    icfg = cfg.get("instance") or {}
    mid = icfg.get("machine_id")
    if mid is None and not dry_run:
        errs.append("instance.machine_id is required for --live (explicit paused ID)")
    if errs and not dry_run:
        for e in errs:
            print(f"ERROR: {e}")
        return 2
    for e in errs:
        print(f"WARN/DRY: {e}")

    g = git_info(ROOT)
    commit = cfg.get("required_commit") or g["git_commit"]
    ops = cfg.get("ops") or {}

    # Working copy; persist only when live. Prior spend + deadline survive interrupted resume.
    work = json.loads(json.dumps(ledger))
    work["git_commit"] = commit
    work["budget_ceiling_inr"] = float(ops.get("combined_budget_ceiling_inr", 350.0))
    work["planning_compute_inr_per_hour"] = float(ops.get("planning_compute_inr_per_hour", 99.40))
    work["catalogue_compute_inr_per_hour"] = float(ops.get("catalogue_compute_inr_per_hour", 84.24))
    storage_gb = float(ops.get("actual_storage_gb") or ops.get("planned_storage_gb") or 100)
    work["storage_gb"] = storage_gb

    persist = ledger_path if not dry_run else None
    prior_deadline = work.get("deadline_utc")
    if not dry_run:
        # ensure_deadline never resets an existing deadline (interrupted resume safe)
        ensure_deadline(work, max_wall_hours=float(ops.get("max_wall_hours", 4.0)))
        if prior_deadline:
            append_event(work, "deadline_preserved_on_resume", deadline_utc=prior_deadline)
        save_ledger(work, ledger_path)  # type: ignore[arg-type]
    else:
        print("[dry-run] skipping ensure_deadline and ledger persistence")

    rem_s = projected_remaining_seconds(cfg, work)
    proj = would_exceed(work, projected_gpu_seconds=rem_s, mode="conservative")
    if proj["would_exceed_budget"] or proj["would_exceed_deadline"]:
        collect_diagnostics(work, persist, "PRECHECK_EXCEED", proj)
        print("ERROR: all-inclusive remaining work exceeds budget/deadline; refuse launch")
        print(json.dumps(proj, indent=2))
        return 3

    if mid is None:
        print("[dry-run] no machine_id; plan-only path complete")
        return 0

    old_id = int(mid)
    gpu = str(icfg.get("gpu_sku") or "A100")
    live_id = old_id
    gpu_running = False
    clock = BillingClock()
    remote_repo = str(cfg["remote"]["repo_root"])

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
            if persist is not None:
                save_ledger(work, persist)
        rem_s = projected_remaining_seconds(cfg, work)
        proj = would_exceed(work, projected_gpu_seconds=rem_s, mode="conservative")
        if proj["would_exceed_budget"] or proj["would_exceed_deadline"]:
            collect_diagnostics(work, persist, "POST_RESUME_STORAGE_EXCEED", {
                "proj": proj,
                "storage_gb": work["storage_gb"],
            })
            print("ERROR: after resolving actual storage, remaining work exceeds ceiling")
            clock.flush(work, persist, reason="post_resume_exceed")
            if gpu_running:
                safe_pause(live_id, dry_run=False, ledger=work, ledger_path=persist)
                gpu_running = False
            return 3

        # Deploy (bootstrap failure → auto-pause OK; no science outputs yet)
        try:
            if use_bundle and not dry_run:
                push_git_bundle(live_id, dry_run=False)
            ssh_run(live_id, remote_bootstrap_script(cfg, commit, use_bundle=use_bundle), dry_run=dry_run)
            clock.flush(work, persist, reason="bootstrap_ok")
        except OrchestrationError as exc:
            return handle_orchestration_failure(
                exc, ledger=work, ledger_path=persist, machine_id=live_id,
                gpu_running=gpu_running, clock=clock, dry_run=dry_run,
            )
        except Exception as exc:
            return handle_orchestration_failure(
                OrchestrationError(
                    FAILURE_BOOTSTRAP, f"Bootstrap failed: {exc}",
                    machine_id=live_id, remote_repo=remote_repo, detail={"error": repr(exc)},
                ),
                ledger=work, ledger_path=persist, machine_id=live_id,
                gpu_running=gpu_running, clock=clock, dry_run=dry_run,
            )

        # ---- C0 ----
        artifact_pass = read_local_c0_pass(cfg)
        if not artifact_pass:
            c0_h = float(cfg["phases"]["C0"]["estimated_gpu_hours"])
            # Projection uses estimates for *planning* only; ledger charges actual elapsed via clock
            cell_proj_s = c0_h * 3600.0 + float(ops.get("ops_overhead_hours", 0.35)) * 3600.0 * 0.25
            proj = would_exceed(work, projected_gpu_seconds=cell_proj_s)
            if proj["would_exceed_budget"] or proj["would_exceed_deadline"]:
                collect_diagnostics(work, persist, "C0_EXCEED", proj)
                clock.flush(work, persist, reason="c0_budget_refuse")
                if gpu_running:
                    safe_pause(live_id, dry_run=False, ledger=work, ledger_path=persist)
                    gpu_running = False
                return 5
            c0_run = cfg["phases"]["C0"]["run_id"]
            try:
                try:
                    ssh_run(live_id, build_remote_phase_cmd(cfg, "C0", commit), dry_run=dry_run)
                except Exception as exc:
                    raise OrchestrationError(
                        FAILURE_COMPUTE,
                        f"C0 remote compute failed: {exc}",
                        phase="C0",
                        run_id=c0_run,
                        machine_id=live_id,
                        remote_repo=remote_repo,
                        detail={"error": repr(exc)},
                    ) from exc
                clock.flush(work, persist, reason="c0_compute_done")
                pull_and_verify(cfg, live_id, c0_run, dry_run=dry_run, phase="C0")
                clock.flush(work, persist, reason="c0_pull_verify_ok")
            except OrchestrationError as exc:
                return handle_orchestration_failure(
                    exc, ledger=work, ledger_path=persist, machine_id=live_id,
                    gpu_running=gpu_running, clock=clock, dry_run=dry_run,
                )

            if not dry_run:
                status = read_c0_parity_status(ROOT / "runs" / c0_run)
                work["c0_status"] = status or "UNKNOWN"
                append_event(work, "c0_finished", status=work["c0_status"], source="downloaded_parity_report")
                if persist:
                    save_ledger(work, persist)
                if work["c0_status"] != "PASS":
                    # Parity fail after successful local preservation → pause OK
                    return handle_orchestration_failure(
                        OrchestrationError(
                            FAILURE_PARITY,
                            f"C0 parity status={work['c0_status']}",
                            phase="C0",
                            run_id=c0_run,
                            machine_id=live_id,
                            remote_repo=remote_repo,
                        ),
                        ledger=work, ledger_path=persist, machine_id=live_id,
                        gpu_running=gpu_running, clock=clock, dry_run=dry_run,
                    )
                if ledger_path is not None:
                    (ledger_path.parent / "C0_PASS").write_text(utc_now_iso() + "\n", encoding="utf-8")
            else:
                print("[dry-run] C0 would be gated on pulled parity_report.json")
        else:
            print("C0 PASS confirmed from local downloaded parity_report.json; skipping C0 re-run")
            work["c0_status"] = "PASS"
            if persist:
                save_ledger(work, persist)

        # C1 gate — downloaded artifact only
        if ops.get("require_c0_pass_before_c1", True) and not dry_run:
            if read_c0_parity_status(ROOT / "runs" / cfg["phases"]["C0"]["run_id"]) != "PASS":
                return handle_orchestration_failure(
                    OrchestrationError(
                        FAILURE_PARITY,
                        "Downloaded C0 parity_report is not PASS",
                        phase="C0",
                        run_id=cfg["phases"]["C0"]["run_id"],
                        machine_id=live_id,
                        remote_repo=remote_repo,
                    ),
                    ledger=work, ledger_path=persist, machine_id=live_id,
                    gpu_running=gpu_running, clock=clock, dry_run=dry_run,
                )

        c1_h = float(cfg["phases"]["C1"]["estimated_gpu_hours"])
        cell_proj_s = c1_h * 3600.0 + float(ops.get("ops_overhead_hours", 0.35)) * 3600.0 * 0.25
        proj = would_exceed(work, projected_gpu_seconds=cell_proj_s)
        if proj["would_exceed_budget"] or proj["would_exceed_deadline"]:
            collect_diagnostics(work, persist, "C1_EXCEED", proj)
            clock.flush(work, persist, reason="c1_budget_refuse")
            if gpu_running:
                safe_pause(live_id, dry_run=False, ledger=work, ledger_path=persist)
                gpu_running = False
            print("REFUSE C1 launch: would exceed remaining budget/deadline")
            return 5

        c1_run = cfg["phases"]["C1"]["run_id"]
        try:
            try:
                ssh_run(live_id, build_remote_phase_cmd(cfg, "C1", commit), dry_run=dry_run)
            except Exception as exc:
                raise OrchestrationError(
                    FAILURE_COMPUTE,
                    f"C1 remote compute failed: {exc}",
                    phase="C1",
                    run_id=c1_run,
                    machine_id=live_id,
                    remote_repo=remote_repo,
                    detail={"error": repr(exc)},
                ) from exc
            clock.flush(work, persist, reason="c1_compute_done")
            pull_and_verify(cfg, live_id, c1_run, dry_run=dry_run, phase="C1")
            clock.flush(work, persist, reason="c1_pull_verify_ok")
            if not dry_run:
                work["c1_status"] = "COMPLETE"
                append_event(work, "c1_finished")
                if persist:
                    save_ledger(work, persist)
        except OrchestrationError as exc:
            return handle_orchestration_failure(
                exc, ledger=work, ledger_path=persist, machine_id=live_id,
                gpu_running=gpu_running, clock=clock, dry_run=dry_run,
            )

        if ops.get("pause_instance_after_verified_pull", True):
            clock.flush(work, persist, reason="pre_pause")
            safe_pause(live_id, dry_run=dry_run, ledger=work, ledger_path=persist, verify=not dry_run)
            gpu_running = False
            work["gpu_session_open"] = False
            if persist:
                save_ledger(work, persist)

        if ops.get("do_not_auto_start_cm2", True):
            print("STOP: C0+C1 orchestration complete. CM2 is NOT started automatically.")
        return 0

    except OrchestrationError as exc:
        return handle_orchestration_failure(
            exc, ledger=work, ledger_path=persist, machine_id=live_id,
            gpu_running=gpu_running, clock=clock, dry_run=dry_run,
        )
    except Exception as exc:
        # Unclassified — flush actual time; pause only if not a transfer/verify subclass
        rc = handle_orchestration_failure(
            exc, ledger=work, ledger_path=persist, machine_id=live_id,
            gpu_running=gpu_running, clock=clock, dry_run=dry_run,
        )
        if rc == 1:
            raise
        return rc


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Mac-side JarvisLabs orchestrator for CM C0+C1")
    p.add_argument("--config", default=str(ROOT / "configs" / "jl_c0_c1.yaml"))
    p.add_argument("--plan", action="store_true", help="Print all-inclusive cost plan and exit")
    p.add_argument("--execute", action="store_true", help="Run orchestration (dry-run unless --live)")
    p.add_argument("--live", action="store_true", help="Actually call jl resume/pause and SSH")
    p.add_argument("--bundle", action="store_true", help="Deploy via git bundle (no clone credentials)")
    p.add_argument("--machine-id", type=int, default=None, help="Paused instance ID to resume")
    p.add_argument("--gpu", default=None, help="GPU SKU for jl resume -g")
    p.add_argument("--storage-gb", type=float, default=None, help="Override storage_gb for planning")
    p.add_argument("--scenario", choices=["fresh_100", "existing_150", "existing_350"], default=None)
    args = p.parse_args(argv)

    cfg = load_ops_config(Path(args.config))
    if args.machine_id is not None:
        cfg.setdefault("instance", {})["machine_id"] = args.machine_id
    if args.gpu is not None:
        cfg.setdefault("instance", {})["gpu_sku"] = args.gpu
    if args.storage_gb is not None:
        cfg.setdefault("ops", {})["actual_storage_gb"] = args.storage_gb
    if args.scenario == "fresh_100":
        cfg.setdefault("ops", {})["actual_storage_gb"] = 100.0
        cfg.setdefault("ops", {})["deployment_scenario"] = "fresh_100gb"
    elif args.scenario == "existing_150":
        cfg.setdefault("ops", {})["actual_storage_gb"] = 150.0
        cfg.setdefault("instance", {})["machine_id"] = cfg["instance"].get("machine_id") or 609620
        cfg["instance"]["allow_reuse_cr_instance"] = False  # still refuse unless PI flips
        cfg.setdefault("ops", {})["deployment_scenario"] = "existing_150gb_609620"
    elif args.scenario == "existing_350":
        cfg.setdefault("ops", {})["actual_storage_gb"] = 350.0
        cfg.setdefault("instance", {})["machine_id"] = cfg["instance"].get("machine_id") or 611230
        cfg.setdefault("ops", {})["deployment_scenario"] = "existing_350gb_611230"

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
        print("Mode: execute dry-run (no jl, no ledger writes, no deadline). Pass --live for real ops.")
    return cmd_execute(cfg, ledger, ledger_path, dry_run=dry_run, use_bundle=args.bundle)


if __name__ == "__main__":
    raise SystemExit(main())
