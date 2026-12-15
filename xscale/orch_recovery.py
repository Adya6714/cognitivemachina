"""C0+C1 orchestration failure kinds and recovery guidance.

Transfer / checksum failures must NOT auto-pause when scientific outputs live
only in ephemeral remote storage (/tmp/...). Operator must pull first.
"""
from __future__ import annotations

from typing import Any

# Distinct failure classes (do not collapse)
FAILURE_COMPUTE = "compute_failure"
FAILURE_MISSING_OUTPUTS = "missing_scientific_outputs"
FAILURE_TRANSFER = "transfer_failure"
FAILURE_VERIFICATION = "verification_failure"
FAILURE_BOOTSTRAP = "bootstrap_failure"
FAILURE_BUDGET = "budget_or_deadline"
FAILURE_PARITY = "parity_not_pass"

# While outputs exist only under ephemeral remote roots, never auto-pause these:
NO_AUTO_PAUSE_KINDS = frozenset({FAILURE_TRANSFER, FAILURE_VERIFICATION})


class OrchestrationError(Exception):
    """Typed orchestration failure."""

    def __init__(
        self,
        kind: str,
        message: str,
        *,
        phase: str | None = None,
        run_id: str | None = None,
        machine_id: int | None = None,
        remote_repo: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.phase = phase
        self.run_id = run_id
        self.machine_id = machine_id
        self.remote_repo = remote_repo
        self.detail = detail or {}

    @property
    def auto_pause_allowed(self) -> bool:
        return should_auto_pause(self.kind)


def should_auto_pause(kind: str) -> bool:
    """Return False for transfer/verify failures (outputs at risk on /tmp)."""
    return kind not in NO_AUTO_PAUSE_KINDS


def is_ephemeral_remote_root(remote_repo: str | None) -> bool:
    if not remote_repo:
        return True  # fail closed: assume ephemeral
    root = remote_repo.rstrip("/")
    return root.startswith("/tmp/") or root.startswith("/var/tmp/")


def manual_recovery_commands(
    *,
    machine_id: int,
    run_id: str,
    remote_repo: str,
    kind: str,
) -> list[str]:
    """Exact operator commands to preserve science then stop billing."""
    cmds = [
        f"# FAILURE KIND: {kind}",
        f"# Remote science path (ephemeral): {remote_repo}/runs/{run_id}",
        "# 1) Keep instance RUNNING until local verify succeeds (GPU STILL BILLING).",
        f"jl ssh {machine_id} --print-command",
        "# 2) Pull + verify (replace user@host and SSH_PORT from print-command):",
        f"SSH_PORT=<port> bash scripts/pull_runs.sh <user@host> {run_id} {remote_repo} runs",
        f"uv run python scripts/verify_run.py --verify runs/{run_id}",
        "# 3) Only after VERIFY OK, pause the CURRENT machine id:",
        f"jl pause {machine_id} -y --json",
        f"jl list --json   # confirm status=Paused for machine_id={machine_id}",
        "# 4) Resume orchestration without re-running completed cells:",
        f"uv run python scripts/jl_c0_c1_orchestrate.py --execute --live --machine-id {machine_id} --gpu A100",
    ]
    return cmds


def format_billing_alert(
    *,
    machine_id: int,
    kind: str,
    deadline_utc: str | None,
    spent_total_inr: float | None,
    remote_repo: str,
    run_id: str,
) -> str:
    lines = [
        "",
        "=" * 72,
        "ALERT: GPU BILLING CONTINUES — DO NOT jl pause YET",
        f"  failure_kind = {kind}",
        f"  machine_id   = {machine_id}",
        f"  remote_runs  = {remote_repo}/runs/{run_id}  (ephemeral /tmp — pause would risk loss)",
        f"  deadline_utc = {deadline_utc or '(unset — should already be set in live ledger)'}",
        f"  spent_so_far = Rs {spent_total_inr:.2f}" if spent_total_inr is not None else "  spent_so_far = (see ledger)",
        "  Action: pull + verify locally FIRST, then pause. Spending deadline is PRESERVED.",
        "=" * 72,
        "",
    ]
    return "\n".join(lines)
