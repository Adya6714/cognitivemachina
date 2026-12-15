"""Regression: transfer/verify failures, recovery, interrupted resume, cumulative spend."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from xscale.ops_ledger import load_ledger
from xscale.orch_recovery import (
    FAILURE_COMPUTE,
    FAILURE_TRANSFER,
    FAILURE_VERIFICATION,
    OrchestrationError,
    manual_recovery_commands,
    should_auto_pause,
)


def _load_orch():
    spec = importlib.util.spec_from_file_location(
        "jl_c0_c1_orchestrate", "scripts/jl_c0_c1_orchestrate.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _base_cfg(tmp_path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(Path("configs/jl_c0_c1.yaml").read_text())
    cfg["ops"]["ledger_dir"] = str(tmp_path / "ops")
    cfg["ops"]["combined_budget_ceiling_inr"] = 350.0
    cfg["instance"]["machine_id"] = 611230
    cfg["instance"]["allow_reuse_cr_instance"] = True
    cfg["instance"]["refuse_cr_names"] = []
    cfg["remote"]["repo_root"] = "/tmp/cognitivemachina_c0c1"
    # Isolate from leftover runs/c0_parity_v1_1 artifacts in the worktree
    cfg["phases"]["C0"]["run_id"] = f"c0_test_{tmp_path.name}"
    cfg["phases"]["C1"]["run_id"] = f"c1_test_{tmp_path.name}"
    return cfg


def _mock_jl_world(orch, *, old_id: int = 611230, new_id: int = 612001):
    before = {
        "machine_id": old_id,
        "name": "cm-c0c1",
        "storage_gb": 100,
        "region": "IN",
        "gpu_type": "A30",
        "status": "Paused",
    }
    after = {
        "machine_id": new_id,
        "name": "cm-c0c1",
        "storage_gb": 100,
        "region": "IN",
        "gpu_type": "A100",
        "status": "Running",
    }
    paused = dict(after, status="Paused")
    world = {"list": [before]}
    calls: list[list[str]] = []

    def list_fn() -> list[dict[str, Any]]:
        return list(world["list"])

    def jl_run(cmd: list[str], check: bool = True, capture: bool = True):
        calls.append(list(cmd))
        if cmd[:2] == ["jl", "resume"]:
            world["list"] = [after]
            out = json.dumps({**after, "machine_id": new_id})
            return __import__("subprocess").CompletedProcess(cmd, 0, stdout=out, stderr="")
        if cmd[:2] == ["jl", "pause"]:
            world["list"] = [paused]
            return __import__("subprocess").CompletedProcess(cmd, 0, stdout='{"status":"Paused"}', stderr="")
        if cmd[:2] == ["jl", "ssh"]:
            return __import__("subprocess").CompletedProcess(cmd, 0, stdout="ssh -p 22 user@host", stderr="")
        return __import__("subprocess").CompletedProcess(cmd, 0, stdout="{}", stderr="")

    orch._JL_LIST = list_fn
    orch._JL_RUN = jl_run
    orch._SLEEP = lambda _s: None
    orch.project_env_checks = lambda _cfg: []  # type: ignore[assignment]
    return calls, world, after


def test_should_not_auto_pause_transfer_or_verify() -> None:
    assert should_auto_pause(FAILURE_TRANSFER) is False
    assert should_auto_pause(FAILURE_VERIFICATION) is False
    assert should_auto_pause(FAILURE_COMPUTE) is True
    cmds = manual_recovery_commands(
        machine_id=612001,
        run_id="c0_parity_v1_1",
        remote_repo="/tmp/cognitivemachina_c0c1",
        kind=FAILURE_TRANSFER,
    )
    assert any("jl pause 612001" in c for c in cmds)
    assert any("pull_runs.sh" in c for c in cmds)


def test_failed_c0_transfer_does_not_pause(tmp_path: Path) -> None:
    orch = _load_orch()
    cfg = _base_cfg(tmp_path)
    ledger_path = tmp_path / "ops" / "ledger.json"
    ledger = load_ledger(ledger_path)
    ledger["budget_ceiling_inr"] = 350.0
    calls, _world, _ = _mock_jl_world(orch)

    # Fake clock: 100s elapsed on failure
    t = {"v": 1_000_000.0}
    orch._TIME = lambda: t["v"]

    def bump(seconds: float) -> None:
        t["v"] += seconds

    orch.ssh_run = lambda mid, script, *, dry_run: bump(50.0)  # type: ignore[assignment]

    def fail_pull(cfg2, mid, run_id, *, dry_run, phase=None):
        bump(30.0)
        raise OrchestrationError(
            FAILURE_TRANSFER,
            "rsync failed",
            phase=phase or "C0",
            run_id=run_id,
            machine_id=mid,
            remote_repo="/tmp/cognitivemachina_c0c1",
        )

    orch.pull_and_verify = fail_pull  # type: ignore[assignment]

    rc = orch.cmd_execute(cfg, ledger, ledger_path, dry_run=False, use_bundle=False)
    assert rc == 10  # transfer
    assert not any(c[:2] == ["jl", "pause"] for c in calls), "must NOT auto-pause after transfer failure"
    saved = json.loads(ledger_path.read_text())
    assert saved.get("deadline_utc"), "deadline must be preserved/set"
    # Actual elapsed charged (bootstrap+compute+fail path) — NOT estimated 1h C0
    assert saved["spent"]["gpu_seconds"] > 0
    assert saved["spent"]["gpu_seconds"] < 3600.0
    events = [e["kind"] for e in saved["events"]]
    assert "preserve_outputs_no_auto_pause" in events
    assert "billing_flush" in events

    orch._JL_LIST = orch._JL_RUN = orch._SLEEP = orch._TIME = None


def test_checksum_mismatch_does_not_pause(tmp_path: Path) -> None:
    orch = _load_orch()
    cfg = _base_cfg(tmp_path)
    ledger_path = tmp_path / "ops" / "ledger.json"
    ledger = load_ledger(ledger_path)
    calls, _, _ = _mock_jl_world(orch)
    orch._TIME = lambda: 5_000.0
    orch.ssh_run = lambda *a, **k: None  # type: ignore[assignment]

    def fail_verify(cfg2, mid, run_id, *, dry_run, phase=None):
        raise OrchestrationError(
            FAILURE_VERIFICATION,
            "SHA256 mismatch",
            phase=phase or "C0",
            run_id=run_id,
            machine_id=mid,
            remote_repo="/tmp/cognitivemachina_c0c1",
            detail={"errors": ["abc != def"]},
        )

    orch.pull_and_verify = fail_verify  # type: ignore[assignment]
    rc = orch.cmd_execute(cfg, ledger, ledger_path, dry_run=False)
    assert rc == 11
    assert not any(c[:2] == ["jl", "pause"] for c in calls)
    saved = json.loads(ledger_path.read_text())
    assert saved.get("deadline_utc")
    orch._JL_LIST = orch._JL_RUN = orch._SLEEP = orch._TIME = None


def test_successful_recovery_after_transfer_then_pause(tmp_path: Path) -> None:
    """Simulate: first run transfer-fails (no pause); second run pulls OK and pauses."""
    orch = _load_orch()
    cfg = _base_cfg(tmp_path)
    ledger_path = tmp_path / "ops" / "ledger.json"
    ledger = load_ledger(ledger_path)
    calls, world, after = _mock_jl_world(orch)

    t = {"v": 0.0}
    orch._TIME = lambda: t["v"]
    state = {"pulls": 0, "c0_local_pass": False}

    def ssh(mid, script, *, dry_run):
        t["v"] += 10.0
        assert mid == 612001

    def pull(cfg2, mid, run_id, *, dry_run, phase=None):
        t["v"] += 5.0
        state["pulls"] += 1
        if state["pulls"] == 1:
            raise OrchestrationError(
                FAILURE_TRANSFER,
                "first pull fails",
                phase=phase or "C0",
                run_id=run_id,
                machine_id=mid,
                remote_repo="/tmp/cognitivemachina_c0c1",
            )
        d = Path("runs") / run_id
        d.mkdir(parents=True, exist_ok=True)
        if "c0" in run_id:
            (d / "parity_report.json").write_text(json.dumps({"status": "PASS"}), encoding="utf-8")
            state["c0_local_pass"] = True

    orch.ssh_run = ssh  # type: ignore[assignment]
    orch.pull_and_verify = pull  # type: ignore[assignment]
    orch.read_local_c0_pass = lambda _cfg: state["c0_local_pass"]  # type: ignore[assignment]

    rc1 = orch.cmd_execute(cfg, ledger, ledger_path, dry_run=False)
    assert rc1 == 10
    assert not any(c[:2] == ["jl", "pause"] for c in calls)
    deadline = json.loads(ledger_path.read_text())["deadline_utc"]
    spent1 = json.loads(ledger_path.read_text())["spent"]["gpu_seconds"]

    # Interrupted resume: already Running under NEW id; preserve deadline + cumulative spend
    world["list"] = [dict(after, status="Running")]
    ledger2 = load_ledger(ledger_path)
    assert ledger2["deadline_utc"] == deadline
    calls.clear()
    # Operator recovered C0 artifacts locally after manual pull
    state["c0_local_pass"] = True
    c0 = Path("runs") / cfg["phases"]["C0"]["run_id"]
    c0.mkdir(parents=True, exist_ok=True)
    (c0 / "parity_report.json").write_text(json.dumps({"status": "PASS"}), encoding="utf-8")
    cfg["instance"]["machine_id"] = 612001

    rc2 = orch.cmd_execute(cfg, ledger2, ledger_path, dry_run=False)
    assert rc2 == 0
    saved = json.loads(ledger_path.read_text())
    assert saved["deadline_utc"] == deadline
    assert saved["spent"]["gpu_seconds"] > spent1
    assert any(c[:3] == ["jl", "pause", "612001"] for c in calls)
    orch._JL_LIST = orch._JL_RUN = orch._SLEEP = orch._TIME = None


def test_compute_failure_does_auto_pause(tmp_path: Path) -> None:
    orch = _load_orch()
    cfg = _base_cfg(tmp_path)
    ledger_path = tmp_path / "ops" / "ledger.json"
    ledger = load_ledger(ledger_path)
    calls, _, _ = _mock_jl_world(orch)
    t = {"v": 100.0}
    orch._TIME = lambda: t["v"]

    def boom_ssh(mid, script, *, dry_run):
        t["v"] += 40.0
        if "run_campaign" in script and "C0_parity" in script:
            raise RuntimeError("cuda OOM")

    orch.ssh_run = boom_ssh  # type: ignore[assignment]
    orch.pull_and_verify = lambda *a, **k: None  # type: ignore[assignment]
    rc = orch.cmd_execute(cfg, ledger, ledger_path, dry_run=False)
    assert rc == 7
    assert any(c[:3] == ["jl", "pause", "612001"] for c in calls)
    saved = json.loads(ledger_path.read_text())
    assert saved["spent"]["gpu_seconds"] == pytest.approx(80.0, abs=1.0)  # bootstrap + failed C0
    orch._JL_LIST = orch._JL_RUN = orch._SLEEP = orch._TIME = None


def test_billing_clock_does_not_use_phase_estimates() -> None:
    orch = _load_orch()
    led = load_ledger(Path("/nonexistent.json"))
    led["budget_ceiling_inr"] = 350.0
    clock = orch.BillingClock()
    t = {"v": 0.0}
    orch._TIME = lambda: t["v"]
    clock.start()
    t["v"] = 123.0
    delta = clock.flush(led, None, reason="test")
    assert delta == pytest.approx(123.0)
    assert led["spent"]["gpu_seconds"] == pytest.approx(123.0)
    # Not 1h / 2h estimates
    assert led["spent"]["gpu_seconds"] != 3600.0
    orch._TIME = None


def test_ceiling_still_350() -> None:
    cfg = yaml.safe_load(Path("configs/jl_c0_c1.yaml").read_text())
    assert cfg["ops"]["combined_budget_ceiling_inr"] == 350.0
