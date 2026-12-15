"""Tests: resume ID transition, pause path, dry-run ledger isolation, mocked e2e."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from xscale.jl_instance import (
    extract_machine_id,
    is_legitimate_id_transition,
    parse_resume_json,
    resolve_post_resume,
    wait_until_paused,
)
from xscale.ops_ledger import load_ledger, remaining_budget_inr


def _load_orch():
    spec = importlib.util.spec_from_file_location(
        "jl_c0_c1_orchestrate", "scripts/jl_c0_c1_orchestrate.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_resume_json_and_extract_id() -> None:
    raw = '{"machine_id": 612001, "status": "Running", "name": "rc-e4", "storage_gb": 350}'
    d = parse_resume_json(raw)
    assert extract_machine_id(d) == 612001
    # Nested + noisy prefix
    noisy = 'log line\n{"data": {"new_machine_id": 612001}}\n'
    assert extract_machine_id(parse_resume_json(noisy)) == 612001


def test_legitimate_transition_611230_to_612001() -> None:
    before = {
        "machine_id": 611230,
        "name": "cm-c0c1",
        "storage_gb": 100,
        "region": "IN",
        "gpu_type": "A30",
        "status": "Paused",
    }
    after = {
        "machine_id": 612001,
        "name": "cm-c0c1",
        "storage_gb": 100,
        "region": "IN",
        "gpu_type": "A100",
        "status": "Running",
    }
    ok, errs = is_legitimate_id_transition(before, after, old_id=611230, new_id=612001)
    assert ok, errs

    # Unrelated machine (different name) refused
    bad = dict(after, name="someone-else")
    ok2, errs2 = is_legitimate_id_transition(before, bad, old_id=611230, new_id=612001)
    assert ok2 is False
    assert any("name mismatch" in e for e in errs2)


def test_resolve_post_resume_polls_new_id() -> None:
    before = {
        "machine_id": 611230,
        "name": "cm-c0c1",
        "storage_gb": 100,
        "region": "IN",
        "gpu_type": "A30",
        "status": "Paused",
    }
    state = {"n": 0}

    def list_fn() -> list[dict[str, Any]]:
        state["n"] += 1
        if state["n"] < 2:
            return [{"machine_id": 612001, "name": "cm-c0c1", "storage_gb": 100, "region": "IN", "gpu_type": "A100", "status": "Starting"}]
        return [{"machine_id": 612001, "name": "cm-c0c1", "storage_gb": 100, "region": "IN", "gpu_type": "A100", "status": "Running"}]

    sleeps: list[float] = []

    inst = resolve_post_resume(
        old_id=611230,
        before=before,
        resume_payload={"machine_id": 612001},
        list_fn=list_fn,
        sleep_fn=sleeps.append,
        timeout_s=30,
    )
    assert int(inst["machine_id"]) == 612001
    assert sleeps  # polled at least once


def test_wait_until_paused_path() -> None:
    state = {"n": 0}

    def list_fn() -> list[dict[str, Any]]:
        state["n"] += 1
        st = "Running" if state["n"] < 2 else "Paused"
        return [{"machine_id": 612001, "name": "cm-c0c1", "status": st, "storage_gb": 100, "region": "IN"}]

    sleeps: list[float] = []
    inst = wait_until_paused(612001, list_fn=list_fn, sleep_fn=sleeps.append, timeout_s=30)
    assert inst["status"] == "Paused"


def test_dry_run_does_not_write_ledger_or_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    orch = _load_orch()
    ledger_dir = tmp_path / "ops"
    ledger_dir.mkdir()
    cfg_path = tmp_path / "cfg.yaml"
    cfg = yaml.safe_load(Path("configs/jl_c0_c1.yaml").read_text())
    cfg["ops"]["ledger_dir"] = str(ledger_dir)
    cfg["ops"]["combined_budget_ceiling_inr"] = 350.0
    cfg["instance"]["machine_id"] = 611230
    cfg_path.write_text(yaml.dump(cfg), encoding="utf-8")

    # No live ledger file yet
    assert not (ledger_dir / "ledger.json").exists()
    rc = orch.main(["--execute", "--config", str(cfg_path), "--machine-id", "611230"])
    assert rc == 0
    # Dry-run must not create/mutate live ledger
    assert not (ledger_dir / "ledger.json").exists()


def test_all_inclusive_ceiling_350_scenarios() -> None:
    orch = _load_orch()
    cfg = yaml.safe_load(Path("configs/jl_c0_c1.yaml").read_text())
    assert cfg["ops"]["combined_budget_ceiling_inr"] == 350.0
    for gb in (100.0, 150.0, 350.0):
        est = orch.estimate_deployment(cfg, gb)
        assert "costs_all_inclusive" in est
        assert est["ceiling_inr"] == 350.0
        # All-inclusive is the binding check
        assert "all_inclusive_within_ceiling" in est
        assert est["gpu_hours_all_inclusive"] > est["gpu_hours_science"]
    # fresh 100GB must fit
    est100 = orch.estimate_deployment(cfg, 100.0)
    assert est100["all_inclusive_within_ceiling"] is True
    # 350GB may or may not fit depending on overhead — record truth
    est350 = orch.estimate_deployment(cfg, 350.0)
    assert "existing_350gb_611230" in est350["scenarios"]


def test_mocked_e2e_resume_id_transition_and_pause(tmp_path: Path) -> None:
    orch = _load_orch()
    ledger_path = tmp_path / "ledger.json"
    ledger = load_ledger(ledger_path)
    ledger["budget_ceiling_inr"] = 350.0

    before = {
        "machine_id": 611230,
        "name": "cm-c0c1",
        "storage_gb": 100,
        "region": "IN",
        "gpu_type": "A30",
        "status": "Paused",
    }
    after = {
        "machine_id": 612001,
        "name": "cm-c0c1",
        "storage_gb": 100,
        "region": "IN",
        "gpu_type": "A100",
        "status": "Running",
    }
    paused = dict(after, status="Paused")
    world = {"phase": "pre", "list": [before]}

    def list_fn() -> list[dict[str, Any]]:
        return list(world["list"])

    calls: list[list[str]] = []

    def jl_run(cmd: list[str], check: bool = True, capture: bool = True):
        calls.append(cmd)
        if cmd[:2] == ["jl", "resume"]:
            world["list"] = [after]
            out = json.dumps({"machine_id": 612001, "status": "Running", "name": "cm-c0c1", "storage_gb": 100, "region": "IN", "gpu_type": "A100"})
            return __import__("subprocess").CompletedProcess(cmd, 0, stdout=out, stderr="")
        if cmd[:2] == ["jl", "pause"]:
            assert cmd[2] == "612001", "pause must use NEW machine id"
            world["list"] = [paused]
            return __import__("subprocess").CompletedProcess(cmd, 0, stdout='{"status":"Paused"}', stderr="")
        if cmd[:2] == ["jl", "ssh"]:
            return __import__("subprocess").CompletedProcess(cmd, 0, stdout="ssh -p 22 user@host", stderr="")
        return __import__("subprocess").CompletedProcess(cmd, 0, stdout="{}", stderr="")

    orch._JL_LIST = list_fn
    orch._JL_RUN = jl_run
    orch._SLEEP = lambda _s: None
    orch.project_env_checks = lambda _cfg: []  # type: ignore[assignment]

    cfg = yaml.safe_load(Path("configs/jl_c0_c1.yaml").read_text())
    cfg["instance"]["machine_id"] = 611230
    cfg["instance"]["allow_reuse_cr_instance"] = True
    cfg["instance"]["refuse_cr_names"] = []
    cfg["remote"]["predownload_models_on_bootstrap"] = False
    ssh_log: list[int] = []

    def fake_ssh(mid: int, script: str, *, dry_run: bool) -> None:
        ssh_log.append(mid)
        assert mid == 612001

    def fake_pull(cfg2, mid, run_id, *, dry_run, phase=None):
        assert mid == 612001
        d = Path("runs") / run_id
        d.mkdir(parents=True, exist_ok=True)
        if run_id.startswith("c0"):
            (d / "parity_report.json").write_text(json.dumps({"status": "PASS"}), encoding="utf-8")

    orch.ssh_run = fake_ssh  # type: ignore[assignment]
    orch.pull_and_verify = fake_pull  # type: ignore[assignment]

    c0_dir = Path("runs") / cfg["phases"]["C0"]["run_id"]
    c0_dir.mkdir(parents=True, exist_ok=True)
    (c0_dir / "parity_report.json").write_text(json.dumps({"status": "PASS"}), encoding="utf-8")

    rc = orch.cmd_execute(cfg, ledger, ledger_path, dry_run=False, use_bundle=False)
    assert rc == 0
    saved = json.loads(ledger_path.read_text())
    assert saved["instance"]["machine_id"] == 612001
    assert 611230 in saved["instance"]["id_lineage"]
    assert 612001 in saved["instance"]["id_lineage"]
    # Pause issued against new ID
    assert any(c[:3] == ["jl", "pause", "612001"] for c in calls)
    # SSH used new ID
    assert all(m == 612001 for m in ssh_log)
    # Budget ledger persisted (live path)
    assert remaining_budget_inr(saved) <= 350.0

    # cleanup hooks
    orch._JL_LIST = None
    orch._JL_RUN = None
    orch._SLEEP = None


def test_c0_gate_uses_artifact_not_stale_ledger(tmp_path: Path) -> None:
    orch = _load_orch()
    run_id = "c0_parity_v1_1"
    d = tmp_path / run_id
    d.mkdir()
    (d / "parity_report.json").write_text(json.dumps({"status": "FAIL"}), encoding="utf-8")
    # Point ROOT temporarily — use read_c0_parity_status directly
    assert orch.read_c0_parity_status(d) == "FAIL"
    (d / "parity_report.json").write_text(json.dumps({"status": "PASS", "passed": True}), encoding="utf-8")
    assert orch.read_c0_parity_status(d) == "PASS"


def test_plan_exit_code_all_inclusive() -> None:
    orch = _load_orch()
    rc = orch.main(["--plan", "--config", "configs/jl_c0_c1.yaml", "--storage-gb", "100"])
    assert rc == 0


def test_config_refuses_cm2_and_ceiling_350() -> None:
    cfg = yaml.safe_load(Path("configs/jl_c0_c1.yaml").read_text())
    assert cfg["ops"]["do_not_auto_start_cm2"] is True
    assert cfg["ops"]["combined_budget_ceiling_inr"] == 350.0
    assert cfg["ops"]["ops_overhead_hours"] >= 0.35
