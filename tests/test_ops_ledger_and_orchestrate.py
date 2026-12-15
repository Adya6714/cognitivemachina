"""CPU tests: persistent ops ledger, resume provenance, orchestrator plan mode."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from xscale.dissociation import d_k, prespecified_geo_func_contrast
from xscale.ops_ledger import (
    add_usage,
    dual_cost_table,
    ensure_deadline,
    load_ledger,
    register_completed_cell,
    remaining_budget_inr,
    save_ledger,
    validate_resumable_cell,
    would_exceed,
)
from xscale.run_campaign import _cell_config_fingerprint, _validate_skip_or_raise


def test_budget_does_not_reset_on_reload(tmp_path: Path) -> None:
    path = tmp_path / "ledger.json"
    led = load_ledger(path)
    led["budget_ceiling_inr"] = 320.0
    add_usage(led, gpu_seconds=3600.0)  # 1h
    save_ledger(led, path)
    spent = led["spent"]["total_inr_conservative"]
    assert spent > 0

    led2 = load_ledger(path)
    assert led2["spent"]["gpu_seconds"] == 3600.0
    rem_before = remaining_budget_inr(led2)
    add_usage(led2, gpu_seconds=1800.0)
    assert remaining_budget_inr(led2) < rem_before
    assert led2["spent"]["gpu_seconds"] == 5400.0


def test_deadline_persistent_across_resume(tmp_path: Path) -> None:
    path = tmp_path / "ledger.json"
    led = load_ledger(path)
    led["budget_ceiling_inr"] = 320.0
    d1 = ensure_deadline(led, max_wall_hours=4.0)
    save_ledger(led, path)
    led2 = load_ledger(path)
    d2 = ensure_deadline(led2, max_wall_hours=99.0)
    assert d1 == d2


def test_would_exceed_and_dual_costs() -> None:
    led = load_ledger(Path("/nonexistent/ledger.json"))
    led["budget_ceiling_inr"] = 50.0
    led["planning_compute_inr_per_hour"] = 99.40
    proj = would_exceed(led, projected_gpu_seconds=3600.0)
    assert proj["would_exceed_budget"] is True
    table = dual_cost_table(3.25, storage_gb=350.0)
    assert "catalogue_ex_gst" in table
    assert "catalogue_plus_gst" in table
    assert "conservative_planning" in table
    assert table["catalogue_plus_gst"]["total_inr"] > table["catalogue_ex_gst"]["total_inr"]
    # 350GB storage costs more than 100GB
    t100 = dual_cost_table(1.0, storage_gb=100.0)
    t350 = dual_cost_table(1.0, storage_gb=350.0)
    assert t350["storage_inr"] > t100["storage_inr"]


def test_validate_resumable_cell_hash_mismatch(tmp_path: Path) -> None:
    cell_path = tmp_path / "cell.json"
    payload = {
        "args": {"src": "S:160m", "tgt": "1b", "k": 12, "obj": "kl", "seed": 0, "method": "stitch"},
        "fit_hash": "abc",
        "revisions": {"src": "50f5173d932e8e61f858120bcb800b97af589f46", "tgt": "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2"},
        "manifest": {"git_commit": "deadbeef"},
    }
    cell_path.write_text(json.dumps(payload), encoding="utf-8")
    led = load_ledger(tmp_path / "ledger.json")
    register_completed_cell(
        led,
        run_id="r1",
        cell_id="c1",
        cell_path=cell_path,
        config_hash="cfg",
        git_commit="deadbeef",
        model_revisions={"src": {"revision": "50f5173d932e8e61f858120bcb800b97af589f46"}},
        fit_hash="abc",
        eval_hashes={},
    )
    # Tamper file
    payload["fit_hash"] = "TAMPERED"
    cell_path.write_text(json.dumps(payload), encoding="utf-8")
    ok, errors = validate_resumable_cell(
        led,
        run_id="r1",
        cell_id="c1",
        cell_path=cell_path,
        expected_config_hash="cfg",
        expected_git_commit="deadbeef",
        expected_model_revisions={"src": {"revision": "50f5173d932e8e61f858120bcb800b97af589f46"}},
        expected_fit_hash="abc",
    )
    assert ok is False
    assert any("hash" in e or "fit_hash" in e for e in errors)


def test_skip_validation_config_mismatch(tmp_path: Path) -> None:
    cell_path = tmp_path / "S160m_T1b_k12_kl_s0.json"
    cell_path.write_text(
        json.dumps(
            {
                "args": {"src": "S:160m", "tgt": "1b", "k": 12, "obj": "kl", "seed": 0, "method": "stitch"},
                "fit_hash": "33b5f0a95158",
            }
        ),
        encoding="utf-8",
    )
    led = load_ledger(tmp_path / "ledger.json")
    cell = {
        "cell_id": "S160m_T1b_k12_kl_s0",
        "src": "S:160m",
        "tgt": "1b",
        "k": 16,  # mismatch vs file
        "obj": "kl",
        "method": "stitch",
        "seed": 0,
    }
    with pytest.raises(RuntimeError, match="provenance"):
        _validate_skip_or_raise(
            ledger=led,
            run_id="c1_test",
            cell=cell,
            out_path=cell_path,
            git_commit=None,
        )


def test_cell_config_fingerprint_stable() -> None:
    cell = {
        "src": "S:160m",
        "tgt": "1b",
        "k": 12,
        "obj": "kl",
        "method": "stitch",
        "seed": 0,
        "n_fit": 512,
        "n_eval": 64,
        "seq": 128,
        "steps": 200,
        "lr": 3e-3,
        "batch_size": 8,
    }
    assert _cell_config_fingerprint(cell) == _cell_config_fingerprint(dict(cell))


def test_prespecified_d12_contrast() -> None:
    depths = [12, 16]
    assert d_k(1.0, 0.8) == pytest.approx(0.2)
    per_seed = [
        {"seed": 0, "depths": depths, "cka": [0.4, 0.6], "r2": [0.3, 0.5], "kl": [0.9, 1.1]},
        {"seed": 1, "depths": depths, "cka": [0.45, 0.55], "r2": [0.3, 0.5], "kl": [0.95, 1.05]},
        {"seed": 2, "depths": depths, "cka": [0.5, 0.5], "r2": [0.3, 0.5], "kl": [1.0, 0.9]},
    ]
    out = prespecified_geo_func_contrast(
        per_seed, geometric_k=16, functional_k=12, predeclared_depths=depths
    )
    assert out["n_seeds"] == 3
    assert out["mean_D"] is not None
    # seed0: D12 = 1.1 - 0.9 = 0.2
    assert out["seed_D_values"][0] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        prespecified_geo_func_contrast(
            per_seed, geometric_k=24, functional_k=12, predeclared_depths=depths
        )


def test_orchestrator_plan_exits_zero() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "jl_c0_c1_orchestrate", "scripts/jl_c0_c1_orchestrate.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--plan", "--config", "configs/jl_c0_c1.yaml"]) == 0


def test_orchestrator_refuses_cm2_flag_in_config() -> None:
    import yaml

    cfg = yaml.safe_load(Path("configs/jl_c0_c1.yaml").read_text())
    assert cfg["ops"]["do_not_auto_start_cm2"] is True
    assert cfg["ops"]["require_c0_pass_before_c1"] is True
    assert cfg["ops"]["combined_budget_ceiling_inr"] == 350.0
    assert cfg["ops"]["planning_compute_inr_per_hour"] == 99.40
