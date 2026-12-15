"""Unit tests for C0 parity tolerances & data-drift guard, manifest cost accounting, C0-C4 dry-run configs, and sha256 verification."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from scripts.verify_run import generate_checksums, verify_checksums
from xscale.manifest import build_manifest, estimate_cost
from xscale.parity import DEFAULT_CELLS, evaluate_cell_parity, load_reference
from xscale.run_campaign import (
    format_dry_run,
    load_campaign_config,
    resolve_option_specs,
    run_campaign,
)


def _fake_ref_and_result(
    cell_id: str,
    *,
    obj: str,
    pile_stitched_kl: list[float],
    ref_fit_hash: str,
    ref_pile_hash: str,
    ref_wiki_hash: str,
    delta_pile: float = 0.0,
    delta_wiki: float = 0.0,
    fit_hash_override: str | None = None,
    pile_hash_override: str | None = None,
) -> tuple[dict, dict]:
    ref = {
        "args": {"obj": obj},
        "fit_hash": ref_fit_hash,
        "flops": {"source": 1.0, "stitched": 2.0, "target": 3.0},
        "eval": {
            "pile": {
                "eval_hash": ref_pile_hash,
                "r2_heldout": 0.25,
                "cka": 0.31,
                "per_seq": {
                    "stitched": {"kl": pile_stitched_kl},
                    "source": {"kl": [0.8] * len(pile_stitched_kl)},
                },
            },
            "wiki": {
                "eval_hash": ref_wiki_hash,
                "r2_heldout": 0.22,
                "cka": 0.29,
                "per_seq": {"stitched": {"kl": [v + 0.2 for v in pile_stitched_kl]}},
            },
        },
    }
    res = {
        "cell_id": cell_id,
        "fit_hash": fit_hash_override or ref_fit_hash,
        "flops": {"source": 1.0, "stitched": 2.0, "target": 3.0},
        "eval": {
            "pile": {
                "eval_hash": pile_hash_override or ref_pile_hash,
                "r2_heldout": 0.25,
                "cka": 0.31,
                "per_seq": {
                    "stitched": {"kl": [v + delta_pile for v in pile_stitched_kl]},
                    "source": {"kl": [0.8] * len(pile_stitched_kl)},
                },
            },
            "wiki": {
                "eval_hash": ref_wiki_hash,
                "r2_heldout": 0.22,
                "cka": 0.29,
                "per_seq": {"stitched": {"kl": [v + 0.2 + delta_wiki for v in pile_stitched_kl]}},
            },
        },
    }
    return ref, res


def test_parity_data_drift_detected_and_blocks() -> None:
    kl = [2.0 + 0.05 * ((i % 5) - 2) for i in range(64)]
    ref, res = _fake_ref_and_result(
        "S70m_T410m_k12_mse_s0",
        obj="mse",
        pile_stitched_kl=kl,
        ref_fit_hash="aaa",
        ref_pile_hash="bbb",
        ref_wiki_hash="ccc",
        fit_hash_override="DRIFTED",
    )
    ev = evaluate_cell_parity("S70m_T410m_k12_mse_s0", ref, res, device="cpu")
    assert ev["failure_kind"] == "DATA_DRIFT"
    assert ev["passed"] is False


def test_parity_cpu_mse_and_gpu_kl_tolerances() -> None:
    kl = [1.5 + 0.1 * ((i % 4) - 1.5) for i in range(64)]
    # CPU MSE passes within 1e-3, fails above 1e-3
    ref_m, res_m_ok = _fake_ref_and_result(
        "S70m_T410m_k12_mse_s0",
        obj="mse",
        pile_stitched_kl=kl,
        ref_fit_hash="aaa",
        ref_pile_hash="bbb",
        ref_wiki_hash="ccc",
        delta_pile=2e-4,
    )
    assert evaluate_cell_parity("S70m_T410m_k12_mse_s0", ref_m, res_m_ok, device="cpu")["passed"]

    _, res_m_bad = _fake_ref_and_result(
        "S70m_T410m_k12_mse_s0",
        obj="mse",
        pile_stitched_kl=kl,
        ref_fit_hash="aaa",
        ref_pile_hash="bbb",
        ref_wiki_hash="ccc",
        delta_pile=5e-3,
    )
    ev_bad = evaluate_cell_parity("S70m_T410m_k12_mse_s0", ref_m, res_m_bad, device="cpu")
    assert ev_bad["passed"] is False
    assert ev_bad["failure_kind"] == "CODE_OR_NUMERICAL_DRIFT"

    # GPU KL passes <= 2% & inside seed-0 CI, fails at 3%
    ref_k, res_k_ok = _fake_ref_and_result(
        "S70m_T410m_k18_kl_s0",
        obj="kl",
        pile_stitched_kl=kl,
        ref_fit_hash="aaa",
        ref_pile_hash="bbb",
        ref_wiki_hash="ccc",
        delta_pile=0.005,
    )
    assert evaluate_cell_parity("S70m_T410m_k18_kl_s0", ref_k, res_k_ok, device="cuda")["passed"]

    _, res_k_bad = _fake_ref_and_result(
        "S70m_T410m_k18_kl_s0",
        obj="kl",
        pile_stitched_kl=kl,
        ref_fit_hash="aaa",
        ref_pile_hash="bbb",
        ref_wiki_hash="ccc",
        delta_pile=0.05,
    )
    assert evaluate_cell_parity("S70m_T410m_k18_kl_s0", ref_k, res_k_bad, device="cuda")["passed"] is False


def test_reference_cells_load_from_results() -> None:
    for cid in DEFAULT_CELLS:
        ref = load_reference(cid)
        assert ref["fit_hash"] == "33b5f0a95158"
        assert ref["eval"]["pile"]["eval_hash"] == "3f34b72b713e"
        assert ref["eval"]["wiki"]["eval_hash"] == "93c29737f75a"


def test_cost_accounting_and_manifest_rates() -> None:
    c = estimate_cost(gpu_hours=1.0, storage_gb=100.0)
    assert c["compute_inr_per_hour"] == pytest.approx(99.40, abs=1e-4)
    assert c["storage_inr_per_100gb_hour"] == pytest.approx(1.30, abs=1e-4)
    assert c["compute_inr"] == pytest.approx(99.40, abs=1e-4)
    assert c["storage_inr"] == pytest.approx(1.30, abs=1e-4)
    assert c["total_inr"] == pytest.approx(100.70, abs=1e-4)

    m = build_manifest(
        run_id="r1",
        phase="C0",
        config_obj={"k": 12},
        model_revisions={},
        dataset_revisions={},
        seeds=[0],
        device="cuda",
        dtype="float32",
        start_time_utc="2026-12-07T00:00:00Z",
        end_time_utc="2026-12-07T01:00:00Z",
        wall_seconds=3600.0,
        gpu_seconds=3600.0,
    )
    assert m["estimated_rupees"] == pytest.approx(99.40, abs=1e-3)
    assert m["estimated_total_rupees"] == pytest.approx(100.70, abs=1e-3)


def test_all_campaign_configs_proposed_and_dry_run() -> None:
    expected_counts = {
        "configs/C0_parity.yaml": [("default", 3, 100.70)],
        "configs/C1_160m_1b.yaml": [("default", 6, 201.40)],
        "configs/C2_large_pythia.yaml": [("option_24", 24, 805.60), ("option_48", 48, 1611.20)],
        "configs/C3_qwen3.yaml": [("option_1_7b", 12, 402.80), ("option_4b", 12, 503.50)],
        "configs/C4_native_gap.yaml": [("option_12", 12, 302.10), ("option_36", 36, 906.30)],
    }
    for path, exp in expected_counts.items():
        cfg = load_campaign_config(path)
        assert cfg["status"] == "proposed"
        specs = resolve_option_specs(cfg)
        assert [(s["option"], s["n_cells"], round(s["cost"]["total_inr"], 2)) for s in specs] == exp

    c0_c4 = sorted(
        p for p in Path("configs").glob("C*.yaml") if p.name[:2] in {"C0", "C1", "C2", "C3", "C4"}
    )
    txt = format_dry_run(c0_c4)
    assert "Combined C0-C4 Summary" in txt
    assert "Rs 1812.60" in txt
    assert "Rs 3323.10" in txt
    # Proposed CM2/CM3 extensions dry-run independently without changing C0–C4 rollup
    for extra in ("configs/CM2_qwen3_reduced.yaml", "configs/CM3_predictive_latent.yaml"):
        cfg = load_campaign_config(extra)
        assert cfg["status"] == "proposed"
        specs = resolve_option_specs(cfg)
        assert specs and specs[0]["n_cells"] > 0

    # Multi-option PENDING-PI configs must refuse execution unless --option is explicitly provided
    for p in ["configs/C2_large_pythia.yaml", "configs/C3_qwen3.yaml", "configs/C4_native_gap.yaml"]:
        with pytest.raises(ValueError, match="PENDING-PI options"):
            run_campaign(p, device="cpu")


def test_sha256_verify_roundtrip_and_tamper(tmp_path: Path) -> None:
    (tmp_path / "cells").mkdir()
    p = tmp_path / "cells" / "c0.json"
    p.write_text(json.dumps({"ok": True}))
    (tmp_path / "manifest.json").write_text(json.dumps({"run_id": "test"}))

    generate_checksums(tmp_path)
    ok, errs = verify_checksums(tmp_path)
    assert ok and not errs

    # Tamper with file -> verification must fail
    p.write_text(json.dumps({"ok": False}))
    ok2, errs2 = verify_checksums(tmp_path)
    assert not ok2
    assert any("CORRUPT" in e for e in errs2)


def test_verify_run_cli_exit_code(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text("{}")
    generate_checksums(tmp_path)
    r = subprocess.run(
        ["uv", "run", "python", "scripts/verify_run.py", str(tmp_path), "--verify"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
