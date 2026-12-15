"""CPU tests: dissociation statistics, billing configurability, CM2 required controls."""
from __future__ import annotations

from pathlib import Path

from xscale.dissociation import peak_depths, seed_level_dissociation
from xscale.manifest import billing_snapshot, estimate_cost, reload_billing
from xscale.run_campaign import load_campaign_config, resolve_option_specs


def test_peak_depths_and_seed_dissociation() -> None:
    depths = [7, 14, 21, 28]
    peaks = peak_depths(depths, cka=[0.2, 0.3, 0.25, 0.5], r2=[0.1, 0.2, 0.3, 0.4], kl=[1.2, 1.0, 0.9, 1.1])
    assert peaks["peak_cka_k"] == 28
    assert peaks["best_function_k"] == 21
    assert peaks["peak_r2_k"] == 28

    per_seed = [
        {"seed": 0, "depths": depths, "cka": [0.2, 0.3, 0.25, 0.5], "r2": [0.1, 0.2, 0.3, 0.4], "kl": [1.2, 1.0, 0.9, 1.1]},
        {"seed": 1, "depths": depths, "cka": [0.2, 0.3, 0.25, 0.55], "r2": [0.1, 0.2, 0.35, 0.4], "kl": [1.3, 1.1, 0.95, 1.0]},
        {"seed": 2, "depths": depths, "cka": [0.2, 0.3, 0.4, 0.45], "r2": [0.1, 0.2, 0.3, 0.5], "kl": [1.1, 0.85, 1.0, 1.05]},
    ]
    out = seed_level_dissociation(per_seed, predeclared_depths=depths)
    assert out["n_seeds"] == 3
    assert out["not_model_replication"] is True
    assert 0.0 <= out["dissociated_fraction"] <= 1.0


def test_billing_default_catalogue_plus_gst() -> None:
    reload_billing()
    snap = billing_snapshot()
    assert snap["gst_included_in_catalogue"] is False
    cost = estimate_cost(1.0, storage_gb=100.0)
    assert abs(float(cost["compute_inr_per_hour"]) - 99.40) < 1e-6
    assert cost["billing_mode"] == "catalogue_plus_gst"
    assert abs(float(cost["total_inr"]) - (99.40 + 1.30)) < 1e-6


def test_billing_env_inclusive_override(monkeypatch) -> None:
    monkeypatch.setenv("CM_GST_INCLUDED_IN_CATALOGUE", "1")
    monkeypatch.setenv("CM_COMPUTE_BASE_INR_PER_HOUR", "84.24")
    snap = reload_billing()
    assert snap["gst_included_in_catalogue"] is True
    cost = estimate_cost(1.0, storage_gb=0.0)
    assert abs(float(cost["compute_inr_per_hour"]) - 84.24) < 1e-6
    monkeypatch.delenv("CM_GST_INCLUDED_IN_CATALOGUE", raising=False)
    monkeypatch.delenv("CM_COMPUTE_BASE_INR_PER_HOUR", raising=False)
    reload_billing()


def test_cm2_required_shuffled_controls_expand() -> None:
    cfg = load_campaign_config("configs/CM2_qwen3_reduced.yaml")
    specs = resolve_option_specs(cfg, option="option_1_7b")
    assert len(specs) == 1
    cells = specs[0]["cells"]
    assert specs[0]["n_cells"] == 14
    methods = {c["method"] for c in cells}
    assert methods == {"stitch", "shuffled_control"}
    shuffled = [c for c in cells if c["method"] == "shuffled_control"]
    assert len(shuffled) == 2
    assert {c["k"] for c in shuffled} == {21, 28}
    assert specs[0]["within_ceiling"] is True
    assert float(specs[0]["cost"]["total_inr"]) <= 500.0


def test_c0_c1_combined_under_350() -> None:
    c0 = resolve_option_specs(load_campaign_config("configs/C0_parity.yaml"))[0]
    c1 = resolve_option_specs(load_campaign_config("configs/C1_160m_1b.yaml"))[0]
    total = float(c0["cost"]["total_inr"]) + float(c1["cost"]["total_inr"])
    assert total <= 350.0
    assert Path("configs/billing.yaml").exists()
    assert float(load_campaign_config("configs/C0_parity.yaml")["combined_c0_c1_ceiling_inr"]) == 350.0
