"""CM2 CPU preflight and dry orchestration (no weight downloads)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import yaml

from xscale.cm2_preflight import (
    all_inclusive_cost,
    build_report,
    expand_option_1_7b,
    pinned_pair,
    validate_scientific_design,
)
from xscale.dissociation import prespecified_geo_func_contrast
from xscale.run_campaign import load_campaign_config, resolve_option_specs


def test_cm2_fourteen_cells_and_shuffled() -> None:
    exp = expand_option_1_7b()
    assert exp["n_cells"] == 14
    assert exp["n_stitch"] == 12
    assert exp["n_shuffled"] == 2
    assert validate_scientific_design(exp) == []
    assert exp["within_ceiling"] is True


def test_cm2_pinned_revisions() -> None:
    pair = pinned_pair()
    assert pair["src"]["revision"].startswith("c1899de")
    assert pair["tgt"]["revision"].startswith("70d244c")
    assert pair["chat_template_policy"] == "disabled_for_cm2_fit_eval"


def test_cm2_all_inclusive_under_500() -> None:
    cost = all_inclusive_cost(4.7, 0.25, 100.0, 500.0)
    assert cost["within_ceiling"] is True
    assert cost["costs"]["conservative_planning"]["total_inr"] <= 500.0
    rep = build_report()
    assert rep["design_ok"] is True
    assert rep["all_inclusive_cost"]["within_ceiling"] is True
    assert rep["do_not_auto_start_after_c1"] is True


def test_cm2_prespecified_contrast_no_posthoc() -> None:
    depths = [7, 14, 21, 28]
    per = [
        {"seed": 0, "depths": depths, "cka": [0.2, 0.3, 0.35, 0.5], "r2": [0.1, 0.2, 0.25, 0.4], "kl": [1.1, 0.95, 0.8, 0.9]},
        {"seed": 1, "depths": depths, "cka": [0.2, 0.3, 0.4, 0.45], "r2": [0.1, 0.2, 0.3, 0.35], "kl": [1.0, 0.9, 0.85, 0.88]},
        {"seed": 2, "depths": depths, "cka": [0.25, 0.3, 0.38, 0.48], "r2": [0.1, 0.2, 0.28, 0.4], "kl": [1.05, 0.92, 0.82, 0.91]},
    ]
    out = prespecified_geo_func_contrast(per, geometric_k=28, functional_k=21, predeclared_depths=depths)
    assert out["n_seeds"] == 3
    assert "post-hoc" in out["rule"].lower() or "Do not claim" in out["rule"]


def test_cm2_ops_config() -> None:
    cfg = yaml.safe_load(Path("configs/jl_cm2.yaml").read_text())
    assert cfg["ops"]["combined_budget_ceiling_inr"] == 500.0
    assert cfg["do_not_auto_start_after_c1"] is True
    assert cfg["ops"]["ops_overhead_hours"] == 0.25


def test_cm2_orchestrator_plan() -> None:
    spec = importlib.util.spec_from_file_location(
        "jl_cm2_orchestrate", "scripts/jl_cm2_orchestrate.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--plan", "--config", "configs/jl_cm2.yaml", "--storage-gb", "100"]) == 0


def test_cm2_campaign_dry_run_option() -> None:
    cfg = load_campaign_config("configs/CM2_qwen3_reduced.yaml")
    sp = resolve_option_specs(cfg, option="option_1_7b")[0]
    assert sp["n_cells"] == 14
    assert Path("prereg/CM2_FREEZE_PACK_proposed.md").exists()
