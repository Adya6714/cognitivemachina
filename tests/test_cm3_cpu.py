"""CPU tests for CM3 predictive reference and C4 cached analyzer (no large weight downloads)."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from xscale.analyze_c4_cached import analyze_native_gap, to_markdown
from xscale.c4_methods import make_shuffled_permutation
from xscale.cm3_predictive import (
    PROGRAMME_CONDITION_MAP,
    anti_collapse,
    drafting_breakeven,
    run_cm3_cpu_pilot,
)


def test_cm3_cpu_pilot_runs_all_conditions() -> None:
    out = run_cm3_cpu_pilot(n=8, t=8, d_src=16, d_tgt=24, vocab=32, d_lat=24, steps=5, seed=0)
    names = {c["condition"] for c in out["conditions"]}
    assert {"A_mse_hidden", "B_kl_output", "C_jepa_latent", "D_combined", "E_native_source", "F_draft_head"} <= names
    assert out["breakeven_example"]["cost_per_token_spec"] > 0
    assert out["programme_condition_map"]["A_native_source_drafting"] == "E_native_source"
    assert PROGRAMME_CONDITION_MAP["E_jepa_latent_prediction"] == "C_jepa_latent"
    for c in out["conditions"]:
        if c["anti_collapse"] is not None:
            assert "collapsed" in c["anti_collapse"]


def test_anti_collapse_detects_near_zero_std() -> None:
    pred = torch.zeros(4, 8, 16)
    tgt = torch.randn(4, 8, 16)
    stats = anti_collapse(pred, tgt, std_floor=1e-3)
    assert stats.collapsed is True


def test_breakeven_includes_verify_cost() -> None:
    be = drafting_breakeven(100.0, 20.0, 80.0, tokens_per_call_spec=2.0)
    # (20 + 80*2)/2 = 90  vs target 100 → beats
    assert be["beats_target"] == 1.0
    be2 = drafting_breakeven(100.0, 50.0, 90.0, tokens_per_call_spec=1.2)
    assert be2["beats_target"] == 0.0


def test_c4_shuffled_permutation_not_identity() -> None:
    perm = make_shuffled_permutation(16, seed=0)
    assert perm.shape == (16,)
    assert not torch.equal(perm, torch.arange(16))


def test_c4_cached_analyzer_on_repo_results() -> None:
    root = Path(__file__).resolve().parents[1]
    results = root / "results" / "E1"
    if not results.exists():
        return
    report = analyze_native_gap(results)
    assert report["n_primary_cells"] == 16
    assert report["native_beats_stitch_all"] is True
    md = to_markdown(report)
    assert "native beats stitch" in md
    assert "klsrc" in md.lower() or "Train-to-source" in md


def test_cm3_summary_json_serializable(tmp_path: Path) -> None:
    out = run_cm3_cpu_pilot(n=4, t=4, d_src=8, d_tgt=12, vocab=16, d_lat=12, steps=2, seed=1)
    path = tmp_path / "cm3.json"
    path.write_text(json.dumps(out), encoding="utf-8")
    assert path.stat().st_size > 0
