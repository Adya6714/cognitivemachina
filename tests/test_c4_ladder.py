"""CPU tests for C4 native-source gap ladder (no weight downloads)."""
from __future__ import annotations

import torch

from xscale.c4_ladder import (
    build_ladder_report,
    incremental_compute_table,
    lowrank_vs_affine_capacity,
    residual_rms_diagnostics,
    temperature_calibration,
)


def test_temperature_calibration_uses_grid_and_freezes_rule() -> None:
    g = torch.Generator().manual_seed(1)
    ls = torch.randn(40, 16, generator=g)
    lt = ls + 0.2 * torch.randn(40, 16, generator=g)
    out = temperature_calibration(ls[:20], lt[:20])
    assert "best" in out and "tau" in out["best"]
    assert out["rule"].startswith("fit τ on calibration only")
    assert len(out["curve"]) >= 3


def test_rms_scale_can_reduce_mse() -> None:
    g = torch.Generator().manual_seed(2)
    n = torch.randn(32, 8, generator=g)
    m = n * 0.4
    d = residual_rms_diagnostics(m, n)
    assert d["scale_helps"] is True
    assert d["mse_after_rms_scale"] < d["mse_raw"]


def test_lowrank_and_ladder_report() -> None:
    g = torch.Generator().manual_seed(3)
    x = torch.randn(40, 10, generator=g)
    y = x @ torch.randn(10, 12, generator=g)
    lr = lowrank_vs_affine_capacity(x, y, rank=3)
    assert "mse_affine" in lr and "mse_lowrank_r" in lr
    rep = build_ladder_report()
    assert rep["status"] == "cpu_ladder_ready"
    assert rep["gpu_authorised"] is False
    rows = incremental_compute_table()
    assert rows[0]["gpu_hours"] == 0.0
    assert rows[-1]["cumulative_gpu_hours"] >= rows[-2]["gpu_hours"]


def test_incremental_compute_option12_is_three_hours() -> None:
    rows = {r["name"]: r for r in incremental_compute_table()}
    assert rows["C4_option_12_full"]["gpu_hours"] == 3.0
    assert rows["shuffled_baselines_gpu"]["gpu_hours"] == 1.0
