"""C4 native-source gap experimental ladder (CPU-first; no weight downloads).

Implements cheapest decisive steps that do not require cloud GPU:
  1) consume cached E1 gap analysis
  2) temperature calibration on calibration-split logits only
  3–6) synthetic diagnostics for head/norm/low-rank/nonlinear capacity
  7–9) underfit / shuffled / native comparison contracts

GPU steps remain in configs/C4_native_gap.yaml and are NOT executed here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from xscale.analyze_c4_cached import analyze_native_gap
from xscale.c4_methods import make_shuffled_permutation
from xscale.ops_ledger import dual_cost_table

REPO = Path(__file__).resolve().parents[1]


def temperature_calibration(
    logits_src: torch.Tensor,
    logits_tgt: torch.Tensor,
    *,
    taus: list[float] | None = None,
) -> dict[str, Any]:
    """Grid-search τ on calibration logits only: minimize mean KL(p_T || softmax(l_S/τ)).

    logits_*: [N, V] float tensors. Do NOT pass evaluation-set logits into this search.
    """
    taus = taus or [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]
    lp_t = F.log_softmax(logits_tgt.float(), dim=-1)
    p_t = lp_t.exp()
    best = {"tau": 1.0, "kl": float("inf")}
    curve = []
    for tau in taus:
        lq = F.log_softmax(logits_src.float() / float(tau), dim=-1)
        kl = float((p_t * (lp_t - lq)).sum(-1).mean().item())
        curve.append({"tau": tau, "kl": kl})
        if kl < best["kl"]:
            best = {"tau": tau, "kl": kl}
    # Hold-out check must be performed by caller on untouched eval logits with frozen best τ
    return {"best": best, "curve": curve, "rule": "fit τ on calibration only; freeze before eval"}


def residual_rms_diagnostics(mapped: torch.Tensor, native: torch.Tensor) -> dict[str, float]:
    """Hidden-state norm / scale mismatch probe (CPU tensors)."""
    m = mapped.float().reshape(-1, mapped.shape[-1])
    n = native.float().reshape(-1, native.shape[-1])
    rms_m = float(m.pow(2).mean().sqrt().item())
    rms_n = float(n.pow(2).mean().sqrt().item())
    scale = rms_n / max(rms_m, 1e-8)
    corrected = m * scale
    mse_raw = float(((m - n) ** 2).mean().item())
    mse_scaled = float(((corrected - n) ** 2).mean().item())
    return {
        "rms_mapped": rms_m,
        "rms_native": rms_n,
        "scale_to_match": scale,
        "mse_raw": mse_raw,
        "mse_after_rms_scale": mse_scaled,
        "scale_helps": mse_scaled < mse_raw,
    }


def lowrank_vs_affine_capacity(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    rank: int = 8,
) -> dict[str, float]:
    """Compare full affine least-squares vs low-rank (PCA on X) fit MSE on held-out rows."""
    # x,y: [N,d]
    n = x.shape[0]
    n_fit = max(n // 2, 4)
    xf, yf = x[:n_fit].double(), y[:n_fit].double()
    xe, ye = x[n_fit:].double(), y[n_fit:].double()
    # Affine: Y ≈ X W + b
    ones = torch.ones(xf.shape[0], 1, dtype=xf.dtype)
    A = torch.cat([xf, ones], dim=1)
    Wb, *_ = torch.linalg.lstsq(A, yf, rcond=None)
    Ae = torch.cat([xe, torch.ones(xe.shape[0], 1, dtype=xe.dtype)], dim=1)
    pred_aff = Ae @ Wb
    mse_aff = float(((pred_aff - ye) ** 2).mean().item())
    # Low-rank: project X to r PCs then affine
    r = min(rank, xf.shape[1])
    _, _, v = torch.pca_lowrank(xf, q=r)
    xf_r = xf @ v
    xe_r = xe @ v
    Ar = torch.cat([xf_r, ones], dim=1)
    Wb_r, *_ = torch.linalg.lstsq(Ar, yf, rcond=None)
    Aer = torch.cat([xe_r, torch.ones(xe.shape[0], 1, dtype=xe.dtype)], dim=1)
    pred_lr = Aer @ Wb_r
    mse_lr = float(((pred_lr - ye) ** 2).mean().item())
    return {"mse_affine": mse_aff, "mse_lowrank_r": mse_lr, "rank": float(r)}


def nonlinear_mlp_probe(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    hidden: int = 32,
    steps: int = 50,
    lr: float = 1e-2,
) -> dict[str, float]:
    """Tiny MLP capacity-matched probe (parameter count logged). CPU only."""
    d_in, d_out = x.shape[-1], y.shape[-1]
    model = torch.nn.Sequential(
        torch.nn.Linear(d_in, hidden),
        torch.nn.GELU(),
        torch.nn.Linear(hidden, d_out),
    )
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = x.shape[0]
    n_fit = max(n // 2, 4)
    xf, yf = x[:n_fit].float(), y[:n_fit].float()
    xe, ye = x[n_fit:].float(), y[n_fit:].float()
    for _ in range(steps):
        opt.zero_grad()
        loss = F.mse_loss(model(xf), yf)
        loss.backward()
        opt.step()
    with torch.no_grad():
        mse = float(F.mse_loss(model(xe), ye).item())
    return {"mse_mlp_heldout": mse, "n_parameters": float(n_params), "steps": float(steps)}


def incremental_compute_table() -> list[dict[str, Any]]:
    """Exact incremental compute requirements for the C4 ladder."""
    # Rates from billing.yaml defaults
    plan = 99.40
    rows = [
        {"step": 1, "name": "cached_E1_gap_tables", "gpu_hours": 0.0, "notes": "analyze_c4_cached on results/E1"},
        {"step": 2, "name": "temperature_calibration_cpu", "gpu_hours": 0.0, "notes": "τ grid on calib logits only"},
        {"step": 3, "name": "output_head_klsrc_digest", "gpu_hours": 0.0, "notes": "from existing klsrc JSON"},
        {"step": 4, "name": "rms_scale_correction_cpu", "gpu_hours": 0.0, "notes": "needs maps/tensors if regenerated locally"},
        {"step": 5, "name": "lowrank_algebra_cpu", "gpu_hours": 0.0, "notes": "synthetic / tiny tensors"},
        {"step": 6, "name": "nonlinear_mlp_cpu_probe", "gpu_hours": 0.0, "notes": "not a 410m claim"},
        {"step": 7, "name": "convergence_underfit_from_R1", "gpu_hours": 0.0, "notes": "long cells already cached"},
        {"step": 8, "name": "shuffled_baselines_gpu", "gpu_hours": 1.0, "notes": "subset of C4 option_12"},
        {"step": 9, "name": "C4_option_12_full", "gpu_hours": 3.0, "notes": "calibrated+lowrank+shuffled; PENDING-PI"},
        {"step": 10, "name": "C4_option_36_seeds", "gpu_hours": 9.0, "notes": "only if option_12 inconclusive"},
    ]
    for r in rows:
        r["conservative_inr"] = round(r["gpu_hours"] * plan, 2)
        r["cumulative_gpu_hours"] = None
    cum = 0.0
    for r in rows:
        cum += r["gpu_hours"]
        r["cumulative_gpu_hours"] = cum
        r["cumulative_conservative_inr"] = round(cum * plan, 2)
    return rows


def build_ladder_report(results_dir: Path | None = None) -> dict[str, Any]:
    results_dir = results_dir or (REPO / "results" / "E1")
    cached = analyze_native_gap(results_dir) if results_dir.exists() else {"error": "missing results/E1"}

    # Synthetic CPU diagnostics (no downloads)
    g = torch.Generator().manual_seed(0)
    logits_s = torch.randn(64, 32, generator=g)
    logits_t = logits_s + 0.3 * torch.randn(64, 32, generator=g)
    calib = temperature_calibration(logits_s[:32], logits_t[:32])
    # Eval with frozen τ
    tau = calib["best"]["tau"]
    lp_t = F.log_softmax(logits_t[32:].float(), dim=-1)
    p_t = lp_t.exp()
    lq = F.log_softmax(logits_s[32:].float() / tau, dim=-1)
    eval_kl = float((p_t * (lp_t - lq)).sum(-1).mean().item())

    x = torch.randn(80, 16, generator=g)
    y = x @ torch.randn(16, 20, generator=g) + 0.1 * torch.randn(80, 20, generator=g)
    rms = residual_rms_diagnostics(x[:, :16] * 0.5, x)
    lr = lowrank_vs_affine_capacity(x, y, rank=4)
    mlp = nonlinear_mlp_probe(x, y, hidden=16, steps=30)
    perm = make_shuffled_permutation(16, 0)

    return {
        "status": "cpu_ladder_ready",
        "cached_gap": {
            "n_primary_cells": cached.get("n_primary_cells"),
            "native_beats_stitch_all": cached.get("native_beats_stitch_all"),
            "n_klsrc": len(cached.get("klsrc_rows") or []),
        },
        "step2_temperature": {"calibration": calib, "heldout_kl_at_frozen_tau": eval_kl},
        "step4_rms": rms,
        "step5_lowrank": lr,
        "step6_nonlinear": mlp,
        "step8_shuffled_perm_ok": not torch.equal(perm, torch.arange(16)),
        "incremental_compute": incremental_compute_table(),
        "gpu_authorised": False,
        "decision_rule": (
            "Escalate to C4 option_12 GPU only if steps 1–7 show gap is not merely "
            "calibration/underfit; CM3 predictive only if native source still wins structurally."
        ),
        "option_12_cost": dual_cost_table(3.0, 100.0),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="C4 CPU experimental ladder")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    rep = build_ladder_report()
    text = json.dumps(rep, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(
        f"C4 ladder: native_beats_all={rep['cached_gap'].get('native_beats_stitch_all')} "
        f"option_12_Rs={rep['option_12_cost']['conservative_planning']['total_inr']:.2f} "
        f"gpu_authorised={rep['gpu_authorised']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
