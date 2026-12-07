"""Streaming ridge regression for affine maps between residual streams (device-agnostic)."""
from __future__ import annotations

import torch


class RidgeAcc:
    """Accumulates sufficient statistics for Y ~= X W + b (float64) on any target device."""

    def __init__(
        self,
        dx: int,
        dy: int,
        device: str | torch.device = "cpu",
        acc_dtype: torch.dtype = torch.float64,
    ):
        self.dx = dx
        self.dy = dy
        self.device = torch.device(device)
        self.acc_dtype = acc_dtype
        self.n = 0
        self.sx = torch.zeros(dx, dtype=acc_dtype, device=self.device)
        self.sy = torch.zeros(dy, dtype=acc_dtype, device=self.device)
        self.xx = torch.zeros(dx, dx, dtype=acc_dtype, device=self.device)
        self.xy = torch.zeros(dx, dy, dtype=acc_dtype, device=self.device)
        self.yy_diag = torch.zeros(dy, dtype=acc_dtype, device=self.device)

    def add(self, X: torch.Tensor, Y: torch.Tensor) -> None:
        X = X.reshape(-1, X.shape[-1]).to(device=self.device, dtype=self.acc_dtype)
        Y = Y.reshape(-1, Y.shape[-1]).to(device=self.device, dtype=self.acc_dtype)
        self.n += int(X.shape[0])
        self.sx += X.sum(0)
        self.sy += Y.sum(0)
        self.xx += X.T @ X
        self.xy += X.T @ Y
        self.yy_diag += (Y * Y).sum(0)

    def centered(self):
        mx = self.sx / self.n
        my = self.sy / self.n
        Cxx = self.xx / self.n - torch.outer(mx, mx)
        Cxy = self.xy / self.n - torch.outer(mx, my)
        vy = self.yy_diag / self.n - my * my
        return mx, my, Cxx, Cxy, vy

    def solve(self, lam_rel: float, out_dtype: torch.dtype = torch.float32):
        """lam_rel is relative to mean eigenvalue of Cxx (scale-free)."""
        mx, my, Cxx, Cxy, _ = self.centered()
        lam = lam_rel * torch.trace(Cxx) / Cxx.shape[0]
        eye = torch.eye(Cxx.shape[0], dtype=Cxx.dtype, device=self.device)
        W = torch.linalg.solve(Cxx + lam * eye, Cxy)
        b = my - mx @ W
        return W.to(dtype=out_dtype), b.to(dtype=out_dtype)

    def train_r2(self, W: torch.Tensor, b: torch.Tensor) -> float:
        """Fraction of total (summed over dims) variance of Y explained on the fitting data."""
        mx, my, Cxx, Cxy, vy = self.centered()
        W = W.to(device=self.device, dtype=self.acc_dtype)
        # E||Yc - Xc W||^2 = tr(Cyy) - 2 tr(W^T Cxy) + tr(W^T Cxx W)
        resid = vy.sum() - 2 * (W * Cxy).sum() + (W * (Cxx @ W)).sum()
        denom = vy.sum()
        if float(denom) == 0.0:
            return 0.0
        return float(1 - resid / denom)

    def state_dict(self) -> dict[str, torch.Tensor | int]:
        return {
            "dx": self.dx,
            "dy": self.dy,
            "n": self.n,
            "sx": self.sx.detach().cpu(),
            "sy": self.sy.detach().cpu(),
            "xx": self.xx.detach().cpu(),
            "xy": self.xy.detach().cpu(),
            "yy_diag": self.yy_diag.detach().cpu(),
        }

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, torch.Tensor | int],
        device: str | torch.device = "cpu",
    ) -> RidgeAcc:
        obj = cls(int(state["dx"]), int(state["dy"]), device=device)
        obj.n = int(state["n"])
        obj.sx = state["sx"].to(device=obj.device, dtype=obj.acc_dtype)
        obj.sy = state["sy"].to(device=obj.device, dtype=obj.acc_dtype)
        obj.xx = state["xx"].to(device=obj.device, dtype=obj.acc_dtype)
        obj.xy = state["xy"].to(device=obj.device, dtype=obj.acc_dtype)
        obj.yy_diag = state["yy_diag"].to(device=obj.device, dtype=obj.acc_dtype)
        return obj


def apply(X: torch.Tensor, W: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return X.to(dtype=W.dtype) @ W + b
