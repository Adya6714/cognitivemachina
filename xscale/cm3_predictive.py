"""CM3 predictive-latent reference (CPU, lightweight).

Implements conditions A–F on synthetic or tiny tensors without downloading large weights.
Representation-science utilities only — not a speculative-decoding speed claim.

See docs/CM3_predictive_latent.md (status: proposed, not frozen).
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# User-facing programme labels (PRIORITY 3 brief) ↔ internal condition IDs
PROGRAMME_CONDITION_MAP = {
    "A_native_source_drafting": "E_native_source",
    "B_token_level_distillation": "F_draft_head",  # param-matched token CE/KL head
    "C_hidden_state_mse": "A_mse_hidden",
    "D_distribution_kl": "B_kl_output",
    "E_jepa_latent_prediction": "C_jepa_latent",
    "F_combined_latent_and_token": "D_combined",
}


@dataclass
class AntiCollapseStats:
    predictor_std: float
    target_std: float
    cosine_to_ema: float
    collapsed: bool


@dataclass
class ConditionResult:
    condition: str
    train_loss: float
    eval_mse: float | None
    eval_kl: float | None
    n_parameters: int
    train_flops_est: float
    infer_flops_est: float
    anti_collapse: dict[str, Any] | None


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def flops_linear(batch: int, in_f: int, out_f: int) -> float:
    """2 * MAC count for a dense matmul."""
    return float(2 * batch * in_f * out_f)


class AffineMap(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


class PredictiveLatent(nn.Module):
    """JEPA-inspired predictor: source features -> predicted target latent.

    Target encoder is stop-grad (frozen). Cross-width transfers cannot EMA-copy the
    context encoder into the target encoder; a same-family GPU pilot may switch to
    EMA when encoder architectures match.
    """

    def __init__(self, d_in: int, d_lat: int, d_out: int):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(d_in, d_lat), nn.GELU(), nn.Linear(d_lat, d_lat))
        self.predictor = nn.Sequential(nn.Linear(d_lat, d_lat), nn.GELU(), nn.Linear(d_lat, d_out))
        self.target_encoder = nn.Sequential(nn.Linear(d_out, d_lat), nn.GELU(), nn.Linear(d_lat, d_out))
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def ema_update(self, momentum: float = 0.99) -> None:
        del momentum  # frozen stop-grad teacher in this CPU reference

    def forward(self, x_src: torch.Tensor, y_tgt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pred = self.predictor(self.encoder(x_src))
        with torch.no_grad():
            tgt = self.target_encoder(y_tgt)
        return pred, tgt


class DraftHead(nn.Module):
    def __init__(self, d_in: int, vocab: int):
        super().__init__()
        self.lin = nn.Linear(d_in, vocab, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


def anti_collapse(pred: torch.Tensor, tgt: torch.Tensor, std_floor: float = 1e-3) -> AntiCollapseStats:
    p_std = float(pred.detach().float().std().clamp_min(0.0).item())
    t_std = float(tgt.detach().float().std().clamp_min(0.0).item())
    cos = F.cosine_similarity(pred.detach().float().flatten(1), tgt.detach().float().flatten(1), dim=-1).mean()
    collapsed = p_std < std_floor
    return AntiCollapseStats(p_std, t_std, float(cos.item()), collapsed)


def synthetic_batch(
    n: int,
    t: int,
    d_src: int,
    d_tgt: int,
    vocab: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, t, d_src, generator=g)
    # Shared linear ground-truth + noise: functional link without future tokens
    W = torch.randn(d_src, d_tgt, generator=g) / math.sqrt(d_src)
    y = x @ W + 0.05 * torch.randn(n, t, d_tgt, generator=g)
    logits_t = y @ torch.randn(d_tgt, vocab, generator=g) / math.sqrt(d_tgt)
    return x, y, logits_t


def _train_mse(map_m: AffineMap, x: torch.Tensor, y: torch.Tensor, steps: int, lr: float) -> float:
    opt = torch.optim.Adam(map_m.parameters(), lr=lr)
    last = 0.0
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        pred = map_m(x)
        loss = F.mse_loss(pred, y)
        loss.backward()
        opt.step()
        last = float(loss.item())
    return last


def _train_kl_via_head(
    map_m: AffineMap,
    head: nn.Linear,
    x: torch.Tensor,
    logits_t: torch.Tensor,
    steps: int,
    lr: float,
) -> float:
    """KL(p_T || softmax(head(map(x)))) with frozen head."""
    for p in head.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(map_m.parameters(), lr=lr)
    last = 0.0
    p_t = F.softmax(logits_t, dim=-1)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits_q = head(map_m(x))
        log_q = F.log_softmax(logits_q, dim=-1)
        loss = F.kl_div(log_q, p_t, reduction="batchmean")
        loss.backward()
        opt.step()
        last = float(loss.item())
    return last


def _train_jepa(model: PredictiveLatent, x: torch.Tensor, y: torch.Tensor, steps: int, lr: float) -> tuple[float, AntiCollapseStats]:
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    last = 0.0
    stats = AntiCollapseStats(0.0, 0.0, 0.0, True)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        pred, tgt = model(x, y)
        loss = F.mse_loss(pred, tgt)
        # mild variance regularizer against collapse
        loss = loss + 0.01 * F.relu(1e-2 - pred.std())
        loss.backward()
        opt.step()
        model.ema_update(0.99)
        last = float(loss.item())
        stats = anti_collapse(pred, tgt)
    return last, stats


def _train_combined(
    model: PredictiveLatent,
    head: nn.Linear,
    x: torch.Tensor,
    y: torch.Tensor,
    logits_t: torch.Tensor,
    steps: int,
    lr: float,
    w_lat: float = 0.5,
) -> tuple[float, AntiCollapseStats]:
    for p in head.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    last = 0.0
    stats = AntiCollapseStats(0.0, 0.0, 0.0, True)
    p_t = F.softmax(logits_t, dim=-1)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        pred, tgt = model(x, y)
        lat = F.mse_loss(pred, tgt) + 0.01 * F.relu(1e-2 - pred.std())
        logits_q = head(pred)
        log_q = F.log_softmax(logits_q, dim=-1)
        kl = F.kl_div(log_q, p_t, reduction="batchmean")
        loss = w_lat * lat + (1.0 - w_lat) * kl
        loss.backward()
        opt.step()
        model.ema_update(0.99)
        last = float(loss.item())
        stats = anti_collapse(pred, tgt)
    return last, stats


def drafting_breakeven(
    c_target_per_token: float,
    c_draft_per_call: float,
    c_verify_per_accepted: float,
    tokens_per_call_spec: float,
    tokens_per_call_target: float = 1.0,
) -> dict[str, float]:
    """Break-even: cost per output token, including full target upper-layer verify cost."""
    cost_spec = (c_draft_per_call + c_verify_per_accepted * tokens_per_call_spec) / max(tokens_per_call_spec, 1e-9)
    cost_target = c_target_per_token / max(tokens_per_call_target, 1e-9)
    return {
        "cost_per_token_spec": cost_spec,
        "cost_per_token_target": cost_target,
        "speedup_estimate": cost_target / max(cost_spec, 1e-12),
        "beats_target": float(cost_spec < cost_target),
    }


def run_cm3_cpu_pilot(
    *,
    n: int = 32,
    t: int = 16,
    d_src: int = 32,
    d_tgt: int = 48,
    vocab: int = 64,
    d_lat: int = 48,
    steps: int = 50,
    lr: float = 3e-3,
    seed: int = 0,
) -> dict[str, Any]:
    """Parameter-matched CPU pilot on synthetic linked representations (no HF weights)."""
    torch.manual_seed(seed)
    x, y, logits_t = synthetic_batch(n, t, d_src, d_tgt, vocab, seed)
    # freeze a shared readout head (acts as frozen target head)
    head = nn.Linear(d_tgt, vocab, bias=True)
    with torch.no_grad():
        # align head roughly with synthetic logits generator scale
        nn.init.normal_(head.weight, std=0.02)
        nn.init.zeros_(head.bias)

    results: list[ConditionResult] = []
    batch_tokens = n * t

    # A: MSE hidden
    m_a = AffineMap(d_src, d_tgt)
    loss_a = _train_mse(m_a, x, y, steps, lr)
    with torch.no_grad():
        mse_a = float(F.mse_loss(m_a(x), y).item())
        kl_a = float(
            F.kl_div(F.log_softmax(head(m_a(x)), dim=-1), F.softmax(logits_t, dim=-1), reduction="batchmean").item()
        )
    results.append(
        ConditionResult(
            "A_mse_hidden",
            loss_a,
            mse_a,
            kl_a,
            count_params(m_a),
            flops_linear(batch_tokens, d_src, d_tgt) * steps,
            flops_linear(batch_tokens, d_src, d_tgt),
            None,
        )
    )

    # B: KL through frozen head
    m_b = AffineMap(d_src, d_tgt)
    loss_b = _train_kl_via_head(m_b, head, x, logits_t, steps, lr)
    with torch.no_grad():
        mse_b = float(F.mse_loss(m_b(x), y).item())
        kl_b = float(
            F.kl_div(F.log_softmax(head(m_b(x)), dim=-1), F.softmax(logits_t, dim=-1), reduction="batchmean").item()
        )
    results.append(
        ConditionResult(
            "B_kl_output",
            loss_b,
            mse_b,
            kl_b,
            count_params(m_b),
            flops_linear(batch_tokens, d_src, d_tgt) * steps,
            flops_linear(batch_tokens, d_src, d_tgt),
            None,
        )
    )

    # C: JEPA-inspired
    m_c = PredictiveLatent(d_src, d_lat, d_tgt)
    # match param count roughly by not counting frozen target_encoder
    loss_c, stats_c = _train_jepa(m_c, x, y, steps, lr)
    with torch.no_grad():
        pred_c, tgt_c = m_c(x, y)
        mse_c = float(F.mse_loss(pred_c, y).item())
        kl_c = float(
            F.kl_div(F.log_softmax(head(pred_c), dim=-1), F.softmax(logits_t, dim=-1), reduction="batchmean").item()
        )
    results.append(
        ConditionResult(
            "C_jepa_latent",
            loss_c,
            mse_c,
            kl_c,
            count_params(m_c),
            flops_linear(batch_tokens, d_src, d_lat) * steps * 3,
            flops_linear(batch_tokens, d_src, d_lat) * 2,
            asdict(stats_c),
        )
    )

    # D: combined
    m_d = PredictiveLatent(d_src, d_lat, d_tgt)
    loss_d, stats_d = _train_combined(m_d, head, x, y, logits_t, steps, lr)
    with torch.no_grad():
        pred_d, _ = m_d(x, y)
        mse_d = float(F.mse_loss(pred_d, y).item())
        kl_d = float(
            F.kl_div(F.log_softmax(head(pred_d), dim=-1), F.softmax(logits_t, dim=-1), reduction="batchmean").item()
        )
    results.append(
        ConditionResult(
            "D_combined",
            loss_d,
            mse_d,
            kl_d,
            count_params(m_d),
            flops_linear(batch_tokens, d_src, d_lat) * steps * 3,
            flops_linear(batch_tokens, d_src, d_lat) * 2,
            asdict(stats_d),
        )
    )

    # E: native source baseline — project source with a fixed random head (no training)
    with torch.no_grad():
        src_head = nn.Linear(d_src, vocab, bias=False)
        nn.init.normal_(src_head.weight, std=0.02)
        kl_e = float(
            F.kl_div(F.log_softmax(src_head(x), dim=-1), F.softmax(logits_t, dim=-1), reduction="batchmean").item()
        )
    results.append(
        ConditionResult("E_native_source", 0.0, None, kl_e, count_params(src_head), 0.0, flops_linear(batch_tokens, d_src, vocab), None)
    )

    # F: parameter-matched draft head (match AffineMap params ≈ d_src*d_tgt + d_tgt)
    n_match = count_params(m_a)
    # Use a low-rank draft head to approach param match
    rank = max(1, n_match // (d_src + vocab))
    draft = nn.Sequential(nn.Linear(d_src, rank, bias=False), nn.Linear(rank, vocab, bias=True))
    # trim by freezing extras if overshoot — accept approximate match
    opt = torch.optim.Adam(draft.parameters(), lr=lr)
    p_t = F.softmax(logits_t, dim=-1)
    last_f = 0.0
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        log_q = F.log_softmax(draft(x), dim=-1)
        loss = F.kl_div(log_q, p_t, reduction="batchmean")
        loss.backward()
        opt.step()
        last_f = float(loss.item())
    with torch.no_grad():
        kl_f = float(F.kl_div(F.log_softmax(draft(x), dim=-1), p_t, reduction="batchmean").item())
    results.append(
        ConditionResult(
            "F_draft_head",
            last_f,
            None,
            kl_f,
            count_params(draft),
            flops_linear(batch_tokens, d_src, rank) * steps,
            flops_linear(batch_tokens, d_src, rank),
            None,
        )
    )

    # Multi-layer source features: concatenate two noisy views, project with matched width
    x2 = torch.cat([x, x + 0.01 * torch.randn_like(x)], dim=-1)
    m_ml = AffineMap(d_src * 2, d_tgt)
    loss_ml = _train_mse(m_ml, x2, y, steps, lr)
    with torch.no_grad():
        kl_ml = float(
            F.kl_div(F.log_softmax(head(m_ml(x2)), dim=-1), F.softmax(logits_t, dim=-1), reduction="batchmean").item()
        )
    results.append(
        ConditionResult(
            "A_multilayer_src",
            loss_ml,
            float(F.mse_loss(m_ml(x2), y).item()),
            kl_ml,
            count_params(m_ml),
            flops_linear(batch_tokens, d_src * 2, d_tgt) * steps,
            flops_linear(batch_tokens, d_src * 2, d_tgt),
            None,
        )
    )

    be = drafting_breakeven(
        c_target_per_token=100.0,
        c_draft_per_call=20.0,
        c_verify_per_accepted=80.0,  # includes upper-layer verify
        tokens_per_call_spec=2.3,
    )

    return {
        "status": "proposed_cpu_reference",
        "seed": seed,
        "dims": {"d_src": d_src, "d_tgt": d_tgt, "d_lat": d_lat, "vocab": vocab},
        "steps": steps,
        "programme_condition_map": PROGRAMME_CONDITION_MAP,
        "conditions": [asdict(r) for r in results],
        "breakeven_example": be,
        "notes": [
            "Synthetic linked representations only — not a real-model result.",
            "Do not claim speculative decoding speed-up from this reference.",
            "Novelty claims require literature audit in docs/CM3_predictive_latent.md.",
            "Programme labels A–F map via programme_condition_map; E is native drafting (no train).",
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="CM3 CPU predictive-latent reference pilot")
    ap.add_argument("--out", type=str, default="runs/cm3_cpu_reference/summary.json")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = run_cm3_cpu_pilot(steps=args.steps, seed=args.seed)
    import os

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps({k: out[k] for k in ("status", "seed", "breakeven_example")}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
