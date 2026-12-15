"""Confirmatory cell runner. One cell = (source, target, injection depth k, map objective, seed).

Source specs:
  S:<model>      small/other model, feature = its final-norm output (what its own head reads)
  self:<m>       the target model's own residual R_m (a cheaper prefix of the target itself)
Objectives:
  mse  ridge regression onto the target residual R_k (closed form, lambda_rel = 1e-3)
  kl   ridge initialisation + scale-aware affine correction trained on KL(p_T || p_stitched)
       through the frozen target blocks k..L (Adam, lr 3e-3, batch 8 x 128 tokens)
  id   identity map (equal widths only; amendment A3)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import torch

sys.path.insert(0, ".")
from xscale.common import (
    block_flops_per_token,
    configure_runtime,
    default_device,
    dtype_name,
    head_flops_per_token,
    linear_cka,
    load,
    make_sequences,
    n_layers,
    parse_device,
    parse_dtype,
    residual_at,
    residuals,
    run_upper,
    save_json,
    seq_hash,
    set_seed,
    source_final_state,
    source_hidden,
    token_metrics,
    tokenizer,
    verify_tokenizers_identical,
)
from xscale.manifest import (
    build_manifest,
    collect_revisions,
    enforce_clean_tree_for_gpu,
    make_run_id,
    utc_now_iso,
    write_manifest,
)
from xscale.ridge import RidgeAcc


def default_cell_id(src: str, tgt: str, k: int, obj: str, seed: int, method: str = "stitch") -> str:
    if src.startswith("S:"):
        s_tag = "S" + src[2:].replace("/", "_")
    elif src.startswith("self:"):
        s_tag = "self" + src.split(":")[1]
    else:
        s_tag = src.replace("/", "_")
    t_tag = tgt.replace("/", "_")
    m_tag = "" if method == "stitch" else f"_{method}"
    return f"{s_tag}_T{t_tag}_k{k}_{obj}{m_tag}_s{seed}"


def per_dim_r2_mean(Y: torch.Tensor, P: torch.Tensor) -> float:
    Y32 = Y.float()
    P32 = P.float()
    ym = Y32.mean(0)
    tot = ((Y32 - ym) ** 2).sum(0)
    res = ((Y32 - P32) ** 2).sum(0)
    valid = tot > 1e-12
    if not bool(valid.any()):
        return 0.0
    return float((1.0 - res[valid] / tot[valid]).mean().item())


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--tgt", required=True)
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--obj", choices=["mse", "kl", "id"], required=True)
    p.add_argument(
        "--method",
        choices=["stitch", "calibrated_source", "native_lowrank", "shuffled_control"],
        default="stitch",
    )
    p.add_argument("--lowrank_r", type=int, default=64)
    p.add_argument("--train_to", choices=["target", "source"], default="target")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_fit", type=int, default=512)
    p.add_argument("--n_eval", type=int, default=64)
    p.add_argument("--seq", type=int, default=128)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--device", choices=["cpu", "cuda"], default=default_device())
    p.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    p.add_argument("--src_rev", default=None)
    p.add_argument("--tgt_rev", default=None)
    p.add_argument("--dataset_rev", default=None)
    p.add_argument("--no_pinned_revisions", action="store_true")
    p.add_argument("--threads", type=int, default=int(os.environ.get("E1_THREADS", "4")))
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--run_id", default=None)
    p.add_argument("--run_dir", default=None)
    p.add_argument("--cell_id", default=None)
    p.add_argument("--phase", default="cell")
    p.add_argument("--manifest_out", default=None)
    p.add_argument("--storage_gb", type=float, default=100.0)
    p.add_argument("--c5_max_tokens", type=int, default=2048)
    p.add_argument("--no_c5_tensors", action="store_true")
    p.add_argument("--map_out", default=None)
    p.add_argument("--c5_out", default=None)
    p.add_argument("--progress_log", default=None)
    p.add_argument("--out", default=None)
    return p


def run_cell(a: argparse.Namespace) -> dict[str, Any]:
    method = getattr(a, "method", "stitch")
    if method in {"calibrated_source", "native_lowrank"}:
        from xscale.c4_methods import run_c4_native_method

        return run_c4_native_method(a)

    dev = parse_device(a.device)
    dt = parse_dtype(a.dtype)
    use_pinned = not getattr(a, "no_pinned_revisions", False)
    git_state = enforce_clean_tree_for_gpu(dev)

    set_seed(a.seed, deterministic=getattr(a, "deterministic", False))
    configure_runtime(dev, threads=getattr(a, "threads", None))

    run_id = getattr(a, "run_id", None) or make_run_id("cell")
    run_dir = getattr(a, "run_dir", None) or os.path.join("runs", run_id)
    cell_id = getattr(a, "cell_id", None) or default_cell_id(
        a.src, a.tgt, int(a.k), a.obj, int(a.seed), method=method
    )
    out_path = a.out or os.path.join(run_dir, "cells", f"{cell_id}.json")
    map_path = a.map_out or os.path.join(run_dir, "maps", f"{cell_id}.pt")
    c5_path = getattr(a, "c5_out", None) or os.path.join(run_dir, "c5", f"{cell_id}.pt")
    progress_path = a.progress_log or os.path.join(run_dir, "logs", f"{cell_id}.log")
    manifest_path = getattr(a, "manifest_out", None) or os.path.join(run_dir, "manifest.json")

    start_time_utc = utc_now_iso()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_start = time.time()

    tok_tgt = tokenizer(a.tgt, revision=a.tgt_rev, use_pinned=use_pinned)
    tok_check = None
    src_name = a.src[2:] if a.src.startswith("S:") else None
    if src_name is not None:
        tok_check = verify_tokenizers_identical(
            src_name,
            a.tgt,
            src_revision=a.src_rev,
            tgt_revision=a.tgt_rev,
            use_pinned=use_pinned,
        )

    fit = make_sequences(
        "pile",
        a.n_fit,
        a.seq,
        "fit",
        seed=a.seed,
        tok=tok_tgt,
        dataset_revision=a.dataset_rev,
        use_pinned=use_pinned,
        device="cpu",
    )
    evs = {
        "pile": make_sequences(
            "pile",
            a.n_eval,
            a.seq,
            "eval",
            seed=100 + a.seed,
            tok=tok_tgt,
            dataset_revision=a.dataset_rev,
            use_pinned=use_pinned,
            device="cpu",
        ),
        "wiki": make_sequences(
            "wiki",
            a.n_eval,
            a.seq,
            "eval",
            seed=100 + a.seed,
            tok=tok_tgt,
            dataset_revision=a.dataset_rev,
            use_pinned=use_pinned,
            device="cpu",
        ),
    }
    fit = fit.to(dev)
    evs = {name: ev.to(dev) for name, ev in evs.items()}

    T = load(a.tgt, revision=a.tgt_rev, device=dev, dtype=dt, use_pinned=use_pinned)
    LT = n_layers(T)
    assert 0 <= a.k <= LT, f"k={a.k} out of range [0, {LT}]"

    if src_name is not None:
        S = load(src_name, revision=a.src_rev, device=dev, dtype=dt, use_pinned=use_pinned)
        LS = n_layers(S)

        def source(ids, RT=None):
            R, logits = residuals(S, ids)
            return source_final_state(S, R[LS]), logits

        def source_fit(ids, RTk=None):
            if a.obj == "kl" and a.train_to == "source":
                R, logits = residuals(S, ids)
                return source_final_state(S, R[LS]), logits
            return source_hidden(S, ids), None

        src_flops = LS * block_flops_per_token(S, a.seq)
        src_rev_resolved = getattr(S, "_xscale_revision", None)
    else:
        S = None
        m = int(a.src.split(":")[1])
        assert m < a.k

        def source(ids, RT=None):
            if RT is None:
                RT, logits = residuals(T, ids)
                return RT[m], logits
            return RT[m], None

        def source_fit(ids, RTk=None):
            return residual_at(T, ids, m), None

        src_flops = m * block_flops_per_token(T, a.seq)
        src_rev_resolved = getattr(T, "_xscale_revision", None)

    stitch_flops = src_flops + (LT - a.k) * block_flops_per_token(T, a.seq) + head_flops_per_token(T)
    target_flops = LT * block_flops_per_token(T, a.seq) + head_flops_per_token(T)

    # ---- fit statistics (+ cache for KL training)
    acc = None
    cache = []
    B = a.batch_size
    fit_tgt = fit
    if method == "shuffled_control":
        from xscale.c4_methods import make_shuffled_permutation

        perm_fit = make_shuffled_permutation(fit.shape[0], int(a.seed)).to(fit.device)
        fit_tgt = fit[perm_fit]

    for i in range(0, a.n_fit, B):
        ids = fit[i : i + B]
        ids_tgt = fit_tgt[i : i + B]
        RTk = residual_at(T, ids_tgt, a.k)
        X, lS = source_fit(ids, RTk)
        if acc is None:
            acc = RidgeAcc(X.shape[-1], RTk.shape[-1], device=dev)
        acc.add(X[:, 1:], RTk[:, 1:])
        if a.obj == "kl":
            cache.append(
                (
                    X.detach().clone(),
                    RTk.detach().clone(),
                    ids_tgt,
                    lS.detach().clone() if lS is not None else None,
                )
            )
        del RTk

    W0, b0 = acc.solve(1e-3, out_dtype=torch.float32)
    r2_train_ridge = acc.train_r2(W0, b0)
    mx, my, Cxx, _, vy = acc.centered()
    sx = Cxx.diagonal().clamp_min(1e-8).sqrt().float()
    sy = vy.clamp_min(1e-8).sqrt().float()
    mx = mx.float()
    M = torch.nn.Parameter(torch.zeros_like(W0))
    c = torch.nn.Parameter(torch.zeros_like(b0))

    def mapf(X: torch.Tensor) -> torch.Tensor:
        X32 = X.float()
        return X32 @ W0 + b0 + (((X32 - mx) / sx) @ M / (M.shape[0] ** 0.5) + c) * sy

    train_log = []
    if a.obj == "kl":
        opt = torch.optim.Adam([M, c], lr=a.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
        g = torch.Generator(device="cpu").manual_seed(a.seed)
        with torch.enable_grad():
            for step in range(1, a.steps + 1):
                idx = int(torch.randint(len(cache), (1,), generator=g).item())
                X, RTk, ids_b, lS_b = cache[idx]
                with torch.no_grad():
                    if a.train_to == "target":
                        ref_logits = run_upper(T, RTk, a.k)
                    elif lS_b is not None:
                        ref_logits = lS_b
                    else:
                        _, ref_logits = source(ids_b, None)
                    lp = torch.log_softmax(ref_logits.float(), -1)
                H32 = mapf(X)
                H32 = torch.cat([RTk[:, :1].float(), H32[:, 1:]], 1)
                H = H32.to(dtype=dt)
                lq = torch.log_softmax(run_upper(T, H, a.k).float(), -1)
                loss = (lp.exp() * (lp - lq)).sum(-1)[:, 1:].mean()
                if step == 1:
                    train_log.append((0, round(loss.item(), 4)))
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                if step % 25 == 0:
                    train_log.append((step, round(loss.item(), 4)))
                    pdir = os.path.dirname(progress_path)
                    if pdir:
                        os.makedirs(pdir, exist_ok=True)
                    with open(progress_path, "a", encoding="utf-8") as pf:
                        pf.write(f"step {step} loss {loss.item():.4f} t {time.time() - t_start:.0f}s\n")
        del cache
    elif a.obj == "id":
        assert W0.shape[0] == W0.shape[1]

        def mapf(X: torch.Tensor) -> torch.Tensor:
            return X.float()

    # ---- evaluation
    args_dict = dict(vars(a))
    args_dict["device"] = str(dev)
    args_dict["dtype"] = dtype_name(dt)
    args_dict["out"] = out_path
    args_dict["run_id"] = run_id
    args_dict["cell_id"] = cell_id

    result: dict[str, Any] = {
        "cell_id": cell_id,
        "method": method,
        "args": args_dict,
        "revisions": {
            "src": src_rev_resolved,
            "tgt": getattr(T, "_xscale_revision", None),
            "tgt_family": getattr(T, "_xscale_family", None),
            "tokenizer_verified": tok_check,
        },
        "flops": {"source": src_flops, "stitched": stitch_flops, "target": target_flops},
        "train_log": train_log,
        "r2_train_ridge": r2_train_ridge,
        "fit_hash": seq_hash(fit),
        "eval": {},
    }

    c5_tensors: dict[str, dict[str, torch.Tensor]] = {}
    c5_max_tokens = int(getattr(a, "c5_max_tokens", 2048))
    save_c5_tensors = not getattr(a, "no_c5_tensors", False)

    for name, ev in evs.items():
        per: dict[str, dict[str, list[float]]] = {"stitched": {}, "source": {}, "target": {}}
        Xs, Ys, YNs, Ps = [], [], [], []
        for i in range(0, a.n_eval, B):
            ids = ev[i : i + B]
            RT, lT = residuals(T, ids)
            X, lS = source(ids, RT)
            with torch.no_grad():
                H32 = mapf(X)
                H32[:, 0] = RT[a.k][:, 0].float()
                H = H32.to(dtype=dt)
                lq = run_upper(T, H, a.k)
                yn_b = source_final_state(T, RT[a.k][:, 1:]).float()
            Xs.append(X[:, 1:].reshape(-1, X.shape[-1]).float())
            Ys.append(RT[a.k][:, 1:].reshape(-1, RT[a.k].shape[-1]).float())
            YNs.append(yn_b.reshape(-1, yn_b.shape[-1]))
            Ps.append(H32[:, 1:].reshape(-1, H32.shape[-1]))
            n_pos = ids.shape[1] - 2
            if lS is not None:
                per["stitched"].setdefault("kl_to_source", []).extend(
                    token_metrics(lS, lq, ids)["kl"].view(-1, n_pos).mean(1).tolist()
                )
            for tag, lg in [("stitched", lq), ("source", lS), ("target", lT)]:
                if lg is None:
                    continue
                mt = token_metrics(lT, lg, ids)
                for key, v in mt.items():
                    per[tag].setdefault(key, []).extend(v.view(-1, n_pos).mean(1).tolist())

        X_all = torch.cat(Xs)
        Y_all = torch.cat(Ys)
        YN_all = torch.cat(YNs)
        P_all = torch.cat(Ps)
        resid = ((Y_all - P_all) ** 2).sum()
        tot = ((Y_all - Y_all.mean(0)) ** 2).sum()
        r2_heldout = float(1 - resid / tot) if float(tot) > 0.0 else 0.0
        r2_dim_mean = per_dim_r2_mean(Y_all, P_all)

        perm = torch.randperm(
            X_all.shape[0],
            generator=torch.Generator(device="cpu").manual_seed(0),
        )
        sub = perm[:4000].to(X_all.device)
        cka_raw = linear_cka(X_all[sub], Y_all[sub])
        cka_mapped = linear_cka(P_all[sub], Y_all[sub])
        cka_post_norm = linear_cka(X_all[sub], YN_all[sub])
        cka_mapped_post_norm = linear_cka(P_all[sub], YN_all[sub])

        def _mean_per(tag: str, metric: str) -> float | None:
            vals = per.get(tag, {}).get(metric)
            if not vals:
                return None
            return float(sum(vals) / len(vals))

        # draft_accept_estimate := mean(1 - TV(p_T, q)) on held-out tokens (teacher-forced)
        # prediction_agreement := mean top-1 argmax agreement with target
        result["eval"][name] = {
            "per_seq": {k2: v for k2, v in per.items() if v},
            "r2_heldout": r2_heldout,
            "r2_dim_mean": r2_dim_mean,
            "cka": cka_raw,
            "cka_mapped": cka_mapped,
            "cka_post_norm": cka_post_norm,
            "cka_mapped_post_norm": cka_mapped_post_norm,
            "target_kl": _mean_per("stitched", "kl"),
            "native_source_kl": _mean_per("source", "kl"),
            "draft_accept_estimate": _mean_per("stitched", "acc"),
            "prediction_agreement": _mean_per("stitched", "top1"),
            "native_draft_accept_estimate": _mean_per("source", "acc"),
            "eval_hash": seq_hash(ev),
        }

        if save_c5_tensors:
            sub_c5 = perm[:c5_max_tokens].to(X_all.device)
            c5_tensors[name] = {
                "X_sub": X_all[sub_c5].detach().cpu(),
                "Y_sub": Y_all[sub_c5].detach().cpu(),
                "YN_sub": YN_all[sub_c5].detach().cpu(),
                "P_sub": P_all[sub_c5].detach().cpu(),
            }

    if dev.type == "cuda":
        torch.cuda.synchronize()
    wall_seconds = time.time() - t_start
    gpu_seconds = wall_seconds if dev.type == "cuda" else 0.0
    end_time_utc = utc_now_iso()

    model_revs, dataset_revs = collect_revisions(
        [a.src, a.tgt],
        src_rev=a.src_rev,
        tgt_rev=a.tgt_rev,
        dataset_rev=a.dataset_rev,
        use_pinned=use_pinned,
    )
    manifest = build_manifest(
        run_id=run_id,
        phase=getattr(a, "phase", "cell"),
        config_obj=args_dict,
        model_revisions=model_revs,
        dataset_revisions=dataset_revs,
        seeds=[int(a.seed)],
        device=dev.type,
        dtype=dtype_name(dt),
        start_time_utc=start_time_utc,
        end_time_utc=end_time_utc,
        wall_seconds=wall_seconds,
        gpu_seconds=gpu_seconds,
        git_state=git_state,
        storage_gb=float(getattr(a, "storage_gb", 100.0)),
        cells=[
            {
                "cell_id": cell_id,
                "src": a.src,
                "tgt": a.tgt,
                "k": a.k,
                "obj": a.obj,
                "method": method,
                "seed": a.seed,
                "out": out_path,
            }
        ],
    )
    write_manifest(manifest, manifest_path)

    result["seconds"] = round(wall_seconds, 1)
    result["manifest"] = manifest
    save_json(result, out_path)

    map_dir = os.path.dirname(map_path)
    if map_dir:
        os.makedirs(map_dir, exist_ok=True)
    torch.save(
        {
            "W0": W0.detach().cpu(),
            "b0": b0.detach().cpu(),
            "M": M.detach().cpu(),
            "c": c.detach().cpu(),
            "mx": mx.detach().cpu(),
            "sx": sx.detach().cpu(),
            "sy": sy.detach().cpu(),
            "obj": a.obj,
            "method": method,
        },
        map_path,
    )

    if save_c5_tensors:
        c5_dir = os.path.dirname(c5_path)
        if c5_dir:
            os.makedirs(c5_dir, exist_ok=True)
        torch.save(
            {
                "cell_id": cell_id,
                "method": method,
                "args": args_dict,
                "r2_train_ridge": r2_train_ridge,
                "splits": c5_tensors,
            },
            c5_path,
        )

    pe = result["eval"]["pile"]["per_seq"]

    def mean(v: list[float]) -> float:
        return sum(v) / len(v)

    print(
        a.src,
        "->",
        a.tgt,
        "k",
        a.k,
        a.obj,
        "seed",
        a.seed,
        f"[{dev.type}/{dtype_name(dt)}]",
        "| KL stitched %.3f" % mean(pe["stitched"]["kl"]),
        ("| KL source %.3f" % mean(pe["source"]["kl"])) if pe.get("source") else "",
        "| R2 %.3f CKA %.3f" % (result["eval"]["pile"]["r2_heldout"], result["eval"]["pile"]["cka"]),
        "| %ss" % result["seconds"],
        flush=True,
    )
    return result


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_cell(args)


if __name__ == "__main__":
    main()
