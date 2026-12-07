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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--tgt", required=True)
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--obj", choices=["mse", "kl", "id"], required=True)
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
    p.add_argument("--phase", default="cell")
    p.add_argument("--manifest_out", default=None)
    p.add_argument("--storage_gb", type=float, default=100.0)
    p.add_argument("--map_out", default=None)
    p.add_argument("--progress_log", default=None)
    p.add_argument("--out", required=True)
    return p


def run_cell(a: argparse.Namespace) -> dict[str, Any]:
    dev = parse_device(a.device)
    dt = parse_dtype(a.dtype)
    use_pinned = not getattr(a, "no_pinned_revisions", False)
    git_state = enforce_clean_tree_for_gpu(dev)

    set_seed(a.seed, deterministic=getattr(a, "deterministic", False))
    configure_runtime(dev, threads=getattr(a, "threads", None))

    run_id = getattr(a, "run_id", None) or make_run_id("cell")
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
    for i in range(0, a.n_fit, B):
        ids = fit[i : i + B]
        RTk = residual_at(T, ids, a.k)
        X, lS = source_fit(ids, RTk)
        if acc is None:
            acc = RidgeAcc(X.shape[-1], RTk.shape[-1], device=dev)
        acc.add(X[:, 1:], RTk[:, 1:])
        if a.obj == "kl":
            cache.append((X.detach().clone(), RTk.detach().clone(), ids, lS.detach().clone() if lS is not None else None))
        del RTk

    W0, b0 = acc.solve(1e-3, out_dtype=torch.float32)
    mx, my, Cxx, _, vy = acc.centered()
    sx = Cxx.diagonal().clamp_min(1e-8).sqrt().float()
    sy = vy.clamp_min(1e-8).sqrt().float()
    mx = mx.float()
    M = torch.nn.Parameter(torch.zeros_like(W0))
    c = torch.nn.Parameter(torch.zeros_like(b0))

    def mapf(X: torch.Tensor) -> torch.Tensor:
        X32 = X.float()
        return X32 @ W0 + b0 + (((X32 - mx) / sx) @ M / (M.shape[0] ** 0.5) + c) * sy

    progress_path = a.progress_log or os.path.join(
        "logs", "progress_" + os.path.basename(a.out).replace(".json", ".txt")
    )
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

    result: dict[str, Any] = {
        "args": args_dict,
        "revisions": {
            "src": src_rev_resolved,
            "tgt": getattr(T, "_xscale_revision", None),
            "tokenizer_verified": tok_check,
        },
        "flops": {"source": src_flops, "stitched": stitch_flops, "target": target_flops},
        "train_log": train_log,
        "fit_hash": seq_hash(fit),
        "eval": {},
    }

    for name, ev in evs.items():
        per: dict[str, dict[str, list[float]]] = {"stitched": {}, "source": {}, "target": {}}
        Xs, Ys, Ps = [], [], []
        for i in range(0, a.n_eval, B):
            ids = ev[i : i + B]
            RT, lT = residuals(T, ids)
            X, lS = source(ids, RT)
            with torch.no_grad():
                H32 = mapf(X)
                H32[:, 0] = RT[a.k][:, 0].float()
                H = H32.to(dtype=dt)
                lq = run_upper(T, H, a.k)
            Xs.append(X[:, 1:].reshape(-1, X.shape[-1]).float())
            Ys.append(RT[a.k][:, 1:].reshape(-1, RT[a.k].shape[-1]).float())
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
        P_all = torch.cat(Ps)
        resid = ((Y_all - P_all) ** 2).sum()
        tot = ((Y_all - Y_all.mean(0)) ** 2).sum()
        r2_heldout = float(1 - resid / tot) if float(tot) > 0.0 else 0.0
        sub = torch.randperm(
            X_all.shape[0],
            generator=torch.Generator(device="cpu").manual_seed(0),
        )[:4000].to(X_all.device)
        result["eval"][name] = {
            "per_seq": {k2: v for k2, v in per.items() if v},
            "r2_heldout": r2_heldout,
            "cka": linear_cka(X_all[sub], Y_all[sub]),
            "eval_hash": seq_hash(ev),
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
        cells=[{"src": a.src, "tgt": a.tgt, "k": a.k, "obj": a.obj, "seed": a.seed, "out": a.out}],
    )
    manifest_path = getattr(a, "manifest_out", None) or os.path.join("runs", run_id, "manifest.json")
    write_manifest(manifest, manifest_path)

    result["seconds"] = round(wall_seconds, 1)
    result["manifest"] = manifest
    save_json(result, a.out)

    map_path = a.map_out or os.path.join("runs/E1", os.path.basename(a.out).replace(".json", ".pt"))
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
        },
        map_path,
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
