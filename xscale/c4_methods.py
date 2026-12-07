"""C4 native-gap diagnosis methods:
  - calibrated_source: scalar temperature scaling tau on source logits S(ids) -> KL(p_T || softmax(l_S / tau))
  - native_lowrank:    native source logits + zero-initialized low-rank correction trained on KL(p_T || q)
  - shuffled_control:  helper generating deterministic sequence-pairing permutation for negative control
"""
from __future__ import annotations

import os
import time
from typing import Any

import torch

from xscale.common import (
    block_flops_per_token,
    configure_runtime,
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


def make_shuffled_permutation(n: int, seed: int) -> torch.Tensor:
    """Deterministic non-identity sequence permutation for shuffled-pairing negative control."""
    if n <= 1:
        return torch.arange(n, dtype=torch.long)
    g = torch.Generator(device="cpu").manual_seed(seed + 1009)
    perm = torch.randperm(n, generator=g)
    if torch.equal(perm, torch.arange(n, dtype=torch.long)):
        perm = torch.roll(perm, shifts=1, dims=0)
    return perm


def run_c4_native_method(a: Any) -> dict[str, Any]:
    """Execute calibrated_source or native_lowrank cell with full manifest & C5 logging."""
    method = a.method
    assert method in {"calibrated_source", "native_lowrank"}
    dev = parse_device(a.device)
    dt = parse_dtype(a.dtype)
    use_pinned = not getattr(a, "no_pinned_revisions", False)
    git_state = enforce_clean_tree_for_gpu(dev)

    set_seed(a.seed, deterministic=getattr(a, "deterministic", False))
    configure_runtime(dev, threads=getattr(a, "threads", None))

    run_id = getattr(a, "run_id", None) or make_run_id("c4")
    run_dir = getattr(a, "run_dir", None) or os.path.join("runs", run_id)
    src_name = a.src[2:] if a.src.startswith("S:") else a.src
    cell_id = getattr(a, "cell_id", None) or (
        f"S{src_name.replace('/', '_')}_T{a.tgt.replace('/', '_')}_k{a.k}_{a.obj}_{method}_s{a.seed}"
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
    tok_check = verify_tokenizers_identical(
        src_name, a.tgt, src_revision=a.src_rev, tgt_revision=a.tgt_rev, use_pinned=use_pinned
    )

    fit = make_sequences(
        "pile", a.n_fit, a.seq, "fit", seed=a.seed, tok=tok_tgt,
        dataset_revision=a.dataset_rev, use_pinned=use_pinned, device="cpu",
    )
    evs = {
        "pile": make_sequences(
            "pile", a.n_eval, a.seq, "eval", seed=100 + a.seed, tok=tok_tgt,
            dataset_revision=a.dataset_rev, use_pinned=use_pinned, device="cpu",
        ),
        "wiki": make_sequences(
            "wiki", a.n_eval, a.seq, "eval", seed=100 + a.seed, tok=tok_tgt,
            dataset_revision=a.dataset_rev, use_pinned=use_pinned, device="cpu",
        ),
    }
    fit = fit.to(dev)
    evs = {name: ev.to(dev) for name, ev in evs.items()}

    T = load(a.tgt, revision=a.tgt_rev, device=dev, dtype=dt, use_pinned=use_pinned)
    S = load(src_name, revision=a.src_rev, device=dev, dtype=dt, use_pinned=use_pinned)
    LT = n_layers(T)
    LS = n_layers(S)
    assert 0 <= a.k <= LT
    V = min(int(S.config.vocab_size), int(T.config.vocab_size))
    d_src = int(S.config.hidden_size)

    B = a.batch_size
    # Compute source hidden normalization stats for native_lowrank stability
    sx_sum = torch.zeros(d_src, dtype=torch.float64, device=dev)
    sx_sq = torch.zeros(d_src, dtype=torch.float64, device=dev)
    n_tok = 0
    X_fit_batches = []
    for i in range(0, a.n_fit, B):
        ids = fit[i : i + B]
        X = source_hidden(S, ids)
        X_fit_batches.append((X.detach(), ids))
        Xf = X[:, 1:].reshape(-1, d_src).double()
        sx_sum += Xf.sum(0)
        sx_sq += (Xf * Xf).sum(0)
        n_tok += int(Xf.shape[0])
    mx = (sx_sum / max(n_tok, 1)).float()
    sx = (sx_sq / max(n_tok, 1) - mx.double() ** 2).clamp_min(1e-8).sqrt().float()

    rank = int(getattr(a, "lowrank_r", 64))
    if method == "calibrated_source":
        log_tau = torch.nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
        params: list[torch.nn.Parameter] = [log_tau]
        adapter_params = 1
        adapter_flops = float(V)

        def forward_q(X: torch.Tensor, lS: torch.Tensor) -> torch.Tensor:
            tau = torch.exp(log_tau).clamp(0.05, 20.0)
            return lS[..., :V].float() / tau

        extra_state = {"log_tau": log_tau}
    else:
        g_init = torch.Generator(device="cpu").manual_seed(a.seed + 7)
        A_init = torch.randn(d_src, rank, generator=g_init, dtype=torch.float32) * (d_src**-0.5)
        A = torch.nn.Parameter(A_init.to(dev))
        B_mat = torch.nn.Parameter(torch.zeros(rank, V, device=dev, dtype=torch.float32))
        c_bias = torch.nn.Parameter(torch.zeros(V, device=dev, dtype=torch.float32))
        params = [A, B_mat, c_bias]
        adapter_params = int(A.numel() + B_mat.numel() + c_bias.numel())
        adapter_flops = float(2 * (d_src * rank + rank * V))

        def forward_q(X: torch.Tensor, lS: torch.Tensor) -> torch.Tensor:
            Xn = (X.float() - mx) / sx
            delta = (Xn @ A) @ B_mat + c_bias
            return lS[..., :V].float() + delta

        extra_state = {"A": A, "B": B_mat, "c_bias": c_bias, "mx": mx, "sx": sx, "rank": rank}

    opt = torch.optim.Adam(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(a.steps, 1))
    g_step = torch.Generator(device="cpu").manual_seed(a.seed)
    train_log = []

    with torch.enable_grad():
        for step in range(1, a.steps + 1):
            idx = int(torch.randint(len(X_fit_batches), (1,), generator=g_step).item())
            X_b, ids_b = X_fit_batches[idx]
            with torch.no_grad():
                lT_b = T(input_ids=ids_b, use_cache=False).logits[..., :V].float()
                lS_b = S(input_ids=ids_b, use_cache=False).logits[..., :V].float()
                lp = torch.log_softmax(lT_b, -1)
            logits_q = forward_q(X_b, lS_b)
            lq = torch.log_softmax(logits_q, -1)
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
    del X_fit_batches

    src_flops = LS * block_flops_per_token(S, a.seq) + head_flops_per_token(S)
    target_flops = LT * block_flops_per_token(T, a.seq) + head_flops_per_token(T)
    args_dict = dict(vars(a))
    args_dict["device"] = str(dev)
    args_dict["dtype"] = dtype_name(dt)
    args_dict["out"] = out_path
    args_dict["run_id"] = run_id
    args_dict["cell_id"] = cell_id

    result: dict[str, Any] = {
        "cell_id": cell_id,
        "method": method,
        "adapter_params": adapter_params,
        "args": args_dict,
        "revisions": {
            "src": getattr(S, "_xscale_revision", None),
            "tgt": getattr(T, "_xscale_revision", None),
            "tgt_family": getattr(T, "_xscale_family", None),
            "tokenizer_verified": tok_check,
        },
        "flops": {
            "source": src_flops,
            "stitched": src_flops + adapter_flops,
            "target": target_flops,
        },
        "train_log": train_log,
        "fit_hash": seq_hash(fit),
        "eval": {},
    }
    if method == "calibrated_source":
        result["learned_temperature"] = float(torch.exp(extra_state["log_tau"]).item())

    c5_tensors: dict[str, dict[str, torch.Tensor]] = {}
    c5_max_tokens = int(getattr(a, "c5_max_tokens", 2048))
    save_c5_tensors = not getattr(a, "no_c5_tensors", False)

    for name, ev in evs.items():
        per: dict[str, dict[str, list[float]]] = {"stitched": {}, "source": {}, "target": {}}
        Xs, Ys, YNs = [], [], []
        for i in range(0, a.n_eval, B):
            ids = ev[i : i + B]
            with torch.no_grad():
                RTk = residual_at(T, ids, a.k)
                lT = T(input_ids=ids, use_cache=False).logits[..., :V]
                RS, lS = residuals(S, ids)
                lS = lS[..., :V]
                X = source_final_state(S, RS[LS])
                lq = forward_q(X, lS)
                yn_b = source_final_state(T, RTk[:, 1:]).float()
            Xs.append(X[:, 1:].reshape(-1, X.shape[-1]).float())
            Ys.append(RTk[:, 1:].reshape(-1, RTk.shape[-1]).float())
            YNs.append(yn_b.reshape(-1, yn_b.shape[-1]))
            n_pos = ids.shape[1] - 2
            per["stitched"].setdefault("kl_to_source", []).extend(
                token_metrics(lS, lq, ids)["kl"].view(-1, n_pos).mean(1).tolist()
            )
            for tag, lg in [("stitched", lq), ("source", lS), ("target", lT)]:
                mt = token_metrics(lT, lg, ids)
                for key, v in mt.items():
                    per[tag].setdefault(key, []).extend(v.view(-1, n_pos).mean(1).tolist())

        X_all = torch.cat(Xs)
        Y_all = torch.cat(Ys)
        YN_all = torch.cat(YNs)
        perm = torch.randperm(
            X_all.shape[0],
            generator=torch.Generator(device="cpu").manual_seed(0),
        )
        sub = perm[:4000].to(X_all.device)
        result["eval"][name] = {
            "per_seq": {k2: v for k2, v in per.items() if v},
            "r2_heldout": 0.0,
            "r2_dim_mean": 0.0,
            "cka": linear_cka(X_all[sub], Y_all[sub]),
            "cka_post_norm": linear_cka(X_all[sub], YN_all[sub]),
            "eval_hash": seq_hash(ev),
        }
        if save_c5_tensors:
            sub_c5 = perm[:c5_max_tokens].to(X_all.device)
            c5_tensors[name] = {
                "X_sub": X_all[sub_c5].detach().cpu(),
                "Y_sub": Y_all[sub_c5].detach().cpu(),
                "YN_sub": YN_all[sub_c5].detach().cpu(),
                "P_sub": Y_all[sub_c5].detach().cpu() * 0.0,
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
        phase=getattr(a, "phase", "C4"),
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
            "method": method,
            **{
                k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                for k, v in extra_state.items()
            },
        },
        map_path,
    )
    if save_c5_tensors:
        c5_dir = os.path.dirname(c5_path)
        if c5_dir:
            os.makedirs(c5_dir, exist_ok=True)
        torch.save({"cell_id": cell_id, "method": method, "args": args_dict, "splits": c5_tensors}, c5_path)

    pe = result["eval"]["pile"]["per_seq"]
    kl_st = sum(pe["stitched"]["kl"]) / len(pe["stitched"]["kl"])
    kl_src = sum(pe["source"]["kl"]) / len(pe["source"]["kl"])
    print(
        f"{a.src} -> {a.tgt} k {a.k} {method} seed {a.seed} [{dev.type}/{dtype_name(dt)}] "
        f"| KL {kl_st:.3f} (source {kl_src:.3f}) | {result['seconds']}s",
        flush=True,
    )
    return result
