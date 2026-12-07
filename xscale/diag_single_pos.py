"""Amendment A7 (review issue 9): separate per-token representational mismatch from attention-context
corruption. Requires regenerated map checkpoints under runs/E1/<cell>.pt."""
from __future__ import annotations

import argparse
import os
import re
import sys

import torch

sys.path.insert(0, ".")
from xscale.common import (
    configure_runtime,
    default_device,
    load,
    make_sequences,
    n_layers,
    parse_device,
    parse_dtype,
    residuals,
    run_upper,
    save_json,
    set_seed,
    source_final_state,
    tokenizer,
)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cell")
    p.add_argument("n_seq", nargs="?", type=int, default=8)
    p.add_argument("stride", nargs="?", type=int, default=8)
    p.add_argument("--device", choices=["cpu", "cuda"], default=default_device())
    p.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    p.add_argument("--map_dir", default="runs/E1")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    dev = parse_device(args.device)
    dt = parse_dtype(args.dtype)
    configure_runtime(dev, threads=4)

    m = re.match(
        r"S(?P<src>[\w.\-]+?)_T(?P<tgt>[\w.]+)_k(?P<k>\d+)_(?P<obj>\w+?)_s(?P<seed>\d)",
        args.cell,
    )
    if m is None:
        raise ValueError(f"Unexpected cell name format: {args.cell!r}")
    src, tgt, k, seed = m["src"], m["tgt"], int(m["k"]), int(m["seed"])
    set_seed(seed)

    map_path = os.path.join(args.map_dir, f"{args.cell}.pt")
    mp = torch.load(map_path, map_location=dev, weights_only=True)
    S = load(src, device=dev, dtype=dt)
    T = load(tgt, device=dev, dtype=dt)
    LS = n_layers(S)
    tok = tokenizer(tgt)

    def mapf(X: torch.Tensor) -> torch.Tensor:
        if mp["obj"] == "id":
            return X.float()
        X32 = X.float()
        W0 = mp["W0"].to(dev).float()
        b0 = mp["b0"].to(dev).float()
        M = mp["M"].to(dev).float()
        c = mp["c"].to(dev).float()
        mx = mp["mx"].to(dev).float()
        sx = mp["sx"].to(dev).float()
        sy = mp["sy"].to(dev).float()
        return X32 @ W0 + b0 + (((X32 - mx) / sx) @ M / (M.shape[0] ** 0.5) + c) * sy

    ev = make_sequences("pile", args.n_seq, 128, "eval", seed=100 + seed, tok=tok, device=dev)
    positions = list(range(args.stride, 127, args.stride))
    kl_all, kl_single = [], []
    with torch.no_grad():
        for i in range(args.n_seq):
            ids = ev[i : i + 1]
            RT, lT = residuals(T, ids)
            RS, _ = residuals(S, ids)
            X = source_final_state(S, RS[LS])
            H = mapf(X)
            H[:, 0] = RT[k][:, 0].float()
            lp = torch.log_softmax(lT[0].float(), -1)
            lq_all = torch.log_softmax(run_upper(T, H.to(dtype=dt), k)[0].float(), -1)
            Hs = RT[k].float().repeat(len(positions), 1, 1)
            for j, t in enumerate(positions):
                Hs[j, t] = H[0, t]
            lq_s = torch.log_softmax(run_upper(T, Hs.to(dtype=dt), k).float(), -1)
            for j, t in enumerate(positions):
                kl_all.append(float((lp[t].exp() * (lp[t] - lq_all[t])).sum()))
                kl_single.append(float((lp[t].exp() * (lp[t] - lq_s[j, t])).sum()))

    res = {
        "cell": args.cell,
        "n_seq": args.n_seq,
        "positions": positions,
        "kl_all": kl_all,
        "kl_single": kl_single,
        "mean_all": sum(kl_all) / len(kl_all),
        "mean_single": sum(kl_single) / len(kl_single),
    }
    out_path = args.out or os.path.join("runs/E1_diag", f"{args.cell}_singlepos.json")
    save_json(res, out_path)
    print(
        args.cell,
        "KL all-positions %.3f | single-position %.3f | n=%d"
        % (res["mean_all"], res["mean_single"], len(kl_all)),
    )


if __name__ == "__main__":
    main()
