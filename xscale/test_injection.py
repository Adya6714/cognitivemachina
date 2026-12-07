"""Unit test: run_upper(R_k, k) must reproduce the full-model logits for every k."""
from __future__ import annotations

import argparse
import sys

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
    set_seed,
    tokenizer,
)


def main(name: str = "70m", device: str = "cpu", dtype: str = "float32", seed: int = 1) -> None:
    dev = parse_device(device)
    dt = parse_dtype(dtype)
    set_seed(seed)
    configure_runtime(dev)

    m = load(name, device=dev, dtype=dt)
    tok = tokenizer(name)
    ids = make_sequences("pile", 2, 64, "fit", seed=seed, tok=tok, device=dev)
    R, logits = residuals(m, ids)
    assert len(R) == n_layers(m) + 1
    worst = 0.0
    for k in range(n_layers(m) + 1):
        out = run_upper(m, R[k], k)
        worst = max(worst, float((out - logits).abs().max().item()))
    print(f"{name} [{dev.type}/{dtype}] max |diff| over k: {worst}")
    tol = 1e-1 if dt.is_floating_point and dtype in {"bfloat16", "bf16", "float16", "fp16"} else 1e-3
    assert worst < tol, worst


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="*", default=["70m", "160m"])
    p.add_argument("--device", choices=["cpu", "cuda"], default=default_device())
    p.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    for n in args.models:
        main(n, device=args.device, dtype=args.dtype, seed=args.seed)
    print("OK")
