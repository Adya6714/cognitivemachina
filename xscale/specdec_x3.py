"""X3: real speculative sampling (pythia-70m draft -> pythia-410m target) vs the i.i.d. acceptance formula.
Prereg: docs/07_preregistration_X3.md."""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
from xscale.common import (
    configure_runtime,
    default_device,
    load,
    make_sequences,
    parse_device,
    parse_dtype,
    save_json,
    set_seed,
    tokenizer,
)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("n_prompts", nargs="?", type=int, default=48)
    p.add_argument("new_tokens", nargs="?", type=int, default=96)
    p.add_argument("--device", choices=["cpu", "cuda"], default=default_device())
    p.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/X3/specdec_70m_410m.json")
    args = p.parse_args(argv)

    dev = parse_device(args.device)
    dt = parse_dtype(args.dtype)
    set_seed(args.seed)
    configure_runtime(dev, threads=int(os.environ.get("X3_THREADS", "1")))

    NP = args.n_prompts
    NEW = args.new_tokens
    q_m = load("70m", device=dev, dtype=dt)
    p_m = load("410m", device=dev, dtype=dt)
    tok = tokenizer("410m")
    V = min(q_m.config.vocab_size, p_m.config.vocab_size)

    def probs(logits: torch.Tensor) -> torch.Tensor:
        return torch.softmax(logits[..., :V].double(), -1)

    def crop(cache, n: int) -> None:
        extra = cache.get_seq_length() - n
        if extra > 0:
            cache.crop(-extra)

    def fwd(m, ids: torch.Tensor, cache):
        with torch.no_grad():
            out = m(input_ids=ids, past_key_values=cache, use_cache=True)
        return out.logits[0], out.past_key_values

    # ---------------------------------------------------------------- teacher-forced alpha
    tf = make_sequences("pile", 64, 128, "eval", seed=201, tok=tok, device=dev)
    a_tf = []
    with torch.no_grad():
        for i in range(len(tf)):
            p_dist = probs(p_m(input_ids=tf[i : i + 1]).logits[0, 1:-1])
            q_dist = probs(q_m(input_ids=tf[i : i + 1]).logits[0, 1:-1])
            a_tf.append((1 - 0.5 * (p_dist - q_dist).abs().sum(-1)).cpu().numpy())
    a_tf_seq = np.array([a.mean() for a in a_tf])

    # ---------------------------------------------------------------- cache correctness unit test
    ids = tf[:1, :40]
    with torch.no_grad():
        full = p_m(input_ids=ids).logits[0]
    l1, c = fwd(p_m, ids[:, :30], None)
    l2, c = fwd(p_m, ids[:, 30:35], c)
    crop(c, 32)
    l3, c = fwd(p_m, ids[:, 32:40], c)

    def tvd(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((0.5 * (probs(a) - probs(b)).abs().sum(-1)).max())

    cache_err = max(tvd(l2, full[30:35]), tvd(l3, full[32:40]))
    print(
        "cache unit test max TV(cached, uncached) =",
        cache_err,
        "| max logit diff",
        float(max((l2 - full[30:35]).abs().max(), (l3 - full[32:40]).abs().max())),
        flush=True,
    )
    assert cache_err < (1e-2 if dt != torch.float32 else 1e-4)

    prompts = make_sequences("pile", NP, 32, "eval", seed=200, tok=tok, device=dev)

    def spec_generate(prompt: torch.Tensor, gamma: int, gen: torch.Generator):
        seq = prompt[0].tolist()
        pc = qc = None
        p_len = q_len = 0
        steps = []
        while len(seq) - len(prompt[0]) < NEW:
            if qc is not None:
                crop(qc, q_len)
            lq, qc = fwd(q_m, torch.tensor([seq[q_len:]], device=dev), qc)
            q_len = len(seq)
            drafts, qdist = [], []
            for j in range(gamma):
                qd = probs(lq[-1])
                x = int(torch.multinomial(qd.cpu(), 1, generator=gen).item())
                drafts.append(x)
                qdist.append(qd)
                if j < gamma - 1:
                    lq, qc = fwd(q_m, torch.tensor([[x]], device=dev), qc)
                    q_len += 1
            if pc is not None:
                crop(pc, p_len)
            lp, pc = fwd(p_m, torch.tensor([seq[p_len:] + drafts], device=dev), pc)
            pd = probs(lp[-(gamma + 1) :])
            alphas = [float(1 - 0.5 * (pd[j] - qdist[j]).abs().sum()) for j in range(gamma)]
            a = 0
            new = None
            for j in range(gamma):
                x = drafts[j]
                if float(torch.rand(1, generator=gen).item()) < min(1.0, float(pd[j, x] / qdist[j][x])):
                    a += 1
                else:
                    r = (pd[j] - qdist[j]).clamp(min=0)
                    new = int(torch.multinomial((r / r.sum()).cpu(), 1, generator=gen).item())
                    break
            if new is None:
                new = int(torch.multinomial(pd[gamma].cpu(), 1, generator=gen).item())
            old = len(seq)
            seq += drafts[:a] + [new]
            p_len = old + a
            q_len = min(q_len, old + a)
            steps.append({"acc": a, "alphas": alphas[: a + 1]})
        return steps

    res = {
        "n_prompts": NP,
        "new_tokens": NEW,
        "cache_unit_test": cache_err,
        "alpha_tf_mean": float(np.concatenate(a_tf).mean()),
        "alpha_tf_seq": a_tf_seq.tolist(),
        "gamma": {},
    }
    for gamma, seed in [(2, 11), (4, 12), (8, 13)]:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        t0 = time.time()
        per = []
        for i in range(NP):
            st = spec_generate(prompts[i : i + 1], gamma, gen)
            per.append(
                {
                    "acc": [s["acc"] for s in st],
                    "a1": [s["alphas"][0] for s in st],
                    "alphas": [s["alphas"] for s in st],
                }
            )
        res["gamma"][gamma] = {"seed": seed, "per_prompt": per, "seconds": time.time() - t0}
        R = np.mean([np.mean(np.array(p_item["acc"]) + 1) for p_item in per])
        print(f"gamma {gamma}: realised tokens/call {R:.3f} | {time.time() - t0:.0f}s", flush=True)
        save_json(res, args.out)
    print("X3_DONE")


if __name__ == "__main__":
    main()
