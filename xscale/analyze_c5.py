"""Offline C5 analysis: computes CKA (raw, mapped, post-norm, whitened), R-squared (pooled,
per-dim, offline Ridge refit), functional depth curves (KL, D_k, delta_k, acc, top1, CE),
and CM-G1 / CM-G2 gate diagnostics from runs/<run_id>/ without GPU or model weights."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, ".")
from xscale.common import linear_cka, save_json
from xscale.ridge import RidgeAcc


def whitened_cka(X: torch.Tensor, Y: torch.Tensor, eps: float = 1e-4) -> float:
    """Regularized ZCA-whitened linear CKA computed offline from saved activation samples."""
    Xd = X.double()
    Yd = Y.double()
    Xc = Xd - Xd.mean(0, keepdim=True)
    Yc = Yd - Yd.mean(0, keepdim=True)
    n = max(Xc.shape[0], 1)

    def whiten(Z: torch.Tensor) -> torch.Tensor:
        cov = (Z.T @ Z) / n
        evals, evecs = torch.linalg.eigh(cov)
        inv_sqrt = (evals.clamp_min(0.0) + eps * evals.clamp_min(0.0).mean().clamp_min(1e-12)).rsqrt()
        return Z @ (evecs * inv_sqrt.unsqueeze(0)) @ evecs.T

    return linear_cka(whiten(Xc), whiten(Yc))


def offline_c5_from_tensors(c5_pt: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Recompute CKA & R2 variants strictly offline from runs/<run_id>/c5/<cell_id>.pt."""
    out: dict[str, dict[str, float]] = {}
    splits = c5_pt.get("splits", {})
    for split_name, td in splits.items():
        X = td["X_sub"].float()
        Y = td["Y_sub"].float()
        YN = td.get("YN_sub")
        P = td["P_sub"].float()
        resid = ((Y - P) ** 2).sum()
        tot = ((Y - Y.mean(0)) ** 2).sum()
        r2_pooled = float(1.0 - resid / tot) if float(tot) > 0.0 else 0.0

        ym = Y.mean(0)
        v_tot = ((Y - ym) ** 2).sum(0)
        v_res = ((Y - P) ** 2).sum(0)
        valid = v_tot > 1e-12
        r2_dim = float((1.0 - v_res[valid] / v_tot[valid]).mean().item()) if bool(valid.any()) else 0.0

        acc = RidgeAcc(X.shape[-1], Y.shape[-1], device="cpu")
        acc.add(X, Y)
        W_off, b_off = acc.solve(1e-3, out_dtype=torch.float32)
        r2_ridge_refit = acc.train_r2(W_off, b_off)

        stats_split: dict[str, float] = {
            "cka_raw_offline": linear_cka(X, Y),
            "cka_mapped_offline": linear_cka(P, Y),
            "cka_whitened_offline": whitened_cka(X, Y),
            "r2_pooled_offline": r2_pooled,
            "r2_dim_mean_offline": r2_dim,
            "r2_ridge_refit_offline": r2_ridge_refit,
            "n_tokens_saved": int(X.shape[0]),
        }
        if YN is not None:
            YNf = YN.float()
            stats_split["cka_post_norm_offline"] = linear_cka(X, YNf)
            stats_split["cka_mapped_post_norm_offline"] = linear_cka(P, YNf)
        out[split_name] = stats_split
    return out


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, n_boot: int = 10000) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return [float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def seed_t_ci(seed_means: list[float]) -> dict[str, Any]:
    arr = np.asarray(seed_means, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean())
    if n < 2:
        return {"n_seeds": n, "mean": mean, "sd": 0.0, "ci95": [mean, mean]}
    sd = float(arr.std(ddof=1))
    hw = float(stats.t.ppf(0.975, df=n - 1) * sd / np.sqrt(n))
    return {"n_seeds": n, "mean": mean, "sd": sd, "ci95": [mean - hw, mean + hw]}


def _group_key(cell: dict[str, Any]) -> tuple[str, str, str, str, int]:
    a = cell["args"]
    method = str(cell.get("method", a.get("method", "stitch")))
    return (str(a["src"]), str(a["tgt"]), str(a["obj"]), method, int(a["k"]))


def analyze_run(run_dir: str | Path, out_dir: str | Path | None = None) -> dict[str, Any]:
    run_path = Path(run_dir)
    cell_files = sorted(glob.glob(str(run_path / "cells" / "*.json")))
    if not cell_files:
        # Fallback if cell JSONs sit directly under run_dir
        cell_files = sorted(
            f for f in glob.glob(str(run_path / "*.json"))
            if os.path.basename(f) not in {"manifest.json", "parity_report.json", "c5_summary.json"}
        )
    if not cell_files:
        raise FileNotFoundError(f"No cell JSON files found under {run_path}")

    manifest_path = run_path / "manifest.json"
    manifest = json.load(open(manifest_path, "r", encoding="utf-8")) if manifest_path.exists() else None

    cells_data: list[dict[str, Any]] = []
    offline_recomputed: dict[str, Any] = {}
    grouped: dict[tuple[str, str, str, str], dict[int, dict[int, dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(dict)
    )

    for cf in cell_files:
        with open(cf, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        cells_data.append(d)
        cid = d.get("cell_id") or Path(cf).stem
        c5_file = run_path / "c5" / f"{cid}.pt"
        if c5_file.exists():
            c5_pt = torch.load(c5_file, map_location="cpu", weights_only=True)
            offline_recomputed[cid] = offline_c5_from_tensors(c5_pt)

        src, tgt, obj, method, k = _group_key(d)
        seed = int(d["args"]["seed"])
        grouped[(src, tgt, obj, method)][k][seed] = d

    rng = np.random.default_rng(12345)
    curves: dict[str, Any] = {}
    cm_g1_candidates = []
    cm_g2_families: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for (src, tgt, obj, method), by_k in sorted(grouped.items()):
        curve_key = f"{src}|{tgt}|{obj}|{method}"
        ks_sorted = sorted(by_k.keys())
        max_k = max(ks_sorted)
        rows = []

        for k in ks_sorted:
            seed_map = by_k[k]
            seeds = sorted(seed_map.keys())
            split_stats: dict[str, Any] = {}

            for sp in ("pile", "wiki"):
                avail = [s for s in seeds if sp in seed_map[s].get("eval", {})]
                if not avail:
                    continue

                def seq_matrix(tag: str, metric: str, seed_list: list[int], split_name: str = sp) -> np.ndarray | None:
                    arrs = []
                    for s in seed_list:
                        ps = seed_map[s]["eval"][split_name]["per_seq"].get(tag, {})
                        if metric in ps:
                            arrs.append(np.asarray(ps[metric], dtype=np.float64))
                    return np.mean(arrs, axis=0) if arrs else None

                sp_out: dict[str, Any] = {"seeds": avail}
                for tag, metrics_list in [
                    ("stitched", ["kl", "tv", "acc", "top1", "ce", "kl_to_source"]),
                    ("source", ["kl", "tv", "acc", "top1", "ce"]),
                    ("target", ["ce"]),
                ]:
                    for metric in metrics_list:
                        m_arr = seq_matrix(tag, metric, avail)
                        if m_arr is not None:
                            sp_out[f"{tag}_{metric}"] = bootstrap_ci(m_arr, rng)

                kl_st = seq_matrix("stitched", "kl", avail)
                kl_src = seq_matrix("source", "kl", avail)
                if kl_st is not None and kl_src is not None:
                    sp_out["delta_kl"] = bootstrap_ci(kl_src - kl_st, rng)

                if kl_st is not None:
                    per_seed_kl = [
                        float(np.mean(seed_map[s]["eval"][sp]["per_seq"]["stitched"]["kl"]))
                        for s in avail
                    ]
                    sp_out["stitched_kl_seed_summary"] = seed_t_ci(per_seed_kl)

                # D_k = KL(q_L) - KL(q_k) on seed-matched terminal depth
                if k != max_k:
                    common_seeds = sorted(set(avail) & set(by_k[max_k].keys()))
                    common_seeds = [
                        s for s in common_seeds if sp in by_k[max_k][s].get("eval", {})
                    ]
                    if common_seeds:
                        kl_L = np.mean(
                            [
                                np.asarray(
                                    by_k[max_k][s]["eval"][sp]["per_seq"]["stitched"]["kl"],
                                    dtype=np.float64,
                                )
                                for s in common_seeds
                            ],
                            axis=0,
                        )
                        kl_k = seq_matrix("stitched", "kl", common_seeds)
                        assert kl_k is not None
                        dk_arr = kl_L - kl_k
                        sp_out["D_k"] = bootstrap_ci(dk_arr, rng)
                        sp_out["D_k_frac_pos"] = float((dk_arr > 0.0).mean())
                        dk_seeds = [
                            float(
                                np.mean(by_k[max_k][s]["eval"][sp]["per_seq"]["stitched"]["kl"])
                                - np.mean(seed_map[s]["eval"][sp]["per_seq"]["stitched"]["kl"])
                            )
                            for s in common_seeds
                        ]
                        sp_out["D_k_seed_summary"] = seed_t_ci(dk_seeds)

                # Representational metrics (mean across seeds; prefer offline-recomputed if present)
                r2_vals, r2_dim_vals, cka_vals, cka_pn_vals, cka_wh_vals = [], [], [], [], []
                for s in avail:
                    ev_sp = seed_map[s]["eval"][sp]
                    cid = seed_map[s].get("cell_id") or default_cell_id_fallback(src, tgt, k, obj, s, method)
                    off = offline_recomputed.get(cid, {}).get(sp, {})
                    r2_vals.append(float(off.get("r2_pooled_offline", ev_sp.get("r2_heldout", 0.0))))
                    r2_dim_vals.append(float(off.get("r2_dim_mean_offline", ev_sp.get("r2_dim_mean", 0.0))))
                    cka_vals.append(float(off.get("cka_raw_offline", ev_sp.get("cka", 0.0))))
                    if "cka_post_norm_offline" in off or "cka_post_norm" in ev_sp:
                        cka_pn_vals.append(float(off.get("cka_post_norm_offline", ev_sp.get("cka_post_norm", 0.0))))
                    if "cka_whitened_offline" in off:
                        cka_wh_vals.append(float(off["cka_whitened_offline"]))

                sp_out["r2"] = float(np.mean(r2_vals)) if r2_vals else None
                sp_out["r2_dim_mean"] = float(np.mean(r2_dim_vals)) if r2_dim_vals else None
                sp_out["cka"] = float(np.mean(cka_vals)) if cka_vals else None
                sp_out["cka_post_norm"] = float(np.mean(cka_pn_vals)) if cka_pn_vals else None
                sp_out["cka_whitened"] = float(np.mean(cka_wh_vals)) if cka_wh_vals else None
                split_stats[sp] = sp_out

            # Optimization curve summary
            tlogs = [seed_map[s].get("train_log", []) for s in seeds if seed_map[s].get("train_log")]
            train_curve = None
            if tlogs:
                steps = [pt[0] for pt in tlogs[0]]
                mean_losses = [
                    float(np.mean([tl[idx][1] for tl in tlogs if idx < len(tl)]))
                    for idx in range(len(steps))
                ]
                train_curve = list(zip(steps, mean_losses))

            rows.append(
                {
                    "k": k,
                    "seeds": seeds,
                    "train_curve": train_curve,
                    "eval": split_stats,
                }
            )

        # Dissociation summary on Pile if >=2 depths (pooled display + seed-level formal test)
        dissoc = {}
        pile_rows = [r for r in rows if "pile" in r["eval"] and "stitched_kl" in r["eval"]["pile"]]
        if len(pile_rows) >= 2:
            ks_p = [r["k"] for r in pile_rows]
            kls = [r["eval"]["pile"]["stitched_kl"][0] for r in pile_rows]
            ckas = [r["eval"]["pile"]["cka"] or 0.0 for r in pile_rows]
            r2s = [r["eval"]["pile"]["r2"] or 0.0 for r in pile_rows]
            best_kl_k = ks_p[int(np.argmin(kls))]
            peak_cka_k = ks_p[int(np.argmax(ckas))]
            peak_r2_k = ks_p[int(np.argmax(r2s))]
            rho_cka = float(stats.spearmanr(ckas, [-x for x in kls]).statistic) if len(pile_rows) >= 3 else None
            # Formal seed-level test (depths as observed in this curve; treat as predeclared for the run)
            from xscale.dissociation import seed_level_dissociation

            per_seed_rows = []
            for seed in sorted({s for r in pile_rows for s in r["seeds"]}):
                cka_s, r2_s, kl_s = [], [], []
                ok = True
                for k in ks_p:
                    cell = by_k[k].get(seed)
                    if cell is None:
                        ok = False
                        break
                    ev = cell["eval"]["pile"]
                    cka_s.append(float(ev.get("cka") or 0.0))
                    r2_s.append(float(ev.get("r2_heldout") or 0.0))
                    kl_s.append(float(np.mean(ev["per_seq"]["stitched"]["kl"])))
                if ok:
                    per_seed_rows.append({"seed": seed, "depths": ks_p, "cka": cka_s, "r2": r2_s, "kl": kl_s})
            seed_test = seed_level_dissociation(per_seed_rows, predeclared_depths=ks_p)
            dissoc = {
                "best_function_k": best_kl_k,
                "peak_cka_k": peak_cka_k,
                "peak_r2_k": peak_r2_k,
                "dissociated_peak": best_kl_k != peak_cka_k,
                "spearman_cka_vs_neg_kl": None if rho_cka is None or np.isnan(rho_cka) else rho_cka,
                "seed_level_test": seed_test,
                "warning": (
                    "Do not select best depth on evaluation and then claim an unbiased effect "
                    "at that depth. Fitting seeds ≠ independent model replication."
                ),
            }

        curves[curve_key] = {
            "src": src,
            "tgt": tgt,
            "obj": obj,
            "method": method,
            "max_k": max_k,
            "depths": rows,
            "dissociation_pile": dissoc,
        }

        if "160m" in src and tgt == "1b":
            cm_g1_candidates.append(curves[curve_key])
        fam = "qwen3" if "qwen3" in tgt.lower() else "gpt_neox"
        if dissoc:
            cm_g2_families[fam].append({"curve": curve_key, **dissoc})

    summary = {
        "schema_version": "1.1",
        "run_dir": str(run_path),
        "n_cells": len(cells_data),
        "n_offline_tensor_cells": len(offline_recomputed),
        "manifest": manifest,
        "curves": curves,
        "offline_cell_metrics": offline_recomputed,
        "gates": {
            "CM_G1_160m_to_1b": cm_g1_candidates,
            "CM_G2_by_family": dict(cm_g2_families),
        },
    }

    target_out = Path(out_dir) if out_dir is not None else (run_path / "analysis")
    save_json(summary, str(target_out / "c5_summary.json"))

    md = [
        f"# Offline C5 Analysis (`{run_path}`)",
        "",
        f"- Cells analyzed: `{len(cells_data)}` (`{len(offline_recomputed)}` with offline `.pt` tensor checks)",
        "",
        "| curve | k | seeds | Pile KL [CI] | Pile D_k [CI] | Pile CKA | Pile whitened CKA | Pile R2 | Pile R2(dim) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ckey, cval in curves.items():
        for row in cval["depths"]:
            pe = row["eval"].get("pile", {})
            kl_s = f"{pe['stitched_kl'][0]:.3f} [{pe['stitched_kl'][1]:.3f}, {pe['stitched_kl'][2]:.3f}]" if "stitched_kl" in pe else "-"
            dk_s = f"{pe['D_k'][0]:+.3f} [{pe['D_k'][1]:+.3f}, {pe['D_k'][2]:+.3f}]" if "D_k" in pe else "-"
            cka_s = f"{pe['cka']:.3f}" if pe.get("cka") is not None else "-"
            ckaw_s = f"{pe['cka_whitened']:.3f}" if pe.get("cka_whitened") is not None else "-"
            r2_s = f"{pe['r2']:.3f}" if pe.get("r2") is not None else "-"
            r2d_s = f"{pe['r2_dim_mean']:.3f}" if pe.get("r2_dim_mean") is not None else "-"
            md.append(
                f"| {ckey} | {row['k']} | {row['seeds']} | {kl_s} | {dk_s} | {cka_s} | {ckaw_s} | {r2_s} | {r2d_s} |"
            )

    (target_out / "c5_tables.md").parent.mkdir(parents=True, exist_ok=True)
    with open(target_out / "c5_tables.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")

    return summary


def default_cell_id_fallback(src: str, tgt: str, k: int, obj: str, seed: int, method: str) -> str:
    s_tag = ("S" + src[2:].replace("/", "_")) if src.startswith("S:") else src.replace(":", "")
    t_tag = tgt.replace("/", "_")
    m_tag = "" if method == "stitch" else f"_{method}"
    return f"{s_tag}_T{t_tag}_k{k}_{obj}{m_tag}_s{seed}"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Offline C5 analysis from runs/<run_id>/ logs")
    p.add_argument("run_dir", help="Path to runs/<run_id>")
    p.add_argument("--out_dir", default=None, help="Output directory (defaults to <run_dir>/analysis)")
    args = p.parse_args(argv)
    res = analyze_run(args.run_dir, out_dir=args.out_dir)
    print(f"C5 offline analysis complete: {res['n_cells']} cells -> {args.out_dir or (Path(args.run_dir) / 'analysis')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
