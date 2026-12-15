"""CPU end-to-end smoke tests (pythia-70m) + heavy CPU & GPU-only markers."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts.verify_run import generate_checksums, verify_checksums
from xscale.analyze_c5 import analyze_run
from xscale.common import verify_tokenizers_identical
from xscale.run_cell import run_cell


def _base_smoke_args(run_dir: Path, run_id: str, **overrides) -> SimpleNamespace:
    d = {
        "src": "self:2",
        "tgt": "70m",
        "k": 4,
        "obj": "kl",
        "method": "stitch",
        "lowrank_r": 16,
        "train_to": "target",
        "seed": 0,
        "n_fit": 4,
        "n_eval": 2,
        "seq": 32,
        "steps": 4,
        "lr": 3e-3,
        "batch_size": 2,
        "device": "cpu",
        "dtype": "float32",
        "src_rev": None,
        "tgt_rev": None,
        "dataset_rev": None,
        "no_pinned_revisions": False,
        "threads": 2,
        "deterministic": False,
        "run_id": run_id,
        "run_dir": str(run_dir),
        "cell_id": None,
        "phase": "smoke",
        "manifest_out": None,
        "storage_gb": 100.0,
        "c5_max_tokens": 64,
        "no_c5_tensors": False,
        "map_out": None,
        "c5_out": None,
        "progress_log": None,
        "out": None,
    }
    d.update(overrides)
    return SimpleNamespace(**d)


def test_cpu_smoke_e2e_pythia70m_fit_inject_eval_c5_verify(tmp_path: Path) -> None:
    run_id = "smoke_stitch"
    run_dir = tmp_path / run_id
    args = _base_smoke_args(run_dir, run_id, src="self:2", tgt="70m", k=4, obj="kl", steps=4)
    res = run_cell(args)

    cell_id = res["cell_id"]
    assert (run_dir / "manifest.json").exists()
    assert (run_dir / "cells" / f"{cell_id}.json").exists()
    assert (run_dir / "maps" / f"{cell_id}.pt").exists()
    assert (run_dir / "c5" / f"{cell_id}.pt").exists()
    assert res["eval"]["pile"]["per_seq"]["stitched"]["kl"]
    assert res["eval"]["wiki"]["per_seq"]["stitched"]["kl"]
    assert "cka_mapped" in res["eval"]["pile"]
    assert "r2_dim_mean" in res["eval"]["pile"]

    summary = analyze_run(run_dir)
    assert summary["n_cells"] == 1
    assert summary["n_offline_tensor_cells"] == 1
    assert (run_dir / "analysis" / "c5_summary.json").exists()
    assert (run_dir / "analysis" / "c5_tables.md").exists()

    generate_checksums(run_dir)
    ok, errs = verify_checksums(run_dir)
    assert ok, errs


def test_cpu_smoke_c4_methods_pythia70m(tmp_path: Path) -> None:
    run_id = "smoke_c4"
    run_dir = tmp_path / run_id
    for method in ("calibrated_source", "native_lowrank", "shuffled_control"):
        args = _base_smoke_args(
            run_dir,
            run_id,
            src="S:70m",
            tgt="70m",
            k=4,
            obj="kl",
            method=method,
            lowrank_r=8,
            steps=3,
        )
        res = run_cell(args)
        assert res["method"] == method
        assert (run_dir / "cells" / f"{res['cell_id']}.json").exists()
        assert (run_dir / "maps" / f"{res['cell_id']}.pt").exists()
        assert (run_dir / "c5" / f"{res['cell_id']}.pt").exists()
        if method == "native_lowrank":
            # At step 0, zero-initialized low-rank correction equals native source logits -> KL(source||target)
            assert res["train_log"][0][0] == 0
            assert res["train_log"][0][1] < 1e-4

    cell_files = sorted((run_dir / "cells").glob("*.json"))
    assert len(cell_files) == 3, [p.name for p in cell_files]
    summary = analyze_run(run_dir)
    assert summary["n_cells"] == 3
    generate_checksums(run_dir)
    ok, errs = verify_checksums(run_dir)
    assert ok, errs


@pytest.mark.heavy
def test_heavy_cpu_c0_mse_parity(tmp_path: Path) -> None:
    from xscale.parity import run_parity

    rep = run_parity(
        cells=["S70m_T410m_k12_mse_s0"],
        device="cpu",
        dtype="float32",
        out_dir=str(tmp_path / "c0_heavy"),
    )
    assert rep["passed"] is True


@pytest.mark.gpu
def test_gpu_c0_parity_all_three_cells(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from xscale.parity import run_parity

    rep = run_parity(
        device="cuda",
        dtype="float32",
        out_dir=str(tmp_path / "c0_gpu"),
    )
    assert rep["passed"] is True


@pytest.mark.gpu
def test_gpu_qwen3_tokenizer_and_bfloat16_self_injection() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from xscale.common import load, n_layers, residuals, run_upper

    info = verify_tokenizers_identical("qwen3-0.6b", "qwen3-1.7b")
    assert info["verified"] is True
    m = load("qwen3-1.7b", device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(0, 1000, (1, 16), device="cuda")
    RS, full_logits = residuals(m, ids)
    inj = run_upper(m, RS[n_layers(m) // 2], n_layers(m) // 2)
    assert (inj - full_logits).abs().max().item() < 1e-2
