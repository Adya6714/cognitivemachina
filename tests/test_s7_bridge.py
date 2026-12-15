"""CPU tests for S7 bridge (no downloads, no CR imports)."""
from __future__ import annotations

import numpy as np

from xscale.s7_bridge import (
    REQUIRED_EXPORT_FIELDS,
    cpu_alignment_test,
    cr_export_contract,
    functional_transfer_harness,
    run_cpu_smoke,
    validate_export_manifest,
)


def test_export_contract_lists_causal_probe() -> None:
    c = cr_export_contract()
    assert c["no_runtime_cross_repo_dependency"] is True
    names = {f["name"] for f in c["required_files"]}
    assert "manifest.json" in names
    assert "causal_probe.json" in names
    assert "causal_probe_spec" in REQUIRED_EXPORT_FIELDS


def test_validate_manifest_requires_causal_probe() -> None:
    bad = {f: "x" for f in REQUIRED_EXPORT_FIELDS}
    bad["causal_probe_spec"] = {}
    errs = validate_export_manifest(bad)
    assert any("causal_probe" in e for e in errs)


def test_alignment_and_functional_smoke() -> None:
    rng = np.random.default_rng(0)
    h = rng.normal(size=(40, 16))
    labels = (h @ rng.normal(size=(16,))).ravel()
    align = cpu_alignment_test(h, h + 0.05 * rng.normal(size=h.shape), cka_min=0.01)
    assert align.cka_linear > 0.5
    func = functional_transfer_harness(h, labels, range(30), range(30, 40))
    assert func["transfer_claim_allowed"] is True
    assert func["delta_vs_shuffle"] > 0.05


def test_run_cpu_smoke_ok() -> None:
    out = run_cpu_smoke(seed=0)
    assert out["status"] == "cpu_smoke_ok"
    assert "export_contract" in out
