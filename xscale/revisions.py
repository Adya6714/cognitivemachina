"""Pinned Hugging Face model and dataset revisions loaded from configs/revisions.yaml."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
REVISIONS_PATH = REPO_ROOT / "configs" / "revisions.yaml"


@lru_cache(maxsize=1)
def load_revisions(path: str | Path = REVISIONS_PATH) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data


def get_model_spec(name: str) -> dict[str, str]:
    """Return {repo_id, revision, family} for a known short name or HF repo ID."""
    models = load_revisions()["models"]
    if name in models:
        return dict(models[name])
    for spec in models.values():
        if spec["repo_id"] == name:
            return dict(spec)
    raise KeyError(f"Unknown model {name!r}; expected one of {sorted(models.keys())}")


def get_dataset_spec(split: str) -> dict[str, Any]:
    """Return pinned dataset spec for 'pile' or 'wiki'."""
    datasets = load_revisions()["datasets"]
    if split not in datasets:
        raise KeyError(f"Unknown dataset split {split!r}; expected one of {sorted(datasets.keys())}")
    return dict(datasets[split])


def revisions_snapshot() -> dict[str, Any]:
    """Return a copy of all pinned model and dataset revisions."""
    data = load_revisions()
    return {
        "models": {k: dict(v) for k, v in data["models"].items()},
        "datasets": {k: dict(v) for k, v in data["datasets"].items()},
    }
