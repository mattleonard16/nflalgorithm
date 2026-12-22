"""Training-window metadata saved beside each NBA model artifact.

A model file says nothing about which games it was fit on. The sidecar
``<artifact>.meta.json`` records the last game date in its training data, so a
run for date D can refuse a model that already saw D (or anything later).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def model_meta_path(model_path: Path | str) -> Path:
    return Path(str(model_path) + ".meta.json")


def write_model_meta(
    model_path: Path | str,
    trained_through: str | None,
    cutoff: str | None,
) -> None:
    meta = {
        "trained_through": trained_through,
        "cutoff_date": cutoff,
        "trained_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    model_meta_path(model_path).write_text(json.dumps(meta, indent=2))


def read_model_meta(model_path: Path | str) -> dict | None:
    path = model_meta_path(model_path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def model_saw_target_date(model_path: Path | str, target_date: str) -> bool | None:
    """True if the saved model trained on games on or after *target_date*.

    None when the model has no metadata (saved before this check existed).
    """
    meta = read_model_meta(model_path)
    if not meta or not meta.get("trained_through"):
        return None
    return str(meta["trained_through"])[:10] >= target_date
