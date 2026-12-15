"""Persist estimators together with the metadata needed to interpret them."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
from sklearn.base import BaseEstimator


@dataclass(frozen=True)
class ModelBundle:
    """Loaded estimator plus the metadata defining its prediction contract."""

    estimator: BaseEstimator
    metadata: dict[str, Any]


def load_bundle(directory: str | Path) -> ModelBundle:
    """Load and minimally validate one persisted model bundle."""

    source = Path(directory)
    model_path = source / "model.joblib"
    metadata_path = source / "metadata.json"
    if not model_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"Incomplete model bundle: {source}")
    metadata = json.loads(metadata_path.read_text())
    required = {"schema_version", "model_name", "task_name", "feature_names"}
    missing = required - set(metadata)
    if missing:
        raise ValueError(f"Model metadata is missing fields: {sorted(missing)}")
    estimator = joblib.load(model_path)
    return ModelBundle(estimator=estimator, metadata=metadata)
