"""Serve named game-20 inputs through paired NBA model bundles."""

import hashlib
import logging
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from dsm_project.artifacts import load_bundle

LOGGER = logging.getLogger(__name__)
_FEATURES = ("wins", "mean_scoring_margin")
_TIERS = ("top", "middle", "bottom")


class Game20Request(BaseModel):
    """One team snapshot immediately after game 20."""

    model_config = ConfigDict(extra="forbid")
    wins: int = Field(ge=0, le=20, strict=True)
    mean_scoring_margin: float = Field(allow_inf_nan=False, strict=True)


class Game20Prediction(BaseModel):
    """Wins and tier forecast with model identifiers."""

    request_id: str
    projected_final_wins: float
    tier_probabilities: dict[str, float]
    model_ids: dict[str, str]


def create_nba_app(directory: str | Path) -> FastAPI:
    """Load the paired bundles at startup and serve forecasts without refitting."""
    root = Path(directory)
    bundles = {}
    model_ids = {}
    for task, target in (
        ("regression", "final_wins"),
        ("classification", "conference_tier"),
    ):
        bundle = load_bundle(root / task)
        meta = bundle.metadata
        if (
            meta["task_name"] != task
            or meta.get("target_column") != target
            or tuple(meta["feature_names"]) != _FEATURES
        ):
            raise ValueError(f"Invalid NBA {task} bundle contract")
        with (root / task / "model.joblib").open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        model_ids[task] = f"{meta['model_name']}@sha256:{digest}"
        bundles[task] = bundle
    classifier = bundles["classification"].estimator
    classes = tuple(classifier.classes_)
    if (
        set(classes) != set(_TIERS)
        or tuple(bundles["classification"].metadata.get("classes", ())) != classes
    ):
        raise ValueError("Invalid NBA tier class order")
    app = FastAPI(title="NBA Game-20 Predictor")

    @app.get("/", response_class=HTMLResponse)
    def browser() -> str:
        return (Path(__file__).parent / "static" / "index.html").read_text()

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_ids": model_ids}

    @app.post("/predict", response_model=Game20Prediction)
    def predict(request: Game20Request) -> Game20Prediction:
        features = pd.DataFrame([request.model_dump()], columns=list(_FEATURES))
        projected = float(bundles["regression"].estimator.predict(features)[0])
        probabilities = np.asarray(classifier.predict_proba(features)[0])
        if (
            not np.isfinite(projected)
            or probabilities.shape != (len(classes),)
            or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))
            or not np.isclose(probabilities.sum(), 1)
        ):
            raise RuntimeError("NBA model returned invalid predictions")
        by_class = dict(zip(classes, probabilities.tolist(), strict=True))
        request_id = str(uuid4())
        LOGGER.info("NBA forecast completed", extra={"request_id": request_id})
        return Game20Prediction(
            request_id=request_id,
            projected_final_wins=projected,
            tier_probabilities={tier: by_class[tier] for tier in _TIERS},
            model_ids=model_ids,
        )

    return app
