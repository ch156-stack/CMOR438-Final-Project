from pathlib import Path
from runpy import run_path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from dsm_project.artifacts import load_bundle
from dsm_project.service.nba import create_nba_app

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def bundles(tmp_path):
    fixture = run_path(str(ROOT / "scripts/build_nba_service_fixture.py"))
    fixture["build_fixture"](tmp_path)
    return tmp_path


def test_nba_service_matches_bundles_and_exposes_browser(bundles):
    with TestClient(create_nba_app(bundles)) as client:
        page = client.get("/")
        assert page.status_code == 200
        for element in ("final-wins", "top", "middle", "bottom", "error"):
            assert f'id="{element}"' in page.text
        # Request fields arrive in reverse order from the stored feature columns.
        result = client.post("/predict", json={"mean_scoring_margin": 5, "wins": 11})
        result.raise_for_status()
        forecast = result.json()
        frame = pd.DataFrame({"wins": [11], "mean_scoring_margin": [5.0]})
        linear = load_bundle(bundles / "regression").estimator
        tiers = load_bundle(bundles / "classification").estimator
        assert forecast["projected_final_wins"] == pytest.approx(
            linear.predict(frame)[0]
        )
        expected = dict(zip(tiers.classes_, tiers.predict_proba(frame)[0], strict=True))
        assert forecast["tier_probabilities"] == pytest.approx(expected)
        assert sum(forecast["tier_probabilities"].values()) == pytest.approx(1)
        assert forecast["model_ids"] == client.get("/health").json()["model_ids"]
        assert all("@sha256:" in name for name in forecast["model_ids"].values())


@pytest.mark.parametrize(
    "payload",
    [
        {"wins": 21, "mean_scoring_margin": 4},
        {"wins": 12.5, "mean_scoring_margin": 4},
        {"wins": "12", "mean_scoring_margin": 4},
        {"wins": 12, "mean_scoring_margin": "NaN"},
        {"wins": 12},
    ],
)
def test_nba_service_rejects_invalid_requests(bundles, payload):
    with TestClient(create_nba_app(bundles)) as client:
        assert client.post("/predict", json=payload).status_code == 422
