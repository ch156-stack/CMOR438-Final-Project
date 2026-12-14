"""Score frozen NBA bundles without refitting on the reserved seasons."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from fit_nba_frozen_models import sha256, write_json
from sklearn.metrics import confusion_matrix, f1_score, log_loss

from dsm_project.artifacts.bundle import load_bundle
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.experiments.nba_tier_baselines import (
    TIERS,
    game20_standings_predictions,
)

_ROOT = Path(__file__).resolve().parents[1]
_RESERVED = (2025, 2026)
_FEATURES = ("wins", "mean_scoring_margin")
_CLASSES = sorted(TIERS)
_BINS = np.linspace(0, 1, 6)


def wins_metrics(actual: np.ndarray, forecast: np.ndarray) -> dict:
    """Summarize final-wins error in wins."""
    errors = forecast - actual
    return {
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mean_signed_error": float(errors.mean()),
    }


def tier_metrics(
    actual: np.ndarray, predicted: np.ndarray, probabilities: np.ndarray | None = None
) -> dict:
    """Score tiers in display order and probabilities in sorted class order."""
    metrics = {
        "macro_f1": float(
            f1_score(actual, predicted, labels=TIERS, average="macro", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=TIERS).tolist(),
    }
    if probabilities is None:
        return metrics
    if (
        probabilities.shape != (len(actual), len(_CLASSES))
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
        or not np.allclose(probabilities.sum(axis=1), 1)
    ):
        raise ValueError("Invalid tier probability matrix")
    metrics["log_loss"] = float(log_loss(actual, probabilities, labels=_CLASSES))
    reliability = {}
    for column, label in enumerate(_CLASSES):
        confidence = probabilities[:, column]
        indices = np.searchsorted(_BINS[1:-1], confidence, side="right")
        bins = []
        for index in range(len(_BINS) - 1):
            mask = indices == index
            count = int(mask.sum())
            bins.append(
                {
                    "count": count,
                    "mean_probability": float(confidence[mask].mean())
                    if count
                    else None,
                    "observed_frequency": float((actual[mask] == label).mean())
                    if count
                    else None,
                }
            )
        reliability[label] = bins
    metrics["reliability"] = reliability
    return metrics


def score_rows(rows: pd.DataFrame, wins, tiers, baselines: dict) -> dict:
    """Compare frozen models and their baselines on one or more seasons."""
    x = rows[list(_FEATURES)]
    actual_wins = rows["final_wins"].to_numpy()
    actual_tiers = rows["conference_tier"].to_numpy()
    probabilities = tiers.predict_proba(x)
    predicted = tiers.predict(x)
    prior = np.array(
        [baselines["training_tier_frequencies"][label] for label in _CLASSES]
    )
    standings, ties = game20_standings_predictions(rows)
    shared = rows["snapshot_id"].isin(standings).to_numpy()
    result = {
        "rows": len(rows),
        "wins": {
            "frozen_model": wins_metrics(actual_wins, wins.predict(x)),
            "win_rate_extrapolation": wins_metrics(
                actual_wins, rows["projected_wins"].to_numpy()
            ),
            "development_mean": wins_metrics(
                actual_wins, np.full(len(rows), baselines["training_mean"])
            ),
        },
        "tiers": {
            "frozen_model": tier_metrics(actual_tiers, predicted, probabilities),
            "development_frequencies": tier_metrics(
                actual_tiers,
                np.full_like(actual_tiers, _CLASSES[prior.argmax()]),
                np.tile(prior, (len(rows), 1)),
            ),
            "standings_coverage": float(shared.mean()),
            "standings_rows": int(shared.sum()),
            "standings_ties": ties,
        },
    }
    if shared.any():
        result["tiers"]["game20_standings"] = tier_metrics(
            actual_tiers[shared],
            rows.loc[shared, "snapshot_id"].map(standings).to_numpy(),
        )
        result["tiers"]["frozen_on_standings_rows"] = tier_metrics(
            actual_tiers[shared], predicted[shared]
        )
    return result


def main() -> None:
    """Verify input bundles, then produce one aggregate local report."""
    import json

    directory = _ROOT / "artifacts/nba-frozen-v1"
    output = directory / "reserved-evaluation.json"
    if output.exists():
        raise FileExistsError("Reserved-season report already exists")
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest["artifact_version"] != "nba-frozen-v1"
        or tuple(manifest["reserved_seasons"]) != _RESERVED
        or manifest["development_seasons"] != [2017, 2018, 2019, 2022, 2023, 2024]
        or manifest["train_rows"] != 180
    ):
        raise ValueError("Artifact manifest disagrees with the frozen split")
    expected_files = {
        f"{task}/{filename}"
        for task in ("regression", "classification")
        for filename in ("model.joblib", "metadata.json")
    }
    if set(manifest["files_sha256"]) != expected_files or any(
        sha256(directory / name) != digest
        for name, digest in manifest["files_sha256"].items()
    ):
        raise ValueError("Bundle checksum mismatch")
    config_path = "configs/nba-modern-wins.toml"
    if sha256(_ROOT / config_path) != manifest["input_sha256"][config_path]:
        raise ValueError("Configuration checksum mismatch")
    wins, tiers = (
        load_bundle(directory / name) for name in ("regression", "classification")
    )
    for bundle, model_name, task_name in (
        (wins, "batch_linear_regression", "regression"),
        (tiers, "bagged_tree", "classification"),
    ):
        meta = bundle.metadata
        if (
            meta["model_name"] != model_name
            or meta["task_name"] != task_name
            or tuple(meta["feature_names"]) != _FEATURES
            or meta["selection_source_commit"] != manifest["selection_source_commit"]
            or meta["development_seasons"] != manifest["development_seasons"]
        ):
            raise ValueError("Bundle prediction contract mismatch")
    if (
        tiers.metadata["classes"] != _CLASSES
        or tiers.estimator.classes_.tolist() != _CLASSES
    ):
        raise ValueError("Tier probability column order mismatch")
    config = load_config(_ROOT / config_path)
    if tuple(config.split["test_seasons"]) != _RESERVED:
        raise ValueError("Configuration reserves different seasons")
    inputs = {
        str(path): sha256(_ROOT / path)
        for year in _RESERVED
        for kind in ("team_box", "standings")
        for path in [Path(config.dataset["path"]) / f"{kind}_{year}.csv"]
    }
    reserved_config = replace(
        config, dataset={**config.dataset, "seasons": list(_RESERVED)}
    )
    rows = load_project_dataset(reserved_config).observations
    if not rows["snapshot_id"].is_unique or rows.groupby(
        "season"
    ).size().to_dict() != dict.fromkeys(_RESERVED, 30):
        raise ValueError("Expected 30 unique observations per reserved season")

    def evaluate(subset: pd.DataFrame) -> dict:
        return score_rows(
            subset, wins.estimator, tiers.estimator, manifest["baselines"]
        )

    report = {
        "seasons": _RESERVED,
        "tier_order": TIERS,
        "reliability_bin_edges": _BINS.tolist(),
        "manifest_sha256": sha256(manifest_path),
        "reserved_input_sha256": inputs,
        "pooled": evaluate(rows),
        "by_season": {
            int(year): evaluate(group) for year, group in rows.groupby("season")
        },
    }
    write_json(output, report)
    print(output.relative_to(_ROOT))


if __name__ == "__main__":
    main()
