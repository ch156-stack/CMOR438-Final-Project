"""Refit the model specifications in ADR 0003 on development seasons only."""

import hashlib
import json
import tempfile
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.artifacts.bundle import load_bundle
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.experiments.nba_split import development_seasons

_ROOT = Path(__file__).resolve().parents[1]
_CONFIG = Path("configs/nba-modern-wins.toml")
_FREEZE = Path("docs/decisions/0003-model-selection-freeze.md")
_OUTPUT = Path("artifacts/nba-frozen-v1")
_DEVELOPMENT = (2017, 2018, 2019, 2022, 2023, 2024)
_RESERVED = (2025, 2026)
_FEATURES = ("wins", "mean_scoring_margin")
_SOURCE = "b6319d19c065f6bb9426719eb738561f06ff1edc"


def sha256(path: Path) -> str:
    """Compute a SHA-256 content identifier."""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path: Path, document: dict) -> None:
    """Write compactly formatted, reproducible JSON metadata."""
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")


def main() -> None:
    """Verify frozen inputs, fit models, and publish verified local artifacts."""
    output = _ROOT / _OUTPUT
    if output.exists():
        raise FileExistsError(f"Artifact already exists: {_OUTPUT}")
    config = load_config(_ROOT / _CONFIG)
    development = development_seasons(config)
    if (
        tuple(development.dataset["seasons"]) != _DEVELOPMENT
        or tuple(config.split["test_seasons"]) != _RESERVED
    ):
        raise ValueError("Season split disagrees with ADR 0003")

    input_paths = [_CONFIG, Path("configs/nba-tiers.toml"), Path("uv.lock")]
    input_paths.extend(
        Path(development.dataset["path"]) / f"{kind}_{year}.csv"
        for year in _DEVELOPMENT
        for kind in ("team_box", "standings")
    )
    input_paths.extend(
        Path(development.dataset["path"]) / f"schedule_{year}.csv"
        for year in (2017, 2018)
    )
    freeze = (_ROOT / _FREEZE).read_text()
    checksums = {}
    for path in input_paths:
        digest = sha256(_ROOT / path)
        if f"| `{path}` | `{digest}` |" not in freeze:
            raise ValueError(f"Frozen input checksum mismatch: {path}")
        checksums[str(path)] = digest

    dataset = load_project_dataset(development)
    rows = dataset.observations
    if rows.groupby("season").size().to_dict() != dict.fromkeys(_DEVELOPMENT, 30):
        raise ValueError("Expected 30 teams in each development season")
    for name, target in (
        ("regression", "final_wins"),
        ("classification", "conference_tier"),
    ):
        task = dataset.tasks[name]
        if task.feature_columns != _FEATURES or task.target_column != target:
            raise ValueError(f"Feature or target contract changed for {name}")
    x = rows[list(_FEATURES)]
    wins_settings = {"learning_rate": 0.02, "max_iterations": 5000, "tolerance": 1e-8}
    tier_settings = {
        "max_depth": 2,
        "min_samples_leaf": 5,
        "n_estimators": 50,
        "random_state": 438,
    }
    linear = create_student_algorithm("batch_linear_regression", **wins_settings)
    wins = make_pipeline(StandardScaler(), linear).fit(x, rows["final_wins"])
    tiers = create_student_algorithm("bagged_tree", **tier_settings).fit(
        x, rows["conference_tier"]
    )
    manifest = {
        "artifact_version": "nba-frozen-v1",
        "selection_source_commit": _SOURCE,
        "selection_record_sha256": sha256(_ROOT / _FREEZE),
        "fit_script_sha256": sha256(Path(__file__)),
        "development_seasons": _DEVELOPMENT,
        "reserved_seasons": _RESERVED,
        "train_rows": len(x),
        "input_sha256": checksums,
        "baselines": {
            "training_mean": float(rows["final_wins"].mean()),
            "training_tier_frequencies": rows["conference_tier"]
            .value_counts(normalize=True)
            .to_dict(),
            "fixed_rules": ["win_rate_extrapolation", "game20_standings"],
        },
        "files_sha256": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        directory = Path(temp) / output.name
        for name, model, model_name, params in (
            ("regression", wins, "batch_linear_regression", wins_settings),
            ("classification", tiers, "bagged_tree", tier_settings),
        ):
            task = dataset.tasks[name]
            folder = directory / name
            folder.mkdir(parents=True)
            model_path = folder / "model.joblib"
            metadata_path = folder / "metadata.json"
            joblib.dump(model, model_path)
            metadata = {
                "schema_version": 1,
                "artifact_version": manifest["artifact_version"],
                "model_name": model_name,
                "task_name": name,
                "target_column": task.target_column,
                "feature_names": list(_FEATURES),
                "configuration": str(_CONFIG),
                "parameters": params,
                "dataset": asdict(dataset.provenance),
                "selection_source_commit": _SOURCE,
                "development_seasons": _DEVELOPMENT,
                "train_rows": len(x),
            }
            if name == "classification":
                metadata["classes"] = model.classes_.tolist()
            write_json(metadata_path, metadata)
            reloaded = load_bundle(folder).estimator
            np.testing.assert_array_equal(reloaded.predict(x), model.predict(x))
            if name == "classification":
                np.testing.assert_array_equal(reloaded.classes_, model.classes_)
                np.testing.assert_array_equal(
                    reloaded.predict_proba(x), model.predict_proba(x)
                )
            for path in (model_path, metadata_path):
                manifest["files_sha256"][str(path.relative_to(directory))] = sha256(
                    path
                )
        write_json(directory / "manifest.json", manifest)
        directory.rename(output)
    print(f"Verified both model bundles on {len(x)} development rows.")
    print(f"Manifest: {_OUTPUT / 'manifest.json'}")


if __name__ == "__main__":
    main()
