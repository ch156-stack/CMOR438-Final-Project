"""Create synthetic, locally fitted NBA bundles for container and API checks."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.registry import create_student_algorithm


def build_fixture(directory: Path, *, fitted_wins=None) -> None:
    """Write synthetic NBA bundles, optionally reusing a fitted wins model."""
    x = pd.DataFrame(
        {
            "wins": [3, 5, 7, 9, 11, 13, 15, 17],
            "mean_scoring_margin": [-12, -8, -5, 0, 2, 5, 8, 12],
        }
    )
    wins = fitted_wins
    if wins is None:
        wins = make_pipeline(
            StandardScaler(), create_student_algorithm("batch_linear_regression")
        )
        wins.fit(x, [20, 25, 30, 39, 43, 50, 58, 65])
    tiers = create_student_algorithm(
        "bagged_tree", n_estimators=12, min_samples_leaf=1, random_state=438
    )
    tiers.fit(
        x, ["bottom", "bottom", "bottom", "middle", "middle", "top", "top", "top"]
    )
    for name, target, model_name, model in (
        ("regression", "final_wins", "synthetic_batch_linear", wins),
        ("classification", "conference_tier", "synthetic_bagged_tree", tiers),
    ):
        folder = directory / name
        folder.mkdir(parents=True, exist_ok=False)
        joblib.dump(model, folder / "model.joblib")
        metadata = {
            "schema_version": 1,
            "model_name": model_name,
            "task_name": name,
            "feature_names": x.columns.tolist(),
            "target_column": target,
        }
        if name == "classification":
            metadata["classes"] = tiers.classes_.tolist()
        (folder / "metadata.json").write_text(json.dumps(metadata) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    build_fixture(parser.parse_args().directory)
