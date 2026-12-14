"""Structural safeguards for the NBA submission."""

from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_required_student_guidance_and_product_boundaries_exist() -> None:
    required = (
        "ASSIGNMENT.md",
        "START_HERE.md",
        "docs/SUBMISSION_AUDIT.md",
        "PROJECT_CHECKLIST.md",
        "MILESTONES.md",
        "docs/PRODUCT_CONTRACT.md",
        "docs/DATASET_CARD.md",
        "docs/MODEL_CARD.md",
        "docs/OPERATIONS.md",
        "docs/NOTEBOOK_CASE_STUDY_STANDARD.md",
        "docs/PUBLIC_DATA_SOURCES.md",
        "configs/student.toml.example",
        "notebooks/README.md",
        "Dockerfile",
        "compose.yaml",
        "src/dsm_project/algorithms/student/README.md",
    )
    for relative_path in required:
        assert (ROOT / relative_path).is_file(), relative_path


def test_sensitive_and_generated_paths_are_ignored() -> None:
    ignore = (ROOT / ".gitignore").read_text()
    for pattern in (".env", ".venv/", "data/local/*", "artifacts/*"):
        assert pattern in ignore
