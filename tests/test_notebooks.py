"""Validate the three submitted NBA case studies."""

import os
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

PROJECT_ROOT = Path(__file__).parents[1]
NOTEBOOKS = (
    ("01_final_wins_regression.ipynb", "nba-modern-wins.toml"),
    ("02_conference_tier_classification.ipynb", "nba-tiers.toml"),
    ("03_offensive_team_styles.ipynb", "nba-style.toml"),
)


@pytest.mark.parametrize("name, config", NOTEBOOKS)
def test_nba_notebook_contract(name: str, config: str) -> None:
    notebook = nbformat.read(PROJECT_ROOT / "notebooks" / name, as_version=4)
    nbformat.validate(notebook)
    markdown = [cell.source for cell in notebook.cells if cell.cell_type == "markdown"]
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    source = "\n".join(cell.source for cell in code)
    assert len(markdown) >= 3 and len(code) >= 2
    assert markdown[0].startswith("# ")
    assert "STUDENT WORK" not in "\n".join(markdown)
    assert "from dsm_project." in source
    assert f"configs/{config}" in source
    assert (PROJECT_ROOT / "configs" / config).is_file()
    assert notebook.metadata.kernelspec.name == "dsm-project"
    assert all(cell.execution_count is None and not cell.outputs for cell in code)
    assert all(text.count("$$") % 2 == 0 for text in markdown)


@pytest.mark.skipif(
    os.environ.get("RUN_NBA_NOTEBOOKS") != "1",
    reason="Set RUN_NBA_NOTEBOOKS=1 with the audited NBA development exports",
)
@pytest.mark.parametrize("name", [name for name, _ in NOTEBOOKS])
def test_nba_notebook_executes_from_clean_kernel(name: str) -> None:
    notebook = nbformat.read(PROJECT_ROOT / "notebooks" / name, as_version=4)
    NotebookClient(
        notebook,
        timeout=180,
        kernel_name="dsm-project",
        resources={"metadata": {"path": str(PROJECT_ROOT)}},
    ).execute()
