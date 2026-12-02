"""Tests of the command-line interface ``bev-ml-forecast``."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from bev_ml_forecast import __version__
from bev_ml_forecast.cli import app
from bev_ml_forecast.project_paths import ROOT_ENV_VAR, get_paths

# Runs CLI commands in-process and captures their output.
runner = CliRunner()


def test_version_command_prints_package_version() -> None:
    """``bev-ml-forecast version`` prints exactly the installed package version."""
    result = runner.invoke(app, ["version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_data_validate_passes_on_the_committed_data() -> None:
    """All five dataset checks of ``bev-ml-forecast data validate`` pass on the committed data."""
    result = runner.invoke(app, ["data", "validate"])

    assert result.exit_code == 0, result.output
    # One "[ok]" line per check.
    assert result.stdout.count("[ok]") == 5


@pytest.fixture
def project_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create a temporary project root that contains a copy of the committed raw data.

    The ``BEV_ML_FORECAST_ROOT`` environment variable points the package at the copy, so commands
    that write files cannot change the repository.

    Args:
        tmp_path: pytest's temporary directory for this test.
        monkeypatch: pytest's helper to set environment variables for this test only.

    Returns:
        The temporary project root.
    """
    # Copy data/raw/ only; data/processed/ is rebuilt by the commands under test.
    shutil.copytree(get_paths().raw_data, tmp_path / "data" / "raw")
    monkeypatch.setenv(ROOT_ENV_VAR, str(tmp_path))
    return tmp_path


def test_data_build_reproduces_the_committed_processed_series(project_copy: Path) -> None:
    """``bev-ml-forecast data build`` recreates the committed processed CSV byte for byte."""
    result = runner.invoke(app, ["data", "build"])

    assert result.exit_code == 0, result.output
    # Compare the freshly built file with the one in the repository.
    built = project_copy / "data" / "processed" / "germany_bev_share_monthly.csv"
    committed = Path(__file__).parents[1] / "data" / "processed" / built.name
    assert built.read_text() == committed.read_text()


def test_data_update_offline_merges_manually_downloaded_workbooks(
    project_copy: Path, make_fz28_workbook: Callable[..., Path]
) -> None:
    """``data update --offline`` parses workbooks in the download cache without network access.

    Starting without any KBA extract, a single workbook for 2021-01 is placed in the cache. The
    rebuilt series must take that month from KBA and keep the thesis data for all other months.
    """
    # Remove the committed KBA extract and add one manually downloaded workbook.
    shutil.rmtree(project_copy / "data" / "raw" / "kba")
    cache = project_copy / "data" / "external" / "kba"
    make_fz28_workbook(cache / "fz28_2021_01.xlsx", "2021-01-01", total=169754, bev=16315)

    result = runner.invoke(app, ["data", "update", "--offline"])

    assert result.exit_code == 0, result.output
    # The series ends with the thesis data (2022-09) and uses KBA for 2021-01.
    series = pd.read_csv(project_copy / "data" / "processed" / "germany_bev_share_monthly.csv")
    assert series["month"].iloc[-1] == "2022-09-01"
    assert series.set_index("month").loc["2021-01-01", "source"] == "kba_fz28"
