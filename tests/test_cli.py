from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from bev_forecast import __version__
from bev_forecast.cli import app
from bev_forecast.paths import ROOT_ENV_VAR, get_paths

runner = CliRunner()


def test_version_command_prints_package_version() -> None:
    result = runner.invoke(app, ["version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_data_validate_passes_on_the_committed_data() -> None:
    result = runner.invoke(app, ["data", "validate"])

    assert result.exit_code == 0, result.output
    assert result.stdout.count("[ok]") == 5


@pytest.fixture
def project_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A temporary project root containing a copy of the committed raw data."""
    shutil.copytree(get_paths().raw, tmp_path / "data" / "raw")
    monkeypatch.setenv(ROOT_ENV_VAR, str(tmp_path))
    return tmp_path


def test_data_build_reproduces_the_committed_processed_series(project_copy: Path) -> None:
    result = runner.invoke(app, ["data", "build"])

    assert result.exit_code == 0, result.output
    built = project_copy / "data" / "processed" / "germany_bev_share_monthly.csv"
    committed = Path(__file__).parents[1] / "data" / "processed" / built.name
    assert built.read_text() == committed.read_text()


def test_data_update_offline_merges_manually_downloaded_workbooks(
    project_copy: Path, make_fz28_workbook: Callable[..., Path]
) -> None:
    shutil.rmtree(project_copy / "data" / "raw" / "kba")
    cache = project_copy / "data" / "external" / "kba"
    make_fz28_workbook(cache / "fz28_2021_01.xlsx", "2021-01-01", total=169754, bev=16315)

    result = runner.invoke(app, ["data", "update", "--offline"])

    assert result.exit_code == 0, result.output
    series = pd.read_csv(project_copy / "data" / "processed" / "germany_bev_share_monthly.csv")
    assert series["month"].iloc[-1] == "2022-09-01"
    assert series.set_index("month").loc["2021-01-01", "source"] == "kba_fz28"
