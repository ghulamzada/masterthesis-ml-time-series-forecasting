"""Tests of the project-root detection in :mod:`bev_ml_forecast.project_paths`."""

from __future__ import annotations

from pathlib import Path

import pytest

from bev_ml_forecast.project_paths import ROOT_ENV_VAR, get_paths, project_root


def test_project_root_is_this_repository() -> None:
    """Without an override, the root is found by walking up to this repository's root."""
    root = project_root()

    assert (root / "pyproject.toml").is_file()
    assert (root / "src" / "bev_ml_forecast").is_dir()


def test_environment_variable_overrides_project_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``BEV_ML_FORECAST_ROOT`` takes precedence, and all project paths follow it."""
    # Point the package at an empty temporary directory.
    monkeypatch.setenv(ROOT_ENV_VAR, str(tmp_path))

    assert project_root() == tmp_path.resolve()
    assert get_paths().thesis_data == tmp_path.resolve() / "data" / "raw" / "thesis"
