from __future__ import annotations

from pathlib import Path

import pytest

from bev_forecast.paths import ROOT_ENV_VAR, get_paths, project_root


def test_project_root_is_this_repository() -> None:
    root = project_root()

    assert (root / "pyproject.toml").is_file()
    assert (root / "src" / "bev_forecast").is_dir()


def test_environment_variable_overrides_project_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ROOT_ENV_VAR, str(tmp_path))

    assert project_root() == tmp_path.resolve()
    assert get_paths().thesis_data == tmp_path.resolve() / "data" / "raw" / "thesis"
