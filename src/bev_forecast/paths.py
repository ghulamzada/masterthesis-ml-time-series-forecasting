"""Locations of the data, configuration and output directories of the project."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_ENV_VAR = "BEV_FORECAST_ROOT"
_PROJECT_MARKER = 'name = "bev-forecast"'


def _is_project_root(path: Path) -> bool:
    pyproject = path / "pyproject.toml"
    return pyproject.is_file() and _PROJECT_MARKER in pyproject.read_text(encoding="utf-8")


def project_root() -> Path:
    """Return the repository root.

    Resolution order: the ``BEV_FORECAST_ROOT`` environment variable, the nearest directory
    (starting at the working directory) containing this project's ``pyproject.toml``, and finally
    the source checkout this module lives in.
    """
    if env_root := os.environ.get(ROOT_ENV_VAR):
        return Path(env_root).expanduser().resolve()
    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents, *Path(__file__).resolve().parents):
        if _is_project_root(candidate):
            return candidate
    msg = f"Could not locate the project root. Set the {ROOT_ENV_VAR} environment variable."
    raise FileNotFoundError(msg)


@dataclass(frozen=True)
class ProjectPaths:
    """Well-known project directories, relative to ``root``."""

    root: Path

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def raw(self) -> Path:
        return self.data / "raw"

    @property
    def thesis_data(self) -> Path:
        """Datasets exactly as used in the 2022 thesis."""
        return self.raw / "thesis"

    @property
    def eafo_data(self) -> Path:
        return self.raw / "eafo"

    @property
    def kba_data(self) -> Path:
        """Small, committed extracts of the KBA workbooks."""
        return self.raw / "kba"

    @property
    def kba_cache(self) -> Path:
        """Downloaded KBA workbooks (git-ignored)."""
        return self.data / "external" / "kba"

    @property
    def processed(self) -> Path:
        return self.data / "processed"

    @property
    def configs(self) -> Path:
        return self.root / "configs"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def results(self) -> Path:
        return self.root / "results"


def get_paths(root: Path | None = None) -> ProjectPaths:
    """Return the project paths for ``root`` (default: :func:`project_root`)."""
    return ProjectPaths(root=root if root is not None else project_root())
