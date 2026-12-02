"""Locations of the data, configuration and output directories of the project.

All paths are derived from a single project root (see :func:`project_root`). The package therefore
works from any working directory inside the repository, and the tests can point it at a temporary
copy of the project with the ``BEV_ML_FORECAST_ROOT`` environment variable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_ENV_VAR = "BEV_ML_FORECAST_ROOT"
# Text that identifies this project's pyproject.toml (and no other project's).
_PROJECT_MARKER = 'name = "bev-ml-forecast"'


def _is_project_root(path: Path) -> bool:
    """Check whether a directory is the root of this project.

    A directory is the project root if it contains a ``pyproject.toml`` that declares the
    ``bev-ml-forecast`` project. Checking the project name, and not only that the file exists,
    avoids mistaking another Python project further up the directory tree for this one.

    Args:
        path: Directory to check.

    Returns:
        ``True`` if ``path`` contains this project's ``pyproject.toml``, otherwise ``False``.
    """
    # Only this project's own pyproject.toml counts, not any pyproject.toml.
    pyproject = path / "pyproject.toml"
    return pyproject.is_file() and _PROJECT_MARKER in pyproject.read_text(encoding="utf-8")


def project_root() -> Path:
    """Return the repository root.

    The root is resolved in this order:

    1. the ``BEV_ML_FORECAST_ROOT`` environment variable, if it is set;
    2. the nearest directory containing this project's ``pyproject.toml``, starting at the working
       directory and walking up;
    3. the source checkout this module lives in, walking up from this file.

    Returns:
        The absolute path of the project root.

    Raises:
        FileNotFoundError: If none of the candidate directories is the project root.
    """
    # 1. An explicit override always wins (used by the tests and by unusual setups).
    if env_root := os.environ.get(ROOT_ENV_VAR):
        return Path(env_root).expanduser().resolve()
    # 2. + 3. Walk up from the working directory first, then from the location of this file.
    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents, *Path(__file__).resolve().parents):
        if _is_project_root(candidate):
            return candidate
    # No candidate matched: tell the user how to point the package at the project.
    msg = f"Could not locate the project root. Set the {ROOT_ENV_VAR} environment variable."
    raise FileNotFoundError(msg)


@dataclass(frozen=True)
class ProjectPaths:
    """Well-known project directories, all relative to ``root``.

    The properties only build paths. They neither check that a directory exists nor create it.

    Attributes:
        root: The project root, usually the result of :func:`project_root`.
    """

    root: Path

    @property
    def data(self) -> Path:
        """Directory ``data/`` that holds all datasets."""
        return self.root / "data"

    @property
    def raw_data(self) -> Path:
        """Directory ``data/raw/`` with the committed source data."""
        return self.data / "raw"

    @property
    def thesis_data(self) -> Path:
        """Directory ``data/raw/thesis/`` with the datasets exactly as used in the 2022 thesis."""
        return self.raw_data / "thesis"

    @property
    def eafo_data(self) -> Path:
        """Directory ``data/raw/eafo/`` with the EAFO registration counts."""
        return self.raw_data / "eafo"

    @property
    def kba_data(self) -> Path:
        """Directory ``data/raw/kba/`` with small, committed extracts of the KBA workbooks."""
        return self.raw_data / "kba"

    @property
    def kba_cache(self) -> Path:
        """Directory ``data/external/kba/`` with the downloaded KBA workbooks (git-ignored)."""
        return self.data / "external" / "kba"

    @property
    def processed_data(self) -> Path:
        """Directory ``data/processed/`` with the datasets built from the raw data."""
        return self.data / "processed"

    @property
    def configs(self) -> Path:
        """Directory ``configs/`` with the experiment configurations."""
        return self.root / "configs"

    @property
    def reports(self) -> Path:
        """Directory ``reports/`` with committed results, such as the thesis reference results."""
        return self.root / "reports"

    @property
    def results(self) -> Path:
        """Directory ``results/`` with regenerable run outputs (git-ignored)."""
        return self.root / "results"


def get_paths(root: Path | None = None) -> ProjectPaths:
    """Return the project paths for a project root.

    Args:
        root: Project root to use. Defaults to the result of :func:`project_root`.

    Returns:
        The :class:`ProjectPaths` of ``root``.

    Raises:
        FileNotFoundError: If ``root`` is not given and the project root cannot be located.
    """
    # Search for the project root only if the caller did not pass one.
    return ProjectPaths(root=root if root is not None else project_root())
