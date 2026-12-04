"""Metadata that makes a run's results traceable: code version, packages, configuration, time.

Every command that writes results also writes ``run_metadata.json`` next to them. Months later it
answers "which code, which library versions and which settings produced these numbers?".
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

# Packages whose versions influence the results.
TRACKED_PACKAGES = (
    "bev-ml-forecast",
    "numpy",
    "pandas",
    "scipy",
    "statsmodels",
    "statsforecast",
    "pmdarima",
    "gluonts",
    "torch",
    "lightning",
    "optuna",
    "chronos-forecasting",
)


def _git_state(root: Path) -> dict[str, Any]:
    """Return the current commit and whether the working tree has uncommitted changes.

    Args:
        root: The repository root.

    Returns:
        ``{"commit": ..., "dirty": ...}``; both ``None`` outside a git repository.
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True
        ).stdout
    except OSError, subprocess.CalledProcessError:
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(status.strip())}


def _package_versions() -> dict[str, str | None]:
    """Return the installed version of each tracked package (``None`` if not installed)."""
    versions: dict[str, str | None] = {}
    for package in TRACKED_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def collect_run_metadata(root: Path, command: str, config_text: str = "") -> dict[str, Any]:
    """Collect the metadata of a run.

    Args:
        root: The repository root (for the git state).
        command: The command that produced the results, e.g. ``"backtest configs/x.yaml"``.
        config_text: The exact configuration file content; its SHA-256 identifies the settings.

    Returns:
        A JSON-serialisable dictionary.
    """
    return {
        "command": command,
        "started_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "config_sha256": hashlib.sha256(config_text.encode()).hexdigest() if config_text else None,
        "git": _git_state(root),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": _package_versions(),
    }


def write_run_metadata(directory: Path, run_metadata: dict[str, Any]) -> Path:
    """Write the metadata as ``run_metadata.json`` into a results directory.

    Args:
        directory: The results directory (created if missing).
        run_metadata: The metadata (see :func:`collect_run_metadata`).

    Returns:
        The path of the written file.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "run_metadata.json"
    path.write_text(json.dumps(run_metadata, indent=2) + "\n", encoding="utf-8")
    return path
