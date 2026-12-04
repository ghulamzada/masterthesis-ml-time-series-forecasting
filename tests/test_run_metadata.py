"""Tests of :mod:`bev_ml_forecast.run_metadata`."""

from __future__ import annotations

import json
from pathlib import Path

from bev_ml_forecast.run_metadata import collect_run_metadata, write_run_metadata


def test_metadata_records_packages_and_a_stable_configuration_hash(tmp_path: Path) -> None:
    """Package versions and a reproducible hash of the configuration are recorded and written."""
    first = collect_run_metadata(tmp_path, "backtest x.yaml", "name: x\n")
    second = collect_run_metadata(tmp_path, "backtest x.yaml", "name: x\n")

    assert first["packages"]["pandas"] is not None
    assert first["config_sha256"] == second["config_sha256"]
    assert (
        first["config_sha256"] != collect_run_metadata(tmp_path, "", "name: y\n")["config_sha256"]
    )
    path = write_run_metadata(tmp_path / "run", first)
    assert json.loads(path.read_text())["command"] == "backtest x.yaml"


def test_git_state_is_unknown_outside_a_repository(tmp_path: Path) -> None:
    """Without git history (e.g. a downloaded ZIP), the commit is recorded as unknown, not faked."""
    assert collect_run_metadata(tmp_path, "x")["git"] == {"commit": None, "dirty": None}
