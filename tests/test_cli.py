from __future__ import annotations

from typer.testing import CliRunner

from bev_forecast import __version__
from bev_forecast.cli import app

runner = CliRunner()


def test_version_command_prints_package_version() -> None:
    result = runner.invoke(app, ["version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == __version__
