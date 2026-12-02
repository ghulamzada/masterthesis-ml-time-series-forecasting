"""Command-line interface (``bev-forecast``)."""

from __future__ import annotations

import typer

from bev_forecast import __version__

app = typer.Typer(
    help="Forecast the BEV share of new passenger-car registrations in Germany.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """Forecast the BEV share of new passenger-car registrations in Germany."""


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)
