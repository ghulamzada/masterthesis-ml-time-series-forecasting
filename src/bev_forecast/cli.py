"""Command-line interface (``bev-forecast``)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from bev_forecast import __version__
from bev_forecast.data import eafo, kba
from bev_forecast.data.datasets import (
    EAFO_COUNTS_FILE,
    GERMANY_SERIES_FILE,
    KBA_EXTRACT_FILE,
    DataValidationError,
    find_share_violations,
    load_germany_series,
    load_thesis_multivariate,
    load_thesis_univariate,
    to_monthly_index,
)
from bev_forecast.data.germany import build_germany_series, save_germany_series
from bev_forecast.data.preprocessing import THESIS_OUTLIER_FIXES
from bev_forecast.paths import ProjectPaths, get_paths

app = typer.Typer(
    help="Forecast the BEV share of new passenger-car registrations in Germany.",
    no_args_is_help=True,
)
data_app = typer.Typer(help="Build, update and validate the datasets.", no_args_is_help=True)
app.add_typer(data_app, name="data")


@app.callback()
def main() -> None:
    """Forecast the BEV share of new passenger-car registrations in Germany."""


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


def _month_range(index: pd.DatetimeIndex) -> str:
    return f"{index[0]:%Y-%m} to {index[-1]:%Y-%m}"


def _relative(path: Path, paths: ProjectPaths) -> str:
    return str(path.relative_to(paths.root)) if path.is_relative_to(paths.root) else str(path)


def _build_germany(paths: ProjectPaths) -> pd.DataFrame:
    thesis = load_thesis_univariate(paths)
    extract = kba.load_kba_extract(paths.kba_data / KBA_EXTRACT_FILE)
    return build_germany_series(thesis, extract)


@data_app.command("update")
def data_update(
    offline: Annotated[
        bool,
        typer.Option(help="Only parse workbooks already in data/external/kba/ (no download)."),
    ] = False,
    refresh: Annotated[
        bool, typer.Option(help="Re-download all published months to pick up KBA corrections.")
    ] = False,
) -> None:
    """Fetch new KBA FZ28 workbooks and rebuild Germany's monthly BEV series."""
    paths = get_paths()
    extract_path = paths.kba_data / KBA_EXTRACT_FILE
    extract = kba.load_kba_extract(extract_path)
    if offline:
        records = kba.parse_directory(paths.kba_cache)
        extract = kba.merge_records(extract, records)
        typer.echo(f"Parsed {len(records)} workbook(s) in {_relative(paths.kba_cache, paths)}.")
    else:
        with kba.make_client() as client:
            extract, months = kba.update_kba_extract(
                extract,
                paths.kba_cache,
                client,
                refresh=refresh,
                on_download=lambda month: typer.echo(f"  downloaded FZ28 {month:%Y-%m}"),
            )
        typer.echo(f"KBA FZ28: {len(months)} month(s) added or refreshed.")
    kba.save_kba_extract(extract, extract_path)
    data_build()


@data_app.command("build")
def data_build() -> None:
    """Rebuild data/processed/ from the committed raw data (no network access)."""
    paths = get_paths()
    series = _build_germany(paths)
    path = paths.processed / GERMANY_SERIES_FILE
    save_germany_series(series, path)
    typer.echo(
        f"Germany: {len(series)} months ({_month_range(series.index)}) -> {_relative(path, paths)}"
    )


@data_app.command("build-eafo")
def data_build_eafo(
    bev_workbook: Annotated[
        Path,
        typer.Argument(help="EAFO export 'Road - Registrations Data.xlsx'", exists=True),
    ],
    total_workbook: Annotated[
        Path,
        typer.Argument(help="EAFO export 'Road - Registrations_total.xlsx'", exists=True),
    ],
) -> None:
    """Rebuild data/raw/eafo/ from the EAFO Excel exports."""
    paths = get_paths()
    counts = eafo.read_eafo_exports(bev_workbook, total_workbook)
    path = paths.eafo_data / EAFO_COUNTS_FILE
    eafo.save_eafo_counts(counts, path)
    months = pd.DatetimeIndex(counts["month"].unique())
    typer.echo(
        f"EAFO: {counts['country'].nunique()} countries, {len(months)} months "
        f"({_month_range(months)}) -> {_relative(path, paths)}"
    )


def _check_thesis_univariate(paths: ProjectPaths) -> str:
    series = load_thesis_univariate(paths)
    return f"{len(series)} months ({_month_range(series.index)})"


def _check_thesis_multivariate(paths: ProjectPaths) -> str:
    frame = load_thesis_multivariate(paths)
    known = {(fix.column, pd.Timestamp(fix.month)) for fix in THESIS_OUTLIER_FIXES}
    violations = find_share_violations(frame)
    if unexpected := [v for v in violations if (v.column, v.month) not in known]:
        raise DataValidationError(f"invalid values {unexpected}")
    notes = ", ".join(f"{v.column} {v.month:%Y-%m} = {v.value} %" for v in violations)
    known_note = f"; known anomaly fixed in preprocessing: {notes}" if notes else ""
    return f"{len(frame)} months x {frame.shape[1]} countries ({_month_range(frame.index)}){known_note}"


def _check_eafo_counts(paths: ProjectPaths) -> str:
    shares = eafo.compute_bev_shares(eafo.load_eafo_counts(paths.eafo_data / EAFO_COUNTS_FILE))
    thesis = load_thesis_multivariate(paths)
    if list(shares.columns) != list(thesis.columns) or not shares.equals(thesis):
        raise DataValidationError("the shares computed from the counts differ from the thesis data")
    return "reproduce the thesis multivariate dataset exactly"


def _check_kba_extract(paths: ProjectPaths) -> str:
    extract = kba.load_kba_extract(paths.kba_data / KBA_EXTRACT_FILE)
    index = to_monthly_index(extract["month"])
    return f"{len(index)} months ({_month_range(index)})"


def _check_germany_series(paths: ProjectPaths) -> str:
    stored = load_germany_series(paths)
    rebuilt = _build_germany(paths)
    if not stored.equals(rebuilt):
        raise DataValidationError(
            f"{GERMANY_SERIES_FILE} is out of date; run `bev-forecast data build`"
        )
    return f"{len(stored)} months ({_month_range(stored.index)}), consistent with the raw data"


@data_app.command("validate")
def data_validate() -> None:
    """Check all datasets. Exits with status 1 if any check fails."""
    paths = get_paths()
    checks: list[tuple[str, Callable[[ProjectPaths], str]]] = [
        ("thesis univariate dataset", _check_thesis_univariate),
        ("thesis multivariate dataset", _check_thesis_multivariate),
        ("EAFO registration counts", _check_eafo_counts),
        ("KBA FZ28 extract", _check_kba_extract),
        ("Germany monthly series", _check_germany_series),
    ]
    failures = 0
    for name, check in checks:
        try:
            typer.echo(f"[ok]   {name}: {check(paths)}")
        except (DataValidationError, OSError, KeyError, ValueError) as error:
            failures += 1
            typer.echo(f"[FAIL] {name}: {error}", err=True)
    if failures:
        raise typer.Exit(code=1)
