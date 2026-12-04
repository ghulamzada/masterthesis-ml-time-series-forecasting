"""Command-line interface ``bev-ml-forecast``.

Commands:

* ``bev-ml-forecast version`` prints the package version.
* ``bev-ml-forecast data update|build|build-eafo|validate`` maintains the datasets in ``data/``.
* ``bev-ml-forecast backtest|tune|forecast CONFIG`` runs an experiment configuration (see
  ``configs/``); results go to ``results/<experiment>/<command>_<time>/``.
* ``bev-ml-forecast reproduce`` re-runs the thesis experiments and compares them with the thesis.
* ``bev-ml-forecast evaluate-thesis-forecasts`` scores the thesis' forecasts against reality.
* ``bev-ml-forecast make-figures`` creates the README figures in ``reports/figures/``.
* ``--save-report`` writes a command's result table to ``reports/`` (committed).

The CLI is built with Typer. Every command passes its ``--help`` text explicitly (``help=...``),
so the Google-style docstrings below can document arguments without cluttering the help output.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
import yaml

from bev_ml_forecast import __version__
from bev_ml_forecast.data_preparation import eafo_registrations, kba_registrations
from bev_ml_forecast.data_preparation.dataset_loaders import (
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
from bev_ml_forecast.data_preparation.germany_bev_share import (
    build_germany_series,
    save_germany_series,
)
from bev_ml_forecast.data_preparation.thesis_preprocessing import THESIS_OUTLIER_FIXES
from bev_ml_forecast.evaluation.thesis_forecasts_ex_post import evaluate_thesis_forecasts_ex_post
from bev_ml_forecast.experiment_config import load_experiment_config
from bev_ml_forecast.experiment_runner import (
    forecast_with_experiment_model,
    run_experiment_backtest,
    run_experiment_tuning,
)
from bev_ml_forecast.models.policy_event_regressors import load_policy_events
from bev_ml_forecast.project_paths import ProjectPaths, get_paths
from bev_ml_forecast.run_metadata import collect_run_metadata, write_run_metadata

# The top-level command group and its "data" sub-group.
app = typer.Typer(
    help=(
        "Machine-learning-based forecasting of the BEV share of new passenger-car registrations "
        "in Germany."
    ),
    no_args_is_help=True,
)
data_app = typer.Typer(help="Build, update and validate the datasets.", no_args_is_help=True)
app.add_typer(data_app, name="data")


@app.callback()
def main() -> None:
    """Make ``bev-ml-forecast`` an explicit command group.

    Typer calls this callback before every command. It does nothing itself; it only ensures that
    commands are always called by name (``bev-ml-forecast version``), even if just one is
    registered.
    """


@app.command(help="Print the package version.")
def version() -> None:
    """Print the installed version of the ``bev-ml-forecast`` package.

    The version comes from the package metadata (see ``bev_ml_forecast.__version__``).
    """
    typer.echo(__version__)


def _format_month_range(index: pd.DatetimeIndex) -> str:
    """Format the first and the last month of a monthly index for console messages.

    Args:
        index: A non-empty monthly ``DatetimeIndex``.

    Returns:
        A text such as ``"2017-01 to 2026-10"``.

    Example:
        >>> _format_month_range(pd.date_range("2017-01-01", "2026-10-01", freq="MS"))
        '2017-01 to 2026-10'
    """
    # Only the first and the last month are shown, formatted as YYYY-MM.
    return f"{index[0]:%Y-%m} to {index[-1]:%Y-%m}"


def _display_path(path: Path, paths: ProjectPaths) -> str:
    """Show a path relative to the project root if it lies inside the project.

    Args:
        path: The path to display.
        paths: The project paths; their ``root`` is the reference directory.

    Returns:
        ``path`` relative to the project root, or ``path`` unchanged if it lies outside the root.
    """
    # Shorter console messages: strip the project root when possible.
    return str(path.relative_to(paths.root)) if path.is_relative_to(paths.root) else str(path)


def _build_germany_series_from_raw_data(paths: ProjectPaths) -> pd.DataFrame:
    """Build Germany's monthly BEV series from the committed raw data.

    Loads the thesis dataset (2017-01 to 2022-09) and the KBA FZ28 extract (2021-01 onwards) and
    combines them with :func:`bev_ml_forecast.data_preparation.germany_bev_share.build_germany_series`.

    Args:
        paths: The project paths to read the raw data from.

    Returns:
        The combined monthly series (see :func:`build_germany_series`).

    Raises:
        DataValidationError: If the two sources disagree in an overlapping month or leave a gap.
    """
    # Load both sources ...
    thesis = load_thesis_univariate(paths)
    extract = kba_registrations.load_kba_extract(paths.kba_data / KBA_EXTRACT_FILE)
    # ... and combine them: KBA wherever it is available, the thesis data elsewhere.
    return build_germany_series(thesis, extract)


@data_app.command(
    "update", help="Fetch new KBA FZ28 workbooks and rebuild Germany's monthly BEV series."
)
def data_update(
    offline: Annotated[
        bool,
        typer.Option(help="Only parse workbooks already in data/external/kba/ (no download)."),
    ] = False,
    refresh: Annotated[
        bool, typer.Option(help="Re-download all published months to pick up KBA corrections.")
    ] = False,
) -> None:
    """Fetch new KBA FZ28 workbooks and rebuild Germany's monthly BEV series.

    Steps:

    1. Load the committed extract ``data/raw/kba/kba_passenger_car_registrations.csv``.
    2. Online (default): download the workbooks of all newly published months into
       ``data/external/kba/`` and parse them. Offline: parse the workbooks that are already in
       that folder, e.g. after a manual download.
    3. Save the merged extract and rebuild ``data/processed/`` with :func:`data_build`.

    Args:
        offline: Only parse workbooks already in ``data/external/kba/`` (no download).
        refresh: Re-download all published months to pick up KBA corrections.

    Raises:
        KbaDownloadError: If the KBA website cannot be reached (online mode).
        KbaParseError: If a workbook does not have the FZ28 layout.
        DataValidationError: If the KBA data and the thesis dataset disagree.
    """
    # 1. Start from the committed extract (empty if it does not exist yet).
    paths = get_paths()
    extract_path = paths.kba_data / KBA_EXTRACT_FILE
    extract = kba_registrations.load_kba_extract(extract_path)
    if offline:
        # 2. Offline: parse every workbook that is already in the download cache.
        records = kba_registrations.parse_fz28_directory(paths.kba_cache)
        extract = kba_registrations.merge_records_into_extract(extract, records)
        typer.echo(f"Parsed {len(records)} workbook(s) in {_display_path(paths.kba_cache, paths)}.")
    else:
        # 2. Online: download the missing months (all months with --refresh) and parse them.
        with kba_registrations.make_kba_http_client() as client:
            extract, months = kba_registrations.update_kba_extract(
                extract,
                paths.kba_cache,
                client,
                refresh=refresh,
                on_download=lambda month: typer.echo(f"  downloaded FZ28 {month:%Y-%m}"),
            )
        typer.echo(f"KBA FZ28: {len(months)} month(s) added or refreshed.")
    # 3. Persist the extract, then rebuild the processed series from it.
    kba_registrations.save_kba_extract(extract, extract_path)
    data_build()


@data_app.command(
    "build", help="Rebuild data/processed/ from the committed raw data (no network access)."
)
def data_build() -> None:
    """Rebuild ``data/processed/`` from the committed raw data (no network access).

    Combines the thesis dataset with the KBA extract (see :func:`_build_germany_series_from_raw_data`) and writes the
    result to ``data/processed/germany_bev_share_monthly.csv``.

    Raises:
        DataValidationError: If the thesis dataset and the KBA extract disagree or leave a gap.
    """
    # Combine the raw sources into one monthly series ...
    paths = get_paths()
    series = _build_germany_series_from_raw_data(paths)
    # ... and write it to data/processed/.
    path = paths.processed_data / GERMANY_SERIES_FILE
    save_germany_series(series, path)
    typer.echo(
        f"Germany: {len(series)} months ({_format_month_range(series.index)}) -> {_display_path(path, paths)}"
    )


@data_app.command("build-eafo", help="Rebuild data/raw/eafo/ from the EAFO Excel exports.")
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
    """Rebuild ``data/raw/eafo/`` from the EAFO Excel exports.

    Both workbooks are reduced to a long table of monthly BEV and total M1 (passenger-car)
    registrations per country (see
    :func:`bev_ml_forecast.data_preparation.eafo_registrations.read_eafo_exports`). The table is written to
    ``data/raw/eafo/eafo_passenger_car_registrations.csv``.

    Args:
        bev_workbook: EAFO export ``Road - Registrations Data.xlsx`` (BEV registrations).
        total_workbook: EAFO export ``Road - Registrations_total.xlsx`` (all M1 registrations).
    """
    # Reduce both Excel exports to monthly counts per country ...
    paths = get_paths()
    counts = eafo_registrations.read_eafo_exports(bev_workbook, total_workbook)
    # ... write them to data/raw/eafo/ and report their coverage.
    path = paths.eafo_data / EAFO_COUNTS_FILE
    eafo_registrations.save_eafo_counts(counts, path)
    months = pd.DatetimeIndex(counts["month"].unique())
    typer.echo(
        f"EAFO: {counts['country'].nunique()} countries, {len(months)} months "
        f"({_format_month_range(months)}) -> {_display_path(path, paths)}"
    )


def _check_thesis_univariate(paths: ProjectPaths) -> str:
    """Check the thesis' univariate dataset (Germany, 2017-01 to 2022-09).

    Loading the dataset validates it: the months must be gap-free and every share must lie
    between 0 and 100 %.

    Args:
        paths: The project paths to read the data from.

    Returns:
        A one-line summary for the console, e.g. ``"69 months (2017-01 to 2022-09)"``.

    Raises:
        DataValidationError: If the dataset is invalid.
    """
    # The loader raises DataValidationError for gaps or invalid shares.
    series = load_thesis_univariate(paths)
    return f"{len(series)} months ({_format_month_range(series.index)})"


def _check_thesis_multivariate(paths: ProjectPaths) -> str:
    """Check the thesis' multivariate dataset (33 countries, 2020-01 to 2022-05).

    A share outside 0-100 % is only accepted if it is a known anomaly that the thesis
    preprocessing fixes (:data:`~bev_ml_forecast.data_preparation.thesis_preprocessing.THESIS_OUTLIER_FIXES`, i.e.
    Ireland in 2021-12). Any other violation fails the check.

    Args:
        paths: The project paths to read the data from.

    Returns:
        A one-line summary for the console that also lists the known anomalies.

    Raises:
        DataValidationError: If a value is missing or out of range and is not a known anomaly.
    """
    # Load the dataset (raises for gaps or missing values).
    frame = load_thesis_multivariate(paths)
    # (column, month) pairs of the anomalies that the preprocessing is known to fix.
    known = {(fix.column, pd.Timestamp(fix.month)) for fix in THESIS_OUTLIER_FIXES}
    # Any other out-of-range value is an error.
    violations = find_share_violations(frame)
    if unexpected := [v for v in violations if (v.column, v.month) not in known]:
        raise DataValidationError(f"invalid values {unexpected}")
    # Mention the known anomalies in the summary, so they stay visible.
    notes = ", ".join(f"{v.column} {v.month:%Y-%m} = {v.value} %" for v in violations)
    known_note = f"; known anomaly fixed in preprocessing: {notes}" if notes else ""
    return f"{len(frame)} months x {frame.shape[1]} countries ({_format_month_range(frame.index)}){known_note}"


def _check_eafo_counts(paths: ProjectPaths) -> str:
    """Check that the EAFO counts reproduce the thesis' multivariate dataset exactly.

    The shares are recomputed from the committed counts with the thesis formula. They must equal
    the thesis dataset value by value, with the same countries in the same order.

    Args:
        paths: The project paths to read the data from.

    Returns:
        A one-line summary for the console.

    Raises:
        DataValidationError: If the recomputed shares differ from the thesis dataset.
    """
    # Recompute the shares from the raw counts ...
    shares = eafo_registrations.compute_bev_shares(
        eafo_registrations.load_eafo_counts(paths.eafo_data / EAFO_COUNTS_FILE)
    )
    thesis = load_thesis_multivariate(paths)
    # ... and require an exact match: same countries, same order, same values.
    if list(shares.columns) != list(thesis.columns) or not shares.equals(thesis):
        raise DataValidationError("the shares computed from the counts differ from the thesis data")
    return "reproduce the thesis multivariate dataset exactly"


def _check_kba_extract(paths: ProjectPaths) -> str:
    """Check that the KBA FZ28 extract covers a gap-free range of months.

    Args:
        paths: The project paths to read the data from.

    Returns:
        A one-line summary for the console, e.g. ``"70 months (2021-01 to 2026-10)"``.

    Raises:
        DataValidationError: If months are duplicated, unsorted or missing.
    """
    # Converting the months to a monthly index validates them.
    extract = kba_registrations.load_kba_extract(paths.kba_data / KBA_EXTRACT_FILE)
    index = to_monthly_index(extract["month"])
    return f"{len(index)} months ({_format_month_range(index)})"


def _check_germany_series(paths: ProjectPaths) -> str:
    """Check that ``data/processed/`` is up to date with the raw data.

    The processed series is rebuilt in memory from the raw data and compared with the stored
    file. Any difference means that ``bev-ml-forecast data build`` has to be run.

    Args:
        paths: The project paths to read the data from.

    Returns:
        A one-line summary for the console.

    Raises:
        DataValidationError: If the stored series differs from the rebuilt one.
    """
    # Load the stored series and rebuild it from the raw data.
    stored = load_germany_series(paths)
    rebuilt = _build_germany_series_from_raw_data(paths)
    # Both must be identical; otherwise the processed file is out of date.
    if not stored.equals(rebuilt):
        raise DataValidationError(
            f"{GERMANY_SERIES_FILE} is out of date; run `bev-ml-forecast data build`"
        )
    return (
        f"{len(stored)} months ({_format_month_range(stored.index)}), consistent with the raw data"
    )


@data_app.command("validate", help="Check all datasets. Exits with status 1 if any check fails.")
def data_validate() -> None:
    """Check all datasets. Exits with status 1 if any check fails.

    Runs the ``_check_*`` functions of this module one after the other. Each check either
    returns a one-line summary (printed as ``[ok]``) or raises an error (printed as ``[FAIL]``).
    All checks run even if an earlier one fails, so a single run reports every problem.

    Raises:
        typer.Exit: With exit code 1 if at least one check failed.
    """
    paths = get_paths()
    # (name, check) pairs, in the order in which they are reported.
    checks: list[tuple[str, Callable[[ProjectPaths], str]]] = [
        ("thesis univariate dataset", _check_thesis_univariate),
        ("thesis multivariate dataset", _check_thesis_multivariate),
        ("EAFO registration counts", _check_eafo_counts),
        ("KBA FZ28 extract", _check_kba_extract),
        ("Germany monthly series", _check_germany_series),
    ]
    failures = 0
    for name, check in checks:
        # Run and report each check; a failure does not stop the remaining checks.
        try:
            typer.echo(f"[ok]   {name}: {check(paths)}")
        except (DataValidationError, OSError, KeyError, ValueError) as error:
            failures += 1
            typer.echo(f"[FAIL] {name}: {error}", err=True)
    # A non-zero exit code signals the failure to the shell and to CI.
    if failures:
        raise typer.Exit(code=1)


# --- Experiments -----------------------------------------------------------------------------------

ConfigArgument = Annotated[
    Path,
    typer.Argument(
        help="Experiment configuration (YAML), e.g. configs/thesis_reproduction/sarima_univariate.yaml.",
        exists=True,
        dir_okay=False,
    ),
]


@contextmanager
def _report_usage_errors() -> Iterator[None]:
    """Turn configuration mistakes into a short message and exit code 2 instead of a traceback.

    Raises:
        typer.Exit: With exit code 2 if a ``ValueError`` or ``KeyError`` (e.g. an unknown model
            name or an invalid scenario) is raised inside the block.
    """
    try:
        yield
    except (ValueError, KeyError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error


def _markdown_table(table: pd.DataFrame) -> str:
    """Format a table as GitHub Markdown (numbers rounded to three decimals)."""
    frame = table.reset_index()
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    divider = "|" + "---|" * len(frame.columns)

    def cell(value: object) -> str:
        """Format one cell."""
        if isinstance(value, float):
            return "" if pd.isna(value) else f"{value:.3f}"
        return str(value)

    rows = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, divider, *rows])


def _save_report(folder: str, name: str, title: str, table: pd.DataFrame, command: str) -> None:
    """Write a result table to ``reports/<folder>/`` as CSV and as a Markdown page.

    Reports are committed, so they are written only on request (``--save-report``). The Markdown
    page records how the table was produced, so it can be regenerated.

    Args:
        folder: Sub-folder of ``reports/``.
        name: File name without extension.
        title: Heading of the Markdown page.
        table: The result table.
        command: The CLI command that regenerates the table.
    """
    paths = get_paths()
    directory = paths.reports / folder
    directory.mkdir(parents=True, exist_ok=True)
    table.to_csv(directory / f"{name}.csv", float_format="%.4f")
    git = collect_run_metadata(paths.root, command)["git"]
    page = (
        f"# {title}\n\n{_markdown_table(table)}\n\n"
        f"Generated on {pd.Timestamp.now():%Y-%m-%d} with `uv run bev-ml-forecast {command}` "
        f"(commit {str(git['commit'])[:7]}{', uncommitted changes' if git['dirty'] else ''}).\n"
    )
    (directory / f"{name}.md").write_text(page, encoding="utf-8")
    typer.echo(f"Report: {_display_path(directory / f'{name}.md', paths)}")


def _results_directory(paths: ProjectPaths, experiment: str, command: str) -> Path:
    """Return a new, time-stamped results directory such as ``results/x/backtest_20261203-1015``."""
    stamp = pd.Timestamp.now().strftime("%Y%m%d-%H%M%S")
    return paths.results / experiment / f"{command}_{stamp}"


def _save_run(
    directory: Path, config_path: Path, command: str, tables: dict[str, pd.DataFrame]
) -> None:
    """Write result tables, a copy of the configuration and the run metadata.

    Args:
        directory: The results directory.
        config_path: The configuration file that was run.
        command: The command line that produced the results.
        tables: File name (without ``.csv``) to table.
    """
    paths = get_paths()
    config_text = config_path.read_text(encoding="utf-8")
    write_run_metadata(directory, collect_run_metadata(paths.root, command, config_text))
    (directory / "config.yaml").write_text(config_text, encoding="utf-8")
    for name, table in tables.items():
        table.to_csv(directory / f"{name}.csv")
    typer.echo(f"Results: {_display_path(directory, paths)}")


_SCORE_COLUMNS = ["rmse", "rmse_sd", "mae", "mase", "coverage_80", "coverage_95", "seeds"]


@app.command(help="Evaluate the models of an experiment on its test folds.")
def backtest(
    config_path: ConfigArgument,
    models: Annotated[
        list[str] | None, typer.Option("--model", help="Only this model (repeatable).")
    ] = None,
    n_jobs: Annotated[int, typer.Option(help="Folds fitted in parallel (-1: all cores).")] = -1,
    save_report: Annotated[
        bool, typer.Option(help="Also write the scores to reports/<config folder>/ (committed).")
    ] = False,
) -> None:
    """Evaluate the models of an experiment on its test folds and save the results.

    Args:
        config_path: The experiment configuration.
        models: Names of the models to evaluate (default: all).
        n_jobs: Number of folds fitted in parallel.
        save_report: Also write the score table to ``reports/``.
    """
    with _report_usage_errors():
        config = load_experiment_config(config_path)
        outcome = run_experiment_backtest(config, models=models, n_jobs=n_jobs, progress=typer.echo)
    columns = [c for c in _SCORE_COLUMNS if c in outcome.scores]
    typer.echo(
        f"{config.name}: {config.evaluation.method} evaluation, horizon {config.evaluation.horizon}"
    )
    typer.echo(outcome.scores[columns].round(3).to_string())
    _save_run(
        _results_directory(get_paths(), config.name, "backtest"),
        config_path,
        f"backtest {config_path}",
        {
            "scores": outcome.scores,
            "fold_scores": outcome.fold_scores,
            "forecasts": outcome.forecasts,
        },
    )
    if save_report:
        description = f"{config.description.rstrip('.')} " if config.description else ""
        _save_report(
            config_path.parent.name,
            config.name,
            f"{config.name}: {description}({config.evaluation.method}, horizon {config.evaluation.horizon})",
            outcome.scores[columns],
            f"backtest {config_path} --save-report",
        )


@app.command(help="Tune the hyperparameters of the model named in the experiment's tuning section.")
def tune(
    config_path: ConfigArgument,
    n_jobs: Annotated[int, typer.Option(help="Grid candidates in parallel (-1: all cores).")] = -1,
) -> None:
    """Tune a model as configured, then score the chosen settings once on the test folds.

    Args:
        config_path: The experiment configuration with a ``tuning`` section.
        n_jobs: Number of grid candidates evaluated in parallel.
    """
    with _report_usage_errors():
        config = load_experiment_config(config_path)
        outcome = run_experiment_tuning(config, n_jobs=n_jobs, progress=typer.echo)
    tuning = config.tuning
    assert tuning is not None  # run_experiment_tuning has already checked this
    if tuning.selection == "test":
        typer.echo(
            "Note: selected on the test months (thesis procedure); the test score is optimistic."
        )
    typer.echo(
        f"{outcome.model_name}: best {tuning.method} candidate, selection score {outcome.selection_score:.4f}"
    )
    typer.echo("params (paste into the configuration):")
    typer.echo(
        yaml.safe_dump(
            {"params": outcome.best_params}, sort_keys=False, default_flow_style=None
        ).rstrip()
    )
    test = outcome.test_scores
    typer.echo(f"test: RMSE {test['rmse']:.4f}, MAE {test['mae']:.4f}")
    directory = _results_directory(get_paths(), config.name, "tune")
    _save_run(directory, config_path, f"tune {config_path}", {"candidates": outcome.candidates})
    (directory / "best_params.yaml").write_text(
        yaml.safe_dump(
            {"model": outcome.model_name, "params": outcome.best_params}, sort_keys=False
        ),
        encoding="utf-8",
    )


@app.command(help="Fit a model on all data and forecast; optionally a 'what if' scenario.")
def forecast(
    config_path: ConfigArgument,
    model: Annotated[str, typer.Option(help="Name of the model in the configuration.")],
    horizon: Annotated[
        int | None, typer.Option(help="Months to forecast (default: the evaluation horizon).")
    ] = None,
    scenario: Annotated[
        Path | None,
        typer.Option(
            help="Scenario events (YAML, e.g. configs/what_if_scenarios/subsidy_end_2027.yaml).",
            exists=True,
            dir_okay=False,
        ),
    ] = None,
) -> None:
    """Fit a model on all available data and forecast the next months.

    With ``--scenario``, the model must use policy events; the output then also shows the
    scenario forecast and its difference from the baseline forecast.

    Args:
        config_path: The experiment configuration.
        model: Name of the model to use.
        horizon: Months to forecast.
        scenario: YAML file with hypothetical events.
    """
    with _report_usage_errors():
        config = load_experiment_config(config_path)
        events = load_policy_events(scenario) if scenario is not None else []
        table = forecast_with_experiment_model(
            config, model, horizon=horizon, scenario_events=events
        )
    shown = [
        c
        for c in ("mean", "q0.1", "q0.9", "q0.025", "q0.975", "scenario_mean", "scenario_effect")
        if c in table
    ]
    typer.echo(f"{config.name} / {model}: forecast in % BEV share (q: quantiles)")
    typer.echo(table[shown].round(2).to_string())
    command = f"forecast {config_path} --model {model}" + (
        f" --scenario {scenario}" if scenario else ""
    )
    _save_run(
        _results_directory(get_paths(), config.name, "forecast"),
        config_path,
        command,
        {"forecast": table},
    )


# Thesis experiment -> (model to compare, key of its test RMSE in reports/thesis_2022/metrics.json).
_THESIS_EXPERIMENTS = {
    "sarima_univariate": ("sarima", "test_rmse"),
    "sarimax_multivariate": ("sarimax", "test_rmse"),
    "deepar_univariate": ("deepar", "test_rmse"),
    "deepar_multivariate": ("deepar_global", "test_rmse_germany"),
}


@app.command(
    help="Re-run the thesis experiments (configs/thesis_reproduction/) and compare with the thesis."
)
def reproduce(
    skip_deepar: Annotated[
        bool, typer.Option(help="Skip DeepAR (about 5 minutes on a CPU).")
    ] = False,
    save_report: Annotated[
        bool, typer.Option(help="Also write the comparison to reports/thesis_reproduction/.")
    ] = False,
) -> None:
    """Re-run the four thesis experiments and compare their test RMSE with the thesis.

    SARIMA and SARIMAX must match the thesis exactly. DeepAR ran on MXNet in the thesis and runs
    on PyTorch here, so its numbers differ; they are shown for reference.

    Args:
        skip_deepar: Skip the two DeepAR experiments.
        save_report: Also write the comparison table to ``reports/``.

    Raises:
        typer.Exit: With exit code 1 if SARIMA or SARIMAX deviate from the thesis.
    """
    paths = get_paths()
    thesis = json.loads((paths.reports / "thesis_2022" / "metrics.json").read_text())["models"]
    rows, failed = [], False
    for experiment, (model, key) in _THESIS_EXPERIMENTS.items():
        is_deepar = experiment.startswith("deepar")
        if skip_deepar and is_deepar:
            continue
        config = load_experiment_config(
            paths.configs / "thesis_reproduction" / f"{experiment}.yaml"
        )
        scores = run_experiment_backtest(config, models=[model], progress=typer.echo).scores.loc[
            model
        ]
        expected = float(thesis[experiment][key])
        # The thesis reports RMSEs rounded to 3-4 decimals; SARIMA(X) must match to that precision.
        matches = abs(scores["rmse"] - expected) < 5e-4
        failed |= not is_deepar and not matches
        status = (
            "match"
            if matches
            else ("backend change (MXNet -> PyTorch)" if is_deepar else "MISMATCH")
        )
        spread = (
            f" ± {scores['rmse_sd']:.3f}"
            if "rmse_sd" in scores and pd.notna(scores["rmse_sd"])
            else ""
        )
        rows.append((experiment, f"{expected:.4f}", f"{scores['rmse']:.4f}{spread}", status))
    table = pd.DataFrame(rows, columns=["experiment", "thesis RMSE", "reproduced RMSE", "status"])
    typer.echo(table.to_string(index=False))
    if save_report:
        _save_report(
            "thesis_reproduction",
            "thesis_reproduction",
            "Thesis reproduction: test RMSE of the thesis vs. this code",
            table.set_index("experiment"),
            "reproduce --save-report" + (" --skip-deepar" if skip_deepar else ""),
        )
    if failed:
        raise typer.Exit(code=1)


@app.command(
    "evaluate-thesis-forecasts",
    help="Score the thesis' published 6-month forecasts against the actual KBA values.",
)
def evaluate_thesis_forecasts(
    save_report: Annotated[
        bool, typer.Option(help="Also write the table to reports/thesis_forecasts_ex_post/.")
    ] = False,
) -> None:
    """Score the four thesis forecasts against what actually happened (ex-post evaluation).

    Args:
        save_report: Also write the table to ``reports/``.
    """
    table = evaluate_thesis_forecasts_ex_post()
    typer.echo("Thesis forecasts vs. actual KBA values (RMSE in percentage points):")
    typer.echo(table.round(3).to_string())
    if save_report:
        _save_report(
            "thesis_forecasts_ex_post",
            "thesis_forecasts_ex_post",
            "Ex-post evaluation of the thesis' forecasts against the actual KBA values",
            table,
            "evaluate-thesis-forecasts --save-report",
        )


@app.command("make-figures", help="Create the README figures in reports/figures/.")
def make_figures() -> None:
    """Create the README figures from the data, the thesis reports and fast model runs."""
    from bev_ml_forecast.visualization.report_figures import make_report_figures

    written = make_report_figures(progress=typer.echo)
    typer.echo(f"{len(written)} figures written.")
