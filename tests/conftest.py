"""Shared pytest configuration and fixtures.

Tests marked ``slow`` or ``online`` are opt-in: they only run with ``--run-slow`` or
``--run-online``. The fixture ``make_fz28_workbook`` creates small KBA FZ28 workbooks, so the
parser can be tested without network access.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

import openpyxl
import pandas as pd
import pytest

from bev_ml_forecast.models.model_interface import ForecastResult, future_months

# Marker name -> command-line option that enables the marked tests.
_OPT_IN_MARKERS = {"slow": "--run-slow", "online": "--run-online"}
_GERMAN_MONTHS = [
    "Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September",
    "Oktober", "November", "Dezember",
]  # fmt: skip

Fz28Factory = Callable[..., Path]


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the command-line options that enable the opt-in tests.

    Args:
        parser: The pytest command-line parser.
    """
    parser.addoption("--run-slow", action="store_true", help="run tests marked as slow")
    parser.addoption("--run-online", action="store_true", help="run tests that need network access")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip opt-in tests unless their command-line option is given.

    For every opt-in marker whose option is missing, each test carrying that marker gets a
    ``skip`` marker that names the option to use.

    Args:
        config: The pytest configuration, which holds the parsed command-line options.
        items: The collected tests; modified in place.
    """
    for marker, option in _OPT_IN_MARKERS.items():
        # The option was given: run the marked tests normally.
        if config.getoption(option):
            continue
        # Otherwise skip every test that carries the marker.
        skip = pytest.mark.skip(reason=f"opt-in test, run with {option}")
        for item in items:
            if marker in item.keywords:
                item.add_marker(skip)


def write_fz28_workbook(
    path: Path,
    month: str,
    *,
    total: int,
    bev: int | str,
    label: str | None = None,
    sheet: str = "FZ 28.1",
) -> Path:
    """Write a minimal workbook with the layout of the KBA statistic FZ28.

    The summary sheet has the same structure as the real one: header labels with line breaks,
    a block for the reporting month (all vehicles, motorcycles and passenger cars) and, below it,
    a year-to-date block that the parser must ignore.

    Args:
        path: Target file; its parent folders are created.
        month: Reporting month as ``YYYY-MM-DD``.
        total: Number of newly registered passenger cars.
        bev: Number of BEV passenger cars; a string such as ``"-"`` is written as text.
        label: Label of the monthly block. Defaults to the German month and year, e.g.
            ``"Oktober 2026"``.
        sheet: Name of the summary sheet.

    Returns:
        ``path``, for convenient chaining.
    """
    # The block label, e.g. "Oktober 2026".
    timestamp = pd.Timestamp(month)
    label = label or f"{_GERMAN_MONTHS[timestamp.month - 1]} {timestamp.year}"
    # A cover sheet first, like in the real workbooks.
    workbook = openpyxl.Workbook()
    workbook.active.title = "Deckblatt"
    table = workbook.create_sheet(sheet)
    # Title and column headers (the total column header contains a line break).
    table["B6"] = "FZ 28.1 Neuzulassungen von Kraftfahrzeugen mit alternativem Antrieb"
    table["B8"], table["C8"] = "Fahrzeugart", "Kraftfahrzeuge\ninsgesamt"
    table["H12"] = "Elektro (BEV)"
    # Monthly block: all vehicles, motorcycles and passenger cars.
    table["B13"], table["C13"], table["H13"] = label, total + 5000, 1
    table["B14"], table["C14"], table["H14"] = "Krafträder", 5000, 1
    table["B15"], table["C15"], table["H15"] = "Personenkraftwagen", total, bev
    # Year-to-date block below the monthly block, which the parser must ignore.
    table["B21"] = f"Januar - {label}"
    table["B23"], table["C23"], table["H23"] = "Personenkraftwagen", total * 10, 7
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)
    return path


@pytest.fixture
def make_fz28_workbook() -> Fz28Factory:
    """Provide :func:`write_fz28_workbook` to tests.

    Returns:
        The workbook factory :func:`write_fz28_workbook`.
    """
    return write_fz28_workbook


def monthly_series(values: list[float], start: str = "2020-01-01", name: str = "y") -> pd.Series:
    """Build a monthly series (frequency ``MS``) from plain values.

    Args:
        values: The values, one per month.
        start: First month.
        name: Name of the series.

    Returns:
        The series.
    """
    index = pd.date_range(start, periods=len(values), freq="MS", name="month")
    return pd.Series(values, index=index, name=name, dtype=float)


class RecordingForecaster:
    """Forecasts the last training value and records what it was trained on (for leakage tests).

    Attributes:
        name: Model name.
        trained_until: Last training month of every fit, across all instances.
        exogenous_seen: Whether ``fit`` and ``predict`` received regressors (last call).
    """

    trained_until: ClassVar[list[pd.Timestamp]] = []

    def __init__(self, name: str = "recording") -> None:
        """Create an unfitted forecaster."""
        self.name = name
        self.exogenous_seen: tuple[bool, bool] = (False, False)
        self._last: pd.Series | None = None
        self._fit_exogenous = False

    def fit(self, y: pd.Series, exogenous: pd.DataFrame | None = None) -> RecordingForecaster:
        """Store the last value and record the training period."""
        RecordingForecaster.trained_until.append(y.index[-1])
        self._last = y.iloc[-1:]
        self._fit_exogenous = exogenous is not None
        return self

    def predict(self, horizon: int, future_exogenous: pd.DataFrame | None = None) -> ForecastResult:
        """Repeat the last value, with symmetric quantiles 1 below and above."""
        assert self._last is not None
        self.exogenous_seen = (self._fit_exogenous, future_exogenous is not None)
        months = future_months(pd.DatetimeIndex(self._last.index), horizon)
        mean = pd.Series(float(self._last.iloc[0]), index=months, name=self.name)
        quantiles = pd.DataFrame({0.1: mean - 1, 0.5: mean, 0.9: mean + 1}, index=months)
        return ForecastResult(self.name, mean, quantiles)


@pytest.fixture
def recording_forecaster() -> type[RecordingForecaster]:
    """Provide :class:`RecordingForecaster` with an empty training record.

    Returns:
        The class; create instances with ``recording_forecaster()``.
    """
    RecordingForecaster.trained_until = []
    return RecordingForecaster
