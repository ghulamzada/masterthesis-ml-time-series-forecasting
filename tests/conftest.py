"""Shared pytest configuration and fixtures.

Tests marked ``slow`` or ``online`` are opt-in: they only run with ``--run-slow`` or
``--run-online``. The fixture ``make_fz28_workbook`` creates small KBA FZ28 workbooks, so the
parser can be tested without network access.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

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
