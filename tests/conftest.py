"""Shared pytest configuration and fixtures. Tests marked ``slow`` or ``online`` are opt-in."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

_OPT_IN_MARKERS = {"slow": "--run-slow", "online": "--run-online"}
_GERMAN_MONTHS = [
    "Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September",
    "Oktober", "November", "Dezember",
]  # fmt: skip

Fz28Factory = Callable[..., Path]


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--run-slow", action="store_true", help="run tests marked as slow")
    parser.addoption("--run-online", action="store_true", help="run tests that need network access")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for marker, option in _OPT_IN_MARKERS.items():
        if config.getoption(option):
            continue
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
    """Write a minimal workbook with the layout of the KBA statistic FZ28 (sheet ``FZ 28.1``)."""
    timestamp = pd.Timestamp(month)
    label = label or f"{_GERMAN_MONTHS[timestamp.month - 1]} {timestamp.year}"
    workbook = openpyxl.Workbook()
    workbook.active.title = "Deckblatt"
    table = workbook.create_sheet(sheet)
    table["B6"] = "FZ 28.1 Neuzulassungen von Kraftfahrzeugen mit alternativem Antrieb"
    table["B8"], table["C8"] = "Fahrzeugart", "Kraftfahrzeuge\ninsgesamt"
    table["H12"] = "Elektro (BEV)"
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
    return write_fz28_workbook
