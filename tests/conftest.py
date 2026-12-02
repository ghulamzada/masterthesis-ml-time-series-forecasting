"""Shared pytest configuration: tests marked ``slow`` or ``online`` are opt-in."""

from __future__ import annotations

import pytest

_OPT_IN_MARKERS = {"slow": "--run-slow", "online": "--run-online"}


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
