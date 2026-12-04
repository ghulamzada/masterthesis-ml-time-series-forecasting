"""Run the ``Example:`` sections of the package's docstrings as tests."""

from __future__ import annotations

import doctest
import importlib
import pkgutil

import pytest

import bev_ml_forecast

# Every module of the package, e.g. "bev_ml_forecast.data_preparation.kba_registrations".
MODULES = sorted(
    module.name
    for module in pkgutil.walk_packages(bev_ml_forecast.__path__, prefix="bev_ml_forecast.")
)


@pytest.mark.parametrize("module_name", MODULES)
def test_docstring_examples_are_correct(module_name: str) -> None:
    """Every ``>>>`` example in a module's docstrings produces the output shown below it.

    ``doctest`` runs each example and compares its output with the documented one, so the
    examples cannot silently go out of date. Line breaks inside an expected output are ignored.

    Args:
        module_name: Fully qualified name of the module to check.
    """
    # Import the module and run all examples in its docstrings.
    module = importlib.import_module(module_name)
    result = doctest.testmod(module, optionflags=doctest.NORMALIZE_WHITESPACE)

    # doctest prints each failing example; the assertion makes the test fail.
    assert result.failed == 0, f"{result.failed} of {result.attempted} examples failed"
