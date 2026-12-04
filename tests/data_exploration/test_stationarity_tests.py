"""Tests of :mod:`bev_ml_forecast.data_exploration.stationarity_tests`."""

from __future__ import annotations

import numpy as np

from bev_ml_forecast.data_exploration.stationarity_tests import (
    check_stationarity,
    stationarity_table,
)

from ..conftest import monthly_series


def test_random_walk_needs_one_difference_to_become_stationary() -> None:
    """A random walk is not stationary; its month-to-month changes (white noise) are."""
    walk = monthly_series(list(np.cumsum(np.random.default_rng(1).normal(size=200))))

    assert check_stationarity(walk, differences=0)["stationary"] is False
    assert check_stationarity(walk, differences=1)["stationary"] is True


def test_table_has_one_row_per_series_and_difference() -> None:
    """Two series tested at 0, 1 and 2 differences give six rows."""
    noise = np.random.default_rng(2).normal(size=(80, 2))
    frame = monthly_series(list(noise[:, 0])).to_frame("a").assign(b=noise[:, 1])

    assert stationarity_table(frame).index.tolist() == [(s, d) for s in "ab" for d in range(3)]
