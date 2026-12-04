"""Tests of :mod:`bev_ml_forecast.data_exploration.seasonal_patterns`."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bev_ml_forecast.data_exploration.seasonal_patterns import (
    country_correlations,
    monthly_seasonal_factors,
)

from ..conftest import monthly_series


def test_monthly_factors_recover_a_known_seasonal_pattern() -> None:
    """A trend times a known pattern (December +30 %) gives back that pattern."""
    pattern = np.array([0.9, 0.95, 1.0, 0.9, 0.85, 0.95, 0.9, 1.05, 1.05, 1.05, 1.1, 1.3])
    pattern = pattern / pattern.mean()
    trend = np.linspace(5, 30, 72)

    factors = monthly_seasonal_factors(monthly_series(list(trend * np.tile(pattern, 6))))

    np.testing.assert_allclose(factors.to_numpy(), pattern, atol=0.02)
    assert factors.idxmax() == 12


def test_country_correlations_rank_countries_by_co_movement() -> None:
    """A country moving with the target ranks above an unrelated one; the target is excluded."""
    target = np.arange(30, dtype=float)
    frame = pd.DataFrame(
        {
            "Germany": target,
            "Austria": target * 2 + 1,
            "Iceland": np.random.default_rng(3).normal(size=30),
        }
    )

    correlations = country_correlations(frame, target="Germany")

    assert correlations.index.tolist()[0] == "Austria"
    assert correlations["Austria"] == pytest.approx(1.0)
    assert "Germany" not in correlations
