"""Tests of the thesis' estimate of future regressors in :mod:`bev_ml_forecast.models.sarimax_future_regressors`."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bev_ml_forecast.models.sarimax_future_regressors import (
    estimate_future_regressors_from_last_year,
)

from ..conftest import monthly_series


def test_estimate_scales_last_years_values_by_the_targets_seasonal_factor() -> None:
    """Each forecast month = the regressor one year earlier x the target's seasonal factor."""
    # A target with a pure multiplicative seasonal pattern around a flat level of 10.
    pattern = np.array([0.8, 0.9, 1.0, 1.1, 1.2, 1.0, 0.9, 1.0, 1.1, 1.0, 1.0, 1.0])
    target = monthly_series(list(10 * np.tile(pattern, 3)), start="2019-01-01")
    exogenous = pd.DataFrame({"other": np.arange(36, dtype=float)}, index=target.index)

    estimate = estimate_future_regressors_from_last_year(target, exogenous, 3)

    assert estimate.index[0] == pd.Timestamp("2022-01-01")
    # Last year's January-March values are 24, 25, 26; the factors are 0.8, 0.9, 1.0.
    np.testing.assert_allclose(estimate["other"], [24 * 0.8, 25 * 0.9, 26 * 1.0], rtol=1e-6)


def test_estimate_needs_two_years_and_at_most_a_year_ahead() -> None:
    """Shorter histories and horizons beyond 12 months are rejected."""
    target = monthly_series([1.0] * 30)
    exogenous = target.to_frame("other")

    with pytest.raises(ValueError, match="between 1 and 12"):
        estimate_future_regressors_from_last_year(target, exogenous, 13)
    with pytest.raises(ValueError, match="24 months"):
        estimate_future_regressors_from_last_year(target.iloc[:20], exogenous.iloc[:20], 6)
