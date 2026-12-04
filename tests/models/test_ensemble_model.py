"""Tests of the forecast combination in :mod:`bev_ml_forecast.models.ensemble_model`."""

from __future__ import annotations

import pytest

from bev_ml_forecast.models.ensemble_model import EnsembleModel

from ..conftest import RecordingForecaster, monthly_series


def test_ensemble_takes_the_median_of_points_and_the_mean_of_quantiles() -> None:
    """Members forecasting 10, 11 and 30: the median is 11, the mean 17; quantiles are averaged."""
    members = [lambda v=v: _ConstantForecaster(v) for v in (10.0, 11.0, 30.0)]
    y = monthly_series([1.0] * 12)

    median = EnsembleModel(members, combination="median").fit(y).predict(2)
    mean = EnsembleModel(members, combination="mean").fit(y).predict(2)

    assert median.mean.tolist() == [11.0, 11.0]
    assert mean.mean.tolist() == [17.0, 17.0]
    assert median.quantiles[0.9].tolist() == [18.0, 18.0]


def test_ensemble_needs_at_least_two_members() -> None:
    """A one-member ensemble is a configuration mistake."""
    with pytest.raises(ValueError, match="two members"):
        EnsembleModel([RecordingForecaster])


class _ConstantForecaster(RecordingForecaster):
    """Forecasts a fixed value regardless of the training data."""

    def __init__(self, value: float) -> None:
        """Remember the value to forecast."""
        super().__init__(f"constant_{value}")
        self.value = value

    def fit(self, y, exogenous=None):  # type: ignore[no-untyped-def]
        """Fit on a series whose last value is the constant."""
        return super().fit(y * 0 + self.value, exogenous)
