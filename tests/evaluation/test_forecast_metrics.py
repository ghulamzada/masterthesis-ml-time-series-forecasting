"""Tests of :mod:`bev_ml_forecast.evaluation.forecast_metrics` beyond the docstring examples."""

from __future__ import annotations

import pandas as pd
import pytest

from bev_ml_forecast.evaluation.forecast_metrics import mape, rmse, score_forecast
from bev_ml_forecast.models.model_interface import ForecastResult

from ..conftest import monthly_series


def test_metrics_refuse_forecasts_for_other_months() -> None:
    """Comparing with shifted months would silently score the wrong values, so it fails."""
    actual = monthly_series([1.0, 2.0, 3.0])

    with pytest.raises(ValueError, match="same months"):
        rmse(actual, actual.shift(1, freq="MS"))
    with pytest.raises(ValueError, match="zero"):
        mape(monthly_series([0.0, 2.0]), monthly_series([1.0, 2.0]))


def test_score_forecast_reports_only_computable_metrics() -> None:
    """MAPE is left out for zero actuals, coverage only for intervals the forecast has."""
    actual = monthly_series([0.0, 4.0], start="2021-01-01")
    training = monthly_series([float(v) for v in range(24)], start="2019-01-01")
    forecast = ForecastResult(
        "m",
        pd.Series([1.0, 3.0], index=actual.index),
        pd.DataFrame({0.1: [0.5, 2.0], 0.9: [1.5, 5.0]}, index=actual.index),
    )

    scores = score_forecast(actual, forecast, training)

    assert "mape" not in scores
    assert scores["rmse"] == pytest.approx(1.0)
    assert scores["coverage_80"] == 0.5  # 0.0 is below [0.5, 1.5]; 4.0 is inside [2, 5]
    assert "coverage_95" not in scores
    assert scores["mase"] == pytest.approx(1.0 / 12)  # training changes by 12 per season
