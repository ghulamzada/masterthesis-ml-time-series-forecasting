"""Tests of :mod:`bev_ml_forecast.visualization.forecast_plots`."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from bev_ml_forecast.models.model_interface import ForecastResult, future_months
from bev_ml_forecast.visualization.forecast_plots import (
    plot_backtest_errors_by_origin,
    plot_forecast_fan,
)

from ..conftest import monthly_series


def test_fan_chart_shades_only_the_intervals_the_forecast_provides() -> None:
    """A forecast with 10 %/90 % quantiles gets exactly one band (80 %), plus the lines."""
    history = monthly_series([10.0, 11.0, 12.0])
    months = future_months(pd.DatetimeIndex(history.index), 2)
    mean = pd.Series([13.0, 14.0], index=months)
    forecast = ForecastResult("m", mean, pd.DataFrame({0.1: mean - 1, 0.9: mean + 1}, index=months))

    figure = plot_forecast_fan(history, forecast, actual=mean + 0.5)

    labels = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]
    assert labels == ["observed", "80% interval", "forecast", "actual"]
    plt.close(figure)


def test_backtest_error_plot_orders_models_by_mean_error() -> None:
    """The legend lists the best model first, with its mean error."""
    origins = pd.date_range("2025-01-01", periods=3, freq="MS")
    fold_scores = pd.DataFrame(
        {"model": ["a"] * 3 + ["b"] * 3, "origin": list(origins) * 2, "rmse": [3, 3, 3, 1, 2, 3]}
    )

    figure = plot_backtest_errors_by_origin(fold_scores)

    labels = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]
    assert labels == ["b (mean 2.00)", "a (mean 3.00)"]
    plt.close(figure)
