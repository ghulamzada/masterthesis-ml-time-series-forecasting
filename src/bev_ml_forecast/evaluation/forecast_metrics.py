"""Forecast accuracy metrics, shared by all models and all evaluation modes.

Point metrics compare the point forecast with the actual values:

* **RMSE** and **MAE**, in percentage points of BEV share (the thesis reported RMSE);
* **MAPE** and **sMAPE**, in percent of the actual value;
* **MASE**: the MAE divided by the in-sample MAE of the seasonal-naive forecast. Below 1 means the
  model beats "same month last year" on the training data's scale.

Probabilistic metrics judge the prediction intervals and quantiles:

* **interval coverage**: the share of actual values inside a central prediction interval. A good
  95 % interval contains about 95 % of the actual values;
* **mean quantile loss** (pinball loss), averaged over all quantile levels. Twice this value
  approximates the continuous ranked probability score (CRPS).

All functions take ``pandas`` series indexed by month and refuse inputs whose months differ, so a
forecast can never be compared with the wrong months by accident.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from bev_ml_forecast.models.model_interface import ForecastResult, central_interval_quantiles

DEFAULT_INTERVAL_LEVELS: tuple[float, ...] = (0.5, 0.8, 0.95)


def _validated_value_arrays(
    actual: pd.Series, forecast: pd.Series
) -> tuple[np.ndarray, np.ndarray]:
    """Return the values of two series after checking that they cover the same months.

    Args:
        actual: Observed values, indexed by month.
        forecast: Forecast values, indexed by month.

    Returns:
        The actual and the forecast values as float arrays, in month order.

    Raises:
        ValueError: If the indexes differ, the series are empty or contain missing values.
    """
    if not actual.index.equals(forecast.index):
        raise ValueError("actual and forecast must cover exactly the same months.")
    if actual.empty:
        raise ValueError("Cannot score an empty forecast.")
    actual_values = actual.to_numpy(dtype=float)
    forecast_values = forecast.to_numpy(dtype=float)
    if np.isnan(actual_values).any() or np.isnan(forecast_values).any():
        raise ValueError("actual and forecast must not contain missing values.")
    return actual_values, forecast_values


def rmse(actual: pd.Series, forecast: pd.Series) -> float:
    """Root mean squared error, in the unit of the series.

    Args:
        actual: Observed values, indexed by month.
        forecast: Point forecast for the same months.

    Returns:
        The RMSE.

    Example:
        >>> months = pd.date_range("2022-01-01", periods=2, freq="MS")
        >>> rmse(pd.Series([1.0, 2.0], months), pd.Series([2.0, 4.0], months))
        1.5811388300841898
    """
    a, f = _validated_value_arrays(actual, forecast)
    return float(np.sqrt(np.mean((a - f) ** 2)))


def mae(actual: pd.Series, forecast: pd.Series) -> float:
    """Mean absolute error, in the unit of the series.

    Args:
        actual: Observed values, indexed by month.
        forecast: Point forecast for the same months.

    Returns:
        The MAE.

    Example:
        >>> months = pd.date_range("2022-01-01", periods=2, freq="MS")
        >>> mae(pd.Series([1.0, 2.0], months), pd.Series([2.0, 4.0], months))
        1.5
    """
    a, f = _validated_value_arrays(actual, forecast)
    return float(np.mean(np.abs(a - f)))


def mape(actual: pd.Series, forecast: pd.Series) -> float:
    """Mean absolute percentage error, in percent of the actual values.

    Args:
        actual: Observed values, indexed by month; none may be zero.
        forecast: Point forecast for the same months.

    Returns:
        The MAPE in percent.

    Raises:
        ValueError: If an actual value is zero, where the percentage error is undefined.

    Example:
        >>> months = pd.date_range("2022-01-01", periods=2, freq="MS")
        >>> mape(pd.Series([10.0, 20.0], months), pd.Series([11.0, 18.0], months))
        10.0
    """
    a, f = _validated_value_arrays(actual, forecast)
    if (a == 0).any():
        raise ValueError("MAPE is undefined when an actual value is zero.")
    return float(np.mean(np.abs((a - f) / a)) * 100)


def smape(actual: pd.Series, forecast: pd.Series) -> float:
    """Symmetric mean absolute percentage error, in percent (between 0 and 200).

    Each error is divided by the mean of the absolute actual and forecast value. Unlike the MAPE,
    over- and under-forecasts of the same size are penalised almost equally.

    Args:
        actual: Observed values, indexed by month.
        forecast: Point forecast for the same months.

    Returns:
        The sMAPE in percent. Months in which both values are zero count as a perfect forecast.

    Example:
        >>> months = pd.date_range("2022-01-01", periods=2, freq="MS")
        >>> round(smape(pd.Series([10.0, 20.0], months), pd.Series([11.0, 18.0], months)), 4)
        10.0251
    """
    a, f = _validated_value_arrays(actual, forecast)
    denominator = (np.abs(a) + np.abs(f)) / 2
    errors = np.divide(np.abs(a - f), denominator, out=np.zeros_like(a), where=denominator > 0)
    return float(np.mean(errors) * 100)


def mase(
    actual: pd.Series, forecast: pd.Series, training: pd.Series, season_length: int = 12
) -> float:
    """Mean absolute scaled error, relative to the in-sample seasonal-naive forecast.

    The scale is the MAE of forecasting each training month with the same month one season
    earlier. The BEV share is seasonal (e.g. year-end peaks), so the seasonal-naive forecast is the
    natural reference, as recommended by Hyndman & Athanasopoulos (*Forecasting: Principles and
    Practice*, 3rd ed., section 5.8).

    Args:
        actual: Observed values of the forecast months.
        forecast: Point forecast for the same months.
        training: The training series the model was fitted on.
        season_length: Number of months per season; ``1`` scales by the naive forecast instead.

    Returns:
        The MASE (dimensionless).

    Raises:
        ValueError: If the training series is not longer than one season, or if the seasonal
            differences are all zero.

    Example:
        >>> months = pd.date_range("2022-01-01", periods=2, freq="MS")
        >>> training = pd.Series([1.0, 2.0, 4.0])
        >>> mase(pd.Series([5.0, 6.0], months), pd.Series([6.0, 6.0], months), training, 1)
        0.3333333333333333
    """
    a, f = _validated_value_arrays(actual, forecast)
    history = training.to_numpy(dtype=float)
    if len(history) <= season_length:
        raise ValueError(
            f"MASE needs more than {season_length} training values, got {len(history)}."
        )
    scale = np.mean(np.abs(history[season_length:] - history[:-season_length]))
    if scale == 0:
        raise ValueError("MASE is undefined for a training series without seasonal change.")
    return float(np.mean(np.abs(a - f)) / scale)


def interval_coverage(actual: pd.Series, lower: pd.Series, upper: pd.Series) -> float:
    """Share of actual values that lie inside a prediction interval (bounds included).

    Args:
        actual: Observed values, indexed by month.
        lower: Lower bound of the interval for the same months.
        upper: Upper bound of the interval for the same months.

    Returns:
        The coverage as a fraction between 0 and 1.

    Example:
        >>> months = pd.date_range("2022-01-01", periods=4, freq="MS")
        >>> actual = pd.Series([1.0, 2.0, 3.0, 9.0], months)
        >>> interval_coverage(actual, actual - 1, actual.clip(upper=4) + 1)
        0.75
    """
    a, low = _validated_value_arrays(actual, lower)
    _, high = _validated_value_arrays(actual, upper)
    return float(np.mean((a >= low) & (a <= high)))


def quantile_loss(actual: pd.Series, quantile_forecast: pd.Series, level: float) -> float:
    """Mean pinball loss of one quantile forecast.

    Under-forecasts are weighted with ``level`` and over-forecasts with ``1 - level``. The loss is
    smallest when the forecast is the true ``level`` quantile.

    Args:
        actual: Observed values, indexed by month.
        quantile_forecast: Forecast of the ``level`` quantile for the same months.
        level: The quantile level, between 0 and 1.

    Returns:
        The mean pinball loss, in the unit of the series.

    Example:
        >>> months = pd.date_range("2022-01-01", periods=2, freq="MS")
        >>> quantile_loss(pd.Series([10.0, 10.0], months), pd.Series([8.0, 12.0], months), 0.9)
        1.0
    """
    a, q = _validated_value_arrays(actual, quantile_forecast)
    error = a - q
    return float(np.mean(np.maximum(level * error, (level - 1) * error)))


def mean_quantile_loss(actual: pd.Series, quantiles: pd.DataFrame) -> float:
    """Pinball loss averaged over all quantile levels of a forecast.

    Args:
        actual: Observed values, indexed by month.
        quantiles: One column per quantile level, indexed like ``actual``.

    Returns:
        The mean quantile loss. Twice this value approximates the CRPS.

    Raises:
        ValueError: If ``quantiles`` has no columns.
    """
    if quantiles.columns.empty:
        raise ValueError("The forecast has no quantiles.")
    return float(
        np.mean([quantile_loss(actual, quantiles[level], float(level)) for level in quantiles])
    )


def score_forecast(
    actual: pd.Series,
    forecast: ForecastResult,
    training: pd.Series,
    *,
    season_length: int = 12,
    interval_levels: Sequence[float] = DEFAULT_INTERVAL_LEVELS,
) -> dict[str, float]:
    """Compute every applicable metric for one forecast.

    Probabilistic metrics are only computed for the quantiles the forecast provides, and MAPE is
    skipped when an actual value is zero. Metrics that cannot be computed are left out instead
    of being reported as ``nan``.

    Args:
        actual: Observed values of the forecast months.
        forecast: The forecast to score.
        training: The training series of the forecast (scale of the MASE).
        season_length: Season length used by the MASE.
        interval_levels: Central intervals whose coverage is reported, e.g. ``0.95``.

    Returns:
        Metric name to value, e.g. ``{"rmse": 0.89, "mae": 0.71, ..., "coverage_95": 0.83}``.
    """
    scores = {
        "rmse": rmse(actual, forecast.mean),
        "mae": mae(actual, forecast.mean),
        "smape": smape(actual, forecast.mean),
    }
    if not (actual == 0).any():
        scores["mape"] = mape(actual, forecast.mean)
    if len(training) > season_length:
        scores["mase"] = mase(actual, forecast.mean, training, season_length)
    for level in interval_levels:
        if set(central_interval_quantiles(level)) <= set(forecast.quantile_levels):
            lower, upper = forecast.interval(level)
            scores[f"coverage_{level * 100:g}"] = interval_coverage(actual, lower, upper)
    if forecast.quantile_levels:
        scores["mean_quantile_loss"] = mean_quantile_loss(actual, forecast.quantiles)
    return scores
