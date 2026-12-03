"""Simple reference forecasts that every other model has to beat.

* **naive**: the last observed value, repeated.
* **seasonal naive**: the value of the same month one year earlier.
* **drift**: the last value plus the average monthly change of the training series.

A model that cannot beat these baselines adds no value, however complex it is. The seasonal-naive
forecast is also the scale of the MASE metric.
"""

from __future__ import annotations

from collections.abc import Sequence

from bev_ml_forecast.models.model_interface import DEFAULT_QUANTILES
from bev_ml_forecast.models.statsforecast_models import StatsForecastModel

MONTHS_PER_YEAR = 12


def naive_model(quantiles: Sequence[float] = DEFAULT_QUANTILES) -> StatsForecastModel:
    """Create the naive baseline: every forecast month equals the last observed month.

    Args:
        quantiles: Quantile levels of the forecast.

    Returns:
        An unfitted naive forecaster named ``"naive"``.
    """
    # statsforecast is imported lazily: importing it compiles numba code, which takes seconds.
    from statsforecast.models import Naive

    return StatsForecastModel("naive", Naive, quantiles=quantiles)


def seasonal_naive_model(
    season_length: int = MONTHS_PER_YEAR, quantiles: Sequence[float] = DEFAULT_QUANTILES
) -> StatsForecastModel:
    """Create the seasonal-naive baseline: each month equals the same month one season earlier.

    Args:
        season_length: Number of months per season.
        quantiles: Quantile levels of the forecast.

    Returns:
        An unfitted seasonal-naive forecaster named ``"seasonal_naive"``.
    """
    from statsforecast.models import SeasonalNaive

    return StatsForecastModel(
        "seasonal_naive", lambda: SeasonalNaive(season_length=season_length), quantiles=quantiles
    )


def drift_model(quantiles: Sequence[float] = DEFAULT_QUANTILES) -> StatsForecastModel:
    """Create the drift baseline: a straight line from the first through the last observation.

    Args:
        quantiles: Quantile levels of the forecast.

    Returns:
        An unfitted drift forecaster named ``"drift"``.
    """
    from statsforecast.models import RandomWalkWithDrift

    return StatsForecastModel("drift", RandomWalkWithDrift, quantiles=quantiles)


def all_baseline_models(season_length: int = MONTHS_PER_YEAR) -> list[StatsForecastModel]:
    """Create all three baselines with the default quantiles.

    Args:
        season_length: Number of months per season for the seasonal-naive baseline.

    Returns:
        Unfitted naive, seasonal-naive and drift forecasters, in this order.
    """
    return [naive_model(), seasonal_naive_model(season_length), drift_model()]
