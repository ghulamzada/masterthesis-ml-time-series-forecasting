"""Models of the statsforecast library: an adapter plus automatic ARIMA, ETS and Theta models.

statsforecast models return prediction intervals as ``lo-<level>`` and ``hi-<level>`` arrays. The
adapter :class:`StatsForecastModel` converts them into the quantiles of a :class:`ForecastResult`.
Its intervals are based on the normal distribution, so the median equals the mean.

The automatic models select their own configuration on the training data, which makes them a fast,
independent cross-check of the thesis' grid-searched SARIMA:

* **AutoARIMA** picks the SARIMA orders by information criterion (AICc);
* **AutoETS** picks an exponential-smoothing model (error, trend and seasonality types);
* **AutoTheta** picks a Theta model, a strong benchmark in forecasting competitions.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Self

import numpy as np
import pandas as pd

from bev_ml_forecast.models.model_interface import (
    DEFAULT_QUANTILES,
    ForecastResult,
    future_months,
)


def _interval_level_for_quantile(quantile: float) -> int:
    """Return the central-interval level (in percent) whose bound is ``quantile``.

    Args:
        quantile: A quantile level other than 0.5, e.g. ``0.1`` or ``0.9``.

    Returns:
        The interval level in percent, e.g. ``80`` for the quantiles 0.1 and 0.9.

    Raises:
        ValueError: If the level is not a whole percentage, which statsforecast cannot compute.

    Example:
        >>> _interval_level_for_quantile(0.025), _interval_level_for_quantile(0.9)
        (95, 80)
    """
    level = abs(1 - 2 * quantile) * 100
    if not np.isclose(level, round(level)):
        raise ValueError(f"Quantile {quantile} is not the bound of a whole-percent interval.")
    return round(level)


class StatsForecastModel:
    """A statsforecast model behind the :class:`Forecaster` interface.

    Args:
        name: Name of the model in result tables.
        make_model: Creates a fresh, unfitted statsforecast model, e.g.
            ``lambda: SeasonalNaive(season_length=12)``. A factory (instead of an instance)
            keeps the adapter free of state from earlier fits.
        quantiles: Quantile levels of the forecast; every level except 0.5 must bound a central
            interval with a whole-percent coverage.
        supports_exogenous: Whether the model accepts regressors (e.g. AutoARIMA).

    Attributes:
        name: Name of the model in result tables.
    """

    def __init__(
        self,
        name: str,
        make_model: Callable[[], Any],
        *,
        quantiles: Sequence[float] = DEFAULT_QUANTILES,
        supports_exogenous: bool = False,
    ) -> None:
        """Store the configuration; the model itself is created in :meth:`fit`."""
        self.name = name
        self._make_model = make_model
        self._quantiles = tuple(sorted(quantiles))
        self._levels = sorted(
            {_interval_level_for_quantile(q) for q in self._quantiles if q != 0.5}
        )
        self._supports_exogenous = supports_exogenous
        self._model: Any = None
        self._history: pd.DatetimeIndex | None = None

    def fit(self, y: pd.Series, exogenous: pd.DataFrame | None = None) -> Self:
        """Fit a fresh statsforecast model to the training series.

        Args:
            y: Training target with a monthly ``DatetimeIndex``.
            exogenous: Regressors with the same index as ``y`` (only if supported).

        Returns:
            The fitted adapter itself.

        Raises:
            ValueError: If ``exogenous`` is given but the model does not support regressors.
        """
        if exogenous is not None and not self._supports_exogenous:
            raise ValueError(f"{self.name} does not support exogenous regressors.")
        x = None if exogenous is None else exogenous.to_numpy(dtype=float)
        self._model = self._make_model().fit(y=y.to_numpy(dtype=float), X=x)
        self._history = pd.DatetimeIndex(y.index)
        return self

    def predict(self, horizon: int, future_exogenous: pd.DataFrame | None = None) -> ForecastResult:
        """Forecast the months after the training series.

        Args:
            horizon: Number of months to forecast.
            future_exogenous: Regressors for the forecast months (only if fitted with them).

        Returns:
            The mean forecast and the configured quantiles.

        Raises:
            RuntimeError: If the model has not been fitted.
        """
        if self._model is None or self._history is None:
            raise RuntimeError(f"{self.name}: call fit() before predict().")
        x = None if future_exogenous is None else future_exogenous.to_numpy(dtype=float)
        raw = self._model.predict(h=horizon, X=x, level=self._levels or None)
        months = future_months(self._history, horizon)
        # Some models (e.g. AutoARIMA) return pandas objects with their own 0..h-1 index; plain
        # arrays keep pandas from aligning them with the month index (which would give NaN).
        values = {key: np.asarray(array, dtype=float) for key, array in raw.items()}
        mean = pd.Series(values["mean"], index=months, name=self.name)
        columns = {}
        for q in self._quantiles:
            if q == 0.5:
                columns[q] = values["mean"]
            else:
                side = "lo" if q < 0.5 else "hi"
                columns[q] = values[f"{side}-{_interval_level_for_quantile(q)}"]
        return ForecastResult(self.name, mean, pd.DataFrame(columns, index=months))


MONTHS_PER_YEAR = 12


def auto_arima_model(
    season_length: int = MONTHS_PER_YEAR, quantiles: Sequence[float] = DEFAULT_QUANTILES
) -> StatsForecastModel:
    """Create an AutoARIMA model that selects its SARIMA orders on the training data.

    Args:
        season_length: Number of months per season.
        quantiles: Quantile levels of the forecast.

    Returns:
        An unfitted forecaster named ``"auto_arima"``; it accepts exogenous regressors.
    """
    # statsforecast is imported lazily: importing it compiles numba code, which takes seconds.
    from statsforecast.models import AutoARIMA

    return StatsForecastModel(
        "auto_arima",
        lambda: AutoARIMA(season_length=season_length),
        quantiles=quantiles,
        supports_exogenous=True,
    )


def auto_ets_model(
    season_length: int = MONTHS_PER_YEAR, quantiles: Sequence[float] = DEFAULT_QUANTILES
) -> StatsForecastModel:
    """Create an AutoETS model that selects its exponential-smoothing type on the training data.

    Args:
        season_length: Number of months per season.
        quantiles: Quantile levels of the forecast.

    Returns:
        An unfitted forecaster named ``"auto_ets"``.
    """
    from statsforecast.models import AutoETS

    return StatsForecastModel(
        "auto_ets", lambda: AutoETS(season_length=season_length), quantiles=quantiles
    )


def auto_theta_model(
    season_length: int = MONTHS_PER_YEAR, quantiles: Sequence[float] = DEFAULT_QUANTILES
) -> StatsForecastModel:
    """Create an AutoTheta model that selects its Theta variant on the training data.

    Args:
        season_length: Number of months per season.
        quantiles: Quantile levels of the forecast.

    Returns:
        An unfitted forecaster named ``"auto_theta"``.
    """
    from statsforecast.models import AutoTheta

    return StatsForecastModel(
        "auto_theta", lambda: AutoTheta(season_length=season_length), quantiles=quantiles
    )
