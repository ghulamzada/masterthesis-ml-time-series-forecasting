"""The common interface of all forecasting models and their forecast result.

Every model (baselines, SARIMA(X), DeepAR, ...) implements :class:`Forecaster` and returns a
:class:`ForecastResult`. The backtest engine and the metrics only depend on these two types, so all
models are evaluated in exactly the same way.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Self

import numpy as np
import pandas as pd

# Quantiles of the 50 %, 80 % and 95 % central prediction intervals plus the median.
DEFAULT_QUANTILES: tuple[float, ...] = (0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975)


def future_months(history: pd.DatetimeIndex, horizon: int) -> pd.DatetimeIndex:
    """Return the ``horizon`` months that follow the last month of a monthly index.

    Args:
        history: Monthly index of the training data.
        horizon: Number of months to forecast.

    Returns:
        The forecast months as a ``DatetimeIndex`` with frequency ``MS``.

    Raises:
        ValueError: If ``history`` is empty or ``horizon`` is not positive.

    Example:
        >>> future_months(pd.date_range("2022-01-01", "2022-03-01", freq="MS"), 2)
        DatetimeIndex(['2022-04-01', '2022-05-01'], dtype='datetime64[ns]', name='month',
                      freq='MS')
    """
    if history.empty:
        raise ValueError("history must contain at least one month.")
    if horizon < 1:
        raise ValueError(f"horizon must be positive, got {horizon}.")
    start = history[-1] + pd.offsets.MonthBegin(1)
    return pd.date_range(start, periods=horizon, freq="MS", name="month")


def central_interval_quantiles(level: float) -> tuple[float, float]:
    """Return the lower and upper quantile of a central prediction interval.

    Args:
        level: Coverage of the interval as a fraction, e.g. ``0.8`` for the 80 % interval.

    Returns:
        The lower and the upper quantile, rounded to avoid floating-point noise.

    Raises:
        ValueError: If ``level`` is not strictly between 0 and 1.

    Example:
        >>> central_interval_quantiles(0.8)
        (0.1, 0.9)
    """
    if not 0 < level < 1:
        raise ValueError(f"level must be between 0 and 1, got {level}.")
    tail = (1 - level) / 2
    return round(tail, 10), round(1 - tail, 10)


@dataclass(frozen=True)
class ForecastResult:
    """A probabilistic forecast: a point forecast plus quantiles for every forecast month.

    Attributes:
        model_name: Name of the model that produced the forecast.
        mean: Point forecast (the mean, or the median for sample-based models), indexed by month.
        quantiles: One column per quantile level (floats in ``(0, 1)``, ascending), with the same
            index as ``mean``. Has no columns if a model gives point forecasts only.
    """

    model_name: str
    mean: pd.Series
    quantiles: pd.DataFrame

    def __post_init__(self) -> None:
        """Check that the point forecast and the quantiles fit together.

        Raises:
            ValueError: If the index of ``quantiles`` differs from that of ``mean``, the quantile
                levels are not ascending in ``(0, 1)``, or the quantiles cross.
        """
        if not self.quantiles.index.equals(self.mean.index):
            raise ValueError("quantiles and mean must have the same index.")
        levels = np.asarray(self.quantiles.columns, dtype=float)
        if ((levels <= 0) | (levels >= 1)).any() or (np.diff(levels) <= 0).any():
            raise ValueError(f"Quantile levels must be ascending and in (0, 1): {levels}.")
        # A small tolerance accepts rounding noise from models that compute quantiles separately.
        if (self.quantiles.diff(axis=1).iloc[:, 1:] < -1e-9).to_numpy().any():
            raise ValueError("Quantiles must not decrease with the quantile level.")

    @property
    def horizon(self) -> int:
        """Number of forecast months."""
        return len(self.mean)

    @property
    def quantile_levels(self) -> tuple[float, ...]:
        """The available quantile levels, in ascending order."""
        return tuple(float(level) for level in self.quantiles.columns)

    def interval(self, level: float) -> tuple[pd.Series, pd.Series]:
        """Return the lower and upper bound of a central prediction interval.

        Args:
            level: Coverage of the interval as a fraction, e.g. ``0.95``.

        Returns:
            The lower and the upper bound, indexed by month.

        Raises:
            KeyError: If the forecast lacks one of the two quantiles of this interval.
        """
        lower, upper = central_interval_quantiles(level)
        missing = [q for q in (lower, upper) if q not in self.quantile_levels]
        if missing:
            raise KeyError(
                f"{self.model_name}: no quantile(s) {missing} for a {level:.0%} interval."
            )
        return self.quantiles[lower], self.quantiles[upper]

    def clip(self, lower: float = 0.0, upper: float = 100.0) -> ForecastResult:
        """Limit the forecast to a valid range, e.g. a share between 0 and 100 %.

        Symmetric intervals of statistical models can reach below 0 % for small shares. Clipping
        keeps every value a valid share without changing the order of the quantiles.

        Args:
            lower: Smallest valid value.
            upper: Largest valid value.

        Returns:
            A new forecast with all values inside ``[lower, upper]``.
        """
        return ForecastResult(
            self.model_name, self.mean.clip(lower, upper), self.quantiles.clip(lower, upper)
        )


class Forecaster(Protocol):
    """A univariate forecasting model with optional exogenous regressors.

    A forecaster is fitted once on a training series and then predicts the months right after
    it. The backtest engine creates a new instance for every fold, so implementations may keep
    state from ``fit`` for ``predict``.

    Attributes:
        name: Short, unique name used in result tables, e.g. ``"seasonal_naive"``.
    """

    name: str

    def fit(self, y: pd.Series, exogenous: pd.DataFrame | None = None) -> Self:
        """Fit the model to a monthly training series.

        Args:
            y: Training target with a gap-free monthly ``DatetimeIndex``.
            exogenous: Optional regressors with the same index as ``y``.

        Returns:
            The fitted model itself.
        """
        ...

    def predict(self, horizon: int, future_exogenous: pd.DataFrame | None = None) -> ForecastResult:
        """Forecast the ``horizon`` months after the end of the training series.

        Args:
            horizon: Number of months to forecast.
            future_exogenous: Values of the regressors for the forecast months, if the model was
                fitted with ``exogenous``.

        Returns:
            The forecast for the next ``horizon`` months.
        """
        ...
