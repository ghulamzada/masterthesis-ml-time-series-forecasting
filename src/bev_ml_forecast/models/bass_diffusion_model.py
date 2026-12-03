"""Bass diffusion model: the BEV share as an S-shaped adoption curve towards a saturation level.

The Bass model (Bass, 1969) describes how a new product spreads: a few *innovators* adopt it on
their own (coefficient ``p``), and *imitators* follow those who already adopted (coefficient
``q``). The adopted fraction over time is

    F(t) = (1 - exp(-(p + q) t)) / (1 + (q / p) exp(-(p + q) t)),

and the BEV share is modelled as ``s(t) = m · F(t)``, where ``m`` is the long-run saturation share
in percent. Monthly seasonality (e.g. year-end peaks) can be added as twelve multiplicative factors.

Unlike SARIMA or DeepAR, the model has an explicit long-run shape, so it also serves as a
"saturation" scenario beyond the six-month forecast horizon. Prediction intervals come from a
residual bootstrap: the model is refitted on resampled data, and each refit forecasts with a
resampled error added.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Self

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from bev_ml_forecast.models.model_interface import (
    DEFAULT_QUANTILES,
    ForecastResult,
    future_months,
)

MONTHS_PER_YEAR = 12


def bass_adoption_curve(t: np.ndarray, p: float, q: float) -> np.ndarray:
    """Return the Bass model's cumulative adoption fraction ``F(t)`` (between 0 and 1).

    Args:
        t: Time in months since the start of the diffusion.
        p: Coefficient of innovation (adoption independent of others).
        q: Coefficient of imitation (adoption driven by earlier adopters).

    Returns:
        The adopted fraction at each time.

    Example:
        >>> bass_adoption_curve(np.array([0.0, 1e6]), p=0.01, q=0.1).round(6)
        array([0., 1.])
    """
    decay = np.exp(-(p + q) * t)
    return (1 - decay) / (1 + (q / p) * decay)


class BassDiffusionModel:
    """Bass diffusion curve with optional monthly seasonality, fitted by least squares.

    Args:
        seasonal: Multiply the curve by twelve monthly factors (their mean is fixed at 1).
        name: Name of the model in result tables.
        quantiles: Quantile levels of the forecast.
        n_bootstrap: Number of bootstrap refits for the prediction intervals.
        seed: Seed of the bootstrap.
        max_share: Upper bound of the saturation share ``m`` in percent.

    Attributes:
        name: Name of the model in result tables.
        saturation_share: Fitted long-run share ``m`` in percent (after :meth:`fit`).
        innovation: Fitted coefficient of innovation ``p``.
        imitation: Fitted coefficient of imitation ``q``.
    """

    def __init__(
        self,
        *,
        seasonal: bool = True,
        name: str = "bass_diffusion",
        quantiles: Sequence[float] = DEFAULT_QUANTILES,
        n_bootstrap: int = 200,
        seed: int = 7,
        max_share: float = 100.0,
    ) -> None:
        """Store the configuration; the curve is fitted in :meth:`fit`."""
        self.name = name
        self.saturation_share = float("nan")
        self.innovation = float("nan")
        self.imitation = float("nan")
        self._seasonal = seasonal
        self._quantiles = tuple(sorted(quantiles))
        self._n_bootstrap = n_bootstrap
        self._seed = seed
        self._max_share = max_share
        self._params: np.ndarray | None = None
        self._bootstrap_params: list[np.ndarray] = []
        self._residuals = np.empty(0)
        self._history: pd.DatetimeIndex | None = None

    def fit(self, y: pd.Series, exogenous: pd.DataFrame | None = None) -> Self:
        """Fit the curve (and the seasonal factors) to the training series.

        Args:
            y: Training shares in percent, with a monthly ``DatetimeIndex``.
            exogenous: Not supported; must be ``None``.

        Returns:
            The fitted model itself.

        Raises:
            ValueError: If ``exogenous`` is given or the series is too short for the seasonal
                factors.
        """
        if exogenous is not None:
            raise ValueError(f"{self.name} does not support exogenous regressors.")
        if self._seasonal and len(y) < 2 * MONTHS_PER_YEAR:
            raise ValueError("Seasonal factors need at least 24 months of training data.")
        self._history = pd.DatetimeIndex(y.index)
        t = np.arange(len(y), dtype=float)
        months = self._history.month.to_numpy() - 1
        values = y.to_numpy(dtype=float)
        self._params = self._fit_params(t, months, values)
        fitted = self._evaluate(self._params, t, months)
        self._residuals = values - fitted
        self.saturation_share, self.innovation, self.imitation = (
            float(v) for v in self._params[:3]
        )
        # Residual bootstrap: refit on "fitted curve + resampled residuals" to capture how much the
        # parameters could vary with different noise.
        rng = np.random.default_rng(self._seed)
        self._bootstrap_params = [
            self._fit_params(t, months, fitted + rng.choice(self._residuals, size=len(values)))
            for _ in range(self._n_bootstrap)
        ]
        return self

    def predict(self, horizon: int, future_exogenous: pd.DataFrame | None = None) -> ForecastResult:
        """Extrapolate the curve and derive quantiles from the bootstrap refits.

        Args:
            horizon: Number of months to forecast.
            future_exogenous: Not supported; must be ``None``.

        Returns:
            The fitted curve's forecast and bootstrap quantiles.

        Raises:
            RuntimeError: If the model has not been fitted.
            ValueError: If ``future_exogenous`` is given.
        """
        if self._params is None or self._history is None:
            raise RuntimeError(f"{self.name}: call fit() before predict().")
        if future_exogenous is not None:
            raise ValueError(f"{self.name} does not support exogenous regressors.")
        months_ahead = future_months(self._history, horizon)
        t = np.arange(len(self._history), len(self._history) + horizon, dtype=float)
        calendar = months_ahead.month.to_numpy() - 1
        mean = pd.Series(
            self._evaluate(self._params, t, calendar), index=months_ahead, name=self.name
        )
        # Each bootstrap path combines parameter uncertainty (refit) and noise (one resampled
        # residual per month).
        rng = np.random.default_rng(self._seed + 1)
        paths = np.array(
            [
                self._evaluate(params, t, calendar) + rng.choice(self._residuals, size=horizon)
                for params in self._bootstrap_params
            ]
        )
        quantiles = pd.DataFrame(
            {q: np.quantile(paths, q, axis=0) for q in self._quantiles}, index=months_ahead
        )
        return ForecastResult(self.name, mean, quantiles)

    def _evaluate(self, params: np.ndarray, t: np.ndarray, months: np.ndarray) -> np.ndarray:
        """Compute the model's shares for given parameters, times and calendar months (0-11)."""
        share = params[0] * bass_adoption_curve(t, params[1], params[2])
        if not self._seasonal:
            return share
        # Eleven free factors; the twelfth makes their mean exactly 1, so the seasonality only
        # redistributes the share within a year and the curve keeps its meaning.
        factors = np.append(params[3:], MONTHS_PER_YEAR - params[3:].sum())
        return share * factors[months]

    def _fit_params(self, t: np.ndarray, months: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Estimate the parameters by bounded least squares.

        Returns:
            ``[m, p, q]`` followed by the eleven free seasonal factors if seasonal.
        """
        # Start from a saturation level well above today's share and typical Bass coefficients.
        start = [min(self._max_share, max(2 * values.max(), 1.0)), 0.001, 0.05]
        lower, upper = [1e-6, 1e-6, 1e-6], [self._max_share, 1.0, 1.0]
        if self._seasonal:
            start += [1.0] * (MONTHS_PER_YEAR - 1)
            lower += [0.2] * (MONTHS_PER_YEAR - 1)
            upper += [3.0] * (MONTHS_PER_YEAR - 1)
        result = least_squares(
            lambda params: self._evaluate(params, t, months) - values,
            x0=start,
            bounds=(lower, upper),
        )
        return np.asarray(result.x)
