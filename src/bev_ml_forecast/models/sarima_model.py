"""SARIMA and SARIMAX models (statsmodels) behind the :class:`Forecaster` interface.

A SARIMAX model is a SARIMA model with exogenous regressors. The thesis used SARIMA(3,2,1)(1,0,0)₁₂
for Germany alone and SARIMAX(4,0,1)(0,0,3)₁₂ with the BEV shares of 20 other European countries as
regressors. Both were fitted with the statsmodels defaults, which :class:`SarimaModel` keeps, so the
thesis results are reproduced exactly.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, Self

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tools.sm_exceptions import ConvergenceWarning, EstimationWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

from bev_ml_forecast.models.model_interface import (
    DEFAULT_QUANTILES,
    ForecastResult,
    future_months,
)

Order = tuple[int, int, int]
SeasonalOrder = tuple[int, int, int, int]


class SarimaModel:
    """A SARIMA model, or a SARIMAX model when fitted with exogenous regressors.

    Prediction intervals come from the model's normal forecast distribution, exactly like
    statsmodels' ``conf_int``.

    Args:
        order: Non-seasonal order ``(p, d, q)``.
        seasonal_order: Seasonal order ``(P, D, Q, s)``.
        name: Name of the model in result tables.
        quantiles: Quantile levels of the forecast.
        maxiter: Maximum number of optimizer iterations (50 is the statsmodels default used in the
            thesis).

    Attributes:
        name: Name of the model in result tables.
        order: Non-seasonal order ``(p, d, q)``.
        seasonal_order: Seasonal order ``(P, D, Q, s)``.
        converged: Whether the optimizer converged in the last :meth:`fit`.
    """

    def __init__(
        self,
        order: Order,
        seasonal_order: SeasonalOrder = (0, 0, 0, 0),
        *,
        name: str = "sarima",
        quantiles: Sequence[float] = DEFAULT_QUANTILES,
        maxiter: int = 50,
    ) -> None:
        """Store the model configuration; the model is estimated in :meth:`fit`."""
        self.name = name
        self.order = order
        self.seasonal_order = seasonal_order
        self.converged = False
        self._quantiles = tuple(sorted(quantiles))
        self._maxiter = maxiter
        self._results: Any = None
        self._exogenous_columns: list[str] | None = None

    def fit(self, y: pd.Series, exogenous: pd.DataFrame | None = None) -> Self:
        """Estimate the model on a monthly training series.

        Args:
            y: Training target with a monthly ``DatetimeIndex`` (frequency ``MS``).
            exogenous: Regressors with the same index as ``y`` (makes the model a SARIMAX).

        Returns:
            The fitted model itself.

        Raises:
            ValueError: If ``exogenous`` does not cover the same months as ``y``.
        """
        if exogenous is not None and not exogenous.index.equals(y.index):
            raise ValueError("exogenous must have the same index as y.")
        model = SARIMAX(
            y, exog=exogenous, order=self.order, seasonal_order=self.seasonal_order, freq="MS"
        )
        # Non-convergence is recorded in `converged`, and starting-value notes on short series are
        # harmless; grid searches over thousands of orders would otherwise print warnings per fit.
        # statsmodels forces these warnings on at import, so they must be silenced here.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", EstimationWarning)
            self._results = model.fit(disp=False, maxiter=self._maxiter)
        self.converged = bool(self._results.mle_retvals.get("converged", False))
        self._exogenous_columns = None if exogenous is None else list(exogenous.columns)
        return self

    def predict(self, horizon: int, future_exogenous: pd.DataFrame | None = None) -> ForecastResult:
        """Forecast the months after the training series.

        Args:
            horizon: Number of months to forecast.
            future_exogenous: Regressor values for the forecast months; required (with the same
                columns) if the model was fitted with ``exogenous``.

        Returns:
            The mean forecast and its normal-distribution quantiles.

        Raises:
            RuntimeError: If the model has not been fitted.
            ValueError: If ``future_exogenous`` is missing, superfluous or does not match the
                fitted regressors and forecast months.
        """
        if self._results is None:
            raise RuntimeError(f"{self.name}: call fit() before predict().")
        months = future_months(pd.DatetimeIndex(self._results.model.data.row_labels), horizon)
        self._check_future_exogenous(future_exogenous, months)
        forecast = self._results.get_forecast(steps=horizon, exog=future_exogenous)
        mean = pd.Series(np.asarray(forecast.predicted_mean), index=months, name=self.name)
        std = np.asarray(forecast.se_mean)
        quantiles = pd.DataFrame(
            {q: mean.to_numpy() + norm.ppf(q) * std for q in self._quantiles}, index=months
        )
        return ForecastResult(self.name, mean, quantiles)

    def _check_future_exogenous(
        self, future_exogenous: pd.DataFrame | None, months: pd.DatetimeIndex
    ) -> None:
        """Check that the forecast regressors match the fitted ones.

        Raises:
            ValueError: If regressors are missing, superfluous, in other columns or for other
                months than the forecast.
        """
        if self._exogenous_columns is None:
            if future_exogenous is not None:
                raise ValueError(f"{self.name} was fitted without exogenous regressors.")
            return
        if future_exogenous is None:
            raise ValueError(f"{self.name} needs future_exogenous for the forecast months.")
        if list(future_exogenous.columns) != self._exogenous_columns:
            raise ValueError("future_exogenous must have the same columns as the fit's exogenous.")
        if not future_exogenous.index.equals(months):
            raise ValueError(f"future_exogenous must cover the forecast months {months[0]:%Y-%m}+.")
