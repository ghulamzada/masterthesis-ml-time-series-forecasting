"""A combination (ensemble) of several models, which is usually more robust than any single one.

Forecast combinations are one of the most reliable findings in forecasting research: when no
model is best in every period (as here, where 2023-24 favoured flat models and 2025-26 trending
ones), the median or mean of several reasonable models avoids the worst errors of each.

Every member is fitted on the same data. The point forecast is the median (or mean) of the members'
point forecasts; each quantile is the mean of the members' quantiles of the same level ("quantile
averaging"), which keeps the intervals ordered and roughly as wide as the members'.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal, Self

import numpy as np
import pandas as pd

from bev_ml_forecast.models.model_interface import Forecaster, ForecastResult

Combination = Literal["median", "mean"]


class EnsembleModel:
    """Combine the forecasts of several models.

    Args:
        make_members: One function per member that creates the unfitted member model.
        combination: ``median`` (robust to one bad member) or ``mean`` of the point forecasts.
        name: Name of the ensemble in result tables.

    Attributes:
        name: Name of the ensemble in result tables.
    """

    def __init__(
        self,
        make_members: Sequence[Callable[[], Forecaster]],
        *,
        combination: Combination = "median",
        name: str = "ensemble",
    ) -> None:
        """Store the member factories; the members are created in :meth:`fit`.

        Raises:
            ValueError: If fewer than two members are given or ``combination`` is unknown.
        """
        if len(make_members) < 2:
            raise ValueError("An ensemble needs at least two members.")
        if combination not in ("median", "mean"):
            raise ValueError(f"Unknown combination {combination!r}; use 'median' or 'mean'.")
        self.name = name
        self._make_members = tuple(make_members)
        self._combination = combination
        self._members: list[Forecaster] = []

    def fit(self, y: pd.Series, exogenous: pd.DataFrame | None = None) -> Self:
        """Fit fresh members on the training series.

        Args:
            y: Training target with a monthly ``DatetimeIndex``.
            exogenous: Not supported; members that need regressors build them themselves (e.g.
                policy-event models).

        Returns:
            The fitted ensemble itself.

        Raises:
            ValueError: If ``exogenous`` is given.
        """
        if exogenous is not None:
            raise ValueError(f"{self.name} does not support exogenous regressors.")
        self._members = [make().fit(y) for make in self._make_members]
        return self

    def predict(self, horizon: int, future_exogenous: pd.DataFrame | None = None) -> ForecastResult:
        """Combine the members' forecasts.

        Args:
            horizon: Number of months to forecast.
            future_exogenous: Not supported; must be ``None``.

        Returns:
            The combined point forecast and the averaged quantiles of the levels that all members
            provide.

        Raises:
            RuntimeError: If the ensemble has not been fitted.
            ValueError: If ``future_exogenous`` is given.
        """
        if not self._members:
            raise RuntimeError(f"{self.name}: call fit() before predict().")
        if future_exogenous is not None:
            raise ValueError(f"{self.name} does not support exogenous regressors.")
        forecasts = [member.predict(horizon) for member in self._members]
        points = np.vstack([f.mean.to_numpy() for f in forecasts])
        combined = (
            np.median(points, axis=0) if self._combination == "median" else points.mean(axis=0)
        )
        months = forecasts[0].mean.index
        # Only quantile levels that every member provides can be averaged.
        levels = sorted(set.intersection(*(set(f.quantile_levels) for f in forecasts)))
        quantiles = pd.DataFrame(
            {q: np.mean([f.quantiles[q].to_numpy() for f in forecasts], axis=0) for q in levels},
            index=months,
        )
        return ForecastResult(
            self.name, pd.Series(combined, index=months, name=self.name), quantiles
        )
