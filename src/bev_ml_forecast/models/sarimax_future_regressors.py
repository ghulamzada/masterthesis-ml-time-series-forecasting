"""Future values of exogenous regressors, which a SARIMAX model needs to forecast.

A SARIMAX forecast for Germany needs the other countries' BEV shares for the forecast months, but
those are unknown at forecast time. The thesis evaluated its test set with the *actual* future
values (an oracle that is not available in practice) and built the final forecast with a seasonal
heuristic, ported here as :func:`estimate_future_regressors_from_last_year`.
"""

from __future__ import annotations

import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose

from bev_ml_forecast.models.model_interface import future_months

MONTHS_PER_YEAR = 12


def estimate_future_regressors_from_last_year(
    target: pd.Series, exogenous: pd.DataFrame, horizon: int
) -> pd.DataFrame:
    """Estimate future regressor values with the thesis' seasonal heuristic.

    For each forecast month, every regressor takes its value from the same month one year
    earlier, multiplied by the target's multiplicative seasonal factor of that month. The factors
    come from a classical multiplicative decomposition of the target over its whole history.

    This is how the thesis built the regressors of its final SARIMAX forecast. It is ad hoc: it
    assumes no growth over the year, and scales other countries by Germany's seasonality.

    Args:
        target: The target series (Germany), indexed by month; at least two full years.
        exogenous: The regressors, with the same index as ``target``.
        horizon: Number of forecast months; at most 12, so that last year's values exist.

    Returns:
        The estimated regressors for the ``horizon`` months after the target's last month.

    Raises:
        ValueError: If ``horizon`` is not between 1 and 12, the indexes differ, or the history
            is shorter than two years.
    """
    if not 1 <= horizon <= MONTHS_PER_YEAR:
        raise ValueError(f"horizon must be between 1 and {MONTHS_PER_YEAR}, got {horizon}.")
    if not exogenous.index.equals(target.index):
        raise ValueError("exogenous must have the same index as target.")
    if len(target) < 2 * MONTHS_PER_YEAR:
        raise ValueError("The seasonal decomposition needs at least 24 months of history.")
    seasonal = seasonal_decompose(
        target, model="multiplicative", extrapolate_trend="period"
    ).seasonal
    # The forecast months repeat the calendar months that lie exactly one year earlier.
    last_year = slice(-MONTHS_PER_YEAR, -MONTHS_PER_YEAR + horizon or None)
    factors = seasonal.iloc[last_year].to_numpy()
    estimate = exogenous.iloc[last_year].mul(factors, axis=0)
    estimate.index = future_months(pd.DatetimeIndex(target.index), horizon)
    return estimate
