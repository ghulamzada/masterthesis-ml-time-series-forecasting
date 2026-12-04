"""Seasonal patterns and correlations of the BEV shares.

* :func:`decompose_series` splits a series into trend, seasonal factors and remainder (the
  multiplicative decomposition used in the thesis).
* :func:`monthly_seasonal_factors` summarises the seasonal factor per calendar month, e.g. "December
  is 15 % above the trend".
* :func:`country_correlations` measures how closely the countries' shares move together (Spearman
  rank correlation, as in the thesis, which is robust to outliers and non-linear trends).
"""

from __future__ import annotations

import pandas as pd
from statsmodels.tsa.seasonal import DecomposeResult, seasonal_decompose

MONTHS_PER_YEAR = 12


def decompose_series(series: pd.Series, *, model: str = "multiplicative") -> DecomposeResult:
    """Split a monthly series into trend, seasonal and residual components.

    Args:
        series: A monthly series covering at least two full years.
        model: ``multiplicative`` (seasonal swings grow with the level, as for the BEV share) or
            ``additive``.

    Returns:
        The statsmodels decomposition (``trend``, ``seasonal``, ``resid``); the trend is
        extrapolated at both ends, so no months are lost.
    """
    return seasonal_decompose(
        series, model=model, period=MONTHS_PER_YEAR, extrapolate_trend="period"
    )


def monthly_seasonal_factors(series: pd.Series) -> pd.Series:
    """Return the multiplicative seasonal factor of each calendar month.

    Args:
        series: A monthly series covering at least two full years.

    Returns:
        Twelve factors indexed by month number (1 = January); 1.10 means 10 % above the trend.
    """
    seasonal = decompose_series(series).seasonal
    return seasonal.groupby(seasonal.index.month).mean().rename_axis("month").rename("factor")


def country_correlations(frame: pd.DataFrame, *, target: str) -> pd.Series:
    """Rank the countries by how closely their share moves with the target country.

    Args:
        frame: Monthly shares, one column per country.
        target: The target country, e.g. ``"Germany"``.

    Returns:
        The Spearman correlation of every other country with the target, highest first.
    """
    correlations = frame.corr(method="spearman")[target].drop(target)
    return correlations.sort_values(ascending=False).rename(f"spearman_correlation_with_{target}")
