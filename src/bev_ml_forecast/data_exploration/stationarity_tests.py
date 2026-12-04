"""Stationarity tests: does a series have a stable mean and variance, or a trend?

SARIMA models need a stationary series after differencing, so the tests guide the order ``d``.
The two tests complement each other because their null hypotheses are opposite:

* **ADF** (augmented Dickey-Fuller): null hypothesis "the series has a unit root" (is not
  stationary). A small p-value (< 0.05) indicates stationarity.
* **KPSS**: null hypothesis "the series is stationary". A small p-value indicates a trend or unit
  root.

The thesis used ADF only; reporting both avoids over-reading one test on short series.
"""

from __future__ import annotations

import warnings

import pandas as pd
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss

SIGNIFICANCE_LEVEL = 0.05


def check_stationarity(series: pd.Series, *, differences: int = 0) -> dict[str, float | bool]:
    """Run the ADF and KPSS tests on a series, optionally after differencing it.

    Args:
        series: A monthly series without missing values.
        differences: How often to difference the series first (e.g. 1 for month-to-month changes).

    Returns:
        The p-values of both tests and whether both agree that the series is stationary.
    """
    values = series
    for _ in range(differences):
        values = values.diff()
    values = values.dropna()
    adf_p_value = float(adfuller(values, autolag="AIC", result_object=True).pvalue)
    # KPSS reports p-values only between 0.01 and 0.1 and warns when it caps them; the capped
    # value is still correct for the decision at 5 %.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        kpss_p_value = float(kpss(values, regression="c", nlags="auto", result_object=True).pvalue)
    return {
        "adf_p_value": adf_p_value,
        "kpss_p_value": kpss_p_value,
        "stationary": adf_p_value < SIGNIFICANCE_LEVEL and kpss_p_value >= SIGNIFICANCE_LEVEL,
    }


def stationarity_table(frame: pd.DataFrame, *, max_differences: int = 2) -> pd.DataFrame:
    """Test every column of a frame for stationarity at 0, 1, ... differences.

    Args:
        frame: Monthly series, one per column (e.g. countries).
        max_differences: Largest number of differences to test.

    Returns:
        One row per column and number of differences, with both p-values and the verdict.
    """
    rows = [
        {"series": column, "differences": d, **check_stationarity(frame[column], differences=d)}
        for column in frame
        for d in range(max_differences + 1)
    ]
    return pd.DataFrame(rows).set_index(["series", "differences"])
