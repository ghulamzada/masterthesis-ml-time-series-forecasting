"""Stepwise SARIMA order search by information criterion (pmdarima's ``auto_arima``).

``auto_arima`` does not score forecasts; it fits a sequence of candidate models on the training
data and keeps the one with the lowest information criterion (AIC by default), which balances fit
against the number of parameters. It is fast, and it never looks at the test set. The thesis used
it with the settings in :data:`THESIS_AUTO_ARIMA_SETTINGS`; its ``exogenous=`` argument is called
``X=`` in current pmdarima versions.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import pandas as pd

from bev_ml_forecast.hyperparameter_tuning.search_spaces import Candidate

MONTHS_PER_YEAR = 12

# The thesis' settings (notebooks 01 and 03): wide order limits, AIC, 20 % out-of-sample check.
THESIS_AUTO_ARIMA_SETTINGS: dict[str, Any] = {
    "seasonal": True,
    "m": MONTHS_PER_YEAR,
    "max_order": 200,
    "max_p": 10,
    "max_q": 10,
    "max_d": 10,
    "max_P": 10,
    "max_Q": 10,
    "max_D": 10,
    "start_p": 0,
    "start_q": 0,
    "start_P": 0,
    "start_Q": 0,
    "maxiter": 100,
    "information_criterion": "aic",
}


@dataclass(frozen=True)
class AutoArimaResult:
    """The orders chosen by ``auto_arima``.

    Attributes:
        candidate: The orders as a candidate (keys ``p, d, q, P, D, Q``), ready for
            :func:`build_sarima_from_candidate`.
        information_criterion: Value of the information criterion of the chosen model.
    """

    candidate: Candidate
    information_criterion: float


def select_orders_with_auto_arima(
    y: pd.Series,
    exogenous: pd.DataFrame | None = None,
    *,
    out_of_sample_fraction: float = 0.2,
    **settings: Any,
) -> AutoArimaResult:
    """Choose SARIMA orders with pmdarima's stepwise ``auto_arima``.

    Args:
        y: The training series; the test period must not be included.
        exogenous: Regressors with the same index as ``y`` (makes it a SARIMAX search).
        out_of_sample_fraction: Share of the series held back by ``auto_arima`` to check the
            chosen model (the thesis used 20 %).
        **settings: Overrides of :data:`THESIS_AUTO_ARIMA_SETTINGS`.

    Returns:
        The chosen orders and their information criterion.
    """
    import pmdarima

    options = THESIS_AUTO_ARIMA_SETTINGS | {
        "out_of_sample_size": int(len(y) * out_of_sample_fraction)
    }
    # pmdarima reports every failed candidate fit as a warning; only the chosen model matters.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = pmdarima.auto_arima(y, X=exogenous, **(options | settings))
    (p, d, q), (seasonal_p, seasonal_d, seasonal_q, _) = model.order, model.seasonal_order
    candidate = {"p": p, "d": d, "q": q, "P": seasonal_p, "D": seasonal_d, "Q": seasonal_q}
    criterion = options.get("information_criterion", "aic")
    return AutoArimaResult(candidate, float(getattr(model, criterion)()))
