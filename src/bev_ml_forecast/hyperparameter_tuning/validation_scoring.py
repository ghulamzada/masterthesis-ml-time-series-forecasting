"""The score of one hyperparameter candidate on validation folds.

All search methods (grid search, Optuna) use this one function, so their scores are comparable.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import pandas as pd

from bev_ml_forecast.evaluation.time_series_cross_validation import (
    BacktestFold,
    FutureExogenous,
    make_rolling_origin_folds,
    run_backtest,
)
from bev_ml_forecast.models.model_interface import Forecaster


def make_validation_folds(
    n_train: int, *, horizon: int = 6, n_folds: int = 3, step: int = 3
) -> list[BacktestFold]:
    """Create rolling-origin folds that lie entirely inside the training period.

    The last fold ends exactly at the end of the training period, the earlier ones ``step``
    months before each other, so the folds cover the most recent dynamics without touching the
    test set.

    Args:
        n_train: Number of training months (everything before the test period).
        horizon: Forecast horizon of each fold.
        n_folds: Number of folds.
        step: Months between two fold origins.

    Returns:
        The validation folds, from the earliest to the latest origin.

    Raises:
        ValueError: If the training period is too short for the folds.

    Example:
        >>> [f.train_end for f in make_validation_folds(63, n_folds=3, step=3)]
        [51, 54, 57]
    """
    min_train_size = n_train - horizon - (n_folds - 1) * step
    if min_train_size < 1:
        raise ValueError(f"{n_train} training months are too few for {n_folds} folds.")
    return make_rolling_origin_folds(
        n_train, horizon=horizon, min_train_size=min_train_size, step=step
    )


def score_on_validation_folds(
    make_forecaster: Callable[[], Forecaster],
    y: pd.Series,
    folds: Sequence[BacktestFold],
    *,
    metric: str = "rmse",
    exogenous: pd.DataFrame | None = None,
    future_exogenous: FutureExogenous = "none",
) -> float:
    """Average a metric over the validation folds for one candidate model.

    Args:
        make_forecaster: Creates the candidate model.
        y: The training series (the test period must not be included).
        folds: Validation folds within ``y``.
        metric: Name of the metric to average (see :func:`score_forecast`).
        exogenous: Exogenous series with the same index as ``y``.
        future_exogenous: How the folds get the exogenous values of their test months.

    Returns:
        The mean of the metric over the folds; lower is better.
    """
    result = run_backtest(
        make_forecaster, y, folds, exogenous=exogenous, future_exogenous=future_exogenous
    )
    return float(result.fold_scores[metric].mean())
