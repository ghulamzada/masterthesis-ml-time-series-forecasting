"""Holdout and rolling-origin backtests for any :class:`Forecaster`.

A **rolling-origin backtest** (time-series cross-validation) repeats the thesis' holdout evaluation
at several forecast origins. At each origin, a fresh model is fitted on all months up to the origin
(an expanding window) and forecasts the next ``horizon`` months. Averaging over many origins gives
a far more reliable error estimate than one six-month test set. The thesis' **holdout** split is the
special case with a single origin, six months before the end of the data.

Only data up to the origin is ever passed to ``fit``, so no fold can see its own test months.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import pandas as pd
from joblib import Parallel, delayed

from bev_ml_forecast.evaluation.forecast_metrics import DEFAULT_INTERVAL_LEVELS, score_forecast
from bev_ml_forecast.models.forecaster_protocol import Forecaster, ForecastResult


@dataclass(frozen=True)
class BacktestFold:
    """One forecast origin of a backtest.

    Attributes:
        train_end: Position (exclusive) where the training data ends; the test data follows.
        horizon: Number of test months.
    """

    train_end: int
    horizon: int

    def split(self, y: pd.Series) -> tuple[pd.Series, pd.Series]:
        """Split a series into the training and test part of this fold.

        Args:
            y: The full series.

        Returns:
            The training part (all months before the origin) and the test part.
        """
        return y.iloc[: self.train_end], y.iloc[self.train_end : self.train_end + self.horizon]


def rolling_origin_folds(
    n_observations: int,
    *,
    horizon: int,
    min_train_size: int,
    step: int = 1,
    max_folds: int | None = None,
) -> list[BacktestFold]:
    """Create the folds of an expanding-window backtest.

    The first fold trains on ``min_train_size`` months; each further fold moves the origin by
    ``step`` months. Every fold has a complete test window of ``horizon`` months, so the last
    origin lies ``horizon`` months before the end of the data. With ``max_folds``, only the
    latest folds are kept, as they are the most relevant for today's forecasts.

    Args:
        n_observations: Length of the series.
        horizon: Number of test months per fold.
        min_train_size: Number of training months of the first fold.
        step: Months between two consecutive origins.
        max_folds: Keep at most this many folds (the latest ones).

    Returns:
        The folds, from the earliest to the latest origin.

    Raises:
        ValueError: If an argument is not positive or the series is too short for one fold.

    Example:
        >>> [f.train_end for f in rolling_origin_folds(20, horizon=6, min_train_size=10, step=2)]
        [10, 12, 14]
    """
    if min(horizon, min_train_size, step) < 1 or (max_folds is not None and max_folds < 1):
        raise ValueError("horizon, min_train_size, step and max_folds must be positive.")
    last_train_end = n_observations - horizon
    if last_train_end < min_train_size:
        raise ValueError(
            f"{n_observations} observations are too few for {min_train_size} training and "
            f"{horizon} test months."
        )
    train_ends = range(min_train_size, last_train_end + 1, step)
    folds = [BacktestFold(train_end, horizon) for train_end in train_ends]
    return folds if max_folds is None else folds[-max_folds:]


def holdout_fold(n_observations: int, horizon: int) -> BacktestFold:
    """Create the thesis' holdout split: the last ``horizon`` months are the test set.

    Args:
        n_observations: Length of the series.
        horizon: Number of test months (the thesis used 6).

    Returns:
        The single fold of the holdout evaluation.

    Raises:
        ValueError: If ``horizon`` does not leave at least one training month.

    Example:
        >>> holdout_fold(69, 6)
        BacktestFold(train_end=63, horizon=6)
    """
    if not 0 < horizon < n_observations:
        raise ValueError(f"horizon must be between 1 and {n_observations - 1}, got {horizon}.")
    return BacktestFold(n_observations - horizon, horizon)


@dataclass(frozen=True)
class BacktestResult:
    """Forecasts and scores of one model over all folds of a backtest.

    Attributes:
        model_name: Name of the evaluated model.
        forecasts: One row per fold and forecast month, with the columns ``origin`` (last
            training month), ``month``, ``step`` (1 = first forecast month), ``actual``, ``mean``
            and one column per quantile level.
        fold_scores: One row per fold (indexed by ``origin``) and one column per metric.
    """

    model_name: str
    forecasts: pd.DataFrame
    fold_scores: pd.DataFrame

    @property
    def mean_scores(self) -> pd.Series:
        """Every metric averaged over all folds, named after the model."""
        return self.fold_scores.mean(axis=0).rename(self.model_name)


def _run_fold(
    make_forecaster: Callable[[], Forecaster],
    y: pd.Series,
    fold: BacktestFold,
    season_length: int,
    interval_levels: Sequence[float],
    clip_range: tuple[float, float] | None,
) -> tuple[str, pd.DataFrame, dict[str, float]]:
    """Fit a fresh model on one fold, forecast its test months and score the forecast.

    Args:
        make_forecaster: Creates an unfitted model.
        y: The full series.
        fold: The fold to evaluate.
        season_length: Season length of the MASE.
        interval_levels: Central intervals whose coverage is scored.
        clip_range: Valid value range of the forecasts, or ``None`` to keep them unchanged.

    Returns:
        The model name, the fold's forecast rows and its scores.
    """
    train, test = fold.split(y)
    forecast: ForecastResult = make_forecaster().fit(train).predict(fold.horizon)
    if clip_range is not None:
        forecast = forecast.clip(*clip_range)
    scores = score_forecast(
        test, forecast, train, season_length=season_length, interval_levels=interval_levels
    )
    rows = pd.DataFrame(
        {
            "origin": train.index[-1],
            "month": forecast.mean.index,
            "step": range(1, fold.horizon + 1),
            "actual": test.to_numpy(),
            "mean": forecast.mean.to_numpy(),
        }
    )
    rows = pd.concat([rows, forecast.quantiles.reset_index(drop=True)], axis=1)
    return forecast.model_name, rows, {"origin": train.index[-1], **scores}


def run_backtest(
    make_forecaster: Callable[[], Forecaster],
    y: pd.Series,
    folds: Sequence[BacktestFold],
    *,
    season_length: int = 12,
    interval_levels: Sequence[float] = DEFAULT_INTERVAL_LEVELS,
    clip_range: tuple[float, float] | None = (0.0, 100.0),
    n_jobs: int = 1,
) -> BacktestResult:
    """Evaluate a model on every fold of a backtest.

    A new model is created for each fold, so no fitted state carries over between folds.

    Args:
        make_forecaster: Creates an unfitted model, e.g. :func:`seasonal_naive_model`.
        y: The full monthly series.
        folds: The folds to evaluate (see :func:`rolling_origin_folds` and :func:`holdout_fold`).
        season_length: Season length of the MASE.
        interval_levels: Central intervals whose coverage is scored.
        clip_range: Valid value range; forecasts are clipped to it before scoring. The default
            keeps BEV shares between 0 and 100 %. ``None`` scores the raw forecasts.
        n_jobs: Number of folds fitted in parallel (``-1`` uses all CPU cores).

    Returns:
        The forecasts and scores of all folds.

    Raises:
        ValueError: If ``folds`` is empty or a fold reaches beyond the end of ``y``.
    """
    if not folds:
        raise ValueError("A backtest needs at least one fold.")
    if any(fold.train_end + fold.horizon > len(y) for fold in folds):
        raise ValueError("A fold's test window reaches beyond the end of the series.")
    outcomes = Parallel(n_jobs=n_jobs)(
        delayed(_run_fold)(make_forecaster, y, fold, season_length, interval_levels, clip_range)
        for fold in folds
    )
    model_name = outcomes[0][0]
    forecasts = pd.concat([rows for _, rows, _ in outcomes], ignore_index=True)
    fold_scores = pd.DataFrame([scores for _, _, scores in outcomes]).set_index("origin")
    return BacktestResult(model_name, forecasts, fold_scores)
