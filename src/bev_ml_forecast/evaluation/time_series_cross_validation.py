"""Holdout and rolling-origin backtests for any :class:`Forecaster`.

A **rolling-origin backtest** (time-series cross-validation) repeats the thesis' holdout evaluation
at several forecast origins. At each origin, a fresh model is fitted on all months up to the origin
(an expanding window) and forecasts the next ``horizon`` months. Averaging over many origins gives
a far more reliable error estimate than one six-month test set. The thesis' **holdout** split is the
special case with a single origin, six months before the end of the data.

Only data up to the origin is ever passed to ``fit``, so no fold can see its own test months.

Models with **exogenous series** (e.g. other countries) get them for the training months. How a
model obtains their values for the forecast months is an explicit choice (:data:`FutureExogenous`):
not at all (DeepAR treats them as related series), the actual values (the thesis' SARIMAX test, an
oracle that is not available in practice), or an estimate computed from the training data only.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import pandas as pd
from joblib import Parallel, delayed

from bev_ml_forecast.evaluation.forecast_metrics import DEFAULT_INTERVAL_LEVELS, score_forecast
from bev_ml_forecast.models.model_interface import Forecaster, ForecastResult

# How a fold's forecast gets the exogenous values of its test months: "none" (the model needs
# none), "actual" (the observed values; an oracle) or a function that estimates them from the
# training target, the training exogenous data and the horizon.
FutureExogenous = Literal["none", "actual"] | Callable[[pd.Series, pd.DataFrame, int], pd.DataFrame]


@dataclass(frozen=True)
class BacktestFold:
    """One forecast origin of a backtest.

    Attributes:
        train_end: Position (exclusive) where the training data ends; the test data follows.
        horizon: Number of test months.
    """

    train_end: int
    horizon: int

    def split[T: (pd.Series, pd.DataFrame)](self, y: T) -> tuple[T, T]:
        """Split a series (or a frame of series) into the training and test part of this fold.

        Args:
            y: The full series or frame, indexed by month.

        Returns:
            The training part (all months before the origin) and the test part.
        """
        return y.iloc[: self.train_end], y.iloc[self.train_end : self.train_end + self.horizon]


def make_rolling_origin_folds(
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
    origin lies at least ``horizon`` months before the end of the data (exactly, if ``step`` is 1). With ``max_folds``, only the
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
        >>> [
        ...     f.train_end
        ...     for f in make_rolling_origin_folds(20, horizon=6, min_train_size=10, step=2)
        ... ]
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


def make_holdout_fold(n_observations: int, horizon: int) -> BacktestFold:
    """Create the thesis' holdout split: the last ``horizon`` months are the test set.

    Args:
        n_observations: Length of the series.
        horizon: Number of test months (the thesis used 6).

    Returns:
        The single fold of the holdout evaluation.

    Raises:
        ValueError: If ``horizon`` does not leave at least one training month.

    Example:
        >>> make_holdout_fold(69, 6)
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


@dataclass(frozen=True)
class _BacktestSettings:
    """Settings shared by all folds of one backtest (see :func:`run_backtest`)."""

    season_length: int
    interval_levels: Sequence[float]
    clip_range: tuple[float, float] | None
    future_exogenous: FutureExogenous


def _fit_and_forecast_fold(
    forecaster: Forecaster,
    train: pd.Series,
    fold: BacktestFold,
    exogenous: pd.DataFrame | None,
    future_exogenous: FutureExogenous,
) -> ForecastResult:
    """Fit a model on a fold's training data and forecast its test months.

    Args:
        forecaster: An unfitted model.
        train: The fold's training target.
        fold: The fold.
        exogenous: The exogenous series over the full period, or ``None``.
        future_exogenous: How the forecast gets the exogenous values of the test months.

    Returns:
        The forecast of the fold's test months.
    """
    if exogenous is None:
        return forecaster.fit(train).predict(fold.horizon)
    train_exogenous, test_exogenous = fold.split(exogenous)
    forecaster.fit(train, train_exogenous)
    if future_exogenous == "none":
        return forecaster.predict(fold.horizon)
    if future_exogenous == "actual":
        return forecaster.predict(fold.horizon, test_exogenous)
    estimate = future_exogenous(train, train_exogenous, fold.horizon)
    return forecaster.predict(fold.horizon, estimate)


def _evaluate_fold(
    make_forecaster: Callable[[], Forecaster],
    y: pd.Series,
    exogenous: pd.DataFrame | None,
    fold: BacktestFold,
    settings: _BacktestSettings,
) -> tuple[str, pd.DataFrame, dict[str, float]]:
    """Fit a fresh model on one fold, forecast its test months and score the forecast.

    Args:
        make_forecaster: Creates an unfitted model.
        y: The full series.
        exogenous: The exogenous series over the full period, or ``None``.
        fold: The fold to evaluate.
        settings: Scoring and exogenous settings of the backtest.

    Returns:
        The model name, the fold's forecast rows and its scores.
    """
    train, test = fold.split(y)
    forecast = _fit_and_forecast_fold(
        make_forecaster(), train, fold, exogenous, settings.future_exogenous
    )
    if settings.clip_range is not None:
        forecast = forecast.clip(*settings.clip_range)
    scores = score_forecast(
        test,
        forecast,
        train,
        season_length=settings.season_length,
        interval_levels=settings.interval_levels,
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
    exogenous: pd.DataFrame | None = None,
    future_exogenous: FutureExogenous = "none",
    season_length: int = 12,
    interval_levels: Sequence[float] = DEFAULT_INTERVAL_LEVELS,
    clip_range: tuple[float, float] | None = (0.0, 100.0),
    n_jobs: int = 1,
    progress: Callable[[str], None] | None = None,
) -> BacktestResult:
    """Evaluate a model on every fold of a backtest.

    A new model is created for each fold, so no fitted state carries over between folds.

    Args:
        make_forecaster: Creates an unfitted model, e.g. :func:`seasonal_naive_model`.
        y: The full monthly series.
        folds: The folds to evaluate (see :func:`make_rolling_origin_folds` and :func:`make_holdout_fold`).
        exogenous: Exogenous series with the same index as ``y``, passed to ``fit`` for the
            training months.
        future_exogenous: How forecasts get the exogenous values of the test months (see
            :data:`FutureExogenous`); only used with ``exogenous``.
        season_length: Season length of the MASE.
        interval_levels: Central intervals whose coverage is scored.
        clip_range: Valid value range; forecasts are clipped to it before scoring. The default
            keeps BEV shares between 0 and 100 %. ``None`` scores the raw forecasts.
        n_jobs: Number of folds fitted in parallel (``-1`` uses all CPU cores).
        progress: Called with a one-line message after each fold, e.g. ``print``.

    Returns:
        The forecasts and scores of all folds.

    Raises:
        ValueError: If ``folds`` is empty, a fold reaches beyond the end of ``y``, or
            ``exogenous`` does not have the same index as ``y``.
    """
    if not folds:
        raise ValueError("A backtest needs at least one fold.")
    if any(fold.train_end + fold.horizon > len(y) for fold in folds):
        raise ValueError("A fold's test window reaches beyond the end of the series.")
    if exogenous is not None and not exogenous.index.equals(y.index):
        raise ValueError("exogenous must have the same index as y.")
    settings = _BacktestSettings(season_length, interval_levels, clip_range, future_exogenous)
    # A generator yields each fold's result as soon as it is ready (in fold order), so progress
    # can be reported while the remaining folds still run in parallel.
    results = Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(_evaluate_fold)(make_forecaster, y, exogenous, fold, settings) for fold in folds
    )
    outcomes = []
    for number, outcome in enumerate(results, start=1):
        outcomes.append(outcome)
        if progress is not None:
            name, _, scores = outcome
            progress(
                f"  {name}: fold {number}/{len(folds)} (origin {scores['origin']:%Y-%m}) "
                f"RMSE {scores['rmse']:.3f}"
            )
    model_name = outcomes[0][0]
    forecasts = pd.concat([rows for _, rows, _ in outcomes], ignore_index=True)
    fold_scores = pd.DataFrame([scores for _, _, scores in outcomes]).set_index("origin")
    return BacktestResult(model_name, forecasts, fold_scores)
