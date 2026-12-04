"""Tests of the backtests in :mod:`bev_ml_forecast.evaluation.time_series_cross_validation`."""

from __future__ import annotations

import pandas as pd
import pytest

from bev_ml_forecast.evaluation.time_series_cross_validation import (
    make_holdout_fold,
    make_rolling_origin_folds,
    run_backtest,
)
from bev_ml_forecast.models.baseline_models import drift_model

from ..conftest import RecordingForecaster, monthly_series

Y = monthly_series([float(v) for v in range(30)], start="2020-01-01")


def test_folds_never_train_on_their_own_test_months(
    recording_forecaster: type[RecordingForecaster],
) -> None:
    """Every fold trains up to its origin and forecasts exactly the following months."""
    # Origins 21, 23, 25, 27: the last test window ends with the last month (27 + 3 = 30).
    folds = make_rolling_origin_folds(len(Y), horizon=3, min_train_size=21, step=2)

    result = run_backtest(recording_forecaster, Y, folds)

    origins = result.fold_scores.index
    assert list(recording_forecaster.trained_until) == list(origins)
    assert (result.forecasts["month"] > result.forecasts["origin"]).all()
    assert result.forecasts.groupby("origin")["month"].min().tolist() == [
        origin + pd.offsets.MonthBegin(1) for origin in origins
    ]
    # The last fold's test window ends with the last month of the series.
    assert result.forecasts["month"].max() == Y.index[-1]


def test_parallel_backtest_equals_sequential_backtest() -> None:
    """Running folds in parallel changes nothing in the results."""
    folds = make_rolling_origin_folds(len(Y), horizon=6, min_train_size=12)

    sequential = run_backtest(drift_model, Y, folds)
    parallel = run_backtest(drift_model, Y, folds, n_jobs=2)

    pd.testing.assert_frame_equal(sequential.forecasts, parallel.forecasts)


def test_future_exogenous_option_controls_what_the_forecast_receives(
    recording_forecaster: type[RecordingForecaster],
) -> None:
    """``none`` passes no future regressors, ``actual`` and an estimator pass them."""
    exogenous = Y.to_frame("other")
    fold = [make_holdout_fold(len(Y), 6)]
    seen = {}
    for option in ("none", "actual", lambda train, x, h: x.iloc[-h:].set_axis(Y.index[-h:])):
        instance = recording_forecaster()
        run_backtest(
            lambda inst=instance: inst, Y, fold, exogenous=exogenous, future_exogenous=option
        )
        seen[option if isinstance(option, str) else "estimate"] = instance.exogenous_seen

    assert seen == {"none": (True, False), "actual": (True, True), "estimate": (True, True)}


def test_backtest_rejects_folds_beyond_the_data() -> None:
    """A fold whose test window ends after the series is a setup error."""
    with pytest.raises(ValueError, match="beyond the end"):
        run_backtest(
            drift_model, Y.iloc[:20], make_rolling_origin_folds(30, horizon=6, min_train_size=12)
        )
