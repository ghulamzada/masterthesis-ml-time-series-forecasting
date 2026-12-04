"""Tests of the SARIMA(X) port in :mod:`bev_ml_forecast.models.sarima_model` against the thesis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bev_ml_forecast.data_preparation.dataset_loaders import (
    GERMANY,
    load_thesis_multivariate,
    load_thesis_univariate,
)
from bev_ml_forecast.data_preparation.thesis_preprocessing import (
    apply_thesis_outlier_fixes,
    select_countries_above_mean_share,
    split_train_test,
)
from bev_ml_forecast.evaluation.forecast_metrics import rmse
from bev_ml_forecast.models.sarima_model import SarimaModel
from bev_ml_forecast.models.sarimax_future_regressors import (
    estimate_future_regressors_from_last_year,
)
from bev_ml_forecast.project_paths import get_paths

THESIS_REPORTS = get_paths().reports / "thesis_2022"
QUANTILES = (0.025, 0.25, 0.5, 0.75, 0.975)


def _thesis_multivariate() -> tuple[pd.Series, pd.DataFrame]:
    """Germany and the 20 other countries, prepared as in the thesis."""
    frame = apply_thesis_outlier_fixes(load_thesis_multivariate())
    frame = frame[select_countries_above_mean_share(frame)]
    return frame[GERMANY], frame.drop(columns=GERMANY)


def _assert_matches_archived_forecast(
    forecast_path: str, model: SarimaModel, *args: object
) -> None:
    """Compare a forecast (mean, 50 % and 95 % bounds) with an archived thesis CSV."""
    archived = pd.read_csv(THESIS_REPORTS / forecast_path, index_col="Date", parse_dates=True)
    forecast = model.predict(6, *args)  # type: ignore[arg-type]
    np.testing.assert_allclose(forecast.mean, archived["Predicted_Mean"], atol=1e-3)
    np.testing.assert_allclose(forecast.quantiles[0.025], archived["Lower Bound 95%_CI"], atol=1e-3)
    np.testing.assert_allclose(forecast.quantiles[0.75], archived["Upper Bound 50%_CI"], atol=1e-3)
    assert forecast.mean.index.equals(pd.DatetimeIndex(archived.index))


def test_sarima_reproduces_the_thesis_test_rmse_and_forecast() -> None:
    """SARIMA(3,2,1)(1,0,0,12): test RMSE 0.8853 and the archived 2022-10 to 2023-03 forecast."""
    y = load_thesis_univariate()
    train, test = split_train_test(y, 6)
    model = SarimaModel((3, 2, 1), (1, 0, 0, 12), quantiles=QUANTILES)

    # Same tolerance as `reproduce`: the optimizer ends slightly differently per platform (0.88543 on Linux).
    assert rmse(test, model.fit(train).predict(6).mean) == pytest.approx(0.8853, abs=5e-4)
    model.fit(y)
    _assert_matches_archived_forecast("sarima_univariate/forecast_6_months_germany.csv", model)


def test_sarimax_reproduces_the_thesis_test_rmse_and_forecast() -> None:
    """SARIMAX with 20 countries: RMSE 2.2528 (actual future regressors) and the final forecast."""
    target, exogenous = _thesis_multivariate()
    (train, test), (x_train, x_test) = split_train_test(target, 6), split_train_test(exogenous, 6)
    model = SarimaModel((4, 0, 1), (0, 0, 3, 12), quantiles=QUANTILES)

    assert rmse(test, model.fit(train, x_train).predict(6, x_test).mean) == pytest.approx(
        2.2528, abs=5e-4
    )
    model.fit(target, exogenous)
    future = estimate_future_regressors_from_last_year(target, exogenous, 6)
    _assert_matches_archived_forecast(
        "sarimax_multivariate/forecast_6_months_germany.csv", model, future
    )


def test_sarimax_checks_its_future_regressors() -> None:
    """Missing, superfluous or misdated future regressors raise a clear error."""
    target, exogenous = _thesis_multivariate()
    fitted = SarimaModel((1, 0, 0)).fit(target, exogenous)
    future = estimate_future_regressors_from_last_year(target, exogenous, 2)

    with pytest.raises(ValueError, match="needs future_exogenous"):
        fitted.predict(2)
    with pytest.raises(ValueError, match="forecast months"):
        fitted.predict(2, future.shift(1, freq="MS"))
    with pytest.raises(ValueError, match="without exogenous"):
        SarimaModel((1, 0, 0)).fit(target).predict(2, future)
