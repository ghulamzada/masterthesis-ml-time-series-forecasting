"""Tests of the statsforecast adapter and models in :mod:`bev_ml_forecast.models.statsforecast_models`."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from statsforecast.models import RandomWalkWithDrift

from bev_ml_forecast.data_preparation.dataset_loaders import load_thesis_univariate
from bev_ml_forecast.models.baseline_models import drift_model
from bev_ml_forecast.models.statsforecast_models import auto_arima_model


def test_adapter_quantiles_equal_the_statsforecast_intervals() -> None:
    """The 2.5 %/97.5 % quantiles are statsforecast's 95 % bounds, the median its mean."""
    y = load_thesis_univariate().iloc[:-6]
    raw = RandomWalkWithDrift().fit(y=y.to_numpy()).predict(h=6, level=[95])

    forecast = drift_model().fit(y).predict(6)

    np.testing.assert_allclose(forecast.quantiles[0.025], raw["lo-95"])
    np.testing.assert_allclose(forecast.quantiles[0.975], raw["hi-95"])
    np.testing.assert_allclose(forecast.quantiles[0.5], raw["mean"])
    assert forecast.mean.index[0] == pd.Timestamp("2022-04-01")


def test_auto_arima_forecast_has_no_missing_values() -> None:
    """AutoARIMA returns pandas objects with their own index; the adapter must not misalign them."""
    forecast = auto_arima_model().fit(load_thesis_univariate().iloc[:-6]).predict(6)

    assert not forecast.quantiles.isna().any().any()
    assert not forecast.mean.isna().any()


def test_models_without_regressor_support_reject_exogenous_data() -> None:
    """Passing regressors to a baseline fails loudly instead of being ignored."""
    y = load_thesis_univariate()

    with pytest.raises(ValueError, match="does not support exogenous"):
        drift_model().fit(y, exogenous=y.to_frame())
