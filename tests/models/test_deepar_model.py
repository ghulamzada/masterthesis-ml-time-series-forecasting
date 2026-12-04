"""Tests of the DeepAR port in :mod:`bev_ml_forecast.models.deepar_model` (slow: trains networks)."""

from __future__ import annotations

import pandas as pd
import pytest

from bev_ml_forecast.data_preparation.dataset_loaders import load_thesis_univariate
from bev_ml_forecast.models.deepar_model import DeepARHyperparameters, DeepARModel

pytestmark = pytest.mark.slow

# A tiny network trains in a few seconds; the tests check behaviour, not accuracy.
TINY = DeepARHyperparameters(
    context_length=12, num_layers=1, hidden_size=8, epochs=2, num_batches_per_epoch=5
)


def test_same_seed_gives_identical_forecasts_and_shares_stay_non_negative() -> None:
    """Training and sampling are reproducible per seed; no quantile falls below 0 %."""
    y = load_thesis_univariate().iloc[:-6]

    first = DeepARModel(TINY, seed=3).fit(y).predict(6)
    second = DeepARModel(TINY, seed=3).fit(y).predict(6)

    pd.testing.assert_frame_equal(first.quantiles, second.quantiles)
    assert (first.quantiles >= 0).all().all()
    assert first.mean.index[0] == pd.Timestamp("2022-04-01")


def test_global_model_forecasts_the_target_and_rejects_longer_horizons() -> None:
    """With related series, the forecast is for the target; horizons beyond training fail."""
    y = load_thesis_univariate().iloc[-30:].rename("Germany")
    related = pd.DataFrame({"France": y * 0.8, "Austria": y * 1.1})

    model = DeepARModel(TINY, prediction_length=3).fit(y, related)

    assert model.predict(3).horizon == 3
    with pytest.raises(ValueError, match="between 1 and 3"):
        model.predict(4)
