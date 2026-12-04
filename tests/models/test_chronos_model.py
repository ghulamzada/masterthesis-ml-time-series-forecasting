"""Tests of the Chronos wrapper in :mod:`bev_ml_forecast.models.chronos_model` (online: downloads weights)."""

from __future__ import annotations

import pytest

from bev_ml_forecast.data_preparation.dataset_loaders import load_thesis_univariate

pytestmark = pytest.mark.online


def test_chronos_bolt_only_returns_quantiles_it_was_trained_on() -> None:
    """Chronos-Bolt covers 10-90 %; the 2.5 %/97.5 % quantiles are left out instead of faked."""
    pytest.importorskip("chronos")
    from bev_ml_forecast.models.chronos_model import ChronosModel

    forecast = ChronosModel("amazon/chronos-bolt-small").fit(load_thesis_univariate()).predict(6)

    assert forecast.quantile_levels == (0.1, 0.25, 0.5, 0.75, 0.9)
    assert forecast.horizon == 6
