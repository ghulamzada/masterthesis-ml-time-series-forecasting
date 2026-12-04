"""Tests of the Bass diffusion model in :mod:`bev_ml_forecast.models.bass_diffusion_model`."""

from __future__ import annotations

import numpy as np
import pytest

from bev_ml_forecast.models.bass_diffusion_model import BassDiffusionModel, bass_adoption_curve

from ..conftest import monthly_series


def test_fit_recovers_the_parameters_of_a_bass_curve() -> None:
    """On a noise-free Bass curve (m = 60 %, p = 0.002, q = 0.08), the fit finds m, p and q."""
    t = np.arange(120, dtype=float)
    y = monthly_series(list(60 * bass_adoption_curve(t, 0.002, 0.08)), start="2015-01-01")

    model = BassDiffusionModel(seasonal=False, n_bootstrap=5).fit(y)

    assert model.saturation_share == pytest.approx(60, rel=0.01)
    assert model.innovation == pytest.approx(0.002, rel=0.05)
    assert model.imitation == pytest.approx(0.08, rel=0.02)
    forecast = model.predict(6)
    expected = 60 * bass_adoption_curve(np.arange(120, 126, dtype=float), 0.002, 0.08)
    np.testing.assert_allclose(forecast.mean, expected, rtol=0.01)
