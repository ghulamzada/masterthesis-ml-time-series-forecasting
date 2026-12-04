"""Tests of the ex-post evaluation in :mod:`bev_ml_forecast.evaluation.thesis_forecasts_ex_post`."""

from __future__ import annotations

import pytest

from bev_ml_forecast.evaluation.thesis_forecasts_ex_post import evaluate_thesis_forecasts_ex_post


def test_thesis_forecasts_score_as_documented_in_the_readme() -> None:
    """The four thesis forecasts against KBA actuals (values reported in README and docs)."""
    table = evaluate_thesis_forecasts_ex_post()

    assert table["rmse"].round(2).to_dict() == {
        "sarima_univariate": 5.46,
        "deepar_univariate": 8.24,
        "sarimax_multivariate": 3.88,
        "deepar_multivariate": 6.63,
    }
    assert table.loc["sarima_univariate", "drift_rmse"] == pytest.approx(7.62, abs=0.005)
