"""Tests of the common forecast result in :mod:`bev_ml_forecast.models.model_interface`."""

from __future__ import annotations

import pandas as pd
import pytest

from bev_ml_forecast.models.model_interface import ForecastResult, future_months

MONTHS = future_months(pd.date_range("2022-01-01", periods=3, freq="MS"), 2)


def _result(quantiles: dict[float, list[float]], mean: list[float] | None = None) -> ForecastResult:
    """Build a two-month forecast with the given quantile columns."""
    return ForecastResult(
        "m", pd.Series(mean or [5.0, 5.0], index=MONTHS), pd.DataFrame(quantiles, index=MONTHS)
    )


def test_forecast_result_rejects_crossing_quantiles_and_invalid_levels() -> None:
    """A lower quantile above a higher one, or a level outside (0, 1), is rejected."""
    with pytest.raises(ValueError, match="decrease"):
        _result({0.1: [6.0, 4.0], 0.9: [5.0, 6.0]})
    with pytest.raises(ValueError, match="ascending"):
        _result({0.5: [5.0, 5.0], 1.0: [6.0, 6.0]})


def test_forecast_result_rejects_quantiles_for_other_months() -> None:
    """Quantiles must cover exactly the months of the point forecast."""
    with pytest.raises(ValueError, match="same index"):
        ForecastResult(
            "m",
            pd.Series([1.0, 2.0], index=MONTHS),
            pd.DataFrame({0.5: [1.0, 2.0]}, index=MONTHS + pd.offsets.MonthBegin(1)),
        )


def test_interval_returns_the_matching_quantiles_or_explains_what_is_missing() -> None:
    """``interval(0.8)`` returns the 10 % and 90 % quantiles; a missing level raises KeyError."""
    result = _result({0.1: [3.0, 2.0], 0.9: [7.0, 8.0]})

    lower, upper = result.interval(0.8)

    assert lower.tolist() == [3.0, 2.0]
    assert upper.tolist() == [7.0, 8.0]
    with pytest.raises(KeyError, match="95%"):
        result.interval(0.95)


def test_clip_keeps_shares_between_0_and_100() -> None:
    """Negative interval bounds (e.g. from a symmetric SARIMA interval) are clipped to 0 %."""
    clipped = _result({0.025: [-2.0, 1.0], 0.975: [104.0, 9.0]}, mean=[1.0, 101.0]).clip()

    assert clipped.quantiles[0.025].tolist() == [0.0, 1.0]
    assert clipped.quantiles[0.975].tolist() == [100.0, 9.0]
    assert clipped.mean.tolist() == [1.0, 100.0]
