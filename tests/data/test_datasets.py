from __future__ import annotations

import pandas as pd
import pytest

from bev_forecast.data.datasets import (
    TARGET,
    DataValidationError,
    find_share_violations,
    load_thesis_multivariate,
    load_thesis_univariate,
    to_monthly_index,
)


def test_thesis_univariate_series() -> None:
    series = load_thesis_univariate()

    assert series.name == TARGET
    assert len(series) == 69
    assert series.index.freqstr == "MS"
    assert (series.index[0], series.index[-1]) == (
        pd.Timestamp("2017-01-01"),
        pd.Timestamp("2022-09-01"),
    )
    assert (series.iloc[0], series.iloc[-1]) == (0.55, 19.74)


def test_thesis_multivariate_frame_keeps_the_raw_ireland_anomaly() -> None:
    frame = load_thesis_multivariate()

    assert frame.shape == (29, 33)
    assert frame.index.freqstr == "MS"
    assert frame.loc["2020-01-01", "Germany"] == 2.98
    violations = find_share_violations(frame)
    assert [(v.column, v.month, v.value) for v in violations] == [
        ("Ireland", pd.Timestamp("2021-12-01"), 111.32)
    ]


@pytest.mark.parametrize(
    ("months", "message"),
    [
        (["2020-01-01", "2020-03-01"], "Missing months"),
        (["2020-01-01", "2020-01-01"], "Duplicate months"),
        (["2020-02-01", "2020-01-01"], "not sorted"),
        (["2020-01-15", "2020-02-15"], "first day of a month"),
        ([], "No months"),
    ],
)
def test_to_monthly_index_rejects_invalid_months(months: list[str], message: str) -> None:
    with pytest.raises(DataValidationError, match=message):
        to_monthly_index(months)


def test_find_share_violations_reports_missing_and_out_of_range_values() -> None:
    frame = pd.DataFrame(
        {"A": [1.0, None, 50.0], "B": [-0.1, 2.0, 100.0]},
        index=to_monthly_index(["2020-01-01", "2020-02-01", "2020-03-01"]),
    )

    violations = {(v.column, v.month.month) for v in find_share_violations(frame)}

    assert violations == {("A", 2), ("B", 1)}
