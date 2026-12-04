"""Tests of the thesis' data preparation steps in :mod:`bev_ml_forecast.data_preparation.thesis_preprocessing`."""

from __future__ import annotations

import pandas as pd
import pytest

from bev_ml_forecast.data_preparation.dataset_loaders import (
    find_share_violations,
    load_thesis_multivariate,
    load_thesis_univariate,
    to_monthly_index,
)
from bev_ml_forecast.data_preparation.thesis_preprocessing import (
    apply_thesis_outlier_fixes,
    replace_with_neighbour_mean,
    select_countries_above_mean_share,
    split_train_test,
    thesis_train_size,
)

# The 21 countries used in the thesis' multivariate models (mean share above 3 %).
THESIS_COUNTRIES = [
    "Austria", "Belgium", "Denmark", "Finland", "France", "Germany", "Hungary", "Iceland",
    "Ireland", "Italy", "Liechtenstein", "Lithuania", "Luxembourg", "Netherlands", "Norway",
    "Portugal", "Romania", "Slovenia", "Sweden", "Switzerland", "United Kingdom",
]  # fmt: skip


def test_thesis_outlier_fix_replaces_ireland_december_2021_without_mutating_input() -> None:
    """Ireland's 111.32 % becomes 14.08 % in a copy; the loaded data itself is unchanged."""
    raw = load_thesis_multivariate()

    fixed = apply_thesis_outlier_fixes(raw)

    assert fixed.loc["2021-12-01", "Ireland"] == 14.08
    assert raw.loc["2021-12-01", "Ireland"] == 111.32
    # After the fix, every share lies between 0 and 100 %.
    assert find_share_violations(fixed) == []


def test_country_selection_reproduces_the_21_thesis_countries() -> None:
    """A 3 % threshold on the full sample keeps exactly the thesis' 21 countries, in order."""
    fixed = apply_thesis_outlier_fixes(load_thesis_multivariate())

    assert select_countries_above_mean_share(fixed, threshold=3.0) == THESIS_COUNTRIES


def test_country_selection_can_ignore_data_after_a_cutoff() -> None:
    """With ``until``, a jump after the cutoff no longer lifts a country above the threshold."""
    # A's mean is 4 % over all three months, but only 1 % up to February.
    frame = pd.DataFrame(
        {"A": [1.0, 1.0, 10.0], "B": [5.0, 5.0, 5.0]},
        index=to_monthly_index(["2020-01-01", "2020-02-01", "2020-03-01"]),
    )

    assert select_countries_above_mean_share(frame, 3.0) == ["A", "B"]
    assert select_countries_above_mean_share(frame, 3.0, until="2020-02-01") == ["B"]


def test_replace_with_neighbour_mean_needs_both_neighbours() -> None:
    """The first month has no previous month, so it cannot be replaced."""
    frame = pd.DataFrame({"A": [1.0, 2.0]}, index=to_monthly_index(["2020-01-01", "2020-02-01"]))

    with pytest.raises(ValueError, match="previous and a next month"):
        replace_with_neighbour_mean(frame, "A", "2020-01-01")


def test_thesis_split_fractions_equal_a_six_month_holdout() -> None:
    """The notebooks' 92 % / 80 % training fractions equal holding out the last six months."""
    univariate = load_thesis_univariate()
    multivariate = load_thesis_multivariate()

    # 63 of 69 and 23 of 29 months are used for training.
    assert thesis_train_size(len(univariate), 0.92) == len(univariate) - 6 == 63
    assert thesis_train_size(len(multivariate), 0.80) == len(multivariate) - 6 == 23
    # The univariate test period starts in 2022-04.
    train, test = split_train_test(univariate, horizon=6)
    assert (train.index[-1], test.index[0]) == (
        pd.Timestamp("2022-03-01"),
        pd.Timestamp("2022-04-01"),
    )


@pytest.mark.parametrize("horizon", [0, 69])
def test_split_last_rejects_invalid_horizons(horizon: int) -> None:
    """An empty test set (0) or an empty training set (all 69 months) is rejected.

    Args:
        horizon: An invalid test-set size.
    """
    with pytest.raises(ValueError, match="horizon"):
        split_train_test(load_thesis_univariate(), horizon)
