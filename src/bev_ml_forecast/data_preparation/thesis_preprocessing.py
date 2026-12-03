"""Data preparation steps of the thesis, written so they can also be applied leakage-free.

The thesis prepared the multivariate dataset in two steps: it replaced one implausible EAFO value
(Ireland, 2021-12) and kept the countries whose mean BEV share is above 3 %. It then held out the
last six months of each dataset as the test set. The functions below reproduce these steps
exactly; optional arguments allow doing them without looking at the test period.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class OutlierFix:
    """A single value replaced by the mean of its neighbouring months.

    Attributes:
        column: Column (country) that contains the value.
        month: Month of the value, as ``YYYY-MM-DD``.
        reason: Why the value is replaced (kept for documentation and reports).
    """

    column: str
    month: str
    reason: str


# The only data fix applied in the thesis.
THESIS_OUTLIER_FIXES = (
    OutlierFix(
        column="Ireland",
        month="2021-12-01",
        reason="EAFO reports more BEV (118) than total registrations (106), i.e. 111.32 %",
    ),
)


def replace_with_neighbour_mean(
    frame: pd.DataFrame, column: str, month: str | pd.Timestamp, decimals: int = 2
) -> pd.DataFrame:
    """Replace one value by the mean of the months before and after it.

    Uses the thesis formula ``round((previous + next) / 2, 2)``. The value is set with ``.loc``
    on a copy. The thesis used chained assignment, which silently does nothing under pandas'
    Copy-on-Write behaviour.

    Args:
        frame: Data indexed by month.
        column: Column that contains the value.
        month: Month of the value to replace.
        decimals: Number of decimals to round the mean to.

    Returns:
        A copy of ``frame`` with the value replaced; ``frame`` itself is not changed.

    Raises:
        ValueError: If ``month`` is the first or last month, i.e. a neighbour is missing.

    Example:
        >>> from bev_ml_forecast.data_preparation.dataset_loaders import to_monthly_index
        >>> frame = pd.DataFrame(
        ...     {"Ireland": [17.38, 111.32, 10.79]},
        ...     index=to_monthly_index(["2021-11-01", "2021-12-01", "2022-01-01"]),
        ... )
        >>> replace_with_neighbour_mean(frame, "Ireland", "2021-12-01")["Ireland"].tolist()
        [17.38, 14.08, 10.79]
    """
    # Locate the month; it needs a previous and a next month.
    timestamp = pd.Timestamp(month)
    position = frame.index.get_loc(timestamp)
    if not isinstance(position, int) or not 0 < position < len(frame.index) - 1:
        raise ValueError(f"{timestamp:%Y-%m} needs a previous and a next month in the data.")
    # Average the two neighbours and write the result into a copy.
    previous, following = frame[column].iloc[position - 1], frame[column].iloc[position + 1]
    fixed = frame.copy()
    fixed.loc[timestamp, column] = np.round((previous + following) / 2, decimals)
    return fixed


def apply_thesis_outlier_fixes(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply all :data:`THESIS_OUTLIER_FIXES` to a frame.

    A fix is skipped if its column or month is not in ``frame`` (e.g. after country selection or
    on a shorter time window).

    Args:
        frame: Multivariate shares indexed by month, one column per country.

    Returns:
        A copy of ``frame`` with the fixes applied (``frame`` itself if no fix applies).
    """
    for fix in THESIS_OUTLIER_FIXES:
        # Only fix values that are present in this frame.
        if fix.column in frame.columns and pd.Timestamp(fix.month) in frame.index:
            frame = replace_with_neighbour_mean(frame, fix.column, fix.month)
    return frame


def select_countries_above_mean_share(
    frame: pd.DataFrame, threshold: float = 3.0, *, until: str | pd.Timestamp | None = None
) -> list[str]:
    """Select the countries whose mean BEV share is above a threshold.

    The thesis used the full sample (``until=None``) and a threshold of 3 %, the rounded minimum of
    Germany's series. That keeps 21 of the 33 countries. Pass the last training month as ``until``
    to compute the means without the test period.

    Args:
        frame: Multivariate shares indexed by month, one column per country.
        threshold: Minimum mean share in percent; countries must lie strictly above it.
        until: Last month used to compute the means (inclusive). Defaults to all months.

    Returns:
        The selected country names, in the column order of ``frame``.
    """
    # Restrict the window first, so the selection can be made on training data only.
    window = frame if until is None else frame.loc[:until]
    means = window.mean(axis=0)
    # Keep the column order of the input.
    return [str(column) for column in frame.columns if means[column] > threshold]


def split_train_test[T: (pd.Series, pd.DataFrame)](data: T, horizon: int) -> tuple[T, T]:
    """Split off the last ``horizon`` observations as the test set.

    Args:
        data: Time-ordered series or frame.
        horizon: Number of observations in the test set (the thesis used 6 months).

    Returns:
        The training part and the test part, in this order.

    Raises:
        ValueError: If ``horizon`` does not leave at least one observation in both parts.

    Example:
        >>> train, test = split_train_test(pd.Series(range(10)), horizon=3)
        >>> train.tolist(), test.tolist()
        ([0, 1, 2, 3, 4, 5, 6], [7, 8, 9])
    """
    # Both parts must contain at least one observation.
    if not 0 < horizon < len(data):
        raise ValueError(f"horizon must be between 1 and {len(data) - 1}, got {horizon}.")
    return data.iloc[:-horizon], data.iloc[-horizon:]


def thesis_train_size(n_observations: int, train_fraction: float) -> int:
    """Compute the training-set size the way the thesis notebooks did: ``int(len(df) * fraction)``.

    The notebooks used 92 % of the 69 univariate months and 80 % of the 29 multivariate months
    for training. Both fractions leave exactly six months for the test set.

    Args:
        n_observations: Number of observations in the dataset.
        train_fraction: Fraction of the observations used for training.

    Returns:
        The number of training observations (rounded down).

    Example:
        >>> thesis_train_size(69, 0.92), thesis_train_size(29, 0.80)
        (63, 23)
    """
    # int() truncates, exactly like the notebooks.
    return int(n_observations * train_fraction)
