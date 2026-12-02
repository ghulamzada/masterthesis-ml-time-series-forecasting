"""Data preparation steps of the thesis, written so they can also be applied leakage-free."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class OutlierFix:
    """A single value replaced by the mean of its neighbouring months."""

    column: str
    month: str
    reason: str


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
    """Return a copy of ``frame`` with one value replaced by the mean of the months around it.

    Uses the thesis formula ``round((previous + next) / 2, 2)``.
    """
    timestamp = pd.Timestamp(month)
    position = frame.index.get_loc(timestamp)
    if not isinstance(position, int) or not 0 < position < len(frame.index) - 1:
        raise ValueError(f"{timestamp:%Y-%m} needs a previous and a next month in the data.")
    previous, following = frame[column].iloc[position - 1], frame[column].iloc[position + 1]
    fixed = frame.copy()
    fixed.loc[timestamp, column] = np.round((previous + following) / 2, decimals)
    return fixed


def apply_thesis_outlier_fixes(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply :data:`THESIS_OUTLIER_FIXES` (only to columns and months present in ``frame``)."""
    for fix in THESIS_OUTLIER_FIXES:
        if fix.column in frame.columns and pd.Timestamp(fix.month) in frame.index:
            frame = replace_with_neighbour_mean(frame, fix.column, fix.month)
    return frame


def select_countries_by_mean(
    frame: pd.DataFrame, threshold: float = 3.0, *, until: str | pd.Timestamp | None = None
) -> list[str]:
    """Countries whose mean BEV share is above ``threshold`` percent, in column order.

    The thesis used the full sample (``until=None``) and a threshold of 3 %, the rounded minimum of
    Germany's series. Pass the last training month as ``until`` to keep test data out of the
    selection.
    """
    window = frame if until is None else frame.loc[:until]
    means = window.mean(axis=0)
    return [str(column) for column in frame.columns if means[column] > threshold]


def split_last[T: (pd.Series, pd.DataFrame)](data: T, horizon: int) -> tuple[T, T]:
    """Split off the last ``horizon`` observations as the test set."""
    if not 0 < horizon < len(data):
        raise ValueError(f"horizon must be between 1 and {len(data) - 1}, got {horizon}.")
    return data.iloc[:-horizon], data.iloc[-horizon:]


def thesis_train_size(n_observations: int, train_fraction: float) -> int:
    """Training-set size as computed in the thesis notebooks: ``int(len(df) * fraction)``."""
    return int(n_observations * train_fraction)
