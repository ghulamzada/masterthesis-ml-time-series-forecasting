"""Loading and validating the project's datasets.

All series are indexed by month start (``YYYY-MM-01``, pandas frequency ``MS``) and contain the BEV
share of new passenger-car registrations in percent.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

from bev_forecast.paths import ProjectPaths, get_paths

TARGET = "bev_share_pct"
GERMANY = "Germany"

THESIS_UNIVARIATE_FILE = "Univariate_BEV_PKW_Dataset.csv"
THESIS_MULTIVARIATE_FILE = "01_Multivariate_BEV_PKW_Dataset.csv"
EAFO_COUNTS_FILE = "eafo_m1_registrations.csv"
KBA_EXTRACT_FILE = "kba_fz28_passenger_cars.csv"
GERMANY_SERIES_FILE = "germany_bev_share_monthly.csv"


class DataValidationError(ValueError):
    """A dataset violates its expected structure."""


@dataclass(frozen=True)
class RangeViolation:
    """A missing value or a share outside the valid range."""

    month: pd.Timestamp
    column: str
    value: float


def to_monthly_index(values: Iterable[object], *, name: str = "month") -> pd.DatetimeIndex:
    """Return ``values`` as a gap-free monthly ``DatetimeIndex`` (frequency ``MS``).

    Raises:
        DataValidationError: if the months are not unique, sorted, month starts and consecutive.
    """
    index = pd.DatetimeIndex(pd.to_datetime(list(values)), name=name)
    if index.empty:
        raise DataValidationError("No months found.")
    if index.has_duplicates:
        duplicates = index[index.duplicated()].strftime("%Y-%m").tolist()
        raise DataValidationError(f"Duplicate months: {duplicates}")
    if not index.is_monotonic_increasing:
        raise DataValidationError("Months are not sorted in ascending order.")
    if not (index == index.to_period("M").to_timestamp()).all():
        raise DataValidationError("Dates must be the first day of a month.")
    expected = pd.date_range(index[0], index[-1], freq="MS")
    if len(expected) != len(index):
        missing = expected.difference(index).strftime("%Y-%m").tolist()
        raise DataValidationError(f"Missing months: {missing}")
    return pd.DatetimeIndex(index, freq="MS", name=name)


def find_share_violations(
    data: pd.Series | pd.DataFrame, lower: float = 0.0, upper: float = 100.0
) -> list[RangeViolation]:
    """List missing values and shares outside ``[lower, upper]`` percent."""
    frame = data.to_frame() if isinstance(data, pd.Series) else data
    stacked = frame.stack(future_stack=True)
    invalid = stacked[stacked.isna() | (stacked < lower) | (stacked > upper)]
    return [
        RangeViolation(month=month, column=str(column), value=float(value))
        for (month, column), value in invalid.items()
    ]


def load_thesis_univariate(paths: ProjectPaths | None = None) -> pd.Series:
    """Germany's BEV share exactly as used in the thesis (2017-01 to 2022-09)."""
    path = (paths or get_paths()).thesis_data / THESIS_UNIVARIATE_FILE
    frame = pd.read_csv(path)
    series = pd.Series(
        frame["Batterieelektrisch"].to_numpy(dtype=float),
        index=to_monthly_index(frame["datum"]),
        name=TARGET,
    )
    if violations := find_share_violations(series):
        raise DataValidationError(f"{path.name}: invalid values {violations}")
    return series


def load_thesis_multivariate(paths: ProjectPaths | None = None) -> pd.DataFrame:
    """BEV share of 33 European countries exactly as used in the thesis (2020-01 to 2022-05).

    Values are returned unchanged, including the known EAFO anomaly for Ireland in 2021-12
    (111.32 %); see :func:`bev_forecast.data.preprocessing.apply_thesis_outlier_fixes`.
    """
    path = (paths or get_paths()).thesis_data / THESIS_MULTIVARIATE_FILE
    frame = pd.read_csv(path)
    frame.index = to_monthly_index(frame.pop("datum"))
    if frame.isna().any().any():
        raise DataValidationError(f"{path.name}: contains missing values")
    return frame.astype(float)


def load_germany_series(paths: ProjectPaths | None = None) -> pd.DataFrame:
    """Germany's monthly BEV share from 2017-01 to the latest KBA publication.

    Columns: ``bev_share_pct``, ``bev_registrations`` and ``total_registrations`` (both empty for
    months taken from the thesis dataset) and ``source``.
    """
    path = (paths or get_paths()).processed / GERMANY_SERIES_FILE
    frame = pd.read_csv(
        path,
        dtype={"bev_registrations": "Int64", "total_registrations": "Int64", "source": "string"},
    )
    frame.index = to_monthly_index(frame.pop("month"))
    if violations := find_share_violations(frame[TARGET]):
        raise DataValidationError(f"{path.name}: invalid values {violations}")
    return frame
