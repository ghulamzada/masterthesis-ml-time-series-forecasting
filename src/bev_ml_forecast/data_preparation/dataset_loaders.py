"""Loading and validating the project's datasets.

All series are indexed by month start (``YYYY-MM-01``, pandas frequency ``MS``) and contain the BEV
share of new passenger-car registrations in percent. Every loader validates what it reads, so the
rest of the package can rely on gap-free monthly data with shares between 0 and 100 %.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

from bev_ml_forecast.project_paths import ProjectPaths, get_paths

# Name of the target column/series: the BEV share in percent.
TARGET = "bev_share_pct"
GERMANY = "Germany"

# File names of the datasets (their folders are defined in bev_ml_forecast.project_paths).
THESIS_UNIVARIATE_FILE = "Univariate_BEV_PKW_Dataset.csv"
THESIS_MULTIVARIATE_FILE = "01_Multivariate_BEV_PKW_Dataset.csv"
EAFO_COUNTS_FILE = "eafo_passenger_car_registrations.csv"
KBA_EXTRACT_FILE = "kba_passenger_car_registrations.csv"
GERMANY_SERIES_FILE = "germany_bev_share_monthly.csv"


class DataValidationError(ValueError):
    """A dataset violates its expected structure, e.g. a missing month or an invalid share."""


@dataclass(frozen=True)
class RangeViolation:
    """A missing value or a share outside the valid range.

    Attributes:
        month: Month of the offending value.
        column: Name of the column (e.g. the country) that contains the value.
        value: The offending value (``nan`` if it is missing).
    """

    month: pd.Timestamp
    column: str
    value: float


def to_monthly_index(values: Iterable[object], *, name: str = "month") -> pd.DatetimeIndex:
    """Convert dates to a gap-free monthly ``DatetimeIndex`` with frequency ``MS``.

    The dates are parsed with :func:`pandas.to_datetime` and then checked one rule at a time:
    at least one month, no duplicates, ascending order, only first days of a month and no gaps
    between the first and the last month. The first violated rule raises an error.

    Args:
        values: Dates (strings, timestamps, ...) in any form that pandas can parse.
        name: Name of the returned index.

    Returns:
        The months as a ``DatetimeIndex`` with frequency ``MS`` (month start).

    Raises:
        DataValidationError: If the months are empty, duplicated, unsorted, not month starts or
            not consecutive.

    Example:
        >>> to_monthly_index(["2020-01-01", "2020-02-01"])
        DatetimeIndex(['2020-01-01', '2020-02-01'], dtype='datetime64[ns]',
                      name='month', freq='MS')
    """
    # Parse everything first, then validate the parsed months rule by rule.
    index = pd.DatetimeIndex(pd.to_datetime(list(values)), name=name)
    if index.empty:
        raise DataValidationError("No months found.")
    # Duplicates and wrong order would make the frequency ambiguous.
    if index.has_duplicates:
        duplicates = index[index.duplicated()].strftime("%Y-%m").tolist()
        raise DataValidationError(f"Duplicate months: {duplicates}")
    if not index.is_monotonic_increasing:
        raise DataValidationError("Months are not sorted in ascending order.")
    # Every date must be the first day of its month (rounding it down to the month changes nothing).
    if not (index == index.to_period("M").to_timestamp()).all():
        raise DataValidationError("Dates must be the first day of a month.")
    # Compare with the complete monthly range to find gaps.
    expected = pd.date_range(index[0], index[-1], freq="MS")
    if len(expected) != len(index):
        missing = expected.difference(index).strftime("%Y-%m").tolist()
        raise DataValidationError(f"Missing months: {missing}")
    # All checks passed: attach the frequency so that models can rely on it.
    return pd.DatetimeIndex(index, freq="MS", name=name)


def find_share_violations(
    data: pd.Series | pd.DataFrame, lower: float = 0.0, upper: float = 100.0
) -> list[RangeViolation]:
    """List missing values and shares outside ``[lower, upper]`` percent.

    The data is stacked into one long series of ``(month, column) -> value`` pairs, so a series
    and a wide frame with one column per country are checked in the same way.

    Args:
        data: Shares indexed by month; a series or a frame with one column per series.
        lower: Smallest valid share in percent.
        upper: Largest valid share in percent.

    Returns:
        One :class:`RangeViolation` per missing or out-of-range value, in index order. The list is
        empty if all values are valid.

    Example:
        >>> shares = pd.Series(
        ...     [5.0, 120.0], index=to_monthly_index(["2020-01-01", "2020-02-01"]), name="Ireland"
        ... )
        >>> find_share_violations(shares)
        [RangeViolation(month=Timestamp('2020-02-01 00:00:00'), column='Ireland', value=120.0)]
    """
    # Treat a series like a frame with a single column.
    frame = data.to_frame() if isinstance(data, pd.Series) else data
    # Stack to (month, column) -> value pairs; future_stack keeps missing values.
    stacked = frame.stack(future_stack=True)
    invalid = stacked[stacked.isna() | (stacked < lower) | (stacked > upper)]
    # Convert each offending entry to a small, readable record.
    return [
        RangeViolation(month=month, column=str(column), value=float(value))
        for (month, column), value in invalid.items()
    ]


def load_thesis_univariate(paths: ProjectPaths | None = None) -> pd.Series:
    """Load Germany's BEV share exactly as used in the thesis (2017-01 to 2022-09).

    The CSV has the columns ``datum`` (month) and ``Batterieelektrisch`` (BEV share in percent).
    The months become a validated monthly index, and every share must lie between 0 and 100 %.

    Args:
        paths: Project paths to read from. Defaults to
            :func:`bev_ml_forecast.project_paths.get_paths`.

    Returns:
        The 69 monthly shares as a series named ``bev_share_pct``.

    Raises:
        DataValidationError: If the months have gaps or a share is missing or out of range.
    """
    # Read the CSV from data/raw/thesis/.
    path = (paths or get_paths()).thesis_data / THESIS_UNIVARIATE_FILE
    frame = pd.read_csv(path)
    # Index the shares by month; to_monthly_index validates the months.
    series = pd.Series(
        frame["Batterieelektrisch"].to_numpy(dtype=float),
        index=to_monthly_index(frame["datum"]),
        name=TARGET,
    )
    # Reject missing values and shares outside 0-100 %.
    if violations := find_share_violations(series):
        raise DataValidationError(f"{path.name}: invalid values {violations}")
    return series


def load_thesis_multivariate(paths: ProjectPaths | None = None) -> pd.DataFrame:
    """Load the BEV share of 33 European countries exactly as used in the thesis.

    The data covers 2020-01 to 2022-05. The values are returned unchanged, including the known
    EAFO anomaly for Ireland in 2021-12 (111.32 %); the thesis fixes it during preprocessing (see
    :func:`bev_ml_forecast.data_preparation.thesis_preprocessing.apply_thesis_outlier_fixes`). Range checks are
    therefore left to the caller; this loader only rejects gaps and missing values.

    Args:
        paths: Project paths to read from. Defaults to
            :func:`bev_ml_forecast.project_paths.get_paths`.

    Returns:
        A frame with one row per month and one column per country (shares in percent).

    Raises:
        DataValidationError: If the months have gaps or a value is missing.
    """
    # Read the CSV and turn its "datum" column into a validated monthly index.
    path = (paths or get_paths()).thesis_data / THESIS_MULTIVARIATE_FILE
    frame = pd.read_csv(path)
    frame.index = to_monthly_index(frame.pop("datum"))
    # Missing values are an error; out-of-range values are handled by preprocessing.
    if frame.isna().any().any():
        raise DataValidationError(f"{path.name}: contains missing values")
    return frame.astype(float)


def load_germany_series(paths: ProjectPaths | None = None) -> pd.DataFrame:
    """Load Germany's monthly BEV share from 2017-01 to the latest KBA publication.

    The file is built by ``bev-ml-forecast data build`` (see
    :func:`bev_ml_forecast.data_preparation.germany_bev_share.build_germany_series`). Months are validated and
    every share must lie between 0 and 100 %.

    Args:
        paths: Project paths to read from. Defaults to
            :func:`bev_ml_forecast.project_paths.get_paths`.

    Returns:
        A frame indexed by month with the columns ``bev_share_pct``, ``bev_registrations`` and
        ``total_registrations`` (both empty for months taken from the thesis dataset) and
        ``source``.

    Raises:
        DataValidationError: If the months have gaps or a share is missing or out of range.
    """
    # Read with nullable integer columns: the counts are empty for months from the thesis data.
    path = (paths or get_paths()).processed_data / GERMANY_SERIES_FILE
    frame = pd.read_csv(
        path,
        dtype={"bev_registrations": "Int64", "total_registrations": "Int64", "source": "string"},
    )
    # Validate the months and the shares.
    frame.index = to_monthly_index(frame.pop("month"))
    if violations := find_share_violations(frame[TARGET]):
        raise DataValidationError(f"{path.name}: invalid values {violations}")
    return frame
