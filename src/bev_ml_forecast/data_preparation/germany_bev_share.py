"""Germany's monthly BEV share from 2017 to the latest KBA publication.

The series combines the thesis dataset (2017-01 to 2022-09) with the KBA FZ28 extract (2021-01
onwards): KBA is used wherever it is available, the thesis dataset fills the other months.
Overlapping months must agree exactly.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bev_ml_forecast.data_preparation.dataset_loaders import (
    TARGET,
    DataValidationError,
    to_monthly_index,
)

# Values of the "source" column: where a month's share comes from.
SOURCE_THESIS = "thesis"
SOURCE_KBA = "kba_fz28"


def compute_kba_bev_share(extract: pd.DataFrame) -> pd.Series:
    """Compute the monthly BEV share in percent from the KBA extract.

    The share is ``bev_registrations / total_registrations * 100``, rounded to two decimals like
    the thesis dataset, so both sources can be compared exactly.

    Args:
        extract: The KBA FZ28 extract (see
            :func:`bev_ml_forecast.data_preparation.kba_registrations.records_to_extract`).

    Returns:
        The shares as a series named ``bev_share_pct`` with a monthly index.

    Raises:
        DataValidationError: If the extract's months are not gap-free.
    """
    # Same formula and rounding as the thesis dataset.
    shares = (extract["bev_registrations"] / extract["total_registrations"] * 100).round(2)
    # Index by month; to_monthly_index rejects gaps and duplicates.
    return pd.Series(shares.to_numpy(), index=to_monthly_index(extract["month"]), name=TARGET)


def find_overlap_mismatches(
    thesis: pd.Series, kba: pd.Series, tolerance: float = 1e-9
) -> pd.DataFrame:
    """Find the months in which both sources exist but disagree.

    Args:
        thesis: Shares from the thesis dataset, indexed by month.
        kba: Shares computed from the KBA extract, indexed by month.
        tolerance: Largest accepted absolute difference in percentage points.

    Returns:
        A frame with the columns ``thesis`` and ``kba`` holding only the months that differ by
        more than ``tolerance``. It is empty if the sources agree.
    """
    # Compare the two sources side by side in the months they share.
    common = thesis.index.intersection(kba.index)
    comparison = pd.DataFrame({"thesis": thesis.loc[common], "kba": kba.loc[common]})
    # Keep only the months whose difference exceeds the tolerance.
    return comparison[(comparison["thesis"] - comparison["kba"]).abs() > tolerance]


def build_germany_series(
    thesis: pd.Series, extract: pd.DataFrame, *, tolerance: float = 1e-9
) -> pd.DataFrame:
    """Combine the thesis series and the KBA extract into one gap-free monthly series.

    Steps:

    1. Compute the KBA shares and require that they equal the thesis values in every month
       covered by both sources.
    2. Use the KBA data (shares and counts) wherever it is available.
    3. Fill the remaining months with the thesis values (without counts).
    4. Concatenate both parts in time order and validate that no month is missing.

    Args:
        thesis: Germany's shares from the thesis dataset (2017-01 to 2022-09).
        extract: The KBA FZ28 extract; may be empty.
        tolerance: Largest accepted difference between the sources in percentage points.

    Returns:
        A frame indexed by month with the columns ``bev_share_pct``, ``bev_registrations``,
        ``total_registrations`` (nullable integers, empty for thesis months) and ``source``.

    Raises:
        DataValidationError: If the sources disagree in an overlapping month or leave a gap.
    """
    frames = []
    thesis_only = thesis
    if not extract.empty:
        # 1. Both sources must agree wherever they overlap.
        kba = compute_kba_bev_share(extract)
        mismatches = find_overlap_mismatches(thesis, kba, tolerance)
        if not mismatches.empty:
            raise DataValidationError(f"KBA FZ28 and the thesis dataset disagree:\n{mismatches}")
        # 2. KBA wins in every month it covers; the thesis data keeps the other months.
        thesis_only = thesis[~thesis.index.isin(kba.index)]
        frames.append(
            pd.DataFrame(
                {
                    TARGET: kba.to_numpy(),
                    "bev_registrations": extract["bev_registrations"].to_numpy(),
                    "total_registrations": extract["total_registrations"].to_numpy(),
                    "source": SOURCE_KBA,
                },
                index=kba.index,
            )
        )
    # 3. The thesis months have shares but no registration counts.
    frames.insert(
        0,
        pd.DataFrame(
            {
                TARGET: thesis_only.to_numpy(),
                "bev_registrations": pd.NA,
                "total_registrations": pd.NA,
                "source": SOURCE_THESIS,
            },
            index=thesis_only.index,
        ),
    )
    # 4. Merge both parts in time order; to_monthly_index rejects gaps between them.
    series = pd.concat(frames).sort_index()
    series.index = to_monthly_index(series.index)
    # Use nullable integers for the counts and a fixed column order.
    return series.astype(
        {"bev_registrations": "Int64", "total_registrations": "Int64", "source": "string"}
    )[[TARGET, "bev_registrations", "total_registrations", "source"]]


def save_germany_series(series: pd.DataFrame, path: Path) -> None:
    """Write Germany's series to CSV, creating the parent folder if necessary.

    Args:
        series: The frame returned by :func:`build_germany_series`.
        path: Target CSV file.
    """
    # The index becomes the "month" column, written as YYYY-MM-DD.
    path.parent.mkdir(parents=True, exist_ok=True)
    series.to_csv(path, index_label="month", date_format="%Y-%m-%d")
