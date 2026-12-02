"""Germany's monthly BEV share from 2017 to the latest KBA publication.

The series combines the thesis dataset (2017-01 to 2022-09) with the KBA FZ28 extract (2021-01
onwards): KBA is used wherever it is available, the thesis dataset fills the other months.
Overlapping months must agree exactly.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bev_forecast.data.datasets import TARGET, DataValidationError, to_monthly_index

SOURCE_THESIS = "thesis"
SOURCE_KBA = "kba_fz28"


def kba_bev_share(extract: pd.DataFrame) -> pd.Series:
    """BEV share in percent per month from the KBA extract, rounded like the thesis dataset."""
    shares = (extract["bev_registrations"] / extract["total_registrations"] * 100).round(2)
    return pd.Series(shares.to_numpy(), index=to_monthly_index(extract["month"]), name=TARGET)


def overlap_mismatches(thesis: pd.Series, kba: pd.Series, tolerance: float = 1e-9) -> pd.DataFrame:
    """Months in which both sources exist but differ by more than ``tolerance`` percentage points."""
    common = thesis.index.intersection(kba.index)
    comparison = pd.DataFrame({"thesis": thesis.loc[common], "kba": kba.loc[common]})
    return comparison[(comparison["thesis"] - comparison["kba"]).abs() > tolerance]


def build_germany_series(
    thesis: pd.Series, extract: pd.DataFrame, *, tolerance: float = 1e-9
) -> pd.DataFrame:
    """Combine the thesis series and the KBA extract into one gap-free monthly series.

    Raises:
        DataValidationError: if the sources disagree in an overlapping month or leave a gap.
    """
    frames = []
    thesis_only = thesis
    if not extract.empty:
        kba = kba_bev_share(extract)
        mismatches = overlap_mismatches(thesis, kba, tolerance)
        if not mismatches.empty:
            raise DataValidationError(f"KBA FZ28 and the thesis dataset disagree:\n{mismatches}")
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
    series = pd.concat(frames).sort_index()
    series.index = to_monthly_index(series.index)
    return series.astype(
        {"bev_registrations": "Int64", "total_registrations": "Int64", "source": "string"}
    )[[TARGET, "bev_registrations", "total_registrations", "source"]]


def save_germany_series(series: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    series.to_csv(path, index_label="month", date_format="%Y-%m-%d")
