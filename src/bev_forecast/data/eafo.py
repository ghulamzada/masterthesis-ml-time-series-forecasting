"""European Alternative Fuels Observatory (EAFO) registration data.

The thesis' multivariate dataset (``01_Multivariate_BEV_PKW_Dataset.csv``) is the monthly share of
battery-electric passenger cars (vehicle category M1, drive train ``BEV``) in all new M1
registrations of 33 European countries. EAFO publishes both inputs as Excel exports:

* ``Road - Registrations Data.xlsx``, sheet ``Registrations AF M1``: alternative-fuel registrations
  by country, drive train, brand and model, with one column per month (labelled ``31-1-2020``).
* ``Road - Registrations_total.xlsx``, sheet ``Reg_All_M1_M``: all M1 registrations per country.

This module ports the thesis extraction notebook (``EU-Daten Zusammenfassung.ipynb``): the exports
are reduced to a long table of monthly counts, from which the shares are computed exactly as in
the thesis (``round(bev / total * 100, 2)``).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd

BEV_SHEET = "Registrations AF M1"
TOTAL_SHEET = "Reg_All_M1_M"
COUNT_COLUMNS = ("month", "country", "bev_registrations", "total_registrations")


def _month_columns(columns: Iterable[object]) -> dict[object, pd.Timestamp]:
    """Map EAFO month labels such as ``31-1-2020`` (or real dates) to month-start timestamps."""
    months: dict[object, pd.Timestamp] = {}
    for column in columns:
        if isinstance(column, str):
            try:
                timestamp = pd.to_datetime(column, format="%d-%m-%Y")
            except ValueError:
                continue
        elif isinstance(column, pd.Timestamp):
            timestamp = column
        else:
            continue
        months[column] = timestamp.to_period("M").to_timestamp()
    return months


def _monthly_matrix(frame: pd.DataFrame, months: Mapping[object, pd.Timestamp]) -> pd.DataFrame:
    """Country x month matrix with month-start column labels."""
    return frame[list(months)].rename(columns=dict(months))


def eafo_counts_from_frames(bev_frame: pd.DataFrame, total_frame: pd.DataFrame) -> pd.DataFrame:
    """Reduce the two EAFO sheets to a long table of monthly BEV and total registrations.

    EAFO pads its exports with zero-valued future months; only months in which at least one
    country reports BEV registrations *and* a total is available are kept.
    """
    bev_rows = bev_frame[bev_frame["Drive Train"] == "BEV"]
    bev_months = _month_columns(bev_rows.columns)
    bev = _monthly_matrix(bev_rows.groupby("Country").sum(numeric_only=True), bev_months)
    bev = bev.loc[:, bev.sum(axis=0) > 0]

    total = _monthly_matrix(total_frame.set_index("Country"), _month_columns(total_frame.columns))

    months = bev.columns.intersection(total.columns).sort_values()
    countries = bev.index.intersection(total.index).sort_values()
    counts = pd.DataFrame(
        {
            "bev_registrations": bev.loc[countries, months].stack(),
            "total_registrations": total.loc[countries, months].stack(),
        }
    )
    counts.index = counts.index.set_names(["country", "month"])
    counts = counts.reset_index()[list(COUNT_COLUMNS)].astype(
        {"bev_registrations": "int64", "total_registrations": "int64"}
    )
    return counts.sort_values(["month", "country"], ignore_index=True)


def read_eafo_exports(bev_workbook: Path, total_workbook: Path) -> pd.DataFrame:
    """Read the EAFO Excel exports into a long table of monthly counts (see module docstring)."""
    bev_frame = pd.read_excel(bev_workbook, sheet_name=BEV_SHEET)
    total_frame = pd.read_excel(total_workbook, sheet_name=TOTAL_SHEET)
    return eafo_counts_from_frames(bev_frame, total_frame)


def load_eafo_counts(path: Path) -> pd.DataFrame:
    """Load a counts table written by :func:`save_eafo_counts`."""
    return pd.read_csv(path, parse_dates=["month"])


def save_eafo_counts(counts: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    counts.to_csv(path, index=False, date_format="%Y-%m-%d")


def compute_bev_shares(counts: pd.DataFrame, decimals: int = 2) -> pd.DataFrame:
    """Monthly BEV share in percent, one column per country (thesis definition)."""
    bev = counts.pivot(index="month", columns="country", values="bev_registrations")
    total = counts.pivot(index="month", columns="country", values="total_registrations")
    shares = (bev / total * 100).round(decimals)
    shares.columns.name = None
    shares.index = pd.DatetimeIndex(shares.index, freq="MS", name="month")
    return shares
