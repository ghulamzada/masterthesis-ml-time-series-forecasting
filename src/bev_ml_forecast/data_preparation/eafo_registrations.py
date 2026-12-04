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

# Sheet names in the two EAFO Excel exports.
BEV_SHEET = "Registrations AF M1"
TOTAL_SHEET = "Reg_All_M1_M"
# Columns of the long counts table, in this order.
COUNT_COLUMNS = ("month", "country", "bev_registrations", "total_registrations")


def _parse_month_columns(columns: Iterable[object]) -> dict[object, pd.Timestamp]:
    """Map EAFO month labels to month-start timestamps.

    EAFO labels each month column with the month's last day, e.g. ``31-1-2020``. Depending on how
    the export is read, the label is a string or already a timestamp. Both forms are converted to
    the first day of the month; all other columns (``Country``, ``Brand``, ...) are skipped.

    Args:
        columns: Column labels of an EAFO sheet.

    Returns:
        A mapping from each month column label to the first day of that month, in column order.

    Example:
        >>> _parse_month_columns(["Country", "31-1-2020", "29-2-2020"])
        {'31-1-2020': Timestamp('2020-01-01 00:00:00'),
         '29-2-2020': Timestamp('2020-02-01 00:00:00')}
    """
    months: dict[object, pd.Timestamp] = {}
    for column in columns:
        # Labels such as "31-1-2020" are parsed; text that is not a date is skipped.
        if isinstance(column, str):
            try:
                timestamp = pd.to_datetime(column, format="%d-%m-%Y")
            except ValueError:
                continue
        # Excel dates may already be parsed into timestamps.
        elif isinstance(column, pd.Timestamp):
            timestamp = column
        else:
            continue
        # Normalise the month's last day to its first day (the project-wide convention).
        months[column] = timestamp.to_period("M").to_timestamp()
    return months


def _country_by_month_matrix(
    frame: pd.DataFrame, months: Mapping[object, pd.Timestamp]
) -> pd.DataFrame:
    """Select the month columns of a frame and relabel them with month-start timestamps.

    Args:
        frame: A frame indexed by country with EAFO month columns.
        months: Mapping from the month column labels to timestamps (see :func:`_parse_month_columns`).

    Returns:
        A country x month matrix whose column labels are month-start timestamps.
    """
    # Keep only the month columns, then rename them to timestamps.
    return frame[list(months)].rename(columns=dict(months))


def eafo_counts_from_sheets(bev_frame: pd.DataFrame, total_frame: pd.DataFrame) -> pd.DataFrame:
    """Reduce the two EAFO sheets to a long table of monthly BEV and total registrations.

    Steps:

    1. Keep the BEV rows of the alternative-fuels sheet and sum them per country (the sheet has
       one row per brand and model).
    2. Drop months in which no country reports a BEV registration: EAFO pads its exports with
       zero-valued future months.
    3. Keep the months and countries present in both sheets, and stack them into one row per
       ``(month, country)``.

    Args:
        bev_frame: Sheet ``Registrations AF M1`` of ``Road - Registrations Data.xlsx``.
        total_frame: Sheet ``Reg_All_M1_M`` of ``Road - Registrations_total.xlsx``.

    Returns:
        A table with the columns ``month``, ``country``, ``bev_registrations`` and
        ``total_registrations``, sorted by month and country.
    """
    # 1. BEV registrations per country and month (summed over brands and models).
    bev_rows = bev_frame[bev_frame["Drive Train"] == "BEV"]
    bev_months = _parse_month_columns(bev_rows.columns)
    bev = _country_by_month_matrix(bev_rows.groupby("Country").sum(numeric_only=True), bev_months)
    # 2. Drop the zero-padded future months.
    bev = bev.loc[:, bev.sum(axis=0) > 0]

    # Total M1 registrations per country and month.
    total = _country_by_month_matrix(
        total_frame.set_index("Country"), _parse_month_columns(total_frame.columns)
    )

    # 3. Align both matrices on the months and countries they share.
    months = bev.columns.intersection(total.columns).sort_values()
    countries = bev.index.intersection(total.index).sort_values()
    counts = pd.DataFrame(
        {
            "bev_registrations": bev.loc[countries, months].stack(),
            "total_registrations": total.loc[countries, months].stack(),
        }
    )
    # Turn the (country, month) index into columns with integer counts.
    counts.index = counts.index.set_names(["country", "month"])
    counts = counts.reset_index()[list(COUNT_COLUMNS)].astype(
        {"bev_registrations": "int64", "total_registrations": "int64"}
    )
    return counts.sort_values(["month", "country"], ignore_index=True)


def read_eafo_exports(bev_workbook: Path, total_workbook: Path) -> pd.DataFrame:
    """Read the EAFO Excel exports into a long table of monthly counts.

    Args:
        bev_workbook: The export ``Road - Registrations Data.xlsx``.
        total_workbook: The export ``Road - Registrations_total.xlsx``.

    Returns:
        The counts table described in :func:`eafo_counts_from_sheets`.
    """
    # Read the one relevant sheet of each workbook ...
    bev_frame = pd.read_excel(bev_workbook, sheet_name=BEV_SHEET)
    total_frame = pd.read_excel(total_workbook, sheet_name=TOTAL_SHEET)
    # ... and reduce both to monthly counts per country.
    return eafo_counts_from_sheets(bev_frame, total_frame)


def load_eafo_counts(path: Path) -> pd.DataFrame:
    """Load a counts table written by :func:`save_eafo_counts`.

    Args:
        path: CSV file with the columns listed in :data:`COUNT_COLUMNS`.

    Returns:
        The counts table with ``month`` parsed as timestamps.
    """
    # Parse the month column so that it matches the in-memory table.
    return pd.read_csv(path, parse_dates=["month"])


def save_eafo_counts(counts: pd.DataFrame, path: Path) -> None:
    """Write a counts table to CSV, creating the parent folder if necessary.

    Args:
        counts: The counts table described in :func:`eafo_counts_from_sheets`.
        path: Target CSV file.
    """
    # Months are written as YYYY-MM-DD, the format used by all CSV files of the project.
    path.parent.mkdir(parents=True, exist_ok=True)
    counts.to_csv(path, index=False, date_format="%Y-%m-%d")


def compute_bev_shares(counts: pd.DataFrame, decimals: int = 2) -> pd.DataFrame:
    """Compute the monthly BEV share in percent per country (thesis definition).

    The share is ``round(bev_registrations / total_registrations * 100, decimals)``, which
    reproduces ``01_Multivariate_BEV_PKW_Dataset.csv`` exactly.

    Args:
        counts: The counts table described in :func:`eafo_counts_from_sheets`.
        decimals: Number of decimals to round the shares to.

    Returns:
        A frame indexed by month (frequency ``MS``) with one column per country.
    """
    # Pivot the long table into month x country matrices of BEV and total registrations.
    bev = counts.pivot(index="month", columns="country", values="bev_registrations")
    total = counts.pivot(index="month", columns="country", values="total_registrations")
    # The share in percent, rounded like the thesis dataset.
    shares = (bev / total * 100).round(decimals)
    # Same layout as the thesis CSV: plain country columns and a monthly index.
    shares.columns.name = None
    shares.index = pd.DatetimeIndex(shares.index, freq="MS", name="month")
    return shares
