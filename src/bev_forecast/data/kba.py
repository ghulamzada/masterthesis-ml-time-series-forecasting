"""Monthly registration statistic FZ28 of the Kraftfahrt-Bundesamt (KBA).

The KBA publishes *FZ28 - Neuzulassungen von Kraftfahrzeugen mit alternativem Antrieb -
Monatsergebnisse* as one Excel workbook per month. Sheet ``FZ 28.1`` lists, for the reporting month,
the newly registered passenger cars ("Personenkraftwagen") in total and with battery-electric drive
("Elektro (BEV)"). Their ratio is the BEV share used throughout this project. It matches the thesis
dataset in every overlapping month.

Data licence: © Kraftfahrt-Bundesamt, Flensburg; Datenlizenz Deutschland - Namensnennung 2.0.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from bev_forecast import __version__

PRODUCT_PAGE_URL = (
    "https://www.kba.de/DE/Statistik/Produktkatalog/produkte/Fahrzeuge/fz28/fz28_gentab.html"
)
DOWNLOAD_URL = (
    "https://www.kba.de/SharedDocs/Downloads/DE/Statistik/Fahrzeuge/FZ28/"
    "fz28_{year}_{month:02d}.xlsx?__blob=publicationFile"
)
USER_AGENT = (
    f"bev-forecast/{__version__} (+https://github.com/ghulamzada/masterthesis-time-series-analysis)"
)
EXTRACT_COLUMNS = ("month", "total_registrations", "bev_registrations", "source_file")

_GERMAN_MONTHS = {
    name: number
    for number, name in enumerate(
        ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September",
         "Oktober", "November", "Dezember"],
        start=1,
    )
}  # fmt: skip
_REPORT_MONTH = re.compile(rf"^({'|'.join(_GERMAN_MONTHS)}) (\d{{4}})$")
_FILE_NAME = re.compile(r"fz28_(\d{4})_(\d{2})\.xlsx")
_SUMMARY_SHEET = re.compile(r"FZ\s*28\.1")


class KbaParseError(ValueError):
    """A workbook does not have the expected FZ28 layout."""


class KbaDownloadError(RuntimeError):
    """A KBA resource could not be downloaded."""


@dataclass(frozen=True)
class Fz28Record:
    """New passenger-car registrations of one month according to FZ28."""

    month: pd.Timestamp
    total_registrations: int
    bev_registrations: int
    source_file: str

    @property
    def bev_share_pct(self) -> float:
        """BEV share in percent, rounded to two decimals like the thesis dataset."""
        return float(np.round(self.bev_registrations / self.total_registrations * 100, 2))


def fz28_file_name(month: pd.Timestamp) -> str:
    return f"fz28_{month.year}_{month.month:02d}.xlsx"


def month_from_file_name(name: str) -> pd.Timestamp | None:
    """The month encoded in a file name such as ``fz28_2026_10.xlsx``."""
    match = _FILE_NAME.search(name)
    return pd.Timestamp(year=int(match[1]), month=int(match[2]), day=1) if match else None


# --- Parsing -------------------------------------------------------------------------------------


def _clean(value: object) -> object:
    return re.sub(r"\s+", " ", value).strip() if isinstance(value, str) else value


def _to_count(value: object, *, label: str) -> int:
    """Convert a table cell to a count; KBA writes ``-`` for zero."""
    if isinstance(value, str):
        text = value.replace(".", "").replace(" ", "")
        if text in {"-", "\u2013"}:  # hyphen or en dash
            return 0
        if text.isdigit():
            return int(text)
    elif isinstance(value, int | np.integer) or (
        isinstance(value, float | np.floating) and float(value).is_integer()
    ):
        return int(value)
    raise KbaParseError(f"{label}: expected a count, found {value!r}")


def _find_column(cells: pd.DataFrame, header: str, *, max_rows: int = 30) -> int:
    for row in cells.head(max_rows).itertuples(index=False):
        for column, value in enumerate(row):
            if value == header:
                return column
    raise KbaParseError(f"Column header {header!r} not found")


def _find_report_month(cells: pd.DataFrame) -> tuple[int, pd.Timestamp]:
    """Row and month of the first block, which is labelled e.g. ``Oktober 2026``.

    The year-to-date block below it (``Januar - Oktober 2026``) does not match.
    """
    for row_number, row in enumerate(cells.itertuples(index=False)):
        for value in row:
            if isinstance(value, str) and (match := _REPORT_MONTH.match(value)):
                month = pd.Timestamp(year=int(match[2]), month=_GERMAN_MONTHS[match[1]], day=1)
                return row_number, month
    raise KbaParseError("Reporting month not found")


def parse_fz28(path: Path) -> Fz28Record:
    """Read the reporting month's passenger-car registrations from an FZ28 workbook."""
    with pd.ExcelFile(path) as workbook:
        sheet = next((s for s in workbook.sheet_names if _SUMMARY_SHEET.fullmatch(s.strip())), None)
        if sheet is None:
            raise KbaParseError(f"{path.name}: sheet 'FZ 28.1' not found")
        cells = workbook.parse(sheet, header=None, dtype=object).map(_clean)

    total_column = _find_column(cells, "Kraftfahrzeuge insgesamt")
    bev_column = _find_column(cells, "Elektro (BEV)")
    month_row, month = _find_report_month(cells)
    expected_month = month_from_file_name(path.name)
    if expected_month is not None and expected_month != month:
        raise KbaParseError(f"{path.name}: the workbook reports {month:%Y-%m}")

    car_rows = [
        row
        for row in range(month_row + 1, len(cells))
        if "Personenkraftwagen" in cells.iloc[row].tolist()
    ]
    if not car_rows:
        raise KbaParseError(f"{path.name}: row 'Personenkraftwagen' not found")
    total = _to_count(cells.iat[car_rows[0], total_column], label=f"{path.name} total")
    bev = _to_count(cells.iat[car_rows[0], bev_column], label=f"{path.name} BEV")
    if total == 0 or bev > total:
        raise KbaParseError(f"{path.name}: implausible counts (total={total}, BEV={bev})")
    return Fz28Record(month, total, bev, path.name)


def parse_directory(directory: Path) -> list[Fz28Record]:
    """Parse every ``fz28_YYYY_MM.xlsx`` workbook in ``directory``."""
    return [parse_fz28(path) for path in sorted(directory.glob("fz28_*.xlsx"))]


# --- Downloading ---------------------------------------------------------------------------------


def make_client(timeout: float = 60.0) -> httpx.Client:
    """HTTP client identifying this project to the KBA web server."""
    return httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=timeout, follow_redirects=True)


def _get(
    client: httpx.Client, url: str, *, attempts: int = 3, backoff: float = 2.0
) -> httpx.Response:
    for attempt in range(1, attempts + 1):
        try:
            response = client.get(url)
            response.raise_for_status()
        except httpx.HTTPError as error:
            if attempt == attempts:
                raise KbaDownloadError(f"GET {url} failed: {error}") from error
            time.sleep(backoff * attempt)
        else:
            return response
    raise KbaDownloadError(f"GET {url} failed")  # pragma: no cover - loop always returns or raises


def discover_fz28_months(client: httpx.Client) -> list[pd.Timestamp]:
    """Months for which the KBA product page currently offers an FZ28 workbook."""
    page = _get(client, PRODUCT_PAGE_URL).text
    months = {pd.Timestamp(year=int(y), month=int(m), day=1) for y, m in _FILE_NAME.findall(page)}
    if not months:
        raise KbaDownloadError(f"No FZ28 workbooks found on {PRODUCT_PAGE_URL}")
    return sorted(months)


def download_fz28(month: pd.Timestamp, directory: Path, client: httpx.Client) -> Path:
    """Download the FZ28 workbook of ``month`` into ``directory`` (replacing an existing file)."""
    response = _get(client, DOWNLOAD_URL.format(year=month.year, month=month.month))
    if not response.content.startswith(b"PK"):
        raise KbaDownloadError(f"FZ28 {month:%Y-%m}: the response is not an Excel workbook")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / fz28_file_name(month)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(response.content)
    partial.replace(path)
    return path


# --- Extract table -------------------------------------------------------------------------------


def records_to_frame(records: Iterable[Fz28Record]) -> pd.DataFrame:
    rows = [(r.month, r.total_registrations, r.bev_registrations, r.source_file) for r in records]
    frame = pd.DataFrame(rows, columns=list(EXTRACT_COLUMNS))
    frame["month"] = pd.to_datetime(frame["month"])
    return frame.astype({"total_registrations": "int64", "bev_registrations": "int64"}).sort_values(
        "month", ignore_index=True
    )


def merge_records(extract: pd.DataFrame, records: Iterable[Fz28Record]) -> pd.DataFrame:
    """Add ``records`` to ``extract``; a new record replaces an existing row of the same month."""
    new = {record.month: record for record in records}
    existing = [
        Fz28Record(row.month, row.total_registrations, row.bev_registrations, row.source_file)
        for row in extract.itertuples(index=False)
        if row.month not in new
    ]
    return records_to_frame([*existing, *new.values()])


def load_kba_extract(path: Path) -> pd.DataFrame:
    """Load the extract table, or return an empty one if it does not exist yet."""
    if not path.exists():
        return records_to_frame([])
    frame = pd.read_csv(path, parse_dates=["month"])
    return frame.astype({"total_registrations": "int64", "bev_registrations": "int64"})


def save_kba_extract(extract: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    extract.to_csv(path, index=False, date_format="%Y-%m-%d")


def update_kba_extract(
    extract: pd.DataFrame,
    cache_dir: Path,
    client: httpx.Client,
    *,
    refresh: bool = False,
    delay: float = 1.0,
    on_download: Callable[[pd.Timestamp], None] | None = None,
) -> tuple[pd.DataFrame, list[pd.Timestamp]]:
    """Add all published months that are missing from ``extract`` (all months if ``refresh``).

    Workbooks already in ``cache_dir`` are reused unless ``refresh`` is set. Downloads are spaced
    by ``delay`` seconds to be gentle on the KBA server.

    Returns:
        The updated extract and the months that were added or refreshed.
    """
    known = set(extract["month"])
    months = [m for m in discover_fz28_months(client) if refresh or m not in known]
    records, downloaded = [], 0
    for month in months:
        path = cache_dir / fz28_file_name(month)
        if refresh or not path.exists():
            if downloaded and delay:
                time.sleep(delay)
            path = download_fz28(month, cache_dir, client)
            downloaded += 1
            if on_download is not None:
                on_download(month)
        records.append(parse_fz28(path))
    return merge_records(extract, records), months
