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

from bev_ml_forecast import __version__

# The KBA page that links all published FZ28 workbooks, and the URL pattern of one workbook.
PRODUCT_PAGE_URL = (
    "https://www.kba.de/DE/Statistik/Produktkatalog/produkte/Fahrzeuge/fz28/fz28_gentab.html"
)
DOWNLOAD_URL = (
    "https://www.kba.de/SharedDocs/Downloads/DE/Statistik/Fahrzeuge/FZ28/"
    "fz28_{year}_{month:02d}.xlsx?__blob=publicationFile"
)
# Identify the project to the KBA web server (polite scraping).
USER_AGENT = (
    f"bev-ml-forecast/{__version__} "
    "(+https://github.com/ghulamzada/masterthesis-ml-time-series-forecasting)"
)
# Columns of the extract table, in this order.
EXTRACT_COLUMNS = ("month", "total_registrations", "bev_registrations", "source_file")

# German month names -> month numbers, used to read labels such as "Oktober 2026".
_GERMAN_MONTHS = {
    name: number
    for number, name in enumerate(
        ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September",
         "Oktober", "November", "Dezember"],
        start=1,
    )
}  # fmt: skip
# "<Monat> <Jahr>" labels the reporting month; file names look like "fz28_2026_10.xlsx".
_REPORT_MONTH = re.compile(rf"^({'|'.join(_GERMAN_MONTHS)}) (\d{{4}})$")
_FILE_NAME = re.compile(r"fz28_(\d{4})_(\d{2})\.xlsx")
_SUMMARY_SHEET = re.compile(r"FZ\s*28\.1")


class KbaParseError(ValueError):
    """A workbook does not have the expected FZ28 layout."""


class KbaDownloadError(RuntimeError):
    """A KBA resource could not be downloaded."""


@dataclass(frozen=True)
class Fz28Record:
    """New passenger-car registrations of one month according to FZ28.

    Attributes:
        month: The reporting month (first day of the month).
        total_registrations: All newly registered passenger cars in that month.
        bev_registrations: Newly registered battery-electric passenger cars in that month.
        source_file: Name of the workbook the numbers were read from.
    """

    month: pd.Timestamp
    total_registrations: int
    bev_registrations: int
    source_file: str

    @property
    def bev_share_pct(self) -> float:
        """BEV share in percent, rounded to two decimals like the thesis dataset.

        Example:
            >>> record = Fz28Record(
            ...     pd.Timestamp("2022-09-01"), 224_816, 44_389, "fz28_2022_09.xlsx"
            ... )
            >>> record.bev_share_pct
            19.74
        """
        # Same formula and rounding as the thesis dataset.
        return float(np.round(self.bev_registrations / self.total_registrations * 100, 2))


def fz28_file_name(month: pd.Timestamp) -> str:
    """Return the KBA file name of a month's FZ28 workbook.

    Args:
        month: Any day of the month.

    Returns:
        The file name, e.g. ``fz28_2026_10.xlsx``.

    Example:
        >>> fz28_file_name(pd.Timestamp("2026-10-01"))
        'fz28_2026_10.xlsx'
    """
    # The KBA uses a zero-padded month number.
    return f"fz28_{month.year}_{month.month:02d}.xlsx"


def month_from_file_name(name: str) -> pd.Timestamp | None:
    """Read the month encoded in an FZ28 file name or URL.

    Args:
        name: A file name or URL that contains e.g. ``fz28_2026_10.xlsx``.

    Returns:
        The first day of the encoded month, or ``None`` if ``name`` contains no FZ28 file name.

    Example:
        >>> month_from_file_name("fz28_2026_10.xlsx")
        Timestamp('2026-10-01 00:00:00')
        >>> month_from_file_name("readme.txt") is None
        True
    """
    # search() also finds the file name inside a longer URL.
    match = _FILE_NAME.search(name)
    return pd.Timestamp(year=int(match[1]), month=int(match[2]), day=1) if match else None


# --- Parsing -------------------------------------------------------------------------------------


def _normalise_whitespace(value: object) -> object:
    r"""Normalise the whitespace in a table cell so that labels can be compared exactly.

    KBA labels contain line breaks and repeated spaces (``"Kraftfahrzeuge\ninsgesamt"``). These
    are collapsed into single spaces. Values that are not text are returned unchanged.

    Args:
        value: Content of one table cell.

    Returns:
        The cleaned text, or ``value`` itself if it is not a string.

    Example:
        >>> _normalise_whitespace("Kraftfahrzeuge\n  insgesamt ")
        'Kraftfahrzeuge insgesamt'
    """
    # Collapse any run of whitespace (including line breaks) into one space.
    return re.sub(r"\s+", " ", value).strip() if isinstance(value, str) else value


def _parse_registration_count(value: object, *, label: str) -> int:
    """Convert a table cell to a registration count.

    Text cells may contain thousands separators (``"1.234"``) or spaces, and the KBA writes a dash
    (``-`` or an en dash) for zero. Numeric cells are accepted if they hold a whole number.

    Args:
        value: Content of one table cell.
        label: Description of the cell, used in the error message.

    Returns:
        The count as an integer.

    Raises:
        KbaParseError: If the cell does not contain a count.

    Example:
        >>> _parse_registration_count("1.234", label="BEV")
        1234
        >>> _parse_registration_count("-", label="BEV")
        0
    """
    if isinstance(value, str):
        # Remove thousands separators and spaces, then accept dashes (zero) and plain digits.
        text = value.replace(".", "").replace(" ", "")
        if text in {"-", "\u2013"}:  # hyphen or en dash
            return 0
        if text.isdigit():
            return int(text)
    # Excel numbers may arrive as int or float; floats must be whole numbers.
    elif isinstance(value, int | np.integer) or (
        isinstance(value, float | np.floating) and float(value).is_integer()
    ):
        return int(value)
    # Anything else (e.g. a footnote or an empty cell) is a layout problem.
    raise KbaParseError(f"{label}: expected a count, found {value!r}")


def _find_column_by_header(cells: pd.DataFrame, header: str, *, max_rows: int = 30) -> int:
    """Find the column that contains a header label.

    Searches the first ``max_rows`` rows cell by cell, because the header rows of the KBA table
    are not at a fixed position.

    Args:
        cells: The sheet as a frame of cleaned cell values (no header row).
        header: Exact header text to look for, e.g. ``"Elektro (BEV)"``.
        max_rows: Number of rows at the top of the sheet to search.

    Returns:
        The zero-based position of the column.

    Raises:
        KbaParseError: If no cell in the searched rows equals ``header``.
    """
    # Scan the header area row by row and cell by cell.
    for row in cells.head(max_rows).itertuples(index=False):
        for column, value in enumerate(row):
            if value == header:
                return column
    raise KbaParseError(f"Column header {header!r} not found")


def _find_report_month(cells: pd.DataFrame) -> tuple[int, pd.Timestamp]:
    """Find the row and month of the sheet's first block, which is labelled e.g. ``Oktober 2026``.

    The year-to-date block further down (``Januar - Oktober 2026``) does not match the label
    pattern, so the monthly block is always found first.

    Args:
        cells: The sheet as a frame of cleaned cell values (no header row).

    Returns:
        The zero-based row of the label and the reporting month.

    Raises:
        KbaParseError: If no cell is labelled with a single month.
    """
    # The first "<Monat> <Jahr>" label marks the block of the reporting month.
    for row_number, row in enumerate(cells.itertuples(index=False)):
        for value in row:
            if isinstance(value, str) and (match := _REPORT_MONTH.match(value)):
                month = pd.Timestamp(year=int(match[2]), month=_GERMAN_MONTHS[match[1]], day=1)
                return row_number, month
    raise KbaParseError("Reporting month not found")


def parse_fz28(path: Path) -> Fz28Record:
    """Read the reporting month's passenger-car registrations from an FZ28 workbook.

    Steps:

    1. Open the summary sheet ``FZ 28.1`` and normalise the whitespace of all cells.
    2. Locate the columns "Kraftfahrzeuge insgesamt" (all vehicles) and "Elektro (BEV)" by
       their labels, so that layout changes between years do not break the parser.
    3. Find the reporting month and check it against the month in the file name.
    4. Read the first "Personenkraftwagen" row below the month label and check its counts.

    Args:
        path: An FZ28 workbook, usually named like ``fz28_2026_10.xlsx``.

    Returns:
        The passenger-car registrations of the reporting month.

    Raises:
        KbaParseError: If the workbook does not have the expected layout, reports another month
            than its file name or contains implausible counts.
    """
    # 1. Read the summary sheet as raw cells; its name may contain extra spaces.
    with pd.ExcelFile(path) as workbook:
        sheet = next((s for s in workbook.sheet_names if _SUMMARY_SHEET.fullmatch(s.strip())), None)
        if sheet is None:
            raise KbaParseError(f"{path.name}: sheet 'FZ 28.1' not found")
        cells = workbook.parse(sheet, header=None, dtype=object).map(_normalise_whitespace)

    # 2. + 3. Locate the columns by label, then the reporting month.
    total_column = _find_column_by_header(cells, "Kraftfahrzeuge insgesamt")
    bev_column = _find_column_by_header(cells, "Elektro (BEV)")
    month_row, month = _find_report_month(cells)
    # A workbook named fz28_2026_09.xlsx must report September 2026.
    expected_month = month_from_file_name(path.name)
    if expected_month is not None and expected_month != month:
        raise KbaParseError(f"{path.name}: the workbook reports {month:%Y-%m}")

    # 4. The first passenger-car row below the month label belongs to the reporting month.
    car_rows = [
        row
        for row in range(month_row + 1, len(cells))
        if "Personenkraftwagen" in cells.iloc[row].tolist()
    ]
    if not car_rows:
        raise KbaParseError(f"{path.name}: row 'Personenkraftwagen' not found")
    total = _parse_registration_count(
        cells.iat[car_rows[0], total_column], label=f"{path.name} total"
    )
    bev = _parse_registration_count(cells.iat[car_rows[0], bev_column], label=f"{path.name} BEV")
    # Sanity check: there must be registrations, and BEV are a subset of all cars.
    if total == 0 or bev > total:
        raise KbaParseError(f"{path.name}: implausible counts (total={total}, BEV={bev})")
    return Fz28Record(month, total, bev, path.name)


def parse_fz28_directory(directory: Path) -> list[Fz28Record]:
    """Parse every ``fz28_*.xlsx`` workbook in a directory.

    Args:
        directory: Folder with FZ28 workbooks, e.g. the download cache ``data/external/kba/``.

    Returns:
        One record per workbook, in file-name (and therefore month) order.

    Raises:
        KbaParseError: If a workbook does not have the expected layout.
    """
    # Sorting the file names sorts the records by month (fz28_YYYY_MM.xlsx).
    return [parse_fz28(path) for path in sorted(directory.glob("fz28_*.xlsx"))]


# --- Downloading ---------------------------------------------------------------------------------


def make_kba_http_client(timeout: float = 60.0) -> httpx.Client:
    """Create an HTTP client that identifies this project to the KBA web server.

    Args:
        timeout: Timeout in seconds for each request.

    Returns:
        A client with the project's User-Agent that follows redirects. Use it as a context
        manager so that its connections are closed.
    """
    # A descriptive User-Agent lets the KBA see who is downloading and why.
    return httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=timeout, follow_redirects=True)


def _get_with_retries(
    client: httpx.Client, url: str, *, attempts: int = 3, backoff: float = 2.0
) -> httpx.Response:
    """Send a GET request and retry on network or HTTP errors.

    The waiting time grows linearly with each failed attempt (``backoff * attempt`` seconds), to
    get past short outages without hammering the server.

    Args:
        client: The HTTP client to use (see :func:`make_kba_http_client`).
        url: The URL to fetch.
        attempts: Maximum number of attempts.
        backoff: Seconds to wait after the first failure; multiplied by the attempt number.

    Returns:
        The first successful response (status code 2xx).

    Raises:
        KbaDownloadError: If every attempt failed.
    """
    for attempt in range(1, attempts + 1):
        # Treat 4xx/5xx status codes like network errors.
        try:
            response = client.get(url)
            response.raise_for_status()
        except httpx.HTTPError as error:
            # Give up after the last attempt; otherwise wait a little longer each time.
            if attempt == attempts:
                raise KbaDownloadError(f"GET {url} failed: {error}") from error
            time.sleep(backoff * attempt)
        else:
            return response
    raise KbaDownloadError(f"GET {url} failed")  # pragma: no cover - loop always returns or raises


def discover_fz28_months(client: httpx.Client) -> list[pd.Timestamp]:
    """List the months for which the KBA product page currently offers an FZ28 workbook.

    The product page links every workbook by its file name (``fz28_YYYY_MM.xlsx``). The months
    are read from these links; links that appear several times are counted once.

    Args:
        client: The HTTP client to use (see :func:`make_kba_http_client`).

    Returns:
        The available months in ascending order.

    Raises:
        KbaDownloadError: If the page cannot be fetched or links no workbook at all.
    """
    # Collect the months of all workbook links on the page (a set removes duplicates).
    page = _get_with_retries(client, PRODUCT_PAGE_URL).text
    months = {pd.Timestamp(year=int(y), month=int(m), day=1) for y, m in _FILE_NAME.findall(page)}
    # No links at all means the page layout changed or the request was blocked.
    if not months:
        raise KbaDownloadError(f"No FZ28 workbooks found on {PRODUCT_PAGE_URL}")
    return sorted(months)


def download_fz28(month: pd.Timestamp, directory: Path, client: httpx.Client) -> Path:
    """Download a month's FZ28 workbook into a directory, replacing an existing file.

    The response is written to a temporary ``.part`` file first and then renamed. An interrupted
    download therefore never leaves a broken workbook behind.

    Args:
        month: The month to download.
        directory: Target folder, e.g. the download cache ``data/external/kba/``.
        client: The HTTP client to use (see :func:`make_kba_http_client`).

    Returns:
        The path of the downloaded workbook.

    Raises:
        KbaDownloadError: If the download fails or does not return an Excel workbook.
    """
    # Excel workbooks are ZIP files, which start with the bytes "PK".
    response = _get_with_retries(client, DOWNLOAD_URL.format(year=month.year, month=month.month))
    if not response.content.startswith(b"PK"):
        raise KbaDownloadError(f"FZ28 {month:%Y-%m}: the response is not an Excel workbook")
    # Write to a temporary file, then rename it in one step.
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / fz28_file_name(month)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(response.content)
    partial.replace(path)
    return path


# --- Extract table -------------------------------------------------------------------------------


def records_to_extract(records: Iterable[Fz28Record]) -> pd.DataFrame:
    """Convert FZ28 records to the extract table.

    Args:
        records: Records in any order.

    Returns:
        A table with the columns of :data:`EXTRACT_COLUMNS` (integer counts), sorted by month.
        It has these columns even if ``records`` is empty.
    """
    # One row per record, in the column order of the extract table.
    rows = [(r.month, r.total_registrations, r.bev_registrations, r.source_file) for r in records]
    frame = pd.DataFrame(rows, columns=list(EXTRACT_COLUMNS))
    # Fix the dtypes explicitly, so that an empty table has the same dtypes as a full one.
    frame["month"] = pd.to_datetime(frame["month"])
    return frame.astype({"total_registrations": "int64", "bev_registrations": "int64"}).sort_values(
        "month", ignore_index=True
    )


def merge_records_into_extract(
    extract: pd.DataFrame, records: Iterable[Fz28Record]
) -> pd.DataFrame:
    """Add records to the extract table; a new record replaces an existing row of the same month.

    Args:
        extract: The current extract table.
        records: New or corrected records, e.g. from freshly downloaded workbooks.

    Returns:
        The merged extract table, sorted by month.
    """
    # Index the new records by month (a later record wins over an earlier one).
    new = {record.month: record for record in records}
    # Keep the existing rows whose month is not replaced by a new record.
    existing = [
        Fz28Record(row.month, row.total_registrations, row.bev_registrations, row.source_file)
        for row in extract.itertuples(index=False)
        if row.month not in new
    ]
    return records_to_extract([*existing, *new.values()])


def load_kba_extract(path: Path) -> pd.DataFrame:
    """Load the extract table, or return an empty one if the file does not exist yet.

    Args:
        path: CSV file written by :func:`save_kba_extract`.

    Returns:
        The extract table (see :func:`records_to_extract`).
    """
    # A missing file is not an error: the first update starts from an empty table.
    if not path.exists():
        return records_to_extract([])
    frame = pd.read_csv(path, parse_dates=["month"])
    return frame.astype({"total_registrations": "int64", "bev_registrations": "int64"})


def save_kba_extract(extract: pd.DataFrame, path: Path) -> None:
    """Write the extract table to CSV, creating the parent folder if necessary.

    Args:
        extract: The extract table (see :func:`records_to_extract`).
        path: Target CSV file.
    """
    # Months are written as YYYY-MM-DD, the format used by all CSV files of the project.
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
    """Add all published months that are missing from the extract (all months if ``refresh``).

    Steps:

    1. Ask the KBA product page which months are published.
    2. Keep the months that are not in ``extract`` yet (all of them with ``refresh``).
    3. For each month, reuse the workbook in ``cache_dir`` or download it (always with
       ``refresh``), waiting ``delay`` seconds between downloads to be gentle on the server.
    4. Parse the workbooks and merge the records into the extract.

    Args:
        extract: The current extract table.
        cache_dir: Download cache, e.g. ``data/external/kba/``.
        client: The HTTP client to use (see :func:`make_kba_http_client`).
        refresh: Re-download and re-parse every published month, to pick up KBA corrections.
        delay: Seconds to wait between two downloads.
        on_download: Optional callback, called with the month after each download (e.g. to
            print progress).

    Returns:
        The updated extract and the months that were added or refreshed.

    Raises:
        KbaDownloadError: If the product page or a workbook cannot be downloaded.
        KbaParseError: If a workbook does not have the expected layout.
    """
    # 1. + 2. Months that are published but not yet in the extract.
    known = set(extract["month"])
    months = [m for m in discover_fz28_months(client) if refresh or m not in known]
    records, downloaded = [], 0
    for month in months:
        # 3. Download only if needed; pause between downloads (not before the first one).
        path = cache_dir / fz28_file_name(month)
        if refresh or not path.exists():
            if downloaded and delay:
                time.sleep(delay)
            path = download_fz28(month, cache_dir, client)
            downloaded += 1
            if on_download is not None:
                on_download(month)
        # 4. Parse the cached or freshly downloaded workbook.
        records.append(parse_fz28(path))
    return merge_records_into_extract(extract, records), months
