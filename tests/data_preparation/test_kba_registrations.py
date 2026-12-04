"""Tests of the KBA FZ28 parser and downloader in :mod:`bev_ml_forecast.data_preparation.kba_registrations`.

Downloads are tested against :class:`FakeKbaServer`, an in-memory stand-in for the KBA website,
so only the test marked ``online`` needs network access.
"""

from __future__ import annotations

import io
from collections.abc import Callable
from pathlib import Path

import httpx
import pandas as pd
import pytest

from bev_ml_forecast.data_preparation import kba_registrations

Fz28Factory = Callable[..., Path]


def test_parse_fz28_reads_the_monthly_passenger_car_block(
    tmp_path: Path, make_fz28_workbook: Fz28Factory
) -> None:
    """The parser reads the monthly passenger-car row, not the year-to-date block below it."""
    path = make_fz28_workbook(tmp_path / "fz28_2026_10.xlsx", "2026-10-01", total=254492, bev=94086)

    record = kba_registrations.parse_fz28(path)

    assert record.month == pd.Timestamp("2026-10-01")
    assert (record.total_registrations, record.bev_registrations) == (254492, 94086)
    # 94086 / 254492 = 36.97 %, the published share for October 2026.
    assert record.bev_share_pct == 36.97
    assert record.source_file == "fz28_2026_10.xlsx"


def test_parse_fz28_reads_a_dash_as_zero(tmp_path: Path, make_fz28_workbook: Fz28Factory) -> None:
    """The KBA writes "-" for zero; the parser turns it into the count 0."""
    path = make_fz28_workbook(tmp_path / "fz28_2021_01.xlsx", "2021-01-01", total=100, bev="-")

    assert kba_registrations.parse_fz28(path).bev_registrations == 0


def test_parse_fz28_rejects_a_month_contradicting_the_file_name(
    tmp_path: Path, make_fz28_workbook: Fz28Factory
) -> None:
    """A workbook named for September that reports October is rejected."""
    path = make_fz28_workbook(tmp_path / "fz28_2026_09.xlsx", "2026-10-01", total=100, bev=10)

    with pytest.raises(kba_registrations.KbaParseError, match="reports 2026-10"):
        kba_registrations.parse_fz28(path)


def test_parse_fz28_requires_the_summary_sheet(
    tmp_path: Path, make_fz28_workbook: Fz28Factory
) -> None:
    """A workbook without the sheet "FZ 28.1" is rejected with a message naming the sheet."""
    path = make_fz28_workbook(
        tmp_path / "fz28_2026_10.xlsx", "2026-10-01", total=100, bev=10, sheet="Other"
    )

    with pytest.raises(kba_registrations.KbaParseError, match=r"FZ 28\.1"):
        kba_registrations.parse_fz28(path)


def _fz28_workbook_bytes(factory: Fz28Factory, tmp_path: Path, month: pd.Timestamp) -> bytes:
    """Create an FZ28 workbook (1000 cars, 250 of them BEV) and return its file content.

    Args:
        factory: The workbook factory (fixture ``make_fz28_workbook``).
        tmp_path: Folder in which the workbook is created.
        month: Reporting month of the workbook.

    Returns:
        The bytes of the ``.xlsx`` file, as the KBA server would send them.
    """
    path = factory(
        tmp_path / "served" / kba_registrations.fz28_file_name(month),
        str(month),
        total=1000,
        bev=250,
    )
    return path.read_bytes()


class FakeKbaServer:
    """In-memory stand-in for the KBA website, used through ``httpx.MockTransport``.

    It serves the FZ28 product page, which links the workbooks of the given months, and the
    workbooks themselves. Every other URL returns 404. Workbook downloads are recorded so that
    tests can check which months were fetched.

    Attributes:
        factory: The workbook factory used to create the served workbooks.
        tmp_path: Folder in which the served workbooks are created.
        months: Months for which a workbook is published.
        serve_workbooks: ``True`` to serve real workbooks; ``False`` to serve an HTML page instead, as a
            blocking proxy would.
        downloads: Months (``YYYY-MM``) of all workbook requests, in request order.
    """

    def __init__(
        self,
        factory: Fz28Factory,
        tmp_path: Path,
        months: list[str],
        *,
        serve_workbooks: bool = True,
    ) -> None:
        """Set up the server.

        Args:
            factory: The workbook factory (fixture ``make_fz28_workbook``).
            tmp_path: Folder in which the served workbooks are created.
            months: Published months as ``YYYY-MM-DD``.
            serve_workbooks: ``False`` to answer workbook requests with an HTML page.
        """
        self.factory = factory
        self.tmp_path = tmp_path
        self.months = [pd.Timestamp(m) for m in months]
        self.serve_workbooks = serve_workbooks
        self.downloads: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Answer one HTTP request.

        Args:
            request: The request sent by the client under test.

        Returns:
            The product page, a workbook (or an HTML page if ``serve_workbooks`` is ``False``), or 404.
        """
        url = str(request.url)
        # Product page: each workbook is linked twice, like on the real page.
        if url == kba_registrations.PRODUCT_PAGE_URL:
            links = "".join(
                f'<a href="/x/{kba_registrations.fz28_file_name(m)}?v=2">x</a>' for m in self.months
            )
            return httpx.Response(200, text=f"<html>{links}{links}</html>")
        # Workbook download: record the month and send the file (or an HTML page).
        month = kba_registrations.month_from_file_name(url)
        if month in self.months:
            self.downloads.append(f"{month:%Y-%m}")
            body = (
                _fz28_workbook_bytes(self.factory, self.tmp_path, month)
                if self.serve_workbooks
                else b"<html>blocked</html>"
            )
            return httpx.Response(200, content=body)
        # Anything else does not exist.
        return httpx.Response(404)

    def client(self) -> httpx.Client:
        """Create an HTTP client whose requests are answered by this server.

        Returns:
            An ``httpx.Client`` that never touches the network.
        """
        return httpx.Client(transport=httpx.MockTransport(self))


def test_update_extract_downloads_only_missing_months(
    tmp_path: Path, make_fz28_workbook: Fz28Factory
) -> None:
    """With 2026-09 already in the extract, only 2026-10 is downloaded, cached and added."""
    # The server publishes September and October; the extract already contains September.
    server = FakeKbaServer(make_fz28_workbook, tmp_path, ["2026-09-01", "2026-10-01"])
    existing = kba_registrations.records_to_extract(
        [kba_registrations.Fz28Record(pd.Timestamp("2026-09-01"), 900, 300, "fz28_2026_09.xlsx")]
    )

    extract, months = kba_registrations.update_kba_extract(
        existing, tmp_path / "cache", server.client(), delay=0
    )

    assert server.downloads == ["2026-10"]
    assert months == [pd.Timestamp("2026-10-01")]
    # September keeps its existing row; October comes from the served workbook (250 BEV).
    assert extract["month"].tolist() == [pd.Timestamp("2026-09-01"), pd.Timestamp("2026-10-01")]
    assert extract["bev_registrations"].tolist() == [300, 250]
    assert (tmp_path / "cache" / "fz28_2026_10.xlsx").is_file()


def test_update_extract_reuses_cached_workbooks_and_refresh_replaces_rows(
    tmp_path: Path, make_fz28_workbook: Fz28Factory
) -> None:
    """A cached workbook is parsed without a download; ``refresh`` downloads and replaces it."""
    # The cache holds an October workbook with 100 BEV; the server's version has 250 BEV.
    cache = tmp_path / "cache"
    make_fz28_workbook(cache / "fz28_2026_10.xlsx", "2026-10-01", total=1000, bev=100)
    server = FakeKbaServer(make_fz28_workbook, tmp_path, ["2026-10-01"])

    # Without refresh: the cached workbook is used and nothing is downloaded.
    extract, _ = kba_registrations.update_kba_extract(
        kba_registrations.records_to_extract([]), cache, server.client(), delay=0
    )
    assert server.downloads == []
    assert extract["bev_registrations"].tolist() == [100]

    # With refresh: the workbook is downloaded again and its numbers replace the old row.
    refreshed, _ = kba_registrations.update_kba_extract(
        extract, cache, server.client(), refresh=True, delay=0
    )
    assert server.downloads == ["2026-10"]
    assert refreshed["bev_registrations"].tolist() == [250]


def test_download_rejects_responses_that_are_not_workbooks(
    tmp_path: Path, make_fz28_workbook: Fz28Factory
) -> None:
    """An HTML page (e.g. from a blocking proxy) instead of a workbook raises a download error."""
    server = FakeKbaServer(make_fz28_workbook, tmp_path, ["2026-10-01"], serve_workbooks=False)

    with pytest.raises(kba_registrations.KbaDownloadError, match="not an Excel workbook"):
        kba_registrations.download_fz28(pd.Timestamp("2026-10-01"), tmp_path, server.client())


def test_extract_round_trips_through_csv(tmp_path: Path) -> None:
    """Saving and loading the extract gives the same table; a missing file loads as empty."""
    extract = kba_registrations.records_to_extract(
        [
            kba_registrations.Fz28Record(
                pd.Timestamp("2021-01-01"), 169754, 16315, "fz28_2021_01.xlsx"
            )
        ]
    )
    path = tmp_path / "extract.csv"

    kba_registrations.save_kba_extract(extract, path)

    pd.testing.assert_frame_equal(kba_registrations.load_kba_extract(path), extract)
    assert kba_registrations.load_kba_extract(tmp_path / "missing.csv").empty


@pytest.mark.online
def test_real_kba_workbook_reproduces_the_thesis_value(tmp_path: Path) -> None:
    """The real FZ28 workbook for 2022-09 gives the thesis value of 19.74 % (needs network)."""
    with kba_registrations.make_kba_http_client() as client:
        path = kba_registrations.download_fz28(pd.Timestamp("2022-09-01"), tmp_path, client)

    assert kba_registrations.parse_fz28(path).bev_share_pct == 19.74


def test_fake_server_workbooks_are_valid_excel(
    tmp_path: Path, make_fz28_workbook: Fz28Factory
) -> None:
    """The fake server's workbooks are real Excel files with a cover sheet and "FZ 28.1"."""
    content = _fz28_workbook_bytes(make_fz28_workbook, tmp_path, pd.Timestamp("2026-10-01"))

    assert pd.ExcelFile(io.BytesIO(content)).sheet_names == ["Deckblatt", "FZ 28.1"]
