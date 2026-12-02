from __future__ import annotations

import io
from collections.abc import Callable
from pathlib import Path

import httpx
import pandas as pd
import pytest

from bev_forecast.data import kba

Fz28Factory = Callable[..., Path]


def test_parse_fz28_reads_the_monthly_passenger_car_block(
    tmp_path: Path, make_fz28_workbook: Fz28Factory
) -> None:
    path = make_fz28_workbook(tmp_path / "fz28_2026_10.xlsx", "2026-10-01", total=254492, bev=94086)

    record = kba.parse_fz28(path)

    assert record.month == pd.Timestamp("2026-10-01")
    assert (record.total_registrations, record.bev_registrations) == (254492, 94086)
    assert record.bev_share_pct == 36.97
    assert record.source_file == "fz28_2026_10.xlsx"


def test_parse_fz28_reads_a_dash_as_zero(tmp_path: Path, make_fz28_workbook: Fz28Factory) -> None:
    path = make_fz28_workbook(tmp_path / "fz28_2021_01.xlsx", "2021-01-01", total=100, bev="-")

    assert kba.parse_fz28(path).bev_registrations == 0


def test_parse_fz28_rejects_a_month_contradicting_the_file_name(
    tmp_path: Path, make_fz28_workbook: Fz28Factory
) -> None:
    path = make_fz28_workbook(tmp_path / "fz28_2026_09.xlsx", "2026-10-01", total=100, bev=10)

    with pytest.raises(kba.KbaParseError, match="reports 2026-10"):
        kba.parse_fz28(path)


def test_parse_fz28_requires_the_summary_sheet(
    tmp_path: Path, make_fz28_workbook: Fz28Factory
) -> None:
    path = make_fz28_workbook(
        tmp_path / "fz28_2026_10.xlsx", "2026-10-01", total=100, bev=10, sheet="Other"
    )

    with pytest.raises(kba.KbaParseError, match=r"FZ 28\.1"):
        kba.parse_fz28(path)


def _workbook_bytes(factory: Fz28Factory, tmp_path: Path, month: pd.Timestamp) -> bytes:
    path = factory(tmp_path / "served" / kba.fz28_file_name(month), str(month), total=1000, bev=250)
    return path.read_bytes()


class FakeKbaServer:
    """Serves the FZ28 product page and workbooks for the given months; records requests."""

    def __init__(
        self, factory: Fz28Factory, tmp_path: Path, months: list[str], *, workbook: bool = True
    ) -> None:
        self.factory = factory
        self.tmp_path = tmp_path
        self.months = [pd.Timestamp(m) for m in months]
        self.workbook = workbook
        self.downloads: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == kba.PRODUCT_PAGE_URL:
            links = "".join(f'<a href="/x/{kba.fz28_file_name(m)}?v=2">x</a>' for m in self.months)
            return httpx.Response(200, text=f"<html>{links}{links}</html>")
        month = kba.month_from_file_name(url)
        if month in self.months:
            self.downloads.append(f"{month:%Y-%m}")
            body = (
                _workbook_bytes(self.factory, self.tmp_path, month)
                if self.workbook
                else b"<html>blocked</html>"
            )
            return httpx.Response(200, content=body)
        return httpx.Response(404)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self))


def test_update_extract_downloads_only_missing_months(
    tmp_path: Path, make_fz28_workbook: Fz28Factory
) -> None:
    server = FakeKbaServer(make_fz28_workbook, tmp_path, ["2026-09-01", "2026-10-01"])
    existing = kba.records_to_frame(
        [kba.Fz28Record(pd.Timestamp("2026-09-01"), 900, 300, "fz28_2026_09.xlsx")]
    )

    extract, months = kba.update_kba_extract(existing, tmp_path / "cache", server.client(), delay=0)

    assert server.downloads == ["2026-10"]
    assert months == [pd.Timestamp("2026-10-01")]
    assert extract["month"].tolist() == [pd.Timestamp("2026-09-01"), pd.Timestamp("2026-10-01")]
    assert extract["bev_registrations"].tolist() == [300, 250]
    assert (tmp_path / "cache" / "fz28_2026_10.xlsx").is_file()


def test_update_extract_reuses_cached_workbooks_and_refresh_replaces_rows(
    tmp_path: Path, make_fz28_workbook: Fz28Factory
) -> None:
    cache = tmp_path / "cache"
    make_fz28_workbook(cache / "fz28_2026_10.xlsx", "2026-10-01", total=1000, bev=100)
    server = FakeKbaServer(make_fz28_workbook, tmp_path, ["2026-10-01"])

    extract, _ = kba.update_kba_extract(kba.records_to_frame([]), cache, server.client(), delay=0)
    assert server.downloads == []
    assert extract["bev_registrations"].tolist() == [100]

    refreshed, _ = kba.update_kba_extract(extract, cache, server.client(), refresh=True, delay=0)
    assert server.downloads == ["2026-10"]
    assert refreshed["bev_registrations"].tolist() == [250]


def test_download_rejects_responses_that_are_not_workbooks(
    tmp_path: Path, make_fz28_workbook: Fz28Factory
) -> None:
    server = FakeKbaServer(make_fz28_workbook, tmp_path, ["2026-10-01"], workbook=False)

    with pytest.raises(kba.KbaDownloadError, match="not an Excel workbook"):
        kba.download_fz28(pd.Timestamp("2026-10-01"), tmp_path, server.client())


def test_extract_round_trips_through_csv(tmp_path: Path) -> None:
    extract = kba.records_to_frame(
        [kba.Fz28Record(pd.Timestamp("2021-01-01"), 169754, 16315, "fz28_2021_01.xlsx")]
    )
    path = tmp_path / "extract.csv"

    kba.save_kba_extract(extract, path)

    pd.testing.assert_frame_equal(kba.load_kba_extract(path), extract)
    assert kba.load_kba_extract(tmp_path / "missing.csv").empty


@pytest.mark.online
def test_real_kba_workbook_reproduces_the_thesis_value(tmp_path: Path) -> None:
    with kba.make_client() as client:
        path = kba.download_fz28(pd.Timestamp("2022-09-01"), tmp_path, client)

    assert kba.parse_fz28(path).bev_share_pct == 19.74


def test_workbook_bytes_are_valid_excel(tmp_path: Path, make_fz28_workbook: Fz28Factory) -> None:
    content = _workbook_bytes(make_fz28_workbook, tmp_path, pd.Timestamp("2026-10-01"))

    assert pd.ExcelFile(io.BytesIO(content)).sheet_names == ["Deckblatt", "FZ 28.1"]
