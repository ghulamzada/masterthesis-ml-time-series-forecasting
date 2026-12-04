"""Tests of how Germany's monthly series is assembled in :mod:`bev_ml_forecast.data_preparation.germany_bev_share`."""

from __future__ import annotations

import pandas as pd
import pytest

from bev_ml_forecast.data_preparation.dataset_loaders import (
    KBA_EXTRACT_FILE,
    TARGET,
    DataValidationError,
    load_germany_series,
    load_thesis_univariate,
    to_monthly_index,
)
from bev_ml_forecast.data_preparation.germany_bev_share import (
    SOURCE_KBA,
    SOURCE_THESIS,
    build_germany_series,
)
from bev_ml_forecast.data_preparation.kba_registrations import (
    Fz28Record,
    load_kba_extract,
    records_to_extract,
)
from bev_ml_forecast.project_paths import get_paths


def _thesis_series(values: dict[str, float]) -> pd.Series:
    """Build a small thesis-style series.

    Args:
        values: Share in percent per month (``YYYY-MM-DD``).

    Returns:
        The shares as a series named ``bev_share_pct`` with a monthly index.
    """
    return pd.Series(list(values.values()), index=to_monthly_index(values), name=TARGET)


def _kba_extract(rows: dict[str, tuple[int, int]]) -> pd.DataFrame:
    """Build a small KBA extract table.

    Args:
        rows: ``(total, bev)`` registrations per month (``YYYY-MM-DD``).

    Returns:
        The extract table (see :func:`bev_ml_forecast.data_preparation.kba_registrations.records_to_extract`).
    """
    return records_to_extract(
        Fz28Record(pd.Timestamp(month), total, bev, f"{month}.xlsx")
        for month, (total, bev) in rows.items()
    )


def test_series_prefers_kba_wherever_it_is_available() -> None:
    """KBA months replace thesis months and bring their counts; earlier months stay thesis data."""
    # 2021-01 is in both sources (both 9.61 %); 2021-02 is only in KBA (18278 / 194349 = 9.40 %).
    thesis = _thesis_series({"2020-12-01": 14.02, "2021-01-01": 9.61})
    extract = _kba_extract({"2021-01-01": (169754, 16315), "2021-02-01": (194349, 18278)})

    series = build_germany_series(thesis, extract)

    assert series.index.freqstr == "MS"
    assert series[TARGET].tolist() == [14.02, 9.61, 9.4]
    assert series["source"].tolist() == [SOURCE_THESIS, SOURCE_KBA, SOURCE_KBA]
    # Thesis months have no registration counts.
    assert series["bev_registrations"].isna().tolist() == [True, False, False]


def test_series_keeps_thesis_months_around_partial_kba_coverage() -> None:
    """If KBA covers only one month in the middle, the thesis data fills the months around it."""
    thesis = _thesis_series({"2020-12-01": 14.02, "2021-01-01": 9.61, "2021-02-01": 9.4})
    extract = _kba_extract({"2021-01-01": (169754, 16315)})

    series = build_germany_series(thesis, extract)

    assert series["source"].tolist() == [SOURCE_THESIS, SOURCE_KBA, SOURCE_THESIS]


def test_series_rejects_sources_that_disagree() -> None:
    """A difference of 0.01 percentage points in an overlapping month is an error."""
    # The KBA counts give 9.61 %, the thesis value is 9.62 %.
    thesis = _thesis_series({"2020-12-01": 14.02, "2021-01-01": 9.62})
    extract = _kba_extract({"2021-01-01": (169754, 16315)})

    with pytest.raises(DataValidationError, match="disagree"):
        build_germany_series(thesis, extract)


def test_series_rejects_a_gap_between_the_sources() -> None:
    """Thesis data ending in 2020-12 and KBA data starting in 2021-03 leave a gap, which fails."""
    thesis = _thesis_series({"2020-12-01": 14.02})
    extract = _kba_extract({"2021-03-01": (100, 10)})

    with pytest.raises(DataValidationError, match="Missing months"):
        build_germany_series(thesis, extract)


def test_series_without_kba_data_is_the_thesis_series() -> None:
    """With an empty KBA extract, the result is the thesis series alone."""
    thesis = _thesis_series({"2020-12-01": 14.02, "2021-01-01": 9.61})

    series = build_germany_series(thesis, records_to_extract([]))

    assert series[TARGET].tolist() == [14.02, 9.61]
    assert set(series["source"]) == {SOURCE_THESIS}


def test_committed_series_is_the_rebuild_of_the_committed_raw_data() -> None:
    """The committed processed series equals a fresh rebuild from the committed raw data."""
    # Rebuild from data/raw/ ...
    paths = get_paths()
    rebuilt = build_germany_series(
        load_thesis_univariate(paths), load_kba_extract(paths.kba_data / KBA_EXTRACT_FILE)
    )

    # ... and compare with data/processed/.
    stored = load_germany_series(paths)

    pd.testing.assert_frame_equal(stored, rebuilt)
    assert stored.index[0] == pd.Timestamp("2017-01-01")
    assert stored.loc["2021-01-01", "source"] == SOURCE_KBA
