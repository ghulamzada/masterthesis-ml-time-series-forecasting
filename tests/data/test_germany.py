from __future__ import annotations

import pandas as pd
import pytest

from bev_forecast.data.datasets import (
    KBA_EXTRACT_FILE,
    TARGET,
    DataValidationError,
    load_germany_series,
    load_thesis_univariate,
    to_monthly_index,
)
from bev_forecast.data.germany import SOURCE_KBA, SOURCE_THESIS, build_germany_series
from bev_forecast.data.kba import Fz28Record, load_kba_extract, records_to_frame
from bev_forecast.paths import get_paths


def _thesis(values: dict[str, float]) -> pd.Series:
    return pd.Series(list(values.values()), index=to_monthly_index(values), name=TARGET)


def _extract(rows: dict[str, tuple[int, int]]) -> pd.DataFrame:
    return records_to_frame(
        Fz28Record(pd.Timestamp(month), total, bev, f"{month}.xlsx")
        for month, (total, bev) in rows.items()
    )


def test_series_prefers_kba_wherever_it_is_available() -> None:
    thesis = _thesis({"2020-12-01": 14.02, "2021-01-01": 9.61})
    extract = _extract({"2021-01-01": (169754, 16315), "2021-02-01": (194349, 18278)})

    series = build_germany_series(thesis, extract)

    assert series.index.freqstr == "MS"
    assert series[TARGET].tolist() == [14.02, 9.61, 9.4]
    assert series["source"].tolist() == [SOURCE_THESIS, SOURCE_KBA, SOURCE_KBA]
    assert series["bev_registrations"].isna().tolist() == [True, False, False]


def test_series_keeps_thesis_months_around_partial_kba_coverage() -> None:
    thesis = _thesis({"2020-12-01": 14.02, "2021-01-01": 9.61, "2021-02-01": 9.4})
    extract = _extract({"2021-01-01": (169754, 16315)})

    series = build_germany_series(thesis, extract)

    assert series["source"].tolist() == [SOURCE_THESIS, SOURCE_KBA, SOURCE_THESIS]


def test_series_rejects_sources_that_disagree() -> None:
    thesis = _thesis({"2020-12-01": 14.02, "2021-01-01": 9.62})
    extract = _extract({"2021-01-01": (169754, 16315)})

    with pytest.raises(DataValidationError, match="disagree"):
        build_germany_series(thesis, extract)


def test_series_rejects_a_gap_between_the_sources() -> None:
    thesis = _thesis({"2020-12-01": 14.02})
    extract = _extract({"2021-03-01": (100, 10)})

    with pytest.raises(DataValidationError, match="Missing months"):
        build_germany_series(thesis, extract)


def test_series_without_kba_data_is_the_thesis_series() -> None:
    thesis = _thesis({"2020-12-01": 14.02, "2021-01-01": 9.61})

    series = build_germany_series(thesis, records_to_frame([]))

    assert series[TARGET].tolist() == [14.02, 9.61]
    assert set(series["source"]) == {SOURCE_THESIS}


def test_committed_series_is_the_rebuild_of_the_committed_raw_data() -> None:
    paths = get_paths()
    rebuilt = build_germany_series(
        load_thesis_univariate(paths), load_kba_extract(paths.kba_data / KBA_EXTRACT_FILE)
    )

    stored = load_germany_series(paths)

    pd.testing.assert_frame_equal(stored, rebuilt)
    assert stored.index[0] == pd.Timestamp("2017-01-01")
    assert stored.loc["2021-01-01", "source"] == SOURCE_KBA
