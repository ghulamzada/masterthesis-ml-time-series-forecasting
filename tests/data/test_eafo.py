from __future__ import annotations

import pandas as pd
import pytest

from bev_forecast.data.eafo import compute_bev_shares, eafo_counts_from_frames, load_eafo_counts
from bev_forecast.paths import get_paths


def test_counts_reproduce_the_thesis_multivariate_dataset_exactly() -> None:
    paths = get_paths()
    counts = load_eafo_counts(paths.eafo_data / "eafo_m1_registrations.csv")
    thesis = pd.read_csv(
        paths.thesis_data / "01_Multivariate_BEV_PKW_Dataset.csv",
        index_col="datum",
        parse_dates=True,
    )

    shares = compute_bev_shares(counts)

    assert list(shares.columns) == list(thesis.columns)
    assert (shares.index == thesis.index).all()
    assert (shares.to_numpy() == thesis.to_numpy()).all()


def test_counts_from_frames_keeps_bev_only_and_drops_zero_padded_months() -> None:
    months = ["31-1-2020", "29-2-2020", "31-3-2020"]
    bev_frame = pd.DataFrame(
        [
            ["Austria", "M1", "BEV", "Tesla", "Model 3", "D", 10, 20, 0],
            ["Austria", "M1", "BEV", "VW", "ID.3", "C", 5, 5, 0],
            ["Austria", "M1", "PHEV", "BMW", "330e", "D", 99, 99, 0],
            ["Belgium", "M1", "BEV", "Tesla", "Model Y", "D", 1, 2, 0],
        ],
        columns=["Country", "Category", "Drive Train", "Brand", "Model", "Car Segment", *months],
    )
    total_frame = pd.DataFrame(
        [["Austria", "M1", 100, 200, 300], ["Belgium", "M1", 50, 40, 30]],
        columns=["Country", "Category", *months],
    )

    counts = eafo_counts_from_frames(bev_frame, total_frame)

    assert counts["month"].unique().tolist() == list(pd.to_datetime(["2020-01-01", "2020-02-01"]))
    austria = counts[counts["country"] == "Austria"]
    assert austria["bev_registrations"].tolist() == [15, 25]
    assert austria["total_registrations"].tolist() == [100, 200]


def test_compute_bev_shares_rounds_to_two_decimals() -> None:
    counts = pd.DataFrame(
        {
            "month": pd.to_datetime(["2020-01-01", "2020-02-01"]),
            "country": ["Germany", "Germany"],
            "bev_registrations": [1, 2],
            "total_registrations": [3, 3],
        }
    )

    shares = compute_bev_shares(counts)

    assert shares["Germany"].tolist() == pytest.approx([33.33, 66.67])
    assert shares.index.freqstr == "MS"
