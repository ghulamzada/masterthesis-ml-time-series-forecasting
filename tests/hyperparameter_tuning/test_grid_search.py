"""Tests of the resumable grid search in :mod:`bev_ml_forecast.hyperparameter_tuning.grid_search`."""

from __future__ import annotations

from pathlib import Path

from bev_ml_forecast.evaluation.time_series_cross_validation import make_holdout_fold
from bev_ml_forecast.hyperparameter_tuning.grid_search import run_grid_search
from bev_ml_forecast.models.baseline_models import drift_model, naive_model
from bev_ml_forecast.models.model_interface import Forecaster

from ..conftest import monthly_series

Y = monthly_series([float(v) for v in range(24)], start="2020-01-01")
FOLDS = [make_holdout_fold(len(Y), 6)]


def _model(candidate: dict[str, str]) -> Forecaster:
    """Drift or naive, or a failing model for ``kind == "broken"``."""
    if candidate["kind"] == "broken":
        raise ValueError("cannot build this model")
    return drift_model() if candidate["kind"] == "drift" else naive_model()


def test_grid_search_ranks_candidates_and_keeps_failures_with_their_error() -> None:
    """On a straight line, drift is exact (RMSE 0); a failing candidate is listed last."""
    candidates = [{"kind": "naive"}, {"kind": "broken"}, {"kind": "drift"}]

    results = run_grid_search(_model, candidates, Y, FOLDS, n_jobs=1)

    assert results["kind"].tolist() == ["drift", "naive", "broken"]
    assert results.loc[0, "score"] == 0.0
    assert "cannot build this model" in results.loc[2, "error"]


def test_grid_search_resumes_from_its_results_file(tmp_path: Path) -> None:
    """A second run with the same file only scores new candidates and returns all of them."""
    path = tmp_path / "grid.csv"
    run_grid_search(_model, [{"kind": "naive"}], Y, FOLDS, n_jobs=1, results_path=path)
    scored: list[str] = []

    def counting_model(candidate: dict[str, str]) -> Forecaster:
        """Record which candidates are actually scored."""
        scored.append(candidate["kind"])
        return _model(candidate)

    results = run_grid_search(
        counting_model,
        [{"kind": "naive"}, {"kind": "drift"}],
        Y,
        FOLDS,
        n_jobs=1,
        results_path=path,
    )

    assert set(scored) == {"drift"}
    assert sorted(results["kind"]) == ["drift", "naive"]
