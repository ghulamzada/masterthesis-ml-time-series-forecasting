"""Parallel, resumable grid search over hyperparameter candidates.

Every candidate is scored on the same validation folds (see :mod:`validation_scoring`), and the
candidates run in parallel on all CPU cores. The results are appended to a CSV file after each
batch, so an interrupted search continues where it stopped instead of starting over; the thesis'
SARIMA grid searches ran sequentially for 10 to 253 hours without that safety net.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from bev_ml_forecast.evaluation.time_series_cross_validation import BacktestFold, FutureExogenous
from bev_ml_forecast.hyperparameter_tuning.search_spaces import Candidate
from bev_ml_forecast.hyperparameter_tuning.validation_scoring import score_on_validation_folds
from bev_ml_forecast.models.model_interface import Forecaster


def _candidate_key(candidate: Candidate) -> str:
    """Return a stable text key of a candidate, used to recognise finished candidates."""
    return json.dumps(candidate, sort_keys=True)


def _score_candidate(
    make_forecaster: Callable[[Candidate], Forecaster],
    candidate: Candidate,
    y: pd.Series,
    folds: Sequence[BacktestFold],
    options: dict[str, Any],
) -> dict[str, Any]:
    """Score one candidate; a failing candidate gets the score ``nan`` and its error message.

    Returns:
        One result row: the candidate key, its hyperparameters, the score and the error (if any).
    """
    row: dict[str, Any] = {"candidate": _candidate_key(candidate), **candidate}
    try:
        row["score"] = score_on_validation_folds(
            lambda: make_forecaster(candidate), y, folds, **options
        )
        row["error"] = ""
    # Any failure (e.g. a non-invertible SARIMA order) only disqualifies this one candidate.
    except Exception as error:
        row["score"] = np.nan
        row["error"] = f"{type(error).__name__}: {error}"
    return row


def run_grid_search(
    make_forecaster: Callable[[Candidate], Forecaster],
    candidates: Sequence[Candidate],
    y: pd.Series,
    folds: Sequence[BacktestFold],
    *,
    metric: str = "rmse",
    exogenous: pd.DataFrame | None = None,
    future_exogenous: FutureExogenous = "none",
    n_jobs: int = -1,
    results_path: Path | None = None,
    batch_size: int = 256,
    progress: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Score every candidate on the validation folds, in parallel and resumably.

    Args:
        make_forecaster: Builds an unfitted model from a candidate, e.g.
            :func:`build_sarima_from_candidate`.
        candidates: The candidates to score (see :func:`expand_parameter_grid`).
        y: The training series; the test period must not be included.
        folds: Validation folds within ``y`` (see :func:`make_validation_folds`).
        metric: Metric to minimise, e.g. ``"rmse"``.
        exogenous: Exogenous series with the same index as ``y``.
        future_exogenous: How the folds get the exogenous values of their test months.
        n_jobs: Number of candidates scored in parallel (``-1`` uses all CPU cores).
        results_path: CSV file that collects the results. Candidates already in it are skipped,
            so a rerun resumes an interrupted search.
        batch_size: Number of candidates scored between two writes of ``results_path``.
        progress: Called with a one-line message after each batch, e.g. ``print``.

    Returns:
        One row per candidate (including those of earlier runs), sorted by score; failed
        candidates come last with their error message.
    """
    options = {"metric": metric, "exogenous": exogenous, "future_exogenous": future_exogenous}
    finished = pd.DataFrame()
    if results_path is not None and results_path.exists():
        finished = pd.read_csv(results_path, keep_default_na=False, na_values=[""])
    done = set(finished["candidate"]) if not finished.empty else set()
    pending = [c for c in candidates if _candidate_key(c) not in done]

    rows: list[dict[str, Any]] = []
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        batch_rows = Parallel(n_jobs=n_jobs)(
            delayed(_score_candidate)(make_forecaster, c, y, folds, options) for c in batch
        )
        rows.extend(batch_rows)
        if progress is not None:
            scores = pd.Series([row["score"] for row in rows], dtype=float)
            progress(
                f"  grid: {len(done) + len(rows)}/{len(done) + len(pending)} candidates, "
                f"best so far {scores.min():.4f}, failed {int(scores.isna().sum())}"
            )
        if results_path is not None:
            results_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(batch_rows).to_csv(
                results_path, mode="a", header=not results_path.exists(), index=False
            )
    results = pd.concat([finished, pd.DataFrame(rows)], ignore_index=True)
    return results.sort_values("score", ignore_index=True, na_position="last")
