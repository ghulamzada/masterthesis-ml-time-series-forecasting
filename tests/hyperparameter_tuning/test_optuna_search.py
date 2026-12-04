"""Tests of the Optuna search in :mod:`bev_ml_forecast.hyperparameter_tuning.optuna_search`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import optuna

from bev_ml_forecast.evaluation.time_series_cross_validation import make_holdout_fold
from bev_ml_forecast.hyperparameter_tuning.optuna_search import run_optuna_search
from bev_ml_forecast.models.baseline_models import drift_model, naive_model
from bev_ml_forecast.models.model_interface import Forecaster

from ..conftest import monthly_series

Y = monthly_series([float(v) for v in range(24)], start="2020-01-01")
FOLDS = [make_holdout_fold(len(Y), 6)]


def _space(trial: Any) -> dict[str, Any]:
    """Choose between three model kinds."""
    return {"kind": trial.suggest_categorical("kind", ["naive", "drift", "broken"])}


def _model(candidate: dict[str, Any]) -> Forecaster:
    """Build the chosen model; ``broken`` fails."""
    if candidate["kind"] == "broken":
        raise ValueError("broken model")
    return drift_model() if candidate["kind"] == "drift" else naive_model()


def _search(name: str, trials: int, storage: Path | None = None) -> optuna.Study:
    """Run a small seeded search."""
    return run_optuna_search(
        _model, _space, Y, FOLDS, n_trials=trials, study_name=name, storage_path=storage
    )


def test_seeded_search_is_reproducible_and_finds_the_best_model() -> None:
    """The same seed gives the same trials; drift (exact on a line) wins."""
    first, second = _search("a", 12), _search("b", 12)

    assert [t.params for t in first.trials] == [t.params for t in second.trials]
    assert first.best_params == {"kind": "drift"}
    assert first.best_value == 0.0


def test_failing_trials_are_pruned_with_their_error() -> None:
    """A failing candidate does not stop the study; its error is stored on the trial."""
    study = _search("c", 12)

    pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    assert pruned
    assert all("broken model" in t.user_attrs["error"] for t in pruned)


def test_search_resumes_from_its_storage(tmp_path: Path) -> None:
    """A rerun with a higher trial count only adds the missing trials."""
    storage = tmp_path / "studies.db"
    _search("d", 4, storage)

    study = _search("d", 7, storage)

    assert len(study.trials) == 7
