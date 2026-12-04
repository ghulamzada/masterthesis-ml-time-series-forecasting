"""Seeded, resumable Bayesian hyperparameter search with Optuna.

Optuna's TPE sampler proposes the next candidate based on the scores of earlier ones, so it finds
good settings with far fewer fits than a grid. Compared with the thesis:

* the seeded sampler is actually passed to the study (the thesis created it but did not use it for
  the SARIMA search), so a search is reproducible;
* each trial is scored on validation folds, not on the test set;
* a failing trial is *pruned* with its error stored, instead of failing the study (the thesis'
  objectives returned ``None`` and read global variables);
* studies are stored in SQLite, so an interrupted search continues where it stopped.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from bev_ml_forecast.evaluation.time_series_cross_validation import BacktestFold, FutureExogenous
from bev_ml_forecast.hyperparameter_tuning.search_spaces import Candidate
from bev_ml_forecast.hyperparameter_tuning.validation_scoring import score_on_validation_folds
from bev_ml_forecast.models.model_interface import Forecaster


def run_optuna_search(
    make_forecaster: Callable[[Candidate], Forecaster],
    search_space: Callable[[Any], Candidate],
    y: pd.Series,
    folds: Sequence[BacktestFold],
    *,
    n_trials: int,
    study_name: str,
    storage_path: Path | None = None,
    seed: int = 7,
    metric: str = "rmse",
    exogenous: pd.DataFrame | None = None,
    future_exogenous: FutureExogenous = "none",
    timeout: float | None = None,
    progress: Callable[[str], None] | None = None,
) -> Any:
    """Search hyperparameters with Optuna's TPE sampler on validation folds.

    Args:
        make_forecaster: Builds an unfitted model from a candidate.
        search_space: Samples a candidate from an ``optuna.Trial``, e.g.
            :func:`thesis_sarima_space`.
        y: The training series; the test period must not be included.
        folds: Validation folds within ``y``.
        n_trials: Total number of trials of the study; with ``storage_path``, trials from
            earlier runs count towards it.
        study_name: Name of the study (also its key in the storage).
        storage_path: SQLite file that stores the study, so a rerun resumes it.
        seed: Seed of the TPE sampler.
        metric: Metric to minimise, e.g. ``"rmse"``.
        exogenous: Exogenous series with the same index as ``y``.
        future_exogenous: How the folds get the exogenous values of their test months.
        timeout: Stop after this many seconds, even if fewer trials have run.
        progress: Called with a one-line message after each trial, e.g. ``print``.

    Returns:
        The ``optuna.Study`` with all trials; ``study.best_params`` is the chosen candidate.
    """
    import optuna

    storage = None
    if storage_path is not None:
        storage_path.parent.mkdir(parents=True, exist_ok=True)
        storage = f"sqlite:///{storage_path}"
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )

    def objective(trial: optuna.Trial) -> float:
        """Score one sampled candidate; failures prune the trial and keep their error."""
        candidate = search_space(trial)
        try:
            score = score_on_validation_folds(
                lambda: make_forecaster(candidate),
                y,
                folds,
                metric=metric,
                exogenous=exogenous,
                future_exogenous=future_exogenous,
            )
        # Any failure (e.g. a non-invertible order) only disqualifies this one trial.
        except Exception as error:
            trial.set_user_attr("error", f"{type(error).__name__}: {error}")
            raise optuna.TrialPruned from error
        return score

    finished = sum(t.state.is_finished() for t in study.trials)
    if finished < n_trials:
        callbacks = [] if progress is None else [_progress_callback(progress, n_trials)]
        study.optimize(
            objective, n_trials=n_trials - finished, timeout=timeout, callbacks=callbacks
        )
    return study


def _progress_callback(
    progress: Callable[[str], None], n_trials: int
) -> Callable[[Any, Any], None]:
    """Return an Optuna callback that reports each finished trial and the best score so far."""

    def report(study: Any, trial: Any) -> None:
        """Report one finished trial."""
        value = "pruned (failed)" if trial.value is None else f"{trial.value:.4f}"
        best = f"{study.best_value:.4f}" if any(t.value is not None for t in study.trials) else "-"
        progress(f"  optuna: trial {trial.number + 1}/{n_trials}: {value}, best so far {best}")

    return report


def optuna_trials_table(study: Any) -> pd.DataFrame:
    """Return the trials of a study as a table, best first, for export and reports.

    Args:
        study: An ``optuna.Study``.

    Returns:
        One row per trial with its number, state, score, hyperparameters and error (if any).
    """
    table = study.trials_dataframe(attrs=("number", "state", "value", "params", "user_attrs"))
    return table.sort_values("value", ignore_index=True, na_position="last")
