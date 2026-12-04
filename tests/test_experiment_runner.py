"""Tests of :mod:`bev_ml_forecast.experiment_runner`."""

from __future__ import annotations

from pathlib import Path

import pytest

from bev_ml_forecast.experiment_config import ExperimentConfig
from bev_ml_forecast.experiment_runner import (
    forecast_with_experiment_model,
    load_experiment_data,
    run_experiment_backtest,
)


def _experiment(**evaluation: object) -> ExperimentConfig:
    """A fast experiment on Germany's series with a drift and a seeded-twice drift model."""
    return ExperimentConfig.model_validate(
        {
            "name": "test",
            "dataset": "germany",
            "evaluation": {"method": "rolling", "horizon": 3, "test_months": 6} | evaluation,
            "models": [
                {"name": "drift", "type": "drift"},
                {"name": "drift_two_seeds", "type": "drift", "seeds": [1, 2]},
            ],
        }
    )


def test_multivariate_dataset_has_germany_as_target_and_20_countries() -> None:
    """The thesis' preparation keeps Germany plus 20 countries with a mean share above 3 %."""
    data = load_experiment_data(
        ExperimentConfig.model_validate(
            {
                "name": "x",
                "dataset": "thesis_multivariate",
                "models": [{"name": "m", "type": "drift"}],
            }
        )
    )

    assert data.exogenous is not None
    assert data.exogenous.shape == (29, 20)
    assert "Germany" not in data.exogenous


def test_backtest_reports_folds_and_averages_over_seeds() -> None:
    """Four rolling folds per model; a model with two seeds gets a zero spread (drift is deterministic)."""
    outcome = run_experiment_backtest(_experiment())

    assert outcome.scores.loc["drift_two_seeds", "seeds"] == 2
    assert outcome.scores.loc["drift_two_seeds", "rmse_sd"] == 0
    assert outcome.scores.loc["drift", "rmse"] == pytest.approx(
        outcome.scores.loc["drift_two_seeds", "rmse"]
    )
    assert len(outcome.fold_scores.query("model == 'drift'")) == 4


def test_scenarios_need_a_model_with_policy_inputs() -> None:
    """A what-if scenario on a model without policy regressors is a usage error."""
    with pytest.raises(ValueError, match="scenarios need"):
        forecast_with_experiment_model(_experiment(), "drift", scenario_events=[object()])  # type: ignore[list-item]


def test_tuning_returns_configuration_ready_parameters_and_a_test_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A small Optuna search returns SARIMA params in config format and scores them on the test folds."""
    from bev_ml_forecast.experiment_runner import run_experiment_tuning
    from bev_ml_forecast.project_paths import ROOT_ENV_VAR, get_paths

    # Optuna's study database goes to results/ below the project root; use a temporary root.
    for link in ("data", "configs"):
        (tmp_path / link).symlink_to(get_paths().root / link)
    monkeypatch.setenv(ROOT_ENV_VAR, str(tmp_path))
    config = ExperimentConfig.model_validate(
        {
            "name": "tuning_test",
            "dataset": "thesis_univariate",
            "models": [{"name": "sarima", "type": "sarima", "params": {"order": [1, 0, 0]}}],
            "tuning": {
                "model": "sarima",
                "method": "optuna",
                "search_space": "small_sarima",
                "n_trials": 3,
            },
        }
    )

    outcome = run_experiment_tuning(config)

    assert set(outcome.best_params) == {"order", "seasonal_order"}
    assert outcome.best_params["seasonal_order"][3] == 12
    assert outcome.test_scores["rmse"] > 0
    assert len(outcome.candidates) == 3
    assert (tmp_path / "results" / "tuning" / "optuna_studies.db").exists()
