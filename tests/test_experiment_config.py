"""Tests of the experiment configuration in :mod:`bev_ml_forecast.experiment_config`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from bev_ml_forecast.experiment_config import ExperimentConfig, load_experiment_config
from bev_ml_forecast.project_paths import get_paths

EXPERIMENT_FILES = sorted(
    path
    for folder in ("thesis_reproduction", "experiments_2017_to_today")
    for path in (get_paths().configs / folder).glob("*.yaml")
)


@pytest.mark.parametrize("path", EXPERIMENT_FILES, ids=lambda p: p.stem)
def test_every_committed_experiment_file_is_valid(path: Path) -> None:
    """All shipped configurations load, so typos are caught by the test suite."""
    assert load_experiment_config(path).models


def _config(**model: Any) -> dict[str, Any]:
    """A minimal experiment with one model (keyword arguments override the model)."""
    return {"name": "x", "dataset": "germany", "models": [{"name": "m", "type": "drift"} | model]}


@pytest.mark.parametrize(
    ("experiment", "message"),
    [
        (_config(policy_events=True), "need a model with regressors"),
        (
            _config(type="sarima", exogenous="other_countries", future_exogenous="actual"),
            "thesis_multivariate",
        ),
        (_config(type="ensemble", params={"members": ["m"]}), "two or more"),
        (
            _config(type="ensemble", params={"members": ["a", "b"], "combination": "Median"}),
            "'median' or 'mean'",
        ),
        (_config(colour="red"), "Extra inputs are not permitted"),
        (_config() | {"tuning": {"model": "missing", "method": "auto_arima"}}, "not one of"),
    ],
    ids=[
        "policy_on_drift",
        "countries_on_germany",
        "one_member_ensemble",
        "unknown_ensemble_combination",
        "unknown_key",
        "unknown_tuned_model",
    ],
)
def test_invalid_combinations_are_rejected_when_loading(
    experiment: dict[str, Any], message: str
) -> None:
    """Impossible settings fail immediately with a message that names the problem."""
    with pytest.raises(ValidationError, match=message):
        ExperimentConfig.model_validate(experiment)
