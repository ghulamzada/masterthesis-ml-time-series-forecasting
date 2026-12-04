"""Tests of :func:`bev_ml_forecast.models.model_builder.build_model`."""

from __future__ import annotations

import pytest

from bev_ml_forecast.experiment_config import ModelConfig
from bev_ml_forecast.models.ensemble_model import EnsembleModel
from bev_ml_forecast.models.model_builder import build_model
from bev_ml_forecast.models.policy_event_regressors import PolicyEventModel, load_policy_events
from bev_ml_forecast.project_paths import get_paths

from ..conftest import monthly_series

EVENTS = load_policy_events(get_paths().configs / "subsidy_policy_events.yaml")


def test_models_carry_their_configured_name() -> None:
    """The name from the configuration appears in the forecast, for every wrapper."""
    drift = ModelConfig(name="my_drift", type="drift")
    sarima = ModelConfig(
        name="my_sarima", type="sarima", params={"order": [1, 0, 0]}, policy_events=True
    )
    ensemble = ModelConfig(
        name="combo", type="ensemble", params={"members": ["my_drift", "my_drift"]}
    )
    y = monthly_series([float(v) for v in range(60)], start="2019-01-01")

    built_sarima = build_model(sarima, policy_events=EVENTS)
    built_ensemble = build_model(ensemble, experiment_models={"my_drift": drift})

    assert build_model(drift).fit(y).predict(2).model_name == "my_drift"
    assert isinstance(built_sarima, PolicyEventModel)
    assert built_sarima.fit(y).predict(2).model_name == "my_sarima"
    assert isinstance(built_ensemble, EnsembleModel)
    assert built_ensemble.fit(y).predict(2).model_name == "combo"


def test_missing_inputs_are_reported() -> None:
    """Policy models without events and ensembles without their members fail with a clear message."""
    with pytest.raises(ValueError, match="no events were loaded"):
        build_model(
            ModelConfig(name="s", type="sarima", params={"order": [1, 0, 0]}, policy_events=True)
        )
    with pytest.raises(ValueError, match="experiment's models"):
        build_model(ModelConfig(name="e", type="ensemble", params={"members": ["a", "b"]}))
