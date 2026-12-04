"""Tests of the subsidy-policy regressors in :mod:`bev_ml_forecast.models.policy_event_regressors`."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bev_ml_forecast.models.policy_event_regressors import (
    PolicyEvent,
    PolicyEventModel,
    build_policy_regressors,
    load_policy_events,
)
from bev_ml_forecast.models.sarima_model import SarimaModel
from bev_ml_forecast.project_paths import get_paths

from ..conftest import monthly_series

MONTHS = pd.date_range("2022-10-01", periods=6, freq="MS")


def _event(
    name: str, regressor: str, kind: str, month: str, announced: str, **extra: float
) -> PolicyEvent:
    """Create a policy event with timestamps."""
    return PolicyEvent(name, regressor, kind, pd.Timestamp(month), pd.Timestamp(announced), **extra)  # type: ignore[arg-type]


def test_regressors_combine_steps_pulses_levels_and_shared_columns() -> None:
    """Steps stay on, pulses last one month, levels replace each other, shared pulses add up."""
    events = [
        _event("cut", "cut", "step", "2023-01-01", "2022-12-01"),
        _event("rush_a", "rush", "pulse", "2022-11-01", "2022-10-01"),
        _event("rush_b", "rush", "pulse", "2023-02-01", "2022-10-01"),
        _event("amount_a", "amount", "level", "2022-01-01", "2022-01-01", value=6.0),
        _event("amount_b", "amount", "level", "2023-01-01", "2022-12-01", value=4.5),
    ]

    regressors = build_policy_regressors(MONTHS, events)

    assert list(regressors.columns) == ["cut", "rush", "amount"]
    assert regressors["cut"].tolist() == [0, 0, 0, 1, 1, 1]
    assert regressors["rush"].tolist() == [0, 1, 0, 0, 1, 0]
    assert regressors["amount"].tolist() == [6.0, 6.0, 6.0, 4.5, 4.5, 4.5]


def test_regressors_ignore_events_not_yet_announced() -> None:
    """With ``known_at``, an event announced later is left out (no look-ahead)."""
    events = [_event("cut", "cut", "step", "2023-01-01", "2022-12-09")]

    before = build_policy_regressors(MONTHS, events, known_at=pd.Timestamp("2022-11-30"))
    after = build_policy_regressors(MONTHS, events, known_at=pd.Timestamp("2022-12-31"))

    assert before["cut"].sum() == 0
    assert after["cut"].sum() == 3


def test_committed_events_file_is_valid() -> None:
    """``configs/subsidy_policy_events.yaml`` loads and every event is announced before it applies."""
    events = load_policy_events(get_paths().configs / "subsidy_policy_events.yaml")

    assert len(events) >= 9
    assert all(event.announced <= event.month + pd.offsets.MonthEnd(0) for event in events)


def _series_with_rush_months() -> pd.Series:
    """Small noise around 0 with +8 pp rush months in 2021-06 and 2022-06."""
    # SARIMA(0,0,0) has no constant, so around 0 the rush regressor captures exactly the effect.
    noise = np.random.default_rng(0).normal(0, 0.1, 36)
    y = monthly_series(list(noise), start="2020-01-01")
    y.loc[["2021-06-01", "2022-06-01"]] += 8.0
    return y


RUSH_EVENTS = [
    _event("rush_2021", "rush", "pulse", "2021-06-01", "2021-01-01"),
    _event("rush_2022", "rush", "pulse", "2022-06-01", "2022-01-01"),
]


def test_policy_model_drops_regressors_without_variation_in_the_training_data() -> None:
    """Before the first event, the rush regressor is all zeros and therefore not used."""
    model = PolicyEventModel(lambda: SarimaModel((0, 0, 0)), RUSH_EVENTS)

    model.fit(_series_with_rush_months().loc[:"2021-05-01"])

    assert model.used_regressors == []


def test_scenario_reuses_learned_effects_or_requires_an_assumed_effect() -> None:
    """A scenario rush month gets the learned +8 pp; unknown event types need an assumed effect."""
    model = PolicyEventModel(lambda: SarimaModel((0, 0, 0)), RUSH_EVENTS).fit(
        _series_with_rush_months()
    )
    baseline = model.predict(6)

    learned = model.predict_scenario(
        6, [_event("rush_2023", "rush", "pulse", "2023-03-01", "2023-01-01")]
    )
    assumed = model.predict_scenario(
        6, [_event("tax", "new_tax", "step", "2023-02-01", "2023-01-01", assumed_effect=-2.0)]
    )

    effect = learned.mean - baseline.mean
    assert effect.loc["2023-03-01"] == pytest.approx(8.0, abs=0.1)
    assert effect.drop(pd.Timestamp("2023-03-01")).abs().max() < 1e-6
    assert (assumed.mean - baseline.mean).tolist() == pytest.approx([0, -2, -2, -2, -2, -2])
    with pytest.raises(ValueError, match="not learned"):
        model.predict_scenario(6, [_event("tax", "new_tax", "step", "2023-02-01", "2023-01-01")])


def test_scenario_level_replaces_the_known_level_instead_of_adding_to_it() -> None:
    """Subsidy 3 (k EUR) adds +6 pp; a scenario "subsidy stays at 3" changes nothing, "ends" -6."""
    noise = np.random.default_rng(0).normal(0, 0.1, 36)
    y = monthly_series(list(noise), start="2020-01-01")
    y.loc["2021-01-01":] += 6.0
    subsidy = [_event("subsidy", "subsidy_eur_k", "level", "2021-01-01", "2020-06-01", value=3.0)]
    model = PolicyEventModel(lambda: SarimaModel((0, 0, 0)), subsidy).fit(y)
    baseline = model.predict(6)

    def effect(value: float) -> pd.Series:
        event = _event("change", "subsidy_eur_k", "level", "2023-03-01", "2023-01-01", value=value)
        return model.predict_scenario(6, [event]).mean - baseline.mean

    assert effect(3.0).abs().max() < 1e-6
    assert effect(0.0).tolist() == pytest.approx([0, 0, -6, -6, -6, -6], abs=0.1)
