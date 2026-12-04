"""German EV subsidy policy events as regressors, and a wrapper that adds them to a model.

The BEV share reacts strongly to subsidy changes: buyers rush to register before a cut (e.g. 33 %
in December 2022) and hold back right after it (10 % in January 2023). Such jumps are not seasonal
and cannot be learned from the series alone. This module turns the events listed in
``configs/subsidy_policy_events.yaml`` into regressors:

* a **step** regressor is 1 from the event month on (a lasting change of the subsidy level);
* a **pulse** regressor is 1 only in the event month (a one-off reaction).

Events that share a regressor name share one coefficient. All "pull-forward before a subsidy cut"
pulses, for example, form one regressor, so the effect learned from one cut can forecast the next.

Forecasts never use information from after the forecast origin: an event enters the future
regressors only if it was announced by then. Regressors whose effect cannot be estimated from the
training data are dropped: those that never deviate from zero, and those that duplicate others
(e.g. a step and a pulse that both start in the last training month).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

import numpy as np
import pandas as pd
import yaml

from bev_ml_forecast.models.model_interface import Forecaster, ForecastResult, future_months

EventKind = Literal["step", "pulse", "level"]


@dataclass(frozen=True)
class PolicyEvent:
    """One policy change and the regressor it feeds.

    Attributes:
        name: Short identifier, e.g. ``"subsidy_cut_2023"``.
        regressor: Name of the regressor column; events with the same name share a coefficient.
        kind: ``"step"`` (1 from ``month`` on), ``"pulse"`` (1 only in ``month``) or ``"level"``
            (``value`` from ``month`` on, replacing the regressor's earlier level).
        month: First month affected (month start).
        announced: Date from which the event was publicly known.
        description: What happened.
        source: URL of the official source.
        assumed_effect: Scenario events only: an assumed effect in percentage points, for event
            types the model has not learned (see :meth:`PolicyEventModel.predict_scenario`).
    """

    name: str
    regressor: str
    kind: EventKind
    month: pd.Timestamp
    announced: pd.Timestamp
    description: str = ""
    source: str = ""
    assumed_effect: float | None = None
    value: float = 1.0


def load_policy_events(path: Path) -> list[PolicyEvent]:
    """Read the policy events from a YAML file (see ``configs/subsidy_policy_events.yaml``).

    The same format describes "what if" scenarios (e.g. ``configs/what_if_scenarios/``); there,
    ``announced`` may be left out and ``assumed_effect`` may be set.

    Args:
        path: The YAML file with a top-level ``events`` list.

    Returns:
        The events in file order. Without ``announced``, an event counts as known from its month.

    Raises:
        ValueError: If an event has an unknown kind or a month that is not a month start.
    """
    entries = yaml.safe_load(path.read_text(encoding="utf-8"))["events"]
    events = []
    for entry in entries:
        if entry["kind"] not in ("step", "pulse", "level"):
            raise ValueError(f"{entry['name']}: kind must be 'step', 'pulse' or 'level'.")
        month = pd.Timestamp(str(entry["month"]))
        if month != month.to_period("M").to_timestamp():
            raise ValueError(f"{entry['name']}: month must be the first day of a month.")
        events.append(
            PolicyEvent(
                name=entry["name"],
                regressor=entry.get("regressor", entry["name"]),
                kind=entry["kind"],
                month=month,
                announced=pd.Timestamp(str(entry.get("announced", month))),
                description=entry.get("description", ""),
                source=entry.get("source", ""),
                assumed_effect=entry.get("assumed_effect"),
                value=float(entry.get("value", 1.0)),
            )
        )
    return events


def build_policy_regressors(
    months: pd.DatetimeIndex,
    events: Sequence[PolicyEvent],
    *,
    known_at: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build the step, pulse and level regressors of the events for the given months.

    Args:
        months: Monthly index of the regressors.
        events: The policy events.
        known_at: Only use events announced on or before this date (``None`` uses all events).

    Returns:
        One column per regressor name (in order of first appearance), indexed by ``months``.
    """
    frame = pd.DataFrame(index=months)
    # Levels are applied in date order, so a later change replaces an earlier level.
    for event in sorted(events, key=lambda e: (e.kind == "level", e.month)):
        column = frame.get(event.regressor, pd.Series(0.0, index=months))
        if known_at is None or event.announced <= known_at:
            if event.kind == "level":
                column = column.where(months < event.month, event.value)
            else:
                active = months >= event.month if event.kind == "step" else months == event.month
                column = column + active.astype(float) * event.value
        frame[event.regressor] = column
    # Keep the columns in order of first appearance in the events file.
    order = list(dict.fromkeys(event.regressor for event in events))
    return frame[order]


class PolicyEventModel:
    """Wraps a model that accepts regressors and feeds it the policy-event regressors.

    The regressors are computed from the calendar, so the wrapped model is used like any other
    :class:`Forecaster` (also in backtests); no regressor values need to be passed in.

    Args:
        make_model: Creates the wrapped model, e.g. ``lambda: SarimaModel((1, 1, 1))``; it must
            accept ``exogenous`` in ``fit`` and ``future_exogenous`` in ``predict``.
        events: The policy events.
        name: Name of the model in result tables.

    Attributes:
        name: Name of the model in result tables.
        used_regressors: Regressors whose effect could be estimated from the training data.
    """

    def __init__(
        self,
        make_model: Callable[[], Forecaster],
        events: Sequence[PolicyEvent],
        *,
        name: str = "policy_events",
    ) -> None:
        """Store the configuration; the wrapped model is created in :meth:`fit`."""
        self.name = name
        self.used_regressors: list[str] = []
        self._make_model = make_model
        self._events = tuple(events)
        self._model: Forecaster | None = None
        self._history: pd.DatetimeIndex | None = None

    def fit(self, y: pd.Series, exogenous: pd.DataFrame | None = None) -> Self:
        """Fit the wrapped model with the policy regressors of the training months.

        Args:
            y: Training target with a monthly ``DatetimeIndex``.
            exogenous: Not supported; the regressors come from the policy events.

        Returns:
            The fitted model itself.

        Raises:
            ValueError: If ``exogenous`` is given.
        """
        if exogenous is not None:
            raise ValueError(f"{self.name} builds its regressors from the policy events.")
        self._history = pd.DatetimeIndex(y.index)
        regressors = build_policy_regressors(self._history, self._events)
        self.used_regressors = _select_identifiable_regressors(regressors)
        model = self._make_model()
        model.fit(y, regressors[self.used_regressors] if self.used_regressors else None)
        self._model = model
        return self

    def predict(self, horizon: int, future_exogenous: pd.DataFrame | None = None) -> ForecastResult:
        """Forecast with the regressors of the events announced by the end of the training data.

        Args:
            horizon: Number of months to forecast.
            future_exogenous: Not supported; the regressors come from the policy events.

        Returns:
            The wrapped model's forecast, renamed to this model's name.

        Raises:
            RuntimeError: If the model has not been fitted.
            ValueError: If ``future_exogenous`` is given.
        """
        if self._model is None or self._history is None:
            raise RuntimeError(f"{self.name}: call fit() before predict().")
        if future_exogenous is not None:
            raise ValueError(f"{self.name} builds its regressors from the policy events.")
        months = future_months(self._history, horizon)
        # Everything published until the end of the last training month counts as known.
        origin_end = self._history[-1] + pd.offsets.MonthEnd(0)
        future = build_policy_regressors(months, self._events, known_at=origin_end)
        forecast = self._model.predict(
            horizon, future[self.used_regressors] if self.used_regressors else None
        )
        return ForecastResult(self.name, forecast.mean.rename(self.name), forecast.quantiles)

    def predict_scenario(
        self, horizon: int, scenario_events: Sequence[PolicyEvent]
    ) -> ForecastResult:
        """Forecast as if additional, hypothetical events happened ("what if").

        Each scenario event must either use a regressor the model learned during :meth:`fit`
        (e.g. ``pull_forward_before_subsidy_change``), so the learned effect is applied, or carry
        an ``assumed_effect`` in percentage points, which is added to the forecast in the months
        the event is active. Scenario events count as known, whatever their announcement date.

        Args:
            horizon: Number of months to forecast.
            scenario_events: The hypothetical events.

        Returns:
            The scenario forecast; compare it with :meth:`predict` to see the event's effect.

        Raises:
            RuntimeError: If the model has not been fitted.
            ValueError: If a scenario event has neither a learned regressor nor an assumed effect.
        """
        if self._model is None or self._history is None:
            raise RuntimeError(f"{self.name}: call fit() before predict_scenario().")
        learned = [e for e in scenario_events if e.regressor in self.used_regressors]
        assumed = [e for e in scenario_events if e not in learned and e.assumed_effect is not None]
        unusable = [e.name for e in scenario_events if e not in learned and e not in assumed]
        if unusable:
            raise ValueError(
                f"Scenario events {unusable} use regressors the model has not learned "
                f"(learned: {self.used_regressors}); reuse one of them or set assumed_effect."
            )
        months = future_months(self._history, horizon)
        origin_end = self._history[-1] + pd.offsets.MonthEnd(0)
        known = [e for e in self._events if e.announced <= origin_end]
        # Built in one pass so a scenario level replaces the known level instead of adding to it.
        future = build_policy_regressors(months, [*known, *learned])
        forecast = self._model.predict(
            horizon, future[self.used_regressors] if self.used_regressors else None
        )
        # Events the model never saw shift the whole forecast distribution by the assumed effect.
        shift = pd.Series(0.0, index=months)
        for event in assumed:
            active = months == event.month if event.kind == "pulse" else months >= event.month
            shift += active.astype(float) * float(event.assumed_effect or 0.0)
        return ForecastResult(
            f"{self.name}_scenario",
            (forecast.mean + shift).rename(f"{self.name}_scenario"),
            forecast.quantiles.add(shift, axis=0),
        )


def _select_identifiable_regressors(regressors: pd.DataFrame) -> list[str]:
    """Select the regressors whose effects can be estimated separately from the training data.

    A regressor is kept if it varies and is not a linear combination of the regressors kept before
    it (together with a constant). Earlier columns win, so the order in the events file decides.

    Args:
        regressors: The training-period regressors.

    Returns:
        The names of the kept regressors, in column order.
    """
    kept: list[str] = []
    basis = np.ones((len(regressors), 1))
    for column in regressors:
        candidate = np.column_stack([basis, regressors[column].to_numpy()])
        if np.linalg.matrix_rank(candidate) > np.linalg.matrix_rank(basis):
            kept.append(column)
            basis = candidate
    return kept
