"""Build forecasting models from their experiment configuration.

This is the one place that maps a model ``type`` from a YAML file (e.g. ``sarima``) to the class
that implements it, so experiments, tuning and the CLI all create models the same way.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any

from bev_ml_forecast.experiment_config import ModelConfig
from bev_ml_forecast.models.ensemble_model import EnsembleModel
from bev_ml_forecast.models.model_interface import Forecaster
from bev_ml_forecast.models.policy_event_regressors import PolicyEvent, PolicyEventModel


def _build_sarima(params: dict[str, Any], seed: int) -> Forecaster:
    """Build a SARIMA model from ``order``, ``seasonal_order`` and optional ``maxiter``."""
    from bev_ml_forecast.models.sarima_model import SarimaModel

    return SarimaModel(
        tuple(params["order"]),
        tuple(params.get("seasonal_order", (0, 0, 0, 0))),
        maxiter=params.get("maxiter", 50),
    )


def _build_deepar(params: dict[str, Any], seed: int) -> Forecaster:
    """Build a DeepAR model from the :class:`DeepARHyperparameters` fields plus run settings."""
    from bev_ml_forecast.models.deepar_model import DeepARHyperparameters, DeepARModel

    run_settings = {"prediction_length", "num_samples"}
    hyperparameters = DeepARHyperparameters(
        **{k: v for k, v in params.items() if k not in run_settings}
    )
    return DeepARModel(
        hyperparameters,
        seed=seed,
        prediction_length=params.get("prediction_length", 6),
        num_samples=params.get("num_samples", 100),
    )


def _build_chronos(params: dict[str, Any], seed: int) -> Forecaster:
    """Build a Chronos model from an optional ``model_id``."""
    from bev_ml_forecast.models.chronos_model import DEFAULT_CHRONOS_MODEL, ChronosModel

    return ChronosModel(params.get("model_id", DEFAULT_CHRONOS_MODEL))


def _build_bass(params: dict[str, Any], seed: int) -> Forecaster:
    """Build a Bass diffusion model from its keyword settings."""
    from bev_ml_forecast.models.bass_diffusion_model import BassDiffusionModel

    return BassDiffusionModel(seed=seed, **params)


def _statsforecast_builder(factory_name: str) -> Callable[[dict[str, Any], int], Forecaster]:
    """Return a builder for a statsforecast model that takes keyword settings."""

    def build(params: dict[str, Any], seed: int) -> Forecaster:
        """Call the named factory of the baseline or statsforecast module with ``params``."""
        from bev_ml_forecast.models import baseline_models, statsforecast_models

        module = baseline_models if hasattr(baseline_models, factory_name) else statsforecast_models
        factory: Callable[..., Forecaster] = getattr(module, factory_name)
        return factory(**params)

    return build


_MODEL_BUILDERS: dict[str, Callable[[dict[str, Any], int], Forecaster]] = {
    "naive": _statsforecast_builder("naive_model"),
    "seasonal_naive": _statsforecast_builder("seasonal_naive_model"),
    "drift": _statsforecast_builder("drift_model"),
    "auto_arima": _statsforecast_builder("auto_arima_model"),
    "auto_ets": _statsforecast_builder("auto_ets_model"),
    "auto_theta": _statsforecast_builder("auto_theta_model"),
    "sarima": _build_sarima,
    "deepar": _build_deepar,
    "chronos": _build_chronos,
    "bass_diffusion": _build_bass,
}


def build_model(
    config: ModelConfig,
    *,
    seed: int | None = None,
    policy_events: Sequence[PolicyEvent] = (),
    subsidy_amounts: Sequence[PolicyEvent] = (),
    experiment_models: Mapping[str, ModelConfig] | None = None,
) -> Forecaster:
    """Create an unfitted model from its configuration.

    Args:
        config: The model's configuration.
        seed: Seed of stochastic models; defaults to the first seed of the configuration.
        policy_events: The subsidy events; required if ``config.policy_events`` is set.
        subsidy_amounts: The subsidy amount levels; required if ``config.subsidy_amounts`` is set.
        experiment_models: All models of the experiment by name; required for an ensemble, whose
            ``params.members`` refer to them.

    Returns:
        The model, named ``config.name``; wrapped in a :class:`PolicyEventModel` if the
        configuration asks for policy events or subsidy amounts.

    Raises:
        ValueError: If the configuration needs events, amounts or member models that are not given.
    """
    chosen_seed = config.seeds[0] if seed is None else seed
    if config.type == "ensemble":
        if experiment_models is None:
            raise ValueError(f"{config.name}: an ensemble needs the experiment's models.")
        members = [experiment_models[name] for name in config.params["members"]]
        return EnsembleModel(
            [
                partial(
                    build_model,
                    member,
                    seed=chosen_seed,
                    policy_events=policy_events,
                    subsidy_amounts=subsidy_amounts,
                )
                for member in members
            ],
            combination=config.params.get("combination", "median"),
            name=config.name,
        )
    build = _MODEL_BUILDERS[config.type]
    regressor_events = [
        *(policy_events if config.policy_events else ()),
        *(subsidy_amounts if config.subsidy_amounts else ()),
    ]
    if config.policy_events and not policy_events:
        raise ValueError(f"{config.name}: policy_events is set, but no events were loaded.")
    if config.subsidy_amounts and not subsidy_amounts:
        raise ValueError(f"{config.name}: subsidy_amounts is set, but no amounts were loaded.")
    if regressor_events:
        return PolicyEventModel(
            lambda: build(config.params, chosen_seed), regressor_events, name=config.name
        )
    model = build(config.params, chosen_seed)
    model.name = config.name
    return model
