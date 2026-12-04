"""Experiment configurations: which data, which models and how they are evaluated, tuned and run.

An experiment is described in a YAML file (see ``configs/thesis_reproduction/`` and
``configs/experiments_2017_to_today/``) and validated with pydantic, so a typo or an impossible
combination fails right when the file is loaded, not after an hour of training. Example::

    name: sarima_univariate
    dataset: thesis_univariate
    evaluation: {method: holdout, horizon: 6}
    models:
      - name: sarima
        type: sarima
        params: {order: [3, 2, 1], seasonal_order: [1, 0, 0, 12]}
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

DatasetName = Literal["thesis_univariate", "thesis_multivariate", "germany"]
ModelType = Literal[
    "naive",
    "seasonal_naive",
    "drift",
    "auto_arima",
    "auto_ets",
    "auto_theta",
    "sarima",
    "deepar",
    "chronos",
    "bass_diffusion",
    "ensemble",
]
# Model types whose fit/predict accept regressors (needed for policy events and SARIMAX).
REGRESSOR_MODEL_TYPES = frozenset({"sarima", "auto_arima"})


class _StrictModel(BaseModel):
    """Base class that rejects unknown keys, so misspelled settings are reported."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class EvaluationConfig(_StrictModel):
    """How the models are evaluated.

    Attributes:
        method: ``holdout`` (the last ``horizon`` months, as in the thesis) or ``rolling``
            (a rolling-origin backtest over the last ``test_months`` months).
        horizon: Forecast horizon in months.
        test_months: Rolling only: the folds forecast into these last months of the data.
        step: Rolling only: months between two fold origins.
    """

    method: Literal["holdout", "rolling"] = "holdout"
    horizon: int = Field(6, ge=1, le=24)
    test_months: int = Field(24, ge=1)
    step: int = Field(1, ge=1)


class ModelConfig(_StrictModel):
    """One model of an experiment.

    Attributes:
        name: Unique name of the model in result tables.
        type: The model family (see :data:`ModelType`).
        params: Settings of the model family, e.g. ``order`` for SARIMA, the
            :class:`DeepARHyperparameters` fields for DeepAR, or ``members`` (names of other
            models of the experiment) and ``combination`` (median or mean) for an ensemble.
        policy_events: Add the German subsidy events (``configs/subsidy_policy_events.yaml``) as
            regressors; only for model types that accept regressors.
        subsidy_amounts: Add the federal BEV subsidy in EUR thousand
            (``configs/subsidy_amounts.yaml``) as a numeric regressor; same model types.
        exogenous: ``other_countries`` uses the other countries' shares of the multivariate
            dataset (SARIMAX regressors, or related series for a global DeepAR).
        future_exogenous: How a SARIMAX forecast gets the other countries' future values:
            ``actual`` (the observed values, as in the thesis' test; evaluation only) or
            ``seasonal_heuristic`` (the thesis' estimate for real forecasts).
        seeds: Seeds of stochastic models (DeepAR); results are averaged over them.
    """

    name: str
    type: ModelType
    params: dict[str, Any] = Field(default_factory=dict)
    policy_events: bool = False
    subsidy_amounts: bool = False
    exogenous: Literal["none", "other_countries"] = "none"
    future_exogenous: Literal["none", "actual", "seasonal_heuristic"] = "none"
    seeds: list[int] = Field(default_factory=lambda: [7], min_length=1)

    @model_validator(mode="after")
    def _check_combinations(self) -> ModelConfig:
        """Reject combinations of settings that a model cannot use.

        Returns:
            The validated configuration.

        Raises:
            ValueError: If regressors are requested from a model that cannot use them, or the
                future exogenous setting does not fit the model.
        """
        if (self.policy_events or self.subsidy_amounts) and self.type not in REGRESSOR_MODEL_TYPES:
            raise ValueError(
                f"{self.name}: policy_events and subsidy_amounts need a model with regressors "
                "(sarima, auto_arima)."
            )
        if self.type == "ensemble" and len(self.params.get("members", [])) < 2:
            raise ValueError(
                f"{self.name}: an ensemble needs params.members with two or more models."
            )
        if self.type == "ensemble" and self.params.get("combination", "median") not in {
            "median",
            "mean",
        }:
            raise ValueError(f"{self.name}: params.combination must be 'median' or 'mean'.")
        if self.exogenous == "other_countries":
            if self.type not in {"sarima", "deepar"}:
                raise ValueError(f"{self.name}: other_countries works with sarima or deepar only.")
            if self.type == "sarima" and self.future_exogenous == "none":
                raise ValueError(
                    f"{self.name}: a SARIMAX needs future_exogenous 'actual' or 'seasonal_heuristic'."
                )
            if self.type == "deepar" and self.future_exogenous != "none":
                raise ValueError(
                    f"{self.name}: DeepAR needs no future values; use future_exogenous 'none'."
                )
        elif self.future_exogenous != "none":
            raise ValueError(f"{self.name}: future_exogenous needs exogenous 'other_countries'.")
        return self


class TuningConfig(_StrictModel):
    """Hyperparameter tuning of one model of the experiment.

    Attributes:
        model: Name of the model to tune; its config is the base that candidates modify.
        method: ``grid`` (all combinations), ``optuna`` (Bayesian search) or ``auto_arima``
            (stepwise search by information criterion; SARIMA only).
        search_space: Name of the search space: ``thesis_sarima``, ``small_sarima``,
            ``thesis_deepar`` or ``deepar``.
        n_trials: Optuna only: number of trials.
        selection: ``validation`` (folds before the test period; recommended) or ``test`` (the
            test months, as in the thesis; only for reproducing it).
        validation_folds: Number of validation folds.
        validation_step: Months between two validation fold origins.
        fixed_params: Settings added to every candidate, e.g. ``{maxiter: 100}`` as in the thesis'
            grid searches.
    """

    model: str
    method: Literal["grid", "optuna", "auto_arima"]
    search_space: Literal["thesis_sarima", "small_sarima", "thesis_deepar", "deepar"] | None = None
    n_trials: int = Field(100, ge=1)
    selection: Literal["validation", "test"] = "validation"
    validation_folds: int = Field(3, ge=1)
    validation_step: int = Field(3, ge=1)
    fixed_params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_search_space(self) -> TuningConfig:
        """Require a search space for grid and Optuna searches.

        Returns:
            The validated configuration.

        Raises:
            ValueError: If ``grid`` or ``optuna`` has no search space, or ``grid`` uses an
                Optuna-only space.
        """
        if self.method != "auto_arima" and self.search_space is None:
            raise ValueError(f"tuning method {self.method!r} needs a search_space.")
        if self.method == "grid" and self.search_space not in {"thesis_sarima", "small_sarima"}:
            raise ValueError(
                "grid search supports the SARIMA spaces only (thesis_sarima, small_sarima)."
            )
        return self


class ExperimentConfig(_StrictModel):
    """A complete experiment: data, evaluation, models and optional tuning.

    Attributes:
        name: Name of the experiment; results are written to ``results/<name>/``.
        description: Free text for humans.
        dataset: ``thesis_univariate`` / ``thesis_multivariate`` (the thesis CSVs) or
            ``germany`` (KBA-extended series, 2017 to today).
        evaluation: How the models are evaluated.
        models: The models to evaluate (at least one).
        tuning: Optional hyperparameter tuning of one of the models.
    """

    name: str
    description: str = ""
    dataset: DatasetName
    evaluation: EvaluationConfig = EvaluationConfig()
    models: list[ModelConfig] = Field(min_length=1)
    tuning: TuningConfig | None = None

    @model_validator(mode="after")
    def _check_references(self) -> ExperimentConfig:
        """Check that names are unique and references point to existing models.

        Returns:
            The validated configuration.

        Raises:
            ValueError: If model names repeat, the tuned model does not exist, a model uses
                other countries without the multivariate dataset, or an ensemble member is invalid.
        """
        names = [model.name for model in self.models]
        if len(set(names)) != len(names):
            raise ValueError(f"Model names must be unique: {names}")
        if self.tuning is not None and self.tuning.model not in names:
            raise ValueError(f"tuning.model {self.tuning.model!r} is not one of {names}.")
        if self.dataset != "thesis_multivariate" and any(
            m.exogenous == "other_countries" for m in self.models
        ):
            raise ValueError("exogenous 'other_countries' needs the thesis_multivariate dataset.")
        for model in self.models:
            if model.type != "ensemble":
                continue
            for member in model.params["members"]:
                if member not in names or self.get_model(member).type == "ensemble":
                    raise ValueError(
                        f"{model.name}: member {member!r} must be a non-ensemble model."
                    )
                if self.get_model(member).exogenous != "none":
                    raise ValueError(
                        f"{model.name}: member {member!r} must not use other countries."
                    )
        return self

    def get_model(self, name: str) -> ModelConfig:
        """Return the model configuration with the given name.

        Args:
            name: Name of the model.

        Returns:
            The model's configuration.

        Raises:
            KeyError: If no model has this name.
        """
        for model in self.models:
            if model.name == name:
                return model
        raise KeyError(f"No model named {name!r}; available: {[m.name for m in self.models]}")


def load_experiment_config(path: Path) -> ExperimentConfig:
    """Read and validate an experiment configuration from a YAML file.

    Args:
        path: The YAML file.

    Returns:
        The validated configuration.

    Raises:
        pydantic.ValidationError: If the file does not describe a valid experiment.
    """
    return ExperimentConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
