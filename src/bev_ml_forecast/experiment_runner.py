"""Run experiments from their configuration: backtest, tune and forecast.

This module connects the pieces: it loads the dataset named in an :class:`ExperimentConfig`,
builds the models with :func:`build_model`, evaluates them with the backtest engine, tunes them
with the hyperparameter searches and produces forecasts (including "what if" scenarios). The CLI
only parses arguments and writes the returned tables.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from bev_ml_forecast.data_preparation.dataset_loaders import (
    GERMANY,
    TARGET,
    load_germany_series,
    load_thesis_multivariate,
    load_thesis_univariate,
)
from bev_ml_forecast.data_preparation.thesis_preprocessing import (
    apply_thesis_outlier_fixes,
    select_countries_above_mean_share,
)
from bev_ml_forecast.evaluation.time_series_cross_validation import (
    BacktestFold,
    FutureExogenous,
    make_holdout_fold,
    make_rolling_origin_folds,
    run_backtest,
)
from bev_ml_forecast.experiment_config import ExperimentConfig, ModelConfig
from bev_ml_forecast.hyperparameter_tuning import search_spaces
from bev_ml_forecast.hyperparameter_tuning.validation_scoring import make_validation_folds
from bev_ml_forecast.models.model_builder import build_model
from bev_ml_forecast.models.model_interface import Forecaster, ForecastResult
from bev_ml_forecast.models.policy_event_regressors import (
    PolicyEvent,
    PolicyEventModel,
    load_policy_events,
)
from bev_ml_forecast.models.sarimax_future_regressors import (
    estimate_future_regressors_from_last_year,
)
from bev_ml_forecast.project_paths import ProjectPaths, get_paths

POLICY_EVENTS_FILE = "subsidy_policy_events.yaml"
SUBSIDY_AMOUNTS_FILE = "subsidy_amounts.yaml"
SARIMA_ORDER_KEYS = ("p", "d", "q", "P", "D", "Q")


@dataclass(frozen=True)
class ExperimentData:
    """The target series and, for the multivariate dataset, the other countries.

    Attributes:
        y: The target (Germany's BEV share in percent), indexed by month.
        exogenous: The other countries' shares with the same index, or ``None``.
    """

    y: pd.Series
    exogenous: pd.DataFrame | None


def load_experiment_data(
    config: ExperimentConfig, paths: ProjectPaths | None = None
) -> ExperimentData:
    """Load and prepare the dataset of an experiment.

    The multivariate dataset is prepared exactly as in the thesis: Ireland's outlier is fixed and
    the 21 countries with a mean share above 3 % are kept.

    Args:
        config: The experiment configuration.
        paths: The project paths (defaults to this repository).

    Returns:
        The target and, for the multivariate dataset, the other countries.
    """
    paths = paths or get_paths()
    if config.dataset == "thesis_univariate":
        return ExperimentData(load_thesis_univariate(paths), None)
    if config.dataset == "germany":
        return ExperimentData(load_germany_series(paths)[TARGET].rename(TARGET), None)
    frame = apply_thesis_outlier_fixes(load_thesis_multivariate(paths))
    frame = frame[select_countries_above_mean_share(frame)]
    return ExperimentData(frame[GERMANY].rename(TARGET), frame.drop(columns=GERMANY))


def load_shared_model_inputs(
    config: ExperimentConfig, paths: ProjectPaths | None = None
) -> dict[str, Any]:
    """Load what models need besides the data: subsidy events, subsidy amounts, other models.

    Files are only read if a model of the experiment uses them.

    Args:
        config: The experiment configuration.
        paths: The project paths (defaults to this repository).

    Returns:
        Keyword arguments for :func:`build_model`: ``policy_events``, ``subsidy_amounts`` and
        ``experiment_models`` (all models by name, for ensembles).
    """
    configs = (paths or get_paths()).configs
    uses_events = any(model.policy_events for model in config.models)
    uses_amounts = any(model.subsidy_amounts for model in config.models)
    return {
        "policy_events": load_policy_events(configs / POLICY_EVENTS_FILE) if uses_events else [],
        "subsidy_amounts": load_policy_events(configs / SUBSIDY_AMOUNTS_FILE)
        if uses_amounts
        else [],
        "experiment_models": {model.name: model for model in config.models},
    }


def make_evaluation_folds(config: ExperimentConfig, n_observations: int) -> list[BacktestFold]:
    """Create the test folds of an experiment's evaluation.

    Args:
        config: The experiment configuration.
        n_observations: Length of the target series.

    Returns:
        One holdout fold, or the rolling folds over the last ``test_months`` months.
    """
    evaluation = config.evaluation
    if evaluation.method == "holdout":
        return [make_holdout_fold(n_observations, evaluation.horizon)]
    return make_rolling_origin_folds(
        n_observations,
        horizon=evaluation.horizon,
        min_train_size=n_observations - evaluation.test_months,
        step=evaluation.step,
    )


def count_training_months(config: ExperimentConfig, n_observations: int) -> int:
    """Return the number of months before the test period (the data available for tuning).

    Args:
        config: The experiment configuration.
        n_observations: Length of the target series.

    Returns:
        The training length.
    """
    evaluation = config.evaluation
    held_out = evaluation.horizon if evaluation.method == "holdout" else evaluation.test_months
    return n_observations - held_out


def _future_exogenous_option(model: ModelConfig) -> FutureExogenous:
    """Translate a model's ``future_exogenous`` setting into the backtest engine's option."""
    if model.future_exogenous == "seasonal_heuristic":
        return estimate_future_regressors_from_last_year
    return model.future_exogenous


def _exogenous_for_model(model: ModelConfig, data: ExperimentData) -> pd.DataFrame | None:
    """Return the exogenous series a model uses, or ``None``."""
    return data.exogenous if model.exogenous == "other_countries" else None


@dataclass(frozen=True)
class BacktestOutcome:
    """Results of an experiment's backtest.

    Attributes:
        scores: One row per model with each metric averaged over folds; for several seeds the
            mean over seeds plus ``rmse_sd`` (standard deviation of the RMSE across seeds).
        fold_scores: One row per model, seed and fold.
        forecasts: One row per model, seed, fold and forecast month.
    """

    scores: pd.DataFrame
    fold_scores: pd.DataFrame
    forecasts: pd.DataFrame


def run_experiment_backtest(
    config: ExperimentConfig,
    *,
    models: Sequence[str] | None = None,
    n_jobs: int = 1,
    paths: ProjectPaths | None = None,
    progress: Callable[[str], None] | None = None,
) -> BacktestOutcome:
    """Evaluate the experiment's models on its test folds.

    Args:
        config: The experiment configuration.
        models: Names of the models to evaluate (default: all).
        n_jobs: Number of folds fitted in parallel.
        paths: The project paths (defaults to this repository).
        progress: Called with one-line progress messages (per model, seed and fold).

    Returns:
        The scores and forecasts of all models.
    """
    data = load_experiment_data(config, paths)
    model_inputs = load_shared_model_inputs(config, paths)
    folds = make_evaluation_folds(config, len(data.y))
    selected = [config.get_model(name) for name in models] if models else config.models
    score_rows, fold_tables, forecast_tables = [], [], []
    for number, model in enumerate(selected, start=1):
        seed_scores = []
        for seed in model.seeds:
            if progress is not None:
                seeds = f", seed {seed}" if len(model.seeds) > 1 else ""
                progress(f"[{number}/{len(selected)}] {model.name}{seeds}: {len(folds)} fold(s)")
            started = time.perf_counter()
            result = run_backtest(
                partial(build_model, model, seed=seed, **model_inputs),
                data.y,
                folds,
                exogenous=_exogenous_for_model(model, data),
                future_exogenous=_future_exogenous_option(model),
                n_jobs=n_jobs,
                progress=progress,
            )
            if progress is not None:
                progress(
                    f"  -> mean RMSE {result.mean_scores['rmse']:.3f} "
                    f"({time.perf_counter() - started:.0f} s)"
                )
            seed_scores.append(result.mean_scores)
            fold_tables.append(result.fold_scores.reset_index().assign(model=model.name, seed=seed))
            forecast_tables.append(result.forecasts.assign(model=model.name, seed=seed))
        per_seed = pd.DataFrame(seed_scores)
        row = per_seed.mean().rename(model.name)
        if len(per_seed) > 1:
            row["rmse_sd"] = per_seed["rmse"].std(ddof=1)
        row["seeds"] = len(per_seed)
        score_rows.append(row)
    scores = pd.DataFrame(score_rows).rename_axis("model")
    scores["seeds"] = scores["seeds"].astype(int)
    return BacktestOutcome(
        scores,
        pd.concat(fold_tables, ignore_index=True),
        pd.concat(forecast_tables, ignore_index=True),
    )


def apply_candidate_to_params(model: ModelConfig, candidate: dict[str, Any]) -> dict[str, Any]:
    """Merge a tuning candidate into a model's parameters.

    SARIMA candidates (keys ``p, d, q, P, D, Q``) become ``order`` and ``seasonal_order``; other
    candidates (e.g. DeepAR) replace the parameters of the same name.

    Args:
        model: The base model configuration.
        candidate: The candidate hyperparameters.

    Returns:
        The model parameters with the candidate applied.

    Example:
        >>> from bev_ml_forecast.experiment_config import ModelConfig
        >>> base = ModelConfig(name="s", type="sarima", params={"order": [1, 0, 0]})
        >>> apply_candidate_to_params(base, {"p": 3, "d": 2, "q": 1, "P": 1, "D": 0, "Q": 0})
        {'order': [3, 2, 1], 'seasonal_order': [1, 0, 0, 12]}
    """
    params = dict(model.params)
    if set(SARIMA_ORDER_KEYS) <= set(candidate):
        p, d, q, seasonal_p, seasonal_d, seasonal_q = (int(candidate[k]) for k in SARIMA_ORDER_KEYS)
        params["order"] = [p, d, q]
        params["seasonal_order"] = [seasonal_p, seasonal_d, seasonal_q, 12]
        extra = {k: v for k, v in candidate.items() if k not in SARIMA_ORDER_KEYS}
        return params | extra
    return params | candidate


@dataclass(frozen=True)
class TuningOutcome:
    """Results of an experiment's hyperparameter tuning.

    Attributes:
        model_name: Name of the tuned model.
        best_params: The chosen model parameters (ready to paste into the configuration).
        selection_score: Score of the chosen candidate on the selection folds.
        candidates: One row per evaluated candidate, best first.
        test_scores: Scores of the chosen model on the experiment's test folds.
    """

    model_name: str
    best_params: dict[str, Any]
    selection_score: float
    candidates: pd.DataFrame
    test_scores: pd.Series


def run_experiment_tuning(
    config: ExperimentConfig,
    *,
    n_jobs: int = -1,
    paths: ProjectPaths | None = None,
    progress: Callable[[str], None] | None = None,
) -> TuningOutcome:
    """Tune the configured model, then score the chosen settings once on the test folds.

    With ``selection: validation``, candidates are scored on validation folds inside the
    training period only. With ``selection: test`` they are scored on the test folds, which
    reproduces the thesis' procedure but makes the reported test score optimistic.

    Args:
        config: The experiment configuration; ``config.tuning`` must be set.
        n_jobs: Number of candidates (grid search) evaluated in parallel.
        paths: The project paths (defaults to this repository).
        progress: Called with one-line progress messages (per grid batch or Optuna trial).

    Returns:
        The chosen parameters, all candidates and the chosen model's test scores.

    Raises:
        ValueError: If the configuration has no tuning section.
    """
    from bev_ml_forecast.hyperparameter_tuning.auto_arima_search import (
        select_orders_with_auto_arima,
    )
    from bev_ml_forecast.hyperparameter_tuning.grid_search import run_grid_search
    from bev_ml_forecast.hyperparameter_tuning.optuna_search import (
        optuna_trials_table,
        run_optuna_search,
    )

    if config.tuning is None:
        raise ValueError(f"{config.name}: the configuration has no tuning section.")
    tuning = config.tuning
    model = config.get_model(tuning.model)
    data = load_experiment_data(config, paths)
    model_inputs = load_shared_model_inputs(config, paths)
    exogenous = _exogenous_for_model(model, data)

    if tuning.selection == "test":
        y, folds, x = data.y, make_evaluation_folds(config, len(data.y)), exogenous
    else:
        n_train = count_training_months(config, len(data.y))
        y = data.y.iloc[:n_train]
        x = None if exogenous is None else exogenous.iloc[:n_train]
        folds = make_validation_folds(
            n_train,
            horizon=config.evaluation.horizon,
            n_folds=tuning.validation_folds,
            step=tuning.validation_step,
        )

    def make(candidate: dict[str, Any]) -> Forecaster:
        """Build the tuned model with a candidate applied."""
        params = apply_candidate_to_params(model, candidate | tuning.fixed_params)
        return build_model(model.model_copy(update={"params": params}), **model_inputs)

    options: dict[str, Any] = {"exogenous": x, "future_exogenous": _future_exogenous_option(model)}
    if tuning.method == "auto_arima":
        result = select_orders_with_auto_arima(y, x)
        best, score = result.candidate, result.information_criterion
        candidates = pd.DataFrame([best | {"aic": score}])
    elif tuning.method == "grid":
        grid = (
            search_spaces.THESIS_SARIMA_GRID
            if tuning.search_space == "thesis_sarima"
            else search_spaces.SMALL_SARIMA_GRID
        )
        candidates = run_grid_search(
            make,
            search_spaces.expand_parameter_grid(grid),
            y,
            folds,
            n_jobs=n_jobs,
            progress=progress,
            **options,
        )
        best = {k: candidates.iloc[0][k] for k in grid}
        score = float(candidates.iloc[0]["score"])
    else:
        space = _optuna_search_space(tuning.search_space, max_context_length=folds[0].train_end)
        study = run_optuna_search(
            make,
            space,
            y,
            folds,
            n_trials=tuning.n_trials,
            study_name=f"{config.name}_{model.name}_{tuning.search_space}_{tuning.selection}",
            storage_path=(paths or get_paths()).results / "tuning" / "optuna_studies.db",
            progress=progress,
            **options,
        )
        best, score, candidates = (
            dict(study.best_params),
            float(study.best_value),
            optuna_trials_table(study),
        )

    best_params = apply_candidate_to_params(model, best | tuning.fixed_params)
    tuned = model.model_copy(update={"params": best_params})
    test = run_backtest(
        lambda: build_model(tuned, **model_inputs),
        data.y,
        make_evaluation_folds(config, len(data.y)),
        exogenous=exogenous,
        future_exogenous=_future_exogenous_option(model),
    )
    return TuningOutcome(model.name, best_params, score, candidates, test.mean_scores)


def _optuna_search_space(
    name: str | None, *, max_context_length: int
) -> Callable[[Any], dict[str, Any]]:
    """Return the Optuna search space function of the given name."""
    if name == "thesis_sarima":
        return search_spaces.thesis_sarima_space
    if name == "small_sarima":
        return search_spaces.small_sarima_space
    if name == "thesis_deepar":
        return lambda trial: search_spaces.thesis_deepar_space(
            trial, max_context_length=max_context_length
        )
    return lambda trial: search_spaces.deepar_space(trial, max_context_length=max_context_length)


def forecast_with_experiment_model(
    config: ExperimentConfig,
    model_name: str,
    *,
    horizon: int | None = None,
    scenario_events: Sequence[PolicyEvent] = (),
    paths: ProjectPaths | None = None,
) -> pd.DataFrame:
    """Fit a model on all available data and forecast the next months.

    For stochastic models the forecasts of all configured seeds are averaged. With scenario
    events, the model must use policy events; the table then holds the baseline forecast, the
    scenario forecast and their difference.

    Args:
        config: The experiment configuration.
        model_name: Name of the model to use.
        horizon: Months to forecast (default: the evaluation horizon).
        scenario_events: Hypothetical events for a "what if" forecast.
        paths: The project paths (defaults to this repository).

    Returns:
        One row per forecast month with the point forecast and quantile columns (``q0.025`` ...),
        plus ``scenario_mean`` and ``scenario_effect`` for scenario forecasts.

    Raises:
        ValueError: If scenario events are given for a model without policy events.
    """
    model = config.get_model(model_name)
    if scenario_events and not (model.policy_events or model.subsidy_amounts):
        raise ValueError(
            f"{model_name}: scenarios need a model with policy_events or subsidy_amounts."
        )
    data = load_experiment_data(config, paths)
    model_inputs = load_shared_model_inputs(config, paths)
    exogenous = _exogenous_for_model(model, data)
    steps = horizon or config.evaluation.horizon
    future_x = None
    if exogenous is not None and model.type == "sarima":
        # The future is unknown, so the thesis' seasonal heuristic replaces "actual" values.
        future_x = estimate_future_regressors_from_last_year(data.y, exogenous, steps)

    baselines: list[ForecastResult] = []
    scenarios: list[ForecastResult] = []
    for seed in model.seeds:
        forecaster = build_model(model, seed=seed, **model_inputs)
        forecaster.fit(data.y, exogenous)
        baselines.append(forecaster.predict(steps, future_x).clip())
        if scenario_events and isinstance(forecaster, PolicyEventModel):
            scenarios.append(forecaster.predict_scenario(steps, scenario_events).clip())

    table = _average_forecasts(baselines)
    if scenarios:
        table["scenario_mean"] = _average_forecasts(scenarios)["mean"]
        table["scenario_effect"] = table["scenario_mean"] - table["mean"]
    return table


def _average_forecasts(forecasts: Sequence[ForecastResult]) -> pd.DataFrame:
    """Average forecasts (e.g. of several seeds) into one table with mean and quantile columns."""
    mean = np.mean([f.mean.to_numpy() for f in forecasts], axis=0)
    quantiles = sum(f.quantiles for f in forecasts) / len(forecasts)
    table = pd.DataFrame({"mean": mean}, index=forecasts[0].mean.index)
    for level in forecasts[0].quantile_levels:
        table[f"q{level:g}"] = quantiles[level].to_numpy()
    return table
