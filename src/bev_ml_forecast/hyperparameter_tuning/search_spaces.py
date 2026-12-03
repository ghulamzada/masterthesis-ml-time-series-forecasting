"""Search spaces of the hyperparameter searches, and how a candidate becomes a model.

A *candidate* is a plain ``dict`` of hyperparameters, e.g. ``{"p": 3, "d": 2, ...}``. Each model
family has a function that builds a model from a candidate, so grid search and Optuna share the
same models.

The thesis' search spaces are kept for faithful reproduction. For DeepAR, an improved space is
added: the thesis allowed up to 30 stacked LSTM layers, which is far more than 60 monthly values
can support, and sampled the learning rate uniformly instead of on a log scale.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import Any

from bev_ml_forecast.models.deepar_model import DeepARHyperparameters, DeepARModel
from bev_ml_forecast.models.sarima_model import SarimaModel

Candidate = dict[str, Any]
MONTHS_PER_YEAR = 12

# The thesis searched every SARIMA order from 0 to 4 (5^6 = 15,625 combinations).
THESIS_SARIMA_GRID: dict[str, Sequence[int]] = {name: range(5) for name in "pdqPDQ"}

# A compact grid for longer series: low orders generalise better than the thesis' 0-4 everywhere.
SMALL_SARIMA_GRID: dict[str, Sequence[int]] = {
    "p": range(3),
    "d": range(2),
    "q": range(3),
    "P": range(2),
    "D": range(2),
    "Q": range(2),
}


def expand_parameter_grid(grid: Mapping[str, Sequence[Any]]) -> list[Candidate]:
    """Expand a grid (values per hyperparameter) into all combinations.

    Args:
        grid: Hyperparameter name to its candidate values.

    Returns:
        One candidate per combination, in lexicographic order of the values.

    Example:
        >>> expand_parameter_grid({"p": [0, 1], "q": [0]})
        [{'p': 0, 'q': 0}, {'p': 1, 'q': 0}]
    """
    names = list(grid)
    return [dict(zip(names, values, strict=True)) for values in itertools.product(*grid.values())]


def build_sarima_from_candidate(
    candidate: Candidate, *, name: str = "sarima", maxiter: int = 50
) -> SarimaModel:
    """Build a SARIMA(X) model from a candidate with the keys ``p, d, q, P, D, Q``.

    Args:
        candidate: The orders; the seasonal period is always 12 months.
        name: Name of the model in result tables.
        maxiter: Maximum optimizer iterations (the thesis' grid searches used 100, its final
            models the statsmodels default of 50).

    Returns:
        An unfitted SARIMA model.
    """
    order = (candidate["p"], candidate["d"], candidate["q"])
    seasonal_order = (candidate["P"], candidate["D"], candidate["Q"], MONTHS_PER_YEAR)
    return SarimaModel(order, seasonal_order, name=name, maxiter=maxiter)


def thesis_sarima_space(trial: Any) -> Candidate:
    """Sample SARIMA orders from the thesis' Optuna space (every order from 0 to 4).

    Args:
        trial: An ``optuna.Trial``.

    Returns:
        The sampled orders.
    """
    return {name: trial.suggest_int(name, 0, 4) for name in "pdqPDQ"}


def small_sarima_space(trial: Any) -> Candidate:
    """Sample SARIMA orders from the compact space of :data:`SMALL_SARIMA_GRID`.

    Args:
        trial: An ``optuna.Trial``.

    Returns:
        The sampled orders.
    """
    return {
        name: trial.suggest_int(name, 0, max(values)) for name, values in SMALL_SARIMA_GRID.items()
    }


def thesis_deepar_space(trial: Any, *, max_context_length: int) -> Candidate:
    """Sample DeepAR settings from the thesis' Optuna space.

    Args:
        trial: An ``optuna.Trial``.
        max_context_length: Upper bound of the context length (the training length).

    Returns:
        The sampled hyperparameters (keys of :class:`DeepARHyperparameters`).
    """
    return {
        "num_layers": trial.suggest_int("num_layers", 2, 30),
        "hidden_size": trial.suggest_int("hidden_size", 2, 100),
        "dropout_rate": trial.suggest_float("dropout_rate", 0.0, 0.2),
        "epochs": trial.suggest_int("epochs", 5, 50),
        "batch_size": trial.suggest_int("batch_size", 5, 30),
        "num_batches_per_epoch": trial.suggest_int("num_batches_per_epoch", 5, 30),
        "learning_rate": trial.suggest_float("learning_rate", 0.001, 0.1),
        "context_length": trial.suggest_int("context_length", 2, max_context_length),
    }


def deepar_space(trial: Any, *, max_context_length: int) -> Candidate:
    """Sample DeepAR settings from a search space suited to short monthly series.

    Compared with the thesis: at most 4 LSTM layers (deeper networks overfit 60 values), the
    learning rate on a log scale (its effect is multiplicative), and a context of at least one
    year so that the network sees a full seasonal cycle.

    Args:
        trial: An ``optuna.Trial``.
        max_context_length: Upper bound of the context length (the training length).

    Returns:
        The sampled hyperparameters (keys of :class:`DeepARHyperparameters`).
    """
    return {
        "num_layers": trial.suggest_int("num_layers", 1, 4),
        "hidden_size": trial.suggest_int("hidden_size", 8, 64, log=True),
        "dropout_rate": trial.suggest_float("dropout_rate", 0.0, 0.3),
        "epochs": trial.suggest_int("epochs", 10, 60),
        "batch_size": trial.suggest_int("batch_size", 8, 64, log=True),
        "num_batches_per_epoch": trial.suggest_int("num_batches_per_epoch", 10, 50),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-1, log=True),
        "context_length": trial.suggest_int(
            "context_length", min(MONTHS_PER_YEAR, max_context_length), max_context_length
        ),
    }


def build_deepar_from_candidate(
    candidate: Candidate, *, seed: int = 7, name: str = "deepar", num_samples: int = 100
) -> DeepARModel:
    """Build a DeepAR model from a candidate with the keys of :class:`DeepARHyperparameters`.

    Args:
        candidate: The hyperparameters.
        seed: Seed of the model's training and sampling.
        name: Name of the model in result tables.
        num_samples: Number of sampled future paths.

    Returns:
        An unfitted DeepAR model.
    """
    return DeepARModel(
        DeepARHyperparameters(**candidate), seed=seed, name=name, num_samples=num_samples
    )
