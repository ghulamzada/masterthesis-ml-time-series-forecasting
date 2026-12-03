"""Chronos time-series foundation models (Amazon) behind the :class:`Forecaster` interface.

Chronos models are pretrained on a large collection of time series and forecast *zero-shot*:
"fitting" only stores the history, and the forecast comes from one pass of the pretrained network.
They are a modern reference point: a model that was never tuned on this data.

* ``amazon/chronos-2`` (default) forecasts the quantiles 1 % to 99 %;
* ``amazon/chronos-bolt-*`` models only cover 10 % to 90 %. Quantiles outside the range a model
  was trained on are left out, because Chronos would silently replace them with the nearest
  trained quantile (making a "95 %" interval an 80 % one).

Requires the optional ``foundation`` dependencies (``uv sync --extra foundation``). The model
weights are downloaded from Hugging Face on first use and cached.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache
from typing import Any, Self

import numpy as np
import pandas as pd

from bev_ml_forecast.models.model_interface import (
    DEFAULT_QUANTILES,
    ForecastResult,
    future_months,
)

DEFAULT_CHRONOS_MODEL = "amazon/chronos-2"


@cache
def _load_chronos_pipeline(model_id: str) -> Any:
    """Load a Chronos pipeline once per process; backtests reuse it for every fold.

    Args:
        model_id: Hugging Face model id.

    Returns:
        The loaded Chronos pipeline (on the CPU).

    Raises:
        ImportError: If the optional ``foundation`` dependencies are not installed.
    """
    try:
        from chronos import BaseChronosPipeline
    except ImportError as error:
        raise ImportError(
            "Chronos needs the optional dependencies: run `uv sync --extra foundation`."
        ) from error
    return BaseChronosPipeline.from_pretrained(model_id, device_map="cpu")


class ChronosModel:
    """A pretrained Chronos model that forecasts the target zero-shot.

    Args:
        model_id: Hugging Face model id, e.g. ``"amazon/chronos-2"``.
        name: Name of the model in result tables.
        quantiles: Requested quantile levels; levels outside the model's trained range are
            dropped.

    Attributes:
        name: Name of the model in result tables.
        model_id: Hugging Face model id.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_CHRONOS_MODEL,
        *,
        name: str = "chronos",
        quantiles: Sequence[float] = DEFAULT_QUANTILES,
    ) -> None:
        """Store the configuration; the pipeline is loaded on first use."""
        self.name = name
        self.model_id = model_id
        self._requested_quantiles = tuple(sorted(quantiles))
        self._context: np.ndarray | None = None
        self._history: pd.DatetimeIndex | None = None

    def fit(self, y: pd.Series, exogenous: pd.DataFrame | None = None) -> Self:
        """Store the history that the pretrained model forecasts from (no training).

        Args:
            y: The history with a monthly ``DatetimeIndex``.
            exogenous: Not supported; must be ``None``.

        Returns:
            The model itself.

        Raises:
            ValueError: If ``exogenous`` is given.
        """
        if exogenous is not None:
            raise ValueError(f"{self.name} does not support exogenous regressors.")
        _load_chronos_pipeline(self.model_id)
        self._context = y.to_numpy(dtype=np.float32)
        self._history = pd.DatetimeIndex(y.index)
        return self

    def predict(self, horizon: int, future_exogenous: pd.DataFrame | None = None) -> ForecastResult:
        """Forecast the months after the history with the pretrained model.

        Args:
            horizon: Number of months to forecast.
            future_exogenous: Not supported; must be ``None``.

        Returns:
            The model's mean forecast and the quantiles within its trained range.

        Raises:
            RuntimeError: If :meth:`fit` has not been called.
            ValueError: If ``future_exogenous`` is given.
        """
        import torch

        if self._context is None or self._history is None:
            raise RuntimeError(f"{self.name}: call fit() before predict().")
        if future_exogenous is not None:
            raise ValueError(f"{self.name} does not support exogenous regressors.")
        pipeline = _load_chronos_pipeline(self.model_id)
        trained = getattr(pipeline, "quantiles", [0.1, 0.9])
        levels = [q for q in self._requested_quantiles if min(trained) <= q <= max(trained)]
        # A list with one 1-D series is the input format that both Chronos APIs accept.
        quantile_output, mean_output = pipeline.predict_quantiles(
            [torch.tensor(self._context)], prediction_length=horizon, quantile_levels=levels
        )
        quantile_values = _first_series(quantile_output).reshape(horizon, len(levels))
        mean_values = _first_series(mean_output).reshape(horizon)
        # Quantiles of a neural network can cross by tiny amounts; sorting restores their order.
        quantile_values = np.sort(quantile_values, axis=1)
        months = future_months(self._history, horizon)
        mean = pd.Series(mean_values, index=months, name=self.name)
        return ForecastResult(
            self.name, mean, pd.DataFrame(quantile_values, index=months, columns=levels)
        )


def _first_series(output: Any) -> np.ndarray:
    """Return the forecast of the first input series as a float array, for both Chronos APIs.

    Chronos-Bolt returns one tensor for all series, Chronos-2 a list with one tensor per series;
    either may carry a leading axis of length 1.
    """
    tensor = output[0] if isinstance(output, list) else output[:1]
    return np.asarray(tensor.detach().cpu().numpy(), dtype=float)
