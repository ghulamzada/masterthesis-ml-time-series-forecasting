"""DeepAR (gluonts, PyTorch backend) behind the :class:`Forecaster` interface.

DeepAR is an autoregressive recurrent network that learns a probability distribution of the next
value and forecasts by sampling many future paths. The thesis ran it on gluonts' MXNet backend,
which is no longer maintained; this port uses gluonts' PyTorch backend instead. The architecture
is the same, but the numbers differ, so results are reported over several seeds.

Fitted with ``exogenous`` series (e.g. other countries' BEV shares), the model becomes one *global*
DeepAR trained on all series at once. Each series gets its own category, so the network can learn
country-specific behaviour. Unlike SARIMAX, the forecast needs no future values of these series.
"""

from __future__ import annotations

import logging
import tempfile
import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
import pandas as pd

from bev_ml_forecast.models.model_interface import (
    DEFAULT_QUANTILES,
    ForecastResult,
    future_months,
)


@dataclass(frozen=True)
class DeepARHyperparameters:
    """Network and training settings of a DeepAR model.

    Attributes:
        context_length: Number of past months the network reads before forecasting.
        num_layers: Number of stacked LSTM layers.
        hidden_size: LSTM cells per layer (called ``num_cells`` in the thesis' MXNet code).
        dropout_rate: Dropout between the LSTM layers.
        learning_rate: Initial learning rate of the Adam optimizer.
        epochs: Number of training epochs.
        batch_size: Number of training windows per batch.
        num_batches_per_epoch: Number of batches per epoch.
    """

    context_length: int
    num_layers: int = 2
    hidden_size: int = 40
    dropout_rate: float = 0.1
    learning_rate: float = 1e-3
    epochs: int = 100
    batch_size: int = 32
    num_batches_per_epoch: int = 50


@contextmanager
def _silence_known_library_warnings() -> Iterator[None]:
    """Silence known, harmless messages of gluonts and PyTorch Lightning temporarily.

    Lightning logs hardware and checkpoint notes and warns that no GPU and no validation data are
    used (both intended here); gluonts triggers deprecation warnings inside pandas, numpy and
    PyTorch. Other warnings still show.
    """
    logger = logging.getLogger("lightning.pytorch")
    previous_level = logger.level
    logger.setLevel(logging.WARNING)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        warnings.simplefilter("ignore", DeprecationWarning)
        for message in (
            "GPU available but not used",
            "You defined a `validation_step`",
            ".*LeafSpec",
            "Using a non-tuple sequence for multidimensional indexing",
        ):
            warnings.filterwarnings("ignore", message=message)
        try:
            yield
        finally:
            logger.setLevel(previous_level)


class DeepARModel:
    """A DeepAR model for one target series, optionally trained together with related series.

    Args:
        hyperparameters: Network and training settings.
        prediction_length: Number of months the network is trained to forecast; :meth:`predict`
            accepts any horizon up to this length.
        name: Name of the model in result tables.
        seed: Seed of all random number generators, for reproducible training and sampling.
        num_samples: Number of sampled future paths; the quantiles are computed from them.
        quantiles: Quantile levels of the forecast.
        nonnegative: Clip sampled values below zero, because a share cannot be negative.

    Attributes:
        name: Name of the model in result tables.
        hyperparameters: Network and training settings.
        seed: Seed of all random number generators.
    """

    def __init__(
        self,
        hyperparameters: DeepARHyperparameters,
        *,
        prediction_length: int = 6,
        name: str = "deepar",
        seed: int = 7,
        num_samples: int = 100,
        quantiles: Sequence[float] = DEFAULT_QUANTILES,
        nonnegative: bool = True,
    ) -> None:
        """Store the configuration; the network is trained in :meth:`fit`."""
        self.name = name
        self.hyperparameters = hyperparameters
        self.seed = seed
        self._prediction_length = prediction_length
        self._num_samples = num_samples
        self._quantiles = tuple(sorted(quantiles))
        self._nonnegative = nonnegative
        self._predictor: Any = None
        self._training_data: list[dict[str, Any]] = []
        self._target_id = ""
        self._history: pd.DatetimeIndex | None = None

    def fit(self, y: pd.Series, exogenous: pd.DataFrame | None = None) -> Self:
        """Train the network on the target series and, optionally, related series.

        Args:
            y: Training target with a monthly ``DatetimeIndex``.
            exogenous: Related series with the same index as ``y`` (one column per series),
                e.g. other countries. They are trained on, but not needed for the forecast.

        Returns:
            The fitted model itself.

        Raises:
            ValueError: If ``exogenous`` does not cover the same months as ``y`` or repeats the
                target's name.
        """
        from gluonts.torch import DeepAREstimator
        from lightning.pytorch import seed_everything

        series = {str(y.name or "target"): y}
        if exogenous is not None:
            if not exogenous.index.equals(y.index):
                raise ValueError("exogenous must have the same index as y.")
            if any(str(column) in series for column in exogenous.columns):
                raise ValueError("exogenous must not contain a series named like the target.")
            series |= {str(column): exogenous[column] for column in exogenous.columns}
        self._target_id = next(iter(series))
        self._training_data = _to_gluonts_dataset(series)
        self._history = pd.DatetimeIndex(y.index)

        hp = self.hyperparameters
        # Each series is one category, so a global model learns a separate embedding per country
        # (the thesis declared one category for all 21 countries, which MXNet silently accepted).
        categories = (
            {"num_feat_static_cat": 1, "cardinality": [len(series)]}
            if exogenous is not None
            else {}
        )
        with tempfile.TemporaryDirectory() as checkpoint_dir, _silence_known_library_warnings():
            estimator = DeepAREstimator(
                freq="M",
                prediction_length=self._prediction_length,
                context_length=hp.context_length,
                num_layers=hp.num_layers,
                hidden_size=hp.hidden_size,
                # PyTorch applies dropout only between LSTM layers; with one layer it has no
                # effect, and passing it would only trigger a warning.
                dropout_rate=hp.dropout_rate if hp.num_layers > 1 else 0.0,
                lr=hp.learning_rate,
                batch_size=hp.batch_size,
                num_batches_per_epoch=hp.num_batches_per_epoch,
                num_parallel_samples=self._num_samples,
                nonnegative_pred_samples=self._nonnegative,
                trainer_kwargs={
                    "max_epochs": hp.epochs,
                    "accelerator": "cpu",
                    "devices": 1,
                    "deterministic": True,
                    "logger": False,
                    "enable_progress_bar": False,
                    "enable_model_summary": False,
                    # gluonts always saves checkpoints; keep them out of the project folder.
                    "default_root_dir": checkpoint_dir,
                },
                **categories,
            )
            seed_everything(self.seed, verbose=False)
            self._predictor = estimator.train(self._training_data, cache_data=True)
        return self

    def predict(self, horizon: int, future_exogenous: pd.DataFrame | None = None) -> ForecastResult:
        """Forecast the target's next months by sampling future paths.

        The point forecast is the mean of the sampled paths, as in the thesis' evaluation; the
        quantiles (including the median) are computed from the same samples.

        Args:
            horizon: Number of months to forecast; at most ``prediction_length``.
            future_exogenous: Not used; DeepAR needs no future values of the related series.

        Returns:
            The mean forecast and the sample quantiles.

        Raises:
            RuntimeError: If the model has not been fitted.
            ValueError: If ``horizon`` exceeds ``prediction_length`` or ``future_exogenous`` is
                given.
        """
        from lightning.pytorch import seed_everything

        if self._predictor is None or self._history is None:
            raise RuntimeError(f"{self.name}: call fit() before predict().")
        if not 1 <= horizon <= self._prediction_length:
            raise ValueError(f"horizon must be between 1 and {self._prediction_length}.")
        if future_exogenous is not None:
            raise ValueError("DeepAR needs no future values of the related series.")
        seed_everything(self.seed, verbose=False)
        with _silence_known_library_warnings():
            forecasts = {f.item_id: f for f in self._predictor.predict(self._training_data)}
        samples = np.asarray(forecasts[self._target_id].samples, dtype=float)[:, :horizon]
        months = future_months(self._history, horizon)
        mean = pd.Series(samples.mean(axis=0), index=months, name=self.name)
        quantiles = pd.DataFrame(
            {q: np.quantile(samples, q, axis=0) for q in self._quantiles}, index=months
        )
        return ForecastResult(self.name, mean, quantiles)


def _to_gluonts_dataset(series: dict[str, pd.Series]) -> list[dict[str, Any]]:
    """Convert named monthly series to gluonts' list-of-dicts dataset format.

    Args:
        series: Series name to monthly series; all share the same index.

    Returns:
        One entry per series with its start period, values, ``item_id`` and category code.
    """
    return [
        {
            "start": pd.Period(values.index[0], freq="M"),
            "target": values.to_numpy(dtype=np.float32),
            "item_id": name,
            "feat_static_cat": [code],
        }
        for code, (name, values) in enumerate(series.items())
    ]
