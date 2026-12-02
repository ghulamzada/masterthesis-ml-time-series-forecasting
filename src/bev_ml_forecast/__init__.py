"""Machine-learning-based forecasting of the BEV share of new car registrations in Germany.

``bev_ml_forecast`` is the modernized code of the master's thesis *"Machine-Learning-basiertes
Forecasting des Elektromobilitätshochlaufs in Deutschland"* by Taj Mohammad Ghulam Zada
(Technische Hochschule Brandenburg, 2022). It forecasts the series with statistical time series
models (SARIMA, SARIMAX) and deep-learning models (DeepAR). The installed version is available as
``__version__``.
"""

from importlib.metadata import PackageNotFoundError, version

# The version is read from the installed package metadata, so pyproject.toml is the only source.
try:
    __version__ = version("bev-ml-forecast")
except PackageNotFoundError:  # pragma: no cover - only when running from an uninstalled source tree
    __version__ = "0.0.0"

__all__ = ["__version__"]
