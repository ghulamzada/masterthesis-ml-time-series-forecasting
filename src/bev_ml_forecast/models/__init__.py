"""Forecasting models behind one common interface.

Modules:

* :mod:`bev_ml_forecast.models.forecaster_protocol`: the :class:`Forecaster` interface and the
  :class:`ForecastResult` that every model returns.
* :mod:`bev_ml_forecast.models.statsforecast_models`: adapter for models of the statsforecast
  library.
* :mod:`bev_ml_forecast.models.baseline_models`: naive, seasonal-naive and drift baselines.
"""
