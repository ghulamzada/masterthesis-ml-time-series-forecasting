"""Forecasting models behind one common interface.

Modules:

* :mod:`bev_ml_forecast.models.model_interface`: the :class:`Forecaster` interface and the
  :class:`ForecastResult` that every model returns.
* :mod:`bev_ml_forecast.models.statsforecast_models`: adapter for the statsforecast library, plus
  AutoARIMA, AutoETS and AutoTheta.
* :mod:`bev_ml_forecast.models.baseline_models`: naive, seasonal-naive and drift baselines.
* :mod:`bev_ml_forecast.models.sarima_model`: SARIMA and SARIMAX (statsmodels), as in the thesis.
* :mod:`bev_ml_forecast.models.sarimax_future_regressors`: future regressor values for SARIMAX forecasts.
* :mod:`bev_ml_forecast.models.deepar_model`: DeepAR (gluonts, PyTorch), univariate or global.
* :mod:`bev_ml_forecast.models.policy_event_regressors`: German EV subsidy events as regressors.
* :mod:`bev_ml_forecast.models.chronos_model`: Chronos foundation models (zero-shot, optional).
* :mod:`bev_ml_forecast.models.bass_diffusion_model`: Bass diffusion curve with saturation level.
* :mod:`bev_ml_forecast.models.ensemble_model`: median or mean combination of several models.
* :mod:`bev_ml_forecast.models.model_builder`: builds any of these models from its configuration.
"""
