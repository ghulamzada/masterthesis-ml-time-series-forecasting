"""Plots of the data, the forecasts and the evaluation results.

Modules:

* :mod:`bev_ml_forecast.visualization.plot_style`: shared colours, fonts and figure saving.
* :mod:`bev_ml_forecast.visualization.data_plots`: the BEV share over time, seasonality and
  countries.
* :mod:`bev_ml_forecast.visualization.forecast_plots`: forecast fan charts and backtest errors.
* :mod:`bev_ml_forecast.visualization.report_figures`: builds all README figures.

Every function returns a matplotlib ``Figure`` and does not show it, so notebooks display it and
scripts save it with :func:`save_figure`.
"""
