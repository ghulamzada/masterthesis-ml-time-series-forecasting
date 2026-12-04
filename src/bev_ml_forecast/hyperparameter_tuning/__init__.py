"""Hyperparameter tuning: choose model settings on validation data, never on the test set.

The thesis selected its hyperparameters by the RMSE on the same six test months it then reported,
which makes the reported errors optimistic. Here every candidate is scored on *validation* folds:
rolling-origin backtests that lie entirely before the test period. The test set is only used once,
for the final, chosen model.

Modules:

* :mod:`bev_ml_forecast.hyperparameter_tuning.validation_scoring`: the score of one candidate.
* :mod:`bev_ml_forecast.hyperparameter_tuning.search_spaces`: the thesis' search spaces and
  improved ones, plus the functions that build a model from a candidate.
* :mod:`bev_ml_forecast.hyperparameter_tuning.grid_search`: parallel, resumable grid search.
* :mod:`bev_ml_forecast.hyperparameter_tuning.auto_arima_search`: stepwise order search by
  information criterion (pmdarima), as in the thesis.
* :mod:`bev_ml_forecast.hyperparameter_tuning.optuna_search`: seeded, resumable Bayesian search.
"""
