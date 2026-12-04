# Methodology

How the data is prepared, how models are evaluated and tuned, and how results stay reproducible.
The code paths are given in brackets, relative to `src/bev_ml_forecast/`.

## 1. Data

| Series | Period | Source | Code |
|---|---|---|---|
| Germany, thesis dataset | 2017-01 – 2022-09 | KBA (as compiled in the thesis) | `data_preparation/dataset_loaders.py` |
| Germany, KBA FZ28 | 2021-01 – today | KBA monthly statistic FZ28 (downloaded automatically) | `data_preparation/kba_registrations.py` |
| Germany, combined | 2017-01 – today (118 months in 2026-10) | thesis data until 2020-12, KBA from 2021-01 | `data_preparation/germany_bev_share.py` |
| 33 European countries | 2020-01 – 2022-05 | EAFO (thesis' multivariate dataset) | `data_preparation/eafo_registrations.py` |

The target is the **BEV share**: battery-electric registrations divided by all new passenger-car
registrations, in percent, rounded to two decimals like the KBA publishes it. Where the thesis
data and the KBA data overlap (2021-01 – 2022-09) they must agree exactly, otherwise building the
combined series fails. Details, licences and known data issues: [`data/README.md`](../data/README.md).

**Thesis preprocessing** (`data_preparation/thesis_preprocessing.py`): Ireland's implausible value
for 2021-12 (111 %) is replaced by the mean of its neighbours, and the 21 countries with a mean
share above 3 % are kept. The country selection can be computed on the training window only
(`until=`), so that no information from the test period is used.

## 2. Evaluation

All models implement one interface (`models/model_interface.py`): `fit` on a training series,
then `predict` a horizon, returning a point forecast and quantiles (the 50, 80 and 95 % central
intervals). Every model is therefore scored by the same code.

**Splits** (`evaluation/time_series_cross_validation.py`):

- *Holdout* (thesis): the last six months are the test set. One fold only, so one unusual period
  can dominate the score.
- *Rolling origin* (version 2): a six-month forecast from every month of the last 24 months,
  each time with a fresh model fitted on all earlier months (expanding window). The reported
  score is the mean over the 19 folds; the errors per fold show *when* a model fails.

No fold ever sees its own test months. Forecasts are clipped to 0–100 % before scoring.

**Metrics** (`evaluation/forecast_metrics.py`): RMSE and MAE in percentage points (pp), MAPE and
sMAPE in percent, MASE (scaled by the in-sample seasonal-naive error), the coverage of the 50, 80
and 95 % intervals, and the mean quantile (pinball) loss. RMSE is the main metric, as in the
thesis. Stochastic models (DeepAR) are reported as mean ± standard deviation over several seeds.

**Baselines:** naive, seasonal naive and drift (`models/baseline_models.py`). A model is only
worth using if it beats them.

## 3. Models

| Model | Idea | Code |
|---|---|---|
| SARIMA / SARIMAX | seasonal ARIMA, optionally with regressors (other countries or policy events) | `models/sarima_model.py` |
| DeepAR | autoregressive LSTM that predicts a probability distribution; global over several series | `models/deepar_model.py` |
| AutoARIMA, AutoETS, AutoTheta | automatically configured statistical models (statsforecast) | `models/statsforecast_models.py` |
| Chronos-2 | pretrained time-series foundation model, zero-shot | `models/chronos_model.py` |
| Bass diffusion | S-shaped adoption curve towards a saturation share | `models/bass_diffusion_model.py` |
| Ensemble | median or mean of several models | `models/ensemble_model.py` |

**Future regressors for SARIMAX.** A SARIMAX forecast needs the other countries' future values.
The thesis evaluated with the *actual* future values (an oracle) and forecast with an estimate:
last year's values scaled by Germany's seasonal factors (`models/sarimax_future_regressors.py`).

**Subsidy-policy events** (`models/policy_event_regressors.py`,
[`configs/subsidy_policy_events.yaml`](../configs/subsidy_policy_events.yaml)). Each subsidy change
becomes a regressor: a *step* (a lasting change of level) or a *pulse* (a one-month reaction, e.g.
buyers registering early before a cut). Pulses of the same kind share one coefficient, so an
effect learned from one cut forecasts the next. A forecast only uses events announced by its
forecast origin. The same file format describes "what if" scenarios
([`configs/what_if_scenarios/`](../configs/what_if_scenarios/)). Alternatively, the subsidy
*amount* in EUR thousand can be used as one numeric regressor
([`configs/subsidy_amounts.yaml`](../configs/subsidy_amounts.yaml)).

## 4. Hyperparameter tuning

Candidates are scored on **validation folds**: rolling folds that end before the test period
(`hyperparameter_tuning/validation_scoring.py`). The test period is used once, for the chosen
model. The thesis' procedure (selection on the test months) is still available as
`selection: test`, for reproduction only.

| Method | Use | Code |
|---|---|---|
| Grid search | all SARIMA orders in a range; parallel and resumable | `hyperparameter_tuning/grid_search.py` |
| auto_arima | stepwise order search by AIC (pmdarima), as in the thesis | `hyperparameter_tuning/auto_arima_search.py` |
| Optuna | Bayesian search (seeded TPE), resumable via SQLite | `hyperparameter_tuning/optuna_search.py` |

Search spaces, including the thesis' and an improved DeepAR space (at most four LSTM layers,
log-scale learning rate): `hyperparameter_tuning/search_spaces.py`.

## 5. Reproducibility

- Dependencies are locked in `uv.lock`; CI installs exactly these versions.
- Experiments are YAML files ([`configs/`](../configs/)), validated when loaded
  (`experiment_config.py`).
- Every run writes `run_metadata.json` with the git commit, package versions and a hash of the
  configuration (`run_metadata.py`).
- Models with randomness take explicit seeds; DeepAR is deterministic per seed on the CPU.
- Committed result tables in [`reports/`](../reports/) note the command that regenerates them.
