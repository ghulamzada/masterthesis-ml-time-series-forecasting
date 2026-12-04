# Reproducing the thesis

How the four thesis notebooks map to this package, which problems of the original code were
fixed, and where the results differ.

```bash
uv run bev-ml-forecast reproduce                    # all four thesis experiments vs. the thesis
uv run bev-ml-forecast evaluate-thesis-forecasts    # the thesis' forecasts vs. actual KBA values
uv run bev-ml-forecast tune configs/thesis_reproduction/sarima_univariate.yaml   # thesis grid (~45 min)
```

## Results

| Experiment | Thesis test RMSE | This code | Status |
|---|---|---|---|
| SARIMA(3,2,1)(1,0,0)₁₂, Germany | 0.8853 | 0.8853 | identical, also the published forecast and intervals (Linux: 0.8854, optimizer rounding) |
| SARIMAX(4,0,1)(0,0,3)₁₂, 20 countries | 2.2528 | 2.2528 | identical, also the published forecast |
| DeepAR, Germany | 1.2935 | 3.24 ± 1.31 (5 seeds) | differs: MXNet backend no longer available |
| DeepAR, global, 21 countries | 1.4764 | 3.90 ± 0.35 (5 seeds) | differs: MXNet backend, plus a bug fix (below) |

The full thesis SARIMA grid search (15,625 orders) reproduces the archived top ten in the same
order, with RMSE differences of at most 0.0001. It ran in 43 minutes on 8 cores; the thesis'
sequential searches took up to 253 hours.

**Why DeepAR differs.** The thesis used GluonTS 0.10 on MXNet. MXNet was retired in 2023 and has
no builds for current Python versions or Apple Silicon, so the model now runs on GluonTS' PyTorch
backend. The architecture is the same, but initialisation, optimiser details and sampling differ,
and the thesis' results came from a single seed with hyperparameters selected on the test set.
Single runs vary a lot: with the thesis settings, the five seeds of the global model score
3.47 to 4.30; with re-tuned settings they range from 1.43 to 6.52. One seed, as in the thesis, is
not enough to compare models.

## Notebook → module map

| Thesis notebook (`notebooks/archive/thesis_2022/`) | Package (`src/bev_ml_forecast/`) | Configuration |
|---|---|---|
| `01_SARIMA_Univariate_…` | `models/sarima_model.py`; grid search, auto_arima and Optuna in `hyperparameter_tuning/` | `configs/thesis_reproduction/sarima_univariate.yaml` |
| `02_DeepAR_Univariate_…` | `models/deepar_model.py`; `search_spaces.thesis_deepar_space` | `configs/thesis_reproduction/deepar_univariate.yaml` |
| `03_SARIMAX_Multivariate_…` | `data_preparation/thesis_preprocessing.py`, `models/sarima_model.py` with regressors, `models/sarimax_future_regressors.py` | `configs/thesis_reproduction/sarimax_multivariate.yaml` |
| `04_DeepAR_Multivariate_…` | `models/deepar_model.py` fitted with the other countries (global model) | `configs/thesis_reproduction/deepar_multivariate.yaml` |
| EAFO extraction (archive) | `data_preparation/eafo_registrations.py` | `bev-ml-forecast data build-eafo` |
| shared helpers (copied between notebooks) | `data_preparation/dataset_loaders.py`, `evaluation/forecast_metrics.py` | – |

## Problems in the original code and how they were handled

**Methodology**

| # | Problem | Handling in version 2 |
|---|---|---|
| M1 | Hyperparameters were selected on the same six test months whose RMSE was reported, so the test RMSE is optimistic. | Tuning on validation folds before the test period; `selection: test` only for reproduction. |
| M2 | The SARIMAX test used the *actual* future values of the other countries (an oracle). | Kept for reproduction (`future_exogenous: actual`); forecasts use the thesis' estimate; subsidy events need no estimate. |
| M3 | The global DeepAR declared one category for 21 countries (`cardinality=[1]`), so all countries shared one embedding. | One category per country. |
| M4 | Country selection used the full sample, including the test months; the Ireland outlier (2021-12) lies in the test period and was fixed with a test-month value. | Country selection can use the training window only (`select_countries_above_mean_share(until=...)`); the outlier fix is kept for reproduction and documented. |
| M5 | DeepAR was scored with 6 sample paths and one seed; intervals reached below 0 %. | 100 sample paths, several seeds, non-negative samples. |

**Bugs**

| # | Problem | Fix |
|---|---|---|
| B1 | A seeded Optuna sampler was created for the SARIMA search but not passed to the study. | The seeded sampler is always used. |
| B2 | Optuna objectives read global variables; failed fits returned `None` and broke trials. | Objectives get their data explicitly; failures are recorded as pruned trials with the error. |
| B3 | The Ireland fix used chained assignment, a silent no-op under pandas Copy-on-Write. | Explicit `.loc` assignment on a copy. |
| B4 | Germany was selected by position (`item_metrics.MSE[5]`), forecast dates were hard-coded. | Selection by name; dates derived from the data. |
| B5 | Wrong labels in plots and text (e.g. a SARIMA legend naming the SARIMAX order). | Plot labels come from the model names in the configuration. |

**Engineering:** copy-pasted helpers, placeholder paths, no dependency specification, sequential
grid searches without resume and 20 MB notebooks with embedded outputs were replaced by the
package, `uv.lock`, parallel resumable searches and thin notebooks without stored outputs.

## Ex-post check of the thesis' forecasts

The thesis' published six-month forecasts, scored against the actual KBA values
([`reports/thesis_forecasts_ex_post/`](../reports/thesis_forecasts_ex_post/)):

| Forecast | Window | RMSE (pp) | Drift from the same origin |
|---|---|---|---|
| SARIMA | 2022-10 – 2023-03 | 5.46 | 7.62 |
| DeepAR | 2022-10 – 2023-03 | 8.24 | 7.62 |
| SARIMAX | 2022-06 – 2022-11 | 3.88 | 3.58 |
| DeepAR, global | 2022-06 – 2022-11 | 6.63 | 3.58 |

The October 2022 – March 2023 window contains the subsidy cut of 1 January 2023 (33.2 % in
December, 10.1 % in January), which none of the thesis models could know about.
