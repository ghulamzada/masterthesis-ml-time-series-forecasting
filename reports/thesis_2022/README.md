# Thesis reference results (2022)

Results produced by the original thesis notebooks in
[`notebooks/archive/thesis_2022/`](../../notebooks/archive/thesis_2022/), kept as the reference that
the modernized code is compared against. [`metrics.json`](metrics.json) summarizes the reported
test errors, the train/test windows and the final hyperparameters of each model.

| Model | Reported test RMSE | Forecast window |
|---|---|---|
| SARIMA(3,2,1)(1,0,0)₁₂, Germany | 0.885 | 2022-10 – 2023-03 |
| DeepAR, Germany | 1.294 | 2022-10 – 2023-03 |
| SARIMAX(4,0,1)(0,0,3)₁₂, Germany + 20 countries | 2.253 | 2022-06 – 2022-11 |
| DeepAR, 21 countries (RMSE for Germany) | 1.476 | 2022-06 – 2022-11 |

## Hyperparameter optimization (as reported in the thesis)

The thesis compared three ways of choosing the hyperparameters (section 4.4). Runtimes, from
Table 13 of the thesis:

| HPO method | SARIMA (univariate) | DeepAR (univariate) | SARIMAX (multivariate) | DeepAR (multivariate) |
|---|---|---|---|---|
| Auto-ARIMA (pmdarima) | < 2 min | – | < 2 min | – |
| Grid search | 69 h | 253.5 h | 10 h | 99 h |
| Optuna (TPE sampler, 100 trials) | 3 min | 6.7 h | 5 min | 3.8 h |

Best test RMSE in percentage points per method, from Table 14 of the thesis. **Bold** values
belong to the final models:

| HPO method | SARIMA | SARIMAX | DeepAR (univariate) | DeepAR (multivariate) |
|---|---|---|---|---|
| Grid search | **0.88** | **2.25** | 0.66 | 0.80 |
| Optuna | 1.29¹ | 2.27 | **1.29** | **1.48** |

The DeepAR grid searches covered only a restricted set of parameter values. Retrained with their
best settings, the DeepAR models forecast worse than the Optuna models, so the thesis used the
Optuna hyperparameters for DeepAR.

¹ The best trial of the exported study [`sarima_univariate/optuna_summary.json`](sarima_univariate/optuna_summary.json)
has a test RMSE of 1.261.

## Files per model

Each model folder (`sarima_univariate/`, `deepar_univariate/`, `sarimax_multivariate/`,
`deepar_multivariate/`) contains:

| File | Content |
|---|---|
| `forecast_6_months_germany.csv` | The 6-month forecast for Germany published in the thesis: mean or median, plus 50/80/95 % intervals |
| `forecast_6_months_21_countries_median.csv` | Multivariate DeepAR only: the median forecast for all 21 countries |
| `grid_search_results.csv` | Complete grid-search results, sorted by test RMSE. SARIMA(X) columns: `pdq`, `seasonal_PDQs`, `AIC_Error`, `RMSE`. DeepAR columns: epochs, batches per epoch, batch size, layers, cells, `RMSE` |
| `optuna_trials.csv` | All 100 Optuna trials: parameters, test RMSE (`value`), timing and state |
| `optuna_summary.json` | Best Optuna trial and its parameters |

The forecast and grid-search files were renamed in 2026 for clarity; their content is unchanged.
Their original names in the thesis code:

| Folder | Original forecast file(s) | Original grid-search file |
|---|---|---|
| `sarima_univariate/` | `Prediction_germany_6Months_SARIMA_Model.csv` | `01_SARIMA_gridsearch_RMSE_6MonthsForecast_16525_Models_ParamsMax4_V1.csv` |
| `deepar_univariate/` | `Prediction_6Months_DeepAR_Model.csv` | `01_DeepAR_gridsearch_RMSE_6MonthsForecast_V1.csv` |
| `sarimax_multivariate/` | `Prediction_germany_6Months_SARIMAX_Model.csv` | `01_SARIMAX_gridsearch_RMSE_6MonthsForecast_16525_Models_ParamsMax4_V2.csv` |
| `deepar_multivariate/` | `Prediction_6Months_DeepAR_Model_Germany_Conf_Interval.csv`, `Prediction_all_21_countries_Median.csv` | `01_DeepAR_gridsearch_RMSE_6MonthsForecast_V1.csv` |

The Optuna studies were pickled with Optuna 3.0 in 2022. They were exported with
[`scripts/export_thesis_optuna_studies.py`](../../scripts/export_thesis_optuna_studies.py).

> [!IMPORTANT]
> All of these errors were computed on the **same 6-month test set that was used to choose the
> hyperparameters**, so they are optimistic. The modernized evaluation separates tuning from
> testing.
