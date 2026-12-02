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

## Files per model

| File | Content |
|---|---|
| `Prediction_*.csv` | The 6-month forecast published in the thesis: mean or median, plus 50/80/95 % intervals |
| `01_*_gridsearch_*.csv` | Complete grid-search results, sorted by test RMSE. SARIMA(X) columns: `pdq`, `seasonal_PDQs`, `AIC_Error`, `RMSE`. DeepAR columns: epochs, batches per epoch, batch size, layers, cells, `RMSE` |
| `optuna_trials.csv` | All 100 Optuna trials: parameters, test RMSE (`value`), timing and state |
| `optuna_summary.json` | Best Optuna trial and its parameters |

The Optuna studies were pickled with Optuna 3.0 in 2022. They were exported with
[`scripts/export_thesis_optuna_studies.py`](../../scripts/export_thesis_optuna_studies.py).

> [!IMPORTANT]
> All of these errors were computed on the **same 6-month test set that was used to choose the
> hyperparameters**, so they are optimistic. The modernized evaluation separates tuning from
> testing.
