# Thesis notebooks (2022): frozen archive

These four notebooks are the original analysis code of the master's thesis
*"Machine-Learning-basiertes Forecasting des Elektromobilitätshochlaufs in Deutschland"*
(Taj Mohammad Ghulam Zada, Technische Hochschule Brandenburg, December 2022). Their code cells
and outputs are unchanged. Since 2022, only a few markdown headings were reworded and the second
notebook was renumbered from `01_` to `02_`. The exact files as submitted are available under the
git tag
[`thesis-2022`](https://github.com/ghulamzada/masterthesis-ml-time-series-forecasting/tree/thesis-2022).

| Notebook | Model | Data | Reported test RMSE (last 6 months) |
|---|---|---|---|
| [`01_SARIMA_Univariate_Time_Series_Analysis.ipynb`](01_SARIMA_Univariate_Time_Series_Analysis.ipynb) | SARIMA(3,2,1)(1,0,0)₁₂ | Germany, 2017-01 – 2022-09 | 0.885 |
| [`02_DeepAR_Univariate_Time_Series_Analysis.ipynb`](02_DeepAR_Univariate_Time_Series_Analysis.ipynb) | DeepAR (GluonTS, MXNet backend) | Germany, 2017-01 – 2022-09 | 1.294 |
| [`03_SARIMAX_Multivariate_Time_Series_Analysis.ipynb`](03_SARIMAX_Multivariate_Time_Series_Analysis.ipynb) | SARIMAX(4,0,1)(0,0,3)₁₂ with 20 countries as exogenous variables | 21 countries, 2020-01 – 2022-05 | 2.253 |
| [`04_DeepAR_Multivariate_Time_Series_Analysis.ipynb`](04_DeepAR_Multivariate_Time_Series_Analysis.ipynb) | DeepAR, one global model for 21 countries | 21 countries, 2020-01 – 2022-05 | 1.476 (Germany) |

## Why they are no longer executed

- They were run in 2022 with Python 3.9, pandas 1.4, statsmodels 0.13.2 and GluonTS 0.10.7 on
  the Apache **MXNet** backend (section 3.1 of the thesis names the statsmodels and GluonTS
  versions), on a MacBook Pro with an Intel Core i7 (2019) and one with an Apple M1 chip (2021).
  MXNet has since been retired and does not work with current Python, NumPy or Apple-Silicon
  machines.
- File paths are placeholders (`Path/To/Dataset/...`), and several pandas/pmdarima/GluonTS APIs used
  here have since changed or been removed.
- Their hyperparameter searches ran sequentially for up to several days.

The analysis lives on in the `bev_ml_forecast` package (`src/bev_ml_forecast/`). There, the
SARIMA and SARIMAX results of these notebooks are reproduced exactly on a current software stack,
and the DeepAR models run on GluonTS' PyTorch backend.
