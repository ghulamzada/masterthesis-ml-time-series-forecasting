# Ex-post evaluation of the thesis' forecasts against the actual KBA values

| forecast | window | rmse | mae | coverage_50 | coverage_95 | drift_rmse |
|---|---|---|---|---|---|---|
| sarima_univariate | 2022-10 to 2023-03 | 5.458 | 4.294 | 0.167 | 0.667 | 7.624 |
| deepar_univariate | 2022-10 to 2023-03 | 8.242 | 7.157 | 0.167 | 0.500 | 7.624 |
| sarimax_multivariate | 2022-06 to 2022-11 | 3.878 | 3.333 | 0.167 | 0.167 | 3.585 |
| deepar_multivariate | 2022-06 to 2022-11 | 6.633 | 5.591 | 0.500 | 1.000 | 3.585 |

Generated on 2026-12-03 with `uv run bev-ml-forecast evaluate-thesis-forecasts --save-report` (commit 38ffcea, uncommitted changes).
