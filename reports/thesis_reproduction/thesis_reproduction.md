# Thesis reproduction: test RMSE of the thesis vs. this code

| experiment | thesis RMSE | reproduced RMSE | status |
|---|---|---|---|
| sarima_univariate | 0.8853 | 0.8853 | match |
| sarimax_multivariate | 2.2530 | 2.2528 | match |
| deepar_univariate | 1.2935 | 3.2386 ± 1.307 | backend change (MXNet -> PyTorch) |
| deepar_multivariate | 1.4764 | 3.9048 ± 0.352 | backend change (MXNet -> PyTorch) |

Generated on 2026-12-03 with `uv run bev-ml-forecast reproduce --save-report` (commit 38ffcea, uncommitted changes).
