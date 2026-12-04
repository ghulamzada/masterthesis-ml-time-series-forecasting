# germany_model_comparison: Baselines, statistical models and subsidy-policy events on the KBA-extended series (rolling, horizon 6)

| model | rmse | mae | mase | coverage_80 | coverage_95 | seeds |
|---|---|---|---|---|---|---|
| drift | 2.424 | 2.080 | 0.539 | 1.000 | 1.000 | 1 |
| auto_ets | 2.923 | 2.519 | 0.654 | 1.000 | 1.000 | 1 |
| sarima_thesis_orders_policy | 2.216 | 1.884 | 0.489 | 0.763 | 0.904 | 1 |
| sarima_thesis_orders_amounts | 2.419 | 2.098 | 0.545 | 0.930 | 0.965 | 1 |
| sarima_thesis_orders_policy_amounts | 2.216 | 1.884 | 0.489 | 0.763 | 0.904 | 1 |
| auto_arima_policy | 3.275 | 2.873 | 0.748 | 0.632 | 0.868 | 1 |
| bass_diffusion | 6.493 | 6.063 | 1.570 | 0.377 | 0.570 | 1 |
| ensemble_median | 2.616 | 2.261 | 0.587 | 0.974 | 1.000 | 1 |
| ensemble_mean | 2.616 | 2.273 | 0.590 | 0.974 | 1.000 | 1 |

Generated on 2026-12-03 with `uv run bev-ml-forecast backtest configs/experiments_2017_to_today/germany_model_comparison.yaml --save-report` (commit 38ffcea, uncommitted changes).
