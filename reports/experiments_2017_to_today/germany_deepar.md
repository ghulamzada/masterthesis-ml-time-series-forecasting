# germany_deepar: DeepAR with the thesis', re-tuned and series-tuned hyperparameters on the 2017-today series (rolling, horizon 6)

| model | rmse | rmse_sd | mae | mase | coverage_80 | coverage_95 | seeds |
|---|---|---|---|---|---|---|---|
| deepar_thesis_hyperparameters | 8.752 | 0.697 | 8.428 | 2.228 | 0.939 | 0.985 | 3 |
| deepar_retuned | 3.643 | 0.585 | 3.390 | 0.898 | 0.246 | 0.383 | 3 |
| deepar_tuned_2017_to_today | 4.592 | 0.382 | 4.214 | 1.109 | 0.319 | 0.427 | 3 |
| drift | 2.424 |  | 2.080 | 0.539 | 1.000 | 1.000 | 1 |

Generated on 2026-12-03 with `uv run bev-ml-forecast backtest configs/experiments_2017_to_today/germany_deepar.yaml --save-report` (commit 38ffcea, uncommitted changes).
