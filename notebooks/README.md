# Notebooks

Short narrative notebooks that only call the `bev_ml_forecast` package (no logic of their own), so
their results match the CLI. Outputs are not stored in git (nbstripout); run them to see the
figures and tables.

| Notebook | Content |
|---|---|
| [`01_data_exploration.ipynb`](01_data_exploration.ipynb) | Germany's BEV share 2017 to today, subsidy changes, seasonality, stationarity, other countries |
| [`02_model_comparison.ipynb`](02_model_comparison.ipynb) | Rolling backtest of the fast models, errors by forecast origin, current forecast, a "what if" scenario |
| [`03_thesis_forecasts_ex_post.ipynb`](03_thesis_forecasts_ex_post.ipynb) | The thesis' 2022 forecasts against the actual KBA values; thesis reproduction |
| [`archive/thesis_2022/`](archive/thesis_2022/) | The four original thesis notebooks (frozen) |

```bash
uv sync --group notebooks
uv run --group notebooks jupyter lab
```
