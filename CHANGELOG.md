# Changelog

All notable changes to this project. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [2.0.0] – unreleased

The thesis code, rebuilt as a reproducible Python package and extended with four more years of
data. The original notebooks are unchanged under `notebooks/archive/thesis_2022/` and the git tag
`thesis-2022`.

### Added

- **Package and tooling:** `bev_ml_forecast` with a uv project, lockfile, Python 3.14, ruff, mypy,
  pytest, pre-commit hooks and GitHub Actions CI (lint, format, type check, file checks, tests,
  secret scan).
- **Data pipeline:** loaders with validation, automatic download and parsing of the KBA statistic
  FZ28, Germany's BEV share from 2017-01 to today (118 months in 2026-10), EAFO extraction for 33
  countries (`bev-ml-forecast data update|build|build-eafo|validate`).
- **Models:** baselines (naive, seasonal naive, drift), AutoARIMA, AutoETS, AutoTheta, Chronos-2
  (optional `foundation` extra), Bass diffusion and a median/mean ensemble, all behind one
  interface with probabilistic forecasts.
- **Subsidy-policy events:** German EV purchase subsidies 2016–2026 (dates from 2020 on verified
  against official sources) as step/pulse regressors or as an amount in EUR, and "what if"
  scenario forecasts.
- **Evaluation:** rolling-origin backtests, point and interval metrics (RMSE, MAE, MAPE, sMAPE,
  MASE, interval coverage, quantile loss), ex-post scoring of the thesis' published forecasts.
- **Hyperparameter tuning** on validation folds: parallel, resumable grid search, auto_arima and
  seeded, resumable Optuna.
- **Experiments as YAML** (`configs/`) and the CLI commands `backtest`, `tune`, `forecast
  [--scenario]`, `reproduce`, `evaluate-thesis-forecasts` and `make-figures`; every run writes
  `run_metadata.json`, `--save-report` writes result tables to `reports/`.
- **Results and documentation:** reports and figures in `reports/`, three narrative notebooks,
  `docs/methodology.md`, `docs/thesis-reproduction.md`, README results and lessons learned.

### Changed

- **DeepAR runs on GluonTS' PyTorch backend**, because MXNet is no longer maintained. Results are
  reported over several seeds and differ from the thesis.
- The thesis datasets, results and notebooks moved to `data/raw/thesis/`,
  `reports/thesis_2022/` and `notebooks/archive/thesis_2022/`; the GitHub repository was renamed
  to `masterthesis-ml-time-series-forecasting`.

### Fixed

Problems of the original notebooks (details in `docs/thesis-reproduction.md`):

- hyperparameters selected on the test set (now on validation folds; the thesis procedure stays
  available for reproduction);
- one embedding category for 21 countries in the global DeepAR;
- Germany selected by position instead of by name, hard-coded forecast dates;
- unused seeded Optuna sampler, objectives reading global variables;
- the Ireland outlier fix as a silent no-op under pandas Copy-on-Write;
- DeepAR intervals below 0 % and scores based on six sample paths and one seed.

## [1.0.0] – 2022-12-06

The master's thesis *"Machine-Learning-basiertes Forecasting des Elektromobilitätshochlaufs in
Deutschland"* (Technische Hochschule Brandenburg), commit `7f0d08c` (local git tag `thesis-2022`): four Jupyter notebooks
with SARIMA, SARIMAX and DeepAR (univariate and multivariate) and the univariate dataset.

[2.0.0]: https://github.com/ghulamzada/masterthesis-ml-time-series-forecasting/compare/7f0d08c...modernize/uv-package
[1.0.0]: https://github.com/ghulamzada/masterthesis-ml-time-series-forecasting/tree/7f0d08c
