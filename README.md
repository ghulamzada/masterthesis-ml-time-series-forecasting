# Machine-Learning-Based Forecasting of the Electric Mobility Uptake in Germany

**Forecasting the share of fully electric cars among new registrations in Germany, with machine learning and statistical models (SARIMA(X), DeepAR) models**

[![CI](https://github.com/ghulamzada/masterthesis-ml-time-series-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/ghulamzada/masterthesis-ml-time-series-forecasting/actions/workflows/ci.yml)
[![Python 3.14](https://img.shields.io/badge/python-3.14-blue)](pyproject.toml)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

This repository contains the code and data of my master's thesis *"Machine-Learning-basiertes
Forecasting des Elektromobilitätshochlaufs in Deutschland"* (Technische Hochschule Brandenburg,
2022). The goal is to forecast the market share of battery-electric vehicles (BEV) in new
passenger-car registrations in Germany for the next six months.

> [!NOTE]
> **Version 2 (2026):** the thesis code is now a reproducible, uv-managed Python package
> (`bev_ml_forecast`) with a command-line interface, tests and CI. It reproduces the thesis'
> SARIMA(X) results exactly, extends the data to 2026 with official KBA statistics, adds
> subsidy-policy events and further models, and evaluates them honestly on rolling backtests.
> The original notebooks are kept unchanged in
> [`notebooks/archive/thesis_2022/`](notebooks/archive/thesis_2022/) and under the git tag
> `thesis-2022`.

## Contents

- [About the thesis](#about-the-thesis)
- [Data](#data)
- [Methods](#methods)
- [Results of the thesis](#results-of-the-thesis)
- [Results today: 2017 to 2026](#results-today-2017-to-2026)
- [Lessons learned](#lessons-learned)
- [Getting started](#getting-started)
- [Repository structure](#repository-structure)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)
- [License](#license)

## About the thesis

| | |
|---|---|
| **Title** (official, German) | Machine-Learning-basiertes Forecasting des Elektromobilitätshochlaufs in Deutschland |
| **Title** (English) | Machine-Learning-Based Forecasting of the Electric Mobility Uptake in Germany |
| **Author** | Taj Mohammad Ghulam Zada |
| **Degree** | Master of Science (M.Sc.) in Business Informatics (Wirtschaftsinformatik) |
| **University** | Technische Hochschule Brandenburg (Brandenburg University of Applied Sciences), Department of Business and Management (Fachbereich Wirtschaft) |
| **Supervisor** | Prof. Dr. Olga Levina |
| **Second examiner** | Dr.-Ing. Alexander Wanitschke |
| **Industry partner** | NOW GmbH |
| **Submitted** | 6 December 2022 |
| **Language** | German, with an English abstract |
| **Code URL in the thesis** | `github.com/ghulamzada/masterthesis-time-series-analysis`, (_this repository's former name; GitHub redirects it here_) |

### Abstract

*From the thesis, lightly edited.* Forecasting is an important decision-making tool for
businesses, organizations and governments. A forecast of the market share of new BEV
registrations in Germany helps to evaluate strategic, future-oriented decisions, such as the
climate targets set by the federal government. The thesis forecasts this market share with two
machine-learning models: SARIMA(X) and DeepAR. Because the input datasets differ, four univariate
and multivariate models were trained and compared by their RMSE on the last six months of the
data.

The comparison shows that SARIMAX needs the exogenous variables to forecast the multivariate
dataset, whereas DeepAR does not need any exogenous variables. If the dataset contains at least
300 observations, DeepAR is much more advantageous than SARIMA(X). DeepAR supports both univariate
and multivariate datasets and trains one global model that forecasts every series, which
SARIMA(X) cannot do.

**Keywords:** forecasting, time series analysis, SARIMA(X), DeepAR, hyperparameter optimization,
battery electric vehicles (BEV), electric mobility

### Research questions

1. What can machine learning offer for forecasting the ramp-up of electric mobility?
2. Which trade-offs have to be weighed when selecting and designing a forecasting model?
3. How can the most promising model be trained and its hyperparameters tuned to achieve the best
   possible forecast quality?

## Data

| Dataset | Content | Period | Source |
|---|---|---|---|
| Univariate | Monthly BEV share of new passenger-car registrations in Germany | 2017-01 – 2022-09 (69 months) | [Kraftfahrt-Bundesamt (KBA)](https://www.kba.de/DE/Statistik/Fahrzeuge/Neuzulassungen/MonatlicheNeuzulassungen/monatl_neuzulassungen_node.html) |
| Multivariate | Monthly BEV share of new passenger-car (M1) registrations in 33 European countries, of which 21 were used | 2020-01 – 2022-05 (29 months) | [European Alternative Fuels Observatory (EAFO)](https://alternative-fuels-observatory.ec.europa.eu/) |

Both datasets are stored in [`data/raw/thesis/`](data/raw/thesis/) exactly as used in the thesis.
The package also extends Germany's series to the latest published month (currently 2026-10) with
the official KBA statistic FZ28. Sources, licences, preprocessing and known data issues are
described in [`data/README.md`](data/README.md).

## Methods

- **Models:** the statistical time series models SARIMA and SARIMAX
  ([statsmodels](https://www.statsmodels.org/)) and the deep-learning model DeepAR, an
  autoregressive recurrent neural network ([GluonTS](https://ts.gluon.ai/)).
- **Exploratory analysis:** stationarity test (ADF), ACF and PACF plots and a multiplicative ETS
  decomposition.
- **Hyperparameter optimization:** Auto-ARIMA ([pmdarima](https://alkaline-ml.com/pmdarima/)),
  grid search and [Optuna](https://optuna.org/) (TPE sampler, 100 trials).
- **Evaluation:** RMSE on the last six months of each dataset, which equals the forecast horizon.

**Added in version 2** (details in [`docs/methodology.md`](docs/methodology.md)):

- **Honest evaluation:** rolling-origin backtests (a 6-month forecast from every month of the last
  two years) and hyperparameter tuning on validation folds that lie *before* the test period.
- **Subsidy-policy events:** the German EV purchase subsidies (introduction, cuts, abrupt end,
  2026 restart; dates verified against official sources) as regressors, plus "what if" scenarios.
- **Baselines and further models:** naive, seasonal naive and drift baselines, AutoARIMA, AutoETS,
  AutoTheta, a median ensemble and the two models below.

New models, with links to read up on them:

- **Chronos** (Amazon): a pretrained neural network for time series. It learned from a large
  collection of other series and forecasts new data without any training on it ("zero-shot").
  [Code and documentation](https://github.com/amazon-science/chronos-forecasting) ·
  papers: [Chronos](https://arxiv.org/abs/2403.07815) (2024),
  [Chronos-2](https://arxiv.org/abs/2510.15821) (2025).
- **Bass diffusion model**: a classic marketing model of how new products spread, as an S-curve
  from innovators (*p*) and imitators (*q*) towards a saturation level (*m*).
  [Overview (Wikipedia)](https://en.wikipedia.org/wiki/Bass_diffusion_model) ·
  original paper: Bass, F. M. (1969), "A New Product Growth for Model Consumer Durables",
  *Management Science* 15(5), 215–227, [doi:10.1287/mnsc.15.5.215](https://doi.org/10.1287/mnsc.15.5.215).

## Results of the thesis

Test RMSE on the last six months, in percentage points (**bold**: best model per dataset):

| Model | Data | Hyperparameters chosen by | Test RMSE |
|---|---|---|---|
| SARIMA(3,2,1)(1,0,0)₁₂ | Germany | grid search | **0.88** |
| DeepAR | Germany | Optuna | 1.29 |
| SARIMAX(4,0,1)(0,0,3)₁₂ with 20 countries as exogenous variables | 21 countries | grid search | 2.25 |
| DeepAR, one global model | 21 countries | Optuna | **1.48** |

- **Univariate:** SARIMA beat DeepAR by 0.41 percentage points.
- **Multivariate:** DeepAR beat SARIMAX by 0.77 percentage points. Unlike SARIMAX, it needs no
  future values of the other countries to produce a forecast.
- **Hyperparameter search:** Optuna needed between 3 minutes and 6.7 hours, the grid searches
  between 10 and 253.5 hours.
- **Outlook:** the thesis suggests comparing further models, such as Prophet and RNN-based models,
  and deploying the models in the cloud with regular retraining on new data.

The published forecasts, the complete grid-search and Optuna results and the final
hyperparameters are in [`reports/thesis_2022/`](reports/thesis_2022/). The errors were measured on
the same six months that were used to choose the hyperparameters, so they are optimistic. The
modernized code separates tuning from testing.

## Results today: 2017 to 2026

With four more years of official data, the thesis can be checked against reality and its models
evaluated far more thoroughly than on one six-month test set.

**The thesis' forecasts, checked against the actual KBA values.** The univariate forecasts for
October 2022 to March 2023 missed the subsidy cut of January 2023: buyers rushed to register in
December 2022 (33 %) and held back in January (10 %).

![Thesis forecasts vs. actual values](reports/figures/thesis_forecasts_ex_post.png)

| Thesis forecast | Window | RMSE (pp) | 95 % interval coverage | Drift from the same origin |
|---|---|---|---|---|
| SARIMA (Germany) | 2022-10 – 2023-03 | 5.46 | 67 % | 7.62 |
| DeepAR (Germany) | 2022-10 – 2023-03 | 8.24 | 50 % | 7.62 |
| SARIMAX (20 countries) | 2022-06 – 2022-11 | 3.88 | 17 % | 3.58 |
| DeepAR (global, 21 countries) | 2022-06 – 2022-11 | 6.63 | 100 % | 3.58 |

**Model comparison on the series 2017 to 2026.** Every model forecasts six months ahead from each
of 19 months (2024-10 to 2026-04); nothing in this period was used for tuning. Full tables:
[`reports/experiments_2017_to_today/`](reports/experiments_2017_to_today/).

| Model | RMSE (pp) | MAE (pp) | 95 % interval coverage |
|---|---|---|---|
| **SARIMA (thesis orders) + subsidy events** | **2.22** | **1.88** | 90 % |
| Drift baseline | 2.42 | 2.08 | 100 % |
| SARIMA (thesis orders) + subsidy amount (EUR) | 2.42 | 2.10 | 97 % |
| Median ensemble of four models | 2.62 | 2.26 | 100 % |
| AutoETS | 2.92 | 2.52 | 100 % |
| AutoARIMA + subsidy events | 3.28 | 2.87 | 87 % |
| DeepAR, best of three settings (3 seeds) | 3.64 ± 0.59 | 3.39 | 38 % |
| Bass diffusion curve | 6.49 | 6.06 | 57 % |

![Errors by forecast origin](reports/figures/rolling_backtest_rmse_by_origin.png)

All models get worse for forecasts made in 2026, when a new purchase subsidy started and growth
accelerated (the share rose from 22 % to 37 % within ten months):

![Germany's BEV share 2017 to 2026](reports/figures/germany_bev_share_history.png)

**Current forecast** of the best model (regenerate with `bev-ml-forecast make-figures`):

![Forecast for the next six months](reports/figures/germany_forecast_next_6_months.png)

**Reproduction of the thesis:** SARIMA (0.8853) and SARIMAX (2.2528) reproduce the thesis' test
RMSE exactly. DeepAR cannot: the thesis ran on MXNet, which is no longer maintained; on PyTorch
the thesis settings give 3.24 ± 1.31 and 3.90 ± 0.35 over five seeds
([`reports/thesis_reproduction/`](reports/thesis_reproduction/),
[`docs/thesis-reproduction.md`](docs/thesis-reproduction.md)).

## Lessons learned

1. **Tune on validation data, never on the test set.** The thesis chose its hyperparameters by
   the test RMSE. Chosen honestly on earlier folds, auto_arima and Optuna select SARIMA orders
   with a test RMSE of 1.67 and 2.84 instead of 0.89, and the thesis' published SARIMA forecast
   missed reality by 5.5 pp (RMSE).
2. **Policy drives this series.** The largest errors come from subsidy changes, not from
   seasonality. Modelling the subsidy events cut the rolling error of SARIMA by about 20 %; no
   model can learn an effect it has never seen (the 2026 subsidy).
3. **Simple baselines are hard to beat.** A straight-line drift forecast beat AutoETS, AutoARIMA,
   the ensembles and every DeepAR variant. A model is only useful if it beats such a baseline.
4. **Deep learning needs more data than one monthly series offers.** DeepAR varied strongly
   between random seeds and stayed behind the statistical models, even with up to 112 training
   months and re-tuning; the thesis' "DeepAR is better" did not hold up beyond its single test window.
5. **Report uncertainty and check it.** Several models' 95 % intervals contained far fewer than
   95 % of the actual values. Coverage is reported for every model.
6. **Reproducibility needs more than code.** Locked dependencies, seeds, versioned data and run
   metadata make results repeatable; an unmaintained library (MXNet) still made the DeepAR numbers
   irreproducible.

## Getting started

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                             # create .venv with the locked dependencies
uv run bev-ml-forecast --help       # command-line interface
uv run bev-ml-forecast data update  # fetch the latest KBA statistics (Germany, 2017 to today)
uv run pytest                       # test suite
```

**Experiments** are described in YAML files in [`configs/`](configs/): which data, which models and
how they are evaluated and tuned. Results go to `results/<experiment>/` (git-ignored), together
with the configuration and `run_metadata.json` (git commit, package versions, config hash).

```bash
# Re-run the four thesis experiments and compare them with the thesis' results
uv run bev-ml-forecast reproduce

# Evaluate models: the thesis' 6-month holdout, or rolling 6-month forecasts on 2017 to today
uv run bev-ml-forecast backtest configs/thesis_reproduction/sarima_univariate.yaml
uv run bev-ml-forecast backtest configs/experiments_2017_to_today/germany_model_comparison.yaml

# Tune the model named in the configuration's `tuning` section
uv run bev-ml-forecast tune configs/experiments_2017_to_today/germany_model_comparison.yaml

# Forecast the next months, optionally with a "what if" policy scenario
uv run bev-ml-forecast forecast configs/experiments_2017_to_today/germany_model_comparison.yaml \
    --model sarima_thesis_orders_policy --scenario configs/what_if_scenarios/subsidy_end_2027.yaml
```

More commands: `evaluate-thesis-forecasts` (the thesis' forecasts against reality),
`make-figures` (the figures above) and `--save-report` (write a result table to `reports/`).
Narrative notebooks are in [`notebooks/`](notebooks/).

The development setup and the coding conventions are described in
[`CONTRIBUTING.md`](CONTRIBUTING.md).

## Repository structure

```text
├── .github/workflows/     CI: lint, format, type check, file checks, tests, secret scan
├── configs/               experiments (thesis reproduction, 2017 to today), what-if scenarios, subsidy data
├── data/                  datasets (raw: thesis, EAFO, KBA; processed), see data/README.md
├── docs/                  methodology and thesis reproduction notes
├── notebooks/             3 narrative notebooks; archive/ holds the original thesis notebooks
├── reports/               committed results: thesis_2022/ (original), reproduction, ex-post, backtests, figures/
├── results/               run outputs of the CLI (git-ignored)
├── scripts/               one-off helper scripts
├── src/bev_ml_forecast/   the Python package: command-line interface, data preparation, models, evaluation
├── tests/                 pytest test suite
├── CHANGELOG.md           what changed between the thesis (v1) and this version (v2)
├── CITATION.cff           citation metadata
├── CONTRIBUTING.md        development setup and conventions
└── pyproject.toml         project metadata and tool configuration (uv, ruff, mypy, pytest)
```

## Citation

If you use this code or its results, please cite the thesis. GitHub's "Cite this repository"
button uses [`CITATION.cff`](CITATION.cff).

```bibtex
@mastersthesis{ghulamzada2022forecasting,
  author = {Ghulam Zada, Taj Mohammad},
  title  = {Machine-Learning-basiertes Forecasting des Elektromobilit{\"a}tshochlaufs in Deutschland},
  school = {Technische Hochschule Brandenburg},
  type   = {Master's thesis},
  year   = {2022},
  month  = dec,
  url    = {https://github.com/ghulamzada/masterthesis-ml-time-series-forecasting}
}
```

## Acknowledgements

The thesis was supervised by Prof. Dr. Olga Levina and Dr.-Ing. Alexander Wanitschke. It was
written as part of the activities of the "Daten und Analysen" (data and analytics) team of
NOW GmbH. The data is provided by the Kraftfahrt-Bundesamt (KBA) and the European Alternative
Fuels Observatory (EAFO).

## License

The code is licensed under the [MIT License](LICENSE). The datasets keep the licences of their
sources; see [`data/README.md`](data/README.md#licences-and-attribution).

Please feel free to share this repository. I am happy to receive your feedback.

Yours,

Taj
