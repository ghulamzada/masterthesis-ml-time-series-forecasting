# Machine Learning based Forecasting of the Electric Mobility Uptake in Germany
## Time Series Analysis with SARIMA(X) and DeepAR Models

> [!NOTE]
> This repository is being modernized into a reproducible, uv-managed Python package
> (`bev_forecast`) with a data pipeline, tests and CI. The original thesis notebooks are preserved
> unchanged in [`notebooks/archive/thesis_2022/`](notebooks/archive/thesis_2022/) and under the
> git tag `thesis-2022`.

This repository is created for my master thesis and is intended to be available for everyone. Univariate and Multivariate Time Series Analysis with SARIMA(X) and DeepAR are implemented to achieve best possible result for my master thesis.

The ultimate goal is to forecast the future 6 months of market share of new registration for BEV-PKW in Germany (electrical passenger cars, data source: https://www.kba.de/DE/Statistik/Fahrzeuge/Neuzulassungen/MonatlicheNeuzulassungen/monatl_neuzulassungen_node.html).

## Getting started

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                          # create .venv with the locked dependencies
uv run bev-forecast --help       # command-line interface
uv run bev-forecast data update  # fetch the latest KBA statistics (Germany, 2017 to today)
uv run pytest                    # test suite
```

The datasets and their sources are described in [`data/README.md`](data/README.md).

Please feel free to share this repo. I am more than happy to receive your feedback.


Yours,

Taj
