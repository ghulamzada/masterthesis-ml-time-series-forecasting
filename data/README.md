# Data

All datasets are small, versioned together with the code and documented here. Months are
identified by their first day (`YYYY-MM-01`). The **BEV share** is the number of newly registered
battery-electric passenger cars divided by all newly registered passenger cars, in percent and
rounded to two decimals.

## Files

| Path | Content | Coverage | Source |
|---|---|---|---|
| `raw/thesis/Univariate_BEV_PKW_Dataset.csv` | BEV share of new passenger-car registrations in Germany (column `Batterieelektrisch`), exactly as used in the thesis | 2017-01 – 2022-09 (69 months) | Kraftfahrt-Bundesamt (KBA); values match the KBA statistics FZ10/FZ28 |
| `raw/thesis/01_Multivariate_BEV_PKW_Dataset.csv` | BEV share of new M1 registrations in 33 European countries (EU-27 plus Iceland, Liechtenstein, Norway, Switzerland, Turkey and the United Kingdom), exactly as used in the thesis | 2020-01 – 2022-05 (29 months) | EAFO, derived from `raw/eafo/` |
| `raw/eafo/eafo_passenger_car_registrations.csv` | Monthly BEV and total M1 registrations per country (long format: `month, country, bev_registrations, total_registrations`) | 2020-01 – 2022-05, 33 countries | EAFO Excel exports, reduced with `bev_ml_forecast.data_preparation.eafo_registrations` |
| `raw/kba/kba_passenger_car_registrations.csv` | New passenger-car registrations per month, in total and battery-electric (`month, total_registrations, bev_registrations, source_file`) | 2021-01 – latest (2026-10) | KBA statistic **FZ28**, sheet `FZ 28.1`, row "Personenkraftwagen" |
| `processed/germany_bev_share_monthly.csv` | **Germany's BEV share, 2017 to today** (`month, bev_share_pct, bev_registrations, total_registrations, source`): KBA FZ28 wherever available, the thesis dataset elsewhere | 2017-01 – latest (118 months) | built from the two files above |
| `external/` | Download cache for source workbooks (git-ignored) | | |

The shares in `01_Multivariate_BEV_PKW_Dataset.csv` are reproduced **exactly** from
`eafo_passenger_car_registrations.csv` by
`bev_ml_forecast.data_preparation.eafo_registrations.compute_bev_shares`. The KBA FZ28 shares equal the
thesis dataset in **all 21 overlapping months** (2021-01 – 2022-09). Building the processed series
fails if any overlapping month disagrees.

## Use in the thesis

- **Univariate (Germany):** the last 6 months (2022-04 – 2022-09) are the test set; the 63 months
  before them (2017-01 – 2022-03) are the training set.
- **Multivariate (Europe):** Ireland's value for 2021-12 is replaced by the mean of its
  neighbouring months (see below). The 21 countries whose mean share is above 3 % (the rounded
  minimum of Germany's series) are kept: Germany as the target, plus 20 other countries. The last
  6 months (2021-12 – 2022-05) are the test set; the 23 months before them are the training set.

These steps are implemented in `bev_ml_forecast.data_preparation.thesis_preprocessing`.

## Updating and checking the data

```bash
uv run bev-ml-forecast data update      # download new FZ28 workbooks and rebuild data/processed/
uv run bev-ml-forecast data build       # rebuild data/processed/ from data/raw/ (offline)
uv run bev-ml-forecast data validate    # run all consistency checks
```

The KBA publishes each month's FZ28 workbook around the middle of the following month. `data update`
only downloads months that are missing from `raw/kba/`. With `--refresh` it re-downloads every
month, which picks up corrections. If the KBA website cannot be reached:
1. Download the workbooks manually from the
   [FZ28 product page](https://www.kba.de/DE/Statistik/Produktkatalog/produkte/Fahrzeuge/fz28/fz28_gentab.html).
2. Place them in `data/external/kba/`.
3. Run `uv run bev-ml-forecast data update --offline`.

The EAFO counts can be rebuilt from new EAFO exports with
`uv run bev-ml-forecast data build-eafo "<Road - Registrations Data.xlsx>" "<Road - Registrations_total.xlsx>"`.

## Known data issues

- **Ireland, 2021-12 (EAFO):** 118 BEV but only 106 total registrations, i.e. a share of 111.32 %.
  The thesis replaced this value with the mean of the neighbouring months (14.08 %).
- **Germany in EAFO vs KBA:** EAFO's figures for Germany differ slightly from KBA's
  (2020-01: 2.98 % vs 3.04 %). The univariate analyses use the official KBA figures.
- **Policy-driven spikes:** The German purchase subsidy (Umweltbonus) changed several times. Each
  change caused a rush to register just before a cut and a slump right after it: 33.19 % in
  2022-12, then 10.12 % in 2023-01; 31.69 % in 2023-08; 10.52 % in 2024-01. These values are
  genuine, not data errors.

## Licences and attribution

- **KBA:** © Kraftfahrt-Bundesamt, Flensburg. Licensed under the
  [Datenlizenz Deutschland – Namensnennung – Version 2.0](https://www.govdata.de/dl-de/by-2-0)
  (dl-de/by-2-0).
- **EAFO:** © European Union, [European Alternative Fuels Observatory](https://alternative-fuels-observatory.ec.europa.eu/).
  Reused under the [Commission's reuse policy](https://commission.europa.eu/legal-notice_en)
  ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Changes: registrations were aggregated
  to monthly BEV and total M1 registrations per country, and shares were derived from them.
