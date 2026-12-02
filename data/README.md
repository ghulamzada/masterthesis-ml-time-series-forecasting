# Data

All datasets are small, versioned together with the code and documented here. Months are
identified by their first day (`YYYY-MM-01`). The **BEV share** is the number of newly registered
battery-electric passenger cars divided by all newly registered passenger cars, in percent and
rounded to two decimals.

## Files

| Path | Content | Coverage | Source |
|---|---|---|---|
| `raw/thesis/Univariate_BEV_PKW_Dataset.csv` | BEV share of new passenger-car registrations in Germany (column `Batterieelektrisch`), exactly as used in the thesis | 2017-01 – 2022-09 (69 months) | Kraftfahrt-Bundesamt (KBA); values match the KBA statistics FZ10/FZ28 |
| `raw/thesis/01_Multivariate_BEV_PKW_Dataset.csv` | BEV share of new M1 registrations in 33 European countries, exactly as used in the thesis | 2020-01 – 2022-05 (29 months) | EAFO, derived from `raw/eafo/` |
| `raw/eafo/eafo_m1_registrations.csv` | Monthly BEV and total M1 registrations per country (long format: `month, country, bev_registrations, total_registrations`) | 2020-01 – 2022-05, 33 countries | EAFO Excel exports, reduced with `bev_forecast.data.eafo` |
| `external/` | Download cache for source workbooks (git-ignored) | | |

The shares in `01_Multivariate_BEV_PKW_Dataset.csv` are reproduced **exactly** from
`eafo_m1_registrations.csv` by `bev_forecast.data.eafo.compute_bev_shares` (checked by the
test suite).

## Known data issues

- **Ireland, 2021-12 (EAFO):** 118 BEV but only 106 total registrations, i.e. a share of 111.32 %.
  The thesis replaced this value with the mean of the neighbouring months (14.08 %).
- **Germany in EAFO vs KBA:** EAFO's figures for Germany differ slightly from KBA's
  (2020-01: 2.98 % vs 3.04 %). The univariate analyses use the official KBA figures.

## Licences and attribution

- **KBA:** © Kraftfahrt-Bundesamt, Flensburg. Licensed under the
  [Datenlizenz Deutschland – Namensnennung – Version 2.0](https://www.govdata.de/dl-de/by-2-0)
  (dl-de/by-2-0).
- **EAFO:** © European Union, [European Alternative Fuels Observatory](https://alternative-fuels-observatory.ec.europa.eu/).
  Reused under the [Commission's reuse policy](https://commission.europa.eu/legal-notice_en)
  ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Changes: registrations were aggregated
  to monthly BEV and total M1 registrations per country, and shares were derived from them.
