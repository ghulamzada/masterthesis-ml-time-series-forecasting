"""Everything that produces the data the models use: download, parse, combine, load and prepare.

Modules:

* :mod:`bev_ml_forecast.data_preparation.kba_registrations`: download and parse the monthly German
  new-registration statistic FZ28 of the Kraftfahrt-Bundesamt (KBA).
* :mod:`bev_ml_forecast.data_preparation.eafo_registrations`: monthly passenger-car registrations
  of 33 European countries from the European Alternative Fuels Observatory (EAFO).
* :mod:`bev_ml_forecast.data_preparation.germany_bev_share`: build Germany's monthly BEV share
  from 2017 to today.
* :mod:`bev_ml_forecast.data_preparation.dataset_loaders`: load and validate the project's
  datasets.
* :mod:`bev_ml_forecast.data_preparation.thesis_preprocessing`: the thesis' outlier fix, country
  selection and train/test split.
"""
