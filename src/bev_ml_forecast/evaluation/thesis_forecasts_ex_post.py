"""Ex-post evaluation: how good were the thesis' published forecasts in reality?

The thesis ended with four six-month forecasts beyond its data (SARIMA and DeepAR for October 2022
to March 2023; SARIMAX and the global DeepAR for June to November 2022). Today the actual KBA
values for these months are known, so the forecasts can be scored like any backtest fold. A drift
forecast from the same forecast origin is scored alongside as a simple reference.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from bev_ml_forecast.data_preparation.dataset_loaders import TARGET, load_germany_series
from bev_ml_forecast.evaluation.forecast_metrics import score_forecast
from bev_ml_forecast.models.baseline_models import drift_model
from bev_ml_forecast.models.model_interface import ForecastResult
from bev_ml_forecast.project_paths import ProjectPaths, get_paths

# Interval columns of the archived forecast files -> quantile level.
_INTERVAL_COLUMNS = {
    "Lower Bound 95%_CI": 0.025,
    "Lower Bound 80%_CI": 0.1,
    "Lower Bound 50%_CI": 0.25,
    "Upper Bound 50%_CI": 0.75,
    "Upper Bound 80%_CI": 0.9,
    "Upper Bound 95%_CI": 0.975,
}


@dataclass(frozen=True)
class ThesisForecast:
    """One forecast published in the thesis.

    Attributes:
        experiment: Folder name in ``reports/thesis_2022/``, e.g. ``"sarima_univariate"``.
        point_column: Column of the point forecast (SARIMA: mean, DeepAR: median).
    """

    experiment: str
    point_column: str


THESIS_FORECASTS = (
    ThesisForecast("sarima_univariate", "Predicted_Mean"),
    ThesisForecast("deepar_univariate", "Median Value"),
    ThesisForecast("sarimax_multivariate", "Predicted_Mean"),
    ThesisForecast("deepar_multivariate", "Median Value"),
)


def load_thesis_forecast(
    forecast: ThesisForecast, paths: ProjectPaths | None = None
) -> ForecastResult:
    """Read an archived thesis forecast for Germany as a :class:`ForecastResult`.

    The SARIMA(X) files have a ``Date`` column, the DeepAR files use the month as index; both
    are normalised to a monthly index. Interval bounds become quantiles.

    Args:
        forecast: Which thesis forecast to read.
        paths: The project paths (defaults to this repository).

    Returns:
        The forecast with its point forecast and the available quantiles.
    """
    path = (
        (paths or get_paths()).reports
        / "thesis_2022"
        / forecast.experiment
        / "forecast_6_months_germany.csv"
    )
    table = pd.read_csv(path, index_col=0)
    if "Date" in table:
        table = table.set_index("Date")
    months = pd.DatetimeIndex(pd.to_datetime(table.index), freq="MS", name="month")
    quantiles = pd.DataFrame(
        {q: table[column].to_numpy() for column, q in _INTERVAL_COLUMNS.items() if column in table},
        index=months,
    ).sort_index(axis=1)
    mean = pd.Series(
        table[forecast.point_column].to_numpy(), index=months, name=forecast.experiment
    )
    return ForecastResult(forecast.experiment, mean, quantiles)


def evaluate_thesis_forecasts_ex_post(paths: ProjectPaths | None = None) -> pd.DataFrame:
    """Score the four thesis forecasts against the actual KBA values.

    Args:
        paths: The project paths (defaults to this repository).

    Returns:
        One row per thesis forecast with its window, the RMSE, MAE and interval coverage, and the
        RMSE of a drift forecast from the same origin for comparison. Negative interval bounds
        (DeepAR) are clipped to 0 % before scoring.
    """
    germany = load_germany_series(paths)[TARGET]
    rows = []
    for thesis_forecast in THESIS_FORECASTS:
        forecast = load_thesis_forecast(thesis_forecast, paths).clip()
        months = forecast.mean.index
        actual = germany.loc[months].rename(TARGET)
        history = germany.loc[: months[0] - pd.offsets.MonthBegin(1)]
        scores = score_forecast(actual, forecast, history)
        drift = drift_model().fit(history).predict(len(months))
        drift_scores = score_forecast(actual, drift, history)
        rows.append(
            {
                "forecast": thesis_forecast.experiment,
                "window": f"{months[0]:%Y-%m} to {months[-1]:%Y-%m}",
                "rmse": scores["rmse"],
                "mae": scores["mae"],
                "coverage_50": scores.get("coverage_50"),
                "coverage_95": scores.get("coverage_95"),
                "drift_rmse": drift_scores["rmse"],
            }
        )
    return pd.DataFrame(rows).set_index("forecast")
