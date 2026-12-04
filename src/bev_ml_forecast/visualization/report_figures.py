"""The figures shown in the README, built from the data, the reports and fresh model runs.

:func:`make_report_figures` (CLI: ``bev-ml-forecast make-figures``) writes every figure to
``reports/figures/``. It only runs fast models (a few seconds each), so the figures can be
regenerated whenever the data is updated.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from bev_ml_forecast.data_exploration.seasonal_patterns import monthly_seasonal_factors
from bev_ml_forecast.data_preparation.dataset_loaders import (
    TARGET,
    load_germany_series,
)
from bev_ml_forecast.evaluation.thesis_forecasts_ex_post import (
    THESIS_FORECASTS,
    load_thesis_forecast,
)
from bev_ml_forecast.experiment_config import load_experiment_config
from bev_ml_forecast.experiment_runner import (
    forecast_with_experiment_model,
    run_experiment_backtest,
)
from bev_ml_forecast.models.model_interface import ForecastResult
from bev_ml_forecast.models.policy_event_regressors import load_policy_events
from bev_ml_forecast.project_paths import ProjectPaths, get_paths
from bev_ml_forecast.visualization.data_plots import (
    plot_bev_share_history,
    plot_monthly_seasonal_factors,
)
from bev_ml_forecast.visualization.forecast_plots import (
    plot_backtest_errors_by_origin,
    plot_forecast_fan,
    plot_forecast_grid,
)
from bev_ml_forecast.visualization.plot_style import apply_plot_style, save_figure

COMPARISON_CONFIG = Path("experiments_2017_to_today") / "germany_model_comparison.yaml"
# Models of the comparison shown in the backtest figure, and the model used for the forecast.
BACKTEST_FIGURE_MODELS = (
    "drift",
    "auto_ets",
    "sarima_thesis_orders_policy",
    "sarima_thesis_orders_amounts",
    "ensemble_median",
)
FORECAST_MODEL = "sarima_thesis_orders_policy"
_THESIS_PANEL_TITLES = {
    "sarima_univariate": "SARIMA (Germany)",
    "deepar_univariate": "DeepAR (Germany)",
    "sarimax_multivariate": "SARIMAX (20 countries as regressors)",
    "deepar_multivariate": "DeepAR (global model, 21 countries)",
}


def forecast_table_to_result(table: pd.DataFrame, name: str) -> ForecastResult:
    """Turn a forecast table (``mean`` plus ``q<level>`` columns) back into a ForecastResult.

    Args:
        table: Output of :func:`forecast_with_experiment_model`.
        name: Model name.

    Returns:
        The forecast with its quantiles.
    """
    quantile_columns = {float(c[1:]): table[c] for c in table if c.startswith("q")}
    quantiles = pd.DataFrame(quantile_columns, index=table.index).sort_index(axis=1)
    return ForecastResult(name, table["mean"].rename(name), quantiles)


def make_report_figures(
    paths: ProjectPaths | None = None, *, progress: Callable[[str], None] | None = None
) -> list[Path]:
    """Create all README figures in ``reports/figures/``.

    Args:
        paths: The project paths (defaults to this repository).
        progress: Called with a message per finished figure.

    Returns:
        The paths of the written figures.
    """
    paths = paths or get_paths()
    apply_plot_style()
    folder = paths.reports / "figures"
    germany = load_germany_series(paths)
    share = germany[TARGET]
    written: list[Path] = []

    def save(figure: plt.Figure, name: str) -> None:
        """Save, close and report one figure."""
        written.append(save_figure(figure, folder / name))
        plt.close(figure)
        if progress is not None:
            progress(f"  wrote {written[-1].relative_to(paths.root)}")

    events = load_policy_events(paths.configs / "subsidy_policy_events.yaml")
    save(plot_bev_share_history(germany, events), "germany_bev_share_history.png")
    save(
        plot_monthly_seasonal_factors(
            monthly_seasonal_factors(share),
            title=f"Seasonality of the BEV share by month ({share.index[0]:%Y}-{share.index[-1]:%Y})",
        ),
        "germany_seasonality_by_month.png",
    )

    # The thesis' published forecasts against what actually happened.
    panels = {}
    for thesis_forecast in THESIS_FORECASTS:
        forecast = load_thesis_forecast(thesis_forecast, paths).clip()
        months = forecast.mean.index
        history = share.loc[: months[0] - pd.offsets.MonthBegin(1)]
        panels[_THESIS_PANEL_TITLES[thesis_forecast.experiment]] = (
            history,
            forecast,
            share.loc[months],
        )
    save(
        plot_forecast_grid(panels, title="Thesis forecasts (2022) vs. actual KBA values"),
        "thesis_forecasts_ex_post.png",
    )

    # When do models fail? Errors per forecast origin of the rolling backtest.
    config = load_experiment_config(paths.configs / COMPARISON_CONFIG)
    outcome = run_experiment_backtest(config, models=BACKTEST_FIGURE_MODELS, n_jobs=-1, paths=paths)
    save(plot_backtest_errors_by_origin(outcome.fold_scores), "rolling_backtest_rmse_by_origin.png")

    # The current forecast of the best model of the comparison.
    table = forecast_with_experiment_model(config, FORECAST_MODEL, paths=paths)
    forecast = forecast_table_to_result(table, FORECAST_MODEL)
    save(
        plot_forecast_fan(
            share,
            forecast,
            title=f"Forecast {forecast.mean.index[0]:%Y-%m} to {forecast.mean.index[-1]:%Y-%m} "
            "(SARIMA with subsidy events)",
        ),
        "germany_forecast_next_6_months.png",
    )
    return written
