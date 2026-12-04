"""Plots of forecasts and evaluation results: fan charts and backtest errors."""

from __future__ import annotations

from collections.abc import Mapping

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from bev_ml_forecast.models.model_interface import ForecastResult, central_interval_quantiles
from bev_ml_forecast.visualization.plot_style import (
    COLORS,
    INTERVAL_ALPHA,
    MODEL_COLORS,
    SHARE_LABEL,
)


def draw_forecast_fan(
    ax: Axes,
    history: pd.Series,
    forecast: ForecastResult,
    *,
    actual: pd.Series | None = None,
    history_months: int = 36,
    label: str = "forecast",
) -> None:
    """Draw a forecast with its prediction intervals ("fan chart") onto existing axes.

    Args:
        ax: The axes to draw on.
        history: The observed series before the forecast.
        forecast: The forecast; every central interval (50/80/95 %) it provides is shaded.
        actual: Observed values of the forecast months, if known (drawn as dots).
        history_months: How many months of history to show.
        label: Legend label of the point forecast.
    """
    shown = history.iloc[-history_months:]
    ax.plot(shown.index, shown, color=COLORS["actual"], linewidth=1.5, label="observed")
    for level, alpha in INTERVAL_ALPHA.items():
        if set(central_interval_quantiles(level)) <= set(forecast.quantile_levels):
            lower, upper = forecast.interval(level)
            ax.fill_between(
                lower.index,
                lower,
                upper,
                color=COLORS["forecast"],
                alpha=alpha,
                label=f"{level:.0%} interval",
                linewidth=0,
            )
    # Connect the last observation to the first forecast month, so the line is continuous.
    bridge = pd.concat([shown.iloc[-1:], forecast.mean])
    ax.plot(bridge.index, bridge, color=COLORS["forecast"], linewidth=2, label=label)
    if actual is not None:
        ax.plot(actual.index, actual, "o", color=COLORS["policy"], markersize=4, label="actual")
    ax.set_ylabel(SHARE_LABEL)


def plot_forecast_fan(
    history: pd.Series,
    forecast: ForecastResult,
    *,
    actual: pd.Series | None = None,
    title: str | None = None,
    history_months: int = 36,
) -> Figure:
    """Plot one forecast with its prediction intervals after the observed history.

    Args:
        history: The observed series before the forecast.
        forecast: The forecast.
        actual: Observed values of the forecast months, if known.
        title: Figure title (default: the model name).
        history_months: How many months of history to show.

    Returns:
        The figure.
    """
    figure, ax = plt.subplots()
    draw_forecast_fan(ax, history, forecast, actual=actual, history_months=history_months)
    ax.set_title(title or forecast.model_name)
    ax.legend(loc="upper left")
    return figure


def plot_forecast_grid(
    panels: Mapping[str, tuple[pd.Series, ForecastResult, pd.Series | None]],
    *,
    title: str,
    history_months: int = 24,
) -> Figure:
    """Plot several forecasts side by side, e.g. the four thesis forecasts against reality.

    Args:
        panels: Panel title to ``(history, forecast, actual)``; ``actual`` may be ``None``.
        title: Title above all panels.
        history_months: How many months of history to show per panel.

    Returns:
        The figure with two panels per row.
    """
    rows = (len(panels) + 1) // 2
    figure, axes = plt.subplots(rows, 2, figsize=(12, 4 * rows), squeeze=False)
    for ax, (name, (history, forecast, actual)) in zip(axes.flat, panels.items(), strict=False):
        draw_forecast_fan(ax, history, forecast, actual=actual, history_months=history_months)
        ax.set_title(name)
        ax.tick_params(axis="x", labelrotation=30)
    for ax in list(axes.flat)[len(panels) :]:
        ax.set_visible(False)
    axes.flat[0].legend(loc="upper left")
    figure.suptitle(title, fontsize=14)
    figure.tight_layout()
    return figure


def plot_backtest_errors_by_origin(
    fold_scores: pd.DataFrame, *, metric: str = "rmse", title: str | None = None
) -> Figure:
    """Plot each model's error per forecast origin of a rolling backtest.

    Shows *when* models fail (e.g. around subsidy changes), which a single average hides.

    Args:
        fold_scores: One row per model and fold, with the columns ``model``, ``origin`` and the
            metric (see :attr:`BacktestOutcome.fold_scores`); several seeds are averaged.
        metric: The metric to plot.
        title: Figure title.

    Returns:
        The figure, one line per model; the legend shows each model's mean error.
    """
    table = fold_scores.groupby(["model", "origin"])[metric].mean().unstack("model")
    figure, ax = plt.subplots()
    order = table.mean().sort_values().index
    for color, model in zip(MODEL_COLORS * 3, order, strict=False):
        ax.plot(
            table.index,
            table[model],
            marker="o",
            markersize=3,
            color=color,
            label=f"{model} (mean {table[model].mean():.2f})",
        )
    ax.set_xlabel("forecast origin (last training month)")
    ax.set_ylabel(f"{metric.upper()} of the next 6 months (pp)")
    ax.set_title(title or f"Rolling backtest: {metric.upper()} by forecast origin")
    ax.legend(loc="upper left")
    return figure
