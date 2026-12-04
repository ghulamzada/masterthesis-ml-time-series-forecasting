"""Plots of the data: the BEV share over time, its seasonality and the other countries."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from bev_ml_forecast.data_exploration.seasonal_patterns import decompose_series
from bev_ml_forecast.models.policy_event_regressors import PolicyEvent
from bev_ml_forecast.visualization.plot_style import COLORS, SHARE_LABEL

_MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def plot_bev_share_history(
    germany: pd.DataFrame, events: Sequence[PolicyEvent] = (), *, title: str | None = None
) -> Figure:
    """Plot Germany's monthly BEV share, coloured by data source, with subsidy changes marked.

    Args:
        germany: Germany's series with the columns ``bev_share_pct`` and ``source`` (see
            :func:`load_germany_series`).
        events: Policy events to mark; only lasting changes (``step`` events) are drawn, to keep
            the figure readable.
        title: Figure title (a default describes the period).

    Returns:
        The figure.
    """
    figure, ax = plt.subplots()
    ax.plot(germany.index, germany["bev_share_pct"], color=COLORS["actual"], linewidth=1.5)
    # Shade the months by source: thesis dataset vs. official KBA statistics.
    for source, color, label in (
        ("thesis", COLORS["thesis_data"], "thesis dataset"),
        ("kba_fz28", COLORS["kba_data"], "KBA FZ28 statistics"),
    ):
        months = germany.index[germany["source"] == source]
        if len(months):
            ax.axvspan(months[0], months[-1], color=color, alpha=0.08, label=label)
    # Labels sit at the bottom, where the low early values leave room, so they do not cross the
    # line's peaks.
    bottom = ax.get_ylim()[0]
    for event in (e for e in events if e.kind == "step"):
        ax.axvline(event.month, color=COLORS["policy"], linestyle="--", linewidth=0.8)
        ax.annotate(
            event.name.replace("_", " "),
            (event.month, bottom),
            xytext=(-3, 4),
            textcoords="offset points",
            rotation=90,
            fontsize=7,
            color=COLORS["policy"],
            va="bottom",
            ha="right",
        )
    ax.set_ylabel(SHARE_LABEL)
    ax.set_title(title or f"Germany, {germany.index[0]:%Y-%m} to {germany.index[-1]:%Y-%m}")
    ax.legend(loc="upper left")
    return figure


def plot_seasonal_decomposition(
    series: pd.Series, *, title: str = "Seasonal decomposition"
) -> Figure:
    """Plot the series with its trend, multiplicative seasonal factor and remainder.

    Args:
        series: A monthly series covering at least two full years.
        title: Figure title.

    Returns:
        The figure with four stacked panels.
    """
    parts = decompose_series(series)
    figure, axes = plt.subplots(4, 1, sharex=True, figsize=(10, 8))
    for ax, (values, label) in zip(
        axes,
        (
            (parts.observed, "observed (%)"),
            (parts.trend, "trend (%)"),
            (parts.seasonal, "seasonal factor"),
            (parts.resid, "remainder factor"),
        ),
        strict=True,
    ):
        ax.plot(values.index, values, color=COLORS["forecast"], linewidth=1.2)
        ax.set_ylabel(label)
    axes[0].set_title(title)
    return figure


def plot_monthly_seasonal_factors(
    factors: pd.Series, *, title: str = "Seasonality by month"
) -> Figure:
    """Plot the multiplicative seasonal factor of each calendar month as bars.

    Args:
        factors: Twelve factors indexed by month number (see :func:`monthly_seasonal_factors`).
        title: Figure title.

    Returns:
        The figure; bars above 1 are months above the trend.
    """
    figure, ax = plt.subplots(figsize=(8, 4))
    # Highlight months clearly above the trend (more than 0.5 %), not rounding noise around 1.
    colors = [COLORS["policy"] if f > 1.005 else COLORS["forecast"] for f in factors]
    ax.bar(_MONTH_NAMES, factors.to_numpy(), color=colors)
    ax.axhline(1.0, color=COLORS["actual"], linewidth=0.8)
    ax.set_ylabel("factor (1 = trend)")
    ax.set_title(title)
    return figure


def plot_country_shares(frame: pd.DataFrame, *, highlight: str = "Germany") -> Figure:
    """Plot the BEV shares of all countries, with one country highlighted.

    Args:
        frame: Monthly shares, one column per country.
        highlight: Country drawn in colour and in front.

    Returns:
        The figure.
    """
    figure, ax = plt.subplots()
    for country in frame.columns.drop(highlight):
        ax.plot(frame.index, frame[country], color=COLORS["thesis_data"], alpha=0.35, linewidth=0.8)
    ax.plot(frame.index, frame[highlight], color=COLORS["policy"], linewidth=2, label=highlight)
    ax.set_ylabel(SHARE_LABEL)
    ax.set_title(f"BEV share in {frame.shape[1]} European countries")
    ax.legend(loc="upper left")
    return figure


def plot_country_correlations(correlations: pd.Series, *, title: str | None = None) -> Figure:
    """Plot each country's correlation with the target country as horizontal bars.

    Args:
        correlations: Correlations indexed by country (see :func:`country_correlations`).
        title: Figure title.

    Returns:
        The figure, highest correlation at the top.
    """
    ordered = correlations.sort_values()
    figure, ax = plt.subplots(figsize=(7, max(3, 0.25 * len(ordered))))
    ax.barh(ordered.index, ordered.to_numpy(), color=COLORS["forecast"])
    ax.set_xlabel("Spearman rank correlation")
    ax.set_title(title or str(correlations.name).replace("_", " "))
    return figure
