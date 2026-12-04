"""Shared look of all figures: colours, fonts and how figures are saved."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure

# Colours by role, so the same thing looks the same in every figure.
COLORS = {
    "actual": "#222222",
    "forecast": "#1f77b4",
    "thesis_data": "#7f7f7f",
    "kba_data": "#2ca02c",
    "policy": "#d62728",
}
# Models get colours from this cycle in the order they appear.
MODEL_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf"]
# Opacity of the prediction-interval bands, widest interval lightest.
INTERVAL_ALPHA = {0.95: 0.15, 0.8: 0.25, 0.5: 0.4}
SHARE_LABEL = "BEV share of new passenger cars (%)"


def apply_plot_style() -> None:
    """Set matplotlib defaults for clean, readable figures (call once per session)."""
    mpl.rcParams.update(
        {
            "figure.figsize": (10, 5),
            "figure.dpi": 100,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "legend.frameon": False,
            "legend.fontsize": 9,
        }
    )


def save_figure(figure: Figure, path: Path) -> Path:
    """Save a figure as PNG (150 dpi, tight margins), creating the folder if needed.

    Args:
        figure: The figure to save.
        path: Target file; ``.png`` is recommended for the README.

    Returns:
        The path of the saved file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    return path
