"""Forecasting the BEV share of new passenger-car registrations in Germany."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("bev-forecast")
except PackageNotFoundError:  # pragma: no cover - only when running from an uninstalled source tree
    __version__ = "0.0.0"

__all__ = ["__version__"]
