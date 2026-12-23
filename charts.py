"""Part C chart contract: three functions that each return a matplotlib Figure.

The Agg backend is forced so nothing needs a display; no function saves a file or shows a window.
Every title states its finding with a number computed from the data it is given.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _closed_hours(tickets):
    """resolution_hours of the closed tickets (non-empty values) as floats."""
    hours = pd.to_numeric(tickets["resolution_hours"], errors="coerce")
    return hours.dropna().astype(float)


def chart_city_bar(tickets):
    """Mean resolution hours of the four metro cities as bars, y-axis starting at 0."""
    closed = tickets.assign(resolution_hours=pd.to_numeric(tickets["resolution_hours"], errors="coerce"))
    closed = closed.dropna(subset=["resolution_hours"])
    means = (closed[closed["city"].isin(METRO_CITIES)]
             .groupby("city")["resolution_hours"].mean().reindex(METRO_CITIES))
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(means.index, means.values, color="#4C78A8")
    ax.bar_label(bars, fmt="%.1f")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("City")
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_title("%s averages %.1f hours, %.1f more than %s (%.1f)" % (
        means.idxmax(), means.max(), means.max() - means.min(), means.idxmin(), means.min()))
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    """Distribution of closed-ticket resolution_hours, with the median marked."""
    hours = _closed_hours(tickets)
    median = hours.median()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(hours, bins=30, color="#4C78A8", edgecolor="white")
    ax.axvline(median, color="#E45756", linestyle="--")
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Number of closed tickets")
    ax.set_title("Median ticket takes %.1f hours; %d of %d take over 48" % (
        median, int((hours > 48).sum()), len(hours)))
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    """Correlation matrix of the numeric columns of the subscriber feature table."""
    corr = features.select_dtypes(include="number").corr()
    off_diagonal = corr.where(~np.eye(len(corr), dtype=bool)).abs().stack()
    (row, col), strongest = off_diagonal.idxmax(), off_diagonal.max()
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    ax.set_xlabel("Feature")
    ax.set_ylabel("Feature")
    fig.colorbar(image, ax=ax, label="Correlation")
    ax.set_title("Strongest link: %s and %s, r = %.2f" % (row, col, corr.loc[row, col]))
    fig.tight_layout()
    return fig
