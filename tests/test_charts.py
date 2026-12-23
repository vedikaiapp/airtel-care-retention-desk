import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist

TICKETS = "data/clean/tickets.csv"
FEATURES = "outputs/subscriber_features.csv"


def test_city_bar_title_has_a_digit():
    fig = chart_city_bar(pd.read_csv(TICKETS))
    assert isinstance(fig, Figure)
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    plt.close(fig)


def test_city_bar_axis_starts_at_zero_with_no_legend():
    fig = chart_city_bar(pd.read_csv(TICKETS))
    ax = fig.axes[0]
    assert ax.get_ylim()[0] == 0
    assert ax.get_legend() is None
    assert len(ax.patches) == 4
    plt.close(fig)


def test_histogram_has_more_than_five_bars_and_a_digit_title():
    fig = chart_resolution_hist(pd.read_csv(TICKETS))
    assert isinstance(fig, Figure)
    ax = fig.axes[0]
    assert len(ax.patches) > 5
    assert any(ch.isdigit() for ch in ax.get_title())
    plt.close(fig)


def test_heatmap_plots_a_valid_matrix_with_a_digit_title():
    features = pd.read_csv(FEATURES)
    fig = chart_corr_heatmap(features)
    assert isinstance(fig, Figure)
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    matrix = np.asarray(ax.images[0].get_array())
    assert matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1] > 1
    assert np.isfinite(matrix).all()
    assert np.allclose(matrix, matrix.T)
    assert np.allclose(np.diag(matrix), 1.0)
    assert ax.get_xlabel() and ax.get_ylabel()
    assert len(fig.axes) == 2  # the plot and its colour bar
    plt.close(fig)
