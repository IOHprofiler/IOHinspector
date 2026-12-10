from collections.abc import Iterable

import matplotlib
import numpy as np
import polars as pl

from ..metrics.single_run import get_heatmap_single_run_data
from . import style
from .utils import HeatmapPlotArgs, _canvas, _create_plot_args


def plot_heatmap_single_run(
    data: pl.DataFrame,
    vars: Iterable[str],
    eval_var: str = "evaluations",
    var_mins: Iterable[float] = [-5],
    var_maxs: Iterable[float] = [5],
    *,
    ax: matplotlib.axes._axes.Axes = None,
    file_name: str | None = None,
    plot_args: dict | HeatmapPlotArgs = None,
):
    """Create a heatmap visualization showing search space exploration patterns in a single algorithm run.

    Visualizes how an optimization algorithm explores the search space over time by showing
    the density of evaluations across different variable dimensions and evaluation budgets,
    revealing search patterns and exploration behavior. Each column starts at the logged
    evaluation and lasts until the next one, on a log scale of evaluations, so the
    widths show how long the run stayed at each position.

    Args:
        data (pl.DataFrame): Input dataframe containing trajectory data from a single algorithm run.
            Must contain data for exactly one run (one run_id).
        vars (Iterable[str]): Which columns contain the decision/search space variables to visualize.
        eval_var (str, optional): Which column contains the evaluation counts. Defaults to "evaluations".
        var_mins (Iterable[float], optional): Minimum bounds for the search space variables.
            Should be same length as vars. Defaults to [-5].
        var_maxs (Iterable[float], optional): Maximum bounds for the search space variables.
            Should be same length as vars. Defaults to [5].
        ax (matplotlib.axes._axes.Axes, optional): Matplotlib axes to plot on. If None, creates new figure. Defaults to None.
        file_name (Optional[str], optional): Path to save the plot. If None, plot is not saved. Defaults to None.
        plot_args (dict | HeatmapPlotArgs, optional): Plot styling arguments. Can include:

            - title (str): Plot title. No default title set.
            - xlabel (str): X-axis label. Defaults to "Function evaluations".
            - ylabel (str): Y-axis label. Defaults to none: the variables' names label the rows.
            - xscale (str): X-axis scale. Defaults to "log" (linear if an evaluation is 0).
            - figsize (Tuple[float, float]): Figure size. Defaults to 6.4 inches wide and
              1.2 + 0.35 inches per variable high (before 0.4.0: (32, 9)).
            - heatmap_palette (str): Colormap for the heatmap. Defaults to the house scale,
              one hue (before 0.4.0: "viridis").
            - All other HeatmapPlotArgs parameters (xlim, ylim, xscale, yscale, grid, legend, fontsize, etc.).

    Returns:
        tuple[matplotlib.axes.Axes, pl.DataFrame]: The matplotlib axes object and the
            processed heatmap dataframe used to create the plot.

    Raises:
        AssertionError: If data contains several runs (several run_id values).
    """
    # #lizard forgives  (the docstring documents every argument)
    names = list(vars)
    dt_plot = get_heatmap_single_run_data(
        data=data,
        vars=names,
        eval_var=eval_var,
        var_mins=var_mins,
        var_maxs=var_maxs,
    )
    evals = np.array([float(c) for c in dt_plot.columns])

    plot_args = _create_plot_args(
        HeatmapPlotArgs(
            xlabel=style.words(eval_var),
            xscale="log" if evals.min() > 0 else "linear",
        ),
        plot_args,
    )

    size = (style.FIGSIZE[0], 1.2 + 0.35 * dt_plot.height)
    # pylint: disable-next=redefined-argument-from-local
    with _canvas(ax, plot_args, file_name, grid=None, figsize=size) as ax:
        mesh = ax.pcolormesh(
            _edges(evals, plot_args.xscale == "log"),
            np.arange(dt_plot.height + 1),
            dt_plot.to_numpy(),
            cmap=plot_args.heatmap_palette or style.SEQUENTIAL,
            vmin=0,
            vmax=1,
        )
        ax.set_yticks(np.arange(dt_plot.height) + 0.5, labels=[str(n) for n in names])
        ax.set_ylim(dt_plot.height, 0)  # the first variable on top
        style.colorbar(ax, mesh, "Scaled position")
    return ax, dt_plot


def _edges(evals: np.ndarray, log: bool) -> np.ndarray:
    """The column edges: each logged evaluation, and an end for the last column
    (a twentieth of the range further, on a log scale if ``log``)."""
    if log:
        span = np.log10(evals[-1] / evals[0]) if len(evals) > 1 else 1.0
        end = evals[-1] * 10 ** (span / 20 or 0.05)
    else:
        span = evals[-1] - evals[0] if len(evals) > 1 else 1.0
        end = evals[-1] + (span / 20 or 1.0)
    return np.append(evals, end)
