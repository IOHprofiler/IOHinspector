from collections.abc import Iterable, Sequence

import matplotlib
import polars as pl

from .._upgrade import upgrade_hints
from ..direction import directed
from ..metrics.fixed_target import aggregate_running_time
from . import style
from .utils import (
    LinePlotArgs,
    _canvas,
    _create_plot_args,
    _line_legend,
    _lines,
    _measures,
)

RUNNING_TIMES = {"ERT": "ERT", "median": "Median running time", "par_10": "PAR10"}


@upgrade_hints
@directed
def plot_single_function_fixed_target(
    data: pl.DataFrame,
    eval_var: str = "evaluations",
    fval_var: str = "raw_y",
    by: Sequence[str] = ("algorithm_name",),
    f_min: float | None = None,
    f_max: float | None = None,
    scale_f_log: bool = True,
    eval_max: int | None = None,
    maximization: bool | None = None,
    measures: Iterable[str] = ["ERT"],
    *,
    ax: matplotlib.axes._axes.Axes = None,
    file_name: str | None = None,
    plot_args: dict | LinePlotArgs = None,
):
    """Create a fixed-target plot showing Expected Running Time (ERT) analysis for algorithm performance.

    Newer: the figure kind "ert" of ``iohinspector.figures`` draws the ERT of one function across dimensions at a target; the ERT over targets has no kind yet, for
    publication and the website: ``render(FigureSpec(panels=[Panel("ert")]), data)``.
    This function keeps its arguments and results.

    Visualizes how much computational budget (evaluations) algorithms need to reach specific target
    performance levels, allowing comparison of algorithm efficiency across different difficulty targets.

    Args:
        data (pl.DataFrame): Input dataframe containing optimization algorithm trajectory data.
        eval_var (str, optional): Which column contains the evaluation counts. Defaults to "evaluations".
        fval_var (str, optional): Which column contains the function/objective values. Defaults to "raw_y".
        by (Sequence[str], optional): The columns whose values tell the lines apart:
            runs columns or descriptors. Defaults to ["algorithm_name"].
        f_min (float, optional): Minimum function value bound for target range. If None, uses data minimum. Defaults to None.
        f_max (float, optional): Maximum function value bound for target range. If None, uses data maximum. Defaults to None.
        scale_f_log (bool, optional): Whether function values should be log-scaled for target sampling. Defaults to True.
        eval_max (int, optional): The budget cap C of ``aggregate_running_time``: a
            target reached later counts as missed. Defaults to None (no cap).
        maximization (bool, optional): Whether the optimization problem is maximization. None
            (default): from the runs' ``maximization`` column, else False.
        measures (Iterable[str], optional): Running time measures to plot: columns of
            ``aggregate_running_time``, such as "ERT" (Expected Running Time),
            "mean", "median", "par_10" or "q50". Defaults to ["ERT"].
        ax (matplotlib.axes._axes.Axes, optional): Matplotlib axes to plot on. If None, creates new figure. Defaults to None.
        file_name (str, optional): Path to save the plot. If None, plot is not saved. Defaults to None.
        plot_args (dict | LinePlotArgs, optional): Plot styling arguments. Can include:

            - title (str): Plot title. Defaults to none.
            - xlabel (str): X-axis label. Defaults to "Target value (better →)".
            - ylabel (str): Y-axis label. Defaults to "ERT (evaluations)", after the
              measure ("Median running time (evaluations)", "PAR10 (evaluations)");
              "Running time (evaluations)" for several measures.
            - xscale (str): X-axis scale. Defaults to "log".
            - yscale (str): Y-axis scale ("log" or "linear"). Defaults to "log" if scale_f_log=True.
            - reverse_xaxis (bool): Whether to reverse x-axis, so that better targets lie to
              the right. Defaults to True for minimization, False for maximization.
            - line_colors (Sequence[str] | dict): Colors for the groups. Defaults to the
              house palette (Okabe-Ito); each group also has its own marker, and its own
              line style for one measure (several measures take a line style each).
            - figsize (Tuple[float, float]): Figure size. Defaults to (6.4, 4.0).
            - All other LinePlotArgs parameters (xlim, ylim, grid, legend, fontsize, etc.).

            With up to six groups each line is labelled at its right end; set
            ``legend=True`` for a legend box at ``legend_loc`` instead.

    Returns:
        tuple[matplotlib.axes.Axes, pl.DataFrame]: The matplotlib axes object and the
            processed (melted/filtered) dataframe used to create the plot.
    """
    # #lizard forgives  (the docstring documents every argument)

    dt_agg = aggregate_running_time(
        data,
        eval_var=eval_var,
        fval_var=fval_var,
        by=by,
        f_min=f_min,
        f_max=f_max,
        scale_f_log=scale_f_log,
        eval_max=eval_max,
        maximization=maximization,
    )
    dt_plot = _measures(dt_agg, fval_var, by, measures)

    plot_args = _create_plot_args(
        LinePlotArgs(
            xlabel="Target value (better \u2192)",
            ylabel=_running_time(measures),
            xscale="log",
            yscale="log" if scale_f_log else "linear",
            reverse_xaxis=not maximization,
        ),
        plot_args,
    )

    # pylint: disable-next=redefined-argument-from-local
    with _canvas(ax, plot_args, file_name) as ax:
        _line_legend(
            ax, plot_args, *_lines(ax, dt_plot, fval_var, "value", by, plot_args)
        )

    return ax, dt_plot


def _running_time(measures: Iterable[str]) -> str:
    """The y label: the measure in words, in evaluations."""
    names = list(dict.fromkeys(measures))
    if len(names) > 1:
        return "Running time (evaluations)"
    name = names[0]
    return f"{RUNNING_TIMES.get(name, style.measure(name).capitalize())} (evaluations)"
