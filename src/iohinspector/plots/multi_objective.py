from collections.abc import Iterable, Sequence

import matplotlib
import polars as pl
import seaborn as sbs

from .._upgrade import upgrade_hints
from ..metrics.multi_objective import (
    get_indicator_over_time_data,
    get_pareto_front_2d,
)
from . import style
from .utils import (
    LinePlotArgs,
    ScatterPlotArgs,
    _canvas,
    _create_plot_args,
    _labels,
    _line_legend,
)


@upgrade_hints
def plot_paretofronts_2d(
    data: pl.DataFrame,
    obj1_var: str = "raw_y",
    obj2_var: str = "F2",
    by: Sequence[str] = ("algorithm_name",),
    *,
    ax: matplotlib.axes._axes.Axes = None,
    file_name: str | None = None,
    plot_args: dict | ScatterPlotArgs = None,
):
    """Visualize 2D Pareto fronts for multi-objective optimization algorithms.

    Creates a scatter plot showing the non-dominated solutions (Pareto fronts) achieved by
    different algorithms in a two-objective space, allowing visual comparison of algorithm
    performance and trade-off quality. Each group has its own colour and marker, and a
    thin step line joins the points of each run's front (``run_id``), as for
    minimisation.

    Args:
        data (pl.DataFrame): Input dataframe containing multi-objective optimization trajectory data.
        obj1_var (str, optional): Which column contains the first objective values. Defaults to "raw_y".
        obj2_var (str, optional): Which column contains the second objective values. Defaults to "F2".
        by (Sequence[str], optional): The columns whose values tell the groups apart:
            runs columns or descriptors. Defaults to ["algorithm_name"].
        ax (matplotlib.axes._axes.Axes, optional): Matplotlib axes to plot on. If None, creates new figure. Defaults to None.
        file_name (str, optional): Path to save the plot. If None, plot is not saved. Defaults to None.
        plot_args (dict | ScatterPlotArgs, optional): Plot styling arguments. Can include:

            - title (str): Plot title. Defaults to none.
            - xlabel (str): X-axis label. Defaults to "Objective 1" (for raw_y, obj1).
            - ylabel (str): Y-axis label. Defaults to "Objective 2" (for F2, obj2).
            - point_colors (Sequence[str] | dict): Colors for the groups. Defaults to the
              house palette (Okabe-Ito).
            - figsize (Tuple[float, float]): Figure size. Defaults to (6.4, 4.0).
            - All other ScatterPlotArgs parameters (xlim, ylim, xscale, yscale, grid, legend, fontsize, etc.).

    Returns:
        tuple[matplotlib.axes.Axes, pl.DataFrame]: The matplotlib axes object and the
            Pareto front dataframe used to create the plot.
    """
    # #lizard forgives  (the docstring documents every argument)
    df = get_pareto_front_2d(data, obj1_var=obj1_var, obj2_var=obj2_var)

    plot_args = _create_plot_args(
        ScatterPlotArgs(
            xlabel=style.objective(obj1_var, 1),
            ylabel=style.objective(obj2_var, 2),
        ),
        plot_args,
    )

    # pylint: disable-next=redefined-argument-from-local
    with _canvas(ax, plot_args, file_name) as ax:
        looks = _fronts(ax, df, obj1_var, obj2_var, by, plot_args.point_colors)
        handles = [
            style.handle(look, group, linestyle="none") for group, look in looks.items()
        ]
        _box_legend(ax, plot_args, handles)

    return ax, df


def _fronts(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    ax, df: pl.DataFrame, x: str, y: str, by, colors
) -> dict:
    """The points of each group of ``by``, each run's front joined by a thin step
    line; returns the groups' looks."""
    frame = df.with_columns(_labels(df, by).alias("_group"))
    looks = style.group_styles(frame["_group"].unique(), colors)
    for group, look in looks.items():
        rows = frame.filter(pl.col("_group") == group)
        runs = rows.partition_by("run_id") if "run_id" in rows.columns else [rows]
        for run in runs:
            run = run.sort(x)
            ax.plot(
                run[x].to_numpy(),
                run[y].to_numpy(),
                drawstyle="steps-post",
                color=look["color"],
                linewidth=0.6,
                alpha=0.6,
                label="_nolegend_",
            )
        ax.scatter(
            rows[x].to_numpy(),
            rows[y].to_numpy(),
            s=25,
            marker=look["marker"],
            color=look["color"],
            edgecolors="white",
            linewidths=0.6,
            label=group,
            zorder=3,
        )
    return looks


def _box_legend(ax, plot_args, handles) -> None:
    """The groups' legend: right of the axes in the house style; matplotlib's
    own without it; at ``legend_loc`` if ``plot_args.legend`` asks."""
    if plot_args.legend:
        return
    if plot_args.house_style:
        style.legend(ax, handles)
    else:
        ax.legend()


@upgrade_hints
def plot_indicator_over_time(
    data: pl.DataFrame,
    obj_vars: Iterable[str] = ["raw_y", "F2"],
    indicator: object = None,
    by: Sequence[str] = ("algorithm_name",),
    eval_min: int = 1,
    eval_max: int = 50_000,
    scale_eval_log: bool = True,
    eval_steps: int = 50,
    *,
    ax: matplotlib.axes._axes.Axes = None,
    file_name: str | None = None,
    plot_args: dict | LinePlotArgs = None,
):
    """Plot the anytime performance of multi-objective quality indicators over evaluation budgets.

    Creates line plots showing how quality indicators (like hypervolume, IGD, etc.) evolve
    over the course of algorithm runs, enabling comparison of convergence behavior and
    solution quality improvement across different algorithms. Each line is the mean over
    the runs of a group, and its band seaborn's 95% confidence interval of that mean
    (bootstrapped, seed 0).

    Args:
        data (pl.DataFrame): Input dataframe containing multi-objective optimization trajectory data.
        obj_vars (Iterable[str], optional): Which columns contain the objective values for indicator calculation.
            Defaults to ["raw_y", "F2"].
        indicator (object, optional): Quality indicator object from iohinspector.indicators module. Defaults to None.
        by (Sequence[str], optional): The columns whose values tell the groups apart:
            runs columns or descriptors. Defaults to ["algorithm_name"].
        eval_min (int, optional): Minimum evaluation bound for the time axis. Defaults to 1.
        eval_max (int, optional): Maximum evaluation bound for the time axis. Defaults to 50_000.
        scale_eval_log (bool, optional): Whether the evaluation axis should be log-scaled. Defaults to True.
        eval_steps (int, optional): Number of evaluation points to sample between eval_min and eval_max. Defaults to 50.
        ax (matplotlib.axes._axes.Axes, optional): Matplotlib axes to plot on. If None, creates new figure. Defaults to None.
        file_name (Optional[str], optional): Path to save the plot. If None, plot is not saved. Defaults to None.
        plot_args (dict | LinePlotArgs, optional): Plot styling arguments. Can include:

            - title (str): Plot title. Defaults to none.
            - xlabel (str): X-axis label. Defaults to "Function evaluations".
            - ylabel (str): Y-axis label. Defaults to the indicator's name as published
              ("Hypervolume", "IGD+").
            - xscale (str): X-axis scale ("log" or "linear"). Defaults to "log" if scale_eval_log=True.
            - line_colors (Sequence[str] | dict): Colors for the groups. Defaults to the
              house palette (Okabe-Ito); each group also has its own line style and marker.
            - figsize (Tuple[float, float]): Figure size. Defaults to (6.4, 4.0).
            - All other LinePlotArgs parameters (xlim, ylim, yscale, grid, legend, fontsize, etc.).

            With up to six groups each line is labelled at its right end; set
            ``legend=True`` for a legend box at ``legend_loc`` instead.

    Returns:
        tuple[matplotlib.axes.Axes, pl.DataFrame]: The matplotlib axes object and the
            indicator performance dataframe used to create the plot.
    """
    # #lizard forgives  (the docstring documents every argument)
    df = get_indicator_over_time_data(
        data,
        indicator=indicator,
        obj_vars=obj_vars,
        eval_min=eval_min,
        eval_max=eval_max,
        scale_eval_log=scale_eval_log,
        eval_steps=eval_steps,
    )

    plot_args = _create_plot_args(
        LinePlotArgs(
            xlabel=style.words("evaluations"),
            ylabel=style.words(indicator.var_name),
            xscale="log" if scale_eval_log else "linear",
        ),
        plot_args,
    )

    # pylint: disable-next=redefined-argument-from-local
    with _canvas(ax, plot_args, file_name) as ax:
        lines = _bands(ax, df, indicator.var_name, by, plot_args.line_colors)
        _line_legend(ax, plot_args, *lines)
    return ax, df


def _bands(ax, df: pl.DataFrame, y: str, by, colors):
    """The mean of ``y`` over the runs of each group of ``by`` against the
    evaluations, with seaborn's 95% confidence band under it; returns the looks,
    no measures and each group's line (``utils._lines``)."""
    labels = _labels(df, by).to_numpy()
    pdf = df.to_pandas()
    looks = style.group_styles(labels, colors)
    first = []
    for group, look in looks.items():
        sbs.lineplot(
            pdf[labels == group],
            x="evaluations",
            y=y,
            color=look["color"],
            linestyle=look["linestyle"],
            marker=look["marker"],
            markevery=look["markevery"],
            markeredgecolor="white",
            markeredgewidth=0.8,
            err_kws={"alpha": 0.15, "linewidth": 0},
            seed=0,
            legend=False,
            ax=ax,
        )
        line = ax.lines[-1]
        line.set_label(group)
        first.append((group, line))
    ax.set_xmargin(0)
    return looks, [], first
