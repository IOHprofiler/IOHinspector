from collections.abc import Iterable, Sequence

import matplotlib
import polars as pl
from matplotlib.ticker import MultipleLocator

from .._upgrade import upgrade_hints
from ..direction import directed
from ..metrics.ecdf import _ecdf_on_grid  # get_data_ecdf without its warning
from . import style
from .utils import LinePlotArgs, _canvas, _create_plot_args, _line_legend, _lines


@upgrade_hints
@directed
def plot_ecdf(
    data: pl.DataFrame,
    fval_var: str = "raw_y",
    eval_var: str = "evaluations",
    by: Sequence[str] = ("algorithm_name",),
    maximization: bool | None = None,
    f_min: int | None = None,
    f_max: int | None = None,
    scale_f_log: bool = True,
    eval_values: Iterable[int] | None = None,
    eval_min: int | None = None,
    eval_max: int | None = None,
    scale_eval_log: bool = True,
    *,
    ax: matplotlib.axes._axes.Axes = None,
    file_name: str | None = None,
    plot_args: dict | LinePlotArgs = None,
):
    """Plot Empirical Cumulative Distribution Function (ECDF) based on Empirical Attainment Functions.

    Newer: the figure kind "ecdf" of ``iohinspector.figures`` draws the same ECDF, for
    publication and the website: ``render(FigureSpec(panels=[Panel("ecdf")]), data)``.
    This function keeps its arguments and results.

    Creates line plots showing the cumulative probability of achieving different performance levels
    at various evaluation budgets, allowing comparison between algorithms or configurations.

    Args:
        data (pl.DataFrame): Input dataframe containing optimization algorithm trajectory data.
        fval_var (str, optional): Which column contains the function/performance values. Defaults to "raw_y".
        eval_var (str, optional): Which column contains the evaluation counts. Defaults to "evaluations".
        by (Sequence[str], optional): The columns whose values tell the lines apart:
            runs columns or descriptors. Defaults to ["algorithm_name"].
        maximization (bool, optional): Whether the optimization problem is maximization. None
            (default): from the runs' ``maximization`` column, else False.
        f_min (int, optional): Minimum function value bound. If None, uses data minimum. Defaults to None.
        f_max (int, optional): Maximum function value bound. If None, uses data maximum. Defaults to None.
        scale_f_log (bool, optional): Whether function values should be log-scaled before
            normalization (how the targets are spread; the fraction axis stays linear).
            Defaults to True.
        eval_values (Iterable[int], optional): Specific evaluation points to plot. If None, uses eval_min/eval_max
            with scale_eval_log to sample points. Defaults to None.
        eval_min (int, optional): Minimum evaluation bound. If None, uses data minimum. Defaults to None.
        eval_max (int, optional): Maximum evaluation bound. If None, uses data maximum. Defaults to None.
        scale_eval_log (bool, optional): Whether the evaluation axis should be log-scaled. Defaults to True.
        ax (matplotlib.axes._axes.Axes, optional): Matplotlib axes to plot on. If None, creates new figure. Defaults to None.
        file_name (Optional[str], optional): Path to save the plot. If None, plot is not saved. Defaults to None.
        plot_args (dict | LinePlotArgs, optional): Plot styling arguments. Can include:

            - title (str): Plot title. Defaults to none.
            - xlabel (str): X-axis label. Defaults to "Function evaluations".
            - ylabel (str): Y-axis label. Defaults to "Fraction of (run, target) pairs reached".
            - xscale (str): X-axis scale ("log" or "linear"). Defaults to "log" if scale_eval_log=True.
            - yscale (str): Y-axis scale. Defaults to "linear", from 0 to 1 (before 0.4.0:
              "log" if scale_f_log=True).
            - line_colors (Sequence[str] | dict): Colors for the groups. Defaults to the
              house palette (Okabe-Ito); each group also has its own line style and marker.
            - figsize (Tuple[float, float]): Figure size. Defaults to (6.4, 4.0).
            - All other LinePlotArgs parameters (xlim, ylim, grid, legend, fontsize, etc.).

            With up to six groups each line is labelled at its right end; set
            ``legend=True`` for a legend box at ``legend_loc`` instead.

    Returns:
        tuple[matplotlib.axes.Axes, pl.DataFrame]: The matplotlib axes object and the
            processed dataframe used to create the plot.
    """
    # #lizard forgives  (the docstring documents every argument)

    dt_plot = _ecdf_on_grid(
        data,
        fval_var=fval_var,
        eval_var=eval_var,
        by=by,
        maximization=maximization,
        f_min=f_min,
        f_max=f_max,
        scale_f_log=scale_f_log,
        eval_values=eval_values,
        eval_max=eval_max,
        eval_min=eval_min,
        scale_eval_log=scale_eval_log,
    )

    plot_args = _create_plot_args(
        LinePlotArgs(
            xlabel=style.words(eval_var),
            ylabel="Fraction of (run, target) pairs reached",
            xscale="log" if scale_eval_log else "linear",
            ylim=(0, 1),
        ),
        plot_args,
    )
    if plot_args.yscale == "log" and plot_args.ylim == (0, 1):
        plot_args.ylim = None  # a log scale asked for, as before 0.4.0

    # pylint: disable-next=redefined-argument-from-local
    with _canvas(ax, plot_args, file_name) as ax:
        lines = _lines(
            ax, dt_plot, eval_var, "eaf", by, plot_args, drawstyle="steps-post"
        )
        if ax.get_yscale() == "linear" and plot_args.yscale is None:
            ax.yaxis.set_major_locator(MultipleLocator(0.2))  # 0, 0.2, ..., 1
        _line_legend(ax, plot_args, *lines)

    return ax, dt_plot
