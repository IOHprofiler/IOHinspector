import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import MaxNLocator

from ..metrics import get_eaf_data, get_eaf_diff_data, get_eaf_pareto_data
from . import style
from .utils import HeatmapPlotArgs, _canvas, _create_plot_args

ATTAINING = "Fraction of runs attaining"


def plot_eaf_single_objective(  # pylint: disable=R0913,R0914,R0917
    data: pl.DataFrame,
    eval_var: str = "evaluations",
    fval_var: str = "raw_y",
    eval_min: int | None = None,
    eval_max: int | None = None,
    scale_eval_log: bool = True,
    n_quantiles: int = 100,
    *,
    ax: matplotlib.axes._axes.Axes = None,
    file_name: str | None = None,
    plot_args: dict | HeatmapPlotArgs = None,
):
    """Plot the Empirical Attainment Function (EAF) for single-objective optimization against budget.

    Newer: the figure kind "eaf" of ``iohinspector.figures`` draws the EAF, for
    publication and the website: ``render(FigureSpec(panels=[Panel("eaf")]), data)``.
    This function keeps its arguments and results.

    Creates a heatmap visualization showing the probability of attaining different function values
    at different evaluation budgets across multiple algorithm runs. Each band has the colour
    of the fraction of runs that attain it, k/n of n runs (white: none); the ink line is
    the median run's best-so-far value, which at least half of the runs attain.

    Args:
        data (pl.DataFrame): Input dataframe containing optimization algorithm trajectory data.
        eval_var (str, optional): Which column contains the evaluation counts. Defaults to "evaluations".
        fval_var (str, optional): Which column contains the function values. Defaults to "raw_y".
        eval_min (int, optional): Minimum evaluation bound for the plot. If None, uses data minimum. Defaults to None.
        eval_max (int, optional): Maximum evaluation bound for the plot. If None, uses data maximum. Defaults to None.
        scale_eval_log (bool, optional): Whether the evaluations should be log-scaled. Defaults to True.
        n_quantiles (int, optional): Number of discrete probability levels in the EAF heatmap. Defaults to 100.
        ax (matplotlib.axes._axes.Axes, optional): Matplotlib axes to plot on. If None, creates new figure. Defaults to None.
        file_name (Optional[str], optional): Path to save the plot. If None, plot is not saved. Defaults to None.
        plot_args (dict | HeatmapPlotArgs, optional): Plot styling arguments. Can include:

            - title (str): Plot title. Defaults to none.
            - xlabel (str): X-axis label. Defaults to "Function evaluations".
            - ylabel (str): Y-axis label. Defaults to "Best-so-far value".
            - xscale (str): X-axis scale ("log" or "linear"). Defaults to "log" if scale_eval_log=True.
            - yscale (str): Y-axis scale. Defaults to "log" (linear if no value is positive).
            - xlim (Tuple[float, float]): X-axis limits. Defaults to (eval_min, eval_max).
            - ylim (Tuple[float, float]): Y-axis limits. Defaults to the data: half the
              smallest positive value up to the largest (before 0.4.0: (1e-8, 1e2)).
            - heatmap_palette (str): Colormap name. Defaults to the house scale, one hue
              (before 0.4.0: "viridis_r").
            - figsize (Tuple[float, float]): Figure size. Defaults to (6.4, 4.0).
            - All other HeatmapPlotArgs parameters.

    Returns:
        tuple[matplotlib.axes.Axes, pl.DataFrame]: The matplotlib axes object and the
            processed dataframe used to create the plot.
    """
    # #lizard forgives  (the docstring documents every argument)
    df = get_eaf_data(
        data,
        eval_var=eval_var,
        eval_min=eval_min,
        eval_max=eval_max,
        scale_eval_log=scale_eval_log,
    )
    eval_min = df[eval_var].min()
    eval_max = df[eval_var].max()
    ylim, yscale = _value_range(df[fval_var])

    plot_args = _create_plot_args(
        HeatmapPlotArgs(
            xlabel=style.words(eval_var),
            ylabel="Best-so-far value",
            xscale="log" if scale_eval_log else "linear",
            yscale=yscale,
            xlim=(eval_min, eval_max),
            ylim=ylim,
        ),
        plot_args,
    )
    n_runs = int(df.group_by(eval_var).len()["len"].max())
    background = plot_args.background_color if plot_args.use_background_color else None
    cmap, norm = style.levels(n_runs, plot_args.heatmap_palette, background)

    # pylint: disable-next=redefined-argument-from-local
    with _canvas(ax, plot_args, file_name, grid=None) as ax:
        if plot_args.ylim == ylim:  # the default, widened to what shared axes show
            plot_args.ylim = _shared_limits(ax, ylim)
        f_min, f_max = plot_args.ylim
        top = f_max * 10 if plot_args.yscale == "log" else 2 * f_max - f_min
        if not plot_args.use_background_color:
            ax.add_patch(
                Rectangle(
                    (eval_min, f_min),
                    eval_max - eval_min,
                    f_max - f_min,
                    facecolor=cmap(norm(0)),
                    zorder=0,
                )
            )
        curves, half = _quantile_curves(df, eval_var, fval_var, n_quantiles, n_runs)
        evals = curves[eval_var].to_numpy()
        for level, values in _bands(curves, n_quantiles, n_runs):
            poly = np.column_stack([evals, values])
            # attained up to the top, and beyond it: every value above the worst
            poly = np.append(poly, np.array([[max(poly[:, 0]), top]]), axis=0)
            poly = np.append(poly, np.array([[min(poly[:, 0]), top]]), axis=0)
            poly2 = np.repeat(poly, 2, axis=0)
            poly2[2::2, 1] = poly[:, 1][:-1]
            ax.add_patch(Polygon(poly2, facecolor=cmap(norm(level)), edgecolor="none"))
        ax.step(
            evals,
            half,
            where="post",
            color=style.INK,
            linewidth=1.0,
            label="Median run",
        )
        cbar = style.colorbar(ax, ScalarMappable(norm, cmap), ATTAINING)
        style.level_ticks(cbar, n_runs)
        if not plot_args.legend:
            ax.legend(loc="lower left")

    return ax, df


def _shared_limits(ax, ylim: tuple[float, float]) -> tuple[float, float]:
    """``ylim``, widened to the limits that ``ax`` already shows if it shares its
    y axis with other axes that set them (an EAF per panel, ``sharey=True``)."""
    if len(ax.get_shared_y_axes().get_siblings(ax)) > 1 and not ax.get_autoscaley_on():
        low, high = ax.get_ylim()
        return min(low, ylim[0]), max(high, ylim[1])
    return ylim


def _value_range(values: pl.Series) -> tuple[tuple[float, float], str]:
    """The default y limits and scale of the single-objective EAF: half the
    smallest positive value up to the largest, on a log scale; the whole range on
    a linear scale if no value is positive."""
    finite = values.filter(values.is_finite())
    positive = finite.filter(finite > 0)
    if positive.len():
        return (positive.min() / 2, finite.max()), "log"
    return (finite.min(), finite.max()), "linear"


def _quantile_curves(
    df: pl.DataFrame, eval_var: str, fval_var: str, n_quantiles: int, n_runs: int
) -> tuple[pl.DataFrame, np.ndarray]:
    """The ``n_quantiles`` quantile curves over the runs per evaluation (column
    ``_q{i}``) and the median run's curve (the ``ceil(n/2)``-th best)."""
    quantiles = np.arange(0, 1 + 1 / ((n_quantiles - 1) * 2), 1 / (n_quantiles - 1))
    half = (np.ceil(n_runs / 2) - 1) / max(n_runs - 1, 1)
    # a run with no value yet (null, AL-5) has attained nothing: the worst value
    worst = pl.col(fval_var).fill_null(np.inf)
    curves = df.group_by(eval_var).agg(
        *(
            worst.quantile(q, "nearest").alias(f"_q{i}")
            for i, q in enumerate(quantiles)
        ),
        worst.quantile(half, "nearest").alias("_half"),
    )  # all quantiles in one pass over the data
    curves = curves.sort(eval_var)
    return curves, curves["_half"].to_numpy()


def _bands(curves: pl.DataFrame, n_quantiles: int, n_runs: int):
    """Each distinct quantile curve with the fraction of runs that attain the
    region above it: the q-quantile ("nearest") is the value of the run of rank
    floor(q (n - 1) + 1/2), so at least that rank plus one of the n runs."""
    quantiles = np.arange(0, 1 + 1 / ((n_quantiles - 1) * 2), 1 / (n_quantiles - 1))
    seen = set()
    for i, q in enumerate(quantiles):
        rank = int(np.floor(q * (n_runs - 1) + 0.5))
        if rank in seen:  # the same curve as a lower quantile's
            continue
        seen.add(rank)
        yield (rank + 1) / n_runs, curves[f"_q{i}"].to_numpy()


def plot_eaf_pareto(  # pylint: disable=R0913,R0914
    data: pl.DataFrame,
    obj1_var: str,
    obj2_var: str,
    *,
    ax: matplotlib.axes._axes.Axes = None,
    file_name: str | None = None,
    plot_args: dict | HeatmapPlotArgs = None,
):
    """Plot the Empirical Attainment Function (EAF) for multi-objective optimization with two objectives.

    Creates a heatmap visualization showing the probability of attaining different combinations
    of objective values across multiple algorithm runs in the Pareto front space. Each region
    has the colour of the fraction of runs that attain it, k/n of n runs (the runs of
    ``run_id``); white is attained by none.

    Args:
        data (pl.DataFrame): Input dataframe containing multi-objective optimization trajectory data.
        obj1_var (str): Which column contains the first objective values.
        obj2_var (str): Which column contains the second objective values.
        ax (matplotlib.axes._axes.Axes, optional): Matplotlib axes to plot on. If None, creates new figure. Defaults to None.
        file_name (Optional[str], optional): Path to save the plot. If None, plot is not saved. Defaults to None.
        plot_args (dict | HeatmapPlotArgs, optional): Plot styling arguments. Can include:

            - title (str): Plot title. Defaults to none.
            - xlabel (str): X-axis label. Defaults to "Objective 1" (for raw_y, obj1).
            - ylabel (str): Y-axis label. Defaults to "Objective 2" (for F2, obj2).
            - xlim (Tuple[float, float]): X-axis limits. Defaults to data range.
            - ylim (Tuple[float, float]): Y-axis limits. Defaults to data range.
            - heatmap_palette (str): Colormap name. Defaults to the house scale, one hue
              (before 0.4.0: "viridis_r").
            - use_background_color (bool): Whether to use background color. Defaults to True.
            - background_color (str): Background color. Defaults to "white".
            - figsize (Tuple[float, float]): Figure size. Defaults to (6.4, 4.0).
            - All other HeatmapPlotArgs parameters.

    Returns:
        tuple[matplotlib.axes.Axes, pl.DataFrame]: The matplotlib axes object and the
            EAF dataframe used to create the plot.
    """
    # #lizard forgives  (the docstring documents every argument)

    eaf_data_df = get_eaf_pareto_data(data, obj1_var, obj2_var)

    x_max = eaf_data_df[obj1_var].max()
    x_min = eaf_data_df[obj1_var].min()
    y_max = eaf_data_df[obj2_var].max()
    y_min = eaf_data_df[obj2_var].min()

    min_eaf = eaf_data_df["eaf"].min()
    n_runs = (
        data["run_id"].n_unique() if "run_id" in data.columns else round(1 / min_eaf)
    )

    plot_args = _create_plot_args(
        HeatmapPlotArgs(
            xlabel=style.objective(obj1_var, 1),
            ylabel=style.objective(obj2_var, 2),
            xlim=(x_min, x_max),
            ylim=(y_min, y_max),
        ),
        plot_args,
    )

    x_min, x_max = plot_args.xlim
    y_min, y_max = plot_args.ylim
    background = plot_args.background_color if plot_args.use_background_color else None
    cmap, norm = style.levels(n_runs, plot_args.heatmap_palette, background)

    # pylint: disable-next=redefined-argument-from-local
    with _canvas(ax, plot_args, file_name, grid=None) as ax:
        eaf_data_df = eaf_data_df.sort(obj1_var, maintain_order=True)

        unique_eafs = eaf_data_df["eaf"].unique().sort()  # nested: the lowest first
        colors = [cmap(norm(v)) for v in unique_eafs]

        ax.add_patch(
            Rectangle(
                (x_min, y_min),
                x_max - x_min,
                y_max - y_min,
                facecolor=(
                    plot_args.background_color
                    if plot_args.use_background_color
                    else cmap(norm(0))
                ),
                zorder=0,
            )
        )

        for i, color in zip(unique_eafs, colors):
            poly = eaf_data_df.filter(pl.col("eaf") == i).select(obj1_var, obj2_var)
            poly = poly.to_numpy()
            poly = np.append(poly, np.array([[x_max, y_max]]), axis=0)
            poly = np.append(poly, np.array([[min(poly[:, 0]), y_max]]), axis=0)
            poly2 = np.repeat(poly, 2, axis=0)
            poly2[2::2, 1] = poly[:, 1][:-1]
            ax.add_patch(Polygon(poly2, facecolor=color, edgecolor="none"))

        cbar = style.colorbar(ax, ScalarMappable(norm, cmap), ATTAINING)
        style.level_ticks(cbar, n_runs)
        ax.set_facecolor("white")

    return ax, eaf_data_df


def plot_eaf_diffs(  # pylint: disable=R0913,R0914
    data1: pl.DataFrame,
    data2: pl.DataFrame,
    obj1_var: str,
    obj2_var: str,
    *,
    ax: matplotlib.axes._axes.Axes = None,
    file_name: str | None = None,
    plot_args: dict | HeatmapPlotArgs = None,
):
    """Plot the Empirical Attainment Function (EAF) differences between two algorithms.

    Newer: the figure kind "eaf_difference" of ``iohinspector.figures`` draws the EAF difference of two groups, for
    publication and the website: ``render(FigureSpec(panels=[Panel("eaf_difference")]), data)``.
    This function keeps its arguments and results.

    Creates a heatmap visualization showing the statistical differences in attainment probabilities
    between two algorithms in the objective space, highlighting regions where one algorithm
    performs better than the other. The colour scale is centred on 0 with symmetric limits:
    blue where the first attains a region in more runs, vermillion where the second does,
    white where they attain it equally often. Regions unbounded above or to the right are
    drawn up to the axes' limits.

    Args:
        data1 (pl.DataFrame): Input dataframe containing trajectory data for the first algorithm.
        data2 (pl.DataFrame): Input dataframe containing trajectory data for the second algorithm.
        obj1_var (str): Which column contains the first objective values.
        obj2_var (str): Which column contains the second objective values.
        ax (matplotlib.axes._axes.Axes, optional): Matplotlib axes to plot on. If None, creates new figure. Defaults to None.
        file_name (Optional[str], optional): Path to save the plot. If None, plot is not saved. Defaults to None.
        plot_args (dict | HeatmapPlotArgs, optional): Plot styling arguments. Can include:

            - title (str): Plot title. Defaults to none.
            - xlabel (str): X-axis label. Defaults to "Objective 1" (for raw_y, obj1).
            - ylabel (str): Y-axis label. Defaults to "Objective 2" (for F2, obj2).
            - xlim (Tuple[float, float]): X-axis limits. Defaults to the range of the
              bounded regions.
            - ylim (Tuple[float, float]): Y-axis limits. Defaults to the range of the
              bounded regions.
            - heatmap_palette (str): Colormap name. Defaults to the house diverging scale,
              vermillion to blue (before 0.4.0: "viridis").
            - figsize (Tuple[float, float]): Figure size. Defaults to (6.4, 4.0).
            - All other HeatmapPlotArgs parameters.

    Returns:
        tuple[matplotlib.axes.Axes, pl.DataFrame]: The matplotlib axes object and the
            EAF differences dataframe used to create the plot.

    Note:
        The plot shows regions where data1 performs better (positive differences) and regions
        where data2 performs better (negative differences) in different colors.
    """
    # #lizard forgives  (the docstring documents every argument)
    # TODO: add an approximation version to speed up plotting
    eaf_diff_rect_data = get_eaf_diff_data(
        data1,
        data2,
        obj1_var,
        obj2_var,
    )

    cols = ["x_min", "x_max", "y_min", "y_max"]

    eaf_diff_rect_data = eaf_diff_rect_data.with_columns(
        pl.col(cols).cast(pl.Float64).replace([np.inf, -np.inf], np.nan)
    )

    bounded = eaf_diff_rect_data.filter(
        pl.all_horizontal(pl.col(cols).is_not_nan())
    )  # regions without an infinite side
    x_min = bounded["x_min"].min()
    x_max = bounded["x_max"].max()
    y_min = bounded["y_min"].min()
    y_max = bounded["y_max"].max()

    plot_args = _create_plot_args(
        HeatmapPlotArgs(
            xlabel=style.objective(obj1_var, 1),
            ylabel=style.objective(obj2_var, 2),
            xlim=(x_min, x_max),
            ylim=(y_min, y_max),
        ),
        plot_args,
    )
    cmap, norm = style.difference(eaf_diff_rect_data["eaf_diff"].to_numpy())
    if plot_args.heatmap_palette is not None:
        cmap = plt.get_cmap(plot_args.heatmap_palette)

    # pylint: disable-next=redefined-argument-from-local
    with _canvas(ax, plot_args, file_name, grid=None) as ax:
        cells = _cells(eaf_diff_rect_data, plot_args.xlim, plot_args.ylim)
        cells.set(cmap=cmap, norm=norm)
        ax.add_collection(cells)
        cbar = style.colorbar(ax, cells, "EAF difference in runs", shrink=0.8)
        cbar.ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        style.end_notes(cbar, "first attains more", "second attains more")

    return ax, eaf_diff_rect_data


def _cells(rects: pl.DataFrame, xlim, ylim) -> PatchCollection:
    """The regions where the two EAFs differ as one collection coloured by
    ``eaf_diff`` (the colour bar's mapping); an infinite side (NaN) is drawn at
    the limit ``xlim`` or ``ylim``."""
    rects = rects.filter(pl.col("eaf_diff") != 0).with_columns(
        pl.col("x_min").fill_nan(xlim[0]),
        pl.col("x_max").fill_nan(xlim[1]),
        pl.col("y_min").fill_nan(ylim[0]),
        pl.col("y_max").fill_nan(ylim[1]),
    )
    patches = [
        Rectangle((x0, y0), x1 - x0, y1 - y0)
        for x0, y0, x1, y1 in rects.select(
            "x_min", "y_min", "x_max", "y_max"
        ).iter_rows()
    ]
    cells = PatchCollection(patches, edgecolor="face", linewidth=0.25)
    cells.set_array(rects["eaf_diff"].to_numpy())
    return cells
