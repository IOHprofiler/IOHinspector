import warnings
from collections.abc import Iterable, Sequence

import matplotlib
import numpy as np
import polars as pl
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import MaxNLocator

from .._upgrade import upgrade_hints
from ..direction import directed
from ..metrics.ranking import (
    get_robustrank_changes,
    get_robustrank_over_time,
    get_tournament_ratings,
)
from . import style
from .utils import BasePlotArgs, _canvas, _create_plot_args, _figure, _save_fig


@upgrade_hints
@directed
def plot_tournament_ranking(
    data,
    by: Sequence[str] = ("algorithm_name",),
    fid_vars: Iterable[str] = ["function_name"],
    fval_var: str = "raw_y",
    nrounds: int = 25,
    maximization: bool | None = None,
    *,
    ax: matplotlib.axes._axes.Axes = None,
    file_name: str | None = None,
    plot_args: dict | BasePlotArgs = None,
):
    """Plot Elo ratings from tournament-style algorithm competition across multiple problems.

    Newer: ``metrics.get_tournament_ranking`` plays a seeded Glicko-2 or Elo
    tournament (Definitions: Glicko-2). The figure kind "win_fractions" of
    ``iohinspector.figures`` draws pairwise win fractions (and ``"pairwise_tests"``
    the tests), not these ratings. This function keeps its arguments and results.

    Creates a dot plot of the Elo ratings, sorted with the best on top, each with a line
    for its rating deviation (± one deviation), calculated from pairwise algorithm
    competitions. In each round, all algorithms compete against each other on every function,
    with performance samples determining winners and Elo rating updates. Each game draws one
    row of ``data`` at random for each player, from every row it has on the function: pass
    one row per run, such as each run's final value (the rows ``is_final`` of
    ``DataManager.load(monotonic=True)``), to compare final results. The draws take no
    seed, so the ratings change from call to call; more rounds make them steadier.

    Args:
        data (pl.DataFrame): Input dataframe containing algorithm performance trajectory data.
        by (Sequence[str], optional): Which columns contain the algorithm identifiers
            that will compete. Defaults to ["algorithm_name"]; the plot shows the first.
        fid_vars (Iterable[str], optional): Which columns contain the problem/function identifiers for competition.
            Defaults to ["function_name"].
        fval_var (str, optional): Which column contains the performance values. Defaults to "raw_y".
        nrounds (int, optional): Number of tournament rounds to simulate. Defaults to 25.
        maximization (bool, optional): Whether the performance should be maximized. None (default):
            from the runs' ``maximization`` column, else False.
        ax (matplotlib.axes._axes.Axes, optional): Matplotlib axes to plot on. If None, creates new figure. Defaults to None.
        file_name (str, optional): Path to save the plot. If None, plot is not saved. Defaults to None.
        plot_args (dict | BasePlotArgs, optional): Plot styling arguments. Can include:

            - title (str): Plot title. Defaults to none.
            - xlabel (str): X-axis label. Defaults to "Elo rating (± deviation)"; the
              ratings are on the x axis since 0.4.0, the names on the y axis.
            - ylabel (str): Y-axis label. Defaults to none.
            - figsize (Tuple[float, float]): Figure size. Defaults to 5 inches wide and
              1 + 0.35 inches per algorithm high (before 0.4.0: (16, 9)).
            - All other BasePlotArgs parameters (xlim, ylim, xscale, yscale, grid, legend, fontsize, etc.).

    Returns:
        tuple[matplotlib.axes.Axes, pl.DataFrame]: The matplotlib axes object and the
            Elo ratings dataframe used to create the plot.
    """
    # #lizard forgives  (the docstring documents every argument)
    # candlestick plot based on average and volatility
    with warnings.catch_warnings():  # the figures move to get_tournament_ranking (I20)
        warnings.simplefilter("ignore", DeprecationWarning)
        dt_elo = get_tournament_ratings(
            data, by, fid_vars, fval_var, nrounds, maximization
        )

    plot_args = _create_plot_args(
        BasePlotArgs(xlabel="Elo rating (\u00b1 deviation)"), plot_args
    )

    size = (5.0, 1.0 + 0.35 * dt_elo.height)
    # pylint: disable-next=redefined-argument-from-local
    with _canvas(ax, plot_args, file_name, grid="x", figsize=size) as ax:
        ranked = dt_elo.sort("Rating")  # the best on top
        y = np.arange(ranked.height)
        ax.errorbar(
            ranked["Rating"].to_numpy(),
            y,
            xerr=ranked["Deviation"].cast(pl.Float64).fill_null(np.nan).to_numpy(),
            fmt="none",
            ecolor=style.PALETTE[0],
            elinewidth=1.5,
            capsize=0,
        )
        ax.plot(
            ranked["Rating"].to_numpy(),
            y,
            linestyle="none",
            marker="o",
            markersize=6,
            color=style.PALETTE[0],
            markeredgecolor="white",
            markeredgewidth=0.8,
        )
        ax.set_yticks(y, labels=[str(v) for v in ranked[by[0]]])
        ax.set_ylim(-0.6, ranked.height - 0.4)

    return ax, dt_elo


def plot_robustrank_over_time(  # pylint: disable=too-many-locals
    data: pl.DataFrame,
    obj_vars: Iterable[str],
    evals: Iterable[int],
    indicator: object,
    *,
    file_name: str | None = None,
):
    """Plot robust ranking confidence intervals at distinct evaluation timesteps.

    Creates multiple subplots showing robust ranking analysis with confidence intervals
    for algorithm performance at different evaluation budgets, using statistical comparison
    methods to handle uncertainty in performance measurements. Each panel is one budget,
    with a row per algorithm: the median of the bootstrapped mean (dot) and its
    1 - alpha confidence interval (line), from ``comparison.get_confidence_intervals()``.
    The rows are in the same order in every panel, best on top at the last budget.

    Args:
        data (pl.DataFrame): Input dataframe containing algorithm performance trajectory data.
            Must contain data for a single function only.
        obj_vars (Iterable[str]): Which columns contain the objective values for ranking calculation.
        evals (Iterable[int]): Evaluation timesteps at which to compute and plot rankings.
        indicator (object): Quality indicator object from iohinspector.indicators module.
        file_name (Optional[str], optional): Path to save the plot. If None, plot is not saved. Defaults to None.

    Returns:
        tuple[np.ndarray, object, object]: The array of matplotlib axes, and the
            comparison and benchmark objects of the robust ranking
            (``get_robustrank_over_time``).

    Raises:
        ValueError: If data contains multiple functions (function_id has more than one unique value).
    """
    # #lizard forgives  (the docstring documents every argument)
    if data["function_id"].n_unique() > 1:
        raise ValueError(
            "Robust ranking over time plot can only be generated for a single function at a time."
        )

    comparison, benchmark = get_robustrank_over_time(
        data=data,
        obj_vars=obj_vars,
        evals=evals,
        indicator=indicator,
    )

    plot_args = BasePlotArgs()
    budgets = list(benchmark.objectives)
    intervals = comparison.get_confidence_intervals()
    order = _ci_order(comparison, intervals, budgets[-1])

    with style.house_style():
        size = (1.6 * len(budgets) + 1.2, 1.2 + 0.4 * len(order))
        fig = _figure(plot_args, size)
        axs = fig.subplots(1, len(evals), sharey=True)
        fig.get_layout_engine().set(wspace=0.05)  # room between the panels' ticks
        y = np.arange(len(order))[::-1]  # the first of order on top
        for ax, budget in zip(np.ravel(axs), budgets):
            rows = intervals.xs(budget, level=1).loc[order]
            ax.hlines(y, rows["lb"], rows["ub"], color=style.PALETTE[0], linewidth=3)
            ax.plot(rows["median"], y, "o", color=style.INK, markeredgecolor="white")
            ax.set_title(
                f"{budget:g} evaluations", fontsize=style.SIZE, fontfamily=style.FAMILY
            )
            ax.xaxis.set_major_locator(MaxNLocator(4))
            style.style_axes(ax, grid="x")
        first = np.ravel(axs)[0]  # the y axis is shared
        first.set_yticks(y, labels=[str(name) for name in order])
        first.set_ylim(-0.6, len(order) - 0.4)
        fig.supxlabel(style.words(indicator.var_name))
        fig.legend(
            handles=[
                Line2D([], [], color=style.INK, marker="o", linestyle="none"),
                Line2D([], [], color=style.PALETTE[0], linewidth=3),
            ],
            labels=["Median", f"{1 - comparison.alpha:.0%} confidence interval"],
            loc="outside upper center",
            ncols=2,
        )
        _save_fig(fig, file_name, plot_args)

    return axs, comparison, benchmark


def _ci_order(comparison, intervals, budget) -> list:
    """The algorithms by their median at ``budget``, the best first (as
    robustranking's ``plot_ci_list`` sorts a panel)."""
    minimise = comparison.minimise
    if isinstance(minimise, dict):
        minimise = minimise[budget]
    medians = intervals.xs(budget, level=1)["median"]
    return list(medians.sort_values(ascending=bool(minimise)).index)


def plot_robustrank_changes(  # pylint: disable=R0913,R0914
    data: pl.DataFrame,
    obj_vars: Iterable[str],
    evals: Iterable[int],
    indicator: object,
    *,
    ax: matplotlib.axes._axes.Axes = None,
    file_name: str | None = None,
):
    """Plot robust ranking changes over evaluation timesteps as connected line plots.

    Creates a line plot showing how algorithm rankings evolve over time, with lines
    connecting ranking positions across different evaluation budgets to visualize
    ranking stability and performance trajectory changes. The budgets are evenly spaced,
    rank 1 is on top, each algorithm keeps its colour, line style and marker, and its
    name is written at both ends. A grey bar joins the algorithms of a budget that
    robustranking puts in one group: not significantly different.

    Args:
        data (pl.DataFrame): Input dataframe containing algorithm performance trajectory data.
        obj_vars (Iterable[str]): Which columns contain the objective values for ranking calculation.
        evals (Iterable[int]): Evaluation timesteps at which to compute rankings and plot changes.
        indicator (object): Quality indicator object from iohinspector.indicators module.
        ax (matplotlib.axes._axes.Axes, optional): Matplotlib axes to plot on. If None, creates new figure. Defaults to None.
        file_name (Optional[str], optional): Path to save the plot. If None, plot is not saved. Defaults to None.

    Returns:
        tuple[matplotlib.axes.Axes, object]: The matplotlib axes object and the ranking
            comparisons data used to create the plot.
    """
    # #lizard forgives  (the docstring documents every argument)
    comparisons = get_robustrank_changes(
        data=data,
        obj_vars=obj_vars,
        evals=evals,
        indicator=indicator,
    )

    plot_args = BasePlotArgs(xlabel="Budget (evaluations)", ylabel="Rank")
    rankings = [comparison.get_ranking() for comparison in comparisons.values()]
    names = sorted({name for ranking in rankings for name in ranking.index}, key=str)
    size = (1.2 * len(rankings) + 2.4, 1.0 + 0.45 * len(names))

    # pylint: disable-next=redefined-argument-from-local
    with _canvas(ax, plot_args, file_name, grid=None, figsize=size) as ax:
        looks = style.group_styles(names)
        for name, look in looks.items():
            ranks = [_rank(ranking, name) for ranking in rankings]
            ax.plot(
                range(len(rankings)),
                ranks,
                color=look["color"],
                linestyle=look["linestyle"],
                marker=look["marker"],
                markersize=6,
                markeredgecolor="white",
                markeredgewidth=0.8,
                zorder=3,
            )
        if _ties(ax, rankings):
            ax.legend(
                handles=[
                    Patch(facecolor=style.TIE, label="Not significantly different")
                ],
                loc="lower left",
                bbox_to_anchor=(0, 1.0),
                borderaxespad=0.2,
            )
        ax.set_xticks(range(len(rankings)), labels=list(comparisons))
        ax.set_yticks(range(1, len(names) + 1))
        ax.set_ylim(len(names) + 0.5, 0.5)  # rank 1 on top
        _end_labels(ax, rankings)

    return ax, comparisons


def _rank(ranking, name) -> float:
    """The rank of ``name`` (1 for the first row of ``ranking``), NaN if absent."""
    index = list(ranking.index)
    return index.index(name) + 1 if name in index else np.nan


def _ties(ax, rankings) -> bool:
    """A grey rounded bar behind the ranks of each group of two or more
    algorithms (``group``) at each budget; whether there is one."""
    drawn = False
    for x, ranking in enumerate(rankings):
        if "group" not in ranking.columns:
            continue
        ranks = np.arange(1, len(ranking) + 1)
        for group in ranking["group"].unique():
            members = ranks[(ranking["group"] == group).to_numpy()]
            if len(members) < 2:
                continue
            low, high = members.min(), members.max()
            ax.add_patch(
                FancyBboxPatch(
                    (x - 0.1, low - 0.3),
                    0.2,
                    high - low + 0.6,
                    boxstyle="round,pad=0,rounding_size=0.1",
                    facecolor=style.TIE,
                    edgecolor="none",
                    zorder=1,
                )
            )
            drawn = True
    return drawn


def _end_labels(ax, rankings) -> None:  # pylint: disable=too-many-locals
    """Each algorithm's name left of its first rank and right of its last, with
    the x limits widened so that the names fit inside the axes."""
    last = len(rankings) - 1
    texts = {"left": [], "right": []}
    for side, x, ranking in (("left", 0, rankings[0]), ("right", last, rankings[-1])):
        for rank, name in enumerate(ranking.index, start=1):
            texts[side].append(
                ax.annotate(
                    str(name),
                    xy=(x, rank),
                    xytext=(-7 if side == "left" else 7, 0),
                    textcoords="offset points",
                    ha="right" if side == "left" else "left",
                    va="center",
                    fontsize=style.SMALL,
                )
            )
    figure = ax.get_figure()
    while getattr(figure, "figure", figure) is not figure:
        figure = figure.figure
    figure.draw_without_rendering()  # lay out, so the axes' width is known
    renderer = figure.canvas.get_renderer()
    gap = 10 * figure.dpi / 72  # the offset and a little air, in pixels
    left, right = (
        max(t.get_window_extent(renderer).width for t in texts[side]) + gap
        for side in ("left", "right")
    )
    width = ax.bbox.width
    span = max(last, 1) / max(1 - (left + right) / width, 0.2)  # data units
    ax.set_xlim(-left * span / width, last + right * span / width)
