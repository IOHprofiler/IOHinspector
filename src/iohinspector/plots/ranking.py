import warnings
from collections.abc import Iterable, Sequence

import matplotlib
import matplotlib.pyplot as plt
import polars as pl
import seaborn as sbs

from .._upgrade import upgrade_hints
from ..metrics.ranking import (
    get_robustrank_changes,
    get_robustrank_over_time,
    get_tournament_ratings,
)
from .utils import BasePlotArgs, _canvas, _create_plot_args, _save_fig


@upgrade_hints
def plot_tournament_ranking(
    data,
    by: Sequence[str] = ("algorithm_name",),
    fid_vars: Iterable[str] = ["function_name"],
    fval_var: str = "raw_y",
    nrounds: int = 25,
    maximization: bool = False,
    *,
    ax: matplotlib.axes._axes.Axes = None,
    file_name: str | None = None,
    plot_args: dict | BasePlotArgs = None,
):
    """Plot Elo ratings from tournament-style algorithm competition across multiple problems.

    Newer: ``metrics.get_tournament_ranking`` plays a seeded Glicko-2 or Elo
    tournament (Definitions: Glicko-2). The figure kind "win_fractions" of
    ``iohinspector.figures`` draws pairwise win fractions (and ``"pairwise_tests"``
    the tests), not these ratings. This function stays as it is.

    Creates a point plot with error bars showing Elo ratings calculated from pairwise algorithm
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
        maximization (bool, optional): Whether the performance should be maximized. Defaults to False.
        ax (matplotlib.axes._axes.Axes, optional): Matplotlib axes to plot on. If None, creates new figure. Defaults to None.
        file_name (str, optional): Path to save the plot. If None, plot is not saved. Defaults to None.
        plot_args (dict | BasePlotArgs, optional): Plot styling arguments. Can include:

            - title (str): Plot title. Defaults to "Tournament Ranking".
            - xlabel (str): X-axis label. Defaults to "Algorithms".
            - ylabel (str): Y-axis label. Defaults to "ELO Rating".
            - figsize (Tuple[float, float]): Figure size. Defaults to (16, 9).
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
    pdf = dt_elo.to_pandas()

    plot_args = _create_plot_args(
        BasePlotArgs(
            title="Tournament Ranking",
            xlabel="Algorithms",
            ylabel="ELO Rating",
            grid=True,
        ),
        plot_args,
    )

    with _canvas(ax, plot_args, file_name) as ax:
        sbs.pointplot(data=pdf, x=by[0], y="Rating", linestyle="none", ax=ax)

        ax.errorbar(
            pdf[by[0]],
            pdf["Rating"],
            yerr=pdf["Deviation"],
            fmt="o",
            color="blue",
            alpha=0.6,
            capsize=5,
            elinewidth=1.5,
        )

    return ax, dt_elo


def plot_robustrank_over_time(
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
    methods to handle uncertainty in performance measurements.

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
    from robustranking.utils.plots import plot_ci_list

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

    plot_args = BasePlotArgs(
        figsize=(5 * len(evals), 5),
    )

    fig, axs = plt.subplots(1, len(evals), figsize=plot_args.figsize, sharey=True)

    for ax, runtime in zip(axs.ravel(), benchmark.objectives):
        plot_ci_list(comparison, objective=runtime, ax=ax)
        if runtime != evals[0]:
            ax.set_ylabel("")
        if runtime != evals[-1]:
            ax.get_legend().remove()
        ax.set_title(runtime)

    _save_fig(fig, file_name, plot_args)

    return axs, comparison, benchmark


def plot_robustrank_changes(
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
    ranking stability and performance trajectory changes.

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
    from robustranking.utils.plots import plot_line_ranks

    comparisons = get_robustrank_changes(
        data=data,
        obj_vars=obj_vars,
        evals=evals,
        indicator=indicator,
    )

    plot_args = BasePlotArgs(
        figsize=(max(5 * len(evals), 16), 5),
    )

    with _canvas(ax, plot_args, file_name) as ax:
        plot_line_ranks(comparisons, ax=ax)

    return ax, comparisons
