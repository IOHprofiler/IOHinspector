import warnings
from collections.abc import Iterable
from dataclasses import dataclass

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.lines import Line2D

from iohinspector.metrics import get_attractor_network
from iohinspector.plots import style
from iohinspector.plots.utils import BasePlotArgs, _canvas, _create_plot_args

from ..direction import directed


@dataclass
class AttractorNetworkPlotArgs(BasePlotArgs):
    """``color_map``: colour the nodes by their function value in this colormap,
    with a colour bar (as before 0.4.0, then "viridis"); None draws them all in
    one colour, since the y axis shows the value. ``node_labels``: number the
    nodes (their row in ``nodes``)."""

    color_map: str | None = None
    node_labels: bool = False

    def as_dict(self):
        """Convert the attractor network plot arguments to a dictionary representation.

        Returns:
            Dict[str, Any]: Dictionary containing all attractor network plot configuration parameters including color map.
        """
        results = super().as_dict()
        results["color_map"] = self.color_map
        results["node_labels"] = self.node_labels
        return results


@directed
def plot_attractor_network(  # pylint: disable=R0913,R0914,R0917,W0102,R1710
    data: pl.DataFrame,
    coord_vars: Iterable[str] = ["x0", "x1"],
    fval_var: str = "raw_y",
    eval_var: str = "evaluations",
    maximization: bool | None = None,
    beta: int = 40,
    epsilon: float = 0.0001,
    *,
    ax: matplotlib.axes.Axes = None,
    file_name: str | None = None,
    plot_args: dict | AttractorNetworkPlotArgs = None,
):
    """Plot an attractor network visualization from optimization algorithm data.

    Creates a network graph where nodes represent attractors (stable points) in the search space
    and edges represent transitions between them. Each node sits at its function value (y)
    and a one-dimensional scaling of its position (x, whose units mean nothing), and its
    size shows how often the runs reached it (its hit count).

    Args:
        data (pl.DataFrame): Input dataframe containing optimization algorithm trajectory data.
        coord_vars (Iterable[str], optional): Which columns contain the decision variable coordinates.
            Defaults to ["x0", "x1"].
        fval_var (str, optional): Which column contains the fitness/objective values. Defaults to "raw_y".
        eval_var (str, optional): Which column contains the evaluation counts. Defaults to "evaluations".
        maximization (bool, optional): Whether the optimization problem is maximization. None
            (default): from the runs' ``maximization`` column, else False.
        beta (int, optional): Minimum stagnation length for attractor detection. Defaults to 40.
        epsilon (float, optional): Distance threshold below which positions are considered identical.
            Defaults to 0.0001.
        ax (matplotlib.axes.Axes, optional): Matplotlib axes to plot on. If None, creates new figure.
            Defaults to None.
        file_name (str, optional): Path to save the plot. If None, plot is not saved. Defaults to None.
        plot_args (dict | AttractorNetworkPlotArgs, optional): Plot styling arguments. Can include:

            - title (str): Plot title. Defaults to none.
            - xlabel (str): X-axis label. Defaults to "Decision vector (1-D MDS)".
            - ylabel (str): Y-axis label. Defaults to "Function value".
            - color_map (str): Colormap for node colors based on fitness, with a colour bar.
              Defaults to none: one colour (before 0.4.0: "viridis").
            - node_labels (bool): Number the nodes. Defaults to False (before 0.4.0: True).
            - figsize (Tuple[float, float]): Figure size. Defaults to (6.4, 4.0).
            - All other BasePlotArgs parameters (xlim, ylim, xscale, yscale, grid, legend, etc.).

    Returns:
        tuple[matplotlib.axes.Axes, pl.DataFrame, pl.DataFrame]: The matplotlib axes
            object and two dataframes with the nodes and edges of the attractor network.
    """
    # #lizard forgives  (the docstring documents every argument)
    try:
        import networkx as nx
    except ImportError:
        print("NetworkX is required to use this plot type")
        return
    from sklearn.manifold import MDS

    nodes, edges = get_attractor_network(
        data=data,
        coord_vars=coord_vars,
        fval_var=fval_var,
        eval_var=eval_var,
        maximization=maximization,
        beta=beta,
        epsilon=epsilon,
    )

    plot_args = _create_plot_args(
        AttractorNetworkPlotArgs(
            xlabel="Decision vector (1-D MDS)",
            ylabel=style.words(fval_var),
        ),
        plot_args,
    )

    network = nx.DiGraph()
    network.add_nodes_from(range(nodes.height))
    network.add_edges_from(
        (start, end)
        for start, end in edges.select("start", "end").iter_rows()
        if start != end
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        mds = MDS(n_components=1, random_state=0, n_init=4)
        x_positions = mds.fit_transform(list(nodes.select(coord_vars).to_numpy()))

    fitness_values = nodes["y"].to_list()
    pos = dict(enumerate(zip(x_positions.flatten(), fitness_values)))
    hitcounts = nodes["count"].to_numpy()
    if len(hitcounts) > 1 and np.std(hitcounts) > 0:  # area (pt^2) by hit count
        low, high = hitcounts.min(), hitcounts.max()
        node_sizes = list(30 + 270 * (hitcounts - low) / (high - low))
    else:
        node_sizes = [60] * len(hitcounts)

    # pylint: disable-next=redefined-argument-from-local
    with _canvas(ax, plot_args, file_name, grid="y") as ax:
        nx.draw_networkx_edges(
            network,
            pos=pos,
            node_size=node_sizes,
            edge_color="#9E9E9E",
            width=0.8,
            arrowsize=8,
            ax=ax,
        )
        nx.draw_networkx_nodes(
            network,
            pos=pos,
            node_size=node_sizes,
            node_color=_node_colors(ax, plot_args, fitness_values),
            edgecolors="white",
            linewidths=0.8,
            ax=ax,
        )
        if plot_args.node_labels:
            nx.draw_networkx_labels(network, pos=pos, font_size=style.SMALL, ax=ax)
        # networkx hides the frame and ticks: the y axis shows the function values,
        # the x axis's scaled units mean nothing
        ax.set_axis_on()
        ax.set_aspect("auto")
        ax.tick_params(left=True, labelleft=True, bottom=False, labelbottom=False)
        if not plot_args.legend:
            style.legend(ax, _size_handles(hitcounts, node_sizes), title="Hits")
    return ax, nodes, edges


def _node_colors(ax, plot_args, fitness_values):
    """One colour (palette slot 1), or the function value in ``color_map`` with
    a colour bar."""
    if plot_args.color_map is None:
        return style.PALETTE[0]
    if plot_args.yscale == "log":
        norm = matplotlib.colors.LogNorm(min(fitness_values), max(fitness_values))
    else:
        norm = plt.Normalize(min(fitness_values), max(fitness_values))
    cmap = plt.get_cmap(plot_args.color_map)
    mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    mappable.set_array(fitness_values)
    style.colorbar(ax, mappable, plot_args.ylabel or "Function value")
    return cmap(norm(fitness_values))[:, :3]


def _size_handles(hitcounts: np.ndarray, sizes) -> list:
    """Legend entries for the smallest, middle and largest hit count."""
    order = np.argsort(hitcounts, kind="stable")
    picks = dict.fromkeys(order[[0, len(order) // 2, -1]] if len(order) else [])
    entries = {}
    for i in picks:
        entries.setdefault(int(hitcounts[i]), sizes[i])
    return [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=float(np.sqrt(size)),
            color=style.PALETTE[0],
            markeredgecolor="white",
            label=f"{count:g}",
        )
        for count, size in sorted(entries.items())
    ]
