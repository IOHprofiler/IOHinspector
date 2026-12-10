from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, fields
from typing import Any, TypeVar, Union

import matplotlib.pyplot as plt
import polars as pl

from ..metrics.utils import group_label
from . import style

T = TypeVar("T", bound="BasePlotArgs")


@dataclass
class BasePlotArgs:  # pylint: disable=too-many-instance-attributes
    """How a plot looks. A field left at None takes the house style's value
    (``iohinspector.plots.style``): its size, labels, grid and layout; any value
    given wins over it. ``house_style=False`` draws with matplotlib's settings
    of the moment instead, as the plots did before 0.4.0."""

    title: str | None = None
    xlabel: str | None = None
    ylabel: str | None = None

    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None

    xscale: str = None
    yscale: str = None

    figsize: tuple[float, float] | None = None
    dpi: int | None = None

    grid: bool | str | None = None
    legend: bool = False
    legend_loc: str = "best"
    legend_kwargs: dict[str, Any] = field(default_factory=dict)

    fontsize: int | str | None = None
    title_fontsize: int | str | None = None
    tick_params: dict[str, Any] = field(default_factory=dict)

    xticks: Sequence[float] | None = None
    yticks: Sequence[float] | None = None

    reverse_xaxis: bool = False
    reverse_yaxis: bool = False

    tight_layout: bool | None = None

    house_style: bool = True

    def __post_init__(self) -> None:
        for name in ("xlim", "ylim", "xticks", "yticks"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, tuple):
                setattr(self, name, tuple(value))

    def as_dict(self) -> dict[str, Any]:
        """Convert the plot arguments to a dictionary representation.

        Returns:
            Dict[str, Any]: Dictionary containing all plot configuration parameters.
        """
        return {
            "title": self.title,
            "xlabel": self.xlabel,
            "ylabel": self.ylabel,
            "xlim": self.xlim,
            "ylim": self.ylim,
            "xscale": self.xscale,
            "yscale": self.yscale,
            "figsize": self.figsize,
            "dpi": self.dpi,
            "grid": self.grid,
            "legend": self.legend,
            "legend_loc": self.legend_loc,
            "legend_kwargs": dict(self.legend_kwargs),
            "fontsize": self.fontsize,
            "title_fontsize": self.title_fontsize,
            "tick_params": dict(self.tick_params),
            "xticks": self.xticks,
            "yticks": self.yticks,
            "tight_layout": self.tight_layout,
            "house_style": self.house_style,
        }

    def apply(self, ax):
        """Apply stored plot properties to a matplotlib Axes object.

        Args:
            ax: matplotlib Axes instance to apply the properties to.

        Returns:
            ax: The modified matplotlib Axes object with properties applied.
        """
        self._apply_text(ax)
        self._apply_axes(ax)
        if isinstance(self.grid, bool):
            ax.grid(self.grid)
        elif isinstance(self.grid, str):
            ax.grid(True, which=self.grid)
        if self.legend:
            kwargs = {"loc": self.legend_loc, **(self.legend_kwargs or {})}
            try:
                ax.legend(**kwargs)
            except Exception:  # noqa: BLE001
                ax.legend()  # fallback: call without kwargs
        if self.tick_params:
            ax.tick_params(**self.tick_params)
        elif self.fontsize is not None:
            ax.tick_params(labelsize=self.fontsize)
        for axis in "xy":
            if getattr(self, f"reverse_{axis}axis"):
                getattr(ax, f"invert_{axis}axis")()
        return ax

    def _apply_text(self, ax) -> None:
        """The title and axis labels, in ``fontsize`` (the title in
        ``title_fontsize`` if given)."""
        size = {} if self.fontsize is None else {"fontsize": self.fontsize}
        if self.house_style:
            size["fontfamily"] = style.FONTS
        if self.title is not None:
            title = dict(size)
            if self.house_style:  # SemiBold: Inter alone, DejaVu Sans has no 600
                title["fontfamily"] = style.FAMILY
            if self.title_fontsize is not None:
                title["fontsize"] = self.title_fontsize
            ax.set_title(self.title, **title)
        for axis in "xy":
            label = getattr(self, f"{axis}label")
            if label is not None:
                getattr(ax, f"set_{axis}label")(label, **size)

    def _apply_axes(self, ax) -> None:
        """The ticks, limits and scales of x and y, in that order."""
        for axis in "xy":
            ticks = getattr(self, f"{axis}ticks")
            if ticks is not None:
                getattr(ax, f"set_{axis}ticks")(list(ticks))
        for axis in "xy":
            lim = getattr(self, f"{axis}lim")
            if lim is not None:
                getattr(ax, f"set_{axis}lim")(*lim)
        for axis in "xy":
            scale = getattr(self, f"{axis}scale")
            if scale:
                getattr(ax, f"set_{axis}scale")(scale)

    def override(self, other: Union["BasePlotArgs", dict[str, Any]] | None):
        """Update plot arguments in place with values from another source.

        Args:
            other (Optional[Union[BasePlotArgs, Dict[str, Any]]]): Plot arguments to override current values with.
                Can be either a BasePlotArgs instance or a dictionary. Values from `other` replace those
                of `self` when they are not None, dictionary fields (legend_kwargs, tick_params) too.

        Note:
            Works with inheritance - handles fields from both base and derived classes.
            For sequence-like fields (xlim, ylim, xticks, yticks) lists/tuples from `other` are converted to tuples.
        """
        if other is None:
            return

        is_dict = isinstance(other, dict)

        # Use self.__class__ to get fields from the actual class (including subclass fields)
        for f in fields(self.__class__):
            name = f.name
            v2 = other.get(name, None) if is_dict else getattr(other, name, None)

            if v2 is not None:
                setattr(self, name, v2)


@dataclass
class LinePlotArgs(BasePlotArgs):
    """``line_colors``: a colour per group in their sorted order, or a dict of
    group label to colour; the others take the palette's."""

    line_colors: Sequence[str] | Mapping[str, str] | None = None

    def as_dict(self):
        """Convert the line plot arguments to a dictionary representation.

        Returns:
            Dict[str, Any]: Dictionary containing all line plot configuration parameters including line colors.
        """
        results = super().as_dict()
        results["line_colors"] = self.line_colors
        return results


@dataclass
class HeatmapPlotArgs(BasePlotArgs):
    """``heatmap_palette``: any matplotlib colormap name; None takes the house
    scale (one hue, or vermillion to blue for a difference)."""

    heatmap_palette: str | None = None
    use_background_color: bool = True
    background_color: str = "white"

    def as_dict(self):
        """Convert the heatmap plot arguments to a dictionary representation.

        Returns:
            Dict[str, Any]: Dictionary containing all heatmap plot configuration parameters including palette settings.
        """
        results = super().as_dict()
        results["heatmap_palette"] = self.heatmap_palette
        return results


@dataclass
class ScatterPlotArgs(BasePlotArgs):
    """``point_colors``: as ``LinePlotArgs.line_colors``."""

    point_colors: Sequence[str] | Mapping[str, str] | None = None

    def as_dict(self):
        """Convert the scatter plot arguments to a dictionary representation.

        Returns:
            Dict[str, Any]: Dictionary containing all scatter plot configuration parameters including point colors.
        """
        results = super().as_dict()
        results["point_colors"] = self.point_colors
        return results


def _labels(frame: pl.DataFrame, by: Sequence[str]) -> pl.Series:
    """The label of each row's group of ``by`` (``group_label``: the values
    joined with ", ")."""
    return frame.select(group_label(list(by))).to_series()


def _measures(
    summary: pl.DataFrame, x: str, by: Sequence[str], measures: Iterable[str]
) -> pl.DataFrame:
    """The ``measures`` columns of ``summary`` in long form (``variable``,
    ``value``) per ``x`` and group of ``by``; an unknown measure fails."""
    unknown = sorted(set(measures) - set(summary.columns))
    if unknown:
        raise ValueError(
            f"unknown measures {unknown}; the summary has {summary.columns}"
        )
    return (
        summary.unpivot(index=[x, *by])
        .filter(pl.col("variable").is_in(list(measures)))
        .sort(by, maintain_order=True)
    )


def _lines(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    ax, frame: pl.DataFrame, x: str, y: str, by, plot_args, **kwargs
):
    """One line per group of ``by`` in its look (``style.group_styles``), and per
    measure (the column ``variable``, if ``frame`` has it) in a line style of its
    own. Returns the looks, the measures and each group's first line."""
    frame = frame.with_columns(_labels(frame, by).alias("_group"))
    looks = style.group_styles(frame["_group"].unique(), plot_args.line_colors)
    measures = (
        list(dict.fromkeys(frame["variable"])) if "variable" in frame.columns else []
    )
    first = []
    for group, look in looks.items():
        rows = frame.filter(pl.col("_group") == group)
        for j, name in enumerate(measures or [None]):
            line = rows if name is None else rows.filter(pl.col("variable") == name)
            line = line.sort(x)
            dashes = (
                style.LINESTYLES[j % len(style.LINESTYLES)]
                if len(measures) > 1
                else look["linestyle"]
            )
            (drawn,) = ax.plot(
                line[x].to_numpy(),
                line[y].to_numpy(),
                color=look["color"],
                linestyle=dashes,
                marker=look["marker"],
                markevery=look["markevery"],
                markeredgecolor="white",
                markeredgewidth=0.8,
                label=group if j == 0 else "_nolegend_",
                **kwargs,
            )
            if j == 0:
                first.append((group, drawn))
    ax.set_xmargin(0)
    return looks, measures, first


def _line_legend(ax, plot_args, looks: dict, measures, first) -> None:
    """The groups' names: at the lines' ends (up to ``style.DIRECT_LABELS``
    groups) or in a legend right of the axes; the measures' line styles in a
    second legend if there are several. ``plot_args.legend`` asks for a box
    legend at ``legend_loc`` instead (``BasePlotArgs.apply``)."""
    if len(measures) > 1:
        style.measure_legend(ax, measures)
    if plot_args.legend:
        return
    if not plot_args.house_style:
        ax.legend()
        return
    if len(looks) <= style.DIRECT_LABELS:
        style.label_lines(ax, first)
    else:
        style.legend(ax, [style.handle(look, group) for group, look in looks.items()])


def _save_fig(fig=None, file_name: str | None = None, plot_args: BasePlotArgs = None):
    """Save a matplotlib figure to file with optional plot arguments.

    Args:
        fig: matplotlib Figure object to save. Defaults to None.
        file_name (str, optional): Path where to save the figure. Defaults to None.
        plot_args (BasePlotArgs, optional): Plot arguments containing DPI and layout settings. Defaults to None.
    """
    if fig and file_name:
        if plot_args.tight_layout:
            fig.tight_layout()
        fig.savefig(file_name, dpi=plot_args.dpi)


def _figure(plot_args: BasePlotArgs, figsize, **kwargs):
    """A new figure of ``plot_args.figsize`` (else ``figsize``), laid out by
    matplotlib's constrained layout, or by tight layout if ``plot_args`` asks."""
    if plot_args.tight_layout:
        layout = "tight"
    else:
        layout = "constrained" if plot_args.house_style else None
    return plt.figure(figsize=plot_args.figsize or figsize, layout=layout, **kwargs)


@contextmanager
def _canvas(
    ax,
    plot_args: BasePlotArgs,
    file_name: str | None,
    *,
    grid: str | None = "both",
    figsize: tuple[float, float] = style.FIGSIZE,
):
    """The axes to draw on: ``ax``, or those of a new figure (``_figure``), in
    the house style (``style.house_style``). On exit the axes are styled
    (``style.style_axes`` with ``grid``), ``plot_args`` is applied, the lines are
    labelled, and a new figure is saved to ``file_name`` if given."""
    house = plot_args.house_style
    with style.house_style() if house else nullcontext():
        fig = None
        if ax is None:
            fig = _figure(plot_args, figsize)
            ax = fig.add_subplot()
        yield ax
        if house:
            style.style_axes(ax, grid)
        plot_args.apply(ax)
        style.finish(ax)
        _save_fig(fig, file_name, plot_args)


def _create_plot_args(
    defaults: T,
    overrides: T | dict[str, Any] | None = None,
) -> T:
    """Create plot properties by merging defaults with overrides, preserving the exact type of the defaults object.

    Args:
        defaults (T): Default properties object (any BasePlotArgs subclass).
        overrides (Optional[Union[T, Dict[str, Any]]], optional): Properties to override (dict or same type as defaults). Defaults to None.

    Returns:
        T: New properties object of the same type as defaults with overrides applied.
    """
    if overrides is None:
        return defaults

    # Create a copy to avoid mutating the input
    import copy

    result = copy.deepcopy(defaults)
    result.override(overrides)
    return result
