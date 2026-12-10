"""The house style of ``iohinspector.plots``: the look the publication figures
have (``iohinspector.figures``), for the exploratory plots.

Every plot draws inside ``house_style()``, a ``matplotlib.rc_context``, so the
user's global settings are neither used nor changed. Text and tick properties
that matplotlib reads only when a notebook draws the figure, after the call
returned, are also set on the axes themselves (``style_axes``).

- Colours: Okabe-Ito (``figures.venues.PALETTES["okabe-ito"]``); each group also
  gets a line style and a marker (``group_styles``), so no group is told apart by
  colour alone.
- Text: Inter (bundled, ``iohinspector.fonts``), 10 pt labels, 9 pt ticks and
  legends, ink ``INK``, ticks and frame ``MUTED``.
- Frame: a box with inward ticks and a light solid grid; constrained layout.
- Value scales: ``SEQUENTIAL`` (one hue) and ``DIVERGING`` (vermillion, grey,
  blue), not registered with matplotlib.
"""

import contextlib
import weakref
from collections.abc import Iterable, Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import (
    BoundaryNorm,
    CenteredNorm,
    LinearSegmentedColormap,
    ListedColormap,
)
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator

from ..figures.labels import add_direct_labels, place_direct_labels
from ..figures.venues import LINESTYLES, MARKERS, PALETTES
from ..fonts import FAMILY, register_fonts

PALETTE = PALETTES["okabe-ito"]
INK = "#1A1A1A"
MUTED = "#4D4D4D"
GRID = "#D0D0D0"
TIE = "#E6E6E6"
# Inter ships with iohinspector; DejaVu Sans, with matplotlib, has the glyphs
# the subset leaves out. Fonts that may be missing would log a warning per text,
# and so would DejaVu Sans for SemiBold text (titles), which is set in FAMILY alone.
FONTS = [FAMILY, "DejaVu Sans"]
SIZE = 10  # axis labels, colour bar labels, panel titles
SMALL = 9  # ticks, legends, direct labels, notes
FIGSIZE = (6.4, 4.0)
DIRECT_LABELS = 6  # line plots with at most this many groups label their lines

RC = {
    "font.family": FONTS,
    "font.sans-serif": FONTS,
    "font.size": SIZE,
    "axes.labelsize": SIZE,
    "axes.titlesize": 11,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "figure.titlesize": 11,
    "figure.titleweight": "semibold",
    "figure.labelsize": SIZE,
    "xtick.labelsize": SMALL,
    "ytick.labelsize": SMALL,
    "legend.fontsize": SMALL,
    "legend.title_fontsize": SMALL,
    "mathtext.fontset": "custom",
    "mathtext.rm": FAMILY,
    "mathtext.sf": FAMILY,
    "mathtext.it": f"{FAMILY}:italic",
    "mathtext.bf": f"{FAMILY}:semibold",
    "mathtext.fallback": "stixsans",
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.linewidth": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.minor.size": 2.0,
    "ytick.minor.size": 2.0,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "axes.grid": False,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "grid.linestyle": "-",
    "axes.axisbelow": True,
    "axes.prop_cycle": mpl.cycler(color=PALETTE),
    "lines.linewidth": 1.5,
    "lines.markersize": 5,
    "legend.frameon": False,
    "legend.handlelength": 2.2,
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "path",
}

# one hue, Okabe-Ito blue, light to dark (OKLab L 0.98 to 0.375)
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "iohinspector-sequential", ["#F5F9FC", "#B9D5EA", "#5AA0D0", "#0072B2", "#004470"]
)
# vermillion, grey, blue: the poles are palette slots 2 and 1, symmetric in OKLab L
DIVERGING = LinearSegmentedColormap.from_list(
    "iohinspector-diverging", ["#6A2B00", "#D55E00", "#F2F2F2", "#3A8FCB", "#004470"]
)
# the multi-objective defaults and the indicators, as their papers write them
WORDS = {
    "evaluations": "Function evaluations",
    "raw_y": "Function value",
    "HyperVolume": "Hypervolume",
    "IGD+": "IGD+",
    "Epsilon_Additive": "Additive ε-indicator",
    "Epsilon_Mult": "Multiplicative ε-indicator",
    "R2": "R2",
}
MEASURES = {
    "geometric_mean": "geometric mean",
    "mean": "mean",
    "median": "median",
    "best": "best",
    "worst": "worst",
    "std": "standard deviation",
    "ERT": "ERT",
    "par_10": "PAR10",
}

_PENDING: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


@contextlib.contextmanager
def house_style():
    """matplotlib's settings for a plot, for the duration of the ``with`` block;
    the user's are back afterwards. Registers the bundled Inter on first use.

    pyplot loads its backend with the first figure, and a backend may change
    settings as it loads: IPython's inline backend turns interactive mode on, which
    is how a notebook knows to show the figures of a cell. Loaded inside the
    block, those changes would be undone on leaving it, so it is loaded first."""
    register_fonts()
    load_backend = getattr(plt, "_get_backend_mod", None)  # matplotlib >= 3.6
    if load_backend is not None:
        load_backend()
    with mpl.rc_context(RC):
        yield


def words(column: str) -> str:
    """A column name as an axis label: known names in words, others in sentence
    case with spaces for underscores."""
    if column in WORDS:
        return WORDS[column]
    text = str(column).replace("_", " ")
    return text[:1].upper() + text[1:]


def objective(column: str, number: int) -> str:
    """The label of objective ``number`` (1 or 2), from its column: "Objective n"
    for the defaults (``raw_y``, ``F2``, ``obj1``, ...), else ``words``."""
    defaults = {"raw_y": 1, f"F{number}": number, f"obj{number}": number}
    if column in defaults:
        return f"Objective {defaults[column]}"
    return words(column)


def measure(name: str) -> str:
    """A measure column (``geometric_mean``, ``ERT``, ``q50``, ...) in words."""
    if name in MEASURES:
        return MEASURES[name]
    if name.startswith("q") and name[1:].isdigit():
        return f"{int(name[1:])}% quantile"
    return name.replace("_", " ")


def group_styles(groups: Iterable, colors=None) -> dict:
    """The look of each group, in the sorted order of the groups: colour (from
    ``colors``, a sequence or a dict of group to colour, else the palette), line
    style and marker. A group keeps its look whatever the row order or rank."""
    order = sorted(set(groups), key=str)
    looks = {}
    for i, group in enumerate(order):
        if isinstance(colors, Mapping):
            color = colors.get(group, PALETTE[i % len(PALETTE)])
        elif colors:
            color = list(colors)[i % len(colors)]
        else:
            color = PALETTE[i % len(PALETTE)]
        looks[group] = {
            "color": color,
            "linestyle": LINESTYLES[i % len(LINESTYLES)],
            "marker": MARKERS[i % len(MARKERS)],
            "markevery": (0.04 + 0.12 * i / len(order), 0.12),
        }
    return looks


def style_axes(ax, grid: str | None = "both") -> None:
    """The frame, ticks, grid and label fonts of ``ax``, set on the axes so that
    they hold when the figure is drawn after the call. ``grid``: ``"both"``,
    ``"x"``, ``"y"`` or None."""
    ax.tick_params(
        which="both",
        direction="in",
        colors=MUTED,
        labelsize=SMALL,
        labelfontfamily=FONTS,
    )
    ax.tick_params(which="major", length=3.5, width=0.6)
    ax.tick_params(which="minor", length=2.0, width=0.4)
    for spine in ax.spines.values():
        spine.set(color=MUTED, linewidth=0.6)
    for label in (ax.xaxis.label, ax.yaxis.label):
        label.set(fontfamily=FONTS, fontsize=SIZE, color=INK)
    ax.grid(False)
    if grid:
        ax.grid(
            True, which="major", axis=grid, color=GRID, linewidth=0.5, linestyle="-"
        )
    ax.set_axisbelow(True)


def colorbar(ax, mappable, label: str, **kwargs):
    """A colour bar for ``mappable`` beside ``ax``: no outline, muted 9 pt ticks
    and a 10 pt ``label``."""
    figure = ax.get_figure()
    cbar = figure.colorbar(
        mappable, ax=ax, fraction=0.05, pad=0.02, aspect=30, **kwargs
    )
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(
        which="both", colors=MUTED, labelsize=SMALL, labelfontfamily=FONTS, width=0.6
    )
    cbar.set_label(label, fontsize=SIZE, color=INK, fontfamily=FONTS)
    return cbar


def levels(n: int, palette: str | None = None, background=None):
    """The colours of the attainment levels 0, 1/n, ..., 1 of ``n`` runs, as a
    colormap and a norm that give each level one colour. Level 0 (never attained)
    is ``background`` if given; the others step through ``palette`` (a colormap
    name), else through ``SEQUENTIAL`` from 0.12 to 0.85."""
    n = max(int(n), 1)
    if palette is None:
        ramp = [SEQUENTIAL(0.12 + 0.73 * k / n) for k in range(n + 1)]
    else:
        cmap = mpl.colormaps[palette]
        ramp = [cmap(k / n) for k in range(n + 1)]
    if background is not None:
        ramp[0] = background
    edges = np.concatenate([[0.0], (np.arange(n) + 0.5) / n, [1.0]])
    return ListedColormap(ramp), BoundaryNorm(edges, n + 1)


def level_ticks(cbar, n: int) -> None:
    """Ticks at the levels of a ``levels`` colour bar: every level for up to ten
    runs, else six or so."""
    n = max(int(n), 1)
    if n <= 10:
        cbar.ax.yaxis.set_major_locator(FixedLocator(np.arange(n + 1) / n))
    else:
        cbar.ax.yaxis.set_major_locator(MaxNLocator(6))
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{round(v, 2):g}"))
    cbar.ax.minorticks_off()


def difference(values) -> tuple:
    """``DIVERGING`` and a norm centred on 0 with symmetric limits, ±max|value|."""
    values = np.asarray(values, dtype=float)
    half = float(np.nanmax(np.abs(values))) if values.size else 1.0
    return DIVERGING, CenteredNorm(0.0, halfrange=half or 1.0)


def end_notes(cbar, top: str, bottom: str) -> None:
    """Notes at the ends of a colour bar, in muted 9 pt text: what its top and
    its bottom mean."""
    for y, text, va in ((1.01, top, "bottom"), (-0.01, bottom, "top")):
        cbar.ax.text(
            0.0,
            y,
            text,
            transform=cbar.ax.transAxes,
            ha="left",
            va=va,
            fontsize=SMALL,
            color=MUTED,
            fontfamily=FONTS,
        )


def handle(look: Mapping, label: str, **kwargs) -> Line2D:
    """A legend entry for a group's ``look``."""
    keys = ("color", "linestyle", "marker")
    return Line2D(
        [],
        [],
        label=label,
        markeredgecolor="white",
        **{k: look[k] for k in keys} | kwargs,
    )


def legend(ax, handles: Sequence, outside: bool = True, **kwargs):
    """A legend of ``handles`` with no title: right of the axes (``outside``) or
    where matplotlib finds room."""
    place = {"loc": "upper left", "bbox_to_anchor": (1.02, 1)} if outside else {}
    return ax.legend(handles=list(handles), **(place | kwargs))


def measure_legend(ax, measures: Sequence[str]):
    """A second legend for several measures: their line styles, in muted ink, at
    the best place inside the axes; the groups keep the first."""
    handles = [
        Line2D([], [], color=MUTED, linestyle=LINESTYLES[j % len(LINESTYLES)])
        for j in range(len(measures))
    ]
    box = Legend(ax, handles, [measure(m) for m in measures], loc="best")
    ax.add_artist(box)
    return box


def label_lines(ax, lines: Sequence[tuple[str, Line2D]]) -> None:
    """Label each line of ``lines`` (name, line) at its right end, BBOB style;
    the labels are placed by ``finish`` once the axes have their final limits."""
    _PENDING[ax] = list(lines)


def finish(ax) -> None:
    """Place the pending direct labels of ``ax`` (``label_lines``). A line that
    ends near the right edge is named right of the axes, at the height of its
    end, the names spread so that none overlap (BBOB style); a line that stops
    well before it, such as a running time that reaches no harder target, is
    named at its end, unless the name would reach past the edge."""
    lines = _PENDING.pop(ax, None)
    if not lines:
        return
    ax.get_xlim()  # the final limits, so that the transform below is current
    to_axes = ax.transData + ax.transAxes.inverted()
    margin, inline = [], []
    for name, line in lines:
        end = _end(ax, line)
        if end is None:
            continue
        look = (name, *end, line.get_color())
        if to_axes.transform(end)[0] > 0.9:
            margin.append(look)
            continue
        text = ax.annotate(
            name,
            xy=end,
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=SMALL,
        )
        inline.append((text, look))
    figure = ax.get_figure()
    while getattr(figure, "figure", figure) is not figure:
        figure = figure.figure  # the root of a subfigure
    if inline:
        figure.draw_without_rendering()
        renderer = figure.canvas.get_renderer()
        for text, look in inline:
            if text.get_window_extent(renderer).x1 > ax.bbox.x1:
                text.remove()
                margin.append(look)
    texts = add_direct_labels(ax, margin, SMALL)
    figure.draw_without_rendering()
    place_direct_labels(ax, texts, SMALL)


def _end(ax, line) -> tuple[float, float] | None:
    """The point of ``line`` furthest to the right that ``ax`` can show."""
    x, y = (np.asarray(v, dtype=float) for v in line.get_data())
    keep = np.isfinite(x) & np.isfinite(y)
    if ax.get_xscale() == "log":
        keep &= x > 0
    if ax.get_yscale() == "log":
        keep &= y > 0
    if not keep.any():
        return None
    x, y = x[keep], y[keep]
    i = np.argmin(x) if ax.xaxis_inverted() else np.argmax(x)
    return float(x[i]), float(y[i])
