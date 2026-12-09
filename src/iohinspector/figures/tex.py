"""``pgfplots(spec, data) -> {name.tex, name.csv}``: the figure as a pgfplots
``tikzpicture`` plus its numbers as CSV tables, to edit in LaTeX.

Every figure kind is drawn: lines and markers (``line``, ``points``) with their
bands, bars with error bars, box plots (``boxplot prepared``), violins (a filled
outline), cells (``patch`` with the colour map of the render and the values
written in them), the spec's annotations, and figures of several panels
(``groupplots``, with the shared axes and the shared legend of the render).

The picture sets no font, so it takes the document's. Colours, line widths and
dashes, markers, text sizes, axis size, limits, scales and tick formats, grids,
legends and the positions of the direct labels are those ``render`` draws. The
axis is as large as in the matplotlib figure, whose tick labels and direct labels
sit outside it: set ``width`` and ``height`` in the ``.tex`` to fit a column.
Not drawn: the dark and transparent backgrounds. Needs the LaTeX packages
``pgfplots`` (compat 1.18 or later) and ``xcolor``, and the pgfplots libraries
the first line of the ``.tex`` names (a comment) when the figure needs any:
``fillbetween`` (bands), ``statistics`` (box plots), ``patchplots`` (cells) and
``groupplots`` (several panels).
"""

import matplotlib as mpl
import numpy as np
import polars as pl
from matplotlib import cbook, colors

from .render import (
    _figure,
    _prepare,
    axis_settings,
    legend_entries,
    marker_positions,
    panel_title,
    shared_legend,
    style,
    tex_escape,
)
from .spec import FigureSpec

LINESTYLES = {"-": "solid", "--": "dashed", "-.": "dashdot", ":": "dotted"}
# matplotlib marker: pgfplots mark with its options
MARKS = {
    "o": "*",
    "s": "square*",
    "^": "triangle*",
    "D": "diamond*",
    "v": "triangle*, rotate=180",
    "p": "pentagon*",
    "X": "x",
    "*": "star",
}
LEGEND_POS = {
    "upper": "north",
    "lower": "south",
    "center": "",
    "left": "west",
    "right": "east",
}
# the hollow variant of a mark, for the outliers of a box plot
HOLLOW = {k: v.removesuffix("*") for k, v in MARKS.items()}
TICKS = {  # log axis tick labels other than the default 10^k; \tick is the natural log
    "exponent": r"$\pgfmathparse{int(round(\tick/ln(10)))}\pgfmathresult$",
    "plain": r"$\pgfmathparse{10^int(round(\tick/ln(10)))}\pgfmathprintnumber[fixed,precision=4]{\pgfmathresult}$",
}


def pgfplots(
    spec: FigureSpec,
    data: pl.DataFrame | list[pl.DataFrame] | None = None,
    name: str = "figure",
    *,
    frames: pl.DataFrame | list[pl.DataFrame | None] | None = None,
) -> dict[str, bytes]:
    r"""The pgfplots picture of ``spec`` as ``{name}.tex``, reading the table of
    each panel from the document's folder, and those tables as CSV: ``{name}.csv``
    for one panel, ``{name}-p0.csv``, ``{name}-p1.csv``, ... for several. ``data``
    and ``frames`` are as for ``render``.

    Every figure kind is drawn, with the colours, line styles, scales, limits,
    ticks, grid, legend and direct labels, bands, annotations and panels of
    ``render``. Each mark has its pgfplots construct: ``line`` and ``points`` are
    ``\addplot`` (a band ``fill between``), ``bars`` ``ybar`` with error bars,
    ``box`` ``boxplot prepared``, ``violin`` a filled outline and ``cells`` a
    rectangular ``patch``; several panels are a ``groupplot``, with a shared
    legend as ``legend to name``. The first line of the ``.tex`` names the
    pgfplots libraries to load with ``\usepgfplotslibrary{...}``. The picture
    sets no font, so it takes the document's.

    The columns of a table follow what the panel draws (``base.Plot.mark``):

    - ``line``, ``points`` and ``bars``: ``series, x, y``, and ``lo, hi`` for a
      band (or error bars). Series 0 is the line with the highest final value.
    - ``box``: ``series, x, y``, one row per value of the sample; the statistics
      of the boxes are in the ``.tex``, as ``boxplot prepared`` takes them.
    - ``violin``: ``series, x, y, lo, hi, mid``: the outline ``lo`` to ``hi``
      along ``y`` at the position ``x``, and the median ``mid``.
    - ``cells``: ``series, cell, x, y, z``: the four corners of each cell that
      has a value, and its value ``z``.
    """
    with style(spec):
        plots, styles = _prepare(spec, data, frames)
        fig = _figure(spec, plots, styles)  # laid out: axes size, limits, labels
        shared = _shared_legend(spec, plots, styles)
        panels = [
            _Panel(spec, i, plot, styles, ax, name, shared)
            for i, (plot, ax) in enumerate(zip(plots, fig.axes))
        ]
        if len(panels) == 1:
            opts = ",\n    ".join([*_common(panels[0]), *panels[0].options()])
            body = [f"\\begin{{axis}}[{opts}]", *panels[0].lines(), "\\end{axis}"]
        else:
            body = _group(spec, panels, fig, shared, name)
        libraries = {lib for p in panels for lib in p.libraries}
        libraries |= {"groupplots"} if len(panels) > 1 else set()
        needs = ",".join(sorted(libraries))
        lines = [
            *([f"% needs \\usepgfplotslibrary{{{needs}}}"] if needs else []),
            "\\begin{tikzpicture}",
            *body,
            "\\end{tikzpicture}",
            "",
        ]
    files = {f"{name}.tex": "\n".join(lines).encode()}
    for panel in panels:
        files[panel.csv_name] = panel.csv().encode()
    return files


def _shared_legend(spec: FigureSpec, plots, styles):
    """The entries and the place of the legend all panels share (``outside``, or
    a box legend with ``legend.shared``), else None."""
    mode, legend = spec.legend.mode, spec.legend
    if len(plots) > 1 and (mode == "outside" or (mode == "box" and legend.shared)):
        entries, loc = shared_legend(spec, plots, styles)
        return (entries, loc) if entries else None
    return None


def _group(spec, panels, fig, shared, name) -> list[str]:  # pylint: disable=too-many-locals
    """The panels in a ``groupplot``, with the gaps of the render, and the legend
    they share."""
    n = len(panels)
    columns = min(spec.layout.columns, n)
    rows = -(-n // columns)
    width, height = (v * 72 for v in fig.get_size_inches())
    pos = [p.ax.get_position() for p in panels]
    group = [f"group size={columns} by {rows}"]
    if columns > 1:
        group.append(f"horizontal sep={_bp((pos[1].x0 - pos[0].x1) * width)}")
    if rows > 1:
        group.append(f"vertical sep={_bp((pos[0].y0 - pos[columns].y1) * height)}")
    opts = ",\n    ".join([f"group style={{{', '.join(group)}}}", *_common(panels[0])])
    out = [f"\\begin{{groupplot}}[{opts}]"]
    for i, panel in enumerate(panels):
        extra = [f"legend to name={name}-legend"] if shared and i == 0 else []
        opts = ",\n    ".join([*panel.options(), *extra])
        out += [f"\\nextgroupplot[{opts}]", *panel.lines()]
    out.append("\\end{groupplot}")
    if shared:
        right = shared[1].startswith("outside right")
        at, anchor = ("east", "west") if right else ("south", "north")
        out.append(
            f"\\node[anchor={anchor}] at (current bounding box.{at}) "
            f"{{\\pgfplotslegendfromname{{{name}-legend}}}};"
        )
    return out


class _Panel:  # pylint: disable=too-many-instance-attributes
    """One panel: its axes options, its plots and its table."""

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self, spec, i, plot, styles, ax, name, shared
    ):
        self.spec, self.i, self.plot, self.styles, self.ax = spec, i, plot, styles, ax
        self.panel, self.shared = spec.panels[i], shared
        self.csv_name = f"{name}.csv" if len(spec.panels) == 1 else f"{name}-p{i}.csv"
        self.libraries: set[str] = set()
        self.lined = plot.mark in ("line", "points")
        if self.lined:  # the highest final value first
            self.curves = sorted(plot.curves, key=lambda c: -c.y[-1])
        else:
            self.curves = list(plot.curves)
        self.bands = [
            c.lo is not None and c.hi is not None and styles[c.label]["band"]
            for c in self.curves
        ]
        self.entries = legend_entries(spec, plot.curves, styles) if plot.legend else []
        mode = spec.legend.mode
        self.boxed = bool(
            self.entries
            and mode != "none"
            and not shared
            and (mode in ("box", "outside") or not self.lined)
        )
        self.rows: list[str] = []
        self.columns = ["series", "x", "y"]

    # options --------------------------------------------------------------

    def options(self) -> list[str]:
        """The axes options of this panel: limits, scales, labels, grid, ticks,
        title and legend."""
        spec, panel, plot = self.spec, self.panel, self.plot
        opts = [
            *self._axis_options("x", panel.x, plot.x),
            *self._axis_options("y", panel.y, plot.y),
        ]
        title = panel_title(spec, panel, self.i)
        if title:
            opts.append(f"title={{{tex_escape(title)}}}")
            if spec.layout.labels == "letters":
                opts.append("title style={at={(0,1)}, anchor=south west}")
        if plot.mark == "cells":
            opts.append("axis on top")  # the cells do not hide the frame
        return opts + self._legend_options()

    def _axis_options(self, which: str, own, defaults) -> list[str]:
        """The options of one axis, ``x`` or ``y``."""
        ax, opts = self.ax, []
        settings = axis_settings(own, defaults)  # the spec's, else the kind's
        lo, hi = getattr(ax, f"get_{which}lim")()
        if lo > hi:  # e.g. the first group on top
            opts.append(f"{which} dir=reverse")
            lo, hi = hi, lo
        opts += [
            f"{which}min={lo:.10g}",
            f"{which}max={hi:.10g}",
            f"{which}label={{{tex_escape(getattr(ax, f'get_{which}label')())}}}",
        ]
        if getattr(ax, f"get_{which}scale")() == "log":
            opts.append(f"{which}mode=log")
            if settings["ticks"] in TICKS:
                opts.append(f"{which}ticklabel={{{TICKS[settings['ticks']]}}}")
        if settings["names"]:  # categories at 0, 1, ...
            names = ",".join(f"{{{tex_escape(str(v))}}}" for v in settings["names"])
            ticks = ",".join(map(str, range(len(settings["names"]))))
            opts += [f"{which}tick={{{ticks}}}", f"{which}ticklabels={{{names}}}"]
        shown = "labelbottom" if which == "x" else "labelleft"
        if not getattr(ax, f"{which}axis").get_tick_params()[shown]:
            opts.append(f"{which}ticklabels={{}}")  # shared with a neighbour
        if settings["grid"] != "none":
            opts.append(f"{which}majorgrids")
        if settings["grid"] == "both":
            opts.append(f"{which}minorgrids")
        return opts

    def _legend_options(self) -> list[str]:
        spec, rc = self.spec, mpl.rcParams
        if not (self.boxed or self.shared):
            return []
        if self.shared:
            if self.i:
                return []
            opts = []
        elif spec.legend.mode == "outside":
            opts = ["legend pos=outer north east"]
        else:
            loc = spec.legend.loc.split()
            pos = " ".join(filter(None, (LEGEND_POS.get(w, "") for w in loc)))
            opts = [f"legend pos={pos or 'south east'}"]  # best
        if spec.legend.columns != 1:
            opts.append(f"legend columns={spec.legend.columns}")
        box = (
            f"{_font(rc['legend.fontsize'])}, draw={_color(rc['legend.edgecolor'])}, "
            "legend cell align=left"
        )
        return [*opts, f"legend style={{{box}}}"]

    # plots ----------------------------------------------------------------

    def lines(self) -> list[str]:
        """The plots, the legend entries, the direct labels and the annotations."""
        draw = {
            "line": self._line_plot,
            "points": self._line_plot,
            "bars": self._bars,
            "box": self._box,
            "violin": self._violin,
            "cells": self._cells,
        }[self.plot.mark]
        out = draw()
        if self.shared and not self.i:
            out += self._legend_images(self.shared[0])
        elif self.boxed and not self.lined:
            out += self._legend_images(self.entries)
        if self.lined:
            out += _direct_labels(self.ax)
        return out + self._annotations()

    def _keep(self, i: int, condition: str = "") -> str:
        """Plot only the rows of series ``i`` (and where ``condition`` holds).
        ``restrict expr to domain`` drops the others as pgfplots reads them, which
        a ``y filter`` returning nan does not on a log axis (TeX: "Dimension too
        large")."""
        test = f"\\thisrow{{series}}=={i}" + (f" && {condition}" if condition else "")
        return f"restrict expr to domain={{{test}}}{{1:1}}"

    def _table(self, columns: str) -> str:
        return f"table[col sep=comma, {columns}] {{{self.csv_name}}}"

    def _line_plot(self) -> list[str]:  # pylint: disable=too-many-locals
        spec, plot, styles = self.spec, self.plot, self.styles
        banded = any(self.bands)
        if banded:
            self.columns += ["lo", "hi"]
            self.libraries.add("fillbetween")
        out = []
        for i, curve in enumerate(self.curves):
            look = styles[curve.label]
            if self.bands[i]:
                step = ", const plot" if plot.step else ""
                paths = [f"p{self.i}b{i}lo", f"p{self.i}b{i}hi"]
                for path, column in zip(paths, ("lo", "hi")):
                    out.append(
                        f"\\addplot[name path={path}, draw=none, forget plot{step}, "
                        f"{self._keep(i)}] {self._table(f'x=x, y={column}')};"
                    )
                opacity = f"{look['band_opacity']:g}"
                out.append(
                    f"\\addplot[forget plot, fill={_color(look['color'])}, "
                    f"fill opacity={opacity}, draw=none] "
                    f"fill between[of={paths[0]} and {paths[1]}];"
                )
            n = len(curve.x)
            nan = np.full(n, np.nan)
            lo, hi = (curve.lo, curve.hi) if self.bands[i] else (nan, nan)
            self.rows += [
                f"{i},{x!r},{y!r}" + (f",{a!r},{b!r}" if banded else "")
                for x, y, a, b in zip(
                    curve.x.tolist(),
                    curve.y.tolist(),
                    lo.tolist(),
                    hi.tolist(),  # type: ignore[union-attr]
                )
            ]
            if plot.mark == "points":  # markers only, below
                continue
            options = _line(look) + (", const plot" if plot.step else "")
            out.append(
                f"\\addplot[{options}, {self._keep(i)}] {self._table('x=x, y=y')};"
            )
            if self.boxed:
                out.append(f"\\addlegendentry{{{tex_escape(look['name'])}}}")
        return out + _markers(self.ax, spec, plot, styles, self.curves)

    def _bars(self) -> list[str]:  # pylint: disable=too-many-locals
        # #lizard forgives  (one bar plot per series, with its error bars)
        ax = self.ax
        errors = any(c.lo is not None for c in self.curves)
        if errors:
            self.columns += ["lo", "hi"]
        lo, hi = ax.get_xlim()
        width = 0.8 * ax.bbox.width * 72 / ax.figure.dpi / abs(hi - lo)
        ink = [  # the colour matplotlib gave the error bars
            c.lines[2][0].get_color() for c in ax.containers if hasattr(c, "has_yerr")
        ]
        out = []
        for i, curve in enumerate(self.curves):
            look = self.styles[curve.label]
            n = len(curve.x)
            has = curve.lo is not None
            band = [np.full(n, np.nan)] * 2
            if has:
                band = [
                    np.broadcast_to(np.asarray(v, dtype=float), n)
                    for v in (curve.lo, curve.hi)
                ]
            self.rows += [
                f"{i},{x!r},{y!r}" + (f",{a!r},{b!r}" if errors else "")
                for x, y, a, b in zip(
                    curve.x.tolist(), curve.y.tolist(), *(v.tolist() for v in band)
                )
            ]
            options = [
                "ybar",
                f"bar width={_bp(width)}",
                "draw=none",
                f"fill={_color(look['color'])}",
                self._keep(i),
            ]
            columns = "x=x, y=y"
            if has:
                c = _color(ink.pop(0)) if ink else _color("C0")
                pen = f"color={c}, line width=0.6bp"
                options += [
                    "error bars/y dir=both",
                    "error bars/y explicit",
                    f"error bars/error bar style={{{pen}}}",
                    "error bars/error mark=-",
                    f"error bars/error mark options={{rotate=90, mark size=2bp, {pen}}}",
                ]
                columns += (
                    r", y error plus expr=\thisrow{hi}-\thisrow{y}"
                    r", y error minus expr=\thisrow{y}-\thisrow{lo}"
                )
            out.append(f"\\addplot[{', '.join(options)}] {self._table(columns)};")
        return out

    def _box(self) -> list[str]:
        self.libraries.add("statistics")
        out = []
        for i, curve in enumerate(self.curves):
            look = self.styles[curve.label]
            self.rows += [f"{i},{float(curve.x[0])!r},{y!r}" for y in curve.y.tolist()]
            s = {
                k: v
                for k, v in cbook.boxplot_stats(curve.y)[0].items()
                if k != "fliers"
            }
            s = {k: float(v) for k, v in s.items()}
            color, mark = _color(look["color"]), HOLLOW.get(look["marker"], "o")
            prepared = ", ".join(
                [
                    "draw direction=y",
                    f"draw position={float(curve.x[0])!r}",
                    f"lower whisker={_plain(s['whislo'])}",
                    f"lower quartile={_plain(s['q1'])}",
                    f"median={_plain(s['med'])}",
                    f"upper quartile={_plain(s['q3'])}",
                    f"upper whisker={_plain(s['whishi'])}",
                    "box extend=0.6",
                    "whisker extend=0.3",
                ]
            )
            out.append(
                f"\\addplot+[forget plot, solid, mark=none, color={color}, "
                f"line width={_bp(look['linewidth'])}, fill={color}, fill opacity=0.4, "
                f"boxplot prepared={{{prepared}}}] coordinates {{}};"
            )
            low, high = _plain(s["whislo"]), _plain(s["whishi"])
            outliers = f"(\\thisrow{{y}}<{low} || \\thisrow{{y}}>{high})"
            out.append(
                f"\\addplot[only marks, forget plot, color={color}, mark={mark}, "
                f"mark size={_bp(1.25)}, mark options={{solid, fill=none}}, "
                f"{self._keep(i, outliers)}] "
                f"{self._table('x=x, y=y')};"
            )
        return out

    def _violin(self) -> list[str]:
        self.columns += ["lo", "hi", "mid"]
        out = []
        for i, curve in enumerate(self.curves):
            look = self.styles[curve.label]
            mid = float("nan") if curve.mid is None else float(curve.mid)
            x = float(curve.x[0])
            arrays = (curve.y, curve.lo, curve.hi)
            y, lo, hi = (v.tolist() for v in arrays)  # type: ignore[union-attr]
            self.rows += [
                f"{i},{x!r},{a!r},{b!r},{c!r},{mid!r}" for a, b, c in zip(y, lo, hi)
            ]
            outline = [*zip(lo, y), *zip(hi[::-1], y[::-1])]
            points = " ".join(f"({a!r},{b!r})" for a, b in outline)
            color = _color(look["color"])
            out.append(
                f"\\addplot[forget plot, fill={color}, fill opacity=0.4, draw=none] "
                f"coordinates {{{points}}} -- cycle;"
            )
            if curve.mid is not None:
                at = [float(np.interp(mid, curve.y, e)) for e in (curve.lo, curve.hi)]
                out.append(
                    f"\\addplot[forget plot, color={color}, line width={_bp(look['linewidth'])}] "
                    f"coordinates {{({at[0]!r},{mid!r}) ({at[1]!r},{mid!r})}};"
                )
        return out

    def _cells(self) -> list[str]:  # pylint: disable=too-many-locals
        # #lizard forgives  (the colour map and the value of each cell)
        self.libraries.add("patchplots")
        self.columns = ["series", "cell", "x", "y", "z"]
        by_gid = {a.get_gid(): a for a in self.ax.collections}
        out = []
        for i, curve in enumerate(self.curves):
            look = self.styles[curve.label]
            sid = f"p{self.i}-s-{look['id']}"
            width = curve.z.shape[1]  # type: ignore[union-attr]
            for r, c in zip(*np.nonzero(np.isfinite(curve.z))):
                x0, x1, y0, y1 = curve.x[c], curve.x[c + 1], curve.y[r], curve.y[r + 1]
                z = float(curve.z[r, c])  # type: ignore[index]
                self.rows += [  # counter-clockwise, as a rectangular patch wants
                    f"{i},{r * width + c},{float(x)!r},{float(y)!r},{z!r}"
                    for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
                ]
            mesh = by_gid[sid + "-cells"]  # the render's colour map
            diverging = mesh.norm.vmin < 0
            ramp = [
                mesh.cmap(v) for v in ((0.0, 0.5, 1.0) if diverging else (0.0, 1.0))
            ]
            colormap = " ".join(
                f"rgb255=({round(255 * c[0])},{round(255 * c[1])},{round(255 * c[2])})"
                for c in ramp
            )
            options = [
                "patch",
                "forget plot",
                "patch type=rectangle",
                "shader=flat",
                "draw=none",
                f"colormap={{cells}}{{{colormap}}}",
                "point meta=explicit",
                f"point meta min={mesh.norm.vmin:g}",
                f"point meta max={mesh.norm.vmax:g}",
            ]
            if len(self.curves) > 1:  # one series' cells at a time
                options.append(self._keep(i))
            out.append(
                f"\\addplot[{', '.join(options)}] {self._table('x=x, y=y, meta=z')};"
            )
            for text in self.ax.texts:  # the values written in the cells
                if (text.get_gid() or "").startswith(f"{sid}-values"):
                    x, y = text.get_position()
                    out.append(
                        f"\\node[text={_color(text.get_color())}, "
                        f"{_font(text.get_fontsize())}] "
                        f"at (axis cs:{float(x)!r},{float(y)!r}) "
                        f"{{{tex_escape(text.get_text())}}};"
                    )
        return out

    def _legend_images(self, entries: list[dict]) -> list[str]:
        """Legend entries that follow no plot: a sample of each series' line."""
        out = []
        for look in entries:
            mark, _, extra = MARKS.get(look["marker"], "*").partition(", ")
            c = _color(look["color"])
            out.append(
                f"\\addlegendimage{{{_line(look)}, mark={mark}, "
                f"mark size={_bp(look['marker_size'] / 2)}, "
                f"mark options={{solid, fill={c}{', ' + extra if extra else ''}}}}}"
            )
            out.append(f"\\addlegendentry{{{tex_escape(look['name'])}}}")
        return out

    def _annotations(self) -> list[str]:
        """The panel's annotations and the kind's, as ``render`` draws them."""
        rc = mpl.rcParams
        size = self.spec.text.annotation_size or rc["font.size"]
        out = []
        for note in [*self.panel.annotations, *self.plot.annotations]:
            color = _color(note.color or rc["text.color"])
            out += _annotation(self.ax, note, color, size)
        return out

    def csv(self) -> str:
        return ",".join(self.columns) + "\n" + "".join(r + "\n" for r in self.rows)


def _note(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    note, x, y, anchor: str, color: str, size: float
) -> str:
    return (
        f"\\node[anchor={anchor}, text={color}, {_font(size)}] at "
        f"(axis cs:{float(x)!r},{float(y)!r}) {{{tex_escape(note.text)}}};"
    )


def _annotation(ax, note, color: str, size: float) -> list[str]:  # pylint: disable=too-many-locals
    """One annotation (``spec.Annotation``) as ``render`` draws it. Lines and
    regions are cut to the axes, which pgfplots does not do for a ``\\draw``."""
    if note.kind == "text":
        return [_note(note, note.x, note.y, "base west", color, size)]
    if note.kind == "arrow":
        out = [
            (
                f"\\draw[->, shorten <=2bp, color={color}, line width=0.6bp] "
                f"(axis cs:{float(note.x2)!r},{float(note.y2)!r}) -- "
                f"(axis cs:{float(note.x)!r},{float(note.y)!r});"
            )
        ]
        if note.text:
            out.append(_note(note, note.x2, note.y2, "base west", color, size))
        return out
    vertical = note.x is not None
    lo, hi = (note.x, note.x2) if vertical else (note.y, note.y2)
    along, across = (ax.get_xlim(), ax.get_ylim())[:: 1 if vertical else -1]
    a, b = sorted(along)

    def at(v, w) -> str:  # v along the annotation's axis, w across it
        v, w = float(v), float(w)
        return f"(axis cs:{v!r},{w!r})" if vertical else f"(axis cs:{w!r},{v!r})"

    out = []
    if note.kind == "line":
        if a <= lo <= b:
            dash = _dash("--", 0.8)
            out.append(
                f"\\draw[color={color}, line width=0.8bp, {dash}] "
                f"{at(lo, across[0])} -- {at(lo, across[1])};"
            )
    else:
        p, q = (min(max(v, a), b) for v in (lo, hi))
        out.append(
            f"\\fill[color={color}, fill opacity=0.12] "
            f"{at(p, across[0])} rectangle {at(q, across[1])};"
        )
    if note.text:
        frac = (0.5, 0.98) if vertical else (0.02, 0.5)
        pos = ax.transData.inverted().transform(ax.transAxes.transform(frac))
        x, y = (lo, pos[1]) if vertical else (pos[0], lo)
        anchor = "north west" if vertical else "south west"
        out.append(_note(note, x, y, anchor, color, size))
    return out


def _plain(value: float) -> str:
    """``value`` without an exponent: the statistics of a box plot are read as
    dimensions, which do not take ``1e-05``."""
    return np.format_float_positional(value, trim="-")


def _bp(points: float) -> str:
    return f"{points:.4g}bp"  # matplotlib's points are 1/72 inch: TeX's big points


def _font(size: float) -> str:
    return f"font=\\fontsize{{{size:g}}}{{{1.2 * size:g}}}\\selectfont"


def _color(value) -> str:
    r, g, b = (round(255 * c) for c in colors.to_rgb(value))
    return f"{{rgb,255:red,{r};green,{g};blue,{b}}}"


def _common(panel) -> list[str]:
    """The axes options that every panel shares: size, line widths, fonts."""
    rc, ax = mpl.rcParams, panel.ax
    width, height = (v * 72 / ax.figure.dpi for v in (ax.bbox.width, ax.bbox.height))
    return [
        "scale only axis",
        f"width={_bp(width)}",
        f"height={_bp(height)}",
        "tick align=inside",
        "clip mode=individual",  # the labels lie outside the axes
        f"axis line style={{line width={_bp(rc['axes.linewidth'])}}}",
        f"tick style={{line width={_bp(rc['xtick.major.width'])}}}",
        f"minor tick style={{line width={_bp(rc['xtick.minor.width'])}}}",
        f"grid style={{line width={_bp(rc['grid.linewidth'])}, draw={_color(rc['grid.color'])}}}",
        f"label style={{{_font(rc['axes.labelsize'])}}}",
        f"tick label style={{{_font(rc['xtick.labelsize'])}}}",
        f"title style={{{_font(rc['axes.titlesize'])}}}",
    ]


def _dash(linestyle: str, width: float) -> str:
    """The dashes matplotlib draws for a line style, scaled by the width."""
    scale = width if mpl.rcParams["lines.scale_dashes"] else 1
    pattern = mpl.rcParams[f"lines.{LINESTYLES[linestyle]}_pattern"]
    on_off = " ".join(
        f"{'on' if i % 2 == 0 else 'off'} {_bp(v * scale)}"
        for i, v in enumerate(pattern)
    )
    return f"dash pattern={on_off}"


def _line(look: dict) -> str:
    """The pgfplots options of a line: colour, width, and the dashes
    matplotlib draws for its style (scaled by the width)."""
    width = look["linewidth"]
    opts = [
        f"color={_color(look['color'])}",
        f"line width={_bp(width)}",
        "line cap=butt",
    ]
    if look["linestyle"] not in LINESTYLES:
        opts.append("draw=none")  # matplotlib's "None": no line
    elif look["linestyle"] != "-":
        opts.append(_dash(look["linestyle"], width))
    return ", ".join(opts)


def _markers(ax, spec: FigureSpec, plot, styles, curves) -> list[str]:
    """The sparse markers and the final value of each curve, as inline points."""
    sparse = {c.label: (x, y) for c, x, y in marker_positions(ax, spec, plot, styles)}
    out = []
    for curve in curves:
        look = styles[curve.label]
        if plot.mark == "points":  # every point is a marker
            pairs = list(zip(curve.x.tolist(), curve.y.tolist()))
        else:
            x, y = sparse.get(curve.label, ([], []))
            pairs = [*zip(list(x), list(y)), (curve.x[-1], curve.y[-1])]
        points = " ".join(f"({float(a)!r},{float(b)!r})" for a, b in pairs)
        mark, _, extra = MARKS.get(look["marker"], "*").partition(", ")
        c = _color(look["color"])
        out.append(
            f"\\addplot[only marks, forget plot, color={c}, mark={mark}, mark size={_bp(look['marker_size'] / 2)}, "
            f"mark options={{solid, fill={c}{', ' + extra if extra else ''}}}] coordinates {{{points}}};"
        )
    return out


def _direct_labels(ax) -> list[str]:
    """Each label of ``render`` at the right of the axes, joined to the end of
    its curve by a leader."""
    out = []
    for text in ax.texts:
        if not (text.get_gid() or "").endswith("-label"):
            continue  # an annotation
        color, (x, y) = _color(text.arrow_patch.get_edgecolor()), text.xy
        above = text.get_position()
        at = f"(rel axis cs:{above[0]:.4f},{above[1]:.4f})"
        out.append(
            f"\\draw[color={color}, line width={_bp(text.arrow_patch.get_linewidth())}] "
            f"(axis cs:{float(x)!r},{float(y)!r}) -- {at};\n"
            f"\\node[anchor=west, inner sep=1bp, text={color}, {_font(text.get_fontsize())}] at {at} "
            f"{{{tex_escape(text.get_text())}}};"
        )
    return out
