"""The TeX exports: ``render(fmt="pgf")`` and ``pgfplots``. Compiling needs a
TeX installation (the optional ``tex.yml`` workflow has one); without it those
tests are skipped."""

import re
import shutil
import subprocess
from dataclasses import replace

import numpy as np
import pytest

from iohinspector.figures import (
    Annotation,
    Axis,
    Data,
    FigureSpec,
    Layout,
    Legend,
    Panel,
    Series,
    atlas,
    render,
)
from iohinspector.figures.base import Curve, Plot
from iohinspector.figures.render import KINDS, _prepare, style, tex_escape
from iohinspector.figures.tex import pgfplots

from .sample import (
    ALGORITHMS,
    KIND_DATA,
    gallery_runs,
    gallery_specs,
    sample_data,
)

needs_tex = pytest.mark.skipif(not shutil.which("pdflatex"), reason="no TeX")
DOCUMENT = "\\documentclass{article}%s\\begin{document}\\input{%s}\\end{document}"
PGFPLOTS = (
    "\\usepackage{pgfplots}\\pgfplotsset{compat=1.18}"
    "\\usepgfplotslibrary{fillbetween,statistics,patchplots,groupplots}"
)


@pytest.fixture(scope="module")
def data():
    return sample_data()


def compile_tex(folder, name, package=PGFPLOTS):
    (folder / "doc.tex").write_text(DOCUMENT % (package, name))
    run = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "doc.tex"],
        cwd=folder,
        check=False,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout[-2000:]
    assert (folder / "doc.pdf").stat().st_size > 1000


def test_tex_escape_leaves_math_alone():
    assert tex_escape("# f-evals_1 $x_1\\%$ 50%") == "\\# f-evals\\_1 $x_1\\%$ 50\\%"


def test_tex_escape_sets_the_minus_sign_as_math():
    assert tex_escape("DE \u2212 GA, $a \u2212 b$") == "DE $-$ GA, $a - b$"


@needs_tex
@pytest.mark.parametrize("venue", ["lncs", "ieee", "acm"])
def test_pgf_uses_the_documents_font_and_compiles(data, tmp_path, venue):
    spec = FigureSpec(venue=venue, formats=["pgf"], panels=[Panel(title="f_1 & f_2")])
    pgf = render(spec, data)
    assert pgf == render(spec, data)
    assert b"%% Creator: Matplotlib, PGF backend" in pgf
    assert b"\\fontfamily{\\familydefault}" in pgf  # the document's, not ours
    (tmp_path / "figure.pgf").write_bytes(pgf)
    compile_tex(tmp_path, "figure.pgf", "\\usepackage{pgf}")


@pytest.fixture(scope="module")
def tex_files(data):
    return pgfplots(FigureSpec(venue="ieee"), data, "ecdf")


def test_pgfplots_writes_a_table_and_a_picture(tex_files):
    assert set(tex_files) == {"ecdf.tex", "ecdf.csv"}
    rows = tex_files["ecdf.csv"].decode().splitlines()
    assert rows[0] == "series,x,y"
    table = np.array([r.split(",") for r in rows[1:]], dtype=float)
    assert sorted(set(table[:, 0])) == list(range(len(ALGORITHMS)))
    best = table[table[:, 0] == 0]  # highest final value first
    assert best[-1, 2] == max(table[:, 2]) and np.all(np.diff(best[:, 1]) >= 0)


def test_pgfplots_matches_the_figure(tex_files):
    tex = tex_files["ecdf.tex"].decode()
    assert tex.count("\\addplot[") == 2 * len(ALGORITHMS)  # lines, markers
    assert "xmode=log" in tex and "ymode=log" not in tex
    assert "\\log_{10}$(\\# f-evals / dimension)" in tex
    assert "dash pattern=on 3.7bp off 1.6bp" in tex  # matplotlib's dashed, width 1
    assert "color={rgb,255:red,0;green,114;blue,178}" in tex  # first palette colour
    assert "\\fontsize{8}{9.6}" in tex  # IEEE figure captions
    labels = re.findall(r"\{(CMA-ES|DE|GA|PSO|RS)\};", tex)
    assert labels == ["CMA-ES", "DE", "GA", "PSO", "RS"]  # by final value
    assert "fontfamily" not in tex  # the document's font


def test_pgfplots_options(data):
    spec = FigureSpec(
        legend=Legend(mode="box", loc="upper left"),
        panels=[Panel(x=Axis(ticks="plain", grid="both"), title="f1")],
        series={"DE": Series(name="D_E", linestyle=":", linewidth=2)},
    )
    tex = pgfplots(spec, data)["figure.tex"].decode()
    assert "legend pos=north west" in tex and "\\addlegendentry{D\\_E}" in tex
    assert "xminorgrids" in tex and "title={f1}" in tex
    assert "line width=2bp, line cap=butt, dash pattern=on 2bp" in tex
    assert "\\draw" not in tex  # no direct labels


@needs_tex
@pytest.mark.parametrize(
    "spec",
    [
        FigureSpec(venue="acm"),
        FigureSpec(
            legend=Legend(mode="outside"), panels=[Panel(x=Axis(ticks="power"))]
        ),
        FigureSpec(
            panels=[
                Panel(
                    data=Data(by=["algorithm_name", "dimension"]),
                    x=Axis(ticks="plain"),
                )
            ]
        ),
    ],
)
def test_pgfplots_compile(data, tmp_path, spec):
    for name, content in pgfplots(spec, data).items():
        (tmp_path / name).write_bytes(content)
    compile_tex(tmp_path, "figure.tex")


def test_pgfplots_draws_points_as_markers_only():
    spec = FigureSpec(panels=[Panel("fixed_budget", KIND_DATA["fixed_budget"])])
    tex = pgfplots(spec, gallery_runs(spec))["figure.tex"].decode()
    assert tex.count("only marks") == tex.count("\\addplot[") > 0


def test_pgfplots_uses_the_kinds_default_grid(data, monkeypatch):
    kind = KINDS["ecdf"]

    def no_grid(*args, **kwargs):
        plot = kind.plot(*args, **kwargs)
        return replace(plot, x={**plot.x, "grid": "none"}, y={**plot.y, "grid": "both"})

    monkeypatch.setitem(KINDS, "ecdf", replace(kind, plot=no_grid))
    tex = pgfplots(FigureSpec(), data)["figure.tex"].decode()
    assert "xmajorgrids" not in tex and "yminorgrids" in tex
    own = FigureSpec(panels=[Panel(x=Axis(grid="major"))])
    assert "xmajorgrids" in pgfplots(own, data)["figure.tex"].decode()


# every figure kind ---------------------------------------------------------


SPECS = {  # the gallery: each figure kind, the atlas and the element model
    name: spec
    for name, spec in gallery_specs().items()
    if name.startswith("kind-") or name == "ecdf-panels-highlight"
}


def plotted(spec: FigureSpec, runs) -> list[Plot]:
    with style(spec):
        return _prepare(spec, runs)[0]


def read_table(files: dict, name: str) -> dict[str, np.ndarray]:
    head, *rows = files[name].decode().splitlines()
    values = np.array([r.split(",") for r in rows], dtype=float).reshape(len(rows), -1)
    return dict(zip(head.split(","), values.T))


def close(a, b):  # the frames are computed afresh: a rounding apart at most
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=0)


def check_table(plot: Plot, table: dict[str, np.ndarray]):
    """The table holds the numbers ``plot`` draws, series by series."""
    mark = plot.mark
    curves = plot.curves
    if mark in ("line", "points"):  # the highest final value first
        curves = sorted(curves, key=lambda c: -c.y[-1])
    assert set(table["series"]) == set(range(len(curves)))
    for i, c in enumerate(curves):
        rows = {k: v[table["series"] == i] for k, v in table.items()}
        if mark in ("line", "points", "bars"):
            close(rows["x"], c.x)
            close(rows["y"], c.y)
            if c.lo is not None and "lo" in rows and not np.isnan(rows["lo"]).all():
                n = len(c.x)
                for k, v in (("lo", c.lo), ("hi", c.hi)):
                    close(rows[k], np.broadcast_to(np.asarray(v, dtype=float), n))
        elif mark == "box":
            close(rows["y"], c.y)
            assert set(rows["x"]) == {c.x[0]}
        elif mark == "violin":
            for k, v in (("y", c.y), ("lo", c.lo), ("hi", c.hi)):
                close(rows[k], v)
            assert set(rows["x"]) == {c.x[0]} and set(rows["mid"]) == {c.mid}
        else:  # cells: four corners, counter-clockwise, of each cell with a value
            r, col = np.nonzero(np.isfinite(c.z))
            assert len(rows["cell"]) == 4 * len(r)
            ids = rows["cell"].reshape(-1, 4)[:, 0]
            assert list(ids) == list(r * c.z.shape[1] + col)
            close(rows["z"].reshape(-1, 4), np.repeat(c.z[r, col], 4).reshape(-1, 4))
            x, y = (rows[k].reshape(-1, 4) for k in "xy")
            close(x[:, 0], c.x[col])
            close(x[:, 1], c.x[col + 1])
            close(y[:, 0], c.y[r])
            close(y[:, 2], c.y[r + 1])


@pytest.mark.parametrize("name", SPECS)
def test_pgfplots_csv_holds_the_plotted_numbers(name):
    spec = SPECS[name]
    runs = gallery_runs(spec) if name != "kind-atlas" else sample_data()
    files = pgfplots(spec, runs)
    plots = plotted(spec, runs)
    tables = (
        ["figure.csv"]
        if len(plots) == 1
        else [f"figure-p{i}.csv" for i in range(len(plots))]
    )
    assert sorted(files) == sorted(["figure.tex", *tables])
    for plot, table in zip(plots, tables):
        check_table(plot, read_table(files, table))


def test_the_gallery_covers_every_mark():
    marks = {
        p.mark
        for name in SPECS
        for p in plotted(SPECS[name], gallery_runs(SPECS[name]))
    }
    assert marks >= {"line", "points", "box", "violin", "cells", "bars"}


@pytest.fixture
def two_cells(monkeypatch):
    """A kind with cells of two series, one diverging, and bars with errors."""
    e = np.arange(5) - 0.5
    a, b = np.full((4, 4), np.nan), np.full((4, 4), np.nan)
    a[:2], a[1, 1], b[2:] = 0.8, -0.5, 0.4
    kind = KINDS["ecdf"]

    def plot(panel, frame):
        if panel.title == "bars":
            return Plot(
                [
                    Curve("A", np.array([0]), np.array([1.0]), 0.8, 1.3),  # type: ignore[arg-type]
                    Curve("B", np.array([1]), np.array([0.5])),
                ],
                mark="bars",
                legend=False,
            )
        return Plot(
            [Curve("A", e, e, z=a), Curve("B", e, e, z=b)], mark="cells", fmt="{:.1f}"
        )

    monkeypatch.setitem(
        KINDS, "ecdf", replace(kind, plot=plot, frame=lambda p, r: r, columns=())
    )


@pytest.mark.parametrize("title", ["cells", "bars"])
def test_pgfplots_tables_of_several_series_and_errors(two_cells, title):
    spec = FigureSpec(panels=[Panel("ecdf", Data(), title=title)])
    runs = sample_data()
    files = pgfplots(spec, runs)
    check_table(plotted(spec, runs)[0], read_table(files, "figure.csv"))
    tex = files["figure.tex"].decode()
    if title == "bars":
        assert "error bars/y explicit" in tex and tex.count("\\addplot[ybar") == 2
    else:  # a patch per series, each selecting its rows; the diverging map has 3 colours
        assert tex.count("patch type=rectangle") == 2
        assert tex.count("rgb255=") == 3 + 2


def test_pgfplots_constructs():
    def tex(kind, **options):
        spec = FigureSpec(panels=[Panel(kind, KIND_DATA[kind])], **options)
        return pgfplots(spec, gallery_runs(spec))["figure.tex"].decode()

    assert "boxplot prepared" in tex("box") and "usepgfplotslibrary{statistics}" in tex(
        "box"
    )
    assert "fill between" in tex("convergence")
    assert "-- cycle" in tex("violin") and "\\addplot[ybar" in tex("shapley")
    assert "xtick={0,1,2,3,4}" in tex("shapley")  # the groups name the ticks
    assert "y dir=reverse" in tex("pairwise_tests")  # the first group on top
    cells = tex("pairwise_tests")
    assert "patch type=rectangle" in cells and "point meta min=0" in cells
    assert "axis on top" in cells and "{0.00}" in cells  # the values in the cells
    assert "point meta min=0" in tex("eaf_difference")  # not diverging
    assert "\\addlegendimage" in tex("target_budget")  # the legend of the cells


def test_pgfplots_annotations_and_panels():
    spec = SPECS["ecdf-panels-highlight"]
    files = pgfplots(spec, sample_data())
    assert sorted(files) == ["figure-p0.csv", "figure-p1.csv", "figure.tex"]
    tex = files["figure.tex"].decode()
    assert "\\begin{groupplot}" in tex and tex.count("\\nextgroupplot") == 2
    assert "group size=2 by 1" in tex and "horizontal sep=" in tex
    assert "title={(a) $d$ = 5}" in tex and "title style={at={(0,1)}" in tex
    assert "{half}" in tex and "{PSO restarts}" in tex  # the line and the arrow
    assert "\\draw[->" in tex and "dash pattern=" in tex
    assert tex.count("yticklabels={}") == 1  # shared with the panel at its left
    assert "usepgfplotslibrary{groupplots}" in tex.splitlines()[0]


def test_pgfplots_shares_one_legend_below_the_panels():
    tex = pgfplots(atlas(FigureSpec(), sample_data()), sample_data())[
        "figure.tex"
    ].decode()
    assert tex.count("\\nextgroupplot") == 4 and "vertical sep=" in tex
    assert tex.count("xticklabels={}") == 2  # the top row
    assert "legend to name=figure-legend" in tex and tex.count("\\addlegendimage") == 5
    assert "\\pgfplotslegendfromname{figure-legend}" in tex
    assert "\\addlegendentry" in tex and tex.count("xlabel={}") == 2


def test_pgfplots_annotations_stay_inside_the_axes():
    notes = [
        Annotation("line", "out", x=1e9),
        Annotation("region", "in", y=0.2, y2=5),
        Annotation("text", "here", x=2, y=0.3),
    ]
    spec = FigureSpec(panels=[Panel(x=Axis(lim=[1, 100]), annotations=notes)])
    tex = pgfplots(spec, sample_data())["figure.tex"].decode()
    assert "line width=0.8bp" not in tex and "\\fill" in tex and "{here}" in tex


@needs_tex
@pytest.mark.parametrize("name", SPECS)
def test_pgfplots_every_figure_kind_compiles(tmp_path, name):
    spec = SPECS[name]
    for file, content in pgfplots(spec, gallery_runs(spec)).items():
        (tmp_path / file).write_bytes(content)
    compile_tex(tmp_path, "figure.tex")


@needs_tex
def test_pgfplots_compiles_log_axes_legends_and_unicode(tmp_path):
    specs = [
        FigureSpec(
            legend=Legend(mode="box", loc="lower left"),
            panels=[Panel("ert", KIND_DATA["ert"])],
        ),
        FigureSpec(
            layout=Layout(columns=2, labels="letters"),
            legend=Legend(mode="outside"),
            panels=[
                Panel("box", KIND_DATA["box"]),
                Panel("violin", KIND_DATA["violin"]),
            ],
        ),
    ]
    for k, spec in enumerate(specs):
        folder = tmp_path / str(k)
        folder.mkdir()
        for file, content in pgfplots(spec, gallery_runs(spec)).items():
            (folder / file).write_bytes(content)
        compile_tex(folder, "figure.tex")
