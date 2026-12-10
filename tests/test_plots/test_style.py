"""The house style of the plots (``iohinspector.plots.style``): scoped settings,
Inter, labels in words, group looks, legends, the colour scales, and that an
explicit argument wins."""

import io
import os
import subprocess  # nosec B404  # runs a plot in a child Python with a test backend
import sys
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest
from matplotlib.colors import to_hex
from matplotlib.font_manager import findfont

from iohinspector.fonts import FOLDER
from iohinspector.indicators import HyperVolume
from iohinspector.plots import (
    plot_attractor_network,
    plot_eaf_diffs,
    plot_eaf_pareto,
    plot_eaf_single_objective,
    plot_ecdf,
    plot_heatmap_single_run,
    plot_indicator_over_time,
    plot_paretofronts_2d,
    plot_robustrank_changes,
    plot_robustrank_over_time,
    plot_single_function_fixed_budget,
    plot_single_function_fixed_target,
    plot_tournament_ranking,
    style,
)

mpl.use("Agg")


def _runs(algorithms=("A", "B", "C"), n_runs=4) -> pl.DataFrame:
    """Runs whose best value falls as 10 rate^log2(evaluations), a rate per
    algorithm; no randomness."""
    rows = []
    for a, name in enumerate(algorithms):
        for r in range(n_runs):
            for e in (1, 2, 4, 8, 16, 32, 64):
                value = 10 * (0.6 + 0.05 * a) ** np.log2(e) * (1 + 0.1 * r)
                rows.append(
                    (f"{name}{r}", name, 1, e, float(value), e / 64, 1 - e / 64)
                )
    schema = ["run_id", "algorithm_name", "function_id", "evaluations", "raw_y"]
    runs = pl.DataFrame(rows, schema=[*schema, "x0", "x1"], orient="row")
    return runs.with_columns(function_name=pl.lit("f1"))


RUNS = _runs()
FRONTS = pl.DataFrame(
    {
        "raw_y": [0.1, 0.5, 0.9, 0.2, 0.5, 0.9, 0.3, 0.6, 0.9],
        "F2": [0.9, 0.5, 0.2, 0.8, 0.4, 0.1, 0.7, 0.4, 0.1],
        "algorithm_name": ["A"] * 3 + ["B"] * 3 + ["C"] * 3,
        "evaluations": [1, 2, 3] * 3,
        "run_id": [1] * 3 + [2] * 3 + [3] * 3,
        "function_id": [1] * 9,
    }
)
DIFF1 = pl.DataFrame({"x": [1, 2, 3], "y": [10, 8, 6], "run_id": [1, 1, 1]})
DIFF2 = pl.DataFrame({"x": [1, 2, 3], "y": [9, 7, 5], "run_id": [2, 2, 2]})
RANKS = pl.DataFrame(
    {
        "algorithm_name": ["A"] * 9 + ["B"] * 9,
        "evaluations": [1, 10, 100] * 6,
        "f1": [0.8, 1.5, 0.7, 1.0, 1.6, 0.9, 0.9, 1.4, 0.8]
        + [1.0, 0.7, 1.2, 1.2, 0.8, 1.3, 1.1, 0.6, 1.1],
        "f2": [1.0, 2.0, 0.9, 1.2, 2.1, 1.1, 1.1, 2.2, 1.0]
        + [1.3, 0.8, 1.4, 1.5, 0.9, 1.5, 1.4, 0.7, 1.3],
        "run_id": [i // 3 for i in range(18)],
        "function_id": [1] * 18,
    }
)
HV = HyperVolume(reference_point=[5.0, 5.0])
CALLS = {
    "ecdf": lambda: plot_ecdf(RUNS),
    "fixed_budget": lambda: plot_single_function_fixed_budget(RUNS),
    "fixed_target": lambda: plot_single_function_fixed_target(RUNS),
    "eaf_single": lambda: plot_eaf_single_objective(RUNS),
    "eaf_pareto": lambda: plot_eaf_pareto(FRONTS, "raw_y", "F2"),
    "eaf_diffs": lambda: plot_eaf_diffs(DIFF1, DIFF2, "x", "y"),
    "heatmap": lambda: plot_heatmap_single_run(
        RUNS.filter(pl.col("run_id") == "A0"),
        vars=["x0", "x1"],
        var_mins=[0, 0],
        var_maxs=[1, 1],
    ),
    "attractor": lambda: plot_attractor_network(RUNS, beta=1),
    "fronts": lambda: plot_paretofronts_2d(FRONTS),
    "indicator": lambda: plot_indicator_over_time(
        FRONTS, indicator=HV, eval_min=1, eval_max=3, eval_steps=3
    ),
    "tournament": lambda: plot_tournament_ranking(
        RUNS.filter(pl.col("evaluations") == 64), nrounds=2
    ),
    "robustrank_over_time": lambda: plot_robustrank_over_time(
        RANKS, ["f1", "f2"], [1, 10, 100], HV
    ),
    "robustrank_changes": lambda: plot_robustrank_changes(
        RANKS, ["f1", "f2"], [1, 10, 100], HV
    ),
}


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _call(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CALLS[name]()


@pytest.mark.parametrize("name", CALLS)
def test_every_plot_leaves_rcparams_alone(name):
    """The house style is a scoped rc_context: the global settings are the same
    after every public plot call, and no colormap is registered."""
    before = dict(mpl.rcParams)
    colormaps = set(mpl.colormaps)
    _call(name)
    assert dict(mpl.rcParams) == before
    assert set(mpl.colormaps) == colormaps


@pytest.mark.parametrize("name", CALLS)
def test_no_default_title_and_text_in_inter(name):
    """No plot sets a title (the robust ranking's panels name their budgets); its
    text is drawn in the bundled Inter, also when the figure is drawn after the
    call, outside the house style."""
    ax = np.ravel(_call(name)[0])[0]
    ax.get_figure().canvas.draw()
    if name != "robustrank_over_time":
        assert all(not ax.get_title(loc=loc) for loc in ("left", "center", "right"))
    for text in [ax.xaxis.label, *ax.get_yticklabels()]:
        assert Path(findfont(text.get_fontproperties())).parent == FOLDER
    tick = ax.get_yticklabels()[0]
    assert tick.get_fontsize() == style.SMALL
    assert to_hex(tick.get_color()) == style.MUTED.lower()


def test_labels_in_words():
    """Axis labels are words, not column names."""
    labels = {
        "ecdf": ("Function evaluations", "Fraction of (run, target) pairs reached"),
        "fixed_budget": ("Function evaluations", "Best-so-far value (geometric mean)"),
        "fixed_target": ("Target value (better →)", "ERT (evaluations)"),
        "eaf_single": ("Function evaluations", "Best-so-far value"),
        "fronts": ("Objective 1", "Objective 2"),
        "indicator": ("Function evaluations", "Hypervolume"),
        "tournament": ("Elo rating (± deviation)", ""),
        "robustrank_changes": ("Budget (evaluations)", "Rank"),
    }
    for name, (x, y) in labels.items():
        ax = _call(name)[0]
        assert (ax.get_xlabel(), ax.get_ylabel()) == (x, y), name


def test_each_group_has_a_colour_line_style_and_marker_by_name():
    """Group i of the sorted names gets slot i of the palette, line styles and
    markers; the labels name the groups at the lines' ends, no legend box."""
    ax, _ = plot_single_function_fixed_budget(RUNS.reverse())
    looks = [
        (to_hex(line.get_color()), line.get_linestyle(), line.get_marker())
        for line in ax.lines
    ]
    assert looks == [
        (style.PALETTE[0].lower(), "-", "o"),
        (style.PALETTE[1].lower(), "--", "s"),
        (style.PALETTE[2].lower(), ":", "^"),
    ]
    assert ax.get_legend() is None
    assert sorted(t.get_text() for t in ax.texts) == ["A", "B", "C"]


def test_many_groups_get_a_legend_of_their_names():
    """Past six groups the names go to a legend right of the axes, with no title
    and no seaborn sub-headers."""
    ax, _ = plot_ecdf(_runs(tuple("ABCDEFG"), n_runs=1))
    legend = ax.get_legend()
    assert [t.get_text() for t in legend.get_texts()] == list("ABCDEFG")
    assert not legend.get_title().get_text()
    assert not ax.texts


def test_several_measures_have_a_line_style_each():
    """With two measures, line style tells the measures apart (second legend) and
    the y label names no single measure."""
    ax, _ = plot_single_function_fixed_budget(RUNS, measures=["mean", "median"])
    assert ax.get_ylabel() == "Best-so-far value"
    assert {line.get_linestyle() for line in ax.lines} == {"-", "--"}
    boxes = [a for a in ax.artists if isinstance(a, mpl.legend.Legend)]
    assert [t.get_text() for t in boxes[0].get_texts()] == ["mean", "median"]


def test_explicit_arguments_beat_the_house_style():
    """title, labels, size, grid, scale, colours and the legend box all win."""
    args = {
        "title": "Mine",
        "xlabel": "x",
        "figsize": (3, 2),
        "grid": False,
        "yscale": "log",
        "line_colors": {"A": "#ff0000"},
        "legend": True,
        "legend_loc": "upper right",
    }
    ax, _ = plot_ecdf(RUNS, plot_args=args)
    assert ax.get_title(loc="left") == "Mine"
    assert ax.get_xlabel() == "x"
    assert tuple(ax.get_figure().get_size_inches()) == (3, 2)
    assert not any(line.get_visible() for line in ax.get_xgridlines())
    assert ax.get_yscale() == "log"
    assert to_hex(ax.lines[0].get_color()) == "#ff0000"
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["A", "B", "C"]


def test_given_axes_keep_their_figure():
    """With ``ax=`` the plot draws there and leaves the figure's size and layout."""
    fig, ax = plt.subplots(figsize=(3, 2))
    out, _ = plot_single_function_fixed_target(RUNS, ax=ax)
    assert out is ax
    assert tuple(fig.get_size_inches()) == (3, 2)
    assert fig.get_layout_engine() is None


def test_house_style_off_uses_matplotlibs_settings():
    """``house_style=False``: no scoped settings, a plain legend."""
    ax, _ = plot_ecdf(RUNS, plot_args={"house_style": False})
    assert Path(findfont(ax.xaxis.label.get_fontproperties())).parent != FOLDER
    assert ax.get_legend() is not None


def test_ecdf_fraction_axis_is_linear_from_0_to_1():
    """The fraction axis is linear 0-1 whatever ``scale_f_log`` (a target
    setting) says."""
    ax, _ = plot_ecdf(RUNS, scale_f_log=True)
    assert ax.get_yscale() == "linear"
    assert ax.get_ylim() == (0, 1)
    ticks = [t for t in ax.get_yticks() if -1e-9 <= t <= 1 + 1e-9]
    assert ticks == pytest.approx([0, 0.2, 0.4, 0.6, 0.8, 1])


def test_eaf_difference_cells_use_the_colour_bars_scale():
    """The cells' colours come from the colour bar's norm, centred on 0 with
    symmetric limits."""
    ax, rects = plot_eaf_diffs(DIFF1, DIFF2, "x", "y")
    ax.get_figure().canvas.draw()
    cells = ax.collections[0]
    norm = cells.norm
    assert norm.vcenter == 0
    assert norm.halfrange == np.abs(rects["eaf_diff"]).max()
    values = cells.get_array()
    assert np.allclose(cells.get_facecolors(), cells.cmap(norm(values)))
    assert 0 not in values  # equal attainment stays white
    cbar = ax.get_figure().axes[-1]
    assert cbar.get_ylabel() == "EAF difference in runs"
    notes = [t.get_text() for t in cbar.texts]
    assert notes == ["first attains more", "second attains more"]


def test_eaf_single_bands_are_coloured_by_their_level():
    """With 4 runs the bands are attained by 1/4 ... 4/4 of them; the colour bar
    steps through those levels, white for none."""
    ax, _ = plot_eaf_single_objective(RUNS.filter(pl.col("algorithm_name") == "A"))
    cmap, norm = style.levels(4)
    expected = {to_hex(cmap(norm(k / 4))) for k in range(1, 5)}
    assert {to_hex(p.get_facecolor()) for p in ax.patches} == expected
    assert to_hex(cmap(norm(0))) == to_hex(style.SEQUENTIAL(0.12))
    low, high = ax.get_ylim()
    values = RUNS.filter(pl.col("algorithm_name") == "A")["raw_y"]
    assert (low, high) == pytest.approx((values.min() / 2, values.max()))


def test_tournament_is_a_dot_plot_best_on_top():
    """Ratings on x, the names on y, sorted with the highest on top."""
    ax, ratings = plot_tournament_ranking(
        RUNS.filter(pl.col("evaluations") == 64), nrounds=2
    )
    names = [t.get_text() for t in ax.get_yticklabels()]
    best_first = ratings.sort("Rating", descending=True)["algorithm_name"].to_list()
    assert names[::-1] == best_first


def test_rank_changes_keep_a_colour_per_algorithm():
    """One line per algorithm in its own look, at its rank (1 on top); its name at
    both ends."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ax, comparisons = plot_robustrank_changes(RANKS, ["f1", "f2"], [1, 10, 100], HV)
    assert len(ax.lines) == 2
    assert len({to_hex(line.get_color()) for line in ax.lines}) == 2
    for line, name in zip(ax.lines, ["A", "B"]):
        ranks = [
            list(c.get_ranking().index).index(name) + 1 for c in comparisons.values()
        ]
        assert list(line.get_ydata()) == ranks
    assert ax.yaxis_inverted()
    assert sorted(t.get_text() for t in ax.texts) == ["A", "A", "B", "B"]


def test_robustrank_over_time_rows_mean_the_same_algorithm_in_every_panel():
    """The rows keep one order across the panels; the legend names the interval."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        axes, comparison, _ = plot_robustrank_over_time(
            RANKS, ["f1", "f2"], [1, 10, 100], HV
        )
    intervals = comparison.get_confidence_intervals()
    best_first = intervals.xs(100, level=1)["median"].sort_values(ascending=False)
    names = [t.get_text() for t in axes[0].get_yticklabels()]  # top to bottom
    assert names == list(best_first.index)  # the hypervolume is maximised
    for ax, budget in zip(axes, [1, 10, 100]):
        medians = intervals.xs(budget, level=1)["median"]
        assert list(ax.lines[0].get_xdata()) == list(medians.loc[names])
        assert ax.get_title(loc="left") == f"{budget} evaluations"
    texts = [t.get_text() for t in axes[0].get_figure().legends[0].get_texts()]
    assert texts == ["Median", "95% confidence interval"]


def test_saved_files_carry_inter(tmp_path):
    """A file the plot saves embeds Inter: TrueType in PDF, glyph outlines in SVG."""
    plot_ecdf(RUNS, file_name=tmp_path / "ecdf.pdf")
    plot_ecdf(RUNS, file_name=tmp_path / "ecdf.svg")
    pdf = (tmp_path / "ecdf.pdf").read_bytes()
    assert b"Inter-Regular" in pdf and b"/FontFile2" in pdf
    assert b'id="Inter-Regular-' in (tmp_path / "ecdf.svg").read_bytes()
    png = io.BytesIO()
    plot_ecdf(RUNS)[0].get_figure().savefig(png, format="png")
    assert png.getvalue().startswith(b"\x89PNG")


def test_a_backend_loaded_by_the_first_plot_keeps_its_settings(tmp_path):
    """pyplot loads its backend with the first figure, and IPython's inline backend
    turns interactive mode on as it loads, which a notebook needs to show the
    figures; the house style must not undo that on leaving its rc context."""
    (tmp_path / "loads_interactive.py").write_text(
        "import matplotlib\n"
        "from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas\n"
        "matplotlib.interactive(True)\n"
    )
    code = (
        "import matplotlib, polars as pl\n"
        "from iohinspector.plots import plot_single_function_fixed_budget\n"
        "assert not matplotlib.is_interactive()\n"
        "data = pl.DataFrame({'run_id': [1, 1], 'algorithm_name': ['A', 'A'],\n"
        "                     'evaluations': [1, 2], 'raw_y': [2.0, 1.0]})\n"
        "plot_single_function_fixed_budget(data)\n"
        "assert matplotlib.is_interactive()\n"
    )
    env = {
        **os.environ,
        "MPLBACKEND": "module://loads_interactive",
        "PYTHONPATH": str(tmp_path),
    }
    subprocess.run([sys.executable, "-c", code], check=True, env=env)  # nosec B603
