"""Fixes after 0.4.0 (WP I41): the direction of optimisation comes from the runs
(#67), ``add_folder`` opens a converted dataset (#68) and ``Epsilon`` takes a
reference set (#69)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest
from moocore import epsilon_additive, epsilon_mult

from iohinspector import DataManager
from iohinspector.convert import convert
from iohinspector.direction import resolve_maximization
from iohinspector.figures import Data, FigureSpec, Panel, panel_frames
from iohinspector.indicators.anytime import Epsilon
from iohinspector.metrics import (
    aggregate_convergence,
    aggregate_running_time,
    get_ecdf_auc,
    get_fixed_budget_ecdf,
    get_value_sample,
)
from iohinspector.plots import plot_ecdf

# three runs of a maximisation problem: A starts low and climbs to 9, B stays at 5
ROWS = [
    ("A", 1, 1.0),
    ("A", 10, 6.0),
    ("A", 20, 9.0),
    ("A", 1, 2.0),
    ("A", 10, 4.0),
    ("A", 20, 7.0),
    ("B", 1, 5.0),
    ("B", 10, 5.0),
    ("B", 20, 5.0),
]
MAPPING = {
    "evaluations": "evals",
    "value": "f",
    "run_by": ["alg", "seed"],
    "fields": {
        "algorithm_name": "alg",
        "function_id": {"constant": 1},
        "dimension": {"constant": 2},
        "maximization": {"constant": True},
        "optimum": {"constant": 10.0},
    },
}


def write_source(tmp_path, maximization=True):
    path = tmp_path / "runs.csv"
    seeds = {"A": 0, "B": 2}
    lines = ["alg,seed,evals,f"]
    for i, (alg, e, f) in enumerate(ROWS):
        lines.append(f"{alg},{seeds[alg] + i // 3 % 2 if alg == 'A' else 2},{e},{f}")
    path.write_text("\n".join(lines) + "\n")
    mapping = {**MAPPING, "fields": {**MAPPING["fields"]}}
    mapping["fields"]["maximization"] = {"constant": maximization}
    return path, mapping


@pytest.fixture
def runs(tmp_path):
    path, mapping = write_source(tmp_path)
    manager = DataManager()
    manager.add_folder(path, mapping=mapping)
    return manager.load(include_meta_data=True)


def explicit(frame, maximization):
    return frame.drop("maximization"), maximization


def test_column_is_used_by_default(runs):
    assert runs["maximization"].all()
    plain = runs.drop("maximization")
    assert get_ecdf_auc(runs).equals(get_ecdf_auc(plain, maximization=True))
    assert get_ecdf_auc(runs).sort("algorithm_name")["auc"].to_list() != (
        get_ecdf_auc(plain).sort("algorithm_name")["auc"].to_list()
    )
    kwargs = {"targets": [5.0], "by": ["algorithm_name"]}
    ert = aggregate_running_time(runs, **kwargs)
    assert ert.equals(aggregate_running_time(plain, maximization=True, **kwargs))
    row = ert.filter(algorithm_name="A")
    assert row["n_success"].to_list() == [2] and row["ERT"].to_list() == [
        pytest.approx(15.0)
    ]
    # the minimisation reading is the other way round
    wrong = aggregate_running_time(plain, **kwargs).filter(algorithm_name="B")
    assert wrong["n_success"].to_list() == [1]


def test_other_metrics_and_plots_follow_the_column(runs):
    plain = runs.drop("maximization")
    for metric in (aggregate_convergence, get_fixed_budget_ecdf):
        assert metric(runs).equals(metric(plain, maximization=True))
    sample = get_value_sample(runs, [10], by=["algorithm_name"])
    assert sample.equals(
        get_value_sample(plain, [10], by=["algorithm_name"], maximization=True)
    )
    ax, ax2 = (plt.figure().add_subplot() for _ in range(2))
    plot_ecdf(runs, ax=ax)
    plot_ecdf(plain, maximization=True, ax=ax2)
    drawn = [line.get_ydata().tolist() for line in ax.get_lines()]
    assert drawn and drawn == [line.get_ydata().tolist() for line in ax2.get_lines()]
    plt.close("all")


def test_explicit_value_overrides_the_column(runs):
    plain = runs.drop("maximization")
    assert get_ecdf_auc(runs, maximization=False).equals(get_ecdf_auc(plain))
    minimised = runs.with_columns(maximization=pl.lit(False))
    assert get_ecdf_auc(minimised).equals(get_ecdf_auc(plain))


def test_no_column_minimises(runs):
    plain = runs.drop("maximization")
    assert resolve_maximization(plain) is False
    assert resolve_maximization(plain, True) is True
    assert resolve_maximization(runs) is True
    assert resolve_maximization(runs, False) is False


def test_mixed_column_raises(runs):
    mixed = runs.with_columns(
        maximization=pl.col("algorithm_name") == "A"
    )  # A maximises, B minimises
    with pytest.raises(ValueError, match="mixed"):
        get_ecdf_auc(mixed)
    with pytest.raises(ValueError, match="mixed"):
        aggregate_running_time(mixed, targets=[5.0])
    # an explicit direction needs no column
    get_ecdf_auc(mixed, maximization=True)


def test_figures_follow_the_column(runs):
    spec = FigureSpec(panels=[Panel("ecdf", Data())])
    plain = runs.drop("maximization")
    frames = panel_frames(spec, runs)
    expect = panel_frames(
        FigureSpec(panels=[Panel("ecdf", Data(maximization=True))]), plain
    )
    assert frames[0].equals(expect[0])
    # explicit False overrides
    frames = panel_frames(
        FigureSpec(panels=[Panel("ecdf", Data(maximization=False))]), runs
    )
    assert not frames[0].equals(expect[0])


# --------------------------------------------------------------------- #68


def test_add_folder_opens_a_converted_dataset(tmp_path):
    path, mapping = write_source(tmp_path)
    out = tmp_path / "ds"
    convert(path, out, mapping=mapping)
    via_folder, via_dataset = DataManager(), DataManager()
    via_folder.add_folder(out)
    via_dataset.add_dataset(out)
    assert via_folder.n_runs == via_dataset.n_runs == 3
    assert via_folder.load().equals(via_dataset.load())
    # a source still needs its reader options
    source = DataManager()
    source.add_folder(path, mapping=mapping)
    assert source.n_runs == 3


# --------------------------------------------------------------------- #69

FRONT = np.array([[0.2, 0.9], [0.5, 0.5], [0.9, 0.2]])
REFERENCE = np.array([[0.1, 0.8], [0.4, 0.4], [0.8, 0.1], [0.3, 0.6]])


@pytest.mark.parametrize(
    "version, moocore",
    [("additive", epsilon_additive), ("multiplicative", epsilon_mult)],
)
def test_epsilon_with_a_reference_set(version, moocore):
    indicator = Epsilon(REFERENCE, version=version)
    assert not indicator.clip
    assert indicator._value(FRONT) == pytest.approx(moocore(FRONT, ref=REFERENCE))
    group = pl.DataFrame(
        {
            "evaluations": [1, 2, 3],
            "raw_y": FRONT[:, 0],
            "F2": FRONT[:, 1],
        }
    )
    out = indicator(group, ["raw_y", "F2"], [3])
    assert out[indicator.var_name][0] == pytest.approx(moocore(FRONT, ref=REFERENCE))


def test_epsilon_with_one_reference_point_still_clips():
    indicator = Epsilon([0.6, 0.6])
    assert indicator.clip
    assert Epsilon(np.array([[0.6, 0.6]])).clip
