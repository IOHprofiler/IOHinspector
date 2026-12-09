"""The ECDF's bootstrap band (docs/definitions/ecdf.md, EC-11)."""

import itertools
import json
import os
import subprocess
import sys

import numpy as np
import polars as pl
import pytest

from iohinspector.metrics import bootstrap, get_ecdf, get_ecdf_band
from iohinspector.metrics.bootstrap import _replicates
from iohinspector.targets import get_ecdf_targets

COLUMNS = ["run_id", "function_id", "dimension", "algorithm_name"]


def _ragged(seed, n=5, algorithm="A", function_id=1, dimension=2, first=0):
    """``n`` runs of one pair with random values at evaluations 1..L_i, L_i random,
    so that runs stop at different budgets and restarts matter."""
    rng = np.random.default_rng(seed)
    rows = [
        (
            first + i,
            function_id,
            dimension,
            algorithm,
            e,
            float(10 ** rng.uniform(-3, 2)),
        )
        for i in range(n)
        for e in range(1, int(rng.integers(3, 13)) + 1)
    ]
    return pl.DataFrame(rows, schema=[*COLUMNS, "evaluations", "raw_y"], orient="row")


# two groups on two pairs (in dimensions 2 and 3), 5 or 6 runs per run set
DATA = pl.concat(
    [
        _ragged(1, 5, "A", 1, 2, 0),
        _ragged(2, 6, "A", 2, 3, 10),
        _ragged(3, 5, "B", 1, 2, 20),
        _ragged(4, 5, "B", 2, 3, 30),
    ]
)
X = np.array([1.0, 2, 3, 5, 8, 12, 20, 35, 60, 100])


def _resampled(data, runs, counts):
    """The runs drawn in one replicate, each copy a run of its own; new run ids
    keep the order of the original runs (by final value, then run id)."""
    parts = [
        data.filter(run_id=run_id).with_columns(run_id=pl.lit(1000 * i + copy))
        for i, (run_id, count) in enumerate(zip(runs["run_id"], counts))
        for copy in range(count)
    ]
    return pl.concat(parts)


@pytest.mark.parametrize(
    "options",
    [
        {"stopped": "carry_forward"},
        {"stopped": "restart"},
        {"stopped": "restart", "maximization": True},
        {"stopped": "restart", "continuous": True},
        {"stopped": "restart", "divide_by_dimension": True},
        {"stopped": "carry_forward", "continuous": True, "scale_f_log": False},
        {"stopped": "restart", "equal": True},
        {"stopped": "restart", "equal": True, "continuous": True},
    ],
)
def test_each_replicate_is_the_ecdf_of_the_resampled_runs(options):
    # EC-11: the plug-in bootstrap of get_ecdf, restarts drawn from the resample;
    # with equal budgets (evals_used) the replicates share their restart draws
    data = DATA
    if options.pop("equal", False):
        data = DATA.with_columns(evals_used=pl.lit(15, pl.Int64))
    targets = get_ecdf_targets(data, n=6, fval_var="raw_y")
    x = X / 3 if options.get("divide_by_dimension") else X
    by = ["algorithm_name"]
    replicates = _replicates(data, targets, by, x, 6, seed=7, **options)
    assert replicates.values.shape == (6, 2, x.size)
    assert replicates.counts.sum(axis=1).tolist() == [21] * 6
    for r in range(6):
        sample = _resampled(data, replicates.runs, replicates.counts[r])
        expected = get_ecdf(sample, targets, by, x_values=x, **options)
        for g, (algorithm,) in enumerate(replicates.groups.rows()):
            values = expected.filter(algorithm_name=algorithm)["ecdf"].to_numpy()
            np.testing.assert_allclose(
                replicates.values[r, g], values, rtol=1e-12, atol=1e-15
            )


def test_batches_of_replicates_change_nothing(monkeypatch):
    options = {"x_values": X, "n_bootstrap": 12}
    band = get_ecdf_band(DATA, **options)
    monkeypatch.setattr(bootstrap, "BATCH", 1)  # one replicate per batch
    np.testing.assert_allclose(
        get_ecdf_band(DATA, **options)["upper"], band["upper"], rtol=1e-12
    )


def test_runs_are_drawn_within_their_run_set():
    replicates = _replicates(
        DATA, get_ecdf_targets(DATA), ["algorithm_name"], X, 50, seed=0
    )
    # the runs in run-set order: A f1 (5), A f2 (6), B f1 (5), B f2 (5)
    sizes = np.cumsum([0, 5, 6, 5, 5])
    for a, b in itertools.pairwise(sizes):
        assert (replicates.counts[:, a:b].sum(axis=1) == b - a).all()
    assert replicates.counts.std(axis=0).min() > 0  # every run is sometimes left out


def test_band_is_the_type_7_quantile_of_the_replicates():
    band = get_ecdf_band(DATA, x_values=X, n_bootstrap=40, level=0.8, seed=3)
    replicates = _replicates(DATA, get_ecdf_targets(DATA), ["algorithm_name"], X, 40, 3)
    lower, upper = np.quantile(replicates.values, [(1 - 0.8) / 2, 1.8 / 2], axis=0)
    for g, (algorithm,) in enumerate(replicates.groups.rows()):
        rows = band.filter(algorithm_name=algorithm)
        np.testing.assert_array_equal(rows["lower"], lower[g])
        np.testing.assert_array_equal(rows["upper"], upper[g])
        expected = get_ecdf(DATA, x_values=X).filter(algorithm_name=algorithm)
        np.testing.assert_array_equal(rows["ecdf"], expected["ecdf"])
    assert band.columns == [
        "algorithm_name",
        "evaluations",
        "ecdf",
        "lower",
        "upper",
        "n_restarted",
    ]
    # nondecreasing in x, within [0, 1]
    for _, rows in band.group_by("algorithm_name"):
        for column in ("lower", "upper"):
            assert (np.diff(rows[column].to_numpy()) >= -1e-12).all()
    assert band["lower"].min() >= 0 and band["upper"].max() <= 1 + 1e-12
    assert (band["lower"] <= band["upper"]).all()


def test_band_does_not_depend_on_the_row_order_or_the_other_groups():
    options = {"x_values": X, "n_bootstrap": 30}
    band = get_ecdf_band(DATA, **options)
    runs = DATA["run_id"].unique().shuffle(seed=1).to_list()
    shuffled = pl.concat([DATA.filter(run_id=r) for r in runs])
    other = get_ecdf_band(shuffled, **options)
    # the band exactly; get_ecdf itself sums in row order (to 1 ulp)
    assert other.drop("ecdf").equals(band.drop("ecdf"))
    np.testing.assert_allclose(other["ecdf"], band["ecdf"], rtol=1e-12)
    # alone, with the same targets
    targets = get_ecdf_targets(DATA)
    alone = get_ecdf_band(DATA.filter(algorithm_name="A"), targets, **options)
    with_b = get_ecdf_band(DATA, targets, **options).filter(algorithm_name="A")
    assert alone.drop("ecdf").equals(with_b.drop("ecdf"))
    assert get_ecdf_band(DATA, **options, seed=1)["lower"].to_list() != (
        band["lower"].to_list()
    )


def test_band_is_the_same_in_another_process(tmp_path):
    # the draws are seeded per run set by a digest of its key, not by hash()
    DATA.write_parquet(tmp_path / "data.parquet")
    script = (
        "import json, sys, polars as pl\n"
        "from iohinspector.metrics import get_ecdf_band\n"
        "data = pl.read_parquet(sys.argv[1])\n"
        "band = get_ecdf_band(data, x_values=[2, 8, 35], n_bootstrap=25)\n"
        "print(json.dumps(band['lower'].to_list() + band['upper'].to_list()))\n"
    )
    env = {**os.environ, "PYTHONHASHSEED": "123"}
    out = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "data.parquet")],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    band = get_ecdf_band(DATA, x_values=[2, 8, 35], n_bootstrap=25)
    assert json.loads(out.stdout) == band["lower"].to_list() + band["upper"].to_list()


def test_band_has_zero_width_where_every_replicate_agrees():
    targets = pl.DataFrame({"function_id": 1, "dimension": 2, "target": [1e-9]})
    # nothing reaches 1e-9: the band is 0 everywhere
    band = get_ecdf_band(DATA, targets, x_values=X, n_bootstrap=20)
    assert band["lower"].to_list() == band["upper"].to_list() == [0.0] * 2 * X.size
    # one run per run set: every replicate is that run
    one = DATA.filter(pl.col("run_id").is_in([0, 20]))
    band = get_ecdf_band(one, x_values=X, n_bootstrap=20, stopped="carry_forward")
    np.testing.assert_allclose(band["lower"], band["ecdf"], rtol=1e-12)
    np.testing.assert_array_equal(band["upper"], band["lower"])


def test_band_narrows_with_more_runs():
    # the same runs four times over: the same ECDF, about half the band
    data = DATA.filter(algorithm_name="A")
    copies = pl.concat(
        [data.with_columns(run_id=pl.col("run_id") + 100 * c) for c in range(4)]
    )
    options = {"x_values": X, "n_bootstrap": 400, "stopped": "carry_forward"}
    band = get_ecdf_band(data, **options)
    more = get_ecdf_band(copies, **options)
    np.testing.assert_allclose(more["ecdf"], band["ecdf"], rtol=1e-12)
    width = (band["upper"] - band["lower"]).to_numpy()
    narrower = (more["upper"] - more["lower"]).to_numpy()
    wide = width > 0.1
    assert wide.sum() >= 3
    assert (narrower[wide] < 0.7 * width[wide]).all()


def test_band_without_by_with_pairs_in_by_and_the_default_grid():
    band = get_ecdf_band(DATA, by=[], n_bootstrap=10)
    assert band.columns[:2] == ["evaluations", "ecdf"]
    assert band.height == 12  # 50 log-spaced from 1 to 12, rounded, distinct
    assert band["evaluations"].to_list() == list(range(1, 13))
    per_pair = get_ecdf_band(
        DATA, by=["algorithm_name", "function_id"], x_values=X, n_bootstrap=10
    )
    assert per_pair.height == 4 * X.size
    assert per_pair["lower"].null_count() == 0


def test_band_options_are_checked():
    with pytest.raises(ValueError, match="level"):
        get_ecdf_band(DATA, level=1.0)
    with pytest.raises(ValueError, match="n_bootstrap"):
        get_ecdf_band(DATA, n_bootstrap=0)
    with pytest.raises(ValueError, match="seed"):
        get_ecdf_band(DATA, seed=-1)
    with pytest.raises(ValueError, match="restart_exact"):
        get_ecdf_band(DATA, stopped="restart_exact")
