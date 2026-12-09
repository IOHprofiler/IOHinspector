"""Each run's AOCC (get_aocc_sample, ST-1 to ST-3), and the deprecated get_aocc:
get_ecdf_auc(continuous=True) on a quality in [0, 1]."""

import math

import numpy as np
import polars as pl
import pytest

from iohinspector.metrics import get_aocc, get_aocc_sample, get_ecdf_auc
from iohinspector.targets import PAIR
from tests.golden.load import logged

# two runs of one algorithm on f1; quality 0.2, 0.5, 0.8 and 0.4, 0.4, 1.0
DF = pl.DataFrame(
    {
        "run_id": [1, 1, 1, 2, 2, 2],
        "function_name": ["f1"] * 6,
        "algorithm_name": ["alg1"] * 6,
        "evaluations": [1, 5, 9, 1, 5, 9],
        "eaf": [0.2, 0.5, 0.8, 0.4, 0.4, 1.0],
    }
)
pytestmark = pytest.mark.filterwarnings("ignore:get_aocc:DeprecationWarning")


def test_deprecated():
    with pytest.warns(DeprecationWarning, match="get_ecdf_auc"):
        get_aocc(DF, eval_max=9)


def test_mean_area_over_the_runs():
    # over [1, 9]: run 1 (0.2 * 4 + 0.5 * 4) / 8, run 2 (0.4 * 8) / 8
    result = get_aocc(DF, eval_max=9)
    assert result.columns == ["function_name", "algorithm_name", "AOCC"]
    assert result["AOCC"].item() == pytest.approx((0.35 + 0.4) / 2, 1e-12)


def test_groups_and_column():
    df = DF.with_columns(function_name=pl.Series(["f1"] * 3 + ["f2"] * 3))
    result = get_aocc(df.rename({"eaf": "q"}), eval_max=9, fval_var="q").sort(
        "function_name"
    )
    assert result["AOCC"].to_list() == pytest.approx([0.35, 0.4], 1e-12)
    by_algorithm = get_aocc(df, eval_max=9, by=["algorithm_name"])
    assert by_algorithm["AOCC"].item() == pytest.approx(0.375, 1e-12)


def test_log_scale_and_late_start():
    # log10 of [1, 100]: run 1 starts at 10 (0 before), run 2 at 1
    df = pl.DataFrame(
        {
            "run_id": [1, 1, 2],
            "function_name": ["f1"] * 3,
            "algorithm_name": ["alg1"] * 3,
            "evaluations": [10, 100, 1],
            "eaf": [0.5, 1.0, 0.25],
        }
    )
    result = get_aocc(df, eval_max=100, scale_eval_log=True)
    assert result["AOCC"].item() == pytest.approx((0.25 + 0.25) / 2, 1e-12)


def test_empty_budget_range():
    with pytest.raises(ValueError, match="empty"):
        get_aocc(DF, eval_max=1)


# get_aocc_sample (ST-1 to ST-3): on f values with linear bounds 0 and 10 the
# runs above have the qualities 0.2, 0.5, 0.8 and 0.4, 0.4, 1.0
RUNS = DF.drop("eaf").with_columns(
    function_id=pl.lit(1),
    dimension=pl.lit(2),
    raw_y=pl.Series([8.0, 5.0, 2.0, 6.0, 6.0, 0.0]),
)
BOUNDS = pl.DataFrame(
    {"function_id": [1, 1], "dimension": [2, 2], "target": [0.0, 10.0]}
)


def _sample(data=RUNS, budgets=(5, 9, 12), **options):
    return get_aocc_sample(data, budgets, BOUNDS, scale_f_log=False, **options)


def test_aocc_sample_by_hand():
    result = _sample()
    assert result.columns == [
        "run_id",
        "algorithm_name",
        "function_id",
        "dimension",
        "budget",
        "aocc",
        "stopped",
    ]
    assert result["budget"].to_list() == [5.0, 9.0, 12.0] * 2
    # run 1 over [1, 12]: 0.2 * 4 + 0.5 * 4 + 0.8 * 3 (carried forward), over 11
    expected = [0.2, 0.35, 5.2 / 11, 0.4, 0.4, (0.4 * 8 + 3) / 11]
    assert result["aocc"].to_list() == pytest.approx(expected, rel=1e-12)
    assert result["stopped"].to_list() == [False, False, True] * 2


def test_aocc_sample_log_axis_late_start_and_dimension():
    late = RUNS.with_columns(evaluations=pl.Series([10, 50, 100, 1, 2, 3]))
    result = _sample(late, [100], scale_eval_log=True)
    # run 1: 0 on [1, 10), 0.2 on [10, 50), 0.5 on [50, 100); log10 widths
    # run 2: 0.4 on [1, 3), then 1
    run_1 = (0.2 * math.log10(5) + 0.5 * math.log10(2)) / 2
    run_2 = 1 - 0.3 * math.log10(3)
    assert result["aocc"].to_list() == pytest.approx([run_1, run_2], rel=1e-12)
    # per dimension (d = 2): b = 50 is 100 evaluations, b_lo = 0.5 one evaluation
    halved = _sample(
        late, [50], b_lo=0.5, scale_eval_log=True, divide_by_dimension=True
    )
    assert halved["aocc"].to_list() == pytest.approx([run_1, run_2], rel=1e-12)


@pytest.mark.parametrize("fixture", ["ioh040_min", "ioh040_max"])
@pytest.mark.parametrize("log", [False, True])
def test_aocc_sample_mean_is_the_aocc(fixture, log):
    data = logged(fixture)
    options = {"maximization": fixture == "ioh040_max", "scale_eval_log": log}
    budgets = [7, 100, 1000, 5000]
    sample = get_aocc_sample(data, budgets, by=["algorithm_name"], **options)
    by = ["algorithm_name", *PAIR]
    per_pair = sample.group_by(*by, "budget").agg(pl.col("aocc").mean())
    for b in budgets:
        ours = per_pair.filter(pl.col("budget") == b).sort(by)["aocc"]
        auc = get_ecdf_auc(
            data, by=by, continuous=True, stopped="carry_forward", b_hi=b, **options
        ).sort(by)["auc"]
        np.testing.assert_allclose(ours.to_numpy(), auc.to_numpy(), rtol=1e-12)
    # each pair with equal weight: the AOCC of each algorithm
    ours = per_pair.filter(pl.col("budget") == 1000).group_by("algorithm_name")
    ours = ours.agg(pl.col("aocc").mean()).sort("algorithm_name")["aocc"]
    auc = get_ecdf_auc(
        data, continuous=True, stopped="carry_forward", b_hi=1000, **options
    ).sort("algorithm_name")["auc"]
    np.testing.assert_allclose(ours.to_numpy(), auc.to_numpy(), rtol=1e-12)


def test_aocc_sample_budgets_above_b_lo():
    with pytest.raises(ValueError, match="empty"):
        _sample(budgets=[1, 5])
    with pytest.raises(ValueError, match="at least one budget"):
        _sample(budgets=[])


# stopped="restart" (ST-9, Q-ST-1): run 3 stops after 4 evaluations and run 1
# after 9; run 2 has the best final quality and is never restarted
CHAIN = pl.concat(
    [
        RUNS.with_columns(evals_used=pl.lit(9)),
        pl.DataFrame(
            {
                "run_id": [3, 3],
                "algorithm_name": ["alg1"] * 2,
                "evaluations": [1, 4],
                "function_id": [1, 1],
                "dimension": [2, 2],
                "raw_y": [7.0, 3.0],
                "evals_used": [4, 4],
            }
        ),
    ],
    how="diagonal_relaxed",
)


def _chain_by_hand(data, run, b, seed):
    """Run ``run``'s AOCC over [1, b] with restarts, from its quality at every
    evaluation of its chain (the axis is linear and the steps are at integers):
    the draws are the uniform doubles of default_rng([seed, run]), one at a time."""
    traces = {
        i: list(zip(part["evaluations"], 1 - part["raw_y"] / 10))
        for (i,), part in data.sort("run_id")
        .partition_by("run_id", as_dict=True)
        .items()
    }
    used = dict(data.group_by("run_id").agg(pl.col("evals_used").first()).iter_rows())
    ids = sorted(traces)
    final = {i: traces[i][-1][1] for i in ids}
    best = [i for i in ids if final[i] == max(final.values())]
    trace, end = list(traces[run]), used[run]
    rng = np.random.default_rng([seed, run])
    while run not in best and end < b:
        drawn = ids[int(rng.random() * len(ids))]
        trace += [(end + e, q) for e, q in traces[drawn]]
        end += used[drawn]
        if drawn in best:
            break
    quality = [max([q for e, q in trace if e <= x], default=0.0) for x in range(1, b)]
    return sum(quality) / (b - 1)


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_aocc_sample_restart_by_hand(seed):
    budgets = [3, 12, 40]
    result = _sample(CHAIN, budgets, stopped="restart", seed=seed)
    carried = _sample(CHAIN, budgets)
    assert result["stopped"].equals(carried["stopped"])
    for (run, b), aocc in zip(
        result.select("run_id", "budget").iter_rows(), result["aocc"]
    ):
        assert aocc == pytest.approx(
            _chain_by_hand(CHAIN, run, int(b), seed), rel=1e-12
        )
    # the best run is carried forward, and nothing changes before a run stops
    same = (pl.col("run_id") == 2) | (pl.col("budget") == 3)
    np.testing.assert_array_equal(
        result.filter(same)["aocc"], carried.filter(same)["aocc"]
    )
    assert (result["aocc"] >= carried["aocc"] - 1e-12).all()


def test_aocc_sample_restart_chains_are_the_same_everywhere():
    expected = _sample(CHAIN, [12, 40], stopped="restart")
    for seed in range(10):  # in any order of the runs
        order = np.random.default_rng(seed).permutation([1, 2, 3]).tolist()
        shuffled = pl.concat([CHAIN.filter(run_id=i) for i in order])
        ours = _sample(shuffled, [12, 40], stopped="restart")
        assert ours.equals(expected)
    # for any grid of budgets (ST-3), and next to any other run set
    alone = _sample(CHAIN, [40], stopped="restart")
    np.testing.assert_allclose(
        alone["aocc"], expected.filter(budget=40.0)["aocc"], rtol=1e-12
    )
    other = CHAIN.with_columns(
        algorithm_name=pl.lit("alg2"), run_id=pl.col("run_id") + 10
    )
    both = _sample(pl.concat([CHAIN, other]), [12, 40], stopped="restart")
    assert both.filter(algorithm_name="alg1").equals(expected)
    assert not _sample(CHAIN, [12, 40], stopped="restart", seed=1).equals(expected)


@pytest.mark.parametrize("fixture", ["ioh040_min", "ioh040_max"])
def test_aocc_sample_restart_on_fixtures(fixture):
    data = logged(fixture)
    options = {"maximization": fixture == "ioh040_max", "scale_eval_log": True}
    budgets = [100, 1000, 5000]
    carried = get_aocc_sample(data, budgets, **options)
    restarted = get_aocc_sample(data, budgets, stopped="restart", **options)
    assert restarted.select("run_id", "budget", "stopped").equals(
        carried.select("run_id", "budget", "stopped")
    )
    assert restarted["stopped"].any()
    assert (restarted["aocc"] >= carried["aocc"] - 1e-12).all()
    assert (restarted["aocc"] > carried["aocc"] + 1e-9).any()
    active = ~carried["stopped"]
    np.testing.assert_allclose(
        restarted.filter(active)["aocc"], carried.filter(active)["aocc"], rtol=1e-12
    )
    # nothing has stopped at the smallest budget: no chains, the same values
    small = [min(budgets)]
    assert get_aocc_sample(data, small, stopped="restart", **options).equals(
        get_aocc_sample(data, small, **options)
    )


def test_aocc_sample_stopped_options():
    with pytest.raises(ValueError, match="own chain"):
        _sample(CHAIN, stopped="restart_exact")
    with pytest.raises(ValueError, match="carry_forward"):
        _sample(CHAIN, stopped="drop")
