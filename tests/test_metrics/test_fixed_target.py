import numpy as np
import polars as pl
import pytest

from iohinspector.metrics.fixed_target import (
    aggregate_running_time,
    get_ert_over_pairs,
)

DF = pl.DataFrame(
    {
        "evaluations": [1, 10, 20, 1, 15, 26],
        "raw_y": [1.0, 0.7, 0.1, 0.9, 0.3, 0.2],
        "algorithm_name": ["A", "A", "A", "B", "B", "B"],
        "run_id": [1, 1, 1, 2, 2, 2],
    }
)


def test_basic_aggregation():
    result = aggregate_running_time(DF)
    assert "mean" in result.columns
    assert "ERT" in result.columns
    assert "par_10" in result.columns
    assert result.height > 0

    # Assert the value of success_count for A is 1 and for B is 0
    # You can use filter as shown, or use row indexing with .row or .to_dicts()
    a_success_count = result.filter(
        (pl.col("algorithm_name") == "A") & (pl.col("raw_y") == 0.1)
    )["n_success"].to_list()[0]
    b_success_count = result.filter(
        (pl.col("algorithm_name") == "B") & (pl.col("raw_y") == 0.1)
    )["n_success"].to_list()[0]

    assert a_success_count == 1
    assert b_success_count == 0


def test_return_as_pandas():
    result = aggregate_running_time(DF)
    assert hasattr(result, "to_numpy")  # pandas DataFrame


def test_custom_op():
    def my_sum(s):
        return float(s.sum())

    result = aggregate_running_time(DF, custom_op=my_sum)
    assert "my_sum" in result.columns


def test_maximization():
    # Should not raise error
    df = pl.DataFrame(
        {
            "evaluations": [1, 10, 20, 1, 15, 26],
            "raw_y": [0.1, 0.7, 1.0, 0.2, 0.3, 0.9],
            "algorithm_name": ["A", "A", "A", "B", "B", "B"],
            "run_id": [1, 1, 1, 2, 2, 2],
        }
    )

    result = aggregate_running_time(df, maximization=True)
    assert result.height > 0

    a_success_count = result.filter(
        (pl.col("algorithm_name") == "A") & (pl.col("raw_y") >= 0.9)
    )["n_success"].to_list()[0]
    b_success_count = result.filter(
        (pl.col("algorithm_name") == "B") & (pl.col("raw_y") >= 0.9)
    )["n_success"].to_list()[0]

    assert a_success_count == 1
    assert b_success_count == 0


def test_with_f_min_f_max():
    result = aggregate_running_time(DF, f_min=0.2, f_max=0.5)
    assert result["raw_y"].min() >= 0.2
    assert result["raw_y"].max() <= 0.5


def test_with_different_free_variables():
    result = aggregate_running_time(DF, by=["algorithm_name", "run_id"])
    assert "algorithm_name" in result.columns
    assert "run_id" in result.columns


def test_success_ratio_and_count():
    # Add a non-finite value
    df = DF.with_columns(
        [
            pl.when(pl.col("evaluations") == 3)
            .then(float("nan"))
            .otherwise(pl.col("evaluations"))
            .alias("evaluations")
        ]
    )
    result = aggregate_running_time(df)
    assert "success_ratio" in result.columns
    assert "n_success" in result.columns
    assert (result["success_ratio"] <= 1).all()


# docs/definitions/runtime.md: three runs that used 30, 50 and 40 evaluations;
# runs 1 and 2 reach 0.1 at 20 and 45, run 3 never does
RUNS = pl.DataFrame(
    {
        "run_id": [1, 1, 2, 2, 3],
        "evaluations": [1, 20, 1, 45, 1],
        "raw_y": [1.0, 0.1, 1.0, 0.1, 1.0],
        "evals_used": [30, 30, 50, 50, 40],
        "algorithm_name": "A",
    }
)


def _summary(**options):
    return aggregate_running_time(RUNS, targets=[0.1], **options).row(0, named=True)


def test_ert_charges_each_failure_its_own_budget():
    # RT-1: (20 + 45 + 40) / 2; PAR-10 cutoff is the largest budget (RT-3)
    row = _summary()
    assert (row["n_runs"], row["n_success"], row["success_ratio"]) == (3, 2, 2 / 3)
    assert row["ERT"] == 52.5
    assert row["par_10"] == (20 + 45 + 10 * 50) / 3
    assert (row["mean"], row["median"]) == (32.5, 32.5)
    assert row["sd"] == pytest.approx(np.std([20, 45], ddof=1), rel=1e-12)


def test_cap_makes_late_hits_failures():
    # C = 30: run 2's hit at 45 fails and is charged 30, as is run 3 (RT-1)
    row = _summary(eval_max=30, k=1)
    assert row["n_success"] == 1
    assert row["ERT"] == 20 + 30 + 30
    assert row["par_1"] == (20 + 30 + 30) / 3
    assert (row["mean"], row["sd"]) == (20, None)


def test_no_success_is_inf_and_null():
    row = aggregate_running_time(RUNS, targets=[0.01]).row(0, named=True)
    assert row["ERT"] == np.inf  # RT-2
    assert row["mean"] is row["median"] is row["sd"] is None
    assert row["q2"] == np.inf
    row = aggregate_running_time(RUNS, targets=[0.01], include_unfinished=False)
    assert row.row(0, named=True)["q2"] is None


def test_quantiles_count_unfinished_runs():
    # RT-5: the sample is 20, 45, inf
    row = _summary()
    assert [row[f"q{p}"] for p in (25, 50, 90)] == [20, 45, np.inf]
    row = _summary(include_unfinished=False)
    assert [row[f"q{p}"] for p in (25, 50, 90)] == [20, 20, 45]


@pytest.mark.parametrize("n", range(1, 27))
def test_quantiles_are_type_3(n):
    # numpy's closest_observation is Hyndman-Fan type 3 (runtime.md)
    rng = np.random.default_rng(n)
    hits = rng.integers(1, 100, n)
    df = pl.DataFrame(
        {"run_id": range(n), "evaluations": hits, "raw_y": 0.0, "algorithm_name": "A"}
    ).with_columns(evals_used=100)
    df = pl.concat(
        [df.with_columns(evaluations=0, raw_y=1.0), df], how="vertical_relaxed"
    )
    row = aggregate_running_time(df, targets=[0.0]).row(0, named=True)
    probabilities = [2, 5, 10, 25, 50, 75, 90, 95, 98]
    expected = np.quantile(
        hits, np.array(probabilities) / 100, method="closest_observation"
    )
    assert [row[f"q{p}"] for p in probabilities] == expected.tolist()


def _pairs(runs):
    """Rows of runs ``(run_id, function_id, dimension, algorithm, [(e, y), ...])``."""
    rows = [(r, f, d, a, e, y) for r, f, d, a, points in runs for e, y in points]
    columns = ["run_id", "function_id", "dimension", "algorithm_name"]
    return pl.DataFrame(rows, schema=[*columns, "evaluations", "raw_y"], orient="row")


# f1: A hits 1.0 at 10 and 20; B at 5 and once never (B_i = 50). f2: A at 100, B at 7.
PAIRS = _pairs(
    [
        (1, 1, 2, "A", [(1, 5.0), (10, 1.0)]),
        (2, 1, 2, "A", [(1, 5.0), (20, 0.5)]),
        (3, 1, 2, "B", [(1, 5.0), (5, 0.9)]),
        (4, 1, 2, "B", [(1, 5.0), (50, 2.0)]),
        (5, 2, 2, "A", [(1, 5.0), (100, 1.0)]),
        (6, 2, 2, "B", [(1, 5.0), (7, 1.0)]),
    ]
)


def _ert(result, algorithm="A"):
    return result.filter(algorithm_name=algorithm).row(0, named=True)


def test_ert_over_pairs_is_the_geometric_mean():
    # RT-7: A has ERT 15 on f1 and 100 on f2; B (5 + 50) / 1 = 55 and 7
    result = get_ert_over_pairs(PAIRS, 1.0)
    a, b = _ert(result), _ert(result, "B")
    assert a["ERT"] == pytest.approx(np.sqrt(15 * 100), rel=1e-12)
    assert b["ERT"] == pytest.approx(np.sqrt(55 * 7), rel=1e-12)
    assert (a["n_pairs"], a["n_solved"], a["n_runs"], a["n_success"]) == (2, 2, 3, 3)
    assert (b["n_success"], b["success_ratio"]) == (2, (1 / 2 + 1) / 2)
    assert a["target"] == 1.0  # a value applied to every pair is the key


def test_ert_over_pairs_arithmetic_and_pooled():
    arithmetic = get_ert_over_pairs(PAIRS, 1.0, aggregate="arithmetic")
    assert _ert(arithmetic)["ERT"] == (15 + 100) / 2
    assert _ert(arithmetic, "B")["ERT"] == (55 + 7) / 2
    # pooled: every charged evaluation over every success
    pooled = get_ert_over_pairs(PAIRS, 1.0, aggregate="pooled")
    assert _ert(pooled)["ERT"] == (10 + 20 + 100) / 3
    assert _ert(pooled, "B")["ERT"] == (5 + 50 + 7) / 2
    with pytest.raises(ValueError, match="aggregate"):
        get_ert_over_pairs(PAIRS, 1.0, aggregate="median")


def test_ert_over_pairs_is_inf_with_an_unsolved_pair():
    # 0.9 on f2: A never reaches it (RT-2), B neither; B does on f1 at 5
    result = get_ert_over_pairs(PAIRS, 0.9)
    a, b = _ert(result), _ert(result, "B")
    assert (a["ERT"], a["n_solved"]) == (np.inf, 1)
    assert (b["ERT"], b["n_solved"], b["n_success"]) == (np.inf, 1, 1)
    # pooled hides the unsolved pair: (5 + 50 + 7) / 1
    pooled = get_ert_over_pairs(PAIRS, 0.9, aggregate="pooled")
    assert _ert(pooled, "B")["ERT"] == 62.0
    assert _ert(get_ert_over_pairs(PAIRS, 1e-3, aggregate="pooled"))["ERT"] == np.inf


def test_ert_over_pairs_per_pair_is_aggregate_running_time():
    # with the pair in by, each group is one pair: its ERT is RT-1's
    data = PAIRS.with_columns(evals_used=pl.col("run_id") * 30)
    for target in (0.5, 0.9, 1.0, 2.0, 5.0):
        ours = get_ert_over_pairs(data, target, ["algorithm_name", "function_id"])
        for (algorithm, function), rows in data.group_by(
            "algorithm_name", "function_id"
        ):
            expected = aggregate_running_time(rows, targets=[target])
            row = ours.filter(algorithm_name=algorithm, function_id=function)
            assert row["ERT"].item() == pytest.approx(expected["ERT"].item(), 1e-12)
            assert row["n_success"].item() == expected["n_success"].item()


def test_ert_over_pairs_charges_evals_used_and_the_cap():
    # B's failed run is charged its evals_used (RT-1), and a cap makes A's hit at
    # 100 on f2 a failure charged 60
    data = PAIRS.with_columns(evals_used=pl.lit(80))
    b = _ert(get_ert_over_pairs(data, 1.0), "B")
    assert b["ERT"] == pytest.approx(np.sqrt((5 + 80) * 7), rel=1e-12)
    capped = get_ert_over_pairs(data, 1.0, eval_max=60, aggregate="arithmetic")
    assert (_ert(capped)["ERT"], _ert(capped)["n_solved"]) == (np.inf, 1)
    assert _ert(capped, "B")["ERT"] == ((5 + 60) + 7) / 2


def test_ert_over_pairs_takes_a_target_per_pair_and_keys():
    table = pl.DataFrame(
        {
            "function_id": [1, 2, 1, 2],
            "dimension": 2,
            "relative": [0.0, 0.0, 1.0, 1.0],
            "target": [0.5, 1.0, 5.0, 5.0],
        }
    )
    result = get_ert_over_pairs(PAIRS, table)
    assert result.columns[:2] == ["algorithm_name", "relative"]
    row = result.filter(algorithm_name="A", relative=0.0).row(0, named=True)
    # f1: run 1 fails 0.5 (charged 10), run 2 hits at 20; f2: 100
    assert row["ERT"] == pytest.approx(np.sqrt(30 * 100), rel=1e-12)
    easy = result.filter(relative=1.0)
    assert easy["ERT"].to_list() == [1.0, 1.0]
    with pytest.raises(ValueError, match="one target per"):
        get_ert_over_pairs(PAIRS, table.drop("relative"))
    # several values for every pair: one row per value
    several = get_ert_over_pairs(PAIRS, [5.0, 1.0])
    assert several["target"].to_list() == [1.0, 5.0, 1.0, 5.0]


def test_ert_over_pairs_default_target_is_get_target_dt():
    # TG-4: f1 min(2 % quantile of A's finals 1.0, 0.5; B's 0.9, 2.0) = 0.51
    a = _ert(get_ert_over_pairs(PAIRS))
    assert a["ERT"] == pytest.approx(np.sqrt((10 + 20) * 100), rel=1e-12)
    assert "target" not in get_ert_over_pairs(PAIRS).columns


def test_ert_over_pairs_common_pairs_and_dimension():
    data = pl.concat(
        [PAIRS, _pairs([(7, 3, 4, "A", [(1, 5.0), (40, 1.0)])])], how="vertical"
    )
    with pytest.warns(UserWarning, match=r"pairs='common'.*B has no \(3, 4\)"):
        common = get_ert_over_pairs(data, 1.0)
    assert _ert(common)["n_pairs"] == 2
    with pytest.warns(UserWarning, match="pairs='all'"):
        own = get_ert_over_pairs(data, 1.0, pairs="all")
    assert _ert(own)["ERT"] == pytest.approx((15 * 100 * 40) ** (1 / 3), rel=1e-12)
    with pytest.warns(UserWarning, match="pairs='all'") as caught:
        divided = get_ert_over_pairs(
            data, 1.0, ["algorithm_name"], pairs="all", divide_by_dimension=True
        )
    assert caught[0].filename == __file__  # the warning points at the call
    expected = (15 / 2 * 100 / 2 * 40 / 4) ** (1 / 3)
    assert _ert(divided)["ERT"] == pytest.approx(expected, rel=1e-12)
    # per dimension: over the functions of each dimension
    with pytest.warns(UserWarning, match="pairs='all'"):
        per = get_ert_over_pairs(
            data, 1.0, ["algorithm_name", "dimension"], pairs="all"
        )
    row = per.filter(algorithm_name="A", dimension=4).row(0, named=True)
    assert (row["ERT"], row["n_pairs"]) == (40.0, 1)


def test_ert_over_pairs_maximising():
    data = PAIRS.with_columns(raw_y=-pl.col("raw_y"))
    result = get_ert_over_pairs(data, -1.0, maximization=True)
    expected = get_ert_over_pairs(PAIRS, 1.0)
    np.testing.assert_allclose(result["ERT"], expected["ERT"], rtol=1e-12)
