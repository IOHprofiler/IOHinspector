"""Comparisons over blocks (``docs/definitions/statistics.md``, ST-4 to ST-6)."""

import polars as pl
import pytest

from iohinspector.metrics import (
    get_aocc_sample,
    get_block_tests,
    get_block_win_fractions,
    get_blocks,
    get_dsc_omnibus,
    get_dsc_posthoc,
    get_dsc_ranking,
    get_ks_tests,
    get_rank_table,
)
from iohinspector.targets import PAIR
from tests.golden.load import logged


def _runs(values: dict) -> pl.DataFrame:
    rows = [(g, b, v) for (g, b), runs in values.items() for v in runs]
    return pl.DataFrame(
        rows, schema=["algorithm_name", "function_id", "aocc"], orient="row"
    )


# block means: f1 A 0.75, B 0.5, C 0.5; f2 A 0.25, B 0.5, C 0.25; f3 has no C
SAMPLE = _runs(
    {
        ("A", 1): [0.5, 1.0],
        ("B", 1): [0.5, 0.5],
        ("C", 1): [0.25, 0.75],
        ("A", 2): [0.25, 0.25],
        ("B", 2): [0.25, 0.75],
        ("C", 2): [0.125, 0.375],
        ("A", 3): [1.0, 1.0],
        ("B", 3): [1.0, 1.0],
    }
)


def _matrix(out: pl.DataFrame, column: str) -> dict:
    names = ["algorithm_name", "algorithm_name_vs", column]
    return {(a, c): v for a, c, v in out.select(names).rows()}


def test_blocks_are_the_means_on_the_common_blocks():
    with pytest.warns(UserWarning, match=r"left out: \(3\)"):
        out = get_blocks(SAMPLE, "aocc", blocks=["function_id"])
    assert out.columns == ["function_id", "algorithm_name", "aocc", "n_runs"]
    assert out["aocc"].to_list() == [0.75, 0.5, 0.5, 0.25, 0.5, 0.25]
    assert out["n_runs"].to_list() == [2] * 6
    apart = SAMPLE.filter(
        pl.col("function_id") == pl.col("algorithm_name").rank("dense")
    )
    with pytest.raises(ValueError, match="share no block"), pytest.warns(UserWarning):
        get_blocks(apart, "aocc", blocks=["function_id"])


@pytest.mark.parametrize("higher", [True, False])
def test_block_win_fractions_ties_count_half(higher):
    with pytest.warns(UserWarning, match="left out"):
        out = get_block_win_fractions(
            SAMPLE, "aocc", blocks=["function_id"], higher_is_better=higher
        )
    w = _matrix(out, "win_fraction")
    # f1: A beats B and C, B ties C; f2: B beats A and C, A ties C
    up = {("A", "B"): 0.5, ("A", "C"): 0.75, ("B", "C"): 0.75}
    for (a, c), v in up.items():
        assert w[a, c] == (v if higher else 1 - v)
        assert w[a, c] + w[c, a] == 1
    assert [w[g, g] for g in "ABC"] == [0.5] * 3
    assert out["n_blocks"].unique().to_list() == [2]


# two blocks of six runs: A above B on f1, the same on f2
TESTED = _runs(
    {
        ("A", 1): [0.7, 0.8, 0.9, 0.75, 0.85, 0.95],
        ("B", 1): [0.1, 0.2, 0.3, 0.15, 0.25, 0.35],
        ("A", 2): [0.5] * 6,
        ("B", 2): [0.5] * 6,
    }
)


def test_block_tests_share_of_blocks_significantly_better():
    out = get_block_tests(TESTED, "aocc", blocks=["function_id"], higher_is_better=True)
    assert out.columns == [
        "algorithm_name",
        "algorithm_name_vs",
        "share_better",
        "n_blocks",
    ]
    assert _matrix(out, "share_better") == {("A", "B"): 0.5, ("B", "A"): 0.0}
    # the mean over the blocks of get_ks_tests with the block as its view
    tests = get_ks_tests(TESTED, "aocc", view=["function_id"], higher_is_better=True)
    assert tests.filter(pl.col("function_id") == 1, "better").height == 1
    lower = get_block_tests(TESTED, "aocc", blocks=["function_id"])
    assert _matrix(lower, "share_better") == {("A", "B"): 0.0, ("B", "A"): 0.5}


def test_views_are_separate():
    flipped = TESTED.with_columns(
        pl.when(pl.col("algorithm_name") == "A")
        .then(pl.lit("B"))
        .otherwise(pl.lit("A"))
        .alias("algorithm_name")
    )
    sample = pl.concat(
        [TESTED.with_columns(budget=10), flipped.with_columns(budget=20)]
    )
    out = get_block_tests(
        sample, "aocc", blocks=["function_id"], view=["budget"], higher_is_better=True
    )
    better = out.filter(pl.col("share_better") > 0)
    assert better.select("budget", "algorithm_name").rows() == [(10, "A"), (20, "B")]
    wins = get_block_win_fractions(
        sample, "aocc", blocks=["function_id"], view=["budget"]
    )
    assert wins.height == 8 and wins.columns[0] == "budget"


def test_blocks_on_aocc_sample():
    data = logged("ioh040_min")
    sample = get_aocc_sample(
        data, [100, 1000], by=["algorithm_name"], scale_eval_log=True
    )
    wins = get_block_win_fractions(
        sample, "aocc", view=["budget"], higher_is_better=True
    )
    assert wins["n_blocks"].unique().to_list() == [6]
    w = {(r[0], r[1], r[2]): r[3] for r in wins.select(wins.columns[:4]).rows()}
    assert all(v + w[b, c, a] == 1 for (b, a, c), v in w.items())
    # ranks of the block values per block and budget ("ranks over the budget")
    keys = ["budget", *PAIR]
    means = get_blocks(sample, "aocc", view=["budget"])
    ranks = get_rank_table(means, "aocc", higher_is_better=True, within=keys)
    assert ranks.group_by(keys).agg(pl.col("rank").sum())[
        "rank"
    ].unique().to_list() == [6]
    # groups by dimension: a block is an algorithm on a function
    by_d = get_block_win_fractions(
        sample.filter(pl.col("budget") == 100),
        "aocc",
        by=["dimension"],
        blocks=["algorithm_name", "function_id"],
        higher_is_better=True,
    )
    assert by_d.height == 4 and by_d["n_blocks"].unique().to_list() == [9]


def test_friedman_against_the_best_on_blocks():
    # ST-7: DSC ranks per block on the runs' AOCC, Friedman, post-hoc vs the best
    sample = get_aocc_sample(logged("ioh040_min"), [1000], scale_eval_log=True)
    ranking = get_dsc_ranking(sample, value="aocc", higher_is_better=True)
    omnibus = get_dsc_omnibus(ranking)
    assert (omnibus.method, omnibus.n) == ("friedman", 6)
    posthoc = get_dsc_posthoc(omnibus, control="best").adjusted_p_values
    means = omnibus.algorithm_means.sort("mean")
    assert posthoc["algorithm_name"].unique().to_list() == [means["algorithm_name"][0]]
    assert posthoc.height == 2
