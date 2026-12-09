"""Tournament ratings over blocks and ranks over the budget
(``docs/definitions/statistics.md``, ST-12 to ST-15).

The tournaments are checked against games played by hand from the definition:
the blocks in sorted order, the pairs of groups in name order, R draws for the
first group of a pair and then R for the second, a group's runs by run id.
"""

import itertools

import numpy as np
import polars as pl
import pytest

from iohinspector.metrics import (
    elo,
    get_aocc_sample,
    get_block_ratings,
    get_tournament_ranking,
    glicko2,
)
from iohinspector.targets import PAIR
from tests.golden.load import logged

RATINGS = ["rating", "deviation", "volatility", "games", "wins", "draws", "losses"]


def _sample(values: dict) -> pl.DataFrame:
    """One row per run: (group, block) -> the runs' values, run ids in order."""
    rows = [
        (g, b, f"{g}{b}-{i}", v)
        for (g, b), runs in values.items()
        for i, v in enumerate(runs)
    ]
    return pl.DataFrame(
        rows,
        schema=["algorithm_name", "function_id", "run_id", "aocc"],
        orient="row",
    )


def _hand_games(blocks: list[list[np.ndarray]], rounds: int, rng) -> pl.DataFrame:
    """ST-12's games by hand: ``blocks`` in sorted order, each a list of the
    groups' values (oriented so that smaller is better, in name order, runs by
    run id)."""
    rows = []
    for groups in blocks:
        for i, j in itertools.combinations(range(len(groups)), 2):
            x, y = groups[i], groups[j]
            a = x[rng.integers(len(x), size=rounds)]
            c = y[rng.integers(len(y), size=rounds)]
            for r in range(rounds):
                score = 1.0 if a[r] < c[r] else 0.5 if a[r] == c[r] else 0.0
                rows.append((r + 1, i, j, score))
    games = pl.DataFrame(
        rows, schema=["round", "player", "opponent", "score"], orient="row"
    )
    return games.sort("round", maintain_order=True)


def _hand_elo(games: pl.DataFrame, n: int, rng) -> pl.DataFrame:
    """GL-4: Elo on the games, each round in an order drawn after the games."""
    order = [
        rng.permutation(np.flatnonzero(games["round"] == r))
        for r in np.unique(games["round"].to_numpy())
    ]
    return elo(games[np.concatenate(order)], n)


# f1: A 0.9 and 0.5, B 0.7, C 0.2 0.4 0.6; f2: A 0.3, B 0.3 and 0.8, C 0.1
SAMPLE = _sample(
    {
        ("A", 1): [0.9, 0.5],
        ("B", 1): [0.7],
        ("C", 1): [0.2, 0.4, 0.6],
        ("A", 2): [0.3],
        ("B", 2): [0.3, 0.8],
        ("C", 2): [0.1],
    }
)


def _sample_blocks(sample: pl.DataFrame, higher: bool) -> list[list[np.ndarray]]:
    sign = -1.0 if higher else 1.0
    out = []
    for f in sorted(sample["function_id"].unique()):
        block = sample.filter(pl.col("function_id") == f)
        out.append(
            [
                sign
                * block.filter(pl.col("algorithm_name") == g)
                .sort("run_id")["aocc"]
                .to_numpy()
                for g in ("A", "B", "C")
            ]
        )
    return out


@pytest.mark.parametrize("higher", [True, False])
@pytest.mark.parametrize("seed", [0, 5])
def test_block_ratings_are_the_hand_played_games(higher, seed):
    rounds = 6
    rng = np.random.default_rng(seed)
    games = _hand_games(_sample_blocks(SAMPLE, higher), rounds, rng)
    for method in ("glicko2", "elo"):
        out = get_block_ratings(
            SAMPLE,
            "aocc",
            blocks=["function_id"],
            seed=seed,
            method=method,
            rounds=rounds,
            higher_is_better=higher,
        )
        assert out.columns == ["algorithm_name", *RATINGS, "n_blocks"]
        assert out["n_blocks"].to_list() == [2, 2, 2]
        hand_rng = np.random.default_rng(seed)
        _hand_games(_sample_blocks(SAMPLE, higher), rounds, hand_rng)
        expected = (
            glicko2(games, 3) if method == "glicko2" else _hand_elo(games, 3, hand_rng)
        ).with_columns(algorithm_name=pl.Series(["A", "B", "C"]))
        got = out.sort("algorithm_name")
        assert got.select(RATINGS).equals(expected.select(RATINGS))
        # every group plays R x |blocks| x (k - 1) games
        assert got["games"].to_list() == [rounds * 2 * 2] * 3


def test_block_ratings_outcomes_by_hand():
    # every draw gives the same outcome, so the games do not depend on the seed:
    # per round and block, A beats B, A beats C (undefined), B beats C
    sample = _sample(
        {
            ("A", 1): [0.9, 0.8],
            ("B", 1): [0.5],
            ("C", 1): [None],
            ("A", 2): [0.7],
            ("B", 2): [0.6, 0.2],
            ("C", 2): [float("nan"), None],
        }
    )
    rows = [
        (r, i, j, 1.0)
        for r in range(1, 4)
        for _ in (1, 2)
        for i, j in ((0, 1), (0, 2), (1, 2))
    ]
    games = pl.DataFrame(
        rows, schema=["round", "player", "opponent", "score"], orient="row"
    )
    for seed in (1, 2):
        out = get_block_ratings(
            sample,
            "aocc",
            blocks=["function_id"],
            seed=seed,
            rounds=3,
            higher_is_better=True,
        )
        assert out["algorithm_name"].to_list() == ["A", "B", "C"]
        assert out.select(RATINGS).equals(glicko2(games, 3).select(RATINGS))
    assert out["wins"].to_list() == [12, 6, 0]
    assert out["losses"].to_list() == [0, 6, 12]
    # two undefined values draw, equal values draw
    tied = _sample(
        {("A", 1): [None], ("B", 1): [float("nan")], ("A", 2): [0.5], ("B", 2): [0.5]}
    )
    out = get_block_ratings(tied, "aocc", blocks=["function_id"], seed=0, rounds=4)
    assert out["draws"].to_list() == [8, 8]


def test_block_ratings_do_not_depend_on_the_row_order():
    shuffled = SAMPLE.sample(fraction=1.0, shuffle=True, seed=11)
    for method in ("glicko2", "elo"):
        one = get_block_ratings(
            SAMPLE, "aocc", blocks=["function_id"], seed=3, method=method
        )
        two = get_block_ratings(
            shuffled, "aocc", blocks=["function_id"], seed=3, method=method
        )
        assert one.equals(two)


def test_elo_and_glicko2_play_the_same_games():
    options = {
        "blocks": ["function_id"],
        "seed": 9,
        "rounds": 10,
        "higher_is_better": True,
    }
    g = get_block_ratings(SAMPLE, "aocc", method="glicko2", **options)
    e = get_block_ratings(SAMPLE, "aocc", method="elo", **options)
    record = ["algorithm_name", "games", "wins", "draws", "losses"]
    assert (
        g.sort("algorithm_name")
        .select(record)
        .equals(e.sort("algorithm_name").select(record))
    )
    assert e["volatility"].is_null().all()


def test_each_view_is_a_tournament_of_its_own():
    # budget 20 orders every value as budget 10 does: the same runs meet, so the
    # ratings are the same (common random numbers); budget 30 reverses them
    sample = pl.concat(
        [
            SAMPLE.with_columns(budget=10.0),
            SAMPLE.with_columns(budget=20.0, aocc=pl.col("aocc") / 2 + 0.25),
            SAMPLE.with_columns(budget=30.0, aocc=-pl.col("aocc")),
        ]
    )
    options = {"blocks": ["function_id"], "seed": 4, "higher_is_better": True}
    out = get_block_ratings(sample, "aocc", view=["budget"], **options)
    assert out.columns[:2] == ["budget", "algorithm_name"]
    alone = [
        get_block_ratings(sample.filter(pl.col("budget") == b), "aocc", **options)
        for b in (10.0, 20.0, 30.0)
    ]
    for b, frame in zip((10.0, 20.0, 30.0), alone):
        assert out.filter(pl.col("budget") == b).drop("budget").equals(frame)
    at = {
        b: out.filter(pl.col("budget") == b).sort("algorithm_name")
        for b in (10.0, 20.0)
    }
    assert at[10.0].select(RATINGS).equals(at[20.0].select(RATINGS))
    reversed_ = out.filter(pl.col("budget") == 30.0).sort("algorithm_name")
    assert reversed_["wins"].to_list() == at[10.0]["losses"].to_list()


def test_block_ratings_on_the_common_blocks():
    extra = pl.concat([SAMPLE, _sample({("A", 3): [0.5], ("B", 3): [0.4]})])
    with pytest.warns(UserWarning, match=r"left out: \(3\)"):
        out = get_block_ratings(extra, "aocc", blocks=["function_id"], seed=0)
    assert out["n_blocks"].to_list() == [2, 2, 2]
    plain = get_block_ratings(SAMPLE, "aocc", blocks=["function_id"], seed=0)
    assert out.equals(plain)


def test_block_ratings_checks():
    with pytest.raises(ValueError, match="method"):
        get_block_ratings(SAMPLE, "aocc", blocks=["function_id"], seed=0, method="x")
    alone = SAMPLE.filter(pl.col("algorithm_name") == "A")
    with pytest.raises(ValueError, match="two groups"):
        get_block_ratings(alone, "aocc", blocks=["function_id"], seed=0)


def test_block_ratings_on_aocc_sample():
    data = logged("ioh040_min")
    sample = get_aocc_sample(data, [10, 100, 1000], scale_eval_log=True)
    out = get_block_ratings(
        sample, "aocc", view=["budget"], seed=1, higher_is_better=True
    )
    assert out.height == 9 and (out["n_blocks"] == 6).all()
    assert (out["games"] == 25 * 6 * 2).all()
    last = out.filter(pl.col("budget") == 1000)
    assert last["algorithm_name"][-1] == "rs"


# ---- get_tournament_ranking(blocks=...)


def _runs(values: dict) -> pl.DataFrame:
    """One logged row per run: (algorithm, function, instance) -> values at
    evaluation 1."""
    rows = [
        (a, f, i, f"{a}{f}{i}-{k}", v)
        for (a, f, i), vs in values.items()
        for k, v in enumerate(vs)
    ]
    schema = ["algorithm_name", "function_id", "instance", "run_id", "raw_y"]
    df = pl.DataFrame(rows, schema=schema, orient="row")
    return df.with_columns(dimension=2, evaluations=1)


RUN_VALUES = {
    ("A", 1, 1): [0.5, 3.0],
    ("A", 1, 2): [0.1],
    ("B", 1, 1): [0.9],
    ("B", 1, 2): [0.2, 2.0],
    ("A", 2, 1): [0.3],
    ("A", 2, 2): [5.0],
    ("B", 2, 1): [0.2],
    ("B", 2, 2): [0.4],
}
RUNS = _runs(RUN_VALUES)
TARGETS = pl.DataFrame(
    {"function_id": [1, 1, 2], "dimension": [2, 2, 2], "target": [1.0, 0.4, 0.35]}
)


@pytest.mark.parametrize("method", ["glicko2", "elo"])
def test_tournament_with_blocks_is_played_per_block_and_target(method):
    blocks = ["function_id", "dimension", "instance"]
    out = get_tournament_ranking(
        RUNS, TARGETS, seed=2, rounds=5, method=method, blocks=blocks
    )
    # 3 targets x 2 instances = 6 blocks, one pair of groups
    assert out["games"].to_list() == [30, 30]
    # by hand: blocks sorted (function, dimension, instance, target), runtimes
    # (1, or inf when the run never reaches the target) by run id
    rng = np.random.default_rng(2)
    order = [
        (1, 1, 0.4),
        (1, 1, 1.0),
        (1, 2, 0.4),
        (1, 2, 1.0),
        (2, 1, 0.35),
        (2, 2, 0.35),
    ]
    blocks_values = [
        [
            np.array([1.0 if v <= t else np.inf for v in RUN_VALUES[g, f, i]])
            for g in ("A", "B")
        ]
        for f, i, t in order
    ]
    games = _hand_games(blocks_values, 5, rng)
    expected = glicko2(games, 2) if method == "glicko2" else _hand_elo(games, 2, rng)
    assert out.sort("algorithm_name").select(RATINGS).equals(expected.select(RATINGS))


def test_tournament_blocks_on_the_pairs_is_gl1_on_complete_data():
    for method in ("glicko2", "elo"):
        plain = get_tournament_ranking(RUNS, TARGETS, seed=6, method=method)
        paired = get_tournament_ranking(
            RUNS, TARGETS, seed=6, method=method, blocks=PAIR
        )
        assert plain.equals(paired)


def test_tournament_blocks_keep_the_common_blocks():
    # C has runs on function 1 only: without blocks it plays there (GL-1); with
    # blocks, function 2 is left out for everyone (ST-4)
    runs = pl.concat([RUNS, _runs({("C", 1, 1): [0.3]})])
    plain = get_tournament_ranking(runs, TARGETS, seed=0, rounds=4)
    # A and B: 4 games against each other group per target of function 1, and 4
    # against each other on function 2; C: function 1 only
    assert plain.sort("algorithm_name")["games"].to_list() == [20, 20, 16]
    with pytest.warns(UserWarning, match="left out"):
        blocked = get_tournament_ranking(runs, TARGETS, seed=0, rounds=4, blocks=PAIR)
    assert blocked.sort("algorithm_name")["games"].to_list() == [16, 16, 16]


def test_tournament_without_games_says_so():
    alone = RUNS.filter(pl.col("algorithm_name") == "A")
    with pytest.raises(ValueError, match="no games"):
        get_tournament_ranking(alone, TARGETS, seed=0)
