"""The ECDF's bootstrap band (Definitions: ECDF, EC-11).

A replicate resamples the runs of every run set (a group of ``by`` on one
(function, dimension) pair) with replacement, to the set's size, and computes the
ECDF of the resample as ``get_ecdf`` does: same targets, pairs and weights, and
with simulated restarts drawn from the resample, sampled as EC-7. The band is the
pointwise percentile interval of the replicates.

Without restarts a replicate is linear in how often each run was drawn: each
run's weighted step function at the budgets (``_steps``) times its count. The
restarts that the replicate adds are those of ``restarts.continued`` on run sets
made of the drawn copies, in batches of replicates.
"""

import hashlib
import warnings
from collections.abc import Iterable, Sequence
from typing import NamedTuple, cast

import numpy as np
import polars as pl

from .._upgrade import upgrade_hints
from ..direction import directed
from ..targets import PAIR, get_ecdf_targets, seq_rt, spaced
from .ecdf import (
    ALL,
    _evaluations,
    _hits,
    _kind,
    _last_at,
    _one_group,
    _prepare,
    _quality,
    _restart_input,
    _x,
    get_ecdf,
)
from .restarts import EXACT, continued, restarts

#: rows of resampled hits per batch of replicates with restarts
BATCH = 1 << 18
#: budgets of the default grid (``x_values``)
GRID = 50
REPLICATE = "_replicate"


class Replicates(NamedTuple):
    """The replicates of ``_replicates``: ``groups`` (the groups of ``by``, in
    order), ``values`` (replicates x groups x budgets), ``runs`` (``run_id`` in the
    order of the columns of ``counts``) and ``counts`` (replicates x runs: how
    often each run was drawn)."""

    groups: pl.DataFrame
    values: np.ndarray
    runs: pl.DataFrame
    counts: np.ndarray


def _digest(key: tuple) -> int:
    """A 64-bit number of a run set's key (group values and pair), the same in
    every process: ``repr`` of ints, floats, strings and None does not change."""
    digest = hashlib.blake2b(repr(key).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def _counts(keys: list[tuple], sizes: np.ndarray, n_bootstrap: int, seed: int):
    """How often each run is drawn in each replicate: ``n_bootstrap`` rows, one
    column per run in the order of ``sizes`` (the run sets, consecutive). The runs
    of a set of n are drawn n times uniformly with replacement, from a generator
    seeded with ``seed`` and the set's key."""
    counts = np.zeros((n_bootstrap, int(sizes.sum())), np.int32)
    start, rows = 0, np.arange(n_bootstrap)[:, None]
    for key, size in zip(keys, sizes.tolist()):
        rng = np.random.default_rng([seed, _digest(key)])
        drawn = np.minimum(
            (rng.random((n_bootstrap, size)) * size).astype(np.int64), size - 1
        )
        flat = (rows * size + drawn).ravel()
        stop = start + size
        counts[:, start:stop] = np.bincount(flat, minlength=n_bootstrap * size).reshape(
            n_bootstrap, size
        )
        start += size
    return counts


def _grid(data: pl.DataFrame, eval_var: str, divide_by_dimension: bool) -> np.ndarray:
    """The default budgets: ``GRID`` log-spaced from the smallest positive to the
    largest x of ``data``, rounded on an axis of evaluations (TG-5)."""
    x = data.select(_x(eval_var, divide_by_dimension).alias("x"))["x"].to_numpy()
    lo, hi = float(x[x > 0].min()), float(x.max())
    if divide_by_dimension:
        return spaced(lo, hi, GRID, log=True)
    return seq_rt([round(lo), round(hi)], GRID, log=True).astype(float)


def _steps(steps: pl.DataFrame, order: pl.DataFrame, x: np.ndarray, x_expr: pl.Expr):
    """Per run (rows of ``order``) its share of the ECDF at the budgets ``x``: the
    sum of its weighted increments ``inc`` at or before each."""
    rows = steps.join(order, on="run_id", maintain_order="left")
    rows = rows.select("_position", x=x_expr, inc="inc")
    column = np.searchsorted(x, rows["x"].to_numpy(), "left")
    keep = column < x.size
    shares = np.zeros((order.height, x.size))
    np.add.at(
        shares,
        (rows["_position"].to_numpy()[keep], column[keep]),
        rows["inc"].to_numpy()[keep],
    )
    return np.cumsum(shares, axis=1)


def _pools(counts, used, sizes, start, k, kept):  # pylint: disable=R0913,R0914,R0917
    """The run sets that restarts draw from: per kept (row of ``counts``, hit) in
    ``kept``, a pool id, and the pools as a run-set table (``run_set``,
    ``evals_used``, sorted).

    The sampled restarts of a hit draw among the first k* runs of its run set
    (``restarts._draws``): in a replicate, the copies of the k runs that fail it.
    When those copies all have the same budget b, as when they all ran out of the
    same budget, the pool is n copies of b, shared by every replicate and run set
    of n runs with that budget, so their restarts are drawn once. Otherwise the
    pool is the replicate's run set itself: its copies in the order of the
    original runs. Either way the hits of one replicate, run set and k* have one
    pool, as ``restarts.continued`` needs."""
    replicate, which = kept
    a, n = start[which], sizes[start[which]]
    end = a + k[which] - 1  # the last of the k runs that fail the hit
    low = np.zeros(counts.shape, np.int64)
    high = np.zeros(counts.shape, np.int64)
    huge = np.iinfo(np.int64).max
    for first in np.unique(start).tolist():  # per run set: over its drawn runs
        part = slice(first, first + int(sizes[first]))
        drawn, budget = counts[:, part] > 0, used[part]
        low[:, part] = np.minimum.accumulate(np.where(drawn, budget, huge), axis=1)
        high[:, part] = np.maximum.accumulate(np.where(drawn, budget, -1), axis=1)
    equal = low[replicate, end] == high[replicate, end]
    shared, own = np.flatnonzero(equal), np.flatnonzero(~equal)
    ids = np.empty(which.size, np.int64)
    keys, inverse = np.unique(
        np.stack([n[shared], low[replicate[shared], end[shared]]], axis=1),
        axis=0,
        return_inverse=True,
    )
    ids[shared] = inverse.ravel()
    sets, inverse = np.unique(
        np.stack([replicate[own], a[own]], axis=1), axis=0, return_inverse=True
    )
    ids[own] = len(keys) + inverse.ravel()
    # the replicates' own run sets, copy by copy
    size = sizes[sets[:, 1]]
    pool = np.repeat(np.arange(len(sets)), size)
    position = sets[pool, 1] + (
        np.arange(size.sum()) - np.repeat(np.cumsum(size) - size, size)
    )
    times = counts[sets[pool, 0], position].astype(np.int64)
    table = pl.DataFrame(
        {
            "run_set": np.r_[
                np.repeat(np.arange(len(keys)), keys[:, 0]),
                len(keys) + np.repeat(pool, times),
            ],
            "evals_used": np.r_[
                np.repeat(keys[:, 1], keys[:, 0]), np.repeat(used[position], times)
            ],
        },
        schema={"run_set": pl.Int64, "evals_used": pl.Int64},
    )
    return ids, table


def _resampled_restarts(  # pylint: disable=R0913,R0914
    hits: pl.DataFrame,
    runs: pl.DataFrame,
    counts: np.ndarray,
    first: int,
    *,
    by: list[str],
    x: np.ndarray,
    divide_by_dimension: bool,
    eval_var: str,
) -> pl.DataFrame:
    """What restarts add to the replicates ``first``.. of ``counts`` (rows), at the
    budgets ``x``: ``REPLICATE``, ``by``, ``_column`` (of x) and ``inc``.

    ``hits`` are the steps of ``_restart_input`` (with ``_position`` and
    ``_start``, of the run and of its set in ``runs``, and ``horizon``), ``runs``
    the run sets in their order, with ``_size``. In a replicate, a hit of a run
    drawn c times weighs c times as much, and the runs that fail it are the
    copies of the k runs of its set with the lowest final levels: the counts of
    those k runs added up. Each replicate's set is a run set of its own, its
    copies in the order of the original runs (``_pools``)."""
    hits = hits.filter(pl.col("k") > 0)
    position, start = hits["_position"].to_numpy(), hits["_start"].to_numpy()
    k = hits["k"].to_numpy()
    drawn = counts[:, position]
    cumulated = np.cumsum(counts, axis=1, dtype=np.int64)
    before = np.where(start > 0, cumulated[:, np.maximum(start - 1, 0)], 0)
    failing = cumulated[:, start + k - 1] - before
    replicate, which = np.nonzero((drawn > 0) & (failing > 0))
    sizes, used = runs["_size"].to_numpy(), runs["evals_used"].to_numpy()
    pool, table = _pools(counts, used, sizes, start, k, (replicate, which))
    columns = dict.fromkeys([*by, *PAIR, eval_var, "inc", "horizon"])
    rows = (
        hits[which]
        .select(*columns)
        .with_columns(
            pl.Series(REPLICATE, replicate + first, pl.Int64),
            pl.Series("run_set", pool, pl.Int64),
            pl.Series("k", failing[replicate, which], pl.Int64),
            pl.col("inc") * pl.Series(drawn[replicate, which].astype(float)),
        )
    )
    key = list(dict.fromkeys([*by, REPLICATE, *PAIR]))
    grid = pl.DataFrame({"_x": x}, schema={"_x": pl.Float64})
    at = rows.select(key).unique().join(grid, how="cross")
    at = at.select(*key, _last_at(divide_by_dimension).alias(eval_var))
    at = at.filter(pl.col(eval_var) >= 0)
    extra = cast(pl.DataFrame, continued(rows, table, key, eval_var, at))
    column = np.searchsorted(
        x, extra.select(_x(eval_var, divide_by_dimension))[eval_var].to_numpy(), "left"
    )
    return extra.select(REPLICATE, *by, "inc").with_columns(
        pl.Series("_column", column, pl.Int64)
    )


def _replicates(  # pylint: disable=R0913,R0914,R0917
    data: pl.DataFrame,
    targets: pl.DataFrame,
    by: list[str],
    x: np.ndarray,
    n_bootstrap: int,
    seed: int,
    *,
    continuous: bool = False,
    scale_f_log: bool = True,
    maximization: bool = False,
    pairs: str = "common",
    divide_by_dimension: bool = False,
    stopped: str = "restart",
    fval_var: str = "raw_y",
    eval_var: str = "evaluations",
):
    """The replicate ECDFs of the groups of ``by`` at the budgets ``x`` (sorted,
    distinct), and the draws they come from (``Replicates``)."""
    # #lizard forgives  (one bootstrap pass: resample, restart, accumulate)
    restart = restarts(stopped)
    with warnings.catch_warnings():  # get_ecdf has warned about the pairs
        warnings.filterwarnings("ignore", "the groups of by do not have the same")
        data, targets = _prepare(
            data, targets, by, scale_f_log=scale_f_log, pairs=pairs, fval_var=fval_var
        )
    if continuous:
        steps = _quality(data, targets, maximization, scale_f_log, fval_var)
    else:
        steps = _hits(data, targets, maximization, fval_var, eval_var)
    steps = steps.with_columns(inc=pl.col("dy") * pl.col("weight"))
    hits, runs = _restart_input(
        data,
        steps,
        by,
        continuous=continuous,
        maximization=maximization,
        fval_var=fval_var,
        eval_var=eval_var,
    )
    # the runs in the order of the sampled restarts: by run set, final level, run id
    sets = list(dict.fromkeys([*by, *PAIR]))
    names = data.group_by("run_id").agg(pl.col(sets).first())
    runs = runs.join(names, on="run_id", maintain_order="left").with_row_index(
        "_position"
    )
    runs = runs.with_columns(
        _set=pl.col("run_set").rank("dense").cast(pl.Int64) - 1,
        _start=pl.col("_position").min().over("run_set").cast(pl.Int64),
        _size=pl.len().over("run_set").cast(pl.Int64),
        _group=pl.struct(by).rank("dense").cast(pl.Int64) - 1,
    )
    order = runs.select("run_id", pl.col("_position").cast(pl.Int64))
    set_rows = runs.unique("_set", keep="first", maintain_order=True)
    sizes = runs.group_by("_set", maintain_order=True).len()["len"].to_numpy()
    counts = _counts(
        [tuple(r) for r in set_rows.select(sets).rows()], sizes, n_bootstrap, seed
    )
    groups = set_rows.unique("_group", keep="first", maintain_order=True)
    group = runs["_group"].to_numpy()  # the run sets of a group are consecutive
    if (np.diff(group) < 0).any():  # an invariant of run_sets, kept under -O
        raise RuntimeError("internal: the run sets of a group are not consecutive")
    bounds = np.searchsorted(group, np.arange(groups.height + 1))
    shares = _steps(steps, order, x, _x(eval_var, divide_by_dimension))
    result = np.empty((n_bootstrap, groups.height, x.size))
    for g in range(groups.height):
        part = slice(bounds[g], bounds[g + 1])
        result[:, g] = counts[:, part].astype(float) @ shares[part]
    if restart:  # each increment at the first budget at or after it, cumulated
        added = np.zeros_like(result)
        hits = hits.join(
            runs.select("run_id", "_position", "_set", "_start"),
            on="run_id",
            maintain_order="left",
        ).with_columns(horizon=_evaluations(float(x[-1]), divide_by_dimension))
        size = max(1, BATCH // max(1, hits.height))
        for first in range(0, n_bootstrap, size):
            stop = first + size
            part = counts[first:stop]
            extra = _resampled_restarts(
                hits,
                runs,
                part,
                first,
                by=by,
                x=x,
                divide_by_dimension=divide_by_dimension,
                eval_var=eval_var,
            )
            extra = extra.join(
                groups.select(*by, "_group"),
                on=by,
                nulls_equal=True,
                maintain_order="left",
            )
            np.add.at(
                added,
                (
                    extra[REPLICATE].to_numpy(),
                    extra["_group"].to_numpy(),
                    extra["_column"].to_numpy(),
                ),
                extra["inc"].to_numpy(),
            )
        result += np.cumsum(added, axis=2)
    return Replicates(groups.select(by), result, order.select("run_id"), counts)


@upgrade_hints
@directed
def get_ecdf_band(  # pylint: disable=too-many-arguments,too-many-locals
    data: pl.DataFrame,
    targets: pl.DataFrame | None = None,
    by: Sequence[str] = ("algorithm_name",),
    *,
    x_values: Iterable[float] | None = None,
    n_bootstrap: int = 1000,
    level: float = 0.9,
    seed: int = 0,
    eval_var: str = "evaluations",
    **options,
) -> pl.DataFrame:
    """The ECDF of each group of ``by`` with its bootstrap band
    (Definitions: ECDF, EC-11).

    ``ecdf`` is ``get_ecdf`` at the budgets ``x_values``. The band is the
    pointwise percentile interval of ``n_bootstrap`` replicates: in each, the runs
    of every run set (a group on a (function, dimension) pair) are drawn with
    replacement, as many as the set has, and the ECDF of the drawn runs is
    computed as ``get_ecdf`` computes it, with the same targets: by default with
    simulated restarts drawn from the drawn runs (EC-7). ``lower`` and ``upper``
    are the (1 - level)/2 and (1 + level)/2 quantiles (type 7) of the replicates
    at each budget. Each run set's draws come from a generator seeded with
    ``seed`` and the set's group values and pair, over its runs by final value and
    run id, so the band is reproducible and a group's band does not depend on the
    other groups.

    With restarts the band costs about ``n_bootstrap`` times the restarts of
    ``get_ecdf``, less when the failed runs share their budget (as when they all
    ran out of the same budget); with ``stopped="carry_forward"`` far less.

    Args:
        data, targets, by: as in ``get_ecdf``. Default targets are computed once
            (``targets.get_ecdf_targets``) and kept in every replicate.
        x_values: the budgets of the band (the display grid); by default 50
            log-spaced from the smallest to the largest x of ``data``, rounded
            to integers unless divided by the dimension.
        n_bootstrap: the number of replicates.
        level: the band's confidence level, in (0, 1).
        seed: the seed of the draws, a non-negative integer.
        eval_var: the evaluations column.
        **options: the options of ``get_ecdf``: ``continuous``, ``scale_f_log``,
            ``maximization``, ``pairs``, ``divide_by_dimension``, ``stopped``
            (``"restart"`` or ``"carry_forward"``) and ``fval_var``.

    Returns:
        pl.DataFrame: ``by``, ``eval_var``, ``ecdf``, ``lower`` and ``upper``;
            with restarts also ``n_restarted``, as ``get_ecdf``.
    """
    # #lizard forgives  (get_ecdf's options plus the bootstrap's)
    if n_bootstrap < 1 or not 0 < level < 1:
        raise ValueError("need n_bootstrap >= 1 and 0 < level < 1")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, not {seed!r}")
    if options.get("stopped") == EXACT:
        raise ValueError(
            f"the band samples its restarts: stopped='restart' or 'carry_forward', "
            f"not {EXACT!r} (n_bootstrap times its cost)"
        )
    if targets is None:
        targets = get_ecdf_targets(
            data,
            _kind(options.get("scale_f_log", True)),
            fval_var=options.get("fval_var", "raw_y"),
        )
    divide = options.get("divide_by_dimension", False)
    if x_values is None:
        x = _grid(data, eval_var, divide)
    else:
        x = np.unique(np.asarray(list(x_values), dtype=float))
    ecdf = get_ecdf(data, targets, by, x_values=x, eval_var=eval_var, **options)
    data, groups = _one_group(data, by)
    replicates = _replicates(
        data, targets, groups, x, n_bootstrap, seed, eval_var=eval_var, **options
    )
    quantiles = [(1 - level) / 2, (1 + level) / 2]
    lower, upper = np.quantile(replicates.values, quantiles, axis=0)
    rows = np.repeat(np.arange(replicates.groups.height), x.size)
    band = (
        replicates.groups[rows]
        .with_columns(
            pl.Series(eval_var, np.tile(x, replicates.groups.height)),
            lower=pl.Series(lower.ravel()),
            upper=pl.Series(upper.ravel()),
        )
        .drop(ALL, strict=False)
    )
    keys = [*[c for c in groups if c != ALL], eval_var]
    ecdf = ecdf.join(band, on=keys, how="left", nulls_equal=True, maintain_order="left")
    return ecdf.select(
        *keys, "ecdf", "lower", "upper", pl.exclude(*keys, "ecdf", "lower", "upper")
    )
