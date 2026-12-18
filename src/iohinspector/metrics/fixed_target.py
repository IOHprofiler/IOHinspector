"""Runtime summary at fixed targets (Definitions: Runtime, RT-1..RT-7)."""

from collections.abc import Callable, Iterable, Sequence

import numpy as np
import polars as pl

from .._upgrade import upgrade_hints
from ..align import align_data
from ..direction import directed
from ..targets import PAIR, get_target_dt, seq_fv
from .ecdf import ALL, _one_group, _weights
from .utils import QUANTILES, custom, name_run_sets, runs_of

#: the aggregates of ``get_ert_over_pairs`` (RT-7, Q-RT-3)
AGGREGATES = ("geometric", "arithmetic", "pooled")


def _type3(t: pl.Expr, n: pl.Expr, pct: int) -> pl.Expr:
    """The Hyndman-Fan type 3 ``pct`` % quantile of the first ``n`` values of ``t``,
    which are sorted: order statistic round-half-even(n p), at least the first;
    null when n = 0."""
    q, r = n * pct // 100, n * pct % 100
    rank = q + (r > 50).cast(pl.Int64) + ((r == 50) & (q % 2 == 1)).cast(pl.Int64)
    i = pl.max_horizontal(pl.min_horizontal(rank, n) - 1, 0)
    return pl.when(n > 0).then(t.get(i))


@upgrade_hints
@directed
def aggregate_running_time(  # pylint: disable=R0913,R0914,R0917
    data: pl.DataFrame,
    eval_var: str = "evaluations",
    fval_var: str = "raw_y",
    by: Sequence[str] = ("algorithm_name",),
    f_min: float | None = None,
    f_max: float | None = None,
    scale_f_log: bool = True,
    eval_max: int | None = None,
    maximization: bool | None = None,
    custom_op: Callable[[pl.Series], float] | None = None,
    *,
    targets: Iterable[float] | None = None,
    k: float = 10,
    include_unfinished: bool = True,
) -> pl.DataFrame:
    """Runtime summary of each run set (a group of ``by``) at each target.

    Definitions: Runtime. Each run's budget B_i is its
    ``evals_used`` (``DataManager.load(include_columns=["evals_used"])``), or else
    its last logged evaluation. A run succeeds at a target when it reaches it
    within the cap ``eval_max`` (C); a failed run is charged min(B_i, C) (RT-1).

    Args:
        data: the runs, with ``run_id``, ``eval_var``, ``fval_var`` and ``by``.
        eval_var: the column of evaluation numbers.
        fval_var: the column of function values.
        by: the columns that make a run set: runs columns or descriptors.
        f_min: the smallest default target; when None the data's minimum,
            under log scale its smallest positive value (TG-3).
        f_max: the largest default target; the data's maximum when None.
        scale_f_log: whether the default targets are log-spaced.
        eval_max: the budget cap C; None for no cap.
        maximization: whether larger function values are better. None (default): from the runs'
            ``maximization`` column, else False.
        custom_op: a further statistic of each target's runtimes (``inf`` for a
            failure), as a column named after the function.
        targets: the targets; 50 between ``f_min`` and ``f_max`` when None.
        k: the PAR-k penalty factor (RT-3).
        include_unfinished: quantiles over all runs, a failure counting as ``inf``
            (RT-5); False for the successful runs only (IOHanalyzer).

    Returns:
        pl.DataFrame: per run set and target (``fval_var``): ``n_runs``,
            ``n_success``, ``success_ratio``, ``ERT`` (``inf`` without a success,
            RT-2), ``par_{k}`` (cutoff C, or else the largest B_i), ``mean``,
            ``median`` and ``sd`` of the successful runtimes (RT-4), and the type 3
            quantiles ``q2`` ... ``q98`` (RT-5).
    """
    # #lizard forgives  (the public signature of 0.0.x plus the RT options)
    if targets is None:
        targets = seq_fv(data[fval_var], 50, log=scale_f_log, lower=f_min, upper=f_max)
    hits = align_data(
        data.select("run_id", eval_var, fval_var),
        targets,
        x_col=fval_var,
        y_col=eval_var,
        maximization=maximization,
    )
    runs = runs_of(data, by, eval_var)
    t, budget = pl.col(eval_var), pl.col("evals_used").cast(pl.Float64)
    cap = np.inf if eval_max is None else eval_max
    # a failure is inf, so sorting puts the successes first in every group
    hits = (
        hits.lazy()
        .with_columns(pl.when(t <= cap).then(t).otherwise(np.inf).alias(eval_var))
        .join(runs.lazy().select("run_id", "run_set", "evals_used"), on="run_id")
        .with_columns(
            charge=pl.min_horizontal(budget, cap),
            cutoff=budget if eval_max is None else pl.lit(float(cap)),
        )
        .sort(eval_var)
    )
    ok = t.is_finite()
    n_runs, n_success = pl.len().cast(pl.Int64), ok.sum().cast(pl.Int64)
    n_quantile = n_runs if include_unfinished else n_success
    aggregations = [
        n_runs.alias("n_runs"),
        n_success.alias("n_success"),
        t.filter(ok).sum().alias("solved"),  # by the sum of hitting times and
        pl.col("charge").filter(~ok).sum().alias("charged"),  # charged budgets
        pl.col("cutoff").max(),
        t.filter(ok).mean().alias("mean"),
        t.filter(ok).median().alias("median"),
        t.filter(ok).std().alias("sd"),
        *(_type3(t, n_quantile, pct).alias(f"q{pct}") for pct in QUANTILES),
    ]
    if custom_op is not None:
        aggregations.append(custom(custom_op, t))
    n, n_s, solved = pl.col("n_runs"), pl.col("n_success"), pl.col("solved")
    summary = hits.group_by("run_set", fval_var).agg(aggregations).collect()
    summary = summary.with_columns(
        success_ratio=n_s / n,
        ERT=(solved + pl.col("charged")) / n_s,
        **{f"par_{k:g}": (solved + (n - n_s) * k * pl.col("cutoff")) / n},
    ).drop("solved", "charged", "cutoff")
    return name_run_sets(summary, runs, by, fval_var)


def _target_table(  # pylint: disable=R0913,R0917
    data: pl.DataFrame, targets, by, maximization, fval_var, eval_var
):
    """One target per pair for each value of the key columns, and the key columns:
    the table's columns besides the pair and ``target``, or ``target`` for values
    applied to every pair; none for ``get_target_dt``'s target per pair (TG-4)."""
    if targets is None:
        table = get_target_dt(
            data,
            "fixed_target",
            maximization=maximization,
            fval_var=fval_var,
            eval_var=eval_var,
            by=[c for c in by if c != ALL],
        )
        key = []
    elif isinstance(targets, pl.DataFrame):
        table = targets
        key = [c for c in targets.columns if c not in (*PAIR, "target")]
    else:
        values = np.atleast_1d(np.asarray(targets, dtype=float))
        table = (
            data.select(PAIR)
            .unique()
            .join(pl.DataFrame({"target": values}), how="cross")
        )
        key = ["target"]
    table = table.cast({c: data.schema[c] for c in PAIR}).with_columns(
        pl.col("target").cast(pl.Float64)
    )
    if table.group_by([*PAIR, *key]).len()["len"].max() != 1:
        raise ValueError(
            "targets: one target per (function_id, dimension) for each value of "
            f"the other columns {key}; add a column that tells the targets apart"
        )
    return table, key


def _pair_runtimes(  # pylint: disable=R0913
    data, table, sets, key, *, eval_max, maximization, fval_var, eval_var
):
    """Per run set of ``sets`` (with the pair columns) and target row of ``table``:
    ``n_runs``, ``n_success`` (hit within the cap C) and ``evals``, the hitting
    times of the successes plus min(B_i, C) of the failures (RT-1)."""
    targets = table.partition_by(PAIR, as_dict=True)
    hits = [
        align_data(
            rows.select("run_id", eval_var, fval_var),
            targets[pair]["target"].unique(maintain_order=True),
            x_col=fval_var,
            y_col=eval_var,
            maximization=maximization,
        ).select(
            "run_id",
            pl.col(eval_var).cast(pl.Float64).alias("_hit"),
            pl.col(fval_var).cast(pl.Float64).alias("target"),
        )
        for pair, rows in data.partition_by(PAIR, as_dict=True).items()
    ]
    if not hits:
        raise ValueError("no (function_id, dimension) pair of data has a target")
    cap = np.inf if eval_max is None else float(eval_max)
    hit, used = pl.col("_hit"), pl.col("evals_used").cast(pl.Float64)
    success = hit.is_finite() & (hit <= cap)
    charge = pl.when(success).then(hit).otherwise(pl.min_horizontal(used, cap))
    return (
        pl.concat(hits)
        .join(runs_of(data, sets, eval_var).drop("run_set"), on="run_id")
        .join(table, on=[*PAIR, "target"])
        .with_columns(_success=success, _charge=charge)  # polars 1: not inside agg
        .group_by([*sets, *key])
        .agg(
            n_runs=pl.len().cast(pl.Int64),
            n_success=pl.col("_success").sum().cast(pl.Int64),
            evals=pl.col("_charge").sum(),
        )
    )


@upgrade_hints
@directed
def get_ert_over_pairs(  # pylint: disable=too-many-arguments,too-many-locals
    data: pl.DataFrame,
    targets: pl.DataFrame | float | Iterable[float] | None = None,
    by: Sequence[str] = ("algorithm_name",),
    *,
    aggregate: str = "geometric",
    pairs: str = "common",
    divide_by_dimension: bool = False,
    eval_max: int | None = None,
    maximization: bool | None = None,
    fval_var: str = "raw_y",
    eval_var: str = "evaluations",
) -> pl.DataFrame:
    """The ERT of each group of ``by`` over its (function, dimension) pairs
    (Definitions: Runtime, RT-7): by default the geometric mean of
    its per-pair ERTs, each at the pair's target, each pair with equal weight.

    The per-pair ERT is RT-1: the hitting times of the runs that reach the target
    within the cap ``eval_max`` plus min(B_i, C) of the others, divided by the
    successes (B_i the run's ``evals_used``, or else its last logged evaluation);
    +inf without a success (RT-2), so the geometric mean is +inf when a group
    fails on some pair, and ``n_solved`` says on how many it did not. The pairs
    are those every group has (``pairs="common"``) or each group's own
    (``"all"``); both warn when the groups' pairs differ (EC-2).

    Args:
        data: the runs' logged rows: ``run_id``, the pair columns, ``by``,
            ``eval_var`` and ``fval_var`` (and ``evals_used`` if loaded).
        targets: a table with ``function_id``, ``dimension`` and ``target``, one
            target per pair for each value of its other columns (such as
            ``relative`` from ``targets.get_relative_targets``), which are kept as
            keys; or a value, or values, applied to every pair (such as a BBOB
            precision), kept as ``target``; or None for one default target per
            pair (``targets.get_target_dt``, TG-4).
        by: the columns that make a group: descriptors or runs columns. Pair
            columns in ``by`` aggregate over the other pair column only, such as
            the functions of each dimension.
        aggregate: ``"geometric"`` (default) mean of the per-pair ERTs,
            ``"arithmetic"`` mean, or ``"pooled"``: all charged evaluations over
            all successes, as if the pairs were one run set (Definitions: Runtime,
            Q-RT-3).
        pairs: ``"common"`` or ``"all"``, as in ``get_ecdf``.
        divide_by_dimension: divide each pair's ERT (and, pooled, each run's
            evaluations) by its dimension.
        eval_max: the budget cap C; None for none.
        maximization: whether larger values are better. None (default): from the runs'
            ``maximization`` column, else False.
        fval_var, eval_var: the value and evaluations columns.

    Returns:
        pl.DataFrame: per group and key: ``n_pairs``, ``n_solved`` (the pairs
            with a success), ``n_runs`` and ``n_success`` (summed over the pairs),
            ``success_ratio`` (the mean of the pairs' success ratios) and ``ERT``.
    """
    # #lizard forgives  (get_ert's options plus the aggregate over pairs)
    if aggregate not in AGGREGATES:
        raise ValueError(f"aggregate {aggregate!r}: one of {AGGREGATES}")
    data, by = _one_group(data, by)
    table, key = _target_table(data, targets, by, maximization, fval_var, eval_var)
    pairs_with_targets = table.select(PAIR).unique()
    data = data.join(pairs_with_targets, on=PAIR, how="semi", maintain_order="left")
    data = _weights(data, by, pairs, stacklevel=6).drop("weight")
    sets = list(dict.fromkeys([*by, *PAIR]))
    per_pair = _pair_runtimes(
        data,
        table,
        sets,
        key,
        eval_max=eval_max,
        maximization=maximization,
        fval_var=fval_var,
        eval_var=eval_var,
    )
    evals = pl.col("evals")
    if divide_by_dimension:
        evals = evals / pl.col("dimension").cast(pl.Float64)
    ert = evals / pl.col("n_success")
    value = {
        "geometric": ert.log().mean().exp(),
        "arithmetic": ert.mean(),
        "pooled": evals.sum() / pl.col("n_success").sum(),
    }[aggregate]
    n_runs, n_success = pl.col("n_runs"), pl.col("n_success")
    result = per_pair.group_by([*by, *key]).agg(
        n_pairs=pl.len().cast(pl.Int64),
        n_solved=(n_success > 0).sum().cast(pl.Int64),
        n_runs=n_runs.sum(),
        n_success=n_success.sum(),
        success_ratio=(n_success / n_runs).mean(),
        ERT=value,
    )
    keys = list(dict.fromkeys([*by, *key]))
    return result.sort(keys, nulls_last=True).drop(ALL, strict=False)
