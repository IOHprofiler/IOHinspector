"""Alignment of runs on a grid of evaluations or of function values."""

from collections.abc import Iterable, Sequence

import numpy as np
import polars as pl

from ._upgrade import removed_names, upgrade_hints

__all__ = ["align_data"]
__getattr__ = removed_names(__name__)
RUN = "_run"


def best_so_far(value: str | pl.Expr, maximization: bool = False) -> pl.Expr:
    """The running best of ``value`` (a column name or expression), in row order;
    apply ``.over`` per run (AL-6)."""
    v = pl.col(value) if isinstance(value, str) else value
    return v.cum_max() if maximization else v.cum_min()


@upgrade_hints
def align_data(  # pylint: disable=R0913,R0914,R0917
    df: pl.DataFrame,
    x_values: Iterable[int | float],
    group_cols: Sequence[str] = ("run_id",),
    x_col: str = "evaluations",
    y_col: str = "raw_y",
    output: str = "long",
    maximization: bool = False,
    *,
    eval_var: str = "evaluations",
) -> pl.DataFrame:
    """Align every run (a group of ``group_cols``) on the values ``x_values``.

    Fixed budget (``x_col`` is ``eval_var``): ``y_col`` becomes the
    best-so-far value of each run, and each run gets the value it had at each
    evaluation in ``x_values``. Fixed target (``x_col`` is a function value
    column): ``x_col`` becomes the best-so-far value, and each run gets the
    ``y_col`` (evaluations) at which it first reached each target, ``inf`` for a
    target it never reached. Before a run's first logged evaluation its value is
    null (Definitions: Alignment, AL-5): metrics leave it out of their
    statistics but count the run. Works in one join for all runs. Rows are by
    value of ``x_values``, then by run in order of first appearance.

    Fixed budget with an ``evals_used`` column (the run's B_i from the run
    metadata, ``DataManager.load(include_columns=["evals_used"])``): each row
    also gets ``stopped``, whether the budget exceeds B_i (AL-9, FB-6); the value
    there is the run's final best value, carried forward. Without ``evals_used``
    there is no ``stopped`` column: the last logged evaluation is not B_i for
    sources that do not log the final evaluation.

    Args:
        df: at least ``x_col``, ``y_col`` and ``group_cols``, in evaluation order;
            optionally ``evals_used``.
        x_values: the evaluations, or function values, to align on; a value given
            twice counts once.
        group_cols: the columns that identify a run.
        x_col: the column to align on.
        y_col: the column to read at each aligned value.
        output: ``"long"``, or ``"wide"`` for one column per run.
        maximization: whether larger function values are better.
        eval_var: the evaluations column; aligning on it is the fixed-budget view.

    Returns:
        pl.DataFrame: one row per run and value of ``x_values`` (long), or one row
            per value of ``x_values`` and one column per run (wide).
    """
    group_cols = list(dict.fromkeys(group_cols))
    budget = x_col == eval_var
    fval = y_col if budget else x_col
    df = df.with_columns(best_so_far(fval, maximization).over(group_cols))
    stopped = budget and "evals_used" in df.columns
    if stopped:  # B_i per run, from the run metadata (AL-9)
        runs = df.group_by(group_cols, maintain_order=True).agg(
            pl.coalesce(pl.col("evals_used").max(), pl.col(x_col).max())
        )
        df = df.drop("evals_used")
    else:
        runs = df.select(group_cols).unique(maintain_order=True)
    runs = runs.with_row_index(RUN)  # a key per run: join_asof matches no null
    keys = runs.select(*group_cols, RUN)
    df = df.join(keys, on=group_cols, nulls_equal=True, maintain_order="left")
    # strict=False: a list such as [10, 1, 0.1] mixes ints and floats
    x = pl.DataFrame({x_col: pl.Series(x_values, strict=False)})
    x = x.cast({x_col: df.schema[x_col]})
    grid = runs.join(x.unique(maintain_order=True), how="cross")
    if not budget:  # the first row with each best-so-far value reaches it (AL-3)
        df = df.filter(pl.col(fval).is_first_distinct().over(RUN))
    df = df.drop(group_cols).sort(x_col, maintain_order=True)  # budget: last of ties
    result = grid.sort(x_col, maintain_order=True).join_asof(
        df,
        on=x_col,
        by=RUN,
        strategy="forward" if maximization and not budget else "backward",
        check_sortedness=False,
    )
    result = result.drop(RUN)
    if not budget:
        result = result.with_columns(pl.col(y_col).fill_null(np.inf))
    if stopped:
        result = result.with_columns(stopped=pl.col(x_col) > pl.col("evals_used"))
    if output == "long":
        return result
    return result.pivot(index=x_col, on=group_cols, values=y_col)
