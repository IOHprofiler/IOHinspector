"""Each run's AOCC up to a budget (``docs/definitions/statistics.md``, ST-1 to
ST-3), and the deprecated ``get_aocc``."""

import warnings
from collections.abc import Iterable, Sequence

import polars as pl

from .._upgrade import upgrade_hints
from ..targets import PAIR
from .ecdf import _axis, _quality, _with_targets, _x, get_ecdf_auc
from .utils import runs_of


def get_aocc_sample(  # pylint: disable=too-many-arguments
    data: pl.DataFrame,
    budgets: Iterable[float],
    targets: pl.DataFrame | None = None,
    by: Sequence[str] = ("algorithm_name",),
    *,
    b_lo: float = 1.0,
    scale_eval_log: bool = False,
    scale_f_log: bool = True,
    maximization: bool = False,
    divide_by_dimension: bool = False,
    fval_var: str = "raw_y",
    eval_var: str = "evaluations",
) -> pl.DataFrame:
    """Each run's AOCC up to each budget b of ``budgets`` (ST-1 to ST-3): the
    normalised area under its quality q (EC-5) over [``b_lo``, b], exact.

    q is the continuum ECDF's quality of the run's best-so-far value between its
    pair's smallest and largest target, 0 before its first logged evaluation. A
    run that stopped before b keeps its final quality (ST-2) and is flagged
    ``stopped``. The mean over a run set is ``get_ecdf_auc(continuous=True,
    stopped="carry_forward")`` up to b. A grid of budgets costs one pass, so a
    view can follow b without recomputing (ST-3).

    Args:
        data, targets: as in ``get_ecdf``; the targets set the bounds of q.
        budgets: the budgets b on the x axis (evaluations, divided by the
            dimension with ``divide_by_dimension``), each above ``b_lo``.
        by: the columns kept per run, such as the groups and the block columns.
        b_lo, scale_eval_log: as in ``get_ecdf_auc``.
        scale_f_log, maximization, divide_by_dimension, fval_var, eval_var: as
            the options of ``get_ecdf``.

    Returns:
        pl.DataFrame: per run and budget: ``run_id``, ``by``, ``function_id``,
            ``dimension``, ``budget``, ``aocc`` and ``stopped`` (B_i < b).
    """
    x = sorted({float(b) for b in budgets})
    if not x:
        raise ValueError("get_aocc_sample needs at least one budget")
    _axis(pl.col("x"), b_lo, x[0], scale_eval_log)  # every budget above b_lo
    t, t_lo, _ = _axis(pl.col("x"), b_lo, x[-1], scale_eval_log)
    grid = pl.DataFrame({"x": x}, schema={"x": pl.Float64})
    keys = list(dict.fromkeys(["run_id", *by, *PAIR]))
    data, targets = _with_targets(data, targets, scale_f_log, fval_var)
    rows = _quality(data, targets, maximization, scale_f_log, fval_var)
    rows = rows.select("run_id", x=_x(eval_var, divide_by_dimension), q="q")
    start = rows.select("run_id").unique().with_columns(x=pl.lit(0.0), q=pl.lit(0.0))
    width = pl.col("t").diff().fill_null(0.0)
    steps = (  # each run's q from t on, and its area up to t
        pl.concat([start, rows])
        .sort("run_id", "x", maintain_order=True)
        .with_columns(t=t)
        .with_columns(
            area=(pl.col("q").shift(1, fill_value=0.0) * width).cum_sum().over("run_id")
        )
        .unique(["run_id", "t"], keep="last", maintain_order=True)
        .select("run_id", "q", "area", t_step="t")
        .sort("t_step")
    )
    runs = runs_of(data, keys, eval_var).with_columns(
        used=_x("evals_used", divide_by_dimension)
    )
    at = runs.join(grid, how="cross").with_columns(t=t).sort("t")
    at = at.join_asof(
        steps, left_on="t", right_on="t_step", by="run_id", check_sortedness=False
    )
    area = pl.col("area") + pl.col("q") * (pl.col("t") - pl.col("t_step"))
    return at.select(
        *keys,
        budget="x",
        aocc=area / (pl.col("t") - t_lo),
        stopped=pl.col("used") < pl.col("x"),
    ).sort(*keys, "budget")


@upgrade_hints
def get_aocc(
    data: pl.DataFrame,
    eval_max: int,
    fval_var: str = "eaf",
    by: Sequence[str] = ("function_name", "algorithm_name"),
    scale_eval_log: bool = False,
) -> pl.DataFrame:
    """Deprecated in 0.2.0: use ``get_ecdf_auc(data, continuous=True)`` on the raw
    function values, which normalises them per (function, dimension) pair (EC-5).

    The mean over the runs of each group of ``by`` of the normalised area under
    ``fval_var``, a quality in [0, 1] such as the ``eaf`` of ``transform_fval``,
    over the evaluations [1, ``eval_max``] (log10 with ``scale_eval_log``), in the
    column ``AOCC``. Since 0.2.0 this is ``get_ecdf_auc``, so unlike 0.0.8 the area
    starts at evaluation 1 (not 0) and is divided by ``eval_max - 1``; it is of the
    best-so-far quality, clipped to [0, 1]; a run has 0 before its first logged
    evaluation (not its smallest value); and an empty range raises ``ValueError``.
    As in 0.0.8 there are no simulated restarts (EC-7: ``stopped="carry_forward"``).
    """
    warnings.warn(
        "get_aocc is deprecated since 0.2.0; use get_ecdf_auc(data, continuous=True)",
        DeprecationWarning,
        stacklevel=3,
    )
    # one pair unless by names it: the mean over runs, as before
    data = data.with_columns(pl.lit(0).alias(c) for c in PAIR if c not in by)
    bounds = pl.DataFrame({"target": [0.0, 1.0]})
    auc = get_ecdf_auc(
        data,
        data.select(PAIR).unique().join(bounds, how="cross"),
        by,
        b_hi=eval_max,
        scale_eval_log=scale_eval_log,
        continuous=True,
        scale_f_log=False,
        maximization=True,
        stopped="carry_forward",
        fval_var=fval_var,
    )
    return auc.rename({"auc": "AOCC"})
