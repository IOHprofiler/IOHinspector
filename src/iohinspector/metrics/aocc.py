"""Each run's AOCC up to a budget (Definitions: Workbench statistics, ST-1 to
ST-3), and the deprecated ``get_aocc``."""

import warnings
from collections.abc import Iterable, Sequence

import numpy as np
import polars as pl

from .._upgrade import upgrade_hints
from ..direction import directed
from ..targets import PAIR
from .ecdf import _axis, _quality, _with_targets, _x, get_ecdf_auc
from .restarts import EXACT, restarts
from .utils import runs_of


@directed
def get_aocc_sample(  # pylint: disable=too-many-arguments,too-many-locals
    data: pl.DataFrame,
    budgets: Iterable[float],
    targets: pl.DataFrame | None = None,
    by: Sequence[str] = ("algorithm_name",),
    *,
    b_lo: float = 1.0,
    scale_eval_log: bool = False,
    scale_f_log: bool = True,
    maximization: bool | None = None,
    divide_by_dimension: bool = False,
    fval_var: str = "raw_y",
    eval_var: str = "evaluations",
    stopped: str = "carry_forward",
    seed: int | None = 0,
) -> pl.DataFrame:
    """Each run's AOCC up to each budget b of ``budgets`` (Definitions: Workbench
    statistics, ST-1 to ST-3): the
    normalised area under its quality q (EC-5) over [``b_lo``, b], exact.

    q is the continuum ECDF's quality of the run's best-so-far value between its
    pair's smallest and largest target, 0 before its first logged evaluation. A
    run that stopped before b (B_i < b: its ``evals_used``, or else its last
    logged evaluation) is flagged ``stopped`` and keeps its final quality
    (``stopped="carry_forward"``, ST-2), or is continued by its own chain of
    simulated restarts (``"restart"``, ST-9). The mean over a run set is
    ``get_ecdf_auc(continuous=True, stopped="carry_forward")`` up to b. A grid of
    budgets costs one pass, so a view can follow b without recomputing (ST-3);
    a run's chain does not depend on the grid, so this holds with restarts too.

    Args:
        data, targets: as in ``get_ecdf``; the targets set the bounds of q.
        budgets: the budgets b on the x axis (evaluations, divided by the
            dimension with ``divide_by_dimension``), each above ``b_lo``.
        by: the columns kept per run, such as the groups and the block columns.
        b_lo, scale_eval_log: as in ``get_ecdf_auc``.
        scale_f_log, maximization, divide_by_dimension, fval_var, eval_var: as
            the options of ``get_ecdf``.
        stopped: ``"carry_forward"`` (default) or ``"restart"`` (ST-9): after its
            B_i evaluations a stopped run is followed by runs drawn uniformly
            with replacement from its run set (its group of ``by`` on its pair),
            each for its own budget, until the largest budget; its quality is
            the best over the chain. A run with the best final quality of its
            set is not restarted, and a chain stops once it has drawn one.
        seed: the seed of the restarts. Run i's draws are the uniform doubles of
            ``numpy.random.default_rng([seed, run_id])``, so its chain is the
            same in every process, for every grid of budgets and every other
            run set in ``data``; None draws a fresh seed.

    Returns:
        pl.DataFrame: per run and budget: ``run_id``, ``by``, ``function_id``,
            ``dimension``, ``budget``, ``aocc`` and ``stopped`` (B_i < b).
    """
    # #lizard forgives  (the options of get_ecdf_auc plus the restarts of ST-9)
    x = sorted({float(b) for b in budgets})
    if not x:
        raise ValueError("get_aocc_sample needs at least one budget")
    restart = restarts(stopped)
    if stopped == EXACT:
        raise ValueError(
            "get_aocc_sample restarts each run by its own chain (ST-9): "
            "stopped='restart' or 'carry_forward'"
        )
    _axis(pl.col("x"), b_lo, x[0], scale_eval_log)  # every budget above b_lo
    t, t_lo, _ = _axis(pl.col("x"), b_lo, x[-1], scale_eval_log)
    grid = pl.DataFrame({"x": x}, schema={"x": pl.Float64})
    keys = list(dict.fromkeys(["run_id", *by, *PAIR]))
    data, targets = _with_targets(data, targets, scale_f_log, fval_var)
    rows = _quality(data, targets, maximization, scale_f_log, fval_var)
    runs = runs_of(data, keys, eval_var)
    if restart:
        chained = (keys, x[-1], seed, eval_var, divide_by_dimension)
        rows = _chains(rows, runs, *chained)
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
    runs = runs.with_columns(used=_x("evals_used", divide_by_dimension))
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


def _chains(  # pylint: disable=R0913,R0914,R0917
    rows: pl.DataFrame,
    runs: pl.DataFrame,
    keys: list[str],
    x_hi: float,
    seed: int | None,
    eval_var: str,
    divide_by_dimension: bool,
) -> pl.DataFrame:
    """``rows`` (``_quality``'s) with the rows of each run that stopped before
    ``x_hi`` replaced by its chain of simulated restarts (ST-9): the rows of the
    runs it drew, shifted by the evaluations before them, and q the best over
    the chain so far. ``runs`` is ``runs_of(data, keys)``. Only ``run_id``,
    ``eval_var`` (Float64), ``q`` and ``dimension`` are kept."""
    # #lizard forgives  (one procedure, ST-9, kept in one place)
    sets = [c for c in keys if c != "run_id"]
    finals = rows.group_by("run_id").agg(final=pl.col("q").max())
    runs = (
        runs.join(finals, on="run_id")
        .with_columns(run_set=pl.struct(sets).rank("dense"))
        .sort("run_set", "run_id")  # positions in a set by run id (R1-B1)
        .with_columns(
            position=pl.int_range(pl.len()).over("run_set"),
            size=pl.len().over("run_set"),
            best=pl.col("final") == pl.col("final").max().over("run_set"),
        )
    )
    ids = runs["run_id"]
    if not ids.dtype.is_integer() or (ids < 0).any():
        ids = ids.rank("dense")
    keyed = ids.to_list()
    used = np.maximum(runs["evals_used"].to_numpy(), 1)
    scale = runs["dimension"].to_numpy() if divide_by_dimension else np.ones(len(runs))
    size, best = runs["size"].to_numpy(), runs["best"].to_numpy()
    first = np.arange(len(runs)) - runs["position"].to_numpy()
    if seed is None:
        seed = int(np.random.SeedSequence().entropy)  # type: ignore[arg-type]
    chain = []  # (owner, drawn run, evaluations before it), as positions in runs
    for i in np.flatnonzero((used / scale < x_hi) & ~best):
        rng, end = np.random.default_rng([seed, keyed[i]]), used[i]
        chain.append((i, i, 0))
        u, k = rng.random(16), 0
        while end / scale[i] < x_hi:  # one restart more while it can improve
            if k == u.size:  # the next doubles of the same stream
                u, k = rng.random(2 * u.size), 0
            j = first[i] + min(int(u[k] * size[i]), size[i] - 1)
            chain.append((i, j, end))
            end, k = end + used[j], k + 1
            if best[j]:
                break
    if not chain:
        return rows
    owner, drawn, offset = (np.array(c) for c in zip(*chain))
    segments = pl.DataFrame(
        {
            "owner": runs["run_id"].gather(owner),
            "run_id": runs["run_id"].gather(drawn),
            "offset": offset.astype(np.float64),
            "segment": np.arange(owner.size),
        }
    )
    e = pl.col(eval_var).cast(pl.Float64)
    columns = rows.select("run_id", e, "q", "dimension").with_row_index("row")
    chains = (
        segments.join(columns, on="run_id")
        .select(
            "segment",
            "row",
            run_id="owner",
            **{eval_var: e + pl.col("offset")},
            q="q",
            dimension="dimension",
        )
        .sort("run_id", eval_var, "segment", "row")
        .select("run_id", eval_var, pl.col("q").cum_max().over("run_id"), "dimension")
    )
    owners = segments["owner"].unique().implode()
    rest = columns.drop("row").filter(pl.col("run_id").is_in(owners).not_())
    return pl.concat([rest, chains])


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
