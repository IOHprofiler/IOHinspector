"""Parameters, positions and constraint penalties (Definitions: Parameters),
and the sensitivity to configuration parameters (Definitions: Workbench statistics).

The functions but ``get_sensitivity`` take every logged row of the runs, not a
best-so-far load: ``DataManager.load(monotonic=False)``. Parameters are any extra
trace column, such as a step size; positions are ``x0`` ... (``positions.parquet``,
joined by ``load``).
"""

import math
import re
import warnings
from collections.abc import Callable, Iterable, Sequence

import numpy as np
import polars as pl

from ..align import align_data
from ..direction import directed
from ..targets import seq_fv, seq_rt
from .utils import describe


@directed
def get_parameter_sample(  # pylint: disable=too-many-arguments
    data: pl.DataFrame,
    parameters: Sequence[str],
    x_values: Iterable[float] | None = None,
    by: Sequence[str] = ("algorithm_name",),
    *,
    target: bool = False,
    eval_var: str = "evaluations",
    fval_var: str = "raw_y",
    maximization: bool | None = None,
) -> pl.DataFrame:
    """Each run's parameter values at budgets, or at targets (PA-1).

    At budget b: the value on the last logged row with evaluations <= b, carried
    forward after the run stopped; null before the run's first row. At target t
    (``target=True``): the value on the first row that reaches t (f <= t, or f >= t
    under maximisation); null when the run never reaches it. Both are lookups on
    the logged rows (``align_data``); no alignment matrix is built. The runtime
    and value samples are the lookups of ``eval_var`` at targets (the hitting
    time, ``inf`` when never reached) and of ``fval_var`` at budgets (the
    best-so-far value).

    Args:
        data: every logged row (``DataManager.load(monotonic=False)``), with
            ``run_id``, ``eval_var``, ``fval_var``, ``by`` and the ``parameters``.
        parameters: the columns to look up.
        x_values: the budgets, or the targets; when None 50 log-spaced ones over
            the data (``seq_rt``, ``seq_fv``).
        by: the columns that make a run set, kept in the result.
        target: look up at targets instead of budgets.
        eval_var: the column of evaluation numbers.
        fval_var: the column of function values.
        maximization: whether larger function values are better. None (default): from the runs'
            ``maximization`` column, else False.

    Returns:
        pl.DataFrame: one row per run and budget (``eval_var``) or target
            (``fval_var``): ``run_id``, ``by``, the budget or target and the
            ``parameters``.
    """
    keys = list(dict.fromkeys(["run_id", *by]))
    data = data.select(*dict.fromkeys([*keys, eval_var, fval_var, *parameters]))
    x_col, y_col = (fval_var, eval_var) if target else (eval_var, fval_var)
    if x_values is None:
        x_values = (seq_fv if target else seq_rt)(data[x_col], 50)
    aligned = align_data(
        data,
        x_values,
        group_cols=keys,
        x_col=x_col,
        y_col=y_col,
        maximization=maximization,
        eval_var=eval_var,
    )
    sample = aligned.select(*keys, x_col, *parameters)
    return sample.sort(*keys[1:], "run_id", x_col)  # by first


@directed
def get_parameter_summary(  # pylint: disable=too-many-arguments
    data: pl.DataFrame,
    parameters: Sequence[str],
    x_values: Iterable[float] | None = None,
    by: Sequence[str] = ("algorithm_name",),
    *,
    target: bool = False,
    eval_var: str = "evaluations",
    fval_var: str = "raw_y",
    maximization: bool | None = None,
) -> pl.DataFrame:
    """Summary of each parameter per run set (a group of ``by``) at budgets or
    targets, over the runs with a defined value (``get_parameter_sample``; PA-2).
    The arguments are those of ``get_parameter_sample``.

    Returns:
        pl.DataFrame: per run set, budget (``eval_var``) or target (``fval_var``) and
            ``parameter``: ``n_runs``, ``n_defined`` (the runs with a value),
            ``mean``, ``median``, ``sd`` (denominator n - 1) and the type 7
            quantiles ``q2`` ... ``q98``.
    """
    sample = get_parameter_sample(
        data,
        parameters,
        x_values,
        by,
        target=target,
        eval_var=eval_var,
        fval_var=fval_var,
        maximization=maximization,
    )
    keys = [c for c in sample.columns if c not in ("run_id", *parameters)]
    long = sample.cast({p: pl.Float64 for p in parameters}).unpivot(
        parameters, index=["run_id", *keys], variable_name="parameter"
    )
    summaries = long.group_by(*keys, "parameter").agg(describe(pl.col("value")))
    return summaries.sort(*keys, "parameter")


def get_logged_rows(
    data: pl.DataFrame,
    columns: Sequence[str] | None = None,
    by: Sequence[str] = ("algorithm_name",),
    *,
    eval_var: str = "evaluations",
) -> pl.DataFrame:
    """The logged rows of ``columns``, unaligned: the rows where all of them have a
    value. For a correlation view, two columns matched on (run, evaluation), such
    as a parameter and ``raw_y`` (PA-3; no coefficient is computed). For the
    positions view, the default: the positions ``x0`` ... of each run (add
    ``"instance"`` to ``by`` to show them per instance).

    Args:
        data: every logged row (``DataManager.load(monotonic=False)``).
        columns: the columns to show; by default the positions ``x0`` ...
        by: the columns kept per run, such as the groups.
        eval_var: the column of evaluation numbers.

    Returns:
        pl.DataFrame: ``run_id``, ``by``, ``eval_var`` and ``columns``, in data order.
    """
    if columns is None:
        columns = [c for c in data.columns if re.fullmatch(r"x\d+", c)]
        columns.sort(key=lambda c: int(c[1:]))
    keys = dict.fromkeys(["run_id", *by, eval_var, *columns])
    return data.select(*keys).drop_nulls(columns)


@directed
def apply_penalty(  # pylint: disable=too-many-arguments
    data: pl.DataFrame,
    method: str = "relative",
    *,
    factor: float = 1.0,
    exponent: float = 1.0,
    feasible: str | Callable[[pl.Expr], pl.Expr] = "zero",
    maximization: bool | None = None,
    violation: str = "violation",
    fval_var: str = "raw_y",
) -> pl.DataFrame:
    """``data`` with each function value f replaced by its penalised value g(f, v)
    (PA-4), so that best-so-far values, hitting times and every metric computed on
    the result include the penalty. Apply it to every logged row
    (``DataManager.load(monotonic=False)``).

    A row is infeasible when ``feasible`` says so: ``"zero"`` (v = 0 is feasible,
    so negative violations are infeasible; IOHexperimenter's rule), ``"nonpositive"``
    (v <= 0 is feasible; IOHanalyzer's rule) or a function of the violation
    expression, such as ``lambda v: v <= capacity`` for load-type violations (PA-6).
    A penalty always makes a value worse: it is added when minimising and
    subtracted when maximising. On infeasible rows, with c = ``factor`` and
    p = ``exponent``:

    - ``"ignore"``: f;
    - ``"relative"``: f + c * |v| ** p;
    - ``"absolute"``: f + c;
    - ``"value"``: c.

    Data whose logged values already contain the penalty (IOHexperimenter's
    ``SOFT``, ``HARD`` and ``OVERRIDE`` constraints) need ``"ignore"``.
    """
    if data[violation].null_count():
        raise ValueError(f"every row needs a {violation!r} value")
    v, f = pl.col(violation), pl.col(fval_var)
    rules = {"zero": v == 0, "nonpositive": v <= 0}
    if not callable(feasible) and feasible not in rules:
        raise ValueError(f"feasible is {sorted(rules)} or a callable, not {feasible!r}")
    sign = -1 if maximization else 1
    methods = {
        "ignore": f,
        "relative": f + sign * factor * v.abs() ** exponent,
        "absolute": f + sign * factor,
        "value": pl.lit(factor, pl.Float64),
    }
    if method not in methods:
        raise ValueError(f"method is one of {sorted(methods)}, not {method!r}")
    ok = feasible(v) if callable(feasible) else rules[feasible]
    penalised = pl.when(ok).then(f).otherwise(methods[method])
    return data.with_columns(penalised.alias(fval_var))


#: the largest full grid that ``get_sensitivity(incomplete="forest")`` fills
MAX_CELLS = 1_000_000
#: the trees of the random forest that predicts the missing cells (ST-10)
TREES = 100


def get_sensitivity(  # pylint: disable=too-many-arguments
    configurations: pl.DataFrame,
    value: str,
    parameters: Sequence[str],
    *,
    incomplete: str = "eta2",
    fallback: str | None = None,
    seed: int = 0,
) -> pl.DataFrame:
    """The share of the variance of ``value`` that each parameter's main effect
    explains (ST-8), over configurations on a grid of the ``parameters``.

    For a parameter with values v, each at n_v of the N configurations with mean
    y_v, the share is sum_v (n_v / N) (y_v - y)^2 over the variance of ``value``
    (both over N): the correlation ratio, which on a balanced full grid (every
    combination of the parameters' values equally often) is the first-order
    Sobol index under the uniform distribution over the grid. There 1 minus the
    sum of the shares is the share of the interactions.

    On any other grid (ST-10) the main effects are confounded, so the shares can
    add up to more than 1. ``incomplete="eta2"`` (default) gives the correlation
    ratios as above with a warning: max(0, 1 - their sum) is then what remains,
    not the share of the interactions. ``incomplete="forest"`` decomposes the
    full grid of the observed values instead, each cell weighing equally (the
    configurations of a cell equally within it) and each missing cell predicted
    by a random forest of ``TREES`` (100) trees fitted on the configurations
    (scikit-learn's ``RandomForestRegressor``, seeded with ``seed``;
    [Hutter2014]): numeric parameters are numbers to the forest, others
    categories (one-hot). There the shares add up to at most 1 and the rest is
    the share of the interactions, as on a balanced full grid, where both
    options give the same shares. The full grid may have at most ``MAX_CELLS``
    (one million) cells; a larger one raises a ``ValueError``.

    The values must be finite (ST-11): an ERT without success is +inf, and the
    variance is then undefined. With ``fallback``, such as the configurations'
    PAR-k (``par_10`` of ``aggregate_running_time``, RT-3), the shares are of
    log10 of the fallback instead, with a warning, whenever ``value`` is not
    finite everywhere.

    Args:
        configurations: one row per configuration: the ``parameters`` and its
            ``value``, such as its mean AOCC over the problems in scope.
        value: the column of the measure.
        parameters: the parameters that vary.
        incomplete: ``"eta2"`` or ``"forest"``, for grids that are not balanced
            and full (ST-10).
        fallback: a column of finite positive values whose log10 replaces
            ``value`` when it is not finite (ST-11); None (default) raises then.
        seed: the seed of the random forest.

    Returns:
        pl.DataFrame: ``parameter`` and ``share``, in the order of ``parameters``;
            the share is null when every value is equal.
    """
    parameters = list(parameters)
    if incomplete not in ("eta2", "forest"):
        raise ValueError(f"incomplete is 'eta2' or 'forest', not {incomplete!r}")
    if configurations.is_empty() or not parameters:
        raise ValueError("get_sensitivity needs configurations and parameters")
    y = _measure(configurations, value, fallback)
    # one order whatever the order of the rows, so the sums are reproducible
    codes = configurations.select(
        pl.struct(p).rank("dense").cast(pl.Int64) - 1 for p in parameters
    ).to_numpy()
    order = np.lexsort([y.to_numpy(), *codes.T[::-1]])
    codes, y = codes[order], y.to_numpy()[order]
    sizes = codes.max(axis=0, initial=-1) + 1
    cells = np.unique(codes, axis=0, return_counts=True)[1]
    balanced = cells.size == math.prod(sizes) and np.all(cells == cells[0])
    if not balanced and incomplete == "eta2":
        warnings.warn(
            f"the configurations are not a balanced full grid of {parameters}: the "
            "main effects are confounded, so the shares can add up to more than 1 "
            "and max(0, 1 - their sum) is not the share of the interactions "
            "(ST-10); incomplete='forest' fills the grid by a random forest",
            UserWarning,
            stacklevel=2,
        )
    if np.all(y == y[0]):
        shares = [None] * len(parameters)
    elif balanced or incomplete == "eta2":
        shares = _shares(codes, y)
    else:
        rows = configurations[order]
        shares = _shares(*_full_grid(rows, parameters, codes, y, sizes, seed))
    return pl.DataFrame(
        {"parameter": parameters, "share": shares},
        schema={"parameter": pl.String, "share": pl.Float64},
    )


def _measure(configurations: pl.DataFrame, value: str, fallback: str | None):
    """``value``, or the log10 of ``fallback`` when ``value`` is not finite (ST-11)."""
    y = configurations[value].cast(pl.Float64)
    if y.is_finite().fill_null(False).all():
        return y
    if fallback is None:
        raise ValueError(
            f"the values of {value!r} must be finite (ST-11), or give a fallback "
            "such as the PAR-k of the configurations"
        )
    alt = configurations[fallback].cast(pl.Float64)
    if not (alt.is_finite() & (alt > 0)).fill_null(False).all():
        raise ValueError(f"the fallback {fallback!r} must be finite and positive")
    warnings.warn(
        f"{value!r} is not finite everywhere: the shares are of log10({fallback!r}) "
        "(ST-11)",
        UserWarning,
        stacklevel=3,
    )
    return alt.log10()


def _shares(codes: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> list:
    """The share of the variance of ``y`` that each column of ``codes`` (0 ... k - 1
    per parameter) explains: sum_v W_v (y_v - y)^2 over the variance, with the
    weights ``w`` (summing to 1) or else 1 / N per row (ST-8, ST-10)."""
    if w is None:  # sum_v n_v (y_v - y)^2 / sum_j (y_j - y)^2
        d = y - y.mean()
        total = (d**2).sum()
        shares = []
        for column in codes.T:
            n = np.bincount(column)
            mean = np.bincount(column, d)[n > 0] / n[n > 0]
            shares.append(float((n[n > 0] * mean**2).sum() / total))
        return shares
    d = y - (w * y).sum()
    total = (w * d**2).sum()
    shares = []
    for column in codes.T:
        weight = np.bincount(column, w)
        mean = np.bincount(column, w * d)[weight > 0] / weight[weight > 0]
        shares.append(float((weight[weight > 0] * mean**2).sum() / total))
    return shares


def _full_grid(  # pylint: disable=too-many-arguments,too-many-locals,too-many-positional-arguments
    rows: pl.DataFrame,
    parameters: list[str],
    codes: np.ndarray,
    y: np.ndarray,
    sizes: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The codes, values and weights of the full grid of ``sizes`` (ST-10): the
    configurations (``rows``, with ``codes`` and values ``y``), each cell weighing
    1 / cells and its configurations equally within it, and every missing cell
    once, predicted by a random forest (``TREES`` trees, ``seed``)."""
    n_cells = math.prod(sizes)
    if n_cells > MAX_CELLS:
        raise ValueError(
            f"the full grid of {parameters} has {n_cells} cells, more than "
            f"MAX_CELLS ({MAX_CELLS})"
        )
    cell = np.ravel_multi_index(codes.T, sizes)
    counts = np.bincount(cell, minlength=n_cells)
    w = 1 / (n_cells * counts[cell])
    missing = np.flatnonzero(counts == 0)
    if missing.size:
        grid = np.stack(np.unravel_index(missing, sizes), axis=1)
        features = _features(rows, parameters, codes, sizes)
        predicted = _forest(features(codes), y, features(grid), seed)
        codes = np.concatenate([codes, grid])
        y = np.concatenate([y, predicted])
        w = np.concatenate([w, np.full(missing.size, 1 / n_cells)])
    return codes, y, w


def _features(rows: pl.DataFrame, parameters: list[str], codes, sizes):
    """A function from codes (one column per parameter) to the forest's features:
    a numeric (or boolean) parameter's value, else one column per value."""
    tables = []
    for p, column, size in zip(parameters, codes.T, sizes):
        values = rows[p]
        if values.null_count():
            raise ValueError(f"the forest needs every {p!r} value; {p!r} has nulls")
        if values.dtype.is_numeric() or values.dtype == pl.Boolean:
            table = np.zeros((size, 1))
            table[column, 0] = values.cast(pl.Float64).to_numpy()
        else:
            table = np.eye(size)
        tables.append(table)
    return lambda at: np.hstack([t[c] for t, c in zip(tables, at.T)])


def _forest(x: np.ndarray, y: np.ndarray, at: np.ndarray, seed: int) -> np.ndarray:
    """The random forest's predictions at ``at``, fitted on ``x`` and ``y``."""
    # a slow import, used here only
    from sklearn.ensemble import RandomForestRegressor  # pylint: disable=import-outside-toplevel

    forest = RandomForestRegressor(n_estimators=TREES, random_state=seed)
    return forest.fit(x, y).predict(at)
