"""A null ``evals_used`` (a run whose reader did not know B_i) is the run's last
logged evaluation, as when the column is missing (RT-1, EC-7)."""

import polars as pl
import pytest

from iohinspector.align import align_data
from iohinspector.metrics import (
    aggregate_convergence,
    aggregate_running_time,
    get_ecdf,
    get_ecdf_auc,
    get_fixed_budget_ecdf,
    get_overview,
)
from iohinspector.metrics.utils import runs_of
from tests.test_metrics.test_ecdf import STOPPED_BUDGETS, STOPPED_PAIR

BY = ["function_id"]


def _nulled(frame=STOPPED_PAIR):
    return frame.with_columns(pl.lit(None, pl.Int64).alias("evals_used"))


def test_runs_of_fills_null_with_the_last_logged_evaluation():
    expected = runs_of(STOPPED_PAIR.drop("evals_used")).sort("run_id")
    assert runs_of(_nulled()).sort("run_id").equals(expected)
    mixed = STOPPED_PAIR.with_columns(
        pl.when(pl.col("run_id") == 1)
        .then(None)
        .otherwise(pl.col("evals_used"))
        .cast(pl.Int64)
        .alias("evals_used")
    )
    # the stopped runs of this fixture log up to their B_i, so nothing changes
    assert runs_of(mixed).sort("run_id").equals(runs_of(STOPPED_PAIR).sort("run_id"))


@pytest.mark.parametrize(
    "call",
    [
        lambda d: get_fixed_budget_ecdf(d, STOPPED_BUDGETS),
        lambda d: get_ecdf(d, by=BY),
        lambda d: get_ecdf_auc(d, by=BY, b_hi=6),
        lambda d: aggregate_convergence(d, by=BY, stopped="restart"),
        lambda d: aggregate_running_time(d, by=BY),
        lambda d: get_overview(d, by=BY),
    ],
    ids=["fb_ecdf", "ecdf", "aocc", "fixed_budget", "fixed_target", "overview"],
)
def test_callers_treat_null_like_missing(call):
    last = pl.col("evaluations").max().over("run_id")  # the explicit last evaluation
    expected = call(STOPPED_PAIR.with_columns(evals_used=last))
    assert call(_nulled()).equals(expected)


def test_align_data_stopped_with_null():
    d = STOPPED_PAIR.select("run_id", "evaluations", "raw_y", "evals_used")
    out = align_data(_nulled(d), [3, 4, 6])
    assert out["stopped"].null_count() == 0
    assert out.equals(
        align_data(
            d.with_columns(
                pl.col("evaluations").max().over("run_id").alias("evals_used")
            ),
            [3, 4, 6],
        )
    )
