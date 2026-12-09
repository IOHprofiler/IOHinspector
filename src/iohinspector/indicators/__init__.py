"""Multi-objective quality indicators.

``HyperVolume``, ``IGDPlus``, ``Epsilon`` and ``R2`` are indicators over time:
called on one run they give its indicator value at given evaluations, as
``get_indicator_over_time_data``, ``plot_indicator_over_time`` and the robust
rankings use them. ``NonDominated`` marks the final nondominated points of a run.
``get_reference_set`` builds the reference set of ``IGDPlus`` from the data, and
``add_indicator`` applies an indicator to every run of a frame.
"""

from collections.abc import Callable, Iterable
from functools import partial

import polars as pl

from .._upgrade import upgrade_hints
from .anytime import R2, Epsilon, HyperVolume, IGDPlus, get_reference_set
from .final import NonDominated


@upgrade_hints
def add_indicator(
    df: pl.DataFrame, indicator: Callable, obj_vars: Iterable, **kwargs
) -> pl.DataFrame:
    """Adds an indicator to a Polars DataFrame.

    This function applies a specified indicator function to groups of data
    within a Polars DataFrame, grouped by the "run_id" column. The indicator
    is applied to the specified objective columns, along with any additional
    keyword arguments.

    Args:
        df (pl.DataFrame):
            The Polars DataFrame containing the data to which the indicator
            will be added. It must contain a column named "run_id" for
            grouping purposes.
        indicator (object):
            A callable object (e.g., a function) that computes the desired
            indicator. It must accept `objective_columns` and any additional
            arguments passed via `kwargs`.
        objective_columns (Iterable):
            An iterable of column names in the DataFrame that the indicator
            function will process.
        **kwargs:
            Additional keyword arguments to be passed to the `indicator`
            callable.

    Returns:
        pl.DataFrame:
            A new Polars DataFrame with the computed indicator applied to each
            group of data.
    """
    indicator_callable = partial(indicator, obj_vars=obj_vars, **kwargs)
    return df.group_by("run_id", maintain_order=True).map_groups(indicator_callable)


__all__ = [
    "R2",
    "Epsilon",
    "HyperVolume",
    "IGDPlus",
    "NonDominated",
    "add_indicator",
    "get_reference_set",
]
