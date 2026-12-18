"""The direction of optimisation, from the runs when the caller does not say.

``maximization=None`` (the default of every metric and plot) takes the direction
from the frame's ``maximization`` column (``DataManager.load(include_meta_data=True)``
or ``include_columns=["maximization"]``), and minimises when the frame has none.
An explicit ``True`` or ``False`` overrides the column
(``docs/definitions/alignment.md``, AL-1).
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import Any

import polars as pl

COLUMN = "maximization"


def resolve_maximization(data: Any, maximization: bool | None = None) -> bool:
    """``maximization`` when given, else the direction of the runs in ``data``.

    Args:
        data: a frame of runs; the ``maximization`` column is used when it has one.
        maximization: an explicit direction, which overrides the column.

    Raises:
        ValueError: when the column holds both directions: one direction applies
            to a whole call, so select the runs of one direction or pass it.
    """
    if maximization is not None:
        return bool(maximization)
    if not isinstance(data, pl.DataFrame) or COLUMN not in data.columns:
        return False
    values = data[COLUMN].drop_nulls().unique().to_list()
    if len(values) > 1:
        raise ValueError(
            "the runs' maximization column is mixed (both True and False): select "
            "the runs of one direction, or pass maximization=True or False"
        )
    return bool(values[0]) if values else False


def directed(func: Callable[..., Any]) -> Callable[..., Any]:
    """Fill ``maximization`` (absent or None) of ``func`` from its runs frame.

    The frame is the argument named ``data`` or ``df``, else the first frame
    among the arguments. ``func`` may take ``maximization`` as a parameter or
    inside its ``**options``; either way it receives a bool.
    """
    signature = inspect.signature(func)
    var_kw = next(
        (
            p.name
            for p in signature.parameters.values()
            if p.kind is inspect.Parameter.VAR_KEYWORD
        ),
        None,
    )

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            bound = signature.bind(*args, **kwargs)
        except TypeError:
            return func(*args, **kwargs)  # let func report its own bad call
        arguments = bound.arguments
        if COLUMN in signature.parameters:
            if arguments.get(COLUMN) is None:
                arguments[COLUMN] = resolve_maximization(_runs(arguments))
        elif var_kw is not None:
            options = arguments.setdefault(var_kw, {})
            if options.get(COLUMN) is None:
                options[COLUMN] = resolve_maximization(_runs(arguments))
        return func(*bound.args, **bound.kwargs)

    return wrapper


def _runs(arguments: dict[str, Any]) -> pl.DataFrame | None:
    for name in ("data", "df"):
        if isinstance(arguments.get(name), pl.DataFrame):
            return arguments[name]
    return next((v for v in arguments.values() if isinstance(v, pl.DataFrame)), None)
