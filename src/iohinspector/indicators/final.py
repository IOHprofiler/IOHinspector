from collections.abc import Iterable

import numpy as np
import polars as pl
from moocore import is_nondominated


class NonDominated:
    """A final-population indicator for ``add_indicator``: it adds a boolean
    column ``final_nondominated`` that marks the rows of one run (``group``)
    whose objectives (``obj_vars``) no other row of the run dominates."""

    def __call__(self, group: pl.DataFrame, obj_vars: Iterable):
        objectives = np.array(group[obj_vars])
        return group.with_columns(
            pl.Series(name="final_nondominated", values=is_nondominated(objectives))
        )
