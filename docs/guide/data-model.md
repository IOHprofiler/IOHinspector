# The data model

Every reader writes the same model: a dataset of four tables. The [dataset
format](format.md) specifies them; this page is the short version.

| table | one row per | holds |
|---|---|---|
| `runs` | run | `run_id`, algorithm, function, dimension, instance, budget, best value, `evals_used`, the source file and the hash of its data lines |
| `descriptors` | run and descriptor | everything else a log says about a run: algorithm info, parameters, tags |
| `trace` | logged evaluation | `evaluations`, `raw_y` (the value of the objective, or of the first of several) and every other logged column, such as parameters or a second objective (`F2`) |
| `positions` | logged evaluation | the position `x0 ... x(d-1)`, when logged |

A run is identified by `run_id`, a stable hash of where it came from, so the same log gives the
same id on every machine. `DataManager` shows the tables as one set:

* `manager.overview` is `runs` joined with the descriptors, one wide row per run. Any column of it
  can be used in `select(...)` and as a `by` column of a metric.
* `manager.load(...)` reads the trace of the selected runs as one DataFrame, with the overview
  columns added by `include_meta_data=True`.
* `manager.trace`, `manager.runs`, `manager.descriptors` and `manager.positions` give the tables
  themselves, as lazy frames.

## The loaded frame

`load` returns rows of `run_id`, `evaluations`, `raw_y` and the other logged columns, plus the
columns you ask for:

| option | effect |
|---|---|
| `monotonic=True` (the default) | only the rows where `raw_y` improved, as its best-so-far value, and the last row of each run, marked `is_final`. Single-objective only: for [several objectives](multi-objective.md), load with `monotonic=False` |
| `include_meta_data=True` | the overview columns on every row |
| `include_columns=[...]` | only the named overview columns on every row, such as `evals_used` or a parameter |
| `x_values=[...]` | the value at given budgets, aligned for each run (adds `stopped`) |

Metrics take this frame as `data` and group it with `by`. They never modify it. They need
`function_id`, `dimension` and the `by` columns, so load with `include_meta_data=True`, or name
those columns in `include_columns`.

### Minimisation and maximisation

Each run has a `maximization` column, from its log. `load` reads it: with `monotonic=True` the
best-so-far value of a maximised run is its largest value so far. The metrics, the plots and the
figures read it too, from the frame, when `maximization` is `None` (the default): load with
`include_meta_data=True` (or `include_columns=["maximization"]`) to have the column. A frame
without the column is minimised. Pass `maximization=True` or `False` (`Data(maximization=...)` for
a figure) to override it. A selection that mixes both directions raises an error, because one
direction applies to a whole call: select one first. The
[alignment definitions](../definitions/alignment.md) say what better means in each direction.

```python
from iohinspector import DataManager, metrics

manager = DataManager()
manager.add_folder("SO_Data")
runs = manager.load(monotonic=True, include_meta_data=True)
print(runs["maximization"].unique().to_list())    # [False]: minimisation
ert = metrics.aggregate_running_time(runs, by=["algorithm_name"])   # as maximization=False
```

## Sources and datasets

A `DataManager` takes two kinds of input:

* `add_folder(path)` reads a **source**: the logs of IOHexperimenter, COCO or Nevergrad, a CSV file
  with a column mapping, or an archive of them. It converts the source to a temporary dataset
  each time it is called, so a large source takes a while.
* `add_dataset(path)` opens a **dataset** that `iohinspector convert` wrote, without reading the
  logs again. `add_folder` opens a dataset folder (one with a `manifest.json`) the same way, and
  then ignores its reader options.

Convert a large source once and open the dataset after that
([converting data](../getting-started/converting-data.md)).

Both may be called many times; the runs of all datasets are one set. Each dataset has an id: for
`add_folder` the name of the source, or `dataset_id=`; for `add_dataset` the id it was converted
with. A second dataset with the same id is refused. Use `select` to work with a part:

```python
hill = manager.select(function_ids=[1, 2], dimensions=[2], algorithms=["HillClimber"])
sphere = manager.select(function_name=["Sphere"])     # any overview column
print(hill.n_runs, sphere.n_runs)
```

## Descriptors

Parameters and other per-run values are descriptors. `manager.descriptor_keys` lists them, and
they are columns of the overview, so you can group by them (`by=["algorithm_name", "sigma"]`),
label by them ([`group_label`](../reference/metrics.md#iohinspector.metrics.group_label)) and, for the
[sensitivity](statistics.md#sensitivity-to-parameters) of a configuration, use them as the
parameters.
