# The data model

Every reader writes the same model: a dataset of four tables. The [dataset
format](format.md) specifies them; this page is the short version.

| table | one row per | holds |
|---|---|---|
| `runs` | run | `run_id`, algorithm, function, dimension, instance, budget, best value, `evals_used`, the source file and the hash of its data lines |
| `descriptors` | run and descriptor | everything else a log says about a run: algorithm info, parameters, tags |
| `trace` | logged evaluation | `evaluations`, the objective values (`raw_y`, or one column per objective) and logged parameters |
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

`load` returns rows of `run_id`, `evaluations` and `raw_y` (the value of the single objective),
plus the columns you ask for:

| option | effect |
|---|---|
| `monotonic=True` | only the rows where the run improved, i.e. its best-so-far trace; the last row of each run is marked `is_final` |
| `include_meta_data=True` | the overview columns on every row |
| `include_columns=[...]` | only the named overview columns on every row, such as `evals_used` or a parameter |
| `x_values=[...]` | the value at given budgets, aligned for each run (adds `stopped`) |

Metrics take this frame as `data` and group it with `by`. They never modify it.

## Several datasets

`add_folder` may be called many times; the runs of all datasets are one set. Each dataset has an
id (the name of its folder, or `dataset_id=`), and a second dataset with the same id is
refused. Use `select` to work with a part:

```python
manager.select(function_ids=[1, 2], dimensions=[10], algorithms=["CMA-ES"])
manager.select(suite=["BBOB"])           # any overview column
```

## Descriptors

Parameters and other per-run values are descriptors. `manager.descriptor_keys` lists them, and
they are columns of the overview, so you can group by them (`by=["algorithm_name", "sigma"]`),
label by them ([`group_label`](../reference/metrics.md#iohinspector.metrics.group_label)) and, for the
[sensitivity](statistics.md#sensitivity-to-parameters) of a configuration, use them as the
parameters.
