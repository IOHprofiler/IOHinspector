# Quickstart

The examples on this page use the data of the tutorials, in `examples/` of the repository: two
algorithms (a hill climber and random search) on two BBOB functions. The paths are relative to that
folder, so run the code from `examples/`, or write `examples/SO_Data` from the root of the repository.

## Load data

A `DataManager` reads any supported source: IOHexperimenter folders, COCO folders, Nevergrad
and CSV files, archives, and datasets that iohinspector wrote itself.

```python
import polars as pl
from iohinspector import DataManager

manager = DataManager()
manager.add_folder("SO_Data")
print(manager.overview)
```

`manager.overview` has one row per run: `run_id`, the algorithm, the function, dimension and
instance, the budget, the best value and every descriptor of the run. Use it to check that all
runs are there. `manager.algorithms`, `manager.functions` and `manager.dimensions` give the
distinct values.

## Select and load

`select` keeps the runs that match, by any column of the overview, and returns a new manager.
`load` reads the trace of the selected runs as one polars DataFrame:

```python
selection = manager.select(function_ids=[1], algorithms=["HillClimber", "RandomSearch"])
runs = selection.load(monotonic=True, include_meta_data=True)
print(runs.select("run_id", "algorithm_name", "evaluations", "raw_y").head())
```

`monotonic=True` keeps the rows where a run improved (the best-so-far trace);
`include_meta_data=True` adds the columns of the overview to every row.

## Compute a metric

Every metric groups its result by `by`, a list of columns: any column of the overview, such as
`algorithm_name`, `function_id`, `dimension` or a descriptor of the runs. Results are polars
DataFrames; call `.to_pandas()` if you prefer pandas.

```python
from iohinspector import metrics, targets

runs = manager.load(monotonic=True, include_meta_data=True)
table = metrics.aggregate_running_time(runs, by=["algorithm_name", "function_id"])
print(table.select("algorithm_name", "function_id", "raw_y", "ERT", "success_ratio").head())  # raw_y: the target

ecdf = metrics.get_ecdf(runs, targets.get_ecdf_targets(runs), by=["algorithm_name"])
print(ecdf.head())
```

Targets and budgets are chosen per (function, dimension) pair, with defaults defined in
[Targets and budgets](../definitions/targets.md). The guide to [metrics](../guide/metrics.md)
lists what there is.

## Plot

The plot functions return the axes and the data they drew:

```python
import matplotlib

matplotlib.use("Agg")
from iohinspector.plots import plot_ecdf

ax, ecdf_data = plot_ecdf(runs, by=["algorithm_name"])
ax.figure.savefig("ecdf.png")
```

For figures in a paper, see [publication figures](../guide/figures.md).

## Next

* [Converting data](converting-data.md) to Parquet datasets, once, for fast reloading.
* The [tutorials](../tutorials/index.md) for single- and multi-objective data.
