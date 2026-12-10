# Quickstart

The examples on this page use the data of the tutorials, in
[`examples/`](https://github.com/IOHprofiler/IOHinspector/tree/main/examples) of the repository:
two algorithms (a hill climber and random search) on two BBOB functions (f1, the sphere, and f2,
the ellipsoid) in dimension 2. pip does not install it; get it with

```bash
git clone --depth 1 https://github.com/IOHprofiler/IOHinspector
cd IOHinspector/examples
```

The paths are relative to that folder, so run the code from `examples/`, or write
`examples/SO_Data` from the root of the repository.

## Load data

A `DataManager` reads any supported source with `add_folder`: IOHexperimenter folders, COCO
folders, Nevergrad and CSV files, and archives of them. A dataset that `iohinspector convert` wrote
is opened with `add_dataset` instead ([converting data](converting-data.md)).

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
`include_meta_data=True` adds the columns of the overview to every row. The metrics need
`function_id`, `dimension` and the columns you group by, so load with `include_meta_data=True` (or
name them in `include_columns=[...]`).

## Compute a metric

Every metric groups its result by `by`, a list of columns: any column of the overview, such as
`algorithm_name`, `function_id`, `dimension` or a descriptor of the runs. Results are polars
DataFrames; call `.to_pandas()` if you prefer pandas.

The metrics treat smaller values as better. They do not read the runs' `maximization` column: for
data where larger is better, pass `maximization=True` to each metric and plot (and
`Data(maximization=True)` to a figure).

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

A figure for a paper is a `FigureSpec`: by default the ECDF of each algorithm over the default
targets, as in the [publication figures](../guide/figures.md):

```python
from pathlib import Path

from iohinspector.figures import FigureSpec, render

spec = FigureSpec(venue="lncs", formats=["png"])
Path("ecdf.png").write_bytes(render(spec, runs))
```

For exploring in a notebook, the functions of `iohinspector.plots` draw quick plots and return the
axes and the data they drew. `plot_ecdf` draws, for each algorithm, how far its runs' best-so-far
values have come between the best and the worst value seen on each function (on a log scale), at
50 budgets: `metrics.get_ecdf(..., continuous=True, stopped="carry_forward")`, which is not the
target ECDF above. The [plots guide](../guide/plots.md) shows each function.

```python
import matplotlib

matplotlib.use("Agg")
from iohinspector.plots import plot_ecdf

ax, ecdf_data = plot_ecdf(runs, by=["algorithm_name"])
ax.figure.savefig("ecdf-plot.png")
```

## Next

* [Converting data](converting-data.md) to Parquet datasets, once, for fast reloading.
* [Multi-objective data](../guide/multi-objective.md): the objectives, the indicators and their plots.
* The [tutorials](../tutorials/index.md) for single- and multi-objective data.
