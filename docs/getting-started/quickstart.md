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
folders, Nevergrad and CSV files, and archives of them. It also opens a dataset that
`iohinspector convert` wrote, as `add_dataset` does ([converting data](converting-data.md)).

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

The metrics take the direction of optimisation from the runs' `maximization` column, which
`include_meta_data=True` puts in the frame (`include_columns=["maximization"]` does too). Without
the column they treat smaller values as better. Pass `maximization=True` or `False` to a metric or
plot (`Data(maximization=...)` to a figure) to override it.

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

For exploring in a notebook, the functions of `iohinspector.plots` draw quick plots and return the
axes and the data they drew. `plot_ecdf` draws, for each algorithm, how far its runs' best-so-far
values have come between the best and the worst value seen on each function (on a log scale), at
50 budgets: `metrics.get_ecdf(..., continuous=True, stopped="carry_forward")`. The
[plots guide](../guide/plots.md) shows each function.

```python
import matplotlib

matplotlib.use("Agg")
from iohinspector.plots import plot_ecdf

ax, ecdf_data = plot_ecdf(runs, by=["algorithm_name"])
ax.figure.savefig("ecdf-plot.png", dpi=200)
```

![Line chart from plot_ecdf: the fraction of (run, target) pairs reached, from 0 to 1, against the function evaluations from 1 to 1000 on a log scale, for HillClimber (blue, solid, round markers) and RandomSearch (vermillion, dashed, square markers), each named at the right end of its line. RandomSearch is slightly ahead up to about 15 evaluations; HillClimber is ahead after that and ends near 0.83, RandomSearch near 0.68.](../assets/quickstart/ecdf-plot.png){ width="600" }

## A figure for a paper

A figure for a paper is a `FigureSpec`, drawn in the width and fonts of a venue: by default the
ECDF of each algorithm over the default targets of each (function, dimension) pair, which is not
the ECDF of `plot_ecdf` above. The [publication figures](../guide/figures.md) guide has the rest,
and its [gallery](../guide/figure-gallery.md) a figure of each kind with its code.

```python
from pathlib import Path

from iohinspector.figures import FigureSpec, render

spec = FigureSpec(venue="lncs", formats=["png"])
Path("ecdf.png").write_bytes(render(spec, runs))
```

![BBOB-style ECDF in the LNCS preset, set in a serif font: the fraction of targets reached, from 0 to 1, against log10 of the evaluations per dimension, one step line per algorithm labelled at its right end. HillClimber (blue, solid, circles) ends near 0.81 and RandomSearch (vermillion, dashed, squares) near 0.65; RandomSearch is slightly ahead below about 10 evaluations per dimension.](../assets/quickstart/ecdf.png){ width="500" }

## Next

* [Converting data](converting-data.md) to Parquet datasets, once, for fast reloading.
* [Multi-objective data](../guide/multi-objective.md): the objectives, the indicators and their plots.
* The [tutorials](../tutorials/index.md) for single- and multi-objective data.
