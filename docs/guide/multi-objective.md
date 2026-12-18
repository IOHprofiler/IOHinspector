# Multi-objective data

This page shows how iohinspector 0.4.0 holds the runs of a multi-objective algorithm, and how to
analyse them: which columns are the objectives, how to load them, the quality indicators over
time and at the end of a run, normalisation, and the attainment function of two objectives. The
examples use `MO_Data` from `examples/` of the repository, as the
[quickstart](../getting-started/quickstart.md) explains: pymoo's NSGA2 and SMS-EMOA, five runs
each, on the bi-objective problems ZDT1 (function 0) and ZDT2 (function 1) in dimension 30, every
evaluation logged.

## Where the objectives are

The readers store the first objective in `raw_y`, as for single-objective data, and set the run's
`n_objectives` to 1. The other objectives are logged columns of the trace, under the names the
logger gave them: IOHexperimenter logs them as attributes, here `F2`. No reader writes the
objective columns `y1`, `y2`, ... that the [dataset format](format.md#multiple-objectives)
allows; a later version may.

```python
import numpy as np
import polars as pl

from iohinspector import DataManager, indicators, metrics

manager = DataManager()
manager.add_folder("MO_Data")
print(manager.overview.select("algorithm_name", "function_name", "n_objectives").unique())

runs = manager.load(monotonic=False, include_meta_data=True)
print(runs.select("run_id", "algorithm_name", "evaluations", "raw_y", "F2").head(3))
```

So the objectives are the columns you name, in order: here `["raw_y", "F2"]`. Every
multi-objective function takes them as `obj_vars` (or as `obj1_var` and `obj2_var`). Smaller is
better for every objective.

## Load every row

Load multi-objective runs with `monotonic=False`. `monotonic=True`, the default, keeps the rows
where `raw_y` improved and replaces it by its best-so-far value: right for one objective, but for
several it drops most points and pairs a best first objective with the second objective of another
evaluation. On this data it keeps 703 of the 40,160 rows.

```python
print(runs.height, manager.load(monotonic=True).height)    # 40160 703
```

The single-objective metrics, plots and figures read `raw_y` only, so on these runs they analyse
the first objective alone.

## Normalise

The indicators compare objectives on one scale. `metrics.add_normalized_objectives` adds the
columns `obj1`, `obj2`, ... (in the order of `obj_vars`): each objective scaled to [0, 1]
between its smallest value (0) and its largest (1) in the frame it is given, smaller still better.
Call it once on all the runs of one function, so that every algorithm gets the same scale; per
algorithm, each would get its own. `min_obj` and `max_obj` fix the bounds, `only_nondominated=True`
takes them from the nondominated points only, and `metrics.normalize_objectives` adds log scaling
and other names.

```python
zdt2 = manager.select(function_ids=[1]).load(monotonic=False, include_meta_data=True)
zdt2 = metrics.add_normalized_objectives(zdt2, obj_vars=["raw_y", "F2"])
print(zdt2.select("raw_y", "F2", "obj1", "obj2").head(3))
```

## Indicators at the end of a run

`indicators.NonDominated` marks, in each run, the points that no other point of the run dominates:
the run's final approximation of the Pareto front. `indicators.add_indicator` applies it to every
run and adds the column `final_nondominated`.

```python
marked = indicators.add_indicator(zdt2, indicators.NonDominated(), obj_vars=["raw_y", "F2"])
front = marked.filter("final_nondominated")
print(front.group_by("algorithm_name").len())     # NSGA2 50, SMS-EMOA 32
```

`plot_paretofronts_2d` draws these points ([plots](plots.md#plot_paretofronts_2d)).

## Indicators over time

The anytime indicators measure, at each of a list of evaluations, the points a run has logged up to
then. Each is a class of `iohinspector.indicators`; `add_indicator` with `evals=` applies it to
every run, and gives one row per run and evaluation, with the indicator in its own column.

| indicator | made with | column | better |
|---|---|---|---|
| `HyperVolume` | `reference_point`: points beyond it are clipped to it | `HyperVolume` | larger |
| `IGDPlus` | `reference_set`, such as `get_reference_set(data, obj_vars)`: the nondominated points of all the data, sampled at random down to 1000 when there are more | `IGD+` | smaller |
| `R2` | `n_ref_dirs` weight vectors and the `ideal_point`; needs pymoo | `R2` | smaller |
| `Epsilon` | `reference_point` (one point, to which the points are clipped, or a reference set, which they are compared with unclipped), and `version="additive"` or `"multiplicative"` | `Epsilon_Additive`, `Epsilon_Mult` | smaller |

The values are computed with [moocore](https://multi-objective.github.io/moocore/python/). There is
no definitions page for the multi-objective indicators yet; the reference set and the reference
point are yours to choose, and change the numbers.

```python
hv = indicators.HyperVolume(reference_point=np.array([1.1, 1.1]))
values = indicators.add_indicator(zdt2, hv, obj_vars=["obj1", "obj2"], evals=[10, 100, 1000, 2000])
mean_hv = values.group_by("algorithm_name", "evaluations").agg(pl.col("HyperVolume").mean())
print(mean_hv.sort("algorithm_name", "evaluations"))

igd = indicators.IGDPlus(reference_set=indicators.get_reference_set(zdt2, ["obj1", "obj2"]))
igd_values = indicators.add_indicator(zdt2, igd, obj_vars=["obj1", "obj2"], evals=[100, 2000])
print(igd_values.select("algorithm_name", "evaluations", "IGD+").head(4))
```

`metrics.multi_objective.get_indicator_over_time_data` does the same on a log-spaced grid of
evaluations, and `plot_indicator_over_time` draws it, with a band per algorithm. To rank the
algorithms on an indicator at a few budgets, `metrics.get_robustrank_over_time` and
`metrics.get_robustrank_changes` use the `robustranking` package;
[plots](plots.md#plot_robustrank_over_time) shows both.

## The attainment function of two objectives

The empirical attainment function (EAF) in objective space gives, for each region, the fraction of
runs whose points dominate it. `metrics.get_eaf_pareto_data` computes it from all the points of
each run, and `metrics.get_eaf_diff_data` the difference of two sets of runs, as rectangles with
the difference in the number of runs that attain them (`eaf_diff`): positive where the first set
attains a region more often. Both take the two objective columns, so normalise first when
the scales differ.

```python
nsga2 = zdt2.filter(pl.col("algorithm_name") == "NSGA2")
sms_emoa = zdt2.filter(pl.col("algorithm_name") == "SMS-EMOA")
eaf = metrics.get_eaf_pareto_data(nsga2, "obj1", "obj2")
print(eaf["eaf"].unique().sort().to_list())     # 0.2 to 1.0: one to five of the five runs
difference = metrics.get_eaf_diff_data(nsga2, sms_emoa, "obj1", "obj2")
print(difference.head(3))
```

`plot_eaf_pareto` and `plot_eaf_diffs` draw them ([plots](plots.md#plot_eaf_pareto)).

## Further reading

* The [plots guide](plots.md#multi-objective-runs) draws every view on this page from the same
  data.
* The [multi-objective tutorial](../tutorials/multi-objective.md) works through a comparison of
  NSGA2 and SMS-EMOA.
* The [paper that introduces IOHinspector](../citing.md) describes anytime benchmarking of
  multi-objective algorithms.
