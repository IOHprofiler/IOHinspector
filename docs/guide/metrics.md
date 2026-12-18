# Metrics

`iohinspector.metrics` computes the quantities of IOHanalyzer, and some it does not have. This
page says what exists and where to read more; the parameters are in the
[reference](../reference/metrics.md), and what each number means in the
[definitions](../definitions/index.md). The examples use the data of the
[quickstart](../getting-started/quickstart.md).

```python
from iohinspector import DataManager, metrics, targets

manager = DataManager()
manager.add_folder("SO_Data")
runs = manager.load(monotonic=True, include_meta_data=True)
```

## Conventions

* The metrics need `function_id`, `dimension` and your `by` columns in the data: load with
  `include_meta_data=True`, or name them in `include_columns=[...]`.
* `by` is a list of columns that makes the groups to compare; the result has one row per group.
* The direction of optimisation (`maximization=None`, the default) comes from the runs'
  `maximization` column when the frame has it, which `include_meta_data=True` adds, and is
  minimisation otherwise. A frame whose column holds both directions raises an error: select the
  runs of one direction. Pass `maximization=True` or `False` to override the column (and to the
  plots; `Data(maximization=...)` for a figure)
  ([the data model](data-model.md#minimisation-and-maximisation)).
* Targets and budgets are chosen **per (function, dimension) pair**, and a group that spans
  several pairs weighs each pair equally. By default only the pairs every group has are used,
  with a warning about the others (`pairs="all"` for each group's own).
* A run that stopped early (its `evals_used` is lower than the budget) is handled by
  `stopped=`: `"restart"` continues it with simulated restarts, as COCO does (the default of
  the ECDFs); `"carry_forward"` keeps its last value, as IOHanalyzer does.
  See [Simulated restarts](../deep-dives/simulated-restarts.md).
* Randomness takes a `seed`, and the same seed gives the same result in every process. Pass one
  when you need to repeat a result. `get_aocc_sample`, `aggregate_convergence`, `get_ecdf_band`
  and `get_sensitivity` default to `seed=0`, and the sampled restarts of the ECDFs use a fixed
  seed; `get_tournament_ranking` and `get_block_ratings` require one. `get_shapley_values`
  (when it samples), `get_cumulative_difference` (its subsample and bootstrap), `get_dsc_ranking`
  (Monte Carlo practical DSC) and `get_ranks_over_budget` default to `seed=None`, which draws
  differently on every call; `get_ranks_over_budget` raises without one for its tournaments. The
  older `plot_tournament_ranking` takes no seed and changes from call to call.

## Targets and budgets

`iohinspector.targets` has the grids: `seq_fv` and `seq_rt`, `get_ecdf_targets` (log-linear,
linear or the 51 COCO targets per pair), `get_ecdf_budgets`, `get_target_dt` (one default target
per pair), and, for problems without a known optimum, `get_relative_targets`: relative levels
r in [0, 1] become one target per pair, between the bounds of its default targets, with r = 0 the
best end ([TG-9](../developer/definitions/targets.md#tg-9)).

```python
by_level = targets.get_relative_targets(runs, levels=[0, 0.5, 1])   # a target per pair and level
print(by_level.head(3))
```

## Runtime (fixed target)

`aggregate_running_time` gives per group and target the number of runs and successes, the ERT,
PAR-k, the mean, median and standard deviation of the successful runs and their quantiles.
`get_runtime_sample` has the runtime of every run. `get_ert_over_pairs` is the ERT of a group over
its (function, dimension) pairs: the geometric mean of the per-pair ERTs at one target per pair, each
pair with equal weight (`aggregate="arithmetic"` or `"pooled"` for the alternatives), and `+inf`
when a group has no success on a pair; `n_solved` says on how many it had one ([RT-7](../developer/definitions/runtime.md#rt-7)).

```python
ert = metrics.get_ert_over_pairs(runs, by_level, by=["algorithm_name"])
print(ert.select("algorithm_name", "relative", "n_solved", "ERT"))
```

## Fixed budget

`aggregate_convergence` gives the value statistics of each group at each budget, `get_value_sample`
the value of every run, and `get_overview` the summary per group (budget, best, worst, mean and
median final values).

## ECDF, AUC and AOCC

`get_ecdf` is the target ECDF: the share of (run, target) pairs reached within x evaluations,
exact at its steps or sampled at `x_values`. `get_ecdf_auc` is the area under it; on the continuum
ECDF it is the AOCC. `get_fixed_budget_ecdf` and `get_fixed_budget_ecdf_auc` are the same view over
values. `get_portfolio_ecdf` and `get_shapley_values` give the virtual best of a portfolio and each
algorithm's Shapley share of it ([Portfolios](../definitions/portfolio.md)). `get_rank_table` ranks the
groups per (function, dimension) pair on any summary, such as the ERT.

The simulated restarts of the ECDFs are sampled by default; `stopped="restart_exact"` computes their
expected value, which can take long on large data. `get_restart_cost` estimates that time beforehand, and
the ECDFs warn with a `RestartCostWarning` when it is large
([simulated restarts](../deep-dives/simulated-restarts.md)).

The **ECDF band** `get_ecdf_band(runs, targets, by, x_values=...)` is `get_ecdf` with a pointwise
percentile bootstrap band (`lower`, `upper`): the runs of each group are resampled with
replacement, and each replicate is the ECDF of the resampled runs ([EC-11](../developer/definitions/ecdf.md#ec-11)). `n_bootstrap` (1000),
`level` (0.9) and `seed` (0) control it.

```python
band = metrics.get_ecdf_band(
    runs, targets.get_ecdf_targets(runs), by=["algorithm_name"], n_bootstrap=100, seed=1
)
print(band.head(3))
```

**Per-run AOCC.** `get_aocc_sample(runs, budgets=[...])` is each run's AOCC up to each budget of a
grid, in one pass: the sample that the [rankings and statistics](statistics.md) take.

```python
sample = metrics.get_aocc_sample(runs, budgets=[10, 100, 1000])
print(sample.head(3))
```

## Distributions

`get_histogram` (R's `nclass.FD` breaks), `get_violin` (kernel density with box quartiles),
`get_runtime_sample` and `get_value_sample`.

## Attainment

`get_eaf`, `get_eaf_difference` and `get_eaf_margin` for single-objective runs;
`get_eaf_pareto_data` and `get_eaf_diff_data` for two objectives. See
[EAF](../definitions/eaf.md). `get_eaf_data` and `get_discritized_eaf_single_objective` are the data of
the older [EAF plot](plots.md#plot_eaf_single_objective).

## Two groups in detail

`get_cumulative_difference` compares the runtimes (at a target) or the values (at a budget) of exactly
two groups on one (function, dimension) pair: RVCompare's cumulative difference plot, with bootstrap
bands, as a `CumulativeDifference` with the curves and the runs used. `cumulative_difference` does the
same for any two samples ([Cumulative difference](../definitions/cdp.md)).

## Parameters

`get_parameter_sample` and `get_parameter_summary` give parameter values at budgets or targets;
`get_logged_rows` the raw rows, for correlations and positions; `apply_penalty` penalises
infeasible rows. `get_sensitivity` is in [statistics](statistics.md#sensitivity-to-parameters).

## Multi-objective

`iohinspector.indicators` has the indicators over time `HyperVolume`, `IGDPlus`, `R2` and `Epsilon`,
`NonDominated` for the final nondominated points, `get_reference_set` for the reference set of IGD+, and
`add_indicator` to apply an indicator to every run. In `iohinspector.metrics`,
`add_normalized_objectives` and `normalize_objectives` scale the objectives to [0, 1], and
`get_robustrank_over_time` and `get_robustrank_changes` rank the algorithms on an indicator at a few
budgets, with the `robustranking` package. [Multi-objective data](multi-objective.md) walks through
them, the [plots guide](plots.md#multi-objective-runs) draws them, and the
[multi-objective tutorial](../tutorials/multi-objective.md) uses them on pymoo runs.

## Single runs and trajectories

`get_trajectory`, `get_heatmap_single_run_data` and `get_attractor_network` describe what one run
(or a few) did: the trajectory of a run, a density of its positions over time, and the attractor
network of its positions.

## Helpers

`group_label` is a polars expression that labels each group from a template such as `"{algorithm_name} ({sigma})"`;
`get_sequence` makes evenly or log-spaced budgets or targets; `transform_fval` scales function values to
a quality in [0, 1] between two bounds, the input of the deprecated `get_aocc`.
