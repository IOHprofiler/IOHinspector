# IOHinspector Function Reference

This document provides a comprehensive reference of all functions available in the IOHinspector package, organized by module.

## Table of Contents
- [Loading data: DataManager](#loading-data-datamanager)
- [Metrics Functions](#metrics-functions)
  - [AOCC (Area Over Convergence Curve)](#aocc)
  - [Attractor Network](#attractor-network)
  - [ECDF (Empirical Cumulative Distribution Function)](#ecdf)
  - [EAF (Empirical Attainment Function)](#eaf)
  - [Fixed Budget](#fixed-budget)
  - [Fixed Target](#fixed-target)
  - [Multi-Objective](#multi-objective)
  - [Parameters, positions and penalties](#parameters-positions-and-penalties)
  - [Portfolio and cumulative difference](#portfolio-and-cumulative-difference)
  - [Ranking](#ranking)
  - [Statistical comparisons](#statistical-comparisons)
  - [Single Run](#single-run)
  - [Trajectory](#trajectory)
  - [DSC (Deep Statistical Comparison)](#dsc)
  - [Utils](#metrics-utils)
  - [Targets](#targets)
- [Plotting Functions](#plotting-functions)
  - [Attractor Network Plots](#attractor-network-plots)
  - [ECDF Plots](#ecdf-plots)
  - [EAF Plots](#eaf-plots)
  - [Fixed Budget Plots](#fixed-budget-plots)
  - [Fixed Target Plots](#fixed-target-plots)
  - [Multi-Objective Plots](#multi-objective-plots)
  - [Ranking Plots](#ranking-plots)
  - [Single Run Plots](#single-run-plots)
  - [Plot Utils](#plot-utils)
- [Publication figures](#publication-figures)

---

## Loading data: DataManager

`DataManager` is the one way in. It holds datasets of format v1 (`docs/format.md`) and
shows them as four polars LazyFrames: `runs`, `descriptors`, `trace` and `positions`.
Runs are keyed by `run_id`, a stable hash. All metrics and plots return polars
DataFrames; call `.to_pandas()` for pandas.

- `add_folder(path, **options)`: a file, folder or archive in any format
  (IOHexperimenter, COCO, Nevergrad; custom CSV with `mapping=`). `options` are those
  of `iohinspector.convert.convert`, such as `dataset_id`, `tags` and `tags_from_path`.
- `add_folders(paths)`, and `add_dataset(path)` for a folder written by
  `iohinspector convert`.
- `overview`: one row per run, with the runs columns and every descriptor.
- `select(function_ids=, algorithms=, dimensions=, instances=, run_ids=, **columns)`:
  a new manager with the runs whose values are in the lists; `columns` names any other
  runs column or descriptor, such as `suite=["BBOB"]`.
- `functions`, `algorithms`, `dimensions`, `instances`, `descriptor_keys`, `n_runs`.
- `load(monotonic=True, include_meta_data=False, include_columns=None, x_values=None)`:
  the trace as one DataFrame, with the positions `x0` ... and, on request, the
  overview columns.

---

## Metrics Functions

### AOCC

#### `get_aocc_sample(data, budgets, targets=None, by=["algorithm_name"], *, b_lo=1, scale_eval_log=False, scale_f_log=True, maximization=False, divide_by_dimension=False, fval_var="raw_y", eval_var="evaluations", stopped="carry_forward", seed=0)`
Each run's AOCC up to each budget of `budgets` (`docs/definitions/statistics.md`, ST-1 to ST-3): the normalised area under its quality of the continuum ECDF (EC-5) over [`b_lo`, b], exact, in one pass over a grid of budgets. A run that stopped before b is flagged and keeps its final quality (`stopped="carry_forward"`, ST-2), or with `stopped="restart"` is continued by its own chain of simulated restarts (ST-9): runs drawn uniformly from its group of `by` on its pair, a run with the best final quality ending the chain, from the random stream `default_rng([seed, run_id])`, so the chain is the same in every process and for every grid. Its mean over a run set is `get_ecdf_auc(continuous=True, stopped="carry_forward")`.

**Returns:** `pl.DataFrame` with `run_id`, `by`, `function_id`, `dimension`, `budget`, `aocc` and `stopped`.

#### `get_aocc(data, eval_max, fval_var="eaf", by=["function_name", "algorithm_name"], scale_eval_log=False)`
Deprecated in 0.2.0: use `get_ecdf_auc(data, continuous=True)` on the raw function values. The mean over the runs of each group of the normalised area under `fval_var` (a quality in [0, 1]) over [1, `eval_max`], computed by `get_ecdf_auc`.

**Returns:**

- `pl.DataFrame`: `by` and `AOCC`.

---

### Attractor Network

#### `get_attractor_network(data, coord_vars=["x0", "x1"], fval_var="raw_y", eval_var="evaluations", maximization=False, beta=40, epsilon=0.0001)`
Generate attractor network analysis from optimization algorithm trajectory data.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing algorithm trajectory data with position and performance information.
- `coord_vars (Iterable[str], optional)`: Which columns contain the decision variable coordinates. Defaults to ["x0", "x1"].
- `fval_var (str, optional)`: Which column contains the fitness/objective values. Defaults to "raw_y".
- `eval_var (str, optional)`: Which column contains the evaluation counts. Defaults to "evaluations".
- `maximization (bool, optional)`: Whether the optimization problem is maximization. Defaults to False.
- `beta (int, optional)`: Minimum stagnation length for attractor detection. Defaults to 40.
- `epsilon (float, optional)`: Distance threshold below which positions are considered identical. Defaults to 0.0001.

**Returns:**
- `tuple[pl.DataFrame, pl.DataFrame]`: Two dataframes containing the nodes and edges of the attractor network.

---

### ECDF

Definitions: `docs/definitions/ecdf.md` (EC-1 to EC-10).

#### `get_ecdf(data, targets=None, by=["algorithm_name"], *, x_values=None, continuous=False, scale_f_log=True, maximization=False, pairs="common", divide_by_dimension=False, stopped="restart", fval_var="raw_y", eval_var="evaluations")`
The target ECDF: the fraction of (run, target) pairs reached (f <= t, inclusive) within x evaluations, averaged over the (function, dimension) pairs of each group with equal weight. Exact: one row per step, or sampled at `x_values`. `targets` per pair comes from `targets.get_ecdf_targets` (default 10 log-linear per pair over its observed range, or over 1e-8 to 1e2 for BBOB and SBOX data with a `suite` column). `continuous=True` gives the continuum ECDF (normalised quality between each pair's smallest and largest target). `pairs="common"` keeps the pairs every group has, `"all"` each group's own pairs; both warn when they differ. A run that stops without reaching a target is continued by simulated restarts from the runs of its group and pair, as in COCO (`stopped="restart"`, default); the ECDF is their expected value, computed exactly up to the largest of `x_values` or else the largest evaluation, with no seed. `stopped="carry_forward"` has no restarts (IOHanalyzer's rule).

**Returns:** `pl.DataFrame` with `by`, `eval_var` and `ecdf`; with restarts also `n_restarted`, the runs of the group that stopped before the largest budget computed.

#### `get_ecdf_auc(data, targets=None, by=["algorithm_name"], *, b_lo=1, b_hi=None, scale_eval_log=False, **options)`
The exact normalised area under the ECDF over [b_lo, b_hi] (default up to the largest budget), on a linear or log10 axis; `options` as in `get_ecdf`, with restarts up to b_hi. With `continuous=True` it is the AOCC, the limit of the target AUC as the number of targets grows.

**Returns:** `pl.DataFrame` with `by` and `auc`; with restarts also `n_restarted`.

#### `get_fixed_budget_ecdf(data, budgets=None, by=["algorithm_name"], *, x_values=None, fval_var="raw_y", maximization=False, pairs="common", stopped="restart", eval_var="evaluations")`
The fixed-budget ECDF: at a value v, the fraction of (run, budget) pairs whose best-so-far value at the budget is v or better (inclusive), averaged over pairs as `get_ecdf`. Exact: one row per step, or sampled at `x_values`. `budgets` per pair (`function_id`, `dimension`, `budget`) comes from `targets.get_ecdf_budgets` (default 10 log-spaced per pair). A run that stopped before a budget (its `evals_used`, or else its last logged evaluation) is continued by simulated restarts from the runs of its group and pair, as in `get_ecdf`: the ECDF is their expected value up to the pair's largest budget, with no seed; `stopped="carry_forward"` keeps its final value instead (IOHanalyzer's rule).

**Returns:** `pl.DataFrame` with `by`, `fval_var` and `ecdf`; with restarts also `n_restarted`, the runs of the group that stopped before their pair's largest budget.

#### `get_fixed_budget_ecdf_auc(data, budgets=None, by=["algorithm_name"], *, f_lo=None, f_hi=None, scale_f_log=True, fval_var="raw_y", **options)`
The exact normalised area under the fixed-budget ECDF over the values [f_lo, f_hi], on log10 (default) or a linear axis; larger is better in both directions. The default range spans the pairs' default target bounds (the suite's, or the observed range). It equals the mean over the budgets of the continuum ECDF with these bounds. Simulated restarts by default, as `get_fixed_budget_ecdf`.

**Returns:** `pl.DataFrame` with `by` and `auc`; with restarts also `n_restarted`.

#### `get_ecdf_band(data, targets=None, by=["algorithm_name"], *, x_values=None, n_bootstrap=1000, level=0.9, seed=0, eval_var="evaluations", **options)`
`get_ecdf` at the budgets `x_values` with a bootstrap band (`docs/definitions/ecdf.md`, EC-11). Each of `n_bootstrap` replicates draws, for every run set (a group on a (function, dimension) pair), as many runs as the set has, with replacement, and computes the ECDF of the drawn runs as `get_ecdf` does, with the same targets and, by default, simulated restarts drawn from the drawn runs. `lower` and `upper` are the (1 − level)/2 and (1 + level)/2 quantiles (type 7) of the replicates at each budget: a pointwise band. The draws of a run set come from a generator seeded with `seed` and the set's group and pair, so the band is the same in every process and a group's band does not depend on the other groups. `x_values` defaults to 50 log-spaced budgets. `options` as in `get_ecdf`, except `stopped="restart_exact"`. With restarts it costs about `n_bootstrap` times the restarts of `get_ecdf` (less when the failed runs share their budget).

**Returns:** `pl.DataFrame` with `by`, `eval_var`, `ecdf`, `lower` and `upper`; with restarts also `n_restarted`.

#### `get_rank_table(summary, value="ERT", *, higher_is_better=False, within=["function_id", "dimension"])`
Adds the `rank` of `value` within each pair, or within each combination of the `within` columns (for example the blocks and budget of `get_blocks`): average ranks for ties, `inf` at the bottom, missing values last.

#### `get_data_ecdf(data, fval_var="raw_y", eval_var="evaluations", by=["algorithm_name"], maximization=False, f_min=None, f_max=None, scale_f_log=True, eval_values=None, eval_min=None, eval_max=None, scale_eval_log=True)`
Deprecated in 0.2.0: use `get_ecdf(data, continuous=True, x_values=...)`. The continuum ECDF at the budgets, between `f_min` and `f_max` (each pair's observed range by default), computed by `get_ecdf`.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing optimization algorithm trajectory data.
- `fval_var (str, optional)`: Which column contains the function/performance values. Defaults to "raw_y".
- `eval_var (str, optional)`: Which column contains the evaluation counts. Defaults to "evaluations".
- `by (Sequence[str], optional)`: The columns to group by: runs columns or descriptors. Defaults to ["algorithm_name"].
- `maximization (bool, optional)`: Whether the optimization problem is maximization. Defaults to False.
- `f_min (float, optional)`: Minimum function value bound. If None, uses data minimum. Defaults to None.
- `f_max (float, optional)`: Maximum function value bound. If None, uses data maximum. Defaults to None.
- `scale_f_log (bool, optional)`: Whether function values should be log-scaled. Defaults to True.
- `eval_values (Iterable[int], optional)`: Specific evaluation points. If None, uses eval_min/eval_max. Defaults to None.
- `eval_min (int, optional)`: Minimum evaluation bound. If None, uses data minimum. Defaults to None.
- `eval_max (int, optional)`: Maximum evaluation bound. If None, uses data maximum. Defaults to None.
- `scale_eval_log (bool, optional)`: Whether evaluation axis should be log-scaled. Defaults to True.

**Returns:**
- `pl.DataFrame`: `eval_var`, `by` and `eaf`.

---

### EAF

The EAF and EAF differences of `docs/definitions/eaf.md` (EA-1 to EA-5).

#### `get_eaf(data, by=["algorithm_name"], *, mode="precise", percentiles=(0, 10, ..., 100), eval_values=50, f_values=50, scale_eval_log=True, scale_f_log=True, targets=None, maximization=False, weighting="pairs", stopped="carry_forward", fval_var="raw_y", eval_var="evaluations")`
The single-objective EAF of each group of `by`, on the runs' best-so-far traces. `mode="precise"`: the attainment surfaces at `percentiles` (`moocore.eaf`; levels as IOHanalyzer's `eaf::eafs`), columns `by`, `eval_var`, the value and `percentile`. `mode="discretised"`: the fraction of runs that reached each value within each budget, on 50 x 50 log-spaced budgets and values per pair by default, columns `by`, `eval_var`, the value and `eaf`. The value is `fval_var`, or the normalised quality `quality` (larger is better) when a group spans several (function, dimension) pairs. Then each pair weighs equally (`weighting="pairs"`, the default), as in the AOCC: the volume under the EAF is `get_ecdf_auc(continuous=True)`; or each run (`weighting="runs"`). Both warn when the pairs have different numbers of runs. `stopped="restart"` (discretised only; the default is `"carry_forward"`) continues runs that stopped by the simulated restarts of the ECDFs; the AOCC restarts by default, so the volume identity needs the same `stopped` on both sides.

#### `get_eaf_difference(data, by=["algorithm_name"], *, mode="precise", **options)`
The difference of the EAFs of exactly two groups, A minus B for A and B minus A for B (`options` as in `get_eaf`). `mode="precise"`: the rectangles where it is constant (`moocore.eafdiff`), columns `by`, `x_min`, `y_min`, `x_max`, `y_max`, `eaf_diff`. `mode="discretised"`: on the grid of `get_eaf`, columns `by`, `eval_var`, the value and `eaf_diff`.

#### `get_eaf_margin(data, by=["algorithm_name"], **options)`
The margin of each group's EAF over the best of the other groups (two or more), on the grid of `get_eaf(mode="discretised")` (`options` as in `get_eaf`): positive where the group attains more often than every other. Columns `by`, `eval_var`, the value and `eaf_margin`. For two groups it equals the discretised `get_eaf_difference`.

#### `get_discritized_eaf_single_objective(data, eval_var="evaluations", fval_var="raw_y", eval_min=1, eval_max=None, scale_eval_log=True, n_quantiles=100)`
Generate discretized EAF data for single-objective optimization analysis.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing single-objective optimization trajectory data.
- `eval_var (str, optional)`: Which column contains the evaluation counts. Defaults to "evaluations".
- `fval_var (str, optional)`: Which column contains the function values. Defaults to "raw_y".
- `eval_min (int, optional)`: Minimum evaluation bound. Defaults to 1.
- `eval_max (int, optional)`: Maximum evaluation bound. If None, uses data maximum. Defaults to None.
- `scale_eval_log (bool, optional)`: Whether evaluations should be log-scaled. Defaults to True.
- `n_quantiles (int, optional)`: Number of quantile levels for discretization. Defaults to 100.

**Returns:**
- `pl.DataFrame`: DataFrame with discretized EAF data for visualization.

#### `get_eaf_data(data, eval_var="evaluations", eval_min=1, eval_max=None, scale_eval_log=True)`
Generate Empirical Attainment Function data for algorithm performance analysis.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing optimization algorithm trajectory data.
- `eval_var (str, optional)`: Which column contains the evaluation counts. Defaults to "evaluations".
- `eval_min (int, optional)`: Minimum evaluation bound. Defaults to 1.
- `eval_max (int, optional)`: Maximum evaluation bound. If None, uses data maximum. Defaults to None.
- `scale_eval_log (bool, optional)`: Whether evaluations should be log-scaled. Defaults to True.

**Returns:**
- `pl.DataFrame`: DataFrame containing EAF data with evaluation points and performance values.

#### `get_eaf_pareto_data(data, obj1_var, obj2_var)`
Generate EAF data for multi-objective optimization in Pareto space.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing multi-objective optimization trajectory data.
- `obj1_var (str)`: Which column contains the first objective values.
- `obj2_var (str)`: Which column contains the second objective values.

**Returns:**
- `pl.DataFrame`: DataFrame containing EAF data in Pareto space with attainment probabilities.

#### `get_eaf_diff_data(data1, data2, obj1_var, obj2_var)`
Calculate EAF differences between two algorithm datasets for comparative analysis.

**Args:**
- `data1 (pl.DataFrame)`: Input dataframe containing trajectory data for the first algorithm.
- `data2 (pl.DataFrame)`: Input dataframe containing trajectory data for the second algorithm.
- `obj1_var (str)`: Which column contains the first objective values.
- `obj2_var (str)`: Which column contains the second objective values.

**Returns:**
- `pl.DataFrame`: DataFrame containing EAF differences with statistical significance indicators.

---

### Fixed Budget

#### `aggregate_convergence(data, eval_var="evaluations", fval_var="raw_y", by=["algorithm_name"], eval_min=None, eval_max=None, maximization=False)`
Aggregate algorithm performance data for fixed-budget convergence analysis.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing optimization algorithm trajectory data.
- `eval_var (str, optional)`: Which column contains the evaluation counts. Defaults to "evaluations".
- `fval_var (str, optional)`: Which column contains the function/objective values. Defaults to "raw_y".
- `by (Sequence[str], optional)`: The columns to group by: runs columns or descriptors. Defaults to ["algorithm_name"].
- `eval_min (float, optional)`: Minimum evaluation bound. If None, uses data minimum. Defaults to None.
- `eval_max (float, optional)`: Maximum evaluation bound. If None, uses data maximum. Defaults to None.
- `maximization (bool, optional)`: Whether the optimization problem is maximization. Defaults to False.

**Returns:**
- `pl.DataFrame`: DataFrame with aggregated convergence statistics including geometric mean, mean, median, min, max.

---

### Fixed Target

#### `aggregate_running_time(data, eval_var="evaluations", fval_var="raw_y", by=["algorithm_name"], f_min=None, f_max=None, scale_f_log=True, eval_max=None, maximization=False)`
Aggregate Expected Running Time (ERT) data for fixed-target performance analysis.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing optimization algorithm trajectory data.
- `eval_var (str, optional)`: Which column contains the evaluation counts. Defaults to "evaluations".
- `fval_var (str, optional)`: Which column contains the function/objective values. Defaults to "raw_y".
- `by (Sequence[str], optional)`: The columns to group by: runs columns or descriptors. Defaults to ["algorithm_name"].
- `f_min (float, optional)`: Minimum function value bound for target range. If None, uses data minimum. Defaults to None.
- `f_max (float, optional)`: Maximum function value bound for target range. If None, uses data maximum. Defaults to None.
- `scale_f_log (bool, optional)`: Whether function values should be log-scaled for target sampling. Defaults to True.
- `eval_max (int, optional)`: Maximum evaluation budget to consider. If None, uses data maximum. Defaults to None.
- `maximization (bool, optional)`: Whether the optimization problem is maximization. Defaults to False.

**Returns:**
- `pl.DataFrame`: DataFrame with ERT statistics including Expected Running Time, mean, PAR-10, min, max.

#### `get_ert_over_pairs(data, targets=None, by=["algorithm_name"], *, aggregate="geometric", pairs="common", divide_by_dimension=False, eval_max=None, maximization=False, fval_var="raw_y", eval_var="evaluations")`
The ERT of each group of `by` over its (function, dimension) pairs (`docs/definitions/runtime.md`, RT-7): the geometric mean of the per-pair ERTs (RT-1, each at the pair's target), each pair with equal weight; +inf when the group has no success on some pair. `targets` is a table (`function_id`, `dimension`, `target`, one target per pair for each value of its other columns, such as `relative` from `targets.get_relative_targets`, which are kept as keys), a value or values applied to every pair (kept as `target`), or None for `targets.get_target_dt`. `pairs="common"` uses the pairs every group has, `"all"` each group's own; both warn when they differ. `aggregate="arithmetic"` or `"pooled"` (all charged evaluations over all successes) are the alternatives; `divide_by_dimension` divides each pair's ERT by its dimension; `eval_max` is the budget cap.

**Returns:** `pl.DataFrame` with `by`, the keys, `n_pairs`, `n_solved` (pairs with a success), `n_runs`, `n_success`, `success_ratio` (the mean of the pairs' success ratios) and `ERT`.

---

### Multi-Objective

#### `get_pareto_front_2d(data, obj1_var="raw_y", obj2_var="F2")`
Extract 2D Pareto front data from multi-objective optimization results.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing multi-objective optimization trajectory data.
- `obj1_var (str, optional)`: Which column contains the first objective values. Defaults to "raw_y".
- `obj2_var (str, optional)`: Which column contains the second objective values. Defaults to "F2".

**Returns:**
- `pl.DataFrame`: DataFrame containing only the Pareto-optimal solutions for visualization.

#### `get_indicator_over_time_data(data, indicator, obj_vars=["raw_y", "F2"], eval_min=1, eval_max=50_000, scale_eval_log=True, eval_steps=50)`
Calculate multi-objective quality indicator values over evaluation time.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing multi-objective optimization trajectory data.
- `indicator (object)`: Quality indicator object from iohinspector.indicators module.
- `obj_vars (Iterable[str], optional)`: Which columns contain the objective values. Defaults to ["raw_y", "F2"].
- `eval_min (int, optional)`: Minimum evaluation bound for the time axis. Defaults to 1.
- `eval_max (int, optional)`: Maximum evaluation bound for the time axis. Defaults to 50_000.
- `scale_eval_log (bool, optional)`: Whether the evaluation axis should be log-scaled. Defaults to True.
- `eval_steps (int, optional)`: Number of evaluation points to sample. Defaults to 50.

**Returns:**
- `pl.DataFrame`: DataFrame with indicator values calculated at different evaluation points.

---

### Parameters, positions and penalties

Definitions: `docs/definitions/parameters.md` (PA-1 to PA-6). These functions take every logged row: `DataManager.load(monotonic=False)`.

#### `get_parameter_sample(data, parameters, x_values=None, by=["algorithm_name"], *, target=False, eval_var="evaluations", fval_var="raw_y", maximization=False)`
Each run's parameter values at budgets (the last logged row at or before b, carried forward; null before the first row) or, with `target=True`, at targets (the first row that reaches t; null if never). `x_values` defaults to 50 log-spaced budgets or targets.

**Returns:** `pl.DataFrame` with `run_id`, `by`, the budget (`eval_var`) or target (`fval_var`) and the `parameters`.

#### `get_parameter_summary(data, parameters, x_values=None, by=["algorithm_name"], *, target=False, ...)`
Per group, budget or target and `parameter`: `n_runs`, `n_defined`, `mean`, `median`, `sd` and the type 7 quantiles `q2` ... `q98`, over the runs with a value.

#### `get_logged_rows(data, columns=None, by=["algorithm_name"], *, eval_var="evaluations")`
The raw rows where every one of `columns` has a value: two columns for a correlation scatter (no coefficient), or by default the positions `x0` ... of each run.

#### `apply_penalty(data, method="relative", *, factor=1.0, exponent=1.0, feasible="zero", maximization=False, violation="violation", fval_var="raw_y")`
Replaces each function value of an infeasible row by its penalised value: `relative` f + c·|v|^p, `absolute` f + c, `value` c, or `ignore`. A penalty always makes a value worse (subtracted when maximising). `feasible` is `"zero"` (v = 0 is feasible), `"nonpositive"` or a function of the violation expression. Metrics on the result compute best-so-far values from the penalised rows.

#### `get_sensitivity(configurations, value, parameters, *, incomplete="eta2", fallback=None, seed=0)`
The share of the variance of `value` (one value per configuration) that each parameter's main effect explains, on a balanced full grid of the `parameters` (`docs/definitions/statistics.md`, ST-8); 1 minus their sum is the share of the interactions. On any other grid (ST-10), `incomplete="eta2"` gives the same correlation ratios with a warning that the main effects are confounded (they can add up to more than 1), and `incomplete="forest"` decomposes the full grid of the observed values, each missing cell predicted by a random forest (scikit-learn, `TREES` = 100 trees, `seed`; at most `MAX_CELLS` cells). Values that are not finite raise, unless `fallback` names a column of finite positive values, such as PAR-k: its log10 is used instead, with a warning (ST-11). **Returns:** `pl.DataFrame` with `parameter` and `share` (null when every value is equal).

---

### Shapley values of portfolios

Definitions: `docs/definitions/portfolio.md` (SH-1 to SH-4).

#### `get_shapley_values(data, targets=None, by=["algorithm_name"], *, b_lo=1, b_hi=None, scale_eval_log=False, marginal=None, method="auto", exact_limit=15, samples=5, seed=None, **options)`
The Shapley value of each group of `by` in the portfolio of all groups. A portfolio's value is the area under its virtual-best ECDF: per (function, dimension) pair and target, the largest single-target ECDF of a member, integrated over [b_lo, b_hi] as in `get_ecdf_auc` (with simulated restarts by default) and summed. Values are divided by the value of all groups, so they sum to 1, and are exact for any number of groups (closed form). `method` as in `shapley_values`; with a custom `marginal` they are exact up to `exact_limit` groups and sampled with `samples` and `seed` above. `options` as in `get_ecdf`.

**Returns:** `pl.DataFrame` with `by`, `shapley` and `se` (0 when exact).

#### `shapley_values(n_players, value, *, marginal=None, method="auto", exact_limit=15, samples=5, seed=None)`
Shapley values of any game. `value` maps a boolean matrix of coalitions (one row each) to their values; `marginal(v, S, a)` defaults to v(S ∪ {a}) − v(S). `method` chooses the computation: `"closed"` (only `envelope_value` with the default marginal; exact for any number of players), `"exact"` (enumeration; raises above `exact_limit` players), `"sampled"` (with `samples` and `seed`), or `"auto"` (default): closed where it applies, else exact up to `exact_limit` players and sampled above.

**Returns:** `(phi, se)`, numpy arrays divided by v(N).

#### `get_portfolio_ecdf(data, targets=None, by=["algorithm_name"], *, b_lo=1, b_hi=None, scale_eval_log=False, **options)`
The ECDF data of the `get_shapley_values` game, to define another portfolio value or marginal contribution on with `shapley_values` (see "Another value or marginal contribution" in `portfolio.md`). Identical steps are merged.

**Returns:** `(players, ecdf, width)`: the groups of `by`, the ECDF of each group on each step (groups × steps) and the step widths on the budget axis, divided by its length.

#### `envelope_value(ecdf, width)`
The default portfolio value on these data, v(S) = Σ width · max over S of ecdf, as a `value` for `shapley_values`, which computes its Shapley values in closed form.

---

### Cumulative difference plot

Definitions: `docs/definitions/cdp.md` (CD-1 to CD-4).

#### `get_cumulative_difference(data, *, target=None, budget=None, by=["algorithm_name"], maximization=False, subsample=True, seed=None, alpha=0.05, epsilon=1e-80, n_bootstrap=1000, fval_var="raw_y", eval_var="evaluations")`
The cumulative difference plot of the two groups of `by` on one pair: runtimes to `target` (a failed run is the worst) or values at `budget`. The larger group is subsampled to the size of the smaller, with a warning, unless `subsample=False`.

**Returns:** `CumulativeDifference` with `curves` (`p`, `y_a`, `y_b`, `diff`, each with `_lower` and `_upper`) and `runs` (`run_id`, `by`, `group`, `value`, `used`).

#### `cumulative_difference(x_a, x_b, *, alpha=0.05, epsilon=1e-80, n_bootstrap=1000, seed=None)`
RVCompare's bootstrap estimate on two equally large samples (smaller is better).

**Returns:** `pl.DataFrame`, the `curves` above.

---

### Ranking

#### `get_tournament_ranking(data, targets=None, by=["algorithm_name"], *, seed, perspective="fixed_target", method="glicko2", rounds=25, tau=0.5, maximization=False, ..., blocks=None)`
Ratings of the groups of `by` from a tournament (`docs/definitions/glicko2.md`). Each round, on each (function, dimension) pair and target (`targets`: `function_id`, `dimension`, `target`; by default `get_target_dt`), every unordered pair of groups plays one game between one random run of each: the better runtime or value wins, a failure loses, equal values draw. Glicko-2 rates each round as a period (τ = `tau`); Elo (`method="elo"`, K = 20) rates game by game; for the same seed both play the same games. With `blocks` (for example `["function_id", "dimension", "instance_id"]`) the games are played per block and target, on the blocks every group has (`docs/definitions/statistics.md`, ST-12). Per group, best first: `rating`, `deviation`, `volatility` (null for Elo), `games`, `wins`, `draws`, `losses`.

#### `get_block_ratings(sample, value, by=["algorithm_name"], blocks=["function_id", "dimension"], *, view=(), seed, method="glicko2", rounds=25, tau=0.5, higher_is_better=False)`
The same tournament over blocks on one value per run, such as `get_aocc_sample`'s (`docs/definitions/statistics.md`, ST-12, ST-13): each round, on each block every group has, every two groups play one game between one random run of each; the better value wins, equal values draw, an undefined value loses. Each `view` (for example `budget`) is a tournament of its own from `seed`, so the ratings at a budget equal a call on that budget alone, and the same runs meet at every budget. **Returns:** per `view` and group, best first: `view`, `by`, `rating`, `deviation`, `volatility`, `games`, `wins`, `draws`, `losses` and `n_blocks`.

#### `get_ranks_over_budget(sample, value, by=["algorithm_name"], blocks=["function_id", "dimension"], *, method="glicko2", budget="budget", seed=None, rounds=25, tau=0.5, test="AD", alpha=0.05, higher_is_better=False)`
Each group's score and rank at every budget of a grid (ST-14): `method="glicko2"` or `"elo"`, the rating of `get_block_ratings` per budget (needs `seed`); `"dsc"`, the mean DSC rank over the blocks (`get_dsc_ranking`, at least two runs per group and block); `"friedman"`, the mean rank of the group's block value among the groups per block. The `rank` is 1 for the best score at that budget, ties the average position. A run that stopped before a budget keeps its sample value (ST-15). **Returns:** `budget`, `by`, `score`, `rank`, `n_blocks` and, when the sample has it, `stopped` (the share of the group's runs that stopped).

#### `glicko2(games, n_players, *, tau=0.5, init=(1500, 350, 0.06), rdmax=350)` and `elo(games, n_players, *, k=20, init=1500)`
Ratings from a game list with columns `round`, `player`, `opponent` (0 .. n_players - 1) and `score` (the player's: 1, 0.5 or 0). `glicko2` is `PlayerRatings::glicko2`.

#### `get_tournament_ratings(data, by=["algorithm_name"], fid_vars=["function_name"], fval_var="raw_y", nrounds=25, maximization=False)`
Calculate ELO ratings from tournament-style algorithm competition.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing algorithm performance data across multiple problems.
- `by (Sequence[str], optional)`: The columns to group by: runs columns or descriptors. Defaults to ["algorithm_name"].
- `fid_vars (Iterable[str], optional)`: Which columns contain the problem/function identifiers. Defaults to ["function_name"].
- `fval_var (str, optional)`: Which column contains the performance values. Defaults to "raw_y".
- `nrounds (int, optional)`: Number of tournament rounds to simulate. Defaults to 25.
- `maximization (bool, optional)`: Whether the performance should be maximized. Defaults to False.

**Returns:**
- `pl.DataFrame`: DataFrame with ELO ratings and deviations for each algorithm.

#### `get_robustrank_over_time(data, obj_vars, evals, indicator)`
Generate robust ranking data for algorithms at specific evaluation timesteps.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing algorithm performance trajectory data.
- `obj_vars (Iterable[str])`: Which columns contain the objective values for ranking calculation.
- `evals (Iterable[int])`: Evaluation timesteps at which to compute rankings.
- `indicator (object)`: Quality indicator object from iohinspector.indicators module.

**Returns:**
- `tuple`: Comparison and benchmark objects for robust ranking analysis.

#### `get_robustrank_changes(data, obj_vars, evals, indicator)`
Calculate robust ranking changes between evaluation timesteps.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing algorithm performance trajectory data.
- `obj_vars (Iterable[str])`: Which columns contain the objective values for ranking calculation.
- `evals (Iterable[int])`: Evaluation timesteps at which to compute ranking changes.
- `indicator (object)`: Quality indicator object from iohinspector.indicators module.

**Returns:**
- `object`: Ranking comparisons data for trajectory analysis.

---

### Statistical comparisons

#### `ks_test(x, y, *, exact=None)`
One-sided two-sample KS test of "x is better (smaller) than y": `(d_plus, p, method)`. Exact when `n * m < 10000` (R's rule), else asymptotic; `inf` values are the largest and tie with each other.

#### `holm(p)`
Holm-adjusted p-values, as R's `p.adjust(p, "holm")`; NaN stays NaN and does not count.

#### `hochberg(p)`
Hochberg-adjusted p-values, as R's `p.adjust(p, "hochberg")`; NaN as in `holm`. Used by the DSC post-hoc test.

#### `get_ks_tests(sample, value, by=["algorithm_name"], *, view=(), higher_is_better=False, exact=None, alpha=0.01, drop_failures=False)`
Every ordered pair of groups of `by` in a sample (`get_runtime_sample`: `value="runtime"`, `view=["target"]`; `get_value_sample`: `value="value"`, `view=["budget"]`), Holm-corrected per view: the `by` columns, those of the other group with the suffix `_vs`, `n`, `m`, `d_plus`, `p_value`, `method`, `p_adjusted`, `better` (the dominance-graph edge) and `decision` (1, 0 or -1, the heat map).

#### `get_win_fractions(data, targets=None, by=["algorithm_name"], *, perspective="fixed_target", measure=None, k=10, maximization=False, ...)`
The fraction of targets on which each group beats each other group by `measure` (`MEASURES`: fixed target `ert` (default), `mean`, `par_k`, `median`; fixed budget `mean` (default), `median`, `best`), averaged over targets, then over (function, dimension) pairs: `by`, `by` with the suffix `_vs`, `win_fraction`, `n_pairs`.

#### `get_blocks(sample, value, by=["algorithm_name"], blocks=["function_id", "dimension"], *, view=())`
The value of each group in each block (`docs/definitions/statistics.md`, ST-4): the mean of its runs' `value`, on the blocks every group has, per `view` (for example `budget`); the other blocks are left out with a warning. **Returns:** `view`, `blocks`, `by`, `value` and `n_runs`.

#### `get_block_tests(sample, value, by=["algorithm_name"], blocks=["function_id", "dimension"], *, view=(), higher_is_better=False, exact=None, alpha=0.01)`
The share of the common blocks on which each group is significantly better than each other group: `get_ks_tests` with the blocks as its view, Holm per block (ST-5). **Returns:** `view`, `by`, `by` with the suffix `_vs`, `share_better` and `n_blocks`.

#### `get_block_win_fractions(sample, value, by=["algorithm_name"], blocks=["function_id", "dimension"], *, view=(), higher_is_better=False)`
The fraction of the common blocks on which each group's block value beats each other group's, ties half (ST-6). **Returns:** `view`, `by`, `by` with the suffix `_vs`, `win_fraction` and `n_blocks`.

### Single Run

#### `get_heatmap_single_run_data(data, vars, eval_var="evaluations", var_mins=[-5], var_maxs=[5])`
Generate heatmap data for single algorithm run search space exploration analysis.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing trajectory data from a single algorithm run.
- `vars (Iterable[str])`: Which columns contain the decision/search space variables.
- `eval_var (str, optional)`: Which column contains the evaluation counts. Defaults to "evaluations".
- `var_mins (Iterable[float], optional)`: Minimum bounds for the search space variables. Defaults to [-5].
- `var_maxs (Iterable[float], optional)`: Maximum bounds for the search space variables. Defaults to [5].

**Returns:**
- `pl.DataFrame`: DataFrame formatted for heatmap visualization of search space exploration.

---

### Trajectory

#### `get_trajectory(data, traj_length=None, min_fevals=1, evaluation_variable="evaluations", fval_variable="raw_y", by=["algorithm_name"], maximization=False)`
Generate aligned performance trajectories for algorithm comparison over fixed evaluation sequences.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing algorithm performance trajectory data.
- `traj_length (int, optional)`: Length of the trajectory to generate. If None, uses maximum evaluations from data. Defaults to None.
- `min_fevals (int, optional)`: Starting evaluation number for the trajectory. Defaults to 1.
- `evaluation_variable (str, optional)`: Which column contains the evaluation numbers. Defaults to "evaluations".
- `fval_variable (str, optional)`: Which column contains the function values. Defaults to "raw_y".
- `by (Sequence[str], optional)`: The columns to group by: runs columns or descriptors. Defaults to ["algorithm_name"].
- `maximization (bool, optional)`: Whether the performance metric is being maximized. Defaults to False.

**Returns:**
- `pl.DataFrame`: DataFrame with aligned trajectory data where each row corresponds to a specific evaluation and performance value.

---

### DSC

Definitions: `docs/definitions/dsc.md` (DS-1 to DS-14). Deep Statistical Comparison, computed locally (no DSCTool service). An algorithm is a group of `by`; a problem is a (function, dimension) pair; smaller values are better.

#### `get_dsc_sample(data, *, perspective="fixed_target", targets=None, by=["algorithm_name"], na="par", k=10, maximization=False, fval_var="raw_y", eval_var="evaluations")`
One value per run and problem: the runtime at the problem's target, or with `perspective="fixed_budget"` the best value at its budget (negated when maximising). A failed run counts as k times the run set's largest budget (`na="par"`), as the run set's ERT (`"ert"`) or is left out (`"remove"`). `targets` (`function_id`, `dimension`, `target`) defaults to `targets.get_target_dt`.

#### `get_dsc_ranking(sample, *, by=["algorithm_name"], problem=["function_id", "dimension"], value="value", test="AD", alpha=0.05, epsilon=0.0, monte_carlo_iterations=0, seed=None, higher_is_better=False)`
DSC ranks per problem from pairwise AD or KS tests at level alpha / m; with `epsilon` > 0, practical DSC (sequential, or seeded Monte Carlo). `problem` can be any block columns, and `higher_is_better` negates the values (the AOCC, ST-7). **Returns:** `DscRanking` with `ranked_matrix` (problem, `by`, `rank`), `number_algorithms`, `valid_methods`, `parametric_tests` and `dropped_problems` (problems not every algorithm has).

#### `get_dsc_omnibus(ranking, *, method=None, alpha=0.05)`
Friedman, Friedman aligned ranks or Iman-Davenport (k >= 3), or the one-sided Wilcoxon test (k = 2), on the ranks. **Returns:** `DscOmnibus` with `method`, `message`, `p_value`, `t`, `algorithm_means` and `n`.

#### `get_dsc_posthoc(omnibus, *, control="all")`
Every algorithm as control against the others, or with `control="best"` only the one with the lowest mean rank (the post-hoc tests against the best, ST-7), with the statistic that matches the omnibus method. **Returns:** `DscPosthoc` with `omnibus`, `method` and `adjusted_p_values` (control `by`, other `by` with suffix `_vs`, `ZValue`, `UnadjustedPValue`, `Holm`, `Hochberg`; small means the control is better).

---

### Metrics Utils

#### `get_sequence(min, max, len, scale_log=False, cast_to_int=False)`
Create sequence of points, used for subselecting targets / budgets for alignment and data processing.

**Args:**
- `min (float)`: Starting point of the range.
- `max (float)`: Final point of the range.
- `len (float)`: Number of steps in the sequence.
- `scale_log (bool, optional)`: Whether values should be scaled logarithmically. Defaults to False.
- `cast_to_int (bool, optional)`: Whether the values should be casted to integers. Defaults to False.

**Returns:**
- `np.ndarray`: Array of evenly spaced values between min and max.

#### `normalize_objectives(data, obj_vars=["raw_y"], bounds=None, log_scale=False, maximize=False, prefix="ert", keep_original=True)`
Normalize multiple objective columns in a dataframe using min-max normalization.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing the objective columns.
- `obj_vars (Iterable[str], optional)`: Which columns contain the objective values to normalize. Defaults to ["raw_y"].
- `bounds (Optional[Dict[str, tuple]], optional)`: Optional manual bounds per column as (lower_bound, upper_bound). Defaults to None.
- `log_scale (Union[bool, Dict[str, bool]], optional)`: Whether to apply log10 scaling. Defaults to False.
- `maximize (Union[bool, Dict[str, bool]], optional)`: Whether to treat objective as maximization. Defaults to False.
- `prefix (str, optional)`: Prefix for normalized column names. Defaults to "ert".
- `keep_original (bool, optional)`: Whether to keep original objective column names. Defaults to True.

**Returns:**
- `pl.DataFrame`: The original dataframe with new normalized objective columns added.

#### `add_normalized_objectives(data, obj_vars, max_obj=None, min_obj=None)`
Add new normalized columns to provided dataframe based on the provided objective columns.

**Args:**
- `data (pl.DataFrame)`: The original dataframe containing objective columns.
- `obj_vars (Iterable[str])`: Which columns contain the objective values to normalize.
- `max_obj (Optional[pl.DataFrame], optional)`: Maximum values for normalization. If None, uses data maximum. Defaults to None.
- `min_obj (Optional[pl.DataFrame], optional)`: Minimum values for normalization. If None, uses data minimum. Defaults to None.

**Returns:**
- `pl.DataFrame`: The original DataFrame with new 'objI' columns added for each objective.

#### `transform_fval(data, lb=1e-8, ub=1e8, scale_log=True, maximization=False, fval_var="raw_y")`
Helper function to transform function values using min-max normalization based on provided bounds and scaling.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing function values.
- `lb (float, optional)`: Lower bound for normalization. Defaults to 1e-8.
- `ub (float, optional)`: Upper bound for normalization. Defaults to 1e8.
- `scale_log (bool, optional)`: Whether to apply logarithmic scaling. Defaults to True.
- `maximization (bool, optional)`: Whether the problem is a maximization problem. Defaults to False.
- `fval_var (str, optional)`: Which column contains the function values to transform. Defaults to "raw_y".

**Returns:**
- `pl.DataFrame`: The original dataframe with normalized function values in a new 'eaf' column.

### Targets

`iohinspector.targets` (`docs/definitions/targets.md`) also has `get_ecdf_targets`, `get_ecdf_budgets`, `get_target_dt`, `bbob_targets`, `seq_fv` and `seq_rt`.

#### `get_relative_targets(data, levels=None, *, scale_f_log=True, maximization=False, lower=None, upper=None, fval_var="raw_y")`
Targets per (function, dimension) pair at relative levels r in [0, 1] (TG-9), for problems without a known optimum. The target at r lies the fraction r of the way from the pair's best bound to its worst, on log10 of the value (or linearly): the bounds of its default targets (`get_ecdf_targets`: the suite's, else the range of every run in `data` on the pair), so r = 0 is the best value reached on the pair and r = 1 the worst. `levels` defaults to 10 evenly spaced from 0 to 1, which are `get_ecdf_targets`' targets. Pass every run of the selection: the bounds depend on all groups.

**Returns:** `pl.DataFrame` with `function_id`, `dimension`, `relative` and `target`, for `get_ecdf`, `get_ecdf_band` and `get_ert_over_pairs`.

---

## Plotting Functions

### Attractor Network Plots

#### `plot_attractor_network(data, coord_vars=["x0", "x1"], fval_var="raw_y", eval_var="evaluations", maximization=False, beta=40, epsilon=0.0001, *, ax=None, file_name=None, plot_args=None)`
Plot an attractor network visualization from optimization algorithm data.

Creates a network graph where nodes represent attractors (stable points) in the search space and edges represent transitions between them. Node sizes reflect visit frequency and colors represent fitness values.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing optimization algorithm trajectory data.
- `coord_vars (Iterable[str], optional)`: Which columns contain the decision variable coordinates. Defaults to ["x0", "x1"].
- `fval_var (str, optional)`: Which column contains the fitness/objective values. Defaults to "raw_y".
- `eval_var (str, optional)`: Which column contains the evaluation counts. Defaults to "evaluations".
- `maximization (bool, optional)`: Whether the optimization problem is maximization. Defaults to False.
- `beta (int, optional)`: Minimum stagnation length for attractor detection. Defaults to 40.
- `epsilon (float, optional)`: Distance threshold below which positions are considered identical. Defaults to 0.0001.
- `ax (matplotlib.axes.Axes, optional)`: Matplotlib axes to plot on. If None, creates new figure. Defaults to None.
- `file_name (str, optional)`: Path to save the plot. If None, plot is not saved. Defaults to None.
- `plot_args (dict | AttractorNetworkPlotArgs, optional)`: Plot styling arguments. Defaults to None.

**Returns:**
- `tuple[matplotlib.axes.Axes, tuple[pl.DataFrame, pl.DataFrame]]`: The matplotlib axes object and a tuple containing two dataframes with the nodes and edges of the attractor network.

**Example:**
```python
from iohinspector import (
    DataManager,
    plot_attractor_network
)
import os

os.makedirs("example_plots", exist_ok=True)

manager = DataManager()
manager.add_folder("SO_Data")

df = manager.select(function_ids=[1], algorithms=['RandomSearch']).load(True, True)
ax, (nodes_df, edges_df) = plot_attractor_network(
    df,
    coord_vars=["x0", "x1"],
    fval_var="raw_y",
    file_name="example_plots/attractor_network.png"
)
```

**Generated Plot:**
<br>
<img src="example_plots/attractor_network.png" alt="Attractor Network Plot" style="max-width:100%;height:auto;width:600px;" />

*Example attractor network visualization showing nodes (attractors) and edges (transitions) with node sizes representing visit frequency and colors indicating fitness values.*

---

### ECDF Plots

#### `plot_ecdf(data, fval_var="raw_y", eval_var="evaluations", by=["algorithm_name"], maximization=False, f_min=None, f_max=None, scale_f_log=True, eval_values=None, eval_min=None, eval_max=None, scale_eval_log=True, *, ax=None, file_name=None, plot_args=None)`
Plot Empirical Cumulative Distribution Function (ECDF) based on Empirical Attainment Functions.

Creates line plots showing the cumulative probability of achieving different performance levels at various evaluation budgets, allowing comparison between algorithms or configurations.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing optimization algorithm trajectory data.
- `fval_var (str, optional)`: Which column contains the function/performance values. Defaults to "raw_y".
- `eval_var (str, optional)`: Which column contains the evaluation counts. Defaults to "evaluations".
- `by (Sequence[str], optional)`: The columns to group by: runs columns or descriptors. Defaults to ["algorithm_name"].
- `maximization (bool, optional)`: Whether the optimization problem is maximization. Defaults to False.
- `f_min (int, optional)`: Minimum function value bound. If None, uses data minimum. Defaults to None.
- `f_max (int, optional)`: Maximum function value bound. If None, uses data maximum. Defaults to None.
- `scale_f_log (bool, optional)`: Whether function values should be log-scaled before normalization. Defaults to True.
- `eval_values (Iterable[int], optional)`: Specific evaluation points to plot. If None, uses eval_min/eval_max with scale_eval_log to sample points. Defaults to None.
- `eval_min (int, optional)`: Minimum evaluation bound. If None, uses data minimum. Defaults to None.
- `eval_max (int, optional)`: Maximum evaluation bound. If None, uses data maximum. Defaults to None.
- `scale_eval_log (bool, optional)`: Whether the evaluation axis should be log-scaled. Defaults to True.
- `ax (matplotlib.axes._axes.Axes, optional)`: Matplotlib axes to plot on. If None, creates new figure. Defaults to None.
- `file_name (Optional[str], optional)`: Path to save the plot. If None, plot is not saved. Defaults to None.
- `plot_args (dict | LinePlotArgs, optional)`: Plot styling arguments. Defaults to None.

**Returns:**
- `tuple[matplotlib.axes.Axes, pl.DataFrame]`: The matplotlib axes object and the processed dataframe used to create the plot.

**Example:**
```python
from iohinspector import (
    DataManager,
    plot_ecdf
)
import os

os.makedirs("example_plots", exist_ok=True)

manager = DataManager()
manager.add_folder("SO_Data")

df = manager.select(function_ids=[1]).load(True, True)
ax, data = plot_ecdf(
    df,
    file_name="example_plots/ecdf.png"
)
```

**Generated Plot:**
<br>
<img src="example_plots/ecdf.png" alt="ECDF Plot" style="max-width:100%;height:auto;width:600px;" />

*Example ECDF plot showing cumulative distribution of performance across different algorithms at various evaluation budgets.*

---

### EAF Plots

#### `plot_eaf_single_objective(data, eval_var="evaluations", fval_var="raw_y", eval_min=None, eval_max=None, scale_eval_log=True, n_quantiles=100, *, ax=None, file_name=None, plot_args=None)`
Plot the Empirical Attainment Function (EAF) for single-objective optimization against budget.

Creates a heatmap visualization showing the probability of attaining different function values at different evaluation budgets across multiple algorithm runs.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing optimization algorithm trajectory data.
- `eval_var (str, optional)`: Which column contains the evaluation counts. Defaults to "evaluations".
- `fval_var (str, optional)`: Which column contains the function values. Defaults to "raw_y".
- `eval_min (int, optional)`: Minimum evaluation bound for the plot. If None, uses data minimum. Defaults to None.
- `eval_max (int, optional)`: Maximum evaluation bound for the plot. If None, uses data maximum. Defaults to None.
- `scale_eval_log (bool, optional)`: Whether the evaluations should be log-scaled. Defaults to True.
- `n_quantiles (int, optional)`: Number of discrete probability levels in the EAF heatmap. Defaults to 100.
- `ax (matplotlib.axes._axes.Axes, optional)`: Matplotlib axes to plot on. If None, creates new figure. Defaults to None.
- `file_name (Optional[str], optional)`: Path to save the plot. If None, plot is not saved. Defaults to None.
- `plot_args (dict | HeatmapPlotArgs, optional)`: Plot styling arguments. Defaults to None.

**Returns:**
- `tuple[matplotlib.axes.Axes, pl.DataFrame]`: The matplotlib axes object and the processed dataframe used to create the plot.

**Example:**
```python
from iohinspector import (
    DataManager,
    plot_eaf_single_objective
)
import os

os.makedirs("example_plots", exist_ok=True)

manager = DataManager()
manager.add_folder("SO_Data")

df = manager.select(function_ids=[1], algorithms=['HillClimber']).load(True, True)
ax, data = plot_eaf_single_objective(
    df,
    file_name="example_plots/eaf_single_objective.png"
)
```

**Generated Plot:**
<br>
<img src="example_plots/eaf_single_objective.png" alt="EAF Single Objective Plot" style="max-width:100%;height:auto;width:600px;" />

*Example EAF heatmap showing probability of attaining different function values at various evaluation budgets.*

#### `plot_eaf_pareto(data, obj1_var, obj2_var, *, ax=None, file_name=None, plot_args=None)`
Plot the Empirical Attainment Function (EAF) for multi-objective optimization with two objectives.

Creates a heatmap visualization showing the probability of attaining different combinations of objective values across multiple algorithm runs in the Pareto front space.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing multi-objective optimization trajectory data.
- `obj1_var (str)`: Which column contains the first objective values.
- `obj2_var (str)`: Which column contains the second objective values.
- `ax (matplotlib.axes._axes.Axes, optional)`: Matplotlib axes to plot on. If None, creates new figure. Defaults to None.
- `file_name (Optional[str], optional)`: Path to save the plot. If None, plot is not saved. Defaults to None.
- `plot_args (dict | HeatmapPlotArgs, optional)`: Plot styling arguments. Defaults to None.

**Returns:**
- `tuple[matplotlib.axes.Axes, pl.DataFrame]`: The matplotlib axes object and the EAF dataframe used to create the plot.

**Example:**
```python
from iohinspector import (
    DataManager,
    plot_eaf_pareto,
    add_normalized_objectives
)
import os

os.makedirs("example_plots", exist_ok=True)

manager = DataManager()
manager.add_folder("MO_Data")

df = manager.select(function_ids=[0], algorithms=['NSGA2']).load(False, False)
df = add_normalized_objectives(df, obj_vars = ['raw_y', 'F2'])

ax, data = plot_eaf_pareto(
    df,
    obj1_var="obj1",
    obj2_var="obj2",
    file_name="example_plots/eaf_pareto.png"
)
```

**Generated Plot:**
<br>
<img src="example_plots/eaf_pareto.png" alt="EAF Pareto Plot" style="max-width:100%;height:auto;width:600px;" />

*Example EAF plot in Pareto space showing attainment probabilities for multi-objective optimization.*

#### `plot_eaf_diffs(data1, data2, obj1_var, obj2_var, *, ax=None, file_name=None, plot_args=None)`
Plot the Empirical Attainment Function (EAF) differences between two algorithms.

Creates a heatmap visualization showing the statistical differences in attainment probabilities between two algorithms in the objective space, highlighting regions where one algorithm performs better than the other.

**Args:**
- `data1 (pl.DataFrame)`: Input dataframe containing trajectory data for the first algorithm.
- `data2 (pl.DataFrame)`: Input dataframe containing trajectory data for the second algorithm.
- `obj1_var (str)`: Which column contains the first objective values.
- `obj2_var (str)`: Which column contains the second objective values.
- `ax (matplotlib.axes._axes.Axes, optional)`: Matplotlib axes to plot on. If None, creates new figure. Defaults to None.
- `file_name (Optional[str], optional)`: Path to save the plot. If None, plot is not saved. Defaults to None.
- `plot_args (dict | HeatmapPlotArgs, optional)`: Plot styling arguments. Defaults to None.

**Returns:**
- `tuple[matplotlib.axes.Axes, pl.DataFrame]`: The matplotlib axes object and the EAF differences dataframe used to create the plot.

**Example:**
```python
from iohinspector import (
    DataManager,
    plot_eaf_diffs,
    add_normalized_objectives
)
import os

os.makedirs("example_plots", exist_ok=True)

manager = DataManager()
manager.add_folder("MO_Data")

df1 = manager.select(function_ids=[0], algorithms=['NSGA2']).load(False, False)
df1 = add_normalized_objectives(df1, obj_vars = ['raw_y', 'F2'])

df2 = manager.select(function_ids=[0], algorithms=['SMS-EMOA']).load(False, False)
df2 = add_normalized_objectives(df2, obj_vars = ['raw_y', 'F2'])

ax, data = plot_eaf_diffs(
    df1,
    df2,
    obj1_var="obj1",
    obj2_var="obj2",
    file_name="example_plots/eaf_diffs.png"
)
```

**Generated Plot:**
<br>
<img src="example_plots/eaf_diffs.png" alt="EAF Differences Plot" style="max-width:100%;height:auto;width:600px;" />

*Example EAF differences plot showing statistical significance of performance differences between two algorithms in objective space.*

---

### Fixed Budget Plots

#### `plot_single_function_fixed_budget(data, eval_var="evaluations", fval_var="raw_y", by=["algorithm_name"], eval_min=None, eval_max=None, maximization=False, measures=["geometric_mean"], *, ax=None, file_name=None, plot_args=None)`
Create a fixed-budget convergence plot showing algorithm performance over evaluation budgets.

Visualizes how different algorithms converge by plotting aggregate performance measures (geometric mean, median, etc.) against evaluation budgets, allowing direct comparison of convergence behavior across algorithms.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing optimization algorithm trajectory data.
- `eval_var (str, optional)`: Which column contains the evaluation counts. Defaults to "evaluations".
- `fval_var (str, optional)`: Which column contains the function/objective values. Defaults to "raw_y".
- `by (Sequence[str], optional)`: The columns to group by: runs columns or descriptors. Defaults to ["algorithm_name"].
- `eval_min (float, optional)`: Minimum evaluation bound for the plot. If None, uses data minimum. Defaults to None.
- `eval_max (float, optional)`: Maximum evaluation bound for the plot. If None, uses data maximum. Defaults to None.
- `maximization (bool, optional)`: Whether the optimization problem is maximization. Defaults to False.
- `measures (Iterable[str], optional)`: Aggregate measures to plot. Valid options are "geometric_mean", "mean", "median", "min", "max". Defaults to ["geometric_mean"].
- `ax (matplotlib.axes._axes.Axes, optional)`: Matplotlib axes to plot on. If None, creates new figure. Defaults to None.
- `file_name (str, optional)`: Path to save the plot. If None, plot is not saved. Defaults to None.
- `plot_args (dict | LinePlotArgs, optional)`: Plot styling arguments. Defaults to None.

**Returns:**
- `tuple[matplotlib.axes.Axes, pl.DataFrame]`: The matplotlib axes object and the processed (melted/filtered) dataframe used to create the plot.

**Example:**
```python
from iohinspector import (
    DataManager,
    plot_single_function_fixed_budget
)
import os

os.makedirs("example_plots", exist_ok=True)

manager = DataManager()
manager.add_folder("SO_Data")

df = manager.select(function_ids=[1]).load(True, True)
ax, data = plot_single_function_fixed_budget(
    df,
    file_name="example_plots/fixed_budget.png"
)
```

**Generated Plot:**
<br>
<img src="example_plots/fixed_budget.png" alt="Fixed Budget Plot" style="max-width:100%;height:auto;width:600px;" />

*Example fixed-budget convergence plot showing algorithm performance over evaluation budgets with geometric mean and median measures.*

---

### Fixed Target Plots

#### `plot_single_function_fixed_target(data, eval_var="evaluations", fval_var="raw_y", by=["algorithm_name"], f_min=None, f_max=None, scale_f_log=True, eval_max=None, maximization=False, measures=["ERT"], *, ax=None, file_name=None, plot_args=None)`
Create a fixed-target plot showing Expected Running Time (ERT) analysis for algorithm performance.

Visualizes how much computational budget (evaluations) algorithms need to reach specific target performance levels, allowing comparison of algorithm efficiency across different difficulty targets.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing optimization algorithm trajectory data.
- `eval_var (str, optional)`: Which column contains the evaluation counts. Defaults to "evaluations".
- `fval_var (str, optional)`: Which column contains the function/objective values. Defaults to "raw_y".
- `by (Sequence[str], optional)`: The columns to group by: runs columns or descriptors. Defaults to ["algorithm_name"].
- `f_min (float, optional)`: Minimum function value bound for target range. If None, uses data minimum. Defaults to None.
- `f_max (float, optional)`: Maximum function value bound for target range. If None, uses data maximum. Defaults to None.
- `scale_f_log (bool, optional)`: Whether function values should be log-scaled for target sampling. Defaults to True.
- `eval_max (int, optional)`: Maximum evaluation budget to consider. If None, uses data maximum. Defaults to None.
- `maximization (bool, optional)`: Whether the optimization problem is maximization. Defaults to False.
- `measures (Iterable[str], optional)`: Running time measures to plot. Valid options are "ERT", "mean", "PAR-10", "min", "max". Defaults to ["ERT"].
- `ax (matplotlib.axes._axes.Axes, optional)`: Matplotlib axes to plot on. If None, creates new figure. Defaults to None.
- `file_name (str, optional)`: Path to save the plot. If None, plot is not saved. Defaults to None.
- `plot_args (dict | LinePlotArgs, optional)`: Plot styling arguments. Defaults to None.

**Returns:**
- `tuple[matplotlib.axes.Axes, pl.DataFrame]`: The matplotlib axes object and the processed (melted/filtered) dataframe used to create the plot.

**Example:**
```python
from iohinspector import (
    DataManager,
    plot_single_function_fixed_target
)
import os

os.makedirs("example_plots", exist_ok=True)

manager = DataManager()
manager.add_folder("SO_Data")

df = manager.select(function_ids=[1]).load(True, True)
ax, data = plot_single_function_fixed_target(
    df,
    file_name="example_plots/fixed_target.png"
)
```

**Generated Plot:**
<br>
<img src="example_plots/fixed_target.png" alt="Fixed Target Plot" style="max-width:100%;height:auto;width:600px;" />

*Example fixed-target ERT plot showing expected running time to reach different performance targets for multiple algorithms.*

---

### Multi-Objective Plots

#### `plot_paretofronts_2d(data, obj1_var="raw_y", obj2_var="F2", by=["algorithm_name"], *, ax=None, file_name=None, plot_args=None)`
Visualize 2D Pareto fronts for multi-objective optimization algorithms.

Creates a scatter plot showing the non-dominated solutions (Pareto fronts) achieved by different algorithms in a two-objective space, allowing visual comparison of algorithm performance and trade-off quality.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing multi-objective optimization trajectory data.
- `obj1_var (str, optional)`: Which column contains the first objective values. Defaults to "raw_y".
- `obj2_var (str, optional)`: Which column contains the second objective values. Defaults to "F2".
- `by (Sequence[str], optional)`: The columns to group by: runs columns or descriptors. Defaults to ["algorithm_name"].
- `ax (matplotlib.axes._axes.Axes, optional)`: Matplotlib axes to plot on. If None, creates new figure. Defaults to None.
- `file_name (str, optional)`: Path to save the plot. If None, plot is not saved. Defaults to None.
- `plot_args (dict | ScatterPlotArgs, optional)`: Plot styling arguments. Defaults to None.

**Returns:**
- `tuple[matplotlib.axes.Axes, pl.DataFrame]`: The matplotlib axes object and the Pareto front dataframe used to create the plot.

**Example:**
```python
from iohinspector import (
    DataManager,
    plot_paretofronts_2d
)
import os

os.makedirs("example_plots", exist_ok=True)

manager = DataManager()
manager.add_folder("MO_Data")

df = manager.select().load(True, True)

ax, data = plot_paretofronts_2d(
    df,
    obj1_var="raw_y",
    obj2_var="F2",
    file_name="example_plots/pareto_fronts.png"
)
```

**Generated Plot:**
<br>
<img src="example_plots/pareto_fronts.png" alt="Pareto Fronts 2D Plot" style="max-width:100%;height:auto;width:600px;" />

*Example 2D Pareto fronts visualization showing non-dominated solutions achieved by different algorithms in objective space.*

#### `plot_indicator_over_time(data, obj_vars=["raw_y", "F2"], indicator=None, by=["algorithm_name"], eval_min=1, eval_max=50_000, scale_eval_log=True, eval_steps=50, *, ax=None, file_name=None, plot_args=None)`
Plot the anytime performance of multi-objective quality indicators over evaluation budgets.

Creates line plots showing how quality indicators (like hypervolume, IGD, etc.) evolve over the course of algorithm runs, enabling comparison of convergence behavior and solution quality improvement across different algorithms.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing multi-objective optimization trajectory data.
- `obj_vars (Iterable[str], optional)`: Which columns contain the objective values for indicator calculation. Defaults to ["raw_y", "F2"].
- `indicator (object, optional)`: Quality indicator object from iohinspector.indicators module. Defaults to None.
- `by (Sequence[str], optional)`: The columns to group by: runs columns or descriptors. Defaults to ["algorithm_name"].
- `eval_min (int, optional)`: Minimum evaluation bound for the time axis. Defaults to 1.
- `eval_max (int, optional)`: Maximum evaluation bound for the time axis. Defaults to 50_000.
- `scale_eval_log (bool, optional)`: Whether the evaluation axis should be log-scaled. Defaults to True.
- `eval_steps (int, optional)`: Number of evaluation points to sample between eval_min and eval_max. Defaults to 50.
- `ax (matplotlib.axes._axes.Axes, optional)`: Matplotlib axes to plot on. If None, creates new figure. Defaults to None.
- `file_name (Optional[str], optional)`: Path to save the plot. If None, plot is not saved. Defaults to None.
- `plot_args (dict | LinePlotArgs, optional)`: Plot styling arguments. Defaults to None.

**Returns:**
- `tuple[matplotlib.axes.Axes, pl.DataFrame]`: The matplotlib axes object and the indicator performance dataframe used to create the plot.

**Example:**
```python
from iohinspector import (
    DataManager,
    plot_indicator_over_time,
    add_normalized_objectives,
    get_reference_set,
    IGDPlus
)

manager = DataManager()
manager.add_folder("MO_Data")

df = manager.select(function_ids=[1]).load(False, True)
df = add_normalized_objectives(df, obj_vars = ['raw_y', 'F2'])
ref_set = get_reference_set(df, ['obj1', 'obj2'], 1000)

igdp_indicator = IGDPlus(reference_set = ref_set)

ax, data = plot_indicator_over_time(
    df, ['obj1', 'obj2'], igdp_indicator, 
    eval_min=10, eval_max=2000, eval_steps=50, by=['algorithm_name'],
    file_name="example_plots/indicator_over_time.png"
)
```

**Generated Plot:**
<br>
<img src="example_plots/indicator_over_time.png" alt="Indicator Over Time Plot" style="max-width:100%;height:auto;width:600px;" />

*Example plot showing hypervolume indicator evolution over evaluation time for multiple multi-objective algorithms.*

---

### Ranking Plots

#### `plot_tournament_ranking(data, by=["algorithm_name"], fid_vars=["function_name"], fval_var="raw_y", nrounds=25, maximization=False, *, ax=None, file_name=None, plot_args=None)`
Plot ELO ratings from tournament-style algorithm competition across multiple problems.

Creates a point plot with error bars showing ELO ratings calculated from pairwise algorithm competitions. In each round, all algorithms compete against each other on every function, with performance samples determining winners and ELO rating updates.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing algorithm performance trajectory data.
- `by (Sequence[str], optional)`: The columns to group by: runs columns or descriptors. Defaults to ["algorithm_name"].
- `fid_vars (Iterable[str], optional)`: Which columns contain the problem/function identifiers for competition. Defaults to ["function_name"].
- `fval_var (str, optional)`: Which column contains the performance values. Defaults to "raw_y".
- `nrounds (int, optional)`: Number of tournament rounds to simulate. Defaults to 25.
- `maximization (bool, optional)`: Whether the performance should be maximized. Defaults to False.
- `ax (matplotlib.axes._axes.Axes, optional)`: Matplotlib axes to plot on. If None, creates new figure. Defaults to None.
- `file_name (str, optional)`: Path to save the plot. If None, plot is not saved. Defaults to None.
- `plot_args (dict | BasePlotArgs, optional)`: Plot styling arguments. Defaults to None.

**Returns:**
- `tuple[matplotlib.axes.Axes, pl.DataFrame]`: The matplotlib axes object and the ELO ratings dataframe used to create the plot.

**Example:**
```python
from iohinspector import (
    DataManager,
    plot_tournament_ranking
)

manager = DataManager()
manager.add_folder("SO_Data")

df = manager.select(function_ids=[1]).load(True, True)
ax, data = plot_tournament_ranking(
    df,
    file_name="example_plots/tournament_rankings.png"
)
```

**Generated Plot:**
<br>
<img src="example_plots/tournament_rankings.png" alt="Tournament Ranking Plot" style="max-width:100%;height:auto;width:600px;" />

*Example tournament ranking plot showing ELO ratings with error bars for algorithms competing across multiple benchmark functions.*

#### `plot_robustrank_over_time(data, obj_vars, evals, indicator, *, file_name=None)`
Plot robust ranking confidence intervals at distinct evaluation timesteps.

Creates multiple subplots showing robust ranking analysis with confidence intervals for algorithm performance at different evaluation budgets, using statistical comparison methods to handle uncertainty in performance measurements.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing algorithm performance trajectory data. Must contain data for a single function only.
- `obj_vars (Iterable[str])`: Which columns contain the objective values for ranking calculation.
- `evals (Iterable[int])`: Evaluation timesteps at which to compute and plot rankings.
- `indicator (object)`: Quality indicator object from iohinspector.indicators module.
- `file_name (Optional[str], optional)`: Path to save the plot. If None, plot is not saved. Defaults to None.

**Returns:**
- `tuple[np.ndarray, tuple]`: Array of matplotlib axes objects and a tuple containing (comparison, benchmark) data used for the robust ranking analysis.

**Example:**
```python
from iohinspector import (
    DataManager,
    plot_robustrank_over_time,
    IGDPlus,
    get_reference_set,
    add_normalized_objectives
)

manager = DataManager()
manager.add_folder("MO_Data")

df = manager.select(function_ids=[1]).load(True, True)
df = add_normalized_objectives(df, obj_vars = ['raw_y', 'F2'])
ref_set = get_reference_set(df, ['obj1', 'obj2'], 1000)

igdp_indicator = IGDPlus(reference_set = ref_set)
evals = [10,100,1000,2000]

ax, (comparison, benchmark) = plot_robustrank_over_time(
    df,
    obj_vars=['obj1', 'obj2'],
    evals=evals,
    indicator=igdp_indicator,
    file_name="example_plots/robustrank_over_time.png"
)
```

**Generated Plot:**
<br>
<img src="example_plots/robustrank_over_time.png" alt="Robust Rank Over Time Plot" style="max-width:100%;height:auto;width:600px;" />

*Example robust ranking analysis showing confidence intervals for algorithm performance at different evaluation timesteps.*

#### `plot_robustrank_changes(data, obj_vars, evals, indicator, *, ax=None, file_name=None)`
Plot robust ranking changes over evaluation timesteps as connected line plots.

Creates a line plot showing how algorithm rankings evolve over time, with lines connecting ranking positions across different evaluation budgets to visualize ranking stability and performance trajectory changes.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing algorithm performance trajectory data.
- `obj_vars (Iterable[str])`: Which columns contain the objective values for ranking calculation.
- `evals (Iterable[int])`: Evaluation timesteps at which to compute rankings and plot changes.
- `indicator (object)`: Quality indicator object from iohinspector.indicators module.
- `ax (matplotlib.axes._axes.Axes, optional)`: Matplotlib axes to plot on. If None, creates new figure. Defaults to None.
- `file_name (Optional[str], optional)`: Path to save the plot. If None, plot is not saved. Defaults to None.

**Returns:**
- `tuple[matplotlib.axes.Axes, object]`: The matplotlib axes object and the ranking comparisons data used to create the plot.

**Example:**
```python
from iohinspector import (
    DataManager,
    plot_robustrank_changes,
    IGDPlus,
    get_reference_set,
    add_normalized_objectives
)

manager = DataManager()
manager.add_folder("MO_Data")

df = manager.select(function_ids=[1]).load(True, True)
df = add_normalized_objectives(df, obj_vars = ['raw_y', 'F2'])
ref_set = get_reference_set(df, ['obj1', 'obj2'], 1000)

igdp_indicator = IGDPlus(reference_set = ref_set)
evals = [10,100,1000,2000]

ax, comparison = plot_robustrank_changes(
    df,
    obj_vars=['obj1', 'obj2'],
    evals=evals,
    indicator=igdp_indicator,
    file_name="example_plots/robustrank_changes.png"
)
```

**Generated Plot:**
<br>
<img src="example_plots/robustrank_changes.png" alt="Robust Rank Changes Plot" style="max-width:100%;height:auto;width:600px;" />

*Example ranking changes plot showing how algorithm rankings evolve over evaluation time with connected line trajectories.*

---

### Single Run Plots

#### `plot_heatmap_single_run(data, vars, eval_var="evaluations", var_mins=[-5], var_maxs=[5], *, ax=None, file_name=None, plot_args=None)`
Create a heatmap visualization showing search space exploration patterns in a single algorithm run.

Visualizes how an optimization algorithm explores the search space over time by showing the density of evaluations across different variable dimensions and evaluation budgets, revealing search patterns and exploration behavior.

**Args:**
- `data (pl.DataFrame)`: Input dataframe containing trajectory data from a single algorithm run. Must contain data for exactly one run (one run_id).
- `vars (Iterable[str])`: Which columns contain the decision/search space variables to visualize.
- `eval_var (str, optional)`: Which column contains the evaluation counts. Defaults to "evaluations".
- `var_mins (Iterable[float], optional)`: Minimum bounds for the search space variables. Should be same length as vars. Defaults to [-5].
- `var_maxs (Iterable[float], optional)`: Maximum bounds for the search space variables. Should be same length as vars. Defaults to [5].
- `ax (matplotlib.axes._axes.Axes, optional)`: Matplotlib axes to plot on. If None, creates new figure. Defaults to None.
- `file_name (Optional[str], optional)`: Path to save the plot. If None, plot is not saved. Defaults to None.
- `plot_args (dict | HeatmapPlotArgs, optional)`: Plot styling arguments. Defaults to None.

**Returns:**
- `tuple[matplotlib.axes.Axes, pl.DataFrame]`: The matplotlib axes object and the processed heatmap dataframe used to create the plot.

**Example:**
```python
from iohinspector import (
    DataManager,
    plot_heatmap_single_run
)

manager = DataManager()
manager.add_folder("SO_Data")

run = manager.select(function_ids=[1], algorithms=["RandomSearch"]).overview["run_id"][0]
df = manager.select(run_ids=[run]).load(True, True)

ax, data = plot_heatmap_single_run(
    df,
    vars = ["x0","x1"],
    var_mins=[-5,-5],
    var_maxs=[5,5],
    file_name="example_plots/heatmap_single_run.png"
)
```

**Generated Plot:**
<br>
<img src="example_plots/heatmap_single_run.png" alt="Heatmap Single Run Plot" style="max-width:100%;height:auto;width:600px;" />

*Example search space exploration heatmap showing algorithm evaluation density across decision variables and evaluation timesteps.*

---

## Publication figures

`iohinspector.figures` draws figures for papers from a `FigureSpec`, a
JSON-serialisable description that the website's figure studio edits too.

#### `render(spec, data, *, fmt=None) -> bytes`
The figure as `fmt` (`spec.formats[0]` by default): `"pdf"`, `"svg"` or `"png"`
(at `spec.dpi`). `data` is the runs' logged rows (`DataManager.load`).

#### `figures.pgfplots(spec, data=None, name="figure", *, frames=None) -> dict[str, bytes]`
The figure as pgfplots, to edit in LaTeX: `{name}.tex` and the tables it reads,
`{name}.csv` (one panel) or `{name}-p0.csv`, `{name}-p1.csv`, ... (several). Every
figure kind is drawn, with the render's colours, line styles, scales, limits,
ticks, grid, legend and direct labels, bands, annotations and panels. Each mark
has its construct: `line` and `points` are `\addplot` (bands: `fill between`),
`bars` `ybar` with error bars, `box` `boxplot prepared`, `violin` a filled
outline, `cells` a rectangular `patch`, several panels a `groupplot` with the
shared legend as `legend to name`. The table columns are `series, x, y` (and
`lo, hi`) for lines, points and bars, the sample for a box, `series, x, y, lo, hi,
mid` for a violin and the corners `series, cell, x, y, z` of each cell with a
value. The first line of the `.tex` names the pgfplots libraries to load with
`\usepgfplotslibrary{...}`. The picture sets no font, so it takes the document's.
`data` and `frames` are as for `render`.

#### `FigureSpec(kind="ecdf", data=Data(), venue="generic", span="single", ...)`
- `data`: `Data(by=["algorithm_name"], label=None, where={}, targets="log-linear", per_dimension=True, maximization=False)`; `label` is a template such as `"{algorithm_name} ({sigma})"`, `where` keeps rows by value.
- `venue`: a key of `VENUES` (`lncs`, `ieee`, `acm`, `elsevier`, `generic`); `span`: `single` (one column) or `double` (text width); `width_cm`, `height_cm` and `aspect` override the size.
- `text`: `Text(family, size, title_size, tick_size, legend_size)`; `x`, `y`: `Axis(label, scale, lim, ticks, grid)` with `ticks` `exponent`, `power` or `plain` on a log axis.
- `palette`: a key of `PALETTES` (`okabe-ito`, `tol-bright`, `grey`) or a list of colours; `series`: `{label: Series(name, color, linestyle, linewidth, marker, visible)}`.
- `legend`: `Legend(mode="direct" | "box" | "outside" | "none", loc, columns)`; `markers`: sparse markers per line; `formats`, `dpi`.
- `FigureSpec.from_json(text)` and `spec.to_json()` round-trip; unknown keys and invalid values raise.

```python
from pathlib import Path
from iohinspector.figures import FigureSpec, render

spec = FigureSpec(venue="ieee", span="single", formats=["pdf"])
Path("ecdf.pdf").write_bytes(render(spec, data))
```

<img src="docs/figures/ecdf-ieee-single.png" alt="BBOB-style ECDF, IEEE single column" style="max-width:100%;height:auto;width:400px;" />

---

## Notes

- All functions support both Polars and Pandas DataFrames as input/output
- Plot functions return both the matplotlib axes object and the processed data
- All plotting functions support customizable styling through plot_args parameters

For more detailed usage examples and tutorials, see the examples directory in the repository.