# Changelog

## Unreleased (0.4.1)

### Changed (behaviour change)

- **The direction of optimisation comes from the runs** (#67). The metric functions
  that defaulted to `maximization=False`, the plots, and `figures.Data.maximization` now
  default to `None`: the direction is taken from the frame's `maximization` column when
  it has one (`DataManager.load(include_meta_data=True)`, or
  `include_columns=["maximization"]`), and is minimisation when it has not. A column
  that holds both directions raises a `ValueError`; select the runs of one direction.
  An explicit `True` or `False` overrides the column, as before. Results for
  minimisation data, and for any frame without the column, do not change. Results for
  maximisation data loaded with the column change: they were wrong unless
  `maximization=True` was passed (see issue #67 for an example). Pass
  `maximization=False` to keep the old numbers on such data.
  The low-level `align_data`, `best_so_far` and `targets.get_target_dt` and
  `targets_per_pair` keep their `False` default; `targets.get_relative_targets` follows
  the column.

### Fixed

- `DataManager.add_folder` opens a dataset that `iohinspector convert` wrote (a folder
  with a `manifest.json`), as `add_dataset` does, instead of failing with
  `no reader recognises this input` (#68).
- `indicators.anytime.Epsilon` works with a reference set (#69). Its points are no longer
  clipped to a reference of several rows; they are still clipped to a single reference
  point, so results with one reference point are unchanged.

## 0.4.0

The statistics, rankings and measures of the IOHanalyzer website's Workbench,
pgfplots for every figure kind, a documentation site, and a new look for the plots.

- **Statistics and rankings:** per-run AOCC over a budget grid, comparisons over
  blocks (KS tests, win fractions, DSC post-hoc against the best), Glicko-2 and Elo
  tournaments over blocks, ranks over the budget, and parameter sensitivity.
- **Measures:** the ERT over several problems, a bootstrap band around the ECDF,
  and relative targets.
- **Figures:** `figures.pgfplots()` draws every figure kind, to edit in LaTeX.
- **Documentation** at <https://iohinspector.readthedocs.io/>: getting started, a
  user guide, the definition of every metric, tutorials and the API reference.
- **Plots:** one house style, colour-blind safe, set in Inter, with fixes to the
  ECDF and EAF-difference scales.
- **License:** BSD 3-Clause, now in a `LICENSE` file.

### New

- A documentation site (Zensical, on Read the Docs): getting started, the user
  guide (data model, readers, metrics, statistics, plots, publication figures,
  multi-objective data, upload, the dataset format), the metric definitions with
  an anchor for every decision ID, the two tutorials rendered from their
  notebooks, and the API reference from the docstrings. `FUNCTION_REFERENCE.md`
  and `example_plots/` are folded into it.

- Workbench statistics (the Workbench statistics definitions, ST-1 to ST-11; the
  review of #59 answered Q-ST-1 to Q-ST-3). `metrics.get_aocc_sample(data,
  budgets)` is each run's AOCC up to each budget of a grid, in one pass; its
  mean over a run set is `get_ecdf_auc(continuous=True,
  stopped="carry_forward")`. With `stopped="restart"` (and `seed`, 0 by
  default) a run that stopped before b is continued by its own seeded chain
  of simulated restarts (ST-9), the same in every process and for every grid.
  `metrics.get_blocks` gives each group's mean value per block (by default a
  (function, dimension) pair) on the blocks every group has;
  `metrics.get_block_tests` the share of blocks on which a group is
  significantly better (one-sided KS, Holm per block) and
  `metrics.get_block_win_fractions` the share of blocks on which it beats
  another, ties half. `metrics.get_sensitivity` is the share of variance each
  configuration parameter's main effect explains on a balanced full grid. On
  any other grid it warns that the main effects are confounded (ST-10), or,
  with `incomplete="forest"`, decomposes the full grid with the missing cells
  predicted by a seeded random forest. `fallback` names a column, such as
  PAR-k, whose log10 replaces a measure that is not finite (ST-11).
- `get_dsc_posthoc(omnibus, control="best")`: the post-hoc tests against the
  algorithm with the lowest mean rank; `get_dsc_ranking(higher_is_better=True)`
  for values such as the AOCC; `get_rank_table(within=...)` ranks within any
  columns, such as blocks and budgets.
- Rankings over blocks and over the budget (the Workbench statistics
  definitions, ST-12 to ST-15; Q-ST-4 to Q-ST-7 decided by the maintainers with the recommended defaults).
  `metrics.get_block_ratings(sample, value, by, blocks, seed=...)` plays the
  Glicko-2 or Elo tournament on one value per run, such as
  `get_aocc_sample`'s, on the blocks every group has: one game per round,
  block and pair of groups, between one random run of each. Each `view`, such
  as each budget, is a tournament of its own from the same seed, so the same
  runs meet at every budget; Glicko-2 and Elo play the same games.
  `get_tournament_ranking(blocks=...)` plays per block and target on raw runs.
  `metrics.get_ranks_over_budget(sample, value, method=...)` gives each group's
  score and rank at every budget of a grid by Glicko-2, Elo, the mean DSC rank
  or the mean Friedman rank of the block values, with the share of its runs
  that stopped before the budget.

- Workbench measures (Q-RT-3, Q-EC-5 and Q-TG-3 decided by the maintainers
  with the recommended defaults).
  `metrics.get_ert_over_pairs(data, targets, by)` is the ERT of each group over
  its (function, dimension) pairs: the geometric mean of the per-pair ERTs at
  one target per pair, each pair with equal weight, over the pairs every group
  has; +inf when a group has no success on some pair, with `n_solved`
  (the runtime definitions, RT-7). `aggregate="arithmetic"` and
  `"pooled"` give the alternatives.
  `metrics.get_ecdf_band(data, targets, by, x_values=...)` is `get_ecdf` with a
  pointwise percentile bootstrap band (`lower`, `upper`): the runs of each run
  set resampled with replacement, each replicate the ECDF of the resampled runs
  with restarts drawn from them; `n_bootstrap` (1000), `level` (0.9) and `seed`
  (0), reproducible across processes (the ECDF definitions, EC-11).
  `targets.get_relative_targets(data, levels)` turns relative levels r in
  [0, 1] into a target per pair, between the bounds of its default targets,
  r = 0 the best end, for problems without a known optimum
  (the definitions of targets and budgets, TG-9).
- `figures.pgfplots()` draws every figure kind, where it drew one panel of
  a line or points figure. Box plots are `boxplot prepared`, violins a filled
  outline, bars (with error bars) `ybar`, and the cells of the heatmaps, the
  target-by-budget map, the EAF difference and the parameter map `patch` plots
  with the render's colour map and the values written in the cells. Bands are
  `fill between`, and the annotations (text, arrows, reference lines, regions) are
  drawn. A figure of several panels, such as the Atlas, is a `groupplot` with the
  shared axes, the panel titles and the one shared legend of the render. The
  legend of box and cell figures, the categories of the axes and an axis with the
  first group on top are drawn as in the render. The numbers are CSV: `name.csv`,
  or `name-p0.csv`, `name-p1.csv`, ... for several panels. The first line of the
  `.tex` names the pgfplots libraries it needs (`fillbetween`, `statistics`,
  `patchplots`, `groupplots`). A test per mark checks that the CSV holds the
  numbers the render plots, and the `tex.yml` workflow compiles every gallery
  kind.

### Changed

- scikit-learn is now a direct dependency (the random forest of
  `get_sensitivity`); it was installed through skelo already.
- The package declares its license as BSD-3-Clause (PEP 639; the classifier said
  MIT) and ships the `LICENSE` file; building needs setuptools 77 or newer.
- The plots of `iohinspector.plots` have a new look, the house style of the
  publication figures: the Okabe-Ito palette with a line style and marker per
  group (in the sorted order of the group names, so a group keeps its look),
  the lines named at their ends (a legend of group names past six groups, no
  seaborn sub-headers), axis labels in words, no default titles, a box frame
  with inward ticks and a light grid, constrained layout, and figures sized to
  their content (6.4 by 4 inches by default, was 16 by 9). The style holds
  inside each call only: the global matplotlib settings are neither used nor
  changed. `plot_args` still wins over it, `ax=` keeps the caller's figure, and
  `plot_args={"house_style": False}` draws with the user's settings. The
  defaults of `figsize`, `grid`, `tight_layout`, `heatmap_palette` and
  `color_map` are now None (the house's), and the attractor network no longer
  numbers its nodes (`node_labels=True` does). The returned data and the
  signatures are unchanged; only the pictures differ.
- `plot_ecdf` draws the fraction axis linear from 0 to 1 (it was logarithmic
  when `scale_f_log`, a setting for how the targets are spread, was on).
- `plot_eaf_diffs` colours every region with the colour bar's own scale, a
  diverging one centred on 0 with symmetric limits (the colours followed the
  rank of each value, so they did not match the bar). `plot_eaf_single_objective`
  and `plot_eaf_pareto` colour each band by the fraction of runs attaining it,
  k/n, in one hue with a stepped colour bar from 0 (the single-objective EAF put
  "at least one run" at 0), and take their value range from the data (was 1e-8
  to 100).
- `plot_robustrank_changes` keeps one colour per algorithm and labels the ranks
  (its y labels were the names at the first budget, wrong once the lines
  cross); `plot_robustrank_over_time` keeps one row order in every panel and
  reads "95% confidence interval" (was "0.95% CI"); both draw from
  robustranking's frames. `plot_tournament_ranking` is a dot plot sorted with
  the best on top.
- Inter, the typeface of the documentation, ships with iohinspector
  (`iohinspector/fonts`, Regular, Italic and SemiBold subset to Latin and Greek, about
  110 KB each, under the SIL Open Font License 1.1) for the plots and for the
  generic venue preset of the publication figures (was DejaVu Sans), so
  pictures render the same on every machine.

### Fixed

- Targets and budgets may mix ints and floats: `aggregate_running_time(runs,
  targets=[10, 1, 0.1])` raised a polars `TypeError`.
- A null `evals_used` (a run whose B_i is unknown) is the run's last logged
  evaluation, as when the column is missing (RT-1, EC-7), for every metric and for
  `align_data`. Simulated restarts failed with a `UFuncTypeError` on such data.
- `figures.pgfplots()` no longer fails with "fp and xp are not of the same length"
  on box, violin, eaf_difference and target_budget figures (they are drawn now,
  see New). Points figures are drawn as markers only. The TeX grid follows each
  kind's default grid. A line on a log y axis no longer stops TeX with
  "Dimension too large": each series is selected with `restrict expr to domain`
  and no longer with a `y filter` that returns nan. The minus sign (U+2212) in
  a label, such as "DE − GA", is set as math in both TeX exports, where LaTeX
  stopped at it.
- `plot_indicator_over_time` uses `plot_args["line_colors"]`.
- `convert(overwrite=True)` builds the new dataset beside the old one and swaps it
  in at the end, so a failure leaves the existing dataset as it was.
- `targets.targets_per_pair` (default targets, e.g. `get_tournament_ranking`) no
  longer raises a `DuplicateError` when `by` contains `dimension` or `function_id`.
- Tests that the plots leave matplotlib's global settings alone (issue #12) and that
  `load(include_meta_data=True)` has the experiment and run attributes, also without
  `experiment_attributes` in the JSON (issues #3 and #2).

## 0.3.0

### New

- The `plots` functions stay as they are (they return `(ax, df)`); their docstrings
  and `iohinspector.plots` name the `figures` kind that draws the same view.

- EAF and EAF differences (`docs/definitions/eaf.md`): `metrics.get_eaf` is the
  single-objective EAF of each group of `by` on the runs' best-so-far traces,
  as attainment surfaces at IOHanalyzer's levels (`mode="precise"`, moocore) or
  on a grid of budgets and values (`mode="discretised"`).
  `metrics.get_eaf_difference` is the difference of the EAFs of exactly two
  groups, as rectangles or on the grid. `metrics.get_eaf_margin` compares two or
  more groups on the grid: each group's EAF minus the best of the others. A
  group that spans several (function, dimension) pairs uses the normalised
  quality of the continuum ECDF, each pair weighing equally by default
  (`weighting="pairs"`), so the volume under the EAF is the AOCC, or each run
  with `weighting="runs"`; a warning says when the pairs have different
  numbers of runs. The precise mode weighs pairs, and compares groups of
  different sizes, by repeating runs, up to `MAX_SETS` (100,000) attainment
  sets.

- Shapley values of algorithm portfolios (`docs/definitions/portfolio.md`):
  `metrics.get_shapley_values(data, targets, by)` gives each group's share of the
  area under the virtual-best ECDF, exact for any number of groups: the value is
  a sum of maximum games, whose Shapley values have a closed form (Q-SH-2).
  `metrics.shapley_values(n, value, marginal=...)` is the generic routine for
  other portfolio values or marginal contributions, exact up to `exact_limit`
  (15) players and seeded sampling above, with a standard error. Both take
  `method`: `"auto"` (default), `"closed"`, `"exact"` (enumeration) or
  `"sampled"`, to choose the computation, for example to check the closed form;
  `metrics.get_portfolio_ecdf` and `metrics.envelope_value` give it the ECDF
  data and the default value.
- Cumulative difference plot (`docs/definitions/cdp.md`):
  `metrics.get_cumulative_difference(data, target=... | budget=..., by)` and
  `metrics.cumulative_difference(x_a, x_b)`, RVCompare's bootstrap with a seed.
  Failed runs count as the worst value; unequal groups are subsampled, with a
  warning and the runs used in `result.runs`.
- Publication figures (`iohinspector.figures`): `FigureSpec` is a
  JSON-serialisable, validated description of a figure, and
  `render(spec, data) -> bytes` draws it as PDF, SVG or PNG, the same bytes on
  every machine. Venue presets (`VENUES`: LNCS, IEEE conference, ACM sigconf,
  Elsevier, generic) set the single- and double-column widths and fonts from the
  venues' LaTeX classes; palettes are colour-blind safe and every series also
  has its own line style and marker. The first kind is the BBOB-style ECDF:
  step lines over log10(evaluations / dimension), sparse markers, the final
  value marked, and labels at the right ordered by final value. Gallery:
  `docs/figures/`.
- TeX export of the figures: `render(spec, data, fmt="pgf")` writes a PGF
  picture to `\input` in a LaTeX document, and `figures.pgfplots(spec, data,
  name)` a pgfplots `name.tex` plus `name.csv` of the curves. Both leave the font
  to the document and keep the figure's colours, line widths, dashes, markers,
  sizes and direct labels. `pgf` needs a TeX installation (it measures text); the
  pgfplots export does not. An optional workflow (`tex.yml`) compiles both in a
  pinned TeX Live container.
- The figure element model for Studio: `FigureSpec` version 2 has
  `panels` (each with its kind, data, title, axes and annotations: text, arrow,
  reference line, shaded region), a `layout` (columns, gap, panel labels,
  shared axes), sizes in cm, in or pt, a white, transparent or dark-slide
  background, the frame (box, spines, none), tick count and the 1e3 tick format,
  more per-series fields (marker size, a marker every n points, drawing order,
  band and its opacity, a second colour, highlighted yours or other), the
  `highlight` and `family` palettes, and a legend order, an "n others" entry
  and a shared legend. `FigureSpec.from_dict` upgrades version 1 specs.
  `STYLES` are named looks as spec fragments, applied with `apply_style`;
  `add_panels` adds the panels of other specs. Each
  figure kind computes a frame from the runs and draws only from it:
  `panel_frames(spec, data)`, and `render(spec, frames=...)` draws exactly the
  numbers it is given (the ECDF frame is `get_ecdf`'s result). Every element
  has a stable id in the SVG, and `elements(spec, data)` gives their tree with
  boxes in points. `to_python(spec, data)` writes the figure as matplotlib code
  with `rcParams` and a `STYLE` table.
- Every Workbench figure kind on the element model: besides the ECDF,
  `Panel.kind` is `convergence` (median and quartile band, the target as a
  line), `fixed_budget`, `ert` (over the dimension), `fixed_budget_ecdf`,
  `target_budget` (three modes: best of, one, yours vs best), `pairwise_tests`
  and `win_fractions` (heatmaps), `box`, `violin`, `histogram`, `eaf`,
  `eaf_difference`, `shapley` (bars), `cumulative_difference` and the parameter
  figures `parallel_coordinates`, `marginals`, `parameter_map` and
  `sensitivity`. Each frame is its metric's own result (`aggregate_convergence`,
  `get_ks_tests`, `get_eaf_difference`, ...), drawn only from the frame, with
  stable element ids (`p0-s-<series>-cells`, `-bars`, `-box`, ...) and Python
  code. `Data` gained `at` (the target or budget), `measure`, `mode`, `focus`
  and `options` (keyword arguments of the metric); axes can name categories and
  default to no grid for them. `figures.atlas(spec, runs)` is one panel per
  (function, dimension) pair. `maximization` is passed on to every metric.
- The fixed-budget ECDF and its AUC (`docs/definitions/ecdf.md`, EC-9 and EC-10):
  `metrics.get_fixed_budget_ecdf` gives, at each value v, the fraction of (run,
  budget) pairs whose best-so-far value at the budget is v or better (inclusive;
  IOHanalyzer's `which = 'by_FV'` compares T < b), exact at its steps. Budgets per
  pair default to 10 log-spaced ones (`targets.get_ecdf_budgets`).
  `metrics.get_fixed_budget_ecdf_auc` is the exact normalised area over a value
  range, on log10 by default.
- Simulated restarts in every ECDF (`docs/definitions/ecdf.md`, EC-7): a run that
  stops without reaching a target is continued by runs drawn from its group and
  pair, as in COCO, by default (`stopped="restart"`) in `get_ecdf`,
  `get_ecdf_auc` (continuum and AOCC included), `get_shapley_values`,
  `get_portfolio_ecdf`, `get_fixed_budget_ecdf` and `get_fixed_budget_ecdf_auc`.
  The restarts are sampled as cocopp's drawSP does (`restarts.SAMPLES`, 1000
  draws per run set and number of failing runs, with a fixed seed, so every
  call gives the same result and a group's curve does not depend on the other
  groups). `stopped="restart_exact"` computes their expected value exactly
  instead; its time grows with the horizon, so it warns
  (`metrics.RestartCostWarning`) when it will be slow, and
  `metrics.get_restart_cost` estimates it beforehand. The fixed-budget results
  report `n_restarted`.
  `stopped="carry_forward"` gives the ECDF without restarts, as IOHanalyzer.
  With restarts, `get_ecdf` and `get_ecdf_auc` also report `n_restarted` per
  group (the runs that stopped before the largest budget computed). The
  deprecated `get_data_ecdf` and `get_aocc` keep no restarts. The BBOB-style
  figure draws every curve to the largest budget of all groups.
- `get_eaf`, `get_eaf_difference` and `get_eaf_margin` take `stopped`:
  `"carry_forward"` (default, results unchanged) or `"restart"`, the simulated
  restarts of the ECDFs, in the discretised mode only (the precise mode raises
  `ValueError`). The defaults differ: the AOCC restarts, the EAF carries forward
  (`docs/definitions/eaf.md`, EA-6).
- Default bounds by suite (`docs/definitions/targets.md`, TG-8): a pair whose runs
  are all BBOB or SBOX (the suites the IOHexperimenter suite registry gives both
  bounds for; COCO's `bbob` included) gets targets from 1e-8 to 1e2 instead of
  its observed range, so the default ECDF, the continuum ECDF and the AOCC use
  these bounds. The suite comes from a `suite` column, for example
  `DataManager.load(include_columns=[..., "suite"])`. `get_ecdf_targets` takes
  `lower` and `upper` to set the bounds of every pair.
- Statistical comparisons (`docs/definitions/comparisons.md`), comparing the
  groups of `by`: `metrics.ks_test` is the one-sided two-sample KS test, with
  the exact p-value when n m < 10000 (a port of R's) and the asymptotic one
  otherwise; failed runs count as `inf`. `metrics.holm` is Holm's correction.
  `metrics.get_ks_tests` tests every ordered pair of groups on a runtime or
  value sample, Holm-corrected per view, with the decisions for the heat map
  and the dominance graph. `metrics.get_win_fractions` gives the fraction of
  targets on which one group beats another by a selectable measure
  (`metrics.MEASURES`: ERT by default, mean, PAR-k or median runtime; mean,
  median or best value).
- Tournament ratings (`docs/definitions/glicko2.md`):
  `metrics.get_tournament_ranking` plays seeded random games between the
  groups of `by` on every function, dimension and target, and rates them with
  Glicko-2 (`method="glicko2"`, τ = 0.5 by default; IOHanalyzer's is 1.2) or Elo
  (`method="elo"`). `metrics.glicko2` and `metrics.elo` rate a given game list;
  `glicko2` reproduces `PlayerRatings::glicko2`.
- Deep Statistical Comparison, computed locally (`docs/definitions/dsc.md`):
  `metrics.get_dsc_sample` (one value per run and problem; failed runs as
  PAR-k, k = 10 by default, ERT or removed), `get_dsc_ranking` (AD or KS ranks
  per problem, practical DSC with a seed), `get_dsc_omnibus` (Friedman,
  aligned ranks, Iman-Davenport, or Wilcoxon for two algorithms) and
  `get_dsc_posthoc` (every algorithm as control, Holm and Hochberg; `metrics.hochberg` is
  Hochberg's correction, next to `holm`). They
  reproduce the published DSCTool example. scipy is now a direct dependency.

### Changed

- The generic venue preset (`figures.VENUES["generic"]`) sets captions and figure text at 9 pt (`\small`), not 10 pt, in line with the other presets; generic figures render slightly smaller. ACM's Linux Libertine stays rendered with STIXGeneral as a stand-in.

- The default of `get_ecdf`, `get_ecdf_auc` (targets, continuum ECDF and AOCC),
  `get_portfolio_ecdf` and `get_shapley_values` is now `stopped="restart"`: a run
  that stopped before a budget is continued by simulated restarts (EC-7), as in
  COCO. Results differ from 0.2.x wherever a run stopped before the largest
  budget; `stopped="carry_forward"` gives the 0.2.x results.
- `get_fixed_budget_ecdf` and `get_fixed_budget_ecdf_auc` no longer take `seed`:
  their restarts use a fixed seed, or none with `stopped="restart_exact"`.
  `aggregate_convergence(stopped="restart")` uses `seed=0` by default.

### Fixed

- `get_eaf_pareto_data` and `get_eaf_diff_data` read each run as one set when
  its rows are not together (moocore needs them together), and
  `get_eaf_diff_data` returns no rows instead of failing when there is no
  difference.

### Deprecated

- `metrics.get_tournament_ratings`: use `get_tournament_ranking(data,
  method="elo", seed=...)`.

## 0.2.1

### New

- The Nevergrad reader skips rows of crashed runs (empty `loss`) instead of failing.
  The count per algorithm is in `manifest.extra.skipped_rows` and in the warning
  `empty_value_rows`; `verify` agrees. A `loss` that is not a number still fails.
- `iohinspector upload SOURCE`: uploads a file, folder (zipped first) or archive to
  an IOHanalyzer website with a personal upload token (`--token` or `IOH_TOKEN`,
  `--url` or `IOH_URL`; default the new IOHanalyzer website). It converts and verifies
  locally first and refuses to upload when verify fails, sends the original in
  chunks with progress on stderr, continues after an interruption, and confirms
  the upload with `--title`, `--visibility`, `--tag`, `--rename`, `--compare-by`.

## 0.2.0

The core metrics, built to the definitions in `docs/definitions/`: alignment and target grids, runtime and fixed-budget summaries, the
ECDF with its AUC and AOCC, distributions, and parameters. They were reviewed as a
whole before the release. The COCO reader also reads the `bbob-new` format.

### New

- Parameters, positions and constraint penalties (`docs/definitions/parameters.md`):
  `metrics.get_parameter_sample` and `get_parameter_summary` give parameter
  values at budgets (the last row at or before b) or targets (the first row that
  reaches t). `get_logged_rows` gives the raw rows for correlations and positions.
  `apply_penalty` penalises infeasible rows before best-so-far: v != 0 by default,
  negative violations included, and a penalty always makes a value worse.
- `iohinspector.targets` (`docs/definitions/targets.md`): `seq_fv` and `seq_rt`
  (target and budget grids; `log`, `lower` and `upper` keyword-only),
  `get_ecdf_targets` (per function and dimension: `log-linear`, `linear` or the 51
  COCO `bbob` targets) and `get_target_dt` (one default target or budget per pair,
  with an explicit `perspective`).
- Stopped runs (`docs/definitions/alignment.md`, AL-9; `fixed-budget.md`, FB-6):
  with an `evals_used` column (`load(include_columns=["evals_used"])`),
  fixed-budget `align_data` flags each row `stopped` (the budget exceeds the
  evaluations the run used) and `aggregate_convergence` reports `n_active`;
  `load(x_values=...)` always adds `stopped`. `load(monotonic=True)` marks each
  run's last logged row `is_final`. No rows are added.
- ECDF, AUC, AOCC and rank tables (`docs/definitions/ecdf.md`):
  `metrics.get_ecdf` is the target ECDF, inclusive (f <= t and T <= x), exact at its
  steps or sampled at `x_values`, averaged over the (function, dimension) pairs
  with equal weight. By default it uses only the pairs every group has and warns
  about the others (`pairs="all"` to average each group's own pairs).
  `continuous=True` gives the continuum ECDF with bounds fixed per pair.
  `metrics.get_ecdf_auc` is the exact normalised area under either; with
  `continuous=True` it is the AOCC. `metrics.get_rank_table` ranks a per-pair
  summary (average ties, missing values last). `get_data_ecdf` and `get_aocc` stay
  as they were (legacy).
- Runtime and fixed-budget summaries as defined in `docs/definitions/runtime.md`
  and `fixed-budget.md`:
  - `aggregate_running_time`: per run set and target `n_runs`, `n_success`,
    `success_ratio`, `ERT`, `par_{k}` (`k=10` by default), `mean`, `median`
    and `sd` of the successful runs, and the Hyndman-Fan type 3 quantiles `q2`
    ... `q98`, which count an unfinished run as `inf` unless
    `include_unfinished=False`. A failed run is charged its own `evals_used`
    (`load(include_columns=["evals_used"])`), or else its last logged
    evaluation; `eval_max` is a budget cap. New keyword `targets`.
  - `aggregate_convergence`: per run set and budget `mean`, `median`, `sd`, the
    type 7 quantiles `q2` ... `q98`, `best`, `worst`, `geometric_mean` (only
    when every value is > 0), `n_runs`, `n_defined`, and with `evals_used`
    `n_active`. New keywords `budgets`, and `stopped="restart"` with `seed`
    (0 by default) for simulated restarts of runs that stopped before a budget.
  - `get_overview(data, by, *, eval_var, fval_var, maximization)`: per run set
    `n_runs`, `budget`, the best, worst, mean and
    median final values, `n_best`, `worst_recorded`, `min_runtime` and
    `max_runtime`.
  - `scripts/bench_ert.py`: the full-bbob ERT table benchmark.
- `metrics.group_label(by, template)`: a label per group of `by` from a template
  such as `"{algorithm_name} (sigma {sigma0})"`. Plots grouped by several columns
  label them `"a, b"` instead of a tuple.

- Distributions (`docs/definitions/distributions.md`): `get_runtime_sample` and
  `get_value_sample` (per-run tables: `run_id`, `by`, `target` and `runtime`, or
  `budget` and `value`; the lookups of `get_parameter_sample`), `get_histogram`
  (R's `nclass.FD` and `pretty` breaks, right-closed bins; equal pooled bins by
  default for several groups, DI-4, or `bins="per_algorithm"`) and `get_violin`
  (Gaussian kernel, Silverman bandwidth, box quartiles). Both count the values in
  `n_defined` and the failed runs in `n_failed`.

### Deprecated

- `get_data_ecdf` and `get_aocc` warn (`DeprecationWarning`) and will be removed.
  Use `get_ecdf(data, continuous=True, x_values=...)` and
  `get_ecdf_auc(data, continuous=True)`. Both keep their signatures and columns
  (`eaf`, `AOCC`) and call the new functions (`plot_ecdf` does too, without the
  warning), so their values follow the definitions; see "Changed".

### Changed

- `get_data_ecdf` (and `plot_ecdf`) is `get_ecdf(continuous=True)` sampled at the
  budgets (EC-5, EC-6). Its default bounds are each (function, dimension) pair's
  observed range, not the range of the values at the budgets shared by all
  functions: with `eval_values` inside the run, or under maximisation, the
  values change. Each pair has equal weight and only the pairs every group has
  are used (EC-2); data without `function_id` and `dimension` is one pair, as
  before. A log range starts at the smallest positive value (TG-3), not at 1e-8.
  The means of the other numeric columns are no longer returned.
- `get_aocc` is `get_ecdf_auc(continuous=True)` on its column, read as a quality
  in [0, 1]: the area runs over [1, eval_max] (was [0, eval_max]) and is divided
  by eval_max - 1; it is of the best-so-far value, clipped to [0, 1]; a run has 0
  before its first logged evaluation (was its smallest value); `eval_max <= 1`
  raises `ValueError` (was NaN).

### Fixed

- Every fixed-budget metric with an evaluations column not named `evaluations`
  (`eval_var=`; `aggregate_convergence`, `get_value_sample`,
  `get_parameter_sample`, `get_trajectory`, `get_eaf_data`, the EAF and
  `get_data_ecdf`) aligned as if it were fixed-target and returned wrong values.
  `align_data` takes a keyword `eval_var` and aligns on budgets when
  `x_col == eval_var`.
- A target or budget given twice (`targets=` or `budgets=` from a table of
  several pairs) counted every run twice in `n_runs` and the statistics;
  `align_data` uses each value once.
- `by=[]` (one group of all runs) failed in `get_overview`, `get_ecdf` and
  `get_ecdf_auc`.
- A run whose `by` value is missing (a descriptor that some runs do not have, such
  as a parameter of only some algorithms) was not aligned: `get_ecdf`,
  `get_ecdf_auc`, the runtime, value and parameter samples, `get_data_ecdf` and
  `get_trajectory` treated it as never reaching a target and having no value.
  `align_data` now matches runs whose `group_cols` hold nulls.
- `align_data` at a target: the other columns of a row (such as a parameter) came
  from the last of the rows with the same evaluation count and best-so-far value,
  not from the first row that reached the target (AL-3).
- The continuum ECDF and its AOCC (`get_ecdf`, `get_ecdf_auc` with
  `continuous=True`) truncated the bounds to integers for integer function values,
  so a run at the upper bound did not reach quality 1.
- Log-spaced grids (`seq_fv`, the default ECDF targets) end exactly at the given
  or observed bounds: 10 ** log10(18) is 17.999999999999996, so a run at the
  worst observed value missed the easiest target.
- COCO reader: data files of COCO 2.2.1 (`data_format = 'bbob-new'`, for example
  `bbob/2018/uDE-best_Vodopija`) have six fixed columns before `x1 ... xD`, the
  header's fourth field being a second noise-free column. They failed with
  "8 fields; a 2-D data line has 5 or 7". The layout is read from the header
  line; the other layouts read as before.
- Budget grids (`get_sequence(..., cast_to_int=True)` and the default grids of
  `aggregate_convergence`, `get_data_ecdf` and the EAF) are rounded, not truncated:
  a grid up to 100 ended at 99 (TG-5).
- Log-spaced default targets (`aggregate_running_time`) start at the smallest
  positive value when the data reaches 0 or less, instead of failing an assertion
  (TG-3). `get_sequence` raises `ValueError` for a log range with a bound <= 0.

- `aggregate_running_time` and `aggregate_convergence` follow the definitions,
  and some columns are renamed:

  | Before | Now |
  |---|---|
  | `PAR-10` (10 × the largest evaluation of the whole frame) | `par_10` (10 × the largest `evals_used` of the run set) |
  | `success_count` | `n_success` |
  | `std` | `sd` |
  | runtime `mean`, `median`, `std` over all runs (`inf` with one failure) | over the successful runs |
  | runtime `min`, `max` | the quantiles `q2` ... `q98` |
  | fixed-budget `min`, `max` | `best`, `worst` |

  ERT charged every failed run the largest evaluation of the whole frame (all
  algorithms and functions); it now charges the run its own budget (RT-1). The
  geometric mean is null unless every value is > 0 (FB-3). The plots
  (`measures`) fail on a name that is not a column.

- Alignment: before a run's first logged evaluation its value is null, not `inf`
  (`docs/definitions/alignment.md`, AL-5). Under maximisation `inf` counted as the best
  value; 0.1.0 listed this as a known issue. Every metric that aligns leaves such a
  run out of its statistics but counts it: `aggregate_convergence` (new columns
  `n_runs` and `n_defined`), `get_data_ecdf` and the single-objective EAF (it reached
  nothing), `get_trajectory`, `get_eaf_data` and `load(x_values=...)` (null).
  `get_discritized_eaf_single_objective` and `get_eaf_data` take `maximization`.
  This only matters when a budget comes before a run's first logged evaluation
  (IOHexperimenter and COCO always log evaluation 1).

## 0.1.0

One data model and one way to load and use data. The outward API stays close to
0.0.x; what changed fails at once with a message that says how to upgrade.

### New

- A stored dataset format (`docs/format.md`): a folder of Parquet tables with a
  manifest that records every source file and its sha256. Converting is lossless:
  every data row of the source is kept.
- `iohinspector convert` and `iohinspector verify` (`docs/convert-verify.md`):
  convert a file, folder or archive in any supported format, and check a converted
  dataset against its sources with an independent scanner. On 192M logged
  evaluations (3.9 GB of IOHexperimenter files), convert takes about 3 minutes, and
  verify about 3 minutes in bounded memory (peak about 1.4 GB).
- Readers for Nevergrad CSV, and for any CSV with a column mapping
  (`docs/readers-csv.md`), next to IOHexperimenter and COCO (`bbob`,
  `bbob-largescale`, `bbob-noisy`, `bbob-boxed`; `docs/readers-coco.md`).
- Descriptors: every attribute of a run (algorithm info and parameters, experiment
  and run attributes, tags from paths or added later) is a typed value that `select`
  and `by` can use.
- polars 1.33+ and 2.x are both supported and tested.

### Fixed (readers of 0.0.x)

- IOHexperimenter: runs were split where `evaluations == 1` instead of at header
  lines, a filter removed rows across run boundaries, the final row of a run could
  be dropped, f = 0 failed an assertion, and run attributes and maximisation were not
  fully read.
- COCO: instance ids were lost, and `.dat` and `.tdat` rows were merged wrongly.

### Data model

- Data is held as the four tables of dataset format v1 (`docs/format.md`): `runs`,
  `descriptors`, `trace` and `positions`. `DataManager` shows them as polars
  LazyFrames (`manager.runs`, `manager.descriptors`, `manager.trace`,
  `manager.positions`).
- Runs are keyed by `run_id`, a stable hash of the dataset id, the source file and the
  run's index in it. The process-global `data_id` counter is gone, so ids no longer
  depend on what was loaded before. `run_id` is no longer 1, 2, ... per file; that
  number is the overview column `source_run_index` (from 0).
- Columns have the format's types: `run_id` int64; `function_id`, `instance` and
  `dimension` int32. `evaluations` stays UInt64 in `load()`.
- A descriptor that is an int in some runs and a float in others (a parameter such as
  `0` and `0.5`) is a float64 column; other mixes of types stay text.

### DataManager

| 0.0.x | 0.1.0 |
|---|---|
| `add_folder(folder)` (IOHexperimenter JSON and COCO) | `add_folder(path, **options)`: a file, folder or archive in any format (IOHexperimenter, COCO, Nevergrad, custom CSV with `mapping=`); options as for `iohinspector convert` |
| — | `add_dataset(path)`: a dataset folder written by `iohinspector convert` |
| `add_json(file)`, `add_coco_info(file)` | `add_folder(file)` |
| `add_data_set`, `extend_overview` | `add_folder` or `add_dataset` |
| adding the same folder twice duplicated it | fails; pass `dataset_id=` for a second copy |
| source warnings (such as limited precision) shown on every load | not shown; they are in each dataset's `manifest["warnings"]` |
| `data_sets` (old `Dataset` objects) | `datasets` (format v1 `StoredDataset`s) |
| `select(data_ids, ...)`, positional | `select(run_ids=...)`, keyword-only |
| `select(experiment_attributes=[(key, value)])` | `select(key=[value])`: any runs column or descriptor |
| `select(data_attributes=...)` | removed |
| `select_indexes(idxs)` | `select(run_ids=...)` |
| `functions`, `algorithms`: tuples of `Function` / `Algorithm` objects, with repeats | sorted tuples of function ids and algorithm names |
| `dimensions`, `instances` | sorted tuples |
| `experiment_attributes` | `descriptor_keys`; the values are `overview` columns |
| `data_attributes` | `manager.trace.collect_schema().names()` |
| `overview`: `data_id`, ..., `evals`, attributes renamed with `_exp_attr` / `_run_attr` | `run_id`, `algorithm_name`, `algorithm_info`, every runs column (`evals` is `evals_used`) and every descriptor; clashing names are renamed by the reader (for example `instance_experiment`) |
| `load(...)`: `data_id`, `run_id` (per file) | `load(...)`: same arguments; `run_id` first, positions `x0` ... joined; a logged property named like a position is renamed (`x0_logged`) |

### Removed

- `iohinspector.data` and its classes `Dataset`, `Scenario`, `Run`, `Function`,
  `Algorithm`, `Solution` and `METADATA_SCHEMA`; use `DataManager`, or
  `iohinspector.format.scan_dataset` for a converted dataset.
- The reader internals that `from iohinspector import *` leaked (`IohJson`,
  `load_ioh_json`, `parse_dat`, `parse_coco_dat`, `merge_files`, ...); they stay in
  `iohinspector.io`. The star import now gives only the names in `__all__`.
- Reading `.parquet` files placed next to IOHexperimenter `.dat` files; convert the
  data with `iohinspector convert` and use `add_dataset`.
- `indicators.anytime.NonDominated`; use `indicators.NonDominated`.
- Placeholders that only raised `NotImplementedError`:
  `plot_multi_function_fixed_target`, `plot_multi_function_fixed_budget`,
  `plots.ranking.robustranking`, `stats_comparison`, `winnning_fraction_heatmap`.

### Metrics and plots

| 0.0.x | 0.1.0 |
|---|---|
| `free_vars=` (`aggregate_running_time`, `aggregate_convergence`, `get_data_ecdf`, `get_aocc`, `plot_ecdf`, `plot_single_function_fixed_target`, `plot_single_function_fixed_budget`) | `by=` |
| `free_variables=` (`get_trajectory`) | `by=` |
| `alg_vars=` (`get_tournament_ratings`, `plot_tournament_ranking`) | `by=` (`fid_vars` stays) |
| `free_var="..."` (`plot_paretofronts_2d`, `plot_indicator_over_time`) | `by=["..."]` |
| `return_as_pandas=` (every metric) | removed; results are polars, call `.to_pandas()` |
| plots return pandas frames | plots return the polars frame they drew |
| frames grouped on `data_id` (`align_data`, `add_indicator`, EAF, attractor network, single-run heatmap) | grouped on `run_id` |
| `get_discritized_eaf_single_objective`: pandas, `eaf_target` as index | polars, `eaf_target` as first column, one column per evaluation value |
| `get_attractor_network`: pandas nodes and edges | polars; a node's number is its row number |

A removed keyword argument raises `TypeError`, and a frame with a `data_id` column
but no `run_id` raises `ValueError`, each with the upgrade hint. The numbers the
metrics compute are unchanged, except for the alignment fixes below.

### Alignment

`align_data` is the one alignment function. It is the former `turbo_align` (one join
for all runs), with what only the old `align_data` did: best-so-far values, `inf`
where a run has no value yet (before its first evaluation, or a target it never
reached), any `group_cols`, and a wide output per group.

| 0.0.x | 0.1.0 |
|---|---|
| `turbo_align(df, x_values, ...)` | `align_data(df, x_values, ...)` |
| `align_data(..., silence_warning=True)` | `align_data(...)`; it no longer warns |
| `get_data_ecdf(..., turbo=True)` | `get_data_ecdf(...)`; the alignment is always the fast one |
| `turbo_align`, so `plot_ecdf` and the single-objective EAF, used `raw_y` as given | best-so-far, so a frame loaded with `monotonic=False` gives the same result as with `monotonic=True` |
| `turbo_align` left a missing value null | `inf` |
| the old `align_data` set every numeric column of a missing row to `inf` (so means of `optimum`, `budget` or a run attribute could become `inf`) | only the aligned column is `inf`; the others stay null |
| fixed target: on a tie (the best-so-far value repeats, for example the final row of a monotonic frame) the old `align_data` could take a later row | the first evaluation that reached the target. This changes `aggregate_running_time` where the old result was a later evaluation (one target of the test data: minimum 100 becomes 82, ERT 1500 becomes 1482) |
| `load(x_values=...)` on maximisation runs | aligned per run with its own direction |
| `get_data_ecdf`: a run with no value yet at a budget formed its own group with a null `by` value | it stays in its own group |
