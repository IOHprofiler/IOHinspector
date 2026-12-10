# Plots

The functions of `iohinspector.plots` draw with matplotlib and seaborn, for exploring data in a
notebook. Most return the axes and the data they drew, `(ax, df)`; `plot_attractor_network` returns
`(ax, nodes, edges)`, `plot_robustrank_over_time` `(axes, comparison, benchmark)` and
`plot_robustrank_changes` `(ax, comparisons)`, a dict of one comparison per budget. Pass `ax=` to draw
into axes of your own, `file_name=` to save the figure, and `plot_args=` (a dict, or `BasePlotArgs`, `LinePlotArgs` and
their kin) to set the title, labels, scales, limits, colours and size. The parameters of each function
are in the [plots reference](../reference/plots.md).

This page shows each function on the example data of the repository, with the code that drew the
picture. The examples share this setup:

```python
import polars as pl
from iohinspector import DataManager, IGDPlus, add_normalized_objectives, get_reference_set
from iohinspector.plots import (
    plot_attractor_network,
    plot_eaf_diffs,
    plot_eaf_pareto,
    plot_eaf_single_objective,
    plot_ecdf,
    plot_heatmap_single_run,
    plot_indicator_over_time,
    plot_paretofronts_2d,
    plot_robustrank_changes,
    plot_robustrank_over_time,
    plot_single_function_fixed_budget,
    plot_single_function_fixed_target,
    plot_tournament_ranking,
)

so = DataManager()
so.add_folder("SO_Data")    # HillClimber and RandomSearch on two BBOB functions
mo = DataManager()
mo.add_folder("MO_Data")    # NSGA2 and SMS-EMOA on two bi-objective problems
f1 = so.select(function_ids=[1]).load(monotonic=True, include_meta_data=True)
```

| function | draws | figure kind |
|---|---|---|
| [`plot_ecdf`](#plot_ecdf) | the continuum ECDF of each group over the budget | `ecdf` (the target ECDF) |
| [`plot_single_function_fixed_budget`](#plot_single_function_fixed_budget) | value statistics over the budget | `convergence`, `fixed_budget` |
| [`plot_single_function_fixed_target`](#plot_single_function_fixed_target) | ERT and other runtime measures over the targets | `ert` |
| [`plot_eaf_single_objective`](#plot_eaf_single_objective) | the single-objective EAF as a heat map | `eaf` |
| [`plot_tournament_ranking`](#plot_tournament_ranking) | Elo ratings from a tournament | (none; `metrics.get_tournament_ranking` has the ratings) |
| [`plot_attractor_network`](#plot_attractor_network) | the attractors of the runs and the moves between them | |
| [`plot_heatmap_single_run`](#plot_heatmap_single_run) | the positions of one run over time | |
| [`plot_paretofronts_2d`](#plot_paretofronts_2d) | the nondominated points of each run, by group | |
| [`plot_eaf_pareto`](#plot_eaf_pareto) | the EAF of two objectives | |
| [`plot_eaf_diffs`](#plot_eaf_diffs) | the EAF difference of two groups in objective space | `eaf_difference` |
| [`plot_indicator_over_time`](#plot_indicator_over_time) | a quality indicator over the budget | |
| [`plot_robustrank_over_time`](#plot_robustrank_over_time) | robust rankings at a few budgets | |
| [`plot_robustrank_changes`](#plot_robustrank_changes) | how those rankings change between the budgets | |

The figure kinds are the [publication figures](figures.md#figure-kinds) that draw the same view.

## Style

The plots share one house style, the look of the publication figures:

- **Groups.** Each group has a colour of the Okabe-Ito palette, which stays apart for colour-blind
  readers, and its own line style and marker, given in the sorted order of the group names, so a group
  keeps its look when you plot a subset. Up to six lines are named at their right ends; more groups get
  a legend right of the axes. Legends name the groups, with no column names.
- **Text.** Inter, 10 pt for axis labels and 9 pt for ticks and legends. The axes are labelled in words
  ("Function evaluations", not `evaluations`), and there is no title unless you give one.
- **Frame.** A box with inward ticks and a light grid, laid out by matplotlib's constrained layout. A new
  figure is 6.4 by 4 inches, or sized to its content (the heat map, the rankings).
- **Value scales.** One hue, light to dark blue, for the fraction of runs (EAF) and positions (heat
  map); vermillion through white to blue, centred on 0, for the EAF difference.

The house style holds inside each call only (a `matplotlib.rc_context`): your own matplotlib settings are
neither used nor changed. To change the look:

- `plot_args` wins over the house style: `title`, `xlabel`, `ylabel`, `figsize`, `grid`, `xscale` and
  `yscale`, `line_colors` (a list, or a dict of group name to colour) and the rest of the fields of
  `LinePlotArgs` and its kin. `legend=True` puts a legend box at `legend_loc` instead of the names at the
  line ends.
- `ax=` draws into axes of your own: the plot styles those axes and leaves your figure's size and layout
  alone.
- `plot_args={"house_style": False}` draws with your matplotlib settings of the moment, from
  `matplotlib.rc_context`, `matplotlib.style.context` or `rcParams`; the colours, line styles and markers
  of the groups stay.
- The returned `ax` is ordinary matplotlib axes, to change after the call.

```python
ax, ecdf = plot_ecdf(
    f1,
    plot_args={
        "title": "Sphere",
        "line_colors": {"HillClimber": "black"},
        "legend": True,
        "legend_loc": "lower right",
    },
)
```

Inter ships with iohinspector (Regular, Italic and SemiBold, subset to Latin and Greek) under the
[SIL Open Font License 1.1](https://openfontlicense.org), so the pictures look the same on every
machine; its licence is `iohinspector/fonts/OFL.txt`. Text in other scripts falls back to DejaVu Sans,
which ships with matplotlib.

## Single-objective performance

### plot_ecdf

For each group, how far its runs' best-so-far values have come between the best and the worst value
seen on each function, on a log scale, at 50 budgets. This is the continuum ECDF ([EC-5](../developer/definitions/ecdf.md#ec-5) in
[ECDF, AUC and AOCC](../definitions/ecdf.md)): the mean over the runs of the fraction of infinitely many
log-spaced targets between those two values that the run has reached. A run that stopped keeps its last
value. It is `metrics.get_ecdf(..., continuous=True, stopped="carry_forward")`, in a column named `eaf`,
drawn against the evaluations on a log scale, the fraction from 0 to 1. It is not the target ECDF of `get_ecdf`'s defaults, nor that of the
`ecdf` figure kind, which count a finite set of targets and continue stopped runs with simulated
restarts. [`plot_ecdf` in the API reference](../reference/plots.md#iohinspector.plots.plot_ecdf).

```python
ax, ecdf = plot_ecdf(f1, by=["algorithm_name"])
```

![Line chart: the continuum ECDF, the fraction of (run, target) pairs reached from 0 to 1, against the function evaluations from 1 to 1000 on a log scale, for HillClimber (blue, solid, round markers) and RandomSearch (vermillion, dashed, square markers), each named at the right end of its line. RandomSearch is ahead up to about 15 evaluations; HillClimber is ahead after that and ends near 0.78, RandomSearch near 0.56.](../assets/examples/ecdf.png){ width="720" loading=lazy }

### plot_single_function_fixed_budget

Statistics of the best-so-far value of each group at each budget: the geometric mean by default, or
any column of `metrics.aggregate_convergence` given in `measures`, such as `"median"` or `"q50"`.
[`plot_single_function_fixed_budget` in the API reference](../reference/plots.md#iohinspector.plots.plot_single_function_fixed_budget).

```python
ax, summary = plot_single_function_fixed_budget(f1, measures=["geometric_mean"])
```

![Line chart: the best-so-far value, the geometric mean over the runs, against the function evaluations, both on log scales, for HillClimber (blue, solid, round markers) and RandomSearch (vermillion, dashed, square markers), each named at the right end of its line. HillClimber starts near 18 and RandomSearch near 11; HillClimber falls to about 0.0013 at 1000 evaluations, RandomSearch to about 0.03.](../assets/examples/fixed_budget.png){ width="720" loading=lazy }

### plot_single_function_fixed_target

The expected running time (ERT) of each group to reach each target, from the easiest target to the
hardest; `measures` takes any column of `metrics.aggregate_running_time`, such as `"par_10"` or
`"median"`.
[`plot_single_function_fixed_target` in the API reference](../reference/plots.md#iohinspector.plots.plot_single_function_fixed_target).

```python
ax, ert = plot_single_function_fixed_target(f1, measures=["ERT"])
```

![Line chart: the ERT in evaluations, on a log scale, against the target value from 100 down to 0.0001 on a log scale reversed so that better targets lie to the right. For targets above about 3 the two algorithms are close; for harder targets HillClimber (blue, solid) needs far fewer evaluations. RandomSearch (vermillion, dashed) reaches no target below about 0.005, where its line ends with its name; HillClimber reaches 0.0001 in about 15,000 evaluations.](../assets/examples/fixed_target.png){ width="720" loading=lazy }

### plot_eaf_single_objective

The empirical attainment function of a set of runs: for each budget and value, the fraction of runs
whose best-so-far value at that budget is that value or better. The definitions are in
[EAF](../definitions/eaf.md); `metrics.get_eaf` computes it per group.
[`plot_eaf_single_objective` in the API reference](../reference/plots.md#iohinspector.plots.plot_eaf_single_objective).

```python
hill = so.select(function_ids=[1], algorithms=["HillClimber"]).load(monotonic=True)
ax, eaf = plot_eaf_single_objective(hill)
```

![Heat map of the EAF of the HillClimber runs: the function evaluations from 1 to 1000 on a log x axis, the best-so-far value from about 3e-5 to 60 on a log y axis, and the colour the fraction of the runs that attained the value, in steps from light blue (few runs) to dark blue (all runs); white is attained by none. A black step line, the median run, falls from about 18 to about 0.003. The attained region steps down from about 5 at the first evaluation to about 6e-5 at 1000 evaluations.](../assets/examples/eaf_single_objective.png){ width="720" loading=lazy }

### plot_tournament_ranking

Elo ratings from a tournament between the groups: in each round every group plays every other on every
function, each with a value drawn at random from its rows on that function, and the better value wins.
The values are drawn from every row of the data, so give it one row per run, such as each run's final
value (the rows `is_final` of a monotonic load); with the whole trace, early values play too. The draws
take no seed, so the ratings change from call to call; more rounds (`nrounds`, 25 by default) make them
steadier. `metrics.get_tournament_ranking` is the newer version, seeded, with Glicko-2 and targets
([Glicko-2](../definitions/glicko2.md)).
[`plot_tournament_ranking` in the API reference](../reference/plots.md#iohinspector.plots.plot_tournament_ranking).

```python
finals = so.load(monotonic=True, include_meta_data=True).filter(pl.col("is_final"))
ax, ratings = plot_tournament_ranking(finals, nrounds=100)
```

![Dot plot of the Elo ratings from the final values of the runs on both functions, the best on top: HillClimber at about 1735 and RandomSearch at about 1265, each with a line for one rating deviation either side, about as wide as the dot. The tournament draws its games at random, so the numbers change from call to call.](../assets/examples/tournament_rankings.png){ width="560" loading=lazy }

## Search behaviour

### plot_attractor_network

The attractors of the runs, points where a run stayed for at least `beta` evaluations, as nodes, and
the moves from one attractor to the next as arrows. Each node is placed by a two-dimensional scaling of
its position (x axis) and its function value (y axis), and sized by how often the runs reached it. The positions are the columns
`x0`, `x1`, ... of the trace.
[`plot_attractor_network` in the API reference](../reference/plots.md#iohinspector.plots.plot_attractor_network).

```python
random = so.select(function_ids=[1], algorithms=["RandomSearch"]).load(monotonic=True)
ax, nodes, edges = plot_attractor_network(random, coord_vars=["x0", "x1"])
```

![Network of the attractors of the RandomSearch runs: 47 blue nodes of one size (each reached once), placed by a one-dimensional scaling of their position on the x axis, which has no units, and their function value on the y axis, from 0 to about 1.5, with grey arrows from each attractor to the next. Most lie below 0.25; a few lie above 1.](../assets/examples/attractor_network.png){ width="720" loading=lazy }

### plot_heatmap_single_run

The positions of one run over time: one row per variable, a column from each logged evaluation to the
next on a log scale of evaluations, and the
colour the variable's value scaled from its bounds (`var_mins`, `var_maxs`) to [0, 1].
[`plot_heatmap_single_run` in the API reference](../reference/plots.md#iohinspector.plots.plot_heatmap_single_run).

```python
run = so.select(function_ids=[1], algorithms=["RandomSearch"]).overview["run_id"][0]
one_run = so.select(run_ids=[run]).load(monotonic=True)
ax, positions = plot_heatmap_single_run(
    one_run, vars=["x0", "x1"], var_mins=[-5, -5], var_maxs=[5, 5]
)
```

![Heat map of one RandomSearch run: two rows, for the variables x0 and x1, and a column for each of its seven logged evaluations, at 1, 3, 4, 32, 179, 272 and 1000, each lasting until the next on a log x axis. The colour is the variable's value scaled from [-5, 5] to [0, 1], from light (0) to dark blue (1): x0 starts near 1 and x1 near 0.6, both stay between 0.3 and 0.7 from 4 to 272 evaluations, and both fall below 0.1 at 1000.](../assets/examples/heatmap_single_run.png){ width="720" loading=lazy }

## Multi-objective runs

The multi-objective examples compare NSGA2 and SMS-EMOA, five runs each, on ZDT1 (function 0) and
ZDT2 (function 1). The objectives are the columns `raw_y` and `F2`. The EAF and indicator examples
first scale the two objectives to [0, 1] with `add_normalized_objectives`, which adds them as the
columns `obj1` and `obj2`. It scales between the smallest and the largest value in the frame it is
given, so it is called once on all the runs of a function, to give the algorithms one scale.

### plot_paretofronts_2d

The nondominated points of each run, among all the points it evaluated, in the plane of two objectives,
a colour and a marker per group, with a thin step line through each run's front. Load the runs of one function with `monotonic=False`: `monotonic=True` would keep
only the rows where the first objective improved
([multi-objective data](multi-objective.md)).
[`plot_paretofronts_2d` in the API reference](../reference/plots.md#iohinspector.plots.plot_paretofronts_2d).

```python
zdt2 = mo.select(function_ids=[1]).load(monotonic=False, include_meta_data=True)
ax, front = plot_paretofronts_2d(zdt2, obj1_var="raw_y", obj2_var="F2")
```

![Scatter plot of the nondominated points of each of the five runs of NSGA2 (blue circles, 50 points) and SMS-EMOA (vermillion squares, 32 points) on ZDT2, with a thin step line through each run's front: objective 1 from 0 to 1 on the x axis and objective 2 from about 0.55 to 2.5 on the y axis. Both have points at objective 1 = 0 with objective 2 between 1.3 and 2.5; elsewhere the NSGA2 fronts reach lower, falling to about 0.55 at objective 1 = 1, while the SMS-EMOA fronts lie between objective 1 = 0.4 and 0.95 with objective 2 between 1.0 and 1.75.](../assets/examples/pareto_fronts.png){ width="720" loading=lazy }

### plot_eaf_pareto

The empirical attainment function in objective space: for each region, the fraction of runs whose
points dominate it.
[`plot_eaf_pareto` in the API reference](../reference/plots.md#iohinspector.plots.plot_eaf_pareto).

```python
zdt1 = mo.select(function_ids=[0]).load(monotonic=False, include_meta_data=True)
zdt1 = add_normalized_objectives(zdt1, obj_vars=["raw_y", "F2"])    # one scale for both
nsga2 = zdt1.filter(pl.col("algorithm_name") == "NSGA2")
sms_emoa = zdt1.filter(pl.col("algorithm_name") == "SMS-EMOA")
ax, attained = plot_eaf_pareto(nsga2, obj1_var="obj1", obj2_var="obj2")
```

![Heat map of the EAF of NSGA2 on ZDT1: objective 1 from 0 to 1 on the x axis, objective 2 from about 0.04 to 0.3 on the y axis, and the colour the fraction of the five runs that attained each region, in steps of 0.2 from light blue (one run) to dark blue (all five); white is attained by none. The attained region lies above a stepped front that falls from objective 2 near 0.27 at objective 1 = 0 to near 0.04 at objective 1 = 1, with a narrow band of partly attained regions below the part that all runs attained.](../assets/examples/eaf_pareto.png){ width="720" loading=lazy }

### plot_eaf_diffs

Where the EAFs of two sets of runs differ in objective space: positive where the first set attains a
region more often, negative where the second does.
[`plot_eaf_diffs` in the API reference](../reference/plots.md#iohinspector.plots.plot_eaf_diffs).

```python
ax, diffs = plot_eaf_diffs(nsga2, sms_emoa, obj1_var="obj1", obj2_var="obj2")
```

![Heat map of the EAF difference between NSGA2 and SMS-EMOA on ZDT1: objective 1 from 0 to 1 on the x axis, objective 2 from about 0.02 to 0.42 on the y axis, and the colour the number of NSGA2 runs that attain a region less the number of SMS-EMOA runs, on a scale centred on 0 from -5 (dark vermillion, second attains more) to 5 (dark blue, first attains more); white where both attain it equally often. The differences lie in a band along the fronts that falls from objective 2 near 0.3 at objective 1 = 0 to near 0.03 at objective 1 = 1: mostly vermillion, -1 to -3, in the middle of the band, where SMS-EMOA attains regions more often, and light blue, +1, in a few patches along its upper edge.](../assets/examples/eaf_diffs.png){ width="720" loading=lazy }

### plot_indicator_over_time

The value of a quality indicator, such as `IGDPlus` or `HyperVolume` from `iohinspector.indicators`,
of each run's points up to each budget, as the mean of each group with a band for the 95% confidence
interval of that mean (seaborn's bootstrap).
[`plot_indicator_over_time` in the API reference](../reference/plots.md#iohinspector.plots.plot_indicator_over_time).

```python
f1_mo = add_normalized_objectives(zdt2, obj_vars=["raw_y", "F2"])
igd = IGDPlus(reference_set=get_reference_set(f1_mo, ["obj1", "obj2"], 1000))
ax, igd_values = plot_indicator_over_time(
    f1_mo, ["obj1", "obj2"], igd, eval_min=10, eval_max=2000
)
```

![Line chart of the IGD+ value against the function evaluations from 10 to 2000 on a log scale, for NSGA2 (blue, solid, round markers) and SMS-EMOA (vermillion, dashed, square markers), each the mean over its runs with a light band for its 95% confidence interval, and named at the right end of its line. Both fall from about 0.65 to about 0.1 and overlap over the whole range.](../assets/examples/indicator_over_time.png){ width="720" loading=lazy }

### plot_robustrank_over_time

Robust rankings of the groups (the `robustranking` package) at a few budgets, on an indicator: per
budget a panel with each group's median value and its confidence interval. The data must hold one
function.
[`plot_robustrank_over_time` in the API reference](../reference/plots.md#iohinspector.plots.plot_robustrank_over_time).

```python
budgets = [10, 100, 1000, 2000]
axes, comparison, benchmark = plot_robustrank_over_time(
    f1_mo, obj_vars=["obj1", "obj2"], evals=budgets, indicator=igd
)
```

![Four panels, one for each budget of 10, 100, 1000 and 2000 evaluations, each with a row for NSGA2 and one for SMS-EMOA: the median IGD+ value as a black dot and its 95% confidence interval as a blue line. The values fall from about 0.65 at 10 evaluations to about 0.08 for NSGA2 and 0.09 for SMS-EMOA at 2000, and the intervals of the two algorithms overlap in every panel.](../assets/examples/robustrank_over_time.png){ width="720" loading=lazy }

### plot_robustrank_changes

The rank of each group at each of the budgets, with a line from each budget to the next, so that a
change of order shows as a crossing.
[`plot_robustrank_changes` in the API reference](../reference/plots.md#iohinspector.plots.plot_robustrank_changes).

```python
ax, changes = plot_robustrank_changes(
    f1_mo, obj_vars=["obj1", "obj2"], evals=budgets, indicator=igd
)
```

![The ranks of NSGA2 and SMS-EMOA at 10, 100, 1000 and 2000 evaluations, rank 1 on top, with a line joining each algorithm's ranks and its name at both ends. NSGA2 is first and SMS-EMOA second at every budget, so the lines do not cross; a grey bar at every budget marks the two as not significantly different.](../assets/examples/robustrank_changes.png){ width="720" loading=lazy }

## Plots and figures

The plot functions keep their arguments and return values from version 0.0.x, and since 0.4.0 they draw
in the house style above. For figures in a paper, and for what the
website draws, use [`iohinspector.figures`](figures.md): the same views as figure kinds of a
`FigureSpec`, with venue presets, colour-blind safe palettes and stable element ids. The figures draw
from the metrics' own results (the ECDF figure draws `get_ecdf`'s frame), so a figure and a
`metrics` call agree to the digit; the older plots do not all do that, and some use their own
defaults. The tutorials use the plots on the example data:
[single-objective](../tutorials/single-objective.md) and [multi-objective](../tutorials/multi-objective.md).
