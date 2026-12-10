# Statistics and rankings

The comparisons of the Workbench, the analysis view of the
[IOHanalyzer website](https://coaxium.liacs.nl): which algorithm is better, on how many problems, by
how much, and how sure we are. Each is defined, with numbered decisions, in
[Workbench statistics](../definitions/statistics.md) ([ST-1](../developer/definitions/statistics.md#st-1) to [ST-15](../developer/definitions/statistics.md#st-15)) and the pages it links. The
examples use the data of the [quickstart](../getting-started/quickstart.md).

```python
import itertools

import numpy as np
import polars as pl

from iohinspector import DataManager, metrics, targets

manager = DataManager()
manager.add_folder("SO_Data")
runs = manager.load(monotonic=True, include_meta_data=True)
```

## One value per run

Most comparisons start from a sample with one value per run, and per budget or target. The AOCC
sample is the usual one: each run's AOCC up to each budget of a grid.

```python
sample = metrics.get_aocc_sample(runs, budgets=[10, 100, 1000])
print(sample.head(3))
```

The mean of the sample over a run set is `get_ecdf_auc(continuous=True, stopped="carry_forward")`.
With `stopped="restart"` (and `seed`, 0 by default) a run that stopped before a budget is continued by its own
seeded chain of simulated restarts ([ST-9](../developer/definitions/statistics.md#st-9)), the same in every process and for every grid.
`get_runtime_sample` and `get_value_sample` give runtimes and values in the same shape.

## Blocks

A **block** is one problem the groups are compared on: by default a (function, dimension) pair, and
only the blocks every group has are used.

```python
print(metrics.get_blocks(sample, value="aocc", view=["budget"]).head(4))
```

`get_blocks` gives each group's mean value per block. `view` columns, such as the budget, make
a separate comparison of each of their values.

* `get_block_tests(sample, value, ...)`: the share of blocks on which a group is significantly better
  than another (one-sided KS test, Holm-corrected per block); `alpha` is 0.01.
* `get_block_win_fractions(sample, value, ...)`: the share of blocks on which one group beats another,
  ties counting half.

```python
tests = metrics.get_block_tests(sample, value="aocc", view=["budget"], higher_is_better=True)
wins = metrics.get_block_win_fractions(sample, value="aocc", view=["budget"], higher_is_better=True)
print(tests.head(2), wins.head(2))
```

`higher_is_better=True` is for values such as the AOCC.

## Rankings over blocks

`get_block_ratings(sample, value, by, blocks, seed=...)` plays the Glicko-2 (or, with
`method="elo"`, Elo) tournament on one value per run, on the blocks every group has: one game per
round, block and pair of groups, between one random run of each ([ST-12](../developer/definitions/statistics.md#st-12), [ST-13](../developer/definitions/statistics.md#st-13)). Each `view`, such as each
budget, is a tournament of its own from the same seed, so the same runs meet at every budget.
`get_tournament_ranking(blocks=...)` plays per block and target on raw runs.

```python
ratings = metrics.get_block_ratings(
    sample, value="aocc", view=["budget"], seed=1, higher_is_better=True
)
print(ratings.select("budget", "algorithm_name", "rating", "deviation").head(4))
```

## Ranks over the budget

`get_ranks_over_budget(sample, value, method=...)` gives each group's score and rank at every
budget of a grid, by Glicko-2, Elo, the mean DSC rank or the mean Friedman rank of the block
values, with the share of its runs that stopped before the budget ([ST-14](../developer/definitions/statistics.md#st-14), [ST-15](../developer/definitions/statistics.md#st-15)). It is the view
of who is best *when*: a method that is best early is rarely best late.

```python
ranks = metrics.get_ranks_over_budget(
    sample, value="aocc", method="glicko2", seed=1, higher_is_better=True
)
print(ranks.select("budget", "algorithm_name", "score", "rank", "stopped").head(4))
```

## Deep Statistical Comparison

DSC ranks algorithms per problem by comparing whole distributions instead of means, then tests the
ranks. It is computed locally and reproduces the published DSCTool example ([DSC](../definitions/dsc.md)).
The four steps are `get_dsc_sample`, `get_dsc_ranking`, `get_dsc_omnibus` and `get_dsc_posthoc`:

```python
dsc_sample = metrics.get_dsc_sample(runs)             # one value per run and problem; failed runs as PAR-10
ranking = metrics.get_dsc_ranking(dsc_sample, seed=1)
omnibus = metrics.get_dsc_omnibus(ranking)            # Friedman, or Wilcoxon for two algorithms
posthoc = metrics.get_dsc_posthoc(omnibus, control="best")   # against the algorithm with the lowest mean rank
print(omnibus.method, omnibus.p_value)
```

`get_dsc_ranking(higher_is_better=True)` is for values such as the AOCC, and
`get_rank_table(within=...)` ranks within any columns, such as blocks and budgets.

## Pairwise comparisons on runs

`ks_test`, `get_ks_tests` (every ordered pair of groups on a runtime or value sample, Holm-corrected
per view; `holm` and `hochberg` adjust any p-values) and `get_win_fractions` (the share of targets on which one group beats another by a
chosen measure, `metrics.MEASURES`) work on raw runs, as IOHanalyzer's heat map and dominance graph do
([comparisons](../definitions/comparisons.md)). `get_tournament_ranking` rates the groups from seeded
random games on every function, dimension and target ([Glicko-2](../definitions/glicko2.md)).

## Sensitivity to parameters

`get_sensitivity(configurations, value, parameters)` is the share of the variance of `value` that each
configuration parameter's main effect explains, on a balanced full grid of configurations. On any other
grid it warns that the main effects are confounded ([ST-10](../developer/definitions/statistics.md#st-10)); with `incomplete="forest"` it decomposes the full
grid with the missing cells predicted by a seeded random forest. `fallback` names a column, such as PAR-k,
whose log10 replaces a value that is not finite ([ST-11](../developer/definitions/statistics.md#st-11)).

```python
rng = np.random.default_rng(1)
rows = [
    {"sigma": s, "mu": m, "value": float(np.log10(s) * 2 + m * 0.1 + rng.normal(0, 0.1))}
    for s, m in itertools.product([0.1, 0.3, 1.0], [4, 8, 16])
    for _ in range(5)
]
print(metrics.get_sensitivity(pl.DataFrame(rows), value="value", parameters=["sigma", "mu"]))
```

## The same on the website

The Workbench shows these views: the ranks over budget, the block rankings and tests, the ERT table over
pairs, the ECDF with its band, and the sensitivity of a configuration space. The
figure kinds that draw them are in [publication figures](figures.md).
