# Fixed-budget summaries and overview tables

Implemented in: [`iohinspector.metrics.aggregate_convergence`](../reference/metrics.md#iohinspector.metrics.aggregate_convergence) and [`get_overview`](../reference/metrics.md#iohinspector.metrics.get_overview).
Sources: [IOHanalyzer], [cocopp], [iohinspector]; see [references](references.md).

The fixed-budget view asks which function value a run set has reached after b
evaluations [Doerr2018, Wang2022]. It uses the value at a budget V_i(b) from
[alignment](alignment.md).

## Notation

- Run set S with n runs, budgets B_i, first logged evaluation e_i1.
- At budget b: the **defined** runs D(b) = { i : b ≥ e_i1 }, with
  n_def(b) = |D(b)|; the **active** runs A(b) = { i : B_i ≥ b }, with
  n_active(b) = |A(b)|. Runs in D(b) but not in A(b) contribute their final
  value carried forward ([AL-4](../developer/definitions/alignment.md#al-4)).
- The values summarised at b are { V_i(b) : i ∈ D(b) }.

## Definitions

### Fixed-budget summary at budget b

Over the defined runs:

- `mean`, `median` (conventional sample median), `sd` (denominator
  n_def − 1; null when n_def < 2);
- quantiles, Hyndman–Fan **type 7** [Hyndman1996] (linear interpolation
  between order statistics, the R and numpy default), at 2, 5, 10, 25, 50, 75,
  90, 95 and 98 %;
- `best` and `worst` (min and max when minimising, the other way round when
  maximising);
- optional `geometric_mean` = exp(mean(log V)), defined only when every value
  is > 0; otherwise null;
- the counts `n_runs` = n, `n_defined` = n_def(b) and `n_active` = n_active(b).

Function values are continuous, so an interpolating quantile is appropriate;
runtimes are integers and use type 3 instead (see [runtime](runtime.md)).
Together these answer which quantile type to use for runtimes and for
function values.

### Stopped runs: carry forward or simulated restarts

A run **stopped** at b when B_i < b (B_i is `evals_used` from the run
metadata; alignment flags such rows `stopped`, [AL-9](../developer/definitions/alignment.md#al-9)). A run with B_i ≥ b that
has not improved since an earlier evaluation did not stop: its value at b is
its best-so-far, and it counts in n_active. For stopped runs the summary has two options,
`stopped = "carry_forward"` (default) or `"restart"`:

- **carry forward**: V_i(b) is the run's final best value (as [AL-4](../developer/definitions/alignment.md#al-4));
- **simulated restarts**, after the fixed-target restarts of [Hansen2010]: run
  i is continued by restarts. Each restart draws a run j uniformly with
  replacement from the same run set (seeded) and appends its trace after B_i
  evaluations; V_i(b) is the best value over the original run and every
  restart segment up to evaluation b, the last segment being cut at b. Runs
  with B_i ≥ b are left as they are, and so is a run whose final value is the
  best of its run set; a chain stops drawing once it has drawn such a run,
  since no later restart can improve its value. The seed is 0 by default, so
  the summary is reproducible. The number of restarted runs is reported next
  to `n_active`. The ECDFs use the same restarts but compute their expected
  value instead of drawing them ([EC-7](../developer/definitions/ecdf.md#ec-7) in [ecdf](ecdf.md)).

### Overview table per run set

Each run's **final value** is its best-so-far value at B_i (`best_y` in
`runs.parquet`).

| Column | Definition |
|---|---|
| `n_runs` | n |
| `budget` | max_i B_i |
| `best_reached` | best final value |
| `worst_reached` | worst final value |
| `mean_reached`, `median_reached` | mean and median of the final values |
| `n_best` | number of runs whose final value equals `best_reached` exactly (IOHanalyzer `succ`; not target-based) |
| `worst_recorded` | worst first logged value over all runs (the worst value of the best-so-far traces) |
| `min_runtime`, `max_runtime` | smallest first logged evaluation and largest evaluation at which any run improved (the min and max finite entries of IOHanalyzer's RT matrix) |

Developer reference: [Fixed budget](../developer/definitions/fixed-budget.md), with the
decisions [FB-1](../developer/definitions/fixed-budget.md#fb-1) to [FB-6](../developer/definitions/fixed-budget.md#fb-6), the comparison with IOHanalyzer, cocopp and iohinspector 0.0.8, and
the test tolerance.
