# ECDF, AUC and AOCC: developer reference

This page is the developer part of [ECDF, AUC and AOCC](../../definitions/ecdf.md): the decisions EC-1 to
EC-11, how IOHanalyzer, cocopp and iohinspector 0.0.8 compute the ECDF, a worked example of
why two tools gave 0.67 and 0.90, the differences, the questions answered, the
implementation (ECDF, AUC and ranks, the fixed-budget ECDF, simulated and sampled restarts,
the bootstrap band) and the test tolerance. Where the text below says "above", it means the
definitions on that page.

Status: **decided**. Reviewed by Diederick Vermetten (2026-11-06, IOHinspector#16).

## How IOHanalyzer implements it

- `generate_data.ECDF` (`R/DataSetList.R` 1334–1431), fixed-target branch:
  the x grid is 50 points of `seq_RT` over all logged evaluation counts
  (1357). At each x, each run's value from `get_FV_sample` (1401) is compared
  **strictly** with the pair's targets: `mean(temp < targets_)` (1409;
  `>` when maximising, 1405). This is averaged over runs per DataSet (1411)
  and then over all DataSets with the same ID (1430): equal weight per
  DataSet, so per pair when each pair is one DataSet.
- Default targets: `get_ECDF_targets(dsList, "log-linear", 10)`
  (`R/DataSetList.R` 1083–1112), called by the Shiny page
  (`inst/shiny-server/server/RT_ECDF.R:83`).
- Fixed-budget branch (`which = 'by_FV'`, 1414–1424): the x grid is 50
  points of `seq_FV` over every function value of the selection, all pairs
  together (1378–1385), and the same budget vector for every DataSet. Per run,
  `get_RT_sample` gives the hitting time of each x (NA becomes `Inf`), which
  is compared **strictly** with the budgets: `mean(temp < targets_)` (1419).
  Averaged as above. Under minimisation the grid runs from the largest value
  down to the smallest.
- `generate_data.AUC` (`R/DataSetList.R` 1454–1515): trapezoid rule between
  consecutive grid points (1492), cumulative sum divided by the current x,
  **not** by x − x_min (1494). A curve that ends before the largest x is
  extended with its last value (1480–1491). On the fixed-budget ECDF the
  same rule runs over the value grid in its own order, so under minimisation
  every step x − x_pre is negative: the "AUC" is negative, and −∞ when the
  grid ends at the value 0. The Shiny page passes 10 budgets
  (`inst/shiny-server/server/FCE_ECDF.R:101`).
- No band. `generate_data.ECDF` computes, per DataSet and x, the standard
  deviation over the runs of each run's fraction of targets reached, and
  `mean ± sd` as `upper` and `lower` (`R/DataSetList.R` 1410–1428), but keeps
  only the mean when it averages the DataSets (1430), and the ECDF plots draw
  none. The `show.CI` ribbons of the ERT and fixed-budget curves are mean ± sd
  (`R/plotDataSetList.R` 75, 627–640; `R/DataSetList.R:1217`), not bootstrap
  intervals.
- `ECDF.DataSet`/`AUC.ECDF` (`R/stats.R` 387–402 and 502–515) are an older
  API that integrates R's `ecdf` with `integrate`; the Shiny app uses
  `generate_data.AUC`.
- An EAF-based ECDF exists too (`generate_data.ECDF_From_EAF`,
  `R/DataSetList.R` 2102–2163), on 11 attainment levels by default; see
  [eaf](../../definitions/eaf.md).
- `generate_data.Aggr` (`R/DataSetList.R` 1668–1719): rank by ERT
  (`get_RT_summary`) or by mean (`get_FV_summary`) per (DIM, funcId) with
  `frank(..., na.last = TRUE)` (1717), average ties. Its default targets
  come from `get_target_dt` with the inverted `which` (1679, see
  [targets](../../definitions/targets.md)).

## How cocopp implements it

`compall/pprldmany.py` (cocopp report, section 4, line numbers spot-checked):
per dimension (dimensions are never pooled), per (function, target,
algorithm). With uniform instances (bbob) each (function, target) pair gets a
fixed number of **simulated restarts** of runtimes (`toolsstats.drawSP`,
`cocopp/compall/pprldmany.py:817`), so unsuccessful runs are turned into
longer, restarted runtimes instead of counting as "not reached". Each
(function, target) pair has equal weight. The x axis is evaluations divided by
the dimension. The "x" markers show a budget estimate per function, not a
data point. Simulated restarts are not part of IOHanalyzer's ECDF.

`drawSP` draws the first run of each sample from a permutation of the runs
(derandomised) and each restart uniformly at random. A sample is the sum of
the drawn unsuccessful runs' `maxevals` and the successful run's runtime; a
target that no run reaches is never reached. The sample size per (function,
target) is n · max(2, ⌊(100 + 1000 / (1 + h)) / n⌋) for the largest run count
n, and at least 30 + ⌊970 / (1 + 10h)⌋, with h = `in_a_hurry` (1000 by
default, so 100 samples for n = 5; 1100 with h = 0; `pprldmany.py:765–777`).
cocopp has no fixed-budget ECDF, and no band on its ECDFs: its bootstrap is
the simulated restarts themselves ([Hansen2016pa], section 3.2.1).

## How iohinspector 0.0.8 implements it

- `get_data_ecdf` (`metrics/ecdf.py` 9–88) is **not** a target-based ECDF. It
  aligns best-so-far values on 50 log-spaced integer budgets (46–71), maps
  each value through `transform_fval` (72–80): log10, min-max normalised,
  clipped and reversed for minimisation (`metrics/utils.py` 102–115), and
  averages per algorithm (81–84). That is mean_i q_i(b), the
  continuum-target ECDF, except that:
  - the bounds default to the min and max **of the aligned data**
    (`metrics/utils.py` 97–100), so they depend on the budget grid and on
    every function in the frame;
  - all functions in the frame share one pair of bounds, and runs, not pairs,
    have equal weight;
  - when the aligned values are all equal the bounds coincide and every value
    is null (0/0).
- `get_aocc` (`metrics/aocc.py` 8–84): per run, area under the given column
  over [0, eval_max] with a step rule, divided by eval_max (19–42); the
  column is used as given, so on data loaded without `monotonic=True` it is
  the raw, not the best-so-far, value.
- No multi-function rank table; ranking is covered in [glicko2](../../definitions/glicko2.md).

## Worked example: why 0.67 and 0.90 differ

An earlier comparison of iohinspector 0.0.8 with IOHanalyzer found ECDF
values of 0.67 and 0.90 on the same data, but recorded only the two numbers,
not the input that produced them, so this section re-derives the gap from the
definitions. Both tools' own code was run: IOHanalyzer's R functions sourced
from its source tree (R 4.3.3, `align.cc` compiled with Rcpp, the package
itself not installed), and iohinspector 0.0.8 from source under polars
1.44.2.

**Data.** One algorithm, one function, minimisation, three runs, each logged
in IOHexperimenter format with evaluations 1, 10 and 100 and budget 100:

| Run | f at 1 | f at 10 | f at 100 |
|---|---|---|---|
| 1 | 1e4 | 1e0 | 1e0 |
| 2 | 1e4 | 1e-2 | 1e-2 |
| 3 | 1e4 | 1e-4 | 1e-4 |

**IOHanalyzer.** `get_ECDF_targets` gives 10 targets, log-spaced from 1e-4
to 1e4 (the end target came back as exactly 1e-4). At the final budget the
runs reach 5, 7 and 9 of them under the strict comparison, so the ECDF is
(0.5 + 0.7 + 0.9)/3 = **0.70**. Run 3 reaches the best observed value, but not
the target equal to it.

**Inclusive hit rule (AL-1).** The same targets with ≤ give 0.5, 0.7 and 1.0,
so **0.733**.

**iohinspector.** `get_data_ecdf` on the data loaded with `monotonic=False`
gives q = 0.5, 0.75 and 1.0, so **0.75**: the continuum of targets instead of
10. With `eval_values=[100]` the bounds shrink to the final values
(1e-4..1e0) and the same data gives **0.50**. Loaded with `monotonic=True`
(as in the README), the final rows are deleted, the largest evaluation becomes
10, the truncated grid ends at 9, and every value is **null**.

**Real fixture.** The same comparison at the final budget on the committed
`tests/test_data` (IOHexperimenter 0.3.18 JSON, dimension 2, 5 runs per set):

| Selection | IOHanalyzer | iohinspector |
|---|---|---|
| f1, algorithms A (two files) and B (README example) | A 0.68, B 0.60 | A 0.718, B 0.619 |
| f1, A and B | A 0.62, B 0.60 | A 0.657, B 0.619 |
| f2, A and B | A 0.64, B 0.76 | A 0.652, B 0.821 (`monotonic=True`) / 0.826 (`False`) |
| f1 and f2 together | A 0.63, B 0.68 | A 0.641, B 0.687 / 0.688 |

The two `monotonic` values for f2 differ because with `monotonic=True` the
data ends at evaluation 87, the truncated grid ends at 86, and one run of B
improves at 87.

**Conclusion.** The gap comes from definitions, plus defects that make
iohinspector's value unstable:

1. *Definition:* 10 discrete targets per pair (IOHanalyzer) against a
   continuum of targets between normalisation bounds (iohinspector). With the
   same bounds these converge as the number of targets grows.
2. *Definition, and an IOHanalyzer artefact:* the strict comparison. With
   default targets the best observed value is itself a target, so no run ever
   reaches it, and the ECDF of a run set in which every run ends at the best
   value is exactly 0.90, never 1.0. A reported 0.90 is consistent with this.
3. *iohinspector defect:* bounds taken from the aligned data, shared across
   functions, so the value depends on the budget grid and on which other
   functions are loaded (0.75 against 0.50 above).
4. *iohinspector defects:* the loader drops the final rows and the integer
   grid truncates its last budget, so the curve can end before the last
   improvement or be null.
5. *Weighting:* IOHanalyzer weights pairs equally, iohinspector weights runs
   equally across all functions in the frame.

A golden test encodes the three-run example: 0.70 for the IOHanalyzer
definition, 0.733 for the agreed target ECDF (EC-1) and 0.75 for the
continuum ECDF with bounds 1e-4 and 1e4 (EC-5).

## Differences

| Item | IOHanalyzer | cocopp | iohinspector 0.0.8 | Decided |
|---|---|---|---|---|
| ECDF kind | 10 targets per pair | 51 targets, simulated restarts | continuum of targets | targets (EC-1); continuum kept as AOCC/EAF view |
| Hit rule | strict | ≤ | ≤ | ≤ |
| Weighting | per DataSet | per (function, target), per dimension | per run, all functions | per pair, then target and run |
| Evaluation | 50 grid points | at its sample points | 50 truncated integer budgets | exact step function |
| AUC | trapezoid, divided by x | – | – | exact, divided by b_hi − b_lo |
| AOCC bounds | – | – | from aligned data | fixed per pair |
| Ranks | `frank`, average ties, NA last | – | – | same |
| Stopped runs | carried forward | simulated restarts, sampled (`drawSP`) | carried forward | simulated restarts by default, sampled as `drawSP` (EC-7); exact on request |
| Fixed-budget ECDF | strict T < b, 50-point value grid; stopped runs carried forward | – (runtime ECDF with restarts) | – | inclusive, exact (EC-9); simulated restarts by default (EC-7) |
| Fixed-budget AUC | trapezoid over the value grid in its order, divided by x | – | – | exact, divided by v_hi − v_lo (EC-10) |
| Band | none (sd computed, then dropped) | none | – | pointwise percentile bootstrap over runs within run sets, seeded, restarts from the resample (EC-11) |

## Decisions

- **EC-1.**{ #ec-1 } The ECDF is target-based, inclusive in f and in budget, with
  targets per pair from TG-1 (default 10 log-linear). The strict comparison is
  not ported.
- **EC-2.**{ #ec-2 } Aggregation weights each (function, dimension) pair equally, then
  each target and each run within the pair. When the compared algorithms do not
  all have the same pairs, only the common pairs are used and a clear warning
  says which pairs were dropped. A parameter (`pairs = "all"`) averages over
  each algorithm's own pairs; it still raises the warning. This answers
  whether an aggregated ECDF weights each pair or each target equally.
  Decided in review (Diederick Vermetten, 2026-11-06).
- **EC-3.**{ #ec-3 } The ECDF is computed exactly at the hitting times; display grids
  only sample it.
- **EC-4.**{ #ec-4 } The AUC is the exact normalised integral over [b_lo, b_hi] on the
  chosen axis. IOHanalyzer's trapezoid and divisor are reproduced only in the
  golden test that names EC-4.
- **EC-5.**{ #ec-5 } AOCC uses best-so-far values and bounds fixed per pair before
  alignment (for BBOB data 10² and 10⁻⁸ on Δf by default, as in EA-3 of
  [eaf](../../definitions/eaf.md), otherwise the observed range per pair; TG-8 says how the
  suite is recognised); it equals the AUC of the continuum ECDF, and a test checks the
  equivalence numerically.
- **EC-6.**{ #ec-6 } The current `get_data_ecdf` stays available under a clear name
  (for example `ecdf_continuous`), with EC-5's fixed bounds.
- **EC-7.**{ #ec-7 } Every ECDF continues a run that stopped without reaching a
  target by simulated restarts by default (`stopped = "restart"`), with COCO's
  procedure ("Simulated restarts" above): the target ECDF and its AUC, the
  continuum ECDF and the AOCC, the ECDFs of the portfolio game (SH-1,
  [portfolio](../../definitions/portfolio.md)), and the fixed-budget ECDF and its AUC. The
  restarts are sampled (1000 draws per run set and F, a fixed seed), so every
  call gives the same result; `stopped = "restart_exact"` computes their
  expected value E_t exactly, at a cost that grows with the horizon. Sampling
  is the default since 2026-11-23 (the maintainers' decision), after the
  exact computation was measured at 167 s for the 20-D COCO set up to 10⁷·D.
  A run that reached a target is not restarted for it. `stopped =
  "carry_forward"` gives the ECDF without restarts. The default differs from
  IOHanalyzer, which carries forward, and from FB-6's default for the
  fixed-budget summary: carrying forward assumes that a run that stopped
  would not have improved, while an algorithm that stops early can usually be
  restarted, as the ERT and cocopp assume. The fixed-budget summary simulates
  its restarts (FB-6), since its statistics need one value per run. With
  restarts, every ECDF result reports `n_restarted` per group: the runs of
  the group that stopped before the largest budget of their pair (the
  horizon of the target ECDF, the largest budget of the fixed-budget ECDF);
  the maintainers, 2026-11-20. The EAF keeps carrying forward by default and
  restarts on request (EA-6, [eaf](../../definitions/eaf.md)), so the defaults of the AOCC and
  of the EAF differ. The deprecated `get_aocc` and `get_data_ecdf` keep no
  restarts (the maintainers, 2026-11-20). Decided in the reviews of
  IOHinspector#42 (fixed-budget ECDF) and #48 (the target ECDFs, Q-EC-4, and
  computing rather than simulating), Diederick Vermetten, 2026-11-19.
- **EC-8.**{ #ec-8 } Rank tables rank per pair with average ties and missing values
  last.
- **EC-9.**{ #ec-9 } The fixed-budget ECDF counts (run, budget) pairs with
  V_i(b) ≤ v (≥ when maximising), inclusive in f and in budget as EC-1, with
  budgets per pair (default 10, log-spaced, TG-5), exact at its steps (EC-3)
  and averaged over pairs as EC-2. IOHanalyzer's strict T < b is not ported;
  for integer evaluations it is T ≤ b − 1, which the golden tests use.
  Stopped runs are restarted (EC-7). Decided by the maintainers on 2026-11-12
  (Q-EC-3).
- **EC-10.**{ #ec-10 } The fixed-budget AUC is the exact normalised integral over
  [v_lo, v_hi] on a linear or log10 value axis, with the defaults above.
  IOHanalyzer's trapezoid over its value grid is reproduced only in the golden
  test that names EC-10.
- **EC-11.**{ #ec-11 } The ECDF's band is the pointwise percentile bootstrap interval
  over the runs: each run set (group and pair) resampled with replacement to
  its size, independently; targets, pairs and weights fixed; each replicate
  computed as the estimate, with restarts drawn from the resample and sampled
  as EC-7; the (1 − level)/2 and (1 + level)/2 quantiles (type 7) of
  `n_bootstrap` replicates at each budget. Defaults: 1000 replicates, level
  0.9, seed 0; a generator per run set seeded with the seed and the run set's
  group and pair, runs in the order of final value and run id. Decided by
  the maintainers on 2026-12-09 (Q-EC-5).

## Questions decided by the maintainers

- **Q-EC-5. The ECDF's bootstrap band (EC-11).**{ #q-ec-5 } Choices made, with the
  alternatives:
  - *What is resampled.* Runs within each run set (EC-11), so the band shows
    the uncertainty from the runs, for the pairs and targets shown.
    Alternative: also resample the pairs (a two-level bootstrap), for the
    uncertainty over a population of problems; the benchmark's pairs are
    chosen, not sampled, so EC-11 keeps them fixed.
  - *Restarts.* Plug-in (EC-11): a replicate's failed runs restart from the
    resample, so a replicate is the ECDF of the resampled runs, at about
    `n_bootstrap` times the restarts' cost. The cheaper alternative keeps the
    original run set as the pool of restarts and resamples only the first
    runs; it is linear in the weights, but it leaves out the variation of the
    restart pool (the share of failed runs and their budgets), which decides
    the curve beyond the first restart.
  - *Interval.* Pointwise percentile (EC-11). Alternatives: a simultaneous
    band from the bootstrap distribution of the largest deviation over x,
    wider; BCa or studentised intervals [Efron1994, Davison1997], which
    correct the percentile interval's bias and skew at more cost; or, for one
    target on one pair, a binomial interval for the success probability.
  - *Level.* 0.9, as the design draws the band; 0.95 is the other common
    choice.
  Recommendation: as EC-11. **Decided** (maintainers, 2026-12-09): the recommendation.

## Questions answered by the maintainers

- Q-EC-1 (which data gave 0.67 and 0.90): unknown; the maintainers do not
  know the source (2026-12-09). Not pursued: EC-1 rests on its definition and
  on the golden test cases.
- Q-EC-3 (fixed-budget ECDF): needed, with its AUC, inclusive as EC-1. See
  EC-9 and EC-10 (maintainers, 2026-11-12).

## Questions answered in review

- Q-EC-2 (algorithms with different pairs): use only the common pairs, with a
  clear warning, and a parameter that averages everything but still warns. See
  EC-2.
- Q-EC-4 (simulated restarts in the target ECDF): yes, in every target-based
  ECDF, matching COCO's procedure, with the same option and default as the
  fixed-budget ECDF; a run that reached a target needs no restart for it, and
  the ECDF calculation is adapted directly where that gives the same result
  instead of simulating restarts (Diederick Vermetten, review of
  IOHinspector#48, 2026-11-19). See
  EC-7.

EC-5's bounds follow the EAF answer (Q-EA-1);
that is a consequence of AOCC and the continuum ECDF being equal, not a
separate review answer.

## Implementation: ECDF, AUC and ranks

`iohinspector.metrics`, in `metrics/ecdf.py`:

- `get_ecdf(data, targets, by)`: the target ECDF (EC-1), exact at its steps or
  sampled at `x_values` (EC-3), averaged over pairs as in EC-2
  (`pairs = "common" | "all"`), optionally over evaluations / dimension.
  `continuous=True` is the continuum ECDF (EC-6) with the bounds of EC-5 taken
  from the targets: each pair's smallest and largest target. The default
  targets give the observed range per pair; `get_ecdf_targets(data, "bbob")`
  gives the BBOB bounds 1e-8 and 1e2.
- `get_ecdf_auc(...)`: the AUC of EC-4; with `continuous=True` it is the AOCC
  of EC-5. Both integrate one step function exactly, so the equivalence holds
  by construction; a test checks that the AUC over m log-spaced targets is
  within 1/m of the AOCC.
- `get_rank_table(summary, value)`: the ranks of EC-8 for any per-pair
  summary, such as ERT at `get_target_dt`'s targets.
- `get_data_ecdf` and `get_aocc` are deprecated in 0.2.0 (maintainers, 2026-11-12). They
  keep their signatures and 0.0.8 columns and call `get_ecdf(continuous=True)`
  and `get_ecdf_auc(continuous=True)`, so they follow EC-2 and EC-5 (EC-6):
  `get_data_ecdf` has bounds per pair, `get_aocc` integrates its quality column
  over [1, eval_max] with the best-so-far value and 0 before a run's first row.

The golden tests reproduce IOHanalyzer's ECDF and AUC exactly by moving each
target to the next float (`f < t` is `f ≤ nextafter(t, −∞)`), and the worked
example above gives 0.70, 0.733 and 0.75.

## Test tolerance

ECDF values are ratios of counts and must match exactly (as rationals; float
comparison to 1e-12). A band's replicates must equal the ECDF of the
resampled runs to 1e-12, and its quantiles numpy's type 7 quantiles of
those. AUC and AOCC must agree to a relative error of 1e-12.
Comparisons with IOHanalyzer's sampled ECDF and trapezoid AUC are made on
IOHanalyzer's 50-point grid. With simulated restarts the comparison with
cocopp's sampled ECDF is statistical, within 5 of cocopp's standard errors
(see [Implementation: simulated restarts](#implementation-simulated-restarts)).

## Implementation: fixed-budget ECDF

In `metrics/ecdf.py`, next to `get_ecdf`:

- `get_fixed_budget_ecdf(data, budgets, by)`: EC-9, exact at its steps or
  sampled at `x_values`, with the options of `get_ecdf` that apply
  (`maximization`, `pairs`, `fval_var`, `eval_var`). Budgets per pair come from
  `targets.get_ecdf_budgets` by default.
- `get_fixed_budget_ecdf_auc(...)`: EC-10 over [`f_lo`, `f_hi`], on log10 v
  with `scale_f_log` (default) or linear.

Default targets follow TG-8: `get_ecdf_targets` gives a BBOB or SBOX pair the
registry's bounds 1e-8 and 1e2 (from the data's `suite` column), so the
default target ECDF, the continuum ECDF and the AOCC use them. Its `lower` and
`upper` arguments set the bounds of every pair instead.

The golden tests compare with IOHanalyzer's `ECDF_by_FV` exactly, with each
budget b replaced by b − 1, and reproduce `AUC_by_FV` from the same values.

## Implementation: simulated restarts

`metrics/restarts.py` holds the one computation of EC-7 (E_t), used by
every ECDF: `get_ecdf` and `get_ecdf_auc` (targets and continuum, so the
AOCC), `get_portfolio_ecdf` and `get_shapley_values`, and
`get_fixed_budget_ecdf` and `get_fixed_budget_ecdf_auc`. They all take
`stopped = "restart"` (default) or `"carry_forward"`; none takes a seed. With
restarts, the results of `get_ecdf`, `get_ecdf_auc` and the fixed-budget
functions have `n_restarted`, the runs of the group that stopped before the
largest budget of their pair: the horizon (in evaluations) for the target
ECDF, the pair's largest budget for the fixed-budget ECDF. The deprecated
`get_data_ecdf` and `get_aocc` pass `"carry_forward"`. The discretised EAF
uses the same computation on request (EA-6). The golden tests against
IOHanalyzer use `"carry_forward"`.

`aggregate_convergence(stopped="restart")` (FB-6) keeps its simulated chains,
seeded with 0 by default. A run whose final value is the best of its run set
is not restarted, and a chain stops drawing once it has drawn such a run: no
later restart can improve its value.

The fixed-budget ECDF is computed from pieces of the runs' traces: each row
at which a run improves gives the levels it reaches at its evaluation T, cut
at the final levels of its run set, so that F is fixed on a piece. On the
values of a piece the run adds (1/m) Σ_k E(b_k − T), the renewal function
of F at b_k − T, which is the number of budgets b_k ≥ T without restarts. One
path serves both options; the golden tests against IOHanalyzer's
`ECDF_by_FV` check it with `"carry_forward"`. The target ECDF continues the
hits of each run set and F (the continuum: its pieces of normalised quality)
by the recursion for r, up to the horizon. The fixed-budget ECDF looks the
renewal function up at its budgets.

Tests: E_t computed from its definition, by recursion, matches the target
ECDF, the fixed-budget ECDF and the portfolio game to 1e-12 on small data
with runs of different lengths, minimising and maximising. The AUC over m
targets is within 1/m of the AOCC and the fixed-budget AUC is the mean
continuum ECDF over its budgets, with restarts. The summary's simulated
chains (FB-6) average to E_t: on 30000 chains within 5 standard errors.

Validation against cocopp 2.9.1 (`tests/golden/cocopp/coco_old/`,
`ecdf_restarts_2D.parquet` and `_3D`, written by `generate.py`). The fixture
is `coco_old`: DIRECT on f6, 2-D and 3-D, five runs each with B_i between
3·10⁴ and 10⁵, most of them unsuccessful for the small targets. cocopp's
`drawSP`, called as `pprldmany` calls it but with 20000 samples (seeded),
gives for each of the 51 targets 10^(2 − k/5) and each of 10 budgets
round(10^(1 + 5k/9)), 10 to 10⁶, the fraction of simulated restart runtimes
at most the budget: 510 cells per dimension. The test
(`test_restarts_match_cocopp`) computes each cell twice: with `get_ecdf` for
that one target, sampled at the budgets, and with `get_fixed_budget_ecdf`
with that one budget, at v = the target (cocopp's grid level of it, as in
`tests/io/test_coco_cocopp.py`). The two agree to 1e-12. Ours is the
expected value, cocopp's a sample of 20000, so every cell must lie within 5
of cocopp's binomial standard errors. Measured: the largest cell difference
is 0.0054 in 2-D and 0.0056 in 3-D, at most 2.6 and 1.6 standard errors over
the 148 and 106 cells where cocopp's sample varies, and the mean absolute
difference is 0.00010 and 0.00007; 445 and 466 cells agree exactly (targets
that no run or every run reaches within the budget, and budgets before any
restart can end, where cocopp's derandomised first draw is exact). The
fixed-budget ECDF over all ten budgets differs from the mean of cocopp's
cells by at most 0.0005 (2-D) and 0.0006 (3-D), the test bound being 0.005;
carrying forward instead differs by up to 0.071 and 0.099.

Cost: the deep dive [Simulated restarts](../../deep-dives/simulated-restarts.md).

## Implementation: sampled restarts

`restarts.continued` and `restarts.gained` sample by default and run the
exact renewal pass with `stopped = "restart_exact"`. `_draws` draws the
values of S_M for many (run set, F) at once, with the same uniform numbers
for each; `_shifts` keeps the distinct draws and their counts. The target
ECDF continues each hit by each distinct draw of its curve, in batches of
about `CHUNK` pairs, and sums them at the samples, weighted for the AUC, or
returns them as steps (the portfolio game). The fixed-budget ECDF and the
EAF look the draws up at b − T. The exact pass counts its work first
(`_cost`), which `get_restart_cost` returns and which raises the warning.

Tests: the sampled ECDF, AUC and fixed-budget ECDF are within 0.03 of the
exact ones with 1000 draws and within 0.003 with 100000; the sampled
restarts reach their limit exactly; a group's ECDF is the same with or
without another group; both modes match cocopp (the sampled one within 5
standard errors of both samples); chunking changes neither mode. The tests
of E_t by its definition use `"restart_exact"`.

## Implementation: bootstrap band

`metrics.get_ecdf_band(data, targets, by, x_values=..., n_bootstrap=1000,
level=0.9, seed=0, **options)` in `metrics/bootstrap.py`: the ECDF of
`get_ecdf` at the budgets, with `lower` and `upper` (EC-11). Without restarts
a replicate is linear in how often each run was drawn: each run's weighted
step function at the budgets, times its count, summed (one matrix product per
group). With restarts, the hits of the drawn runs are continued by
`restarts.continued`, in batches of replicates: a hit of a run drawn c times
weighs c, and the runs that fail it are the copies of the k runs that fail it
in the original set. The sampled restarts draw only among those copies, so
when they all have the same budget, as when they ran out of the same budget,
every replicate and run set of the same size with that budget shares one pool
of runs and its draws are made once; otherwise the pool is the replicate's own
run set. The results are the same either way.

Cost, measured on synthetic data on one laptop (`n_bootstrap = 1000`, 50
budgets): 500 runs (5 groups, 10 pairs, 10 runs) take 0.4 s without restarts,
about 2 s with restarts when the runs share their budget and 16 s when every
run has its own; 4680 runs (13 groups, 24 pairs, 15 runs, shared budgets) 1 s
and 13 s.

Tests: each replicate equals `get_ecdf` on the resampled runs (with relabelled
run ids), with and without restarts, with shared and with different budgets,
for the target and the continuum ECDF, maximising and divided by the
dimension; the band is the type 7 quantile of the replicates; it is the same
in another process, does not depend on the order of the rows, on the other
groups or on the batches of replicates, and changes with the seed; it has zero
width where every replicate agrees; it narrows as the number of runs grows.
