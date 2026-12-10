# ECDF, aggregation, AUC, AOCC and multi-function ranks

Status: **decided**. Reviewed by Diederick Vermetten (2026-11-06, IOHinspector#16).
Implemented in: [`iohinspector.metrics.get_ecdf`](../reference/metrics.md#iohinspector.metrics.get_ecdf), [`get_ecdf_auc`](../reference/metrics.md#iohinspector.metrics.get_ecdf_auc),
[`get_fixed_budget_ecdf`](../reference/metrics.md#iohinspector.metrics.get_fixed_budget_ecdf), [`get_fixed_budget_ecdf_auc`](../reference/metrics.md#iohinspector.metrics.get_fixed_budget_ecdf_auc), [`get_rank_table`](../reference/metrics.md#iohinspector.metrics.get_rank_table) and
[`get_ecdf_band`](../reference/metrics.md#iohinspector.metrics.get_ecdf_band) (the bootstrap band, EC-11, decided by the maintainers on 2026-12-09).
Sources: [IOHanalyzer], [cocopp], [iohinspector], [Efron1979], [Efron1994],
[Davison1997]; see [references](references.md).

## Notation

- Run set S (one algorithm, one (function, dimension) pair p), n runs.
- Targets t_1..t_m for pair p, from [targets](targets.md).
- T_i(t): first hitting time ([alignment](alignment.md)); V_i(b): best-so-far
  at budget b.
- P_A: the pairs on which algorithm A has runs.

## Definitions

### Target-based ECDF of one run set

    ECDF_S(b) = (1 / (n m)) Σ_i Σ_k 1[ T_i(t_k) ≤ b ]

the fraction of (run, target) pairs reached within b evaluations
[Hansen2016pa, Hansen2022, Wang2022]. Both comparisons are inclusive: the
target is reached when f ≤ t (AL-1), and "within b" means T ≤ b, "not later
than a given runtime" in the words of [LopezIbanez2025]. ECDF_S is a step
function of b. It changes only at the finite hitting times, so it is computed
exactly at those points and sampled on a grid only for display.

### Aggregation over pairs

    ECDF_A(b) = (1 / |P|) Σ_{p ∈ P} ECDF_{A,p}(b)

with P the set of pairs that **every** compared algorithm has (the common
pairs; EC-2). When the algorithms' pairs differ, a clear warning names the
pairs that were left out and for which algorithm. A parameter `pairs = "all"`
averages each algorithm over its own pairs, P_A, instead, and the warning is
still raised, because such curves are hard to interpret. Each (function,
dimension) pair has equal weight; inside a pair each target and
each run has equal weight. When every pair has the same number of targets,
which is the default (10 per pair, or the 51 bbob targets), this is the same as
weighting each (pair, target) combination equally, as cocopp does. Runs of
one algorithm on one pair are first collected into one run set, so a pair
split over several files still counts once.

The budget axis is evaluations, optionally divided by the dimension, which is
cocopp's default (`divide_by_dimension = True`, `cocopp/compall/pprldmany.py:49`)
and the axis of the BBOB-style figure ([figures](../guide/figures.md)).

### Area under the ECDF (AUC)

For a budget interval [b_lo, b_hi] on a linear axis,

    AUC_A = (1 / (b_hi − b_lo)) ∫_{b_lo}^{b_hi} ECDF_A(b) db,

and on a log axis the same with log10 b in place of b. The integral of the step
function is computed exactly. AUC ∈ [0, 1]. Defaults: b_lo = 1 and b_hi = the
largest budget in the selection.

### AOCC

Following [LopezIbanez2025]: choose bounds f_lo < f_hi per pair (default the
observed range of [targets](targets.md); for bbob data 1e-8 and 1e2). For a run
under minimisation,

    q_i(b) = ( log10 f_hi − log10 clip(V_i(b), f_lo, f_hi) ) / ( log10 f_hi − log10 f_lo )

and under maximisation the mirror. q_i(b) ∈ [0, 1] is the normalised
quality of the best-so-far value. The **AOCC** of the run set is the mean over
runs of the normalised area under q_i over [b_lo, b_hi]:

    AOCC_S = (1/n) Σ_i (1 / (b_hi − b_lo)) ∫ q_i(b) db

### Equivalence

q_i(b) is exactly the fraction of a continuum of targets, log-uniform on
[f_lo, f_hi], that run i has reached by budget b. So mean_i q_i(b) is the ECDF
over infinitely many log-spaced targets, AOCC_S is its AUC, and the m-target
ECDF and its AUC converge to these as m grows (the target ECDF approximates the
EAF [LopezIbanez2025]). The bounds must be fixed per pair before alignment;
the equivalence does not hold when they are taken from the aligned data.
mean_i q_i(b) is also the area under the EAF of the runs over q in [0, 1], so
AOCC_S is the volume under the EAF; across several pairs this holds for the
EAF that weighs each pair equally ([eaf](eaf.md), EA-6), and only with the
same `stopped` on both sides: the AOCC restarts by default (EC-7), the EAF
carries forward by default.

### Simulated restarts

A run that stops (after its B_i evaluations) without reaching a target t is by
default continued by **simulated restarts** (EC-7): runs drawn uniformly with
replacement from its run set (the runs of its group of `by` on its pair), each
for its own B_j evaluations, until one of them reaches t. Its runtime to t is
then the sum of the drawn failed runs' B_j and the hitting time T_j(t) of the
run that succeeds. This is COCO's procedure (`toolsstats.drawSP` as
`pprldmany` calls it, see below) and the principle behind the ERT (RT-1): an
algorithm that stopped could have been restarted independently. A run that
reaches t needs no restart for t, since a restart cannot change whether or
when it reached t. A target that no run of the set reaches stays unreached.
B_i is the run's `evals_used`, or else its last logged evaluation, as for the
ERT ([runtime](runtime.md)).

The ECDF with restarts is the expected value over these draws, E_t below. By
default (`stopped = "restart"`) it is estimated by sampling the restarts, as
cocopp does; `stopped = "restart_exact"` computes it from the runs' runtimes.
For a run set of n runs
and a target t, let F be the runs that do not reach t. A restarted run whose
first run is drawn uniformly reaches t within b with probability

    E_t(b) = (1/n) Σ_{i ∉ F} 1[T_i(t) ≤ b]  +  (1/n) Σ_{j ∈ F} E_t(b − B_j),

with E_t(b) = 0 for b < 0. The first term is the run set's single-target ECDF
without restarts. The second continues each failed run's share 1/n after its
B_j evaluations. The same holds when every run is the first run once, as in
cocopp's derandomised first draw and FB-6's one chain per run, because the
mean over the first runs is the uniform draw. With restarts, the target ECDF
averages E_t(b) over the targets and runs in place of the indicator
1[T_i(t) ≤ b] averaged over them. The rest (EC-2 to EC-4) is unchanged. It is
the limit of cocopp's estimate as cocopp's sample size grows.

*Sampling (the default).* With q = |F|/n, what restarts add is

    E_t(b) − (1/n) Σ_{i ∉ F} 1[T_i(t) ≤ b] = (1/n) Σ_{i ∉ F} Σ_{m ≥ 1} q^m P(S_m ≤ b − T_i(t)),

S_m being the sum of m budgets drawn uniformly from F. Per run set and F,
1000 values s of S_M are drawn, M ≥ 1 with P(M = m) = q^(m−1)(1 − q), each
standing for the weight q/(1 − q)/1000 = |F|/(n − |F|)/1000. Each hit T_i(t)
of a run that reaches t is continued at T_i(t) + s for every draw s within
the horizon. All run sets use the same uniform numbers (common random
numbers, a fixed seed), so every call gives the same result and a group's
ECDF does not depend on the other groups in the selection. Unlike cocopp,
which samples each target separately and pairs each draw with one successful
run drawn at random, the draws are shared by the targets of a run set with
the same F and combined with every successful run, which lowers the
variance. The draws' total weight is exact, so far beyond the runs the ECDF
reaches its limit exactly. The cost grows with the hits and the distinct
draws, not with the horizon. On the COCO data of
[performance](../performance.md) (13 algorithms, all 24 functions, 20-D, up
to 10⁷·D evaluations) it differs from the exact ECDF by at most 0.0008 and
from its AUC by at most 0.0001.

*Exact computation.* Over the integer evaluations, the increments r of E_t solve
r = h + (1/n) Σ_{j ∈ F} r(· − B_j), with h the increments without restarts
(1/n at each T_i(t)). One pass computes it in blocks of the smallest B_j,
since r looks back by at least that much. The recursion is linear, so the
targets that share F are continued together. F only changes at the runs'
final values (a run fails t exactly when its best value is worse than t), so
a run set has at most n different F. The pass stops at the horizon below, or
earlier where the chance that a chain has not yet succeeded, at most
(|F|/n)^k after k restarts, is below 10⁻¹⁷. Beyond that point E_t equals its
limit up to rounding. Its time therefore grows with the horizon, times the
number of distinct B_j, per curve: 167 s for the 20-D COCO set above, against
0.4 s sampled. `get_restart_cost` estimates it from the curves without
computing them, and the exact computation warns (`RestartCostWarning`) above
about 10 s or 2 GB.

*Horizon.* With restarts, the ECDF keeps rising beyond the largest evaluation
of the runs. The target ECDF is computed up to the largest budget asked for:
the largest of `x_values`, `b_hi` for the AUC, or else the largest evaluation
in the selection (the default b_hi). Its exact steps (EC-3) are those up to
that budget.

*Continuum ECDF and AOCC.* The same holds per target of the continuum. As F
changes at the runs' final values, a run's increment of normalised quality
q_i is split at the final qualities of the other runs of its set, and each
piece is continued with its own F.

`stopped = "carry_forward"` gives the ECDFs without restarts: a run that
stopped keeps its final value, which assumes that it would not have
improved. That is IOHanalyzer's rule.

### Bootstrap band

The Workbench of the IOHanalyzer website draws a band around each ECDF curve
(its design labels it a bootstrap 90 % band). The band shows how far the curve could move
with other runs of the same algorithms on the same pairs and targets. For a
group A with run sets S_{A,p} (n_{A,p} runs on pair p ∈ P) and a budget x:

1. A **resample** replaces every run set by n_{A,p} runs drawn uniformly with
   replacement from it, independently for each run set. This is the
   bootstrap of several independent samples, each resampled on its own
   [Efron1994]; here the samples (strata) are the run sets. The pairs P, the
   targets and the weights of EC-2 stay as they are: the targets are part of
   the question asked and are fixed before resampling, as EC-5 fixes its
   bounds before alignment.
2. The **replicate** ECDF*_A(x) is the ECDF of the resample computed exactly
   as the estimate (EC-1 to EC-3, EC-7, with the same `continuous`,
   `divide_by_dimension` and `stopped`). Each copy of a run counts as a run.
   With restarts (EC-7), a run of the resample that fails a target is
   restarted from the resample, not from the original runs: the statistic is
   recomputed on the resampled data, the plug-in principle of the bootstrap
   [Efron1979].
3. From B replicates (`n_bootstrap`, default 1000), the band at x is the
   **percentile interval** [Efron1994]: the (1 − level)/2 and (1 + level)/2
   quantiles of ECDF*_A(x) over the replicates, type 7 as the bands of the
   cumulative difference plot (CD-1, [cdp](cdp.md)), with `level` 0.9 by
   default (the design's band).

The band is **pointwise**: at each x on its own it covers the ECDF with
probability about the level; it is not a band that covers the whole curve at
once. It never decreases in x and stays in [0, 1], since every replicate
does, and it has zero width where all replicates agree: before any run of the
group reaches a target, where every run reached every target, or for a run
set of a single run. With few runs per set it is too narrow: for a mean, the
bootstrap variance is (n − 1)/n times the usual estimate s²/n, so with 5 runs
the half-width is about 11 % short. Without restarts, a single target on one
pair gives an ECDF that only takes the values k/n, and so does the band.

*Reproducible.* Each run set has its own random generator, seeded with
(`seed`, the run set's group values and pair), and its runs are taken in the
order of their final value and run id, the order of the sampled restarts
(`restarts.run_sets`; run ids are stable hashes of the run). So the band is
the same in every process and on every machine, does not depend on the order
of the rows, and a group's band does not depend on the other groups in the
selection, as for the sampled restarts. The default seed is 0, as FB-6's.

*With restarts.* A replicate's restarts are sampled as those of the estimate
(EC-7): `restarts.SAMPLES` draws per run set and number of failed runs,
from the same uniform numbers. So every replicate equals the sampled ECDF of
its resampled runs (`get_ecdf` on them), and the band is the bootstrap of the
estimator that is drawn. Its cost is about `n_bootstrap` times that of the
restarts in `get_ecdf`. Without restarts (`carry_forward`) a replicate is a
weighted sum of the runs' step functions, the weights being how often each
run was drawn, and all replicates are computed at once.

*Budgets.* The band is computed at given budgets (the display grid of the
figure), by default 50 budgets log-spaced from the smallest to the largest x
of the selection, rounded to integers on an axis of evaluations (TG-5).

### Fixed-budget ECDF

The same count with the roles of targets and budgets swapped. Budgets
b_1..b_m for pair p (a budget table, as the target table: default 10 budgets
per pair, log-spaced from min E to max E and rounded as in TG-5). For a value
v, under minimisation,

    ECDF^B_S(v) = (1 / (n m)) Σ_i Σ_k 1[ V_i(b_k) ≤ v ]

and with V_i(b_k) ≥ v under maximisation: the fraction of (run, budget) pairs
in which the run's best-so-far value at the budget is at least as good as v.
Because V_i(b) ≤ v exactly when T_i(v) ≤ b, it is also the fraction of (run,
budget) pairs in which the run reached v within the budget. Both comparisons
are inclusive, as in EC-1. A run has no value at a budget before its first
logged row (AL-5), and there it counts as not reached.

A run that stopped before b (B_i < b) is by default continued by **simulated
restarts** (EC-7), as above: V_i(b) is then the best value of the run and its
restarts up to b, which is FB-6's procedure ([fixed-budget](fixed-budget.md)).
By the duality, the run reaches v within b exactly when its runtime to v is
at most b, so with restarts

    ECDF^B_S(v) = (1 / m) Σ_k E_v(b_k),

E_v being the probability above for the target v: cocopp's runtime ECDF with
restarts, read along the other axis. The option `stopped = "carry_forward"`
keeps the run's final value instead (IOHanalyzer's rule).

ECDF^B_S is a step function of v. Without restarts it changes only at the
values V_i(b_k). With restarts it changes at every value at which a run
improves within the largest budget, and at the runs' final values, where F
changes; it is computed exactly at those values. It grows with v under
minimisation and falls with v under maximisation. Aggregation over pairs is as for the target ECDF
(EC-2), on one value axis. That is only meaningful when the pairs' values have
a common scale, such as BBOB precisions; IOHanalyzer pools them the same way.

### Area under the fixed-budget ECDF

For a value interval [v_lo, v_hi], on a linear axis or on log10 v,

    AUC^B_A = (1 / (v_hi − v_lo)) ∫_{v_lo}^{v_hi} ECDF^B_A(v) dv,

computed exactly from the step function, so AUC^B ∈ [0, 1]. A larger area is
better in both directions: under minimisation the ECDF is high from small
values on, under maximisation up to large ones. Defaults: v_lo and v_hi are
the smallest and largest bounds of the pairs in the selection, each pair's
bounds being its suite's (TG-8) or else its observed range (TG-2, and on the
log axis TG-3).

Each term 1[V_i(b_k) ≤ v] integrates to the normalised quality q_i(b_k) of
EC-5 with the bounds v_lo and v_hi. So AUC^B is the mean over the budgets of
the continuum ECDF at those budgets, with bounds v_lo and v_hi for every pair;
a test checks this.

### Multi-function rank table

Per (function, dimension) pair, algorithms are ranked by ERT at the pair's
target (fixed target; lower is better) or by mean value at the pair's budget
(fixed budget; direction by maximisation). Ties get the average rank; ERT = ∞
values tie at the bottom; missing values rank last. Default targets and
budgets come from `get_target_dt` ([targets](targets.md), TG-4).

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
  [eaf](eaf.md).
- `generate_data.Aggr` (`R/DataSetList.R` 1668–1719): rank by ERT
  (`get_RT_summary`) or by mean (`get_FV_summary`) per (DIM, funcId) with
  `frank(..., na.last = TRUE)` (1717), average ties. Its default targets
  come from `get_target_dt` with the inverted `which` (1679, see
  [targets](targets.md)).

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
- No multi-function rank table; ranking is covered in [glicko2](glicko2.md).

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
  [eaf](eaf.md), otherwise the observed range per pair; TG-8 says how the
  suite is recognised); it equals the AUC of the continuum ECDF, and a test checks the
  equivalence numerically.
- **EC-6.**{ #ec-6 } The current `get_data_ecdf` stays available under a clear name
  (for example `ecdf_continuous`), with EC-5's fixed bounds.
- **EC-7.**{ #ec-7 } Every ECDF continues a run that stopped without reaching a
  target by simulated restarts by default (`stopped = "restart"`), with COCO's
  procedure ("Simulated restarts" above): the target ECDF and its AUC, the
  continuum ECDF and the AOCC, the ECDFs of the portfolio game (SH-1,
  [portfolio](portfolio.md)), and the fixed-budget ECDF and its AUC. The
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
  restarts on request (EA-6, [eaf](eaf.md)), so the defaults of the AOCC and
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

Cost: the deep dive [Simulated restarts](../deep-dives/simulated-restarts.md).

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
