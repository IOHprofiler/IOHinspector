# ECDF, aggregation, AUC, AOCC and multi-function ranks

Implemented in: [`iohinspector.metrics.get_ecdf`](../reference/metrics.md#iohinspector.metrics.get_ecdf), [`get_ecdf_auc`](../reference/metrics.md#iohinspector.metrics.get_ecdf_auc),
[`get_fixed_budget_ecdf`](../reference/metrics.md#iohinspector.metrics.get_fixed_budget_ecdf), [`get_fixed_budget_ecdf_auc`](../reference/metrics.md#iohinspector.metrics.get_fixed_budget_ecdf_auc), [`get_rank_table`](../reference/metrics.md#iohinspector.metrics.get_rank_table) and
[`get_ecdf_band`](../reference/metrics.md#iohinspector.metrics.get_ecdf_band) (the bootstrap band, [EC-11](../developer/definitions/ecdf.md#ec-11), decided by the maintainers on 2026-12-09).
Sources: [IOHanalyzer], [cocopp], [iohinspector], [Efron1979], [Efron1994],
[Davison1997]; see [references](references.md).

The ECDF is the fraction of (run, target) pairs reached within a budget. This page
defines it, its aggregation over pairs, the areas under it (AUC and AOCC), simulated
restarts, the bootstrap band, the fixed-budget ECDF and the multi-function rank table.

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
target is reached when f ≤ t ([AL-1](../developer/definitions/alignment.md#al-1)), and "within b" means T ≤ b, "not later
than a given runtime" in the words of [LopezIbanez2025]. ECDF_S is a step
function of b. It changes only at the finite hitting times, so it is computed
exactly at those points and sampled on a grid only for display.

### Aggregation over pairs

    ECDF_A(b) = (1 / |P|) Σ_{p ∈ P} ECDF_{A,p}(b)

with P the set of pairs that **every** compared algorithm has (the common
pairs; [EC-2](../developer/definitions/ecdf.md#ec-2)). When the algorithms' pairs differ, a clear warning names the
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
EAF that weighs each pair equally ([eaf](eaf.md), [EA-6](../developer/definitions/eaf.md#ea-6)), and only with the
same `stopped` on both sides: the AOCC restarts by default ([EC-7](../developer/definitions/ecdf.md#ec-7)), the EAF
carries forward by default.

### Simulated restarts

A run that stops (after its B_i evaluations) without reaching a target t is by
default continued by **simulated restarts** ([EC-7](../developer/definitions/ecdf.md#ec-7)): runs drawn uniformly with
replacement from its run set (the runs of its group of `by` on its pair), each
for its own B_j evaluations, until one of them reaches t. Its runtime to t is
then the sum of the drawn failed runs' B_j and the hitting time T_j(t) of the
run that succeeds. This is COCO's procedure (`toolsstats.drawSP` as
`pprldmany` calls it, see
[How cocopp implements it](../developer/definitions/ecdf.md#how-cocopp-implements-it)) and the principle behind the ERT ([RT-1](../developer/definitions/runtime.md#rt-1)): an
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
cocopp's derandomised first draw and [FB-6](../developer/definitions/fixed-budget.md#fb-6)'s one chain per run, because the
mean over the first runs is the uniform draw. With restarts, the target ECDF
averages E_t(b) over the targets and runs in place of the indicator
1[T_i(t) ≤ b] averaged over them. The rest ([EC-2](../developer/definitions/ecdf.md#ec-2) to [EC-4](../developer/definitions/ecdf.md#ec-4)) is unchanged. It is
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
in the selection (the default b_hi). Its exact steps ([EC-3](../developer/definitions/ecdf.md#ec-3)) are those up to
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
   targets and the weights of [EC-2](../developer/definitions/ecdf.md#ec-2) stay as they are: the targets are part of
   the question asked and are fixed before resampling, as [EC-5](../developer/definitions/ecdf.md#ec-5) fixes its
   bounds before alignment.
2. The **replicate** ECDF*_A(x) is the ECDF of the resample computed exactly
   as the estimate ([EC-1](../developer/definitions/ecdf.md#ec-1) to [EC-3](../developer/definitions/ecdf.md#ec-3), [EC-7](../developer/definitions/ecdf.md#ec-7), with the same `continuous`,
   `divide_by_dimension` and `stopped`). Each copy of a run counts as a run.
   With restarts ([EC-7](../developer/definitions/ecdf.md#ec-7)), a run of the resample that fails a target is
   restarted from the resample, not from the original runs: the statistic is
   recomputed on the resampled data, the plug-in principle of the bootstrap
   [Efron1979].
3. From B replicates (`n_bootstrap`, default 1000), the band at x is the
   **percentile interval** [Efron1994]: the (1 − level)/2 and (1 + level)/2
   quantiles of ECDF*_A(x) over the replicates, type 7 as the bands of the
   cumulative difference plot ([CD-1](../developer/definitions/cdp.md#cd-1), [cdp](cdp.md)), with `level` 0.9 by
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
selection, as for the sampled restarts. The default seed is 0, as [FB-6](../developer/definitions/fixed-budget.md#fb-6)'s.

*With restarts.* A replicate's restarts are sampled as those of the estimate
([EC-7](../developer/definitions/ecdf.md#ec-7)): `restarts.SAMPLES` draws per run set and number of failed runs,
from the same uniform numbers. So every replicate equals the sampled ECDF of
its resampled runs (`get_ecdf` on them), and the band is the bootstrap of the
estimator that is drawn. Its cost is about `n_bootstrap` times that of the
restarts in `get_ecdf`. Without restarts (`carry_forward`) a replicate is a
weighted sum of the runs' step functions, the weights being how often each
run was drawn, and all replicates are computed at once.

*Budgets.* The band is computed at given budgets (the display grid of the
figure), by default 50 budgets log-spaced from the smallest to the largest x
of the selection, rounded to integers on an axis of evaluations ([TG-5](../developer/definitions/targets.md#tg-5)).

### Fixed-budget ECDF

The same count with the roles of targets and budgets swapped. Budgets
b_1..b_m for pair p (a budget table, as the target table: default 10 budgets
per pair, log-spaced from min E to max E and rounded as in [TG-5](../developer/definitions/targets.md#tg-5)). For a value
v, under minimisation,

    ECDF^B_S(v) = (1 / (n m)) Σ_i Σ_k 1[ V_i(b_k) ≤ v ]

and with V_i(b_k) ≥ v under maximisation: the fraction of (run, budget) pairs
in which the run's best-so-far value at the budget is at least as good as v.
Because V_i(b) ≤ v exactly when T_i(v) ≤ b, it is also the fraction of (run,
budget) pairs in which the run reached v within the budget. Both comparisons
are inclusive, as in [EC-1](../developer/definitions/ecdf.md#ec-1). A run has no value at a budget before its first
logged row ([AL-5](../developer/definitions/alignment.md#al-5)), and there it counts as not reached.

A run that stopped before b (B_i < b) is by default continued by **simulated
restarts** ([EC-7](../developer/definitions/ecdf.md#ec-7)), as above: V_i(b) is then the best value of the run and its
restarts up to b, which is [FB-6](../developer/definitions/fixed-budget.md#fb-6)'s procedure ([fixed-budget](fixed-budget.md)).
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
([EC-2](../developer/definitions/ecdf.md#ec-2)), on one value axis. That is only meaningful when the pairs' values have
a common scale, such as BBOB precisions; IOHanalyzer pools them the same way.

### Area under the fixed-budget ECDF

For a value interval [v_lo, v_hi], on a linear axis or on log10 v,

    AUC^B_A = (1 / (v_hi − v_lo)) ∫_{v_lo}^{v_hi} ECDF^B_A(v) dv,

computed exactly from the step function, so AUC^B ∈ [0, 1]. A larger area is
better in both directions: under minimisation the ECDF is high from small
values on, under maximisation up to large ones. Defaults: v_lo and v_hi are
the smallest and largest bounds of the pairs in the selection, each pair's
bounds being its suite's ([TG-8](../developer/definitions/targets.md#tg-8)) or else its observed range ([TG-2](../developer/definitions/targets.md#tg-2), and on the
log axis [TG-3](../developer/definitions/targets.md#tg-3)).

Each term 1[V_i(b_k) ≤ v] integrates to the normalised quality q_i(b_k) of
[EC-5](../developer/definitions/ecdf.md#ec-5) with the bounds v_lo and v_hi. So AUC^B is the mean over the budgets of
the continuum ECDF at those budgets, with bounds v_lo and v_hi for every pair;
a test checks this.

### Multi-function rank table

Per (function, dimension) pair, algorithms are ranked by ERT at the pair's
target (fixed target; lower is better) or by mean value at the pair's budget
(fixed budget; direction by maximisation). Ties get the average rank; ERT = ∞
values tie at the bottom; missing values rank last. Default targets and
budgets come from `get_target_dt` ([targets](targets.md), [TG-4](../developer/definitions/targets.md#tg-4)).

Developer reference: [ECDF, AUC and AOCC](../developer/definitions/ecdf.md), with the
decisions [EC-1](../developer/definitions/ecdf.md#ec-1) to [EC-11](../developer/definitions/ecdf.md#ec-11), the comparison with IOHanalyzer, cocopp and iohinspector 0.0.8, and
the test tolerance.
