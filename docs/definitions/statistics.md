# Workbench statistics: per-run AOCC, blocks, Friedman, sensitivity

Status: **proposed**. The D6 review of IOHinspector#59 (dvermetten,
2026-12-01) answered Q-ST-1 to Q-ST-3 (ST-9 to ST-11); the rest goes to its
second round. Written for I34, from the website plan of 2026-11-20 and the
Workbench design (ioh-web, `design/w19/bench/README.md`, sections 5, 7 and 12).
Parity-matrix rows: none; these are new (the Workbench's Statistics view,
its Measures and Statistics windows, and Study parameters).
Implemented in: I34 (`get_aocc_sample`, `get_blocks`, `get_block_tests`,
`get_block_win_fractions`, `get_dsc_posthoc(control="best")`,
`get_sensitivity`).
Sources: [LopezIbanez2025], [Friedman1937], [Demsar2006], [Derrac2011],
[Holm1979], [Sobol2001], [Saltelli2008], [Hutter2014]; see
[references](references.md).

The Workbench compares groups (the values of Scope's Groups variable,
algorithms by default) on one value per run: the run's AOCC up to the budget b.
The value follows b, so every statistic follows b. This page defines that
value, the blocks the values are matched in, the three comparisons drawn on
blocks, and the sensitivity bars of Study parameters. Everything else is
defined on its own page: KS tests and Holm ([comparisons](comparisons.md)),
DSC, Friedman and post-hoc tests ([dsc](dsc.md)), AOCC ([ecdf](ecdf.md)).

## Notation

- Run i on pair p = (function, dimension), with B_i its budget (`evals_used`,
  else its last logged evaluation, as [runtime](runtime.md)).
- q_i(x): the normalised quality of run i's best-so-far value after x
  evaluations, between bounds fixed per pair (EC-5, [ecdf](ecdf.md)).
- G: the groups compared; 𝔅: the blocks; Y_{g,β}: the values of the runs of
  group g in block β.

## Definitions

### Each run's AOCC up to b

With T the budget axis, log10 (`scale_eval_log`) or linear, and b_lo = 1 by
default,

    AOCC_i(b) = ( 1 / (T(b) − T(b_lo)) ) ∫_{b_lo}^{b} q_i(x) dT(x).

q_i is EC-5's quality: best-so-far values (AL-6), clipped to the pair's
bounds (by default the bounds of `get_ecdf_targets`: 1e-8 and 1e2 on f − f*
for BBOB and SBOX, TG-8, else the pair's observed range, TG-2 and TG-3), on a
log10 scale (`scale_f_log`) or linear, mirrored under maximisation. It is 0
before the run's first logged evaluation, and the integral of the step
function is exact. The budget is in evaluations, or evaluations divided by the
dimension (`divide_by_dimension`), as in `get_ecdf_auc`.

AOCC_i(b) ∈ [0, 1]. The mean over the n runs of a run set is the AOCC of the
set (EC-5) up to b, and the mean over a group's pairs with equal weight is
`get_ecdf_auc(continuous=True)`, both with `stopped="carry_forward"` (ST-2).

### Runs that stopped before b

A run that stopped before b (B_i < b) keeps its final quality from B_i on
(ST-2, the default), or is continued by its own **chain of simulated
restarts** (ST-9), FB-6's procedure on the quality: after its B_i
evaluations it is followed by runs drawn uniformly with replacement from its
run set (the runs of its group of `by` on its pair, itself included), each
for its own B_j evaluations, until the largest budget asked for. q along the
chain is the best quality so far, and AOCC_i(b) is the area under it as
above. A run whose final quality is the best of its set is not restarted, and
a chain ends once it draws such a run: no later restart can improve it.

Each chain has its own random stream: the k-th restart of run i takes the
run at position ⌊u_k · n⌋ of its set (runs ordered by run id, n of them), with
u_1, u_2, … the uniform doubles of numpy's default generator seeded with
(seed, run id), seed 0 by default. So a run's chain is the same in every
process, for every grid of budgets (ST-3 holds) and whatever other run sets
are in the data. Unlike EC-7's expected value, which averages over the set,
each run keeps a value of its own: one random draw of a restarted run.

### Cumulative AOCC over a grid of budgets

The same value at every budget of a grid b_1 < … < b_K, computed in one pass:
per run, the integral of its step function up to each grid point. It is exact
at each b_k, so it equals K separate calls. The Measures window reads it at the
current b without recomputing (ST-3).

### Blocks

The groups are compared within **blocks**. Given the group variables (one or
two) and the block variables, a block is one combination of the block
variables' values. The **block value** of group g in block β is the mean of
its runs' values,

    ȳ_{g,β} = mean(Y_{g,β}),

and only the blocks that **every** group has are compared (the others are
named in a warning, as EC-2 names missing pairs).

The Scope roles set the block variables (ST-4). The block variables are every
Scope variable (algorithm, problem, dimension, instance, and each recorded
parameter that varies) except:

- the Groups variables (they are compared, not matched);
- variables set to One value (constant after the filter, so they change
  nothing);
- Instance while it is Pooled: the runs of all instances of a problem are runs
  of that problem (design section 12, "Instances").

So with Groups: algorithm and the other roles at their defaults, a block is a
(function, dimension) pair. With Groups: dimension, a block is an algorithm on
a problem; with instance as Panels as well, an algorithm on a problem instance.
Values are matched within blocks, never combined across them.

### Share of blocks significantly better

Per block, every ordered pair of groups (a, c) gets the one-sided two-sample KS
test of "a is better than c" on the runs' values Y_{a,β} and Y_{c,β} (CM-1,
oriented so that larger AOCC is better), and the p-values of the block are
Holm-adjusted together (CM-4, one family per block). With S_ac(β) = 1 when
the adjusted p ≤ α (default 0.01, CM-4),

    share_ac = (1 / |𝔅|) Σ_{β ∈ 𝔅} S_ac(β)

over the common blocks 𝔅 (ST-5). On one block, the Workbench's focus pair,
the cell is the adjusted p-value itself (`get_ks_tests` with the block as its
view).

### Win fractions over blocks

Per common block, a scores 1 when its block value is better than c's, 0.5
when they are equal, 0 otherwise; an undefined block value (no values) is the
worst. The win fraction is the mean score over the blocks,

    W_ac = (1 / |𝔅|) Σ_β [ 1(ȳ_{a,β} better) + ½ · 1(ȳ_{a,β} = ȳ_{c,β}) ],

so W_ac + W_ca = 1 and W_aa = ½ (ST-6). This is CM-5's rule with one
comparison per block: CM-5 first averages over the targets of a pair, here a
block has one value. Equal means exactly equal, as in CM-5.

### Friedman test and post-hoc tests against the best

As the design's Rankings table and Statistics window: DSC ranks per block on
the runs' values (DS-4, a block in place of a problem, larger AOCC better),
then the Friedman omnibus test on the ranks (DS-6, [Friedman1937]; with two
groups DS-12 and DS-13 use the one-sided Wilcoxon test), then post-hoc tests
of every other group against the **best**: the group with the lowest mean
DSC rank (ST-7). For each other group a,

    z_a = (m_best − m_a) / SE,   p_a = Φ(z_a),

with SE as DS-7 (√(k(k + 1) / (6n)) after Friedman, for k groups and n
blocks), and the k − 1 p-values Holm-adjusted together [Holm1979]. A small
p_a means the best is better than a. Comparing every algorithm against one
control, the best-ranked, is the 1 × N comparison of [Demsar2006] and
[Derrac2011]; DS-7 already computes it for every control, and this picks the
best's rows. Fewer than two blocks: no omnibus test (DS-14).

### Parameter sensitivity

Study parameters has one value y_j per configuration j = 1..N of one algorithm
(its measure over the problems in scope: AOCC, ERT or the final value) and the
parameters that vary. For a parameter p with values v, n_v configurations and
mean ȳ_v at each, the **share of variance explained by p's main effect** is

    S_p = Σ_v (n_v / N) (ȳ_v − ȳ)²  /  ( (1/N) Σ_j (y_j − ȳ)² ),

the correlation ratio η² of y on p (ST-8). On a **balanced full grid**, where
every combination of the varying parameters' values occurs equally often,
S_p is the first-order Sobol index [Sobol2001, Saltelli2008] of p under the
uniform distribution over the grid, which is also the main-effect fraction of
functional ANOVA [Hutter2014]. The ANOVA decomposition is then orthogonal, so
the shares add up to at most 1 and

    1 − Σ_p S_p

is the share of all interactions (with repeated combinations, also the
spread between repeats). S_p is undefined when all values are equal.
Configurations off the grid are not part of it; the design draws them on
their own (design section 12, "Configuration sets").

On an **incomplete grid** (a subset such as the top k, missing cells, or
unequal repeats) the main effects are confounded and the S_p can add up to
more than 1 (ST-10). By default S_p is still η², with a warning that
max(0, 1 − Σ_p S_p), the remainder the design prototype draws, is not the
share of the interactions. The option is functional ANOVA over the **full
grid** of the observed values of each parameter [Hutter2014], each cell with
weight 1 / |grid| and the configurations of a cell equally within it, and
each missing cell once, its value predicted by a random forest fitted on the
configurations. With W_v the weight and m_v the weighted mean at p = v,

    S_p = Σ_v W_v (m_v − ȳ)²  /  Σ_j w_j (y_j − ȳ)²,

ȳ the weighted mean. This is η² on a balanced full grid, and the decomposition
is orthogonal again, so 1 − Σ_p S_p is the share of the interactions (and of
the spread between repeats).

The values must be **finite** (ST-11): an ERT without success is +∞, and the
variance is then undefined. By default a measure that is not finite raises;
the option falls back to PAR-k (RT-3) on a log10 scale for every
configuration, since ERTs of different configurations span orders of
magnitude and the variance of the raw values is dominated by the slowest.

## How IOHanalyzer implements it

IOHanalyzer has none of these: no per-run AOCC, no blocks, no Friedman test
outside DSC (which it calls as a web service, [dsc](dsc.md)) and no parameter
sensitivity.

## Decisions

- **ST-1.** Each run's AOCC up to b is EC-5's normalised area under its own
  quality q_i over [b_lo, b], with `get_ecdf_auc`'s options; q_i = 0 before
  the first logged evaluation. Its mean over a run set is EC-5's AOCC with
  `stopped="carry_forward"`.
- **ST-2.** A run that stopped before b (B_i < b) keeps its final quality
  (carried forward) by default, and the sample flags it (`stopped`), as AL-9
  flags fixed-budget rows. Restarts are the option ST-9. The Workbench's
  default b is the largest budget every shown run reaches (design section 12),
  where no run has stopped, so the choice matters only beyond it.
- **ST-3.** The cumulative AOCC over a grid of budgets is the same value,
  exact at each grid budget.
- **ST-4.** Blocks: the block variables are the Scope variables that are not
  Groups, not One value, and not Instance while it is Pooled; a block value is
  the mean of its runs' values; only blocks every group has are compared, with
  a warning naming the others. iohinspector takes the group columns (`by`) and
  the block columns (`blocks`, default the pair); the website maps the roles.
- **ST-5.** Share of blocks significantly better: one-sided KS per block on the
  runs' values, Holm per block over the ordered pairs of groups, α = 0.01 by
  default, averaged over the common blocks.
- **ST-6.** Win fractions over blocks: block means compared, ties (exact
  equality) count half, mean over the common blocks.
- **ST-7.** Friedman and post-hoc against the best: DSC ranks per block, the
  Friedman omnibus test (Wilcoxon for two groups), post-hoc z-tests of the
  others against the group with the lowest mean rank, Holm over k − 1. Ties
  for the lowest mean rank go to the first group in name order.
- **ST-8.** Sensitivity: S_p, the share of the variance explained by p's main
  effect, on a balanced full grid, with 1 − Σ S_p the share of interactions;
  undefined (null) when every value is equal. Other grids: ST-10; values
  that are not finite: ST-11.
- **ST-9.** Q-ST-1, answered by the D6 review (dvermetten, 2026-12-01): carry
  forward (ST-2) stays the default; one seeded chain of simulated restarts
  per run is an option (`stopped="restart"`, `seed`), FB-6's procedure with
  one random stream per run, seeded with (seed, run id). The expected value
  over restarts and leaving stopped runs out are not offered, since the
  comparisons work on per-run values.
- **ST-10.** Q-ST-2, answered by the D6 review (dvermetten, 2026-12-01): on a
  grid that is not balanced and full, η² with a warning that the main effects
  are confounded is the default (`incomplete="eta2"`); functional ANOVA over
  the full grid, the missing cells predicted by a random forest
  [Hutter2014], is the option (`incomplete="forest"`, 100 trees, `seed`). On
  a balanced full grid both are ST-8.
- **ST-11.** Q-ST-3, answered by the D6 review (dvermetten, 2026-12-01):
  values that are not finite are refused by default; the option falls back
  to PAR-k (RT-3) on a log10 scale (`fallback`, a column of PAR-k values),
  for every configuration, with a warning.

## Questions answered by the D6 review

The review of IOHinspector#59 (dvermetten, 2026-12-01) answered the three
questions of the first proposal.

- **Q-ST-1. Runs that stopped before b.** Options: (a) carry the final
  quality forward; (b) one seeded chain of simulated restarts per run, as
  FB-6; (c) each run's expected value over restarts (EC-7); (d) leave such
  runs out. Answer: (a) as the default and (b) as an option; (c) and (d) are
  generally not needed, since the comparisons are on per-run values. See
  ST-2, ST-9.
- **Q-ST-2. Sensitivity on an incomplete grid.** Options: (a) η² with
  interactions max(0, 1 − Σ S_p); (b) refuse; (c) functional ANOVA over the
  full grid, the missing cells predicted by a model such as the random forest
  of [Hutter2014]; (d) η² on the largest full sub-grid. Answer: (a) as the
  default, (c) as an option. See ST-10.
- **Q-ST-3. Infinite measures in the sensitivity.** Options: (a) PAR-k in
  place of ERT, on a log10 scale; (b) log10 of the ERT, failures left out;
  (c) refuse. Answer: (c) as the default, with an option to fall back to (a).
  See ST-11.

## Points to confirm with the D6 review

Decided here, following the design; for the second round of the review:

- Recorded parameters that are Pooled are block variables (matched, never
  combined), like every other pooled variable in Statistics except Instance.
- The Friedman test runs on DSC ranks, as the design's Rankings table and
  Statistics window say. The classical alternative ranks the block values
  themselves [Demsar2006]; `get_dsc_omnibus` would run it unchanged on such
  ranks.
- Ties for the best mean rank go to the first group in name order.

## Implementation (I34)

- `get_aocc_sample(data, budgets, targets=None, by=..., stopped=..., seed=0)`
  in `metrics/aocc.py`: one row per run and budget with `aocc` and `stopped`,
  for any number of budgets (ST-1 to ST-3); `stopped="restart"` for the
  chains of ST-9. It reuses the quality of the continuum ECDF
  (`ecdf._quality`).
- `get_blocks(sample, value, by, blocks)`, `get_block_tests(...)` and
  `get_block_win_fractions(...)` in `metrics/stats.py` (ST-4 to ST-6). They
  take any table with one value per run, such as `get_aocc_sample`'s, and a
  `view` (for example `budget`) in which each comparison is separate. The
  tests are `get_ks_tests` with the block columns as its view; the win
  fractions reuse CM-5's scoring. `get_rank_table` takes `within` so the
  block values can be ranked per block and budget ("ranks over the budget").
- `get_dsc_ranking(..., higher_is_better=True)` for the AOCC, and
  `get_dsc_posthoc(omnibus, control="best")` (ST-7).
- `get_sensitivity(configurations, value, parameters, incomplete="eta2",
  fallback=None, seed=0)` in `metrics/parameters.py` (ST-8, ST-10, ST-11).
  The forest is scikit-learn's `RandomForestRegressor` (`TREES` = 100,
  `random_state=seed`), on the configurations in one sorted order; numeric
  and boolean parameters are numbers to it, the others one-hot categories.
  The full grid is limited to `MAX_CELLS` (10⁶) cells. The sums run in one
  order, so the shares are the same in every process and for every order of
  the rows.

## Test tolerance

The block membership, the counts and the test decisions match exactly. The
per-run AOCC, its means, win fractions, shares and sensitivity shares agree to
a relative error of 1e-12 with independent computations: the mean of the
per-run AOCC over a run set with `get_ecdf_auc(continuous=True,
stopped="carry_forward")`, hand-computed areas, and the variance shares with
an explicit two-way ANOVA on a full grid. With restarts (ST-9) the per-run
AOCC agrees to 1e-12 with a chain simulated by hand from the same random
streams and integrated over every evaluation; the chains are checked to be
the same bits for any order of the runs. The full-grid decomposition (ST-10)
agrees to 1e-12 with a hand computation on a grid whose missing cell has a
fixed value in place of the forest's prediction; the forest itself is checked
for reproducibility and on a case whose answer is known (a value that depends
on one parameter only).
