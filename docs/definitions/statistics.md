# Workbench statistics: per-run AOCC, blocks, rankings, sensitivity

These statistics are new: IOHanalyzer has no counterpart. They serve the
Workbench of the IOHanalyzer website: its Statistics view, its Rankings table and
Ranks over the budget, its Measures and Statistics windows, and Study parameters.

Implemented in: [`iohinspector.metrics.get_aocc_sample`](../reference/metrics.md#iohinspector.metrics.get_aocc_sample), [`get_blocks`](../reference/metrics.md#iohinspector.metrics.get_blocks),
[`get_block_tests`](../reference/metrics.md#iohinspector.metrics.get_block_tests), [`get_block_win_fractions`](../reference/metrics.md#iohinspector.metrics.get_block_win_fractions), [`get_dsc_posthoc(control="best")`](../reference/metrics.md#iohinspector.metrics.get_dsc_posthoc),
[`get_sensitivity`](../reference/metrics.md#iohinspector.metrics.get_sensitivity), [`get_block_ratings`](../reference/metrics.md#iohinspector.metrics.get_block_ratings), [`get_tournament_ranking(blocks=...)`](../reference/metrics.md#iohinspector.metrics.get_tournament_ranking) and
[`get_ranks_over_budget`](../reference/metrics.md#iohinspector.metrics.get_ranks_over_budget).
Sources: [LopezIbanez2025], [Friedman1937], [Demsar2006], [Derrac2011],
[Holm1979], [Sobol2001], [Saltelli2008], [Hutter2014], [Glickman1999],
[Glickman2022], [Elo1978], [PlayerRatings], [Vargha2000]; see
[references](references.md).

The Workbench compares groups (the values of Scope's Groups variable,
algorithms by default) on one value per run: the run's AOCC up to the budget b.
The value follows b, so every statistic follows b. This page defines that
value, the blocks the values are matched in, the three comparisons drawn on
blocks, the tournament ratings over blocks, the ranks over a grid of budgets,
and the sensitivity bars of Study parameters. Everything else is defined on
its own page: KS tests and Holm ([comparisons](comparisons.md)), DSC,
Friedman and post-hoc tests ([dsc](dsc.md)), AOCC ([ecdf](ecdf.md)), the
Glicko-2 and Elo updates ([glicko2](glicko2.md)).

## Notation

- Run i on pair p = (function, dimension), with B_i its budget (`evals_used`,
  else its last logged evaluation, as [runtime](runtime.md)).
- q_i(x): the normalised quality of run i's best-so-far value after x
  evaluations, between bounds fixed per pair ([EC-5](../developer/definitions/ecdf.md#ec-5), [ecdf](ecdf.md)).
- G: the groups compared; 𝔅: the blocks; Y_{g,β}: the values of the runs of
  group g in block β.

## Definitions

### Each run's AOCC up to b

With T the budget axis, log10 (`scale_eval_log`) or linear, and b_lo = 1 by
default,

    AOCC_i(b) = ( 1 / (T(b) − T(b_lo)) ) ∫_{b_lo}^{b} q_i(x) dT(x).

q_i is [EC-5](../developer/definitions/ecdf.md#ec-5)'s quality: best-so-far values ([AL-6](../developer/definitions/alignment.md#al-6)), clipped to the pair's
bounds (by default the bounds of `get_ecdf_targets`: 1e-8 and 1e2 on f − f*
for BBOB and SBOX, [TG-8](../developer/definitions/targets.md#tg-8), else the pair's observed range, [TG-2](../developer/definitions/targets.md#tg-2) and [TG-3](../developer/definitions/targets.md#tg-3)), on a
log10 scale (`scale_f_log`) or linear, mirrored under maximisation. It is 0
before the run's first logged evaluation, and the integral of the step
function is exact. The budget is in evaluations, or evaluations divided by the
dimension (`divide_by_dimension`), as in `get_ecdf_auc`.

AOCC_i(b) ∈ [0, 1]. The mean over the n runs of a run set is the AOCC of the
set ([EC-5](../developer/definitions/ecdf.md#ec-5)) up to b, and the mean over a group's pairs with equal weight is
`get_ecdf_auc(continuous=True)`, both with `stopped="carry_forward"` ([ST-2](../developer/definitions/statistics.md#st-2)).

### Runs that stopped before b

A run that stopped before b (B_i < b) keeps its final quality from B_i on
([ST-2](../developer/definitions/statistics.md#st-2), the default), or is continued by its own **chain of simulated
restarts** ([ST-9](../developer/definitions/statistics.md#st-9)), [FB-6](../developer/definitions/fixed-budget.md#fb-6)'s procedure on the quality: after its B_i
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
process, for every grid of budgets ([ST-3](../developer/definitions/statistics.md#st-3) holds) and whatever other run sets
are in the data. Unlike [EC-7](../developer/definitions/ecdf.md#ec-7)'s expected value, which averages over the set,
each run keeps a value of its own: one random draw of a restarted run.

### Cumulative AOCC over a grid of budgets

The same value at every budget of a grid b_1 < … < b_K, computed in one pass:
per run, the integral of its step function up to each grid point. It is exact
at each b_k, so it equals K separate calls. The Measures window reads it at the
current b without recomputing ([ST-3](../developer/definitions/statistics.md#st-3)).

### Blocks

The groups are compared within **blocks**. Given the group variables (one or
two) and the block variables, a block is one combination of the block
variables' values. The **block value** of group g in block β is the mean of
its runs' values,

    ȳ_{g,β} = mean(Y_{g,β}),

and only the blocks that **every** group has are compared (the others are
named in a warning, as [EC-2](../developer/definitions/ecdf.md#ec-2) names missing pairs).

The Scope roles set the block variables ([ST-4](../developer/definitions/statistics.md#st-4)). The block variables are every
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
test of "a is better than c" on the runs' values Y_{a,β} and Y_{c,β} ([CM-1](../developer/definitions/comparisons.md#cm-1),
oriented so that larger AOCC is better), and the p-values of the block are
Holm-adjusted together ([CM-4](../developer/definitions/comparisons.md#cm-4), one family per block). With S_ac(β) = 1 when
the adjusted p ≤ α (default 0.01, [CM-4](../developer/definitions/comparisons.md#cm-4)),

    share_ac = (1 / |𝔅|) Σ_{β ∈ 𝔅} S_ac(β)

over the common blocks 𝔅 ([ST-5](../developer/definitions/statistics.md#st-5)). On one block, the Workbench's focus pair,
the cell is the adjusted p-value itself (`get_ks_tests` with the block as its
view).

### Win fractions over blocks

Per common block, a scores 1 when its block value is better than c's, 0.5
when they are equal, 0 otherwise; an undefined block value (no values) is the
worst. The win fraction is the mean score over the blocks,

    W_ac = (1 / |𝔅|) Σ_β [ 1(ȳ_{a,β} better) + ½ · 1(ȳ_{a,β} = ȳ_{c,β}) ],

so W_ac + W_ca = 1 and W_aa = ½ ([ST-6](../developer/definitions/statistics.md#st-6)). This is [CM-5](../developer/definitions/comparisons.md#cm-5)'s rule with one
comparison per block: [CM-5](../developer/definitions/comparisons.md#cm-5) first averages over the targets of a pair, here a
block has one value. Equal means exactly equal, as in [CM-5](../developer/definitions/comparisons.md#cm-5).

### Friedman test and post-hoc tests against the best

As the design's Rankings table and Statistics window: DSC ranks per block on
the runs' values ([DS-4](../developer/definitions/dsc.md#ds-4), a block in place of a problem, larger AOCC better),
then the Friedman omnibus test on the ranks ([DS-6](../developer/definitions/dsc.md#ds-6), [Friedman1937]; with two
groups [DS-12](../developer/definitions/dsc.md#ds-12) and [DS-13](../developer/definitions/dsc.md#ds-13) use the one-sided Wilcoxon test), then post-hoc tests
of every other group against the **best**: the group with the lowest mean
DSC rank ([ST-7](../developer/definitions/statistics.md#st-7)). For each other group a,

    z_a = (m_best − m_a) / SE,   p_a = Φ(z_a),

with SE as [DS-7](../developer/definitions/dsc.md#ds-7) (√(k(k + 1) / (6n)) after Friedman, for k groups and n
blocks), and the k − 1 p-values Holm-adjusted together [Holm1979]. A small
p_a means the best is better than a. Comparing every algorithm against one
control, the best-ranked, is the 1 × N comparison of [Demsar2006] and
[Derrac2011]; [DS-7](../developer/definitions/dsc.md#ds-7) already computes it for every control, and this picks the
best's rows. Fewer than two blocks: no omnibus test ([DS-14](../developer/definitions/dsc.md#ds-14)).

### Tournament over blocks

[GL-1](../developer/definitions/glicko2.md#gl-1)'s tournament ([glicko2](glicko2.md)) with the common blocks ([ST-4](../developer/definitions/statistics.md#st-4)) in
place of the (function, dimension) pairs, and each run's value, such as its
AOCC up to b, in place of its runtime or value at the pair's target ([ST-12](../developer/definitions/statistics.md#st-12)).
Inputs: one value per run (per view, such as each budget of a grid), the
groups G (the players, in name order), the block variables, R rounds (25 by
default, the Workbench's setting) and a seed.

- Each round is one Glicko-2 rating period.
- In each round, on every common block β and for every unordered pair of
  groups {a, c}, one game is played: one run of a and one run of c, each
  drawn uniformly at random with replacement from the group's runs in β,
  independently for every game.
- The better value wins: the larger one for values such as the AOCC
  (`higher_is_better`), else the smaller one. Equal values draw (exact
  equality, as in [ST-6](../developer/definitions/statistics.md#st-6)). An undefined value (no value, or NaN) loses to any
  value, and two undefined values draw, as a failed run in [GL-1](../developer/definitions/glicko2.md#gl-1). Win 1,
  draw ½, loss 0.
- So with k groups a view has R · |𝔅| · k(k − 1)/2 games, and every group
  plays R · |𝔅| · (k − 1) of them. Every block weighs the same whatever its
  number of runs, as every pair does in [GL-1](../developer/definitions/glicko2.md#gl-1).
- The draws come from numpy's default generator seeded with the caller's
  seed ([GL-3](../developer/definitions/glicko2.md#gl-3)), in a fixed order: the blocks in sorted order; within a block
  the pairs of groups {a, c} in name order, a before c; per pair, R
  positions for a and then R for c; a group's runs in a block ordered by run
  id. So the games do not depend on the order of the rows.
- Each view, for example each budget of a grid, is a tournament of its own,
  from a generator seeded with the same seed. Its games are those of a call
  on that budget's values alone, whatever other budgets the grid has, just as
  [ST-3](../developer/definitions/statistics.md#st-3) holds for the values. Since the blocks and the runs are the same at
  every budget of `get_aocc_sample`, the same runs meet in the same games at
  every budget (common random numbers): the ratings change along b only
  through the runs' values.

On raw runs (`get_tournament_ranking`) each run's value is the one [GL-1](../developer/definitions/glicko2.md#gl-1)
uses, its runtime at the target (fixed target) or its best value at the
budget (fixed budget) of its pair, and the target belongs to the block: the
blocks are the given block variables and the target. Without block
variables `get_tournament_ranking` stays [GL-1](../developer/definitions/glicko2.md#gl-1) exactly: one game per (function,
dimension) pair and target between every two groups that have runs there,
whether or not every group has.

### Elo next to Glicko-2

Glicko-2 and Elo rate the same tournament ([ST-13](../developer/definitions/statistics.md#st-13)). For the same values,
blocks, rounds and seed, `method="glicko2"` and `method="elo"` play the same
games: the games are drawn first, and Elo's order within a round ([GL-4](../developer/definitions/glicko2.md#gl-4)) is
drawn after them from the same generator. The two rating columns of the
Workbench's Rankings table are two readings of one set of games. Glicko-2
rates each round as one period ([GL-2](../developer/definitions/glicko2.md#gl-2), τ = 0.5 by default); Elo rates the
games one by one, from 1500 with K = 20, and its deviation is the spread of
each rating over the last 5 % of the rounds ([GL-4](../developer/definitions/glicko2.md#gl-4)).

### Ranks over a grid of budgets

Each ranking method gives every group a score at each budget b of a grid,
from the runs' values at b (the per-run AOCC of the cumulative grid, [ST-3](../developer/definitions/statistics.md#st-3)),
on the blocks every group has at b ([ST-14](../developer/definitions/statistics.md#st-14)):

| Method | Score of group g at b | Better |
|---|---|---|
| Glicko-2 | its rating from the tournament over blocks ([ST-12](../developer/definitions/statistics.md#st-12)) | higher |
| Elo | its rating from the same games ([ST-13](../developer/definitions/statistics.md#st-13)) | higher |
| DSC | the mean over the blocks of its DSC rank ([DS-4](../developer/definitions/dsc.md#ds-4) with a block in place of a problem, as in [ST-7](../developer/definitions/statistics.md#st-7)); the Friedman test of [ST-7](../developer/definitions/statistics.md#st-7) runs on these ranks | lower |
| Friedman | the mean over the blocks of the rank of its block value among the groups' block values in that block [Friedman1937, Demsar2006]: ties get the average rank, an undefined value ranks after the others ([EC-8](../developer/definitions/ecdf.md#ec-8)'s rule) | lower |

The **rank** of g at b is the position of its score among the groups' scores
at b: 1 for the best, and exactly equal scores share the average of their
positions. Each budget is ranked on its own, as a separate call on its values
would rank it (the tournaments are seeded per budget, [ST-12](../developer/definitions/statistics.md#st-12)), so the
Workbench computes the grid once and reads the ranks at b without
recomputing.

A run set that **stops early**, with runs whose budget B_i is below b, is
ranked at b on its runs' values as the sample defines them ([ST-15](../developer/definitions/statistics.md#st-15)). By
default a stopped run keeps its final quality ([ST-2](../developer/definitions/statistics.md#st-2)), so its AOCC up to b
tends towards that quality as b grows; with `stopped="restart"` it continues
on its chain of restarts ([ST-9](../developer/definitions/statistics.md#st-9)). The ranks carry the share of the group's
runs that stopped before b, so a view can mark those budgets (the design's
rule: shorter runs end visibly, never silently).

### Parameter sensitivity

Study parameters has one value y_j per configuration j = 1..N of one algorithm
(its measure over the problems in scope: AOCC, ERT or the final value) and the
parameters that vary. For a parameter p with values v, n_v configurations and
mean ȳ_v at each, the **share of variance explained by p's main effect** is

    S_p = Σ_v (n_v / N) (ȳ_v − ȳ)²  /  ( (1/N) Σ_j (y_j − ȳ)² ),

the correlation ratio η² of y on p ([ST-8](../developer/definitions/statistics.md#st-8)). On a **balanced full grid**, where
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
more than 1 ([ST-10](../developer/definitions/statistics.md#st-10)). By default S_p is still η², with a warning that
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

The values must be **finite** ([ST-11](../developer/definitions/statistics.md#st-11)): an ERT without success is +∞, and the
variance is then undefined. By default a measure that is not finite raises;
the option falls back to PAR-k ([RT-3](../developer/definitions/runtime.md#rt-3)) on a log10 scale for every
configuration, since ERTs of different configurations span orders of
magnitude and the variance of the raw values is dominated by the slowest.

Developer reference: [Workbench statistics](../developer/definitions/statistics.md), with
the decisions [ST-1](../developer/definitions/statistics.md#st-1) to [ST-15](../developer/definitions/statistics.md#st-15), the comparison with IOHanalyzer, and the test tolerance.
