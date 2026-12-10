# Workbench statistics: developer reference

This page is the developer part of [Workbench statistics](../../definitions/statistics.md): the decisions ST-1
to ST-15, how IOHanalyzer relates to these statistics, the questions answered in review and
decided by the maintainers, the points the maintainers confirmed, the implementation and the
test tolerance. Where the text below says "above", it means the definitions on that page.

Status: **decided**. Diederick Vermetten's review of IOHinspector#59
(2026-12-01) answered Q-ST-1 to Q-ST-3 (ST-9 to ST-11); the maintainers decided
Q-ST-4 to Q-ST-7 and the points to confirm on 2026-12-09, with the recommended
defaults.

## How IOHanalyzer implements it

IOHanalyzer has none of these: no per-run AOCC, no blocks, no Friedman test
outside DSC (which it calls as a web service, [dsc](../../definitions/dsc.md)) and no parameter
sensitivity.

Its tournament, `glicko2_ranking` (`R/stats.R` 595–717, see
[glicko2](../../definitions/glicko2.md)), plays on the (function, dimension) pairs only, on the
raw runs at one target or budget per pair, unseeded; there are no blocks and
no per-run values. Its only ranks are those of the aggregated plots
(`Plot.RT.Aggregated` and `Plot.FV.Aggregated` with `use_rank = TRUE`):
`generate_data.Aggr` (`R/DataSetList.R` 1717) ranks the ERT or the expected
value of each algorithm per function and dimension with data.table's `frank`
(the average rank for ties, a missing value last), at one target or budget
per pair. Nothing is ranked over a grid of budgets.

## Decisions

- **ST-1.**{ #st-1 } Each run's AOCC up to b is EC-5's normalised area under its own
  quality q_i over [b_lo, b], with `get_ecdf_auc`'s options; q_i = 0 before
  the first logged evaluation. Its mean over a run set is EC-5's AOCC with
  `stopped="carry_forward"`.
- **ST-2.**{ #st-2 } A run that stopped before b (B_i < b) keeps its final quality
  (carried forward) by default, and the sample flags it (`stopped`), as AL-9
  flags fixed-budget rows. Restarts are the option ST-9. The Workbench's
  default b is the largest budget every shown run reaches (design section 12),
  where no run has stopped, so the choice matters only beyond it.
- **ST-3.**{ #st-3 } The cumulative AOCC over a grid of budgets is the same value,
  exact at each grid budget.
- **ST-4.**{ #st-4 } Blocks: the block variables are the Scope variables that are not
  Groups, not One value, and not Instance while it is Pooled; a block value is
  the mean of its runs' values; only blocks every group has are compared, with
  a warning naming the others. iohinspector takes the group columns (`by`) and
  the block columns (`blocks`, default the pair); the website maps the roles.
- **ST-5.**{ #st-5 } Share of blocks significantly better: one-sided KS per block on the
  runs' values, Holm per block over the ordered pairs of groups, α = 0.01 by
  default, averaged over the common blocks.
- **ST-6.**{ #st-6 } Win fractions over blocks: block means compared, ties (exact
  equality) count half, mean over the common blocks.
- **ST-7.**{ #st-7 } Friedman and post-hoc against the best: DSC ranks per block, the
  Friedman omnibus test (Wilcoxon for two groups), post-hoc z-tests of the
  others against the group with the lowest mean rank, Holm over k − 1. Ties
  for the lowest mean rank go to the first group in name order.
- **ST-8.**{ #st-8 } Sensitivity: S_p, the share of the variance explained by p's main
  effect, on a balanced full grid, with 1 − Σ S_p the share of interactions;
  undefined (null) when every value is equal. Other grids: ST-10; values
  that are not finite: ST-11.
- **ST-9.**{ #st-9 } Q-ST-1, answered in review (Diederick Vermetten, 2026-12-01):
  carry forward (ST-2) stays the default; one seeded chain of simulated restarts
  per run is an option (`stopped="restart"`, `seed`), FB-6's procedure with
  one random stream per run, seeded with (seed, run id). The expected value
  over restarts and leaving stopped runs out are not offered, since the
  comparisons work on per-run values.
- **ST-10.**{ #st-10 } Q-ST-2, answered in review (Diederick Vermetten, 2026-12-01): on
  a grid that is not balanced and full, η² with a warning that the main effects
  are confounded is the default (`incomplete="eta2"`); functional ANOVA over
  the full grid, the missing cells predicted by a random forest
  [Hutter2014], is the option (`incomplete="forest"`, 100 trees, `seed`). On
  a balanced full grid both are ST-8.
- **ST-11.**{ #st-11 } Q-ST-3, answered in review (Diederick Vermetten, 2026-12-01):
  values that are not finite are refused by default; the option falls back
  to PAR-k (RT-3) on a log10 scale (`fallback`, a column of PAR-k values),
  for every configuration, with a warning.
- **ST-12.**{ #st-12 } Tournament over blocks: GL-1 on the common blocks (ST-4)
  and the runs' values. Per round, block and unordered pair of groups, one
  game between one run of each, drawn uniformly with replacement; the better
  value wins, exact equality draws, an undefined value loses and two draw. R
  rounds (25 by default), each one Glicko-2 rating period. The draws are
  seeded and visit the blocks in sorted order, the pairs of groups in name
  order and the runs by run id; each view (budget) is a tournament of its
  own from the same seed. On raw runs the target belongs to the block;
  without block variables `get_tournament_ranking` is GL-1 unchanged.
  Decided: Q-ST-4 (a) and Q-ST-5 (a) (maintainers, 2026-12-09).
- **ST-13.**{ #st-13 } Elo next to Glicko-2: for the same values, blocks, rounds
  and seed both methods rate the same games; Elo's order within a round is
  drawn after the games (GL-4).
- **ST-14.**{ #st-14 } Ranks over a grid of budgets: per budget, each group's
  score is its Glicko-2 or Elo rating (higher is better), its mean DSC rank
  or its mean Friedman rank of the block values (lower is better), on the
  blocks every group has at that budget; its rank is the position of the
  score among the groups', 1 the best, ties the average position. Every
  budget is ranked as a separate call would rank it. Decided: Q-ST-6 (a)
  (maintainers, 2026-12-09).
- **ST-15.**{ #st-15 } A run set that stops early is ranked on its runs' values
  as the sample defines them: carried forward by default (ST-2), or its
  chains of restarts (ST-9). The ranks report the share of its runs that
  stopped before b. Decided: Q-ST-7 (a) (maintainers, 2026-12-09).

## Questions answered in review

Diederick Vermetten's review of IOHinspector#59 (2026-12-01) answered the
first three questions.

- **Q-ST-1. Runs that stopped before b.**{ #q-st-1 } Options: (a) carry the final
  quality forward; (b) one seeded chain of simulated restarts per run, as
  FB-6; (c) each run's expected value over restarts (EC-7); (d) leave such
  runs out. Answer: (a) as the default and (b) as an option; (c) and (d) are
  generally not needed, since the comparisons are on per-run values. See
  ST-2, ST-9.
- **Q-ST-2. Sensitivity on an incomplete grid.**{ #q-st-2 } Options: (a) η² with
  interactions max(0, 1 − Σ S_p); (b) refuse; (c) functional ANOVA over the
  full grid, the missing cells predicted by a model such as the random forest
  of [Hutter2014]; (d) η² on the largest full sub-grid. Answer: (a) as the
  default, (c) as an option. See ST-10.
- **Q-ST-3. Infinite measures in the sensitivity.**{ #q-st-3 } Options: (a) PAR-k in
  place of ERT, on a log10 scale; (b) log10 of the ERT, failures left out;
  (c) refuse. Answer: (c) as the default, with an option to fall back to (a).
  See ST-11.

## Questions decided by the maintainers

The maintainers chose the default of each on 2026-12-09, in place of a second
round of review; the defaults are implemented and tested, the alternatives are
not.

- **Q-ST-4. Which runs meet in a game over blocks.**{ #q-st-4 } Options: (a) one run of
  each group, drawn at random from its runs in the block for every game
  (GL-1 with a block in place of a pair); (b) the block values (the means of
  the runs, ST-4) meet, so a block gives the same result in every round: the
  games hold no more than the win fractions (ST-6), and the rounds and the
  seed have no use; (c) one game per block and round
  whose score is the expected score of (a), P(a's run is better) + ½ P(equal),
  the Vargha–Delaney A of the two samples [Vargha2000]: no random draws and no
  seed, at the price of fractional scores, which the Glicko-2 and Elo updates
  take as they are but which are neither wins, draws nor losses. Default
  (a): the Workbench's Rankings settings (25 rounds, seed 1) assume random
  games, and (a) is the game of GL-1 on raw runs.
- **Q-ST-5. The number of games.**{ #q-st-5 } Options: (a) one game per round, block
  and pair of groups, so the number of games, and with it the confidence of
  the ratings (the Glicko-2 deviation), grows with the number of blocks: a
  block per instance instead of per pair, with 15 instances, gives 15 times
  as many games; (b) a fixed number of games per round and pair of groups,
  each on a block drawn at random, so the deviations do not depend on how
  finely the Scope roles cut the blocks. Default (a), as GL-1, where every
  pair and target adds games.
- **Q-ST-6. The Friedman ranks over the budget.**{ #q-st-6 } Options: (a) the classical
  Friedman ranks [Friedman1937, Demsar2006] of the block values, which
  differ from the DSC ranks only where DSC finds groups equal on a block
  (they then share a rank); (b) the DSC ranks, on which ST-7's
  Friedman test runs, so `friedman` and `dsc` give the same ranks and one of
  them can go. Default (a): four methods that can disagree. This is the
  same choice as the second confirmed point below, for the test itself.
- **Q-ST-7. A set that stops early, over the budget.**{ #q-st-7 } Options: (a) ranked
  on its runs' values as the sample defines them (carried forward, or
  restarted with ST-9), with the share of its runs that stopped; (b) left out
  of the ranks at the budgets beyond the first of its runs to stop, so its
  line ends there (with × in the view); (c) ranked last at those budgets;
  (d) the grid ends at the largest budget every shown run reaches, the
  Workbench's default b. Default (a): no group leaves the ranks, the values
  are the ones every other statistic uses (ST-2), and the share lets the
  view mark the budgets beyond.

## Points confirmed by the maintainers

Decided here, following the design; confirmed by the maintainers on 2026-12-09:

- Recorded parameters that are Pooled are block variables (matched, never
  combined), like every other pooled variable in Statistics except Instance.
- The Friedman test runs on DSC ranks, as the design's Rankings table and
  Statistics window say. The classical alternative ranks the block values
  themselves [Demsar2006]; `get_dsc_omnibus` would run it unchanged on such
  ranks.
- Ties for the best mean rank go to the first group in name order.
- Every budget of a grid plays its tournament from the same seed (ST-12), so
  the same runs meet at every budget and the ratings at b do not depend on
  the grid. One random stream over the whole grid would make the ratings at
  b depend on the other budgets of the grid.
- `get_tournament_ranking(blocks=...)` keeps only the blocks every group has
  (ST-4), while without blocks it stays GL-1, which plays every pair of
  groups wherever both have runs. So `blocks=["function_id", "dimension"]`
  gives the same games as no blocks only when every group has every pair.
- The deprecated `get_tournament_ratings` (iohinspector 0.0.8's Elo, GL-4)
  gets no block options: its `fid_vars` are its blocks already, and its
  successor on a column of per-run values is `get_block_ratings(sample,
  value, by, blocks, method="elo", seed=...)`.

## Implementation: per-run AOCC, blocks and sensitivity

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

## Implementation: rankings over blocks

In `metrics/ranking.py`, on the tournament of `get_tournament_ranking` and the
rating updates `glicko2` and `elo` of [glicko2](../../definitions/glicko2.md):

- One tournament core plays GL-1 and ST-12: the runs' values (oriented so
  that smaller is better, an undefined value as +∞, so two of them draw)
  sorted by block, group and run id, `_play`'s draws per block, and the game
  list rated by `glicko2` or `elo` (`_rate`). `get_tournament_ranking` without
  blocks goes through it too, and gives the same bits as the earlier code on
  the test fixtures (both methods, both perspectives, one or several targets per
  pair, missing pairs, several seeds).
- `get_block_ratings(sample, value, by, blocks, *, view=(), seed,
  method="glicko2", rounds=25, tau=0.5, higher_is_better=False)`: the
  tournament over blocks (ST-12, ST-13) on any table with one value per run
  and a `run_id`, such as `get_aocc_sample`'s, per `view` (for example
  `budget`), each view from `numpy.random.default_rng(seed)`. It keeps the
  blocks every group has with `get_blocks`' rule and warning (ST-4) and
  reports them as `n_blocks`.
- `get_tournament_ranking(..., blocks=None)`: with block variables, the
  games are played on the blocks of the runs' runtimes or values at their
  pair's targets, the target part of the block (ST-12); without, GL-1 as
  before. A tournament without a game raises `ValueError`.
- `get_ranks_over_budget(sample, value, by, blocks, *, method, budget="budget",
  seed=None, rounds=25, tau=0.5, test="AD", alpha=0.05,
  higher_is_better=False)`: per budget, each group's `score` and `rank` for
  `method` `"glicko2"`, `"elo"`, `"dsc"` or `"friedman"` (ST-14), with
  `n_blocks` and, when the sample has `stopped`, the share of the group's
  runs in the common blocks that stopped (ST-15). The tournaments are
  `get_block_ratings` with the budget as view; DSC is `get_dsc_ranking` per
  budget, which needs at least two runs per group and block (DS-10);
  Friedman is `get_blocks` and `get_rank_table(within=[budget, *blocks])`.
  On 10 groups, 120 pairs of 15 runs and 20 budgets it takes about 0.1 s
  (Friedman), 3 s (Glicko-2, Elo) and 16 s (DSC, its AD tests).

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

The rankings over blocks and over the budget are checked exactly. The tournaments over blocks are
compared with games played by hand from ST-12's order of draws: the game list,
the records (games, wins, draws, losses) and the ratings, which are `glicko2`
or `elo` on that list, Elo in the order drawn after the games (GL-4), agree
bit for bit; so do a case whose games do not depend on the draws (every
outcome fixed, undefined values included), any order of the rows, each
budget of a grid against a call on that budget alone, and a budget whose
values keep every order of another's (the same ratings, common random
numbers). The Friedman scores and ranks over the budget are checked against
ranks computed by hand, ties included; the DSC scores against
`get_dsc_ranking` on each budget alone, and against the Friedman scores where
every pair of groups differs and on a case where DSC finds two groups equal.
