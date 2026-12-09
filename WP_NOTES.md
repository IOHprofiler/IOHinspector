# WP I36: Workbench rankings over blocks
Branch: wp/I36-block-rankings (stacked on wp/I34-workbench-statistics, #59)
Status: in progress

## Done
- step 1: definitions ST-12 to ST-15, Q-ST-4 to Q-ST-7 in statistics.md;
  Vargha2000 reference; glicko2.md and the definitions index link them.

## Next step
Step 2: in metrics/ranking.py, one tournament core on a per-run sample
(blocks sorted, pairs of groups in name order, runs by run id, `_play`);
`get_tournament_ranking` routes through it (blocks=None: GL-1 rule, groups
present per pair; blocks given: ST-4 common blocks, target in the block);
new `get_block_ratings(sample, value, by, blocks, *, view, seed, ...)`.

## Plan
1. Definitions in statistics.md (+ references, cross-link from glicko2.md).
2. `get_block_ratings(sample, value, by, blocks, *, view, seed, ...)` and
   `get_tournament_ranking(..., blocks=...)`, one tournament core; tests.
3. `get_ranks_over_budget(sample, value, by, blocks, *, budget, method, ...)`
   for glicko2, elo, dsc, friedman; tests.
4. Comparison against aaa027c (scratch/I36), full suite under memguard, ruff,
   CHANGELOG, FUNCTION_REFERENCE.

## Decisions
- Commit locally only; the controller pushes and opens the draft PR on #59.
- get_tournament_ratings (deprecated since 0.3.0, GL-4) gets no new options:
  its fid_vars are blocks already; successor is get_block_ratings(method="elo").
- Each view (budget) is its own tournament from the same seed: common random
  numbers, ratings at b equal a call at b alone.
- Ranks over the budget: friedman = mean classical rank of block values
  (get_rank_table(within=...)), dsc = mean DSC rank; Q-ST-6 asks.

## Open questions / Blocked
- Q-ST-4 to Q-ST-7 in statistics.md, for dvermetten (D6).
