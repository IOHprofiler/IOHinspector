# WP I36: Workbench rankings over blocks
Branch: wp/I36-block-rankings (stacked on wp/I34-workbench-statistics, #59)
Status: in progress

## Done
- step 1: definitions ST-12 to ST-15, Q-ST-4 to Q-ST-7 in statistics.md;
  Vargha2000 reference; glicko2.md and the definitions index link them.
- step 2: ranking.py: one tournament core (`_run_values`, `_tournament` on
  rows with blocks); `get_tournament_ranking(blocks=...)`; new
  `get_block_ratings`; tests/test_metrics/test_block_rankings.py (hand-played
  games). Comparison vs aaa027c (scratch/I36/compare.py): all 405 outputs of
  get_tournament_ranking/get_tournament_ratings bit-identical; the no-games
  errors are still ValueError with a clearer message.

## Next step
Step 3: `get_ranks_over_budget(sample, value, by, blocks, *, method, budget,
seed, rounds, tau, test, alpha, higher_is_better)` in metrics/ranking.py:
glicko2/elo via get_block_ratings(view=[budget]); dsc via get_dsc_ranking per
budget on _matched rows; friedman via get_blocks + get_rank_table(within);
score, rank (average ties), n_blocks, stopped share; tests.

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
