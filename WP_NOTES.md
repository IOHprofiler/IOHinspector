# WP I36: Workbench rankings over blocks
Branch: wp/I36-block-rankings (stacked on wp/I34-workbench-statistics, #59)
Status: in progress

## Done
- (nothing committed yet)

## Next step
Step 1: definitions ST-12 to ST-15 and open questions Q-ST-4 to Q-ST-7 in
docs/definitions/statistics.md (tournament over blocks, Elo next to Glicko-2,
ranks over a grid of budgets, a set that stops early).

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

## Open questions / Blocked
- (see statistics.md, Q-ST-4 to Q-ST-7, once written)
