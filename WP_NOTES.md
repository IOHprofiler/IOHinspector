# WP I34: Workbench statistics and measures
Branch: wp/I34-workbench-statistics
Status: in progress

## Done
- step 1: definitions in `docs/definitions/statistics.md` (ST-1 to ST-8,
  Q-ST-1 to Q-ST-3), README rows, references (Friedman1937, Demsar2006,
  Sobol2001, Saltelli2008, Hutter2014, checked on Crossref / OpenAlex).
- step 2: `get_aocc_sample(data, budgets, targets, by, ...)` in
  `metrics/aocc.py`: per run and budget, one pass over a grid (asof join on
  each run's cumulated area); tests by hand and against `get_ecdf_auc`.
- step 3: `get_blocks`, `get_block_tests`, `get_block_win_fractions` in
  `metrics/stats.py` (CM-5's scoring shared as `_scores`), `view` for a grid
  of budgets; `get_rank_table(within=...)`; `dsc._common_problems` moved to
  `utils.common_blocks` and shared. Tests in `tests/test_metrics/test_blocks.py`.
- step 4: `get_dsc_ranking(higher_is_better=)`, `get_dsc_posthoc(control="best")`
  (ST-7); `get_sensitivity(configurations, value, parameters)` in
  `metrics/parameters.py` (ST-8), checked against an explicit two-way ANOVA.

## Next step
Step 5: CHANGELOG (Unreleased, for 0.3.1), FUNCTION_REFERENCE.md entries, full
test suite under memguard, then Status "ready for review" with the PR body.

## Plan
1. Definitions (done).
2. `get_aocc_sample` with a grid of budgets (done).
3. Blocks: `get_blocks`, `get_block_tests`, `get_block_win_fractions` in
   `metrics/stats.py`; `get_rank_table(within=...)`; `_common_problems` moved
   from `dsc.py` to `utils.py` and shared (done).
4. `get_dsc_ranking(higher_is_better=)`, `get_dsc_posthoc(control="best")`;
   `get_sensitivity` in `metrics/parameters.py` (done).
5. CHANGELOG (0.3.1), FUNCTION_REFERENCE, full suite under memguard.

## Decisions
- The Friedman test of the design is DSC's omnibus on DSC ranks per block (the
  design's Rankings table and Statistics window say so); "against the best"
  picks the control with the lowest mean DSC rank from DS-7's post-hoc rows.
- Per-run AOCC carries stopped runs forward and flags them (ST-2); restarts
  are Q-ST-1.
- Sensitivity is implemented only on balanced full grids, where every
  candidate definition agrees; incomplete grids raise (Q-ST-2).

## Open questions / Blocked
- Q-ST-1, Q-ST-2, Q-ST-3 in `docs/definitions/statistics.md`, for the D6
  review (dvermetten).
- Not in I34's list, for W11: tournament ratings (Glicko-2, Elo) on a per-run
  sample over blocks; `get_tournament_ranking` takes raw runs and targets.
