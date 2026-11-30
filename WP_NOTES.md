# WP I34: Workbench statistics and measures
Branch: wp/I34-workbench-statistics
Status: ready for review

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
- step 5: CHANGELOG (Unreleased, 0.3.1), FUNCTION_REFERENCE.md; full suite
  under memguard: 1444 passed, 9 skipped (peak 2.3 GB).

## Next step
External only: the D6 review of `docs/definitions/statistics.md` and its
three open questions (dvermetten), and CI. Then **HUMAN**: release as 0.3.1
(plan step 5), or include in 0.4.0.

## Decisions
- The Friedman test of the design is DSC's omnibus on DSC ranks per block (the
  design's Rankings table and Statistics window say so); "against the best"
  picks the control with the lowest mean DSC rank from DS-7's post-hoc rows.
- Per-run AOCC carries stopped runs forward and flags them (ST-2); restarts
  are Q-ST-1.
- Sensitivity is implemented only on balanced full grids, where every
  candidate definition agrees; incomplete grids raise (Q-ST-2), and so do
  infinite values (Q-ST-3).
- Win-fraction ties are exact equality of block means, as CM-5 (the design
  prototype's 0.005 tolerance is illustrative).
- No new dependency.

## Open questions / Blocked
- Q-ST-1, Q-ST-2, Q-ST-3 in `docs/definitions/statistics.md`, for the D6
  review (dvermetten), each with options and a recommendation.
- Points to confirm there: pooled recorded parameters are block variables;
  Friedman on DSC ranks (not on the block values); ties for the best go to the
  first group in name order.
- Not in I34's list, for W11: tournament ratings (Glicko-2, Elo) on a per-run
  sample over blocks; `get_tournament_ranking` takes raw runs and targets.

## PR body

**I34: Workbench statistics and measures**

Definitions first, then the functions that the Workbench's Statistics view,
its Measures and Statistics windows, and Study parameters need (W11, W30).

Definitions: `docs/definitions/statistics.md` (new, ST-1 to ST-8), linked from
`docs/definitions/README.md`, with five new references. It builds on
`docs/definitions/ecdf.md` (EC-5, EC-7), `docs/definitions/comparisons.md`
(CM-1, CM-4, CM-5) and `docs/definitions/dsc.md` (DS-4, DS-6, DS-7).

New in `iohinspector.metrics`:

- `get_aocc_sample(data, budgets, ...)`: each run's AOCC up to each budget of
  a grid, exact, in one pass (ST-1 to ST-3). Its mean over a run set equals
  `get_ecdf_auc(continuous=True, stopped="carry_forward")` to 1e-12 (tested on
  `ioh040_min` and `ioh040_max`, linear and log axes). Runs that stopped
  before b carry forward and are flagged `stopped`.
- `get_blocks`, `get_block_tests`, `get_block_win_fractions` (ST-4 to ST-6):
  block values (the mean of the runs) on the blocks every group has, the share
  of blocks significantly better (one-sided KS, Holm per block) and win
  fractions over blocks (ties half); `view` for a grid of budgets.
- `get_dsc_posthoc(omnibus, control="best")` and
  `get_dsc_ranking(higher_is_better=True)`: Friedman on DSC ranks per block
  with post-hoc tests against the best (ST-7).
- `get_sensitivity(configurations, value, parameters)` (ST-8): the share of
  variance explained by each parameter's main effect on a balanced full grid,
  tested against an explicit two-way ANOVA.
- `get_rank_table(within=...)` ranks per block and budget.

Refactor: DSC's common-problem filter is now `utils.common_blocks`, shared
with the block functions.

Open questions for the D6 review (each with options and a recommendation on
the page): Q-ST-1, restarts in the per-run AOCC beyond a run's budget; Q-ST-2,
sensitivity on incomplete grids (raises for now); Q-ST-3, infinite measures in
the sensitivity (raises for now).

Tests: `pytest -q -n 4`: 1444 passed, 9 skipped. `ruff check src tests` is
clean; no new pyright findings.

Reviewer: dvermetten (D6: metric code and definitions).

🤖 Generated with [Claude Code](https://claude.com/claude-code)
