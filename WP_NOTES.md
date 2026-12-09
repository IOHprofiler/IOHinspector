# WP I34: Workbench statistics and measures
Branch: wp/I34-workbench-statistics
Status: in progress (step 6, the answers of the D6 review of #59)

## Done
- steps 1 to 5: definitions ST-1 to ST-8, get_aocc_sample, blocks, Friedman
  post-hoc against the best, get_sensitivity, changelog (commits a3026cf to
  0660a46; WP_NOTES removed in 169ca32 when the PR went up).

## Step 6: the D6 review (dvermetten, 2026-12-01, changes requested)
- 6a Q-ST-1: get_aocc_sample(stopped="restart", seed=0), one seeded chain of
  simulated restarts per run; carry forward stays the default. Done.
- 6b Q-ST-2: get_sensitivity on an incomplete grid: η² with a warning by
  default; incomplete="forest" for functional ANOVA over the full grid with
  the missing cells predicted by a random forest.
- 6c Q-ST-3: get_sensitivity(fallback=...) for infinite values: the fallback
  column (PAR-k) on a log10 scale; refusing stays the default.
- 6d statistics.md decisions, CHANGELOG.md, FUNCTION_REFERENCE.md.

## Next step
6b: get_sensitivity(incomplete=...) in metrics/parameters.py, with tests in
tests/test_metrics/test_parameters.py.

## Decisions
- ST-9 (6a): FB-6's procedure (uniform draws with replacement from the run
  set, the set's best runs never restarted and ending a chain), with one
  random stream per run, default_rng([seed, run_id]), instead of FB-6's one
  shared stream. So a run's chain depends neither on the grid of budgets (ST-3
  holds with restarts) nor on the other run sets in the data, and positions in
  a set are by run id (R1-B1). B_i is evals_used, else the last logged
  evaluation, as for the ECDF restarts (EC-7). stopped="restart_exact" (the
  expected value, option (c)) is refused: the review said it is not needed.
- Default paths are checked against the branch before step 6 (169ca32) with a
  throwaway script in /home/jacob/code/ioh-work/scratch/I34 (compare.py):
  get_aocc_sample and get_sensitivity are new in I34, so origin/main has none.

## Open questions / Blocked
- none
