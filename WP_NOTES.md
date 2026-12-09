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
  the missing cells predicted by a random forest. Done.
- 6c Q-ST-3: get_sensitivity(fallback=...) for infinite values: the fallback
  column (PAR-k) on a log10 scale; refusing stays the default. Done.
- 6d statistics.md decisions, CHANGELOG.md, FUNCTION_REFERENCE.md. Done.

## Next step
Run the full suite through memguard and ruff; then delete WP_NOTES.md in a
final commit (the controller pushes and re-requests the D6 review).

## Decisions
- ST-9 (6a): FB-6's procedure (uniform draws with replacement from the run
  set, the set's best runs never restarted and ending a chain), with one
  random stream per run, default_rng([seed, run_id]), instead of FB-6's one
  shared stream. So a run's chain depends neither on the grid of budgets (ST-3
  holds with restarts) nor on the other run sets in the data, and positions in
  a set are by run id (R1-B1). B_i is evals_used, else the last logged
  evaluation, as for the ECDF restarts (EC-7). stopped="restart_exact" (the
  expected value, option (c)) is refused: the review said it is not needed.
- ST-10 (6b): incomplete="forest" decomposes the full grid of the observed
  values under the uniform distribution over its cells, a cell's
  configurations weighing equally within it, each missing cell predicted once
  by sklearn's RandomForestRegressor (TREES = 100, random_state=seed, fitted on
  the configurations in one sorted order; numeric and boolean parameters as
  numbers, others one-hot). On a balanced full grid this is ST-8 exactly, so
  both options take the same path there; with repeats the spread between them
  stays in the remainder, as in ST-8. Grids above MAX_CELLS (1e6) cells raise.
- scikit-learn is now a direct dependency: it is installed with every install
  already (skelo requires it), plots/attractor_network.py imports it too, and
  relying on a transitive dependency would break if skelo dropped it. It is
  imported lazily inside _forest only because the import is slow.
- get_sensitivity sums in one order (rows sorted by parameter values and
  value, numpy bincount) instead of polars group_by in hash order: before, the
  shares changed in the last bits (up to 6e-16 relative) from process to
  process. It also failed with a DuplicateError on parameters named "n" or "d"
  (its internal column names); fixed.
- ST-11 (6c): get_sensitivity(fallback=column) takes the fallback's values
  (the caller's PAR-k, e.g. par_10 of aggregate_running_time per
  configuration): get_sensitivity has one value per configuration, not the
  runs, so it cannot compute PAR-k itself. The fallback is used for every
  configuration (never mixed with the measure) whenever the measure is not
  finite everywhere (inf, NaN or null), on a log10 scale, with a warning; it
  must be finite and positive.
- The changelog heading is "Unreleased (0.4.0)", not 0.3.1 (user,
  2026-12-09: no 0.3.1).
- The three "points to confirm" of the first proposal (pooled parameters as
  block variables, Friedman on DSC ranks, ties for the best) were not
  answered by the review; they stay for its second round.
- Default paths are checked against the branch before step 6 (169ca32) with a
  throwaway script in /home/jacob/code/ioh-work/scratch/I34 (compare.py):
  get_aocc_sample and get_sensitivity are new in I34, so origin/main has none.

## Open questions / Blocked
- none
