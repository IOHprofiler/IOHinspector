# WP I37: Workbench measures: the gaps W30 found
Branch: wp/I37-workbench-measures
Status: in progress

## Done
- step 1: definitions RT-7 (runtime.md), EC-11 (ecdf.md), TG-9 (targets.md),
  README rows, references (Efron1979, Efron1994, Davison1997, Fleming1986).

- step 2: `metrics.get_ert_over_pairs` (RT-7), tests in test_fixed_target.py;
  `ecdf._weights` takes a `stacklevel` (default unchanged).

## Next step
Step 3/5: `metrics.get_ecdf_band` in a new metrics/bootstrap.py (EC-11); split
`ecdf._restarted` into the inputs for `restarts.continued` and the call, so the
band can continue the resampled hits; tests in tests/test_metrics/test_bootstrap.py.

## Plan of commits
1. Definitions (RT-7, EC-11, TG-9, open questions Q-RT-3, Q-EC-5, Q-TG-3).
2. `metrics.get_ert_over_pairs` (RT-7) + tests.
3. `metrics.get_ecdf_band` (EC-11) + tests.
4. `targets.get_relative_targets` (TG-9) + tests.
5. CHANGELOG, FUNCTION_REFERENCE, comparison against main (scratch/I37), full suite.

## Decisions
- ERT over pairs: geometric mean of the per-pair ERTs over the common pairs
  (EC-2), +inf when a pair has no success, with n_solved; `aggregate`
  "arithmetic" and "pooled" as cheap alternatives.
- Band: stratified percentile bootstrap over runs within each run set, targets
  fixed, plug-in (restarts drawn from the resample, sampled as EC-7 with the same
  seed, so a replicate is get_ecdf on the resampled runs); per-set seed from
  (seed, the set's group and pair), runs indexed by final value then run id;
  type 7 quantiles; n_bootstrap 1000, level 0.9 (design), seed 0.
- Relative targets: level r in [0, 1] between the pair's default target bounds
  (TG-8 suite bounds, else the observed range of the data passed, TG-2/TG-3),
  log10 or linear, r = 0 the best end; levels k/(m-1) give get_ecdf_targets.

## Open questions / Blocked
- For the D6 review (dvermetten): Q-RT-3, Q-EC-5, Q-TG-3 (see the pages).
