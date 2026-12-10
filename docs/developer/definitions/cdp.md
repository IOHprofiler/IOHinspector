# Cumulative difference: developer reference

This page is the developer part of [Cumulative difference](../../definitions/cdp.md): the decisions CD-1 to
CD-4, how IOHanalyzer and iohinspector 0.0.8 draw the plot, the questions answered in
review, the implementation and the test tolerance. Where the text below says "above", it
means the definitions on that page.

Status: **decided**. Reviewed by Diederick Vermetten (2026-11-06, IOHinspector#16).

## How IOHanalyzer implements it

- `generate_data.CDP` (`R/DataSetList.R` 1942–2001): only for one pair and
  two IDs; fixed target uses `get_RT_sample`, so failed runs are **NA**;
  fixed budget uses `get_FV_sample` and negates under maximisation; then
  `RVCompare::get_Y_AB_bounds_bootstrap(X_A, X_B, ignoreMinimumLengthCheck =
  TRUE, alpha, EPSILON = 1e-80, nOfBootstrapSamples = 1e3)`.
- RVCompare 0.1.8 (`R/RVCompare.R` 312–450) rejects NaN values only
  (`is.nan`, 316), so NA runtimes are passed on; how its rank routine treats
  them is not defined. The length check compares `length(n)` with `length(m)`
  of two scalars (353), so it never fires, and B is resampled with size n
  (378). The bootstrap uses no seed.
- The Shiny pages call `generate_data.CDP(..., isMinimizationProblem = ...)`
  (`inst/shiny-server/server/RTPMF.R:86`, `FCEPDF.R:81`), an argument the
  function does not have and cannot absorb (no `...`), so at HEAD 20e14e4
  these calls stop with "unused argument". Whether this already applied at
  the build the golden tests are pinned to (`caecada^`) is not confirmed.

## How iohinspector 0.0.8 implements it

No cumulative difference plot.

## Decisions

- **CD-1.**{ #cd-1 } Port RVCompare 0.1.8's bootstrap estimator as specified above,
  with a seed.
- **CD-2.**{ #cd-2 } Failed runs count as +∞ (the worst value), not NA.
- **CD-3.**{ #cd-3 } Unequal sample sizes: by default the larger sample is subsampled
  without replacement to the size of the smaller one, with the caller's seed.
  The user is always told: the view and the download state both original
  sizes, the size used and which runs were dropped (`run_id`s). `subsample=False`
  restores the error with a clear message. Decided in review (Diederick Vermetten, 2026-11-06).
- **CD-4.**{ #cd-4 } ε defaults to 1e-80 as in IOHanalyzer.

## Questions answered in review

- Q-CD-1 (subsample unequal run counts): yes, subsample by default, and show
  it to the user. See CD-3.

Default chosen where the review left a detail open: the subsample is drawn
by seed from the larger set only (the smaller set is used whole); repeated
subsamples are not offered.

## Implementation

`iohinspector.metrics`, in `metrics/cdp.py`:

- `cumulative_difference(x_a, x_b, *, alpha=0.05, epsilon=1e-80,
  n_bootstrap=1000, seed=None)`: RVCompare 0.1.8's estimator (CD-1) on two
  equally large samples, smaller is better, vectorised over the bootstrap
  samples. Infinite values tie with each other (CD-2); NaN is rejected. Returns
  `p` and `y_a`, `y_b`, `diff` with their `_lower` and `_upper` bands.
- `get_cumulative_difference(data, *, target=None, budget=None, by, maximization,
  subsample=True, seed=None, ...)`: one (function, dimension) pair, `by` makes
  exactly two groups (A first in sorted order). Fixed target: runtimes, a failed
  run is `inf` (CD-2). Fixed budget: the best value at the budget, negated when
  maximising; a run with no evaluation yet at the budget (AL-5) is `inf` too.
  Unequal groups: the larger is subsampled with the seed and a warning names the
  sizes (CD-3). The result has `curves` and `runs`: every run with its group,
  sample value and `used`, so the view and the download can state the original
  sizes, the size used and the `run_id`s left out.

RVCompare's code is CC0, so it is ported directly.

## Test tolerance

With the observed samples (the first "bootstrap" sample) the estimates
Y_A, Y_B and the difference must match RVCompare to 1e-12. Bands depend on the
random stream and are compared as distributions: the band edges from 1000
seeded bootstraps must lie within 0.02 of RVCompare's for Y_A and Y_B, and
within 0.04 for the difference, whose band varies about twice as much between
seeds (up to 0.037 between two of our own seeds). The golden fixtures have 5
runs per algorithm, too few for their bands to be compared across random streams,
so only their estimates are compared (to 1e-12); the bands are compared on
`tests/golden/rvcompare/`, RVCompare itself on two samples of 100 values.
