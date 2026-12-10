# Deep Statistical Comparison: developer reference

This page is the developer part of [Deep Statistical Comparison](../../definitions/dsc.md): the decisions DS-1
to DS-14, IOHanalyzer's defects in the data preparation, the service interface as
IOHanalyzer uses it, the implementation, the differences, the minimal decisions where the
sources leave a point open, the optional recordings, the questions answered and the test
tolerance. Where the text below says "above", it means the definitions on that page. "This
page" means the definition and this developer part together.

Status: **decided**. Statements in the "Settled" lists follow from the sources named next to them. The points
the 2020 paper and the service documentation left open, DQ-1 to DQ-21, are
now closed: most from the DSCTool core library [dsc-core] and the public
example of [Eftimov2020] section 5, the rest by a decision marked
"(minimal)", which covers what IOHanalyzer does with DSC and nothing more.
Two points can still be checked against the live service (see "Optional
recordings"); without them, this page is the reference.

## Defects in IOHanalyzer's preparation

- For IOHexperimenter JSON data `maxRT` is a single number
  ([runtime](../../definitions/runtime.md)), and `budgets[is.na(data)]` then indexes a length-1
  vector with a logical vector, which yields NA. PAR-1 and PAR-10 therefore
  leave the NA values in place for all JSON data, and the service call fails
  (checked in R 4.3.3: `budgets <- 100; data <- c(5, NA, 7, NA);
  data[is.na(data)] <- budgets[is.na(data)]` leaves `5 NA 7 NA`).
- When no run succeeds, the function's documentation promises "nr_runs *
  budget" (`R/stats.R:993`), but the code uses `sum(attr(ds, 'maxRT'))`
  (940). For JSON data that is one budget, the largest logged evaluation
  (`R/readFiles.R:1638`), not n budgets.
- Defect B1: when no targets are given, `convert_to_dsc_compliant` passes its
  fixed-target `which = 'by_RT'` to `get_target_dt` (912), which returns
  budgets; the Shiny runtime page does the same explicitly
  (`inst/shiny-server/server/RT_DSCinterface.R:200`). See
  [targets](../../definitions/targets.md).
- An algorithm that lacks a (function, dimension) pair gets a shorter problem
  list, which the service then pairs by position (above).

## Service interface as IOHanalyzer uses it

All endpoints take and return JSON by POST, with HTTP Basic
authentication after registration at `manage/user` ([DSCTool2022] pp. 2–3;
IOHanalyzer's `register_DSC`, `R/stats.R` 787–833). Every response wraps its
fields in `result`, next to a top-level `success`. IOHanalyzer reads only
`result` (`R/stats.R` 1036, 1079, 1134) and treats NULL as a failure
(`RT_DSCinterface.R` 15–19). In the tables below, rows marked → are response
fields inside `result`. Line numbers without a file refer to the last file
named above them in the same column.

Base URLs. IOHanalyzer uses `https://ws.ijs.si:8443/dsc-1.5/service/`
(`R/stats.R` 795, 1014, 1061, 1115). [DSCTool2022] p. 2 gives
`https://ws.ijs.si/dsc/service/` for the latest version and
`https://ws.ijs.si/dsc/1.5/service/` for v1.5. [Eftimov2020] p. 5 gives the
v1.4 URL on port 8443. On 10 November 2026 an empty, unauthenticated POST to
`rank` under each of the three base URLs answered HTTP 401: the service is
up and needs an account.

### `rank` ([DSCTool2022] pp. 3–4)

| Field | Meaning | IOHanalyzer |
|---|---|---|
| `method.name` | `"KS"` or `"AD"` | default AD (`ui/DSC_interface.R` 180–182; `R/stats.R` 1019) |
| `method.alpha` | level of the pairwise tests | default 0.05 (157–159) |
| `epsilon` | pDSC threshold; > 0 switches pDSC on | default 0 (160–162) |
| `monte_carlo_iterations` | permutations; > 0 selects Monte Carlo pDSC | default 0 (170–172) |
| `data[].algorithm` | algorithm name | data set ID |
| `data[].problems[].name` | problem name | `F{funcId}_{DIM}D` |
| `data[].problems[].data` | the sample, doubles | step 1 |
| → `valid_methods` | omnibus test names, or the "not enough problems" message | omnibus choices (`RT_DSCinterface.R` 20–21) |
| → `ranked_matrix[]` | `{problem, result: [{algorithm, rank}]}`, rank a double | passed to `omnibus`; PerformViz plot (`R/plotDataSetList.R:2207`); rank table (`RT_DSCinterface.R` 39–55) |
| → `number_algorithms` | number of algorithms ranked | passed to `omnibus` |
| → `parametric_tests` | whether a parametric omnibus test is eligible | passed to `omnibus` |

### `omnibus` ([DSCTool2022] pp. 6–7)

| Field | Meaning | IOHanalyzer |
|---|---|---|
| `method.name` | one of `valid_methods` | user choice, default the first (`R/stats.R` 1057–1060) |
| `method.alpha` | level of the omnibus test | default 0.05 (`ui/DSC_interface.R` 230–232) |
| `ranked_matrix`, `number_algorithms`, `parametric_tests` | copied from the rank response | copied (`R/stats.R` 1062–1067) |
| → `message` | whether the null hypothesis was rejected | shown with the p-value (`RT_DSCinterface.R:92`) |
| → `p_value` | p-value | shown |
| → `t` | statistic, 0 if none | not read |
| → `method` | the test used | not read |
| → `algorithm_means[]` | `{algorithm, mean}` | passed to `posthoc` |

### `posthoc` ([DSCTool2022] pp. 7–9)

| Field | Meaning | IOHanalyzer |
|---|---|---|
| `method.name` | `"friedman"` or `"friedman-aligned-rank"`, matching the omnibus test | user choice, default `friedman`, independent of the omnibus choice (`ui/DSC_interface.R` 253–255) |
| `method.alpha` | level | default 0.05 (259–261) |
| `algorithm_means` | from the omnibus response | copied |
| `n` | number of problems | rows of the target table (`RT_DSCinterface.R:107`) |
| `k` | number of algorithms | number of selected IDs (106) |
| `base_algorithm` | the control | each algorithm in turn (105–110); R default the first in `algorithm_means` (`R/stats.R:1112`) |
| → `adjusted_p_values[]` | `ZValue`, `UnadjustedPValue`, `Holm`, `Hochberg`, each `{name, algorithms: [{algorithm, value}]}` | read by position, not by name, into columns z, unadjusted P, Holm, Hochberg (`RT_DSCinterface.R` 112–124) |

The Shiny post-hoc view builds a k × k matrix from the k calls, using the
correction the user picks (Holm by default, `ui/DSC_interface.R` 256–258),
and marks p ≤ α (`RT_DSCinterface.R` 138–157; see DQ-19).

## How iohinspector implements it

iohinspector 0.0.8 had no DSC. Since 0.3.0, `iohinspector.metrics` computes it
locally (`metrics/dsc.py`), one function per step:

- `get_dsc_sample(data, *, perspective, targets, by, na, k, maximization)`:
  step 1 with DS-2 and DS-3. `na="par"` (default, k = 10), `"ert"` or
  `"remove"`; default targets from `get_target_dt` (TG-4).
- `get_dsc_ranking(sample, *, by, problem, test, alpha, epsilon,
  monte_carlo_iterations, seed)`: step 2 and practical DSC, returning
  `DscRanking` (`ranked_matrix`, `number_algorithms`, `valid_methods`,
  `parametric_tests`, `dropped_problems`). An algorithm is a group of `by`
  (any [descriptors](../../guide/data-model.md#descriptors)); a problem is a group of `problem`, by default (function, dimension).
- `get_dsc_omnibus(ranking, *, method, alpha)`: step 3, returning
  `DscOmnibus` (`method`, `message`, `p_value`, `t`, `algorithm_means`, `n`).
- `get_dsc_posthoc(omnibus)`: step 4 for every algorithm as control, returning
  `DscPosthoc` with the omnibus result, the post-hoc `method` and
  `adjusted_p_values`: the control's `by` columns, the other algorithm's with
  the suffix `_vs`, and `ZValue`, `UnadjustedPValue`, `Holm`, `Hochberg`.

Details this page left to the implementation:

- The limiting AD distribution F of DS-9 is the approximation `ADinf` of
  [Marsaglia2004], accurate to about 2e-6.
- The Monte Carlo median of DS-11 is the upper median of the I p-values (the
  middle one when I is odd, the larger of the two middle ones when I is even),
  so that a pair differs exactly when more than half of the iterations say so.
- `message` is the service's "The null hypothesis is rejected." or, by
  analogy, "The null hypothesis is not rejected.".
- With fewer than two problems (DS-14), `valid_methods` is empty and the
  omnibus call fails with the service's message "Not enough problems for
  multiple-problem analysis!".
- k > 4 algorithms gives a warning (DS-4); samples are taken in the given run
  order for the sequential pDSC (`get_dsc_sample` sorts by `run_id`).

Tests: `tests/test_metrics/test_dsc.py`. The [DSCExample] test downloads the
files from the Wayback Machine and is skipped offline; the numbers cited on
this page are tested without the network.

## Differences

IOHanalyzer against this specification:

- PAR-1 and PAR-10 leave NA for JSON data, and the ERT fallback is one
  budget instead of n budgets for JSON data (step 1).
- Default targets swapped (B1).
- The post-hoc method is chosen independently of the omnibus test, which
  [DSCTool2022] p. 8 rules out, and the post-hoc runs whether or not the
  omnibus test rejects. The service does not object (DQ-21).
- `n` is the number of rows of the target table, not the number of problems
  in the ranked matrix. They differ when an algorithm lacks a problem, and
  then the service also pairs the remaining problems wrongly (step 1).
- The "not enough problems" message is offered as an omnibus choice
  (`RT_DSCinterface.R` 20–21) and then sent as a method name.
- The `epsilon` parameter is documented as being for "eDSC"
  (`R/stats.R:983`). In the sources ε belongs to pDSC, and eDSC is the
  multivariate service ([Eftimov2020] p. 4).

iohinspector against the service (all deliberate):

- KS ties are not jittered (DS-9). The ranks of [DSCExample] are unchanged.
- AD p-values come from the limit distribution instead of the interpolated
  table (DS-9): decisions can differ only when p is within about 2 % of
  α / m.
- Groups are ordered by the mean of their members' means, not by an
  arbitrary member's mean (DS-10).
- Samples with fewer than two values are refused; identical samples have
  p = 1 by rule (DS-10).
- Monte Carlo pDSC uses the median rule and a seed (DS-11).
- `parametric_tests` is always false; no paired t-test or ANOVA (DS-12).
- Problems are matched by name, not position (DS-2).

## Decisions

- **DS-1.**{ #ds-1 } iohinspector implements DSC locally (no network).
- **DS-2. Inputs.**{ #ds-2 } As step 1, with the run's budget taken from run metadata
  (fixing the PAR-1/PAR-10 NA defect), fixed-budget values oriented so that
  smaller is better, and default targets from TG-4 (B1 not ported). A
  fixed-budget run without a value at the budget (the budget is below its
  first evaluation) is an error that names the problem, instead of an NA
  sent to the ranking. Only problems that every algorithm has enter the
  analysis, matched by name, and the dropped problems are reported, because
  the omnibus tests are tests for paired samples ([Eftimov2020] Fig. 1,
  p. 5).
- **DS-3. Missing values.**{ #ds-3 } Options PAR-k, ERT and Remove-na. PAR-k is the one
  definition of [runtime](../../definitions/runtime.md) (RT-3): a failed run counts as k · κ, with
  one cutoff κ per run set (the budget cap C, otherwise max_i B_i from run
  metadata). k is user-customisable and its default is 10, so the default is
  PAR-10 as in Shiny and as in the runtime summary. IOHanalyzer's two fixed
  options PAR-1 and PAR-10 are the cases k = 1 and k = 10; they differ from
  IOHanalyzer's client only where budgets differ between runs of a set, because
  the client charges each run its own budget. The two PAR-k conventions are
  unified. Decided in review (Diederick Vermetten, 2026-11-06). When no run
  succeeds, the ERT option uses the sum of the runs' budgets, as
  IOHanalyzer's documentation states, also for JSON data.
- **DS-4. Ranking.**{ #ds-4 } Step 2 as settled: all pairs, KS or AD (default AD,
  α = 0.05, as in Shiny), p ≥ α / m means equal, the equivalence check, mean
  order and average-position ranks, with the tests of DS-9 and the edge cases
  of DS-10. iohinspector warns when k > 4 ([Eftimov2020] p. 6) but does not
  refuse.
- **DS-5. Practical DSC.**{ #ds-5 } One ε for all problems and an iteration count, as
  the service and IOHanalyzer have it (Q-DS-5), with the rules of DS-11.
  Monte Carlo pDSC takes a seed.
- **DS-6. Omnibus.**{ #ds-6 } The service's method names, statistics, `message` rule
  and `algorithm_means` (step 3), restricted by DS-12 to DS-14. A method
  name outside the valid list is an error.
- **DS-7. Post-hoc.**{ #ds-7 } z, the one-sided unadjusted p-value, Holm and Hochberg
  as settled in step 4. The post-hoc statistic follows from the omnibus
  method (`friedman` for Friedman, Iman–Davenport and, for k = 2, Wilcoxon;
  `friedman-aligned-rank` for aligned ranks) instead of a free choice. The
  k = 2 case keeps IOHanalyzer's page working, which calls `friedman` there.
  One call returns the four value lists for every algorithm as control,
  which is the k × k matrix the Shiny page builds from k calls. n and k come
  from the ranked matrix. The omnibus result is returned with it; the
  post-hoc is not refused when the omnibus test does not reject, but the
  result says so.
- **DS-8. Names.**{ #ds-8 } Result objects keep the service's field names
  (`ranked_matrix`, `valid_methods`, `parametric_tests`, `algorithm_means`,
  `ZValue`, `UnadjustedPValue`, `Holm`, `Hochberg`), so that tests compare
  with [DSCExample] field by field.
- **DS-9 to DS-14**: the minimal decisions in steps 2 and 3 and under
  practical DSC.

### Step 2: ranking per problem (`rank`)

Decided (minimal):

- **DS-9. The pairwise tests.**{ #ds-9 } KS: scipy's two-sided `ks_2samp`, exact
  when n_a · n_b < 10 000 and asymptotic otherwise, on the data as given (no
  jitter). With this rule and the rest of step 2, an independent check with
  scipy 1.18.1 reproduced all 22 problem rankings of [DSCExample]. AD: the
  standardised statistic T of [Scholz1987] with midranks (scipy's
  `anderson_ksamp`, `midrank=True`, which returns exactly this T). The
  p-value is the upper tail of T's limit distribution: p = 1 − F(1 + σ∞ T),
  where F is the limiting Anderson–Darling distribution, computed as in
  [Marsaglia2004], and σ∞² = 2(π² − 9)/3 its variance [Scholz1987]. p is
  held in [0.00001, 0.99999] like the service's table. Between p = 0.1 and
  p = 0.0001 this agrees with the service's table to within 2 % of p, so
  decisions differ only for p-values within that margin of α / m. scipy's own
  `anderson_ksamp` p-value is not used: it is capped to [0.001, 0.25], which
  would wrongly equate pairs once α / m < 0.001 (more than ten algorithms at
  α = 0.05).
- **DS-10. Edge cases (DQ-6).**{ #ds-10 } Only problems that every algorithm has enter
  the analysis, matched by name (DS-2). Every sample needs at least two
  values; otherwise the call fails and names the algorithm and problem (the
  AD variance is undefined for fewer than four values in total, and an empty
  sample has no mean). Two samples that are equal as multisets, constant or
  not, have p = 1, as the service's ranks show. k = 1 is refused, as in
  IOHanalyzer (`RT_DSCinterface.R` 189–193). A group's mean is the mean of
  its members' sample means.

### Practical DSC (`epsilon`, `monte_carlo_iterations`)

Decided (minimal):

- **DS-11. pDSC.**{ #ds-11 } Sequential pDSC as dsc-core does it, with runs paired up
  to the shorter sample's length (the extra runs of the longer sample are
  left as they are). ε = 0 gives DSC whatever the iteration count. Monte
  Carlo pDSC, for ε > 0 and I > 0 iterations: in each iteration, shuffle the
  run order of both samples independently (seeded), apply the midpoint step,
  and test. The pair's p-value is the median of the I p-values, so the pair
  counts as different exactly when more than half of the iterations say so
  at α / m. The median is the simplest rule that follows the paper's aim; it
  is not the service's rule, which the 2019 code does not implement as
  described. IOHanalyzer's default is 0 iterations, so this matters only
  when a user asks for it. No service comparison is planned for Monte Carlo
  pDSC.

### Step 3: omnibus test (`omnibus`)

Decided (minimal):

- **DS-12. Methods offered.**{ #ds-12 } `parametric_tests` is always false, so only the
  non-parametric methods exist: for k = 2 the one-sided Wilcoxon test of
  service 1.5, for k ≥ 3 Friedman, Friedman aligned ranks and
  Iman–Davenport, as specified above. The paired t-test and ANOVA are not
  implemented: by the bound above, the service can offer them only when
  n ≤ 2 or α < 2(1 − Φ(1))ⁿ (0.008 for n = 3, 0.0013 for n = 4), and
  IOHanalyzer only ever passes the service's list through.
- **DS-13. Wilcoxon (k = 2).**{ #ds-13 } scipy's `wilcoxon` on the differences
  d = r(lower-mean algorithm) − r(other) (equal means: the first by
  name), `alternative="less"`, zero
  differences dropped (scipy's default), scipy's default choice between the
  exact and normal p-value. If every difference is zero, p = 1. `t` = 0, as
  the service documents for tests without a statistic. Name
  `wilcoxon-signed-rank-less`.
- **DS-14. Too few problems.**{ #ds-14 } With n < 2 there are no omnibus methods and
  the result says "Not enough problems for multiple-problem analysis!"; the
  ranking is still returned. n = 2 is the smallest number of problems for
  which every method above is defined (Iman–Davenport has
  (k − 1)(n − 1) degrees of freedom).

## Optional recordings

The two rows below concern behaviour of service 1.5 that dsc-core 1.4 does
not show. Recording them needs an account with the service. Without the
recordings, iohinspector implements DS-13 and DS-14 as written and this page
is the reference. A recording that disagrees changes
the decision only for the point it covers, recorded on this page first.
Each recording names the base URL and service version.

| ID | Point | Cases that decide it |
|---|---|---|
| DQ-12, DQ-15 | Name, sidedness and p-value of the two-algorithm test (DS-13) | k = 2, n = 10 and 30, one algorithm better on most problems; compare with scipy `wilcoxon` one- and two-sided |
| DQ-14 | Smallest n with omnibus methods (DS-14) | k = 2 and 3, n = 1, 2, 3, 5 |

## Questions answered or decided

None is open.

- Q-DS-1 (answered): the maintainers supplied [Eftimov2020] and [DSCTool2022].
  [Eftimov2017] and [Eftimov2019] were not supplied and no open copy was
  found; dsc-core settles what they would have.
- Q-DS-2 (answered): the two PAR-k conventions are unified, user-customisable
  with a sensible default. Decided in review (Diederick Vermetten, 2026-11-06).
  The default is k = 10, matching the answer to Q-RT-1, and the definition is
  the summary's (RT-3). See DS-3. Default chosen where the review left a
  detail open: the shared definition uses one cutoff per run set rather than
  each run's own budget; the review did not say which of the two to keep.
- Q-DS-3 (answered): the maintainers allowed reading [dsc-core] to settle the
  algorithm, with no copying or translation of its code into iohinspector.
  This page describes it in its own words.
- Q-DS-4 (decided): the example files state no licence, so they are not
  committed. This page cites their numbers as facts. The tests may download
  them at test time from the pinned Wayback Machine snapshots and skip when
  offline; the numbers cited here are the committed reference.
- Q-DS-5 (decided): no. One ε per call, as the service and IOHanalyzer do.

## Test tolerance

- Ranks, rank groups, `valid_methods`, `parametric_tests`, the omnibus
  `message` and post-hoc significance at α match [DSCExample] exactly.
- Omnibus `p_value` and `t`, and post-hoc `ZValue`, `UnadjustedPValue`,
  `Holm` and `Hochberg`: closed forms, so relative error 1e-12 against an
  independent computation of the formulas, and 1e-9 against the numbers of
  [DSCExample]. Below p = 1e-10 compare with an absolute 1e-15, because the
  service computes upper tails as 1 minus the CDF.
- Pairwise p-values do not appear in any response. KS p-values are compared
  with scipy (relative 1e-12). AD p-values are tested at the end points of
  their range and against known quantiles of the limit distribution
  ([Marsaglia2004]).
- Monte Carlo pDSC: identical results for the same seed, ε = 0 gives the
  DSC ranks, and the median rule is tested on fixed lists of p-values. No
  service comparison.
