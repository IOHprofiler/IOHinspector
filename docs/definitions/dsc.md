# Deep Statistical Comparison (DSC)

Implemented in: [`iohinspector.metrics.get_dsc_sample`](../reference/metrics.md#iohinspector.metrics.get_dsc_sample), [`get_dsc_omnibus`](../reference/metrics.md#iohinspector.metrics.get_dsc_omnibus),
[`get_dsc_posthoc`](../reference/metrics.md#iohinspector.metrics.get_dsc_posthoc) and [`get_dsc_ranking`](../reference/metrics.md#iohinspector.metrics.get_dsc_ranking), locally, without the DSCTool web service.
Sources: [Eftimov2020], [DSCTool2022], [dsc-core], [IOHanalyzer]; see
[references](references.md).

DSC ranks the algorithms on each problem with two-sample tests of their samples, then
tests the ranks over all problems and compares the algorithms with a control. Each step
lists what the sources settle; where they leave a point open, iohinspector's choice is a
decision in the developer reference ([DS-9](../developer/definitions/dsc.md#ds-9) to [DS-14](../developer/definitions/dsc.md#ds-14)).

## Sources

- **[Eftimov2020]** is the supplied `paper.pdf` (*Applied Soft Computing* 87,
  2020, article 105977). Read in full. Page numbers are the journal's.
- **[DSCTool2022]** is the supplied `documentation.pdf`, the DSCTool v1.5
  service documentation of 20 January 2022. Read in full. Page numbers are PDF
  pages. From page 2 on, the printed page number is one lower.
- Both are copyrighted and are not in the repository. This page paraphrases
  them and quotes only short phrases.
- **[dsc-core]**, the public source of DSCTool's core library (Java, GPL-3.0-or-
  later), read in full at commit 4b2f2d9 (19 August 2019, library version 1.4)
  with the maintainers' permission (Q-DS-3). This page states facts about the
  algorithm in its own words. No code was copied or translated, and the
  implementation must not do so either: iohinspector is BSD-3-Clause. Where the page says "dsc-core does
  X", it describes that commit, not necessarily service version 1.5.
- **[DSCExample]**: the example requests and responses of [Eftimov2020]
  section 5 and [DSCTool2022] section 3 (3 algorithms, the 22 BBOB functions
  in dimension 10). They are gone from `https://cs.ijs.si/dl/dsctool/` (404
  on 10 November 2026) but archived by the Wayback Machine (snapshots of
  15 June 2022). They carry no licence. This page cites their numbers; the
  files are not in the repository (Q-DS-4).
- **Not read:** [Eftimov2017], [Eftimov2019] and [Eftimov2017b] (no open copy
  found; the repository copy at DiRROS did not answer), and the DSCTool R
  client manual. dsc-core and the example settle what they would.

## Notation

k algorithms, n problems. A problem is one (function, dimension) pair, which
IOHanalyzer names `F{funcId}_{DIM}D` (`R/stats.R:964`). x(a, p) is the sample
of algorithm a on problem p: one value per run, smaller is better (step 1).
r(a, p) is the DSC rank of a on p. m = k(k − 1)/2 is the number of pairs.

## Pipeline

1. Client-side data preparation (not part of the service).
2. Ranking per problem: DSC, or practical DSC (pDSC). Endpoint `rank`.
3. Omnibus test on the k × n matrix of ranks. Endpoint `omnibus`.
4. Post-hoc test against a control algorithm. Endpoint `posthoc`.

[Eftimov2020] describes DSC as two statistical steps, a ranking and then a
test on the rankings (p. 3), with the post-hoc test applied when the omnibus
test finds a difference (p. 4; [DSCTool2022] p. 7). Its Fig. 2 (p. 6) shows
the same chain of services.

## Step 1: client-side data preparation

The service takes, for each algorithm and problem, a list of double values
([DSCTool2022] p. 3). The sources say nothing about missing values or sample
sizes. All of this is the client's job. IOHanalyzer's
`convert_to_dsc_compliant` (`R/stats.R` 901–973) builds one vector of per-run
values per algorithm and (function, dimension) pair:

- **fixed target**: the runtime sample at the pair's target. Failed runs are
  NA and are handled by `na.correction` (Shiny default `PAR-10`, the first
  choice in `inst/shiny-server/ui/DSC_interface.R` 155–156):
  - `PAR-1`: the run's own budget (929–932);
  - `PAR-10`: 10 × the run's own budget (933–936);
  - `ERT`: the run set's ERT ([runtime](runtime.md)), or `sum(maxRT)` when
    the ERT is infinite (937–943);
  - `Remove-na`: the failed runs are dropped (944–945).
- **fixed budget**: the value sample at the pair's budget, negated under
  maximisation so that smaller is always better (955). The Shiny value page
  passes no `na.correction` (`inst/shiny-server/server/FV_DSCinterface.R`
  12–16). `get_FV_sample` returns NA when the budget is below a run's first
  logged evaluation ([fixed-budget](fixed-budget.md)), and the client then
  only warns that NA "will likely result in an error" (957–962).

Reconciled with the sources:

- **Orientation.** Smaller values rank first: dsc-core orders algorithms by
  ascending sample mean (step 2). In [DSCExample], CMA-MSR has the lowest
  mean rank and is the significantly better control ([Eftimov2020] p. 10).
  IOHanalyzer's sign flip under maximisation is therefore right (DQ-1).
- **Missing values.** The documented format has no missing value, so the
  PAR-k, ERT and Remove-na options are entirely the client's. Nothing in the sources conflicts with them.
- **Ties.** PAR-1, PAR-10 and ERT give every failed run of a set the same
  value (with equal budgets), so samples with failures contain ties. Step 2
  says how the tests treat them (DQ-2).
- **Problems are matched by position.** dsc-core takes the problem names
  from the first algorithm and pairs the i-th problem of every algorithm with
  the i-th problem of the first. A client that leaves a problem out for one
  algorithm silently shifts the others.

IOHanalyzer's defects in this preparation are listed in the
[developer reference](../developer/definitions/dsc.md#defects-in-iohanalyzers-preparation).

## Step 2: ranking per problem (`rank`)

Settled:

- Each problem is ranked on its own, from its k samples only
  ([Eftimov2020] p. 3).
- Every pair of algorithms is compared with a two-sample test of whether the
  two samples come from the same distribution: KS or AD ([Eftimov2020] p. 3;
  [DSCTool2022] p. 3). The name is matched without regard to case.
- **KS (DQ-2).** dsc-core calls Apache Commons Math 3.6.1
  [CommonsMath361]. The test is two-sided. When the product of the two
  sample sizes is below 10 000, the p-value is the exact P(D ≥ d), and tied
  values are first broken by a small deterministic jitter (fixed seed);
  otherwise it is the asymptotic Kolmogorov p-value on the data as given.
- **AD (DQ-2).** dsc-core takes the standardised two-sample statistic of
  [Scholz1987] in its version for ties (midranks, their A²_akN), as computed
  by ELKI 0.7.1 [ELKI071]: (A² − 1)/σ_N, with the finite-sample σ_N of
  [Scholz1987]. The p-value comes from a table of the statistic's upper
  quantiles for one degree of freedom (k − 1 = 1), interpolated by a cubic
  spline in logit(p). Outside the table it is held at the end values, so p
  lies in [0.00001, 0.99999]. This follows the p-value scheme of the R
  package kSamples, which dsc-core's R script calls.
- **Correction (DQ-3).** Bonferroni on the level, not on the p-values: two
  algorithms count as equal on a problem when p ≥ α / m, with m = k(k − 1)/2
  over all k algorithms of the request, and α the request's `method.alpha`.
  The equality relation includes each algorithm with itself.
- **Transitivity (DQ-4).** The relation "equal" is checked to be an
  equivalence: whenever A ~ B and B ~ C, also A ~ C. If it is, the
  algorithms fall into disjoint groups of equal algorithms. If it is not, the
  test results are dropped for that problem and the algorithms are ranked by
  their sample means alone.
- **Rank values (DQ-5).** Groups (or, without transitivity, single
  algorithms) are ordered by ascending sample mean. Each gets the average of
  the positions it spans: two equal algorithms in first place both get 1.5.
  Without transitivity, algorithms with exactly equal means share the average
  of their positions. dsc-core gives a group the mean of one of its members,
  taken from an unordered set, so the member is arbitrary.
- [DSCExample] (KS, α = 0.05, ε = 0, 15 runs each) has these rank patterns
  over its 22 problems: (1, 2.5, 2.5) eleven times, (1, 2, 3) six times,
  (1.5, 1.5, 3) three times and (2, 2, 2) twice. On problem f1 two
  algorithms reach 0 in every run and share rank 1.5: identical samples are
  equal.
- The response gives one rank per (problem, algorithm) as a double
  ([DSCTool2022] p. 4). It contains no p-values.
- With more than four algorithms the authors recommend comparisons with a
  control instead ([Eftimov2020] p. 6). Neither the documentation nor
  dsc-core limits k.

iohinspector's pairwise tests and edge cases, where the sources leave them open, are
decisions [DS-9](../developer/definitions/dsc.md#ds-9) and [DS-10](../developer/definitions/dsc.md#ds-10).

## Practical DSC (`epsilon`, `monte_carlo_iterations`)

Settled:

- pDSC separates practical from statistical significance ([Eftimov2020]
  p. 2). Its threshold ε is chosen by the user. With ε = 0 the scheme reduces
  to standard DSC ([Eftimov2020] p. 4).
- **Sequential pDSC (DQ-7).** dsc-core works on each pair of algorithms
  separately, on fresh copies of the two samples. It walks through the runs
  in their given order and compares run j of one algorithm with run j of the
  other. When the absolute difference is strictly below ε, both values are
  replaced by their midpoint. The pairwise test then runs on the modified
  samples. ε is absolute, in the units of the samples: evaluations (after the
  PAR-k substitution) on the runtime page, negated function values on the
  value page. The same algorithm's sample can therefore be modified
  differently against each opponent.
- The service takes one `epsilon` per request, for all problems
  ([DSCTool2022] p. 3), although [Eftimov2020] calls the threshold problem
  specific (p. 4). IOHanalyzer passes it unscaled for every (function,
  dimension) pair.
- **Switches (DQ-9).** In dsc-core, `monte_carlo_iterations` > 0 selects the
  Monte Carlo branch whatever ε is; ε ≠ 0 switches the midpoint step on.
  Since KS and AD ignore the order of a sample, permutations with ε = 0
  change nothing, and the paper's statement that ε = 0 is standard DSC holds
  in principle.
- **Monte Carlo pDSC (DQ-8, DQ-10).** The idea is to repeat the comparison
  of each pair over random reorderings of the runs, so that the result no
  longer depends on the run order ([Eftimov2020] pp. 2, 4). dsc-core shuffles
  each sample without a seed, so repeated requests can differ. Its 2019 code
  does not do what the paper describes: the midpoint step is applied to the
  unshuffled copies, while the test runs on the shuffled samples, and the
  share of significant iterations is computed in integer arithmetic, so the
  rule that picks the final p-value (the most frequent p-value among the
  significant or among the non-significant iterations) ends in most cases
  at p = 0, which marks the pair as different. Whether service 1.5 fixed
  this is not documented.
- Unequal sample sizes under pDSC (DQ-11): dsc-core pairs runs up to the
  first sample's length, and fails when the second sample is shorter.
- Monte Carlo iterations dominate the service's run time ([Eftimov2020]
  p. 6). The API has no seed parameter ([DSCTool2022] p. 3).

iohinspector's practical DSC, with its Monte Carlo rule, is decision [DS-11](../developer/definitions/dsc.md#ds-11).

## Step 3: omnibus test (`omnibus`)

Settled:

- The request carries the rank response's `ranked_matrix`,
  `number_algorithms` and `parametric_tests`, plus `method = {name, alpha}`
  ([DSCTool2022] pp. 6–7).
- **Valid methods (DQ-12).** dsc-core offers, for k = 2, the Wilcoxon
  signed-rank test (`wilcoxon-signed-rank`) or, when `parametric_tests` is
  true, the paired t-test (`paired-t`); for k ≥ 3, `friedman`,
  `friedman-aligned-rank` and `iman-davenport` in that order, or `ANOVA`
  when `parametric_tests` is true. Service 1.5 names the two-algorithm test
  `wilcoxon-signed-rank-less` and describes it as one-sided: the algorithm
  with the lower mean against the one with the higher mean ([DSCTool2022]
  p. 7). [DSCExample] (k = 3) lists `friedman`, `friedman-aligned-rank`,
  `iman-davenport`.
- **Parametric check (DQ-13).** dsc-core collects each algorithm's ranks over
  the problems and tests them for normality with a one-sample KS test
  against the standard normal N(0, 1), not against a fitted normal, at the
  rank request's α. If every algorithm passes, Levene's test for equal
  variances decides at the same α. Since every rank is at least 1, the KS
  distance is at least Φ(1) ≈ 0.84, and the exact p-value is then at most
  2(1 − Φ(1))ⁿ, which is 0.008 for n = 3 problems. At α = 0.05 the check
  therefore fails for every n ≥ 3. [DSCExample] has `parametric_tests:
  false`.
- **Too few problems (DQ-14).** dsc-core has no such case; service 1.5
  returns the message "Not enough problems for multiple-problem analysis!"
  in `valid_methods` ([DSCTool2022] p. 4). The threshold is not documented.
- **Statistics (DQ-15).** The data are the k × n matrix of DSC ranks, with
  algorithms in name order.
  - `friedman`: χ²_F = 12n / (k(k + 1)) · (Σ_j R̄_j² − k(k + 1)²/4), R̄_j the
    mean rank of algorithm j, with no correction for ties; p from χ² with
    k − 1 degrees of freedom; `t` = χ²_F. [DSCExample]: χ²_F =
    9.909090909090903, p = 0.007051284680703929.
  - `iman-davenport`: F_ID = (n − 1) χ²_F / (n(k − 1) − χ²_F); p from the F
    distribution with k − 1 and (k − 1)(n − 1) degrees of freedom; `t` = F_ID
    ([Derrac2011]).
  - `friedman-aligned-rank`: subtract each problem's mean rank from its
    ranks, rank all kn aligned values together, and compute the aligned-ranks
    statistic of [Garcia2010] and [Derrac2011] from the column and row sums
    of these ranks; p from χ² with k − 1 degrees of freedom; `t` is the
    statistic. (dsc-core ranks the negated aligned values; the statistic is
    the same either way.)
  - `wilcoxon-signed-rank` (dsc-core): Commons Math's exact two-sided
    p-value, with zero differences kept in the ranking, and an error above
    30 problems; `t` = 0. Service 1.5's renamed one-sided test (above)
    suggests this changed.
  - The service takes p as 1 minus the CDF, so p-values below about 1e-16
    come out as 0.
- **`algorithm_means` (DQ-16).** The mean DSC rank of each algorithm over the
  problems, in algorithm-name order, whatever the method. [DSCExample]:
  BSif 2.3181818181818183, BSqi 2.227272727272727, CMA-MSR
  1.4545454545454546. The post-hoc step uses only these means.
- **Input checks (DQ-17).** α only sets `message`: "rejected" when p ≤ α,
  "not rejected" when p > α. The method name must belong to the family that
  k and the request's `parametric_tests` select; otherwise the response
  carries the error text in `message` and no p-value. The service does not
  recompute `parametric_tests`.

iohinspector's omnibus methods, its test for two algorithms and its smallest number of
problems are decisions [DS-12](../developer/definitions/dsc.md#ds-12) to [DS-14](../developer/definitions/dsc.md#ds-14).

## Step 4: post-hoc test (`posthoc`)

Settled:

- Every algorithm is compared with one control algorithm, `base_algorithm`,
  which must be one of the algorithms in `algorithm_means` ([DSCTool2022]
  p. 8). An unknown name is an error.
- The request carries `algorithm_means` from the omnibus response, `k`, `n`,
  `base_algorithm` and `method = {name, alpha}` ([DSCTool2022] p. 8). The
  documentation says the method must match the omnibus test: `friedman` after
  Friedman or Iman–Davenport, `friedman-aligned-rank` after aligned ranks.
- **z-value (DQ-18).** z_a = (m_0 − m_a) / SE, with m_0 the control's mean
  rank and m_a the other algorithm's. SE = √(k(k + 1)/(6n)) for `friedman`
  and SE = √(k(n + 1)/6) for `friedman-aligned-rank`, the comparisons with a
  control of [Derrac2011]. Both use the mean DSC ranks of the omnibus
  response, also for aligned ranks.
- **One-sided (DQ-19).** The unadjusted p-value is Φ(z), the lower tail. A
  small p-value means the control has a significantly lower, that is better,
  mean rank than the other algorithm. IOHanalyzer's heat map
  (`RT_DSCinterface.R` 143–150) is therefore right: (i, j) is marked when i
  beats j, and subtracting the transpose gives +1 and −1.
- **Adjusted values (DQ-20).** The control is left out; the k − 1 p-values
  are adjusted as R's `p.adjust` does: Holm step-down [Holm1979] and
  Hochberg step-up [Hochberg1988], both capped at 1. All four lists have the algorithms in
  the same order, which IOHanalyzer relies on (it reads them by position).
- **Unchecked combinations (DQ-21).** dsc-core does not check the post-hoc
  method against the omnibus test, nor whether the omnibus test rejected. It
  uses the aligned-ranks SE when the name is `friedman-aligned-rank` (or
  `FAR`) and the Friedman SE for any other name, including after a Wilcoxon
  or parametric omnibus test.
- [DSCExample]: control CMA-MSR, k = 3, n = 22, `friedman`. z: BSif
  −2.864357773488755, BSqi −2.56284642891099. Unadjusted: 0.0020892787840832367,
  0.005190897894850896. Holm and Hochberg: 0.004178557568166473,
  0.005190897894850896. These follow from the formulas above to the printed
  precision.

Developer reference: [Deep Statistical Comparison](../developer/definitions/dsc.md), with
the decisions [DS-1](../developer/definitions/dsc.md#ds-1) to [DS-14](../developer/definitions/dsc.md#ds-14), the comparison with IOHanalyzer and the DSCTool service, and
the test tolerance.
