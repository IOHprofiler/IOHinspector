# Comparisons: developer reference

This page is the developer part of [Comparisons](../../definitions/comparisons.md): the decisions CM-1 to
CM-6, how IOHanalyzer and iohinspector 0.0.8 compare algorithms, why two tools gave the KS
p-values 0.146 and 0.226, the differences, the questions answered in review, the
implementation and the test tolerance. Where the text below says "above", it means the
definitions on that page.

Status: **decided**. Reviewed by Diederick Vermetten (2026-11-06, IOHinspector#16).

## How IOHanalyzer implements it

- `pairwise.test.list` (`R/stats.R` 89–136) loops over unordered pairs and
  runs `ks.test(x1, x2, alternative = 'greater', exact = F)` for p[i, j] and
  `alternative = 'less'` for p[j, i] (123–126). The documented meaning of
  p[i, j] is "the running time of algorithm i is smaller" (`R/stats.R` 71–72).
  All N(N − 1) p-values are then Holm-adjusted together (132–133). An
  algorithm whose sample is all NA gets p = 1 against, 0 for the other
  (108–120).
- `pairwise.test.DataSetList` (`R/stats.R` 143–168): fixed target uses
  `get_RT_sample`, where failed runs are NA. With `bootstrap.size = 0`, the
  Shiny default (`inst/shiny-server/ui/stats_box.R` 13–15), `ks.test` drops
  NA values, so **failed runs are ignored**: an algorithm with one fast success
  in 15 runs can be declared better than one that always succeeds. With
  `bootstrap.size > 0`, `bootstrap_RT` (`R/stats.R` 41–62) draws simulated
  restarts: a geometric number of failed budgets plus one successful runtime,
  without a seed. Fixed budget uses `get_FV_sample` with no bootstrap, and the
  same `'greater'` direction whatever the optimisation direction, so under
  **maximisation the result is reversed** (`inst/shiny-server/server/fv_stat_tests.R:22`
  calls it without negating).
- Heat map and graph (`R/plotDataSetList.R` 1259–1293 and 1343–1380):
  `p_matrix <= alpha` (1272, 1362), then `y - t(y)` for the heat map and an igraph
  adjacency matrix for the graph; α defaults to 0.01 in Shiny
  (`inst/shiny-server/ui/stats_box.R` 10–12, `fv_stats_box.R` 10–12).
- Win fractions, `generate_data.Heatmaps` (`R/DataSetList.R` 1855–1941): per
  (function, dimension, target) it compares the `mean` column of
  `get_RT_summary`, which is the mean of **successful** runs only (see
  [runtime](../../definitions/runtime.md)), or of `get_FV_summary`; NA becomes ±∞; wins score
  1, ties 0.5. Two defects: the fixed-target comparison ignores failures, and
  the final `array(unlist(res), dim = c(n_ids, n_ids, length(res)))` (1914–1915) sizes the
  array by the number of functions while `res` holds one matrix per
  (function, dimension), so with more than one dimension only the first
  matrices are averaged.

## Why one tool gave 0.146 and another 0.226

Earlier notes reported one-sided KS p-values of 0.146 and 0.226 "on the same
input" without recording the input. iohinspector 0.0.8 has no KS test, so the
second value came from another implementation, presumably scipy. The p-value
method alone moves the result by that much. For a = (10, 12, 15, 30, 40) and
c = (14, 35, 45, 50, 60), D⁺ = 0.6 and:

| Implementation | p |
|---|---|
| R 4.3.3 `ks.test(..., "greater", exact = FALSE)` (IOHanalyzer) | 0.165299 = exp(−2 · 2.5 · 0.36) |
| R 4.3.3 `ks.test(..., "greater", exact = TRUE)` | 0.178571 = C(10, 2)/C(10, 5) |
| scipy 1.18.1 `ks_2samp(..., "greater", method="exact")` | 0.178571 |
| scipy 1.18.1 `ks_2samp(..., "greater", method="asymp")` | 0.090718 |

scipy's "asymp" uses the one-sample one-sided distribution with
n = nm/(n+m), not the limit exp(−2nD²), and scipy's default for small samples
is "exact". So the same data give three p-values; iohinspector hand-codes
R's formula to match IOHanalyzer.

## How iohinspector 0.0.8 implements it

No KS test, no Holm correction, no win-fraction matrix. `metrics/ranking.py`
offers robust-ranking bootstrap comparisons (`get_robustrank_over_time`,
`get_robustrank_changes`), which these definitions do not cover.

## Differences

| Item | IOHanalyzer | Decided |
|---|---|---|
| KS p-value | asymptotic one-sided | exact when n · m < 10000, else asymptotic |
| Failed runs (fixed target) | dropped (default) or simulated restarts | +∞ |
| Maximisation (fixed budget) | direction reversed | samples negated |
| Holm family | all ordered pairs | same |
| Win fractions, fixed target | mean of successful runs | selectable; ERT by default |
| Win fractions, several dimensions | partly dropped | every pair, equal weight |
| Simulated-restart bootstrap | yes | not in this version; possible later addition |

## Decisions

- **CM-1.**{ #cm-1 } One-sided two-sample KS. The exact p-value is used when the sample
  sizes are sufficiently small, defined as n · m < 10000 (R's `ks.test` rule);
  above that, R's asymptotic p-value exp(−2 nm/(n+m) D⁺²). The parameter
  `exact` (`None` = this rule, `True`, `False`) overrides it, and the output
  names the method used per test. Decided in review (Diederick Vermetten, 2026-11-06).
- **CM-2.**{ #cm-2 } Fixed target: failed runs count as +∞. IOHanalyzer's
  drop-failures behaviour is available only as an explicit option for golden
  tests.
- **CM-3.**{ #cm-3 } Fixed budget: the orientation follows the maximisation flag.
- **CM-4.**{ #cm-4 } Holm correction over all ordered pairs with a p-value, per (pair,
  target); α default 0.01; heat map S − Sᵀ and dominance graph as above.
- **CM-5.**{ #cm-5 } Win fractions use a selectable performance measure `measure`:
  fixed target ERT (default), mean hitting time, PAR-k or median; fixed budget
  mean (default), median or best. Ties score 0.5; averaged over targets, then
  pairs with equal weight. The website offers the choice. Decided in review (Diederick Vermetten, 2026-11-06).
- **CM-6.**{ #cm-6 } No bootstrap option for now (simulated restarts are not ported).
  It is a potential addition for a later version. Decided in review (Diederick Vermetten, 2026-11-06).

## Questions answered in review

- Q-CM-1 (asymptotic or exact KS p-value): use the exact setting when the
  sample sizes are sufficiently small. See CM-1.
- Q-CM-2 (bootstrap option): not now; a potential later addition. See CM-6.
- Q-CM-3 (ERT-based win fractions): the heat map takes a variable performance
  measure, so users choose between ERT, mean hitting time and others. See CM-5.

Defaults chosen where the review left a detail open: "sufficiently small" is
n · m < 10000 as in R's `ks.test`; the measure list in CM-5 was proposed here
(the review named ERT and mean hitting time).

## How iohinspector implements it

`metrics/stats.py`:

- `ks_test(x, y, exact=None)` returns (D⁺, p, method) for "x is better than
  y". The exact p-value is a line-by-line port of R 4.3.3's
  `psmirnov_exact_ties_upper` (`stats/src/ks.c`); the asymptotic one is R's
  `1 − (1 − exp(−2 n D⁺²))`.
- `holm(p)` is `p.adjust(p, "holm")`, NaN for a missing p-value.
- `get_ks_tests(sample, value, by, view=..., higher_is_better=..., exact=...,
  alpha=0.01, drop_failures=False)` takes the output of `get_runtime_sample` or
  `get_value_sample`. Each `view` (for example one target) is one Holm family.
  One row per ordered pair: the `by` columns of a, those of c with the suffix
  `_vs`, `d_plus`, `p_value`, `method`, `p_adjusted`, `better` (S_ac, the
  dominance-graph edge a → c) and `decision` (S_ac − S_ca, the heat map).
  `drop_failures=True` is IOHanalyzer's behaviour (CM-2, golden tests only).
- `get_win_fractions(data, targets, by, perspective=..., measure=..., k=10)`:
  `MEASURES` is the registry of CM-5, the summary column per measure:
  `aggregate_running_time` (`ert` → ERT, `mean`, `par_k`, `median`) or
  `aggregate_convergence` (`mean`, `median`, `best`). Targets per (function,
  dimension) pair, by default `get_target_dt`. W_ac is averaged over the pairs
  both groups have; a = c is included (0.5).

Golden tests (`tests/test_metrics/test_stats.py`): `KS_by_FV` and `KS_by_RT`
on `ioh040_min`, `ioh040_max` and `ioh040_cons` with `exact=False` and
`drop_failures=True` agree to 1e-12; under maximisation `KS_by_RT` is the
transpose (CM-3). All `Heatmaps_*` files agree to 1e-12 with `measure="mean"`
once the pairs are cut to IOHanalyzer's first n_functions matrices (the defect
above).

## Test tolerance

D⁺ and the decisions must match exactly. p-values must agree to a relative
error of 1e-12 (closed-form formula). Golden tests with IOHanalyzer use the
drop-failures option and name CM-2 where the agreed value differs.
