# Statistical comparisons: KS tests, Holm correction, win fractions

Implemented in: [`iohinspector.metrics.ks_test`](../reference/metrics.md#iohinspector.metrics.ks_test), [`holm`](../reference/metrics.md#iohinspector.metrics.holm), [`get_ks_tests`](../reference/metrics.md#iohinspector.metrics.get_ks_tests) and
[`get_win_fractions`](../reference/metrics.md#iohinspector.metrics.get_win_fractions) (and the dominance graph drawn from the same tests).
Sources: [IOHanalyzer], [R], [iohinspector]; see [references](references.md).
Glicko-2 has its own page, [glicko2](glicko2.md).

## Notation

- One (function, dimension) pair, algorithms a = 1..N, and one target t
  (fixed target) or budget b (fixed budget).
- X_a: the sample of algorithm a. Fixed target: the runtimes T_i(t) of its
  runs, a failed run counting as +∞. Fixed budget: the values V_i(b).
- "a is better than c": a's runtimes are stochastically smaller; for values,
  smaller when minimising and larger when maximising.

## Definitions

### One-sided two-sample KS test

For an ordered pair (a, c), with X_a, X_c oriented so that smaller is better:

- H1: a is better than c, i.e. F_a(x) > F_c(x) for some x (F the empirical
  CDFs);
- statistic D⁺ = sup_x (F_a(x) − F_c(x)), with sample sizes n and m;
- p-value, asymptotic [Smirnov1948]:
  p = exp(−2 · (n m / (n + m)) · (D⁺)²), used when the samples are large;
- p-value, exact: the exact null distribution of D⁺ for sample sizes n and m,
  used when the samples are small ([CM-1](../developer/definitions/comparisons.md#cm-1)).

This is R's `ks.test(x, y, alternative = "greater", exact = FALSE)`
(`stats:::psmirnov_asymp`, R 4.3.3: `1 − exp(−2 n q²)` with n = nm/(n+m),
returned as an upper tail). For the fixed-target case, failed runs count as
+∞, so F_a(x) is the single-target ECDF of [ecdf](ecdf.md) and D⁺ is the
largest vertical gap between two such curves. Under maximisation of values the
samples are negated first.

The exact setting is R's `ks.test(x, y, alternative = "greater", exact = TRUE)`
(`psmirnov`), which also handles ties; the +∞ of failed runs are ties.
"Sufficiently small" is R's own rule: n · m < 10000.

R 4.3.3 itself does not treat equal +∞ values as ties in the exact p-value: its
tie pattern is `diff(sort(z)) != 0`, and ∞ − ∞ is NaN, so the pattern has NA
there, which the C routine reads as "not tied". For x = (1, 2, 3, ∞, ∞),
y = (2, 3, ∞, ∞, ∞) (D⁺ = 0.2) R gives p = 0.8333 exact; with the +∞ as ties,
as R gives when 10⁹ stands in for ∞, p = 0.7183 (= 181/252). The asymptotic
p-value, 0.8187, does not depend on ties. iohinspector follows the
definition: equal +∞ values are ties.

### Holm correction

Per (pair, target): all ordered pairs (a, c), a ≠ c, that have a p-value form
one family, N(N − 1) tests at most; p-values are adjusted with Holm's step-down
method [Holm1979], as R's `p.adjust(method = "holm")`. Missing p-values do not
count towards the family size (checked: `p.adjust(c(0.01, NA, 0.04, 0.03),
"holm")` gives 0.03, NA, 0.06, 0.06).

### Decisions, heat map and dominance graph

With significance level α (default 0.01): S_ac = 1 if the adjusted p_ac ≤ α.
The heat map shows S_ac − S_ca ∈ {−1, 0, 1}; the dominance graph has an edge
a → c when S_ac = 1. If X_a has no defined values and X_c does, p_ac = 1 and
p_ca = 0 before adjustment; if both are empty, both are missing.

### Win-fraction matrix

For each pair and each of its targets (or budgets), algorithm a wins against c
when its summary is better: ERT for fixed target ([runtime](runtime.md)),
the mean value for fixed budget ([fixed-budget](fixed-budget.md)). A win scores
1, a tie (including ∞ against ∞) 0.5, a loss 0. W_ac is the mean score over
the targets of a pair, then over the pairs with equal weight (as [EC-2](../developer/definitions/ecdf.md#ec-2)).

The performance measure is selectable ([CM-5](../developer/definitions/comparisons.md#cm-5)). Fixed target: `ert` (default),
`mean` (mean hitting time of the successful runs, IOHanalyzer's behaviour),
`par_k` (k default 10, [RT-3](../developer/definitions/runtime.md#rt-3)) and `median`. Fixed budget: `mean` (default),
`median`, `best`. A measure that is undefined for a pair (for example the mean
with no success) counts as +∞, the worst value. The measures come from one
registry, so a later measure needs no change to the win-fraction code.

Developer reference: [Comparisons](../developer/definitions/comparisons.md), with the
decisions [CM-1](../developer/definitions/comparisons.md#cm-1) to [CM-6](../developer/definitions/comparisons.md#cm-6), the comparison with IOHanalyzer and iohinspector 0.0.8, and the test
tolerance.
