# Shapley values of algorithm portfolios

Implemented in: [`iohinspector.metrics.get_shapley_values`](../reference/metrics.md#iohinspector.metrics.get_shapley_values), [`shapley_values`](../reference/metrics.md#iohinspector.metrics.shapley_values),
[`get_portfolio_ecdf`](../reference/metrics.md#iohinspector.metrics.get_portfolio_ecdf) and [`envelope_value`](../reference/metrics.md#iohinspector.metrics.envelope_value).
Sources: [IOHanalyzer], [Shapley1953], [Frechette2016]; see
[references](references.md).

The Shapley value of an algorithm is its contribution to the virtual best of a
portfolio of algorithms.

## Definitions

### Portfolio value

For a set S of algorithms, the portfolio is the **virtual best** of S: on
every (function, dimension) pair p, target t_k of p and budget b, it reaches
what the best member reaches. With ECDF_{a,p,k}(b) the single-target ECDF of
algorithm a ([ecdf](ecdf.md), [EC-1](../developer/definitions/ecdf.md#ec-1): fraction of all runs, failures included),

    v(S) = Σ_p Σ_k AUC_b[ max_{a ∈ S} ECDF_{a,p,k}(b) ],   v(∅) = 0,

with the AUC on the chosen budget axis ([EC-4](../developer/definitions/ecdf.md#ec-4)). v(S)/v(N) ∈ [0, 1] for the full
set N.

### Shapley value

The Shapley value [Shapley1953] of algorithm a is its marginal contribution
averaged over all orders in which the portfolio can be built [Frechette2016]:

    φ_a = Σ_{S ⊆ N∖{a}} |S|! (|N| − |S| − 1)! / |N|! · ( v(S ∪ {a}) − v(S) ).

Values are reported normalised, φ_a / v(N), so they sum to 1 (efficiency).

The computation is generic in the definition of the portfolio value and of the
marginal contribution ([SH-4](../developer/definitions/portfolio.md#sh-4)). The Shapley routine takes a *value function*
v: subset → number, and optionally a *marginal function* m(S, a), which
defaults to v(S ∪ {a}) − v(S). The ECDF-envelope value above is the default
value function; other definitions, for example different anytime
contributions to portfolio performance, plug in without changing the
enumeration, the sampling, the normalisation or the caching of v(S).

### Computation

- The default value ([SH-1](../developer/definitions/portfolio.md#sh-1)) with the default marginal contribution is computed
  exactly, in closed form, for any number of algorithms (Q-SH-2). v is a sum
  of *maximum games*, one per (pair, target, budget step) c with weight w_c:
  v(S) = Σ_c w_c max_{a ∈ S} e_{a,c}. The Shapley value is linear in the game,
  and in a maximum game a gains the increase of the maximum whenever it joins
  a coalition of lower ECDFs. With the ECDFs of a step sorted ascending,
  0 = e_(0) ≤ e_(1) ≤ … ≤ e_(n), the algorithm in place i gets

      φ_(i),c = Σ_{j ≤ i} (e_(j) − e_(j−1)) / (n − j + 1),

  because the slice (e_(j−1), e_(j)] goes to whichever of the n − j + 1
  algorithms in places j..n comes first in the order, each equally likely.
  Tied algorithms get equal values. The cost is a sort per step, n log n.
- Any other value or marginal contribution ([SH-4](../developer/definitions/portfolio.md#sh-4)): for up to 15 algorithms
  (2^15 subsets) φ is computed exactly by enumerating subsets.
- Above that it is estimated by stratified sampling: for each position
  j = 1..|N|, g random permutations with a placed at position j; φ_a is the
  mean of the marginal contributions over positions. The caller gives g and a
  seed.
- The caller can choose the computation (`method`): the closed form,
  enumeration or sampling. Enumeration and sampling work for every value,
  the default one included, so the closed form can be checked against them.
  `auto`, the default, picks as above.

Developer reference: [Portfolios](../developer/definitions/portfolio.md), with the decisions
[SH-1](../developer/definitions/portfolio.md#sh-1) to [SH-4](../developer/definitions/portfolio.md#sh-4), the comparison with IOHanalyzer and iohinspector 0.0.8, and the test
tolerance.
