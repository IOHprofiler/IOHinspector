# Distributions: histograms, PMF and violin data

Implemented in: [`iohinspector.metrics.get_histogram`](../reference/metrics.md#iohinspector.metrics.get_histogram), [`get_violin`](../reference/metrics.md#iohinspector.metrics.get_violin),
[`get_runtime_sample`](../reference/metrics.md#iohinspector.metrics.get_runtime_sample) and [`get_value_sample`](../reference/metrics.md#iohinspector.metrics.get_value_sample).
Sources: [IOHanalyzer], [R], [plotly.js], [iohinspector]; see
[references](references.md).

These views show the distribution of one sample: the runtimes
{T_i(t)} at a target, or the values {V_i(b)} at a budget, per algorithm
([alignment](alignment.md)). Only runs with a defined value enter; for
runtimes that means successful runs, and the view states how many runs failed.

## Definitions

### Histogram breaks

For a sample x of size n ≥ 2 (fewer values: no histogram for that algorithm):

1. **Number of classes** k, Freedman–Diaconis [Freedman1981] as in R's
   `nclass.FD` (R 4.3.3):
   - h = 2 · IQR(signif(x, 5)), IQR with quantile type 7;
   - if h = 0: h = (q(1−a) − q(a)) / (1 − 2a) for a = 1/8, 1/16, …, down to
     1/512, stopping at the first h > 0;
   - if still h = 0: h = 3.5 · sd(x), Scott's rule [Scott1979];
   - k = ceiling(range(x) / h · n^(1/3)) if h > 0, else 1.
2. **Breaks**: R's `pretty(range(x), n = k, min.n = 1)`, so the bin edges are
   "round" numbers and all bins have the same width.
3. **Bins** are right-closed, (a, b], with the lowest bin closed on both
   sides, and R's relative fuzz of 1e-7 on the edges (`hist.default`).
4. Output per bin: left and right edge, midpoint, count, and the bin width.

When two or more algorithms are compared in one view, the breaks are
computed once from the pooled sample of all algorithms in the view and used for
every algorithm ("equal bins", the default). With one algorithm, or when the
user asks for per-algorithm breaks (`bins = "per_algorithm"`, IOHanalyzer's
behaviour), the breaks come from that algorithm's own sample.

### PMF and violin data

IOHanalyzer's "probability mass function" view is the raw sample drawn as a
violin with a box and, optionally, the points. Because the new website draws
with ECharts, iohinspector computes the violin itself:

- kernel: Gaussian;
- bandwidth: Silverman's rule of thumb [Silverman1986],
  bw = 1.059 · min(sd, IQR / 1.349) · n^(−1/5), sd with denominator n − 1;
- support: the data range only ("hard" span), evaluated on a grid whose step
  is at most bw / 3;
- density scaled by the sample size (violins of larger samples are wider);
- box: median and quartiles (type 7), as in [fixed-budget](fixed-budget.md);
- a sample with zero range gives a zero-width violin at that value.

Developer reference: [Distributions](../developer/definitions/distributions.md), with the
decisions [DI-1](../developer/definitions/distributions.md#di-1) to [DI-4](../developer/definitions/distributions.md#di-4), the comparison with IOHanalyzer and iohinspector 0.0.8, and the test
tolerance.
