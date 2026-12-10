# Cumulative difference plot

Implemented in: [`iohinspector.metrics.get_cumulative_difference`](../reference/metrics.md#iohinspector.metrics.get_cumulative_difference) and
[`cumulative_difference`](../reference/metrics.md#iohinspector.metrics.cumulative_difference).
Sources: [IOHanalyzer], [Arza2023], RVCompare 0.1.8 (CRAN, read from the
source tarball); see [references](references.md).

The cumulative difference plot compares the samples of two algorithms
through stochastic dominance [Arza2023]. RVCompare, the authors' R package,
is the reference implementation; IOHanalyzer calls it.

## Definitions

Inputs: one (function, dimension) pair, exactly two algorithms A and B, and a
target (runtimes) or a budget (values). X_A, X_B are the samples, oriented so
that smaller is better: runtimes as they are, with **failed runs as +∞**;
values negated under maximisation. The samples must have the same size: when
they differ, the larger one is subsampled ([CD-3](../developer/definitions/cdp.md#cd-3)).

Following RVCompare's `get_Y_AB_bounds_bootstrap`: the pooled observations
are ranked (values closer than ε, default 1e-20 in RVCompare and 1e-80 in
IOHanalyzer, count as equal), the ranks of each sample define the cumulative
functions of Y_A and Y_B on 2000 points p ∈ [0, 1], and the plot shows
Y_A − Y_B with a bootstrap confidence band:

- 1000 bootstrap samples, the first being the observed samples themselves;
- each bootstrap draws n values with replacement from X_A and from X_B;
- band at level α' = 1 − sqrt(1 − α) per curve, from the α'/2 and 1 − α'/2
  quantiles (type 7) of the bootstrap curves; α default 0.05;
- output per p: Y_A, Y_B and their bands, and the difference with its band.

Y_A and Y_B are the *quantile random variables* of [Arza2023] (checked
against the arXiv version, 2203.07889): random variables on [0, 1] whose
densities are mixtures of uniform kernels, one per observation of the pooled
sample, placed by the observation's rank, so that the two densities add up to
2 everywhere. Tied observations share their kernels in proportion to how many
come from each sample. In the paper ties are values closer than a threshold,
as here. RVCompare evaluates these densities on the 2000 points, normalises
each by its sum (not by its trapezoid integral, so the cumulative functions
end just below 1, by less than 1e-3) and integrates with the trapezoid rule.
The paper's bands are the bootstrap bands above, with level sqrt(1 − α) per
band for joint confidence 1 − α. This page follows RVCompare's code.

Developer reference: [Cumulative difference](../developer/definitions/cdp.md), with the
decisions [CD-1](../developer/definitions/cdp.md#cd-1) to [CD-4](../developer/definitions/cdp.md#cd-4), the comparison with IOHanalyzer and iohinspector 0.0.8, and the test
tolerance.
