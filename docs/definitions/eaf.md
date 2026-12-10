# Empirical attainment function (EAF) and EAF differences

Implemented in: [`iohinspector.metrics.get_eaf`](../reference/metrics.md#iohinspector.metrics.get_eaf), [`get_eaf_difference`](../reference/metrics.md#iohinspector.metrics.get_eaf_difference),
[`get_eaf_margin`](../reference/metrics.md#iohinspector.metrics.get_eaf_margin) and the EAF data functions of the plots.
Sources: [IOHanalyzer], [iohinspector], the R package `eaf` and the Python
package `moocore` (same maintainer); see [references](references.md).

The EAF gives, for every budget and value, the fraction of runs that reached the value
within the budget. This page defines it, its two modes, the difference of two EAFs and
the margin of several.

## Definitions

### Single-objective EAF

A run i attains the point (b, y) when its best-so-far value at budget b is at
least as good as y: V_i(b) ≤ y (minimisation). The EAF of a run set is

    α(b, y) = (1/n) Σ_i 1[ V_i(b) ≤ y ],

the fraction of runs that reached quality y within b evaluations
[GrunertdaFonseca2001, LopezIbanez2010, LopezIbanez2025]. Treating
(evaluations, f) as two objectives to minimise, the runs' best-so-far traces
are their attainment sets, and the EAF is the bi-objective EAF of those sets.
Under maximisation f is negated before and after.

### Attainment surfaces (levels)

The k-th attainment surface is the boundary of { (b, y) : α(b, y) ≥ k/n }.
IOHanalyzer shows the surfaces at the percentages 0, 10, …, 100 (11 levels)
by default, as computed by `eaf::eafs(..., percentiles = ...)`. `moocore`
maps percentages to levels in the same way (checked under
[Implementation](../developer/definitions/eaf.md#implementation) in the developer
reference).

### Two modes: precise and discretised

Every EAF output, the EAF and the EAF difference alike, comes in two modes
([EA-5](../developer/definitions/eaf.md#ea-5)):

- **precise**: the true EAF, as `moocore` computes it, valid at any budget and
  any value: the attainment surfaces, and for differences the rectangles where
  Δ is constant. Nothing is sampled.
- **discretised**: both the evaluation axis and the target (value) axis are
  discretised, so the EAF becomes a matrix α[b_l, y_m] of 50 log-spaced budgets
  by 50 log-spaced values by default (IOHanalyzer's difference grid), each
  adjustable. The EAF difference is the difference of two such matrices.

### EAF difference

For two run sets A and B, Δ(b, y) = α_A(b, y) − α_B(b, y). It is reported
either exactly, as the rectangles where Δ is constant (`eafdiff` with
`rectangles = TRUE`), or on a grid of 50 log-spaced budgets × 50 log-spaced
values.

### EAF margin (more than two groups)

With more than two algorithms there is no single difference. Each algorithm
is compared with the pointwise maximum of the others, its *margin*:
M_a = α_a − max_{c ≠ a} α_c. M_a > 0 where a attains more often than every
other algorithm (by its lead over the next best) and M_a < 0 where another
attains more often (by how far a is behind the best). This is a comparison of
several EAFs rather than a difference of two, so it has its own name and
function; for two algorithms it equals the difference. It is discretised only
(an exact version would need every group's EAF on the union of all
coordinates).

### Several functions

Raw f values of different functions are not comparable, so a multi-function
EAF uses the normalised quality q of [ecdf](ecdf.md) ([EC-5](../developer/definitions/ecdf.md#ec-5), bounds per pair)
instead of f. Its area is the AOCC (equivalence in [ecdf](ecdf.md)). The
default bounds are 10² and 10⁻⁸ on Δf = f − f_opt for BBOB data ([AL-7](../developer/definitions/alignment.md#al-7)), as in
COCO's grid; for other data they are the observed range of each pair. The user
can set both.

### Weighting of the pairs, and the AOCC

Pooling the runs of several pairs makes each run one attainment set, so a pair
weighs in proportion to its number of runs, while the AOCC weighs each pair
equally ([EC-2](../developer/definitions/ecdf.md#ec-2)). Weighing run i of pair p by w_i = 1/(|P| n_p), with n_p the
pair's runs and |P| the group's pairs, gives the pair-weighted EAF

    α_w(b, q) = Σ_i w_i 1[ q_i(b) ≥ q ].

For every budget b its area over the quality axis is

    ∫_0^1 α_w(b, q) dq = Σ_i w_i q_i(b),

the continuum ECDF of [ecdf](ecdf.md) ([EC-6](../developer/definitions/ecdf.md#ec-6)), so its normalised volume over
[b_lo, b_hi] × [0, 1] is the AOCC ([EC-5](../developer/definitions/ecdf.md#ec-5)). The AOCC is therefore the volume
under the pair-weighted EAF. Both are computed from the same normalised
quality with the same bounds, so they cannot disagree. When every pair has
the same number of runs the two weightings are the same EAF.

### Simulated restarts

The EAF carries a run that stopped forward by default: after its B_i
evaluations it keeps its final value, as in IOHanalyzer and `moocore`. With
`stopped = "restart"` the discretised EAF instead continues it by COCO's
simulated restarts, exactly as the ECDFs do ([EC-7](../developer/definitions/ecdf.md#ec-7), [ecdf](ecdf.md)): α(b, y)
is the expected weighted fraction of runs that attain y within b when every
run that never attains y is followed by runs drawn uniformly from its group
in its pair. Within a pair the runs weigh equally, so with W_p the weight of
pair p's runs,

    α(b, y) = Σ_p W_p E_{p,y}(b) / Σ_p W_p,

with E_{p,y}(b) the probability of [EC-7](../developer/definitions/ecdf.md#ec-7) for the level y, computed from the
runs' attainment times as for the ECDF. A run that attains y is not
restarted for it. The identity with the AOCC above holds with restarts too,
since the restarted continuum ECDF is ∫ E_{p,q}(b) dq per pair; it needs the
same `stopped` on both sides, and the defaults differ: the AOCC restarts, the
EAF carries forward. The precise mode has no restarts. Its attainment
surfaces are those of the runs as sets of points, while restarts give a
distribution over infinitely many chains, so `"restart"` there raises an
error that suggests the discretised mode or `"carry_forward"`.

Developer reference: [EAF](../developer/definitions/eaf.md), with the decisions [EA-1](../developer/definitions/eaf.md#ea-1) to
[EA-6](../developer/definitions/eaf.md#ea-6), the comparison with IOHanalyzer and iohinspector 0.0.8, and the test tolerance.
