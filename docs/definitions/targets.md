# Target and budget grids

Implemented in: [`iohinspector.targets`](../reference/targets.md#iohinspector.targets); the relative targets ([TG-9](../developer/definitions/targets.md#tg-9)) were decided
by the maintainers on 2026-12-09.
Sources: [IOHanalyzer], [cocopp], [iohinspector], [Hansen2016pa]; see
[references](references.md).

Targets are the f values a fixed-target view asks about; budgets are the
evaluation counts a fixed-budget view asks about. The ECDF, ERT tables,
ranking, portfolio and DSC views all take a target table: one or more
targets per (function, dimension) pair.

## Definitions

### Observed range

For a selection of run sets on one (function, dimension) pair, F is the set of
every distinct finite objective value logged by any run of any algorithm in
the selection, and E the set of every distinct logged evaluation count. This
is what IOHanalyzer's `get_funvals` and `get_runtimes` return
(`R/DataSetList.R` 806–836).

### `log-linear` and `linear` targets (`seq_FV`)

n targets, default n = 10, evenly spaced between f_lo = min F and
f_hi = max F, both ends included:

- `linear`: t_k = f_lo + k (f_hi − f_lo)/(n − 1), k = 0..n−1;
- `log-linear`: the same in log10, t_k = 10^(log10 f_lo + k (log10 f_hi −
  log10 f_lo)/(n − 1)). It needs f_lo > 0. If min F ≤ 0, f_lo is the
  smallest positive value in F, so that the range runs from the smallest to
  the largest value actually observed and has a sensible separation at the
  scale of the data. A floor of 1e-12 is used only when the data gives no other
  information (F has no positive value and the user gave no `lower` bound);
  then the generator also warns. The user can set `lower` and `upper`.

Duplicates are removed, so n can shrink when f_lo = f_hi. Targets are
generated **per (function, dimension) pair** from that pair's observed range.

### `bbob` targets

The 51 COCO targets t_k = 10^(2 − k/5), k = 0..50, from 1e2 down to 1e-8,
identical for every pair [Hansen2016pa]. cocopp: `10 ** np.arange(2, -8.2,
-0.2)` (`cocopp/testbedsettings.py:295`); IOHanalyzer:
`rev(seq_FV(c(100, 1e-8), length.out = 51, scale = 'log'))`
(`R/DataSetList.R:1092`). They are precision targets (Δf = f − f_opt) and are
only meaningful when the stored value is Δf (see [AL-7](../developer/definitions/alignment.md#al-7) in
[alignment](alignment.md)). iohinspector computes each one as
`10.0 ** (2 - k / 5)` with integer k so that decade targets such as 1e-8 are
the exact float64 value of the literal.

### Default bounds by suite

IOHexperimenter's suite registry (`ioh.suite_registry`, attached as
`registry.json` to every release from 0.4.1) records per suite the
`target_bounds` that scoring considers. In ioh 0.4.2 two suites give both
bounds: BBOB and SBOX, 1e-8 to 1e2, log scale, relative to the optimum. The
other suites give no upper bound or none at all.

A pair whose runs all belong to one of these suites takes the registry's
bounds as f_lo and f_hi of its `log-linear` and `linear` targets, instead of
its observed range. Suite names match without regard to case, so COCO's
`bbob` is BBOB. The bounds are precisions, Δf = f − f_opt, and that is what
the IOHexperimenter and COCO readers store in `raw_y` for these suites ([AL-7](../developer/definitions/alignment.md#al-7)).
The suite comes from the data's `suite` column (for example
`DataManager.load(include_columns=[..., "suite"])`); data without one, and
pairs of other suites or of several suites, keep their observed range.
Targets or bounds given by the caller always win.

The continuum ECDF and the AOCC take their bounds from the default targets,
so they follow ([EC-5](../developer/definitions/ecdf.md#ec-5)), and so do the defaults of the fixed-budget AUC ([EC-10](../developer/definitions/ecdf.md#ec-10)).

### Budget table

The fixed-budget ECDF ([ecdf](ecdf.md), [EC-9](../developer/definitions/ecdf.md#ec-9)) takes budgets per pair, as the
target ECDF takes targets. The default is 10 budgets per pair, log-spaced from
the pair's min E to max E and rounded as `seq_RT` ([TG-5](../developer/definitions/targets.md#tg-5)); IOHanalyzer's
fixed-budget AUC page also uses 10.

### One target per pair (`get_target_dt`)

Some views (multi-function ERT, Glicko-2, DSC, portfolio) need a single
default target or budget per pair:

- fixed target: the 2 % quantile (type 7) of each algorithm's final values,
  then the best of these over the algorithms. Under minimisation that is
  min over algorithms of the 2 % quantile; under maximisation it is the
  max over algorithms of the **98 %** quantile, the mirrored rule;
- fixed budget: max E, the largest logged evaluation count.

### Budget grids (`seq_RT`)

n budgets, default 50 for plots, evenly spaced (linear or log10) between
min E and max E, both ends included, **rounded to the nearest integer** (ties
to even, as R's `round` and numpy's `round`), duplicates removed.

### Custom targets

A user-supplied table (function, dimension, target). The website's single
target editor produces this table; generators only fill it.

### Relative targets

The Workbench of the IOHanalyzer website moves one target t over every pair
of its scope (the `t` of its workspace state). With a known optimum t is a
precision, the same for every pair ([TG-8](../developer/definitions/targets.md#tg-8), [AL-7](../developer/definitions/alignment.md#al-7)). Without one, the Workbench
design shows targets "as relative" (its "Targets and budget" section): a
**relative level** r ∈ [0, 1], turned into a target per pair.

For a pair p, let f_lo < f_hi be the bounds of its default targets: those of
`get_ecdf_targets`, so the suite's registry bounds ([TG-8](../developer/definitions/targets.md#tg-8)) or else the observed
range of the selection on p ([TG-2](../developer/definitions/targets.md#tg-2); on a log scale from the smallest positive
value, [TG-3](../developer/definitions/targets.md#tg-3)). On a log10 scale (default)

    t_p(r) = 10^( log10 f_lo + r (log10 f_hi − log10 f_lo) )   when minimising,
    t_p(r) = 10^( log10 f_hi − r (log10 f_hi − log10 f_lo) )   when maximising,

and the same without the logarithms on a linear scale. r = 0 is the best end
and r = 1 the worst: with observed bounds, r = 0 is the best value that any
run of the selection reached on p (the hardest target) and r = 1 the worst
value observed (the easiest). A value f has the **relative value**

    ρ_p(f) = (log10 f − log10 f_lo) / (log10 f_hi − log10 f_lo),

0 for f ≤ f_lo (mirrored when maximising), and f reaches t_p(r) exactly when
ρ_p(f) ≤ r, as a precision reaches a precision target. Between the bounds ρ_p
is 1 − q, q being the normalised quality of the continuum ECDF with the same
bounds ([EC-5](../developer/definitions/ecdf.md#ec-5)).

The default target grid is a set of relative levels: the levels k/(m − 1),
k = 0..m − 1, give the m log-linear (or linear) targets of `get_ecdf_targets`
(to the last bit, as [TG-1](../developer/definitions/targets.md#tg-1)'s tolerance allows). So the default ECDF is the ECDF over the relative levels
0, 1/9, ..., 1, and the continuum ECDF and the AOCC ([EC-5](../developer/definitions/ecdf.md#ec-5)) are the ECDF over
all levels in [0, 1]. For a BBOB or SBOX pair the bounds are 1e-8 and 1e2, and
r is the precision 10^(10 r − 8): one rule serves a selection that mixes pairs
with and without a known optimum.

*When the runs change.* The bounds come from the runs passed: per pair, every
run of every group. So a pair's relative targets depend on all the groups in
the selection, unlike precision targets: adding a group that reaches a better
value moves every target of that pair and changes the other groups' measures.
The website passes every run of the selection, including hidden groups, so
hiding or showing a line does not move the targets; changing the selection
does, and the targets (one table per pair) are reported with the result, in
the data sentence's Targets step and in the Reproduce code, which passes them
explicitly.

Developer reference: [Targets and budgets](../developer/definitions/targets.md), with the
decisions [TG-1](../developer/definitions/targets.md#tg-1) to [TG-9](../developer/definitions/targets.md#tg-9), the comparison with IOHanalyzer, cocopp and iohinspector 0.0.8, and
the test tolerance.
