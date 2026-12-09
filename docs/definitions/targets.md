# Target and budget grids

Status: **decided**. Reviewed by Diederick Vermetten (2026-11-06, IOHinspector#16).
Implemented in: [`iohinspector.targets`](../reference/targets.md#iohinspector.targets); the relative targets (TG-9) were decided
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
only meaningful when the stored value is Δf (see AL-7 in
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
the IOHexperimenter and COCO readers store in `raw_y` for these suites (AL-7).
The suite comes from the data's `suite` column (for example
`DataManager.load(include_columns=[..., "suite"])`); data without one, and
pairs of other suites or of several suites, keep their observed range.
Targets or bounds given by the caller always win.

The continuum ECDF and the AOCC take their bounds from the default targets,
so they follow (EC-5), and so do the defaults of the fixed-budget AUC (EC-10).

### Budget table

The fixed-budget ECDF ([ecdf](ecdf.md), EC-9) takes budgets per pair, as the
target ECDF takes targets. The default is 10 budgets per pair, log-spaced from
the pair's min E to max E and rounded as `seq_RT` (TG-5); IOHanalyzer's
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
precision, the same for every pair (TG-8, AL-7). Without one, the Workbench
design shows targets "as relative" (its "Targets and budget" section): a
**relative level** r ∈ [0, 1], turned into a target per pair.

For a pair p, let f_lo < f_hi be the bounds of its default targets: those of
`get_ecdf_targets`, so the suite's registry bounds (TG-8) or else the observed
range of the selection on p (TG-2; on a log scale from the smallest positive
value, TG-3). On a log10 scale (default)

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
bounds (EC-5).

The default target grid is a set of relative levels: the levels k/(m − 1),
k = 0..m − 1, give the m log-linear (or linear) targets of `get_ecdf_targets`
(to the last bit, as TG-1's tolerance allows). So the default ECDF is the ECDF over the relative levels
0, 1/9, ..., 1, and the continuum ECDF and the AOCC (EC-5) are the ECDF over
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

## How IOHanalyzer implements it

- `seq_FV` (`R/stats.R` 209–285): `from`/`to` default to min/max of the
  values (217–222). If no scale is given it guesses: linear when a bound is
  negative, log when |log10(mean) − log10(median)| > 1, else linear
  (229–235). Log scale: `from <- max(1e-12, from[from > 0])` (244), so a
  minimum ≤ 0 becomes 1e-12, an arbitrary floor marked TODO in the source.
  The ends are always appended (`c(from, ., to)`, 279). The result goes
  through 10^log10(x); in the worked example of [ecdf](ecdf.md) the end
  target 1e-4 came back exact, but this is not guaranteed in general.
- `seq_RT` (`R/stats.R` 304–363): the same for evaluation counts, rounded
  with `round` (360–363).
- `get_ECDF_targets` (`R/DataSetList.R` 1083–1112): per (function,
  dimension): `bbob` 51 targets, or `seq_FV(get_funvals(subset), 10, log or
  linear)`.
- `get_target_dt` (`R/stats.R` 529–556), with `get_target_FV` (558–568) and
  `get_target_RT` (572–574):
  - `get_target_FV` takes the 2 % column of `get_FV_summary(dsList, Inf)` and
    returns its max when maximising (or when the `maximization` attribute is
    missing) and its min otherwise (559–567). Under maximisation the 2 %
    quantile is a **poor** final value, so the default maximisation target is
    one that almost every run of the best algorithm reaches, while the
    minimisation target is reached by about 2 % of them. This asymmetry is
    not ported (TG-4).
  - **Inverted argument.** `get_target_dt(which = 'by_FV')` returns f
    targets and `'by_RT'` returns budgets. IOHanalyzer uses both conventions
    for `which`: `generate_data.Heatmaps` and `glicko2_ranking` take
    `'by_FV'` to mean fixed target, as `get_target_dt` does, but
    `generate_data.ECDF`, `generate_data.Aggr` and `convert_to_dsc_compliant`
    take `'by_RT'` to mean fixed target. The last two pass their `which`
    straight to `get_target_dt` when no targets are given
    (`R/DataSetList.R:1679`, `R/stats.R:912`), so their default fixed-target
    view uses a budget as an f target. The Shiny pages pass explicit values; the DSC page passes
    `"by_RT"` for its runtime view (`inst/shiny-server/server/RT_DSCinterface.R:200`),
    which is the "DSC default targets are swapped" bug B1.

## How cocopp implements it

- The 51-target ECDF grid (`cocopp/testbedsettings.py:295`), plus smaller
  fixed sets for single-target figures and tables (`testbedsettings.py`
  293–304).
- Runlength-based targets (`RunlengthBasedTargetValues`,
  `cocopp/pproc.py` 253–559): per (function, dimension) the target that a
  reference algorithm (best 2009) reaches within a given budget factor times
  the dimension. Used in COCO's "expensive" setting. Not part of
  IOHanalyzer.
- Hitting times are computed on an internal grid of 5 levels per decade and
  a requested target is rounded to the next stricter level (see
  [alignment](alignment.md)).
- Without a known optimum, COCO defines targets relative to a reference
  value per problem instance: the optimal value for single-objective suites,
  and for the bi-objective suite the hypervolume of a reference approximation
  of the Pareto front ([Hansen2016pa], section 2.4), which is the best known,
  not the true, value. Its largest precision is chosen so that the first
  evaluation of the worst algorithm reaches it (section 2.4, footnote 8).

## How iohinspector 0.0.8 implements it

`get_sequence` (`metrics/utils.py` 11–52) is the only generator:

- log scale asserts `min > 0` (32), so a run that reaches f = 0 makes the
  default target grid fail;
- the step is computed with `np.arange` (42–47), so the end point depends on
  floating-point accumulation;
- `cast_to_int=True` truncates with `np.array(values, dtype=int)` (51), so
  10^2 computed as 99.99… becomes 99. On a run set whose largest evaluation is
  100 the ECDF grid ends at 99, and on one ending at 10 it ends at 9 (checked
  with `get_data_ecdf` on the three-run example of [ecdf](ecdf.md));
- targets are 50 log-spaced values between the data's global min and max,
  over all functions in the frame together (`metrics/fixed_target.py:45`),
  not per (function, dimension);
- no `bbob` grid, no per-pair default target.

## Differences

| Item | IOHanalyzer | cocopp | iohinspector 0.0.8 | Decided |
|---|---|---|---|---|
| Default ECDF targets | 10 log-linear per pair | 51 bbob | 50 log over all data | 10 log-linear per pair |
| Range | observed per pair | fixed | observed, global | observed per pair |
| Log scale with min ≤ 0 | floor 1e-12 | – | assertion error | smallest positive observed value; 1e-12 only without information |
| Budget rounding | round | – | truncate | round (half to even) |
| bbob grid | `seq_FV` of 1e2..1e-8 | `10 ** arange` | none | 10^(2 − k/5), exact decades |
| Default target per pair, maximisation | max of 2 % quantiles | – | – | max of 98 % quantiles |
| `which` naming | inverted in defaults | – | – | explicit `perspective` argument |
| Targets without a known optimum | `seq_FV` of the observed values | relative to a reference value per instance | – | relative level r between the pair's default bounds (TG-9) |

## Decisions

- **TG-1.**{ #tg-1 } Generators: `log-linear` (default, 10 per pair), `linear`,
  `bbob` (51) and custom tables. This answers how targets are generated:
  log-spaced by default, per problem, with the COCO 51-target grid available.
- **TG-2.**{ #tg-2 } Ranges come from the observed values of the current selection,
  per (function, dimension) pair, including both ends.
- **TG-3.**{ #tg-3 } Under log spacing the range is generated from the data so that it
  separates the smallest from the largest value sensibly: a minimum ≤ 0 is
  replaced by the smallest positive observed value, and a user-given `lower`
  takes precedence. 1e-12 is a default only when no other information is
  available (no positive observed value and no `lower`). Decided in review (Diederick Vermetten, 2026-11-06).
- **TG-4.**{ #tg-4 } The default single target per pair mirrors under maximisation
  (98 % quantile, max over algorithms).
- **TG-5.**{ #tg-5 } Budget grids are rounded to the nearest integer, never truncated,
  and always include max E.
- **TG-6.**{ #tg-6 } Functions take an explicit `perspective = "fixed_target" |
  "fixed_budget"` argument; IOHanalyzer's inverted `which` default and bug B1
  are not ported.
- **TG-7.**{ #tg-7 } cocopp's runlength-based targets are an enhancement to look at after
  launch; they are not part of the target generators. Decided in review (Diederick Vermetten, 2026-11-06).
- **TG-8.**{ #tg-8 } Default bounds come from the suite registry where it gives both
  (BBOB and SBOX: 1e-8 to 1e2 on Δf), for the default target grid, the
  continuum ECDF and the AOCC; other suites keep the observed range; the
  caller's targets or bounds win. The bounds live in one table in
  `iohinspector.targets`, without a dependency on `ioh`; a test checks the
  table against the registry file of the pinned ioh release (0.4.2). Decided
  by the maintainers on 2026-11-12 (EA-3 of [eaf](eaf.md)).
- **TG-9.**{ #tg-9 } A relative level r ∈ [0, 1] is the target t_p(r) between the
  bounds of the pair's default targets (TG-8, else TG-2 and TG-3), on log10
  (default) or a linear scale, r = 0 at the best end; f reaches it when its
  relative value ρ_p(f) ≤ r. The levels k/(m − 1) are `get_ecdf_targets`'s m
  targets. The bounds come from every run passed, all groups together; the
  website passes the whole selection, so hiding a group moves no target.
  Decided by the maintainers on 2026-12-09 (Q-TG-3).

## Questions answered in review

- Q-TG-1 (floor for log-spaced targets): generate the range so that it has a
  sensible separation from smallest to largest; 1e-12 is not useful at all
  scales, so it is the default only if there is no other information. See TG-3.
- Q-TG-2 (cocopp's runlength-based targets): an enhancement after launch. See
  TG-7.

Default chosen where the review left a detail open: the review did not say
what "sensible" means beyond the data's own range. The smallest positive
observed value is the lower end, and the span is not clipped automatically
(for example to 12 decades); the 1e-12 fallback then applies only when
nothing positive was observed.

## Questions decided by the maintainers

- **Q-TG-3. Relative targets for problems without a known optimum (TG-9).**{ #q-tg-3 }
  Options for the reference of a pair:
  - (a) the observed range of the selection, the bounds of the default
    targets (TG-9): consistent with TG-2, the default ECDF targets and the
    continuum ECDF (EC-5), but moved by every change of the selection;
  - (b) the best observed value only, with the relative error
    (f − f_best)/|f_best| or the ratio f/f_best: needs f_best ≠ 0 and a sign
    convention, and a slider still needs an upper end;
  - (c) a reference value per problem from a table of best-known values, as
    COCO's reference values ([Hansen2016pa], section 2.4) and TG-8's registry
    table: stable across selections, but it needs that table;
  - (d) bounds per group (each algorithm its own range): not comparable
    between groups.
  And which runs set the bounds: (i) every run of the selection (TG-9);
  (ii) only the shown runs, so targets move whenever a line is hidden; (iii)
  frozen at first use, which the data alone cannot reproduce.
  Recommendation: (a) with (i) now; (c) once the repository keeps best-known
  values per problem. **Decided** (maintainers, 2026-12-09): the recommendation; (c) comes later.

## Implementation: relative targets

`targets.get_relative_targets(data, levels, *, scale_f_log, maximization,
lower, upper)`: per pair and level, columns `function_id`, `dimension`,
`relative` and `target`; `levels` default to 10 evenly spaced from 0 to 1,
which reproduce `get_ecdf_targets`. The table goes to `get_ecdf`,
`get_ecdf_band` and `get_ert_over_pairs` as any target table; the latter
aggregates per `relative`. Tests: the default levels give `get_ecdf_targets`'
targets, hand-computed targets on log and linear scales, maximisation, BBOB
bounds, a pair with one value, and the bounds from all groups.

## Test tolerance

Generated targets and budgets must match the golden grids exactly, except
where TG-3, TG-4 or TG-5 apply; those tests name the decision. Log-linear
targets are compared with a relative tolerance of 1e-15 because R and numpy
may round 10^x differently in the last bit; so are relative targets with the
targets of `get_ecdf_targets`.
