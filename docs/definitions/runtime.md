# Runtime metrics (fixed target)

Implemented in: [`iohinspector.align`](../reference/align.md#iohinspector.align) (hitting times) and
[`iohinspector.metrics.aggregate_running_time`](../reference/metrics.md#iohinspector.metrics.aggregate_running_time) (summaries); the ERT over several
pairs ([RT-7](../developer/definitions/runtime.md#rt-7)) in [`get_ert_over_pairs`](../reference/metrics.md#iohinspector.metrics.get_ert_over_pairs), decided by the maintainers on 2026-12-09.
Sources: [IOHanalyzer], [cocopp], [iohinspector], [Hansen2016pa],
[Fleming1986]; see [references](references.md).

The fixed-target view asks how many evaluations a run set needs to reach a target t:
the success rate, ERT, PAR-k and the runtime summary with its quantiles.

## Notation

- A **run set** S is every run of one algorithm on one (function, dimension)
  pair, pooled over instances. n = |S|.
- B_i is the number of evaluations run i used. It comes from the run's
  metadata (`evals` in IOHexperimenter JSON, `evals_used` in storage format
  v1), not from the last logged row, because a logger that records
  improvements only may stop logging long before the run ends.
- T_i(t) is the **first hitting time** of target t by run i: the evaluation
  count at which the run first reaches t, or ∞ if it never does. The hit rule
  (f ≤ t when minimising, f ≥ t when maximising) and the handling of ties are
  defined in [alignment](alignment.md).
- C is an optional **budget cap** chosen by the user (IOHanalyzer's `budget`
  argument). Without a cap, C = ∞.
- Run i is a **success** for t when T_i(t) ≤ C. s_i(t) ∈ {0, 1}.
  n_s(t) = Σ_i s_i(t) is the number of successes.
- A failed run is **charged** u_i = min(B_i, C) evaluations.

## Definitions

### Success count and success rate

n_s(t) as above, and the success rate p_s(t) = n_s(t) / n. IOHanalyzer calls
the rate `ps`; iohinspector calls it `success_ratio`. They are the same
quantity.

### ERT (aRT)

    ERT(t) = ( Σ_{i: s_i = 1} T_i(t)  +  Σ_{i: s_i = 0} u_i ) / n_s(t)

Equivalently ERT = mean(T | success) + (1 − p_s)/p_s · mean(u | failure). It
estimates the expected number of evaluations to reach t when failed runs are
restarted independently with the same budget. The estimator goes back to
[Price1997] and [Auger2005]. It is the ERT of the BBOB workshops
[Hansen2010], renamed aRT ("average runtime") in COCO [Hansen2016pa,
Hansen2021, Hansen2022]. cocopp's docstring calls it "the so-called success
performance which estimates the expected runtime ERT" (`cocopp/toolsstats.py`
119–123). Each failed run is charged **its own** evaluations: cocopp adds
`maxevals` of the unsuccessful runs only (`cocopp/pproc.py` 1172–1181).

- **No success** (n_s = 0, n > 0): ERT = +∞. All three implementations agree
  (R `x / 0`; `cocopp/toolsstats.py` 169–173; polars float division).
- **No runs** (n = 0): undefined; return null.

### PAR-k

    PAR-k(t) = (1/n) Σ_i ( T_i(t) if s_i = 1, else k · κ )

Penalised average runtime from algorithm configuration [Hutter2009]: runs that
miss the cutoff κ count as k times the cutoff. k is a parameter and its default
is 10 everywhere, the common choice (PAR-10).
The cutoff is one number for the whole run set: κ = C when a cap is set, and
otherwise κ = max_i B_i. With k = 1 and equal budgets, PAR-1 is cocopp's
`detAverageEvals` (= ERT · p_s, `cocopp/pproc.py` 1792–1824).

### Mean, median and standard deviation

These describe the **conditional** distribution of the runtime given success.
They are computed over the successful runs only, {T_i(t) : s_i = 1}:

- mean: arithmetic mean; null when n_s = 0;
- median: the conventional sample median (mean of the two middle values when
  n_s is even, which equals Hyndman–Fan type 7 at p = 0.5); null when n_s = 0;
- sd: sample standard deviation with denominator n_s − 1; null when n_s < 2.

The table always shows n and n_s next to them, so a reader can see how many
runs the statistics rest on.

### Quantiles

Quantiles of the runtimes use Hyndman–Fan **type 3** [Hyndman1996]
(nearest even order statistic, SAS definition 2) at the probabilities
2, 5, 10, 25, 50, 75, 90, 95 and 98 %. By default the unfinished runs are
included ([RT-5](../developer/definitions/runtime.md#rt-5)): the sample is all n runs, a failed run counting as +∞, so the
p-quantile is ∞ when p > p_s. The option `include_unfinished = False` gives
the quantiles of the successful runs only, which is IOHanalyzer's behaviour.
Type 3 always returns an observed run length (or ∞). numpy's `method="closest_observation"` is the same estimator. This was
checked against R's `quantile(type = 3)` on random integer samples of size 1 to
26 at those nine probabilities; numpy `inverted_cdf`, `linear` and
`median_unbiased` matched R types 1, 7 and 8 in the same check. polars has no
type 3, so iohinspector computes it with an explicit formula. The `q50` column (type 3)
and the `median` column (type 7) can differ by half the gap between the two
middle values; both are kept.

### ERT over several pairs

The Workbench's Measures window gives one ERT(t) per group over the pairs of
its scope, and can rank the groups by it (the Workbench design, "Highlighting"). The
ERT above is defined per run set, on one (function, dimension) pair. Over
several pairs, for a group A, the pairs P that are compared ([EC-2](../developer/definitions/ecdf.md#ec-2) of
[ecdf](ecdf.md): the pairs every compared group has, or each group's own with
`pairs = "all"`, with the same warning) and one target t_p per pair (a target
table, a value such as a BBOB precision applied to every pair, or a relative
level, [TG-9](../developer/definitions/targets.md#tg-9) of [targets](targets.md)):

    ERT_A = ( Π_{p ∈ P} ERT_{A,p}(t_p) )^(1/|P|) = exp( (1/|P|) Σ_{p ∈ P} ln ERT_{A,p}(t_p) ),

the **geometric mean of the per-pair ERTs** ([RT-1](../developer/definitions/runtime.md#rt-1), [RT-2](../developer/definitions/runtime.md#rt-2)), each pair with
equal weight. A pair on which A never reaches t_p has ERT_{A,p} = +∞ ([RT-2](../developer/definitions/runtime.md#rt-2)), so
ERT_A = +∞ when A fails on any pair; the result says on how many pairs A
succeeded. With `divide_by_dimension` each ERT_{A,p} is divided by the pair's
dimension first, which divides ERT_A by the geometric mean of the dimensions
and leaves the comparison of groups on the same pairs unchanged.

Why the geometric mean: ERTs on different functions differ by orders of
magnitude, so their arithmetic mean is close to the ERT of the hardest pair.
For that reason COCO does not average runtimes over functions or targets, and
its performance-assessment paper adds that this could be done once the
logarithm is taken first, as a geometric average [Hansen2016pa, section 4.2].
cocopp summarises its ERT loss ratios over functions by their geometric mean
(`cocopp/pplogloss.py` 38–43, computed at 388 from the log10 ratios of 790).
The ratio of two groups' geometric means is the geometric mean of their
per-pair ratios, so no pair's runtime scale decides the comparison; this is the
property for which [Fleming1986] recommend the geometric mean for summarising
normalised benchmark results.

Next to ERT_A the result gives `n_pairs` (|P|), `n_solved` (the pairs with
at least one success), `n_runs` and `n_success` (summed over the pairs) and
`success_ratio`, the mean over the pairs of p_s (equal weight per pair, as
[EC-2](../developer/definitions/ecdf.md#ec-2)).

Developer reference: [Runtime](../developer/definitions/runtime.md), with the decisions [RT-1](../developer/definitions/runtime.md#rt-1)
to [RT-7](../developer/definitions/runtime.md#rt-7), the comparison with IOHanalyzer, cocopp and iohinspector 0.0.8, and the test
tolerance.
