# Developer reference

The [definitions](../definitions/index.md) say what iohinspector computes. This reference is
for the people who maintain them and the code: it records the decisions behind each metric
and who took them, compares each definition with IOHanalyzer, cocopp and iohinspector 0.0.8
(with file:line), lists the IOHanalyzer defects the audit found, and says how the
implementation is tested and to which tolerance. A user of iohinspector does not need it to
read the results.

Status: **decided**. The definitions were reviewed by Diederick Vermetten
(2026-11-06 on [IOHinspector#16][pr16], 2026-12-01 on [#59][pr59]); the
questions that came up later were decided by the maintainers (2026-12-09).
The [decision record](#decision-record) lists who decided what.

[pr16]: https://github.com/IOHprofiler/IOHinspector/pull/16
[pr59]: https://github.com/IOHprofiler/IOHinspector/pull/59

## How a page is laid out

Each topic has two pages. Its page in the [definitions](../definitions/index.md) gives the
definition with its literature source. Its page here gives how IOHanalyzer implements it
(file:line in IOHanalyzer's source at commit 20e14e4), how cocopp implements it where that
applies (cocopp 2.9.1), how iohinspector 0.0.8 implemented it, the differences, the
decisions, the questions answered in review and the test tolerance. Most pages end with how
the current iohinspector implements the definition and how it is tested.

## Decision and question IDs

Each decision has an ID made of a prefix for its topic and a number, such as
[AL-1](definitions/alignment.md#al-1) (alignment), [RT-3](definitions/runtime.md#rt-3) (runtime), [EC-7](definitions/ecdf.md#ec-7) (ECDF) or [DS-13](definitions/dsc.md#ds-13) (DSC);
[decisions at a glance](#decisions-at-a-glance) lists them all by page.
Questions that were put to review carry the same prefix, such as [Q-EC-5](definitions/ecdf.md#q-ec-5), and
DQ-1 to DQ-21 are the points the DSC sources left open. iohinspector's
docstrings cite the page and the decision, for example "Definitions: ECDF,
EC-5", and a golden test names the decision wherever the decided value
differs from IOHanalyzer's.

## Pages

| Topic | Decisions | Page |
|---|---|---|
| Alignment | AL-1 to AL-9 | [alignment](definitions/alignment.md) |
| Targets and budgets | TG-1 to TG-9 | [targets](definitions/targets.md) |
| Runtime | RT-1 to RT-7 | [runtime](definitions/runtime.md) |
| Fixed budget | FB-1 to FB-6 | [fixed-budget](definitions/fixed-budget.md) |
| ECDF, AUC and AOCC | EC-1 to EC-11 | [ecdf](definitions/ecdf.md) |
| Distributions | DI-1 to DI-4 | [distributions](definitions/distributions.md) |
| Parameters | PA-1 to PA-6 | [parameters](definitions/parameters.md) |
| EAF | EA-1 to EA-6 | [eaf](definitions/eaf.md) |
| Comparisons | CM-1 to CM-6 | [comparisons](definitions/comparisons.md) |
| Glicko-2 | GL-1 to GL-4 | [glicko2](definitions/glicko2.md) |
| Deep Statistical Comparison | DS-1 to DS-14 | [dsc](definitions/dsc.md) |
| Portfolios | SH-1 to SH-4 | [portfolio](definitions/portfolio.md) |
| Cumulative difference | CD-1 to CD-4 | [cdp](definitions/cdp.md) |
| Workbench statistics | ST-1 to ST-15 | [statistics](definitions/statistics.md) |

The [references](../definitions/references.md) are shared with the definitions.

## Decisions at a glance

"Differs" means the decided value differs from IOHanalyzer on some inputs;
golden tests name the decision there.

### Alignment ([alignment](definitions/alignment.md))

| ID | Decision | Differs |
|---|---|---|
| [AL-1](definitions/alignment.md#al-1) | Inclusive hit rule (≤ / ≥) in every metric | ECDF only |
| [AL-2](definitions/alignment.md#al-2) | Exact float64 comparison; targets not snapped to a grid | no (cocopp: yes) |
| [AL-3](definitions/alignment.md#al-3) | Ties resolve to the first row that reaches the target | no |
| [AL-4](definitions/alignment.md#al-4) | Stopped runs carry their final best value forward | no |
| [AL-5](definitions/alignment.md#al-5) | Value before a run's first row is null | yes |
| [AL-6](definitions/alignment.md#al-6) | Best-so-far always computed from raw rows | no |
| [AL-7](definitions/alignment.md#al-7) | COCO targets apply to Δf = f − f_opt | no |
| [AL-8](definitions/alignment.md#al-8) | No tolerance on the hit rule for COCO-derived data | no (cocopp: yes) |
| [AL-9](definitions/alignment.md#al-9) | Fixed-budget rows flag `stopped` (b > `evals_used`); monotonic load marks the last logged row `is_final` | – |

### Runtime ([runtime](definitions/runtime.md))

| ID | Decision | Differs |
|---|---|---|
| [RT-1](definitions/runtime.md#rt-1) | Failed run charged its own evaluations, min(B_i, C) | yes |
| [RT-2](definitions/runtime.md#rt-2) | ERT +∞ with no success, null with no runs | no |
| [RT-3](definitions/runtime.md#rt-3) | PAR-k: one cutoff per run set (C or max B_i); k a parameter, default 10 in Python and on the website | website default (1 → 10), JSON data |
| [RT-4](definitions/runtime.md#rt-4) | mean, median, sd over successful runs, with n and n_success | with a budget cap only |
| [RT-5](definitions/runtime.md#rt-5) | Runtime quantiles type 3 over all runs, unfinished as +∞; successful-only option | yes |
| [RT-6](definitions/runtime.md#rt-6) | Runs pooled over instances, no balancing | no (cocopp: yes) |
| [RT-7](definitions/runtime.md#rt-7) | ERT over several pairs: geometric mean of the per-pair ERTs over the [EC-2](definitions/ecdf.md#ec-2) pairs, +∞ with an unsolved pair, `n_solved` reported (decided 2026-12-09, [Q-RT-3](definitions/runtime.md#q-rt-3)) | – (new) |

### Fixed budget ([fixed-budget](definitions/fixed-budget.md))

| ID | Decision | Differs |
|---|---|---|
| [FB-1](definitions/fixed-budget.md#fb-1) | Statistics over started runs; stopped runs carried forward; `n_active` reported | yes (no run-minimum fill) |
| [FB-2](definitions/fixed-budget.md#fb-2) | Function-value quantiles type 7 | no |
| [FB-3](definitions/fixed-budget.md#fb-3) | Geometric mean only when all values > 0 | yes |
| [FB-4](definitions/fixed-budget.md#fb-4) | Overview columns with budget from run metadata; `succ` renamed `n_best` | JSON data only |
| [FB-5](definitions/fixed-budget.md#fb-5) | Run-minimum fill not ported | yes |
| [FB-6](definitions/fixed-budget.md#fb-6) | Stopped runs: carried forward (default) or simulated restarts; stopping told apart from not improving; seeded, 0 by default. The ECDFs restart by default ([EC-7](definitions/ecdf.md#ec-7)) | option only |

### Targets ([targets](definitions/targets.md))

| ID | Decision | Differs |
|---|---|---|
| [TG-1](definitions/targets.md#tg-1) | Generators log-linear (default 10 per pair), linear, bbob 51, custom | no |
| [TG-2](definitions/targets.md#tg-2) | Ranges from observed values per (function, dimension) | no |
| [TG-3](definitions/targets.md#tg-3) | Log range from the data: min ≤ 0 starts at the smallest positive value; 1e-12 only when there is no other information | yes |
| [TG-4](definitions/targets.md#tg-4) | Default single target mirrored under maximisation (98 % quantile) | yes, maximisation |
| [TG-5](definitions/targets.md#tg-5) | Budget grids rounded, never truncated, include the maximum | no |
| [TG-6](definitions/targets.md#tg-6) | Explicit `perspective` argument; inverted `which` defaults and bug B1 not ported | yes (defaults) |
| [TG-7](definitions/targets.md#tg-7) | cocopp's runlength-based targets: enhancement after launch | – |
| [TG-8](definitions/targets.md#tg-8) | Default bounds from the IOHexperimenter suite registry (BBOB, SBOX: 1e-8 to 1e2 on Δf) | – (new) |
| [TG-9](definitions/targets.md#tg-9) | Relative targets: level r ∈ [0, 1] between the pair's default target bounds, r = 0 the best end, bounds from every run of the selection (decided 2026-12-09, [Q-TG-3](definitions/targets.md#q-tg-3)) | – (new) |

### ECDF, AUC, AOCC, ranks ([ecdf](definitions/ecdf.md))

| ID | Decision | Differs |
|---|---|---|
| [EC-1](definitions/ecdf.md#ec-1) | Target-based ECDF, inclusive in f and budget | yes |
| [EC-2](definitions/ecdf.md#ec-2) | Equal weight per (function, dimension) pair, over the pairs every algorithm has, with a warning; `pairs = "all"` option | yes |
| [EC-3](definitions/ecdf.md#ec-3) | Exact step function, sampled only for display | yes (grid) |
| [EC-4](definitions/ecdf.md#ec-4) | AUC as exact normalised integral | yes |
| [EC-5](definitions/ecdf.md#ec-5) | AOCC on best-so-far with fixed bounds per pair (BBOB: 1e2, 1e-8); equals the continuum-ECDF AUC | – (new) |
| [EC-6](definitions/ecdf.md#ec-6) | Current `get_data_ecdf` kept under a clear name, with [EC-5](definitions/ecdf.md#ec-5) bounds | – |
| [EC-7](definitions/ecdf.md#ec-7) | Every ECDF (target, continuum, AUC, AOCC, portfolio, fixed-budget): COCO's simulated restarts by default, sampled (1000 draws per run set and F, fixed seed), their exact expected value on request (`restart_exact`), `n_restarted` reported; a run that reached a target is not restarted; carry forward as an option; the EAF carries forward by default ([EA-6](definitions/eaf.md#ea-6)) | yes (IOHanalyzer carries forward; cocopp samples its restarts) |
| [EC-8](definitions/ecdf.md#ec-8) | Rank tables per pair, average ties, missing last | no |
| [EC-9](definitions/ecdf.md#ec-9) | Fixed-budget ECDF, inclusive (V(b) ≤ v), budgets per pair, exact; stopped runs restarted ([EC-7](definitions/ecdf.md#ec-7)) | yes |
| [EC-10](definitions/ecdf.md#ec-10) | Fixed-budget AUC as exact normalised integral over [v_lo, v_hi] | yes |
| [EC-11](definitions/ecdf.md#ec-11) | ECDF band: pointwise percentile bootstrap over runs within run sets, restarts from the resample, seeded per run set; 1000 replicates, level 0.9 (decided 2026-12-09, [Q-EC-5](definitions/ecdf.md#q-ec-5)) | – (new) |

### Distributions ([distributions](definitions/distributions.md))

| ID | Decision | Differs |
|---|---|---|
| [DI-1](definitions/distributions.md#di-1) | Histogram breaks as R: `nclass.FD`, `pretty`, right-closed | no |
| [DI-2](definitions/distributions.md#di-2) | Violin: Gaussian KDE, Silverman bandwidth, hard span (as plotly.js) | no (ggplot backend: yes) |
| [DI-3](definitions/distributions.md#di-3) | Runtime distributions over successful runs, failures counted | no |
| [DI-4](definitions/distributions.md#di-4) | Equal (pooled) bins by default with two or more algorithms | yes |

### Parameters and constraints ([parameters](definitions/parameters.md))

| ID | Decision | Differs |
|---|---|---|
| [PA-1](definitions/parameters.md#pa-1) | Parameter on the hitting row (target) or the last row ≤ b (budget) | yes |
| [PA-2](definitions/parameters.md#pa-2) | Parameter summaries with type 7 quantiles | no |
| [PA-3](definitions/parameters.md#pa-3) | Correlation views return raw matched rows | no |
| [PA-4](definitions/parameters.md#pa-4) | Penalty before best-so-far; "absolute" only on infeasible rows; penalties always worsen; infeasible when v ≠ 0 (negative values supported), size \|v\|^p | yes |
| [PA-5](definitions/parameters.md#pa-5) | JSON parameter-by-target lookup not ported | yes |
| [PA-6](definitions/parameters.md#pa-6) | Signed violation stored as logged; meaning per IOHexperimenter constraint type | – |

### Comparisons ([comparisons](definitions/comparisons.md), [glicko2](definitions/glicko2.md))

| ID | Decision | Differs |
|---|---|---|
| [CM-1](definitions/comparisons.md#cm-1) | One-sided KS: exact p-value when n · m < 10000, else asymptotic; `exact` overrides | small samples |
| [CM-2](definitions/comparisons.md#cm-2) | Failed runs count as +∞ | yes |
| [CM-3](definitions/comparisons.md#cm-3) | Fixed-budget orientation follows maximisation | yes, maximisation |
| [CM-4](definitions/comparisons.md#cm-4) | Holm over all ordered pairs; α = 0.01; heat map and graph | no |
| [CM-5](definitions/comparisons.md#cm-5) | Win fractions with a selectable measure (ERT or mean hitting time, PAR-k, median; fixed budget mean, median, best); ERT and mean by default; equal weight per pair | yes |
| [CM-6](definitions/comparisons.md#cm-6) | Simulated-restart bootstrap not ported now; possible later addition | yes |
| [GL-1](definitions/glicko2.md#gl-1) | Tournament: one game per round, pair and algorithm pair; failures lose | close (sampling scheme) |
| [GL-2](definitions/glicko2.md#gl-2) | PlayerRatings 1.1-0 Glicko-2 update, init (1500, 350, 0.06), τ a parameter, default 0.5 | yes (τ) |
| [GL-3](definitions/glicko2.md#gl-3) | Seeded; golden tests use recorded game lists | yes (seed) |
| [GL-4](definitions/glicko2.md#gl-4) | `method = "glicko2" \| "elo"` (Elo: K = 20, 1500) | – |

### Portfolio, CDP, EAF, DSC

| ID | Decision | Differs |
|---|---|---|
| [SH-1](definitions/portfolio.md#sh-1) | Portfolio value: summed AUC of the virtual-best ECDF over all runs | yes |
| [SH-2](definitions/portfolio.md#sh-2) | Default value exact for any number of algorithms (closed form); other definitions exact up to 15, seeded stratified sampling above | yes |
| [SH-3](definitions/portfolio.md#sh-3) | Normalised by v(N), sum 1 | no |
| [SH-4](definitions/portfolio.md#sh-4) | Generic in the portfolio value and the marginal contribution | – |
| [CD-1](definitions/cdp.md#cd-1) | RVCompare 0.1.8 bootstrap estimator, seeded | no |
| [CD-2](definitions/cdp.md#cd-2) | Failed runs +∞ | yes |
| [CD-3](definitions/cdp.md#cd-3) | Unequal sample sizes: larger sample subsampled (seeded) and shown to the user; `subsample=False` rejects | yes |
| [CD-4](definitions/cdp.md#cd-4) | ε = 1e-80 | no |
| [EA-1](definitions/eaf.md#ea-1) | EAF on best-so-far, levels 0–100 % in steps of 10 | no |
| [EA-2](definitions/eaf.md#ea-2) | EAF differences in both modes ([EA-5](definitions/eaf.md#ea-5)) | no |
| [EA-3](definitions/eaf.md#ea-3) | Multi-function EAF on normalised quality; BBOB bounds 1e2 and 1e-8 | yes |
| [EA-4](definitions/eaf.md#ea-4) | `xmax = Min` bug not ported | yes |
| [EA-5](definitions/eaf.md#ea-5) | Precise (moocore) and discretised (matrix) modes, for the EAF and the difference | yes |
| [EA-6](definitions/eaf.md#ea-6) | Multi-function EAF weighs each pair equally (volume = AOCC), or each run; carry forward by default, simulated restarts ([EC-7](definitions/ecdf.md#ec-7)) in the discretised mode on request | no |
| [DS-1](definitions/dsc.md#ds-1) | Local DSC, no network | – |
| [DS-2](definitions/dsc.md#ds-2) | Inputs as IOHanalyzer's client, budgets from run metadata, B1 not ported; no NA sent; only problems every algorithm has, matched by name | yes |
| [DS-3](definitions/dsc.md#ds-3) | NA options PAR-k (the [RT-3](definitions/runtime.md#rt-3) definition, k user-set, default 10), ERT, Remove-na; ERT fallback is the sum of budgets | yes, JSON data |
| [DS-4](definitions/dsc.md#ds-4) | Ranking as dsc-core: all pairs, KS or AD (default AD, α = 0.05), equal when p ≥ α/m, equivalence check, groups by mean, average-position ranks; else ranks by mean | no |
| [DS-5](definitions/dsc.md#ds-5) | pDSC: one ε for all problems, iteration count, seeded Monte Carlo ([DS-11](definitions/dsc.md#ds-11)) | no (seed added) |
| [DS-6](definitions/dsc.md#ds-6) | Omnibus: the service's names, statistics, `message` rule and `algorithm_means` (mean DSC ranks), limited by [DS-12](definitions/dsc.md#ds-12) to [DS-14](definitions/dsc.md#ds-14) | no |
| [DS-7](definitions/dsc.md#ds-7) | Post-hoc: z = (m₀ − mₐ)/SE, one-sided Φ(z), Holm and Hochberg over k − 1; method follows the omnibus test; all controls in one call; n, k from the ranked matrix | yes |
| [DS-8](definitions/dsc.md#ds-8) | Result fields keep the service's names | – |
| [DS-9](definitions/dsc.md#ds-9) | KS: scipy two-sided, exact when nₐ·n_b < 10 000, no tie jitter. AD: Scholz–Stephens midrank statistic, p from its limit distribution, held in [1e-5, 0.99999] | slightly (AD p) |
| [DS-10](definitions/dsc.md#ds-10) | At least two values per sample; identical samples p = 1; group order by the mean of member means; k ≥ 2 | yes, edge cases |
| [DS-11](definitions/dsc.md#ds-11) | Sequential pDSC as dsc-core (run pairs closer than ε → midpoint), runs paired up to the shorter sample; Monte Carlo: upper median p over seeded shuffles | yes (Monte Carlo) |
| [DS-12](definitions/dsc.md#ds-12) | `parametric_tests` always false; no paired t-test or ANOVA | only n ≤ 2 or tiny α |
| [DS-13](definitions/dsc.md#ds-13) | k = 2: one-sided Wilcoxon (`wilcoxon-signed-rank-less`), scipy defaults, t = 0 | not recorded |
| [DS-14](definitions/dsc.md#ds-14) | n < 2: no omnibus methods, "not enough problems" | not recorded |

### Workbench statistics ([statistics](definitions/statistics.md))

New, so nothing differs from IOHanalyzer. Diederick Vermetten's review of
IOHinspector#59 (2026-12-01) answered [Q-ST-1](definitions/statistics.md#q-st-1) to [Q-ST-3](definitions/statistics.md#q-st-3) ([ST-9](definitions/statistics.md#st-9) to [ST-11](definitions/statistics.md#st-11)). The
rankings over blocks, [ST-12](definitions/statistics.md#st-12) to [ST-15](definitions/statistics.md#st-15), came later; the maintainers decided
[Q-ST-4](definitions/statistics.md#q-st-4) to [Q-ST-7](definitions/statistics.md#q-st-7) on 2026-12-09, with the recommended defaults.

| ID | Decision |
|---|---|
| [ST-1](definitions/statistics.md#st-1) | Each run's AOCC up to b: [EC-5](definitions/ecdf.md#ec-5)'s normalised area under its own quality over [b_lo, b]; its mean over a run set is the AOCC with `carry_forward` |
| [ST-2](definitions/statistics.md#st-2) | A run that stopped before b carries its final quality forward by default, flagged `stopped` |
| [ST-3](definitions/statistics.md#st-3) | Cumulative AOCC over a grid of budgets, exact at each |
| [ST-4](definitions/statistics.md#st-4) | Blocks: Scope variables not Groups, not One value, not Instance while Pooled; block value the mean of its runs; only blocks every group has |
| [ST-5](definitions/statistics.md#st-5) | Share of blocks significantly better: one-sided KS per block, Holm per block, α = 0.01 |
| [ST-6](definitions/statistics.md#st-6) | Win fractions over blocks: block means, ties half |
| [ST-7](definitions/statistics.md#st-7) | Friedman on DSC ranks per block, post-hoc against the best (lowest mean rank), Holm over k − 1 |
| [ST-8](definitions/statistics.md#st-8) | Sensitivity: share of variance explained by each parameter's main effect on a balanced full grid |
| [ST-9](definitions/statistics.md#st-9) | Option: one seeded chain of simulated restarts per run ([FB-6](definitions/fixed-budget.md#fb-6)'s procedure, one random stream per run) |
| [ST-10](definitions/statistics.md#st-10) | Incomplete grid: η² with a warning by default; option: functional ANOVA over the full grid, missing cells from a random forest |
| [ST-11](definitions/statistics.md#st-11) | Values that are not finite are refused by default; option: PAR-k on a log10 scale |
| [ST-12](definitions/statistics.md#st-12) | Tournament over blocks: [GL-1](definitions/glicko2.md#gl-1) on the common blocks and the runs' values, one random run of each group per game, R rounds, seeded; each budget its own tournament from the same seed |
| [ST-13](definitions/statistics.md#st-13) | Elo and Glicko-2 rate the same games for the same seed |
| [ST-14](definitions/statistics.md#st-14) | Ranks over a grid of budgets: per budget a score (Glicko-2 or Elo rating, mean DSC rank, mean Friedman rank of the block values), ranked among the groups with ties averaged |
| [ST-15](definitions/statistics.md#st-15) | A set that stops early is ranked on its sample values (carried forward by default), with the share of its runs that stopped |

## IOHanalyzer defects found in this audit

Each is described, with file:line, on the page named.

- JSON data: every failed run is charged the largest *logged* evaluation of
  the set instead of its budget ([runtime](definitions/runtime.md)).
- The ECDF's best observed value is itself a target and is never reached under
  the strict comparison, so the default ECDF tops out at 0.90 ([ecdf](definitions/ecdf.md)).
- AUC divides by the upper budget, not the integration range ([ecdf](definitions/ecdf.md)).
- Default per-pair target under maximisation is an easy target
  ([targets](definitions/targets.md)).
- Parameter-by-target on JSON data reads the wrong rows and, with repeated f
  values, counts instead of values ([parameters](definitions/parameters.md)).
- Parameter-by-budget uses the next logged row, values use the previous one
  ([parameters](definitions/parameters.md)).
- "Penalize Absolute" penalises feasible rows; penalties improve values under
  maximisation ([parameters](definitions/parameters.md)).
- KS tests drop failed runs by default and reverse direction under
  maximisation; win fractions use the mean of successes and drop matrices with
  several dimensions ([comparisons](definitions/comparisons.md)).
- Shapley ECDFs are normalised by successful runs only; more than 10
  algorithms truncate the estimate ([portfolio](definitions/portfolio.md)).
- The Shiny CDP calls pass an argument `generate_data.CDP` does not accept
  ([cdp](definitions/cdp.md)).
- DSC PAR-1/PAR-10 leave NA in place for JSON data, and the ERT fallback for
  runs that never succeed is one budget instead of n for JSON data. The
  post-hoc test is chosen independently of the omnibus test, which the
  DSCTool documentation rules out. An algorithm missing a problem shifts the
  service's position-based pairing of problems ([dsc](definitions/dsc.md)).

## Decision record

How the questions left open by the first version of these pages were
settled: by review, by defaults that the maintainers confirmed, and by the
maintainers' decisions.

### Answered in review

Diederick Vermetten's review of [IOHinspector#16][pr16] (2026-11-06) answered
the questions of the first version; his review of [IOHinspector#59][pr59]
(2026-12-01) answered [Q-ST-1](definitions/statistics.md#q-st-1) to [Q-ST-3](definitions/statistics.md#q-st-3).

| ID | Answer | Decision | Page |
|---|---|---|---|
| Q-AL-1 | No tolerance on the hit rule for COCO data | [AL-8](definitions/alignment.md#al-8) | [alignment](definitions/alignment.md) |
| Q-RT-1 | k = 10 is the default | [RT-3](definitions/runtime.md#rt-3) | [runtime](definitions/runtime.md) |
| Q-RT-2 | Quantiles include unfinished runs by default | [RT-5](definitions/runtime.md#rt-5) | [runtime](definitions/runtime.md) |
| Q-FB-1 | Carry forward or simulated restarts; last evaluation kept in alignment | [FB-6](definitions/fixed-budget.md#fb-6), [AL-9](definitions/alignment.md#al-9) | [fixed-budget](definitions/fixed-budget.md) |
| Q-TG-1 | Range with a sensible separation from the data; 1e-12 only without other information | [TG-3](definitions/targets.md#tg-3) | [targets](definitions/targets.md) |
| Q-TG-2 | Runlength-based targets: enhancement after launch | [TG-7](definitions/targets.md#tg-7) | [targets](definitions/targets.md) |
| Q-EC-2 | Only the common pairs, with a warning; a parameter to average all, still warning | [EC-2](definitions/ecdf.md#ec-2) | [ecdf](definitions/ecdf.md) |
| Q-DI-1 | Equal bins by default with two or more algorithms | [DI-4](definitions/distributions.md#di-4) | [distributions](definitions/distributions.md) |
| Q-PA-1 | IOHexperimenter's constraint types checked; negative violations supported | [PA-4](definitions/parameters.md#pa-4), [PA-6](definitions/parameters.md#pa-6) | [parameters](definitions/parameters.md) |
| Q-CM-1 | Exact KS when the samples are small | [CM-1](definitions/comparisons.md#cm-1) | [comparisons](definitions/comparisons.md) |
| Q-CM-2 | No bootstrap option now; possible later | [CM-6](definitions/comparisons.md#cm-6) | [comparisons](definitions/comparisons.md) |
| Q-CM-3 | Win fractions take a selectable performance measure | [CM-5](definitions/comparisons.md#cm-5) | [comparisons](definitions/comparisons.md) |
| Q-GL-1 | τ in the recommended range, modifiable; Elo/Glicko-2 switch | [GL-2](definitions/glicko2.md#gl-2), [GL-4](definitions/glicko2.md#gl-4) | [glicko2](definitions/glicko2.md) |
| Q-SH-1 | 15 is the limit; Shapley generic in the marginal contribution | [SH-2](definitions/portfolio.md#sh-2), [SH-4](definitions/portfolio.md#sh-4) | [portfolio](definitions/portfolio.md) |
| Q-SH-2 | Closed form for the default value, exact for any number of algorithms | [SH-2](definitions/portfolio.md#sh-2) | [portfolio](definitions/portfolio.md) |
| Q-CD-1 | Subsample by default, shown to the user | [CD-3](definitions/cdp.md#cd-3) | [cdp](definitions/cdp.md) |
| Q-EA-1 | BBOB bounds 1e2 and 1e-8; precise and discretised modes | [EA-3](definitions/eaf.md#ea-3), [EA-5](definitions/eaf.md#ea-5) | [eaf](definitions/eaf.md) |
| Q-DS-2 | PAR-k conventions unified, user-customisable; default k = 10 | [DS-3](definitions/dsc.md#ds-3) | [dsc](definitions/dsc.md) |
| [Q-ST-1](definitions/statistics.md#q-st-1) | Carry forward by default; one seeded restart chain per run as an option (2026-12-01, #59) | [ST-2](definitions/statistics.md#st-2), [ST-9](definitions/statistics.md#st-9) | [statistics](definitions/statistics.md) |
| [Q-ST-2](definitions/statistics.md#q-st-2) | η² on an incomplete grid by default; functional ANOVA with a random forest as an option (2026-12-01, #59) | [ST-10](definitions/statistics.md#st-10) | [statistics](definitions/statistics.md) |
| [Q-ST-3](definitions/statistics.md#q-st-3) | Refuse infinite values by default; fall back to PAR-k on a log10 scale as an option (2026-12-01, #59) | [ST-11](definitions/statistics.md#st-11) | [statistics](definitions/statistics.md) |

### Defaults chosen where an answer left a detail open

Each follows the literature or the sources named on its page. The maintainers
confirmed them when they approved the definitions (2026-11-10).

- Glicko-2 τ = 0.5 (Glickman's worked example, inside his range 0.3–1.2);
  Elo option K = 20, 1500, scale 400 (skelo's defaults). [glicko2](definitions/glicko2.md)
- "Sufficiently small" for the exact KS p-value: n · m < 10000, R's `ks.test`
  rule. [comparisons](definitions/comparisons.md)
- Win-fraction measures offered: ERT, mean hitting time, PAR-k, median (fixed
  target); mean, median, best (fixed budget). [comparisons](definitions/comparisons.md)
- Discretised EAF grid: 50 log-spaced budgets × 50 log-spaced values; BBOB data
  recognised from the suite name; the same 1e2 and 1e-8 bounds apply to AOCC.
  [eaf](definitions/eaf.md), [ecdf](definitions/ecdf.md)
- Simulated restarts for fixed budget: restart runs drawn uniformly with
  replacement from the run set, seeded, one chain per run. [fixed-budget](definitions/fixed-budget.md)
- Constraint violations: infeasible when v ≠ 0 (IOHexperimenter's rule for
  box and functional constraints), penalty size |v|^p; load-type violations
  (graph, pack-while-travel) need a user threshold. [parameters](definitions/parameters.md)
- DSC PAR-k uses the summary's definition (one cutoff per run set, [RT-3](definitions/runtime.md#rt-3)),
  default k = 10. [dsc](definitions/dsc.md)
- DSC minimal decisions where the service is unknown or its 2019 code is
  defective: AD p-value from the limit distribution, Monte Carlo pDSC by the
  median p-value over seeded shuffles, no parametric omnibus tests, at least
  two problems for an omnibus test ([DS-9](definitions/dsc.md#ds-9) to [DS-14](definitions/dsc.md#ds-14)). [dsc](definitions/dsc.md)
- CDP subsampling draws from the larger sample only. [cdp](definitions/cdp.md)
- Log-spaced targets: no automatic clipping of the span; 1e-12 only when no
  positive value was observed. [targets](definitions/targets.md)

### DSC questions

DSC has no open questions. Q-DS-1 (answered): the DSCTool paper (2020) and
the v1.5 documentation were supplied; the 2017 and 2019 papers were not, and
dsc-core settles what they would. Q-DS-3 (answered): dsc-core may be read,
not copied; it was read for [dsc](definitions/dsc.md). Q-DS-4 (decided): the example
files carry no licence, so they are not committed; their numbers are cited.
Q-DS-5 (decided): no, one ε per call, as the service and IOHanalyzer do.
Q-DS-2 was answered in review (above).

### Decided by the maintainers (2026-12-09)

The maintainers chose the recommendation of each, in place of a second round
of review. No question is open.

| ID | Question: decision | Page |
|---|---|---|
| [Q-ST-4](definitions/statistics.md#q-st-4) to [Q-ST-7](definitions/statistics.md#q-st-7) | Rankings over blocks: one random run of each group per game, one game per round, block and pair of groups, classical Friedman ranks, a set that stops early ranked on its values with the stopped share; the page's points to confirm as written | [statistics](definitions/statistics.md) |
| [Q-RT-3](definitions/runtime.md#q-rt-3) | ERT at a target over several pairs: the geometric mean of the per-pair ERTs, +∞ with an unsolved pair and `n_solved` | [runtime](definitions/runtime.md) |
| [Q-EC-5](definitions/ecdf.md#q-ec-5) | The ECDF's bootstrap band: runs resampled within run sets, restarts from the resample, pointwise percentile interval, level 0.9 | [ecdf](definitions/ecdf.md) |
| [Q-TG-3](definitions/targets.md#q-tg-3) | Relative targets without a known optimum: the observed range of every run of the selection; a table of best-known values later | [targets](definitions/targets.md) |
| Q-EC-1 | Which data gave 0.67 and 0.90: unknown, not pursued | [ecdf](definitions/ecdf.md) |

## Tolerances

Counts, hitting times, ranks and test decisions match exactly. Means, rates,
ERT, AUC, AOCC and closed-form p-values agree to a relative error of 1e-12.
Exceptions are stated per page: Glicko-2 volatility (1e-5, minimiser
tolerance), log-spaced targets (1e-15), bootstrap-based outputs, which are
compared as distributions with a fixed seed, and DSC: omnibus and post-hoc
statistics to 1e-9 against the numbers of the published DSCTool example, and
Monte Carlo pDSC only against itself under a seed ([dsc](definitions/dsc.md)).

## How the worked examples were computed

IOHanalyzer's own R functions were sourced from its source tree at commit
20e14e4 (R 4.3.3, data.table, magrittr, rjson, `src/align.cc` compiled with
`Rcpp::sourceCpp`, a three-line stand-in for `dplyr::mutate`), without
installing the package. iohinspector 0.0.8 ran from source on polars 1.44.2.
PlayerRatings 1.1-0 and RVCompare 0.1.8 came from CRAN source tarballs. The
container of the golden tests (`tests/golden/`) replaces this setup with
pinned versions.
