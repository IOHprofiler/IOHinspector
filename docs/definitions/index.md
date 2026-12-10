# Metric definitions

Every metric iohinspector computes has a written definition on these pages,
with its literature source. iohinspector implements these definitions. Where
IOHanalyzer differs, iohinspector follows the definition and the test names
the difference. Nothing here assumes IOHanalyzer is correct.

## How to read a page

Each page names the functions that implement it (with links to the API reference) and its
sources, fixes the notation and gives the definitions, with worked examples where they help,
the defaults, and how runs that stop early are treated. Citations are in
[references](references.md); each was checked against Crossref, arXiv, OpenAlex or the
publisher.

An ID such as [EC-7](../developer/definitions/ecdf.md#ec-7) names a decision taken while the definitions were written; it links to
the [developer reference](../developer/index.md), which records the decisions behind each
page, compares the definitions with IOHanalyzer, cocopp and iohinspector 0.0.8, and says how
the tests check them. Each page ends with a link to its part of the developer reference.
iohinspector's docstrings cite the page and the decision, for example "Definitions: ECDF,
EC-5".

## Pages

| Topic | Page |
|---|---|
| Runtime and value samples | [alignment](alignment.md) |
| ERT, PAR-k, runtime summary with quantiles | [runtime](runtime.md) |
| Fixed-budget summary, overviews | [fixed-budget](fixed-budget.md) |
| Target and budget grid generation | [targets](targets.md) |
| ECDF and AUC as in IOHanalyzer | [ecdf](ecdf.md) |
| AOCC | [ecdf](ecdf.md) |
| Multi-function aggregation and ranks | [ecdf](ecdf.md) |
| Histograms, violin data | [distributions](distributions.md) |
| Parameters, correlations, positions | [parameters](parameters.md) |
| Constraint penalties | [parameters](parameters.md) |
| KS tests with Holm correction | [comparisons](comparisons.md) |
| Win-fraction heatmap | [comparisons](comparisons.md) |
| Glicko-2 ranking | [glicko2](glicko2.md) |
| Shapley portfolio values | [portfolio](portfolio.md) |
| Cumulative difference plot | [cdp](cdp.md) |
| EAF and EAF differences | [eaf](eaf.md) |
| DSC | [dsc](dsc.md) (DQ-1 to DQ-21 settled from dsc-core or decided) |
| Workbench measures: ERT over several pairs, ECDF bootstrap band, relative targets (new) | [runtime](runtime.md), [ecdf](ecdf.md), [targets](targets.md) |
| Workbench statistics: per-run AOCC, blocks, rankings, sensitivity (new) | [statistics](statistics.md) |

The topics are the metrics of IOHanalyzer that iohinspector reproduces, and
the new measures and statistics of the Workbench of the IOHanalyzer website.
Readers and the dataset format are described in the user guide
([readers](../guide/readers.md), [dataset format](../guide/format.md)).
Multi-objective indicators, robust ranking and attractor networks are not
covered.

## Key answers

| Question | Answer | Decision |
|---|---|---|
| Is a target hit by f < t or f ≤ t, and under maximisation? | f ≤ t when minimising, f ≥ t when maximising, everywhere including the ECDF. | [AL-1](../developer/definitions/alignment.md#al-1), [EC-1](../developer/definitions/ecdf.md#ec-1) |
| Which budget does ERT charge a failed run? | Its own evaluations from run metadata, capped by a user budget. | [RT-1](../developer/definitions/runtime.md#rt-1) |
| What is ERT when no run succeeds? | +∞ (null when there are no runs). | [RT-2](../developer/definitions/runtime.md#rt-2) |
| Which quantile type for runtimes and for function values? | Type 3 for runtimes (over all runs, unfinished as ∞, by default), type 7 for function values. | [RT-5](../developer/definitions/runtime.md#rt-5), [FB-2](../developer/definitions/fixed-budget.md#fb-2) |
| Does an aggregated ECDF weight each (function, dimension) pair or each target equally? | Each pair equally, then each target and run within it; the same as per (pair, target) when every pair has the same number of targets. Only pairs every compared algorithm has, with a warning. | [EC-2](../developer/definitions/ecdf.md#ec-2) |
| How are targets generated? | Log-spaced by default, 10 per (function, dimension) from its observed range; linear and the COCO 51-target grid 10^(2 − k/5), k = 0..50, are available. | [TG-1](../developer/definitions/targets.md#tg-1), [TG-2](../developer/definitions/targets.md#tg-2), [TG-3](../developer/definitions/targets.md#tg-3) |
| Fixed-budget value of a run that stopped before the budget? | Its final best value, carried forward (default), or simulated restarts as an option; the table reports how many runs were still active. Every ECDF, target and fixed-budget, restarts by default: the restarts are sampled as cocopp does (`restarts.SAMPLES`, 1000 draws per run set and number of failed runs, with a fixed seed), and `stopped="restart_exact"` computes their expected value exactly. | [AL-4](../developer/definitions/alignment.md#al-4), [FB-1](../developer/definitions/fixed-budget.md#fb-1), [FB-6](../developer/definitions/fixed-budget.md#fb-6), [EC-7](../developer/definitions/ecdf.md#ec-7) |
| An early comparison found ECDF values of 0.67 and 0.90 on the same data with iohinspector 0.0.8 and IOHanalyzer. Do they differ by definition or by bug? | Both. Definitions: 10 discrete targets with a strict comparison against a continuum of normalised targets; the strict comparison caps IOHanalyzer's default ECDF at 0.90 when every run ends at the best observed value. Bugs in iohinspector: data-derived, shared normalisation bounds, dropped final rows and a truncated budget grid. Worked example in [ecdf](../developer/definitions/ecdf.md#worked-example-why-067-and-090-differ). | [EC-1](../developer/definitions/ecdf.md#ec-1), [EC-5](../developer/definitions/ecdf.md#ec-5), [EC-6](../developer/definitions/ecdf.md#ec-6) |

The [developer reference](../developer/index.md) lists every decision at a glance, the
IOHanalyzer defects the audit found, who decided what, the tolerances of the tests and how
the worked examples were computed.
