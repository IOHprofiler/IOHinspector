# Distributions: developer reference

This page is the developer part of [Distributions](../../definitions/distributions.md): the decisions DI-1 to
DI-4, how IOHanalyzer and iohinspector 0.0.8 compute histograms and violins, the
differences, the questions answered in review and the test tolerance. Where the text below
says "above", it means the definitions on that page.

Status: **decided**. Reviewed by Diederick Vermetten (2026-11-06, IOHinspector#16).

## How IOHanalyzer implements it

- `generate_data.hist` (`R/DataSetList.R` 1250–1317): `hist(data, breaks =
  nclass.FD, plot = F)` per DataSet (1295), or with the breaks of the pooled
  sample when `use.equal.bins` (1260–1273, 1290–1293); fewer than two non-NA
  values gives no histogram (1287–1288). `hist` drops non-finite values, so
  failed runs (NA) are excluded. The output width is `breaks[2] - breaks[1]`
  (1310). R's `hist.default` turns a class count into breaks with
  `pretty(range(x), n = breaks, min.n = 1)` and counts with right-closed bins
  and `fuzz = 1e-7` (checked in R 4.3.3).
- `generate_data.PMF` (`R/DataSetList.R` 1232–1236) returns the runtime or
  value sample. The Shiny page draws it through `plot_general_data` with the
  plotly `violin` trace (`R/plotDataSetList.R` 1754–1790): `scalemode =
  'count'`, `spanmode = 'hard'`, box visible, `jitter = 0`. The density is
  computed by plotly.js in the browser: Gaussian kernel, Silverman's rule
  1.059 · min(ssd, IQR/1.349) · n^(−0.2) (`src/traces/violin/calc.js` 95–98
  and 126–128, plotly.js v2.25.2), step bw/3 (line 41), box quartiles by
  plotly's default `linear` method.
- The static ggplot backend (`R/plot.R` 180–225) uses `geom_violin` with
  `bw = 'SJ'` (Sheather–Jones [Sheather1991]), so the two IOHanalyzer
  backends draw different violins for the same data.

## How iohinspector 0.0.8 implements it

There are no histogram, PMF or violin functions in 0.0.8.

## Differences

| Item | IOHanalyzer | iohinspector 0.0.8 | Decided |
|---|---|---|---|
| Histogram breaks | `nclass.FD` + `pretty`, right-closed, per algorithm | none | same as R, ported; pooled over algorithms by default |
| Violin density | plotly.js, Silverman; ggplot: SJ | none | Silverman, as plotly.js |
| Failed runs | dropped silently | – | dropped, count shown |

## Decisions

- **DI-1.**{ #di-1 } Histogram breaks follow R exactly: `nclass.FD` (R 4.3.3), then
  `pretty`, right-closed bins. iohinspector ports `pretty` (R's C routine)
  rather than using numpy's `"fd"` bins, whose edges differ. Golden tests compare edges and
  counts.
- **DI-2.**{ #di-2 } Violin data: Gaussian KDE with Silverman's rule, hard span, as
  plotly.js does; Sheather–Jones is not offered.
- **DI-3.**{ #di-3 } Runtime distributions use successful runs only, and the view
  reports the number of failed runs.
- **DI-4.**{ #di-4 } Equal bins are the default whenever two or more algorithms are
  compared: one set of breaks from the pooled sample of the view, so bins can
  be compared one by one. One algorithm uses its own breaks; per-algorithm
  breaks stay available as an option. Decided in review (Diederick Vermetten, 2026-11-06).

## Questions answered in review

- Q-DI-1 (per-algorithm or equal bins): equal bins by default when two or more
  algorithms are compared. See DI-4.

## Test tolerance

Bin edges and counts must match R exactly. KDE values must agree to a
relative error of 1e-12 for the same evaluation grid.
