# Publication figures and Studio specs

`iohinspector.figures` draws figures for papers from a `FigureSpec`, a JSON-serialisable and validated
description of a figure. The website's figure Studio edits the same spec, so a figure made there and a
figure made in Python are the same bytes.

```python
from pathlib import Path

from iohinspector import DataManager
from iohinspector.figures import FigureSpec, render

manager = DataManager()
manager.add_folder("SO_Data")
runs = manager.load(monotonic=True, include_meta_data=True)

spec = FigureSpec(venue="ieee", span="single", formats=["png"])
Path("ecdf.png").write_bytes(render(spec, runs))
```

![BBOB-style ECDF in the IEEE preset, one column wide: the fraction of targets reached against log10 of the evaluations per dimension, one step line per algorithm labelled at its right end; CMA-ES is highest and RS lowest.](../figures/ecdf-ieee-single.png){ width="400" }

`render(spec, data, fmt=None)` draws `spec.formats[0]` by default: `"pdf"`, `"svg"` or `"png"` (at
`spec.dpi`), or `"pgf"` for LaTeX. `data` is the runs' logged rows (`DataManager.load`).

## The spec

A spec has one or more **panels**; each panel has a `kind` that decides what it draws, its own data
selection (`Data`: `by`, `label`, `where`, `targets`, `at`, `measure`, `options`), a title, axes and
annotations (text, arrow, reference line, shaded region).

* **Venues** (`VENUES`): `lncs`, `ieee`, `acm`, `elsevier` and `generic` set the single-column and
  double-column widths and the fonts of the venue's LaTeX class. `span` is `"single"` or `"double"`;
  `width` and `height` (in `unit`: `cm`, `in` or `pt`) and `aspect` override the size.
* **Palettes** (`PALETTES`): `okabe-ito`, `tol-bright` and `grey` are colour-blind safe, and every series
  also has its own line style and marker; `highlight` shows yours against the others and `family` colours
  related algorithms alike. `series` overrides the look of one series.
* **Styles** (`STYLES`): `paper`, `gecco` and `slides-dark` are named looks as spec fragments, applied
  with `apply_style`.
* **Legend**: `Legend(mode="direct" | "box" | "outside" | "none")`; direct labels are placed at the right,
  ordered by final value.
* `FigureSpec.from_json(text)` and `spec.to_json()` round-trip; unknown keys and invalid values raise.
  `FigureSpec.from_dict` upgrades version 1 specs.

```python
spec = FigureSpec.from_json(FigureSpec(venue="lncs", span="double").to_json())
print(spec.venue, spec.span)
```

## Figure kinds

Every Workbench figure kind is a `Panel.kind`, and each draws the result of one metric.

| kind | shows | metric |
|---|---|---|
| `ecdf` | the BBOB-style ECDF over log10(evaluations / dimension) | `get_ecdf` |
| `convergence` | median and quartile band over the budget, the target as a line | `aggregate_convergence` |
| `fixed_budget` | the value at one budget across functions | `aggregate_convergence` |
| `ert` | ERT over the dimension | `aggregate_running_time` |
| `fixed_budget_ecdf` | ECDF over values | `get_fixed_budget_ecdf` |
| `target_budget` | target against budget (best of, one, yours vs best) | |
| `pairwise_tests`, `win_fractions` | heat maps of the tests and the win fractions | `get_ks_tests`, `get_win_fractions` |
| `box`, `violin`, `histogram` | the distributions of runtimes or values | `get_violin`, `get_histogram` |
| `eaf`, `eaf_difference` | attainment function, and the difference of two groups | `get_eaf`, `get_eaf_difference` |
| `shapley` | each algorithm's share of the portfolio | `get_shapley_values` |
| `cumulative_difference` | RVCompare's cumulative difference plot | `get_cumulative_difference` |
| `parallel_coordinates`, `marginals`, `parameter_map`, `sensitivity` | configurations and parameters | `get_parameter_summary`, `get_sensitivity` |

### The gallery

One figure of each kind, drawn from a small closed-form benchmark. These images are also the
snapshots that the tests compare against (`tests/test_figures/test_snapshots.py`).

<!-- markdownlint-disable-next-line MD033 -->
<div class="grid cards" markdown>

* **ecdf**

    ![BBOB-style ECDF: the fraction of targets reached against log10 of the evaluations per dimension, one step line per algorithm labelled at its right end. CMA-ES ends highest, near 0.72; DE, GA and PSO near 0.4; RS near 0.12.](../figures/ecdf-generic-single.png)

* **convergence**

    ![Convergence: the median best-so-far value with a band from the first to the third quartile, on a log scale, against log10 of the evaluations, one line per algorithm, and the target 0.001 as a dashed line. CMA-ES falls fastest, to about 0.002; RS stays near 30.](../figures/kind-convergence.png)

* **fixed_budget**

    ![Fixed budget: the median value at one budget on each of four problems (f1 and f2 in dimensions 5 and 20), one marker per algorithm on a log scale. CMA-ES is lowest on every problem and RS highest.](../figures/kind-fixed_budget.png)

* **ert**

    ![ERT: the expected running time in evaluations against the dimension, both on log scales, one line per algorithm. RS needs between about 100 and 2000 evaluations; the other four need fewer than 10.](../figures/kind-ert.png)

* **fixed_budget_ecdf**

    ![Fixed-budget ECDF: the fraction of (run, budget) pairs that reached each value, against the value on a log scale. The CMA-ES curve rises first, from about 1e-7; DE, GA and PSO rise from about 0.01; RS rises last, near 10.](../figures/kind-fixed_budget_ecdf.png)

* **target_budget**

    ![Target against budget: a heat map of log10 of the target, from 2 down to -6, against log10 of the evaluations per dimension, each cell in the colour of the algorithm most likely to have reached that target by that budget, darker the more likely. Every coloured cell is CMA-ES's.](../figures/kind-target_budget.png)

    ![Target against budget, CMA-ES against the best of the others: the same axes, each cell coloured by CMA-ES's probability of having reached the target less the best other algorithm's. The cells with a difference lie between the targets 1 and 1e-6.](../figures/kind-target_budget-vs_best.png)

* **pairwise_tests**

    ![Pairwise tests: a five by five grid of the algorithms (CMA-ES, DE, GA, PSO and RS) with the adjusted p-value of each one-sided test of the row against the column; every cell off the diagonal shows 0.00.](../figures/kind-pairwise_tests.png)

* **win_fractions**

    ![Win fractions: a five by five heat map of the fraction of targets on which the row algorithm beats the column algorithm. CMA-ES's row is 1.00 against every other algorithm; the other cells are 0.50, and 0.00 in CMA-ES's column.](../figures/kind-win_fractions.png)

* **box**

    ![Box plots of the best value reached by each algorithm, on a log scale. CMA-ES's box lies between about 0.0005 and 0.01; DE and GA near 0.3; PSO near 2; RS near 25.](../figures/kind-box.png)

* **violin**

    ![Violins of the best value reached by each algorithm, on a log scale, with the median as a line. CMA-ES's violin spans about 1e-4 to 0.05; DE and GA lie near 0.3, PSO near 2 and RS near 25.](../figures/kind-violin.png)

* **histogram**

    ![Histogram of the runtimes of CMA-ES in evaluations: two runs in each bin up to 1000 evaluations and one run in each bin from 1000 to 2000.](../figures/kind-histogram.png)

* **eaf**

    ![EAF: the attainment surfaces at 10, 50 and 90 percent of the runs of CMA-ES and RS, as the value on a log scale against log10 of the evaluations. CMA-ES's surfaces fall to between 1e-4 and 0.1; RS's stay between 10 and 100.](../figures/kind-eaf.png)

* **eaf_difference**

    ![EAF difference of DE minus GA: the value on a log scale against log10 of the evaluations, with shaded cells, in a band that falls from about 100 to 0.1, where DE attains a value more often than GA.](../figures/kind-eaf_difference.png)

* **shapley**

    ![Shapley values: one bar per algorithm for its share of the portfolio. CMA-ES has about 0.55; DE, GA and PSO between 0.1 and 0.16; RS about 0.03.](../figures/kind-shapley.png)

* **cumulative_difference**

    ![Cumulative difference plot of DE against GA: the difference of the cumulative distributions against p from 0 to 1, a zigzag between 0 and 0.2 inside a wide diamond-shaped confidence band that contains 0 everywhere.](../figures/kind-cumulative_difference.png)

* **parallel_coordinates**

    ![Parallel coordinates: one line per configuration through three axes, the parameters sigma and mu and the ECDF AUC, each scaled to [0, 1].](../figures/kind-parallel_coordinates.png)

* **marginals**

    ![Marginals: the mean ECDF AUC against the scaled value of each parameter. The line for mu rises steadily from 0.60 to 0.72; the line for sigma peaks near 0.71 at a scaled value of about 0.2 and falls to 0.62.](../figures/kind-marginals.png)

* **parameter_map**

    ![Parameter map: a three by three heat map of the mean ECDF AUC for each combination of sigma (0.1, 0.3, 1.0) and mu (4, 8, 16), with the value in each cell; the highest, 0.78, is at sigma 0.3 and mu 16.](../figures/kind-parameter_map.png)

* **sensitivity**

    ![Sensitivity: one bar per parameter for the range of the mean ECDF AUC over its values: about 0.125 for mu and 0.09 for sigma.](../figures/kind-sensitivity.png)

* **atlas**

    ![Atlas: four ECDF panels, one per problem (f1 and f2 in dimensions 5 and 20), with one legend for the five algorithms below them; CMA-ES is highest in every panel and RS lowest.](../figures/kind-atlas.png)

    `figures.atlas(spec, runs)` is one panel per (function, dimension) pair.

</div>

### Venues

The same ECDF for each venue preset, single and double column:

| venue | single column | double column |
|---|---|---|
| `lncs` | ![The ECDF of the five algorithms in the LNCS preset, one column wide](../figures/ecdf-lncs-single.png){ width="220" } | ![The ECDF of the five algorithms in the LNCS preset, the full text width](../figures/ecdf-lncs-double.png){ width="300" } |
| `ieee` | ![The ECDF of the five algorithms in the IEEE preset, one column wide](../figures/ecdf-ieee-single.png){ width="220" } | ![The ECDF of the five algorithms in the IEEE preset, the full text width](../figures/ecdf-ieee-double.png){ width="300" } |
| `acm` | ![The ECDF of the five algorithms in the ACM preset, one column wide](../figures/ecdf-acm-single.png){ width="220" } | ![The ECDF of the five algorithms in the ACM preset, the full text width](../figures/ecdf-acm-double.png){ width="300" } |
| `elsevier` | ![The ECDF of the five algorithms in the Elsevier preset, one column wide](../figures/ecdf-elsevier-single.png){ width="220" } | ![The ECDF of the five algorithms in the Elsevier preset, the full text width](../figures/ecdf-elsevier-double.png){ width="300" } |
| `generic` | ![The ECDF of the five algorithms in the generic preset, one column wide](../figures/ecdf-generic-single.png){ width="220" } | ![The ECDF of the five algorithms in the generic preset, the full text width](../figures/ecdf-generic-double.png){ width="300" } |

### Panels and styles

Several panels in one figure, with one highlighted and a dark style for slides:

![Two ECDF panels side by side, (a) dimension 5 and (b) dimension 20, sharing the y axis. PSO is highlighted in a strong colour, GA and RS are grey; the first panel has a dashed line labelled half at 0.5 and an arrow labelled PSO restarts.](../figures/ecdf-panels-highlight.png){ width="500" }

![The same two panels in the slides-dark style: light lines and text on a dark background.](../figures/ecdf-slides-dark.png){ width="500" }

## Panels, frames and elements

Each kind computes a **frame** from the runs and draws only from it: `panel_frames(spec, data)` gives the
frames, and `render(spec, frames=...)` draws exactly the numbers it is given, so the website draws what its
table shows. Every element of a figure has a stable id in the SVG (`p0-s-<series>-cells`, `-bars`, `-box`,
...); `elements(spec, data)` gives their tree with boxes in points, which Studio uses to edit them.

## Python and TeX

* `to_python(spec, data)` writes the figure as matplotlib code, with `rcParams` and a `STYLE` table, to
  continue by hand.
* `render(spec, data, fmt="pgf")` writes a PGF picture to `\input` in a LaTeX document.
* `figures.pgfplots(spec, data, name)` writes the figure as pgfplots, to edit in LaTeX: `name.tex` and
  the tables it reads (`name.csv`, or one per panel). It draws every figure kind: lines and bands,
  points, bars with error bars, box plots, violins, cells with their values, annotations and panels.
  The first line of `name.tex` names the pgfplots libraries to load. Dark and transparent backgrounds
  are not drawn.
* Both leave the font to the document and keep the figure's colours, line widths, dashes, markers,
  sizes and direct labels. `pgf` needs a TeX installation (it measures text); the pgfplots export does
  not. The [`pgfplots` reference](../reference/figures.md#iohinspector.figures.pgfplots) lists the
  columns of each table.
