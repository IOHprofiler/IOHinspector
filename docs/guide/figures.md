# Publication figures and Studio specs

`iohinspector.figures` draws figures for papers from a `FigureSpec`, a JSON-serialisable and validated
description of a figure. Studio, the figure editor of the IOHanalyzer website, edits the same spec, so a
figure made there and a figure made in Python are the same bytes. The examples use the data of the
[quickstart](../getting-started/quickstart.md), and each picture under a block of code is what that code
draws.

```python
from pathlib import Path

from iohinspector import DataManager
from iohinspector.figures import FigureSpec, render

manager = DataManager()
manager.add_folder("SO_Data")
runs = manager.load(monotonic=True, include_meta_data=True)

spec = FigureSpec(venue="ieee", span="single", formats=["png"], dpi=150)
Path("ecdf-ieee.png").write_bytes(render(spec, runs))
```

![BBOB-style ECDF in the IEEE preset, one column wide: the fraction of targets reached against log10 of the evaluations per dimension, one step line per algorithm labelled at its right end. HillClimber (solid, circles) ends near 0.81 and RandomSearch (dashed, squares) near 0.66; RandomSearch is slightly ahead below about 10 evaluations per dimension.](../assets/figures/ecdf-ieee.png){ width="400" }

`render(spec, data, fmt=None)` draws `spec.formats[0]` by default: `"pdf"`, `"svg"` or `"png"` (at
`spec.dpi`), or `"pgf"` for LaTeX. `data` is the runs' logged rows (`DataManager.load`). The default
figure is the ECDF of each algorithm over the default targets of each (function, dimension) pair, with
runs that stopped early continued by simulated restarts, as `metrics.get_ecdf` computes it. As for the
metrics, `Data.maximization` is `None` by default: the direction comes from the runs' `maximization`
column when `data` has it (load with `include_meta_data=True`), else smaller values are better. Set
`Data(maximization=True)` or `False` in a panel to override it.

## The spec

A spec has one or more **panels**; each panel has a `kind` that decides what it draws, its own data
selection (`Data`: `by`, `label`, `where`, `targets`, `at`, `measure`, `options`), a title, axes and
annotations (text, arrow, reference line, shaded region).

* **Venues** (`VENUES`): `lncs`, `ieee`, `acm`, `elsevier` and `generic` set the single-column and
  double-column widths and the fonts of the venue's LaTeX class; `generic` is set in Inter, the typeface
  of the plots and of this site, which ships with iohinspector. `span` is `"single"` or `"double"`;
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

## Worked examples

### One function

Kinds that show one problem need it selected: `convergence`, `box`, `violin` and `histogram` take one
(function, dimension) pair, `cumulative_difference` one pair and two groups, and `ert` one function
(its x axis is the dimension). Without a selection they raise an error that says so. `Data(where=...)`
keeps the runs whose column values are listed:

```python
from iohinspector.figures import Data, Panel

sphere = Data(where={"function_id": [1], "dimension": [2]})
spec = FigureSpec(venue="lncs", panels=[Panel("convergence", sphere)], formats=["png"], dpi=150)
Path("convergence.png").write_bytes(render(spec, runs))
```

![Convergence on the sphere in the LNCS preset: the median best-so-far value of each algorithm on a log scale, from about 20 at the first evaluation, with a band from the first to the third quartile, against log10 of the evaluations from 0 to 3. HillClimber (solid) falls to about 0.002 at 1000 evaluations, RandomSearch (dashed) to about 0.05; the bands overlap only below about 20 evaluations.](../assets/figures/convergence.png){ width="400" }

`Data` also sets the groups (`by`, default `["algorithm_name"]`) and their labels (`label`, a template
such as `"{algorithm_name} ({popsize})"`), the targets of an ECDF (`targets`: `"log-linear"`,
`"linear"` or `"bbob"`), and the target or budget a kind is drawn at (`at` and `measure`).

### Two panels, a highlight and annotations

A spec takes a list of panels, each with its own data, title and annotations in the axes' units (here
evaluations per dimension and the fraction of targets). `Layout` places them; the `highlight`
palette draws the series marked `yours` strongly and the `other` ones in grey:

```python
from iohinspector.figures import Annotation, Layout, Series

panels = FigureSpec(
    panels=[
        Panel(
            data=Data(where={"function_id": [1]}),
            title="Sphere",
            annotations=[Annotation("line", "half of the targets", y=0.5)],
        ),
        Panel(
            data=Data(where={"function_id": [2]}),
            title="Ellipsoid",
            annotations=[Annotation("arrow", "random search stalls", x=30, y=0.53, x2=1.5, y2=0.85)],
        ),
    ],
    layout=Layout(columns=2, labels="letters", share_y=True),
    span="double",
    aspect=0.4,
    palette="highlight",
    series={"HillClimber": Series(highlight="yours"), "RandomSearch": Series(highlight="other")},
    formats=["png"],
    dpi=150,
)
Path("ecdf-panels.png").write_bytes(render(panels, runs))
```

![Two ECDF panels side by side, (a) Sphere and (b) Ellipsoid, sharing the y axis, the fraction of targets reached against log10 of the evaluations per dimension. HillClimber is drawn in a strong orange and RandomSearch in grey, each labelled at its right end. The first panel has a dashed horizontal line labelled half of the targets at 0.5; the second has an arrow labelled random search stalls that points at the flat stretch of the RandomSearch line near 0.53.](../assets/figures/ecdf-panels.png)

`add_panels(spec, other)` appends the panels of another spec, as Studio's *Add a panel* does.

### A named style

`STYLES` holds named looks as spec fragments: `paper` (a serif font and grids), `gecco` (the ACM
one-column preset) and `slides-dark` (a 16:9 slide on a dark background). `apply_style` merges one
into a spec:

```python
from iohinspector.figures import apply_style

slides = apply_style(panels, "slides-dark")
Path("ecdf-slides.png").write_bytes(render(slides, runs))
```

![The same two panels in the slides-dark style: a wide figure with light text and lines on a dark background, HillClimber highlighted in orange and RandomSearch in grey.](../assets/figures/ecdf-slides.png)

### The Atlas

`atlas(spec, runs)` repeats the first panel of a spec once for each (function, dimension) pair, a row
per function and a column per dimension, with shared axes and one legend:

```python
from iohinspector.figures import atlas

grid = atlas(FigureSpec(span="double", formats=["png"], dpi=150), runs)
Path("ecdf-atlas.png").write_bytes(render(grid, runs))
```

![Atlas of the example data: two ECDF panels, f1 d2 above f2 d2, with one legend below them for HillClimber (solid, circles) and RandomSearch (dashed, squares). HillClimber ends higher in both, near 0.76 and 0.86, against 0.54 and 0.77 for RandomSearch.](../assets/figures/ecdf-atlas.png)

### pgfplots for LaTeX

`pgfplots(spec, runs, name)` returns the files of a pgfplots picture: `name.tex`, and the numbers as
CSV, one file per panel for several panels. Write them next to the LaTeX document:

```python
from iohinspector.figures import pgfplots

files = pgfplots(panels, runs, "ecdf-panels")    # ecdf-panels.tex, -p0.csv and -p1.csv
for file_name, content in files.items():
    Path(file_name).write_bytes(content)
print(files["ecdf-panels.tex"].decode().splitlines()[0])    # % needs \usepgfplotslibrary{groupplots}
```

```latex
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}    % the libraries the first line of ecdf-panels.tex names

\begin{figure}
  \input{ecdf-panels.tex}
\end{figure}
```

The picture sets no font, so it takes the document's. [Python and TeX](#python-and-tex) has the other
exports.

## Figure kinds

Every figure kind of the Workbench, the analysis view of the IOHanalyzer website, is a `Panel.kind`,
and each draws the result of one metric.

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

One figure of each kind, drawn from a small closed-form benchmark of five algorithms (CMA-ES, DE, GA,
PSO and RS) on two functions in dimensions 5 and 20, made in `tests/test_figures/sample.py`, not from
the example data. These images are also the snapshots that the tests compare against
(`tests/test_figures/test_snapshots.py`). Click a figure for the code that draws it, in the
[figure gallery](figure-gallery.md).

<!-- markdownlint-disable-next-line MD033 -->
<div class="grid cards" markdown>

* [**ecdf**](figure-gallery.md#ecdf-generic-single)

    [![BBOB-style ECDF: the fraction of targets reached against log10 of the evaluations per dimension, one step line per algorithm labelled at its right end. CMA-ES ends highest, near 0.72; DE, GA and PSO near 0.4; RS near 0.12.](../figures/ecdf-generic-single.png)](figure-gallery.md#ecdf-generic-single)

* [**convergence**](figure-gallery.md#kind-convergence)

    [![Convergence: the median best-so-far value with a band from the first to the third quartile, on a log scale, against log10 of the evaluations, one line per algorithm, and the target 0.001 as a dashed line. CMA-ES falls fastest, to about 0.002; RS stays near 30.](../figures/kind-convergence.png)](figure-gallery.md#kind-convergence)

* [**fixed_budget**](figure-gallery.md#kind-fixed_budget)

    [![Fixed budget: the median value at one budget on each of four problems (f1 and f2 in dimensions 5 and 20), one marker per algorithm on a log scale. CMA-ES is lowest on every problem and RS highest.](../figures/kind-fixed_budget.png)](figure-gallery.md#kind-fixed_budget)

* [**ert**](figure-gallery.md#kind-ert)

    [![ERT: the expected running time in evaluations against the dimension, both on log scales, one line per algorithm. RS needs between about 100 and 2000 evaluations; the other four need fewer than 10.](../figures/kind-ert.png)](figure-gallery.md#kind-ert)

* [**fixed_budget_ecdf**](figure-gallery.md#kind-fixed_budget_ecdf)

    [![Fixed-budget ECDF: the fraction of (run, budget) pairs that reached each value, against the value on a log scale. The CMA-ES curve rises first, from about 1e-7; DE, GA and PSO rise from about 0.01; RS rises last, near 10.](../figures/kind-fixed_budget_ecdf.png)](figure-gallery.md#kind-fixed_budget_ecdf)

* [**target_budget**](figure-gallery.md#kind-target_budget)

    [![Target against budget: a heat map of log10 of the target, from 2 down to -6, against log10 of the evaluations per dimension, each cell in the colour of the algorithm most likely to have reached that target by that budget, darker the more likely. Every coloured cell is CMA-ES's.](../figures/kind-target_budget.png)](figure-gallery.md#kind-target_budget)

    [![Target against budget, CMA-ES against the best of the others: the same axes, each cell coloured by CMA-ES's probability of having reached the target less the best other algorithm's. The cells with a difference lie between the targets 1 and 1e-6.](../figures/kind-target_budget-vs_best.png)](figure-gallery.md#kind-target_budget-vs_best)

* [**pairwise_tests**](figure-gallery.md#kind-pairwise_tests)

    [![Pairwise tests: a five by five grid of the algorithms (CMA-ES, DE, GA, PSO and RS) with the adjusted p-value of each one-sided test of the row against the column; every cell off the diagonal shows 0.00.](../figures/kind-pairwise_tests.png)](figure-gallery.md#kind-pairwise_tests)

* [**win_fractions**](figure-gallery.md#kind-win_fractions)

    [![Win fractions: a five by five heat map of the fraction of targets on which the row algorithm beats the column algorithm. CMA-ES's row is 1.00 against every other algorithm; the other cells are 0.50, and 0.00 in CMA-ES's column.](../figures/kind-win_fractions.png)](figure-gallery.md#kind-win_fractions)

* [**box**](figure-gallery.md#kind-box)

    [![Box plots of the best value reached by each algorithm, on a log scale. CMA-ES's box lies between about 0.0005 and 0.01; DE and GA near 0.3; PSO near 2; RS near 25.](../figures/kind-box.png)](figure-gallery.md#kind-box)

* [**violin**](figure-gallery.md#kind-violin)

    [![Violins of the best value reached by each algorithm, on a log scale, with the median as a line. CMA-ES's violin spans about 1e-4 to 0.05; DE and GA lie near 0.3, PSO near 2 and RS near 25.](../figures/kind-violin.png)](figure-gallery.md#kind-violin)

* [**histogram**](figure-gallery.md#kind-histogram)

    [![Histogram of the runtimes of CMA-ES in evaluations: two runs in each bin up to 1000 evaluations and one run in each bin from 1000 to 2000.](../figures/kind-histogram.png)](figure-gallery.md#kind-histogram)

* [**eaf**](figure-gallery.md#kind-eaf)

    [![EAF: the attainment surfaces at 10, 50 and 90 percent of the runs of CMA-ES and RS, as the value on a log scale against log10 of the evaluations. CMA-ES's surfaces fall to between 1e-4 and 0.1; RS's stay between 10 and 100.](../figures/kind-eaf.png)](figure-gallery.md#kind-eaf)

* [**eaf_difference**](figure-gallery.md#kind-eaf_difference)

    [![EAF difference of DE minus GA: the value on a log scale against log10 of the evaluations, with shaded cells, in a band that falls from about 100 to 0.1, where DE attains a value more often than GA.](../figures/kind-eaf_difference.png)](figure-gallery.md#kind-eaf_difference)

* [**shapley**](figure-gallery.md#kind-shapley)

    [![Shapley values: one bar per algorithm for its share of the portfolio. CMA-ES has about 0.55; DE, GA and PSO between 0.1 and 0.16; RS about 0.03.](../figures/kind-shapley.png)](figure-gallery.md#kind-shapley)

* [**cumulative_difference**](figure-gallery.md#kind-cumulative_difference)

    [![Cumulative difference plot of DE against GA: the difference of the cumulative distributions against p from 0 to 1, a zigzag between 0 and 0.2 inside a wide diamond-shaped confidence band that contains 0 everywhere.](../figures/kind-cumulative_difference.png)](figure-gallery.md#kind-cumulative_difference)

* [**parallel_coordinates**](figure-gallery.md#kind-parallel_coordinates)

    [![Parallel coordinates: one line per configuration through three axes, the parameters sigma and mu and the ECDF AUC, each scaled to [0, 1].](../figures/kind-parallel_coordinates.png)](figure-gallery.md#kind-parallel_coordinates)

* [**marginals**](figure-gallery.md#kind-marginals)

    [![Marginals: the mean ECDF AUC against the scaled value of each parameter. The line for mu rises steadily from 0.60 to 0.72; the line for sigma peaks near 0.71 at a scaled value of about 0.2 and falls to 0.62.](../figures/kind-marginals.png)](figure-gallery.md#kind-marginals)

* [**parameter_map**](figure-gallery.md#kind-parameter_map)

    [![Parameter map: a three by three heat map of the mean ECDF AUC for each combination of sigma (0.1, 0.3, 1.0) and mu (4, 8, 16), with the value in each cell; the highest, 0.78, is at sigma 0.3 and mu 16.](../figures/kind-parameter_map.png)](figure-gallery.md#kind-parameter_map)

* [**sensitivity**](figure-gallery.md#kind-sensitivity)

    [![Sensitivity: one bar per parameter for the range of the mean ECDF AUC over its values: about 0.125 for mu and 0.09 for sigma.](../figures/kind-sensitivity.png)](figure-gallery.md#kind-sensitivity)

* [**atlas**](figure-gallery.md#kind-atlas)

    [![Atlas: four ECDF panels, one per problem (f1 and f2 in dimensions 5 and 20), with one legend for the five algorithms below them; CMA-ES is highest in every panel and RS lowest.](../figures/kind-atlas.png)](figure-gallery.md#kind-atlas)

    `figures.atlas(spec, runs)` is one panel per (function, dimension) pair.

</div>

### Venues

The same ECDF of the gallery benchmark for each venue preset, single and double column (click
one for its code):

| venue | single column | double column |
|---|---|---|
| `lncs` | [![The ECDF of the five algorithms in the LNCS preset, one column wide](../figures/ecdf-lncs-single.png){ width="220" }](figure-gallery.md#ecdf-lncs-single) | [![The ECDF of the five algorithms in the LNCS preset, the full text width](../figures/ecdf-lncs-double.png){ width="300" }](figure-gallery.md#ecdf-lncs-double) |
| `ieee` | [![The ECDF of the five algorithms in the IEEE preset, one column wide](../figures/ecdf-ieee-single.png){ width="220" }](figure-gallery.md#ecdf-ieee-single) | [![The ECDF of the five algorithms in the IEEE preset, the full text width](../figures/ecdf-ieee-double.png){ width="300" }](figure-gallery.md#ecdf-ieee-double) |
| `acm` | [![The ECDF of the five algorithms in the ACM preset, one column wide](../figures/ecdf-acm-single.png){ width="220" }](figure-gallery.md#ecdf-acm-single) | [![The ECDF of the five algorithms in the ACM preset, the full text width](../figures/ecdf-acm-double.png){ width="300" }](figure-gallery.md#ecdf-acm-double) |
| `elsevier` | [![The ECDF of the five algorithms in the Elsevier preset, one column wide](../figures/ecdf-elsevier-single.png){ width="220" }](figure-gallery.md#ecdf-elsevier-single) | [![The ECDF of the five algorithms in the Elsevier preset, the full text width](../figures/ecdf-elsevier-double.png){ width="300" }](figure-gallery.md#ecdf-elsevier-double) |
| `generic` | [![The ECDF of the five algorithms in the generic preset, one column wide](../figures/ecdf-generic-single.png){ width="220" }](figure-gallery.md#ecdf-generic-single) | [![The ECDF of the five algorithms in the generic preset, the full text width](../figures/ecdf-generic-double.png){ width="300" }](figure-gallery.md#ecdf-generic-double) |

### Panels and styles

Several panels in one figure, with one algorithm highlighted, and a dark style for slides, on the
gallery benchmark (click one for its code; [worked examples](#worked-examples) has the same on the
example data):

[![Two ECDF panels side by side, (a) dimension 5 and (b) dimension 20, sharing the y axis. PSO is highlighted in a strong colour, GA and RS are grey; the first panel has a dashed line labelled half at 0.5 and an arrow labelled PSO restarts.](../figures/ecdf-panels-highlight.png){ width="500" }](figure-gallery.md#ecdf-panels-highlight)

[![The same two panels in the slides-dark style: light lines and text on a dark background.](../figures/ecdf-slides-dark.png){ width="500" }](figure-gallery.md#ecdf-slides-dark)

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
