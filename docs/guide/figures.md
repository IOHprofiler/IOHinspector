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

![BBOB-style ECDF, IEEE single column](../figures/ecdf-ieee-single.png){ width="400" }

`render(spec, data, fmt=None)` draws `spec.formats[0]` by default: `"pdf"`, `"svg"` or `"png"` (at
`spec.dpi`), or `"pgf"` for LaTeX. `data` is the runs' logged rows (`DataManager.load`).

## The spec

A spec has one or more **panels**; each panel has a `kind` that decides what it draws, its own data
selection (`Data`: `by`, `label`, `where`, `targets`, `at`, `measure`, `options`), a title, axes and
annotations (text, arrow, reference line, shaded region).

* **Venues** (`VENUES`): `lncs`, `ieee`, `acm`, `elsevier` and `generic` set the single-column and
  double-column widths and the fonts of the venue's LaTeX class. `span` is `"single"` or `"double"`;
  `width_cm`, `height_cm` and `aspect` override the size.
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

    ![ecdf](../figures/ecdf-generic-single.png)

* **convergence**

    ![convergence](../figures/kind-convergence.png)

* **fixed_budget**

    ![fixed_budget](../figures/kind-fixed_budget.png)

* **ert**

    ![ert](../figures/kind-ert.png)

* **fixed_budget_ecdf**

    ![fixed_budget_ecdf](../figures/kind-fixed_budget_ecdf.png)

* **target_budget**

    ![target_budget](../figures/kind-target_budget.png)

    ![target_budget, yours against the best](../figures/kind-target_budget-vs_best.png)

* **pairwise_tests**

    ![pairwise_tests](../figures/kind-pairwise_tests.png)

* **win_fractions**

    ![win_fractions](../figures/kind-win_fractions.png)

* **box**

    ![box](../figures/kind-box.png)

* **violin**

    ![violin](../figures/kind-violin.png)

* **histogram**

    ![histogram](../figures/kind-histogram.png)

* **eaf**

    ![eaf](../figures/kind-eaf.png)

* **eaf_difference**

    ![eaf_difference](../figures/kind-eaf_difference.png)

* **shapley**

    ![shapley](../figures/kind-shapley.png)

* **cumulative_difference**

    ![cumulative_difference](../figures/kind-cumulative_difference.png)

* **parallel_coordinates**

    ![parallel_coordinates](../figures/kind-parallel_coordinates.png)

* **marginals**

    ![marginals](../figures/kind-marginals.png)

* **parameter_map**

    ![parameter_map](../figures/kind-parameter_map.png)

* **sensitivity**

    ![sensitivity](../figures/kind-sensitivity.png)

* **atlas**

    ![atlas](../figures/kind-atlas.png)

    `figures.atlas(spec, runs)` is one panel per (function, dimension) pair.

</div>

### Venues

The same ECDF for each venue preset, single and double column:

| venue | single column | double column |
|---|---|---|
| `lncs` | ![ECDF, LNCS preset, single column](../figures/ecdf-lncs-single.png){ width="220" } | ![ECDF, LNCS preset, double column](../figures/ecdf-lncs-double.png){ width="300" } |
| `ieee` | ![ECDF, IEEE preset, single column](../figures/ecdf-ieee-single.png){ width="220" } | ![ECDF, IEEE preset, double column](../figures/ecdf-ieee-double.png){ width="300" } |
| `acm` | ![ECDF, ACM preset, single column](../figures/ecdf-acm-single.png){ width="220" } | ![ECDF, ACM preset, double column](../figures/ecdf-acm-double.png){ width="300" } |
| `elsevier` | ![ECDF, Elsevier preset, single column](../figures/ecdf-elsevier-single.png){ width="220" } | ![ECDF, Elsevier preset, double column](../figures/ecdf-elsevier-double.png){ width="300" } |
| `generic` | ![ECDF, generic preset, single column](../figures/ecdf-generic-single.png){ width="220" } | ![ECDF, generic preset, double column](../figures/ecdf-generic-double.png){ width="300" } |

### Panels and styles

Several panels in one figure, with one highlighted and a dark style for slides:

![ECDF panels with one series highlighted](../figures/ecdf-panels-highlight.png){ width="500" }

![A dark slide style](../figures/ecdf-slides-dark.png){ width="500" }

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
