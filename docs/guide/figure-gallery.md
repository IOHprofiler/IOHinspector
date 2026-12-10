# Figure gallery

<!-- written by scripts/build_figure_gallery.py from tests/test_figures/sample.py: do not edit -->

Each figure of the [gallery](figures.md#the-gallery) of the publication figures, with the
code that draws it. In the code, `runs` stands for your own runs, as `DataManager.load`
returns them (`manager.load(monotonic=True, include_meta_data=True)`, as in the
[quickstart](../getting-started/quickstart.md)).

The pictures are drawn from a synthetic benchmark with no randomness: five algorithms
(CMA-ES, DE, GA, PSO and RS) on two functions in dimensions 5 and 20, and for the
parameter figures one algorithm, ES, in nine configurations of its parameters `sigma` and
`mu`. It is made in
[`tests/test_figures/sample.py`](https://github.com/IOHprofiler/IOHinspector/blob/main/tests/test_figures/sample.py)
of the repository. On your own data, select your own functions, dimensions, algorithms and
parameters (`where`, `by` and `focus` of `Data`). The gallery draws PNG files
(`formats=["png"]` at `dpi`); without them, `render` draws a PDF.

## Figure kinds

One figure of each `Panel.kind` ([figure kinds](figures.md#figure-kinds)), and the
Atlas, which repeats a panel for each (function, dimension) pair.

### ecdf { #ecdf-generic-single }

![BBOB-style ECDF: the fraction of targets reached against log10 of the evaluations per dimension, one step line per algorithm labelled at its right end. CMA-ES ends highest, near 0.72; DE, GA and PSO near 0.4; RS near 0.12.](../figures/ecdf-generic-single.png)

```python
from pathlib import Path

from iohinspector.figures import FigureSpec, render

spec = FigureSpec(formats=["png"], dpi=150)
Path("ecdf-generic-single.png").write_bytes(render(spec, runs))
```

### convergence { #kind-convergence }

![Convergence: the median best-so-far value with a band from the first to the third quartile, on a log scale, against log10 of the evaluations, one line per algorithm, and the target 0.001 as a dashed line. CMA-ES falls fastest, to about 0.002; RS stays near 30.](../figures/kind-convergence.png)

```python
from pathlib import Path

from iohinspector.figures import Data, FigureSpec, Panel, render

spec = FigureSpec(
    panels=[
        Panel(
            "convergence",
            Data(where={"function_id": [1], "dimension": [20]}, at=0.001),
        ),
    ],
    formats=["png"],
    dpi=100,
)
Path("kind-convergence.png").write_bytes(render(spec, runs))
```

### fixed_budget { #kind-fixed_budget }

![Fixed budget: the median value at one budget on each of four problems (f1 and f2 in dimensions 5 and 20), one marker per algorithm on a log scale. CMA-ES is lowest on every problem and RS highest.](../figures/kind-fixed_budget.png)

```python
from pathlib import Path

from iohinspector.figures import FigureSpec, Panel, render

spec = FigureSpec(panels=[Panel("fixed_budget")], formats=["png"], dpi=100)
Path("kind-fixed_budget.png").write_bytes(render(spec, runs))
```

### ert { #kind-ert }

![ERT: the expected running time in evaluations against the dimension, both on log scales, one line per algorithm. RS needs between about 100 and 2000 evaluations; the other four need fewer than 10.](../figures/kind-ert.png)

```python
from pathlib import Path

from iohinspector.figures import Data, FigureSpec, Panel, render

spec = FigureSpec(
    panels=[Panel("ert", Data(where={"function_id": [1]}))],
    formats=["png"],
    dpi=100,
)
Path("kind-ert.png").write_bytes(render(spec, runs))
```

### fixed_budget_ecdf { #kind-fixed_budget_ecdf }

![Fixed-budget ECDF: the fraction of (run, budget) pairs that reached each value, against the value on a log scale. The CMA-ES curve rises first, from about 1e-7; DE, GA and PSO rise from about 0.01; RS rises last, near 10.](../figures/kind-fixed_budget_ecdf.png)

```python
from pathlib import Path

from iohinspector.figures import FigureSpec, Panel, render

spec = FigureSpec(panels=[Panel("fixed_budget_ecdf")], formats=["png"], dpi=100)
Path("kind-fixed_budget_ecdf.png").write_bytes(render(spec, runs))
```

### target_budget { #kind-target_budget }

![Target against budget: a heat map of log10 of the target, from 2 down to -6, against log10 of the evaluations per dimension, each cell in the colour of the algorithm most likely to have reached that target by that budget, darker the more likely. Every coloured cell is CMA-ES's.](../figures/kind-target_budget.png)

```python
from pathlib import Path

from iohinspector.figures import FigureSpec, Panel, render

spec = FigureSpec(panels=[Panel("target_budget")], formats=["png"], dpi=100)
Path("kind-target_budget.png").write_bytes(render(spec, runs))
```

### target_budget, one against the best { #kind-target_budget-vs_best }

![Target against budget, CMA-ES against the best of the others: the same axes, each cell coloured by CMA-ES's probability of having reached the target less the best other algorithm's. The cells with a difference lie between the targets 1 and 1e-6.](../figures/kind-target_budget-vs_best.png)

```python
from pathlib import Path

from iohinspector.figures import Data, FigureSpec, Panel, render

spec = FigureSpec(
    panels=[Panel("target_budget", Data(mode="vs_best", focus="CMA-ES"))],
    formats=["png"],
    dpi=100,
)
Path("kind-target_budget-vs_best.png").write_bytes(render(spec, runs))
```

### pairwise_tests { #kind-pairwise_tests }

![Pairwise tests: a five by five grid of the algorithms (CMA-ES, DE, GA, PSO and RS) with the adjusted p-value of each one-sided test of the row against the column; every cell off the diagonal shows 0.00.](../figures/kind-pairwise_tests.png)

```python
from pathlib import Path

from iohinspector.figures import FigureSpec, Panel, render

spec = FigureSpec(panels=[Panel("pairwise_tests")], formats=["png"], dpi=100)
Path("kind-pairwise_tests.png").write_bytes(render(spec, runs))
```

### win_fractions { #kind-win_fractions }

![Win fractions: a five by five heat map of the fraction of targets on which the row algorithm beats the column algorithm. CMA-ES's row is 1.00 against every other algorithm; the other cells are 0.50, and 0.00 in CMA-ES's column.](../figures/kind-win_fractions.png)

```python
from pathlib import Path

from iohinspector.figures import FigureSpec, Panel, render

spec = FigureSpec(panels=[Panel("win_fractions")], formats=["png"], dpi=100)
Path("kind-win_fractions.png").write_bytes(render(spec, runs))
```

### box { #kind-box }

![Box plots of the best value reached by each algorithm, on a log scale. CMA-ES's box lies between about 0.0005 and 0.01; DE and GA near 0.3; PSO near 2; RS near 25.](../figures/kind-box.png)

```python
from pathlib import Path

from iohinspector.figures import Data, FigureSpec, Panel, render

spec = FigureSpec(
    panels=[Panel("box", Data(where={"function_id": [1], "dimension": [20]}))],
    formats=["png"],
    dpi=100,
)
Path("kind-box.png").write_bytes(render(spec, runs))
```

### violin { #kind-violin }

![Violins of the best value reached by each algorithm, on a log scale, with the median as a line. CMA-ES's violin spans about 1e-4 to 0.05; DE and GA lie near 0.3, PSO near 2 and RS near 25.](../figures/kind-violin.png)

```python
from pathlib import Path

from iohinspector.figures import Data, FigureSpec, Panel, render

spec = FigureSpec(
    panels=[Panel("violin", Data(where={"function_id": [1], "dimension": [20]}))],
    formats=["png"],
    dpi=100,
)
Path("kind-violin.png").write_bytes(render(spec, runs))
```

### histogram { #kind-histogram }

![Histogram of the runtimes of CMA-ES in evaluations: two runs in each bin up to 1000 evaluations and one run in each bin from 1000 to 2000.](../figures/kind-histogram.png)

```python
from pathlib import Path

from iohinspector.figures import Data, FigureSpec, Panel, render

spec = FigureSpec(
    panels=[
        Panel(
            "histogram",
            Data(
                where={"function_id": [1], "dimension": [20]},
                at=0.01,
                measure="runtime",
            ),
        ),
    ],
    formats=["png"],
    dpi=100,
)
Path("kind-histogram.png").write_bytes(render(spec, runs))
```

### eaf { #kind-eaf }

![EAF: the attainment surfaces at 10, 50 and 90 percent of the runs of CMA-ES and RS, as the value on a log scale against log10 of the evaluations. CMA-ES's surfaces fall to between 1e-4 and 0.1; RS's stay between 10 and 100.](../figures/kind-eaf.png)

```python
from pathlib import Path

from iohinspector.figures import Data, FigureSpec, Panel, render

spec = FigureSpec(
    panels=[
        Panel(
            "eaf",
            Data(
                where={
                    "function_id": [1],
                    "dimension": [20],
                    "algorithm_name": ["CMA-ES", "RS"],
                },
            ),
        ),
    ],
    formats=["png"],
    dpi=100,
)
Path("kind-eaf.png").write_bytes(render(spec, runs))
```

### eaf_difference { #kind-eaf_difference }

![EAF difference of DE minus GA: the value on a log scale against log10 of the evaluations, with shaded cells, in a band that falls from about 100 to 0.1, where DE attains a value more often than GA.](../figures/kind-eaf_difference.png)

```python
from pathlib import Path

from iohinspector.figures import Data, FigureSpec, Panel, render

spec = FigureSpec(
    panels=[
        Panel(
            "eaf_difference",
            Data(
                where={
                    "function_id": [1],
                    "dimension": [20],
                    "algorithm_name": ["DE", "GA"],
                },
            ),
        ),
    ],
    formats=["png"],
    dpi=100,
)
Path("kind-eaf_difference.png").write_bytes(render(spec, runs))
```

### shapley { #kind-shapley }

![Shapley values: one bar per algorithm for its share of the portfolio. CMA-ES has about 0.55; DE, GA and PSO between 0.1 and 0.16; RS about 0.03.](../figures/kind-shapley.png)

```python
from pathlib import Path

from iohinspector.figures import FigureSpec, Panel, render

spec = FigureSpec(panels=[Panel("shapley")], formats=["png"], dpi=100)
Path("kind-shapley.png").write_bytes(render(spec, runs))
```

### cumulative_difference { #kind-cumulative_difference }

![Cumulative difference plot of DE against GA: the difference of the cumulative distributions against p from 0 to 1, a zigzag between 0 and 0.2 inside a wide diamond-shaped confidence band that contains 0 everywhere.](../figures/kind-cumulative_difference.png)

```python
from pathlib import Path

from iohinspector.figures import Data, FigureSpec, Panel, render

spec = FigureSpec(
    panels=[
        Panel(
            "cumulative_difference",
            Data(
                where={
                    "function_id": [1],
                    "dimension": [20],
                    "algorithm_name": ["DE", "GA"],
                },
            ),
        ),
    ],
    formats=["png"],
    dpi=100,
)
Path("kind-cumulative_difference.png").write_bytes(render(spec, runs))
```

### parallel_coordinates { #kind-parallel_coordinates }

![Parallel coordinates: one line per configuration through three axes, the parameters sigma and mu and the ECDF AUC, each scaled to [0, 1].](../figures/kind-parallel_coordinates.png)

```python
from pathlib import Path

from iohinspector.figures import Data, FigureSpec, Panel, render

spec = FigureSpec(
    panels=[Panel("parallel_coordinates", Data(by=["sigma", "mu"]))],
    formats=["png"],
    dpi=100,
)
Path("kind-parallel_coordinates.png").write_bytes(render(spec, runs))
```

### marginals { #kind-marginals }

![Marginals: the mean ECDF AUC against the scaled value of each parameter. The line for mu rises steadily from 0.60 to 0.72; the line for sigma peaks near 0.71 at a scaled value of about 0.2 and falls to 0.62.](../figures/kind-marginals.png)

```python
from pathlib import Path

from iohinspector.figures import Data, FigureSpec, Panel, render

spec = FigureSpec(
    panels=[Panel("marginals", Data(by=["sigma", "mu"]))],
    formats=["png"],
    dpi=100,
)
Path("kind-marginals.png").write_bytes(render(spec, runs))
```

### parameter_map { #kind-parameter_map }

![Parameter map: a three by three heat map of the mean ECDF AUC for each combination of sigma (0.1, 0.3, 1.0) and mu (4, 8, 16), with the value in each cell; the highest, 0.78, is at sigma 0.3 and mu 16.](../figures/kind-parameter_map.png)

```python
from pathlib import Path

from iohinspector.figures import Data, FigureSpec, Panel, render

spec = FigureSpec(
    panels=[Panel("parameter_map", Data(by=["sigma", "mu"]))],
    formats=["png"],
    dpi=100,
)
Path("kind-parameter_map.png").write_bytes(render(spec, runs))
```

### sensitivity { #kind-sensitivity }

![Sensitivity: one bar per parameter for the range of the mean ECDF AUC over its values: about 0.125 for mu and 0.09 for sigma.](../figures/kind-sensitivity.png)

```python
from pathlib import Path

from iohinspector.figures import Data, FigureSpec, Panel, render

spec = FigureSpec(
    panels=[Panel("sensitivity", Data(by=["sigma", "mu"]))],
    formats=["png"],
    dpi=100,
)
Path("kind-sensitivity.png").write_bytes(render(spec, runs))
```

### atlas { #kind-atlas }

![Atlas: four ECDF panels, one per problem (f1 and f2 in dimensions 5 and 20), with one legend for the five algorithms below them; CMA-ES is highest in every panel and RS lowest.](../figures/kind-atlas.png)

```python
from pathlib import Path

from iohinspector.figures import FigureSpec, atlas, render

spec = FigureSpec(span="double", formats=["png"], dpi=100)
spec = atlas(spec, runs)
Path("kind-atlas.png").write_bytes(render(spec, runs))
```

## Venues

The default figure, the ECDF, in each venue preset: one column (`span` `"single"`,
the default) and the full text width (`"double"`). The generic preset in one column
is the [ecdf](figure-gallery.md#ecdf-generic-single) figure above.

### lncs, single column { #ecdf-lncs-single }

![The ECDF of the five algorithms in the LNCS preset, one column wide](../figures/ecdf-lncs-single.png)

```python
from pathlib import Path

from iohinspector.figures import FigureSpec, render

spec = FigureSpec(venue="lncs", formats=["png"], dpi=150)
Path("ecdf-lncs-single.png").write_bytes(render(spec, runs))
```

### lncs, double column { #ecdf-lncs-double }

![The ECDF of the five algorithms in the LNCS preset, the full text width](../figures/ecdf-lncs-double.png)

```python
from pathlib import Path

from iohinspector.figures import FigureSpec, render

spec = FigureSpec(venue="lncs", span="double", formats=["png"], dpi=150)
Path("ecdf-lncs-double.png").write_bytes(render(spec, runs))
```

### ieee, single column { #ecdf-ieee-single }

![The ECDF of the five algorithms in the IEEE preset, one column wide](../figures/ecdf-ieee-single.png)

```python
from pathlib import Path

from iohinspector.figures import FigureSpec, render

spec = FigureSpec(venue="ieee", formats=["png"], dpi=150)
Path("ecdf-ieee-single.png").write_bytes(render(spec, runs))
```

### ieee, double column { #ecdf-ieee-double }

![The ECDF of the five algorithms in the IEEE preset, the full text width](../figures/ecdf-ieee-double.png)

```python
from pathlib import Path

from iohinspector.figures import FigureSpec, render

spec = FigureSpec(venue="ieee", span="double", formats=["png"], dpi=150)
Path("ecdf-ieee-double.png").write_bytes(render(spec, runs))
```

### acm, single column { #ecdf-acm-single }

![The ECDF of the five algorithms in the ACM preset, one column wide](../figures/ecdf-acm-single.png)

```python
from pathlib import Path

from iohinspector.figures import FigureSpec, render

spec = FigureSpec(venue="acm", formats=["png"], dpi=150)
Path("ecdf-acm-single.png").write_bytes(render(spec, runs))
```

### acm, double column { #ecdf-acm-double }

![The ECDF of the five algorithms in the ACM preset, the full text width](../figures/ecdf-acm-double.png)

```python
from pathlib import Path

from iohinspector.figures import FigureSpec, render

spec = FigureSpec(venue="acm", span="double", formats=["png"], dpi=150)
Path("ecdf-acm-double.png").write_bytes(render(spec, runs))
```

### elsevier, single column { #ecdf-elsevier-single }

![The ECDF of the five algorithms in the Elsevier preset, one column wide](../figures/ecdf-elsevier-single.png)

```python
from pathlib import Path

from iohinspector.figures import FigureSpec, render

spec = FigureSpec(venue="elsevier", formats=["png"], dpi=150)
Path("ecdf-elsevier-single.png").write_bytes(render(spec, runs))
```

### elsevier, double column { #ecdf-elsevier-double }

![The ECDF of the five algorithms in the Elsevier preset, the full text width](../figures/ecdf-elsevier-double.png)

```python
from pathlib import Path

from iohinspector.figures import FigureSpec, render

spec = FigureSpec(venue="elsevier", span="double", formats=["png"], dpi=150)
Path("ecdf-elsevier-double.png").write_bytes(render(spec, runs))
```

### generic, double column { #ecdf-generic-double }

![The ECDF of the five algorithms in the generic preset, the full text width](../figures/ecdf-generic-double.png)

```python
from pathlib import Path

from iohinspector.figures import FigureSpec, render

spec = FigureSpec(span="double", formats=["png"], dpi=150)
Path("ecdf-generic-double.png").write_bytes(render(spec, runs))
```

## Panels and styles

Several panels in one figure, with one algorithm highlighted and annotations in the
axes' units, and the same figure in a named style for slides.

### Two panels, a highlight and annotations { #ecdf-panels-highlight }

![Two ECDF panels side by side, (a) dimension 5 and (b) dimension 20, sharing the y axis. PSO is highlighted in a strong colour, GA and RS are grey; the first panel has a dashed line labelled half at 0.5 and an arrow labelled PSO restarts.](../figures/ecdf-panels-highlight.png)

```python
from pathlib import Path

from iohinspector.figures import (
    Annotation,
    Data,
    FigureSpec,
    Layout,
    Legend,
    Panel,
    Series,
    render,
)

spec = FigureSpec(
    panels=[
        Panel(
            data=Data(where={"dimension": [5]}),
            title="$d$ = 5",
            annotations=[
                Annotation("line", "half", y=0.5),
                Annotation("arrow", "PSO restarts", x=100, y=0.45, x2=3, y2=0.8),
            ],
        ),
        Panel(data=Data(where={"dimension": [20]}), title="$d$ = 20"),
    ],
    layout=Layout(columns=2, labels="letters", share_y=True),
    span="double",
    palette="highlight",
    series={
        "PSO": Series(highlight="yours"),
        "GA": Series(highlight="other"),
        "RS": Series(highlight="other"),
    },
    legend=Legend(others=True),
    formats=["png"],
    dpi=150,
)
Path("ecdf-panels-highlight.png").write_bytes(render(spec, runs))
```

### The slides-dark style { #ecdf-slides-dark }

![The same two panels in the slides-dark style: light lines and text on a dark background.](../figures/ecdf-slides-dark.png)

```python
from pathlib import Path

from iohinspector.figures import (
    Annotation,
    Data,
    FigureSpec,
    Layout,
    Legend,
    Panel,
    Series,
    apply_style,
    render,
)

spec = FigureSpec(
    panels=[
        Panel(
            data=Data(where={"dimension": [5]}),
            title="$d$ = 5",
            annotations=[
                Annotation("line", "half", y=0.5),
                Annotation("arrow", "PSO restarts", x=100, y=0.45, x2=3, y2=0.8),
            ],
        ),
        Panel(data=Data(where={"dimension": [20]}), title="$d$ = 20"),
    ],
    layout=Layout(columns=2, labels="letters", share_y=True),
    span="double",
    palette="highlight",
    series={
        "PSO": Series(highlight="yours"),
        "GA": Series(highlight="other"),
        "RS": Series(highlight="other"),
    },
    legend=Legend(others=True),
    formats=["png"],
    dpi=150,
)
spec = apply_style(spec, "slides-dark")
Path("ecdf-slides-dark.png").write_bytes(render(spec, runs))
```
