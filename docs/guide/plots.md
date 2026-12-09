# Plots

The functions of `iohinspector.plots` draw with matplotlib and seaborn, for exploring data in a
notebook. They return `(ax, df)`: the axes and the data that was drawn. Pass `ax=` to draw into your own
axes, `file_name=` to save the figure, and `plot_args=` (`BasePlotArgs`, `LinePlotArgs`) to style it.

```python
import matplotlib

matplotlib.use("Agg")
from iohinspector import DataManager
from iohinspector.plots import plot_ecdf, plot_single_function_fixed_budget

manager = DataManager()
manager.add_folder("SO_Data")
runs = manager.select(function_ids=[1]).load(monotonic=True, include_meta_data=True)

ax, ecdf = plot_ecdf(runs, by=["algorithm_name"])
ax, summary = plot_single_function_fixed_budget(runs, by=["algorithm_name"], measures=["geometric_mean"])
```

## What there is

| function | draws | figure kind |
|---|---|---|
| `plot_ecdf` | ECDF of the groups over the budget | `ecdf` |
| `plot_single_function_fixed_budget` | value statistics over the budget | `convergence`, `fixed_budget` |
| `plot_single_function_fixed_target` | ERT and other runtime measures over the targets | `ert` |
| `plot_eaf_single_objective` | the single-objective EAF as a heat map | `eaf` |
| `plot_eaf_pareto`, `plot_eaf_diffs` | the EAF of two objectives, and the difference of two groups | `eaf_difference` |
| `plot_tournament_ranking` | tournament ratings | `win_fractions`, `pairwise_tests` |
| `plot_paretofronts_2d`, `plot_indicator_over_time` | multi-objective runs, indicator values | |
| `plot_robustrank_over_time`, `plot_robustrank_changes` | robust rankings of algorithms | |
| `plot_attractor_network`, `plot_heatmap_single_run` | the positions of one run | |

The [function guide](function-guide.md) shows each of them with its code and its picture. The tutorials
use them on real data: [single-objective](../tutorials/single-objective.md) and
[multi-objective](../tutorials/multi-objective.md).

## Plots and figures

The plot functions keep their behaviour from version 0.0.x. For figures in a paper, and for what the
website draws, use [`iohinspector.figures`](figures.md): the same views as figure kinds of a
`FigureSpec`, with venue presets, colour-blind safe palettes and stable element ids. The figures draw
from the metrics' own results (the ECDF figure draws `get_ecdf`'s frame), so a figure and a
`metrics` call agree to the digit; the older plots do not all do that, and some use their own
defaults.
