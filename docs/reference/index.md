# API reference

Written from the docstrings of the package. The functions that compute a metric name the definition they
implement by its page and number, such as "Definitions: ECDF, EC-5" for decision EC-5 on the page
[ECDF, AUC and AOCC](../definitions/ecdf.md), and the [metrics guide](../guide/metrics.md) says which
to use when.

| module | contents |
|---|---|
| [`DataManager`](manager.md) | opens datasets, selects runs, loads traces |
| [`align`](align.md) | `align_data`: values at budgets or evaluations at targets |
| [`targets`](targets.md) | target and budget grids |
| [`metrics`](metrics.md) | runtime, fixed budget, ECDF, EAF, distributions, parameters, rankings, statistics |
| [`indicators`](indicators.md) | multi-objective quality indicators |
| [`plots`](plots.md) | matplotlib plots |
| [`figures`](figures.md) | publication figures from a `FigureSpec` |
| [`io`](io.md) | readers for IOHexperimenter, COCO, Nevergrad and CSV |
| [`format`](format.md) | the dataset format: writing, scanning, validating |
| [`convert`, `verify`, `upload`](tools.md) | the tools behind the command line |
| [command line](cli.md) | `iohinspector convert`, `verify` and `upload` |

The names of 0.0.x that were removed fail with a hint that says what replaces them; see
[migrating](../migration.md).
