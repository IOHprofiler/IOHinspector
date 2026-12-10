# IOHinspector

**Benchmark data of optimization heuristics, from the logs to the figure.** IOHinspector loads the
logs of iterative optimization heuristics, from
[IOHexperimenter](https://github.com/IOHprofiler/IOHexperimenter), COCO, Nevergrad or your own CSV
files, keeps them in one open dataset format, and computes what
[IOHanalyzer](https://iohanalyzer.liacs.nl/) shows: running times, fixed-budget values, ECDFs,
attainment functions, rankings and statistical comparisons, for single- and multi-objective runs.
It is the analysis engine of the [new IOHanalyzer website](https://coaxium.liacs.nl), and a Python
library for notebooks and for data too large for a website.

![ECDF of HillClimber and RandomSearch: the fraction of (run, target) pairs reached against the function evaluations; HillClimber ends near 0.8, RandomSearch near 0.55](assets/examples/ecdf.png){ width="24%" }
![Expected running time of HillClimber and RandomSearch against the target value, both on log scales; only HillClimber reaches the hardest targets](assets/examples/fixed_target.png){ width="24%" }
![Empirical attainment function of HillClimber as a blue heat map of the best-so-far value against the function evaluations, with the median run as a line](assets/examples/eaf_single_objective.png){ width="24%" }
![EAF difference between NSGA2 and SMS-EMOA on two objectives, on a diverging blue-orange scale centred on zero](assets/examples/eaf_diffs.png){ width="24%" }

```python
from iohinspector import DataManager, metrics, targets

manager = DataManager()
manager.add_folder("SO_Data")    # a folder, a file or an archive, in any supported format
runs = manager.select(function_ids=[1]).load(monotonic=True, include_meta_data=True)

ecdf = metrics.get_ecdf(runs, targets.get_ecdf_targets(runs), by=["algorithm_name"])
print(ecdf)
```

`SO_Data` is example data from
[`examples/`](https://github.com/IOHprofiler/IOHinspector/tree/main/examples) in the repository
(`git clone --depth 1 https://github.com/IOHprofiler/IOHinspector` gets it); run the code from that
folder. `include_meta_data=True` adds the algorithm, function and dimension to every row, which the
metrics group by.

```bash
pip install iohinspector
```

## Why IOHinspector

<!-- markdownlint-disable-next-line MD033 -->
<div class="grid cards" markdown>

- **Every source, one data model**

    ---

    Readers for IOHexperimenter, COCO, Nevergrad and CSV files put any benchmark log into four
    tables (runs, descriptors, trace and positions), losslessly, stored as Parquet. A converter and
    a verifier check the result against the original files. [The data model →](guide/data-model.md)

- **Defined, not just implemented**

    ---

    Running times, fixed-budget values, ECDFs with their AUC and AOCC, distributions, parameters
    and attainment functions, each with a written definition with numbered decisions, tested
    against IOHanalyzer, COCO's `cocopp` and the published DSCTool example where they exist. The
    multi-objective indicators come from moocore and have no definitions page yet.
    [Definitions →](definitions/index.md)

- **Statistics and rankings**

    ---

    Deep Statistical Comparison, Glicko-2 and Elo tournaments, win fractions and significance
    tests over problems, ranks over the budget, and the sensitivity to an algorithm's parameters.
    [Statistics →](guide/statistics.md)

- **Fast on large data**

    ---

    Built on polars: lazy scans, one pass per metric, and the full ERT table of a large corpus
    in seconds. [Performance →](performance.md)

- **From a number to a paper figure**

    ---

    Plots for exploration, and a `FigureSpec` that draws publication figures for LNCS, IEEE, ACM
    and Elsevier, as PDF, SVG, PNG, PGF or editable pgfplots, from the same description that
    Studio, the figure editor of the [IOHanalyzer website](https://coaxium.liacs.nl), edits.
    [Plots →](guide/plots.md) · [Figures →](guide/figures.md)

- **To the website**

    ---

    `iohinspector upload` checks your data locally and sends it to the new IOHanalyzer website,
    [coaxium.liacs.nl](https://coaxium.liacs.nl), where the same metrics and figures are computed.
    [Uploading →](guide/upload.md)

</div>

## Where next

- [Installation](getting-started/installation.md) and the [quickstart](getting-started/quickstart.md).
- [Converting data](getting-started/converting-data.md) from logs to a dataset, and checking it.
- The [user guide](guide/data-model.md): readers, [metrics](guide/metrics.md),
  [statistics and rankings](guide/statistics.md), [multi-objective data](guide/multi-objective.md),
  the [plot gallery](guide/plots.md) and [publication figures](guide/figures.md).
- [Tutorials](tutorials/index.md): single-objective data, multi-objective data and your own CSV files.
- The [API reference](reference/index.md), written from the docstrings.
- Coming from IOHanalyzer or from iohinspector 0.0.x? See [migrating](migration.md).

If you use IOHinspector in your research, please [cite it](citing.md).
