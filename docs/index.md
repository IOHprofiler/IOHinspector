# IOHinspector

**Benchmark data of optimization heuristics, from the logs to the figure.** IOHinspector loads the
logs of iterative optimization heuristics (IOHexperimenter, COCO, Nevergrad, or your own CSV
files), stores them in one open dataset format, and computes the quantities that
[IOHanalyzer](https://iohanalyzer.liacs.nl/) shows: running times, fixed-budget values, ECDFs,
attainment functions, rankings and statistical comparisons, for single- and multi-objective runs.
It is the analysis engine of the new IOHanalyzer website, and a Python library for notebooks and for
data too large for a website.

```python
from iohinspector import DataManager, metrics, targets

manager = DataManager()
manager.add_folder("examples/SO_Data")          # a folder, a file or an archive, in any supported format
runs = manager.select(function_ids=[1]).load(monotonic=True)

ecdf = metrics.get_ecdf(runs, targets.get_ecdf_targets(runs), by=["algorithm_name"])
print(ecdf)
```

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

    Running times, fixed-budget values, ECDFs with their AUC and AOCC, attainment functions and
    multi-objective indicators. Every metric has a written definition with numbered decisions,
    tested against IOHanalyzer, COCO's `cocopp` and the published DSCTool example where they exist.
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
    and Elsevier, as PDF, SVG, PNG, PGF or editable pgfplots, from the same description the
    website's Studio edits. [Plots →](guide/plots.md) · [Figures →](guide/figures.md)

- **To the website**

    ---

    `iohinspector upload` checks your data locally and sends it to the IOHanalyzer website, where
    the same metrics and figures are computed. [Uploading →](guide/upload.md)

</div>

## Where next

- [Installation](getting-started/installation.md) and the [quickstart](getting-started/quickstart.md).
- [Converting data](getting-started/converting-data.md) from logs to a dataset, and checking it.
- The [user guide](guide/data-model.md): readers, [metrics](guide/metrics.md),
  [statistics and rankings](guide/statistics.md), the [plot gallery](guide/plots.md) and
  [publication figures](guide/figures.md).
- [Tutorials](tutorials/index.md): single-objective data, multi-objective data and your own CSV files.
- The [API reference](reference/index.md), written from the docstrings.
- Coming from IOHanalyzer or from iohinspector 0.0.x? See [migrating](migration.md).

If you use IOHinspector in your research, please [cite it](citing.md).
