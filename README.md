<!-- markdownlint-disable MD033 MD041 -->
<p align="center">
  <img src="https://raw.githubusercontent.com/IOHprofiler/IOHinspector/main/iohinspector_banner.png" alt="IOHinspector logo" />
</p>

<p align="center">
  <a href="https://pypi.org/project/iohinspector/"><img src="https://img.shields.io/pypi/v/iohinspector" alt="PyPI version" /></a>
  <a href="https://pypi.org/project/iohinspector/"><img src="https://img.shields.io/pypi/pyversions/iohinspector" alt="Python versions" /></a>
  <a href="https://iohinspector.readthedocs.io/"><img src="https://img.shields.io/readthedocs/iohinspector" alt="Documentation" /></a>
  <a href="https://github.com/IOHprofiler/IOHinspector/actions/workflows/test.yml"><img src="https://github.com/IOHprofiler/IOHinspector/actions/workflows/test.yml/badge.svg" alt="Tests" /></a>
  <a href="https://app.codacy.com/gh/IOHprofiler/IOHinspector/dashboard"><img src="https://app.codacy.com/project/badge/Grade/10ed9f762ecb450ab2c4e407dcb59caf" alt="Codacy grade" /></a>
  <a href="https://app.codacy.com/gh/IOHprofiler/IOHinspector/dashboard"><img src="https://app.codacy.com/project/badge/Coverage/10ed9f762ecb450ab2c4e407dcb59caf" alt="Coverage" /></a>
  <a href="https://pypi.org/project/iohinspector/"><img src="https://img.shields.io/pypi/dm/iohinspector" alt="Downloads" /></a>
</p>

**Benchmark data of optimization heuristics, from the logs to the figure.**

IOHinspector loads the logs of iterative optimization heuristics, from
[IOHexperimenter](https://github.com/IOHprofiler/IOHexperimenter), COCO, Nevergrad or your own CSV
files, keeps them in one open dataset format, and computes what
[IOHanalyzer](https://iohanalyzer.liacs.nl/) shows: running times, fixed-budget values, ECDFs,
attainment functions, rankings and statistical comparisons, for single- and multi-objective runs.
It is the analysis engine of the new IOHanalyzer website, and a Python
library for notebooks and for data too large for a website.

<p align="center">
  <img src="https://raw.githubusercontent.com/IOHprofiler/IOHinspector/main/docs/assets/examples/ecdf.png" width="24%" alt="ECDF of HillClimber and RandomSearch: the fraction of (run, target) pairs reached against the function evaluations; HillClimber ends near 0.8, RandomSearch near 0.55" />
  <img src="https://raw.githubusercontent.com/IOHprofiler/IOHinspector/main/docs/assets/examples/fixed_target.png" width="24%" alt="Expected running time of HillClimber and RandomSearch against the target value, both on log scales; only HillClimber reaches the hardest targets" />
  <img src="https://raw.githubusercontent.com/IOHprofiler/IOHinspector/main/docs/assets/examples/eaf_single_objective.png" width="24%" alt="Empirical attainment function of HillClimber as a blue heat map of the best-so-far value against the function evaluations, with the median run as a line" />
  <img src="https://raw.githubusercontent.com/IOHprofiler/IOHinspector/main/docs/assets/examples/eaf_diffs.png" width="24%" alt="EAF difference between NSGA2 and SMS-EMOA on two objectives, on a diverging blue-orange scale centred on zero" />
</p>

**Documentation: <https://iohinspector.readthedocs.io/>**: getting started, the user guide, the
definition of every metric, tutorials and the API reference.

## Installation

```bash
pip install iohinspector
```

Python 3.10 or newer, and polars 1.33 or newer (polars 2 included).

## Quickstart

The example data is in [`examples/`](https://github.com/IOHprofiler/IOHinspector/tree/main/examples)
of this repository; `git clone --depth 1 https://github.com/IOHprofiler/IOHinspector` gets it. Run
the code from the root of the clone.

```python
from iohinspector import DataManager, metrics
from iohinspector.figures import FigureSpec, render

manager = DataManager()
manager.add_folder("examples/SO_Data")  # a folder, a file or an archive, in any supported format
runs = manager.select(function_ids=[1]).load(monotonic=True, include_meta_data=True)

# expected running time and success ratio, per algorithm and target
ert = metrics.aggregate_running_time(runs, by=["algorithm_name"])

# the ECDF of each algorithm over the default targets, as a figure for an LNCS paper
spec = FigureSpec(venue="lncs", formats=["png"])
with open("ecdf.png", "wb") as file:
    file.write(render(spec, runs))
```

`by` groups every result. It takes any column of `manager.overview`, such as `algorithm_name`,
`function_id`, `dimension` or a descriptor of the runs. Results are polars DataFrames; call
`.to_pandas()` if you prefer pandas. The metrics take the direction from the runs' `maximization`
column (`include_meta_data=True`), or minimise without it; pass `maximization=True` or `False` to override. The
[quickstart](https://iohinspector.readthedocs.io/en/latest/getting-started/quickstart/) goes on from
here.

## What is inside

- **Every source, one data model.** Readers for IOHexperimenter, COCO, Nevergrad and CSV files (with
  a column mapping) put any log into four tables: runs, descriptors, trace and positions.
  `iohinspector convert` stores them as a Parquet dataset, and `iohinspector verify` checks it
  against the original files.
  [Readers](https://iohinspector.readthedocs.io/en/latest/guide/readers/) ·
  [Convert and verify](https://iohinspector.readthedocs.io/en/latest/guide/convert-verify/)
- **Metrics with written definitions.** Running times (ERT, PAR-k, success ratio), fixed-budget
  values, ECDFs with their AUC and AOCC, distributions, parameters and empirical attainment
  functions. Each is defined with numbered decisions, and tested against IOHanalyzer, COCO's
  `cocopp` and the published DSCTool example where they exist. For multi-objective runs, the
  indicators hypervolume, IGD+, R2 and epsilon over time, computed with moocore; they have no
  definitions page yet.
  [Metrics](https://iohinspector.readthedocs.io/en/latest/guide/metrics/) ·
  [Definitions](https://iohinspector.readthedocs.io/en/latest/definitions/) ·
  [Multi-objective data](https://iohinspector.readthedocs.io/en/latest/guide/multi-objective/)
- **Statistics and rankings.** Deep Statistical Comparison, Glicko-2 and Elo tournaments, win
  fractions and significance tests over problems, ranks over the budget, and the sensitivity to an
  algorithm's parameters.
  [Statistics and rankings](https://iohinspector.readthedocs.io/en/latest/guide/statistics/)
- **From exploration to the paper.** Quick plots for exploring, and a `FigureSpec` that draws
  publication figures for LNCS, IEEE, ACM and Elsevier, as PDF, SVG, PNG, PGF or editable pgfplots.
  [Plots](https://iohinspector.readthedocs.io/en/latest/guide/plots/) ·
  [Publication figures](https://iohinspector.readthedocs.io/en/latest/guide/figures/)
- **Fast on large data.** Built on polars, with lazy scans and one pass per metric.
  [Performance](https://iohinspector.readthedocs.io/en/latest/performance/)
- **To the website.** `iohinspector upload` checks your data locally and sends it to the new
  IOHanalyzer website.
  [Uploading](https://iohinspector.readthedocs.io/en/latest/guide/upload/)

## Tutorials

- [Single-objective data](https://iohinspector.readthedocs.io/en/latest/tutorials/single-objective/)
  ([notebook](https://github.com/IOHprofiler/IOHinspector/blob/main/examples/SO_Examples.ipynb))
- [Multi-objective data](https://iohinspector.readthedocs.io/en/latest/tutorials/multi-objective/)
  ([notebook](https://github.com/IOHprofiler/IOHinspector/blob/main/examples/MO_Examples.ipynb))
- [Your own CSV files](https://iohinspector.readthedocs.io/en/latest/tutorials/custom-csv/)

Coming from IOHanalyzer or from iohinspector 0.0.x? See
[migrating](https://iohinspector.readthedocs.io/en/latest/migration/) and the
[changelog](https://github.com/IOHprofiler/IOHinspector/blob/main/CHANGELOG.md).

## Citing

If you use IOHinspector in your research, please cite the paper that introduces it:

> Diederick Vermetten, Jeroen Rook, Oliver L. Preuß, Jacob de Nobel, Carola Doerr, Manuel
> López-Ibáñez, Heike Trautmann, Thomas Bäck. MO-IOHinspector: Anytime Benchmarking of
> Multi-objective Algorithms Using IOHprofiler. In Evolutionary Multi-Criterion Optimization
> (EMO 2025), Lecture Notes in Computer Science, pages 242–256. Springer, 2025.
> <https://doi.org/10.1007/978-981-96-3506-1_17>

```bibtex
@inproceedings{vermetten2025moiohinspector,
  title     = {{MO-IOHinspector}: Anytime Benchmarking of Multi-objective Algorithms Using {IOHprofiler}},
  author    = {Vermetten, Diederick and Rook, Jeroen and Preu{\ss}, Oliver L. and de Nobel, Jacob and
               Doerr, Carola and L{\'o}pez-Ib{\'a}{\~n}ez, Manuel and Trautmann, Heike and B{\"a}ck, Thomas},
  booktitle = {Evolutionary Multi-Criterion Optimization},
  series    = {Lecture Notes in Computer Science},
  pages     = {242--256},
  publisher = {Springer},
  year      = {2025},
  doi       = {10.1007/978-981-96-3506-1_17}
}
```

The [citing page](https://iohinspector.readthedocs.io/en/latest/citing/) also lists the papers to
cite for IOHanalyzer's analyses and for each metric.

## Acknowledgments

IOHinspector was established as a collaboration between Diederick Vermetten, Jeroen Rook, Oliver L.
Preuß, Jacob de Nobel, Carola Doerr, Manuel López-Ibáñez, Heike Trautmann and Thomas Bäck.

## License

IOHinspector is released under the BSD 3-Clause license; see
[LICENSE](https://github.com/IOHprofiler/IOHinspector/blob/main/LICENSE).
It bundles a subset of the Inter typeface (Copyright 2016 The Inter Project Authors) for its plots and
figures, under the SIL Open Font License 1.1; see
[OFL.txt](https://github.com/IOHprofiler/IOHinspector/blob/main/src/iohinspector/fonts/OFL.txt).
