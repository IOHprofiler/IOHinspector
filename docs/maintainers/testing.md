# The test tiers

`pytest -q -n auto` runs everything. The tiers, from fast to slow:

| tier | where | checks |
|---|---|---|
| unit | `tests/test_metrics/`, `tests/io/`, `tests/test_format/`, ... | each function against hand-computed values, and properties (with hypothesis) |
| golden | `tests/golden/` | metrics against the outputs of IOHanalyzer (R), `cocopp` and RVCompare, generated from fixtures by `make golden` and committed; `make golden-check` regenerates and fails on any change |
| format | `tests/test_format/`, `tests/test_verify.py` | the dataset format, and `verify` against the sources |
| figures | `tests/test_figures/` | the spec, every kind, and image snapshots against `docs/figures/` (regenerate with `python -m tests.test_figures.sample`) |
| tutorials | `tests/test_tutorials.py` | every cell of the notebooks in `examples/`, and the python blocks of the README |
| docs | `tests/test_docs.py` | the generated tutorial pages are current, the code in the guides runs, the navigation lists every page, and no image is unused |

The golden outputs need R and are made in a pinned Docker image; the tests only read the committed files. Large
benchmarks (`scripts/bench*.py`) are not part of the suite.

## The COCO data archive

The [COCO reader](../guide/readers-coco.md) is tested on samples of the
[COCO data archive](https://numbbo.github.io/data-archive).

### Inventory

`scripts/coco_archive.py` downloads the smallest archive of every year folder of the four suites (24 archives, about 190 MB) from the archive's index, `coco_archive_definition.txt` (the file cocopp reads too), and checks their sha256. A second scan read the `.info` files and data headers of all 92 archives of `bbob` 2009 and 2010 and `bbob-noisy` 2009 and 2010. The variants found:

| Logger, years | `.info` header | Data header | Data files | Seen in |
|---|---|---|---|---|
| `bbob` 2009–2018 (C, Python, MATLAB) | `funcId`, `DIM`, `Precision`, `algId` | old: `% function evaluation \| noise-free fitness - Fopt (F) \| best noise-free fitness - Fopt \| measured fitness \| best measured fitness \| x1 \| x2...` | `.dat`, `.tdat`; `.rdat` from 2013, with `% restart` lines from 2015 | bbob 2009–2018, bbob-noisy 2009–2016, bbob/incomplete 2014 |
| COCO 2.2.1 (`data_format = 'bbob-new'`) | as COCO 2 | bbob-new: `% f evaluations \| g evaluations \| best noise-free fitness - Fopt \| noise-free fitness - Fopt (F) \| measured fitness \| best measured fitness \| x1 \| x2...` (six fixed columns) | as COCO 2 | bbob 2018 (uDE-best) |
| COCO 2 (`data_format = 'bbob-new2'`) 2019– | adds `suite`, `coco_version` (may be empty), `logger`, `data_format` | new: `% f evaluations \| g evaluations \| best noise-free fitness - Fopt (F) + sum g_i+ \| measured fitness \| best measured fitness or single-digit g-values \| x1 \| x2...` | `.dat`, `.tdat`, `.rdat` (often headers only); `.mdat` (bbob-largescale 2024), `.cdat` (bbob-boxed 2023) | bbob 2019–2023, bbob-largescale 2019–2024, bbob-boxed 2023–2024, bbob/incomplete 2019 |

Quirks in the sample and the scan, each covered by a test:

- Old `.info` values are Δf to the final target (Fopt + Precision), so solved runs show small negative values; new ones are Δf to Fopt.
- MATLAB data (bbob 2009, DIRECT): Windows paths `data_f6\bbobexp_f6_DIM2.dat`, CRLF line endings, three-digit exponents (`-8.6e-010`). The fixture `tests/golden/fixtures/coco_old` is taken from it.
- Bare instance entries (unfinalised runs): bbob 2009 CMA-ESPLUSSEL and NELDER, bbob-noisy 2010 CMAEGS (45 runs).
- A data line followed by a line of stray text (`:2001991|1.4e-03, 5`, bbob 2009 NELDER f13), blank lines, backup files (`*.info~`).
- Several sessions of one function: separate blocks and files `bbobexp-01_f4_DIM2.dat`; batches in folders `…-001`, `…-002` (bbob-largescale 2019).
- No positions above 20-D (rows of five fields; COCO 2) and position-less rows next to rows with positions in one file.
- `.dat` and `.tdat` rows of the same evaluation with different values: other positions at the final evaluation (DIRECT), several evaluations all counted as 1 (bbob 2017, EvoSpace-PSO-GA).
- Files the reader does not use: `.mdat`, `.cdat`, cocopp output in a nested `TEMP.zip` (bbob 2022, EXPLO2), algorithm sources (`.m`), `.json`, `.pydict`.
- Every `.info` data line names one data file. cocopp also accepts several; this reader refuses them with file:line, as no archive in the scan has one.

### Tests

- `tests/io/test_coco.py`: the fixture `tests/test_coco_data` against the files read independently (every row of every data file, hashes, instances, Fopt), the merge, every variant above, malformed input, and nested archives (through `convert`).
- `tests/io/test_coco_cocopp.py`: runtimes for the 51 targets and aRT for the 51 and the table targets against cocopp 2.9.1 on `coco` and `coco_old` (`tests/golden/cocopp`).
- `tests/io/test_coco_archive.py`: every sampled archive, with every data file counted from the archive independently; run with `python scripts/coco_archive.py` and then `COCO_ARCHIVE_TESTS=1 pytest tests/io/test_coco_archive.py` (about 90 s).
