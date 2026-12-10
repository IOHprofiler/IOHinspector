# Reader: COCO single-objective data

`iohinspector.io.read_coco(source, dataset_id)` reads the data that COCO's single-objective loggers write, as it appears in the [COCO data archive](https://numbbo.github.io/data-archive): the suites `bbob`, `bbob-noisy`, `bbob-largescale` and `bbob-boxed`, from the 2009 logger to today's. Its name in `READERS` is `coco`. `source` is a folder (searched recursively) or an `.info` file; `iohinspector convert` also opens archives (below). It returns the tables of [format v1](format.md), which `ReadResult.write` stores.

COCO's bi-objective, constrained and mixed-integer suites are not read.

```python
from iohinspector import DataManager

manager = DataManager()
manager.add_folder("BFGS.tgz")      # a folder, an .info file or an archive of COCO data
runs = manager.load(monotonic=True, include_meta_data=True)    # raw_y: the best Δf so far
```

Large archives are faster to convert once and open as a dataset
([converting data](../getting-started/converting-data.md)):

```bash
iohinspector convert BFGS.tgz bfgs_dataset
iohinspector verify  BFGS.tgz bfgs_dataset
```

The logger variants and quirks the reader handles, found in a scan of the COCO data archive, are
listed with their tests in [the test tiers](../maintainers/testing.md#the-coco-data-archive).

## Files

An `.info` file holds one block of three lines per function, dimension and experiment session:

```text
suite = 'bbob', funcId = 1, DIM = 2, Precision = 1.000e-08, algId = 'BFGS', coco_version = '2.3.6', logger = 'bbob', data_format = 'bbob-new2'
% BFGS: a description of the algorithm
data_f1/bbobexp_f1_DIM2.dat, 1:13|2.7e-13, 2:25|2.3e-13, 3:17|9.2e-12
```

1. A header of `key = value` pairs; strings are in single quotes. Loggers before COCO 2 write only `funcId`, `DIM`, `Precision` and `algId`.
2. A comment line starting with `%`.
3. The data file, relative to the `.info` file (and to `folder` when the header has one), then one entry per run: `instance:evaluations|value`, where `value` is the run's final best Δf written with `%.1e`. A bare `instance` marks a run the logger did not finalise.

A data file holds the runs of one function and dimension one after the other. Each run starts with a header line, then one line per logged evaluation: five columns, followed by the position `x1 … xD` when the logger wrote it.

```text
% f evaluations | g evaluations | best noise-free fitness - Fopt (7.948000000000e+01) + sum g_i+ | measured fitness | best measured fitness or single-digit g-values | x1 | x2...
1 0 +5.826987706e-01 +8.006269877e+01 +8.006269877e+01 -3.2755e-01 -6.6092e-01
```

Up to three data files share a stem, each with its own trigger:

| File | Written when | Manifest `triggers` |
|---|---|---|
| `.dat` | Δf reaches the next target level | `fixed_target` |
| `.tdat` | at fixed evaluation counts | `fixed_budget` |
| `.rdat` | at restarts (the old logger adds `% restart: …` comment lines) | `other`, `params: {"event": "restart"}` |

## Mapping to format v1

| Source | Stored as |
|---|---|
| `suite` | `runs.suite`, as written. Without it: `bbob-noisy` for `funcId` above 100, else `bbob` (cocopp's rule), with a `suite_inferred` warning |
| `funcId` (or `function`) | `runs.function_id` |
| `DIM` (or `dim`) | `runs.dimension` |
| — | `runs.maximization` is false |
| `algId` (or `algorithm`) | descriptor `algorithm_name` (origin `algorithm`); `""` with a `missing_algorithm` warning when absent |
| comment line | descriptor `algorithm_info`, without the `%` |
| other header keys (`Precision`, `coco_version`, `logger`, `data_format`, …) | descriptors with origin `experiment`, under their own names; quoted values are strings, others `int` or `float` |
| run entry | `runs.instance`; `runs.evals_used` (null for an unfinalised run); descriptor `final_delta_f` (origin `run`) |
| Fopt in the run's header line | `runs.optimum` |
| data column 1 | `trace.evaluations` |
| data column 2 | `g_evaluations` (new header, int64) or `current_delta_f` (old header: the evaluation's noise-free Δf) |
| data column 3 | `trace.raw_y`: the best noise-free Δf so far (plus the constraint sum, zero on these suites) |
| data column 4, `bbob-new` header only | `current_delta_f`: the evaluation's noise-free Δf, as in the old header |
| data columns 4 and 5 (5 and 6 with `bbob-new`) | `measured_f`, `best_measured_f` (the measured value includes the noise on `bbob-noisy`) |
| `x1 … xD` | `positions.parquet`, `x0 … x(D-1)`, for the rows that have them |

`raw_y` holds Δf = f − Fopt, the value COCO's targets apply to ([Alignment](../definitions/alignment.md), [AL-7](../developer/definitions/alignment.md#al-7)) and the column cocopp and IOHanalyzer read. Raw f is `raw_y + optimum`; the logger wrote Δf with ten significant digits, which the measured value (`%+10.9e` of f itself) cannot give for small Δf. `best_y` is null: the `.info` value is rounded to two digits and, for old loggers, relative to the final target, so it is kept as the descriptor `final_delta_f` instead.

Header keys that clash with reserved names are renamed (`instance_experiment`) and listed in `manifest.renamed_columns`.

The runs of a data file start at its header lines (`% f evaluations …` or `% function evaluation …`); other `%` lines are comments and are not stored. The runs are matched in order with the entries of the blocks that name the file. `source_file` is the `.dat` file, or the first that exists of `.dat`, `.tdat`, `.rdat`; `source_rows_sha256` hashes that file's data lines of the run.

## Merging the data files

All data files of a stem are read and must hold the same number of runs, otherwise the reader fails. Rows are merged under the identical-row rule (`iohinspector.io.merge`): a row that two files log for the same evaluation of a run is stored once when every column, position included, is identical (NaN equals NaN). Otherwise both rows are kept. Nothing is merged within one file. When a stem has more than one file, two trace columns describe the merge:

- `logged_in`: the kinds that hold the row, joined by `+` in the order `dat`, `tdat`, `rdat`, for example `dat+tdat`;
- `merge_conflict`: true for every row of an evaluation that the files log with different values. A `merge_conflict` warning counts them per stem.

Rows are ordered by evaluation, then by kind, then by position in the file. If a file's evaluations decrease within a run, its rows are not merged: the files' rows follow each other per run, and an `unsorted_evaluations` warning is added. So every file can be rebuilt from the trace: the rows whose `logged_in` names its kind, in `row` order.

## Archives

`iohinspector convert` opens archives before the reader runs (`iohinspector.io.archive`, the same for every reader): a folder may hold archives, and an archive may hold archives. zip, tar, tgz, tar.gz, tar.bz2 and tar.xz are opened. A file inside an archive has the source path `<archive path>/<member path>`, for example `BFGS.tgz/BFGS/data_f1/bbobexp_f1_DIM2.dat`; `manifest.archives` lists every archive with its sha256 (and the archive it came from), and each source names its innermost archive. One input may hold many algorithms: every `.info` block carries its own `algId`. Members that are links or devices, or whose names leave the archive, are skipped (`skipped_archive_member`); an archive that cannot be opened is skipped (`skipped_archive`).

## Differences from cocopp and IOHanalyzer

- cocopp aligns the `.dat` rows on its grid of target levels 10^(i/5) and looks a target up at the closest level not larger than it. It computes the level as `10 ** (i / 5)`, which for 17 of the 51 standard targets is one ulp above the target `10 ** (2 - k / 5)`, so it uses the next, stricter level there. iohinspector hits the target itself ([AL-2](../developer/definitions/alignment.md#al-2), [AL-8](../developer/definitions/alignment.md#al-8)). `tests/io/test_coco_cocopp.py` reproduces cocopp's lookup to compare, and checks that the agreed rule differs only at those targets, and only by being earlier.
- cocopp skips runs without data rows when it splits a data file, which shifts the instances of later runs; this reader splits on header lines.
- cocopp names datasets read from archives after the archive, not `algId`; this reader keeps `algId`; the source paths name the archive.
- IOHanalyzer reads only one data file (`.dat`, else `.tdat`, else `.cdat`; `R/DataSet.R` 93–101) and the first five columns; this reader keeps every row of every file and every column.
- iohinspector 0.0.8 set every instance to 0 and merged `.dat` and `.tdat` rows on the evaluation count alone, keeping the first and dropping the rest. `DataManager` now reads COCO data with this reader.

## Errors and warnings

Malformed input raises `ReaderError`, whose message starts with `file:line`: a header without `funcId` or `DIM`, a run entry that is not `instance:evaluations|value` or `instance`, a data line naming several data files, a data line before the first header line, a row of other than 5 or 5 + D fields, a token that is not a number (or not an integer in the evaluation columns), a header style that changes within a file or between the files of a stem, files of one stem with different run counts, and one stem named with two dimensions.

Warnings in the manifest (the last two from `convert`): `suite_inferred`, `missing_algorithm`, `unfinalized_run`, `run_count_mismatch`, `missing_data_file` (the runs are kept without trace rows, the source is listed with a null sha256), `unreferenced_data_file` (also every `.mdat` and `.cdat`), `skipped_file` (an `.info` file that is not COCO's), `info_line_skipped`, `incomplete_info_record`, `not_utf8` (an `.info` file read as Latin-1), `merge_conflict`, `unsorted_evaluations`, `skipped_archive` and `skipped_archive_member`.
