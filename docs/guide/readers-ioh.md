# Reader: IOHexperimenter data

`iohinspector.io.read_ioh(source, dataset_id)` reads what IOHexperimenter's `Analyzer` logger writes,
in versions 0.3 and 0.4: one JSON file per algorithm and function, and one `.dat` file per dimension
next to it. Its name in `READERS` is `ioh`. `source` is a folder (searched for JSON files
recursively) or one JSON file; `iohinspector convert` and `DataManager.add_folder` also open archives
([convert and verify](convert-verify.md)). Every data line becomes a trace row, in the order of the
file: repeated values, rows of a run that did not improve, and the final row the logger writes at
the end of a run are all kept.

```python
from iohinspector import DataManager

manager = DataManager()
manager.add_folder("SO_Data")      # or: iohinspector convert SO_Data so_dataset
print(manager.overview.select("algorithm_name", "function_id", "dimension", "instance").head(3))
print(manager.datasets[0].manifest["warnings"])
```

## Files

The JSON file describes one function of one algorithm. This is one of the files of `MO_Data`,
shortened:

```text
{
  "version": "0.3.17",
  "suite": "unknown_suite",
  "function_id": 0,
  "function_name": "pymoo_ZDT1",
  "maximization": false,
  "algorithm": {"name": "NSGA2", "info": "10"},
  "experiment_attributes": [{"popsize": "10"}],
  "attributes": ["evaluations", "raw_y", "F2"],
  "scenarios": [
    {"dimension": 30,
     "path": "data_f0_pymoo_ZDT1/IOHprofiler_f0_DIM30.dat",
     "runs": [
       {"instance": 1, "evals": 0, "best": {"evals": 2010, "y": 0.128, "x": [0.128, 0.027, ...]}},
       ...
     ]}
  ]
}
```

Each entry of `scenarios` names the `.dat` file of one dimension and lists its runs in order. The
`.dat` file holds those runs one after the other. Each run starts with a header line, followed by
one line per logged evaluation: the columns of `attributes`, then the position `x0 ... x(d-1)` when
the logger stores it.

```text
evaluations raw_y F2
1 0.5488135039 4.3895265453
2 0.2645556121 3.9592058135
```

## Mapping to the dataset format

| Source | Stored as |
|---|---|
| `suite` | `runs.suite`, as written (IOHexperimenter writes `unknown_suite` when it has none); `""` when the key is missing |
| `function_id`, `function_name` | `runs.function_id`, `runs.function_name` |
| `maximization` | `runs.maximization` |
| `algorithm.name`, `algorithm.info` | the descriptors `algorithm_name` and `algorithm_info` (origin `algorithm`); `info` is `""` when missing |
| each `experiment_attributes` pair | a descriptor under its own name, of type string (origin `experiment`) |
| `scenarios[].dimension` | `runs.dimension` |
| `runs[].instance` | `runs.instance` |
| `runs[].evals` | `runs.evals_used`, as the logger wrote it (the pymoo runs of `MO_Data` have 0) |
| `runs[].best.y` | `runs.best_y` |
| `runs[].best.evals`, `runs[].best.x` | the descriptors `best_evals` (int) and `best_x` (the list as JSON text), origin `run` |
| any other key of a run, listed in `run_attributes` | a descriptor under its own name, a float (origin `run`) |
| `precision` (the logger's number format) | `sources[].precision` of the `.dat` files; without it `%.10f` |
| — | `runs.budget` and `runs.optimum` are null; `runs.n_objectives` is 1 |
| `.dat` header line | the start of a run; every run of a file must repeat the first header |
| column `evaluations` | `trace.evaluations` |
| column `raw_y` | `trace.raw_y` |
| every other column of `attributes` | a trace column under its own name, such as `F2` or a parameter; `None` is null, and a column with a value that is not a number is kept as text (`text_column` warning) |
| columns `x0 ... x(d-1)` | `positions.parquet` |
| the `.dat` file and the run's place in it | `runs.source_file`, `runs.source_run_index` and `runs.source_rows_sha256` |

A name that the format reserves is renamed and listed in `manifest.renamed_columns`: a logged column
named like a runs or trace column, or `x` or `y` and a number, gets the suffix `_logged`, and an
attribute named like a runs or trace column gets `_experiment` or `_run`. A run attribute named
`instance`, `evals` or `best` a second time is a run attribute too.

The runs of a scenario are matched in order with the runs of its `.dat` file. Runs are split at the
header lines, never at `evaluations == 1`. Multi-objective runs keep their first objective in `raw_y`
and the others as logged columns; see [multi-objective data](multi-objective.md).

The JSON does not say which triggers the logger used. When every run of a `.dat` file logs each
evaluation (1, 2, 3, ...), the file's `triggers` are `all`; when no row is worse than the best
before it, `improvement`; both marked `inferred`. Otherwise they are left unknown.

## Precision

The `Analyzer` writes values with `%.10f` unless its JSON names another `precision`, and positions
with `%f`. So a value below 5e-11 is written as 0. The reader stores what is written and corrects
nothing; it records the format in `sources[].precision` and adds a `limited_precision` warning, which
`iohinspector convert` prints:

```text
so_dataset: ioh, 60 run(s), 659 trace row(s), 8 source file(s)
  warning limited_precision:  4 data file(s) were written with %.10f (positions with %f): values below 5e-11 are stored as 0, and nothing was corrected
```

For values that small, log with full precision in IOHexperimenter.

## The logger's quirks

- Strings in the JSON are written without escaping, so a backslash or a quote in an algorithm name,
  its info or an experiment attribute breaks the JSON or changes its value. The reader escapes those
  lines again before it parses them, and warns `json_repaired` when that changed the text.
- Values that are not finite are written as bare `nan` and `inf`, which JSON does not allow. They are
  read as IEEE values (also `json_repaired`).
- The JSON is rewritten after every run, so it can list fewer runs than the `.dat` file has. Runs
  only in the `.dat` file have no instance, `evals_used` or `best_y`, and a `run_count_mismatch`
  warning is added.
- A `.dat` file the JSON names but that is missing: its runs are kept without trace rows, the file is
  listed with a null sha256, and a `missing_data_file` warning is added. A `.dat` file that no JSON
  names is not read (`unreferenced_data_file`), nor is a JSON file that is not IOHexperimenter's
  (`skipped_file`).
- Output of IOHexperimenter's `FlatFile` logger, with its meta data columns, is not `Analyzer`
  output and is refused. Until a fix after version 0.4.0 that logger also wrote data rows with one
  field fewer than the header; a `.dat` file of that shape is refused with a message naming the bug,
  because the joined values cannot be split reliably.

## Errors and warnings

Malformed input raises `ReaderError` with the file name and, for a `.dat` file, the line number: a
JSON file without `function_id`, `maximization`, `algorithm` or `scenarios`, a header without
`evaluations` or `raw_y`, a header that changes within a file, a data line with another number of
fields than its header, and an evaluation or `raw_y` that is not a number.

Warnings in the manifest: `json_repaired`, `limited_precision`, `run_count_mismatch`,
`missing_data_file`, `unreferenced_data_file`, `skipped_file`, `header_mismatch` (a header that
differs from the JSON's `attributes`), `text_column`, and the archive warnings `skipped_archive` and
`skipped_archive_member`.
