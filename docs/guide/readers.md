# Readers

A reader turns one kind of benchmark log into a dataset of the [dataset format](format.md).
`DataManager.add_folder` and `iohinspector convert` choose the reader from the files
(`iohinspector.io.detect_format`), or from `--format`.

| reader | `iohinspector.io` | reads |
|---|---|---|
| IOHexperimenter | `read_ioh` | the JSON info files and their data files, with every logged column, such as parameters or a second objective. Lossless: every data line becomes a trace row. See [the IOHexperimenter reader](readers-ioh.md) |
| COCO | `read_coco` | the `.info` and `.dat` files of COCO's `bbob` data, including the `bbob-new` format. See [the COCO reader](readers-coco.md) |
| Nevergrad | `read_nevergrad` | Nevergrad's benchmark CSV files (`allxps`: one row per experiment, fixed budget); rows of crashed runs are skipped and counted. See [the Nevergrad reader](readers-csv.md#nevergrad) |
| custom CSV | `read_custom_csv` | any CSV with one row per evaluation, given a mapping from your columns to the model. See [the custom CSV reader](readers-csv.md#custom-csv) |

Every reader stores one objective in `raw_y` and sets `n_objectives` to 1. The further objectives
of multi-objective runs are logged columns of the trace, such as `F2`:
see [multi-objective data](multi-objective.md).

Archives (zip, tar and compressed tar, also nested) are opened first, and every file gets its
source path in the syntax of the [dataset format](format.md#source-paths), such as
`algA.tgz/algA/data_f1/bbobexp_f1_DIM2.dat`.

```python
from iohinspector.io import detect_format, read

print(detect_format("SO_Data"))      # "ioh"
result = read("SO_Data", "SO_Data")  # a ReadResult: the tables and a manifest, for a dataset id
print(result.runs.height, result.manifest["warnings"])
```

Every reader keeps what the log says and invents nothing: no deduplication, no repair of values.
What it had to skip is reported as a warning and in the manifest, and
[`verify`](convert-verify.md) checks the result against the files. To write a reader for another
format, implement the `Reader` interface of `iohinspector.io.base` and add it to `READERS`.
