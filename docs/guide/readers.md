# Readers

A reader turns one kind of benchmark log into a dataset of the [storage format](format.md).
`DataManager.add_folder` and `iohinspector convert` choose the reader from the files
(`iohinspector.io.detect_format`), or from `--format`.

| reader | `iohinspector.io` | reads |
|---|---|---|
| IOHexperimenter | `read_ioh` | the JSON info files and their data files, single- and multi-objective, with logged parameters. Lossless: every data line becomes a trace row |
| COCO | `read_coco` | the `.info` and `.dat` files of COCO's `bbob` data, including the `bbob-new` format. [Details](readers-coco.md) |
| Nevergrad | `read_nevergrad` | Nevergrad's benchmark CSV files (`allxps`: one row per experiment, fixed budget); rows of crashed runs are skipped and counted. [Details](readers-csv.md) |
| custom CSV | `read_custom_csv` | any CSV with one row per evaluation, given a mapping from your columns to the model. [Details](readers-csv.md#custom-csv) |

Archives (zip, tar and compressed tar, also nested) are opened first, and every file gets its
source path in the syntax of the [storage format](format.md#source-paths), such as
`algA.tgz/algA/data_f1/bbobexp_f1_DIM2.dat`.

```python
from iohinspector.io import detect_format, read

print(detect_format("examples/SO_Data"))      # "ioh"
result = read("examples/SO_Data", "SO_Data")  # a ReadResult: the tables and a manifest, for a dataset id
```

Every reader keeps what the log says and invents nothing: no deduplication, no repair of values.
What it had to skip is reported as a warning and in the manifest, and
[`verify`](convert-verify.md) checks the result against the files. To write a reader for another
format, implement the `Reader` interface of `iohinspector.io.base` and add it to `READERS`.
