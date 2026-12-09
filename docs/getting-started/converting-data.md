# Converting data

Reading the logs of a large experiment takes time. `iohinspector convert` reads them once and
writes a dataset of the [storage format](../guide/format.md): Parquet tables that
`DataManager.add_folder` opens in a fraction of the time, and that the IOHanalyzer website
stores.

```bash
iohinspector convert my_experiment/ my_dataset/
iohinspector verify  my_experiment/ my_dataset/
```

`verify` compares the dataset with the logs: the number of runs, the hash of every run's data
lines, and the values. It reports every difference, and fails if there is any, so a dataset that
passes is the logs, not a rewrite of them.

```python
from iohinspector import DataManager

manager = DataManager()
manager.add_folder("my_dataset")      # the converted dataset
print(manager.overview)
```

The source can be a folder, a file or an archive, in any of these formats:

| format | source | page |
|---|---|---|
| `ioh` | IOHexperimenter JSON and `.dat` files | [Readers](../guide/readers.md) |
| `coco` | COCO / BBOB `.info` and `.dat` files, including `bbob-new` | [COCO reader](../guide/readers-coco.md) |
| `nevergrad-csv` | Nevergrad's CSV logs | [CSV readers](../guide/readers-csv.md) |
| `custom-csv` | one CSV file with a column mapping | [CSV readers](../guide/readers-csv.md), [tutorial](../tutorials/custom-csv.md) |

The format is detected; `--format` overrides it. All options, the tags you can attach to a
dataset and what `verify` checks are on the page [Convert and verify](../guide/convert-verify.md).
To send the data to the website, see [uploading](../guide/upload.md).
