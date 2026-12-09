# Converting data

`DataManager.add_folder` reads the logs every time it is called. For a large experiment that takes
a while, so convert the logs once: `iohinspector convert` writes a dataset in the
[dataset format](../guide/format.md), Parquet tables that `DataManager.add_dataset` opens in a
fraction of the time, and that the IOHanalyzer website stores. This page converts the example
data of the [quickstart](quickstart.md), from the folder `examples/` of the repository.

```bash
iohinspector convert SO_Data so_dataset
iohinspector verify  SO_Data so_dataset
```

`convert` detects the format of the source (a folder, a file or an archive) and writes the folder
`so_dataset`. `verify` compares the dataset with the logs: the number of runs, the hash of every
run's data lines, and the values. It reports every difference, and fails if there is any, so a
dataset that passes holds the logs, not a rewrite of them.

The same from Python:

```python
from iohinspector import DataManager
from iohinspector.convert import convert
from iohinspector.verify import verify

convert("SO_Data", "so_dataset", overwrite=True)
print(verify("SO_Data", "so_dataset").summary())

manager = DataManager()
manager.add_dataset("so_dataset")     # opens the converted dataset
print(manager.overview)
```

Open a converted dataset with `add_dataset`, not `add_folder`: `add_folder` reads a source (logs
of IOHexperimenter, COCO, Nevergrad or CSV files) and converts it again each time, and it does not
recognise a converted dataset as a source. [The data model](../guide/data-model.md#sources-and-datasets)
explains the difference.

[Convert and verify](../guide/convert-verify.md) has the rest: every option, the tags you can
attach to a dataset, archives, and what `verify` checks. The formats it reads are listed under
[readers](../guide/readers.md). To send the data to the website, see
[uploading](../guide/upload.md).
