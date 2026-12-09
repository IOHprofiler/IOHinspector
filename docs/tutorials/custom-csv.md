# Your own CSV files

Any CSV with one row per logged evaluation can be read, given a *mapping* that says which column holds
what. This tutorial uses the files in
[`examples/custom_csv`](https://github.com/IOHprofiler/iohinspector/tree/main/examples/custom_csv): two
algorithms on one function, three runs. The [CSV readers](../guide/readers-csv.md#custom-csv) page
documents every key of the mapping.

## The data

```text
--8<-- "examples/custom_csv/results.csv"
```

Each row is one logged evaluation: which algorithm, function, dimension and seed, how many evaluations
were used, the best value so far, and the step size `sigma` of one algorithm.

## The mapping

```json
--8<-- "examples/custom_csv/mapping.json"
```

`run_by` says that the rows of one algorithm, function, dimension and seed are one run, `fields` names the
columns that fill the run's fields, `descriptors` keeps the seed as a descriptor of the run, and
`trace_columns` keeps `sigma` per evaluation.

## Load it

```python
from iohinspector import DataManager

manager = DataManager()
manager.add_folder("custom_csv/results.csv", mapping="custom_csv/mapping.json")
print(manager.overview.select("run_id", "algorithm_name", "function_name", "dimension", "seed"))
```

The three runs are in the overview, with `seed` as a column. It can be used in `select`, and as a `by`
column of any metric.

## Analyse it

```python
from iohinspector import metrics

runs = manager.load(monotonic=True, include_meta_data=True)
print(metrics.aggregate_convergence(runs, by=["algorithm_name"], budgets=[1, 10, 100]))
```

## Convert it once

For a large file, convert once and open the stored dataset, which is faster. `verify` checks that it holds
what the file holds:

```bash
iohinspector convert results.csv results-dataset --mapping mapping.json
iohinspector verify  results.csv results-dataset
```

```py
manager = DataManager()
manager.add_dataset("results-dataset")
```

The mapping is stored with the dataset, in `manifest.reader.options.mapping`. A mapping that is not valid
fails with the reason and, for a misspelt column name, a suggestion; `iohinspector.io.custom_csv.validate_mapping`
checks one without reading data, as the website does while you build it.
