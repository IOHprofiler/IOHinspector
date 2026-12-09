# Tutorials

Complete walk-throughs, from loading data to figures. Each is a notebook in
[`examples/`](https://github.com/IOHprofiler/iohinspector/tree/main/examples) of the repository,
rendered here with the outputs stored in the notebook. The tests run every cell, so the code works with the
current version.

| tutorial | shows |
|---|---|
| [Single-objective data](single-objective.md) | generating data with IOHexperimenter, the `DataManager`, selecting, loading, fixed-budget and fixed-target plots, the EAF, the ECDF and a tournament ranking |
| [Multi-objective data](multi-objective.md) | hypervolume and IGD+ over time, the ECDF of indicator values, the empirical attainment function and robust rankings, on pymoo runs |
| [Your own CSV files](custom-csv.md) | a column mapping for any CSV with one row per evaluation, from loading to a stored dataset |

The images of the functions each tutorial uses, with the code that makes them, are in the
[function guide](../guide/function-guide.md); the views the website draws, in
[publication figures](../guide/figures.md).

## Running the notebooks

```bash
pip install -e ".[dev]" jupyter
jupyter lab examples/SO_Examples.ipynb
```

The pages of this section are generated from the notebooks by `scripts/build_tutorials.py`;
see [building the docs](../maintainers/docs.md).
