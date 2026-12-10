# Tutorials

Complete walk-throughs, from loading data to figures. Each is a notebook in
[`examples/`](https://github.com/IOHprofiler/iohinspector/tree/main/examples) of the repository,
rendered here with the outputs stored in the notebook. The tests run every cell, so the code works with the
current version.

| tutorial | shows |
|---|---|
| [Single-objective data](single-objective.md) | the `DataManager` (selecting and loading runs), fixed-target and fixed-budget plots, the EAF of each algorithm, the ECDF, tables of the ERT and the ECDF area, a statistical test, Elo ratings and a figure for a paper; as an optional last section, the code that made the data with IOHexperimenter |
| [Multi-objective data](multi-objective.md) | hypervolume and IGD+ over time, an ECDF of the hypervolume over two problems, the empirical attainment function of all points and of the final populations, their difference, and robust rankings, on pymoo runs |
| [Your own CSV files](custom-csv.md) | a column mapping for any CSV with one row per evaluation, from loading to a stored dataset |

Each plot function the tutorials use is shown on its own, with its code and its picture, in the
[plots guide](../guide/plots.md); the views the website draws are in
[publication figures](../guide/figures.md).

## Running the notebooks

The notebooks read the example data in `examples/SO_Data` and `examples/MO_Data`, which are in the
repository but not in the installed package. Clone the repository, install it and open a notebook:

```bash
git clone --depth 1 https://github.com/IOHprofiler/IOHinspector
cd IOHinspector
pip install . jupyter
jupyter lab examples/SO_Examples.ipynb
```

The optional section that makes the single-objective data again also needs IOHexperimenter
(`pip install ioh`).

The pages of this section are generated from the notebooks by `scripts/build_tutorials.py`;
see [building the docs](../maintainers/docs.md).
