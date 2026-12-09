<p align="center">
  <img src="iohinspector_banner.png" alt="IOHinspector banner" />
</p>
<hr>

[![Tests](https://github.com/IOHprofiler/IOHinspector/actions/workflows/test.yml/badge.svg)](https://github.com/IOHprofiler/IOHinspector/actions/workflows/test.yml)
[![Codacy Badge](https://app.codacy.com/project/badge/Grade/10ed9f762ecb450ab2c4e407dcb59caf)](https://app.codacy.com/gh/IOHprofiler/IOHinspector/dashboard?utm_source=gh&utm_medium=referral&utm_content=&utm_campaign=Badge_grade)
[![Codacy Badge](https://app.codacy.com/project/badge/Coverage/10ed9f762ecb450ab2c4e407dcb59caf)](https://app.codacy.com/gh/IOHprofiler/IOHinspector/dashboard?utm_source=gh&utm_medium=referral&utm_content=&utm_campaign=Badge_coverage)
![PyPI - Version](https://img.shields.io/pypi/v/iohinspector)
![PyPI - Downloads](https://img.shields.io/pypi/dm/iohinspector)
[![Documentation](https://img.shields.io/readthedocs/iohinspector)](https://iohinspector.readthedocs.io/)



**IOHinspector** is a Python package designed for processing, analyzing, and visualizing benchmark data from iterative optimization heuristics (IOHs). Whether you're working with single-objective or multi-objective optimization problems, IOHinspector provides a collection of tools to gain insights into algorithm performance. 

IOHinspector is a work-in-progress, and as such some features might be incomplete or have their call signatures changed or expanded when new updates release. As part of the IOHprofiler framework, our aim is to achieve feature parity with the [IOHanalyzer web-version](https://iohanalyzer.liacs.nl/). Additionally, this package serves as the basis for large-scale data processing, which is currently unspported on the web version.

**Documentation: <https://iohinspector.readthedocs.io/>**: getting started, user guide, metric definitions, tutorials and the API reference. The sources are in `docs/`; see [building the docs](docs/maintainers/docs.md).

## Features

- **Data Processing**: Efficient import and processing of benchmark data from [IOHexperimenter](https://github.com/IOHprofiler/IOHexperimenter), COCO, Nevergrad and CSV files (with a column mapping). Data is read into one model of four tables (runs, descriptors, trace and positions), which can also be stored as Parquet with `iohinspector convert`. By utilizing polars and this split, large sets of data can be handled efficiently.  
- **Analysis**: Perform in-depth analyses of single- and multi-objective optimization results. For the multi-objective scenario, a variety of performance indicators are supported (hypervolume, igd+, R2, epsilon), each with the option to flexibly change reference points/set as required. 
- **Visualization**: Create informative plots to better understand the optimization process. This included standard fixed-budget and fixed-target plots, EAF and ECDF visualization and more. 

## Installation

The minamal suported Python version is 3.10. Install IOHinspector via pip:

```bash
pip install iohinspector
```

## Basic usage
The basic usage of the framework is through the data manager object. A simple example is given below. This assumes that a folder created via the [IOHexperimenter](https://github.com/IOHprofiler/IOHexperimenter) called `test_data` exists and contains profiling data. This can be generated via the file [generate_test_data.py](tests%20generate_test_data.py) in the tests folder.

```python
import os
from iohinspector import DataManager, plot_ecdf

# Creating a data manager
manager = DataManager()
data_folders = [os.path.join('test_data', x) for x in os.listdir('test_data')]
manager.add_folders(data_folders)

# Loading & selecting data 
selection = manager.select(function_ids=[1], algorithms=['algorithm_A', 'algorithm_B'])
df = selection.load(monotonic=True, include_meta_data=True)

# Creating an ECDF plot, one line per algorithm
plot_ecdf(df, by=["algorithm_name"])
```

`add_folder` takes a file, a folder or an archive in any supported format. Your own CSV files work too, with a column mapping: `manager.add_folder("results.csv", mapping="mapping.json")`; see [the CSV example](docs/guide/readers-csv.md#custom-csv). Every metric and plot groups its results with `by`, a list of columns: any column of `manager.overview`, such as `algorithm_name`, `function_id` or a descriptor of the runs. Results are polars DataFrames; call `.to_pandas()` if you prefer pandas.

Upgrading from 0.0.x? See [CHANGELOG.md](CHANGELOG.md): `free_vars` is now `by`, `return_as_pandas` is gone, and runs are identified by `run_id`.

![ecdf](docs/figures/ecdf-generic-single.png)

## Uploading to the website

Create a personal upload token on the website's account page, then:

```bash
export IOH_TOKEN=ioh_...        # or pass --token
iohinspector upload my_experiment/ --title "My experiment" --tag budget=1000
```

The data is converted and verified locally first, and nothing is sent when
verification fails (`--no-check` skips this). The original files are then sent in
chunks (a folder is zipped to `my_experiment.zip` first), and the server converts
them again. If the upload is interrupted, run the same command to continue. The
website is `https://coaxium.liacs.nl` unless `--url` or `IOH_URL` says otherwise.

## Documentation and tutorials

The [documentation](https://iohinspector.readthedocs.io/) has the [user guide](https://iohinspector.readthedocs.io/en/latest/guide/data-model/), the written [definitions](https://iohinspector.readthedocs.io/en/latest/definitions/) of every metric and the [API reference](https://iohinspector.readthedocs.io/en/latest/reference/). Two tutorials are notebooks in `examples/`, rendered in the docs:

- [Single Objective Tutorial](https://iohinspector.readthedocs.io/en/latest/tutorials/single-objective/) ([notebook](examples/SO_Examples.ipynb))
- [Multi Objective Tutorial](https://iohinspector.readthedocs.io/en/latest/tutorials/multi-objective/) ([notebook](examples/MO_Examples.ipynb))
- [Your own CSV files](https://iohinspector.readthedocs.io/en/latest/tutorials/custom-csv/) (`examples/custom_csv`)

## License

This project is licensed under a standard BSD-3 clause License. See the LICENSE file for details.

## Acknowledgments

This work has been estabilished as a collaboration between:
* Diederick Vermetten 
* Jeroen Rook
* Oliver L. Preuß
* Jacob de Nobel
* Carola Doerr
* Manuel López-Ibañez
* Heike Trautmann
* Thomas Bäck

## Cite us

If you use IOHinspector in your research, please cite the paper that introduces it:

> Diederick Vermetten, Jeroen Rook, Oliver L. Preuß, Jacob de Nobel, Carola Doerr, Manuel
> López-Ibáñez, Heike Trautmann, Thomas Bäck. MO-IOHinspector: Anytime Benchmarking of
> Multi-objective Algorithms Using IOHprofiler. In Evolutionary Multi-Criterion Optimization
> (EMO 2025), Lecture Notes in Computer Science, pages 242–256. Springer, 2025.
> <https://doi.org/10.1007/978-981-96-3506-1_17>

```bibtex
@inproceedings{vermetten2025moiohinspector,
  title     = {{MO-IOHinspector}: Anytime Benchmarking of Multi-objective Algorithms Using {IOHprofiler}},
  author    = {Vermetten, Diederick and Rook, Jeroen and Preu{\ss}, Oliver L. and de Nobel, Jacob and
               Doerr, Carola and L{\'o}pez-Ib{\'a}{\~n}ez, Manuel and Trautmann, Heike and B{\"a}ck, Thomas},
  booktitle = {Evolutionary Multi-Criterion Optimization},
  series    = {Lecture Notes in Computer Science},
  pages     = {242--256},
  publisher = {Springer},
  year      = {2025},
  doi       = {10.1007/978-981-96-3506-1_17}
}
```

The [docs](https://iohinspector.readthedocs.io/en/latest/citing/) also list the papers to cite for IOHanalyzer's analyses and for each metric.
