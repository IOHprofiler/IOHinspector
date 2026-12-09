# Installation

IOHinspector needs Python 3.10 or newer. Install it from PyPI:

```bash
pip install iohinspector
```

This installs the dependencies it uses: polars, numpy, pandas, scipy, scikit-learn, matplotlib,
seaborn, moocore (hypervolume and attainment functions), pyarrow, jsonschema, networkx,
robustranking and skelo. polars 1 and 2 are both supported.

## From the repository

For the development version, the tests and the tutorial data:

```bash
git clone https://github.com/IOHprofiler/iohinspector
cd iohinspector
pip install -e ".[dev]"
```

The `dev` extra adds pytest, hypothesis, ruff and pyright, and `ioh` and `pymoo`, which the
tests use to generate data. The folder `examples/` holds the data of the tutorials.

## Check the installation

```bash
iohinspector --help
python -c "import iohinspector; print(iohinspector.__version__)"
```

The command line has three commands: [`convert`](../guide/convert-verify.md),
[`verify`](../guide/convert-verify.md) and [`upload`](../guide/upload.md).

## Building these docs

The documentation has its own requirements, in `docs/requirements.txt`; see
[building the docs](../maintainers/docs.md).
