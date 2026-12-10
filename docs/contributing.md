# Contributing

Contributions are welcome: bug reports, fixes, readers for other formats, and documentation.
Open an issue first for anything larger than a fix, on
[GitHub](https://github.com/IOHprofiler/iohinspector/issues).

## Set up

```bash
git clone https://github.com/IOHprofiler/iohinspector
cd iohinspector
uv venv && uv pip install -e ".[dev]"
uv run --no-sync pytest -q -n auto
uv run --no-sync ruff check src tests
```

The tests need `ioh` and `pymoo`, which the `dev` extra installs. The full suite takes a few minutes and
some memory; `pytest -q tests/test_metrics/test_ecdf.py` runs one file.

## What a change needs

* **Tests.** Every change has one; metrics are tested against the written [definition](definitions/index.md)
  and, where one exists, against IOHanalyzer, `cocopp` or published results ([the test tiers](maintainers/testing.md)).
* **A definition.** A metric's behaviour is decided in `docs/definitions/`, not in the code, and the
  decision is recorded in the [developer reference](developer/index.md). A change to a number starts
  with a change to its definition, reviewed by the maintainers of the metrics.
* **Style.** `ruff check src tests` passes, and docstrings are in Google style (`Args:`, `Returns:`),
  which the reference renders. A new public function is added to `__all__` and has a docstring.
* **Docs.** A new feature is findable in the guides, and has a line in the changelog under
  "Unreleased". `zensical build --strict` passes ([building the docs](maintainers/docs.md)).
* **Dependencies.** Add one only when it does real work.

## Reporting a problem

Say which version (`iohinspector.__version__`), what you ran, what you expected and what you got. For a
problem with a data file, a few lines of it that show the problem are better than the whole file.
