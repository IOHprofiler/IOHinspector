# The test tiers

`pytest -q -n auto` runs everything. The tiers, from fast to slow:

| tier | where | checks |
|---|---|---|
| unit | `tests/test_metrics/`, `tests/io/`, `tests/test_format/`, ... | each function against hand-computed values, and properties (with hypothesis) |
| golden | `tests/golden/` | metrics against the outputs of IOHanalyzer (R), `cocopp` and RVCompare, generated from fixtures by `make golden` and committed; `make golden-check` regenerates and fails on any change |
| format | `tests/test_format/`, `tests/test_verify.py` | the dataset format, and `verify` against the sources |
| figures | `tests/test_figures/` | the spec, every kind, and image snapshots against `docs/figures/` (regenerate with `python -m tests.test_figures.sample`) |
| tutorials | `tests/test_tutorials.py` | every cell of the notebooks in `examples/`, and the python blocks of the README |
| docs | `tests/test_docs.py` | the generated tutorial pages are current, the code in the guides runs, the navigation lists every page, and no image is unused |

The golden outputs need R and are made in a pinned Docker image; the tests only read the committed files. Large
benchmarks (`scripts/bench*.py`) are not part of the suite.
