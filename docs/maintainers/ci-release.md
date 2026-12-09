# CI and the release

## On every push and pull request

* `test.yml` runs the tests on Python 3.10 to 3.13 with polars 1 and 2, `ruff check src tests`, and
  pyright (informational).
* `docs` in the same workflow installs `docs/requirements.txt` and runs `zensical build --strict`, as
  Read the Docs does, so a broken link or docstring fails the pull request.
* `tex.yml` (optional) compiles the PGF and pgfplots exports of the figures in a TeX Live container.

## Releasing

1. Move "Unreleased" in `CHANGELOG.md` to the version and date; set `version` in `pyproject.toml`.
2. Merge. Create a release on GitHub with the tag `vX.Y.Z`; `python-publish.yml` builds the distribution and
   publishes it to PyPI.
3. Read the Docs builds the `latest` docs from the default branch, and a `stable` version from the tag, if
   versions are enabled in its settings.

## Read the Docs

The project is configured by `.readthedocs.yml`: it installs `docs/requirements.txt`, builds with
`zensical build --strict` and copies `site/` to the output folder. The project is connected to the
repository once, on readthedocs.org, by a maintainer; after that every push builds.
