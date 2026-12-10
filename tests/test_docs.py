"""The docs site: its generated pages, its code, its images and its navigation."""

import importlib.util
import re
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
# pages whose python blocks are run, in the folder of the examples
RUNNABLE = [
    "index.md",
    "getting-started/quickstart.md",
    "getting-started/converting-data.md",
    "guide/data-model.md",
    "guide/readers.md",
    "guide/readers-ioh.md",
    "guide/multi-objective.md",
    "guide/metrics.md",
    "guide/statistics.md",
    "guide/plots.md",
    "guide/figures.md",
    "tutorials/custom-csv.md",
]
BLOCK = re.compile(r"^```python\n(.*?)^```", re.MULTILINE | re.DOTALL)


def _script(name: str):
    """The module of ``scripts/<name>.py``."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tutorial_pages_are_up_to_date():
    """docs/tutorials/*.md and their images are what scripts/build_tutorials.py writes."""
    assert _script("build_tutorials").stale() == [], (
        "run: python scripts/build_tutorials.py (after running the notebooks)"
    )


def test_figure_gallery_is_up_to_date():
    """docs/guide/figure-gallery.md is what scripts/build_figure_gallery.py writes."""
    assert _script("build_figure_gallery").stale() == [], (
        "run: python scripts/build_figure_gallery.py"
    )


def test_figure_gallery_code_makes_the_gallery():
    """The code of each figure of the gallery page makes the spec that drew its picture."""
    gallery = _script("build_figure_gallery")
    for name, spec in gallery.SPECS.items():
        scope = {"runs": gallery.SAMPLE.gallery_runs(spec)}
        block = compile(gallery.code(name), name, "exec")
        exec(block, scope)  # noqa: S102  # nosec B102  # pylint: disable=exec-used
        assert scope["spec"] == spec, name


def test_figure_gallery_pictures_link_to_their_code():
    """Each picture of the gallery in the figures guide links to its code."""
    text = (DOCS / "guide" / "figures.md").read_text()
    pictures = re.findall(r"\(\.\./figures/([\w-]+)\.png\)", text)
    linked = re.findall(
        r"\(\.\./figures/([\w-]+)\.png\)(?:\{[^}\n]*\})?\]\(figure-gallery\.md#\1\)",
        text,
    )
    assert pictures and linked == pictures


@pytest.mark.parametrize("page", RUNNABLE)
def test_python_blocks_run(page, tmp_path, monkeypatch):
    """The code in the guides works with the current version (fence ``py`` skips a block)."""
    import matplotlib

    matplotlib.use("Agg")
    for name in ("SO_Data", "MO_Data", "custom_csv"):
        (tmp_path / name).symlink_to(ROOT / "examples" / name)
    monkeypatch.chdir(tmp_path)
    blocks = BLOCK.findall((DOCS / page).read_text())
    assert blocks, f"{page} has no python block"
    scope: dict = {"__name__": "__docs__"}
    for i, block in enumerate(blocks, 1):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                code = compile(block, f"{page} block {i}", "exec")
                exec(code, scope)  # noqa: S102  # nosec B102  # pylint: disable=exec-used
        except Exception as e:  # noqa: BLE001
            pytest.fail(f"{page}, block {i} failed: {e!r}\n\n{block}")


def _pages() -> set[str]:
    return {
        p.relative_to(DOCS).as_posix()
        for p in DOCS.rglob("*.md")
        if p.parent != DOCS / "notes"
    }


def test_navigation_lists_every_page():
    nav = (ROOT / "zensical.toml").read_text().split("[project.theme]")[0]
    listed = set(re.findall(r'"([^"]+\.md)"', nav))
    assert listed == _pages()


def test_every_image_is_used():
    """No image under docs/ is left over: each is named by a page."""
    text = "\n".join(p.read_text() for p in DOCS.rglob("*.md"))
    images = [p for p in DOCS.rglob("*.png") if "assets/tutorials" not in str(p)]
    unused = [p.name for p in images if p.name not in text]
    assert not unused, unused
    assert not (ROOT / "example_plots").exists(), (
        "example_plots/ lives in docs/assets/examples"
    )


def test_requirements_are_pinned():
    for line in (DOCS / "requirements.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            assert re.fullmatch(r"[A-Za-z0-9_.-]+==[0-9][A-Za-z0-9.]*", line), line
