"""Write the tutorial pages of the docs from the notebooks in ``examples/``.

Zensical (the site generator) has no notebook plugin, so each notebook becomes a
markdown page: markdown cells as they are (headings one level down), code cells as
python blocks, and the outputs the notebook stored as text blocks and PNG files.
The alt text of a picture is the ``alt`` entry of its cell's metadata, written by
hand to say what the chart shows (in Jupyter: the cell's metadata in the property
inspector); a picture without one is an error.
Nothing is executed here; ``tests/test_tutorials.py`` runs the notebooks, and
``tests/test_docs.py`` checks that the committed pages equal what this script writes.

    python scripts/build_tutorials.py          write the pages and their images
    python scripts/build_tutorials.py --check  fail if they are out of date
"""

import base64
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/IOHprofiler/IOHinspector"
PAGES = {  # notebook -> (page, title, one-line summary)
    "SO_Examples.ipynb": (
        "single-objective",
        "Single-objective data",
        (
            "Load a folder of IOHexperimenter logs, select runs, draw fixed-target and "
            "fixed-budget plots, the EAF and the ECDF, tabulate running times and ECDF "
            "areas, test the difference, rate the algorithms and draw a figure for a paper."
        ),
    ),
    "MO_Examples.ipynb": (
        "multi-objective",
        "Multi-objective data",
        (
            "Hypervolume and IGD+ over time, an ECDF of the hypervolume over two problems, "
            "attainment functions of all points and of the final populations, their "
            "difference, and robust rankings, on pymoo runs."
        ),
    ),
}
HEADING = re.compile(r"^(#{1,5})(?= )", re.MULTILINE)


def _text(value) -> str:
    return value if isinstance(value, str) else "".join(value)


def _demote(markdown: str) -> str:
    """Headings one level down (the page title is the h1); fenced code is left alone."""
    out, fenced = [], False
    for line in markdown.split("\n"):
        if line.startswith("```"):
            fenced = not fenced
        out.append(line if fenced else HEADING.sub(r"\1#", line))
    return "\n".join(out)


def _output(stem: str, n: int, output: dict, images: dict[str, bytes], alt: str) -> str:
    kind = output["output_type"]
    if kind == "stream":
        return f"```text\n{_text(output['text']).rstrip()}\n```"
    data = output.get("data", {})
    if "image/png" in data:
        if not alt:
            raise ValueError(
                f"cell {n} of the {stem} notebook draws a picture but has no alt text: "
                'add {"alt": "what the chart shows"} to the metadata of the cell'
            )
        name = f"{stem}-{n}.png"
        images[name] = base64.b64decode(_text(data["image/png"]))
        return f"![{alt}](../assets/tutorials/{name})"
    if "text/plain" in data:
        return f"```text\n{_text(data['text/plain']).rstrip()}\n```"
    return ""


def render_notebook(path: Path) -> tuple[str, dict[str, bytes]]:
    """The markdown of the notebook ``path`` and its images (file name -> PNG bytes)."""
    page, title, summary = PAGES[path.name]
    nb = json.loads(path.read_text())
    images: dict[str, bytes] = {}
    intro = (
        f"{summary} This page is the notebook "
        f"[`examples/{path.name}`]({REPO}/blob/main/examples/{path.name}) with the "
        "outputs stored in it, written by `scripts/build_tutorials.py`; the tests run "
        "every cell.\n"
    )
    parts = [f"# {title}\n", intro]
    for n, cell in enumerate(nb["cells"], 1):
        source = _text(cell["source"]).strip("\n")
        if cell["cell_type"] == "markdown":
            parts.append(_demote(source) + "\n")
            continue
        source = "\n".join(
            line for line in source.split("\n") if not line.startswith("%")
        ).strip("\n")
        if not source:
            continue
        parts.append(f"```python\n{source}\n```\n")
        alt = cell.get("metadata", {}).get("alt", "")
        for output in cell.get("outputs", []):
            block = _output(page, n, output, images, alt)
            if block:
                parts.append(block + "\n")
    return "\n".join(parts), images


def build() -> dict[Path, bytes]:
    """Every generated file of the docs, by path."""
    files: dict[Path, bytes] = {}
    for notebook, (page, _, _) in PAGES.items():
        text, images = render_notebook(ROOT / "examples" / notebook)
        files[ROOT / "docs" / "tutorials" / f"{page}.md"] = text.encode()
        for name, data in images.items():
            files[ROOT / "docs" / "assets" / "tutorials" / name] = data
    return files


def stale() -> list[Path]:
    """The generated files that are missing, different, or no longer generated."""
    files = build()
    bad = [p for p, data in files.items() if not p.is_file() or p.read_bytes() != data]
    folder = ROOT / "docs" / "assets" / "tutorials"
    bad += [p for p in folder.glob("*.png") if p not in files]
    return sorted(bad)


def main(argv: list[str]) -> int:
    if "--check" in argv:
        bad = stale()
        for p in bad:
            print(f"out of date: {p.relative_to(ROOT)}")
        if bad:
            print("run: python scripts/build_tutorials.py")
        return 1 if bad else 0
    for p in stale():
        if p.exists() and p not in build():
            p.unlink()
    for p, data in build().items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
