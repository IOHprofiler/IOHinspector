"""Write the tutorial pages of the docs from the notebooks in ``examples/``.

Zensical (the site generator) has no notebook plugin, so each notebook becomes a
markdown page: markdown cells as they are (headings one level down), code cells as
python blocks, and the outputs the notebook stored as text blocks and PNG files.
Nothing is executed here; ``tests/test_tutorials.py`` runs the notebooks, and
``tests/test_docs.py`` checks that the committed pages equal what this script writes.

    python scripts/build_tutorials.py           write docs/tutorials/*.md and docs/assets/tutorials/
    python scripts/build_tutorials.py --check   fail if they are out of date
"""

import base64
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = {  # notebook -> (page, title, one-line summary)
    "SO_Examples.ipynb": (
        "single-objective",
        "Single-objective data",
        (
            "Load a folder of IOHexperimenter logs, select runs, and draw the basic plots, "
            "the EAF, the ECDF and a tournament ranking."
        ),
    ),
    "MO_Examples.ipynb": (
        "multi-objective",
        "Multi-objective data",
        (
            "Indicators over time, ECDFs of indicator values, attainment surfaces and "
            "robust rankings for multi-objective runs."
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


def _output(stem: str, n: int, output: dict, images: dict[str, bytes]) -> str:
    kind = output["output_type"]
    if kind == "stream":
        return f"```text\n{_text(output['text']).rstrip()}\n```"
    data = output.get("data", {})
    if "image/png" in data:
        name = f"{stem}-{n}.png"
        images[name] = base64.b64decode(_text(data["image/png"]))
        return f"![output of cell {n}](../assets/tutorials/{name})"
    if "text/plain" in data:
        return f"```text\n{_text(data['text/plain']).rstrip()}\n```"
    return ""


def render_notebook(path: Path) -> tuple[str, dict[str, bytes]]:
    """The markdown of the notebook ``path`` and its images (file name -> PNG bytes)."""
    page, title, summary = PAGES[path.name]
    nb = json.loads(path.read_text())
    images: dict[str, bytes] = {}
    folder = "SO_Data" if page.startswith("single") else "MO_Data"
    repo = "https://github.com/IOHprofiler/iohinspector"
    intro = (
        f"{summary} This page is generated from "
        f"[`examples/{path.name}`]({repo}/blob/main/examples/{path.name}) by "
        "`scripts/build_tutorials.py`; the outputs are the ones stored in the notebook. "
        f"The data is in [`examples/{folder}`]({repo}/tree/main/examples/{folder}), "
        "and the tests run every cell.\n"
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
        for output in cell.get("outputs", []):
            block = _output(page, n, output, images)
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
