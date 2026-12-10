"""Write the figure gallery (``docs/guide/figure-gallery.md``): each figure of the gallery
of the publication figures, its picture and the code that draws it.

The figures are the specs of ``gallery_specs()`` in ``tests/test_figures/sample.py``, and
the pictures are their snapshot baselines in ``docs/figures/`` (drawn by
``python -m tests.test_figures.sample``). Each spec is written as the Python a user would
write: a constructor call with only the fields that differ from their defaults, nested
specs the same way, so the code on the page is the spec that drew the picture. The order
of the figures and the alt text of each picture are those of ``docs/guide/figures.md``.
``tests/test_docs.py`` checks that the page is current and that its code makes the specs.

    python scripts/build_figure_gallery.py          write the page
    python scripts/build_figure_gallery.py --check  fail if it is out of date
"""

import dataclasses
import importlib.util
import json
import re
import sys
from pathlib import Path

from iohinspector.figures import FigureSpec

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "guide" / "figure-gallery.md"
FIGURES = ROOT / "docs" / "guide" / "figures.md"
SOURCE = "tests/test_figures/sample.py"
REPO = "https://github.com/IOHprofiler/IOHinspector/blob/main"
WIDTH = 88  # the line length of the code on the page
POSITIONAL = {"Panel": 2, "Annotation": 2}  # leading fields written without their names
# a picture of the gallery in figures.md: its alt text and name
PICTURE = re.compile(r"!\[(.*?)\]\(\.\./figures/([\w-]+)\.png\)")


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SAMPLE = _load(ROOT / SOURCE)
SPECS: dict[str, FigureSpec] = SAMPLE.gallery_specs()
# figures a user makes from another spec: name -> (that spec, the function, its arguments)
DERIVED = {
    "kind-atlas": (
        FigureSpec(span="double", formats=["png"], dpi=100),
        "atlas",
        "runs",
    ),
    "ecdf-slides-dark": (
        SPECS["ecdf-panels-highlight"],
        "apply_style",
        '"slides-dark"',
    ),
}
TITLES = {
    "ecdf-generic-single": "ecdf",
    "kind-target_budget-vs_best": "target_budget, one against the best",
    "ecdf-panels-highlight": "Two panels, a highlight and annotations",
    "ecdf-slides-dark": "The slides-dark style",
}
GROUPS = {  # heading: its introduction
    "Figure kinds": (
        "One figure of each `Panel.kind` ([figure kinds](figures.md#figure-kinds)), and the\n"
        "Atlas, which repeats a panel for each (function, dimension) pair."
    ),
    "Venues": (
        'The default figure, the ECDF, in each venue preset: one column (`span` `"single"`,\n'
        'the default) and the full text width (`"double"`). The generic preset in one column\n'
        "is the [ecdf](figure-gallery.md#ecdf-generic-single) figure above."
    ),
    "Panels and styles": (
        "Several panels in one figure, with one algorithm highlighted and annotations in the\n"
        "axes' units, and the same figure in a named style for slides."
    ),
}
HEADER = f"""# Figure gallery

<!-- written by scripts/build_figure_gallery.py from {SOURCE}: do not edit -->

Each figure of the [gallery](figures.md#the-gallery) of the publication figures, with the
code that draws it. In the code, `runs` stands for your own runs, as `DataManager.load`
returns them (`manager.load(monotonic=True, include_meta_data=True)`, as in the
[quickstart](../getting-started/quickstart.md)).

The pictures are drawn from a synthetic benchmark with no randomness: five algorithms
(CMA-ES, DE, GA, PSO and RS) on two functions in dimensions 5 and 20, and for the
parameter figures one algorithm, ES, in nine configurations of its parameters `sigma` and
`mu`. It is made in
[`{SOURCE}`]({REPO}/{SOURCE})
of the repository. On your own data, select your own functions, dimensions, algorithms and
parameters (`where`, `by` and `focus` of `Data`). The gallery draws PNG files
(`formats=["png"]` at `dpi`); without them, `render` draws a PDF.
"""


def _defaults(cls) -> dict:
    return {
        f.name: f.default
        if f.default is not dataclasses.MISSING
        else f.default_factory()
        for f in dataclasses.fields(cls)
    }


def _arguments(obj) -> tuple[list, dict]:
    """The fields of the dataclass ``obj`` that differ from their defaults: the leading
    ones of ``POSITIONAL`` by position, as long as each differs, the others by name."""
    defaults = _defaults(type(obj))
    names = [f.name for f in dataclasses.fields(obj)]
    named = {n: getattr(obj, n) for n in names if getattr(obj, n) != defaults[n]}
    positional = []
    for n in names[: POSITIONAL.get(type(obj).__name__, 0)]:
        if n not in named:
            break
        positional.append(named.pop(n))
    return positional, named


def _atom(value) -> str:
    if isinstance(value, str):
        return json.dumps(
            value, ensure_ascii=False
        )  # a Python string with double quotes
    if value is None or isinstance(value, (bool, int, float)):
        return repr(value)
    raise TypeError(f"no literal for {value!r}")


def _node(value):
    """``value`` as Python: an atom, or (opening, [(prefix, node)], closing)."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        positional, named = _arguments(value)
        items = [("", _node(v)) for v in positional]
        items += [(f"{k}=", _node(v)) for k, v in named.items()]
        return f"{type(value).__name__}(", items, ")"
    if isinstance(value, list):
        return "[", [("", _node(v)) for v in value], "]"
    if isinstance(value, dict):
        return "{", [(f"{_atom(k)}: ", _node(v)) for k, v in value.items()], "}"
    return _atom(value)


def _flat(node) -> str:
    if isinstance(node, str):
        return node
    opening, items, closing = node
    return opening + ", ".join(prefix + _flat(item) for prefix, item in items) + closing


def _lines(node, indent: int, prefix: str = "", suffix: str = "") -> list[str]:
    """``node`` after ``prefix`` and before ``suffix``: on one line when it fits in
    ``WIDTH``, else an item per line, indented, each with a trailing comma."""
    flat = " " * indent + prefix + _flat(node) + suffix
    if len(flat) <= WIDTH or isinstance(node, str) or not node[1]:
        return [flat]
    opening, items, closing = node
    lines = [" " * indent + prefix + opening]
    for key, item in items:
        lines += _lines(item, indent + 4, key, ",")
    return [*lines, " " * indent + closing + suffix]


def _classes(node) -> set[str]:
    """The names of the classes that ``node`` calls, nested calls included."""
    if isinstance(node, str):
        return set()
    opening, items, _ = node
    own = {opening.removesuffix("(")} if opening.endswith("(") else set()
    return own.union(*(_classes(item) for _, item in items))


def _imports(names: set[str]) -> list[str]:
    """The import of ``names`` from ``iohinspector.figures``: classes, then functions."""
    names = sorted(names, key=lambda n: (n[0].islower(), n))
    flat = "from iohinspector.figures import " + ", ".join(names)
    if len(flat) <= WIDTH:
        return [flat]
    return ["from iohinspector.figures import (", *(f"    {n}," for n in names), ")"]


def code(name: str) -> str:
    """The code that makes the gallery figure ``name`` as ``spec``, with its imports."""
    spec, function, arguments = DERIVED.get(name, (SPECS[name], None, None))
    node = _node(spec)
    names = _classes(node) | {"render"} | ({function} if function else set())
    lines = ["from pathlib import Path", "", *_imports(names), ""]
    lines += _lines(node, 0, "spec = ")
    if function:
        lines.append(f"spec = {function}(spec, {arguments})")
    return "\n".join(lines) + "\n"


def _alt_texts() -> dict[str, str]:
    """The alt text of each picture of the gallery in figures.md, in its order there."""
    alt: dict[str, str] = {}
    for text, name in PICTURE.findall(FIGURES.read_text()):
        alt.setdefault(name, text)
    if set(alt) != set(SPECS):
        raise ValueError(
            f"figures.md shows {sorted(set(alt) - set(SPECS))} that the gallery does not "
            f"draw, and not {sorted(set(SPECS) - set(alt))} that it does"
        )
    return alt


def _group(name: str) -> str:
    if name == "ecdf-generic-single" or name.startswith("kind-"):
        return "Figure kinds"
    return "Panels and styles" if name in TITLES else "Venues"


def _title(name: str) -> str:
    if name in TITLES:
        return TITLES[name]
    if name.startswith("kind-"):
        return name.removeprefix("kind-")
    _, venue, span = name.split("-")
    return f"{venue}, {span} column"


def page() -> str:
    """The gallery page: a section per figure, in groups, in the order of figures.md."""
    parts, group = [HEADER], None
    for name, alt in _alt_texts().items():
        if _group(name) != group:
            group = _group(name)
            parts.append(f"## {group}\n\n{GROUPS[group]}\n")
        block = code(name) + f'Path("{name}.png").write_bytes(render(spec, runs))\n'
        parts.append(
            f"### {_title(name)} {{ #{name} }}\n\n"
            f"![{alt}](../figures/{name}.png)\n\n"
            f"```python\n{block}```\n"
        )
    return "\n".join(parts)


def stale() -> list[Path]:
    """The page, if it is missing or not what this script writes."""
    return [] if PAGE.is_file() and PAGE.read_text() == page() else [PAGE]


def main(argv: list[str]) -> int:
    if "--check" in argv:
        for p in stale():
            print(f"out of date: {p.relative_to(ROOT)}")
            print("run: python scripts/build_figure_gallery.py")
            return 1
        return 0
    PAGE.write_text(page())
    print(f"wrote {PAGE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
