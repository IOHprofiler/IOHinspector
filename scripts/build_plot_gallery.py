"""Draw the pictures of the plot gallery (``docs/guide/plots.md``), of the worked
examples of the publication figures (``docs/guide/figures.md``) and of the quickstart
(``docs/getting-started/quickstart.md``) from their own code.

The python blocks of each page run in order, in a folder that links the example data
of ``examples/``. When a picture follows a block, the figure that block drew is saved
there, so each picture is what the code above it draws:

- plots: a picture of ``docs/assets/examples/`` is matplotlib's current figure, in
  the plots' house style (its size and fonts), at 200 dots per inch, so that it
  stays sharp at the width the page shows it at.
- figures and quickstart: a picture of ``docs/assets/figures/`` or
  ``docs/assets/quickstart/`` is the file of that name that the block wrote, copied.

    python scripts/build_plot_gallery.py
"""

import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")  # no figure exists yet, so pyplot may still switch

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
PAGES = ("guide/plots.md", "guide/figures.md", "getting-started/quickstart.md")
# a python block, and the folder and name of the picture that follows it, if one does
STEP = re.compile(
    r"^```python\n(.*?)^```\n+"
    r"(?:!\[[^\n]*?\]\(\.\./assets/(examples|figures|quickstart)/([\w-]+\.png)\))?",
    re.MULTILINE | re.DOTALL,
)


def save(folder: str, picture: str) -> None:
    """Save the picture a block drew: the current figure, or the file it wrote."""
    target = ASSETS / folder / picture
    target.parent.mkdir(parents=True, exist_ok=True)
    if folder == "examples":
        plt.gcf().savefig(target, dpi=200)
    else:
        shutil.copyfile(picture, target)
    print(f"wrote {target.relative_to(ROOT)}")


def run(page: Path) -> None:
    """Run the blocks of ``page`` in order and save the pictures that follow them."""
    scope: dict = {"__name__": "__gallery__"}
    for code, folder, picture in STEP.findall(page.read_text()):
        block = compile(code, str(page), "exec")
        exec(block, scope)  # noqa: S102  # nosec B102  # pylint: disable=exec-used
        if picture:
            save(folder, picture)
        plt.close("all")


def main() -> int:
    """Draw the pictures of the pages in a temporary folder with the example data."""
    here = Path.cwd()
    with tempfile.TemporaryDirectory() as folder:
        for name in ("SO_Data", "MO_Data"):
            (Path(folder) / name).symlink_to(ROOT / "examples" / name)
        os.chdir(folder)
        try:
            for page in PAGES:
                run(ROOT / "docs" / page)
        finally:
            os.chdir(here)
    return 0


if __name__ == "__main__":
    sys.exit(main())
