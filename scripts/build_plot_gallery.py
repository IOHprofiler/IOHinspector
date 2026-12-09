"""Draw the pictures of the plot gallery (``docs/guide/plots.md``) from its own code.

The python blocks of the page run in order, in a folder that links the example data
of ``examples/``. When a picture of ``docs/assets/examples/`` follows a block, the
figure that block drew is saved there, so each picture is what the code above it
draws. The font size is 16 points, so that the text stays readable at the width the
page shows the pictures at; matplotlib's default is 10.

    python scripts/build_plot_gallery.py
"""

import os
import re
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # pylint: disable=wrong-import-position

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "guide" / "plots.md"
PICTURES = ROOT / "docs" / "assets" / "examples"
# a python block, and the name of the picture that follows it, if one does
STEP = re.compile(
    r"^```python\n(.*?)^```\n+(?:!\[[^\]]*\]\(\.\./assets/examples/([\w-]+\.png)\))?",
    re.MULTILINE | re.DOTALL,
)


def main() -> int:
    plt.rcParams["font.size"] = 16
    scope: dict = {"__name__": "__gallery__"}
    here = Path.cwd()
    with tempfile.TemporaryDirectory() as folder:
        for name in ("SO_Data", "MO_Data"):
            (Path(folder) / name).symlink_to(ROOT / "examples" / name)
        os.chdir(folder)
        try:
            for code, picture in STEP.findall(PAGE.read_text()):
                block = compile(code, str(PAGE), "exec")
                exec(block, scope)  # noqa: S102  # nosec B102  # pylint: disable=exec-used
                if picture:
                    plt.gcf().savefig(PICTURES / picture)
                    print(f"wrote docs/assets/examples/{picture}")
                plt.close("all")
        finally:
            os.chdir(here)
    return 0


if __name__ == "__main__":
    sys.exit(main())
