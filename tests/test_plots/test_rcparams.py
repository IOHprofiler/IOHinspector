"""Issue #12: the library must not change matplotlib's global settings. Every
test of the plots and figures also checks this (``conftest.py``)."""

import subprocess
import sys


def test_importing_the_package_leaves_rcparams_alone():
    code = (
        "import matplotlib as m; b = dict(m.rcParams); "
        "import iohinspector, iohinspector.plots, iohinspector.figures; "
        "assert dict(m.rcParams) == b"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
