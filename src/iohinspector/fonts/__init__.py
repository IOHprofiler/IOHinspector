"""Inter, the typeface of the plots, the generic publication figures and the
documentation site, bundled so that a picture looks the same on every machine.

The files are Inter 4.0 (https://github.com/rsms/inter) in Regular, Italic (for
maths) and SemiBold, subset to Latin, Greek and the signs the labels use and
converted to TrueType outlines by ``scripts/subset_fonts.py``. Inter is licensed under the SIL Open
Font License 1.1, whose text is ``OFL.txt`` beside them.

Nothing happens at import: ``register_fonts`` adds the files to matplotlib's font
manager the first time a plot or figure needs them.
"""

import functools
from pathlib import Path

from matplotlib import font_manager

FAMILY = "Inter"
FOLDER = Path(__file__).parent


@functools.cache
def register_fonts() -> tuple[str, ...]:
    """Add the bundled Inter files to matplotlib's font manager, once, ahead of
    any Inter installed on the system, so that every machine draws with the same
    files. Returns their paths."""
    manager = font_manager.fontManager
    known = len(manager.ttflist)
    paths = tuple(str(path) for path in sorted(FOLDER.glob("*.ttf")))
    for path in paths:
        manager.addfont(path)
    # findfont takes the first of equally good matches: put ours first
    added = manager.ttflist[known:]
    del manager.ttflist[known:]
    manager.ttflist[:0] = added
    manager._findfont_cached.cache_clear()  # pylint: disable=protected-access
    return paths
