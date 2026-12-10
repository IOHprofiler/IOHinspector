"""Write the Inter fonts that ship with iohinspector (``src/iohinspector/fonts``).

The source is Inter 4.0 (https://github.com/rsms/inter), as the static OpenType
files of a release's ``extras/otf`` folder or of Debian's ``fonts-inter`` package
(``/usr/share/fonts/opentype/inter``, the default). Each of Regular, Italic and SemiBold is

1. subset to the characters the plots and figures write: Basic Latin, Latin-1,
   Latin Extended-A, Greek, General Punctuation, superscripts and subscripts,
   arrows and a few maths signs (minus, times, plus-minus, less and greater or
   equal, approximately, infinity), keeping the kerning (GPOS ``kern``) and the
   name table with its licence; and
2. converted from CFF to TrueType outlines, which every matplotlib backend embeds
   (``pdf.fonttype`` 42 included).

The family name stays "Inter": the font is licensed under the SIL Open Font
License 1.1 (``OFL.txt``) and names no Reserved Font Name. The output does not
depend on the time it is written (``head.modified`` is kept).

    python scripts/subset_fonts.py [SOURCE_FOLDER]
"""

import sys
from pathlib import Path

from fontTools import subset
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "src" / "iohinspector" / "fonts"
SOURCE = Path("/usr/share/fonts/opentype/inter")
WEIGHTS = ("Regular", "Italic", "SemiBold")
UNICODES = [
    *range(0x0020, 0x007F),  # Basic Latin
    *range(0x00A0, 0x0100),  # Latin-1 Supplement (×, ±, ·, °)
    *range(0x0100, 0x0180),  # Latin Extended-A
    *range(0x0370, 0x0400),  # Greek
    *range(0x2000, 0x2070),  # General Punctuation
    *range(0x2070, 0x20A0),  # superscripts and subscripts
    *range(0x2190, 0x2200),  # arrows (→)
    0x2212,  # minus sign
    0x221E,  # infinity
    0x2248,  # almost equal to
    0x2264,  # less-than or equal to
    0x2265,  # greater-than or equal to
]
MAX_ERROR = 1.0  # font units: how far a quadratic curve may stray from the cubic


def subset_font(font: TTFont) -> None:
    """Keep the glyphs of ``UNICODES`` in ``font``, with their kerning and the
    whole name table (copyright, licence)."""
    options = subset.Options()
    options.name_IDs = ["*"]
    options.name_languages = ["*"]
    options.notdef_outline = True
    options.desubroutinize = True
    options.glyph_names = True
    subsetter = subset.Subsetter(options)
    subsetter.populate(unicodes=UNICODES)
    subsetter.subset(font)


def to_truetype(font: TTFont) -> None:
    """Replace the CFF outlines of ``font`` with quadratic TrueType ones (the
    ``otf2ttf`` recipe of fontTools)."""
    order = font.getGlyphOrder()
    glyphs = font.getGlyphSet()
    quadratic = {}
    for name in order:
        pen = TTGlyphPen(glyphs)
        glyphs[name].draw(Cu2QuPen(pen, MAX_ERROR, reverse_direction=True))
        quadratic[name] = pen.glyph()
    font["loca"] = newTable("loca")
    font["glyf"] = glyf = newTable("glyf")
    glyf.glyphOrder = order
    glyf.glyphs = quadratic
    del font["CFF "]
    glyf.compile(font)
    hmtx = font["hmtx"]
    for name, glyph in glyf.glyphs.items():
        if hasattr(glyph, "xMin"):
            hmtx[name] = (hmtx[name][0], glyph.xMin)
    font["maxp"] = maxp = newTable("maxp")
    maxp.tableVersion = 0x00010000
    for field in (
        "maxZones",
        "maxTwilightPoints",
        "maxStorage",
        "maxFunctionDefs",
        "maxInstructionDefs",
        "maxStackElements",
        "maxSizeOfInstructions",
    ):
        setattr(maxp, field, 1 if field == "maxZones" else 0)
    maxp.maxComponentElements = max(
        len(getattr(g, "components", [])) for g in glyf.glyphs.values()
    )
    maxp.compile(font)
    post = font["post"]
    post.formatType = 2.0
    post.extraNames = []
    post.mapping = {}
    post.glyphOrder = order
    font.sfntVersion = "\x00\x01\x00\x00"


def main(source: Path = SOURCE) -> int:
    """Write ``Inter-<weight>.ttf`` for each of ``WEIGHTS`` from the OpenType
    files in ``source``."""
    for weight in WEIGHTS:
        font = TTFont(source / f"Inter-{weight}.otf", recalcTimestamp=False)
        subset_font(font)
        to_truetype(font)
        target = TARGET / f"Inter-{weight}.ttf"
        font.save(target)
        print(f"wrote {target.relative_to(ROOT)}: {target.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main(*(Path(arg) for arg in sys.argv[1:2])))
