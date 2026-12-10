"""The bundled Inter: its files, licence, characters, and that matplotlib finds
and embeds it."""

import io
import re
from pathlib import Path

import matplotlib as mpl
from fontTools.ttLib import TTFont
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, findfont

from iohinspector.figures import FigureSpec, render, to_python
from iohinspector.figures.render import rc_params
from iohinspector.fonts import FAMILY, FOLDER, register_fonts

from .test_figures.sample import sample_data

# characters the plots and figures write: minus, times, plus-minus, arrows,
# comparisons, infinity, superscripts, Greek
SIGNS = "−×±→≤≥∞⁰¹²³⁴⁵⁶⁷⁸⁹⁻αβγμσ"


def test_the_files_and_their_licence_ship_together():
    """Regular, Italic, SemiBold and the OFL, with no Reserved Font Name."""
    names = sorted(p.name for p in FOLDER.iterdir() if p.suffix in (".ttf", ".txt"))
    assert names == [
        "Inter-Italic.ttf",
        "Inter-Regular.ttf",
        "Inter-SemiBold.ttf",
        "OFL.txt",
    ]
    licence = (FOLDER / "OFL.txt").read_text()
    assert "SIL OPEN FONT LICENSE Version 1.1" in licence
    assert "Reserved Font Name" not in licence.splitlines()[0]


def test_the_subset_keeps_the_family_name_the_signs_and_the_kerning():
    """TrueType outlines, the family "Inter", the signs and GPOS kerning."""
    for path in FOLDER.glob("*.ttf"):
        font = TTFont(path)
        assert font.sfntVersion == "\x00\x01\x00\x00"  # TrueType outlines
        names = {font["name"].getDebugName(i) for i in (1, 16)}
        assert FAMILY in names
        cmap = font.getBestCmap()
        assert all(ord(c) in cmap for c in SIGNS + "Aa0~é")
        features = font["GPOS"].table.FeatureList.FeatureRecord
        assert "kern" in {f.FeatureTag for f in features}


def test_matplotlib_finds_the_bundled_files():
    """Registered once, and found ahead of a system Inter: every weight and style
    the plots and figures ask for, the maths italic (``mathtext.it``) included, so
    a picture does not depend on which Inter files the machine has."""
    paths = register_fonts()
    assert register_fonts() is paths  # once
    for weight, style, name in (
        ("normal", "normal", "Inter-Regular"),
        ("semibold", "normal", "Inter-SemiBold"),
        ("normal", "italic", "Inter-Italic"),
    ):
        props = FontProperties(family=FAMILY, weight=weight, style=style)
        assert Path(findfont(props)) == FOLDER / f"{name}.ttf"


def test_the_maths_fonts_are_bundled_ones():
    """Every mathtext font of the house style and of the generic venue names a
    weight and style that ships, so maths looks the same on every machine."""
    register_fonts()
    shipped = {p.stem for p in FOLDER.glob("*.ttf")}
    rc = rc_params(FigureSpec())
    for key in ("mathtext.rm", "mathtext.it", "mathtext.bf"):
        family, _, variant = rc[key].partition(":")
        props = FontProperties(
            family=family,
            style="italic" if variant == "italic" else "normal",
            weight=variant if variant not in ("", "italic") else "normal",
        )
        assert Path(findfont(props)).stem in shipped, key


def test_pdf_and_svg_carry_inter():
    """PDF embeds the TrueType subset (fonttype 42); SVG names the family."""
    register_fonts()
    fig = Figure()
    fig.text(0.1, 0.5, "Target value (better →) −1 ≤ 10⁻³", family=FAMILY)
    with mpl.rc_context({"pdf.fonttype": 42, "svg.fonttype": "none"}):
        pdf, svg = io.BytesIO(), io.BytesIO()
        fig.savefig(pdf, format="pdf")
        fig.savefig(svg, format="svg")
    fonts = set(re.findall(rb"/BaseFont /\w+\+([\w-]+)", pdf.getvalue()))
    assert fonts == {b"Inter-Regular"}
    assert b"/FontFile2" in pdf.getvalue()  # embedded as TrueType
    assert b"font-family: 'Inter'" in svg.getvalue()


def test_the_generic_figures_are_set_in_inter():
    """The generic venue's figures use Inter, mathtext included; their Python
    code registers it; the paper venues keep their serif."""
    generic = FigureSpec(formats=["pdf"])
    rc = rc_params(generic)
    assert rc["font.family"] == FAMILY and rc["mathtext.rm"] == FAMILY
    assert "register_fonts()" in to_python(generic, sample_data())
    pdf = render(generic, sample_data())
    assert b"Inter-Regular" in pdf and b"/FontFile2" in pdf
    ieee = FigureSpec(venue="ieee")
    assert rc_params(ieee)["font.family"] == "STIXGeneral"
    assert "register_fonts" not in to_python(ieee, sample_data())
