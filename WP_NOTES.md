# WP I39: pgfplots for every figure kind
Branch: wp/I39-pgfplots-all-kinds
Status: in progress

## Done
- (nothing yet)

## Next step
Step 1: restructure tex.py per panel (groupplots for several panels), keep line/points output identical.

## Decisions
- One CSV per panel: `{name}.csv` for a single panel, `{name}-p<i>.csv` for several.
- Cells: `patch` (rectangle, flat shader) from a vertex table; boxes: `boxplot prepared`; violins: inline polygon.
- Local TeX: docker shim `pdflatex` on PATH (scratch), pinned TL2024 image of tex.yml.

## Open questions / Blocked
- none
