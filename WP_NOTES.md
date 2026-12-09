# WP I39: pgfplots for every figure kind
Branch: wp/I39-pgfplots-all-kinds
Status: ready for review

## Done
- steps 1 to 4: all marks, bands, annotations, panels, tests, changelog, function reference (one commit)

## Next step
Delete this file in the final commit; the controller pushes.

## Decisions
- One CSV per panel: `{name}.csv` for a single panel, `{name}-p<i>.csv` for several.
- Cells: `patch` from a vertex table; boxes: `boxplot prepared` (needs `draw direction=y` on log axes); violins: inline polygon.
- Series selected with `restrict expr to domain` (the old y filter crashed TeX on log y).
- Local TeX: docker shim `pdflatex` on PATH (scratch/I39/bin), pinned TL2024 image.

## Open questions / Blocked
- none
