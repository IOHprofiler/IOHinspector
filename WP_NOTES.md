# WP I40 (style): house style for iohinspector.plots, bundled Inter
Branch: wp/I40-docs-polish
Status: in progress

Spec: the style review (controller's scratchpad, style-review.md) and the controller's
decisions 1-6. Steps:

1. Inter bundled: src/iohinspector/fonts (subset TTFs, OFL.txt, register_fonts),
   scripts/subset_fonts.py, package data, tests.
2. plots/style.py and _canvas: house style in a scoped context; line plots (ecdf,
   fixed budget, fixed target, indicator over time, pareto fronts).
3. EAF plots, single-run heat map, attractor network.
4. Ranking plots: tournament, robustrank over time, robustrank changes.
5. Figures' generic venue in Inter; snapshots regenerated.
6. Pictures redrawn (gallery, figures page, tutorials), alt text.
7. Docs (plots guide Style section, maintainers fonts), CHANGELOG; WP_NOTES removed.

## Done
- step 1: Inter bundled (fonts package, subset script, package data, tests)

## Next step
Step 2: plots/style.py and the line plots.

## Decisions
- The bundled Inter files go first in matplotlib's font list (register_fonts), so a
  system Inter (CFF outlines, other hinting) does not change the pictures or snapshots.

## Open questions / Blocked
