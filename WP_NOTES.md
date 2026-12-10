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
- step 2: plots/style.py, _canvas in house_style(); ecdf, fixed budget/target, indicator, pareto fronts

## Next step
Step 3: EAF plots (single, pareto, diffs), single-run heat map, attractor network.

## Decisions
- The bundled Inter files go first in matplotlib's font list (register_fonts), so a
  system Inter (CFF outlines, other hinting) does not change the pictures or snapshots.

- Font stack [Inter, DejaVu Sans]: fonts that may be missing (Helvetica, Arial, ...)
  make matplotlib log a findfont warning for every text; Inter always ships.
- Direct labels: a line ending at the right edge is named in the right margin (BBOB
  style, figures/labels.py); one that stops earlier (an ERT that reaches no harder
  target) is named at its end, so no leader crosses the plot.
- Returned data checked with a scratch script (compare_returns.py) against origin/main.

## Open questions / Blocked
