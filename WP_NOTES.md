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
- step 3: EAF single (levels k/n, median run), Pareto EAF, EAF difference (centred diverging), heat map (pcolormesh on log x), attractor network
- step 4: tournament dot plot, robustrank over time and changes drawn from robustranking's frames; tests/test_plots/test_style.py
- step 5: figures' generic venue in Inter (custom mathtext); 23 generic snapshots regenerated, all 270 figure tests pass unchanged
- step 6: gallery, figures-page and tutorial pictures redrawn; notebooks updated (sizes, no legend removal, no ylabel on the tournament's names axis); alt text

## Next step
Step 7: CHANGELOG 0.4.0 Changed; full test suite, polars 1, docs build; remove WP_NOTES.md.

## Decisions
- The bundled Inter files go first in matplotlib's font list (register_fonts), so a
  system Inter (CFF outlines, other hinting) does not change the pictures or snapshots.

- Font stack [Inter, DejaVu Sans]: fonts that may be missing (Helvetica, Arial, ...)
  make matplotlib log a findfont warning for every text; Inter always ships.
- Direct labels: a line ending at the right edge is named in the right margin (BBOB
  style, figures/labels.py); one that stops earlier (an ERT that reaches no harder
  target) is named at its end, so no leader crosses the plot.
- Returned data checked with a scratch script (compare_returns.py) against origin/main.

- build_plot_gallery.py's picture pattern did not allow "]" in alt text, so
  heatmap_single_run.png was never redrawn; fixed.
- EAF difference: y range from the bounded regions, which still reach 0.42 (slivers
  1e-5 wide at objective 1 = 0 where the first set attains more); kept, as data.

- robustrank over time: one row order in every panel (by the median at the last
  budget), since the panels share the y axis; robustranking's own plot sorted each
  panel but the shared tick labels showed only the last panel's order.
- Returned frames and signatures equal origin/main's (compare_returns.py, sigs.py in
  the scratchpad; the tournament's ratings are unseeded, compared by schema and names).

- Snapshots: python -m tests.test_figures.sample rewrites all; the 8 paper-venue
  baselines were restored, since they differ only by this machine's rendering
  (RMS 0.5-1.6, the same with origin/main's code), within the tolerance of 2.
- to_python's code registers Inter (from iohinspector.fonts) when the figure uses it.

- house_style() loads pyplot's backend before its rc_context: IPython's inline backend
  turns interactive mode on as it loads (lazily, with the first figure), and the
  rc_context undid that, so a notebook showed only its first plot (test added).
- EAF single objective: on axes that share y (sharey=True) the default range widens to
  what the siblings show; the bands extend above the top (attained by every run).
- Titles (SemiBold) are set in Inter alone: DejaVu Sans as a fallback family has no 600
  weight and matplotlib logged a warning per title.

## Open questions / Blocked
