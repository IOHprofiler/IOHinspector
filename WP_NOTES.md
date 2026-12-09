# WP I40: Docs polish
Branch: wp/I40-docs-polish
Status: in progress

## Done
- step 1a: docstrings take the facts the function guide had and they lacked;
  definitions pages are named, not given by path; DataManager, indicators,
  MEASURES, FigureSpec methods documented; class signatures shown
  (merge_init_into_class).
- step 1b: plots guide is a gallery (13 functions: text, code, picture with alt
  text, reference link); pictures redrawn from the page's code by the new
  scripts/build_plot_gallery.py; function-guide.md deleted, links fixed;
  ecdf_comparison.png dropped (same plot as ecdf.png).
- step 2: descriptive alt text on every picture: plots and figures galleries,
  venue table, README; scripts/build_tutorials.py writes the tutorial alt text
  from the cell's plot call (function, algorithms, indicator). Built site: no
  skipped heading levels, no image without alt, no "here" links.

## Next step
Step 3: read the site in nav order (home, getting started, guide, definitions index, tutorials, reference, migration, citing, contributing) and fix; check every public name is in the reference; README vs home page.

## Decisions
- The function guide's "Notes" claim that every function takes pandas frames is
  dropped: the metrics take polars frames.
- The guide's attractor example unpacked `ax, (nodes, edges)`; the function returns
  `ax, nodes, edges` (the docstring is right); plot_robustrank_over_time returns
  `axes, comparison, benchmark` (its docstring said a pair; fixed).
- Markdownlint check: docker davidanson/markdownlint-cli2:v0.17.2, ignoring MD013
  (Codacy evidently does not apply it: the base has 1000+ MD013 hits).

## Open questions / Blocked
- none
