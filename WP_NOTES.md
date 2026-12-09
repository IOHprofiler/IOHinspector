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
- step 3a: read home, getting started, guide, deep dive, performance, migration,
  citing, contributing, maintainers. Fixed: home page matches README (6 cards);
  quickstart says where to run; "storage format" -> "dataset format";
  plan-internal ids (H2, S05, E04, I22, list C, WP I33) out of the guide pages;
  data-model include_columns; metrics guide covers CDP, restart cost, helpers,
  multi-objective; ks tests are Holm only; deep dive gets an afterword (restarts
  are now sampled by default); custom CSV keys complete, mapping reference
  section; public constants documented (format schemas, READERS, DEFAULT_URL).
- step 3b: the metrics reference is sectioned by topic (15 sections, each with
  its definitions page; DSC result classes rendered); format reference hides
  attribute values (the manifest schema was a 160-line signature). CHANGELOG
  0.4.0 does not mention the function guide, so it is unchanged.

## Next step
Step 4: ruff on touched files, full suite under memguard, then delete WP_NOTES.md in a final commit.

## Decisions
- The function guide's "Notes" claim that every function takes pandas frames is
  dropped: the metrics take polars frames.
- The guide's attractor example unpacked `ax, (nodes, edges)`; the function returns
  `ax, nodes, edges` (the docstring is right); plot_robustrank_over_time returns
  `axes, comparison, benchmark` (its docstring said a pair; fixed).
- Markdownlint check: docker davidanson/markdownlint-cli2:v0.17.2, ignoring MD013
  (Codacy evidently does not apply it: the base has 1000+ MD013 hits).

## Open questions / Blocked
- docs/definitions/index.md still reads as the plan's sign-off page (H1, WP ids,
  "restarts computed exactly"); left alone: definitions are reviewed specs.
