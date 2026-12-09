# WP I40: Docs polish
Branch: wp/I40-docs-polish
Status: in progress

## Done
- step 1a: docstrings take the facts the function guide had and they lacked;
  definitions pages are named, not given by path; DataManager, indicators,
  MEASURES, FigureSpec methods documented; class signatures shown
  (merge_init_into_class).

## Next step
Step 1b: plots guide as a gallery (examples + pictures from the function guide), other examples to topic guides; delete function-guide.md and fix links.

## Decisions
- The function guide's "Notes" claim that every function takes pandas frames is
  dropped: the metrics take polars frames.
- The guide's attractor example unpacked `ax, (nodes, edges)`; the function returns
  `ax, nodes, edges` (the docstring is right).

## Open questions / Blocked
- none
