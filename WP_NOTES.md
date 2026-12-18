# WP I41: Fixes after 0.4.0
Branch: wp/I41-fixes
Status: in progress

## Done
- step 1 (#67): `iohinspector/direction.py` (`resolve_maximization`, `@directed`).
  Defaults `maximization=None` on the public functions below; column read from the frame, mixed column raises, explicit value overrides.
- step 2 (#68): `DataManager.add_folder` opens a folder with `manifest.json` via `add_dataset`.
- step 3 (#69): `Epsilon` clips only for a single reference point.
- step 4: CHANGELOG "Unreleased (0.4.1)".

## Changed functions (step 1, for the D6 review)
metrics: aggregate_convergence, get_overview (fixed_budget); get_discritized_eaf_single_objective, get_eaf_data, get_eaf, get_eaf_difference, get_eaf_margin; get_win_fractions (stats); get_parameter_sample, get_parameter_summary, apply_penalty; get_cumulative_difference; get_portfolio_ecdf, get_shapley_values; get_tournament_ranking, get_tournament_ratings; get_attractor_network; aggregate_running_time, get_ert_over_pairs; get_dsc_sample; get_aocc_sample; get_trajectory; get_ecdf_band; get_runtime_sample, get_value_sample; get_ecdf, get_ecdf_auc, get_restart_cost, get_fixed_budget_ecdf, get_fixed_budget_ecdf_auc, get_data_ecdf; utils.transform_fval. Also targets.get_relative_targets.
plots: plot_ecdf, plot_single_function_fixed_budget, plot_single_function_fixed_target, plot_tournament_ranking, plot_attractor_network.
figures: `Data.maximization` is `None` by default; `render.panel_frames` and `render._plot` resolve it from the runs (`_directed`), the generated code snippets keep the spec's value. All figure paths (every kind) go through those two.
Unchanged (False default): align.align_data, align.best_so_far, targets.get_target_dt, targets.targets_per_pair (low level, take no runs frame with the column).
Other metrics (get_dsc_*, get_ranks_over_budget, get_block_*, ...) reach a decorated function through their options.

## Decisions
- Mixed column: raised for the whole frame, not per `by` group, since one direction applies to a call.
- No column, or all null: minimisation (as before). A plain `load()` has no column, so it still minimises: load with `include_meta_data=True`.
- `@directed` adds a frame, so warning stacklevels in decorated functions were raised by one (eaf, cdp, ranking, ecdf get_data_ecdf, fixed_target `_weights`).
- `add_folder` on a dataset ignores reader options.
- `Epsilon` keeps clipping for one reference point (1-D or one row) so existing results do not change.

## Next step
None: delete this file in the final commit.
