# metrics

`iohinspector.metrics` computes the numbers: every function takes the runs' logged rows (`DataManager.load`) or a
sample made from them and returns a polars DataFrame. The [metrics guide](../guide/metrics.md) and the
[statistics guide](../guide/statistics.md) say which to use when; every name below is importable from
`iohinspector.metrics` and from `iohinspector`.

## Runtime (fixed target)

The runtime of each run at a target, and its summaries: ERT, PAR-k, success ratio and quantiles. Definitions: [Runtime](../definitions/runtime.md).

::: iohinspector.metrics
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - aggregate_running_time
        - get_ert_over_pairs
        - get_runtime_sample

## Fixed budget

The best-so-far value of each run at a budget, and its summaries. Definitions: [Fixed budget](../definitions/fixed-budget.md).

::: iohinspector.metrics
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - aggregate_convergence
        - get_overview
        - get_value_sample

## ECDF, AUC and AOCC

Target and fixed-budget ECDFs, the areas under them, the bootstrap band, per-run AOCC and the cost of exact restarts. Definitions: [ECDF, AUC and AOCC](../definitions/ecdf.md).

::: iohinspector.metrics
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - get_ecdf
        - get_ecdf_auc
        - get_ecdf_band
        - get_fixed_budget_ecdf
        - get_fixed_budget_ecdf_auc
        - get_aocc_sample
        - get_rank_table
        - get_restart_cost
        - RestartCostWarning

## Distributions

Histograms and violins of runtimes or values. Definitions: [Distributions](../definitions/distributions.md).

::: iohinspector.metrics
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - get_histogram
        - get_violin

## Attainment

Empirical attainment functions of single- and two-objective runs. Definitions: [EAF](../definitions/eaf.md).

::: iohinspector.metrics
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - get_eaf
        - get_eaf_difference
        - get_eaf_margin
        - get_eaf_pareto_data
        - get_eaf_diff_data
        - get_eaf_data
        - get_discritized_eaf_single_objective

## Tests and win fractions

Pairwise tests and win fractions, on runs or over blocks. Definitions: [Comparisons](../definitions/comparisons.md) and [Workbench statistics](../definitions/statistics.md).

::: iohinspector.metrics
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - get_ks_tests
        - get_win_fractions
        - MEASURES
        - get_blocks
        - get_block_tests
        - get_block_win_fractions
        - ks_test
        - holm
        - hochberg

## Rankings

Glicko-2 and Elo tournaments, and ranks over the budget. Definitions: [Glicko-2](../definitions/glicko2.md) and [Workbench statistics](../definitions/statistics.md).

::: iohinspector.metrics
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - get_tournament_ranking
        - get_block_ratings
        - get_ranks_over_budget
        - glicko2
        - elo

## Deep Statistical Comparison

The four steps of DSC, computed locally. Definitions: [Deep Statistical Comparison](../definitions/dsc.md). The results are the classes under [DSC results](#dsc-results).

::: iohinspector.metrics
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - get_dsc_sample
        - get_dsc_ranking
        - get_dsc_omnibus
        - get_dsc_posthoc

### DSC results

The classes `get_dsc_ranking`, `get_dsc_omnibus` and `get_dsc_posthoc` return, in
`iohinspector.metrics.dsc`.

::: iohinspector.metrics.dsc.DscRanking
    options:
      heading_level: 4

::: iohinspector.metrics.dsc.DscOmnibus
    options:
      heading_level: 4

::: iohinspector.metrics.dsc.DscPosthoc
    options:
      heading_level: 4

## Portfolios

Shapley values of the algorithms in a portfolio. Definitions: [Portfolios](../definitions/portfolio.md).

::: iohinspector.metrics
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - get_shapley_values
        - shapley_values
        - get_portfolio_ecdf
        - envelope_value

## Cumulative difference

RVCompare's cumulative difference plot of two groups. Definitions: [Cumulative difference](../definitions/cdp.md).

::: iohinspector.metrics
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - get_cumulative_difference
        - cumulative_difference
        - CumulativeDifference

## Parameters and sensitivity

Logged parameters and positions, constraint penalties, and the sensitivity to configuration parameters. Definitions: [Parameters](../definitions/parameters.md) and [Workbench statistics](../definitions/statistics.md).

::: iohinspector.metrics
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - get_parameter_sample
        - get_parameter_summary
        - get_logged_rows
        - apply_penalty
        - get_sensitivity

## Multi-objective

Normalised objectives and robust rankings on an indicator; the indicators themselves are in [indicators](indicators.md).

::: iohinspector.metrics
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - add_normalized_objectives
        - normalize_objectives
        - get_robustrank_over_time
        - get_robustrank_changes

The data behind `plot_paretofronts_2d` and `plot_indicator_over_time` lives in
`iohinspector.metrics.multi_objective`, not in `iohinspector.metrics` itself.

::: iohinspector.metrics.multi_objective.get_pareto_front_2d
    options:
      heading_level: 3

::: iohinspector.metrics.multi_objective.get_indicator_over_time_data
    options:
      heading_level: 3

## Single runs

What one run, or a few, did.

::: iohinspector.metrics
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - get_trajectory
        - get_heatmap_single_run_data
        - get_attractor_network

## Helpers

::: iohinspector.metrics
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - group_label
        - get_sequence
        - transform_fval

## Deprecated

Kept for code written for 0.0.x and 0.2.x; each names what replaces it.

::: iohinspector.metrics
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - get_aocc
        - get_data_ecdf
        - get_tournament_ratings
