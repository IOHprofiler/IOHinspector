# Migrating

## From IOHanalyzer (R)

The [IOHanalyzer](https://github.com/IOHprofiler/IOHanalyzer) R package and its Shiny app are the
reference for iohinspector; the new website runs on iohinspector. Numbers agree with IOHanalyzer's where
its definition is followed, and each [definition](definitions/index.md) names the places where it is not
(and why), with a test for the difference.

| IOHanalyzer | iohinspector |
|---|---|
| `DataSetList(path)`: a list of `DataSet`s | `DataManager.add_folder(path)`, then `select(...)` and `load(...)`: one polars DataFrame of rows |
| `get_RT_summary(dsl, ftarget)`, `get_RT_overview` | `metrics.aggregate_running_time(runs, targets=...)`, `metrics.get_overview` |
| `get_FV_summary(dsl, runtime)`, `get_FV_overview` | `metrics.aggregate_convergence(runs, budgets=...)`, `metrics.get_overview` |
| `get_RT_sample`, `get_FV_sample`, `get_PAR_summary`, `get_PAR_sample` | `metrics.get_runtime_sample`, `get_value_sample`, `get_parameter_summary`, `get_parameter_sample` |
| `get_default_ECDF_targets`, `seq_FV`, `seq_RT`, `get_target_dt` | `targets.get_ecdf_targets`, `seq_fv`, `seq_rt`, `get_target_dt` |
| the ECDF and AUC tabs | `metrics.get_ecdf`, `get_ecdf_auc`; `stopped="carry_forward"` for IOHanalyzer's ECDF without restarts |
| the AOCC | `metrics.get_ecdf_auc(continuous=True)`; per run: `get_aocc_sample` |
| EAF and EAF differences | `metrics.get_eaf`, `get_eaf_difference`, `get_eaf_margin` |
| KS-test heat map and win fractions | `metrics.get_ks_tests`, `get_win_fractions` |
| Glicko-2 ranking | `metrics.get_tournament_ranking` (`tau` 0.5 by default; IOHanalyzer uses 1.2) |
| DSC (via DSCTool's web service) | `metrics.get_dsc_sample`, `get_dsc_ranking`, `get_dsc_omnibus`, `get_dsc_posthoc`: computed locally |
| Shapley values of portfolios | `metrics.get_shapley_values` |

What differs on purpose:

* **Restarts.** The ECDFs continue a run that stopped before the largest budget by simulated restarts, as
  COCO does ([deep dive](deep-dives/simulated-restarts.md)); IOHanalyzer carries its last value forward.
  Use `stopped="carry_forward"` to get its numbers.
* **Pairs.** Targets are per (function, dimension) pair and each pair weighs equally; by default only
  the pairs every group has are used.
* **Seeds.** Everything random takes a seed and gives the same result in every process.
* **Data.** Results are polars DataFrames (`.to_pandas()` for pandas). Runs are identified by a stable
  `run_id`.

New in iohinspector, with no IOHanalyzer counterpart: the [statistics and rankings](guide/statistics.md)
of the Workbench, the analysis view of the [new IOHanalyzer website](https://coaxium.liacs.nl) (ranks
over budget, block rankings, sensitivity), the
ECDF band, the ERT over pairs, relative targets, the [publication figures](guide/figures.md) and the
[converter](getting-started/converting-data.md).

## From iohinspector 0.0.x

Version 0.1.0 introduced the data model, and the names that changed fail at once with a message that says
what replaces them. The main changes, in full in the [changelog](changelog.md):

* `free_vars=`, `free_variables=` and `alg_vars=` are `by=`, a list of columns.
* `return_as_pandas` is gone; results are polars DataFrames. Call `.to_pandas()`.
* Runs are identified by `run_id`, a stable hash; `data_id` is gone. `select(data_ids=...)` is
  `select(run_ids=...)`, and `select(experiment_attributes=...)` is `select(key=[value])`.
* `add_json` and `add_coco_info` are `add_folder`, which takes a file, a folder or an archive in any
  format. `iohinspector.data` and its `Dataset`, `Run`, ... classes are gone; use `DataManager`.
* `get_data_ecdf`, `get_aocc` and `get_tournament_ratings` are deprecated: use `get_ecdf`,
  `get_ecdf_auc` and `get_tournament_ranking`.
* The ECDFs restart stopped runs by default since 0.3.0; `stopped="carry_forward"` gives the older values.
