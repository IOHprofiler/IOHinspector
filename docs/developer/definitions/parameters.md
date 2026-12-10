# Parameters: developer reference

This page is the developer part of [Parameters](../../definitions/parameters.md): the decisions PA-1 to PA-6,
how IOHanalyzer and iohinspector 0.0.8 handle parameters and penalties, the differences, the
questions answered in review, the implementation and the test tolerance. Where the text
below says "above", it means the definitions on that page.

Status: **decided**. Reviewed by Diederick Vermetten (2026-11-06, IOHinspector#16).

## How IOHanalyzer implements it

- **Storage.** Old `.dat` data align parameters with the RT and FV matrices
  (`align_running_time` and `align_function_value`, `R/readFiles.R`
  754–874): by target, the value on the hitting row; by budget, carried
  forward. IOHexperimenter JSON data use `dcast` instead
  (`read_IOH_v1plus`, `R/readFiles.R` 1612–1626): `by_RT` on
  `evaluations ~ runnr`, and `by_FV` on `raw_y ~ runnr`, a matrix indexed by
  the exact f value each run logged.
- **Lookup.** `get_PAR_summary.DataSet` (`R/DataSet.R` 1178–1251) and
  `get_PAR_sample.DataSet` (1253–1316) pick a row of that matrix with
  `op <- ifelse(maximization || which == 'by_RT', >=, <=)` (1205–1206,
  1282–1283). By budget this is the first row with evaluation ≥ b, the
  *next* logged row, while function values use the last row ≤ b. Summaries
  use `.mean`, `.median`, `.sd` and `C_quantile` (type 7) over non-NA values.
- **Defects on JSON data**, reproduced with IOHanalyzer's own functions on a
  two-run file with a parameter column `p` (R 4.3.3, sources from the
  reference copy):
  - the `by_FV` `dcast` has no `fun.aggregate`; when a run logs the same f
    value twice, data.table falls back to `length`, and every entry of the
    matrix becomes a count (0, 1, 2) instead of a parameter value;
  - the row index is computed on the RT-matrix row names (sorted from worst to
    best) but applied to the `by_FV` matrix (sorted ascending by f), so it
    reads the row of a different f value. In the test, targets 6 and 4.5
    returned the rows for f = 9 and f = 12;
  - even with matching rows, only runs that logged exactly that f value have a
    non-NA entry.
  Parameter-by-target views of IOHexperimenter JSON data are therefore not
  reliable in IOHanalyzer, and golden tests against them must be limited to
  old-format data and to by-budget lookups at logged evaluations.
- `generate_data.Parameters` (`R/DataSetList.R` 1577–1620): summaries on 50
  grid points from `seq_RT` or `seq_FV`, plus mean ± sd bands.
  `generate_data.Parameter_correlation` (1622–1660): raw (runtime, run) pairs
  of two columns, merged; f(x) only when the raw FV matrix was kept
  (`contains_full_FV`).
- `get_position_dsl` (`R/DataSetList.R` 1802–1854): positions from the
  `by_RT` parameter matrices x0…x(d−1) per instance, with the FV column, and
  it drops the last row when the evaluation counts are not contiguous (1824).
- **Penalties.** The Shiny settings page sets
  `IOHanalyzer.Violation_Function` (`inst/shiny-server/server/settings_page.R`
  78–87; choices in `inst/shiny-server/ui/settings.R` 68–72, default factor
  1): Ignore `x`; Penalize Relative `x + factor * y`; Set to value
  `ifelse(y <= 0, x, factor)`; Penalize Absolute `x + factor`.
  `get_FV.DataSet` and `get_RT.DataSet` (`R/DataSet.R` 1332–1373) apply it to
  the raw value matrix `FV_raw_mat` and the `violation` column, then recompute
  the running best (`cummin`/`cummax`) and the RT matrix. So the penalty is
  applied before best-so-far, as decided (PA-4). Two defects: "Penalize Absolute"
  adds the factor to **every** row, feasible or not; and penalties are always
  added, which under maximisation makes an infeasible value better.

## How iohinspector 0.0.8 implements it

No parameter, position or constraint functions. Extra logged columns are
read but not analysed; positions are used only by the single-run heat map
and trajectory helpers (`metrics/single_run.py`, `metrics/trajectory.py`),
which these definitions do not cover.

## Differences

| Item | IOHanalyzer | iohinspector 0.0.8 | Decided |
|---|---|---|---|
| Parameter at budget | next logged row (≥ b) | – | last row ≤ b, carried forward |
| Parameter at target (JSON data) | wrong rows, counts | – | value on the hitting row |
| Feasibility | `y <= 0` is feasible (`violation` column) | – | v = 0 (IOHexperimenter's rule); `nonpositive` option |
| Penalty "absolute" | added to every row | – | only on infeasible rows |
| Penalty under maximisation | added (improves value) | – | subtracted |
| Penalty then best-so-far | yes | – | yes |

## Decisions

- **PA-1.**{ #pa-1 } Parameter at target = value on the first row that reaches the
  target; at budget = value on the last row at or before the budget, carried
  forward after the run stops; null otherwise.
- **PA-2.**{ #pa-2 } Parameter summaries use type 7 quantiles over defined values.
- **PA-3.**{ #pa-3 } Correlation views return raw matched rows, no coefficient.
- **PA-4.**{ #pa-4 } Penalties are applied to raw values before best-so-far, with the
  four methods above; "absolute" penalises only infeasible rows and every
  penalty makes the value worse under both directions. A row is infeasible when
  v ≠ 0 by default, so negative violations are supported (`feasible` selects
  other rules); the penalty size uses |v|. Decided in review (Diederick Vermetten, 2026-11-06).
- **PA-5.**{ #pa-5 } IOHanalyzer's JSON parameter-by-target lookup is not ported; the
  golden tests name PA-1.
- **PA-6.**{ #pa-6 } The signed violation is stored and passed through as logged,
  including negative values. Its meaning follows IOHexperimenter's constraint
  types, as documented above: 0 is feasible for box and functional constraints,
  and the load-type violations of the graph and pack-while-travel problems need
  a user-given threshold. Logged y values of `SOFT`, `HARD` and `OVERRIDE`
  constraints already contain the penalty. Decided in review (Diederick Vermetten, 2026-11-06).

## Questions answered in review

- Q-PA-1 (values a constraint violation can take): IOHexperimenter's sources
  were checked, see "Constraint violations in IOHexperimenter". Negative
  values are possible (functional constraints) and are supported. See PA-4 and
  PA-6.

Defaults chosen where the review left a detail open: the default feasibility
rule v ≠ 0 and the size |v|^p (with p = 1), which keep "a penalty never
improves a value" while supporting negative violations; the review asked only
that negative values be supported. Load-type violations keep this default and
need a user-given threshold (PA-6).

## Implementation

`iohinspector.metrics`, in `metrics/parameters.py`. Every function takes all
logged rows (`DataManager.load(monotonic=False)`), not a best-so-far load.

- `get_parameter_sample(data, parameters, x_values, by, target=False)`: PA-1,
  one row per run and budget, or per run and target with `target=True`. Both
  are `align_data` lookups on the logged rows. By budget the as-of join takes
  the last row at or before b (on equal evaluations, the last in source order).
  By target `align_data` keeps each run's first row of every best-so-far
  value, so the join finds the first row that reaches t. A run that never
  reaches t gets null. The runtime and value samples
  ([distributions](../../definitions/distributions.md)) are the same lookups of the evaluations
  at targets and of the best-so-far value at budgets.
- `get_parameter_summary(...)`: PA-2, per group of `by`, budget or target and
  `parameter`: `n_runs`, `n_defined`, `mean`, `median`, `sd`, `q2` … `q98`.
- `get_logged_rows(data, columns, by)`: PA-3 and positions. It returns the rows
  where every named column has a value, unaligned. The default columns are the
  positions `x0` … (`positions.parquet`, joined by `load`).
- `apply_penalty(data, method, *, factor, exponent, feasible, maximization)`: PA-4
  and PA-6. It replaces f by g(f, v). `method` is `ignore`, `relative`,
  `absolute` or `value`. `feasible` is `"zero"` (default), `"nonpositive"` or a
  function of the violation expression, for load-type thresholds. Metrics then
  compute best-so-far values from the penalised rows.

Golden tests (`tests/test_metrics/test_parameters.py`) match IOHanalyzer
exactly where the definitions agree:

- samples and summaries by budget and by target on the legacy `extdata`
  fixture;
- summaries by budget on `ioh040_cons`, which logs every evaluation;
- samples by budget on the JSON fixtures, where the run logged b. Elsewhere
  IOHanalyzer's value is the run's next logged row, the documented difference;
- positions (less IOHanalyzer's dropped last row), correlation rows, and the
  penalised best-so-far values.

## Test tolerance

Looked-up values are stored values and must match exactly. Summaries must
agree to a relative error of 1e-12.
