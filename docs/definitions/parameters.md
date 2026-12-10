# Parameters, positions and constraint penalties

Implemented in: [`iohinspector.metrics.get_parameter_sample`](../reference/metrics.md#iohinspector.metrics.get_parameter_sample),
[`get_parameter_summary`](../reference/metrics.md#iohinspector.metrics.get_parameter_summary), [`get_logged_rows`](../reference/metrics.md#iohinspector.metrics.get_logged_rows) and [`apply_penalty`](../reference/metrics.md#iohinspector.metrics.apply_penalty).
Sources: [IOHanalyzer], [iohinspector]; see [references](references.md).

Logged algorithm parameters and positions, read at a target or a budget, and
penalties for constraint violations, applied before any metric is computed.

## Notation

- Each logged row of run i may carry extra columns: algorithm parameters
  (for example a step size σ), positions x0…x(d−1) (stored apart in
  `positions.parquet`), and a constraint `violation` v_ij, a signed real number
  as logged (see "Constraint violations in IOHexperimenter" below). These
  columns need not be monotone.
- j*(i, t) is the row at which run i first reaches target t, the row of
  T_i(t) ([alignment](alignment.md)); j°(i, b) is the last row with
  e_ij ≤ b.

## Definitions

### Parameter value at a target or a budget

- At target t: the parameter's value on row j*(i, t), the row where the run
  first reached t. Undefined (null) when the run never reaches t.
- At budget b: the value on row j°(i, b), the most recent logged row at or
  before b (an as-of join backward in evaluations). After the run stopped
  (b > B_i) the last value is carried forward, as for V_i(b) ([AL-4](../developer/definitions/alignment.md#al-4)). Before
  the first row it is null.

Both are lookups on the raw rows; no alignment matrix is built.

### Parameter summary

At each target or budget, over the runs with a defined value: `n`, `mean`,
`median`, `sd` (denominator n − 1) and quantiles with Hyndman–Fan type 7 at the
nine IOHanalyzer probabilities, as for function values
([fixed-budget](fixed-budget.md)).

### Correlation and parallel-coordinate data

The raw logged rows of two columns (two parameters, or a parameter and the
raw f value), matched on (run, evaluation). No coefficient is computed; the
website draws the scatter. This is what IOHanalyzer provides.

### Positions

The logged positions of a run, joined to the trace on (`run_id`, `row`). They
are shown per instance and per run, unaligned.

### Constraint penalties

A penalised value g_ij = g(f_ij, v_ij) replaces f_ij **before** best-so-far,
hitting times and every metric are computed. With factor c ≥ 0, exponent
p > 0 (default 1) and the sign s = +1 when minimising and −1 when maximising (a
penalty always makes a value worse). A row is **infeasible** when the
feasibility rule says so: by default v ≠ 0 (`feasible = "zero"`), so negative
violations are supported and count as infeasible; `feasible = "nonpositive"`
(v ≤ 0 is feasible) reproduces IOHanalyzer's `y <= 0` test. The size of the
violation is |v|:

| Method | g(f, v) |
|---|---|
| ignore | f |
| relative | f + s · c · \|v\|^p if infeasible, else f |
| absolute | f + s · c if infeasible, else f |
| set to value | f if feasible, else c |

With p = 1 and v ≥ 0 this is IOHanalyzer's relative penalty on infeasible
rows. With general c and p it reproduces IOHexperimenter's own penalty
`weight · violation^exponent` (where the sign s is the user's choice of
direction, see below).

#### Constraint violations in IOHexperimenter

Read from IOHexperimenter's source at commit 1e44e067 (no logged data was
needed). This answers Q-PA-1.

- A constraint has an enforcement `Enforced` (`include/ioh/problem/constraints.hpp`
  9–18): `NOT` (nothing computed; the logged violation is always 0), `HIDDEN`
  (violation computed, y not penalised), `SOFT` (y + penalty, the penalties of
  all constraints summed), `HARD` and `OVERRIDE` (y replaced by the penalty).
  Only `HIDDEN` and `NOT` leave the logged y unpenalised.
- The penalty is `weight · pow(violation, exponent)` (line 112) and is **added**
  to y (`y + penalty()`, lines 106 and 215), whatever the optimisation
  direction. For a maximisation problem a positive weight therefore improves y;
  the sign is the user's weight.
- `BoxConstraint` (lines 283–336): the violation is the sum over coordinates of
  the squared distance outside the bounds, so v ≥ 0 and 0 means feasible.
- `FunctionalConstraint` (lines 370–397): the violation is whatever the user's
  function returns, and the point is infeasible when `abs(violation) > 0`
  (line 392). So **negative values are possible and infeasible**, and zero is
  feasible.
- `GraphConstraint` (`problem/submodular/graph_problem.hpp` 245–278) and
  `PWTConstraint` (`problem/submodular/pack_while_travel.hpp` 195–225), both
  `HARD`: the "violation" is the load (the weighted sum of the selected
  items), which is positive also for feasible points; the point is infeasible
  only when the load exceeds the limit or capacity, and the penalty is
  `weight · (limit − load [+ penalty term])^exponent`, so it can be negative.
  For these problems v = 0 does **not** mean feasible, and the logged y is
  already penalised.
- The logger's `violation` and `penalty` properties
  (`include/ioh/logger/properties.hpp` 314–377) log index 0 by default, the
  **sum** over all constraints of the set (`logger/loginfo.hpp` 91–92); index i
  logs one constraint.

Consequences: the logged y already contains the penalty unless the constraint
was `HIDDEN` or `NOT`, so the post-hoc penalties here are meant for those;
`ignore` is right for `SOFT`, `HARD` and `OVERRIDE` data. The default rule
`feasible = "zero"` is correct for box and functional constraints; load-type
violations (graph, pack-while-travel) need the user to give their threshold
(a callable `feasible`). The IOHexperimenter reader must keep the signed
violation unchanged.

Developer reference: [Parameters](../developer/definitions/parameters.md), with the
decisions [PA-1](../developer/definitions/parameters.md#pa-1) to [PA-6](../developer/definitions/parameters.md#pa-6), the comparison with IOHanalyzer and iohinspector 0.0.8, and the test
tolerance.
