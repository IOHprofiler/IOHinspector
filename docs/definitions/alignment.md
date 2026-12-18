# Alignment: hit rule, best-so-far, runtime and value samples

Implemented in: [`iohinspector.align`](../reference/align.md#iohinspector.align).
Sources: [IOHanalyzer], [cocopp], [iohinspector]; see [references](references.md).

Every other page builds on two functions defined here: the first hitting time
T_i(t) of a target (fixed-target view) and the best-so-far value V_i(b) at a
budget (fixed-budget view) [Doerr2018, Wang2022].

## Notation

- Run i has logged rows j = 1..m_i with evaluation counts e_ij
  (non-decreasing) and objective values f_ij, in source order. Storage format
  v1 keeps every logged row ([dataset format](../guide/format.md)), so these
  are the raw values, not a best-so-far trace.
- B_i is the number of evaluations run i used (run metadata; see
  [runtime](runtime.md)).
- "Better" means smaller when minimising and larger when maximising. The
  direction comes from the run set's `maximization` flag: the metrics read the
  `maximization` column of the runs when they are not told, and an explicit
  `maximization=` overrides it. Below, ≤ and min are
  written for minimisation; under maximisation read ≥ and max.

## Definitions

### Best-so-far

    V_i(e) = min { f_ij : e_ij ≤ e }    for e ≥ e_i1;   undefined for e < e_i1

It is computed during analysis from all logged rows, never at load time. If
several rows share an evaluation count, all of them count (their best wins),
as IOHanalyzer's `dcast(..., fun.aggregate = min/max)` does
(`R/readFiles.R:1565`).

### Hit rule

A run **reaches** target t at row j when f_ij ≤ t (minimisation) or
f_ij ≥ t (maximisation). The comparison is **inclusive** and exact on the
stored float64 values.

### First hitting time (fixed-target alignment)

    T_i(t) = min { e_ij : f_ij ≤ t },   or ∞ if no row reaches t

Equivalently T_i(t) = min { e : V_i(e) ≤ t }. Ties resolve to the **first** row
that reaches t: later rows with the same value never change T. T_i is
non-increasing in the difficulty of t: a harder target is reached no earlier
than an easier one.

### Value at a budget (fixed-budget alignment)

    V_i(b) = best-so-far at evaluation min(b, B_i)

- **b ≥ e_i1 and b ≤ B_i**: the best value among rows with e_ij ≤ b.
- **b > B_i** (the run stopped before b): the run's final best value is
  **carried forward**. The fixed-budget summary reports how many runs had
  B_i ≥ b (see [fixed-budget](fixed-budget.md)).
- **b < e_i1** (before the first logged row): **undefined** (null). It is not
  replaced by +∞, −∞ or any value of the run. In IOHexperimenter data
  e_i1 = 1, so this only arises for b < 1 or for formats that start logging
  later.
- **Stopped runs are flagged.** Every fixed-budget aligned row carries a
  flag `stopped` = (b > B_i), with B_i the run's `evals_used` from the run
  metadata, not the last logged evaluation: IOHexperimenter always logs the
  final evaluation, other sources may not. No rows are added; the aligned
  table keeps one row per run and budget. A run that stopped (B_i < b) and a
  run that is still running but has not improved since some evaluation
  (B_i ≥ b) are then distinguishable, which the fixed-budget restart option
  needs ([fixed-budget](fixed-budget.md), [FB-6](../developer/definitions/fixed-budget.md#fb-6)). Fixed-target alignment needs
  no flag.
- **The last logged row is kept.** A best-so-far load keeps each run's last
  logged row even when it does not improve, and marks it `is_final` (true
  only on that row).

### Runtime and value samples

The runtime sample of a run set at target t is the table of T_i(t), one row
per run, with ∞ where the run never reached t, as T_i(t) above and the runtime
summary ([runtime](runtime.md), [RT-5](../developer/definitions/runtime.md#rt-5)) count it (maintainers, 2026-11-12). The value sample at budget b
is the table of V_i(b), one row per run. Both are tidy tables with the run
identifiers (`run_id`, instance) and are what the website offers for download.

### Targets relative to the optimum

The hit rule applies to the stored objective value. For COCO data, cocopp and
IOHanalyzer compare targets with the precision Δf = f − f_opt
(`cocopp/dataformatsettings.py` 44–46; IOHanalyzer reads COCO's
"best noise-free fitness − Fopt" column). For COCO data, targets therefore
apply to Δf; how Δf is stored or derived is decided by the COCO reader
([COCO reader](../guide/readers-coco.md)).

Developer reference: [Alignment](../developer/definitions/alignment.md), with the decisions
[AL-1](../developer/definitions/alignment.md#al-1) to [AL-9](../developer/definitions/alignment.md#al-9), the comparison with IOHanalyzer, cocopp and iohinspector 0.0.8, and the test
tolerance.
