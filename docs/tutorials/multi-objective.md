# Multi-objective data

Hypervolume and IGD+ over time, an ECDF of the hypervolume over two problems, attainment functions of all points and of the final populations, their difference, and robust rankings, on pymoo runs. This page is the notebook [`examples/MO_Examples.ipynb`](https://github.com/IOHprofiler/IOHinspector/blob/main/examples/MO_Examples.ipynb) with the outputs stored in it, written by `scripts/build_tutorials.py`; the tests run every cell.

## The data

This tutorial analyses runs of two multi-objective algorithms from [pymoo](https://pymoo.org), NSGA-II (`NSGA2`) and SMS-EMOA, on two bi-objective problems with 30 variables, ZDT1 and ZDT2: 5 runs of each algorithm on each problem, with a population of 10 and a budget of 2000 evaluations. After each run, the algorithm's result, the nondominated points of its final population, was evaluated once more, so the evaluations after 2000 are the run's final output.

The runs were logged in the IOHexperimenter format, which iohinspector reads, by a small wrapper around pymoo's problems, [`scripts/pymoo_wrapper.py`](https://github.com/IOHprofiler/IOHinspector/blob/main/scripts/pymoo_wrapper.py). The first objective is the column `raw_y`, and the second is a logged column, `F2`.

The data is not part of the installed package. It is in the folder [`examples/MO_Data`](https://github.com/IOHprofiler/IOHinspector/tree/main/examples/MO_Data) of the repository, next to this notebook. To run the notebook, clone the repository, install it and open the notebook:

```bash
git clone --depth 1 https://github.com/IOHprofiler/IOHinspector
cd IOHinspector
pip install . jupyter
jupyter lab examples/MO_Examples.ipynb
```

## Step 1: Loading the data

As in the [single-objective tutorial](https://iohinspector.readthedocs.io/en/latest/tutorials/single-objective/), a `DataManager` reads the data, lists the runs in its `overview`, selects runs on their metadata and loads their performance data.

```python
import polars as pl

import iohinspector

manager = iohinspector.DataManager()
manager.add_folder("MO_Data")  # any format: a folder, a file or an archive
manager.overview
```

```text
shape: (20, 20)
┌────────────┬───────────┬───────────┬───────────┬───┬───────────┬───────────┬───────────┬─────────┐
│ run_id     ┆ algorithm ┆ algorithm ┆ suite     ┆ … ┆ source_ro ┆ best_eval ┆ best_x    ┆ popsize │
│ ---        ┆ _name     ┆ _info     ┆ ---       ┆   ┆ ws_sha256 ┆ s         ┆ ---       ┆ ---     │
│ i64        ┆ ---       ┆ ---       ┆ str       ┆   ┆ ---       ┆ ---       ┆ str       ┆ str     │
│            ┆ str       ┆ str       ┆           ┆   ┆ str       ┆ i64       ┆           ┆         │
╞════════════╪═══════════╪═══════════╪═══════════╪═══╪═══════════╪═══════════╪═══════════╪═════════╡
│ 1403937597 ┆ NSGA2     ┆ 10        ┆ unknown_s ┆ … ┆ 26e5fcbbc ┆ 2010      ┆ [0.128061 ┆ 10      │
│ 381600811  ┆           ┆           ┆ uite      ┆   ┆ 1f28cc237 ┆           ┆ 777221707 ┆         │
│            ┆           ┆           ┆           ┆   ┆ 9f46e3e2d ┆           ┆ 5, 0.0269 ┆         │
│            ┆           ┆           ┆           ┆   ┆ 142…      ┆           ┆ 614…      ┆         │
│ 5183724732 ┆ NSGA2     ┆ 10        ┆ unknown_s ┆ … ┆ 466a7b6bf ┆ 2010      ┆ [0.952323 ┆ 10      │
│ 213235562  ┆           ┆           ┆ uite      ┆   ┆ 0bf89ca6b ┆           ┆ 141352498 ┆         │
│            ┆           ┆           ┆           ┆   ┆ 4704742a7 ┆           ┆ 2, 0.0166 ┆         │
│            ┆           ┆           ┆           ┆   ┆ e3e…      ┆           ┆ 865…      ┆         │
│ 4392107816 ┆ NSGA2     ┆ 10        ┆ unknown_s ┆ … ┆ ca54911d0 ┆ 2010      ┆ [0.475123 ┆ 10      │
│ 645632465  ┆           ┆           ┆ uite      ┆   ┆ 9e7bea430 ┆           ┆ 830547608 ┆         │
│            ┆           ┆           ┆           ┆   ┆ 087f47bf9 ┆           ┆ 87,       ┆         │
│            ┆           ┆           ┆           ┆   ┆ d85…      ┆           ┆ 0.036754… ┆         │
│ 5047045137 ┆ NSGA2     ┆ 10        ┆ unknown_s ┆ … ┆ e2f84a6c8 ┆ 2010      ┆ [0.401659 ┆ 10      │
│ 04407033   ┆           ┆           ┆ uite      ┆   ┆ cace8647e ┆           ┆ 602569393 ┆         │
│            ┆           ┆           ┆           ┆   ┆ 9dee2ea47 ┆           ┆ 8, 0.0093 ┆         │
│            ┆           ┆           ┆           ┆   ┆ 8b9…      ┆           ┆ 648…      ┆         │
│ 1571152123 ┆ NSGA2     ┆ 10        ┆ unknown_s ┆ … ┆ d0481ef82 ┆ 2010      ┆ [0.889550 ┆ 10      │
│ 200116442  ┆           ┆           ┆ uite      ┆   ┆ 8f82e22e2 ┆           ┆ 489602355 ┆         │
│            ┆           ┆           ┆           ┆   ┆ 140a0577a ┆           ┆ 2, 0.0019 ┆         │
│            ┆           ┆           ┆           ┆   ┆ f0c…      ┆           ┆ 132…      ┆         │
│ …          ┆ …         ┆ …         ┆ …         ┆ … ┆ …         ┆ …         ┆ …         ┆ …       │
│ 2860641214 ┆ SMS-EMOA  ┆ 10        ┆ unknown_s ┆ … ┆ f8cca6d53 ┆ 2010      ┆ [0.880968 ┆ 10      │
│ 614091355  ┆           ┆           ┆ uite      ┆   ┆ 824a80af1 ┆           ┆ 080825543 ┆         │
│            ┆           ┆           ┆           ┆   ┆ 5ed091085 ┆           ┆ 6, 0.0215 ┆         │
│            ┆           ┆           ┆           ┆   ┆ 3d5…      ┆           ┆ 812…      ┆         │
│ 6177933973 ┆ SMS-EMOA  ┆ 10        ┆ unknown_s ┆ … ┆ 57a602bce ┆ 2002      ┆ [1.565273 ┆ 10      │
│ 002797816  ┆           ┆           ┆ uite      ┆   ┆ dabd748e9 ┆           ┆ 728517005 ┆         │
│            ┆           ┆           ┆           ┆   ┆ 23b7949b8 ┆           ┆ 3e-14,    ┆         │
│            ┆           ┆           ┆           ┆   ┆ 9e6…      ┆           ┆ 0.002…    ┆         │
│ 4146090047 ┆ SMS-EMOA  ┆ 10        ┆ unknown_s ┆ … ┆ cb9dce44a ┆ 2005      ┆ [1.056074 ┆ 10      │
│ 517142394  ┆           ┆           ┆ uite      ┆   ┆ 17c1ff01a ┆           ┆ 678891512 ┆         │
│            ┆           ┆           ┆           ┆   ┆ ed84116fb ┆           ┆ 2e-12,    ┆         │
│            ┆           ┆           ┆           ┆   ┆ f63…      ┆           ┆ 0.004…    ┆         │
│ 3783921021 ┆ SMS-EMOA  ┆ 10        ┆ unknown_s ┆ … ┆ f9d742972 ┆ 2010      ┆ [0.954083 ┆ 10      │
│ 148105440  ┆           ┆           ┆ uite      ┆   ┆ 397c36b59 ┆           ┆ 817463679 ┆         │
│            ┆           ┆           ┆           ┆   ┆ 61a81210a ┆           ┆ 7, 0.4038 ┆         │
│            ┆           ┆           ┆           ┆   ┆ fc1…      ┆           ┆ 618…      ┆         │
│ 8978990666 ┆ SMS-EMOA  ┆ 10        ┆ unknown_s ┆ … ┆ 4c8ea6521 ┆ 2004      ┆ [5.017006 ┆ 10      │
│ 94228078   ┆           ┆           ┆ uite      ┆   ┆ 1aaca6010 ┆           ┆ 05380127e ┆         │
│            ┆           ┆           ┆           ┆   ┆ b11142be6 ┆           ┆ -16,      ┆         │
│            ┆           ┆           ┆           ┆   ┆ 542…      ┆           ┆ 0.02176…  ┆         │
└────────────┴───────────┴───────────┴───────────┴───┴───────────┴───────────┴───────────┴─────────┘
```

```python
manager.algorithms, manager.functions
```

```text
(('NSGA2', 'SMS-EMOA'), (0, 1))
```

### Selecting runs

`select` keeps the runs with the values you give, such as `function_ids=[0]` for ZDT1 or `algorithms=["NSGA2"]`, and `select(run_ids=...)` takes any set of run ids from the overview. In this data, `source_run_index` counts the runs of each data file from 0, so this selects the third run of each algorithm on ZDT1:

```python
ids = manager.overview.filter(
    (pl.col("function_name") == "pymoo_ZDT1") & (pl.col("source_run_index") == 2)
)["run_id"]
manager.select(run_ids=ids).overview
```

```text
shape: (2, 20)
┌────────────┬───────────┬───────────┬───────────┬───┬───────────┬───────────┬───────────┬─────────┐
│ run_id     ┆ algorithm ┆ algorithm ┆ suite     ┆ … ┆ source_ro ┆ best_eval ┆ best_x    ┆ popsize │
│ ---        ┆ _name     ┆ _info     ┆ ---       ┆   ┆ ws_sha256 ┆ s         ┆ ---       ┆ ---     │
│ i64        ┆ ---       ┆ ---       ┆ str       ┆   ┆ ---       ┆ ---       ┆ str       ┆ str     │
│            ┆ str       ┆ str       ┆           ┆   ┆ str       ┆ i64       ┆           ┆         │
╞════════════╪═══════════╪═══════════╪═══════════╪═══╪═══════════╪═══════════╪═══════════╪═════════╡
│ 4392107816 ┆ NSGA2     ┆ 10        ┆ unknown_s ┆ … ┆ ca54911d0 ┆ 2010      ┆ [0.475123 ┆ 10      │
│ 645632465  ┆           ┆           ┆ uite      ┆   ┆ 9e7bea430 ┆           ┆ 830547608 ┆         │
│            ┆           ┆           ┆           ┆   ┆ 087f47bf9 ┆           ┆ 87,       ┆         │
│            ┆           ┆           ┆           ┆   ┆ d85…      ┆           ┆ 0.036754… ┆         │
│ 3322285811 ┆ SMS-EMOA  ┆ 10        ┆ unknown_s ┆ … ┆ cdeebc126 ┆ 2010      ┆ [0.966331 ┆ 10      │
│ 769658911  ┆           ┆           ┆ uite      ┆   ┆ 64786fd30 ┆           ┆ 972046823 ┆         │
│            ┆           ┆           ┆           ┆   ┆ 49ab8603a ┆           ┆ , 0.02508 ┆         │
│            ┆           ┆           ┆           ┆   ┆ 057…      ┆           ┆ 127…      ┆         │
└────────────┴───────────┴───────────┴───────────┴───┴───────────┴───────────┴───────────┴─────────┘
```

### Loading performance data

Load multi-objective data with `monotonic=False`, which keeps every evaluated point. `monotonic=True` is for one objective: it keeps only the rows where the best-so-far value of `raw_y` improved, which here would drop most of the points. `include_meta_data=True` puts the overview's columns, such as the algorithm name, in front of every row.

```python
df = manager.load(monotonic=False, include_meta_data=True)
df
```

```text
shape: (40_160, 23)
┌────────────┬────────────┬────────────┬───────────┬───┬─────────┬───────────┬──────────┬──────────┐
│ run_id     ┆ algorithm_ ┆ algorithm_ ┆ suite     ┆ … ┆ popsize ┆ evaluatio ┆ raw_y    ┆ F2       │
│ ---        ┆ name       ┆ info       ┆ ---       ┆   ┆ ---     ┆ ns        ┆ ---      ┆ ---      │
│ i64        ┆ ---        ┆ ---        ┆ str       ┆   ┆ str     ┆ ---       ┆ f64      ┆ f64      │
│            ┆ str        ┆ str        ┆           ┆   ┆         ┆ u64       ┆          ┆          │
╞════════════╪════════════╪════════════╪═══════════╪═══╪═════════╪═══════════╪══════════╪══════════╡
│ 1403937597 ┆ NSGA2      ┆ 10         ┆ unknown_s ┆ … ┆ 10      ┆ 1         ┆ 0.548814 ┆ 4.389527 │
│ 381600811  ┆            ┆            ┆ uite      ┆   ┆         ┆           ┆          ┆          │
│ 1403937597 ┆ NSGA2      ┆ 10         ┆ unknown_s ┆ … ┆ 10      ┆ 2         ┆ 0.264556 ┆ 3.959206 │
│ 381600811  ┆            ┆            ┆ uite      ┆   ┆         ┆           ┆          ┆          │
│ 1403937597 ┆ NSGA2      ┆ 10         ┆ unknown_s ┆ … ┆ 10      ┆ 3         ┆ 0.15897  ┆ 3.967164 │
│ 381600811  ┆            ┆            ┆ uite      ┆   ┆         ┆           ┆          ┆          │
│ 1403937597 ┆ NSGA2      ┆ 10         ┆ unknown_s ┆ … ┆ 10      ┆ 4         ┆ 0.318569 ┆ 4.525503 │
│ 381600811  ┆            ┆            ┆ uite      ┆   ┆         ┆           ┆          ┆          │
│ 1403937597 ┆ NSGA2      ┆ 10         ┆ unknown_s ┆ … ┆ 10      ┆ 5         ┆ 0.725254 ┆ 3.934166 │
│ 381600811  ┆            ┆            ┆ uite      ┆   ┆         ┆           ┆          ┆          │
│ …          ┆ …          ┆ …          ┆ …         ┆ … ┆ …       ┆ …         ┆ …        ┆ …        │
│ 8978990666 ┆ SMS-EMOA   ┆ 10         ┆ unknown_s ┆ … ┆ 10      ┆ 2000      ┆ 0.0      ┆ 1.937024 │
│ 94228078   ┆            ┆            ┆ uite      ┆   ┆         ┆           ┆          ┆          │
│ 8978990666 ┆ SMS-EMOA   ┆ 10         ┆ unknown_s ┆ … ┆ 10      ┆ 2001      ┆ 0.0      ┆ 1.965757 │
│ 94228078   ┆            ┆            ┆ uite      ┆   ┆         ┆           ┆          ┆          │
│ 8978990666 ┆ SMS-EMOA   ┆ 10         ┆ unknown_s ┆ … ┆ 10      ┆ 2002      ┆ 0.0      ┆ 1.938771 │
│ 94228078   ┆            ┆            ┆ uite      ┆   ┆         ┆           ┆          ┆          │
│ 8978990666 ┆ SMS-EMOA   ┆ 10         ┆ unknown_s ┆ … ┆ 10      ┆ 2003      ┆ 0.0      ┆ 1.919778 │
│ 94228078   ┆            ┆            ┆ uite      ┆   ┆         ┆           ┆          ┆          │
│ 8978990666 ┆ SMS-EMOA   ┆ 10         ┆ unknown_s ┆ … ┆ 10      ┆ 2004      ┆ 0.0      ┆ 1.945738 │
│ 94228078   ┆            ┆            ┆ uite      ┆   ┆         ┆           ┆          ┆          │
└────────────┴────────────┴────────────┴───────────┴───┴─────────┴───────────┴──────────┴──────────┘
```

## Step 2: Indicators over time

A run of a multi-objective algorithm is judged by the set of points it has found so far, through a quality indicator such as the hypervolume. Indicators need the objectives on a common scale: `add_normalized_objectives` from `iohinspector.metrics` adds the columns `obj1`, `obj2`, ..., each objective scaled to [0, 1] between its smallest and its largest value in the data it is given. Scale each problem on its own:

```python
def normalised(function_id):
    "The runs on one problem, with its objectives scaled to [0, 1] as obj1 and obj2"
    runs = df.filter(pl.col("function_id") == function_id)
    return iohinspector.metrics.add_normalized_objectives(
        runs, obj_vars=["raw_y", "F2"]
    )


zdt1, zdt2 = normalised(0), normalised(1)
```

### Hypervolume

The hypervolume of a set of points is the size of the region that they dominate, up to a reference point: here 1.1 in each scaled objective, so it lies between 0 and 1.21. Computing it at every evaluation is slow, so compute it at a few budgets only: `get_sequence` makes 10 budgets, log-spaced from 10 to 2000, and `add_indicator` adds the indicator, a `HyperVolume`, to every run at those budgets. The result is a polars DataFrame, drawn here with seaborn:

```python
import matplotlib.pyplot as plt
import seaborn as sbs

budgets = iohinspector.metrics.get_sequence(
    10, 2000, 10, cast_to_int=True, scale_log=True
)
hypervolume = iohinspector.indicators.HyperVolume(reference_point=[1.1, 1.1])
zdt1_hv = iohinspector.indicators.add_indicator(
    zdt1, hypervolume, obj_vars=["obj1", "obj2"], evals=budgets
)

plt.figure(figsize=(6.4, 4), layout="constrained")
sbs.lineplot(
    zdt1_hv.to_pandas(),
    x="evaluations",
    y="HyperVolume",
    hue="algorithm_name",
    style="algorithm_name",
    markers=True,
)
plt.xscale("log")
plt.xlabel("Function evaluations")
plt.ylabel("Hypervolume")
plt.title("Hypervolume on ZDT1");
```

![Hypervolume on ZDT1 of NSGA2 (solid line, round markers) and SMS-EMOA (dashed line, crosses) at 10 budgets from 10 to 2000 evaluations, on a log scale: the mean over the runs with a shaded band. Both rise from about 0.48 to about 1.1 and their bands overlap; SMS-EMOA ends slightly higher.](../assets/tutorials/multi-objective-12.png)

`plot_indicator_over_time` computes and draws the same in one call, and returns the axes and the data it drew. Here on ZDT2, at 50 budgets:

```python
ax, zdt2_hv = iohinspector.plots.plot_indicator_over_time(
    zdt2,
    ["obj1", "obj2"],
    hypervolume,
    eval_min=10,
    eval_max=2000,
    eval_steps=50,
    plot_args={"title": "Hypervolume on ZDT2"},
)
```

![Hypervolume on ZDT2 of NSGA2 (blue, solid) and SMS-EMOA (vermillion, dashed) at 50 budgets from 10 to 2000 evaluations, on a log scale: the mean over the runs with a light band for its 95% confidence interval, each line named at its right end. Both rise from about 0.36 to about 1.03, and their bands overlap throughout.](../assets/tutorials/multi-objective-14.png)

### IGD+

IGD+ measures how far the points found are from a reference set, an approximation of the Pareto front; smaller is better. pymoo knows the fronts of its problems, but for other problems the reference set has to come from the data: `get_reference_set` takes the nondominated points of all the runs, and keeps a random subset of at most 1000 of them, because IGD+ is slow on a large reference set.

```python
reference_set = iohinspector.indicators.get_reference_set(zdt2, ["obj1", "obj2"], 1000)
igd_plus = iohinspector.indicators.IGDPlus(reference_set=reference_set)

ax, zdt2_igd = iohinspector.plots.plot_indicator_over_time(
    zdt2,
    ["obj1", "obj2"],
    igd_plus,
    eval_min=10,
    eval_max=2000,
    eval_steps=50,
    plot_args={"title": "IGD+ on ZDT2"},
)
```

![IGD+ on ZDT2 of NSGA2 (blue, solid) and SMS-EMOA (vermillion, dashed) at 50 budgets from 10 to 2000 evaluations, on a log scale: the mean over the runs with a light band for its 95% confidence interval, each line named at its right end. Both fall from about 0.65 to about 0.1, and their bands overlap throughout.](../assets/tutorials/multi-objective-16.png)

## Step 3: An ECDF over both problems

The ECDF of single-objective benchmarking aggregates over problems, and it can do so for an indicator that is on one scale on every problem. With each problem's objectives scaled to [0, 1] and the reference point at 1.1, the hypervolume lies between 0 and 1.21 on both problems. Take it as a value to maximise, with targets spread evenly over [0, 1.21]: the fraction of the targets that a run has reached within a budget is then its hypervolume divided by 1.21, and the ECDF, averaged over the runs and the two problems, is the mean of that fraction. `plot_ecdf` draws it with `maximization=True`, the bounds `f_min=0` and `f_max=1.21`, and `scale_f_log=False` for an even spread:

```python
budgets = iohinspector.metrics.get_sequence(
    10, 2000, 50, cast_to_int=True, scale_log=True
)
both_hv = iohinspector.indicators.add_indicator(
    pl.concat([zdt1, zdt2]), hypervolume, obj_vars=["obj1", "obj2"], evals=budgets
)

ax, hv_ecdf = iohinspector.plots.plot_ecdf(
    both_hv,
    fval_var="HyperVolume",
    maximization=True,
    f_min=0,
    f_max=1.21,
    scale_f_log=False,
    eval_values=budgets,
    plot_args={"title": "ECDF of the hypervolume on ZDT1 and ZDT2"},
)
```

![ECDF of the hypervolume over ZDT1 and ZDT2: the fraction of targets reached, the mean hypervolume divided by 1.21, from 0 to 1, of NSGA2 (blue, solid) and SMS-EMOA (vermillion, dashed) against the evaluations from 10 to 2000, on a log scale. The two lines almost coincide, rising from about 0.35 to about 0.86.](../assets/tutorials/multi-objective-18.png)

## Step 4: The empirical attainment function

The empirical attainment function (EAF) of a set of runs gives, for each point of the objective space, the fraction of the runs that attained it, that is, found a point that dominates it. `plot_eaf_pareto` draws it from all the points that the runs evaluated; here NSGA2 on ZDT1:

```python
ax, nsga2_eaf = iohinspector.plots.plot_eaf_pareto(
    zdt1.filter(pl.col("algorithm_name") == "NSGA2"),
    "obj1",
    "obj2",
    plot_args={"title": "EAF of NSGA2 on ZDT1, all evaluated points"},
)
```

![Heat map of the EAF of NSGA2 on ZDT1 from all evaluated points: objective 1 from 0 to 1 on the x axis, objective 2 from about 0.04 to 0.3 on the y axis, and the colour the fraction of the five runs that attained each region, in steps of 0.2 from light to dark blue, white for none. The region that every run attained lies above a stepped band that falls from objective 2 near 0.3 at objective 1 = 0 to near 0.06 at objective 1 = 1; below the band no run attained anything.](../assets/tutorials/multi-objective-20.png)

### The final populations

The rows after evaluation 2000 are each run's result, so a filter on `evaluations` gives the EAF of what the algorithm returned:

```python
final = zdt1.filter(pl.col("evaluations") > 2000)

ax, nsga2_final_eaf = iohinspector.plots.plot_eaf_pareto(
    final.filter(pl.col("algorithm_name") == "NSGA2"),
    "obj1",
    "obj2",
    plot_args={"title": "EAF of NSGA2 on ZDT1, final populations"},
)
```

![Heat map of the EAF of NSGA2 on ZDT1 from the final populations only, on the same axes and scale: the same stepped band, with fewer and coarser steps, as each run returned 10 points.](../assets/tutorials/multi-objective-22.png)

### Differences between the algorithms

`plot_eaf_diffs` shows where the EAFs of two sets of runs differ. The colour of a region is the number of runs of the first set (NSGA2) that attained it, less the number of runs of the second (SMS-EMOA): positive (blue) where NSGA2 attains it more often, negative (vermillion) where SMS-EMOA does, and white where both attain it equally often. The objectives of both were scaled together, in `zdt1`, so their points compare. Here on the final populations:

```python
ax, final_differences = iohinspector.plots.plot_eaf_diffs(
    final.filter(pl.col("algorithm_name") == "NSGA2"),
    final.filter(pl.col("algorithm_name") == "SMS-EMOA"),
    "obj1",
    "obj2",
    plot_args={"title": "EAF of NSGA2 less EAF of SMS-EMOA on ZDT1, final populations"},
)
```

![Heat map of the EAF difference on ZDT1 between the final populations of NSGA2 and SMS-EMOA: overlapping rectangles in a band along the front, coloured by the number of NSGA2 runs less the number of SMS-EMOA runs that attained each region, on a scale centred on 0 from -5 (dark vermillion, SMS-EMOA attains more) to 5 (dark blue, NSGA2 attains more), white where both attain it equally often. Most of the band is vermillion, between -1 and -3, where more of SMS-EMOA's runs attain it; a few small regions are blue, +1 or +2.](../assets/tutorials/multi-objective-24.png)

## Step 5: Robust ranking

The `robustranking` package ranks algorithms on an indicator with bootstrap confidence intervals, and puts algorithms whose difference is not significant into one group. `plot_robustrank_changes` draws the ranking at several budgets: each algorithm's rank at each budget (the first at the top) joined by a line to its rank at the next, its name at both ends, and a grey bar behind the algorithms of one group, which are not significantly different. The data must be one problem; here ZDT1, on IGD+ with a reference set from the runs on ZDT1. With 5 runs per algorithm, robustranking warns that its bootstrap has few distinct samples; the warning is turned off here.

```python
import warnings

warnings.filterwarnings("ignore", module="robustranking")

zdt1_igd_plus = iohinspector.indicators.IGDPlus(
    reference_set=iohinspector.indicators.get_reference_set(zdt1, ["obj1", "obj2"])
)
ax, rankings = iohinspector.plots.plot_robustrank_changes(
    zdt1, ["obj1", "obj2"], [10, 100, 1000, 2000], zdt1_igd_plus
)
```

![Robust ranking on ZDT1 by IGD+ at 10, 100, 1000 and 2000 evaluations, rank 1 on top and each algorithm's name at both ends: NSGA2 is ranked first at 10 evaluations and SMS-EMOA first from 100 on, so their lines cross once; at every budget a grey bar spans both ranks, so the difference is not significant.](../assets/tutorials/multi-objective-26.png)

## Where to go next

The [plots guide](https://iohinspector.readthedocs.io/en/latest/guide/plots/) shows every plot function, and the [metrics guide](https://iohinspector.readthedocs.io/en/latest/guide/metrics/#multi-objective) lists the other indicators, R2 and the epsilon indicator, and the final nondominated points (`NonDominated`).
