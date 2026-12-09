# Multi-objective data

Indicators over time, ECDFs of indicator values, attainment surfaces and robust rankings for multi-objective runs. This page is generated from [`examples/MO_Examples.ipynb`](https://github.com/IOHprofiler/iohinspector/blob/main/examples/MO_Examples.ipynb) by `scripts/build_tutorials.py`; the outputs are the ones stored in the notebook. The data is in [`examples/MO_Data`](https://github.com/IOHprofiler/iohinspector/tree/main/examples/MO_Data), and the tests run every cell.

## Step 0: Getting Performance Data

To use IOHinspector, your performance data should be in the IOHexperimenter format. The easiest way to achieve this is by using IOHexperimenter directly to run your benchmarks. For multi-objective problems, we have created a proof-of-concept interface with pymoo, which we use to generate the example data which we use throughout this notebook.

This small artificial dataset consists of 2 algorithms run on 2 pymoo functions. This data is included with the 'IOHinspector' package, and can also be found on the IOHdata repository. The code use to generate it can be found in 'scripts/pymoo_wrapper.py'. (For more information on running experiments with IOHexperimenter, see [this tutorial](https://github.com/IOHprofiler/IOHexperimenter/blob/master/example/tutorial.ipynb))

IOHexperimenter will also be update to include more flexiblity in its multi-objective logging, including logging only pareto non-dominated points. 

## Step 1: Loading Data

The main component of IOHinspector is the DataManager. It reads data in any supported format (IOHexperimenter, COCO, Nevergrad, or CSV with a column mapping) into four tables: the runs, their descriptors (such as the algorithm name), the performance trace and the search-space positions. It allows for filtering on the meta-data and later loading of only the required performance data. 

```python
import os
import iohinspector
```

### Initializing the DataManager

With the data loaded, we can verify whether all runs are present by checking the 'overview' attribute of the created manager

```python
manager = iohinspector.DataManager()
manager.add_folder("MO_Data")  # any format: a folder, a file or an archive
```

With the data loaded, we can verify whether all runs are present by checking the 'overview' attribute of the created manager

```python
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

To get some summary information, such as the loaded algorithms or functions, we can use the corresponding attributes of the datamanager:

```python
manager.algorithms, manager.functions
```

```text
(('NSGA2', 'SMS-EMOA'), (0, 1))
```

### Filtering Data

A data manager object also allows for sub-selection of data. This can be done throught the 'select' function, where any set of function ids, algorithms etc. can be provided.
Runs are identified by the 'run_id' column of the overview, so `select(run_ids=...)` enables more complex selection rules by utilizing the overview as a polars dataframe. Any other overview column can be selected on as well, for example `select(suite=['BBOB'])`.

```python
# selecting on function id
manager_sub = manager.select(function_ids=[0])
```

```python
manager_sub.overview
```

```text
shape: (10, 20)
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
│ 8620228976 ┆ SMS-EMOA  ┆ 10        ┆ unknown_s ┆ … ┆ 766cd6725 ┆ 2010      ┆ [0.093117 ┆ 10      │
│ 605855019  ┆           ┆           ┆ uite      ┆   ┆ d186c422a ┆           ┆ 986658978 ┆         │
│            ┆           ┆           ┆           ┆   ┆ 701272325 ┆           ┆ 22,       ┆         │
│            ┆           ┆           ┆           ┆   ┆ 93d…      ┆           ┆ 0.008933… ┆         │
│ 7053012318 ┆ SMS-EMOA  ┆ 10        ┆ unknown_s ┆ … ┆ d27f5f847 ┆ 2010      ┆ [0.386350 ┆ 10      │
│ 65578899   ┆           ┆           ┆ uite      ┆   ┆ 81541645f ┆           ┆ 043459770 ┆         │
│            ┆           ┆           ┆           ┆   ┆ 8b31027ef ┆           ┆ 1, 0.0085 ┆         │
│            ┆           ┆           ┆           ┆   ┆ 826…      ┆           ┆ 695…      ┆         │
│ 3322285811 ┆ SMS-EMOA  ┆ 10        ┆ unknown_s ┆ … ┆ cdeebc126 ┆ 2010      ┆ [0.966331 ┆ 10      │
│ 769658911  ┆           ┆           ┆ uite      ┆   ┆ 64786fd30 ┆           ┆ 972046823 ┆         │
│            ┆           ┆           ┆           ┆   ┆ 49ab8603a ┆           ┆ , 0.02508 ┆         │
│            ┆           ┆           ┆           ┆   ┆ 057…      ┆           ┆ 127…      ┆         │
│ 5314409718 ┆ SMS-EMOA  ┆ 10        ┆ unknown_s ┆ … ┆ 10228ee21 ┆ 2010      ┆ [0.596055 ┆ 10      │
│ 971638274  ┆           ┆           ┆ uite      ┆   ┆ b4e049e24 ┆           ┆ 071222991 ┆         │
│            ┆           ┆           ┆           ┆   ┆ ed3f61ea8 ┆           ┆ 1, 0.0813 ┆         │
│            ┆           ┆           ┆           ┆   ┆ 18d…      ┆           ┆ 842…      ┆         │
│ 2973268187 ┆ SMS-EMOA  ┆ 10        ┆ unknown_s ┆ … ┆ 2ad7d3d65 ┆ 2010      ┆ [0.982279 ┆ 10      │
│ 731488488  ┆           ┆           ┆ uite      ┆   ┆ 3568b16b6 ┆           ┆ 570256290 ┆         │
│            ┆           ┆           ┆           ┆   ┆ b348b9001 ┆           ┆ 5, 0.0842 ┆         │
│            ┆           ┆           ┆           ┆   ┆ 8ce…      ┆           ┆ 435…      ┆         │
└────────────┴───────────┴───────────┴───────────┴───┴───────────┴───────────┴───────────┴─────────┘
```

```python
import polars as pl
```

```python
# selecting based on arbitrary query on overview dataframe
# source_run_index counts the runs of a data file from 0
ids = manager.overview.filter(
    (pl.col("function_name") == "pymoo_ZDT1") & (pl.col("source_run_index") == 2)
)["run_id"]
manager_sub2 = manager.select(run_ids=ids)
```

```python
manager_sub2.overview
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

### Loading in Performance Data

With a given data manager, we have the option to load all corresponding performance data into memory, using the 'load' function. This function has the option to make the performance data monotonic (which is useful for single-objective data, but should be used with caution in this multi-objective context), whether to include the meta-data (e.g. data about the algorithms and problems). For a more fine-grained control of which meta-data to include, the include-columns argument can be used to determine which exact columns (names as in the datamanager's overview) should be included.  

```python
df = manager.load(False, True)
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

### Step 2: Indicators over time

To illustrate how to go from the DataManager object to the first plot type, we start by loading data for a single population size value. Then, we can manipulate it just as any polars dataframe (or convert to Pandas if that is your prefered dataFrame library). Here, we will make use of the 'add_normalized_objective' helper function from the 'metrics' module, which will add columns ['obj1', 'obj2', ...] as normalized versions of the provided objective columns. 

#### Hypervolume

Given this normalized data, we can now add our hypervolume indicator. Since calculating anytime hypervolume can be quite time-consuming, we generally only perform this calculation for the runtime-values which will be included in our plot. To get these values, we can use the 'get_sequence' function, indicating minimum, maximum and number of steps on which we want to plot our runtime-axis. 
Adding the hypervolume indicator at certain steps can be done using the 'add_indicator' function, where an instantiation of the Anytime_Hypervolume class is provided. This class is the one which should receive the reference point, which we set to 1 + 0.1 for each normalized objective in our experiments. 

```python
import matplotlib.pyplot as plt
import seaborn as sbs
import numpy as np

popsize = 100
funcname = "pymoo_ZDT1"

df = manager.select(function_ids=[0]).load(False, True)
# Currently, this normalization function assumes that our function was already scaled to have all 0's as the ideal point.
df = iohinspector.metrics.add_normalized_objectives(df, obj_vars=["raw_y", "F2"])
# df = iohinspector.metrics.add_normalized_objectives(df, obj_cols = ['raw_y', 'F2'])

# The cast-to-int is there to handle data type differences and prevent duplicate values for function evaluation count
evals = iohinspector.metrics.get_sequence(
    10, 2000, 10, cast_to_int=True, scale_log=True
)


hv_indicator = iohinspector.indicators.anytime.HyperVolume(reference_point=[1.1, 1.1])
df_hv = iohinspector.indicators.add_indicator(
    df, hv_indicator, obj_vars=["obj1", "obj2"], evals=evals
)

plt.figure(figsize=(16, 9))
sbs.lineplot(
    df_hv.to_pandas(), x="evaluations", y=hv_indicator.var_name, hue="algorithm_name"
)
plt.ylabel("Hypervolume")
plt.xlim(10, 2000)
plt.xlabel("Evaluations")
plt.xscale("log")
```

![Line chart of Hypervolume against Evaluations for each algorithm, on function 0.](../assets/tutorials/multi-objective-24.png)

As seen in the cell above, when plotting, we convert the polars dataframe to pandas, and use seaborn as our plotting interface. Note that specific helper functions for plotting are also available, to further simplify creating standard plots, which handle this internally. An example of this is shown in the cell below. Note that for further customizability, this function returns the exact data used for plotting as a polars dataframe.

```python
df = manager.select(function_ids=[1]).load(False, True)
df = iohinspector.metrics.add_normalized_objectives(df, obj_vars=["raw_y", "F2"])
hv_indicator = iohinspector.indicators.anytime.HyperVolume(reference_point=[1.1, 1.1])

df_hv = iohinspector.plots.plot_indicator_over_time(
    df,
    ["obj1", "obj2"],
    hv_indicator,
    eval_min=10,
    eval_max=2000,
    eval_steps=50,
    by=["algorithm_name"],
)
```

![Line chart of the hypervolume of each algorithm against the evaluations, with a band around each line, on function 1.](../assets/tutorials/multi-objective-26.png)

#### IGD+

Similar to hypervolume, we can calculate IGD+ at a subsampled set of runtime values. However, IGD+ requires a reference set instead of a single point. While for the functions we use from pymoo, some reference sets are provided, this might not generally be the case for any problem. As such, we sometimes need to estimate the reference set from the existing performance data. This leads to an important tradeoff: to get the most accurate reference set, we need to filter the final non-dominated points from all runs on the chosen problem, which can become quite a large set. Subsequent usage of this large reference set for IGD+ calculation can become very CPU-intensive. Because of this, we provide the option to subsample the non-dominated points down to a small subset. 

```python
df = manager.select(function_ids=[1]).load(False, True)
df = iohinspector.metrics.add_normalized_objectives(df, obj_vars=["raw_y", "F2"])
ref_set = iohinspector.indicators.get_reference_set(df, ["obj1", "obj2"], 1000)

igdp_indicator = iohinspector.indicators.anytime.IGDPlus(reference_set=ref_set)

df_igdp = iohinspector.plots.plot_indicator_over_time(
    df,
    ["obj1", "obj2"],
    igdp_indicator,
    eval_min=10,
    eval_max=2000,
    eval_steps=50,
    by=["algorithm_name"],
)
```

![Line chart of the IGD+ of each algorithm against the evaluations, with a band around each line, on function 1.](../assets/tutorials/multi-objective-28.png)

### Step 3: Aggregation via the ECDF

After calculating the indicator values, for example hypervolume, we can also aggregate performance across multiple functions. To avoid problems related to different scaling of indicators between functions (here: between the 2 and 3-objective problems), we can transform the objective values to [0,1]. This is similar to the common ECDF-curves which are used in single-objective optimization (when the target-based version is replaced by a normalization / other transformation function). The resulting curves then showcase the overall performance of the selected algorithm over the full set of aggregated benchmark problems.  

Note: More convenience functions for plotting ECDFs and related visualizations will be added in a future release

```python
df = manager.load(False, True)
df = iohinspector.metrics.add_normalized_objectives(df, obj_vars=["raw_y", "F2"])
evals = iohinspector.metrics.get_sequence(
    10, 2000, 2000, cast_to_int=True, scale_log=False
)
hv_indicator = iohinspector.indicators.anytime.HyperVolume(reference_point=[1.1, 1.1])
df_hv = iohinspector.indicators.add_indicator(
    df, hv_indicator, obj_vars=["obj1", "obj2"], evals=evals
)
df_hv = df_hv.with_columns((pl.col("HyperVolume") / 1.21).alias("eaf"))
```

```python
_ = iohinspector.plots.plot_single_function_fixed_budget(
    df_hv, fval_var="eaf", maximization=True
)
```

![Fixed-budget plot: the geometric mean of the best-so-far eaf value of each algorithm against the evaluations.](../assets/tutorials/multi-objective-32.png)

### Step 4: Plotting the empirical attainment

In addition to the over-time analyses, we can also create more standard visualizations. For example, we can plot the EAF, both for the full set of non-dominated points found as well as for the final population only. This can be done here thanks to the way in which we set up our experiments, where after the full budget is used we evaluate the final population (the output of the algoritm) again. By filtering based on evaluation number we can thus distinguish what evaluations belong to the final set proposed by the algorithm. 

In addition to plotting these EAF's separately, we can calculate the EAF-differences and visualize them. 

```python
df = manager.select(function_ids=[0], algorithms=["NSGA2"]).load(False, False)
df = iohinspector.metrics.add_normalized_objectives(df, obj_vars=["raw_y", "F2"])
iohinspector.plots.plot_eaf_pareto(df, "obj1", "obj2")
```

```text
(<Axes: title={'center': 'Pareto EAF'}, xlabel='obj1', ylabel='obj2'>,
 shape: (278, 3)
 ┌───────────┬──────────┬─────┐
 │ obj1      ┆ obj2     ┆ eaf │
 │ ---       ┆ ---      ┆ --- │
 │ f64       ┆ f64      ┆ f64 │
 ╞═══════════╪══════════╪═════╡
 │ 0.0       ┆ 0.27846  ┆ 0.2 │
 │ 4.9289e-7 ┆ 0.231651 ┆ 0.2 │
 │ 4.9289e-7 ┆ 0.27846  ┆ 0.4 │
 │ 0.000002  ┆ 0.29308  ┆ 0.6 │
 │ 0.000003  ┆ 0.258411 ┆ 0.4 │
 │ …         ┆ …        ┆ …   │
 │ 0.982262  ┆ 0.01558  ┆ 0.6 │
 │ 0.983206  ┆ 0.004345 ┆ 0.4 │
 │ 0.993872  ┆ 0.0      ┆ 0.2 │
 │ 0.994903  ┆ 0.027837 ┆ 1.0 │
 │ 0.997432  ┆ 0.009963 ┆ 0.6 │
 └───────────┴──────────┴─────┘)
```

![Heat map of the empirical attainment function in the plane of the two objectives: the fraction of runs that attained each region, on function 0, for NSGA2.](../assets/tutorials/multi-objective-34.png)

### Step 5: Robust Ranking

The final visualization we highlight here consists of a robust ranking plot generated at several different budgets. For this, we use the 'robustranking' package. 

```python
df = manager.select(function_ids=[0]).load(False, True)
df = iohinspector.metrics.add_normalized_objectives(df, obj_vars=["raw_y", "F2"])

# The cast-to-int is there to handle data type differences and prevent duplicate values for function evaluation count
evals = [10, 100, 1000, 2000]

ref_set = iohinspector.indicators.get_reference_set(df, ["obj1", "obj2"])

igdp_indicator = iohinspector.indicators.anytime.IGDPlus(reference_set=ref_set)

iohinspector.plots.plot_robustrank_changes(df, ["obj1", "obj2"], evals, igdp_indicator)
```

```text
(<Axes: >,
 {'10': <robustranking.comparison.bootstrap_comparison.BootstrapComparison at 0x129f29cd0>,
  '100': <robustranking.comparison.bootstrap_comparison.BootstrapComparison at 0x12d9a31d0>,
  '1000': <robustranking.comparison.bootstrap_comparison.BootstrapComparison at 0x129f4a870>,
  '2000': <robustranking.comparison.bootstrap_comparison.BootstrapComparison at 0x124abe660>})
```

![The robust ranks of the algorithms at several budgets, with a line joining each algorithm's ranks, on function 0.](../assets/tutorials/multi-objective-36.png)

## Further metrics
This tutorial is a work-in-progress, more examples will be added in future releases. 
