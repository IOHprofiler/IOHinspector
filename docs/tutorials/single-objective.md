# Single-objective data

Load a folder of IOHexperimenter logs, select runs, and draw the basic plots, the EAF, the ECDF and a tournament ranking. This page is generated from [`examples/SO_Examples.ipynb`](https://github.com/IOHprofiler/iohinspector/blob/main/examples/SO_Examples.ipynb) by `scripts/build_tutorials.py`; the outputs are the ones stored in the notebook. The data is in [`examples/SO_Data`](https://github.com/IOHprofiler/iohinspector/tree/main/examples/SO_Data), and the tests run every cell.

## Step 0: Getting performance data

To use IOHinspector, your performance data should be in the IOHexperimenter format. The easiest way to achieve this is by using IOHexperimenter directly to run your benchmarks. 

IOHinspector also reads COCO and Nevergrad data, and csv-files given a column mapping. 

Throughout this notebook, we will use a small artificial dataset of 2 algorithms run on 2 BBOB functions. This data is included with the 'IOHinspector' package, and can also be found on the IOHdata repository. 

For completeness, we include the code used to generate this dataset here as well. For more information on running experiments with IOHexperimenter, see [this tutorial](https://github.com/IOHprofiler/IOHexperimenter/blob/master/example/tutorial.ipynb)

```python
import ioh
import numpy as np
import os


class HillClimber:
    "Simple hill climber algorithm"

    def __init__(self, n: int, sigma: float = 1.0, rng=None):
        self.n: int = n
        self.sigma: float = sigma
        if rng:
            self.rng = rng
        else:
            self.rng = np.random.default_rng()

    def __call__(self, problem: ioh.problem.RealSingleObjective) -> None:
        x = self.rng.uniform(problem.bounds.lb, problem.bounds.ub)
        y = problem(x)
        for _ in range(self.n - 1):
            x1 = np.clip(
                x + self.rng.normal(0, self.sigma, x.shape),
                problem.bounds.lb,
                problem.bounds.ub,
            )
            y1 = problem(x1)
            if y1 < y:
                x = x1
                y = y1


class RandomSearch:
    "Simple random search algorithm"

    def __init__(self, n: int, rng=None):
        self.n: int = n
        if rng:
            self.rng = rng
        else:
            self.rng = np.random.default_rng()

    def __call__(self, problem: ioh.problem.RealSingleObjective) -> None:

        for _ in range(self.n):
            # We can use the problems bounds accessor to get information about the problem bounds
            x = self.rng.uniform(problem.bounds.lb, problem.bounds.ub)

            problem(x)


def run_experiment(algorithm, logger):
    for fid in range(1, 3):
        for iid in range(1, 16):
            f = ioh.get_problem(fid, iid, 2)
            f.attach_logger(logger)
            algorithm(f)
            f.reset()


if False:  # To run the data collection, set to True
    if not os.path.exists("SO_Data"):
        os.mkdir("SO_Data")
    rng = np.random.default_rng(42)

    logger = ioh.logger.Analyzer(
        root="SO_Data",  # Store data in the current working directory
        folder_name="HC",  # in a folder named: 'my-experiment'
        algorithm_name="HillClimber",  # meta-data for the algorithm used to generate these results
        store_positions=True,  # store x-variables in the logged files
    )

    run_experiment(HillClimber(1000, 1, rng), logger)
    logger = ioh.logger.Analyzer(
        root="SO_Data",  # Store data in the current working directory
        folder_name="RS",  # in a folder named: 'my-experiment'
        algorithm_name="RandomSearch",  # meta-data for the algorithm used to generate these results
        store_positions=True,  # store x-variables in the logged files
    )

    run_experiment(RandomSearch(1000, rng), logger)
```

## Step 1: Loading Data

The main component of IOHinspector is the DataManager. It reads data in any supported format (IOHexperimenter, COCO, Nevergrad, or CSV with a column mapping) into four tables: the runs, their descriptors (such as the algorithm name), the performance trace and the search-space positions. It allows for filtering on the meta-data and later loading of only the required performance data. 

```python
from iohinspector import DataManager
```

### Initializing the DataManager

To initialize the data manager, we can simply add folders to it.  Note that this works recursively, so we can just add the entire 'SO_Data' folder at once:

```python
manager = DataManager()
manager.add_folder("SO_Data")  # any format: a folder, a file or an archive
```

With the data loaded, we can verify whether all runs are present by checking the 'overview' attribute of the created manager

```python
manager.overview
```

```text
shape: (60, 19)
┌───────────┬───────────┬───────────┬───────────┬───┬───────────┬───────────┬───────────┬──────────┐
│ run_id    ┆ algorithm ┆ algorithm ┆ suite     ┆ … ┆ source_ru ┆ source_ro ┆ best_eval ┆ best_x   │
│ ---       ┆ _name     ┆ _info     ┆ ---       ┆   ┆ n_index   ┆ ws_sha256 ┆ s         ┆ ---      │
│ i64       ┆ ---       ┆ ---       ┆ str       ┆   ┆ ---       ┆ ---       ┆ ---       ┆ str      │
│           ┆ str       ┆ str       ┆           ┆   ┆ i64       ┆ str       ┆ i64       ┆          │
╞═══════════╪═══════════╪═══════════╪═══════════╪═══╪═══════════╪═══════════╪═══════════╪══════════╡
│ 540160353 ┆ HillClimb ┆ algorithm ┆ unknown_s ┆ … ┆ 0         ┆ 378d2596a ┆ 135       ┆ [0.24494 │
│ 846934124 ┆ er        ┆ _info     ┆ uite      ┆   ┆           ┆ 010894b8e ┆           ┆ 15273281 │
│ 7         ┆           ┆           ┆           ┆   ┆           ┆ 02f111f2a ┆           ┆ 9605,    │
│           ┆           ┆           ┆           ┆   ┆           ┆ ac0…      ┆           ┆ -1.19850 │
│           ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆ …        │
│ 320165731 ┆ HillClimb ┆ algorithm ┆ unknown_s ┆ … ┆ 1         ┆ 658c1a0dd ┆ 666       ┆ [-3.9685 │
│ 000351239 ┆ er        ┆ _info     ┆ uite      ┆   ┆           ┆ 74cdb8332 ┆           ┆ 31662886 │
│ 9         ┆           ┆           ┆           ┆   ┆           ┆ b70e370fc ┆           ┆ 9067,    │
│           ┆           ┆           ┆           ┆   ┆           ┆ dab…      ┆           ┆ -2.94043 │
│           ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆ …        │
│ 383596238 ┆ HillClimb ┆ algorithm ┆ unknown_s ┆ … ┆ 2         ┆ bc856ec0c ┆ 528       ┆ [-3.7818 │
│ 724603059 ┆ er        ┆ _info     ┆ uite      ┆   ┆           ┆ f6c28374d ┆           ┆ 26428442 │
│ 9         ┆           ┆           ┆           ┆   ┆           ┆ d7d2c38b9 ┆           ┆ 4, 0.216 │
│           ┆           ┆           ┆           ┆   ┆           ┆ 32a…      ┆           ┆ 107767…  │
│ 505493697 ┆ HillClimb ┆ algorithm ┆ unknown_s ┆ … ┆ 3         ┆ 913ba32c2 ┆ 827       ┆ [-0.2706 │
│ 868392056 ┆ er        ┆ _info     ┆ uite      ┆   ┆           ┆ 905d126d3 ┆           ┆ 15288094 │
│ 0         ┆           ┆           ┆           ┆   ┆           ┆ 1f0eea92a ┆           ┆ 4639,    │
│           ┆           ┆           ┆           ┆   ┆           ┆ b16…      ┆           ┆ 1.404780 │
│           ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆ …        │
│ 703632743 ┆ HillClimb ┆ algorithm ┆ unknown_s ┆ … ┆ 4         ┆ c611a557e ┆ 299       ┆ [3.54134 │
│ 902196734 ┆ er        ┆ _info     ┆ uite      ┆   ┆           ┆ c187c4201 ┆           ┆ 69675799 │
│           ┆           ┆           ┆           ┆   ┆           ┆ ac0f13b5b ┆           ┆ 12, 0.63 │
│           ┆           ┆           ┆           ┆   ┆           ┆ 321…      ┆           ┆ 922977…  │
│ …         ┆ …         ┆ …         ┆ …         ┆ … ┆ …         ┆ …         ┆ …         ┆ …        │
│ 137318590 ┆ RandomSea ┆ algorithm ┆ unknown_s ┆ … ┆ 10        ┆ 8f12c7f94 ┆ 509       ┆ [1.26509 │
│ 275973607 ┆ rch       ┆ _info     ┆ uite      ┆   ┆           ┆ 70233f935 ┆           ┆ 02867331 │
│ 4         ┆           ┆           ┆           ┆   ┆           ┆ 26052d835 ┆           ┆ 286, -3. │
│           ┆           ┆           ┆           ┆   ┆           ┆ 9a1…      ┆           ┆ 295145…  │
│ 673316163 ┆ RandomSea ┆ algorithm ┆ unknown_s ┆ … ┆ 11        ┆ f1ba1a6f9 ┆ 146       ┆ [-3.8249 │
│ 307480925 ┆ rch       ┆ _info     ┆ uite      ┆   ┆           ┆ f73282637 ┆           ┆ 70605255 │
│ 7         ┆           ┆           ┆           ┆   ┆           ┆ c7451d29c ┆           ┆ 1744,    │
│           ┆           ┆           ┆           ┆   ┆           ┆ 5da…      ┆           ┆ -3.34236 │
│           ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆ …        │
│ 873308400 ┆ RandomSea ┆ algorithm ┆ unknown_s ┆ … ┆ 12        ┆ 9f8b69bba ┆ 614       ┆ [-2.3097 │
│ 274503535 ┆ rch       ┆ _info     ┆ uite      ┆   ┆           ┆ 38190b7d9 ┆           ┆ 71001824 │
│ 7         ┆           ┆           ┆           ┆   ┆           ┆ 7695b93a0 ┆           ┆ 6542,    │
│           ┆           ┆           ┆           ┆   ┆           ┆ 0ae…      ┆           ┆ 3.005924 │
│           ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆ …        │
│ 351787157 ┆ RandomSea ┆ algorithm ┆ unknown_s ┆ … ┆ 13        ┆ a6136dfce ┆ 734       ┆ [-2.6277 │
│ 176430995 ┆ rch       ┆ _info     ┆ uite      ┆   ┆           ┆ e845c2e21 ┆           ┆ 03504874 │
│ 4         ┆           ┆           ┆           ┆   ┆           ┆ c3713ed61 ┆           ┆ 063, -3. │
│           ┆           ┆           ┆           ┆   ┆           ┆ 5f3…      ┆           ┆ 343091…  │
│ 249644327 ┆ RandomSea ┆ algorithm ┆ unknown_s ┆ … ┆ 14        ┆ 9d07eff1b ┆ 169       ┆ [0.05631 │
│ 733774992 ┆ rch       ┆ _info     ┆ uite      ┆   ┆           ┆ 272cb0a16 ┆           ┆ 32767424 │
│ 6         ┆           ┆           ┆           ┆   ┆           ┆ b13892ee1 ┆           ┆ 9231,    │
│           ┆           ┆           ┆           ┆   ┆           ┆ 2b5…      ┆           ┆ -3.06900 │
│           ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆ …        │
└───────────┴───────────┴───────────┴───────────┴───┴───────────┴───────────┴───────────┴──────────┘
```

To get some summary information, such as the loaded algorithms or functions, we can use the corresponding attributes of the datamanager:

```python
manager.algorithms, manager.functions
```

```text
(('HillClimber', 'RandomSearch'), (1, 2))
```

### Filtering Data

A data manager object also allows for sub-selection of data. This can be done throught the 'select' function, where any set of function ids, algorithms etc. can be provided.
Runs are identified by the 'run_id' column of the overview, so `select(run_ids=...)` enables more complex selection rules by utilizing the overview as a polars dataframe. Any other overview column can be selected on as well, for example `select(suite=['BBOB'])`.

```python
# selecting on function id
manager_sub = manager.select(function_ids=[1])
```

```python
manager_sub.overview
```

```text
shape: (30, 19)
┌───────────┬───────────┬───────────┬───────────┬───┬───────────┬───────────┬───────────┬──────────┐
│ run_id    ┆ algorithm ┆ algorithm ┆ suite     ┆ … ┆ source_ru ┆ source_ro ┆ best_eval ┆ best_x   │
│ ---       ┆ _name     ┆ _info     ┆ ---       ┆   ┆ n_index   ┆ ws_sha256 ┆ s         ┆ ---      │
│ i64       ┆ ---       ┆ ---       ┆ str       ┆   ┆ ---       ┆ ---       ┆ ---       ┆ str      │
│           ┆ str       ┆ str       ┆           ┆   ┆ i64       ┆ str       ┆ i64       ┆          │
╞═══════════╪═══════════╪═══════════╪═══════════╪═══╪═══════════╪═══════════╪═══════════╪══════════╡
│ 540160353 ┆ HillClimb ┆ algorithm ┆ unknown_s ┆ … ┆ 0         ┆ 378d2596a ┆ 135       ┆ [0.24494 │
│ 846934124 ┆ er        ┆ _info     ┆ uite      ┆   ┆           ┆ 010894b8e ┆           ┆ 15273281 │
│ 7         ┆           ┆           ┆           ┆   ┆           ┆ 02f111f2a ┆           ┆ 9605,    │
│           ┆           ┆           ┆           ┆   ┆           ┆ ac0…      ┆           ┆ -1.19850 │
│           ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆ …        │
│ 320165731 ┆ HillClimb ┆ algorithm ┆ unknown_s ┆ … ┆ 1         ┆ 658c1a0dd ┆ 666       ┆ [-3.9685 │
│ 000351239 ┆ er        ┆ _info     ┆ uite      ┆   ┆           ┆ 74cdb8332 ┆           ┆ 31662886 │
│ 9         ┆           ┆           ┆           ┆   ┆           ┆ b70e370fc ┆           ┆ 9067,    │
│           ┆           ┆           ┆           ┆   ┆           ┆ dab…      ┆           ┆ -2.94043 │
│           ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆ …        │
│ 383596238 ┆ HillClimb ┆ algorithm ┆ unknown_s ┆ … ┆ 2         ┆ bc856ec0c ┆ 528       ┆ [-3.7818 │
│ 724603059 ┆ er        ┆ _info     ┆ uite      ┆   ┆           ┆ f6c28374d ┆           ┆ 26428442 │
│ 9         ┆           ┆           ┆           ┆   ┆           ┆ d7d2c38b9 ┆           ┆ 4, 0.216 │
│           ┆           ┆           ┆           ┆   ┆           ┆ 32a…      ┆           ┆ 107767…  │
│ 505493697 ┆ HillClimb ┆ algorithm ┆ unknown_s ┆ … ┆ 3         ┆ 913ba32c2 ┆ 827       ┆ [-0.2706 │
│ 868392056 ┆ er        ┆ _info     ┆ uite      ┆   ┆           ┆ 905d126d3 ┆           ┆ 15288094 │
│ 0         ┆           ┆           ┆           ┆   ┆           ┆ 1f0eea92a ┆           ┆ 4639,    │
│           ┆           ┆           ┆           ┆   ┆           ┆ b16…      ┆           ┆ 1.404780 │
│           ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆ …        │
│ 703632743 ┆ HillClimb ┆ algorithm ┆ unknown_s ┆ … ┆ 4         ┆ c611a557e ┆ 299       ┆ [3.54134 │
│ 902196734 ┆ er        ┆ _info     ┆ uite      ┆   ┆           ┆ c187c4201 ┆           ┆ 69675799 │
│           ┆           ┆           ┆           ┆   ┆           ┆ ac0f13b5b ┆           ┆ 12, 0.63 │
│           ┆           ┆           ┆           ┆   ┆           ┆ 321…      ┆           ┆ 922977…  │
│ …         ┆ …         ┆ …         ┆ …         ┆ … ┆ …         ┆ …         ┆ …         ┆ …        │
│ 217894219 ┆ RandomSea ┆ algorithm ┆ unknown_s ┆ … ┆ 10        ┆ 1947955d4 ┆ 563       ┆ [2.80741 │
│ 807831949 ┆ rch       ┆ _info     ┆ uite      ┆   ┆           ┆ 59a58fe73 ┆           ┆ 16397119 │
│ 6         ┆           ┆           ┆           ┆   ┆           ┆ ee55adbae ┆           ┆ 733, -3. │
│           ┆           ┆           ┆           ┆   ┆           ┆ 65f…      ┆           ┆ 867050…  │
│ 380455751 ┆ RandomSea ┆ algorithm ┆ unknown_s ┆ … ┆ 11        ┆ f19476790 ┆ 134       ┆ [-3.8313 │
│ 085705715 ┆ rch       ┆ _info     ┆ uite      ┆   ┆           ┆ 9db706a30 ┆           ┆ 55300873 │
│ 5         ┆           ┆           ┆           ┆   ┆           ┆ 2abcbb20a ┆           ┆ 792, 3.1 │
│           ┆           ┆           ┆           ┆   ┆           ┆ aa6…      ┆           ┆ 202703…  │
│ 641288665 ┆ RandomSea ┆ algorithm ┆ unknown_s ┆ … ┆ 12        ┆ 4323e00e3 ┆ 847       ┆ [-2.7744 │
│ 545191167 ┆ rch       ┆ _info     ┆ uite      ┆   ┆           ┆ 24942f4e6 ┆           ┆ 53910772 │
│ 7         ┆           ┆           ┆           ┆   ┆           ┆ 25bb6a715 ┆           ┆ 4933,    │
│           ┆           ┆           ┆           ┆   ┆           ┆ c25…      ┆           ┆ 1.098291 │
│           ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆ …        │
│ 192326455 ┆ RandomSea ┆ algorithm ┆ unknown_s ┆ … ┆ 13        ┆ 96662dbfb ┆ 417       ┆ [0.51665 │
│ 776811140 ┆ rch       ┆ _info     ┆ uite      ┆   ┆           ┆ 986189e22 ┆           ┆ 67622095 │
│ 4         ┆           ┆           ┆           ┆   ┆           ┆ 5c5515f76 ┆           ┆ 89, -1.3 │
│           ┆           ┆           ┆           ┆   ┆           ┆ 056…      ┆           ┆ 853290…  │
│ 876541804 ┆ RandomSea ┆ algorithm ┆ unknown_s ┆ … ┆ 14        ┆ f0ddaed5d ┆ 812       ┆ [-3.8438 │
│ 646590908 ┆ rch       ┆ _info     ┆ uite      ┆   ┆           ┆ 679af7e92 ┆           ┆ 17695394 │
│ 9         ┆           ┆           ┆           ┆   ┆           ┆ 67005f83e ┆           ┆ 7325,    │
│           ┆           ┆           ┆           ┆   ┆           ┆ 18a…      ┆           ┆ -2.57813 │
│           ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆ …        │
└───────────┴───────────┴───────────┴───────────┴───┴───────────┴───────────┴───────────┴──────────┘
```

```python
import polars as pl
```

```python
# selecting based on arbitrary query on overview dataframe
ids = manager.overview.filter(
    (pl.col("function_name") == "Sphere") & (pl.col("instance") == 3)
)["run_id"]
manager_sub2 = manager.select(run_ids=ids)
```

```python
manager_sub2.overview
```

```text
shape: (2, 19)
┌───────────┬───────────┬───────────┬───────────┬───┬───────────┬───────────┬───────────┬──────────┐
│ run_id    ┆ algorithm ┆ algorithm ┆ suite     ┆ … ┆ source_ru ┆ source_ro ┆ best_eval ┆ best_x   │
│ ---       ┆ _name     ┆ _info     ┆ ---       ┆   ┆ n_index   ┆ ws_sha256 ┆ s         ┆ ---      │
│ i64       ┆ ---       ┆ ---       ┆ str       ┆   ┆ ---       ┆ ---       ┆ ---       ┆ str      │
│           ┆ str       ┆ str       ┆           ┆   ┆ i64       ┆ str       ┆ i64       ┆          │
╞═══════════╪═══════════╪═══════════╪═══════════╪═══╪═══════════╪═══════════╪═══════════╪══════════╡
│ 383596238 ┆ HillClimb ┆ algorithm ┆ unknown_s ┆ … ┆ 2         ┆ bc856ec0c ┆ 528       ┆ [-3.7818 │
│ 724603059 ┆ er        ┆ _info     ┆ uite      ┆   ┆           ┆ f6c28374d ┆           ┆ 26428442 │
│ 9         ┆           ┆           ┆           ┆   ┆           ┆ d7d2c38b9 ┆           ┆ 4, 0.216 │
│           ┆           ┆           ┆           ┆   ┆           ┆ 32a…      ┆           ┆ 107767…  │
│ 484617593 ┆ RandomSea ┆ algorithm ┆ unknown_s ┆ … ┆ 2         ┆ 2c0b337cd ┆ 486       ┆ [-3.8502 │
│ 566113179 ┆ rch       ┆ _info     ┆ uite      ┆   ┆           ┆ af0381bb1 ┆           ┆ 14116551 │
│ 7         ┆           ┆           ┆           ┆   ┆           ┆ c3e4debd4 ┆           ┆ 193, 0.5 │
│           ┆           ┆           ┆           ┆   ┆           ┆ 885…      ┆           ┆ 462855…  │
└───────────┴───────────┴───────────┴───────────┴───┴───────────┴───────────┴───────────┴──────────┘
```

### Loading in Performance Data

With a given data manager, we have the option to load all corresponding performance data into memory, using the 'load' function. This function has the option to make the performance data monotonic (which can be useful when e.g. all evaluations are logged while you care about best-so-far performance statistics), whether to include the meta-data (e.g. data about the algorithms and problems). For a more fine-grained control of which meta-data to include, the include-columns argument can be used to determine which exact columns (names as in the datamanager's overview) should be included.  

```python
df = manager.load(True, True)
df
```

```text
shape: (659, 23)
┌───────────┬───────────┬───────────┬───────────┬───┬───────────┬───────────┬───────────┬──────────┐
│ run_id    ┆ algorithm ┆ algorithm ┆ suite     ┆ … ┆ evaluatio ┆ raw_y     ┆ x0        ┆ x1       │
│ ---       ┆ _name     ┆ _info     ┆ ---       ┆   ┆ ns        ┆ ---       ┆ ---       ┆ ---      │
│ i64       ┆ ---       ┆ ---       ┆ str       ┆   ┆ ---       ┆ f64       ┆ f64       ┆ f64      │
│           ┆ str       ┆ str       ┆           ┆   ┆ u64       ┆           ┆           ┆          │
╞═══════════╪═══════════╪═══════════╪═══════════╪═══╪═══════════╪═══════════╪═══════════╪══════════╡
│ 540160353 ┆ HillClimb ┆ algorithm ┆ unknown_s ┆ … ┆ 1         ┆ 6.48164   ┆ 2.73956   ┆ -0.61121 │
│ 846934124 ┆ er        ┆ _info     ┆ uite      ┆   ┆           ┆           ┆           ┆ 6        │
│ 7         ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│ 540160353 ┆ HillClimb ┆ algorithm ┆ unknown_s ┆ … ┆ 3         ┆ 0.859438  ┆ 0.788525  ┆ -1.91339 │
│ 846934124 ┆ er        ┆ _info     ┆ uite      ┆   ┆           ┆           ┆           ┆ 5        │
│ 7         ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│ 540160353 ┆ HillClimb ┆ algorithm ┆ unknown_s ┆ … ┆ 7         ┆ 0.499489  ┆ 0.854556  ┆ -0.78615 │
│ 846934124 ┆ er        ┆ _info     ┆ uite      ┆   ┆           ┆           ┆           ┆ 4        │
│ 7         ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│ 540160353 ┆ HillClimb ┆ algorithm ┆ unknown_s ┆ … ┆ 11        ┆ 0.270076  ┆ 0.669694  ┆ -1.46708 │
│ 846934124 ┆ er        ┆ _info     ┆ uite      ┆   ┆           ┆           ┆           ┆ 3        │
│ 7         ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│ 540160353 ┆ HillClimb ┆ algorithm ┆ unknown_s ┆ … ┆ 22        ┆ 0.067913  ┆ 0.004184  ┆ -1.23492 │
│ 846934124 ┆ er        ┆ _info     ┆ uite      ┆   ┆           ┆           ┆           ┆ 2        │
│ 7         ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│ …         ┆ …         ┆ …         ┆ …         ┆ … ┆ …         ┆ …         ┆ …         ┆ …        │
│ 249644327 ┆ RandomSea ┆ algorithm ┆ unknown_s ┆ … ┆ 13        ┆ 11588.895 ┆ -1.834965 ┆ -3.19350 │
│ 733774992 ┆ rch       ┆ _info     ┆ uite      ┆   ┆           ┆ 202       ┆           ┆ 6        │
│ 6         ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│ 249644327 ┆ RandomSea ┆ algorithm ┆ unknown_s ┆ … ┆ 28        ┆ 5091.6591 ┆ 0.759433  ┆ -3.16345 │
│ 733774992 ┆ rch       ┆ _info     ┆ uite      ┆   ┆           ┆ 72        ┆           ┆ 4        │
│ 6         ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│ 249644327 ┆ RandomSea ┆ algorithm ┆ unknown_s ┆ … ┆ 152       ┆ 360.63767 ┆ 1.518457  ┆ -3.10369 │
│ 733774992 ┆ rch       ┆ _info     ┆ uite      ┆   ┆           ┆ 2         ┆           ┆ 9        │
│ 6         ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│ 249644327 ┆ RandomSea ┆ algorithm ┆ unknown_s ┆ … ┆ 169       ┆ 242.55011 ┆ 0.056313  ┆ -3.06900 │
│ 733774992 ┆ rch       ┆ _info     ┆ uite      ┆   ┆           ┆ 7         ┆           ┆ 3        │
│ 6         ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│ 249644327 ┆ RandomSea ┆ algorithm ┆ unknown_s ┆ … ┆ 1000      ┆ 242.55011 ┆ -0.03268  ┆ -0.28212 │
│ 733774992 ┆ rch       ┆ _info     ┆ uite      ┆   ┆           ┆ 7         ┆           ┆ 9        │
│ 6         ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
└───────────┴───────────┴───────────┴───────────┴───┴───────────┴───────────┴───────────┴──────────┘
```

## Step 2: Creating Basic Plots

```python
import iohinspector
```

IOHinspector provides simple plotting functions to create different types of analysis of your performance data. 

Note: for all plotting functions, the polars DataFrame corresponding to the plot is returned as well, so you can verify the data in the figure and easily adapt the visualization if required. Additionally, the functions all have an axis as input argument to allow for easy subplotting and resizing. 

We start by showcasing the default setting for the fixed-target setting (Expected running time)

```python
# Note: we filter the data by function ID here. This is equivalent to doing the subselecting before loading the performance data.
data_singleft = iohinspector.plots.plot_single_function_fixed_target(
    df.filter(pl.col("function_id") == 1)
)
```

![Fixed-target plot: the ERT of each algorithm against the target value, on function 1.](../assets/tutorials/single-objective-27.png)

```python
# We can use the same interface to easily make subplots:
import matplotlib.pyplot as plt

fig, axs = plt.subplots(2, 1, sharey=True, figsize=(16, 14))
data_singleft1 = iohinspector.plots.plot_single_function_fixed_target(
    df.filter(pl.col("function_id") == 1), ax=axs[0]
)
data_singleft2 = iohinspector.plots.plot_single_function_fixed_target(
    df.filter(pl.col("function_id") == 2), ax=axs[1]
)
axs[0].legend("")  # Disable legend to avoid duplication
```

```text
<matplotlib.legend.Legend at 0x135f7b710>
```

![Two panels, one above the other, each a fixed-target plot: the ERT of each algorithm against the target value, on functions 1 and 2.](../assets/tutorials/single-objective-28.png)

The same syntax is used for fixed-budged plots:

```python
data_singlefb = iohinspector.plots.plot_single_function_fixed_budget(
    df.filter(pl.col("function_id") == 1)
)
```

![Fixed-budget plot: the geometric mean of the best-so-far value of each algorithm against the evaluations, on function 1.](../assets/tutorials/single-objective-30.png)

## Step 3: Empirical Attainment / Cumulative Distribution Functions

```python
df_eaf = iohinspector.plots.plot_eaf_single_objective(df)
```

![Heat map of the empirical attainment function: the fraction of runs that reached each function value (y axis) within each number of evaluations (x axis).](../assets/tutorials/single-objective-32.png)

```python
df_ecdf = iohinspector.plots.plot_ecdf(df)
```

![ECDF: the fraction of targets each algorithm reached against the evaluations.](../assets/tutorials/single-objective-33.png)

## ELO rating

```python
rating_df = iohinspector.plots.plot_tournament_ranking(df)
```

![The Elo rating of each algorithm from a tournament, with error bars.](../assets/tutorials/single-objective-35.png)

## Further analysis
This tutorial is a work-in-progress, more examples will be added in future releases. 
