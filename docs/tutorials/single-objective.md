# Single-objective data

Load a folder of IOHexperimenter logs, select runs, draw fixed-target and fixed-budget plots, the EAF and the ECDF, tabulate running times and ECDF areas, test the difference, rate the algorithms and draw a figure for a paper. This page is the notebook [`examples/SO_Examples.ipynb`](https://github.com/IOHprofiler/IOHinspector/blob/main/examples/SO_Examples.ipynb) with the outputs stored in it, written by `scripts/build_tutorials.py`; the tests run every cell.

## The data

This tutorial analyses a small dataset: two simple algorithms, a hill climber (`HillClimber`) and random search (`RandomSearch`), each run once on each of 15 instances of two BBOB functions, Sphere (f1) and Ellipsoid (f2), in dimension 2, with 1000 evaluations per run. The runs were logged with [IOHexperimenter](https://github.com/IOHprofiler/IOHexperimenter), whose format iohinspector reads directly; it also reads COCO and Nevergrad data, and CSV files given a column mapping.

The data is not part of the installed package. It is in the folder [`examples/SO_Data`](https://github.com/IOHprofiler/IOHinspector/tree/main/examples/SO_Data) of the repository, next to this notebook. To run the notebook, clone the repository, install it and open the notebook:

```bash
git clone --depth 1 https://github.com/IOHprofiler/IOHinspector
cd IOHinspector
pip install . jupyter
jupyter lab examples/SO_Examples.ipynb
```

The code that made the data is in the last section of this tutorial.

## Step 1: Loading the data

The main component of iohinspector is the `DataManager`. It reads data in any supported format (IOHexperimenter, COCO, Nevergrad, or CSV with a column mapping) into four tables: the runs, their descriptors (such as the algorithm name), the performance trace and the search-space positions. You can select runs on their metadata first and then load only the performance data you need.

```python
from iohinspector import DataManager
```

### Initialising the DataManager

`add_folder` adds data to a manager. It searches the folder recursively, so the whole `SO_Data` folder is added at once:

```python
manager = DataManager()
manager.add_folder("SO_Data")  # any format: a folder, a file or an archive
```

The `overview` has one row per run, to check that every run is there:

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

The attributes `algorithms` and `functions` list what the manager holds:

```python
manager.algorithms, manager.functions
```

```text
(('HillClimber', 'RandomSearch'), (1, 2))
```

### Selecting runs

`select` returns a new manager with the runs whose values are in the lists you give: `function_ids`, `algorithms`, `dimensions`, `instances`, or any other column of the overview by its name, such as `function_name=["Sphere"]`. Here, the runs on function 1:

```python
sphere = manager.select(function_ids=[1])
sphere.overview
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

`select(run_ids=...)` takes run ids from the overview's `run_id` column, so any polars filter on the overview can make a selection. Here, the runs on instance 3 of Sphere:

```python
import polars as pl

ids = manager.overview.filter(
    (pl.col("function_name") == "Sphere") & (pl.col("instance") == 3)
)["run_id"]
manager.select(run_ids=ids).overview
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

### Loading performance data

`load` reads the performance data of the selected runs into one polars DataFrame. With `monotonic=True`, each run keeps only the rows where its best-so-far value improved, and its last row: what best-so-far statistics need when every evaluation was logged. `include_meta_data=True` puts the overview's columns, such as the algorithm and the function, in front of every row; the metrics and plots need them. To add only some of these columns, name them in `include_columns`.

```python
df = manager.load(monotonic=True, include_meta_data=True)
df
```

```text
shape: (659, 24)
┌───────────┬───────────┬───────────┬───────────┬───┬───────────┬───────────┬───────────┬──────────┐
│ run_id    ┆ algorithm ┆ algorithm ┆ suite     ┆ … ┆ raw_y     ┆ x0        ┆ x1        ┆ is_final │
│ ---       ┆ _name     ┆ _info     ┆ ---       ┆   ┆ ---       ┆ ---       ┆ ---       ┆ ---      │
│ i64       ┆ ---       ┆ ---       ┆ str       ┆   ┆ f64       ┆ f64       ┆ f64       ┆ bool     │
│           ┆ str       ┆ str       ┆           ┆   ┆           ┆           ┆           ┆          │
╞═══════════╪═══════════╪═══════════╪═══════════╪═══╪═══════════╪═══════════╪═══════════╪══════════╡
│ 540160353 ┆ HillClimb ┆ algorithm ┆ unknown_s ┆ … ┆ 6.48164   ┆ 2.73956   ┆ -0.611216 ┆ false    │
│ 846934124 ┆ er        ┆ _info     ┆ uite      ┆   ┆           ┆           ┆           ┆          │
│ 7         ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│ 540160353 ┆ HillClimb ┆ algorithm ┆ unknown_s ┆ … ┆ 0.859438  ┆ 0.788525  ┆ -1.913395 ┆ false    │
│ 846934124 ┆ er        ┆ _info     ┆ uite      ┆   ┆           ┆           ┆           ┆          │
│ 7         ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│ 540160353 ┆ HillClimb ┆ algorithm ┆ unknown_s ┆ … ┆ 0.499489  ┆ 0.854556  ┆ -0.786154 ┆ false    │
│ 846934124 ┆ er        ┆ _info     ┆ uite      ┆   ┆           ┆           ┆           ┆          │
│ 7         ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│ 540160353 ┆ HillClimb ┆ algorithm ┆ unknown_s ┆ … ┆ 0.270076  ┆ 0.669694  ┆ -1.467083 ┆ false    │
│ 846934124 ┆ er        ┆ _info     ┆ uite      ┆   ┆           ┆           ┆           ┆          │
│ 7         ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│ 540160353 ┆ HillClimb ┆ algorithm ┆ unknown_s ┆ … ┆ 0.067913  ┆ 0.004184  ┆ -1.234922 ┆ false    │
│ 846934124 ┆ er        ┆ _info     ┆ uite      ┆   ┆           ┆           ┆           ┆          │
│ 7         ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│ …         ┆ …         ┆ …         ┆ …         ┆ … ┆ …         ┆ …         ┆ …         ┆ …        │
│ 249644327 ┆ RandomSea ┆ algorithm ┆ unknown_s ┆ … ┆ 11588.895 ┆ -1.834965 ┆ -3.193506 ┆ false    │
│ 733774992 ┆ rch       ┆ _info     ┆ uite      ┆   ┆ 202       ┆           ┆           ┆          │
│ 6         ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│ 249644327 ┆ RandomSea ┆ algorithm ┆ unknown_s ┆ … ┆ 5091.6591 ┆ 0.759433  ┆ -3.163454 ┆ false    │
│ 733774992 ┆ rch       ┆ _info     ┆ uite      ┆   ┆ 72        ┆           ┆           ┆          │
│ 6         ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│ 249644327 ┆ RandomSea ┆ algorithm ┆ unknown_s ┆ … ┆ 360.63767 ┆ 1.518457  ┆ -3.103699 ┆ false    │
│ 733774992 ┆ rch       ┆ _info     ┆ uite      ┆   ┆ 2         ┆           ┆           ┆          │
│ 6         ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│ 249644327 ┆ RandomSea ┆ algorithm ┆ unknown_s ┆ … ┆ 242.55011 ┆ 0.056313  ┆ -3.069003 ┆ false    │
│ 733774992 ┆ rch       ┆ _info     ┆ uite      ┆   ┆ 7         ┆           ┆           ┆          │
│ 6         ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
│ 249644327 ┆ RandomSea ┆ algorithm ┆ unknown_s ┆ … ┆ 242.55011 ┆ -0.03268  ┆ -0.282129 ┆ true     │
│ 733774992 ┆ rch       ┆ _info     ┆ uite      ┆   ┆ 7         ┆           ┆           ┆          │
│ 6         ┆           ┆           ┆           ┆   ┆           ┆           ┆           ┆          │
└───────────┴───────────┴───────────┴───────────┴───┴───────────┴───────────┴───────────┴──────────┘
```

## Step 2: Fixed-target and fixed-budget plots

The functions of `iohinspector.plots` draw common views of the data. Each returns the axes and the polars DataFrame it drew, `(ax, data)`, so you can check the numbers in a figure or draw them your own way, and each takes an `ax` argument for subplots and sizes.

A fixed-target plot shows the expected running time (ERT) to reach each target value. Filtering the loaded data on `function_id`, as here, is the same as selecting the function before loading:

```python
import iohinspector

ax, ert_sphere = iohinspector.plots.plot_single_function_fixed_target(
    df.filter(pl.col("function_id") == 1)
)
```

![Fixed-target plot on Sphere: the ERT of HillClimber (blue, solid, round markers) and RandomSearch (vermillion, dashed, square markers), from 1 to about 15,000 evaluations, against the target, from 100 down to 1e-4 with better targets to the right, both axes on log scales. For targets above about 3 RandomSearch needs slightly fewer evaluations; for harder targets HillClimber needs far fewer. RandomSearch reaches no target below about 0.005, where its line ends with its name; only HillClimber reaches the hardest targets.](../assets/tutorials/single-objective-17.png)

With `ax`, both functions go into one figure:

```python
import matplotlib.pyplot as plt

fig, axs = plt.subplots(2, 1, sharey=True, figsize=(6.4, 7), layout="constrained")
for ax, name in zip(axs, ["Sphere", "Ellipsoid"]):
    iohinspector.plots.plot_single_function_fixed_target(
        df.filter(pl.col("function_name") == name),
        ax=ax,
        plot_args={"title": f"Fixed target, {name}"},
    )
```

![Two fixed-target plots, one above the other, of the ERT of HillClimber (blue, solid) and RandomSearch (vermillion, dashed) against the target, better targets to the right, both axes on log scales, each line named at its end: Sphere, with targets from 100 to 1e-4, and Ellipsoid, with targets from 1e8 to about 0.6. On both functions RandomSearch is slightly faster for the easiest targets and HillClimber much faster for the harder ones, and only HillClimber reaches the hardest.](../assets/tutorials/single-objective-19.png)

A fixed-budget plot shows the best-so-far function value against the evaluations, by default the geometric mean over the runs:

```python
ax, values_sphere = iohinspector.plots.plot_single_function_fixed_budget(
    df.filter(pl.col("function_id") == 1)
)
```

![Fixed-budget plot on Sphere: the geometric mean over the runs of the best-so-far value of HillClimber (blue, solid) and RandomSearch (vermillion, dashed) against the evaluations, both on log scales, each named at the right end of its line. RandomSearch is lower for the first dozen evaluations; then HillClimber falls faster, to about 0.0013 at 1000 evaluations, against about 0.03 for RandomSearch.](../assets/tutorials/single-objective-21.png)

## Step 3: The empirical attainment function and the ECDF

The empirical attainment function (EAF) of a set of runs gives, for each budget and function value, the fraction of the runs that reached that value within that budget. `plot_eaf_single_objective` draws the EAF of all the runs it is given, so to compare the algorithms, draw one EAF per algorithm, here on Sphere:

```python
fig, axs = plt.subplots(1, 2, sharey=True, figsize=(10, 3.6), layout="constrained")
for ax, algorithm in zip(axs, manager.algorithms):
    iohinspector.plots.plot_eaf_single_objective(
        df.filter(pl.col("function_id") == 1, pl.col("algorithm_name") == algorithm),
        ax=ax,
        plot_args={"title": f"EAF of {algorithm} on Sphere"},
    )
```

![Two heat maps of the EAF on Sphere on one y axis, HillClimber on the left and RandomSearch on the right: the fraction of runs that reached each best-so-far value (y axis, about 3e-5 to 80, log scale) within each number of evaluations (x axis, 1 to 1000, log scale), in steps from light blue (few runs) to dark blue (all runs) and white for none, with a black step line for the median run. By 1000 evaluations HillClimber's attained region reaches down to about 6e-5 and its median run to about 0.003; RandomSearch's reach about 0.004 and 0.05.](../assets/tutorials/single-objective-23.png)

The ECDF sums up the runs over the functions: at each budget, the fraction of targets that the runs reached. `plot_ecdf` takes a continuum of targets on each function, log-spaced between the best and the worst value that any run found there, and averages over the runs and the functions, at 50 budgets. The fraction axis is linear, from 0 to 1:

```python
ax, ecdf = iohinspector.plots.plot_ecdf(df)
```

![ECDF of HillClimber (blue, solid, round markers) and RandomSearch (vermillion, dashed, square markers) over both functions: the fraction of (run, target) pairs reached, from 0 to 1, against the evaluations, from 1 to 1000 on a log scale, each line named at its right end. RandomSearch is slightly higher up to about 20 evaluations; then HillClimber rises faster and ends near 0.84, against about 0.68 for RandomSearch.](../assets/tutorials/single-objective-25.png)

## Step 4: Tables of running times and ECDF areas

The numbers behind the plots come from `iohinspector.metrics`. `aggregate_running_time` gives, per algorithm and target, the number of runs and of successful runs, the ERT, PAR-10 and statistics of the running times. Here, the ERT on Sphere at five targets, one column per algorithm; `inf` means that no run reached the target:

```python
from iohinspector import metrics

runtimes = metrics.aggregate_running_time(
    df.filter(pl.col("function_id") == 1), targets=[10.0, 1.0, 0.1, 0.01, 0.001]
)
runtimes.pivot(on="algorithm_name", index="raw_y", values="ERT").rename(
    {"raw_y": "target"}
)
```

```text
shape: (5, 3)
┌────────┬─────────────┬──────────────┐
│ target ┆ HillClimber ┆ RandomSearch │
│ ---    ┆ ---         ┆ ---          │
│ f64    ┆ f64         ┆ f64          │
╞════════╪═════════════╪══════════════╡
│ 0.001  ┆ 2696.0      ┆ inf          │
│ 0.01   ┆ 218.4       ┆ 3277.75      │
│ 0.1    ┆ 33.066667   ┆ 358.0        │
│ 1.0    ┆ 16.8        ┆ 49.8         │
│ 10.0   ┆ 7.6         ┆ 3.4          │
└────────┴─────────────┴──────────────┘
```

`get_ecdf_auc` sums up each algorithm's ECDF in one number, the area under it, normalised to [0, 1] and over both functions; larger is better:

```python
metrics.get_ecdf_auc(df)
```

```text
shape: (2, 3)
┌────────────────┬──────────┬─────────────┐
│ algorithm_name ┆ auc      ┆ n_restarted │
│ ---            ┆ ---      ┆ ---         │
│ str            ┆ f64      ┆ u32         │
╞════════════════╪══════════╪═════════════╡
│ HillClimber    ┆ 0.741722 ┆ 0           │
│ RandomSearch   ┆ 0.595145 ┆ 0           │
└────────────────┴──────────┴─────────────┘
```

## Step 5: Testing the difference

Is the difference between the algorithms more than chance? A statistical test needs one value per run. `get_aocc_sample` gives each run's AOCC (area over the convergence curve) up to a budget, in [0, 1], where larger is better. `get_ks_tests` then runs a one-sided Kolmogorov-Smirnov test for every ordered pair of algorithms, per function (`view`), with Holm's correction; `better` says whether the first algorithm is significantly better than the second, at the level `alpha` = 0.01:

```python
sample = metrics.get_aocc_sample(df, budgets=[1000])
tests = metrics.get_ks_tests(
    sample, value="aocc", view=["function_id"], higher_is_better=True
)
tests.select(
    "function_id", "algorithm_name", "algorithm_name_vs", "p_adjusted", "better"
).sort("function_id", "algorithm_name")
```

```text
shape: (4, 5)
┌─────────────┬────────────────┬───────────────────┬────────────┬────────┐
│ function_id ┆ algorithm_name ┆ algorithm_name_vs ┆ p_adjusted ┆ better │
│ ---         ┆ ---            ┆ ---               ┆ ---        ┆ ---    │
│ i32         ┆ str            ┆ str               ┆ f64        ┆ bool   │
╞═════════════╪════════════════╪═══════════════════╪════════════╪════════╡
│ 1           ┆ HillClimber    ┆ RandomSearch      ┆ 3.8680e-7  ┆ true   │
│ 1           ┆ RandomSearch   ┆ HillClimber       ┆ 1.0        ┆ false  │
│ 2           ┆ HillClimber    ┆ RandomSearch      ┆ 0.000006   ┆ true   │
│ 2           ┆ RandomSearch   ┆ HillClimber       ┆ 1.0        ┆ false  │
└─────────────┴────────────────┴───────────────────┴────────────┴────────┘
```

`get_block_tests` counts the same over the problems (the blocks): for each pair of algorithms, the share of the problems on which the first is significantly better than the second. For more algorithms and problems, the [statistics guide](https://iohinspector.readthedocs.io/en/latest/guide/statistics/) has rankings over the problems and the Deep Statistical Comparison.

```python
metrics.get_block_tests(sample, value="aocc", higher_is_better=True)
```

```text
shape: (2, 4)
┌────────────────┬───────────────────┬──────────────┬──────────┐
│ algorithm_name ┆ algorithm_name_vs ┆ share_better ┆ n_blocks │
│ ---            ┆ ---               ┆ ---          ┆ ---      │
│ str            ┆ str               ┆ f64          ┆ i64      │
╞════════════════╪═══════════════════╪══════════════╪══════════╡
│ HillClimber    ┆ RandomSearch      ┆ 1.0          ┆ 2        │
│ RandomSearch   ┆ HillClimber       ┆ 0.0          ┆ 2        │
└────────────────┴───────────────────┴──────────────┴──────────┘
```

## Step 6: Elo ratings

`plot_tournament_ranking` rates the algorithms with Elo ratings from a tournament: in each of 25 rounds, every pair of algorithms plays one game on each function, in which a value drawn at random from each algorithm's rows competes and the lower one wins. Give it each run's final value, the rows that `is_final` marks, so that every game is between the results of two runs; on all the rows, a game would compare any two values logged along the way. The plot puts the best rating on top; the line through each dot spans one rating deviation either side, too small to see here. The games are not seeded, so the ratings change a little from one call to the next.

```python
finals = df.filter(pl.col("is_final"))
ax, ratings = iohinspector.plots.plot_tournament_ranking(finals)
```

![Dot plot of the Elo ratings from the tournament on the final values, the best on top: HillClimber at about 1730 and RandomSearch at about 1270, each with a line for one rating deviation either side, a few points long and hidden by the dot.](../assets/tutorials/single-objective-35.png)

## Step 7: A figure for a paper

The plots so far are for exploring. For a paper, `iohinspector.figures` draws a figure from a `FigureSpec`: by default the BBOB-style ECDF of all the runs it is given, here one column wide in the LNCS (Springer) format, with a colour-blind safe palette and its own line style and marker for each algorithm. `render` returns the bytes of a PDF (the default), SVG, PNG or PGF file, to write to a file for your paper; here the PNG is shown with matplotlib. The [publication figures guide](https://iohinspector.readthedocs.io/en/latest/guide/figures/) shows the other figure kinds, several panels and styles.

```python
import io

from iohinspector.figures import FigureSpec, figure_size, render

spec = FigureSpec(venue="lncs", span="single")  # one column of an LNCS paper
png = render(spec, df, fmt="png")  # render(spec, df) gives the PDF

ax = plt.figure(figsize=figure_size(spec), dpi=spec.dpi).add_axes((0, 0, 1, 1))
ax.imshow(plt.imread(io.BytesIO(png)))
ax.axis("off");
```

![The publication ECDF in the LNCS format: the fraction of targets reached against log10 of the evaluations per dimension, a solid line with round markers for HillClimber and a dashed line with square markers for RandomSearch, each labelled at its right end. The two are close up to about 10 evaluations per dimension; then HillClimber rises faster and ends near 0.81, against about 0.65 for RandomSearch.](../assets/tutorials/single-objective-37.png)

## How the data was made (optional)

The data was made with IOHexperimenter's Python package, `ioh` (`pip install ioh`), which iohinspector does not need. The code below defines the two algorithms and runs each on the 15 instances of both functions, with a logger that writes the IOHexperimenter files. You do not need to run it: with its fixed seed it makes the same runs as those in `SO_Data`. To make them yourself, set `MAKE_DATA = True`; the runs go to a new folder, `my_SO_Data`. [IOHexperimenter's tutorial](https://github.com/IOHprofiler/IOHexperimenter/blob/master/example/tutorial.ipynb) explains its problems and loggers.

```python
import ioh
import numpy as np


class HillClimber:
    "A hill climber: a Gaussian step from the best point so far, kept if it is better"

    def __init__(self, n: int, sigma: float = 1.0, rng=None):
        self.n: int = n
        self.sigma: float = sigma
        self.rng = rng or np.random.default_rng()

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
    "Random search: points drawn uniformly within the bounds of the problem"

    def __init__(self, n: int, rng=None):
        self.n: int = n
        self.rng = rng or np.random.default_rng()

    def __call__(self, problem: ioh.problem.RealSingleObjective) -> None:
        for _ in range(self.n):
            problem(self.rng.uniform(problem.bounds.lb, problem.bounds.ub))


def run_experiment(algorithm, logger):
    "One run on each of instances 1 to 15 of the BBOB functions 1 and 2 in dimension 2"
    for fid in range(1, 3):
        for iid in range(1, 16):
            f = ioh.get_problem(fid, iid, 2)
            f.attach_logger(logger)
            algorithm(f)
            f.reset()
    logger.close()  # writes the .json files


MAKE_DATA = False  # True writes the runs to the folder my_SO_Data

if MAKE_DATA:
    rng = np.random.default_rng(42)
    logger = ioh.logger.Analyzer(
        root="my_SO_Data",  # the folder of the dataset
        folder_name="HC",  # the folder of this algorithm's runs in it
        algorithm_name="HillClimber",  # the algorithm's name in the data
        store_positions=True,  # log the search points (x0, x1) too
    )
    run_experiment(HillClimber(1000, 1, rng), logger)
    logger = ioh.logger.Analyzer(
        root="my_SO_Data",
        folder_name="RS",
        algorithm_name="RandomSearch",
        store_positions=True,
    )
    run_experiment(RandomSearch(1000, rng), logger)
```
