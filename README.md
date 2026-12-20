# Random walk sampling on grids

[中文说明](README.zh-CN.md) · [Source code](src/random_walk_sampling/walk.py) · [Example](examples/demo.py)

Sample distinct cells on a 2D grid using a segmented, biased random walk. Two masks let you choose where the walk can move and where it can collect samples. The result preserves sampling order and segment boundaries.

![A walk on a grid with obstacles and a magnified area where movement is allowed but sampling is disabled.](docs/example.png)

The example uses a synthetic 200 × 200 grid. Orange diamonds mark segment starts. The walk can cross the yellow strip without collecting samples there. The right panel shows the area inside the dashed square.

## Quick start

Use Python 3.11 or later. From the project root, install the package and run the example.

```bash
python -m pip install ".[plot]"
python examples/demo.py --ratio 0.05 --seed 42 --plot --save
```

The example runs locally and creates the grid in memory. With Python 3.12 and NumPy 2.3.5, this command produced the following output.

```text
Eligible cells: 29138
Sampled cells: 1457 (5.0003%)
Segments: 9
```

- `--plot` writes the figure to `outputs/example.png`.
- `--save` writes the sample arrays and settings to `outputs/walk.npz`.
- Running again with the same flags replaces those example files.

For a NumPy-only installation, use `python -m pip install .` and run `python examples/demo.py` without `--plot`.

## Sample your own grid

The following grid contains 8,000 cells. A 400-cell obstacle blocks movement, and a separate 400-cell strip allows transit only. The remaining 7,200 eligible cells give a budget of 360 samples at 5%.

```python
import numpy as np
from random_walk_sampling import sample_walk

walkable = np.ones((80, 100), dtype=bool)
walkable[20:40, 30:50] = False

eligible = walkable.copy()
eligible[50:54, :] = False

sample = sample_walk(walkable, eligible=eligible, ratio=0.05, seed=42, cell_size_m=5)
assert sample.indices.size == 360
assert np.unique(sample.indices).size == 360
assert not sample.sampled_mask[50:54].any()

print(sample.row_col[:5])
print(sample.segment_ids[:5])
```

### Inputs

| Argument | Default | Meaning |
| --- | --- | --- |
| `walkable` | Required | 2D binary mask. A true cell allows movement. |
| `eligible` | All walkable cells | Optional mask of the same shape. A cell must be both walkable and eligible to count. |
| `ratio` | `0.05` | Target fraction of eligible cells, in the interval [0, 1]. |
| `seed` | `42` | Nonnegative integer for a local NumPy random generator. |
| `cell_size_m` | `1.0` | Grid spacing in meters, used to scale density and goal distances. |

Both masks accept booleans or numeric zeros and ones. To repeat a run, keep the masks, arguments and NumPy version fixed.

### Outputs

`sample_walk` returns a `WalkSample`. For a grid of shape `(H, W)`, cell IDs start at zero and follow the rule `row * W + column`.

| Attribute | Meaning |
| --- | --- |
| `indices` | Flat IDs of distinct sampled cells in visit order |
| `row_col` | Corresponding row and column pairs, one pair per sample |
| `segment_ids` | Segment label for each entry of `indices` |
| `sampled_mask` | Boolean grid of recorded cells |
| `eligible_mask` | Intersection of the movement and sampling masks |
| `actual_ratio` | Recorded count divided by eligible count, or zero for an empty eligible set |
| `n_segments` | Number of nonempty segments, including singletons |

Use `sample.row_col[sample.segment_ids == 0]` to select the first segment. The output contains only sampled positions. Two consecutive records can be several cells apart if the walk crossed a transit-only area.

## How the walk works

1. **Set the budget.** For a positive ratio and `N` eligible cells, the target is `min(N, max(1, round(ratio * N)))`. Python rounds ties to the nearest even integer. A zero ratio or an empty eligible set returns no samples.
2. **Start a segment.** Select an unsampled eligible cell, favoring regions with fewer samples relative to their allocation. The starting cell counts toward the budget.
3. **Choose a move.** Score the eight neighboring cells by heading, coverage, local sample density and progress toward a temporary goal. Exclude obstacles, previously sampled cells, reused steps and crossings of prior diagonal steps. With probability 0.78, select the best move. Otherwise, draw from all admissible moves in proportion to their scores.
4. **Restart as needed.** A segment ends when it reaches its sample quota or step limit, or when no move remains. The sampled set persists across restarts. If the global step limit is reached, the sampler fills the remaining budget with distinct eligible cells, each in a one-cell segment.

When rounding gives full coverage, the function returns every eligible cell in row-major order with one segment label. This ordering can include gaps. The [implementation](src/random_walk_sampling/walk.py) lists the walk parameters and stopping rules.

## Tests

```bash
python -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)
