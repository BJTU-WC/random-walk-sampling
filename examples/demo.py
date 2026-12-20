"""Generate a grid, run a walk and optionally save a plot or sample arrays."""

import argparse
from pathlib import Path

import numpy as np

from random_walk_sampling import sample_walk


def make_grid() -> tuple[np.ndarray, np.ndarray]:
    """Create a fixed grid of obstacles and a strip that only permits transit."""
    rng = np.random.default_rng(7)
    walkable = np.ones((200, 200), dtype=bool)
    for row in range(5, 185, 24):
        for col in range(5, 185, 24):
            if 84 < col < 110 or rng.random() < 0.12:
                continue
            height, width = rng.integers(10, 19, size=2)
            walkable[row : row + height, col : col + width] = False
    eligible = walkable.copy()
    eligible[85:93, 13:187] = False
    return walkable, eligible


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratio", type=float, default=0.05, help="fraction of eligible cells")
    parser.add_argument("--seed", type=int, default=42, help="nonnegative walk seed")
    parser.add_argument("--save", action="store_true", help="write outputs/walk.npz")
    parser.add_argument("--plot", action="store_true", help="write outputs/example.png")
    args = parser.parse_args()
    free, eligible = make_grid()
    try:
        sample = sample_walk(
            free, eligible=eligible, ratio=args.ratio, seed=args.seed, cell_size_m=5
        )
    except ValueError as exc:
        parser.error(str(exc))

    print(f"Eligible cells: {sample.eligible_mask.sum()}")
    print(f"Sampled cells: {len(sample.indices)} ({sample.actual_ratio:.4%})")
    print(f"Segments: {sample.n_segments}")
    if not (args.plot or args.save):
        return
    folder = Path("outputs")
    folder.mkdir(exist_ok=True)
    if args.save:
        np.savez_compressed(
            folder / "walk.npz",
            walkable=free,
            eligible_mask=sample.eligible_mask,
            sampled_mask=sample.sampled_mask,
            indices=sample.indices,
            segment_ids=sample.segment_ids,
            row_col=sample.row_col,
            ratio=args.ratio,
            seed=str(args.seed),
            cell_size_m=5,
        )
    if args.plot:
        try:
            from plot_walk import plot_walk
        except ModuleNotFoundError as exc:
            if exc.name != "matplotlib":
                raise
            parser.error("Install the plot extra with python -m pip install '.[plot]'")
        plot_walk(free, sample, folder / "example.png")


if __name__ == "__main__":
    main()
