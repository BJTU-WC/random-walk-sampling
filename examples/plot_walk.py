"""Plot the synthetic grid and the sampled cells."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from random_walk_sampling import WalkSample


def plot_walk(walkable: np.ndarray, sample: WalkSample, output: Path) -> None:
    """Show sampled cells and a detail of the transit-only strip."""
    valid = sample.eligible_mask
    rows, cols = sample.row_col.T
    ids = sample.segment_ids
    starts = np.ones(ids.size, dtype=bool)
    starts[1:] = ids[1:] != ids[:-1]
    grid = np.where(~walkable, 1, np.where(valid, 0, 2))
    ink, teal, orange = "#142F43", "#007773", "#D14D16"
    obstacle, transit = "#C5D0DA", "#FFE9BE"
    palette = ListedColormap(["#F8FAFC", obstacle, transit])
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.95))
    fig.subplots_adjust(left=0.064, right=0.986, top=0.89, bottom=0.165, wspace=0.18)
    fig.patch.set_facecolor("white")
    # A square window in the synthetic scene includes the transit-only strip.
    zoom = (104, 64, 56)
    for ax, (x, y, size), title in zip(
        axes,
        [(0, 0, 200), zoom],
        ["Sampled grid", "Detail of the transit-only strip"],
        strict=True,
    ):
        ax.imshow(grid, cmap=palette, vmin=0, vmax=2, interpolation="nearest", origin="upper")
        # Only sampled cells appear in the result. Intermediate steps are omitted.
        ax.scatter(cols, rows, s=6 if size == 200 else 19, color=teal, linewidths=0, zorder=3)
        ax.scatter(
            cols[starts],
            rows[starts],
            s=58,
            color=orange,
            marker="D",
            edgecolors="white",
            linewidths=0.9,
            zorder=4,
        )
        pad = 4 if size == 200 else 0
        ax.set_xlim(x - 0.5 - pad, x + size - 0.5 + pad)
        ax.set_ylim(y + size - 0.5 + pad, y - 0.5 - pad)
        if size == 200:
            ax.set_xticks([0, 50, 100, 150, 199])
            ax.set_yticks([0, 50, 100, 150, 199])
        ax.set_title(title, loc="left", fontweight="bold", color=ink, pad=13, fontsize=13)
        ax.tick_params(colors="#475E70", labelsize=9, length=3)
        ax.set_xlabel("Column", color=ink, fontsize=10)
        ax.set_ylabel("Row", color=ink, fontsize=10)
        for spine in ax.spines.values():
            spine.set_color("#8F9EAB")

    x, y, width = zoom
    axes[0].add_patch(
        Rectangle(
            (x - 0.5, y - 0.5),
            width,
            width,
            fill=False,
            linestyle=(0, (4, 3)),
            linewidth=1.3,
            edgecolor=ink,
            zorder=5,
        )
    )
    fig.legend(
        handles=[
            Line2D([], [], marker="o", color=teal, markersize=7, lw=0, label="Sampled cell"),
            Line2D([], [], marker="D", color=orange, markersize=7, lw=0, label="Segment start"),
            Patch(facecolor=obstacle, label="Obstacle"),
            Patch(facecolor=transit, label="Transit only"),
        ],
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=10,
        labelcolor=ink,
        handlelength=1.25,
        columnspacing=2.5,
        bbox_to_anchor=(0.5, 0.012),
    )
    fig.savefig(output, dpi=150, bbox_inches="tight", pad_inches=0.13)
    plt.close(fig)
