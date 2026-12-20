"""Biased random walks on an eight-connected grid."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

WALK_TARGET_SEGMENT_LEN = 190
WALK_MIN_SEGMENTS = 6
WALK_MAX_SEGMENTS = 22
WALK_CELL_BALANCE_POWER = 0.25
WALK_MIN_SEPARATION_M = 30.0
WALK_START_CANDIDATE_POOL = 32
WALK_WAYPOINT_REFRESH = 90
WALK_GOAL_BIAS = 3.4
WALK_HEADING_BIAS = 1.7
WALK_HARD_TURN_PENALTY = 0.60
WALK_COVERAGE_BIAS = 0.75
WALK_UNSEEN_BONUS = 2.4
WALK_BEST_STEP_PROB = 0.78
EPS = 1e-9


@dataclass(frozen=True, slots=True, eq=False)
class WalkSample:
    """Distinct sampled cells in visit order and their segment labels."""

    indices: NDArray[np.int64]
    segment_ids: NDArray[np.int64]
    sampled_mask: NDArray[np.bool_]
    eligible_mask: NDArray[np.bool_]

    @property
    def row_col(self) -> NDArray[np.int64]:
        """Zero-based row and column for each recorded cell."""
        return np.column_stack(np.unravel_index(self.indices, self.sampled_mask.shape))

    @property
    def actual_ratio(self) -> float:
        """Fraction of eligible cells sampled. Zero if no cells are eligible."""
        total = int(self.eligible_mask.sum())
        return self.indices.size / total if total else 0.0

    @property
    def n_segments(self) -> int:
        """Number of distinct nonempty segments, including singletons."""
        return int(np.unique(self.segment_ids).size)


def _binary_grid(data: ArrayLike, name: str) -> NDArray[np.bool_]:
    array = np.asarray(data)
    if array.ndim != 2 or not array.size:
        raise ValueError(f"{name} must be a nonempty 2-D grid")
    if array.dtype.kind not in "buif" or not np.all((array == 0) | (array == 1)):
        raise ValueError(f"{name} must contain only zeros and ones or booleans")
    return array.astype(bool, copy=False)


def _real(value: Real, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def sample_walk(
    walkable: ArrayLike,
    *,
    eligible: ArrayLike | None = None,
    ratio: float = 0.05,
    seed: int = 42,
    cell_size_m: float = 1.0,
) -> WalkSample:
    """Sample unique cells with a segmented, biased random walk.

    Args:
        walkable: Two-dimensional binary grid. True cells allow movement.
        eligible: Optional binary grid specifying where samples may be taken.
            Only walkable cells are eligible. By default all of them qualify.
        ratio: Target fraction of eligible cells, from zero to one.
        seed: Nonnegative seed for a local NumPy random generator.
        cell_size_m: Grid spacing in meters for the density and goal biases.

    Returns:
        Recorded cell indices in row-major numbering, segment labels and masks.
        Unrecorded steps are omitted. Full coverage returns all eligible cells
        in row-major order with a single segment ID.
    """
    free = _binary_grid(walkable, "walkable")
    valid = free.copy()
    if eligible is not None:
        allowed = _binary_grid(eligible, "eligible")
        if allowed.shape != free.shape:
            raise ValueError("eligible and walkable must have the same shape")
        valid &= allowed
    ratio = _real(ratio, "ratio")
    cell_size_m = _real(cell_size_m, "cell_size_m")
    if not 0 <= ratio <= 1:
        raise ValueError("ratio must be between 0 and 1")
    if cell_size_m <= 0:
        raise ValueError("cell_size_m must be positive")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")

    candidates = np.flatnonzero(valid).astype(np.int64, copy=False)
    n = candidates.size
    budget = min(n, max(1, round(ratio * n))) if ratio > 0 else 0
    if budget == 0 or budget == n:
        indices = candidates[:budget]
        segments = np.zeros(budget, dtype=np.int64)
    else:
        indices, segments = _walk(
            free, candidates, budget, np.random.default_rng(int(seed)), cell_size_m
        )
    sampled = np.zeros(free.shape, dtype=bool)
    sampled.flat[indices] = True
    return WalkSample(indices, segments, sampled, valid)


def _walk(
    free: NDArray[np.bool_],
    valid_idx: NDArray[np.int64],
    k: int,
    rng: np.random.Generator,
    res_m: float,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Choose starts, goals and local moves until the integer budget is met."""
    height, width = free.shape
    walkable = free.ravel()
    valid_set = np.zeros(free.size, dtype=bool)
    valid_set[valid_idx] = True
    rr, cc = np.divmod(np.arange(free.size, dtype=np.int64), width)

    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    n_segments = int(
        np.clip(
            math.ceil(float(k) / float(max(WALK_TARGET_SEGMENT_LEN, 1))),
            WALK_MIN_SEGMENTS,
            WALK_MAX_SEGMENTS,
        )
    )
    seg_target = int(max(30, math.ceil(float(k) / float(n_segments))))

    # Balance the sampling budget across coarse cells, including sparse regions.
    aspect = max(float(height), 1.0) / max(float(width), 1.0)
    grid_h = int(max(2, min(height, round(math.sqrt(max(n_segments, 1) * aspect)))))
    grid_w = int(max(2, min(width, math.ceil(float(n_segments) / max(float(grid_h), 1.0)))))
    cell_h = max(1, int(math.ceil(float(height) / float(grid_h))))
    cell_w = max(1, int(math.ceil(float(width) / float(grid_w))))
    cell_id = (rr // cell_h) * grid_w + (cc // cell_w)
    n_cells = int(grid_h * grid_w)
    cell_center_r = ((np.arange(n_cells) // grid_w).astype(np.float64) + 0.5) * float(cell_h)
    cell_center_c = ((np.arange(n_cells) % grid_w).astype(np.float64) + 0.5) * float(cell_w)

    valid_cell_count = np.bincount(cell_id[valid_idx], minlength=n_cells).astype(np.float64)
    nonempty_cells = np.flatnonzero(valid_cell_count > 0)
    balance = np.power(valid_cell_count[nonempty_cells], float(WALK_CELL_BALANCE_POWER))
    balance = balance / max(float(balance.sum()), EPS)
    cell_target = np.zeros((n_cells,), dtype=np.float64)
    cell_target[nonempty_cells] = np.maximum(1.0, balance * float(k))

    cell_to_valid: dict[int, np.ndarray] = {}
    for cid in nonempty_cells:
        cell_to_valid[int(cid)] = valid_idx[cell_id[valid_idx] == int(cid)]

    obs: list[int] = []
    obs_segment_id: list[int] = []
    obs_seen = np.zeros((free.size,), dtype=bool)
    obs_grid = np.zeros((height, width), dtype=np.uint8)
    # These undirected step constraints persist across segment restarts.
    used_steps: set[tuple[int, int]] = set()
    cell_obs_count = np.zeros((n_cells,), dtype=np.float64)
    sep_cells = int(max(2, math.ceil(float(WALK_MIN_SEPARATION_M) / max(float(res_m), EPS))))

    def step_key(a: int, b: int) -> tuple[int, int]:
        return (a, b) if a <= b else (b, a)

    def step_allowed(a: int, b: int) -> bool:
        if step_key(a, b) in used_steps:
            return False
        r0, c0 = divmod(a, width)
        r1, c1 = divmod(b, width)
        # The other diagonal through the same unit square would cross this step.
        if r0 != r1 and c0 != c1:
            return step_key(r0 * width + c1, r1 * width + c0) not in used_steps
        return True

    def local_obs_count(nid: int, radius: int = sep_cells) -> int:
        r0 = int(rr[nid])
        c0 = int(cc[nid])
        r1 = max(0, r0 - radius)
        r2 = min(height, r0 + radius + 1)
        c1 = max(0, c0 - radius)
        c2 = min(width, c0 + radius + 1)
        return int(obs_grid[r1:r2, c1:c2].sum())

    def spread_weight(nid: int) -> float:
        return 1.0 / (1.0 + float(local_obs_count(nid)))

    def add_obs(nid: int, segment_id: int) -> bool:
        if valid_set[nid] and not obs_seen[nid]:
            obs.append(int(nid))
            obs_segment_id.append(int(segment_id))
            obs_seen[nid] = True
            obs_grid[int(rr[nid]), int(cc[nid])] = 1
            cell_obs_count[int(cell_id[nid])] += 1.0
            return True
        return False

    def choose_spread_out(pool: np.ndarray) -> int:
        if pool.size > WALK_START_CANDIDATE_POOL:
            pool = rng.choice(pool, size=WALK_START_CANDIDATE_POOL, replace=False)
        weights = np.asarray([spread_weight(int(nid)) for nid in pool], dtype=np.float64)
        weights = weights / max(float(weights.sum()), EPS)
        return int(rng.choice(pool, p=weights))

    # Favor undersampled regions, then starts with few sampled neighbors.
    def choose_start() -> int:
        score = (cell_target[nonempty_cells] + 1.0) / (cell_obs_count[nonempty_cells] + 1.0)
        score = np.maximum(score, 0.0)
        if not np.isfinite(score).all() or float(score.sum()) <= 0.0:
            return int(rng.choice(valid_idx))
        order = np.argsort(-score)
        top = nonempty_cells[order[: max(1, min(8, order.size))]]
        top_score = score[order[: max(1, min(8, order.size))]]
        top_score = top_score / max(float(top_score.sum()), EPS)
        for _ in range(12):
            cid = int(rng.choice(top, p=top_score))
            members = cell_to_valid[cid]
            unseen = members[~obs_seen[members]]
            if unseen.size > 0:
                return choose_spread_out(unseen)
        remaining = valid_idx[~obs_seen[valid_idx]]
        return choose_spread_out(remaining)

    # A goal biases local steps. Reaching it does not itself end a segment.
    def choose_goal(cur: int) -> tuple[float, float]:
        score = (cell_target[nonempty_cells] + 1.0) / (cell_obs_count[nonempty_cells] + 1.0)
        score = np.maximum(score.astype(np.float64), 0.0)
        cur_cell = int(cell_id[cur])
        dist = np.sqrt(
            (cell_center_r[nonempty_cells] - float(rr[cur])) ** 2
            + (cell_center_c[nonempty_cells] - float(cc[cur])) ** 2
        )
        dist = dist / max(float(math.sqrt(height * height + width * width)), EPS)
        score *= 0.35 + dist
        score[nonempty_cells == cur_cell] *= 0.15
        if not np.isfinite(score).all() or float(score.sum()) <= 0.0:
            cid = int(rng.choice(nonempty_cells))
        else:
            order = np.argsort(-score)
            top = nonempty_cells[order[: max(1, min(12, order.size))]]
            top_score = score[order[: max(1, min(12, order.size))]]
            top_score = top_score / max(float(top_score.sum()), EPS)
            cid = int(rng.choice(top, p=top_score))

        members = cell_to_valid[cid]
        unseen = members[~obs_seen[members]]
        pool = unseen if unseen.size > 0 else members
        goal = choose_spread_out(pool)
        return float(rr[goal]), float(cc[goal])

    max_total_steps = max(1000, k * 120)
    steps_done = 0
    segment_id = 0
    while len(obs) < k and steps_done < max_total_steps:
        cur = choose_start()
        prev_dir: tuple[int, int] | None = None
        goal_r, goal_c = choose_goal(cur)
        seg_added = 0
        seg_steps = 0
        seg_step_limit = max(120, seg_target * 6)
        while (
            len(obs) < k
            and seg_added < seg_target
            and seg_steps < seg_step_limit
            and steps_done < max_total_steps
        ):
            if add_obs(cur, segment_id):
                seg_added += 1
            if seg_steps > 0 and (seg_steps % WALK_WAYPOINT_REFRESH == 0):
                goal_r, goal_c = choose_goal(cur)

            cand: list[tuple[int, tuple[int, int], float]] = []
            r0 = int(rr[cur])
            c0 = int(cc[cur])
            cur_goal_dist = math.sqrt((float(r0) - goal_r) ** 2 + (float(c0) - goal_c) ** 2)
            if seg_steps > 10 and cur_goal_dist <= max(12.0, 60.0 / max(float(res_m), EPS)):
                goal_r, goal_c = choose_goal(cur)
                cur_goal_dist = math.sqrt((float(r0) - goal_r) ** 2 + (float(c0) - goal_c) ** 2)
            for dy, dx in offsets:
                r1, c1 = r0 + dy, c0 + dx
                if r1 < 0 or r1 >= height or c1 < 0 or c1 >= width:
                    continue
                nid = r1 * width + c1
                if not walkable[nid]:
                    continue
                if obs_seen[nid]:
                    continue
                if not step_allowed(cur, nid):
                    continue
                cid = int(cell_id[nid])
                coverage_score = (cell_target[cid] + 1.0) / (cell_obs_count[cid] + 1.0)
                score = 1.0 + float(WALK_COVERAGE_BIAS) * coverage_score
                if valid_set[nid]:
                    score *= float(WALK_UNSEEN_BONUS)
                if prev_dir is not None:
                    prev_norm = math.sqrt(
                        float(prev_dir[0] * prev_dir[0] + prev_dir[1] * prev_dir[1])
                    )
                    cur_norm = math.sqrt(float(dy * dy + dx * dx))
                    cos_turn = float(prev_dir[0] * dy + prev_dir[1] * dx) / max(
                        prev_norm * cur_norm, EPS
                    )
                    score *= math.exp(float(WALK_HEADING_BIAS) * cos_turn)
                    if cos_turn < 0.25:
                        score *= float(WALK_HARD_TURN_PENALTY)
                    if (dy, dx) == prev_dir:
                        score *= 1.35
                    if (dy, dx) == (-prev_dir[0], -prev_dir[1]):
                        score *= 0.02
                next_goal_dist = math.sqrt((float(r1) - goal_r) ** 2 + (float(c1) - goal_c) ** 2)
                progress = (cur_goal_dist - next_goal_dist) / max(cur_goal_dist, 1.0)
                score *= math.exp(float(np.clip(progress, -0.5, 0.5)) * float(WALK_GOAL_BIAS))
                score *= spread_weight(nid)
                cand.append((nid, (dy, dx), float(max(score, EPS))))
            if not cand:
                break
            probs = np.asarray([x[2] for x in cand], dtype=np.float64)
            probs = probs / max(float(probs.sum()), EPS)
            if float(rng.random()) < float(WALK_BEST_STEP_PROB):
                j = int(np.argmax(probs))
            else:
                j = int(rng.choice(len(cand), p=probs))
            next_cur, next_dir = cand[j][0], cand[j][1]
            used_steps.add(step_key(cur, next_cur))
            cur, prev_dir = next_cur, next_dir
            seg_steps += 1
            steps_done += 1
        segment_id += 1

    # Any shortfall after the global step cap is filled by singleton segments.
    if len(obs) < k:
        for _ in range(k - len(obs)):
            remaining = valid_idx[~obs_seen[valid_idx]]
            if remaining.size <= 0:
                break
            rem_cells = cell_id[remaining]
            score = (cell_target[rem_cells] + 1.0) / (cell_obs_count[rem_cells] + 1.0)
            score = score.astype(np.float64)
            spread = np.asarray([spread_weight(int(nid)) for nid in remaining], dtype=np.float64)
            score *= spread
            score = score / max(float(score.sum()), EPS)
            nid = int(rng.choice(remaining, p=score))
            if add_obs(nid, segment_id):
                segment_id += 1
    obs_arr = np.asarray(obs[:k], dtype=np.int64)
    seg_arr = np.asarray(obs_segment_id[:k], dtype=np.int64)
    return obs_arr, seg_arr
