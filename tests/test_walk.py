"""Tests for segmented random walks on binary grids."""

import unittest

import numpy as np
from numpy.testing import assert_array_equal

from random_walk_sampling import sample_walk


class SamplingTests(unittest.TestCase):
    def setUp(self):
        r, c = np.indices((40, 75))
        self.blocked = (r % 11 < 4) & (c % 13 < 7)
        self.eligible = (r < 18) | (r > 20)

    def test_budget_masks_and_order(self):
        expected = self.eligible & ~self.blocked
        for p in (0.05, 0.10, 0.20, 0.40):
            with self.subTest(ratio=p):
                s = sample_walk(
                    ~self.blocked, eligible=self.eligible, ratio=p, seed=30, cell_size_m=5
                )
                k = round(p * int(expected.sum()))
                self.assertEqual(len(s.indices), k)
                self.assertEqual(len(np.unique(s.indices)), k)
                self.assertEqual(s.sampled_mask.sum(), k)
                self.assertEqual(s.segment_ids.shape, (k,))
                self.assertEqual(s.indices.dtype, np.int64)
                self.assertEqual(s.segment_ids.dtype, np.int64)
                self.assertEqual(s.sampled_mask.dtype, np.bool_)
                self.assertEqual(s.actual_ratio, k / int(expected.sum()))
                self.assertTrue(np.all(s.sampled_mask.flat[s.indices]))
                self.assertFalse(np.any(s.sampled_mask & ~expected))
                assert_array_equal(s.eligible_mask, expected)
                assert_array_equal(s.row_col[:, 0] * expected.shape[1] + s.row_col[:, 1], s.indices)
                self.assertTrue(np.all(np.diff(s.segment_ids) >= 0))

    def test_local_seed_and_no_input_mutation(self):
        walkable = ~self.blocked
        original = walkable.copy()
        labels = self.eligible.copy()
        first = sample_walk(walkable, eligible=self.eligible, seed=2026)
        other = sample_walk(walkable, eligible=self.eligible, seed=7)
        again = sample_walk(walkable, eligible=self.eligible, seed=2026)
        assert_array_equal(first.indices, again.indices)
        assert_array_equal(first.segment_ids, again.segment_ids)
        self.assertFalse(np.array_equal(first.indices, other.indices))
        assert_array_equal(original, walkable)
        assert_array_equal(labels, self.eligible)

    def test_rounding_ties_and_minimum(self):
        for n, expected in [(1, 1), (10, 1), (30, 2), (50, 2), (51, 3)]:
            with self.subTest(count=n):
                self.assertEqual(sample_walk(np.ones((1, n))).indices.size, expected)

    def test_no_observations(self):
        for free, ratio in [(~self.blocked, 0.0), (np.zeros((4, 4)), 0.05)]:
            s = sample_walk(free, ratio=ratio)
            self.assertEqual((s.actual_ratio, s.n_segments), (0.0, 0))
            self.assertEqual(s.row_col.shape, (0, 2))

    def test_full_budget_shortcut(self):
        s = sample_walk(~self.blocked, ratio=1.0)
        assert_array_equal(s.indices, np.flatnonzero(~self.blocked))
        assert_array_equal(s.segment_ids, np.zeros_like(s.indices))

    def test_isolated_nodes_restart_as_singletons(self):
        grid = np.ones((23, 23), dtype=bool)
        grid[::2, ::2] = False
        s = sample_walk(~grid, ratio=0.25)
        self.assertEqual(s.indices.size, 36)
        self.assertEqual(s.n_segments, 36)

    def test_steps_on_fully_eligible_grid(self):
        s = sample_walk(~self.blocked, ratio=0.15)
        same = np.diff(s.segment_ids) == 0
        steps = np.abs(np.diff(s.row_col, axis=0)).max(axis=1)
        self.assertTrue(np.all(steps[same] == 1))
        self.assertGreater(s.n_segments, 1)
        self.assertLessEqual(np.max(np.bincount(s.segment_ids)), max(30, -(-len(s.indices) // 6)))

    def test_invalid_arguments(self):
        for grid in ([1, 0], np.zeros((2, 0)), [[-1, 1]], [[np.nan]], [["yes"]]):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                sample_walk(grid)
        for kwargs in (
            {"ratio": -0.1},
            {"ratio": 1.01},
            {"ratio": np.nan},
            {"ratio": True},
            {"cell_size_m": 0},
            {"cell_size_m": np.inf},
            {"seed": -1},
            {"seed": 1.5},
            {"eligible": np.zeros((5, 5))},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                sample_walk(~self.blocked, **kwargs)

    def test_walkable_cells_can_be_excluded_from_sampling(self):
        free = np.ones((35, 60), dtype=bool)
        free[8:12, 20:30] = False
        eligible = np.ones_like(free)
        eligible[:, 10:17] = False
        s = sample_walk(free, eligible=eligible, ratio=0.15)
        self.assertFalse(s.sampled_mask[:, 10:17].any())
        self.assertFalse(s.sampled_mask[8:12, 20:30].any())
        self.assertEqual(s.indices.size, round(0.15 * int((eligible & free).sum())))

    def test_absent_and_empty_eligibility(self):
        free = np.ones((10, 20), dtype=bool)
        self.assertEqual(sample_walk(free).indices.size, 10)
        self.assertEqual(sample_walk(free, eligible=~free).indices.size, 0)

    def test_no_diagonal_crossings_or_reused_steps(self):
        s = sample_walk(np.ones((48, 48), dtype=bool), ratio=0.4, seed=37)
        steps = set()
        for i in range(1, len(s.indices)):
            if s.segment_ids[i] != s.segment_ids[i - 1]:
                continue
            a, b = map(int, s.indices[i - 1 : i + 1])
            r, c = divmod(a, 48)
            u, v = divmod(b, 48)
            self.assertNotIn(tuple(sorted((a, b))), steps)
            if r != u and c != v:
                self.assertNotIn(tuple(sorted((r * 48 + v, u * 48 + c))), steps)
            steps.add(tuple(sorted((a, b))))
