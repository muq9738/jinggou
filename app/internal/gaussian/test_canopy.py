import unittest

import numpy as np

from detail import canopy_grid


class CanopyGrid(unittest.TestCase):
    def test_empty_and_small_masks(self):
        xy, pitch = canopy_grid(np.zeros((7, 9), bool))
        self.assertEqual(xy.shape, (2, 0))
        self.assertEqual(pitch.size, 0)
        xy, pitch = canopy_grid(np.eye(4, dtype=bool))
        self.assertEqual(pitch.size, 49 * 4)
        self.assertTrue(np.all(np.rint(xy[0]) == np.rint(xy[1])))
        np.testing.assert_allclose(pitch, 1 / 7)

    def test_one_more_cell_does_not_coarsen_the_whole_region(self):
        budget = 9000
        mask = np.zeros((32, 40), bool)
        counts = []
        for n in (999, 1000, 1001):
            mask.flat[:n] = True
            xy, pitch = canopy_grid(mask, budget)
            counts.append(len(pitch))
            self.assertLessEqual(len(pitch), budget)
            ids = np.ravel_multi_index(np.rint(xy).astype(int), mask.shape)
            areas = np.bincount(ids, weights=pitch**2, minlength=mask.size)
            np.testing.assert_allclose(areas, mask.ravel())
        self.assertLess(max(counts) - min(counts), 7)

    def test_disconnected_regions_are_represented(self):
        mask = np.zeros((60, 80), bool)
        mask[::3, 2::4] = True
        xy, pitch = canopy_grid(mask, 5725)
        cells = np.rint(xy).astype(int)
        np.testing.assert_array_equal(np.unique(cells.T, axis=0), np.argwhere(mask))
        self.assertLessEqual(len(pitch), 5725)
        with self.assertRaises(ValueError):
            canopy_grid(mask, 10)
