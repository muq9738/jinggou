"""Synthetic calibrated cameras, no survey or reference assets required."""
import gc
import unittest
import weakref
from unittest import mock

import numpy as np

import stereo


def camera(x):
    return stereo.View(str(x), np.array([x, 0., 0.]), np.eye(3),
                       np.array([[120., 0, 79.5], [0, 120., 59.5], [0, 0, 1.]]),
                       (160, 120), set(range(60)))


def depth(pair, x, z=10):
    return stereo.Depth(pair, np.array([x, 0., 0.]), np.eye(3), 100., 40., 40.,
                        np.full((80, 80), z, dtype='f'), np.full((20, 20, 3), 127, np.uint8), 1.)


def reconstruct_reference_neighbours(count, wide=False):
    """Reproduce the former per-source overlap sort using only indices."""
    centers = np.arange(count, dtype=float) * .75
    keep = 12 if wide else 8
    result = []
    for source in range(count):
        others = [index for index in range(count) if index != source]
        others.sort(
            key=lambda index: 1. / (1. + abs(centers[source] - centers[index]) / 4.),
            reverse=True,
        )
        result.append(others[:keep])
    return result


class TestStereo(unittest.TestCase):
    def test_rectification_keeps_correspondences_on_same_row(self):
        a, b = camera(0), camera(2)
        b.center += [0, .5, .1]
        pts = np.random.default_rng(4).uniform([-2, -2, 9], [2, 2, 12], size=(60, 3))
        R, baseline, f, cx, cy, w, h, low, bins = stereo.rectify(a, b, pts, 160)
        pa, pb = [(pts - view.center) @ R.T for view in (a, b)]
        qa, qb = [p[:, :2] / p[:, 2:] * f for p in (pa, pb)]
        np.testing.assert_allclose(qa[:, 1], qb[:, 1], atol=1e-8)
        disparity = qa[:, 0] - qb[:, 0]
        np.testing.assert_allclose(f * baseline / disparity, pa[:, 2])
        self.assertTrue(np.all((low < disparity) & (disparity < low + bins)))

    def test_no_repeated_pairs_or_zero_baselines(self):
        pts = np.tile([0., 0., 10.], (60, 1))
        views = {1: camera(0), 2: camera(0), 3: camera(2), 4: camera(4)}
        pairs = stereo.choose_pairs(views, pts)
        self.assertTrue(pairs)
        self.assertNotIn((1, 2), pairs)
        self.assertEqual(len(pairs), len(set(map(frozenset, pairs))))
        views[3].tracks.clear()
        self.assertFalse(any(3 in pair for pair in stereo.choose_pairs(views, pts)))

    def test_occlusion_does_not_vote_for_background(self):
        src = depth((1, 2), 0)
        other = depth((2, 3), 1)
        blocker = depth((3, 4), -1, 6)
        self.assertFalse(len(stereo.consistency(src, [blocker])))
        samples = stereo.consistency(src, [other, blocker])
        self.assertGreater(len(samples), 100)
        np.testing.assert_allclose(samples[:, 2:5], np.tile([10., 2., 0.], (len(samples), 1)))
        np.testing.assert_allclose(samples[:, 5:], 127)

    def test_invalid_depths_never_vote(self):
        for bad in (0, -1, np.nan, np.inf):
            src = depth((1, 2), 0)
            other = depth((2, 3), 1, bad)
            self.assertFalse(len(stereo.consistency(src, [other])))
            self.assertFalse(len(stereo.consistency(other, [src])))
        # Even in near-degenerate camera arrangements, 0 means no depth.
        near = depth((2, 3), 0, 0)
        near.center[2] = 9.99
        self.assertFalse(len(stereo.consistency(src, [near])))

    def test_voxels_retain_most_supported_observation_then_lowest_scatter(self):
        pts = np.array([[0., 0., 0., 2., 0.01], [.02, 0., 0., 5., .04],
                        [.05, 0., 0., 5., .02], [5., 5., 5., 3., .09]])
        result = stereo.compact(pts, .1, 100)
        np.testing.assert_allclose(result, pts[[2, 3]])
        self.assertEqual(len(stereo.compact(pts, .1, 1)), 1)

    def test_blank_images_cannot_create_a_surface(self):
        try:
            import cv2 as cv
        except ImportError:
            self.skipTest('optional OpenCV unavailable')
        cv.setNumThreads(1)
        pts = np.tile([0., 0., 10.], (60, 1))
        blank = np.full((120, 160, 3), 100, np.uint8)
        result = stereo.stereo_pair({0: camera(0), 1: camera(2)}, (0, 1), pts,
                                    lambda name: blank, 160, cv)
        self.assertFalse(result.z.any())

    def test_reconstructs_metric_depth_from_two_shifted_textures(self):
        try:
            import cv2 as cv
        except ImportError:
            self.skipTest('optional OpenCV unavailable')
        cv.setNumThreads(1)
        rng = np.random.default_rng(2)
        left = rng.integers(30, 225, size=(120, 160, 3), dtype=np.uint8)
        # f=120 px, baseline=2 m and disparity=24 px imply exactly 10 m.
        right = np.zeros_like(left)
        right[:, :-24] = left[:, 24:]
        views = {0: camera(0), 1: camera(2)}
        photos = {views[0].name: left, views[1].name: right}
        xyz = np.tile([0., 0., 10.], (60, 1))
        for wide in (False, True):
            result = stereo.stereo_pair(views, (0, 1), xyz, photos.__getitem__, 160, cv, wide)
            depths = result.z[result.z > 0]
            self.assertGreater(len(depths), 5000)
            self.assertLess(np.percentile(np.abs(depths - 10.), 95), .12)

    def test_wide_observations_do_not_duplicate_support_or_geometry(self):
        # An exact second observation must not be fused into new evidence.
        from test_export import vertices
        pts = np.random.default_rng(8).normal(size=(120, 3)).astype('f')
        samples = np.column_stack((pts, np.full((120, 5), [3, .01, 127, 127, 127])))
        report = {'stereo': {}, 'wideStereo': {}}
        data = vertices(2)
        stereo.fill_gaps(data, samples, pts, report, samples.copy())
        self.assertEqual(report['wideStereo']['additionalSamples'], 0)

    def _run_reconstruct_order_case(self, count):
        """Exercise reconstruct with fake depth maps, preserving no image I/O."""
        try:
            import cv2
        except ImportError:
            self.skipTest('optional OpenCV unavailable')

        pairs = [(1000 + index, 2000 + index) for index in range(count)]
        pair_index = {pair: index for index, pair in enumerate(pairs)}
        centers = np.arange(count, dtype=float) * .75
        points = np.column_stack((np.linspace(0., 10., 100),
                                  np.zeros(100), np.full(100, 100.)))
        expected_neighbours = reconstruct_reference_neighbours(count)
        last_use = list(range(count))
        for source, selected in enumerate(expected_neighbours):
            for index in selected:
                last_use[index] = max(last_use[index], source)
        release_at = [set() for _ in range(count)]
        for source, selected in enumerate(expected_neighbours):
            for index in [source, *selected]:
                if last_use[index] == source:
                    release_at[source].add(index)

        weak_depths = {}
        observed_neighbours = []
        expected_rows = []

        def fake_cameras(_model):
            return {}, points

        def fake_choose_pairs(_views, _xyz, limit=52):
            self.assertEqual(limit, 52)
            return pairs

        def fake_stereo_pair(_views, pair, _xyz, _load, _width, _cv, _wide=False):
            index = pair_index[pair]
            value = depth(pair, centers[index], z=10.)
            weak_depths[index] = weakref.ref(value)
            return value

        def fake_consistency(source, neighbours):
            turn = len(observed_neighbours)
            if turn:
                gc.collect()
                self.assertTrue(all(weak_depths[index]() is None
                                    for index in release_at[turn - 1]))
            source_index = pair_index[source.pair]
            selected = [pair_index[value.pair] for value in neighbours]
            observed_neighbours.append((source_index, selected))
            rows = []
            for rank, index in enumerate([source_index, *selected]):
                rows.append([source_index, index, rank, 2 + rank, .01 + rank * .001,
                             20 + source_index, 30 + index, 40 + rank])
            return np.asarray(rows, dtype='<f4')

        def identity_compact(samples, _spacing, _budget):
            return samples

        with mock.patch.object(stereo, 'cameras', new=fake_cameras), \
             mock.patch.object(stereo, 'choose_pairs', new=fake_choose_pairs), \
             mock.patch.object(stereo, 'stereo_pair', new=fake_stereo_pair), \
             mock.patch.object(stereo, 'consistency', new=fake_consistency), \
             mock.patch.object(stereo, 'compact', new=identity_compact):
            report = {'stereo': {}}
            result = stereo.reconstruct(None, '.', report)

        expected_calls = [(source, selected)
                          for source, selected in enumerate(expected_neighbours)]
        self.assertEqual(observed_neighbours, expected_calls)
        for source, selected in expected_calls:
            for rank, index in enumerate([source, *selected]):
                expected_rows.append([source, index, rank, 2 + rank, .01 + rank * .001,
                                      20 + source, 30 + index, 40 + rank])
        expected = np.asarray(expected_rows, dtype='<f4')
        np.testing.assert_array_equal(result, expected)
        self.assertEqual(result.dtype, np.dtype('<f4'))
        self.assertEqual(report['stereo']['consistentPixels'], len(expected))
        self.assertEqual(report['stereo']['samples'], len(expected))
        self.assertTrue(np.isfinite(result).all())
        gc.collect()
        self.assertTrue(all(reference() is None for reference in weak_depths.values()))

    def test_reconstruct_dense_overlap_keeps_old_neighbour_order_and_releases(self):
        # More than eight maps exercises the bounded dense-neighbour branch.
        self._run_reconstruct_order_case(15)

    def test_reconstruct_narrow_overlap_keeps_old_neighbour_order_and_releases(self):
        # A graph narrower than the cap must retain every available neighbour.
        self._run_reconstruct_order_case(4)
