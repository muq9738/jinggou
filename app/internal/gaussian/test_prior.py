"""Photo initialization and multi-view geometry without survey fixtures."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import stereo
from plyfile import PlyData
from scipy.spatial.transform import Rotation
from test_stereo import camera, depth


def plane():
    y, x = np.indices((38, 38), dtype="f")
    pts = np.column_stack((x.ravel(), y.ravel(), 0.25 * x.ravel())) / 10
    return np.column_stack(
        (pts, np.tile([4.0, 0.01, 30, 70, 150], (len(pts), 1)))
    ).astype("<f4")


class TestPrior(unittest.TestCase):
    def test_budget_keeps_a_representative_in_sparse_cells(self):
        samples = np.array(
            [[i, 0, 0, 4 + i % 2, 0.01] for i in range(20)] + [[100, 0, 0, 2, 0.08]],
            dtype=float,
        )
        result = stereo.compact(samples, 1, 11, regional=True)
        self.assertEqual(len(result), 11)
        self.assertEqual(set(result[:, 0]), {*range(1, 20, 2), 100})
        np.testing.assert_array_equal(
            result, stereo.compact(samples[::-1], 1, 11, regional=True)
        )

    def test_additional_pairs_preserve_existing_order_and_baseline_constraints(self):
        xyz = np.tile([0.0, 0.0, 10.0], (60, 1))
        views = {i: camera((i - 10) * 0.4) for i in range(21)}
        primary = stereo.choose_pairs(views, xyz, limit=80)
        extended = stereo.choose_pairs(views, xyz, limit=80, extend=True)
        self.assertEqual(extended[: len(primary)], primary)
        self.assertGreater(len(extended), len(primary))
        self.assertLessEqual(len(extended), 80)
        self.assertEqual(len(extended), len({frozenset(pair) for pair in extended}))
        self.assertTrue(all(abs(i - j) >= 2 for i, j in extended))

    def test_no_duplicate_or_reversed_pair_votes(self):
        initial = depth((1, 2), 0)
        self.assertEqual(
            len(stereo.consistency(initial, [depth((2, 1), 1)], robust=True)), 0
        )
        other = depth((2, 3), 1)
        pts = stereo.consistency(initial, [other, other], robust=True)
        self.assertGreater(len(pts), 20)
        np.testing.assert_array_equal(pts[:, 3], 2)
        np.testing.assert_allclose(pts[:, 2], 10, atol=1e-5)

    def test_occluded_view_is_neutral_but_free_space_can_contradict(self):
        base, other = depth((1, 2), 0), depth((3, 4), 0)
        hidden = [depth((5, 6), 0, 8), depth((7, 8), 0, 8)]
        free = [depth((5, 6), 0, 13), depth((7, 8), 0, 13)]
        expected = stereo.consistency(base, [other], robust=True)
        self.assertGreater(len(expected), 0)
        np.testing.assert_array_equal(
            stereo.consistency(base, [other, *hidden], robust=True), expected
        )
        self.assertEqual(len(stereo.consistency(base, [other, *free], robust=True)), 0)

    def test_subpixel_fit_respects_discontinuity_and_illumination(self):
        try:
            import cv2 as cv
        except (ImportError, OSError):
            self.skipTest("OpenCV unavailable")
        y, x = np.indices((80, 100), dtype="f")

        def wave(p):
            return np.rint(
                130 + 55 * np.cos(0.27 * p) + 17 * np.sin(0.68 * p + 0.2 * y)
            ).astype("u1")

        left, right = wave(x), wave(x + 4.35) + 7
        d = np.full(left.shape, 4.0, dtype="f")
        d[:, 60:] = 9
        stereo.refine_disparity(left, right, d, np.ones_like(d, dtype=bool), cv)
        self.assertLess(np.median(abs(d[5:-5, 10:55] - 4.35)), 0.08)
        np.testing.assert_array_equal(d[:, 59], 4)
        np.testing.assert_array_equal(d[:, 60], 9)

    def test_planar_seeds_only_and_normal_is_the_thin_axis(self):
        cloud = plane()
        layers = list(stereo.surface_seeds(cloud, 0.18, 300))
        self.assertTrue(layers)
        normal = np.array([-0.25, 0, 1])
        normal = normal / np.linalg.norm(normal)
        self.assertLessEqual(sum(len(layer[0]) for layer in layers), 300)
        for points, colors, scales, q in layers:
            np.testing.assert_allclose(points @ normal, 0, atol=1.0e-5)
            np.testing.assert_allclose(colors, np.tile([30, 70, 150], (len(points), 1)))
            axes = Rotation.from_quat(np.roll(q, -1, axis=1)).as_matrix()
            np.testing.assert_allclose(np.abs(axes[:, :, 2] @ normal), 1.0, atol=1.0e-5)
            self.assertTrue((scales > 0).all())
        cloud[:, 1:3] = 0.0
        self.assertEqual(list(stereo.surface_seeds(cloud, 0.18, 300)), [])

    def test_brush_inputs_preserve_3d_landmarks_and_disc_shape(self):
        samples = plane()
        samples[:, :3] *= 0.05
        # Sparse extent sets a physical footprint for the initial sampling.
        points = {
            i: SimpleNamespace(
                xyz=np.array([i * 0.5, 0.0, 0.0]),
                error=0.5,
                color=[20, 22, 25],
                track=SimpleNamespace(length=lambda: 3),
            )
            for i in range(24)
        }
        model = SimpleNamespace(points3D=points)
        with tempfile.TemporaryDirectory() as root:
            work = Path(root)
            (work / "dataset").mkdir()
            report = {}
            with patch.object(stereo, "reconstruct", return_value=None):
                stereo.initialize(model, work, report)
            self.assertFalse((work / "dataset/init.ply").exists())
            with patch.object(stereo, "reconstruct", return_value=samples):
                stereo.initialize(model, work, report)
            data = PlyData.read(work / "dataset/init.ply")["vertex"].data
            self.assertEqual(len(data), 24 + report["surfacePrior"]["discs"])
            self.assertGreater(len(data), 24)
            np.testing.assert_array_equal(data["x"][:24], np.arange(24) * 0.5)
            np.testing.assert_allclose(
                np.exp(data["scale_2"][24:] - data["scale_0"][24:]), 0.22, atol=1.0e-5
            )
            np.testing.assert_array_equal(
                np.load(work / "wide.npy", allow_pickle=False), samples
            )


if __name__ == "__main__":
    unittest.main()
