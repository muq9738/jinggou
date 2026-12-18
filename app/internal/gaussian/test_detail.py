"""Deterministic geometry checks for facade recovery, fringe trimming, and measurement points."""

import unittest
from types import SimpleNamespace

import detail
import export
import numpy as np


def vertex_data(points):
    fields = ["x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2"]
    data = np.zeros(len(points), dtype=[(name, "<f4") for name in fields])
    points = np.asarray(points, dtype=np.float64)
    for index, axis in enumerate("xyz"):
        data[axis] = points[:, index]
    data["opacity"] = 1
    data["scale_0"] = data["scale_1"] = data["scale_2"] = -5
    return data


def vertical_wall():
    return np.array(
        [[0, y, z] for y in np.linspace(-4, 4, 25) for z in np.linspace(2, 8, 25)],
        dtype=np.float64,
    )


class TestWalls(unittest.TestCase):
    def test_vertical_wall_is_detected(self):
        detected = list(detail.walls(vertical_wall(), 20, 0))
        self.assertEqual(len(detected), 1)
        normal, offset, _tangent, hits, uv, _low, _high = detected[0]
        self.assertAlmostEqual(abs(float(normal[0])), 1, places=3)
        self.assertAlmostEqual(float(offset), 0, places=3)
        self.assertGreaterEqual(len(hits), 40)
        self.assertGreater(np.ptp(uv, axis=0).min(), 1)

    def test_roof_and_ground_planes_are_rejected(self):
        xy = np.array(
            [[x, y] for x in np.linspace(-4, 4, 31) for y in np.linspace(-4, 4, 31)],
            dtype=np.float64,
        )
        ground = np.column_stack((xy, np.zeros(len(xy))))
        roof = np.column_stack((xy, np.full(len(xy), 8.0)))
        ridge = np.array(
            [[x, y, 8 + abs(x) * 0.25] for x in np.linspace(-4, 4, 31) for y in np.linspace(-4, 4, 31)],
            dtype=np.float64,
        )
        self.assertEqual(list(detail.walls(ground, 20, 0)), [])
        self.assertEqual(list(detail.walls(roof, 20, 0)), [])
        self.assertEqual(list(detail.walls(ridge, 20, 0)), [])

    def test_wall_with_too_few_points_is_ignored(self):
        self.assertEqual(list(detail.walls(vertical_wall()[:40], 20, 0)), [])


class TestRoof(unittest.TestCase):
    def test_slope_uses_only_elevated_track_consensus(self):
        uv = np.indices((20, 25)).reshape(2, -1).T / 5
        roof = np.column_stack([uv, 7 + 0.5 * uv[:, 0]])
        flat = np.column_stack([uv, np.zeros(len(uv))])
        points = np.vstack([flat, roof])
        panels = list(detail.inclined_planes(points, 30, 0))
        self.assertEqual(len(panels), 1)
        normal, offset, ids = panels[0]
        self.assertTrue(np.all(ids >= len(flat)))
        np.testing.assert_allclose(roof @ normal, offset, atol=1e-6)
        self.assertEqual(list(detail.inclined_planes(flat, 30, 0)), [])


class TestContour(unittest.TestCase):
    def test_disconnected_observed_wall_and_road_survive_dense_survey(self):
        xy = np.indices((51, 51)).reshape(2, -1).T / 2
        ground = np.column_stack([xy, np.zeros(len(xy))])
        wall = vertical_wall() + [33, 13, 0]
        sparse = np.vstack([ground, wall])
        scene = vertex_data([[33, 13, 5], [32, 7, 0], [1, 1, 0], [30, 12, 18]])
        result = detail.contour(scene, sparse)
        np.testing.assert_allclose(result["x"], [33, 32, 1])
        self.assertTrue(np.all(result["scale_0"] <= -5))


    def test_roof_occlusion_is_preserved_while_peripheral_spikes_are_limited(self):
        ground = [[x, y, 0] for x in range(-10, 11) for y in range(-10, 11)]
        edges = [[7 + i / 20, 0, 6] for i in range(-3, 4)]
        sparse = np.array(ground + edges + [[0, 0, 6]], dtype=float)
        v = vertex_data([[0, 0, 6], [7, 0, 6]])
        v["scale_0"], v["scale_1"] = np.log(0.28), np.log(0.19)
        out = detail.contour(v, sparse)
        self.assertEqual(len(out), 2)
        self.assertAlmostEqual(np.exp(out["scale_0"][0]), 0.28)
        self.assertAlmostEqual(np.exp(out["scale_1"][0]), 0.19)
        self.assertLess(np.exp(out["scale_0"][1]), 0.28)

    def test_center_and_supported_periphery_survive_unsupported_periphery_is_removed(self):
        sparse = np.array(
            [[x, y, 0] for x in np.linspace(-10, 10, 11) for y in np.linspace(-10, 10, 11)]
            + [
                [6 + dx, dy, 10]
                for dx, dy in [(-0.2, -0.2), (-0.2, 0.2), (0.2, -0.2), (0.2, 0.2), (0, 0)]
            ],
            dtype=np.float64,
        )
        points = np.array([[0, 0, 10], [6, 0, 10], [6, 1, 10], [7, 0, 10], [6, 0, 11]])
        result = detail.contour(vertex_data(points), sparse)
        kept = {
            (round(float(x), 3), round(float(y), 3), round(float(z), 3))
            for x, y, z in zip(result["x"], result["y"], result["z"])
        }
        self.assertIn((0, 0, 10), kept)
        self.assertIn((6, 0, 10), kept)
        self.assertNotIn((6, 1, 10), kept)
        self.assertNotIn((7, 0, 10), kept)
        self.assertNotIn((6, 0, 11), kept)


class TestRoofDetail(unittest.TestCase):
    def test_projected_texel_pitch_tracks_distance_focal_length_and_incidence(self):
        camera = SimpleNamespace(mean_focal_length=lambda: 2000)
        image = SimpleNamespace(camera=camera, projection_center=lambda: np.array([0., 0., 20.]))
        n = np.array([0., 0., 1.])
        self.assertAlmostEqual(detail.footprint(image, np.zeros(3), n), .01)
        self.assertAlmostEqual(detail.footprint(image, -20*n, n), .02)
        slope = np.array([0., np.sqrt(.75), .5])
        self.assertAlmostEqual(detail.footprint(image, np.zeros(3), slope), .01*np.sqrt(2))
        camera.mean_focal_length = lambda: 4000
        self.assertAlmostEqual(detail.footprint(image, np.zeros(3), n), .005)

    def test_only_supported_contrast_gets_extra_opacity(self):
        level = np.full(5, 128.0)
        alpha = detail.roof_detail_alpha(
            np.array([0, -9, 9, 18, 18]), level, level, np.array([1, 1, 1, 0.4, 1])
        )
        self.assertEqual(alpha[0], 0)
        self.assertEqual(alpha[3], 0)
        self.assertGreater(alpha[1], 0)
        self.assertAlmostEqual(alpha[1], alpha[2])
        self.assertLess(alpha[1], alpha[4])
        self.assertLessEqual(alpha.max(), 0.32)


class TestMeasurementPoints(unittest.TestCase):
    def test_coplanar_tracks_add_deterministic_points_on_the_same_plane(self):
        cluster = np.array(
            [[x, y, 0] for x in (0, 0.03, 0.06, 0.09) for y in (0, 0.03, 0.06)],
            dtype=np.float64,
        )
        sparse = np.vstack((cluster, [10, 0, 0]))
        vertices = vertex_data([[0, 0, 0]])
        first = export.measurement_points(sparse, vertices, 1000)
        second = export.measurement_points(sparse, vertices, 1000)
        self.assertGreater(len(first), len(sparse))
        self.assertTrue(np.array_equal(first, second))
        np.testing.assert_allclose(first[:, 2], 0, atol=1e-7)

    def test_degenerate_tracks_return_finite_float32_points(self):
        sparse = np.zeros((12, 3), dtype=np.float64)
        points = export.measurement_points(sparse, vertex_data([[0, 0, 0]]), 100)
        self.assertEqual(points.dtype, np.dtype("<f4"))
        self.assertEqual(points.shape, sparse.shape)
        self.assertTrue(np.isfinite(points).all())

    def test_budget_is_a_hard_deterministic_limit(self):
        sparse = np.array([[i, 0, 0] for i in range(30)], dtype=np.float64)
        vertices = vertex_data([[0, 0, 0]])
        first = export.measurement_points(sparse, vertices, 12)
        second = export.measurement_points(sparse, vertices, 12)
        self.assertEqual(len(first), 12)
        self.assertTrue(np.array_equal(first, second))

    def test_midpoints_do_not_bridge_a_large_gap(self):
        left = np.array([[-1 + x, y, 0] for x in (0, 0.01, 0.02, 0.03, 0.04) for y in (0, 0.01)])
        right = np.array([[1 + x, y, 0] for x in (0, 0.01, 0.02, 0.03, 0.04) for y in (0, 0.01)])
        points = export.measurement_points(np.vstack((left, right)), vertex_data([[0, 0, 0]]), 1000)
        gap = (points[:, 0] > -0.5) & (points[:, 0] < 0.5)
        self.assertFalse(np.any(gap))


if __name__ == "__main__":
    unittest.main()
