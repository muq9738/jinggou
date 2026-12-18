"""Visibility, depth vetoes and source-view invariants of the orbit pass."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import orbit_refine as orbit
from PIL import Image
from scipy.spatial.transform import Rotation


def camera(depth=5.0):
    return SimpleNamespace(
        K=np.array([[20.0, 0.0, 2.5], [0.0, 20.0, 2.5], [0.0, 0.0, 1.0]]),
        R=np.eye(3),
        C=np.zeros(3),
        depth=np.full((5, 5), depth, "f"),
        name="view.png",
    )


def splats(depths):
    keys = list("xyz") + ["opacity"]
    for name, count in (("scale", 3), ("rot", 4), ("f_dc", 3), ("f_rest", 24)):
        keys.extend(f"{name}_{k}" for k in range(count))
    dtype = np.dtype([(name, "<f4") for name in keys])
    p = np.zeros((len(depths), 3))
    p[:, 2] = depths
    return orbit.support(dtype, p, np.full_like(p, 0.5), [0.4, 0.35], 0.08, 0.99)


def covariance(v):
    rotation = Rotation.from_quat([v[f"rot_{j}"] for j in (1, 2, 3, 0)]).as_matrix()
    variance = np.exp([2 * v[f"scale_{j}"] for j in range(3)])
    return (rotation * variance) @ rotation.T


class OrbitTests(unittest.TestCase):
    def test_front_free_space_is_distinct_from_occlusion_and_missing_depth(self):
        p = np.array([[0, 0, 5], [0, 0, 3], [0, 0, 7], [0, 0, -3], [4, 0, 5]])
        agree, near = orbit.votes(p, [camera(), camera(0), camera(np.nan)])
        np.testing.assert_array_equal(agree, [1, 0, 0, 0, 0])
        np.testing.assert_array_equal(near, [0, 1, 0, 0, 0])

    def test_observed_opacity_vetoes_walls_even_without_stereo_depth(self):
        cam = camera(0)
        depth = cam.depth.copy()
        depth[2, 3] = 5
        p = np.array([[0, 0, 4], [0, 0, 5.1], [0, 0, 5.5], [3, 0, 4]])
        valid = orbit.visible_from_sources(p, [cam], [depth], 0.2)
        np.testing.assert_array_equal(valid, [False, False, True, True])

    def test_reanchor_keeps_the_projected_ellipse_and_shortens_depth_tail(self):
        v = splats([4.0, 5.0])
        for i, q in zip((1, 2, 3, 0), Rotation.from_rotvec([0.5, -0.6, 0.8]).as_quat()):
            v[f"rot_{i}"][0] = q
        ray = np.array([1.0, -2.0, 4.0])
        J = np.array([[1.0, 0.0, -0.25], [0.0, 1.0, 0.5]]) / ray[2]
        before, original = covariance(v[0]), v[1].copy()
        factor = 1.12
        orbit.update_covariance(v, np.array([0]), ray[None], np.array([factor]))
        after = covariance(v[0])
        np.testing.assert_allclose(J @ before @ J.T, J @ after @ J.T / factor**2, atol=1.0e-8)
        self.assertLess(ray @ after @ ray, 0.04 * (ray @ before @ ray))
        self.assertEqual(original, v[1])

    def test_ground_needs_local_evidence_and_fades_far_from_support(self):
        z = np.zeros((800, 800), "f")
        g = np.array([[400.0, 400.0, 0.0], [400.0, 400.0, 0.1]])
        rgb = np.full_like(g, 0.42)
        self.assertIsNone(orbit.ground(g, rgb, np.array([True, False]), 30.0, z))
        p, _, weights = orbit.ground(g, rgb, np.ones(2, bool), 30.0, z)
        distance = np.linalg.norm(p[:, :2] - 400, axis=1)
        self.assertLess(distance.max(), 274.0)
        self.assertLess(p[:, 2].max(), 0.0)
        self.assertLess(weights[distance.argmax()], weights[distance.argmin()])

    def test_invalid_inputs_fail_before_opening_a_native_library(self):
        v = splats([5.0] * 22)
        with self.assertRaises(ValueError):
            orbit.refine(v, [], None, None)
        with self.assertRaises(ValueError):
            orbit.refine(v[["x", "y", "z"]], [camera(), camera()], None, None)
        cam = camera()
        cam.C[0] = np.nan
        with self.assertRaises(ValueError):
            orbit.refine(v, [cam, camera()], None, None)
        with self.assertRaises(ValueError):
            orbit._offsets(v[::2], ["x"])

    @unittest.skipUnless(os.environ.get("ORBIT_LIBRARY"), "Set ORBIT_LIBRARY to test a native build")
    def test_native_visibility_is_depth_sorted_and_refits_visible_colour(self):
        library = os.environ["ORBIT_LIBRARY"]
        v = splats([7.0, 5.0, -5.0])
        cam = camera()
        _, peak, total, ranges = orbit.compute(v, [cam], library)
        self.assertGreater(peak[1], peak[0])
        self.assertEqual(total[2], 0.0)
        self.assertEqual(ranges[0][2, 2], 5.0)
        with TemporaryDirectory() as temp:
            Image.new("RGB", (5, 5), (230, 50, 50)).save(Path(temp) / cam.name)
            orbit._adjust(v, [cam], Path(temp), library, iterations=1, threads=1)
        self.assertGreater(v["f_dc_0"][1], 0)
        self.assertLess(v["f_dc_1"][1], 0)
        self.assertEqual(v["f_dc_0"][2], 0)


if __name__ == "__main__":
    unittest.main()
