"""Calibrated visibility and conditioning on a measured surface."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from export import condition, plane_update
from stereo import encode_disparity, save_visibility


class DisparityTest(unittest.TestCase):
    def test_center_and_border(self):
        z = np.full((9, 13), 10.0, dtype="f")
        z[1, 1] = 0
        z[5, 6] = 15
        z[1, 10] = np.nan
        np.testing.assert_array_equal(encode_disparity(z, 100.0, 4), [[0, 320, 0], [320, 0, 320]])

    def test_preserves_calibration_and_row_order(self):
        a = SimpleNamespace(
            z=np.full((8, 8), 20.0, "f"),
            pair=(7, 12),
            center=np.arange(3.0),
            rotation=np.eye(3),
            f=160.0,
            baseline=2.0,
            cx=6.1,
            cy=9.2,
        )
        b = SimpleNamespace(**vars(a))
        b.z, b.pair = np.full((4, 8), 10.0, "f"), (8, 12)
        report = {}
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            save_visibility(dest, [a, b], report)
            maps = json.loads((dest / "visibility.json").read_text())
            self.assertEqual(maps[0]["pair"], [7, 12])
            self.assertEqual(maps[1]["height"], 1)
            self.assertEqual(maps[1]["cx"], 6.1)
            self.assertEqual(report["visibility"]["bytes"], 12)
            np.testing.assert_array_equal(np.fromfile(dest / "visibility.bin", "<u2"), [512] * 4 + [1024] * 2)

    def test_declines_excess_maps(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            save_visibility(d, [SimpleNamespace(z=np.zeros((9, 9)))] * 161, {})
            self.assertFalse((d / "visibility.bin").exists())


class Core(unittest.TestCase):
    def test_uncertain_plane(self):
        center = np.array([[1.0, 2.0, 3.0]])
        cov = np.diag([3.0, 1.0, 0.5])[None]
        n = np.array([[0.0, 0.0, 1.0]])
        mu, post, _ = plane_update(center, cov, n, np.array([0.25]), np.array([0.5]))
        np.testing.assert_allclose(mu, [[1.0, 2.0, 2.875]])
        np.testing.assert_allclose(post, np.diag([3.0, 1.0, 0.25])[None])

    def test_tangent(self):
        p = np.mgrid[-5:6, -5:6].reshape(2, -1).T
        dense = np.column_stack([p * 0.05, p[:, 0] * 0.01, p[:, 0] * 0 + 4, p[:, 1] * 0 + 0.02])
        data = np.zeros(
            2,
            dtype=[
                (k, "f")
                for k in [
                    "x",
                    "y",
                    "z",
                    "opacity",
                    "rot_0",
                    "rot_1",
                    "rot_2",
                    "rot_3",
                    "scale_0",
                    "scale_1",
                    "scale_2",
                ]
            ],
        )
        data["z"] = [0.03, 0.6]
        data["rot_0"] = 1
        for j in range(3):
            data[f"scale_{j}"] = np.log(0.04)
        control = data.copy()
        self.assertEqual(condition(data, dense, 0.05)["moved"], 1)
        self.assertLess(data["z"][0], 0.01)
        self.assertEqual(data[1], control[1])
        self.assertTrue(np.all(data["opacity"] == control["opacity"]))


if __name__ == "__main__":
    unittest.main()
