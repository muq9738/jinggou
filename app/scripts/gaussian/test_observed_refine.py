"""Source projection, colour, depth and CLI invariants for the V4 pass."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import observed_refine as obs
import orbit_refine as orbit
import portable_mvs
from test_orbit_refine import camera, splats


def overhead():
    cam = camera()
    cam.C[2] = 8.0
    cam.R = np.diag([1.0, -1.0, -1.0])
    return cam


class TestObservedRefine(unittest.TestCase):
    def test_native_fit_blends_only_the_dc_change(self):
        v = splats([4.0, 5.0])
        v["f_dc_2"] = 0.125
        old = v.copy()

        def update(values, _cameras, _folder, _library, **opts):
            self.assertEqual((opts["iterations"], opts["width"]), (3, 2048))
            values["f_dc_2"] += 0.5

        stats = obs.fit_detail(v, None, None, None, {"_adjust": update})
        self.assertEqual(stats["nativeWeight"], 0.2)
        np.testing.assert_allclose(v["f_dc_2"], 0.225)
        for key in old.dtype.names:
            if key != "f_dc_2":
                np.testing.assert_array_equal(v[key], old[key])

    def test_level_and_vertical_lift_preserve_window_projection(self):
        cam = overhead()
        level = obs._level({cam.name: cam}, [[cam.name, 0, 0, 5, 5]])
        self.assertAlmostEqual(level, 3.0)
        edge = np.array([[1, 1], [4, 1]])
        plane = obs._plane(cam, level, edge)
        roof = obs._lift(cam, edge, *plane)
        np.testing.assert_allclose(roof[:, 2], level)
        uv = np.array([[1.5, 1.25], [2.5, 1.5]])
        pts = obs._lift(cam, uv, *plane)
        self.assertTrue((pts[:, 2] < level).all())
        np.testing.assert_allclose(pts[:, 1], roof[0, 1])
        np.testing.assert_allclose(obs._project(cam, pts)[0], uv)

    def test_bad_planes_and_unsupported_constraints_fail(self):
        cam = overhead()
        with self.assertRaises(ValueError):
            obs._plane(cam, 3, [[1, 2], [1, 2]])
        with self.assertRaises(ValueError):
            obs._plane(cam, 12, [[1, 1], [2, 1]])
        with self.assertRaises(ValueError):
            obs._lift(cam, [[1, 1]], *obs._plane(cam, 10, None))
        with self.assertRaises(ValueError):
            obs._pixel_mask(cam, [[1, 2], [3, 2], [-1, 3]])
        cam.depth[:] = 0
        with self.assertRaises(ValueError):
            obs._level({cam.name: cam}, [[cam.name, 0, 0, 5, 5]])
        with self.assertRaises(ValueError):
            obs._level({}, [])
        image = np.zeros((100, 120, 3), np.uint8)
        with self.assertRaises(ValueError):
            obs._registered_crop(image, image, np.zeros((1, 1)), np.zeros((1, 1)))

    def test_no_unseen_colour_shift_in_primary_direction(self):
        v = splats([4.0, 5.0])
        v["f_rest_1"] = 0.25
        before = v.copy()
        count = obs._directional(
            v, orbit.xyz(v), np.zeros(2, int), np.ones(2), [camera()], np.array([1, 2]), vars(orbit)
        )
        self.assertEqual(count, 1)
        self.assertEqual(v[1], before[1])
        self.assertAlmostEqual(v["f_rest_1"][0], 0.0)
        y = orbit.harmonics(np.array([[0.0, 0.0, 1.0]]))[0, 1]
        self.assertAlmostEqual(v["f_dc_0"][0] * orbit.SH0, before["f_dc_0"][0] * orbit.SH0 + 0.25 * y)

    def test_split_only_long_axis_leaves_center_and_colour(self):
        v = splats([5.0] * 24)
        v["scale_0"][0] = np.log(4.0)
        result, count = obs.subdivide(v)
        self.assertEqual((count, len(result)), (1, 26))
        np.testing.assert_allclose(orbit.xyz(result[-3:]).mean(0), orbit.xyz(v[:1])[0], atol=1e-6)
        np.testing.assert_allclose(orbit.color(result[-3:]), 0.5)
        self.assertTrue((result["scale_0"][-3:] < v["scale_0"][0]).all())
        np.testing.assert_array_equal(result[:23], v[1:])

    def test_low_point_supported_by_one_view_survives_flat_ground(self):
        v = splats([3.0] * 100 + [1.0, 1.0])
        v["x"][-1] = 2.0
        cam = overhead()
        cam.depth[2, 2] = 7.0
        old = v.copy()
        stats = obs.suppress_underground(v, [cam], vars(orbit))
        self.assertEqual(stats["suppressed"], 1)
        np.testing.assert_array_equal(v[:-1], old[:-1])
        self.assertEqual(v["opacity"][-1], -14.0)

    def test_wrong_photo_size_rejected_before_loading_native_module(self):
        guide = {"surfaces": [{"label": "wall"}], "levels": {"wall": []}, "size": [900, 500]}
        with self.assertRaisesRegex(ValueError, "dimensions"):
            obs.refine(splats([5.0] * 22), [camera(), camera()], None, None, vars(orbit), guide)

    def test_cli_never_falls_back_to_estimated_fill(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            photos = root / "photo"
            photos.mkdir()
            args = SimpleNamespace(
                input=photos,
                output=root / "output",
                backend="cpu",
                brush=root,
                openmvs_bin=root,
                observed_only=True,
            )
            with self.assertRaisesRegex(ValueError, "--orbit-library"):
                portable_mvs.run_pipeline(args)
            self.assertFalse(args.output.exists())


if __name__ == "__main__":
    unittest.main()
