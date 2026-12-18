"""Automatic surface detection and depth-sensitive filtering on synthetic views."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import automatic_surfaces as auto
import numpy as np
import observed_refine as observed
import orbit_refine as orbit
import portable_mvs
from test_orbit_refine import camera, splats


class AutomaticSurfaceTests(unittest.TestCase):
    def test_pyramid_edges_must_overlap_and_match_at_native_resolution(self):
        edge = np.array([[40, 20], [40, 220]])
        self.assertTrue(auto._cross_match(np.array([[41, 171], [40, 21]]), edge, 2000))
        self.assertFalse(auto._cross_match(edge + [6, 0], edge, 2000))
        self.assertFalse(auto._cross_match(edge + [0, 95], edge, 2000))
        self.assertFalse(auto._cross_match(edge, np.zeros_like(edge), 2000))
        self.assertFalse(auto._cross_match(np.zeros_like(edge), edge, 2000))
        # A high-resolution photo without a measured eave must not create one.
        blank = np.zeros((540, 960, 3), dtype="u1")
        self.assertEqual(list(auto._coarse_sides(camera(), blank, 0., [])), [])

    def test_projected_height_is_in_world_coordinates(self):
        c = camera()
        c.C = np.array([6.0, -7.0, 12.0])
        c.R = np.diag([1.0, -1.0, -1.0])
        c.depth[0, 0] = 0
        z = auto._height(c)
        self.assertTrue(np.isnan(z[0, 0]))
        np.testing.assert_allclose(z[1:], 7.0)
        xy = np.array([[2.5, 2.5], [1.5, 4.5]])
        world = auto._lift(c, xy, 7.0)
        np.testing.assert_allclose(world[0], [6, -7, 7])
        np.testing.assert_allclose(auto._project(c, world), xy)

    def test_missing_depth_creates_neither_surfaces_nor_rear_estimates(self):
        cams = [camera(), camera()]
        for cam in cams:
            cam.depth = np.full((90, 160), np.nan, "f")
        v = splats([-1, -2])
        cfg = auto.detect(v, cams, None)
        self.assertEqual(cfg["surfaces"], [])
        self.assertEqual(cfg["heights"], {})
        self.assertIsNone(auto.rear(cams, v, cfg))
        self.assertIsNone(auto._roof(cams[0], np.zeros_like(cams[0].depth, bool), -2.0))

    def test_paired_eave_rejects_unsupported_strip_but_preserves_measured_points(self):
        a, b = camera(), camera()
        a.depth = np.zeros((100, 100), "f")
        b.depth = np.zeros_like(a.depth)
        outline = [[8, 10], [90, 10], [90, 83], [8, 83]]
        other = [[8, 10], [70, 10], [70, 83], [8, 83]]
        clipped = auto._paired_footprint(a, b, outline, other, 5.0)
        self.assertEqual(max(x for x, y in clipped), 72)
        a.depth[:, :] = 5.0
        retained = auto._paired_footprint(a, b, outline, other, 5.0)
        self.assertEqual(max(x for x, y in retained), 90)
        a.depth[:, :] = 0.0
        self.assertFalse(auto._paired_footprint(a, b, outline, [[0, 0], [1, 1], [0, 2]], 5.0))

    def test_connected_height_mode_is_discovered_without_any_image_outline(self):
        c = camera()
        c.C[2] = 12
        z = np.zeros((160, 160), "f")
        z[20:70, 30:120] = 3
        levels = list(auto._groups(c, z, 0.0))
        self.assertEqual(len(levels), 1)
        self.assertEqual(levels[0][0], 3)
        np.testing.assert_array_equal(levels[0][1], z == 3)

    def test_repeated_free_space_shrinks_only_the_unsupported_foreground(self):
        v = splats([3.0, 5.0, 7.0])
        before = v.copy()
        stats = {}
        auto.screen(v, [camera(), camera(), camera(0), camera(np.nan)], vars(orbit), stats)
        self.assertEqual(stats["occlusion"]["veto"], 1)
        self.assertLess(v["scale_0"][0], before["scale_0"][0])
        np.testing.assert_array_equal(v[1:], before[1:])
        np.testing.assert_array_equal(orbit.xyz(v), orbit.xyz(before))

    def test_one_conflict_does_not_modify_the_model(self):
        v = splats([3.0])
        before = v.copy()
        auto.screen(v, [camera(), camera(0), camera(np.inf)], vars(orbit), {})
        np.testing.assert_array_equal(v, before)

    def test_surface_height_must_be_known_and_finite(self):
        guide = {"surfaces": [{"level": "roof"}]}
        for levels in ({}, {"roof": np.nan}):
            with self.assertRaisesRegex(ValueError, "elevation"):
                observed.constrain(None, [], None, None, {}, guide, estimated_heights=levels)

    def test_manual_input_rejected_before_matching(self):
        with TemporaryDirectory() as d:
            base = Path(d)
            photos = base / "photos"
            photos.mkdir()
            args = SimpleNamespace(
                input=photos,
                output=base / "out",
                backend="cpu",
                openmvs_bin=base,
                brush=base,
                auto_surfaces=True,
                photo_outlines=base / "missing.json",
            )
            with self.assertRaisesRegex(ValueError, "--photo-outlines"):
                portable_mvs.run_pipeline(args)
            args.photo_outlines = None
            with self.assertRaisesRegex(ValueError, "--orbit-library"):
                portable_mvs.run_pipeline(args)
            self.assertFalse(args.output.exists())
