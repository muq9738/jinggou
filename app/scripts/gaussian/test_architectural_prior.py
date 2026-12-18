"""Geometry priors, compositing guard and the separation of display and measurement."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import architectural_prior as prior
import numpy as np
import orbit_refine as orbit
import portable_mvs
from PIL import Image
from plyfile import PlyData
from test_orbit_refine import camera, covariance, splats


class PriorTests(unittest.TestCase):
    def test_unconfirmed_sources_remain_in_their_own_ranges(self):
        details = {"observed": 13}
        models = [splats([6.0]), splats([3.0, 7.0]), splats([5.0]), splats([2.0])]
        before = [m.copy() for m in models]
        out = prior.assemble_hypotheses(*models, [camera()], vars(orbit), details)
        np.testing.assert_array_equal(out["z"], [6., 7., 5.])
        self.assertEqual(details["inferred"], 3)
        self.assertEqual(details["observed"], 13)
        self.assertEqual(details["inferredRanges"], {
            "architecture": [0, 1], "singleViewFacade": [1, 2],
            "singleViewMargin": [2, 3], "estimatedMargin": [3, 3],
        })
        for a, b in zip(models, before):
            np.testing.assert_array_equal(a, b)

    def test_single_view_outlines_cannot_select_a_different_base_fit(self):
        from unittest.mock import patch
        v = splats([3., 4.])
        ops = dict(vars(orbit), validate_inputs=lambda *a: None, _adjust=lambda *a, **kw: None)
        observed = dict(fit_detail=lambda *a, **kw: {"nativeWeight": 1.0})
        with patch.object(prior, "refine_geometry", return_value={}), \
             patch.object(prior, "_guided", return_value=([], {})):
            base, extras, report = prior.refine(
                v, {"strict": True, "sourceSamples": 0, "detected": {"surfaces": [{}]}},
                [camera()], None, None, ops, observed)
        self.assertEqual(report["nativeWeight"], 1.0)
        np.testing.assert_array_equal(base, v)
        self.assertEqual(len(extras), 0)

    def test_directional_compression_keeps_the_tangents(self):
        v = splats([3.0, 4.0])
        before = covariance(v[0])
        second = v[1].copy()
        prior._compress(v, np.array([0]), np.array([[0.0, 0.0, 1.0]]), np.array([0.35]))
        after = covariance(v[0])
        np.testing.assert_allclose(before[:2, :2], after[:2, :2], atol=1e-7)
        self.assertAlmostEqual(after[2, 2] / before[2, 2], 0.65**2, places=5)
        self.assertEqual(second, v[1])

    def test_rectification_finds_repeated_openings_and_refuses_flat_material(self):
        # Looking directly toward a wall with world Z up and image rows down.
        cam = camera()
        cam.C = np.array([0.0, -10.0, 0.0])
        cam.K = np.diag([520.0, 520.0, 1.0])
        cam.R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
        cam.depth = np.full((520, 600), 10.0, "f")
        polygon = {"outline": [[2, 2], [590, 2], [590, 511], [2, 511]]}
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pic = np.full((520, 600, 3), [213, 205, 194], dtype="u1")

            def detect():
                Image.fromarray(pic).save(folder / cam.name)
                return prior._atlas(cam, folder, polygon, np.zeros(3), np.array([1.0, 0.0, 0.0]), 10.0)

            self.assertIsNone(detect())
            for y in [75, 190, 305, 420]:
                for x in [60, 160, 260]:
                    pic[y - 23 : y + 23, x - 20 : x + 20] = [65, 75, 87]
            pattern = detect()
            self.assertEqual(pattern["count"], 12)
            self.assertAlmostEqual(pattern["floor"], 115 / 52, places=2)
            self.assertAlmostEqual(pattern["spacing"], 100 / 52, places=2)
            g, n = prior._bays(
                splats([1.0]).dtype,
                np.zeros(3),
                np.array([1.0, 0.0, 0.0]),
                np.array([0.0, -1.0, 0.0]),
                10.0,
                10.0,
                pattern,
            )
            self.assertEqual(n, 5)
            self.assertGreater(np.ptp(g["y"]), 0.08)
            self.assertGreater(np.std(g["f_dc_0"]), 0.1)
            self.assertTrue(np.all(np.isfinite(orbit.xyz(g))))

    def test_depth_veto_distinguishes_missing_and_occluded(self):
        v = splats([3.0, 5.0, 7.0])
        ops = vars(orbit)
        np.testing.assert_array_equal(prior._source_veto(v, [camera()], ops), [False, True, True])
        self.assertTrue(prior._source_veto(v, [camera(np.nan), camera(0)], ops).all())

    def test_transmission_guard_also_rejects_second_layer(self):
        base = splats([1.0, 2.0])
        extra = splats([3.0, 4.0, 5.0])

        def compute(vertices, cameras, lib, limit):
            peak = np.zeros(len(vertices))
            peak[len(base)] = 0.4
            return None, peak, None, None

        keep = prior._protect(base, extra, [camera()], dict(vars(orbit), compute=compute), None)
        np.testing.assert_array_equal(keep["z"], [5.0])
        self.assertEqual(len(extra), 3)
        self.assertEqual(len(base), 2)

    def test_ambiguity_prevents_completion(self):
        for rear in [None, {"observedOutside": 3}, {"observedOutside": 0}]:
            stats = {"inferredRear": rear, "detected": {"surfaces": []}}
            self.assertEqual(prior._guided(None, stats, [], None), ([], {}))

    def test_layer_metadata_and_no_synthetic_measurement(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            base = splats([2.0, 3.0])
            extra = splats([4.0])
            report = prior.save_layers(path, base, extra, {"observed": 2, "inferred": 1})
            self.assertFalse(report["useForMeasurement"])
            self.assertEqual(report["combinedOrder"], ["observed", "inferred"])
            self.assertFalse((path / "surface.bin").exists())
            self.assertEqual(len(PlyData.read(path / report["observedFile"])["vertex"].data), 2)
            self.assertEqual(len(PlyData.read(path / report["inferredFile"])["vertex"].data), 1)
            with self.assertRaises(ValueError):
                prior.save_layers(path, base, extra, {"observed": 3, "inferred": 0})
        with TemporaryDirectory() as tmp:
            report = prior.save_layers(Path(tmp), base, extra[:0], {"observed": 2, "inferred": 0})
            self.assertIsNone(report["inferredFile"])
            self.assertFalse((Path(tmp) / "inferred.ply").exists())

    def test_cli_needs_library_and_no_manual_outline(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "photos").mkdir()
            args = SimpleNamespace(
                input=root / "photos",
                output=root / "out",
                backend="cpu",
                openmvs_bin=root,
                brush=root,
                complete_structures=True,
                photo_outlines=root / "outline.json",
            )
            with self.assertRaisesRegex(ValueError, "photo-outlines"):
                portable_mvs.run_pipeline(args)
            args.photo_outlines = None
            with self.assertRaisesRegex(ValueError, "orbit-library"):
                portable_mvs.run_pipeline(args)
            self.assertFalse(args.output.exists())
