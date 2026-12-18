"""Calibrated forward motion, nearly parallel rays, and independent wide support."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import export
import stereo
from test_export import vertices
from test_stereo import camera, depth


class TestOblique(unittest.TestCase):
    def test_converging_cameras_use_real_intersection_angle_and_ignore_far_tail(self):
        from scipy.spatial.transform import Rotation

        a, b = camera(0), camera(1)
        for v, angle in [(a, -25), (b, 25)]:
            v.size = (2048, 1152)
            v.rotation = Rotation.from_euler('y', angle, degrees=True).as_matrix()
            v.calibration = np.array([[1300., 0, 1023.5], [0, 1300., 575.5], [0, 0, 1.]])
            v.tracks = set(range(100))
        xyz = np.column_stack((np.linspace(.4, .6, 100), np.zeros(100), np.full(100, 3.)))
        xyz[-2:, 2] = 150
        views = {10: a, 20: b}
        self.assertEqual(stereo.choose_pairs(views, xyz), [])
        params, backup = stereo.oblique_pairs(views, xyz, [], 10, 2048)[10, 20]
        self.assertIsNone(backup)
        r, span, f, cx, cy, w, h, lo, bins = params
        self.assertLessEqual(bins, 352)
        self.assertEqual(bins % 16, 0)
        p, q = [(xyz[:-2] - v.center) @ r.T for v in (a, b)]
        left, right = [f * t[:, :2] / t[:, 2:] + [cx, cy] for t in (p, q)]
        np.testing.assert_allclose(left[:, 1], right[:, 1])
        disp = left[:, 0] - right[:, 0]
        self.assertTrue(((disp > lo) & (disp < lo + bins)).all())
        np.testing.assert_allclose(span * f / disp, p[:, 2])
        self.assertEqual(stereo.oblique_pairs(views, xyz, [(20, 10)], 10, 2048), {})

    def test_forward_motion_with_and_without_parallax(self):
        a, b = camera(0), camera(1)
        b.center[2] = 1
        views = {0: a, 1: b}
        xyz = np.tile([0., 0., 10.], (60, 1))
        self.assertFalse(stereo.choose_pairs(views, xyz))
        self.assertIn((0, 1), stereo.oblique_pairs(views, xyz, [], 1, 2048))
        b.center[0] = 0
        self.assertFalse(stereo.oblique_pairs(views, xyz, [], 1, 2048))
        self.assertIsNone(stereo.rectify_oblique(a, b, xyz, 2048))
        b.center = a.center.copy()
        self.assertFalse(stereo.oblique_pairs(views, xyz, [], 1, 2048))

    def test_behind_camera_alias_rejected_on_both_sensor_types(self):
        try:
            import cv2 as cv
        except (ImportError, OSError):
            self.skipTest('OpenCV unavailable')
        # Homogeneous sign cannot be discarded for a camera rotation.
        for shape in ((20, 30), (20, 30, 3)):
            raw = np.full(shape, 250, dtype='u1')
            np.testing.assert_array_equal(stereo.warp_forward(raw, np.eye(3), (30, 20), cv), raw)
            back = stereo.warp_forward(raw, -np.eye(3), (30, 20), cv)
            self.assertEqual(np.count_nonzero(back), 0)

    def test_failed_oblique_restores_original_pair_without_extra_vote(self):
        views = {i: camera(i) for i in range(5)}
        xyz = np.column_stack([np.arange(60), np.zeros(60), np.full(60, 10.)])
        original = [(1, 2), (2, 3)]
        calls = []
        def match(v, pair, *args, **kw):
            calls.append(pair)
            return depth(pair, 0, 0 if 'params' in kw else 10)
        report = {}
        with patch.object(stereo, 'cameras', return_value=(views, xyz)), \
             patch.object(stereo, 'choose_pairs', return_value=original), \
             patch.object(stereo, 'oblique_pairs', return_value={(3, 4): ((), (2, 3))}), \
             patch.object(stereo, 'stereo_pair', side_effect=match):
            result = stereo.reconstruct(None, None, report, wide=True, robust=True, pair_limit=2)
        self.assertEqual(calls, [(1, 2), (3, 4), (2, 3)])
        self.assertEqual(report['wideStereo']['restoredPairs'], 1)
        self.assertEqual(report['wideStereo']['obliqueMaps'], 0)
        self.assertTrue(np.all(result[:, 3] == 2))

    def test_free_space_cannot_support_same_sample_at_grazing_angle(self):
        from scipy.spatial.transform import Rotation
        a, b = depth((0, 1), 0, 20), depth((2, 3), 0)
        a.z.fill(0)
        a.z[40, 40] = 20
        b.center[2] = 6
        b.rotation = Rotation.from_euler('y', 58, degrees=True).as_matrix()
        b.f = 100
        b.cx = 40 - b.f * np.tan(np.deg2rad(58))
        b.z.fill(14 * np.cos(np.deg2rad(58)) + .095)
        self.assertEqual(len(stereo.consistency(a, [b], robust=True)), 0)
        b.z -= .095
        self.assertEqual(len(stereo.consistency(a, [b], robust=True)), 1)

    def test_recover_primary_without_aliasing_wide_votes(self):
        calls = []
        def sample(model, directory, report, **options):
            calls.append(options)
            report['stereo'] = dict(width=options.get('width', 1056))
            if options.get('supplement'):
                return np.array([[0, 1, 2, 9, .01, 3, 4, 5]], dtype='<f4')
        report = dict(quality='balanced', georeference={'gpsImages': 16},
                      wideStereo={'obliqueMaps': 3}, surfacePrior={'tracks': 20})
        with patch.object(export.runpy, 'run_path', return_value={'reconstruct': sample}):
            _, primary, _, fine = export.stereo_support(Path('.'), None, report)
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(k['robust'] and k['supplement'] for k in calls[1:]))
        self.assertEqual(primary[0, 3], 9)
        self.assertEqual(fine[0, 3], 9)
        self.assertEqual(report['primaryAttempt']['width'], 1056)

    def test_export_wide_only_keeps_true_precision_and_vote_limits(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            wide = np.array([[0, 1, 2, 17, .01, 3, 4, 5]], dtype='<f4')
            np.save(root / 'wide.npy', wide)
            report = dict(quality='balanced', georeference={'transform': np.eye(4).ravel().tolist()},
                          wideStereo={'spacingMeters': .05}, surfacePrior={'tracks': 20}, shDegree=1)
            with patch.object(export, 'measurement_points', return_value=np.zeros((20, 3), '<f4')), \
                 patch.object(export, 'serialize_splats'):
                export.write_output(root, vertices(12), report, sparse=np.ones((20, 3)))
            dst = root / 'output'
            meta = json.loads((dst / 'tileset.json').read_text())['asset']['extras']
            self.assertEqual(meta, {'widePoints': 1, 'wideSpacing': .05})
            self.assertFalse((dst / 'stereo.bin').exists())
            np.testing.assert_array_equal(np.fromfile(dst / 'stereo-wide.bin', '<f4'), wide[0, :5])
