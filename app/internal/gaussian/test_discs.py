import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import stereo
from test_export import vertices


class TestDiscSupport(unittest.TestCase):
    def test_disjoint_photo_support_and_signed_free_space(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)

            def votes(pairs):
                maps = [
                    {
                        "f": 100.0,
                        "center": [0, 0, 0],
                        "rotation": np.eye(3).tolist(),
                        "pair": p,
                        "step": 4,
                        "width": 1,
                        "height": 1,
                        "cx": 1.5,
                        "cy": 1.5,
                        "baseline": 2.0,
                    }
                    for p in pairs
                ]
                (root / "visibility.json").write_text(json.dumps(maps))
                np.full(len(pairs), 320, dtype="<u2").tofile(root / "visibility.bin")
                return stereo.support_statistics(
                    np.array([[0.0, 0, 20], [0, 0, 10], [0, 0, 40], [0, 0, -1]]), root
                )

            count, free, ind = votes([(1, 2), (2, 3), (1, 4)])
            np.testing.assert_array_equal(count, [3, 0, 0, 0])
            np.testing.assert_array_equal(free, [0, 3, 0, 0])
            np.testing.assert_array_equal(ind, [True, False, False, False])
            for pairs in ([(1, 2), (2, 3), (1, 3)], [(1, 2), (2, 3), (4, 2)]):
                self.assertFalse(votes(pairs)[2].any())
            for pairs in ([(1, 2), (2, 3), (3, 4)], [(1, 4), (2, 3), (1, 2)]):
                np.testing.assert_array_equal(votes(pairs)[2], ind)

    def test_observed_points_only_never_bridge_an_unverified_gap(self):
        v = vertices(7)
        v["x"] = -10
        pts = np.indices((8, 8)).reshape(2, -1).T
        wide = np.zeros((len(pts), 8))
        wide[:, :2] = pts
        wide[:, 3] = 4
        wide[:, 5:] = 128
        report = {
            "visibility": {"maps": 5},
            "wideStereo": {"spacingMeters": 1.0},
            "stereo": {},
        }

        def evidence(points, work):
            n = len(points)
            return np.full(n, 4), np.zeros(n), points[:, 0] > 4

        with patch.object(stereo, "support_statistics", side_effect=evidence):
            out = stereo.supported_discs(v, wide, None, report)
        np.testing.assert_array_equal(out[: len(v)], v)
        self.assertEqual(len(out) - len(v), report["observedDiscs"]["added"])
        self.assertGreater(len(out), len(v))
        self.assertTrue((out["x"][len(v) :] > 4).all())
        self.assertTrue((out["z"] == 0).all())
