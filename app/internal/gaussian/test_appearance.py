import gzip
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from plyfile import PlyData, PlyElement

import export
from test_export import vertices


class TestAppearance(unittest.TestCase):
    def test_resolution_bounds_total_camera_pixels(self):
        def model(n):
            camera = SimpleNamespace(width=4000, height=2250)
            return SimpleNamespace(
                images={
                    i: SimpleNamespace(camera=camera, has_pose=True) for i in range(n)
                }
            )

        self.assertEqual(export.appearance_resolution(model(50)), 4000)
        self.assertEqual(export.appearance_resolution(model(200)), 2000)
        self.assertEqual(export.appearance_resolution(model(5)), 4000)

    def test_transfer_fails_before_publishing_corrupt_or_reordered_splats(self):
        base = vertices(3)
        base["y"] = [1, 2, 3]
        bad = base.copy()
        bad["f_rest_8"][1] = np.nan
        for candidate in (base[:2], base[::-1], bad):
            with self.assertRaises(ValueError):
                export.transfer_radiance(base.copy(), candidate, 1)

    def test_only_color_changes_in_finished_model(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "output").mkdir()
            (root / "appearance").mkdir()
            report = {"splats": 2, "shDegree": 1, "appearance": {}}
            (root / "appearance.json").write_text(json.dumps(report))
            data = vertices(2)
            data["x"] = [0.0, 1.25]
            other = data.copy()
            other["opacity"] = 2.0
            other["rot_0"] = 0.98
            other["scale_2"] = 0.20
            other["y"] += 1.0e-8
            other["f_dc_2"] = 0.4
            other["f_rest_8"] = -0.15
            for p, v in [("appearance/init.ply", data), ("radiance.ply", other)]:
                PlyData([PlyElement.describe(v, "vertex")], byte_order="<").write(
                    root / p
                )
            export.finish_appearance(root, 300)
            result = PlyData.read(root / "output/model.ply")["vertex"].data
            for key in data.dtype.names:
                expected = other if key.startswith("f_") else data
                np.testing.assert_array_equal(result[key], expected[key])
            original = gzip.decompress(export.pack_spz(data, 1))
            actual = gzip.decompress((root / "output/model.spz").read_bytes())
            self.assertEqual(original[:36], actual[:36])
            self.assertNotEqual(original, actual)
            self.assertEqual(
                json.loads((root / "output/conversion-report.json").read_text())[
                    "appearance"
                ]["steps"],
                300,
            )
