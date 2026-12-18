"""Photo-only CUDA boundary tests without an NVIDIA device."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import cuda_pipeline as pipeline
from test_cuda_train import initial, write_map
from test_mvs_geometry import setup_views


class TestPipeline(unittest.TestCase):
    def test_fusion_requires_matching_depth_and_normal(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            setup_views(work, [0., .25, .5, .75], [2., 2., 2., 2.])
            dataset = work / "dataset"
            for i in range(1, 4):
                last = write_map(dataset, "normal_maps", f"folder/{i}.jpg",
                                 np.broadcast_to([0, 0, -1], (48, 64, 3)))
            self.assertEqual(pipeline.fusion_views(dataset), 3)
            self.assertNotIn("folder/4.jpg", (dataset / "stereo/fusion.cfg").read_text())
            last.write_bytes(b"64&48&3&")
            with self.assertRaisesRegex(ValueError, "尺寸"):
                pipeline.fusion_views(dataset)
            last.unlink()
            with self.assertRaisesRegex(ValueError, "三张"):
                pipeline.fusion_views(dataset)

    def test_validate_surface(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "surface.bin"
            row = np.array([0., 0., 2., 0., 0., 1., .2, 3., 0.], "<f4")
            for index, value in ((1, np.nan), (5, .8), (6, 0), (7, 2), (7, 3.5), (8, -1)):
                bad = row.copy()
                bad[index] = value
                bad.tofile(path)
                with self.assertRaises(ValueError):
                    pipeline.validate_surface(path, 1)
            row.tofile(path)
            with self.assertRaises(ValueError):
                pipeline.validate_surface(path, 2)
            pipeline.validate_surface(path, 1)

    def test_independent_measurement_export(self):
        for degree in range(4):
            with self.subTest(degree=degree), tempfile.TemporaryDirectory() as d:
                work = Path(d)
                initial(work / "model.ply", degree=degree)
                metric = degree % 2
                frame = np.eye(4)
                frame[0, 3] = 6378137.
                geo = {"transform": frame.T.ravel().tolist()} if metric else None
                write = pipeline.write_json
                write(work / "scene.json", dict(registered=4, photos=4, georeference=geo))
                write(work / "mvs.json", dict(inputPoints=5, count=1, seeds=2, fusionViews=4))
                training = dict(device="test-device", steps=12, splats=2, shDegree=degree,
                                depthUpdates=12, normalUpdates=0, supervisedViews=4)
                write(work / "training.json", training)
                np.array([0, 0, 2, 0, 0, -1, .2, 4, .01], "<f4").tofile(work / "surface.bin")
                with self.assertRaisesRegex(ValueError, "监督"):
                    pipeline.export(work, "quick", 12, degree)
                self.assertFalse((work / "output").exists())
                training["normalUpdates"] = 11
                write(work / "training.json", training)
                pipeline.export(work, "quick", 12, degree)
                out = work / "output"
                self.assertFalse((out / "measure.bin").exists())
                self.assertFalse((out / "stereo.bin").exists())
                self.assertTrue((out / "model.glb").read_bytes().startswith(b"glTF"))
                tiles = json.loads((out / "tileset.json").read_text())
                report = json.loads((out / "conversion-report.json").read_text())
                self.assertEqual(report["engine"], "cuda")
                self.assertEqual(report["training"]["normalUpdates"], 11)
                if metric:
                    self.assertEqual(tiles["asset"]["extras"]["mvsSurface"], dict(version=1, count=1))
                    self.assertEqual(tiles["root"]["transform"], geo["transform"])
                    self.assertEqual((out / "surface.bin").stat().st_size, 36)
                    self.assertEqual(report["measurePoints"], 1)
                else:
                    self.assertNotIn("transform", tiles["root"])
                    self.assertNotIn("extras", tiles["asset"])
                    self.assertNotIn("measurePoints", report)
                    self.assertFalse((out / "surface.bin").exists())
