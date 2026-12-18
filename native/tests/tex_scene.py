import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

converter = sys.argv.pop(1)

class TestMeshPipeline(unittest.TestCase):
    def test_export_texrecon_scene_filters_focal_outliers(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sparse = root / "dense" / "sparse"
            imgs = root / "dense" / "images"
            sparse.mkdir(parents=True)
            imgs.mkdir(parents=True)

            with (sparse / "cameras.bin").open("wb") as f:
                f.write(struct.pack("<Q", 2))
                f.write(struct.pack("<iiQQ4d", 1, 1, 4000, 2250, 2900.0, 2905.0, 1998.5, 1124.2))
                f.write(struct.pack("<iiQQ4d", 2, 1, 4000, 2250, 8800.0, 8800.0, 2000.0, 1125.0))

            with (sparse / "images.bin").open("wb") as f:
                f.write(struct.pack("<Q", 5))
                for i in range(5):
                    cam_id = 2 if i == 4 else 1
                    name = f"DJI_{i:04d}.jpg"
                    (imgs / name).write_bytes(b"photo")
                    f.write(struct.pack("<i7di", i + 1, 1.0, 0.0, 0.0, 0.0, float(i), 2.0, -3.0, cam_id))
                    f.write(name.encode("utf-8") + b"\x00")
                    f.write(struct.pack("<Q", 0))

            out = root / "tex_scene"
            res = json.loads(subprocess.check_output([converter, "--tex-scene", root / "dense", out]))
            self.assertEqual(res["exported"], 4)
            self.assertEqual(res["skippedOutliers"], 1)

            cam0 = (out / "view_00000.cam").read_text(encoding="utf-8").splitlines()
            intr = [float(x) for x in cam0[1].split()]
            self.assertAlmostEqual(intr[0], 2900.0 / 4000.0, places=9)
            self.assertAlmostEqual(intr[3], 2905.0 / 2900.0, places=9)
            self.assertAlmostEqual(intr[4], 1998.5 / 4000.0, places=9)
            self.assertAlmostEqual(intr[5], 1124.2 / 2250.0, places=9)

            with (sparse / "images.bin").open("rb+") as f:
                f.truncate(50)
            self.assertNotEqual(subprocess.call([converter, "--tex-scene", root / "dense", root / "bad"]), 0)

    def test_text(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "sparse").mkdir()
            (root / "images").mkdir()
            (root / "sparse/cameras.txt").write_text("1 SIMPLE_PINHOLE 20 40 30 10 20\n")
            (root / "sparse/images.txt").write_text(
                "1 1 0 0 0 1 2 3 1 b.jpg\n\n2 0 0 0 1 4 5 6 1 a 1.JPG\n\n")
            for name in ["b.jpg", "a 1.JPG"]:
                (root / "images" / name).write_bytes(name.encode())
            out = root / "out"
            subprocess.check_call([converter, "--tex-scene", root, out])
            self.assertEqual((out / "view_00000.jpg").read_bytes(), b"a 1.JPG")
            self.assertEqual(list(map(float, (out / "view_00000.cam").read_text().split())),
                             [4,5,6,-1,0,0,0,-1,0,0,0,1,0.75,0,0,1,0.5,0.5])


if __name__ == "__main__":
    unittest.main()
