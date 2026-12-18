"""CPU-only checks for independent post-training visual layers and camera support."""
import runpy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement

import visual_seeds as visual


def camera(x=0., z=0., name="roof.png"):
    k = np.array([[120, 0, 64.5], [0, 120, 48.5], [0, 0, 1]], "f")
    return visual.Camera(name, k, np.diag([1., -1., -1.]).astype("f"),
                         np.array([x, 0., 0.], "f"), np.full((96, 128), z, "f"),
                         np.zeros((3, 96, 128), "f"))


def core():
    y, x = np.mgrid[:96:2, :64:2]
    return np.column_stack([(x.ravel()-64)/4, (48-y.ravel())/4, np.full(x.size, -30.)]).astype("f")


def fixture(folder):
    y, x = np.indices((96, 128))
    rgb = np.stack((x, y, x+y), axis=2).astype("u1")
    (folder/"images").mkdir()
    Image.fromarray(rgb).save(folder/"images/roof.png")
    rows = np.zeros((len(core()), 12), "f")
    rows[:, :3] = core()
    rows[:, 5:8] = [1, .25, 3]
    seeds, _ = runpy.run_path(str(visual.GEOMETRY))["_splats"](rows)
    PlyData([PlyElement.describe(seeds, "vertex")]).write(folder/"init.ply")
    return seeds, rgb


class StrictVisualTests(unittest.TestCase):
    def test_two_repeated_matches_fail_but_true_slope_and_valley_survive(self):
        a, b = camera(), camera(10.)
        xyz = np.array([[0., 0., -100.], [-8., 0., -30.]], "f")
        # Two isolated mutually agreeing matches pass the old center-only test.
        a.depth[48, 64] = 100.
        b.depth[48, 52] = 100.
        self.assertTrue(visual.supported(xyz[:1], a, [a, b])[0])
        reject = visual._far_jump(a, [a, b], core(), xyz)
        self.assertEqual(reject.tolist(), [True, False])
        # Two small repeated patches from duplicated centers do not add a station.
        a.depth[46:51, 62:67] = 100.
        b.depth[46:51, 50:55] = 100.
        self.assertTrue(visual._far_jump(a, [a, b, b._replace(name="copy.png")], core(), xyz)[0])
        # A new station with independent patch support can corroborate the deep layer.
        c = camera(-10.)
        c.depth[46:51, 74:79] = 100.
        self.assertFalse(visual._far_jump(a, [a, b, c], core(), xyz)[0])
        # True continuous planes at 100 m have consistent second-view reprojections.
        for slope in (0., .2):
            for v in (a, b):
                u = (np.arange(128)-64)/120
                v.depth[:] = (100+slope*v.C[0])/(1-slope*u)
            self.assertFalse(visual._far_jump(a, [a, b], core(), xyz)[0])

    def test_far_match_is_removed_before_spatial_budget_selection(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            base, _ = fixture(work)
            a, b = camera(), camera(10.)
            a.depth[49, 65] = 100.
            b.depth[49, 53] = 100.
            a.normals[2, 49, 65] = -1.
            b.normals[2, 49, 53] = -1.
            with patch.object(visual.pycolmap, "Reconstruction"), patch.object(visual, "cameras",
                    return_value=[a, b]), patch.object(visual, "rgba_dataset",
                    side_effect=lambda src, dst, model: dst.mkdir()):
                legacy = visual.build(work, work/"legacy", len(base)+1)
                guarded = visual.build(work, work/"strict", len(base)+1, strict=True)
            self.assertEqual(legacy["added"], 1)
            self.assertEqual(guarded["farRejected"], 1)
            self.assertEqual(guarded["added"], 0)
            self.assertEqual(guarded["candidates"], 0)
            self.assertEqual(guarded["total"], len(base))
            np.testing.assert_array_equal(PlyData.read(work/"strict/init.ply")["vertex"].data["z"], base["z"])

    def test_scale_and_origin_independence(self):
        for unit in (.01, 1., 25.):
            origin = np.array([23., -245., 1000.], "f")
            a, b = camera(), camera(10.)
            for v in (a, b):
                v.C[:] = origin + v.C*unit
            seeds = core()*unit+origin
            pts = np.array([[0., 0., -100.], [-8., 0., -30.]], "f")*unit+origin
            self.assertEqual(visual._far_jump(a, [a, b], seeds, pts).tolist(), [True, False])

    def test_strict_default_false_and_explicit_mode_independent_of_outer_budget(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            seeds, _ = fixture(work)
            # No external reconstruction or training is required in this unit test.
            with patch.object(visual.pycolmap, "Reconstruction"), patch.object(visual, "cameras",
                    return_value=[camera(), camera(10.)]), patch.object(visual, "rgba_dataset",
                    side_effect=lambda src, dst, model: dst.mkdir()), patch.object(visual, "periphery",
                    side_effect=lambda src, views, data, limit: (data, dict(peripheral=0, estimated=0))) as old:
                legacy = visual.build(work, work/"legacy", len(seeds), 40)
                self.assertNotIn("strict", legacy)
                self.assertEqual(old.call_count, 1)
                results = []
                for n in (0, 200000):
                    dest = work/f"strict-{n}"
                    report = visual.build(work, dest, len(seeds), n, strict=True)
                    self.assertTrue(report["strict"])
                    self.assertEqual(report["estimated"], 0)
                    self.assertEqual(report["peripheral"], 0)
                    self.assertEqual(report["total"], len(seeds))
                    v = PlyData.read(dest/"init.ply")["vertex"].data.copy()
                    results.append((v, visual.limit_extents(v.copy(), v)))
                self.assertEqual(old.call_count, 1)
                np.testing.assert_array_equal(results[0][0], results[1][0])
                self.assertEqual(results[0][1], results[1][1])
                np.testing.assert_array_equal(seeds, PlyData.read(work/"init.ply")["vertex"].data)

    def test_post_only_keeps_camera_color_and_never_extrapolates_from_two_station_depth(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            base, rgb = fixture(source)
            # Same occupied pixels as the core but grossly wrong depth in the visual array.
            occupied = base.copy()
            for k in "xyz":
                occupied[k] *= 7
            saved = occupied.copy()
            v = camera()
            v.depth[:32] = 29.75
            v.depth[32:48] = 240.
            dtype = np.dtype(base.dtype.descr + [("f_rest_0", "<f4")])
            direct, estimate, stats = visual.peripheral_layers(source, [v], occupied, 4096, dtype=dtype)
            self.assertGreater(stats["direct"], 0)
            self.assertGreater(stats["estimated"], 0)
            self.assertGreater(stats["sourceConflicts"], 0)
            self.assertEqual(stats["peripheral"], len(direct)+len(estimate))
            np.testing.assert_array_equal(saved, occupied)
            for layer, depth in [(direct, 29.75), (estimate, 30.)]:
                self.assertEqual(layer.dtype, dtype)
                self.assertTrue((layer["f_rest_0"] == 0).all())
                np.testing.assert_allclose(layer["z"], -depth, atol=1e-4)
                xyz = np.column_stack([layer[k] for k in "xyz"])
                uv, _, inside = visual._project(v, xyz)
                self.assertTrue(inside.all())
                x, y = np.floor(uv).astype(int).T
                self.assertFalse(np.any((y >= 32) & (y < 48)))
                np.testing.assert_allclose(uv, np.floor(uv)+.5, atol=3e-5)
                decoded = np.column_stack([layer[f"f_dc_{i}"] for i in range(3)])*.28209479+.5
                np.testing.assert_allclose(decoded*255., rgb[y, x], atol=3e-5)
            # Every competing observed ray vetoes a seed in front of it.
            direct, estimate, stats = visual.peripheral_layers(source, [v, camera(0., 120.)], occupied, 4096)
            self.assertEqual(len(direct)+len(estimate), 0)
            self.assertGreater(stats["conflicts"], 0)
            self.assertEqual(visual.peripheral_layers(source, [v], occupied, 0)[2]["peripheral"], 0)
            np.testing.assert_array_equal(base, PlyData.read(source/"init.ply")["vertex"].data)


if __name__ == "__main__":
    unittest.main()
