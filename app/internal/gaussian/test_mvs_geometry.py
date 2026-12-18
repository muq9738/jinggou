"""Synthetic pinhole reconstructions, with no reference geometry or GPU."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation

import mvs_geometry as mvs


def cloud(work, xyz, normals=(0, 0, -1)):
    fields = [(k, "<f4") for k in "x y z nx ny nz".split()]
    fields.extend((k, "u1") for k in ("red", "green", "blue"))
    data = np.empty(len(xyz), dtype=fields)
    for i, key in enumerate("xyz"):
        data[key] = np.asarray(xyz)[:, i]
        data["n" + key] = np.broadcast_to(normals, (len(xyz), 3))[:, i]
    data["red"], data["green"], data["blue"] = 0, 127, 255
    PlyData([PlyElement.describe(data, "vertex")], byte_order="<").write(work / "dense.ply")


def setup_views(work, centers, depths):
    dataset = work / "dataset"
    sparse = dataset / "sparse"
    sparse.mkdir(parents=True, exist_ok=True)
    (sparse / "cameras.txt").write_text("1 PINHOLE 64 48 80 80 32.5 24.5\n")
    (sparse / "points3D.txt").write_text("")
    records = []
    for i, (x, z) in enumerate(zip(centers, depths), 1):
        name = f"folder/{i}.jpg"
        records.append(f"{i} 1 0 0 0 {-x} 0 0 1 {name}\n\n")
        if z is None:
            continue
        path = dataset / "stereo/depth_maps" / (name + ".geometric.bin")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.write(b"64&48&1&")
            np.broadcast_to(np.asarray(z, dtype="<f4"), (48, 64)).tofile(f)
    (sparse / "images.txt").write_text("".join(records))


class TestGeometry(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.work = Path(d.name) / "照片 建模"
        self.work.mkdir()

    def test_consensus_recovers_a_supported_foreground_but_not_a_weak_or_repeated_view(self):
        def check(stations, far):
            views = [mvs.View(np.array([x, 0., 0.]), np.eye(3), (80, 80, 32.5, 24.5),
                              np.full((48, 64), z)) for x,z in
                     [(x,10) for x in stations] + [(x,14) for x in far]]
            stats = dict(insufficientViews=0, weakBaseline=0, freeSpaceConflicts=0)
            ids, votes, _, _ = mvs._verify(np.array([[0.,0.,10.]]), np.array([[0.,0.,-1.]]),
                                           views, stats, consensus=True)
            self.assertEqual(len(ids), stats["consensusRecovered"])
            return votes.tolist()

        stations = np.linspace(-1, 1, 10)
        self.assertEqual(check(stations, [2.]), [10])
        self.assertEqual(check(stations, [2.]*15), [10])
        self.assertEqual(check([-1., 0., 1.], [2.]), [])
        self.assertEqual(check([-1.] * 20 + [0., 1.], [2.]), [])
        self.assertEqual(check(stations, np.linspace(1.1, 2., 6)), [])
        self.assertEqual(check(np.linspace(0, .001, 10), [2.]), [])

    def test_metric_records_and_normal_aligned_discs(self):
        setup_views(self.work, [-1, 0, 1, 1.2], [9.96, 10, 10.04, None])
        points = [[0, 0, 10], [.125, 0, 10], [0, .125, 10]]
        normals = [[0, 0, -2], [0, 0, 1], [3, 0, -4]]
        cloud(self.work, points + [[np.nan, 0, 10], [0, 0, 10]],
              normals + [[0, 0, -1], [0, 0, 0]])
        stats = mvs.build(self.work, 100)
        json.dumps(stats, allow_nan=False)
        self.assertEqual(stats["inputPoints"], 5)
        self.assertEqual(stats["invalidPoints"], 2)
        self.assertEqual(stats["views"], 3)
        self.assertEqual(stats["count"], 3)
        rows = np.fromfile(self.work / "surface.bin", dtype="<f4").reshape(3, 9)
        np.testing.assert_allclose(rows[:, :3], points)
        np.testing.assert_allclose(rows[:, 3:6], normals / np.linalg.norm(normals, axis=1)[:, None])
        self.assertTrue(np.all((rows[:, 6] > 0) & (rows[:, 6] < .5)))
        np.testing.assert_array_equal(rows[:, 7], 3)
        np.testing.assert_allclose(rows[:, 8], .04 * np.sqrt(2/3), atol=1e-6)
        splats = PlyData.read(self.work / "dataset/init.ply")["vertex"].data
        self.assertEqual(len(splats), stats["seeds"])
        np.testing.assert_allclose(mvs._xyz(splats, "xyz"), points)
        q = mvs._xyz(splats, ("rot_1", "rot_2", "rot_3", "rot_0"))
        np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1, atol=1e-6)
        np.testing.assert_allclose(Rotation.from_quat(q).apply([0, 0, 1]), rows[:, 3:6], atol=1e-6)
        self.assertTrue((splats["scale_2"] < splats["scale_0"]).all())
        np.testing.assert_allclose(splats["scale_0"], splats["scale_1"])
        dc = mvs._xyz(splats, ("f_dc_0", "f_dc_1", "f_dc_2"))
        np.testing.assert_allclose((dc * .28209479 + .5) * 255, np.tile([0, 127, 255], (3, 1)))

    def test_occlusion_unknown_pixels_and_free_space(self):
        back = np.full((48, 64), 14.)
        back[24, 16] = 0  # Silhouette neighbour of the first point in camera 4.
        setup_views(self.work, [-1, 0, 1, 2, .5], [10, 10, 10, back, 6])
        cloud(self.work, [[.125, 0, 10], [1., 0, 10], [0., 0, -10]])
        stats = mvs.build(self.work, 10)
        self.assertEqual(stats["freeSpaceConflicts"], 1)
        self.assertEqual(stats["insufficientViews"], 1)
        self.assertEqual(stats["count"], 1)
        row = np.fromfile(self.work / "surface.bin", dtype="<f4")
        self.assertEqual(row[0], .125)
        self.assertEqual(row[7], 3)

    def test_camera_frame_depth_and_local_scale(self):
        # Looking along +X, the point has axial depth 10 and range sqrt(105).
        camera = mvs.View(
            np.array([2., 1., .5]),
            np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]]),
            (80., 80., 32.5, 24.5),
            np.zeros((48, 64)),
        )
        camera.depth[32, 16] = 10.02
        for scale in (.001, 1., 1000.):
            image = camera._replace(center=scale * camera.center, depth=scale * camera.depth)
            points = scale * np.array([[12., 2., 2.5], [-8., 2., 2.5], [12., 2., 22.5]])
            ids, ray, error, pitch, bad = mvs._observe(points, np.tile([-1, 0, 0], (3, 1)), image)
            np.testing.assert_array_equal(ids, [0])
            np.testing.assert_allclose(ray[0], np.array([10., 1., 2.]) / np.sqrt(105))
            np.testing.assert_allclose(error, .02 * scale)
            np.testing.assert_allclose(pitch, .125 * scale)
            self.assertEqual(len(bad), 0)

    def test_duplicate_views_poor_angles_and_missing_support_are_rejected(self):
        cloud(self.work, [[0, 0, 10]])
        for centers, depths in [([-1, 1, -1], [10]*3), ([0, .01, .02], [10]*3),
                                ([-1, 0, 1], [10, 10, 6]), ([-1, 0, 1], [10, 10, np.inf])]:
            with self.subTest(centers=centers, depths=depths):
                setup_views(self.work, centers, depths)
                with self.assertRaisesRegex(ValueError, "three-view"):
                    mvs.build(self.work, 10)
                self.assertFalse((self.work / "surface.bin").exists())

    def test_fusion_selection_and_malformed_maps(self):
        cloud(self.work, [[0, 0, 10]])
        setup_views(self.work, [1, .5, 0, -1], [10, 10, 10, 14])
        stereo = self.work / "dataset/stereo"
        config = stereo / "fusion.cfg"
        config.write_text("folder/1.jpg\nfolder/2.jpg\nfolder/3.jpg\n")
        self.assertEqual(mvs.build(self.work, 1)["views"], 3)
        config.write_text("folder/1.jpg\nfolder/2.jpg\nfolder/1.jpg\n")
        with self.assertRaisesRegex(ValueError, "three registered"):
            mvs.build(self.work, 1)
        config.unlink()
        (stereo / "depth_maps/folder/1.jpg.geometric.bin").write_bytes(b"64&48&1&")
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            mvs.build(self.work, 1)

    def test_separate_seed_and_surface_budgets_preserve_sparse_geometry(self):
        setup_views(self.work, [-1, 0, 1], [10]*3)
        cloud(self.work, [[i/100, 0, 10] for i in range(80)] + [[-2, 0, 10]])
        with patch.object(mvs, "MAX_SURFACE", 40), patch.object(mvs, "BLOCK", 12):
            stats = mvs.build(self.work, 20)
        self.assertEqual((stats["verified"], stats["count"], stats["seeds"]), (81, 40, 20))
        rows = np.fromfile(self.work / "surface.bin", dtype="<f4").reshape(40, 9)
        self.assertIn(-2, rows[:, 0])
        splats = PlyData.read(self.work / "dataset/init.ply")["vertex"].data
        self.assertIn(-2, splats["x"])
        self.assertEqual(len(splats), 20)


if __name__ == "__main__":
    unittest.main()
