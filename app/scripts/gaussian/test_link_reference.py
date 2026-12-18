"""Run with python -m unittest discover -s app/scripts/gaussian."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from link_reference import fit, link, measurement_xyz, read_points, read_transform
from scipy.spatial.transform import Rotation


def flat(matrix):
    return np.asarray(matrix, dtype=float).T.reshape(-1).tolist()


class TestRegistration(unittest.TestCase):
    def test_rigid_pose_preserves_lengths(self):
        rng = np.random.default_rng(25)
        xyz = rng.uniform(-6, 6, (4400, 3))
        xyz[:, 2] = rng.uniform(-0.5, 0.5, len(xyz))
        a, b = rng.normal(size=(2, len(xyz), 3)) * 0.05
        triangles = np.stack([xyz + a, xyz + b, xyz - a - b], axis=1)
        rotation = Rotation.from_euler("xyz", [0.8, -0.3, 0.4], degrees=True).as_matrix()
        translation = np.array([0.07, -0.03, 0.25])
        points = (xyz - translation) @ rotation
        pose, stats = fit(points, triangles)
        self.assertGreater(stats["inliers"], 0.9 * stats["samples"])
        np.testing.assert_allclose(pose[:3, :3], rotation, atol=1e-6)
        np.testing.assert_allclose(pose[:3, 3], translation, atol=1e-6)
        self.assertAlmostEqual(np.linalg.det(pose[:3, :3]), 1, places=9)
        self.assertEqual(stats["spatialCheck"]["whole"]["samples"], len(points))
        self.assertGreater(stats["spatialCheck"]["outer"]["ratio"], .99)
        self.assertFalse(stats["reviewRecommended"])
        # A biased centre fit must not vouch for a displaced outer region.
        points[np.linalg.norm(points[:, :2], axis=1) > 5, 2] += 3
        _, stats = fit(points, triangles)
        self.assertTrue(stats["reviewRecommended"])

    def test_mvs_xyz_and_no_legacy_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)
            spec = {"version": 1, "count": 1}
            tiles = {"asset": {"extras": {"mvsSurface": spec}}}
            np.ones((4, 3), "<f4").tofile(source / "measure.bin")
            with self.assertRaises(FileNotFoundError):
                measurement_xyz(source, tiles)
            a = np.array([[1, 2, 3, 0, 1, 0, .03, 4, .02]], "<f4")
            a.tofile(source / "surface.bin")
            np.testing.assert_array_equal(measurement_xyz(source, tiles), a[:, :3])
            spec["count"] = 2
            with self.assertRaises(ValueError):
                measurement_xyz(source, tiles)

    def test_single_plane_and_disjoint_scenes_rejected(self):
        xy = np.indices((40, 40)).reshape(2, -1).T
        points = np.column_stack((xy, np.zeros(len(xy))))
        mesh = np.stack([points, points + [0.1, 0, 0], points + [0, 0.1, 0]], axis=1)
        with self.assertRaises(ValueError):
            fit(points, mesh)
        with self.assertRaises(ValueError):
            fit(points, mesh + [1000, 0, 0])

    def test_nonrigid_and_invalid_inputs_rejected(self):
        for scale in [2, -1, np.nan]:
            with self.assertRaises(ValueError):
                read_transform(np.diag([1, scale, 1, 1]))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "measure.bin"
            for data in [[1], [1, 2, np.inf], [0] * 15]:
                np.asarray(data, "<f4").tofile(path)
                with self.assertRaises(ValueError):
                    read_points(path, 3, 4)

    def test_reference_copy_keeps_gaussian_root_and_writes_only_child_pose(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "gaussian"
            reference = root / "reference"
            decoded = root / "decoded"
            output = root / "aligned"
            source.mkdir()
            (reference / "content").mkdir(parents=True)
            decoded.mkdir()

            gaussian = np.eye(4)
            gaussian[:3, 3] = [10, 20, 30]
            original_reference = np.eye(4)
            original_reference[:3, 3] = [-4, 5, 6]
            gaussian_values = flat(gaussian)
            reference_values = flat(original_reference)
            source_tileset = {
                "asset": {"version": "1.1"},
                "root": {
                    "transform": gaussian_values,
                    "boundingVolume": {"box": [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]},
                },
            }
            reference_tileset = {
                "asset": {"version": "1.1"},
                "root": {
                    "transform": reference_values,
                    "boundingVolume": {"box": [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]},
                    "children": [
                        {
                            "boundingVolume": {
                                "box": [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]
                            },
                            "content": {"uri": "content/tile.glb"},
                        }
                    ],
                },
            }
            (source / "tileset.json").write_text(json.dumps(source_tileset), encoding="utf-8")
            (reference / "tileset.json").write_text(
                json.dumps(reference_tileset), encoding="utf-8"
            )
            (reference / "content/tile.glb").write_bytes(b"not-decoded-by-this-tool")
            np.zeros((20, 3), dtype="<f4").tofile(source / "measure.bin")
            points = np.array(
                [[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="<f4"
            )
            points.tofile(decoded / "reference_triangles_local.f32")
            (decoded / "reference_meta.json").write_text(
                json.dumps({"triangles": 1, "rootTransform": reference_values}),
                encoding="utf-8",
            )
            adjustment = np.eye(4)
            adjustment[:3, 3] = [2, 3, 4]
            with patch(
                "link_reference.fit",
                return_value=(adjustment, {"samples": 20, "inliers": 20}),
            ):
                report = link(source, reference, output, decoded)

            written = json.loads((output / "tileset.json").read_text(encoding="utf-8"))
            self.assertEqual(written["root"]["transform"], gaussian_values)
            child = written["root"]["children"][0]
            expected_child = np.linalg.inv(adjustment) @ np.linalg.inv(gaussian) @ original_reference
            np.testing.assert_allclose(
                read_transform(child["transform"]), expected_child, atol=1e-12
            )
            # fit() maps photo points to the initial reference frame.  The
            # child transform must therefore map reference points back to the
            # photo frame, not apply the fitted pose a second time.
            photo_point = np.array([[7.0, 8.0, 9.0]])
            initial = np.linalg.inv(gaussian) @ original_reference
            initial_reference = photo_point @ adjustment[:3, :3].T + adjustment[:3, 3]
            original_point = initial_reference @ np.linalg.inv(initial)[:3, :3].T
            original_point += np.linalg.inv(initial)[:3, 3]
            mapped = original_point @ read_transform(child["transform"])[:3, :3].T
            mapped += read_transform(child["transform"])[:3, 3]
            np.testing.assert_allclose(mapped, photo_point, atol=1e-12)
            self.assertTrue((output / "content/tile.glb").is_file())
            self.assertTrue((output / "alignment-report.json").is_file())
            self.assertFalse((output / "model.glb").exists())
            self.assertFalse((output / "measure.bin").exists())
            self.assertEqual(report["scale"], 1.0)
            self.assertEqual(report["triangles"], 1)
            self.assertEqual(report["gaussianRootTransform"], gaussian_values)
            self.assertEqual(report["originalReferenceRootTransform"], reference_values)

    def test_reference_output_refuses_existing_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "existing"
            output.mkdir()
            with self.assertRaises(FileExistsError):
                link(Path(folder) / "missing", Path(folder) / "missing", output)


if __name__ == "__main__":
    unittest.main()
