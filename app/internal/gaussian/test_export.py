"""Run with the optional photo environment using unittest discover."""
import gzip
import json
import struct
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import export


def vertices(n):
    fields = ["x", "y", "z", "opacity"]
    for prefix, count in (("scale", 3), ("rot", 4), ("f_dc", 3), ("f_rest", 45)):
        fields.extend(f"{prefix}_{i}" for i in range(count))
    data = np.zeros(n, dtype=[(name, "<f4") for name in fields])
    data["rot_0"] = 1
    data["scale_0"] = data["scale_1"] = data["scale_2"] = -5
    return data


class TestExport(unittest.TestCase):
    def test_spz_half_turns_preserve_full_anisotropic_covariance(self):
        from scipy.spatial.transform import Rotation

        quats = Rotation.random(1024, random_state=123).as_quat()
        quats[:256, 3] = 0
        quats /= np.linalg.norm(quats, axis=1, keepdims=True)
        packed = export.stable_spz_rotation(np.roll(quats, 1, axis=1))
        self.assertGreaterEqual(packed[:, 0].min(), 0.5)
        mat = Rotation.from_quat(quats).as_matrix()
        recovered = Rotation.from_quat(np.roll(packed, -1, axis=1)).as_matrix()
        def cov(r):
            return (r * [0.4, 0.03, 0.0001]) @ r.transpose(0, 2, 1)
        np.testing.assert_allclose(cov(mat), cov(recovered), atol=1e-12)
        xyz = np.rint((packed[:, 1:] + 1) * 127.5) / 127.5 - 1
        w = np.sqrt(1 - np.sum(xyz * xyz, axis=1))
        decoded = Rotation.from_quat(np.column_stack((xyz, w))).as_matrix()
        cosine = np.abs(np.sum(decoded[:, :, 2] * mat[:, :, 2], axis=1))
        self.assertGreater(cosine.min(), np.cos(np.deg2rad(1.6)))

    def test_optional_cv2_runtime_can_be_missing_but_io_errors_propagate(self):
        report = {"quality": "balanced", "georeference": {"gpsImages": 12}}
        original = __import__
        for exception in (ModuleNotFoundError, ImportError, OSError):
            def unavailable(name, *args, exception=exception, **kw):
                if name == 'cv2':
                    raise exception('cv2 native runtime unavailable')
                return original(name, *args, **kw)
            with patch('builtins.__import__', side_effect=unavailable):
                self.assertEqual(export.stereo_support(Path('.'), None, report), (None, None, None, None))
                self.assertEqual(report['stereo']['importFailure'], exception.__name__)
        def read_failed(*args, **kwargs):
            raise OSError('image unreadable')
        with patch.dict('sys.modules', {'cv2': object()}), patch.object(
            export.runpy, 'run_path', return_value={'reconstruct': read_failed}
        ), self.assertRaisesRegex(OSError, 'image unreadable'):
            export.stereo_support(Path('.'), None, report)

    def test_depth_resolutions_have_separate_votes_and_colors(self):
        def sample(_model, _path, report, width=1056, **kwargs):
            report["wideStereo" if kwargs.get("wide") else "stereo"] = {"width": width}
            return np.array([[width, 4, 1, 3, .1, 50, 60, 70]], dtype="<f4")
        report = {"quality": "balanced", "georeference": {"gpsImages": 12}}
        with patch.dict("sys.modules", {"cv2": object()}), patch.object(
            export.runpy, "run_path", return_value={"reconstruct": sample}
        ):
            _, primary, wide, fine = export.stereo_support(Path("."), None, report, True)
        self.assertEqual(primary[0, 0], 1056)
        self.assertEqual(wide[0, 0], 816)
        self.assertEqual(fine.shape, (1, 5))
        self.assertEqual(fine[0, 0], 1408)
        self.assertEqual(report["stereo"]["width"], 1056)
        self.assertEqual(report["detailStereo"]["width"], 1408)
        self.assertEqual(report["wideStereo"]["width"], 816)
        self.assertEqual(fine[0, 3], primary[0, 3])

    def test_thin_surface_survives_while_spikes_and_fog_are_rejected(self):
        data = vertices(16)
        data["x"] = np.arange(16)
        points = {i: SimpleNamespace(xyz=[i, 0, 0], error=0, track=SimpleNamespace(length=lambda: 3))
                  for i in range(16)}
        data["scale_2"][0] = -15  # thin disc
        data["scale_0"][1], data["scale_1"][1], data["scale_2"][1] = -2, -10, -10
        data["opacity"][2] = -12
        data["scale_1"][3] = 2
        data["x"][4] = np.nan
        data["z"][5] = 100
        kept, counts = export.clean(data, SimpleNamespace(points3D=points, images={}))
        self.assertEqual(kept["x"].tolist(), [0, *range(6, 16)])
        self.assertEqual(counts, {"invalid": 1, "lowOpacity": 1, "largeScale": 1,
                                      "extremeAspect": 1, "outside": 1, "outlier": 0})

    def test_two_posed_views_preserve_a_real_patch_beyond_sparse_bounds(self):
        camera = SimpleNamespace(focal_length_x=100, focal_length_y=100,
                                 principal_point_x=50, principal_point_y=50, width=100, height=100)
        def camera_at(x):
            pose = SimpleNamespace(rotation=SimpleNamespace(matrix=lambda: np.eye(3)),
                                   translation=np.array([-x, 0, 0]))
            return SimpleNamespace(has_pose=True, camera=camera, cam_from_world=lambda: pose)
        model = SimpleNamespace(
            points3D={i: SimpleNamespace(xyz=[i, 0, 30], error=0,
                          track=SimpleNamespace(length=lambda: 3)) for i in range(11)},
            images={0: SimpleNamespace(has_pose=False), 1: camera_at(0), 2: camera_at(1)},
        )
        data = vertices(21)
        data["z"] = 30
        data["x"][:11] = np.arange(11)
        data["x"][11:20] = 13 + np.tile([-.01, 0, .01], 3)
        data["y"][11:20] = np.repeat([-.01, 0, .01], 3)
        data["x"][20] = 14.5
        terrain = (None, None, None, (None, .2, None, None, None))
        with patch.object(export, "keep_structures", return_value=np.arange(21) < 11):
            kept, counts = export.clean(data, model, terrain)
        self.assertEqual(len(kept), 20)
        self.assertEqual(counts["outside"], 1)
        self.assertEqual(np.count_nonzero(kept["x"] > 12), 9)
        del model.images[2]
        kept, counts = export.clean(data, model)
        self.assertEqual(len(kept), 11)
        self.assertEqual(counts["outside"], 10)

    def test_spz_payload_glb_and_visible_root(self):
        data = vertices(2)
        data["x"] = [-1.5, 2]
        data["f_rest_0"][0] = 0.25
        xyz = export.positions(data)
        for degree in (0, 2, 3):
            with self.subTest(degree=degree):
                spz = export.pack_spz(data, degree)
                raw = gzip.decompress(spz)
                self.assertEqual(struct.unpack_from("<4sIIBBBB", raw), (b"NGSP", 2, 2, degree, 12, 0, 0))
                self.assertEqual(int.from_bytes(raw[16:19], "little", signed=True), -6144)
                harmonics = (degree + 1) ** 2 - 1
                self.assertEqual(len(raw), 16 + 2 * (19 + 3 * harmonics))
                if degree:
                    self.assertEqual(raw[54:57], bytes([160, 128, 128]))
                glb = export.make_glb(spz, xyz, degree)
                magic, version, size, length = struct.unpack_from("<4sIII", glb)
                self.assertEqual((magic, version, size), (b"glTF", 2, len(glb)))
                doc = json.loads(glb[20:20 + length])
                self.assertEqual(len(doc["accessors"]), 4 + harmonics)
                self.assertEqual(glb[28 + length:28 + length + len(spz)], spz)
        tiles = export.tileset(xyz, export.columns(data, "scale", 3), None)
        self.assertGreater(tiles["geometricError"], 0)
        self.assertEqual(tiles["root"]["geometricError"], 0)
        self.assertNotIn("transform", tiles["root"])

    def test_spz_degree_one_crosses_stream_chunk_boundary(self):
        count = 65537
        data = vertices(count)
        data["f_rest_0"][-1] = .25
        raw = gzip.decompress(export.pack_spz(data, 1))

        self.assertEqual(struct.unpack_from("<4sIIBBBB", raw),
                         (b"NGSP", 2, count, 1, 12, 0, 0))
        harmonics = (1 + 1) ** 2 - 1
        self.assertEqual(len(raw), 16 + count * (19 + 3 * harmonics))
        sh_start = 16 + count * 19
        self.assertEqual(raw[sh_start:sh_start + 3], bytes([128, 128, 128]))
        last = sh_start + (count - 1) * (3 * harmonics)
        self.assertEqual(raw[last:last + 3], bytes([160, 128, 128]))

    def test_merge_surface_preserves_position_axes_and_sh_colors(self):
        base = vertices(1)
        points = np.array([[1.5, -2.0, 3.25], [4.0, 5.5, -6.0]], dtype="f4")
        colors = np.array([[255, 0, 127], [64, 128, 192]], dtype="f4")
        spacing = 2.5

        merged = export.merge_surface(base, (points, colors, spacing, None))
        ground = merged[len(base):]
        np.testing.assert_allclose(export.positions(ground), points)
        np.testing.assert_allclose(ground["scale_0"], np.log(spacing * .645))
        np.testing.assert_allclose(ground["scale_1"], np.log(spacing * .645))
        np.testing.assert_allclose(ground["scale_2"], np.log(spacing * .28))
        np.testing.assert_allclose(
            np.column_stack([ground[f"f_dc_{i}"] for i in range(3)]),
            (colors / 255 - .5) / .28209479177387814,
        )
        np.testing.assert_allclose(ground["opacity"], 3.5)
        np.testing.assert_allclose(ground["rot_0"], 1)
        for i in (1, 2, 3):
            np.testing.assert_allclose(ground[f"rot_{i}"], 0)

    def test_visible_ground_zeroes_a_grid_cell_behind_an_elevated_surface(self):
        camera = SimpleNamespace(width=200, height=200)
        image = SimpleNamespace(
            camera=camera,
            projection_center=lambda: np.array([0, 0, 20], dtype="f8"),
        )
        projection = np.array([
            [100, 0, 0, 0],
            [0, 100, 0, 0],
            [0, 0, -1, 20],
        ], dtype="f8")
        grid = np.array([[5, 5, 10]], dtype="f8")
        unobstructed = export.visible_ground(image, projection, grid,
                                             np.empty((0, 3)), .1)
        elevated = np.array([[2.5, 2.5, 15]], dtype="f8")
        obstructed = export.visible_ground(image, projection, grid, elevated, .1)

        self.assertGreater(unobstructed[0], 0)
        self.assertEqual(obstructed[0], 0)

    def test_terrain_requires_enough_points_and_downward_views(self):
        def image(view_z):
            return SimpleNamespace(
                has_pose=True,
                viewing_direction=lambda: np.array([0, 0, view_z], dtype="f8"),
            )

        too_few_images = SimpleNamespace(
            images={i: image(-1) for i in range(7)}, points3D={})
        self.assertIsNone(export.terrain(too_few_images, Path(__file__).parent, 100))

        too_few_points = SimpleNamespace(
            images={i: image(-1) for i in range(8)}, points3D={})
        self.assertIsNone(export.terrain(too_few_points, Path(__file__).parent, 100))

        oblique = SimpleNamespace(
            images={i: image(-.2) for i in range(8)}, points3D={})
        self.assertIsNone(export.terrain(oblique, Path(__file__).parent, 100))

    def test_clean_with_layer_ignores_invalid_xyz_without_error(self):
        count = 13
        data = vertices(count)
        data["x"] = np.arange(count, dtype="f4")
        data["y"] = 0
        data["z"] = 0
        data["x"][-1] = np.nan
        sparse = {
            i: SimpleNamespace(
                xyz=np.array([i, 0, 0], dtype="f8"),
                error=0,
                track=SimpleNamespace(length=lambda: 3),
            )
            for i in range(count - 1)
        }
        model = SimpleNamespace(points3D=sparse, images={})
        support = (
            np.array([0, 0], dtype="f8"),
            1.,
            np.zeros((2, count), dtype="f4"),
            np.ones((2, count), dtype=bool),
            np.column_stack((np.arange(count - 1), np.zeros(count - 1), np.zeros(count - 1))),
        )
        layer = (None, None, None, support)

        kept, _ = export.clean(data, model, layer)
        self.assertGreater(len(kept), 0)
        self.assertTrue(np.isfinite(export.positions(kept)).all())

    def test_cap_only_unsupported_major_axes_at_any_scale(self):
        points = np.array([[0., 0, 0], [0, .1, 0], [.1, 0, 0], [200, 0, 0]])
        for unit in (1., .02):
            data = vertices(3)
            data["x"] = np.array([0, 80, 81]) * unit
            data["scale_0"] = np.log(1.5 * unit)
            data["scale_1"] = np.log([.05 * unit, .05 * unit, 1.5 * unit])
            data["scale_2"] = np.log(.001 * unit)
            old = data.copy()
            self.assertEqual(export.limit_spikes(data, points * unit), 1)
            np.testing.assert_array_equal(data[[0, 2]], old[[0, 2]])
            self.assertLess(data["scale_0"][1], old["scale_0"][1])
            np.testing.assert_array_equal(data["scale_1"], old["scale_1"])

    def test_refinement_checks_payload_before_publication(self):
        import tempfile

        from plyfile import PlyData, PlyElement
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "fusion.json").write_text('{"splats": 3}')
            for n in (2, 3):
                data = vertices(n)
                if n == 3:
                    data["x"][0] = np.nan
                PlyData([PlyElement.describe(data, "vertex")]).write(folder / "refined.ply")
                with self.assertRaises(ValueError):
                    export.finish_refinement(folder)
                self.assertFalse((folder / "output").exists())

    def test_highlights_require_brightness_height_periphery_and_weak_support(self):
        sparse = np.array([[-10., -10, 0], [-10, 10, 0], [10, 10, 0], [10, -10, 0],
                           [9, 0, 3], [9.01, 0, 3], [9, .01, 3]])
        data = vertices(5)
        data["x"] = [-9, 0, -9, -9, 9]
        data["z"] = [3, 3, 0, 3, 3]
        for i in range(3):
            data[f"f_dc_{i}"] = [2, 2, 2, 0, 2]
        np.testing.assert_array_equal(export.unsupported_highlights(data, sparse), [0])
