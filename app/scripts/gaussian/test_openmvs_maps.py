"""Synthetic pinhole and D2 cases. No external reconstruction program is started."""

import json
from pathlib import Path
import shutil
import struct
import tempfile
import unittest

import numpy as np

import openmvs_maps as maps


W, H = 32, 24


def geometric(work, image, depth, normal=None, confidence=None):
    """Write COLMAP geometric maps the way a pluggable depth backend would."""
    stereo = work / "dataset/stereo"

    def put(kind, data, channels):
        path = stereo / kind / (image + ".geometric.bin")
        path.parent.mkdir(parents=True, exist_ok=True)
        h, w = data.shape[:2]
        planar = data[None] if data.ndim == 2 else data.transpose(2, 0, 1)
        with path.open("wb") as f:
            f.write(f"{w}&{h}&{channels}&".encode("ascii"))
            np.ascontiguousarray(planar, dtype="<f4").tofile(f)
        return path

    if depth is not None:
        put("depth_maps", depth, 1)
    if normal is not None:
        put("normal_maps", normal, 3)
    if confidence is not None:
        put("confidence_maps", confidence, 1)


def dmap(work, n, *, flags=31, name=None, x_shift=0., fx=32., width=W, exponent=3,
         image_id=None, truncate=False, bad_normal=False, bad_depth=False):
    filename = name or f"C:\\实验\\dataset\\images\\组{n}\\屋顶.jpg"
    data = filename.encode("utf-8")
    # Three views look along +Z, separated by 1 unit along X.
    center = np.array([n + x_shift, 0, 0])
    K = np.array([[fx, 0, 16], [0, 32, 12], [0, 0, 1.]])
    header = struct.pack("<2sBb4I3fH", b"D2", flags, exponent, width, H, width, H, 1, 12, .9, len(data))
    depth = np.full((H, W), np.ldexp(8., -exponent), dtype="<f2")
    depth[2, 3] = 0
    if bad_depth:
        depth[1, 2] = np.nan
    normals = np.full((H, W, 2), 32767, dtype="<i2")  # -Z
    normals[2, 3] = -32768
    normals[1, 2] = [-32768, 1] if bad_normal else [32767, 0]  # +X
    normals[1, 3] = [0, -32767]  # -Y
    confidence = np.full((H, W), 100, dtype=np.uint8)
    confidence[10, 11] = 0
    source = work / f"depth{n}.dmap"
    with source.open("wb") as f:
        f.write(header + data)
        f.write(struct.pack("<II", 1, n if image_id is None else image_id))
        for a in K, np.eye(3), center:
            a.astype("<f8").tofile(f)
        depth.tofile(f)
        normals.tofile(f)
        if flags & 4:
            confidence.tofile(f)
        if flags & 8:
            f.write(bytes(4 * W * H))
        if truncate:
            f.truncate(f.tell() - 1)
    return source


class TestMaps(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name) / "照片 项目"
        dataset = self.work / "dataset"
        sparse = dataset / "sparse"
        sparse.mkdir(parents=True)
        (sparse / "cameras.txt").write_text("1 PINHOLE 32 24 32 32 16.5 12.5\n", encoding="utf-8")
        (sparse / "points3D.txt").touch()
        rows = []
        for n in range(3):
            image = f"组{n}/屋顶.jpg"
            p = dataset / "images" / image
            p.parent.mkdir(parents=True)
            p.touch()
            rows.append(f"{n+1} 1 0 0 0 {-n} 0 0 1 {image}\n\n")
            dmap(self.work, n)
        (sparse / "images.txt").write_text("".join(rows), encoding="utf-8")
        # One sample along each integer-centred projection ray at Z=8.
        y, x = np.mgrid[-12:12, -16:24]
        surface = np.zeros((x.size, 9), dtype="<f4")
        surface[:, 0] = x.ravel() / 4
        surface[:, 1] = y.ravel() / 4
        surface[:, 2:] = [8, 0, 0, -1, .25, 3, .001]
        surface.tofile(self.work / "surface.bin")

    def _output(self, kind, channels):
        path = self.work / f"dataset/stereo/{kind}_maps/组0/屋顶.jpg.geometric.bin"
        header = f"{W}&{H}&{channels}&".encode("ascii")
        with path.open("rb") as f:
            self.assertEqual(f.read(len(header)), header)
            return np.fromfile(f, "<f4").reshape(channels, H, W)

    def test_convert_packs_planar_normals_and_axial_depth(self):
        dmap(self.work, 0, flags=3, exponent=-1)
        self.assertEqual(maps.convert(self.work), 3)
        z, = self._output("depth", 1)
        self.assertEqual(z[2, 3], 0)
        self.assertEqual(z[3, 2], 8)
        n = self._output("normal", 3)
        np.testing.assert_array_equal(n[:, 2, 3], [0, 0, 0])
        np.testing.assert_array_equal(n[:, 1, 2], [1, 0, 0])
        np.testing.assert_array_equal(n[:, 1, 3], [0, -1, 0])
        np.testing.assert_array_equal(n[:, 3, 2], [0, 0, -1])
        with self.assertRaises(FileExistsError):
            maps.convert(self.work)
        self.assertEqual(self._output("depth", 1)[0, 3, 2], 8)

    def test_rejects_corrupt_and_incompatible_maps_without_partial_output(self):
        for changes in (dict(flags=63), dict(flags=1), dict(width=W+1), dict(truncate=True),
                        dict(bad_depth=True), dict(bad_normal=True), dict(image_id=1),
                        dict(fx=30.), dict(x_shift=.1), dict(name="images/nope/屋顶.jpg")):
            with self.subTest(changes=changes):
                dmap(self.work, 2, **changes)
                with self.assertRaises(ValueError):
                    maps.convert(self.work)
                self.assertFalse(list(self.work.rglob("*.geometric.bin")))

    def test_targets_use_own_cameras_confidence_and_front_layer(self):
        self.assertEqual(maps.targets(self.work), 3)
        folder = self.work / "targets"
        views = json.loads((folder / "targets.json").read_text(encoding="utf-8"))
        self.assertEqual([v["index"] for v in views], [0, 1, 2])
        for i, v in enumerate(views):
            self.assertEqual(v["name"], f"组{i}/屋顶.jpg")
            self.assertEqual(v["center"], [i, 0, 0])
            self.assertEqual((v["cx"], v["cy"], v["f"]), (16, 12, 32))
            self.assertAlmostEqual(v["d0"], 4 * v["baseline"])
            q = np.fromfile(folder/v["file"], "<f4").reshape(H, W)
            self.assertEqual(np.count_nonzero(q), v["count"])
            self.assertEqual(q[10, 11], 0)
            self.assertEqual(q[2, 3], 0)
            self.assertEqual(q[12, 16], .5)
            self.assertEqual(q[0, 0], 0)
        with self.assertRaises(FileExistsError):
            maps.targets(self.work)

    def test_targets_cannot_reuse_occluded_background(self):
        surface = self.work / "surface.bin"
        data = np.fromfile(surface, dtype="<f4").reshape(-1, 9)
        closer = data.copy()
        closer[:, :3] *= .5
        # Cover the shifted cameras' full field of view at both depths.
        offset = closer.copy()
        offset[:, 0] += 1
        np.concatenate((data, closer, offset)).tofile(surface)
        with self.assertRaisesRegex(ValueError, "usable depth targets"):
            maps.targets(self.work)
        self.assertFalse((self.work / "targets").exists())

    def test_geometry_passthrough_validates_in_place_without_rewriting(self):
        self.assertEqual(maps.backend(self.work), "openmvs")
        self.assertEqual(maps.convert(self.work), 3)
        folder = self.work / "dataset/stereo"
        before = {p: p.read_bytes() for p in folder.rglob("*.geometric.bin")}
        self.assertEqual(len(before), 6)
        for p in self.work.glob("*.dmap"):
            p.unlink()
        self.assertEqual(maps.backend(self.work), "geometric")
        # The geometric backend is already in COLMAP form: validate, never rewrite.
        self.assertEqual(maps.convert(self.work), 3)
        self.assertEqual({p: p.read_bytes() for p in folder.rglob("*.geometric.bin")}, before)
        self.assertFalse(sorted(folder.glob("fusion.cfg")))

    def test_geometry_passthrough_rejects_broken_maps(self):
        depth = np.full((H, W), 8., dtype="<f4")
        depth[2, 3] = 0
        normal = np.zeros((H, W, 3), dtype="<f4")
        normal[..., 2] = -1
        normal[2, 3] = 0
        for n in range(3):
            geometric(self.work, f"组{n}/屋顶.jpg", depth, normal)
        for p in self.work.glob("*.dmap"):
            p.unlink()
        self.assertEqual(maps.convert(self.work), 3)
        target = self.work / "dataset/stereo/depth_maps/组0/屋顶.jpg.geometric.bin"
        keep = target.read_bytes()
        head = f"{W}&{H}&1&".encode("ascii")
        for label, body in (
                ("header", f"{W}&{H}&3&".encode("ascii") + keep[len(head):]),
                ("width", f"{W+1}&{H}&1&".encode("ascii") + keep[len(head):]),
                ("truncated", keep[:-1]),
                ("short", keep[:len(head)]),
                ("nan", self._payload(head, depth, np.nan)),
                ("negative", self._payload(head, depth, -1.)),
                ("empty", b"")):
            with self.subTest(kind=label):
                target.write_bytes(body)
                with self.assertRaises(ValueError):
                    maps.convert(self.work)
        target.write_bytes(keep)
        self.assertEqual(maps.convert(self.work), 3)
        for label, change in (("huge", lambda a: a * 2), ("nan", lambda a: a * np.nan)):
            with self.subTest(kind="normal-" + label):
                geometric(self.work, "组0/屋顶.jpg", depth, normal)
                path = self.work / "dataset/stereo/normal_maps/组0/屋顶.jpg.geometric.bin"
                header, data = path.read_bytes()[:len(head)], np.fromfile(path, "<f4", offset=len(head))
                path.write_bytes(header + change(data).astype("<f4").tobytes())
                with self.assertRaises(ValueError):
                    maps.convert(self.work)
        geometric(self.work, "组0/屋顶.jpg", depth, normal)
        path = self.work / "dataset/stereo/confidence_maps/组0/屋顶.jpg.geometric.bin"
        for value in (-.5, 1.5, np.nan):
            with self.subTest(kind="confidence", value=value):
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("wb") as f:
                    f.write(head)
                    np.full((H, W), value, "<f4").tofile(f)
                with self.assertRaises(ValueError):
                    maps.convert(self.work)
        path.unlink()
        self.assertEqual(maps.convert(self.work), 3)
        (self.work / "dataset/stereo/normal_maps/组1/屋顶.jpg.geometric.bin").unlink()
        with self.assertRaisesRegex(ValueError, "written together"):
            maps.convert(self.work)
        (self.work / "dataset/stereo/depth_maps/组1/屋顶.jpg.geometric.bin").unlink()
        with self.assertRaisesRegex(ValueError, "three registered geometric maps"):
            maps.convert(self.work)

    @staticmethod
    def _payload(header, depth, value):
        broken = depth.copy()
        broken[5, 5] = value
        return header + broken.astype("<f4").tobytes()

    def test_targets_are_identical_for_dmap_and_geometric_inputs(self):
        self.assertEqual(maps.targets(self.work), 3)
        folder = self.work / "targets"
        reference = json.loads((folder / "targets.json").read_text(encoding="utf-8"))
        patches = {v["file"]: (folder / v["file"]).read_bytes() for v in reference}
        shutil.rmtree(folder)
        self.assertEqual(maps.convert(self.work), 3)
        # Confidence is optional for geometric input; plain positive depth works.
        for n in range(3):
            confidence = np.zeros((H, W), dtype="<f4")
            confidence[:] = 1
            confidence[10, 11] = 0
            geometric(self.work, f"组{n}/屋顶.jpg", None, None, confidence)
        for p in self.work.glob("*.dmap"):
            p.unlink()
        self.assertEqual(maps.targets(self.work), 3)
        self.assertEqual(json.loads((folder / "targets.json").read_text(encoding="utf-8")), reference)
        self.assertEqual({v["file"]: (folder / v["file"]).read_bytes() for v in reference}, patches)

    def test_truncated_surface_or_missing_view_fails_before_training(self):
        (self.work / "depth0.dmap").unlink()
        with self.assertRaisesRegex(ValueError, "three registered DMaps"):
            maps.convert(self.work)
        self.assertFalse(list(self.work.rglob("*.geometric.bin")))
        with (self.work / "surface.bin").open("ab") as f:
            f.write(b"x")
        with self.assertRaises(ValueError):
            maps.targets(self.work)


if __name__ == "__main__":
    unittest.main()
