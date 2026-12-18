"""合成回归测试：立面候选必须有多视图、立体和光度证据。

本测试只构造小型轨迹/深度云和临时 PNG，不读取航拍原片、参考模型或网格。
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image


import detail
import export


def panels_for(model, samples, sections, originals, source):
    return detail.supported_panels(model, samples, originals, source, sections=sections)


class _Track:
    def __init__(self, image_ids):
        self.elements = [type("Element", (), {"image_id": image_id})() for image_id in image_ids]

    def length(self):
        return len(self.elements)


class _Point:
    def __init__(self, xyz, image_ids):
        self.xyz = np.asarray(xyz, dtype="f8")
        self.track = _Track(image_ids)
        self.error = 0.0


class _Rotation:
    def matrix(self):
        return np.eye(3)


class _Pose:
    rotation = _Rotation()
    translation = np.zeros(3)


class _Camera:
    width = 128
    height = 128

    def img_from_cam(self, xyz):
        xyz = np.asarray(xyz)
        # The synthetic facade occupies a small central image patch.
        return np.column_stack((64.0 + xyz[:, 1] * 4.0, 64.0 + xyz[:, 2] * 4.0))


class _Image:
    def __init__(self, name, center, has_pose=True):
        self.name = name
        self._center = np.asarray(center, dtype="f8")
        self.has_pose = has_pose
        self.camera = _Camera()

    def projection_center(self):
        return np.array([self._center[0], self._center[1], 2.0])

    def cam_from_world(self):
        return _Pose()


class _Model:
    def __init__(self, centers, has_pose=True):
        self.images = {
            image_id: _Image(f"{image_id}.png", center, has_pose)
            for image_id, center in centers.items()
        }
        # Ten-by-ten registered tracks span a 4 m facade. Every track has
        # three observations, satisfying the candidate's track gate.
        ys = np.linspace(0.0, 4.0, 10).repeat(10)
        zs = np.tile(np.linspace(1.0, 4.0, 10), 10)
        ids = list(centers)
        self.points3D = {
            index: _Point((0.0, y, z), ids) for index, (y, z) in enumerate(zip(ys, zs))
        }

    def find_image_with_name(self, name):
        return next((image for image in self.images.values() if image.name == name), None)


def _sections(cloud, _length, _ground):
    # n/t are the horizontal facade normal/tangent; uv and the bounds are in
    # the candidate's local (tangent, height) frame.
    uv = np.asarray(
        [(y, z) for y in np.arange(0.0, 4.001, 0.16) for z in np.arange(1.0, 4.001, 0.16)],
        dtype="f8",
    )
    yield (
        np.array([1.0, 0.0]),
        0.0,
        np.array([0.0, 1.0]),
        np.arange(len(cloud), dtype=int),
        uv,
        np.array([0.0, 1.0]),
        np.array([4.0, 4.0]),
    )


def _samples(spacing=0.16, x=0.0):
    xyz = np.asarray(
        [(x, y, z) for y in np.arange(0.0, 4.001, spacing) for z in np.arange(1.0, 4.001, spacing)],
        dtype="f4",
    )
    samples = np.zeros((len(xyz), 5), dtype="f4")
    samples[:, :3] = xyz
    samples[:, 3] = 2.0       # stereo confidence gate
    samples[:, 4] = 0.05      # reprojection-error gate
    return samples


def _positive_model():
    return _Model({"a": (5.0, 0.0), "b": (6.0, 0.0), "c": (7.0, 0.0)})


def _write_photos(directory, colors):
    for image_id, color in colors.items():
        Image.new("RGB", (128, 128), color).save(directory / f"{image_id}.png")


def _mask_counts(panel):
    return {digit: panel["mask"].count(digit) for digit in "0123"}


class TestSupportedPanels(unittest.TestCase):
    def test_invalid_tracks_do_not_enter_metric_grids(self):
        pts = np.zeros((20, 3))
        pts[:, 2] = np.arange(len(pts))
        self.assertEqual(export.detail_unavailable(pts), "degenerateHorizontalExtent")
        pts[:, 0] = np.arange(len(pts))
        self.assertIsNone(export.detail_unavailable(pts))
        pts[3, 2] = np.nan
        self.assertEqual(export.detail_unavailable(pts), "nonFiniteTracks")
        self.assertEqual(export.detail_unavailable(pts[:3]), "insufficientReliableTracks")

    def test_unreadable_photo_is_not_a_black_observation(self):
        model = _positive_model()
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _write_photos(root, {"a": (0, 0, 0), "b": (0, 0, 0)})
            (root / "c.png").write_bytes(b"invalid")
            with self.assertWarns(RuntimeWarning):
                panels = panels_for(model, _samples(), _sections, model, root)
            self.assertEqual(_mask_counts(panels[0])["1"], 0)
            image = _Image("missing.png", [1, 1])
            with self.assertWarns(RuntimeWarning):
                _, valid = detail.sample_source(image, root, np.array([[1., 1., 1.]]))
            self.assertFalse(valid.any())

    def test_nonfinite_stereo_never_supports_a_panel(self):
        samples = _samples()
        samples[:, 0] = np.nan
        self.assertEqual(panels_for(_positive_model(), samples, _sections, None, None), [])


    def test_requires_observation_and_unambiguous_orientation(self):
        samples = _samples()
        cases = {
            # Tracks exist, but no registered image contributes a vote.
            "no observation": _Model({"a": (5.0, 0.0), "b": (6.0, 0.0), "c": (7.0, 0.0)}, has_pose=False),
            # Equal positive/negative camera votes must not pick an arbitrary normal.
            "weak votes": _Model({"a": (5.0, 0.0), "b": (-5.0, 0.0), "c": (5.0, 0.0), "d": (-5.0, 0.0)}),
            # Zero signed votes have no camera-facing orientation.
            "unknown direction": _Model({"a": (0.0, 0.0), "b": (0.0, 1.0), "c": (0.0, -1.0)}),
        }
        for label, model in cases.items():
            with self.subTest(label=label):
                self.assertEqual(panels_for(model, samples, _sections, model, None), [])

    def test_non_coplanar_stereo_samples_do_not_support_a_wall(self):
        model = _positive_model()
        # All stereo points are 40 cm in front of the proposed x=0 plane,
        # beyond the conservative near-plane band used by the candidate.
        self.assertEqual(
            panels_for(model, _samples(x=0.40), _sections, model, None), []
        )

    def test_consistent_plane_is_small_and_bounded(self):
        model = _positive_model()
        samples = _samples()
        self.assertLess(samples.nbytes, 1 << 20)
        with tempfile.TemporaryDirectory(prefix="v4-panel-bounded-") as raw:
            directory = Path(raw)
            _write_photos(directory, {"a": (100, 100, 100), "b": (100, 100, 100), "c": (100, 100, 100)})
            panels = panels_for(model, samples, _sections, model, directory)
            self.assertEqual(len(panels), 1)
            panel = panels[0]
            self.assertLessEqual(panel["shape"][0] * panel["shape"][1], 130_000)
            self.assertEqual(len(panel["mask"]), panel["shape"][0] * panel["shape"][1])
            counts = _mask_counts(panel)
            self.assertGreater(counts["1"] + counts["3"], 0)
            self.assertGreater(counts["0"], 0)  # outside the observed bounded patch stays empty

    def test_photometric_confirmation_keeps_agreement_and_removes_conflict(self):
        model = _positive_model()
        samples = _samples()
        with tempfile.TemporaryDirectory(prefix="v4-panel-test-") as raw:
            directory = Path(raw)
            _write_photos(directory, {"a": (100, 100, 100), "b": (100, 100, 100), "c": (100, 100, 100)})
            agreed = panels_for(model, samples, _sections, model, directory)
            self.assertEqual(len(agreed), 1)
            agreed_counts = _mask_counts(agreed[0])
            self.assertGreater(agreed_counts["1"] + agreed_counts["3"], 0)

            _write_photos(directory, {"a": (100, 100, 100), "b": (100, 100, 100), "c": (220, 220, 220)})
            conflicting = panels_for(model, samples, _sections, model, directory)
            self.assertEqual(len(conflicting), 1)
            self.assertEqual(_mask_counts(conflicting[0])["1"], 0)
            self.assertEqual(_mask_counts(conflicting[0])["3"], 0)
            self.assertLess(sum(path.stat().st_size for path in directory.glob("*.png")), 1 << 20)


if __name__ == "__main__":
    unittest.main()
