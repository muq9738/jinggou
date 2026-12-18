"""Evidence routing with calibrated toy cameras. No native renderer or datasets."""
import ctypes
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import automatic_surfaces as auto
import cv2
import numpy as np
import observed_refine as obs
import orbit_refine as orbit
from PIL import Image
from test_orbit_refine import splats


def view(name, x=0.0, depth=5.0):
    return SimpleNamespace(
        name=name,
        K=np.array([[10.0, 0.0, 4.5], [0.0, 10.0, 4.5], [0.0, 0.0, 1.0]]),
        R=np.eye(3),
        C=np.array([x, 0.0, 0.0]),
        depth=np.full((9, 9), depth, "f"),
    )


def buffer(address, rows, cols):
    values = (ctypes.c_float * (rows * cols)).from_address(address)
    return np.ctypeslib.as_array(values).reshape(rows, cols)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.a, self.b = view("a.png"), view("b.png", 0.5)
        self.rgb = np.zeros((9, 9, 3), dtype="u1")
        self.rgb[:, ::2, 0] = 255
        self.rgb[:, 1::2, 1] = 255
        Image.fromarray(self.rgb).save(self.path / self.a.name)
        Image.fromarray(255 - self.rgb).save(self.path / self.b.name)
        self.v = splats([5.0, 3.0, 7.0, 5.0, 5.0])
        self.v["x"][3] = 0.5
        self.owners = np.array([0, 0, 0, 0, 1])
        self.region = dict(label="deck", photo=self.a.name, level="roof",
                           outline=[[3, 3], [5, 3], [5, 5], [3, 5]], spacing=1)
        self.cfg = dict(size=[9, 9], heights={"roof": 5.0}, surfaces=[self.region])

    def constrain(self, *, visibility=None, **kwargs):
        return obs.constrain(
            self.v, [self.a, self.b], self.path, visibility or (self.owners,), vars(orbit),
            self.cfg, estimated_heights=self.cfg["heights"], **kwargs
        )

    def test_needs_independent_source_and_reference(self):
        p = np.array([[0.0, 0.0, 5.0]])
        for cam in [view("copy"), view("close", 0.01), view("same-ray"), view("a.png", 0.5),
                    view("blind", 0.5, np.nan), view("blank", 0.5, 0), view("hidden", 0.5, 3)]:
            if cam.name == "same-ray":
                cam.C[2] = 1
                cam.depth[:] = 4
            verified, veto = obs._evidence(self.a, p, [self.a, cam])
            self.assertFalse(verified.any() or veto.any(), cam.name)
        self.a.depth[:] = 0
        refs = [self.b, view("opposite", -0.5)]
        self.assertFalse(obs._evidence(self.a, p, refs)[0].any())
        self.a.depth[:] = 5
        self.assertTrue(obs._evidence(self.a, p, refs)[0].all())
        # A nearer foreground can occlude the wall. A deeper return disproves it.
        hidden = view("hidden", 0.5, 3.0)
        self.assertTrue(obs._evidence(self.a, p, [hidden, *refs])[0].all())
        for cam in [view("far", -0.5, 7), view("far", -0.5, 5.04)]:
            verified, veto = obs._evidence(self.a, p, [*refs, cam])
            self.assertFalse(verified.any())
            self.assertTrue(veto.all())

    def test_unobserved_vertical_facade_is_separate_sharp_and_does_not_modify_base(self):
        for c in (self.a, self.b):
            c.depth[:] = 0
            c.C[2] = 10
            c.R = np.diag([1.0, -1.0, -1.0])
        self.region.update(label="facade", edge=[[2, 1], [6, 1]],
                           outline=[[3, 1], [5, 1], [5, 2], [3, 2]])
        before = self.v.copy()
        base, stats, projected = self.constrain(strict=True)
        self.assertEqual((stats["sourceSamples"], stats["retired"], len(projected)), (0, 0, 6))
        np.testing.assert_array_equal(base, before)
        np.testing.assert_array_equal(self.v, before)
        np.testing.assert_allclose(projected["y"], 1.75)
        rgb = np.column_stack([projected[f"f_dc_{j}"] for j in range(3)]) * orbit.SH0 + 0.5
        np.testing.assert_allclose(rgb * 255, self.rgb[1:3, 3:6].reshape(-1, 3), atol=1e-4)
        projected["opacity"] = -20
        np.testing.assert_array_equal(base, before)

    def test_mixed_outline_never_erases_other_depths_or_unverified_pixels(self):
        self.b.depth[:] = 0
        self.b.depth[4, 3] = 5
        self.b.depth[3, 3] = 7
        base, stats, projected = self.constrain(strict=True)
        self.assertEqual((stats["sourceSamples"], stats["retired"], len(projected)), (1, 1, 7))
        self.assertEqual(stats["sections"][0]["conflicts"], 1)
        np.testing.assert_array_equal(base[:-1], self.v[1:])
        np.testing.assert_allclose(orbit.xyz(base[-1:]), [[0, 0, 5]], atol=1e-6)

    def test_rgb_stereo_match_cannot_bypass_depth_or_replace_wrong_paired_layer(self):
        self.region.update(paired=self.b.name, pairedOutline=[[1, 1], [6, 1], [6, 6], [1, 6]])
        self.b.depth[:] = 0
        match = np.full(9, 5.0), np.ones(9, bool)
        with patch.object(obs, "_stereo_strip", return_value=match):
            base, stats, projected = self.constrain(strict=True)
            np.testing.assert_array_equal(base, self.v)
            self.assertEqual((len(projected), stats["retired"]), (9, 0))
            self.b.depth[4, 3] = 5
            self.owners[1:3] = 1
            base, stats, projected = self.constrain(strict=True)
            self.assertEqual((len(projected), stats["retired"]), (8, 2))
            np.testing.assert_array_equal(base[:-1], self.v[1:4])
            # Never blend a second copy over the native texture in strict mode.
            self.assertGreater(base[-1]["f_dc_0"], 1.5)

    def test_veto_foreground_colour_and_competing_background(self):
        for d in (3, 7):
            self.a.depth[:] = d
            base, stats, projected = self.constrain(strict=True)
            np.testing.assert_array_equal(base, self.v)
            self.assertEqual((len(projected), stats["sections"][0]["conflicts"]), (0, 9))
        self.a.depth[:] = 0
        visibility = (self.owners, None, None, [np.full((3, 3), 3.0)])
        base, stats, projected = self.constrain(strict=True, visibility=visibility)
        self.assertEqual((len(projected), stats["sourceSamples"]), (0, 0))
        np.testing.assert_array_equal(base, self.v)

    def test_rendered_depth_never_votes_and_verified_detail_uses_measured_depth(self):
        def visible(_v, _n, _stride, _ix, _param, w, h, _mass, z, t, *_):
            buffer(z, h, w)[:] = 5.015
            transmission = buffer(t, h, w)
            transmission[:] = 0
            transmission[4, 4] = 0.25
            return 0

        def detail(strict):
            ops = dict(vars(orbit), _native=lambda _: visible)
            return obs.detail(self.v, [self.a, self.b], self.path, None, ops, threads=1, strict=strict)

        self.a.depth[:] = self.b.depth[:] = 0
        self.assertEqual(detail(False)[1], 2)
        self.assertEqual(detail(True)[1], 0)
        self.a.depth[:] = 5
        self.assertEqual(detail(True)[1], 0)
        self.b.depth[:] = 5
        base, added = detail(True)
        self.assertEqual(added, 2)
        np.testing.assert_allclose(base["z"][-2:], 5.0)

    def test_local_colour_only_updates_verified_sample_indices(self):
        def residual(_v, n, _stride, _ix, _param, _w, _h, _mass, _z, _t, _rgb, grad):
            buffer(grad, n, 4)[:] = 1
            return 0

        ops = dict(vars(orbit), _native=lambda _: residual)
        updated = self.v.copy()
        regions = dict(self.cfg, verifiedRanges=[[2, 3]])
        count = obs.refine_outlines(updated, regions, [self.a, self.b], self.path, None, ops, iterations=1)
        self.assertEqual(count, 1)
        self.assertGreater(updated[2]["f_dc_0"], self.v[2]["f_dc_0"])
        np.testing.assert_array_equal(np.delete(updated, 2), np.delete(self.v, 2))
        regions["verifiedRanges"] = [[0, 6]]
        with self.assertRaisesRegex(ValueError, "ranges"):
            obs.refine_outlines(updated, regions, [self.a, self.b], self.path, None, ops)

    def test_automatic_keeps_raw_cfg_but_fits_identically_with_or_without_unverified_guide(self):
        self.b.depth[:] = 0
        ops = dict(vars(orbit), validate_inputs=lambda *_: None, compute=lambda *_: (self.owners,))
        adjustments = []
        ops["_adjust"] = lambda *_, **kwargs: adjustments.append(kwargs)

        def run(cfg):
            adjustments.clear()
            with patch.object(auto, "detect", return_value=cfg), patch.object(auto, "rear", return_value={"x": 3}), \
                    patch.object(auto, "screen"), patch.object(obs, "refine_outlines", side_effect=AssertionError), \
                    patch.object(obs, "condition", side_effect=lambda *a, **kw: (a[0].copy(), {})), \
                    patch.object(obs, "detail", side_effect=lambda *a, **kw: (a[0], 0)):
                base, stats, extra = auto.refine(
                    self.v, [self.a, self.b], self.path, None, ops, vars(obs), None, strict=True
                )
            return base, stats, extra, list(adjustments)

        base, stats, extra, passes = run(self.cfg)
        control, _, empty, control_passes = run(dict(self.cfg, surfaces=[]))
        np.testing.assert_array_equal(base, control)
        self.assertEqual((len(extra), len(empty), stats["inferredRear"]), (9, 0, {"x": 3}))
        self.assertEqual(stats["detected"]["surfaces"], self.cfg["surfaces"])
        self.assertNotIn("verifiedRanges", self.cfg)
        self.assertEqual(stats["detected"]["verifiedRanges"], [[5, 5]])
        self.assertEqual(passes, control_passes)
        self.assertEqual(obs.refine_outlines(base, stats["detected"], [], None, None, {}), 0)
        json.dumps(stats, allow_nan=False)

    def test_default_preserves_two_result_api(self):
        self.b.depth[:] = 0
        v, stats = self.constrain()
        self.assertEqual(stats["sourceSamples"], 9)
        self.assertEqual(stats["retired"], 4)
        self.assertEqual(len(v), 10)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    unittest.main()
