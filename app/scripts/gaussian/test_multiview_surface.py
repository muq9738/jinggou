"""Geometric invariants for the portable multi-view pipeline."""
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from plyfile import PlyData, PlyElement

import multiview_surface as surface
import portable_mvs as p


class TestSurface(unittest.TestCase):
    def test_refitted_frame_is_remeasured_or_reverted_with_its_evidence(self):
        geo = runpy.run_path(str(surface.GEO))
        geo["BLOCK"] = 2
        views = [
            geo["View"](np.array([x, 0., 0.]), np.eye(3), (10., 10., 8., 8.),
                        np.full((16, 16), 10.02 if not x else 10., dtype="f"))
            for x in (-4, -2, 0, 2)
        ]
        rows = np.tile(np.array([0, 0, 10, 0, 0, -1, 1, 4, .01, 1, 2, 3], "f"), (3, 1))
        prev = rows.copy()
        rows[0, 3:6] = [1, 0, 0]
        rows[2, 3:6] = [0, 1, 0]
        counts = surface.verify_frames(rows, prev[:, 3:6], views, geo, consensus=True)
        self.assertEqual(counts, (1, 1))
        np.testing.assert_allclose(rows[0, 3:9], [1, 0, 0, 1, 3, 0])
        np.testing.assert_array_equal(rows[1:], prev[1:])

    def test_local_frames_respect_a_depth_step_and_leave_centres_intact(self):
        z = np.zeros((18, 18))
        z[:, 9:] = 4.
        y, x = np.indices(z.shape)
        rows = np.zeros((z.size, 12), dtype="f")
        rows[:, :3] = np.column_stack([a.ravel() for a in (x, y, z)])
        rows[:, 3:6] = [.1, 0, np.sqrt(.99)]
        rows[:, 6] = 1
        old = rows.copy()
        self.assertGreater(surface.local_frames(rows, 18), 0)
        np.testing.assert_array_equal(rows[:, :3], old[:, :3])
        np.testing.assert_array_equal(rows[:, 6:], old[:, 6:])
        np.testing.assert_allclose(rows[:, 5], 1, atol=1e-5)

    def test_complement_is_spatial_and_distinct_from_camera_votes(self):
        schema = [(k, "f4") for k in "x y z nx ny nz".split()]
        schema.extend((k, "u1") for k in ("red","green","blue"))
        vertices = np.zeros(5, dtype=schema)
        vertices["z"] = [10, 10.01, 15, 17, np.nan]
        vertices["nz"] = -1
        core = np.array([[0,0,10,0,0,-1,.02,5,0,127,127,127]], dtype="f")
        geo = runpy.run_path(str(surface.GEO))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "openmvs.ply"
            PlyData([PlyElement.describe(vertices,"vertex")]).write(path)
            candidates = surface.complement(path, core, geo, 5)
            self.assertEqual(candidates["z"].tolist(), [15,17])
            self.assertEqual(len(surface.complement(path, core, geo, 1)),1)
            stats = dict(invalidPoints=0, insufficientViews=0, weakBaseline=0, freeSpaceConflicts=0)
            extra = geo["_verified"](candidates, [], stats, allow_empty=True, consensus=True)
            self.assertEqual(extra.shape, (0,12))

    def test_independent_observed_preview(self):
        with TemporaryDirectory() as folder:
            dest = Path(folder)
            pipe = runpy.run_path(str(p.SOURCE/"mvs_pipeline.py"))
            export = runpy.run_path(str(p.SOURCE/"export.py"))
            names = ["x", "y", "z", "opacity"]
            for key, count in (("scale", 3), ("rot", 4), ("f_dc", 3), ("f_rest", 24)):
                names.extend(f"{key}_{i}" for i in range(count))
            base = np.zeros(4, dtype=[(key, "<f4") for key in names])
            base["rot_0"] = 1
            base["x"] = np.arange(4)
            tiles = dict(asset=dict(extras=dict(mvsSurface=dict(version=1,count=40))),
                         root=dict(content=dict(uri="model.glb"),transform=np.eye(4).ravel().tolist()))
            p.write_observed(dest,tiles,base,0,export,pipe)
            self.assertFalse(any(dest.iterdir()))
            p.write_observed(dest,tiles,base,16,export,pipe)
            other = p.load(dest/"observed.json")
            self.assertEqual(tiles["root"]["content"]["uri"],"model.glb")
            self.assertEqual(other["root"]["content"]["uri"],"observed.glb")
            self.assertEqual(tiles["root"]["transform"],other["root"]["transform"])
            self.assertEqual(tiles["asset"]["extras"]["mvsSurface"],other["asset"]["extras"]["mvsSurface"])
            self.assertEqual(other["asset"]["extras"]["visualLayers"]["mode"], "observed")
            self.assertEqual(tiles["asset"]["extras"]["visualLayers"]["mode"], "combined")
            self.assertTrue((dest/"observed.glb").read_bytes().startswith(b"glTF"))

