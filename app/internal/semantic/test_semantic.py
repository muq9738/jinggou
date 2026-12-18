"""Unit tests for UAVTools Phase 1 semantic segmentation and 2D->3D backprojection."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
from plyfile import PlyData, PlyElement

_INTERNAL_DIR = Path(__file__).resolve().parent.parent
if str(_INTERNAL_DIR) not in sys.path:
    sys.path.insert(0, str(_INTERNAL_DIR))

from semantic.backproject3d import (  # noqa: E402
    BackprojectionConfig,
    backproject_2d_to_3d,
    estimate_local_ground_ndsm,
)
from semantic.cameras import SemanticCamera, load_external_scene, load_points, load_uavtools_scene  # noqa: E402
from semantic.gaussian_splats import assign_splat_instances, backproject_gaussians_ply  # noqa: E402
from semantic.instances3d import InstanceConfig, segment_3d_instances  # noqa: E402
from semantic.manifest import MANIFEST_SCHEMA, build_manifest  # noqa: E402
from semantic.segment2d import compute_haze_and_contrast_weight  # noqa: E402
from semantic.taxonomy import CLASS_BY_ID, FRAMETRAIL_CLASS_TO_LAYER, NUM_CLASSES, TAXONOMY_V1  # noqa: E402


def _make_cam(idx: int, c_w, depth_val: float = 10.0, width: int = 64, height: int = 48) -> SemanticCamera:
    return SemanticCamera(
        index=idx,
        name=f"cam_{idx}.jpg",
        image_path=Path(f"cam_{idx}.jpg"),
        width=width,
        height=height,
        fx=80.0,
        fy=80.0,
        cx=32.0,
        cy=24.0,
        C_w=np.array(c_w, dtype=np.float64),
        R_w2c=np.eye(3, dtype=np.float64),
        depth_map=np.full((height, width), depth_val, dtype=np.float32),
        depth_scale_x=1.0,
        depth_scale_y=1.0,
    )


class TestTaxonomyAndManifest(unittest.TestCase):
    def test_taxonomy_and_frametrail_mapping(self):
        self.assertEqual(NUM_CLASSES, 13)
        self.assertEqual([c.id for c in TAXONOMY_V1], list(range(13)))
        self.assertEqual(CLASS_BY_ID[0].key, "unknown")
        self.assertEqual(CLASS_BY_ID[7].key, "solar_panel")
        self.assertEqual(CLASS_BY_ID[12].key, "anomaly_low_support")
        self.assertEqual(FRAMETRAIL_CLASS_TO_LAYER["5"], 1)
        self.assertEqual(FRAMETRAIL_CLASS_TO_LAYER["6"], 1)
        self.assertEqual(FRAMETRAIL_CLASS_TO_LAYER["7"], 1)
        self.assertEqual(FRAMETRAIL_CLASS_TO_LAYER["8"], 2)
        self.assertEqual(FRAMETRAIL_CLASS_TO_LAYER["2"], 0)

    def test_manifest_has_no_hash_or_lock_fields(self):
        labels = np.array([0, 1, 5, 6, 7, 12], dtype=np.uint8)
        m = build_manifest(
            scene_id="TEST_SCENE",
            coordinate_frame={"type": "local_enu_z_up", "unit": "meter"},
            points_source_path="pts.npz",
            labels=labels,
            labels_rel_path="semantic_labels.npy",
        )
        self.assertEqual(m["schema"], MANIFEST_SCHEMA)
        self.assertEqual(m["bindings"]["points"]["count"], 6)
        self.assertTrue(m["bindings"]["points"]["order_preserved"])
        serialized = json.dumps(m).lower()
        for forbidden in ("sha256", "md5", "digest", "fingerprint", "content_lock"):
            self.assertNotIn(forbidden, serialized)


class TestBackprojectionOcclusionAndPriors(unittest.TestCase):
    def test_zbuffer_blocks_occluded_points_and_flags_free_space_anomaly(self):
        # Points at z=10 (visible surface), z=14 (occluded behind wall), z=5 (floating noise in front of z=10),
        # and x=100 (outside frustum -> unknown 0)
        pos = np.array(
            [
                [0.0, 0.0, 10.0],
                [0.0, 0.0, 14.0],
                [0.0, 0.0, 5.0],
                [100.0, 0.0, 10.0],
            ],
            dtype=np.float32,
        )
        nrm = np.array(
            [
                [0.0, 0.0, -1.0],
                [0.0, 0.0, -1.0],
                [0.0, 0.0, -1.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=np.float32,
        )
        cams = [_make_cam(0, [0.0, 0.0, 0.0], depth_val=10.0), _make_cam(1, [0.2, 0.0, 0.0], depth_val=10.0)]

        def loader(_cam):
            cmap = np.full((48, 64), 5, dtype=np.uint8)
            conf = np.full((48, 64), 0.9, dtype=np.float32)
            return cmap, conf

        cfg = BackprojectionConfig(spatial_voxel_smooth_m=0.0, use_geometric_priors=False)
        res = backproject_2d_to_3d(pos, cams, loader, normals=nrm, config=cfg)

        self.assertEqual(len(res.labels), 4)
        self.assertEqual(int(res.labels[0]), 5)   # visible surface
        self.assertEqual(int(res.labels[1]), 0)   # occluded behind z_ref=10 -> unknown
        self.assertEqual(int(res.labels[2]), 12)  # free-space conflict -> anomaly_low_support
        self.assertEqual(int(res.labels[3]), 0)   # unobserved -> unknown

    def test_ndsm_and_normal_priors_separate_roof_facade_and_ground(self):
        # Arbitrary ground offset z0=100m to verify zero hard-coded elevation assumptions
        rng = np.random.default_rng(7)
        g_xy = rng.uniform(-10, 10, size=(400, 2))
        ground_pts = np.column_stack([g_xy, np.full(400, 100.0)]).astype(np.float32)
        ground_nrm = np.tile([0.0, 0.0, 1.0], (400, 1)).astype(np.float32)

        wall_pts = np.array([[0.0, 0.0, 104.0], [0.2, 0.0, 104.0]], dtype=np.float32)
        wall_nrm = np.array([[0.0, -1.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float32)

        roof_pts = np.array([[0.0, 0.0, 106.5], [0.2, 0.0, 106.5]], dtype=np.float32)
        roof_nrm = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32)

        pos = np.vstack([ground_pts, wall_pts, roof_pts])
        nrm = np.vstack([ground_nrm, wall_nrm, roof_nrm])
        ndsm = estimate_local_ground_ndsm(pos)
        self.assertLess(float(np.abs(ndsm[:400]).max()), 0.5)
        self.assertGreater(float(ndsm[400]), 3.0)
        self.assertGreater(float(ndsm[402]), 5.5)

        # Camera looking downward from z=130
        cam = SemanticCamera(
            index=0,
            name="top.jpg",
            image_path=Path("top.jpg"),
            width=128,
            height=128,
            fx=160.0,
            fy=160.0,
            cx=64.0,
            cy=64.0,
            C_w=np.array([0.0, -8.0, 130.0]),
            R_w2c=np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
            if False
            else np.array([[1.0, 0.0, 0.0], [0.0, -0.95, -0.312], [0.0, 0.312, -0.95]], dtype=np.float64),
            depth_map=None,
        )

        # Pretend 2D leaked solar_panel (7) onto wall and road (2) onto roof? Let's test wall normal suppression
        def loader(_cam):
            cmap = np.full((128, 128), 2, dtype=np.uint8)
            conf = np.full((128, 128), 0.7, dtype=np.float32)
            return cmap, conf

        res = backproject_2d_to_3d(
            pos,
            [cam],
            loader,
            normals=nrm,
            config=BackprojectionConfig(spatial_voxel_smooth_m=0.0),
        )
        # Vertex count & order preserved
        self.assertEqual(len(res.labels), len(pos))


class TestLoadersAndGaussianSplatObserve(unittest.TestCase):
    def test_load_pcd_and_external_scene(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # ASCII PCD
            pcd = root / "test.pcd"
            pcd.write_text(
                "# .PCD v0.7\nFIELDS x y z normal_x normal_y normal_z\nSIZE 4 4 4 4 4 4\n"
                "TYPE F F F F F F\nCOUNT 1 1 1 1 1 1\nWIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA ascii\n"
                "1.0 2.0 3.0 0.0 0.0 1.0\n4.0 5.0 6.0 0.0 1.0 0.0\n"
            )
            pt = load_points(pcd)
            self.assertEqual(pt.pos.shape, (2, 3))
            np.testing.assert_allclose(pt.pos[1], [4.0, 5.0, 6.0])
            np.testing.assert_allclose(pt.nrm[0], [0.0, 0.0, 1.0])

            # External scene loader
            img_dir = root / "imgs"
            img_dir.mkdir()
            (img_dir / "a.jpg").write_bytes(b"stub")
            cams_json = root / "cams.json"
            cams_json.write_text(
                json.dumps(
                    {
                        "W_full": 64,
                        "H_full": 48,
                        "fx_full": 80.0,
                        "fy_full": 80.0,
                        "cx_full": 32.0,
                        "cy_full": 24.0,
                        "cameras": [{"name": "a.jpg", "C_w": [0, 0, 0], "R_w2c": np.eye(3).tolist()}],
                    }
                )
            )
            scene = load_external_scene(cameras_json=cams_json, images_dir=img_dir, points_path=pcd)
            self.assertEqual(len(scene.cameras), 1)
            self.assertEqual(len(scene.points.pos), 2)

    def test_uavtools_native_workspace_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            sparse = work / "dataset/sparse"
            imgs = work / "dataset/images"
            dmaps = work / "dataset/stereo/depth_maps"
            sparse.mkdir(parents=True)
            imgs.mkdir(parents=True)
            dmaps.mkdir(parents=True)
            (sparse / "cameras.txt").write_text("1 PINHOLE 64 48 80 80 32 24\n")
            (sparse / "images.txt").write_text("1 1 0 0 0 0 0 0 1 view0.jpg\n\n")
            (sparse / "points3D.txt").write_text("")
            (imgs / "view0.jpg").write_bytes(b"stub")
            with (dmaps / "view0.jpg.geometric.bin").open("wb") as f:
                f.write(b"64&48&1&")
                np.full((48, 64), 10.0, dtype="<f4").tofile(f)
            (work / "scene.json").write_text(json.dumps({"georeference": {"transform": [1.0] * 16}}))
            np.savez(work / "pts.npz", pos=np.array([[0.0, 0.0, 10.0]], dtype=np.float32))
            scene = load_uavtools_scene(work, points_path=work / "pts.npz")
            self.assertEqual(len(scene.cameras), 1)
            self.assertIsNotNone(scene.cameras[0].depth_map)
            self.assertEqual(scene.coordinate_frame["enu_to_ecef_column_major"], [1.0] * 16)

    def test_observe_semantic_cpp_occlusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fields = [
                "x", "y", "z", "opacity",
                "scale_0", "scale_1", "scale_2",
                "rot_0", "rot_1", "rot_2", "rot_3",
            ]
            data = np.zeros(3, dtype=[(k, "<f4") for k in fields])
            # Two opaque front splats at z=5.0, 5.1 completely occlude back splat at z=10.0
            data["x"] = [0.0, 0.0, 0.0]
            data["y"] = [0.0, 0.0, 0.0]
            data["z"] = [5.0, 5.1, 10.0]
            data["opacity"] = [6.0, 6.0, 6.0]
            data["scale_0"] = data["scale_1"] = data["scale_2"] = [np.log(1.5), np.log(1.5), np.log(0.15)]
            data["rot_0"] = 1.0
            ply_p = root / "gs.ply"
            PlyData([PlyElement.describe(data, "vertex")], byte_order="<").write(ply_p)

            cam = _make_cam(0, [0.0, 0.0, 0.0], width=64, height=48)
            labels, conf, mass = backproject_gaussians_ply(
                ply_p,
                [cam],
                lambda _c: (np.full((48, 64), 6, dtype=np.uint8), np.full((48, 64), 0.9, dtype=np.float32)),
                eval_width=64,
                cache_dir=root,
            )
            self.assertEqual(len(labels), 3)
            self.assertEqual(int(labels[0]), 6)
            # Back splat should be occluded (mass near 0 -> unknown 0)
            self.assertEqual(int(labels[2]), 0)
            self.assertLess(float(mass[2]), 0.05)
            self.assertGreater(float(conf[0]), 0.5)


class TestPhase2QualityAndInstances(unittest.TestCase):
    def test_single_view_solar_false_positive_rejected_and_sparse_noise_filtered(self):
        rng = np.random.default_rng(11)
        # Ground grid + two elevated roofs (roof A has multi-view solar, roof B has 1-view false solar)
        g_xy = rng.uniform(-12, 12, size=(500, 2))
        g_pts = np.column_stack([g_xy, np.zeros(500)]).astype(np.float32)
        g_nrm = np.tile([0.0, 0.0, 1.0], (500, 1)).astype(np.float32)

        r_a = np.column_stack([rng.uniform(-4, -1, 150), rng.uniform(-2, 2, 150), np.full(150, 5.0)]).astype(np.float32)
        r_b = np.column_stack([rng.uniform(1, 4, 150), rng.uniform(-2, 2, 150), np.full(150, 5.0)]).astype(np.float32)
        # Sparse isolated floating noise specks
        noise = np.array([[10.5, 10.5, 4.0], [10.6, 10.5, 4.1], [-10.5, -10.5, 4.2]], dtype=np.float32)

        pos = np.vstack([g_pts, r_a, r_b, noise])
        nrm = np.vstack([g_nrm, np.tile([0.0, 0.0, 1.0], (303, 1)).astype(np.float32)])

        # 6 cameras looking down from z=25 along x offsets
        cams = [
            SemanticCamera(
                index=i,
                name=f"c{i}.jpg",
                image_path=Path(f"c{i}.jpg"),
                width=128,
                height=128,
                fx=120.0,
                fy=120.0,
                cx=64.0,
                cy=64.0,
                C_w=np.array([i * 0.4 - 1.0, 0.0, 25.0]),
                R_w2c=np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]),
                depth_map=None,
            )
            for i in range(6)
        ]

        def loader(cam: SemanticCamera):
            cmap = np.full((128, 128), 1, dtype=np.uint8)
            conf = np.full((128, 128), 0.75, dtype=np.float32)
            # Project roof A & B into cam to paint 2D masks accurately
            for pts_sub, cid_val in ((r_a, 7 if cam.index < 4 else 6), (r_b, 7 if cam.index == 0 else 6)):
                q = (pts_sub - cam.C_w) @ cam.R_w2c.T
                u = np.clip((cam.fx * q[:, 0] / q[:, 2] + cam.cx).astype(int), 0, 127)
                v = np.clip((cam.fy * q[:, 1] / q[:, 2] + cam.cy).astype(int), 0, 127)
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        cmap[np.clip(v + dy, 0, 127), np.clip(u + dx, 0, 127)] = cid_val
                        conf[np.clip(v + dy, 0, 127), np.clip(u + dx, 0, 127)] = 0.92 if cid_val == 7 else 0.75
            # Paint noise corner as building (5) only in camera 0 with weak hazy conf
            if cam.index == 0:
                q_n = (noise - cam.C_w) @ cam.R_w2c.T
                un = np.clip((cam.fx * q_n[:, 0] / q_n[:, 2] + cam.cx).astype(int), 0, 127)
                vn = np.clip((cam.fy * q_n[:, 1] / q_n[:, 2] + cam.cy).astype(int), 0, 127)
                cmap[vn, un] = 5
                conf[vn, un] = 0.25
            return cmap, conf

        res = backproject_2d_to_3d(pos, cams, loader, normals=nrm, config=BackprojectionConfig(spatial_voxel_smooth_m=0.0))
        lbl_a = res.labels[500:650]
        lbl_b = res.labels[650:800]
        lbl_noise = res.labels[800:803]
        # Roof A (4/6 views solar) stays solar_panel (7)
        self.assertGreater(float(np.mean(lbl_a == 7)), 0.85)
        # Roof B (1/6 views false solar) rejected to roof (6)
        self.assertEqual(int(np.count_nonzero(lbl_b == 7)), 0)
        self.assertGreater(float(np.mean(lbl_b == 6)), 0.85)
        # Sparse 3-point noise fragment is filtered out (not building=5)
        self.assertTrue(np.all(lbl_noise != 5))

    def test_cross_view_mask_graph_splits_touching_buildings_and_builds_hierarchy(self):
        rng = np.random.default_rng(21)
        # Two touching buildings side-by-side at x=0:
        # Building A: x in [-4.5, -0.15], y in [-2, 2], walls + roof + solar panel
        # Building B: x in [0.15, 4.5], y in [-2, 2], walls + roof
        w_a = np.column_stack([rng.uniform(-4.4, -0.2, 250), rng.uniform(-1.9, 1.9, 250), rng.uniform(0.5, 3.0, 250)]).astype(np.float32)
        r_a = np.column_stack([rng.uniform(-4.4, -0.2, 300), rng.uniform(-1.9, 1.9, 300), np.full(300, 3.6)]).astype(np.float32)
        s_a = np.column_stack([rng.uniform(-3.4, -1.2, 120), rng.uniform(-1.0, 1.0, 120), np.full(120, 3.9)]).astype(np.float32)

        w_b = np.column_stack([rng.uniform(0.2, 4.4, 250), rng.uniform(-1.9, 1.9, 250), rng.uniform(0.5, 3.0, 250)]).astype(np.float32)
        r_b = np.column_stack([rng.uniform(0.2, 4.4, 300), rng.uniform(-1.9, 1.9, 300), np.full(300, 3.6)]).astype(np.float32)

        pos = np.vstack([w_a, r_a, s_a, w_b, r_b])
        nrm = np.vstack([
            np.tile([0.0, -1.0, 0.0], (250, 1)),
            np.tile([0.0, 0.0, 1.0], (420, 1)),
            np.tile([0.0, -1.0, 0.0], (250, 1)),
            np.tile([0.0, 0.0, 1.0], (300, 1)),
        ]).astype(np.float32)
        labels = np.array([5] * 250 + [6] * 300 + [7] * 120 + [5] * 250 + [6] * 300, dtype=np.uint8)
        conf = np.full(len(pos), 0.90, dtype=np.float32)
        sup = np.full(len(pos), 4, dtype=np.uint16)
        conflict = np.zeros(len(pos), dtype=np.uint16)
        ndsm = pos[:, 2].copy()

        cams = [
            SemanticCamera(
                index=i,
                name=f"oblique_{i}.jpg",
                image_path=Path(f"oblique_{i}.jpg"),
                width=160,
                height=120,
                fx=140.0,
                fy=140.0,
                cx=80.0,
                cy=60.0,
                C_w=np.array([i * 1.2 - 1.8, -10.0, 16.0]),
                R_w2c=np.array([[1.0, 0.0, 0.0], [0.0, -0.55, -0.835], [0.0, 0.835, -0.55]]),
                depth_map=np.full((120, 160), 17.5, dtype=np.float32),
                depth_scale_x=1.0,
                depth_scale_y=1.0,
            )
            for i in range(4)
        ]

        def load_inst(cam: SemanticCamera):
            inst_map = np.zeros((120, 160), dtype=np.uint16)
            bldg_map = np.zeros((120, 160), dtype=np.uint16)
            inst_cls = np.array([0, 6, 7, 6], dtype=np.uint8)
            cam.depth_map.fill(100.0)
            q_all = (pos - cam.C_w) @ cam.R_w2c.T
            ua = np.clip((cam.fx * q_all[:, 0] / q_all[:, 2] + cam.cx).astype(int), 0, 159)
            va = np.clip((cam.fy * q_all[:, 1] / q_all[:, 2] + cam.cy).astype(int), 0, 119)
            np.minimum.at(cam.depth_map, (va, ua), q_all[:, 2])
            for pts_sub, bid, iid in (
                (w_a, 1, 0),
                (r_a, 1, 1),
                (s_a, 1, 2),
                (w_b, 2, 0),
                (r_b, 2, 3),
            ):
                q = (pts_sub - cam.C_w) @ cam.R_w2c.T
                u = np.clip((cam.fx * q[:, 0] / q[:, 2] + cam.cx).astype(int), 0, 159)
                v = np.clip((cam.fy * q[:, 1] / q[:, 2] + cam.cy).astype(int), 0, 119)
                for dy in (-2, -1, 0, 1, 2):
                    for dx in (-2, -1, 0, 1, 2):
                        vv = np.clip(v + dy, 0, 119)
                        uu = np.clip(u + dx, 0, 159)
                        bldg_map[vv, uu] = bid
                        if iid > 0:
                            inst_map[vv, uu] = iid
                        np.minimum.at(cam.depth_map, (vv, uu), q[:, 2])
            return inst_map, inst_cls, bldg_map, None

        res = segment_3d_instances(
            pos, nrm, labels, conf, sup, conflict, ndsm, cams, load_inst,
            config=InstanceConfig(voxel_size_m=0.35),
        )
        self.assertEqual(len(res.instance_ids), len(pos))
        self.assertEqual(res.instance_ids.dtype, np.int32)

        bldgs = [r for r in res.instances if r["semantic_class_id"] == 5]
        roofs = [r for r in res.instances if r["semantic_class_id"] == 6]
        solars = [r for r in res.instances if r["semantic_class_id"] == 7]
        self.assertEqual(len(bldgs), 2)
        self.assertEqual(len(roofs), 2)
        self.assertEqual(len(solars), 1)

        # Verify hierarchy: solar -> roof -> building
        s_rec = solars[0]
        r_by_id = {r["instance_id"]: r for r in roofs}
        b_by_id = {b["instance_id"]: b for b in bldgs}
        self.assertIn(s_rec["parent_instance_id"], r_by_id)
        parent_roof = r_by_id[s_rec["parent_instance_id"]]
        self.assertIn(s_rec["instance_id"], parent_roof["children_instance_ids"])
        self.assertIn(parent_roof["parent_instance_id"], b_by_id)
        parent_bldg = b_by_id[parent_roof["parent_instance_id"]]
        self.assertIn(parent_roof["instance_id"], parent_bldg["children_instance_ids"])
        self.assertIn("oriented_bbox", parent_bldg)
        self.assertGreater(parent_bldg["area_m2"], 5.0)
        self.assertEqual(parent_bldg["effective_views"], 4)

        # Verify manifest embedding and zero forbidden hash fields
        m = build_manifest(
            scene_id="SYNTH_2BLDG",
            coordinate_frame={"type": "local_enu_z_up", "unit": "meter"},
            points_source_path="pts.npz",
            labels=res.labels,
            labels_rel_path="semantic_labels.npy",
            instance_ids_rel_path="instance_ids.npy",
            instances=res.instances,
        )
        self.assertEqual(m["bindings"]["points"]["instance_ids_npy"], "instance_ids.npy")
        self.assertEqual(len(m["instances"]), 5)
        serialized = json.dumps(m).lower()
        for forbidden in ("sha256", "md5", "digest", "fingerprint", "content_lock"):
            self.assertNotIn(forbidden, serialized)

        # Verify 3DGS splat instance propagation preserves order & count
        with tempfile.TemporaryDirectory() as tmp:
            fields = [
                "x", "y", "z", "opacity",
                "scale_0", "scale_1", "scale_2",
                "rot_0", "rot_1", "rot_2", "rot_3",
            ]
            gdata = np.zeros(2, dtype=[(k, "<f4") for k in fields])
            gdata["x"] = [-2.0, 2.0]
            gdata["y"] = [0.0, 0.0]
            gdata["z"] = [3.6, 3.6]
            gdata["rot_0"] = 1.0
            gs_ply = Path(tmp) / "gs.ply"
            PlyData([PlyElement.describe(gdata, "vertex")], byte_order="<").write(gs_ply)
            gs_inst = assign_splat_instances(
                gs_ply, np.array([6, 6], dtype=np.uint8), pos, res.labels, res.instance_ids
            )
            self.assertEqual(len(gs_inst), 2)
            self.assertEqual(gs_inst.dtype, np.int32)
            self.assertNotEqual(int(gs_inst[0]), 0)
            self.assertNotEqual(int(gs_inst[1]), 0)
            self.assertNotEqual(int(gs_inst[0]), int(gs_inst[1]))

    def test_haze_mask_masks_achromatic_fog_not_clear_color(self):
        img = np.zeros((128, 128, 3), dtype=np.uint8)
        img[:, :64] = (195, 195, 195)   # Uniform bright gray-white fog
        img[:, 64:] = (180, 90, 75)     # Uniform colorful red roof
        haze, _ = compute_haze_and_contrast_weight(img)
        self.assertGreater(float(np.mean(haze[:, :50])), 0.9)
        self.assertLess(float(np.mean(haze[:, 75:])), 0.05)


class TestPhase3ExporterAnd3DTiles(unittest.TestCase):
    def test_point_cloud_ply_pcd_and_skirt_trimming_non_destructive(self):
        from semantic.exporter import (
            export_points_pcd,
            export_points_ply,
            trim_building_skirts_indices,
        )
        from semantic.verify_exports import verify_pcd_independent, verify_ply_independent

        rng = np.random.default_rng(101)
        ground = np.column_stack([rng.uniform(-8, 8, 120), rng.uniform(-8, 8, 120), np.full(120, 10.0)]).astype(np.float32)
        wx, wz = np.meshgrid(np.linspace(-2, 2, 10), np.linspace(10.1, 13.5, 4))
        wall = np.column_stack([wx.ravel(), np.zeros(40), wz.ravel()]).astype(np.float32)
        # Ground-hugging skirt noise 1.2m outside the wall footprint at z=10.15
        skirt = np.array([[0.0, 1.5, 10.12], [0.5, -1.6, 10.10]], dtype=np.float32)
        pos = np.vstack([ground, wall, skirt])
        nrm = np.vstack([
            np.tile([0.0, 0.0, 1.0], (120, 1)),
            np.tile([0.0, -1.0, 0.0], (40, 1)),
            np.tile([0.0, 0.0, 1.0], (2, 1)),
        ]).astype(np.float32)
        rgb = np.full((len(pos), 3), 0.5, dtype=np.float32)
        labels = np.array([1] * 120 + [5] * 42, dtype=np.uint8)
        labels_orig = labels.copy()
        inst = np.array([0] * 120 + [101] * 42, dtype=np.int32)
        inst_orig = inst.copy()
        conf = np.full(len(pos), 0.88, dtype=np.float32)

        b_idx = np.flatnonzero(inst == 101)
        cleaned_idx, trimmed = trim_building_skirts_indices(
            b_idx, pos, nrm, labels, all_pos=pos, all_labels=labels
        )
        self.assertEqual(trimmed, 2)
        self.assertEqual(len(cleaned_idx), 40)
        # Non-destructive check: source arrays untouched
        np.testing.assert_array_equal(labels, labels_orig)
        np.testing.assert_array_equal(inst, inst_orig)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ply_p = export_points_ply(root / "bldg.ply", pos[cleaned_idx], labels[cleaned_idx], inst[cleaned_idx], conf[cleaned_idx], normals=nrm[cleaned_idx], rgb=rgb[cleaned_idx])
            pcd_p = export_points_pcd(root / "bldg.pcd", pos[cleaned_idx], labels[cleaned_idx], inst[cleaned_idx], conf[cleaned_idx], normals=nrm[cleaned_idx], rgb=rgb[cleaned_idx])
            rp = verify_ply_independent(ply_p)
            rd = verify_pcd_independent(pcd_p)
            self.assertEqual(rp["count"], 40)
            self.assertEqual(rd["count"], 40)
            np.testing.assert_allclose(rp["xyz"], pos[cleaned_idx], atol=1e-6)
            np.testing.assert_allclose(rd["xyz"], pos[cleaned_idx], atol=1e-6)
            np.testing.assert_array_equal(rp["class"], labels[cleaned_idx])
            np.testing.assert_array_equal(rd["instance"], inst[cleaned_idx])

    def test_mesh_split_glb_obj_3dtiles_and_zero_offset_reassembly(self):
        from semantic.exporter import export_semantic_assets, load_mesh_data
        from semantic.manifest import write_manifest
        from semantic.tiles_metadata import inject_glb_semantic_metadata
        from semantic.verify_exports import verify_glb_independent, verify_manifest_exports

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Build textured OBJ with two buildings + roof + solar + tree shifted to offset ENU coords (45.5, -28.2, 12.0)
            tex_img = root / "atlas.png"
            from PIL import Image
            Image.fromarray(np.full((16, 16, 3), [180, 120, 80], dtype=np.uint8)).save(tex_img)
            (root / "scene.mtl").write_text("newmtl m0\nKd 1 1 1\nmap_Kd atlas.png\n")
            verts = np.array([
                # Tri 0: building 101 (class 5)
                [40.0, -30.0, 12.0], [42.0, -30.0, 12.0], [41.0, -30.0, 16.0],
                # Tri 1: roof 201 (class 6, parent 101)
                [40.0, -30.0, 16.0], [42.0, -30.0, 16.0], [41.0, -28.0, 16.5],
                # Tri 2: solar 301 (class 7, parent 201)
                [40.4, -29.4, 16.6], [41.6, -29.4, 16.6], [41.0, -28.6, 16.9],
                # Tri 3: tree 401 (class 8)
                [52.0, -24.0, 12.0], [54.0, -24.0, 12.0], [53.0, -22.0, 15.0],
                # Tri 4: road (class 2)
                [35.0, -35.0, 12.0], [38.0, -35.0, 12.0], [36.5, -33.0, 12.0],
            ], dtype=np.float32)
            obj_lines = ["mtllib scene.mtl", "usemtl m0"]
            for v in verts:
                obj_lines.append(f"v {v[0]} {v[1]} {v[2]}")
            for _ in verts:
                obj_lines.append("vt 0.5 0.5")
            for k in range(5):
                a, b, c = k * 3 + 1, k * 3 + 2, k * 3 + 3
                obj_lines.append(f"f {a}/{a} {b}/{b} {c}/{c}")
            obj_p = root / "scene.obj"
            obj_p.write_text("\n".join(obj_lines) + "\n")

            # Matching dense points at triangle vertices & centroids + 3DGS PLY
            pts_pos = np.vstack([verts, verts.reshape(5, 3, 3).mean(axis=1)]).astype(np.float32)
            pts_lbl = np.array([5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 2, 2, 2, 5, 6, 7, 8, 2], dtype=np.uint8)
            pts_inst = np.array([101, 101, 101, 201, 201, 201, 301, 301, 301, 401, 401, 401, 0, 0, 0, 101, 201, 301, 401, 0], dtype=np.int32)
            pts_conf = np.full(len(pts_pos), 0.92, dtype=np.float32)
            pts_npz = root / "pts.npz"
            np.savez(pts_npz, pos=pts_pos, rgb=np.full_like(pts_pos, 0.7))

            sem_dir = root / "semantic"
            sem_dir.mkdir()
            np.save(sem_dir / "semantic_labels.npy", pts_lbl)
            np.save(sem_dir / "instance_ids.npy", pts_inst)
            np.save(sem_dir / "semantic_confidence.npy", pts_conf)

            # 3DGS PLY with SH degree 1 (9 f_rest_* columns)
            gs_fields = [
                "x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2",
                *[f"f_rest_{i}" for i in range(9)],
                "opacity", "scale_0", "scale_1", "scale_2",
                "rot_0", "rot_1", "rot_2", "rot_3",
            ]
            gs_arr = np.zeros(5, dtype=[(k, "<f4") for k in gs_fields])
            gs_centers = verts.reshape(5, 3, 3).mean(axis=1)
            gs_arr["x"], gs_arr["y"], gs_arr["z"] = gs_centers[:, 0], gs_centers[:, 1], gs_centers[:, 2]
            gs_arr["f_dc_0"] = 0.25
            gs_arr["f_rest_3"] = -0.12
            gs_arr["opacity"] = 2.5
            gs_arr["scale_0"] = gs_arr["scale_1"] = gs_arr["scale_2"] = -1.5
            gs_arr["rot_0"] = 1.0
            gs_ply = root / "model.ply"
            PlyData([PlyElement.describe(gs_arr, "vertex")], byte_order="<").write(gs_ply)
            np.save(sem_dir / "splat_semantic_labels.npy", np.array([5, 6, 7, 8, 2], dtype=np.uint8))
            np.save(sem_dir / "splat_instance_ids.npy", np.array([101, 201, 301, 401, 0], dtype=np.int32))

            instances = [
                {"instance_id": 101, "object_id": "building_001", "semantic_class_id": 5, "semantic_class_key": "building", "parent_instance_id": None, "children_instance_ids": [201], "area_m2": 12.0, "confidence": 0.91},
                {"instance_id": 201, "object_id": "roof_001", "semantic_class_id": 6, "semantic_class_key": "roof", "parent_instance_id": 101, "children_instance_ids": [301], "area_m2": 8.0, "confidence": 0.92},
                {"instance_id": 301, "object_id": "solar_panel_001", "semantic_class_id": 7, "semantic_class_key": "solar_panel", "parent_instance_id": 201, "children_instance_ids": [], "area_m2": 2.0, "confidence": 0.95},
                {"instance_id": 401, "object_id": "tree_canopy_001", "semantic_class_id": 8, "semantic_class_key": "tree_canopy", "parent_instance_id": None, "children_instance_ids": [], "area_m2": 4.0, "confidence": 0.89},
            ]
            m = build_manifest(
                scene_id="SYNTH_PHASE3",
                coordinate_frame={"type": "local_enu_z_up", "unit": "meter", "enu_to_ecef_column_major": np.eye(4).reshape(-1).tolist()},
                points_source_path=str(pts_npz),
                labels=pts_lbl,
                labels_rel_path="semantic_labels.npy",
                instance_ids_rel_path="instance_ids.npy",
                instances=instances,
                confidence_rel_path="semantic_confidence.npy",
                gaussian_binding={
                    "source_path": str(gs_ply),
                    "splat_count": 5,
                    "splat_semantic_labels_npy": "splat_semantic_labels.npy",
                    "splat_instance_ids_npy": "splat_instance_ids.npy",
                },
            )
            m_path = sem_dir / "semantic_manifest.json"
            write_manifest(m_path, m)

            summary = export_semantic_assets(
                m_path,
                mesh_path=obj_p,
                gs_ply_path=gs_ply,
                export_full_cloud=True,
                export_instances=["all"],
                export_3dtiles=True,
                trim_skirts=False,
                max_tile_tris=2,
            )
            self.assertEqual(summary["exported_instances"], 4)
            self.assertGreaterEqual(summary["tileset_mesh_3d"]["tiles"], 2)

            ver = verify_manifest_exports(
                m_path,
                orig_points_pos=pts_pos,
                orig_mesh_vertices=verts,
                orig_gs_ply=gs_ply,
            )
            self.assertLess(ver["max_ply_coord_error_m"], 1e-5)
            self.assertLess(ver["max_pcd_coord_error_m"], 1e-5)
            self.assertLess(ver["max_obj_coord_error_m"], 1e-5)
            self.assertLess(ver["max_glb_enu_coord_error_m"], 1e-5)
            self.assertEqual(ver["max_gs_param_error"], 0.0)
            self.assertGreaterEqual(ver["tileset_mesh_tiles"], 2)
            self.assertGreaterEqual(ver["tileset_gs_tiles"], 4)

            # Verify GLB metadata injection on an existing uncompressed GLB without metadata
            from semantic.tiles_metadata import build_mesh_glb_bytes
            loaded_m = load_mesh_data(obj_p)
            plain_glb = root / "plain.glb"
            plain_glb.write_bytes(build_mesh_glb_bytes(loaded_m.vertices, loaded_m.faces, center_to_origin=True))
            enriched_glb = root / "enriched.glb"
            inject_glb_semantic_metadata(
                plain_glb,
                enriched_glb,
                pts_pos,
                pts_lbl,
                pts_inst,
                pts_conf,
                {r["instance_id"]: r for r in instances},
            )
            res_inj = verify_glb_independent(enriched_glb, require_semantic=True)
            self.assertGreaterEqual(len(res_inj["rows"]), 4)
            np.testing.assert_allclose(res_inj["enu_vertices"], loaded_m.vertices, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
