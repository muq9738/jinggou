"""Unit tests for Phase 4 interactive semantic overrides and preview stream."""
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

from semantic.cli import main as cli_main  # noqa: E402
from semantic.manifest import build_manifest, write_manifest  # noqa: E402
from semantic.overrides import OVERRIDES_SCHEMA, apply_override, build_points_stream  # noqa: E402


def _write_test_ply(path: Path, pos: np.ndarray) -> None:
    arr = np.empty(len(pos), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
    arr["x"] = pos[:, 0]
    arr["y"] = pos[:, 1]
    arr["z"] = pos[:, 2]
    PlyData([PlyElement.describe(arr, "vertex")], byte_order="<").write(path)


def _make_synthetic_scene(tmp: Path) -> tuple[Path, Path]:
    # 2 buildings (101, 102), 1 roof (201, child of 101), 1 solar (301, child of 201), 1 tree (401)
    rng = np.random.default_rng(7)
    b1 = rng.uniform([0, 0, 0], [4, 4, 5], (120, 3)).astype(np.float32)
    b2 = rng.uniform([4.2, 0, 0], [9, 4, 5], (120, 3)).astype(np.float32)
    r1 = rng.uniform([0.2, 0.2, 5.1], [3.8, 3.8, 5.4], (60, 3)).astype(np.float32)
    s1 = rng.uniform([0.5, 0.5, 5.5], [2.0, 2.0, 5.6], (30, 3)).astype(np.float32)
    t1 = rng.uniform([12, 12, 0], [15, 15, 4], (60, 3)).astype(np.float32)
    pos = np.vstack([b1, b2, r1, s1, t1])

    labels = np.array([5] * 120 + [5] * 120 + [6] * 60 + [7] * 30 + [8] * 60, dtype=np.uint8)
    inst = np.array([101] * 120 + [102] * 120 + [201] * 60 + [301] * 30 + [401] * 60, dtype=np.int32)
    conf = np.full(len(pos), 0.85, dtype=np.float32)
    sup = np.full(len(pos), 4, dtype=np.int32)

    pts_path = tmp / "points.npz"
    np.savez(pts_path, pos=pos)

    sem_dir = tmp / "semantic"
    sem_dir.mkdir(parents=True, exist_ok=True)
    np.save(sem_dir / "semantic_labels.npy", labels)
    np.save(sem_dir / "instance_ids.npy", inst)
    np.save(sem_dir / "semantic_confidence.npy", conf)
    np.save(sem_dir / "semantic_support_views.npy", sup)

    # Also add splat binding with 1:1 points to verify splat sync
    gs_ply = tmp / "model.ply"
    _write_test_ply(gs_ply, pos)
    np.save(sem_dir / "splat_semantic_labels.npy", labels)
    np.save(sem_dir / "splat_instance_ids.npy", inst)
    np.save(sem_dir / "splat_confidence.npy", conf)

    instances = [
        {
            "instance_id": 101,
            "object_id": "building_001",
            "semantic_class_id": 5,
            "semantic_class_key": "building",
            "parent_instance_id": None,
            "children_instance_ids": [201],
            "bbox_min": [0.0, 0.0, 0.0],
            "bbox_max": [4.0, 4.0, 5.6],
            "centroid": [2.0, 2.0, 2.5],
            "oriented_bbox": {"center": [2.0, 2.0, 2.8], "size": [4.0, 4.0, 5.6], "yaw_rad": 0.0},
            "area_m2": 16.0,
            "point_count": 120,
            "family_point_count": 210,
            "confidence": 0.85,
            "effective_views": 4,
            "support_ratio": 1.0,
            "quality_hint": "well_observed",
            "source_images": ["cam0.jpg", "cam1.jpg"],
        },
        {
            "instance_id": 102,
            "object_id": "building_002",
            "semantic_class_id": 5,
            "semantic_class_key": "building",
            "parent_instance_id": None,
            "children_instance_ids": [],
            "bbox_min": [4.2, 0.0, 0.0],
            "bbox_max": [9.0, 4.0, 5.0],
            "centroid": [6.6, 2.0, 2.5],
            "oriented_bbox": {"center": [6.6, 2.0, 2.5], "size": [4.8, 4.0, 5.0], "yaw_rad": 0.0},
            "area_m2": 19.2,
            "point_count": 120,
            "family_point_count": 120,
            "confidence": 0.85,
            "effective_views": 4,
            "support_ratio": 1.0,
            "quality_hint": "well_observed",
            "source_images": ["cam2.jpg"],
        },
        {
            "instance_id": 201,
            "object_id": "roof_001",
            "semantic_class_id": 6,
            "semantic_class_key": "roof",
            "parent_instance_id": 101,
            "children_instance_ids": [301],
            "bbox_min": [0.2, 0.2, 5.1],
            "bbox_max": [3.8, 3.8, 5.6],
            "centroid": [2.0, 2.0, 5.3],
            "oriented_bbox": {"center": [2.0, 2.0, 5.35], "size": [3.6, 3.6, 0.5], "yaw_rad": 0.0},
            "area_m2": 12.9,
            "point_count": 60,
            "family_point_count": 90,
            "confidence": 0.85,
            "effective_views": 4,
            "support_ratio": 1.0,
            "quality_hint": "well_observed",
            "source_images": ["cam0.jpg"],
        },
        {
            "instance_id": 301,
            "object_id": "solar_panel_001",
            "semantic_class_id": 7,
            "semantic_class_key": "solar_panel",
            "parent_instance_id": 201,
            "children_instance_ids": [],
            "bbox_min": [0.5, 0.5, 5.5],
            "bbox_max": [2.0, 2.0, 5.6],
            "centroid": [1.25, 1.25, 5.55],
            "oriented_bbox": {"center": [1.25, 1.25, 5.55], "size": [1.5, 1.5, 0.1], "yaw_rad": 0.0},
            "area_m2": 2.2,
            "point_count": 30,
            "family_point_count": 30,
            "confidence": 0.85,
            "effective_views": 4,
            "support_ratio": 1.0,
            "quality_hint": "well_observed",
            "source_images": ["cam0.jpg"],
        },
        {
            "instance_id": 401,
            "object_id": "tree_canopy_001",
            "semantic_class_id": 8,
            "semantic_class_key": "tree_canopy",
            "parent_instance_id": None,
            "children_instance_ids": [],
            "bbox_min": [12.0, 12.0, 0.0],
            "bbox_max": [15.0, 15.0, 4.0],
            "centroid": [13.5, 13.5, 2.0],
            "oriented_bbox": {"center": [13.5, 13.5, 2.0], "size": [3.0, 3.0, 4.0], "yaw_rad": 0.0},
            "area_m2": 9.0,
            "point_count": 60,
            "family_point_count": 60,
            "confidence": 0.85,
            "effective_views": 3,
            "support_ratio": 1.0,
            "quality_hint": "well_observed",
            "source_images": ["cam1.jpg"],
        },
    ]
    manifest = build_manifest(
        scene_id="synthetic_scene",
        coordinate_frame={"type": "local_enu_z_up", "unit": "meter"},
        points_source_path=str(pts_path),
        labels=labels,
        labels_rel_path="semantic_labels.npy",
        instance_ids_rel_path="instance_ids.npy",
        instances=instances,
        confidence_rel_path="semantic_confidence.npy",
        support_views_rel_path="semantic_support_views.npy",
        gaussian_binding={
            "source_path": str(gs_ply),
            "splat_count": int(len(pos)),
            "splat_semantic_labels_npy": "splat_semantic_labels.npy",
            "splat_instance_ids_npy": "splat_instance_ids.npy",
            "splat_confidence_npy": "splat_confidence.npy",
        },
    )
    manifest_path = sem_dir / "semantic_manifest.json"
    write_manifest(manifest_path, manifest)
    return sem_dir, manifest_path


class TestSemanticOverrides(unittest.TestCase):
    def test_merge_split_and_reclassify_preserve_consistency(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sem_dir, manifest_path = _make_synthetic_scene(Path(td))

            # Build initial preview stream and verify stride-6 buffer
            stream_path, stream_meta = build_points_stream(manifest_path, max_points=1000)
            self.assertEqual(stream_meta["count"], 390)
            self.assertEqual(stream_meta["stride"], 6)
            arr = np.frombuffer(stream_path.read_bytes(), dtype="<f4").reshape(-1, 6)
            self.assertEqual(arr.shape, (390, 6))

            # 1) Merge buildings 101 and 102
            res_merge = apply_override(manifest_path, {"action": "merge", "instance_ids": [101, 102]})
            self.assertEqual(res_merge["instances_total"], 4)
            self.assertFalse(stream_path.exists())  # preview cache invalidated

            inst_arr = np.load(sem_dir / "instance_ids.npy")
            self.assertEqual(int(np.count_nonzero(inst_arr == 101)), 240)
            self.assertEqual(int(np.count_nonzero(inst_arr == 102)), 0)
            splat_inst = np.load(sem_dir / "splat_instance_ids.npy")
            self.assertEqual(int(np.count_nonzero(splat_inst == 101)), 240)

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            b101 = next(r for r in manifest["instances"] if r["instance_id"] == 101)
            self.assertEqual(b101["children_instance_ids"], [201])
            self.assertEqual(sorted(b101["source_images"]), ["cam0.jpg", "cam1.jpg", "cam2.jpg"])
            self.assertGreater(b101["area_m2"], 25.0)

            # 2) Split merged building 101 via region_growing / principal_axis into 2 parts
            res_split = apply_override(manifest_path, {"action": "split", "instance_id": 101, "method": "principal_axis", "parts": 2})
            self.assertEqual(res_split["instances_total"], 5)
            new_ids = res_split["operation"]["summary"]["result_instance_ids"]
            self.assertEqual(len(new_ids), 2)
            self.assertEqual(new_ids[0], 101)
            inst_arr2 = np.load(sem_dir / "instance_ids.npy")
            self.assertGreater(int(np.count_nonzero(inst_arr2 == new_ids[0])), 80)
            self.assertGreater(int(np.count_nonzero(inst_arr2 == new_ids[1])), 80)

            # Child roof 201 should stay attached to one of the two split parts
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            r201 = next(r for r in manifest["instances"] if r["instance_id"] == 201)
            self.assertIn(r201["parent_instance_id"], new_ids)

            # 3) Reclassify tree 401 -> building (5) then -> shrub_grass (9, non-instance class)
            apply_override(manifest_path, {"action": "reclassify", "instance_id": 401, "class_id": 5})
            lbl_arr = np.load(sem_dir / "semantic_labels.npy")
            self.assertTrue(np.all(lbl_arr[np.load(sem_dir / "instance_ids.npy") == 401] == 5))

            res_reclass_non = apply_override(manifest_path, {"action": "reclassify", "instance_id": 401, "class_key": "shrub_grass"})
            self.assertEqual(res_reclass_non["instances_total"], 4)
            self.assertEqual(int(np.count_nonzero(np.load(sem_dir / "instance_ids.npy") == 401)), 0)
            self.assertEqual(int(np.count_nonzero(np.load(sem_dir / "semantic_labels.npy") == 9)), 60)

            # Check overrides file & history have no custom hash/lock fields
            ov_doc = json.loads((sem_dir / "semantic_overrides.json").read_text(encoding="utf-8"))
            self.assertEqual(ov_doc["schema"], OVERRIDES_SCHEMA)
            self.assertEqual(len(ov_doc["operations"]), 4)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["overrides_history"]), 4)
            raw_text = (sem_dir / "semantic_overrides.json").read_text(encoding="utf-8") + manifest_path.read_text(encoding="utf-8")
            for forbidden in ("sha256", "sha512", "md5", "content_hash", "signature", "digest"):
                self.assertNotIn(forbidden, raw_text.lower())

    def test_bbox_and_plane_split_and_cli_integration(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sem_dir, manifest_path = _make_synthetic_scene(Path(td))
            ov_file = Path(td) / "op.json"
            ov_file.write_text(
                json.dumps({"action": "split", "instance_id": 102, "method": "plane", "axis": "x"}),
                encoding="utf-8",
            )
            rc = cli_main(["--out-dir", str(sem_dir), "--override-file", str(ov_file)])
            self.assertEqual(rc, 0)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["instances"]), 6)

            rc_stream = cli_main(["--out-dir", str(sem_dir), "--points-stream", "--max-stream-points", "5000"])
            self.assertEqual(rc_stream, 0)
            self.assertTrue((sem_dir / "preview_points_points_5000.bin").is_file())

    def test_bbox_split_and_region_growing_split(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sem_dir, manifest_path = _make_synthetic_scene(Path(td))
            res_rg = apply_override(
                manifest_path,
                {"action": "split", "instance_id": 102, "method": "region_growing", "parts": 2},
            )
            self.assertEqual(len(res_rg["operation"]["summary"]["result_instance_ids"]), 2)

            res_box = apply_override(
                manifest_path,
                {
                    "action": "split",
                    "instance_id": 101,
                    "method": "bbox",
                    "split_bbox_min": [0.0, 0.0, 0.0],
                    "split_bbox_max": [2.0, 4.0, 5.5],
                },
            )
            self.assertEqual(len(res_box["operation"]["summary"]["result_instance_ids"]), 2)
            self.assertEqual(res_box["instances_total"], 7)


if __name__ == "__main__":
    unittest.main()
