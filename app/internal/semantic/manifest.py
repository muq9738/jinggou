"""Non-destructive semantic asset manifest writer (uavtools.semantic_assets.v1)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .taxonomy import FRAMETRAIL_CLASS_TO_LAYER, TAXONOMY_V1, taxonomy_records

MANIFEST_SCHEMA = "uavtools.semantic_assets.v1"


def compute_coverage_summary(labels: np.ndarray) -> dict[str, Any]:
    """Compute coverage_summary dict from a 1D uint8 semantic label array."""
    unique_ids, counts = np.unique(labels, return_counts=True)
    class_counts = {str(int(cid)): int(cnt) for cid, cnt in zip(unique_ids, counts)}
    total = int(len(labels))
    unknown_cnt = int(class_counts.get("0", 0))
    anomaly_cnt = int(class_counts.get("12", 0))
    labeled_cnt = max(0, total - unknown_cnt - anomaly_cnt)
    return {
        "total_points": total,
        "labeled_ratio": round(labeled_cnt / max(total, 1), 6),
        "unknown_ratio": round(unknown_cnt / max(total, 1), 6),
        "anomaly_low_support_ratio": round(anomaly_cnt / max(total, 1), 6),
        "class_counts": class_counts,
        "class_summary": [
            {
                "id": c.id,
                "key": c.key,
                "count": int(class_counts.get(str(c.id), 0)),
            }
            for c in TAXONOMY_V1
            if int(class_counts.get(str(c.id), 0)) > 0
        ],
    }


def build_manifest(
    *,
    scene_id: str,
    coordinate_frame: dict[str, Any],
    points_source_path: str,
    labels: np.ndarray,
    labels_rel_path: str,
    instance_ids_rel_path: str | None = None,
    instances: list[dict[str, Any]] | None = None,
    confidence_rel_path: str | None = None,
    support_views_rel_path: str | None = None,
    gaussian_binding: dict[str, Any] | None = None,
    mesh_binding: dict[str, Any] | None = None,
    inference_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct semantic_manifest.json without custom hashes or content locks."""
    total = int(len(labels))
    bindings: dict[str, Any] = {
        "points": {
            "source_path": points_source_path,
            "count": total,
            "semantic_labels_npy": labels_rel_path,
            "dtype": "uint8",
            "order_preserved": True,
        }
    }
    if instance_ids_rel_path:
        bindings["points"]["instance_ids_npy"] = instance_ids_rel_path
        bindings["points"]["instance_dtype"] = "int32"
    if confidence_rel_path:
        bindings["points"]["confidence_npy"] = confidence_rel_path
    if support_views_rel_path:
        bindings["points"]["support_views_npy"] = support_views_rel_path
    if mesh_binding:
        bindings["mesh"] = mesh_binding
    if gaussian_binding:
        bindings["gaussian"] = gaussian_binding

    return {
        "schema": MANIFEST_SCHEMA,
        "scene_id": scene_id,
        "coordinate_frame": coordinate_frame,
        "taxonomy": taxonomy_records(),
        "frametrail_class_to_layer": dict(FRAMETRAIL_CLASS_TO_LAYER),
        "bindings": bindings,
        "instances": instances or [],
        "coverage_summary": compute_coverage_summary(labels),
        "inference_meta": inference_meta or {
            "models": [],
            "backend": "unknown",
            "runtime_seconds": 0.0,
            "peak_memory_mb": 0.0,
            "ground_truth_evaluated": False,
        },
    }


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
