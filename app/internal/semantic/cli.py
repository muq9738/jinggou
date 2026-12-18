"""CLI entrypoint for UAVTools 2D->3D semantic and cross-view instance segmentation."""
from __future__ import annotations

import os
import sys

if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .backproject3d import BackprojectionConfig, backproject_2d_to_3d
from .cameras import SemanticCamera, load_external_scene, load_uavtools_scene
from .exporter import export_semantic_assets
from .gaussian_splats import assign_splat_instances, backproject_gaussians_ply
from .instances3d import InstanceConfig, segment_3d_instances
from .manifest import build_manifest, write_manifest
from .overrides import apply_override, build_points_stream
from .segment2d import infer_or_load_2d_cache
from .taxonomy import FRAMETRAIL_CLASS_TO_LAYER
from .visualize import render_3d_qa_suite, save_2d_overlay


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="UAVTools occlusion-aware 2D->3D semantic segmentation")
    p.add_argument("--work-dir", type=Path, help="UAVTools native reconstruction workspace directory")
    p.add_argument("--cameras-json", type=Path, help="External aligned cameras JSON (undistorted_cams_v2.json)")
    p.add_argument("--images-dir", type=Path, help="Directory containing undistorted camera images")
    p.add_argument("--zmaps-npz", type=Path, help="Optional mesh_and_zmaps.npz providing z_maps")
    p.add_argument("--points", type=Path, help="Target point cloud (.npz, .ply, .pcd)")
    p.add_argument("--gs-ply", type=Path, help="Optional 3DGS PLY for alpha-transmission semantic labeling")
    p.add_argument("--tileset-json", type=Path, help="Optional tileset.json for ENU->ECEF metadata")
    p.add_argument("--scene-id", type=str, default=None, help="Scene identifier for manifest")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for semantic artifacts")
    p.add_argument("--backend", choices=["hybrid", "mask2former"], default="hybrid")
    p.add_argument("--device", type=str, default=None, help="Torch device (mps/cuda/cpu)")
    p.add_argument("--overwrite-2d", action="store_true", help="Re-run 2D inference even if cache exists")
    p.add_argument("--no-geo-priors", action="store_true", help="Disable nDSM/normal geometric priors")
    p.add_argument("--render-qa", action="store_true", help="Render 2D overlays and 3D QA visual images")
    p.add_argument("--export", action="store_true", help="Run Phase 3 non-destructive multi-format asset export")
    p.add_argument("--export-only", action="store_true", help="Skip 2D/3D inference and export assets from existing semantic_manifest.json in --out-dir")
    p.add_argument("--mesh", type=Path, help="Optional mesh source (.npz, .obj, .ply) for GLB/OBJ/3D Tiles export")
    p.add_argument("--export-full-cloud", action="store_true", help="Also export full-scene semantic PLY and PCD")
    p.add_argument("--export-classes", nargs="*", default=None, help="Class keys to export (default: core classes; pass 'all' for all)")
    p.add_argument("--export-instances", nargs="*", default=None, help="Instance object_ids to export (default: representative top; pass 'all' for all)")
    p.add_argument("--max-export-instances", type=int, default=24, help="Max instances when --export-instances is omitted")
    p.add_argument("--no-export-3dtiles", action="store_true", help="Disable 3D Tiles 1.1 semantic metadata tileset export")
    p.add_argument("--no-trim-skirts", action="store_true", help="Disable optional building skirt trimming during instance export")
    p.add_argument("--override-file", type=Path, help="Apply interactive override JSON file to existing manifest in --out-dir")
    p.add_argument("--override-json", type=str, help="Apply inline interactive override JSON to existing manifest in --out-dir")
    p.add_argument("--points-stream", action="store_true", help="Build/locate Float32 stride-6 preview stream for --out-dir")
    p.add_argument("--stream-target", choices=["auto", "points", "gaussian"], default="auto")
    p.add_argument("--max-stream-points", type=int, default=400000)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t_start = time.perf_counter()

    if args.override_file is not None or args.override_json is not None:
        manifest_path = args.out_dir / "semantic_manifest.json"
        if not manifest_path.is_file():
            raise SystemExit(f"Missing semantic_manifest.json in {args.out_dir}")
        raw_ov = (
            args.override_file.read_text(encoding="utf-8")
            if args.override_file is not None
            else str(args.override_json)
        )
        payload = json.loads(raw_ov)
        ops = payload if isinstance(payload, list) else payload.get("operations") if isinstance(payload, dict) and "operations" in payload else [payload]
        last_res: dict | None = None
        for op in ops:
            last_res = apply_override(
                manifest_path,
                op,
                points_path=args.points,
                gs_ply_path=args.gs_ply,
            )
        print(json.dumps(last_res or {"status": "ok"}, ensure_ascii=False))
        return 0

    if args.points_stream:
        manifest_path = args.out_dir / "semantic_manifest.json"
        if not manifest_path.is_file():
            raise SystemExit(f"Missing semantic_manifest.json in {args.out_dir}")
        bin_path, meta = build_points_stream(
            manifest_path,
            target=args.stream_target,
            max_points=args.max_stream_points,
            points_path=args.points,
            gs_ply_path=args.gs_ply,
        )
        print(json.dumps({"path": str(bin_path), **meta}, ensure_ascii=False))
        return 0

    if args.export_only:
        manifest_path = args.out_dir / "semantic_manifest.json"
        if not manifest_path.is_file():
            raise SystemExit(f"Missing semantic_manifest.json in {args.out_dir}")
        gs_align = None
        if args.cameras_json and args.cameras_json.is_file():
            meta = json.loads(args.cameras_json.read_text(encoding="utf-8"))
            if {"R_align", "t_align", "scale"}.issubset(meta.keys()):
                gs_align = {"R_align": meta["R_align"], "t_align": meta["t_align"], "scale": float(meta["scale"])}
        mesh_path = args.mesh or args.zmaps_npz
        if mesh_path is None and args.work_dir is not None:
            for cand in (args.work_dir / "mvs/textured/model.obj", args.work_dir / "mvs/scene_mesh.ply"):
                if cand.is_file():
                    mesh_path = cand
                    break
        if mesh_path is None:
            m_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
            m_src = ((m_doc.get("bindings") or {}).get("mesh") or {}).get("source_path")
            if m_src and Path(m_src).is_file():
                mesh_path = Path(m_src)
        summary = export_semantic_assets(
            manifest_path,
            points_path=args.points,
            mesh_path=mesh_path,
            gs_ply_path=args.gs_ply,
            gs_align=gs_align,
            export_full_cloud=args.export_full_cloud,
            export_classes=args.export_classes,
            export_instances=args.export_instances,
            export_3dtiles=not args.no_export_3dtiles,
            trim_skirts=not args.no_trim_skirts,
            max_instances=args.max_export_instances,
        )
        print(json.dumps({"manifest": str(manifest_path), **summary}, ensure_ascii=False))
        return 0

    if args.work_dir is not None:
        scene = load_uavtools_scene(args.work_dir, points_path=args.points, scene_id=args.scene_id)
    elif args.cameras_json and args.images_dir and args.points:
        scene = load_external_scene(
            cameras_json=args.cameras_json,
            images_dir=args.images_dir,
            points_path=args.points,
            zmaps_npz=args.zmaps_npz,
            scene_id=args.scene_id,
            tileset_json=args.tileset_json,
        )
    else:
        raise SystemExit("Specify either --work-dir OR (--cameras-json + --images-dir + --points)")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_2d = out_dir / "cache_2d"

    cache_paths, meta_2d = infer_or_load_2d_cache(
        scene.cameras,
        backend=args.backend,
        device=args.device,
        cache_dir=cache_2d,
        overwrite=args.overwrite_2d,
    )

    def load_2d(cam: SemanticCamera) -> tuple[np.ndarray, np.ndarray]:
        with np.load(cache_paths[cam.index]) as data:
            return data["class_map"], (data["conf_q"].astype(np.float32) / 255.0)

    def load_2d_inst(cam: SemanticCamera):
        with np.load(cache_paths[cam.index]) as data:
            inst_map = data["inst_map"] if "inst_map" in data else None
            inst_cls = data["inst_classes"] if "inst_classes" in data else None
            bldg_map = data["bldg_inst_map"] if "bldg_inst_map" in data else None
            bldg_sc = data["bldg_inst_scores"] if "bldg_inst_scores" in data else None
            return inst_map, inst_cls, bldg_map, bldg_sc

    cfg = BackprojectionConfig(use_geometric_priors=not args.no_geo_priors)
    res3d = backproject_2d_to_3d(
        scene.points.pos,
        scene.cameras,
        load_2d,
        normals=scene.points.nrm,
        config=cfg,
    )

    inst_res = segment_3d_instances(
        scene.points.pos,
        res3d.normals if res3d.normals is not None else np.zeros_like(scene.points.pos),
        res3d.labels,
        res3d.confidence,
        res3d.support_views,
        res3d.conflict_views,
        res3d.ndsm,
        scene.cameras,
        load_2d_inst,
        config=InstanceConfig(),
    )

    # Strictly verify vertex count and order invariance
    assert len(inst_res.labels) == len(scene.points.pos), "Vertex count mismatch"
    assert len(inst_res.instance_ids) == len(scene.points.pos), "Instance ID vertex count mismatch"

    labels_path = out_dir / "semantic_labels.npy"
    inst_path = out_dir / "instance_ids.npy"
    conf_path = out_dir / "semantic_confidence.npy"
    support_path = out_dir / "semantic_support_views.npy"
    np.save(labels_path, inst_res.labels)
    np.save(inst_path, inst_res.instance_ids)
    np.save(conf_path, res3d.confidence)
    np.save(support_path, res3d.support_views)

    gs_binding = None
    if args.gs_ply is not None and args.gs_ply.is_file():
        gs_lbl, gs_conf, _ = backproject_gaussians_ply(
            args.gs_ply,
            scene.cameras,
            load_2d,
            gs_align=scene.gs_align,
            cache_dir=out_dir / "native_cache",
        )
        gs_inst = assign_splat_instances(
            args.gs_ply,
            gs_lbl,
            scene.points.pos,
            inst_res.labels,
            inst_res.instance_ids,
            gs_align=scene.gs_align,
        )
        gs_lbl_p = out_dir / "splat_semantic_labels.npy"
        gs_inst_p = out_dir / "splat_instance_ids.npy"
        gs_conf_p = out_dir / "splat_confidence.npy"
        np.save(gs_lbl_p, gs_lbl)
        np.save(gs_inst_p, gs_inst)
        np.save(gs_conf_p, gs_conf)
        gs_binding = {
            "source_path": str(args.gs_ply),
            "splat_count": int(len(gs_lbl)),
            "splat_semantic_labels_npy": gs_lbl_p.name,
            "splat_instance_ids_npy": gs_inst_p.name,
            "splat_confidence_npy": gs_conf_p.name,
            **({"gs_align": scene.gs_align} if scene.gs_align is not None else {}),
        }

    total_s = round(time.perf_counter() - t_start, 2)
    rss_mb = _peak_rss_mb()
    manifest = build_manifest(
        scene_id=scene.scene_id,
        coordinate_frame=scene.coordinate_frame,
        points_source_path=scene.points.source_path,
        labels=inst_res.labels,
        labels_rel_path=labels_path.name,
        instance_ids_rel_path=inst_path.name,
        instances=inst_res.instances,
        confidence_rel_path=conf_path.name,
        support_views_rel_path=support_path.name,
        gaussian_binding=gs_binding,
        inference_meta={
            "models": meta_2d["models"],
            "segmenter_backend": meta_2d["segmenter"],
            "backend": meta_2d["backend"],
            "runtime_seconds": total_s,
            "inference_2d_seconds": meta_2d["inference_seconds"],
            "avg_2d_view_seconds": meta_2d["avg_view_seconds"],
            "peak_memory_mb": rss_mb,
            "ground_truth_evaluated": False,
        },
    )
    manifest_path = out_dir / "semantic_manifest.json"
    write_manifest(manifest_path, manifest)

    export_summary = None
    if args.export:
        mesh_path = args.mesh or args.zmaps_npz
        if mesh_path is None and args.work_dir is not None:
            for cand in (args.work_dir / "mvs/textured/model.obj", args.work_dir / "mvs/scene_mesh.ply"):
                if cand.is_file():
                    mesh_path = cand
                    break
        if mesh_path is None:
            m_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
            m_src = ((m_doc.get("bindings") or {}).get("mesh") or {}).get("source_path")
            if m_src and Path(m_src).is_file():
                mesh_path = Path(m_src)
        export_summary = export_semantic_assets(
            manifest_path,
            points_path=args.points,
            mesh_path=mesh_path,
            gs_ply_path=args.gs_ply,
            gs_align=scene.gs_align,
            export_full_cloud=args.export_full_cloud,
            export_classes=args.export_classes,
            export_instances=args.export_instances,
            export_3dtiles=not args.no_export_3dtiles,
            trim_skirts=not args.no_trim_skirts,
            max_instances=args.max_export_instances,
        )

    if args.render_qa:
        qa_2d = out_dir / "qa_2d_overlays"
        sample_indices = np.linspace(0, len(scene.cameras) - 1, min(6, len(scene.cameras)), dtype=int)
        for ci in sample_indices:
            cam = scene.cameras[int(ci)]
            c2d, _ = load_2d(cam)
            i2d, _, b2d, _ = load_2d_inst(cam)
            with Image.open(cam.image_path) as im:
                arr = np.asarray(im.convert("RGB"))
            save_2d_overlay(
                arr,
                c2d,
                qa_2d / f"cam_{cam.index:03d}_{Path(cam.name).stem}.jpg",
                title=cam.name,
                inst_map=i2d,
            )

        lut = np.zeros(256, dtype=np.uint8)
        for k, v in FRAMETRAIL_CLASS_TO_LAYER.items():
            lut[int(k)] = int(v)
        layers = lut[inst_res.labels]
        render_3d_qa_suite(
            scene.points.pos,
            inst_res.labels,
            out_dir / "qa_3d_renders",
            rgb=scene.points.rgb,
            layering_labels=layers,
            instance_ids=inst_res.instance_ids,
            instances=inst_res.instances,
            confidence=res3d.confidence,
            support_views=res3d.support_views,
        )

    inst_counts: dict[str, int] = {}
    for rec in inst_res.instances:
        k = rec["semantic_class_key"]
        inst_counts[k] = inst_counts.get(k, 0) + 1

    print(
        json.dumps(
            {
                "scene_id": scene.scene_id,
                "points": int(len(inst_res.labels)),
                "instances_total": len(inst_res.instances),
                "instance_counts": inst_counts,
                "runtime_seconds": total_s,
                "peak_memory_mb": rss_mb,
                "labeled_ratio": manifest["coverage_summary"]["labeled_ratio"],
                "unknown_ratio": manifest["coverage_summary"]["unknown_ratio"],
                "anomaly_ratio": manifest["coverage_summary"]["anomaly_low_support_ratio"],
                "manifest": str(manifest_path),
                **({"export_summary": export_summary} if export_summary is not None else {}),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
