"""Non-destructive interactive semantic overrides (reclassify / merge / split) and preview stream builder."""
from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree

from .cameras import PointCloudData, load_points
from .instances3d import BUILDING_FAMILY_IDS, INSTANCE_CLASS_IDS, _build_instance_record
from .manifest import compute_coverage_summary, write_manifest
from .taxonomy import CLASS_BY_ID, CLASS_BY_KEY

OVERRIDES_SCHEMA = "uavtools.semantic_overrides.v1"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def invalidate_preview_cache(base_dir: Path) -> None:
    for pattern in ("preview_points_*.bin", "preview_points_*.json"):
        for p in base_dir.glob(pattern):
            try:
                p.unlink()
            except OSError:
                pass


def _resolve_class_id(op: dict[str, Any]) -> int:
    if op.get("class_id") is not None:
        cid = int(op["class_id"])
        if cid not in CLASS_BY_ID:
            raise ValueError(f"Unknown class_id: {cid}")
        return cid
    if op.get("class_key"):
        key = str(op["class_key"]).strip()
        if key not in CLASS_BY_KEY:
            raise ValueError(f"Unknown class_key: {key}")
        return CLASS_BY_KEY[key].id
    raise ValueError("Missing class_id or class_key")


def _resolve_instance_ids(op: dict[str, Any], instances: list[dict[str, Any]]) -> list[int]:
    by_oid = {str(r["object_id"]): int(r["instance_id"]) for r in instances}
    raw: list[int] = []
    if op.get("instance_id") is not None:
        raw.append(int(op["instance_id"]))
    for iid in op.get("instance_ids") or []:
        raw.append(int(iid))
    if op.get("object_id"):
        oid = str(op["object_id"])
        if oid not in by_oid:
            raise ValueError(f"Unknown object_id: {oid}")
        raw.append(by_oid[oid])
    for oid in op.get("object_ids") or []:
        s = str(oid)
        if s not in by_oid:
            raise ValueError(f"Unknown object_id: {s}")
        raw.append(by_oid[s])
    seen: set[int] = set()
    out: list[int] = []
    for iid in raw:
        if iid > 0 and iid not in seen:
            seen.add(iid)
            out.append(iid)
    return out


def _next_instance_id(instances: list[dict[str, Any]], inst_ids: np.ndarray) -> int:
    max_rec = max((int(r["instance_id"]) for r in instances), default=0)
    max_arr = int(inst_ids.max()) if len(inst_ids) else 0
    return max(101, max_rec + 1, max_arr + 1)


def _next_object_id(cid: int, instances: list[dict[str, Any]]) -> str:
    cls_key = CLASS_BY_ID[cid].key
    existing = {str(r.get("object_id", "")) for r in instances}
    prefix = f"{cls_key}_"
    seq = 1
    for r in instances:
        oid = str(r.get("object_id", ""))
        if oid.startswith(prefix):
            tail = oid[len(prefix) :]
            if tail.isdigit():
                seq = max(seq, int(tail) + 1)
    while f"{cls_key}_{seq:03d}" in existing:
        seq += 1
    return f"{cls_key}_{seq:03d}"


def _recompute_record(
    *,
    inst_id: int,
    object_id: str,
    cid: int,
    parent_id: int | None,
    children_ids: list[int],
    pos: np.ndarray,
    normals: np.ndarray | None,
    inst_ids: np.ndarray,
    conf: np.ndarray,
    sup: np.ndarray | None,
    cam_names: list[str],
    rec_by_id: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    own_mask = inst_ids == inst_id
    own_idx = np.flatnonzero(own_mask)
    if len(own_idx) == 0:
        raise ValueError(f"Instance {inst_id} has 0 remaining points")

    if cid == 5 and children_ids and rec_by_id is not None:
        fam_ids = [inst_id]
        queue = list(children_ids)
        seen = {inst_id}
        while queue:
            ch = int(queue.pop(0))
            if ch in seen:
                continue
            seen.add(ch)
            fam_ids.append(ch)
            if ch in rec_by_id:
                queue.extend(rec_by_id[ch].get("children_instance_ids", []))
        geom_idx = np.flatnonzero(np.isin(inst_ids, fam_ids))
    elif cid == 6 and children_ids:
        fam_ids = [inst_id, *children_ids]
        geom_idx = np.flatnonzero(np.isin(inst_ids, fam_ids))
    else:
        geom_idx = own_idx

    geom_pts = pos[geom_idx]
    geom_nrm = normals[geom_idx] if normals is not None else np.zeros_like(geom_pts)
    own_conf = conf[own_idx]
    if sup is not None:
        own_sup = sup[own_idx]
    else:
        own_sup = np.full(len(own_idx), 2, dtype=np.int32)
    own_conflict = np.zeros(len(own_idx), dtype=np.int32)

    return _build_instance_record(
        inst_id=inst_id,
        object_id=object_id,
        cid=cid,
        parent_id=parent_id,
        children_ids=sorted(set(int(c) for c in children_ids if int(c) != inst_id)),
        geom_pts=geom_pts,
        geom_nrm=geom_nrm,
        own_conf=own_conf,
        own_sup=own_sup,
        own_conflict=own_conflict,
        cam_names=cam_names,
        sloped_surface=cid in (6, 7),
    )


def _load_optional_splats(
    manifest: dict[str, Any],
    base_dir: Path,
    gs_ply_path: Path | None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, Path | None, Path | None]:
    gs_bind = (manifest.get("bindings") or {}).get("gaussian")
    if not gs_bind:
        return None, None, None, None, None
    lbl_rel = gs_bind.get("splat_semantic_labels_npy")
    inst_rel = gs_bind.get("splat_instance_ids_npy")
    if not lbl_rel or not inst_rel:
        return None, None, None, None, None
    lbl_p = base_dir / lbl_rel
    inst_p = base_dir / inst_rel
    if not (lbl_p.is_file() and inst_p.is_file()):
        return None, None, None, None, None
    gs_lbl = np.load(lbl_p).reshape(-1).copy()
    gs_inst = np.load(inst_p).reshape(-1).copy()
    gs_pos = None
    src_ply = gs_ply_path or (Path(gs_bind["source_path"]) if gs_bind.get("source_path") else None)
    if src_ply is not None and src_ply.is_file():
        v = PlyData.read(src_ply, mmap="r")["vertex"].data
        if len(v) == len(gs_lbl):
            gs_pos = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float32)
            meta_align = gs_bind.get("gs_align") or (manifest.get("coordinate_frame") or {}).get("gs_align")
            if meta_align:
                r_al = np.asarray(meta_align["R_align"], dtype=np.float32)
                t_al = np.asarray(meta_align["t_align"], dtype=np.float32)
                sc = float(meta_align["scale"])
                gs_pos = gs_pos @ r_al.T * sc + t_al
    return gs_lbl, gs_inst, gs_pos, lbl_p, inst_p


def _load_optional_mesh_faces(
    manifest: dict[str, Any],
    base_dir: Path,
) -> tuple[np.ndarray | None, np.ndarray | None, Path | None, Path | None]:
    m_bind = (manifest.get("bindings") or {}).get("mesh")
    if not m_bind:
        return None, None, None, None
    lbl_rel = m_bind.get("face_semantic_labels_npy")
    inst_rel = m_bind.get("face_instance_ids_npy")
    if not lbl_rel or not inst_rel:
        return None, None, None, None
    lbl_p = base_dir / lbl_rel
    inst_p = base_dir / inst_rel
    if not (lbl_p.is_file() and inst_p.is_file()):
        return None, None, None, None
    return np.load(lbl_p).reshape(-1).copy(), np.load(inst_p).reshape(-1).copy(), lbl_p, inst_p


def _split_points_partition(
    pts: np.ndarray,
    *,
    method: str,
    parts: int,
    split_bbox_min: list[float] | None = None,
    split_bbox_max: list[float] | None = None,
    axis: str | None = None,
    threshold: float | None = None,
) -> np.ndarray:
    """Return local part IDs in 0..k-1 for points of a single instance."""
    n = len(pts)
    if n < 2:
        raise ValueError("Instance has too few points to split")

    if method == "bbox":
        if not split_bbox_min or not split_bbox_max or len(split_bbox_min) != 3 or len(split_bbox_max) != 3:
            raise ValueError("bbox split requires split_bbox_min and split_bbox_max (3 floats each)")
        lo = np.asarray(split_bbox_min, dtype=np.float32)
        hi = np.asarray(split_bbox_max, dtype=np.float32)
        inside = np.all((pts >= lo) & (pts <= hi), axis=1)
        if not np.any(inside) or np.all(inside):
            raise ValueError("split bbox must select a non-empty strict subset of the instance")
        return np.where(inside, 0, 1).astype(np.int32)

    if method == "plane":
        ax_map = {"x": 0, "y": 1, "z": 2}
        ax = ax_map.get((axis or "x").lower())
        if ax is None:
            raise ValueError(f"Unsupported split axis: {axis}")
        vals = pts[:, ax]
        thr = float(np.median(vals)) if threshold is None else float(threshold)
        side = vals >= thr
        if not np.any(side) or np.all(side):
            raise ValueError("split plane threshold produced an empty side")
        return np.where(side, 0, 1).astype(np.int32)

    k = max(2, min(8, int(parts)))
    if n < k:
        k = 2

    if method == "region_growing":
        # Try spatial connected components first; fall back to balanced k-means if touching
        sub_idx = np.arange(n) if n <= 40000 else np.linspace(0, n - 1, 40000, dtype=np.intp)
        sub_pts = pts[sub_idx]
        span = np.ptp(sub_pts, axis=0)
        voxel = float(np.clip(np.max(span) / 28.0, 0.25, 1.5))
        q = np.floor((sub_pts - sub_pts.min(axis=0)) / voxel).astype(np.int64)
        uniq_q, inv_q = np.unique(q, axis=0, return_inverse=True)
        if len(uniq_q) >= k:
            from scipy.sparse.csgraph import connected_components

            tree = cKDTree(uniq_q.astype(np.float32))
            mat = tree.sparse_distance_matrix(tree, max_distance=1.85, output_type="coo_matrix")
            n_cc, cc_labels = connected_components(mat, directed=False)
            if n_cc >= 2:
                # Keep top k largest components, assign minor components to nearest major component
                comp_sizes = np.bincount(cc_labels)
                top_comps = np.argsort(-comp_sizes)[:k]
                comp_map = {int(c): idx for idx, c in enumerate(top_comps)}
                sub_part = np.array([comp_map.get(int(c), -1) for c in cc_labels[inv_q]], dtype=np.int32)
                if np.any(sub_part < 0):
                    known_m = sub_part >= 0
                    kt = cKDTree(sub_pts[known_m])
                    _, nn = kt.query(sub_pts[~known_m], k=1)
                    sub_part[~known_m] = sub_part[known_m][nn]
                if len(sub_idx) == n:
                    return sub_part
                full_t = cKDTree(sub_pts)
                _, nn_all = full_t.query(pts, k=1, workers=2)
                return sub_part[nn_all]

        # Connected single cluster -> deterministic spatial k-means
        from scipy.cluster.vq import kmeans2

        cent_sub = sub_pts if len(sub_pts) <= 15000 else sub_pts[:: max(1, len(sub_pts) // 15000)]
        centroids, _ = kmeans2(cent_sub.astype(np.float64), k, minit="points", iter=12)
        _, assign = cKDTree(centroids).query(pts.astype(np.float64), k=1, workers=2)
        if len(np.unique(assign)) >= 2:
            return assign.astype(np.int32)

    # Default / principal_axis: project onto largest horizontal PCA / OBB axis
    xy = pts[:, :2].astype(np.float64)
    centered = xy - xy.mean(axis=0, keepdims=True)
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, int(np.argmax(eigvals))]
    proj = centered @ principal
    edges = np.quantile(proj, np.linspace(0.0, 1.0, k + 1))
    part_ids = np.zeros(n, dtype=np.int32)
    for m in range(1, k):
        part_ids[proj >= edges[m]] = m
    if len(np.unique(part_ids)) < 2:
        # Fallback to coordinate median split on largest extent axis
        ax = int(np.argmax(np.ptp(pts, axis=0)))
        part_ids = np.where(pts[:, ax] >= np.median(pts[:, ax]), 1, 0).astype(np.int32)
    return part_ids


def _detach_from_parents(iid: int, rec_by_id: dict[int, dict[str, Any]]) -> None:
    rec = rec_by_id.get(iid)
    if not rec:
        return
    pid = rec.get("parent_instance_id")
    if pid is not None and int(pid) in rec_by_id:
        prec = rec_by_id[int(pid)]
        prec["children_instance_ids"] = [int(c) for c in prec.get("children_instance_ids", []) if int(c) != iid]
    rec["parent_instance_id"] = None


def apply_override(
    manifest_path: Path,
    operation: dict[str, Any],
    *,
    points_path: Path | None = None,
    gs_ply_path: Path | None = None,
) -> dict[str, Any]:
    """Apply a single interactive override (reclassify | merge | split) non-destructively.

    Updates semantic_overrides.json, semantic_labels.npy, instance_ids.npy,
    optional splat/mesh bindings, and semantic_manifest.json (with overrides_history).
    """
    t0 = time.perf_counter()
    base_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pts_bind = (manifest.get("bindings") or {}).get("points") or {}
    src_pts_path = points_path or Path(pts_bind["source_path"])
    pts_data: PointCloudData = load_points(src_pts_path)
    pos = pts_data.pos
    normals = pts_data.nrm

    labels_path = base_dir / pts_bind["semantic_labels_npy"]
    inst_path = base_dir / pts_bind["instance_ids_npy"]
    labels = np.load(labels_path).reshape(-1).copy()
    inst_ids = np.load(inst_path).reshape(-1).copy()
    conf_rel = pts_bind.get("confidence_npy")
    conf = np.load(base_dir / conf_rel).reshape(-1) if conf_rel and (base_dir / conf_rel).is_file() else np.ones(len(pos), dtype=np.float32)
    sup_rel = pts_bind.get("support_views_npy")
    sup = np.load(base_dir / sup_rel).reshape(-1) if sup_rel and (base_dir / sup_rel).is_file() else None

    if not (len(pos) == len(labels) == len(inst_ids) == len(conf)):
        raise ValueError("Point cloud length mismatch against semantic/instance .npy files")

    gs_lbl, gs_inst, gs_pos, gs_lbl_p, gs_inst_p = _load_optional_splats(manifest, base_dir, gs_ply_path)
    face_lbl, face_inst, face_lbl_p, face_inst_p = _load_optional_mesh_faces(manifest, base_dir)

    instances: list[dict[str, Any]] = list(manifest.get("instances") or [])
    rec_by_id: dict[int, dict[str, Any]] = {int(r["instance_id"]): r for r in instances}

    action = str(operation.get("action") or "").strip().lower()
    if action not in ("reclassify", "merge", "split"):
        raise ValueError(f"Unsupported override action: {action!r}")

    affected_ids: list[int] = []
    op_summary: dict[str, Any] = {}

    if action == "reclassify":
        target_cid = _resolve_class_id(operation)
        target_cls = CLASS_BY_ID[target_cid]
        pt_indices = operation.get("point_indices")
        bbox_min = operation.get("bbox_min")
        bbox_max = operation.get("bbox_max")
        target_iids = _resolve_instance_ids(operation, instances)

        if pt_indices is not None:
            idx_arr = np.asarray(pt_indices, dtype=np.int64)
            idx_arr = idx_arr[(idx_arr >= 0) & (idx_arr < len(pos))]
            if len(idx_arr) == 0:
                raise ValueError("point_indices matched 0 valid points")
            mask = np.zeros(len(pos), dtype=bool)
            mask[idx_arr] = True
        elif bbox_min is not None and bbox_max is not None:
            lo = np.asarray(bbox_min, dtype=np.float32)
            hi = np.asarray(bbox_max, dtype=np.float32)
            mask = np.all((pos >= lo) & (pos <= hi), axis=1)
            if target_iids:
                mask &= np.isin(inst_ids, target_iids)
            if not np.any(mask):
                raise ValueError("bbox selector matched 0 points")
        elif target_iids:
            mask = np.isin(inst_ids, target_iids)
            if not np.any(mask):
                raise ValueError(f"Target instances {target_iids} matched 0 points")
        else:
            raise ValueError("reclassify requires instance_id/instance_ids, point_indices, or bbox_min/bbox_max")

        labels[mask] = np.uint8(target_cid)

        # Update splats & mesh faces if targeting instances
        if target_iids and pt_indices is None and bbox_min is None:
            if gs_lbl is not None and gs_inst is not None:
                gm = np.isin(gs_inst, target_iids)
                gs_lbl[gm] = np.uint8(target_cid)
                if target_cid not in INSTANCE_CLASS_IDS:
                    gs_inst[gm] = 0
            if face_lbl is not None and face_inst is not None:
                fm = np.isin(face_inst, target_iids)
                face_lbl[fm] = np.uint8(target_cid)
                if target_cid not in INSTANCE_CLASS_IDS:
                    face_inst[fm] = 0

        if target_cid not in INSTANCE_CLASS_IDS:
            touched_iids = sorted(int(x) for x in np.unique(inst_ids[mask]) if x > 0)
            inst_ids[mask] = 0
            for iid in touched_iids:
                rem = np.any(inst_ids == iid)
                if not rem and iid in rec_by_id:
                    _detach_from_parents(iid, rec_by_id)
                    for ch_id in rec_by_id[iid].get("children_instance_ids", []):
                        if int(ch_id) in rec_by_id:
                            rec_by_id[int(ch_id)]["parent_instance_id"] = None
                    del rec_by_id[iid]
                elif rem and iid in rec_by_id:
                    rec_by_id[iid] = _recompute_record(
                        inst_id=iid,
                        object_id=rec_by_id[iid]["object_id"],
                        cid=int(rec_by_id[iid]["semantic_class_id"]),
                        parent_id=rec_by_id[iid].get("parent_instance_id"),
                        children_ids=list(rec_by_id[iid].get("children_instance_ids", [])),
                        pos=pos,
                        normals=normals,
                        inst_ids=inst_ids,
                        conf=conf,
                        sup=sup,
                        cam_names=list(rec_by_id[iid].get("source_images", [])),
                        rec_by_id=rec_by_id,
                    )
            affected_ids = touched_iids
        else:
            if target_iids and pt_indices is None and bbox_min is None:
                for iid in target_iids:
                    if iid in rec_by_id:
                        rec = rec_by_id[iid]
                        if target_cid not in BUILDING_FAMILY_IDS:
                            _detach_from_parents(iid, rec_by_id)
                            for ch_id in rec.get("children_instance_ids", []):
                                if int(ch_id) in rec_by_id:
                                    rec_by_id[int(ch_id)]["parent_instance_id"] = None
                            rec["children_instance_ids"] = []
                        rec_by_id[iid] = _recompute_record(
                            inst_id=iid,
                            object_id=rec["object_id"],
                            cid=target_cid,
                            parent_id=rec.get("parent_instance_id"),
                            children_ids=list(rec.get("children_instance_ids", [])),
                            pos=pos,
                            normals=normals,
                            inst_ids=inst_ids,
                            conf=conf,
                            sup=sup,
                            cam_names=list(rec.get("source_images", [])),
                            rec_by_id=rec_by_id,
                        )
                affected_ids = target_iids
            else:
                new_iid = _next_instance_id(list(rec_by_id.values()), inst_ids)
                prev_iids = [int(x) for x in np.unique(inst_ids[mask]) if x > 0]
                inst_ids[mask] = np.int32(new_iid)
                new_oid = _next_object_id(target_cid, list(rec_by_id.values()))
                rec_by_id[new_iid] = _recompute_record(
                    inst_id=new_iid,
                    object_id=new_oid,
                    cid=target_cid,
                    parent_id=None,
                    children_ids=[],
                    pos=pos,
                    normals=normals,
                    inst_ids=inst_ids,
                    conf=conf,
                    sup=sup,
                    cam_names=[],
                    rec_by_id=rec_by_id,
                )
                for old_id in prev_iids:
                    if old_id in rec_by_id:
                        if np.any(inst_ids == old_id):
                            rec = rec_by_id[old_id]
                            rec_by_id[old_id] = _recompute_record(
                                inst_id=old_id,
                                object_id=rec["object_id"],
                                cid=int(rec["semantic_class_id"]),
                                parent_id=rec.get("parent_instance_id"),
                                children_ids=list(rec.get("children_instance_ids", [])),
                                pos=pos,
                                normals=normals,
                                inst_ids=inst_ids,
                                conf=conf,
                                sup=sup,
                                cam_names=list(rec.get("source_images", [])),
                                rec_by_id=rec_by_id,
                            )
                        else:
                            _detach_from_parents(old_id, rec_by_id)
                            del rec_by_id[old_id]
                affected_ids = [new_iid]

        op_summary = {
            "class_id": target_cid,
            "class_key": target_cls.key,
            "modified_points": int(np.count_nonzero(mask)),
            "affected_instance_ids": affected_ids,
        }

    elif action == "merge":
        merge_ids = _resolve_instance_ids(operation, instances)
        if len(merge_ids) < 2:
            raise ValueError("merge requires at least 2 distinct instances")
        missing = [iid for iid in merge_ids if iid not in rec_by_id and not np.any(inst_ids == iid)]
        if missing:
            raise ValueError(f"Unknown merge instance IDs: {missing}")

        keep_id = int(operation["target_instance_id"]) if operation.get("target_instance_id") is not None else merge_ids[0]
        if keep_id not in merge_ids:
            merge_ids.insert(0, keep_id)
        drop_ids = [iid for iid in merge_ids if iid != keep_id]

        keep_rec = rec_by_id.get(keep_id)
        if keep_rec is None:
            raise ValueError(f"Target instance {keep_id} not found in manifest")

        if operation.get("class_id") is not None or operation.get("class_key"):
            target_cid = _resolve_class_id(operation)
        else:
            target_cid = int(keep_rec["semantic_class_id"])

        drop_mask = np.isin(inst_ids, drop_ids)
        inst_ids[drop_mask] = np.int32(keep_id)
        merged_mask = inst_ids == keep_id
        labels[merged_mask] = np.uint8(target_cid)

        if gs_inst is not None:
            gm = np.isin(gs_inst, drop_ids)
            gs_inst[gm] = np.int32(keep_id)
            if gs_lbl is not None:
                gs_lbl[gs_inst == keep_id] = np.uint8(target_cid)
        if face_inst is not None:
            fm = np.isin(face_inst, drop_ids)
            face_inst[fm] = np.int32(keep_id)
            if face_lbl is not None:
                face_lbl[face_inst == keep_id] = np.uint8(target_cid)

        merged_children: set[int] = set(int(c) for c in keep_rec.get("children_instance_ids", []))
        merged_cams: set[str] = set(keep_rec.get("source_images", []))
        keep_parent = keep_rec.get("parent_instance_id")
        if keep_parent is not None and int(keep_parent) in drop_ids:
            keep_parent = None

        for did in drop_ids:
            drec = rec_by_id.pop(did, None)
            if drec is None:
                continue
            _detach_from_parents(did, rec_by_id)
            merged_cams.update(drec.get("source_images", []))
            for ch in drec.get("children_instance_ids", []):
                ch_id = int(ch)
                if ch_id not in merge_ids and ch_id in rec_by_id:
                    rec_by_id[ch_id]["parent_instance_id"] = keep_id
                    merged_children.add(ch_id)

        merged_children -= set(merge_ids)
        rec_by_id[keep_id] = _recompute_record(
            inst_id=keep_id,
            object_id=keep_rec["object_id"],
            cid=target_cid,
            parent_id=keep_parent,
            children_ids=sorted(merged_children),
            pos=pos,
            normals=normals,
            inst_ids=inst_ids,
            conf=conf,
            sup=sup,
            cam_names=sorted(merged_cams),
            rec_by_id=rec_by_id,
        )
        affected_ids = [keep_id]
        op_summary = {
            "kept_instance_id": keep_id,
            "merged_from_ids": drop_ids,
            "class_id": target_cid,
            "point_count": int(np.count_nonzero(merged_mask)),
        }

    elif action == "split":
        targets = _resolve_instance_ids(operation, instances)
        if len(targets) != 1:
            raise ValueError("split requires exactly 1 instance_id or object_id")
        iid = targets[0]
        rec = rec_by_id.get(iid)
        if rec is None:
            raise ValueError(f"Instance {iid} not found in manifest")
        pt_idx = np.flatnonzero(inst_ids == iid)
        if len(pt_idx) < 4:
            raise ValueError(f"Instance {iid} has too few points ({len(pt_idx)}) to split")

        method = str(operation.get("method") or "principal_axis").strip().lower()
        parts = int(operation.get("parts") or 2)
        part_local = _split_points_partition(
            pos[pt_idx],
            method=method,
            parts=parts,
            split_bbox_min=operation.get("split_bbox_min") or operation.get("bbox_min"),
            split_bbox_max=operation.get("split_bbox_max") or operation.get("bbox_max"),
            axis=operation.get("axis"),
            threshold=operation.get("threshold"),
        )
        uniq_parts = sorted(int(p) for p in np.unique(part_local))
        if len(uniq_parts) < 2:
            raise ValueError("Split did not produce at least 2 parts")

        cid = int(rec["semantic_class_id"])
        parent_id = rec.get("parent_instance_id")
        cam_names = list(rec.get("source_images", []))
        old_children = [int(c) for c in rec.get("children_instance_ids", []) if int(c) in rec_by_id]

        new_ids: list[int] = [iid]
        for _ in uniq_parts[1:]:
            nid = _next_instance_id(list(rec_by_id.values()), inst_ids)
            new_ids.append(nid)
            # Reserve ID in rec_by_id placeholder so subsequent allocations don't collide
            rec_by_id[nid] = {"instance_id": nid, "object_id": _next_object_id(cid, list(rec_by_id.values()))}

        part_centroids: list[np.ndarray] = []
        for p_ord, p_val in enumerate(uniq_parts):
            sub_idx = pt_idx[part_local == p_val]
            assigned_id = new_ids[p_ord]
            inst_ids[sub_idx] = np.int32(assigned_id)
            part_centroids.append(pos[sub_idx].mean(axis=0))

        # Sync splats via local KDTree over the split instance's points
        if gs_inst is not None and np.any(gs_inst == iid):
            gm = np.flatnonzero(gs_inst == iid)
            if gs_pos is not None:
                sub_sample = pt_idx[:: max(1, len(pt_idx) // 25000)]
                tree = cKDTree(pos[sub_sample])
                _, nn = tree.query(gs_pos[gm], k=1)
                gs_inst[gm] = inst_ids[sub_sample[nn]]
            else:
                gs_inst[gm] = np.int32(new_ids[0])

        # Reassign children (e.g., roofs/solar panels) to nearest split parent part
        children_by_part: dict[int, list[int]] = {nid: [] for nid in new_ids}
        if old_children:
            cent_mat = np.vstack(part_centroids)
            for ch_id in old_children:
                ch_rec = rec_by_id[ch_id]
                ch_cent = np.asarray(ch_rec["centroid"], dtype=np.float32)
                best_part = new_ids[int(np.argmin(np.linalg.norm(cent_mat[:, :2] - ch_cent[:2], axis=1)))]
                ch_rec["parent_instance_id"] = best_part
                children_by_part[best_part].append(ch_id)

        if parent_id is not None and int(parent_id) in rec_by_id:
            prec = rec_by_id[int(parent_id)]
            ch_set = set(int(c) for c in prec.get("children_instance_ids", []))
            ch_set.update(new_ids)
            prec["children_instance_ids"] = sorted(ch_set)

        created_oids: list[str] = []
        for p_ord, nid in enumerate(new_ids):
            oid = rec["object_id"] if p_ord == 0 else rec_by_id[nid]["object_id"]
            rec_by_id[nid] = _recompute_record(
                inst_id=nid,
                object_id=oid,
                cid=cid,
                parent_id=parent_id,
                children_ids=children_by_part[nid],
                pos=pos,
                normals=normals,
                inst_ids=inst_ids,
                conf=conf,
                sup=sup,
                cam_names=cam_names,
                rec_by_id=rec_by_id,
            )
            created_oids.append(oid)

        affected_ids = new_ids
        op_summary = {
            "source_instance_id": iid,
            "method": method,
            "result_instance_ids": new_ids,
            "result_object_ids": created_oids,
        }

    # Recompute parent records if their children changed
    final_instances = sorted(rec_by_id.values(), key=lambda r: int(r["instance_id"]))
    manifest["instances"] = final_instances
    manifest["coverage_summary"] = compute_coverage_summary(labels)

    op_record = {
        "op_id": uuid.uuid4().hex[:12],
        "action": action,
        "timestamp": _utc_now_iso(),
        "params": {k: v for k, v in operation.items() if k != "action"},
        "summary": op_summary,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }

    history = list(manifest.get("overrides_history") or [])
    history.append(op_record)
    manifest["overrides_history"] = history

    overrides_path = base_dir / "semantic_overrides.json"
    if overrides_path.is_file():
        ov_doc = json.loads(overrides_path.read_text(encoding="utf-8"))
    else:
        ov_doc = {
            "schema": OVERRIDES_SCHEMA,
            "scene_id": manifest.get("scene_id", base_dir.name),
            "operations": [],
        }
    ov_doc["updated_at"] = op_record["timestamp"]
    ov_doc.setdefault("operations", []).append(op_record)

    _atomic_save_npy(labels_path, labels.astype(np.uint8))
    _atomic_save_npy(inst_path, inst_ids.astype(np.int32))
    if gs_lbl is not None and gs_lbl_p is not None:
        _atomic_save_npy(gs_lbl_p, gs_lbl.astype(np.uint8))
    if gs_inst is not None and gs_inst_p is not None:
        _atomic_save_npy(gs_inst_p, gs_inst.astype(np.int32))
    if face_lbl is not None and face_lbl_p is not None:
        _atomic_save_npy(face_lbl_p, face_lbl.astype(np.uint8))
    if face_inst is not None and face_inst_p is not None:
        _atomic_save_npy(face_inst_p, face_inst.astype(np.int32))

    _atomic_write_json(overrides_path, ov_doc)
    write_manifest(manifest_path, manifest)
    invalidate_preview_cache(base_dir)

    return {
        "status": "ok",
        "operation": op_record,
        "overrides_file": str(overrides_path),
        "manifest_file": str(manifest_path),
        "instances_total": len(final_instances),
        "coverage_summary": manifest["coverage_summary"],
    }


def build_points_stream(
    manifest_path: Path,
    *,
    target: str = "auto",
    max_points: int = 400000,
    points_path: Path | None = None,
    gs_ply_path: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Build (or reuse cached) Float32 stride-6 binary stream [x, y, z, class_id, instance_id, confidence]."""
    base_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bindings = manifest.get("bindings") or {}

    resolved_target = target
    if resolved_target == "auto":
        resolved_target = "points" if bindings.get("points") else "gaussian"
    if resolved_target == "gaussian" and not bindings.get("gaussian"):
        resolved_target = "points"

    cap = max(1000, min(2000000, int(max_points)))
    cache_path = base_dir / f"preview_points_{resolved_target}_{cap}.bin"
    meta_path = base_dir / f"preview_points_{resolved_target}_{cap}.json"
    if cache_path.is_file() and meta_path.is_file():
        if cache_path.stat().st_mtime >= manifest_path.stat().st_mtime:
            return cache_path, json.loads(meta_path.read_text(encoding="utf-8"))

    if resolved_target == "gaussian":
        gs_bind = bindings["gaussian"]
        src_ply = gs_ply_path or Path(gs_bind["source_path"])
        v = PlyData.read(src_ply, mmap="r")["vertex"].data
        pos = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float32)
        meta_align = (manifest.get("coordinate_frame") or {}).get("gs_align")
        if meta_align:
            r_al = np.asarray(meta_align["R_align"], dtype=np.float32)
            t_al = np.asarray(meta_align["t_align"], dtype=np.float32)
            sc = float(meta_align["scale"])
            pos = pos @ r_al.T * sc + t_al
        lbl = np.load(base_dir / gs_bind["splat_semantic_labels_npy"]).reshape(-1)
        inst = np.load(base_dir / gs_bind["splat_instance_ids_npy"]).reshape(-1)
        conf_rel = gs_bind.get("splat_confidence_npy")
        conf = np.load(base_dir / conf_rel).reshape(-1) if conf_rel else np.ones(len(pos), dtype=np.float32)
    else:
        pts_bind = bindings["points"]
        src_pts = points_path or Path(pts_bind["source_path"])
        pos = load_points(src_pts).pos
        lbl = np.load(base_dir / pts_bind["semantic_labels_npy"]).reshape(-1)
        inst = np.load(base_dir / pts_bind["instance_ids_npy"]).reshape(-1)
        conf_rel = pts_bind.get("confidence_npy")
        conf = np.load(base_dir / conf_rel).reshape(-1) if conf_rel else np.ones(len(pos), dtype=np.float32)

    total = len(pos)
    step = max(1, (total + cap - 1) // cap)
    pos_s = pos[::step][:cap]
    lbl_s = lbl[::step][:cap]
    inst_s = inst[::step][:cap]
    conf_s = conf[::step][:cap]
    n_out = len(pos_s)

    buf = np.empty((n_out, 6), dtype="<f4")
    buf[:, 0:3] = pos_s.astype("<f4", copy=False)
    buf[:, 3] = lbl_s.astype("<f4", copy=False)
    buf[:, 4] = inst_s.astype("<f4", copy=False)
    buf[:, 5] = conf_s.astype("<f4", copy=False)

    tmp = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(buf.tobytes())
    os.replace(tmp, cache_path)
    meta = {
        "target": resolved_target,
        "total_count": int(total),
        "count": int(n_out),
        "stride": 6,
    }
    _atomic_write_json(meta_path, meta)
    return cache_path, meta
