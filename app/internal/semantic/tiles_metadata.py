"""3D Tiles 1.1 semantic metadata builders (EXT_mesh_features + EXT_structural_metadata)."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .taxonomy import CLASS_BY_ID

_GAUSSIAN_DIR = Path(__file__).resolve().parent.parent / "gaussian"

Y_UP_TO_Z_UP_NOTE = "glTF node.matrix maps Z-up local ENU into glTF Y-up: q = M * p_local, Z-up = (q.x, -q.z, q.y)"


def _pad4(buf: bytearray, pad_byte: int = 0) -> None:
    rem = len(buf) % 4
    if rem:
        buf.extend(bytes([pad_byte]) * (4 - rem))


def _ensure_ext_used(doc: dict[str, Any], name: str) -> None:
    used = doc.setdefault("extensionsUsed", [])
    if name not in used:
        used.append(name)


def _append_bv(
    doc: dict[str, Any],
    binary: bytearray,
    raw: bytes,
    *,
    target: int | None = None,
    byte_stride: int | None = None,
) -> int:
    _pad4(binary, 0)
    idx = len(doc.setdefault("bufferViews", []))
    view: dict[str, Any] = {
        "buffer": 0,
        "byteOffset": len(binary),
        "byteLength": len(raw),
    }
    if target is not None:
        view["target"] = target
    if byte_stride is not None:
        view["byteStride"] = byte_stride
    binary.extend(raw)
    doc["bufferViews"].append(view)
    return idx


def semantic_schema_dict() -> dict[str, Any]:
    """Return the shared 3D Tiles 1.1 / EXT_structural_metadata schema dictionary."""
    return {
        "id": "uavtools_semantic_v1",
        "classes": {
            "semantic_asset": {
                "properties": {
                    "class_id": {"type": "SCALAR", "componentType": "UINT8"},
                    "class_key": {"type": "STRING"},
                    "instance_id": {"type": "SCALAR", "componentType": "INT32"},
                    "parent_instance_id": {"type": "SCALAR", "componentType": "INT32", "noData": -1},
                    "confidence": {"type": "SCALAR", "componentType": "FLOAT32"},
                }
            }
        },
    }


def append_feature_id_accessor(
    doc: dict[str, Any],
    binary: bytearray,
    feature_ids: np.ndarray,
    feature_count: int,
) -> int:
    """Append _FEATURE_ID_0 SCALAR accessor to glTF JSON/BIN and return accessor index."""
    fids = np.asarray(feature_ids).reshape(-1)
    if len(fids) == 0:
        raise ValueError("feature_ids must be non-empty")
    if feature_count <= 0:
        raise ValueError("feature_count must be positive")
    max_fid = int(fids.max())
    if int(fids.min()) < 0 or max_fid >= feature_count:
        raise ValueError(f"feature_id out of range [0, {feature_count}): min={fids.min()}, max={max_fid}")

    if max_fid <= 65535:
        raw = fids.astype("<u2", copy=False).tobytes()
        ctype = 5123  # UNSIGNED_SHORT
    else:
        raw = fids.astype("<f4", copy=False).tobytes()
        ctype = 5126  # FLOAT
    bv = _append_bv(doc, binary, raw, target=34962)
    acc_idx = len(doc.setdefault("accessors", []))
    doc["accessors"].append(
        {
            "bufferView": bv,
            "componentType": ctype,
            "count": int(len(fids)),
            "type": "SCALAR",
        }
    )
    return acc_idx


def attach_primitive_mesh_features(
    primitive: dict[str, Any],
    feature_count: int,
    *,
    attribute_set: int = 0,
    property_table: int = 0,
    label: str = "semantic_assets",
) -> None:
    ext = primitive.setdefault("extensions", {})
    ext["EXT_mesh_features"] = {
        "featureIds": [
            {
                "featureCount": int(feature_count),
                "attribute": int(attribute_set),
                "propertyTable": int(property_table),
                "label": label,
            }
        ]
    }


def append_structural_metadata(
    doc: dict[str, Any],
    binary: bytearray,
    rows: list[dict[str, Any]],
) -> None:
    """Append EXT_structural_metadata property table bufferViews & schema to glTF doc/bin."""
    if not rows:
        return
    n = len(rows)
    class_ids = np.empty(n, dtype=np.uint8)
    instance_ids = np.empty(n, dtype="<i4")
    parent_ids = np.empty(n, dtype="<i4")
    confidences = np.empty(n, dtype="<f4")
    str_bytes = bytearray()
    str_offsets = np.empty(n + 1, dtype="<u4")
    str_offsets[0] = 0

    for i, r in enumerate(rows):
        cid = int(r["class_id"])
        conf = float(r.get("confidence", 0.0))
        if not np.isfinite(conf):
            raise ValueError(f"Non-finite confidence in metadata row {i}")
        class_ids[i] = cid
        instance_ids[i] = int(r.get("instance_id", 0))
        pid = r.get("parent_instance_id")
        parent_ids[i] = -1 if pid is None else int(pid)
        confidences[i] = conf
        key_bytes = str(r.get("class_key") or CLASS_BY_ID.get(cid, CLASS_BY_ID[0]).key).encode("utf-8")
        str_bytes.extend(key_bytes)
        str_offsets[i + 1] = len(str_bytes)

    if len(str_bytes) == 0:
        str_bytes.append(0)

    bv_cid = _append_bv(doc, binary, class_ids.tobytes(), target=None)
    bv_str = _append_bv(doc, binary, bytes(str_bytes), target=None)
    bv_off = _append_bv(doc, binary, str_offsets.tobytes(), target=None)
    bv_iid = _append_bv(doc, binary, instance_ids.tobytes(), target=None)
    bv_pid = _append_bv(doc, binary, parent_ids.tobytes(), target=None)
    bv_cnf = _append_bv(doc, binary, confidences.tobytes(), target=None)

    doc.setdefault("extensions", {})["EXT_structural_metadata"] = {
        "schema": semantic_schema_dict(),
        "propertyTables": [
            {
                "name": "semantic_assets",
                "class": "semantic_asset",
                "count": n,
                "properties": {
                    "class_id": {"values": bv_cid},
                    "class_key": {
                        "values": bv_str,
                        "stringOffsets": bv_off,
                        "stringOffsetType": "UINT32",
                    },
                    "instance_id": {"values": bv_iid},
                    "parent_instance_id": {"values": bv_pid},
                    "confidence": {"values": bv_cnf},
                },
            }
        ],
    }
    _ensure_ext_used(doc, "EXT_mesh_features")
    _ensure_ext_used(doc, "EXT_structural_metadata")


def serialize_glb(doc: dict[str, Any], binary: bytearray) -> bytes:
    """Pack glTF JSON + BIN into a 4-byte-aligned GLB 2.0 byte payload."""
    _pad4(binary, 0)
    doc["buffers"] = [{"byteLength": len(binary)}]
    json_bytes = bytearray(json.dumps(doc, separators=(",", ":"), allow_nan=False).encode("utf-8"))
    while len(json_bytes) % 4:
        json_bytes.extend(b" ")
    total_len = 12 + 8 + len(json_bytes) + 8 + len(binary)
    header = struct.pack("<4sIIII", b"glTF", 2, total_len, len(json_bytes), 0x4E4F534A)
    bin_hdr = struct.pack("<I4s", len(binary), b"BIN\0")
    return header + bytes(json_bytes) + bin_hdr + bytes(binary)


def build_feature_table_for_faces(
    face_labels: np.ndarray,
    face_instances: np.ndarray,
    face_confidence: np.ndarray | None,
    instance_records: dict[int, dict[str, Any]],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Build compact deduplicated (class_id, instance_id) feature table and per-face feature IDs."""
    n_faces = len(face_labels)
    if n_faces == 0:
        return np.empty(0, dtype=np.uint32), []
    pairs = np.column_stack([face_labels.astype(np.int64), face_instances.astype(np.int64)])
    uniq_pairs, inverse = np.unique(pairs, axis=0, return_inverse=True)
    rows: list[dict[str, Any]] = []
    for fid, (cid_raw, iid_raw) in enumerate(uniq_pairs):
        cid = int(cid_raw)
        iid = int(iid_raw)
        rec = instance_records.get(iid) if iid > 0 else None
        parent_id = rec.get("parent_instance_id") if rec else None
        if rec is not None and "confidence" in rec:
            conf = float(rec["confidence"])
        elif face_confidence is not None:
            mask = inverse == fid
            conf = float(np.mean(face_confidence[mask])) if np.any(mask) else 0.0
        else:
            conf = 0.0
        cls_info = CLASS_BY_ID.get(cid, CLASS_BY_ID[0])
        rows.append(
            {
                "class_id": cid,
                "class_key": cls_info.key,
                "instance_id": iid,
                "parent_instance_id": -1 if parent_id is None else int(parent_id),
                "confidence": round(conf, 5),
            }
        )
    return inverse.astype(np.uint32), rows


def split_vertices_by_face_features(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_feature_ids: np.ndarray,
    *,
    normals: np.ndarray | None = None,
    uvs: np.ndarray | None = None,
    colors: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Duplicate only vertices shared across different face_feature_ids so _FEATURE_ID_0 is exact per face."""
    corner_v = faces.reshape(-1)
    corner_f = np.repeat(face_feature_ids, 3)
    keys = (corner_v.astype(np.int64) << 24) | corner_f.astype(np.int64)
    _, first_occ, inv = np.unique(keys, return_index=True, return_inverse=True)
    order = np.argsort(first_occ, kind="mergesort")
    remap_inv = np.empty_like(order)
    remap_inv[order] = np.arange(len(order))
    new_faces = remap_inv[inv].reshape(-1, 3).astype(np.uint32)

    src_v = corner_v[first_occ[order]]
    new_vtx = vertices[src_v]
    new_fids = corner_f[first_occ[order]].astype(np.uint32)
    new_nrm = normals[src_v] if normals is not None else None
    new_uvs = uvs[src_v] if uvs is not None else None
    new_col = colors[src_v] if colors is not None else None
    return new_vtx, new_faces, new_fids, new_nrm, new_uvs, new_col


def build_mesh_glb_bytes(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    normals: np.ndarray | None = None,
    uvs: np.ndarray | None = None,
    colors: np.ndarray | None = None,
    face_materials: np.ndarray | None = None,
    materials: list[dict[str, Any]] | None = None,
    center_to_origin: bool = True,
    vertex_feature_ids: np.ndarray | None = None,
    feature_rows: list[dict[str, Any]] | None = None,
    generator: str = "uavtools-semantic-v1",
) -> bytes:
    """Build a valid glTF 2.0 binary GLB from mesh arrays, with optional EXT_mesh_features + EXT_structural_metadata."""
    vtx = np.asarray(vertices, dtype=np.float64)
    tri = np.asarray(faces, dtype=np.uint32)
    if len(vtx) == 0 or len(tri) == 0:
        raise ValueError("Cannot build GLB from empty mesh")

    if center_to_origin:
        vmin = vtx.min(axis=0)
        vmax = vtx.max(axis=0)
        center = 0.5 * (vmin + vmax)
        pos_f32 = (vtx - center).astype(np.float32)
        node_matrix = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            float(center[0]), float(center[2]), float(-center[1]), 1.0,
        ]
    else:
        pos_f32 = vtx.astype(np.float32)
        node_matrix = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ]

    doc: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": generator},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "matrix": node_matrix}],
        "meshes": [{"primitives": []}],
        "materials": [],
        "accessors": [],
        "bufferViews": [],
        "extensionsUsed": ["KHR_materials_unlit"],
    }
    binary = bytearray()

    # Materials & optional embedded textures
    mat_list = materials or []
    if not mat_list:
        doc["materials"].append(
            {
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 1.0,
                },
                "doubleSided": True,
                "extensions": {"KHR_materials_unlit": {}},
            }
        )
    else:
        images: list[dict[str, Any]] = []
        textures: list[dict[str, Any]] = []
        samplers: list[dict[str, Any]] = []
        for mat in mat_list:
            pbr: dict[str, Any] = {
                "baseColorFactor": mat.get("base_color", [1.0, 1.0, 1.0, 1.0]),
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            }
            img_bytes = mat.get("image_bytes")
            mime = mat.get("mime_type")
            if img_bytes and mime:
                bv_img = _append_bv(doc, binary, img_bytes, target=None)
                img_idx = len(images)
                images.append({"bufferView": bv_img, "mimeType": mime})
                smp_idx = len(samplers)
                samplers.append({"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071})
                tex_idx = len(textures)
                textures.append({"source": img_idx, "sampler": smp_idx})
                pbr["baseColorTexture"] = {"index": tex_idx}
            doc["materials"].append(
                {
                    "pbrMetallicRoughness": pbr,
                    "doubleSided": True,
                    "extensions": {"KHR_materials_unlit": {}},
                }
            )
        if images:
            doc["images"] = images
            doc["textures"] = textures
            doc["samplers"] = samplers

    # Shared vertex attributes
    bv_pos = _append_bv(doc, binary, pos_f32.astype("<f4", copy=False).tobytes(), target=34962, byte_stride=12)
    pos_acc = len(doc["accessors"])
    doc["accessors"].append(
        {
            "bufferView": bv_pos,
            "componentType": 5126,
            "count": int(len(pos_f32)),
            "type": "VEC3",
            "min": [float(x) for x in pos_f32.min(axis=0)],
            "max": [float(x) for x in pos_f32.max(axis=0)],
        }
    )
    shared_attrs: dict[str, int] = {"POSITION": pos_acc}

    if normals is not None and len(normals) == len(pos_f32):
        nrm_f32 = np.asarray(normals, dtype="<f4")
        bv_nrm = _append_bv(doc, binary, nrm_f32.tobytes(), target=34962, byte_stride=12)
        nrm_acc = len(doc["accessors"])
        doc["accessors"].append(
            {
                "bufferView": bv_nrm,
                "componentType": 5126,
                "count": int(len(nrm_f32)),
                "type": "VEC3",
            }
        )
        shared_attrs["NORMAL"] = nrm_acc

    if uvs is not None and len(uvs) == len(pos_f32):
        uv_f32 = np.asarray(uvs, dtype="<f4")
        bv_uv = _append_bv(doc, binary, uv_f32.tobytes(), target=34962, byte_stride=8)
        uv_acc = len(doc["accessors"])
        doc["accessors"].append(
            {
                "bufferView": bv_uv,
                "componentType": 5126,
                "count": int(len(uv_f32)),
                "type": "VEC2",
            }
        )
        shared_attrs["TEXCOORD_0"] = uv_acc

    if colors is not None and len(colors) == len(pos_f32):
        col = np.asarray(colors, dtype=np.float32)
        if col.max() > 1.5:
            col = col / 255.0
        col = np.clip(col[:, :3], 0.0, 1.0).astype("<f4")
        bv_col = _append_bv(doc, binary, col.tobytes(), target=34962, byte_stride=12)
        col_acc = len(doc["accessors"])
        doc["accessors"].append(
            {
                "bufferView": bv_col,
                "componentType": 5126,
                "count": int(len(col)),
                "type": "VEC3",
            }
        )
        shared_attrs["COLOR_0"] = col_acc

    has_meta = vertex_feature_ids is not None and feature_rows is not None and len(feature_rows) > 0
    if has_meta:
        feat_acc = append_feature_id_accessor(doc, binary, vertex_feature_ids, len(feature_rows))
        shared_attrs["_FEATURE_ID_0"] = feat_acc

    # Build primitives (grouped by material if multi-material)
    if face_materials is not None and len(face_materials) == len(tri) and len(mat_list) > 0:
        groups = []
        for mat_id in np.unique(face_materials):
            sub_tri = tri[face_materials == mat_id]
            groups.append((int(mat_id) if 0 <= mat_id < len(doc["materials"]) else 0, sub_tri))
    else:
        groups = [(0, tri)]

    for mat_idx, sub_tri in groups:
        flat_idx = sub_tri.reshape(-1)
        if len(pos_f32) <= 65534:
            idx_raw = flat_idx.astype("<u2", copy=False).tobytes()
            idx_ctype = 5123
        else:
            idx_raw = flat_idx.astype("<u4", copy=False).tobytes()
            idx_ctype = 5125
        bv_idx = _append_bv(doc, binary, idx_raw, target=34963)
        idx_acc = len(doc["accessors"])
        doc["accessors"].append(
            {
                "bufferView": bv_idx,
                "componentType": idx_ctype,
                "count": int(len(flat_idx)),
                "type": "SCALAR",
            }
        )
        prim: dict[str, Any] = {
            "attributes": dict(shared_attrs),
            "indices": idx_acc,
            "material": mat_idx,
            "mode": 4,
        }
        if has_meta:
            attach_primitive_mesh_features(prim, len(feature_rows), attribute_set=0, property_table=0)
        doc["meshes"][0]["primitives"].append(prim)

    if has_meta:
        append_structural_metadata(doc, binary, feature_rows)

    return serialize_glb(doc, binary)


def inject_glb_semantic_metadata(
    src_glb: Path,
    dst_glb: Path,
    points_pos: np.ndarray,
    points_labels: np.ndarray,
    points_instances: np.ndarray,
    points_confidence: np.ndarray | None,
    instance_records: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Non-destructively read an uncompressed GLB, assign semantic features via ENU coords, and write dst_glb."""
    raw = src_glb.read_bytes()
    if len(raw) < 28 or raw[:4] != b"glTF":
        raise ValueError(f"Invalid GLB header in {src_glb}")
    json_len = struct.unpack("<I", raw[12:16])[0]
    doc = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    used = set(doc.get("extensionsUsed", []))
    if "KHR_draco_mesh_compression" in used or "EXT_meshopt_compression" in used:
        raise ValueError(f"{src_glb} uses compressed geometry; decode or rebuild from source mesh")
    bin_off = 20 + json_len
    bin_len = struct.unpack("<I", raw[bin_off : bin_off + 4])[0]
    binary = bytearray(raw[bin_off + 8 : bin_off + 8 + bin_len])

    # Build spatial lookup over semantic points (keeping all non-ground instance points)
    fg_mask = (points_instances > 0) | (points_labels >= 3)
    fg_idx = np.flatnonzero(fg_mask)
    bg_idx = np.flatnonzero(~fg_mask)
    if len(bg_idx) > 1_500_000:
        bg_idx = bg_idx[:: max(1, len(bg_idx) // 1_500_000)]
    if len(fg_idx) > 2_500_000:
        fg_idx = fg_idx[:: max(1, len(fg_idx) // 2_500_000)]
    ref_idx = np.concatenate([fg_idx, bg_idx])
    tree = cKDTree(points_pos[ref_idx])

    # Collect per-mesh world transform from nodes
    mesh_to_mat: dict[int, np.ndarray] = {}
    for node in doc.get("nodes", []):
        if "mesh" in node:
            m = np.array(node.get("matrix", [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]), dtype=np.float64).reshape(4, 4)
            mesh_to_mat[int(node["mesh"])] = m  # row-major in Python corresponds to transpose of col-major

    def read_accessor_positions(acc_idx: int) -> np.ndarray:
        acc = doc["accessors"][acc_idx]
        bv = doc["bufferViews"][acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = bv.get("byteStride", 12)
        cnt = int(acc["count"])
        out = np.empty((cnt, 3), dtype=np.float64)
        for i in range(cnt):
            s = off + i * stride
            out[i] = struct.unpack_from("<fff", binary, s)
        return out

    # Assign per-vertex features cleanly using exact ENU Z-up coordinates
    feature_key_to_id: dict[tuple[int, int], int] = {}
    feature_rows: list[dict[str, Any]] = []

    def get_fid(cid: int, iid: int, conf: float) -> int:
        k = (cid, iid)
        fid = feature_key_to_id.get(k)
        if fid is not None:
            return fid
        fid = len(feature_rows)
        feature_key_to_id[k] = fid
        rec = instance_records.get(iid) if iid > 0 else None
        pid = rec.get("parent_instance_id") if rec else None
        cls_info = CLASS_BY_ID.get(cid, CLASS_BY_ID[0])
        feature_rows.append(
            {
                "class_id": cid,
                "class_key": cls_info.key,
                "instance_id": iid,
                "parent_instance_id": -1 if pid is None else int(pid),
                "confidence": round(float(rec["confidence"]) if (rec and "confidence" in rec) else conf, 5),
            }
        )
        return fid

    for mesh_idx, mesh in enumerate(doc.get("meshes", [])):
        m = mesh_to_mat.get(mesh_idx, np.eye(4, dtype=np.float64))
        for prim in mesh.get("primitives", []):
            pos_local = read_accessor_positions(prim["attributes"]["POSITION"])
            # glTF column-major matrix: p_yup = pos_local @ m[:3,:3] + m[3,:3]
            q = pos_local @ m[:3, :3] + m[3, :3]
            enu = np.column_stack([q[:, 0], -q[:, 2], q[:, 1]]).astype(np.float32)
            _, nn = tree.query(enu, k=1, workers=2)
            matched = ref_idx[nn]
            v_lbl = points_labels[matched]
            v_inst = points_instances[matched]
            v_conf = points_confidence[matched] if points_confidence is not None else np.ones(len(matched), dtype=np.float32)
            v_fids = np.array(
                [get_fid(int(c), int(ii), float(cf)) for c, ii, cf in zip(v_lbl, v_inst, v_conf)],
                dtype=np.uint32,
            )
            prim["_pending_fids"] = v_fids

    if not feature_rows:
        raise ValueError(f"No vertices found in {src_glb}")

    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            v_fids = prim.pop("_pending_fids")
            acc = append_feature_id_accessor(doc, binary, v_fids, len(feature_rows))
            prim["attributes"]["_FEATURE_ID_0"] = acc
            attach_primitive_mesh_features(prim, len(feature_rows), attribute_set=0, property_table=0)

    append_structural_metadata(doc, binary, feature_rows)
    dst_glb.parent.mkdir(parents=True, exist_ok=True)
    dst_glb.write_bytes(serialize_glb(doc, binary))
    return {"feature_count": len(feature_rows), "glb_bytes": dst_glb.stat().st_size}


def _bounding_box_12(pts: np.ndarray) -> list[float]:
    lo = pts.min(axis=0).astype(np.float64)
    hi = pts.max(axis=0).astype(np.float64)
    c = 0.5 * (lo + hi)
    h = np.maximum(0.5 * (hi - lo), 1e-4)
    return [
        float(c[0]), float(c[1]), float(c[2]),
        float(h[0]), 0.0, 0.0,
        0.0, float(h[1]), 0.0,
        0.0, 0.0, float(h[2]),
    ]


def _partition_faces_spatial(
    centroids: np.ndarray,
    face_indices: np.ndarray,
    max_tris: int,
) -> list[np.ndarray]:
    if len(face_indices) <= max_tris:
        return [face_indices]
    pts = centroids[face_indices]
    spans = pts.max(axis=0)[:2] - pts.min(axis=0)[:2]
    axis = 0 if spans[0] >= spans[1] else 1
    med = float(np.median(pts[:, axis]))
    left = face_indices[pts[:, axis] <= med]
    right = face_indices[pts[:, axis] > med]
    if len(left) == 0 or len(right) == 0:
        half = len(face_indices) // 2
        return _partition_faces_spatial(centroids, face_indices[:half], max_tris) + _partition_faces_spatial(
            centroids, face_indices[half:], max_tris
        )
    return _partition_faces_spatial(centroids, left, max_tris) + _partition_faces_spatial(centroids, right, max_tris)


def export_semantic_3dtiles_from_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_labels: np.ndarray,
    face_instances: np.ndarray,
    face_confidence: np.ndarray | None,
    instance_records: dict[int, dict[str, Any]],
    out_dir: Path,
    *,
    normals: np.ndarray | None = None,
    uvs: np.ndarray | None = None,
    colors: np.ndarray | None = None,
    face_materials: np.ndarray | None = None,
    materials: list[dict[str, Any]] | None = None,
    enu_to_ecef: list[float] | None = None,
    max_tile_tris: int = 45000,
) -> dict[str, Any]:
    """Export a chunked 3D Tiles 1.1 tileset with EXT_mesh_features + EXT_structural_metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    content_dir = out_dir / "content"
    content_dir.mkdir(parents=True, exist_ok=True)

    tri_centers = vertices[faces].mean(axis=1)
    chunks = _partition_faces_spatial(tri_centers, np.arange(len(faces), dtype=np.int64), max_tile_tris)

    children: list[dict[str, Any]] = []
    total_features = 0
    for idx, f_idx in enumerate(chunks):
        sub_faces = faces[f_idx]
        used_v, inv_faces = np.unique(sub_faces.reshape(-1), return_inverse=True)
        local_faces = inv_faces.reshape(-1, 3).astype(np.uint32)
        sub_vtx = vertices[used_v]
        sub_nrm = normals[used_v] if normals is not None else None
        sub_uv = uvs[used_v] if uvs is not None else None
        sub_col = colors[used_v] if colors is not None else None
        sub_mat = face_materials[f_idx] if face_materials is not None else None

        sub_lbl = face_labels[f_idx]
        sub_inst = face_instances[f_idx]
        sub_conf = face_confidence[f_idx] if face_confidence is not None else None

        f_fids, f_rows = build_feature_table_for_faces(sub_lbl, sub_inst, sub_conf, instance_records)
        sp_vtx, sp_faces, sp_vfids, sp_nrm, sp_uv, sp_col = split_vertices_by_face_features(
            sub_vtx, local_faces, f_fids, normals=sub_nrm, uvs=sub_uv, colors=sub_col
        )

        glb_bytes = build_mesh_glb_bytes(
            sp_vtx,
            sp_faces,
            normals=sp_nrm,
            uvs=sp_uv,
            colors=sp_col,
            face_materials=sub_mat,
            materials=materials,
            center_to_origin=True,
            vertex_feature_ids=sp_vfids,
            feature_rows=f_rows,
        )
        tile_name = f"tile_{idx:04d}.glb"
        (content_dir / tile_name).write_bytes(glb_bytes)
        total_features += len(f_rows)
        children.append(
            {
                "boundingVolume": {"box": _bounding_box_12(sp_vtx)},
                "geometricError": 0.0,
                "refine": "REPLACE",
                "content": {"uri": f"content/{tile_name}"},
            }
        )

    root_box = _bounding_box_12(vertices)
    scene_diag = float(np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0)))
    root_node: dict[str, Any] = {
        "boundingVolume": {"box": root_box},
        "geometricError": round(max(1.0, scene_diag * 0.25), 3),
        "refine": "REPLACE",
        "children": children,
    }
    if enu_to_ecef is not None and len(enu_to_ecef) == 16:
        root_node["transform"] = [float(x) for x in enu_to_ecef]

    tileset_doc = {
        "asset": {"version": "1.1", "generator": "uavtools-semantic-v1"},
        "schema": semantic_schema_dict(),
        "geometricError": round(max(2.0, scene_diag), 3),
        "root": root_node,
        "extensions": {
            "3DTILES_content_gltf": {
                "extensionsUsed": [
                    "KHR_materials_unlit",
                    "EXT_mesh_features",
                    "EXT_structural_metadata",
                ]
            }
        },
        "extensionsUsed": ["3DTILES_content_gltf"],
        "extensionsRequired": ["3DTILES_content_gltf"],
    }
    tileset_path = out_dir / "tileset.json"
    tileset_path.write_text(json.dumps(tileset_doc, indent=2) + "\n", encoding="utf-8")
    return {
        "tileset_json": str(tileset_path),
        "tiles": len(children),
        "total_triangles": int(len(faces)),
        "total_feature_rows": total_features,
    }


def export_semantic_3dtiles_gaussian(
    vertices: np.ndarray,
    splat_labels: np.ndarray,
    splat_instances: np.ndarray,
    instance_records: dict[int, dict[str, Any]],
    out_dir: Path,
    *,
    degree: int,
    enu_to_ecef: list[float] | None = None,
    gs_align: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export semantic class/instance-partitioned Gaussian 3D Tiles 1.1 using export.py SPZ+GLB."""
    if str(_GAUSSIAN_DIR) not in sys.path:
        sys.path.insert(0, str(_GAUSSIAN_DIR))
    from export import columns, make_glb, pack_spz, positions  # noqa: E402

    out_dir.mkdir(parents=True, exist_ok=True)
    content_dir = out_dir / "content"
    content_dir.mkdir(parents=True, exist_ok=True)

    # Partition splats by semantic class so Cesium can toggle classes independently while preserving exact total
    children: list[dict[str, Any]] = []
    all_xyz = positions(vertices).astype(np.float64)
    if gs_align is not None:
        r_al = np.asarray(gs_align["R_align"], dtype=np.float64)
        t_al = np.asarray(gs_align["t_align"], dtype=np.float64)
        sc = float(gs_align["scale"])
        all_xyz_enu = all_xyz @ r_al.T * sc + t_al
    else:
        all_xyz_enu = all_xyz

    for cid_raw in np.unique(splat_labels):
        cid = int(cid_raw)
        mask = splat_labels == cid
        if not np.any(mask):
            continue
        sub = vertices[mask]
        cls_key = CLASS_BY_ID.get(cid, CLASS_BY_ID[0]).key
        spz = pack_spz(sub, degree)
        glb = make_glb(spz, positions(sub), degree)
        tile_name = f"gs_class_{cid}_{cls_key}.glb"
        (content_dir / tile_name).write_bytes(glb)

        tile_entry: dict[str, Any] = {
            "boundingVolume": {"box": _bounding_box_12(all_xyz_enu[mask])},
            "geometricError": 0.0,
            "refine": "REPLACE",
            "content": {"uri": f"content/{tile_name}"},
            "extras": {
                "semantic_class_id": cid,
                "semantic_class_key": cls_key,
                "splat_count": int(len(sub)),
            },
        }
        if gs_align is not None:
            r_al = np.asarray(gs_align["R_align"], dtype=np.float64)
            t_al = np.asarray(gs_align["t_align"], dtype=np.float64)
            sc = float(gs_align["scale"])
            # 4x4 column-major transform mapping Brush local frame -> ENU
            m = np.eye(4, dtype=np.float64)
            m[:3, :3] = r_al * sc
            m[:3, 3] = t_al
            tile_entry["transform"] = m.T.reshape(-1).tolist()
        children.append(tile_entry)

    scene_diag = float(np.linalg.norm(all_xyz_enu.max(axis=0) - all_xyz_enu.min(axis=0)))
    root_node: dict[str, Any] = {
        "boundingVolume": {"box": _bounding_box_12(all_xyz_enu)},
        "geometricError": round(max(1.0, scene_diag * 0.25), 3),
        "refine": "REPLACE",
        "children": children,
    }
    if enu_to_ecef is not None and len(enu_to_ecef) == 16:
        root_node["transform"] = [float(x) for x in enu_to_ecef]

    gltf_exts = ["KHR_gaussian_splatting", "KHR_gaussian_splatting_compression_spz_2"]
    tileset_doc = {
        "asset": {
            "version": "1.1",
            "generator": "uavtools-semantic-v1",
            "extras": {"gs_align_applied_at_tile_transform": gs_align is not None},
        },
        "geometricError": round(max(2.0, scene_diag), 3),
        "root": root_node,
        "extensions": {
            "3DTILES_content_gltf": {
                "extensionsUsed": gltf_exts,
                "extensionsRequired": gltf_exts,
            }
        },
        "extensionsUsed": ["3DTILES_content_gltf"],
        "extensionsRequired": ["3DTILES_content_gltf"],
    }
    tileset_path = out_dir / "tileset.json"
    tileset_path.write_text(json.dumps(tileset_doc, indent=2) + "\n", encoding="utf-8")
    return {
        "tileset_json": str(tileset_path),
        "tiles": len(children),
        "total_splats": int(len(vertices)),
    }
