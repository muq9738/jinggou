"""Non-destructive multi-format semantic & instance asset exporter (PLY, PCD, OBJ, GLB, 3DGS, 3D Tiles 1.1)."""
from __future__ import annotations

import json
import mimetypes
import shutil
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree

from .cameras import PointCloudData, load_points
from .manifest import write_manifest
from .taxonomy import CLASS_BY_ID, CLASS_BY_KEY
from .tiles_metadata import (
    build_feature_table_for_faces,
    build_mesh_glb_bytes,
    export_semantic_3dtiles_from_mesh,
    export_semantic_3dtiles_gaussian,
    split_vertices_by_face_features,
)

_GAUSSIAN_DIR = Path(__file__).resolve().parent.parent / "gaussian"


@dataclass
class MeshData:
    vertices: np.ndarray              # (V, 3) float32 in local ENU Z-up
    faces: np.ndarray                 # (F, 3) uint32
    normals: np.ndarray | None = None # (V, 3) float32
    uvs: np.ndarray | None = None     # (V, 2) float32
    colors: np.ndarray | None = None  # (V, 3) float32 [0..1]
    face_materials: np.ndarray | None = None  # (F,) int32
    materials: list[dict[str, Any]] = field(default_factory=list)


def _ensure_rgb_u8(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb)
    if arr.dtype == np.uint8:
        return arr[:, :3]
    mx = float(arr.max()) if len(arr) else 1.0
    scale = 255.0 if mx <= 1.5 else 1.0
    return np.clip(np.rint(arr[:, :3] * scale), 0, 255).astype(np.uint8)


def export_points_ply(
    out_path: Path,
    pos: np.ndarray,
    semantic_class: np.ndarray,
    instance_id: np.ndarray,
    confidence: np.ndarray,
    *,
    normals: np.ndarray | None = None,
    rgb: np.ndarray | None = None,
) -> Path:
    """Write binary little-endian PLY with semantic_class (uint8), instance_id (int32), confidence (float32)."""
    n = len(pos)
    if not (len(semantic_class) == len(instance_id) == len(confidence) == n):
        raise ValueError("Point attribute lengths do not match pos length")
    fields: list[tuple[str, str]] = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if normals is not None and len(normals) == n:
        fields.extend([("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")])
    if rgb is not None and len(rgb) == n:
        fields.extend([("red", "u1"), ("green", "u1"), ("blue", "u1")])
    fields.extend([("semantic_class", "u1"), ("instance_id", "<i4"), ("confidence", "<f4")])

    arr = np.empty(n, dtype=fields)
    p32 = np.asarray(pos, dtype="<f4")
    arr["x"] = p32[:, 0]
    arr["y"] = p32[:, 1]
    arr["z"] = p32[:, 2]
    if normals is not None and len(normals) == n:
        n32 = np.asarray(normals, dtype="<f4")
        arr["nx"] = n32[:, 0]
        arr["ny"] = n32[:, 1]
        arr["nz"] = n32[:, 2]
    if rgb is not None and len(rgb) == n:
        c8 = _ensure_rgb_u8(rgb)
        arr["red"] = c8[:, 0]
        arr["green"] = c8[:, 1]
        arr["blue"] = c8[:, 2]
    arr["semantic_class"] = np.asarray(semantic_class, dtype=np.uint8)
    arr["instance_id"] = np.asarray(instance_id, dtype="<i4")
    arr["confidence"] = np.asarray(confidence, dtype="<f4")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(arr, "vertex")], byte_order="<").write(out_path)
    return out_path


def export_points_pcd(
    out_path: Path,
    pos: np.ndarray,
    semantic_class: np.ndarray,
    instance_id: np.ndarray,
    confidence: np.ndarray,
    *,
    normals: np.ndarray | None = None,
    rgb: np.ndarray | None = None,
) -> Path:
    """Write binary PCD v0.7 with packed rgb (optional), normals (optional), semantic_class, instance_id, confidence."""
    n = len(pos)
    if not (len(semantic_class) == len(instance_id) == len(confidence) == n):
        raise ValueError("Point attribute lengths do not match pos length")

    names = ["x", "y", "z"]
    sizes = ["4", "4", "4"]
    types = ["F", "F", "F"]
    dt_fields: list[tuple[str, str]] = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]

    has_nrm = normals is not None and len(normals) == n
    if has_nrm:
        names.extend(["normal_x", "normal_y", "normal_z"])
        sizes.extend(["4", "4", "4"])
        types.extend(["F", "F", "F"])
        dt_fields.extend([("normal_x", "<f4"), ("normal_y", "<f4"), ("normal_z", "<f4")])

    has_rgb = rgb is not None and len(rgb) == n
    if has_rgb:
        names.append("rgb")
        sizes.append("4")
        types.append("F")
        dt_fields.append(("rgb", "<f4"))

    names.extend(["semantic_class", "instance_id", "confidence"])
    sizes.extend(["1", "4", "4"])
    types.extend(["U", "I", "F"])
    dt_fields.extend([("semantic_class", "u1"), ("instance_id", "<i4"), ("confidence", "<f4")])

    counts = ["1"] * len(names)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION .7\n"
        f"FIELDS {' '.join(names)}\n"
        f"SIZE {' '.join(sizes)}\n"
        f"TYPE {' '.join(types)}\n"
        f"COUNT {' '.join(counts)}\n"
        f"WIDTH {n}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        "DATA binary\n"
    ).encode("ascii")

    arr = np.empty(n, dtype=np.dtype(dt_fields, align=False))
    p32 = np.asarray(pos, dtype="<f4")
    arr["x"] = p32[:, 0]
    arr["y"] = p32[:, 1]
    arr["z"] = p32[:, 2]
    if has_nrm:
        n32 = np.asarray(normals, dtype="<f4")
        arr["normal_x"] = n32[:, 0]
        arr["normal_y"] = n32[:, 1]
        arr["normal_z"] = n32[:, 2]
    if has_rgb:
        c8 = _ensure_rgb_u8(rgb).astype(np.uint32)
        packed = (c8[:, 0] << 16) | (c8[:, 1] << 8) | c8[:, 2]
        arr["rgb"] = packed.astype("<u4").view("<f4")
    arr["semantic_class"] = np.asarray(semantic_class, dtype=np.uint8)
    arr["instance_id"] = np.asarray(instance_id, dtype="<i4")
    arr["confidence"] = np.asarray(confidence, dtype="<f4")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(header)
        arr.tofile(f)
    return out_path


def trim_building_skirts_indices(
    idx: np.ndarray,
    pos: np.ndarray,
    normals: np.ndarray | None,
    labels: np.ndarray,
    *,
    all_pos: np.ndarray | None = None,
    all_labels: np.ndarray | None = None,
    skirt_height_m: float = 0.38,
    wall_radius_m: float = 0.40,
) -> tuple[np.ndarray, int]:
    """Non-destructively filter ground-hugging skirt noise at building export boundaries.

    Does NOT mutate semantic_labels.npy or instance_ids.npy. Preserves wall bases connected to
    elevated structure while dropping isolated flat ground-skirt specks around the footprint.
    """
    if len(idx) < 32:
        return idx, 0
    b_pos = pos[idx]
    b_lbl = labels[idx]
    # Estimate local ground elevation around this building
    ground_z: float | None = None
    if all_pos is not None and all_labels is not None:
        lo_xy = b_pos[:, :2].min(axis=0) - 4.0
        hi_xy = b_pos[:, :2].max(axis=0) + 4.0
        g_mask = (
            np.isin(all_labels, (1, 2, 4))
            & (all_pos[:, 0] >= lo_xy[0]) & (all_pos[:, 0] <= hi_xy[0])
            & (all_pos[:, 1] >= lo_xy[1]) & (all_pos[:, 1] <= hi_xy[1])
        )
        if np.count_nonzero(g_mask) >= 20:
            ground_z = float(np.percentile(all_pos[g_mask, 2], 50))
    if ground_z is None:
        ground_z = float(np.percentile(b_pos[:, 2], 2))

    elevated_mask = b_pos[:, 2] > ground_z + max(0.65, skirt_height_m + 0.25)
    if np.count_nonzero(elevated_mask) < 10:
        return idx, 0

    low_wall = (b_lbl == 5) & (b_pos[:, 2] <= ground_z + skirt_height_m)
    if not np.any(low_wall):
        return idx, 0

    elev_tree = cKDTree(b_pos[elevated_mask, :2])
    low_idx = np.flatnonzero(low_wall)
    dists, _ = elev_tree.query(b_pos[low_idx, :2], k=1, workers=2)
    flat_up = np.zeros(len(low_idx), dtype=bool)
    if normals is not None:
        flat_up = normals[idx[low_idx], 2] > 0.80
    drop_local = (dists > wall_radius_m) | ((dists > wall_radius_m * 0.6) & flat_up)
    if not np.any(drop_local):
        return idx, 0

    keep = np.ones(len(idx), dtype=bool)
    keep[low_idx[drop_local]] = False
    trimmed = int(np.count_nonzero(~keep))
    if np.count_nonzero(keep) < 16:
        return idx, 0
    return idx[keep], trimmed


def _parse_mtl(mtl_path: Path) -> list[dict[str, Any]]:
    mats: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    if not mtl_path.is_file():
        return mats
    for raw in mtl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) < 2:
            continue
        kw, val = parts[0], parts[1].strip()
        if kw == "newmtl":
            cur = {"name": val, "base_color": [1.0, 1.0, 1.0, 1.0]}
            mats.append(cur)
        elif cur is not None and kw == "Kd":
            vals = [float(x) for x in val.split()[:3]]
            if len(vals) == 3:
                cur["base_color"] = [vals[0], vals[1], vals[2], 1.0]
        elif cur is not None and kw == "map_Kd":
            tex = Path(val)
            if not tex.is_absolute():
                tex = mtl_path.parent / tex
            if tex.is_file():
                mime, _ = mimetypes.guess_type(str(tex))
                cur["texture_path"] = str(tex)
                cur["mime_type"] = mime or ("image/jpeg" if tex.suffix.lower() in (".jpg", ".jpeg") else "image/png")
                cur["image_bytes"] = tex.read_bytes()
    return mats


def load_mesh_data(
    mesh_path: Path,
    *,
    points_pos: np.ndarray | None = None,
    points_rgb: np.ndarray | None = None,
) -> MeshData:
    """Load triangle mesh from mesh_and_zmaps.npz, .obj (+ .mtl), or .ply preserving exact coordinates."""
    suffix = mesh_path.suffix.lower()
    if suffix == ".npz":
        mz = np.load(mesh_path)
        p0 = np.asarray(mz["P0"], dtype=np.float32)
        p1 = np.asarray(mz["P1"], dtype=np.float32)
        p2 = np.asarray(mz["P2"], dtype=np.float32)
        nrm_f = np.asarray(mz["NRM"], dtype=np.float32) if "NRM" in mz else None
        all_p = np.vstack([p0, p1, p2])
        # Deduplicate exact bit-identical vertex coordinates to shrink mesh without altering any position
        view = np.ascontiguousarray(all_p).view([("x", "<f4"), ("y", "<f4"), ("z", "<f4")]).reshape(-1)
        _, first_idx, inv = np.unique(view, return_index=True, return_inverse=True)
        order = np.argsort(first_idx, kind="mergesort")
        remap = np.empty_like(order)
        remap[order] = np.arange(len(order))
        verts = all_p[first_idx[order]]
        m = len(p0)
        faces = np.column_stack([remap[inv[:m]], remap[inv[m : 2 * m]], remap[inv[2 * m :]]]).astype(np.uint32)

        v_nrm = None
        if nrm_f is not None:
            v_nrm = np.zeros_like(verts)
            for k in range(3):
                np.add.at(v_nrm, faces[:, k], nrm_f)
            ln = np.linalg.norm(v_nrm, axis=1, keepdims=True)
            v_nrm = np.divide(v_nrm, np.maximum(ln, 1e-6), out=np.zeros_like(v_nrm), where=ln > 1e-6)

        v_col = None
        if points_pos is not None and points_rgb is not None and len(points_pos) > 0:
            step = max(1, len(points_pos) // 3_000_000)
            tree = cKDTree(points_pos[::step])
            _, nn = tree.query(verts, k=1, workers=2)
            v_col = np.asarray(points_rgb[::step][nn], dtype=np.float32)
            if v_col.max() > 1.5:
                v_col = v_col / 255.0

        return MeshData(vertices=verts, faces=faces, normals=v_nrm, colors=v_col)

    if suffix == ".obj":
        positions: list[list[float]] = []
        texcoords: list[list[float]] = []
        normals_raw: list[list[float]] = []
        colors_raw: list[list[float]] = []
        materials: list[dict[str, Any]] = []
        mat_lookup: dict[str, int] = {}
        cur_mat = -1
        corner_tuples: list[tuple[int, int, int]] = []
        face_mats: list[int] = []

        for raw in mesh_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("v "):
                parts = s.split()
                positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
                if len(parts) >= 7:
                    colors_raw.append([float(parts[4]), float(parts[5]), float(parts[6])])
            elif s.startswith("vt "):
                parts = s.split()
                texcoords.append([float(parts[1]), float(parts[2])])
            elif s.startswith("vn "):
                parts = s.split()
                normals_raw.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif s.startswith("mtllib "):
                mtl_rel = s[7:].strip()
                mtl_p = Path(mtl_rel) if Path(mtl_rel).is_absolute() else mesh_path.parent / mtl_rel
                for mat in _parse_mtl(mtl_p):
                    if mat["name"] not in mat_lookup:
                        mat_lookup[mat["name"]] = len(materials)
                        materials.append(mat)
            elif s.startswith("usemtl "):
                cur_mat = mat_lookup.get(s[7:].strip(), -1)
            elif s.startswith("f "):
                tokens = s.split()[1:]
                poly: list[tuple[int, int, int]] = []
                for tok in tokens:
                    segs = tok.split("/")
                    vi = int(segs[0])
                    vi = vi - 1 if vi > 0 else len(positions) + vi
                    ti = -1
                    if len(segs) >= 2 and segs[1]:
                        t_raw = int(segs[1])
                        ti = t_raw - 1 if t_raw > 0 else len(texcoords) + t_raw
                    ni = -1
                    if len(segs) >= 3 and segs[2]:
                        n_raw = int(segs[2])
                        ni = n_raw - 1 if n_raw > 0 else len(normals_raw) + n_raw
                    poly.append((vi, ti, ni))
                for k in range(1, len(poly) - 1):
                    corner_tuples.extend([poly[0], poly[k], poly[k + 1]])
                    face_mats.append(cur_mat)

        # Build unified indexed vertex attributes per unique (vi, ti, ni) corner
        uniq_map: dict[tuple[int, int, int], int] = {}
        out_v: list[list[float]] = []
        out_vt: list[list[float]] = []
        out_vn: list[list[float]] = []
        out_vc: list[list[float]] = []
        has_vt = bool(texcoords) and any(t[1] >= 0 for t in corner_tuples)
        has_vn = bool(normals_raw) and any(t[2] >= 0 for t in corner_tuples)
        has_vc = len(colors_raw) == len(positions) and len(positions) > 0
        out_indices: list[int] = []
        for tup in corner_tuples:
            idx = uniq_map.get(tup)
            if idx is None:
                idx = len(out_v)
                uniq_map[tup] = idx
                out_v.append(positions[tup[0]])
                if has_vt:
                    out_vt.append(texcoords[tup[1]] if tup[1] >= 0 else [0.0, 0.0])
                if has_vn:
                    out_vn.append(normals_raw[tup[2]] if tup[2] >= 0 else [0.0, 0.0, 1.0])
                if has_vc:
                    out_vc.append(colors_raw[tup[0]])
            out_indices.append(idx)

        return MeshData(
            vertices=np.asarray(out_v, dtype=np.float32),
            faces=np.asarray(out_indices, dtype=np.uint32).reshape(-1, 3),
            normals=np.asarray(out_vn, dtype=np.float32) if has_vn else None,
            uvs=np.asarray(out_vt, dtype=np.float32) if has_vt else None,
            colors=np.asarray(out_vc, dtype=np.float32) if has_vc else None,
            face_materials=np.asarray(face_mats, dtype=np.int32) if materials else None,
            materials=materials,
        )

    if suffix == ".ply":
        ply = PlyData.read(mesh_path)
        v = ply["vertex"].data
        names = set(v.dtype.names or ())
        verts = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float32)
        nrm = np.column_stack([v["nx"], v["ny"], v["nz"]]).astype(np.float32) if {"nx", "ny", "nz"}.issubset(names) else None
        uv = np.column_stack([v["u"], v["v"]]).astype(np.float32) if {"u", "v"}.issubset(names) else None
        col = (
            np.column_stack([v["red"], v["green"], v["blue"]]).astype(np.float32) / 255.0
            if {"red", "green", "blue"}.issubset(names)
            else None
        )
        f_el = ply["face"].data
        f_col = "vertex_indices" if "vertex_indices" in (f_el.dtype.names or ()) else "vertex_index"
        faces = np.vstack([np.asarray(row, dtype=np.uint32)[:3] for row in f_el[f_col]])
        return MeshData(vertices=verts, faces=faces, normals=nrm, uvs=uv, colors=col)

    raise ValueError(f"Unsupported mesh format: {mesh_path}")


def label_mesh_faces(
    mesh: MeshData,
    points_pos: np.ndarray,
    points_labels: np.ndarray,
    points_instances: np.ndarray,
    points_confidence: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign per-face semantic class, instance_id, and confidence from labeled point cloud via cKDTree."""
    n_faces = len(mesh.faces)
    if n_faces == 0 or len(points_pos) == 0:
        return (
            np.zeros(n_faces, dtype=np.uint8),
            np.zeros(n_faces, dtype=np.int32),
            np.zeros(n_faces, dtype=np.float32),
        )
    # Keep 100% of active instance/structure points so small objects (solar, vehicle) are never strided away
    fg_mask = (points_instances > 0) | (points_labels >= 3)
    fg_idx = np.flatnonzero(fg_mask)
    bg_idx = np.flatnonzero(~fg_mask)
    if len(bg_idx) > 1_500_000:
        bg_idx = bg_idx[:: max(1, len(bg_idx) // 1_500_000)]
    if len(fg_idx) > 2_500_000:
        fg_idx = fg_idx[:: max(1, len(fg_idx) // 2_500_000)]
    ref_idx = np.concatenate([fg_idx, bg_idx])
    tree = cKDTree(points_pos[ref_idx])

    centroids = mesh.vertices[mesh.faces].mean(axis=1)
    _, nn = tree.query(centroids, k=1, workers=2)
    matched = ref_idx[nn]
    f_lbl = np.asarray(points_labels[matched], dtype=np.uint8)
    f_inst = np.asarray(points_instances[matched], dtype=np.int32)
    f_conf = (
        np.asarray(points_confidence[matched], dtype=np.float32)
        if points_confidence is not None
        else np.ones(n_faces, dtype=np.float32)
    )
    return f_lbl, f_inst, f_conf


def slice_mesh_by_mask(mesh: MeshData, face_mask: np.ndarray) -> MeshData:
    """Slice MeshData by boolean face mask while preserving exact world/ENU coordinates, UVs, normals, and materials."""
    f_idx = np.flatnonzero(face_mask)
    if len(f_idx) == 0:
        return MeshData(vertices=np.empty((0, 3), dtype=np.float32), faces=np.empty((0, 3), dtype=np.uint32))
    sub_faces = mesh.faces[f_idx]
    used_v, inv = np.unique(sub_faces.reshape(-1), return_inverse=True)
    local_faces = inv.reshape(-1, 3).astype(np.uint32)

    sub_mats: list[dict[str, Any]] = []
    sub_face_mats: np.ndarray | None = None
    if mesh.face_materials is not None and mesh.materials:
        raw_fm = mesh.face_materials[f_idx]
        uniq_m = [int(m) for m in np.unique(raw_fm) if 0 <= m < len(mesh.materials)]
        m_remap = {old_m: new_m for new_m, old_m in enumerate(uniq_m)}
        sub_mats = [dict(mesh.materials[m]) for m in uniq_m]
        sub_face_mats = np.array([m_remap.get(int(m), -1) for m in raw_fm], dtype=np.int32)

    return MeshData(
        vertices=mesh.vertices[used_v],
        faces=local_faces,
        normals=mesh.normals[used_v] if mesh.normals is not None else None,
        uvs=mesh.uvs[used_v] if mesh.uvs is not None else None,
        colors=mesh.colors[used_v] if mesh.colors is not None else None,
        face_materials=sub_face_mats,
        materials=sub_mats,
    )


def export_mesh_obj(out_path: Path, mesh: MeshData, *, copy_textures: bool = True) -> Path:
    """Write Wavefront .obj (+ optional .mtl and textures) in exact local ENU Z-up coordinates."""
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"Cannot export empty OBJ mesh to {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ["# UAVTools semantic asset OBJ (local ENU Z-up, meters)"]

    if mesh.materials:
        mtl_path = out_path.with_suffix(".mtl")
        mtl_lines: list[str] = []
        for idx, mat in enumerate(mesh.materials):
            mname = mat.get("name") or f"mat_{idx}"
            bc = mat.get("base_color", [1.0, 1.0, 1.0, 1.0])
            mtl_lines.append(f"newmtl {mname}")
            mtl_lines.append(f"Kd {bc[0]:.6f} {bc[1]:.6f} {bc[2]:.6f}")
            tex_src = mat.get("texture_path")
            if tex_src and Path(tex_src).is_file():
                tex_dst = out_path.parent / Path(tex_src).name
                if copy_textures and Path(tex_src).resolve() != tex_dst.resolve():
                    shutil.copy2(tex_src, tex_dst)
                mtl_lines.append(f"map_Kd {tex_dst.name}")
            elif mat.get("image_bytes"):
                ext = ".jpg" if mat.get("mime_type") == "image/jpeg" else ".png"
                tex_dst = out_path.parent / f"{out_path.stem}_{mname}{ext}"
                tex_dst.write_bytes(mat["image_bytes"])
                mtl_lines.append(f"map_Kd {tex_dst.name}")
        mtl_path.write_text("\n".join(mtl_lines) + "\n", encoding="utf-8")
        lines.append(f"mtllib {mtl_path.name}")

    has_col = mesh.colors is not None and len(mesh.colors) == len(mesh.vertices)
    if has_col:
        col = np.asarray(mesh.colors, dtype=np.float32)
        if col.max() > 1.5:
            col = col / 255.0
        for v, c in zip(mesh.vertices, col):
            lines.append(f"v {float(v[0]):.7g} {float(v[1]):.7g} {float(v[2]):.7g} {float(c[0]):.4f} {float(c[1]):.4f} {float(c[2]):.4f}")
    else:
        for v in mesh.vertices:
            lines.append(f"v {float(v[0]):.7g} {float(v[1]):.7g} {float(v[2]):.7g}")

    has_vt = mesh.uvs is not None and len(mesh.uvs) == len(mesh.vertices)
    if has_vt:
        for uv in mesh.uvs:
            lines.append(f"vt {float(uv[0]):.7g} {float(uv[1]):.7g}")

    has_vn = mesh.normals is not None and len(mesh.normals) == len(mesh.vertices)
    if has_vn:
        for n in mesh.normals:
            lines.append(f"vn {float(n[0]):.6g} {float(n[1]):.6g} {float(n[2]):.6g}")

    cur_mat = -2
    for fi, f in enumerate(mesh.faces):
        if mesh.face_materials is not None and mesh.materials:
            fm = int(mesh.face_materials[fi])
            if fm != cur_mat and 0 <= fm < len(mesh.materials):
                cur_mat = fm
                mname = mesh.materials[fm].get("name") or f"mat_{fm}"
                lines.append(f"usemtl {mname}")
        a, b, c = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
        if has_vt and has_vn:
            lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")
        elif has_vt:
            lines.append(f"f {a}/{a} {b}/{b} {c}/{c}")
        elif has_vn:
            lines.append(f"f {a}//{a} {b}//{b} {c}//{c}")
        else:
            lines.append(f"f {a} {b} {c}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def export_mesh_glb(
    out_path: Path,
    mesh: MeshData,
    *,
    center_to_origin: bool = True,
    face_labels: np.ndarray | None = None,
    face_instances: np.ndarray | None = None,
    face_confidence: np.ndarray | None = None,
    instance_records: dict[int, dict[str, Any]] | None = None,
) -> Path:
    """Write binary glTF 2.0 GLB preserving exact local ENU Z-up coordinates via node.matrix."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if face_labels is not None and face_instances is not None:
        f_fids, f_rows = build_feature_table_for_faces(
            face_labels, face_instances, face_confidence, instance_records or {}
        )
        vtx, faces, v_fids, nrm, uvs, col = split_vertices_by_face_features(
            mesh.vertices, mesh.faces, f_fids, normals=mesh.normals, uvs=mesh.uvs, colors=mesh.colors
        )
        raw = build_mesh_glb_bytes(
            vtx,
            faces,
            normals=nrm,
            uvs=uvs,
            colors=col,
            face_materials=mesh.face_materials,
            materials=mesh.materials,
            center_to_origin=center_to_origin,
            vertex_feature_ids=v_fids,
            feature_rows=f_rows,
        )
    else:
        raw = build_mesh_glb_bytes(
            mesh.vertices,
            mesh.faces,
            normals=mesh.normals,
            uvs=mesh.uvs,
            colors=mesh.colors,
            face_materials=mesh.face_materials,
            materials=mesh.materials,
            center_to_origin=center_to_origin,
        )
    out_path.write_bytes(raw)
    return out_path


def infer_sh_degree(field_names: tuple[str, ...] | list[str]) -> int:
    """Infer spherical harmonics degree (0..3) from f_rest_* columns in a 3DGS PLY."""
    n_rest = sum(1 for name in field_names if name.startswith("f_rest_"))
    for deg in range(4):
        if 3 * ((deg + 1) ** 2 - 1) == n_rest:
            return deg
    return 0


def export_gaussian_subset(
    gs_vertices: np.ndarray,
    mask: np.ndarray,
    out_ply: Path,
    *,
    out_spz: Path | None = None,
    out_glb: Path | None = None,
) -> dict[str, Any]:
    """Export 3DGS subset PLY (and optional SPZ/GLB via export.py) preserving all original Gaussian fields."""
    sub = gs_vertices[mask]
    if len(sub) == 0:
        raise ValueError("Gaussian subset mask matched 0 splats")
    out_ply.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(sub, "vertex")], byte_order="<").write(out_ply)
    result: dict[str, Any] = {"splats": int(len(sub)), "ply": str(out_ply)}

    if out_spz is not None or out_glb is not None:
        if str(_GAUSSIAN_DIR) not in sys.path:
            sys.path.insert(0, str(_GAUSSIAN_DIR))
        from export import make_glb, pack_spz, positions  # noqa: E402

        deg = infer_sh_degree(sub.dtype.names or ())
        spz = pack_spz(sub, deg)
        if out_spz is not None:
            out_spz.parent.mkdir(parents=True, exist_ok=True)
            out_spz.write_bytes(spz)
            result["spz"] = str(out_spz)
        if out_glb is not None:
            out_glb.parent.mkdir(parents=True, exist_ok=True)
            out_glb.write_bytes(make_glb(spz, positions(sub), deg))
            result["glb"] = str(out_glb)
    return result


def _collect_family_ids(root_id: int, rec_by_id: dict[int, dict[str, Any]]) -> set[int]:
    ids = {int(root_id)}
    queue = list(rec_by_id.get(int(root_id), {}).get("children_instance_ids", []))
    while queue:
        cid = int(queue.pop(0))
        if cid in ids:
            continue
        ids.add(cid)
        if cid in rec_by_id:
            queue.extend(rec_by_id[cid].get("children_instance_ids", []))
    return ids


def export_semantic_assets(
    manifest_path: Path,
    *,
    points_path: Path | None = None,
    mesh_path: Path | None = None,
    gs_ply_path: Path | None = None,
    gs_align: dict[str, Any] | None = None,
    out_dir: Path | None = None,
    export_full_cloud: bool = False,
    export_classes: list[str] | None = None,
    export_instances: list[str] | None = None,
    export_3dtiles: bool = True,
    trim_skirts: bool = True,
    max_instances: int = 24,
    max_tile_tris: int = 45000,
) -> dict[str, Any]:
    """Non-destructively export multi-format semantic & instance assets and update semantic_manifest.json."""
    t0 = time.perf_counter()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent
    exp_root = out_dir or (base_dir / "exports")
    exp_root.mkdir(parents=True, exist_ok=True)

    pts_bind = manifest["bindings"]["points"]
    src_pts_path = points_path or Path(pts_bind["source_path"])
    pts_data: PointCloudData = load_points(src_pts_path)
    pos = pts_data.pos
    nrm = pts_data.nrm
    rgb = pts_data.rgb

    labels = np.load(base_dir / pts_bind["semantic_labels_npy"]).reshape(-1)
    inst_ids = np.load(base_dir / pts_bind["instance_ids_npy"]).reshape(-1)
    conf_rel = pts_bind.get("confidence_npy")
    conf = np.load(base_dir / conf_rel).reshape(-1) if conf_rel else np.ones(len(pos), dtype=np.float32)

    if not (len(pos) == len(labels) == len(inst_ids) == len(conf)):
        raise ValueError("Point cloud length mismatch against semantic/instance .npy bindings")

    instances = manifest.get("instances", [])
    rec_by_id = {int(r["instance_id"]): r for r in instances}
    enu_to_ecef = (manifest.get("coordinate_frame") or {}).get("enu_to_ecef_column_major")

    # Optional Mesh loading & face labeling
    mesh: MeshData | None = None
    face_lbl: np.ndarray | None = None
    face_inst: np.ndarray | None = None
    face_conf: np.ndarray | None = None
    if mesh_path is not None and mesh_path.is_file():
        mesh = load_mesh_data(mesh_path, points_pos=pos, points_rgb=rgb)
        face_lbl, face_inst, face_conf = label_mesh_faces(mesh, pos, labels, inst_ids, conf)
        face_lbl_p = base_dir / "mesh_face_labels.npy"
        face_inst_p = base_dir / "mesh_face_instances.npy"
        face_conf_p = base_dir / "mesh_face_confidence.npy"
        np.save(face_lbl_p, face_lbl)
        np.save(face_inst_p, face_inst)
        np.save(face_conf_p, face_conf)
        manifest["bindings"]["mesh"] = {
            "source_path": str(mesh_path),
            "vertex_count": int(len(mesh.vertices)),
            "face_count": int(len(mesh.faces)),
            "face_semantic_labels_npy": face_lbl_p.name,
            "face_instance_ids_npy": face_inst_p.name,
            "face_confidence_npy": face_conf_p.name,
        }

    # Optional 3DGS loading
    gs_vertices = None
    gs_labels = None
    gs_inst = None
    gs_bind = manifest.get("bindings", {}).get("gaussian")
    resolved_gs_ply = gs_ply_path or (Path(gs_bind["source_path"]) if gs_bind and gs_bind.get("source_path") else None)
    if (
        resolved_gs_ply is not None
        and resolved_gs_ply.is_file()
        and gs_bind is not None
        and (base_dir / gs_bind["splat_semantic_labels_npy"]).is_file()
        and (base_dir / gs_bind["splat_instance_ids_npy"]).is_file()
    ):
        gs_vertices = PlyData.read(resolved_gs_ply)["vertex"].data
        gs_labels = np.load(base_dir / gs_bind["splat_semantic_labels_npy"]).reshape(-1)
        gs_inst = np.load(base_dir / gs_bind["splat_instance_ids_npy"]).reshape(-1)
        if not (len(gs_vertices) == len(gs_labels) == len(gs_inst)):
            raise ValueError("Gaussian PLY splat count mismatch against splat semantic .npy bindings")

    def rel_to_base(p: Path) -> str:
        try:
            return str(p.relative_to(base_dir))
        except ValueError:
            return str(p)

    summary_exports: dict[str, Any] = {}

    # 1) Full-scene annotated PLY & PCD
    if export_full_cloud:
        full_dir = exp_root / "full_scene"
        ply_p = export_points_ply(full_dir / "semantic_cloud.ply", pos, labels, inst_ids, conf, normals=nrm, rgb=rgb)
        pcd_p = export_points_pcd(full_dir / "semantic_cloud.pcd", pos, labels, inst_ids, conf, normals=nrm, rgb=rgb)
        summary_exports["full_scene"] = {
            "points_ply": rel_to_base(ply_p),
            "points_pcd": rel_to_base(pcd_p),
            "point_count": int(len(pos)),
        }

    # 2) Class-level exports
    cls_targets: list[str]
    if export_classes is None:
        cls_targets = ["building", "roof", "solar_panel", "road_paved", "tree_canopy"]
    elif export_classes == ["all"]:
        cls_targets = [c.key for c in CLASS_BY_ID.values() if c.id > 0]
    else:
        cls_targets = list(export_classes)

    class_exports: dict[str, dict[str, Any]] = manifest.get("class_exports", {})
    cls_dir = exp_root / "classes"
    for key in cls_targets:
        cls_obj = CLASS_BY_KEY.get(key)
        if cls_obj is None:
            continue
        cid = cls_obj.id
        if cid == 5:
            # Building class export covers full building family (5,6,7) or strictly class 5? Keep strictly class 5 + note family
            pt_mask = labels == cid
        else:
            pt_mask = labels == cid
        if not np.any(pt_mask):
            continue
        c_rec: dict[str, Any] = {"class_id": cid, "point_count": int(np.count_nonzero(pt_mask))}
        p_idx = np.flatnonzero(pt_mask)
        c_ply = export_points_ply(
            cls_dir / f"{key}.ply", pos[p_idx], labels[p_idx], inst_ids[p_idx], conf[p_idx],
            normals=nrm[p_idx] if nrm is not None else None,
            rgb=rgb[p_idx] if rgb is not None else None,
        )
        c_pcd = export_points_pcd(
            cls_dir / f"{key}.pcd", pos[p_idx], labels[p_idx], inst_ids[p_idx], conf[p_idx],
            normals=nrm[p_idx] if nrm is not None else None,
            rgb=rgb[p_idx] if rgb is not None else None,
        )
        c_rec["points_ply"] = rel_to_base(c_ply)
        c_rec["points_pcd"] = rel_to_base(c_pcd)

        if mesh is not None and face_lbl is not None and face_inst is not None:
            fm = face_lbl == cid
            if np.any(fm):
                sub_m = slice_mesh_by_mask(mesh, fm)
                m_obj = export_mesh_obj(cls_dir / f"{key}.obj", sub_m)
                m_glb = export_mesh_glb(
                    cls_dir / f"{key}.glb",
                    sub_m,
                    center_to_origin=True,
                    face_labels=face_lbl[fm],
                    face_instances=face_inst[fm],
                    face_confidence=face_conf[fm] if face_conf is not None else None,
                    instance_records=rec_by_id,
                )
                c_rec["mesh_obj"] = rel_to_base(m_obj)
                c_rec["mesh_glb"] = rel_to_base(m_glb)
                c_rec["face_count"] = int(len(sub_m.faces))

        if gs_vertices is not None and gs_labels is not None:
            gm = gs_labels == cid
            if np.any(gm):
                gs_res = export_gaussian_subset(
                    gs_vertices,
                    gm,
                    cls_dir / f"{key}_gs.ply",
                    out_spz=cls_dir / f"{key}_gs.spz",
                    out_glb=cls_dir / f"{key}_gs.glb",
                )
                c_rec["gaussian_ply"] = rel_to_base(Path(gs_res["ply"]))
                c_rec["gaussian_spz"] = rel_to_base(Path(gs_res["spz"]))
                c_rec["gaussian_glb"] = rel_to_base(Path(gs_res["glb"]))
                c_rec["splat_count"] = gs_res["splats"]

        class_exports[key] = c_rec
    manifest["class_exports"] = class_exports

    # 3) Instance-level exports (prioritize buildings with children, solar panels, roofs, trees, vehicles)
    inst_dir = exp_root / "assets"
    if export_instances is None:
        # Select representative top instances across building, solar_panel, roof, tree_canopy, vehicle
        selected: list[dict[str, Any]] = []
        bldgs = sorted(
            [r for r in instances if r["semantic_class_id"] == 5],
            key=lambda r: (len(r.get("children_instance_ids", [])), float(r.get("area_m2", 0.0))),
            reverse=True,
        )
        solars = sorted([r for r in instances if r["semantic_class_id"] == 7], key=lambda r: float(r.get("area_m2", 0.0)), reverse=True)
        roofs = sorted([r for r in instances if r["semantic_class_id"] == 6], key=lambda r: float(r.get("area_m2", 0.0)), reverse=True)
        trees = sorted([r for r in instances if r["semantic_class_id"] == 8], key=lambda r: float(r.get("area_m2", 0.0)), reverse=True)
        vehs = sorted([r for r in instances if r["semantic_class_id"] == 10], key=lambda r: float(r.get("area_m2", 0.0)), reverse=True)
        for bucket, limit in ((bldgs, 6), (solars, 4), (roofs, 4), (trees, 6), (vehs, 2)):
            selected.extend(bucket[:limit])
        selected = selected[:max_instances]
    elif export_instances == ["all"]:
        selected = list(instances)
    else:
        wanted = set(export_instances)
        selected = [r for r in instances if r["object_id"] in wanted or str(r["instance_id"]) in wanted]

    trimmed_total = 0
    exported_inst_count = 0
    for rec in selected:
        iid = int(rec["instance_id"])
        oid = str(rec["object_id"])
        cid = int(rec["semantic_class_id"])
        if cid == 5:
            # Whole building export includes all descendant roofs and solar panels
            id_set = list(_collect_family_ids(iid, rec_by_id))
            pt_idx = np.flatnonzero(np.isin(inst_ids, id_set))
            if trim_skirts and len(pt_idx) > 0:
                pt_idx, n_trim = trim_building_skirts_indices(
                    pt_idx, pos, nrm, labels, all_pos=pos, all_labels=labels
                )
                trimmed_total += n_trim
        else:
            id_set = [iid]
            pt_idx = np.flatnonzero(inst_ids == iid)

        if len(pt_idx) == 0:
            continue

        exports_map: dict[str, Any] = dict(rec.get("exports") or {})
        i_ply = export_points_ply(
            inst_dir / f"{oid}.ply", pos[pt_idx], labels[pt_idx], inst_ids[pt_idx], conf[pt_idx],
            normals=nrm[pt_idx] if nrm is not None else None,
            rgb=rgb[pt_idx] if rgb is not None else None,
        )
        i_pcd = export_points_pcd(
            inst_dir / f"{oid}.pcd", pos[pt_idx], labels[pt_idx], inst_ids[pt_idx], conf[pt_idx],
            normals=nrm[pt_idx] if nrm is not None else None,
            rgb=rgb[pt_idx] if rgb is not None else None,
        )
        exports_map["points_ply"] = rel_to_base(i_ply)
        exports_map["points_pcd"] = rel_to_base(i_pcd)

        if mesh is not None and face_inst is not None and face_lbl is not None:
            fm = np.isin(face_inst, id_set)
            if np.any(fm):
                sub_m = slice_mesh_by_mask(mesh, fm)
                i_obj = export_mesh_obj(inst_dir / f"{oid}.obj", sub_m)
                i_glb = export_mesh_glb(
                    inst_dir / f"{oid}.glb",
                    sub_m,
                    center_to_origin=True,
                    face_labels=face_lbl[fm],
                    face_instances=face_inst[fm],
                    face_confidence=face_conf[fm] if face_conf is not None else None,
                    instance_records=rec_by_id,
                )
                exports_map["mesh_obj"] = rel_to_base(i_obj)
                exports_map["mesh_glb"] = rel_to_base(i_glb)

        if gs_vertices is not None and gs_inst is not None:
            gm = np.isin(gs_inst, id_set)
            if np.any(gm):
                gs_res = export_gaussian_subset(
                    gs_vertices,
                    gm,
                    inst_dir / f"{oid}_gs.ply",
                    out_spz=inst_dir / f"{oid}_gs.spz",
                    out_glb=inst_dir / f"{oid}_gs.glb",
                )
                exports_map["gaussian_ply"] = rel_to_base(Path(gs_res["ply"]))
                exports_map["gaussian_spz"] = rel_to_base(Path(gs_res["spz"]))
                exports_map["gaussian_glb"] = rel_to_base(Path(gs_res["glb"]))

        exports_map["local_enu_transform"] = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ]
        rec["exports"] = exports_map
        exported_inst_count += 1

    # 4) 3D Tiles 1.1 semantic metadata tilesets (Mesh & Gaussian)
    if export_3dtiles:
        if mesh is not None and face_lbl is not None and face_inst is not None:
            t_mesh_dir = exp_root / "3dtiles_mesh"
            t_res = export_semantic_3dtiles_from_mesh(
                mesh.vertices,
                mesh.faces,
                face_lbl,
                face_inst,
                face_conf,
                rec_by_id,
                t_mesh_dir,
                normals=mesh.normals,
                uvs=mesh.uvs,
                colors=mesh.colors,
                face_materials=mesh.face_materials,
                materials=mesh.materials,
                enu_to_ecef=enu_to_ecef,
                max_tile_tris=max_tile_tris,
            )
            manifest["bindings"]["tileset_mesh_3d"] = {
                "tileset_json": rel_to_base(Path(t_res["tileset_json"])),
                "tiles": t_res["tiles"],
                "total_triangles": t_res["total_triangles"],
                "total_feature_rows": t_res["total_feature_rows"],
                "extensions": ["EXT_mesh_features", "EXT_structural_metadata"],
            }
            summary_exports["tileset_mesh_3d"] = manifest["bindings"]["tileset_mesh_3d"]

        if gs_vertices is not None and gs_labels is not None and gs_inst is not None:
            t_gs_dir = exp_root / "3dtiles_gaussian"
            deg = infer_sh_degree(gs_vertices.dtype.names or ())
            g_res = export_semantic_3dtiles_gaussian(
                gs_vertices,
                gs_labels,
                gs_inst,
                rec_by_id,
                t_gs_dir,
                degree=deg,
                enu_to_ecef=enu_to_ecef,
                gs_align=gs_align,
            )
            manifest["bindings"]["tileset_gaussian_3d"] = {
                "tileset_json": rel_to_base(Path(g_res["tileset_json"])),
                "tiles": g_res["tiles"],
                "total_splats": g_res["total_splats"],
                "extensions": ["KHR_gaussian_splatting", "KHR_gaussian_splatting_compression_spz_2"],
            }
            summary_exports["tileset_gaussian_3d"] = manifest["bindings"]["tileset_gaussian_3d"]

    summary_exports.update(
        {
            "exported_classes": sorted(class_exports.keys()),
            "exported_instances": exported_inst_count,
            "trimmed_skirt_points": trimmed_total,
            "export_runtime_seconds": round(time.perf_counter() - t0, 2),
        }
    )
    manifest["export_summary"] = summary_exports
    write_manifest(manifest_path, manifest)
    return summary_exports
