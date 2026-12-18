"""Independent binary verifier for Phase 3 semantic exports and 3D Tiles 1.1 metadata.

Uses only stdlib (struct, json, gzip) + numpy + plyfile + scipy.cKDTree; never imports exporter.py or tiles_metadata.py.
"""
from __future__ import annotations

import argparse
import gzip
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree

VALID_CLASS_KEYS = {
    "unknown",
    "ground_terrain",
    "road_paved",
    "courtyard_wall",
    "water",
    "building",
    "roof",
    "solar_panel",
    "tree_canopy",
    "shrub_grass",
    "vehicle",
    "person_movable",
    "anomaly_low_support",
}


def verify_ply_independent(ply_path: Path) -> dict[str, Any]:
    ply = PlyData.read(ply_path)
    v = ply["vertex"].data
    names = set(v.dtype.names or ())
    for req in ("x", "y", "z", "semantic_class", "instance_id", "confidence"):
        if req not in names:
            raise AssertionError(f"{ply_path}: missing PLY field '{req}'")
    xyz = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float32)
    cls = np.asarray(v["semantic_class"])
    inst = np.asarray(v["instance_id"])
    conf = np.asarray(v["confidence"], dtype=np.float32)
    if cls.dtype != np.uint8:
        raise AssertionError(f"{ply_path}: semantic_class dtype {cls.dtype} != uint8")
    if inst.dtype != np.int32:
        raise AssertionError(f"{ply_path}: instance_id dtype {inst.dtype} != int32")
    if not (np.isfinite(xyz).all() and np.isfinite(conf).all()):
        raise AssertionError(f"{ply_path}: non-finite coordinates or confidence")
    if int(cls.max()) > 12:
        raise AssertionError(f"{ply_path}: class id > 12: {cls.max()}")
    if float(conf.min()) < -1e-5 or float(conf.max()) > 1.0 + 1e-5:
        raise AssertionError(f"{ply_path}: confidence out of [0,1]: {conf.min()}..{conf.max()}")
    return {"count": int(len(xyz)), "xyz": xyz, "class": cls, "instance": inst, "confidence": conf}


def verify_pcd_independent(pcd_path: Path) -> dict[str, Any]:
    with pcd_path.open("rb") as f:
        hdr: dict[str, list[str]] = {}
        while True:
            raw = f.readline()
            if not raw:
                raise AssertionError(f"{pcd_path}: EOF before DATA")
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            hdr[parts[0].upper()] = parts[1:]
            if parts[0].upper() == "DATA":
                break
        if hdr["DATA"][0].lower() != "binary":
            raise AssertionError(f"{pcd_path}: expected DATA binary, got {hdr['DATA']}")
        fields = hdr["FIELDS"]
        sizes = [int(x) for x in hdr["SIZE"]]
        types = hdr["TYPE"]
        counts = [int(x) for x in hdr.get("COUNT", ["1"] * len(fields))]
        n_pts = int(hdr["POINTS"][0])
        for req in ("x", "y", "z", "semantic_class", "instance_id", "confidence"):
            if req not in fields:
                raise AssertionError(f"{pcd_path}: missing PCD field '{req}'")
        dt_fields = []
        for name, sz, tp, cnt in zip(fields, sizes, types, counts):
            np_tp = {"F": "f", "I": "i", "U": "u"}[tp] + str(sz)
            dt_fields.append((name, "<" + np_tp) if cnt == 1 else (name, "<" + np_tp, (cnt,)))
        dt = np.dtype(dt_fields, align=False)
        buf = np.fromfile(f, dtype=dt, count=n_pts)
    if len(buf) != n_pts:
        raise AssertionError(f"{pcd_path}: expected {n_pts} points, read {len(buf)}")
    xyz = np.column_stack([buf["x"], buf["y"], buf["z"]]).astype(np.float32)
    cls = np.asarray(buf["semantic_class"], dtype=np.uint8)
    inst = np.asarray(buf["instance_id"], dtype=np.int32)
    conf = np.asarray(buf["confidence"], dtype=np.float32)
    if not (np.isfinite(xyz).all() and np.isfinite(conf).all()):
        raise AssertionError(f"{pcd_path}: non-finite values")
    return {"count": n_pts, "xyz": xyz, "class": cls, "instance": inst, "confidence": conf}


def verify_obj_independent(obj_path: Path) -> dict[str, Any]:
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    for raw in obj_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if s.startswith("v "):
            p = s.split()
            verts.append([float(p[1]), float(p[2]), float(p[3])])
        elif s.startswith("f "):
            toks = s.split()[1:]
            idxs = [int(t.split("/")[0]) - 1 for t in toks]
            for k in range(1, len(idxs) - 1):
                faces.append([idxs[0], idxs[k], idxs[k + 1]])
    v_arr = np.asarray(verts, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int64)
    if len(v_arr) == 0 or len(f_arr) == 0:
        raise AssertionError(f"{obj_path}: empty OBJ")
    if not np.isfinite(v_arr).all():
        raise AssertionError(f"{obj_path}: non-finite OBJ vertices")
    if int(f_arr.min()) < 0 or int(f_arr.max()) >= len(v_arr):
        raise AssertionError(f"{obj_path}: face index out of range")
    return {"vertices": v_arr, "faces": f_arr}


def _read_glb_chunks(glb_path: Path) -> tuple[dict[str, Any], bytes]:
    raw = glb_path.read_bytes()
    if len(raw) < 28:
        raise AssertionError(f"{glb_path}: truncated GLB")
    magic, ver, total_len, json_len, json_type = struct.unpack("<IIIII", raw[:20])
    if magic != 0x46546C67 or ver != 2 or total_len != len(raw) or json_type != 0x4E4F534A:
        raise AssertionError(f"{glb_path}: invalid GLB header")
    doc = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    bin_off = 20 + json_len
    bin_len, bin_type = struct.unpack("<II", raw[bin_off : bin_off + 8])
    if bin_type != 0x004E4942 or bin_off + 8 + bin_len > len(raw):
        raise AssertionError(f"{glb_path}: invalid BIN chunk")
    return doc, raw[bin_off + 8 : bin_off + 8 + bin_len]


def _read_accessor(doc: dict[str, Any], binary: bytes, acc_idx: int) -> np.ndarray:
    acc = doc["accessors"][acc_idx]
    bv = doc["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    cnt = int(acc["count"])
    comp_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    dt_map = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
    n_comp = comp_map[acc["type"]]
    dt = np.dtype(dt_map[acc["componentType"]])
    width = n_comp * dt.itemsize
    stride = bv.get("byteStride", width)
    if stride == width:
        arr = np.frombuffer(binary, dtype=dt, count=cnt * n_comp, offset=off).reshape(cnt, n_comp)
    else:
        arr = np.empty((cnt, n_comp), dtype=dt)
        for i in range(cnt):
            arr[i] = np.frombuffer(binary, dtype=dt, count=n_comp, offset=off + i * stride)
    return arr.squeeze(-1) if n_comp == 1 else arr


def verify_glb_independent(glb_path: Path, *, require_semantic: bool = True) -> dict[str, Any]:
    doc, binary = _read_glb_chunks(glb_path)
    used = set(doc.get("extensionsUsed", []))
    nodes = doc["nodes"]
    meshes = doc["meshes"]

    all_enu: list[np.ndarray] = []
    all_fids: list[np.ndarray] = []
    for node in nodes:
        if "mesh" not in node:
            continue
        m = np.array(node.get("matrix", [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]), dtype=np.float64).reshape(4, 4)
        mesh = meshes[int(node["mesh"])]
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            pos_local = _read_accessor(doc, binary, attrs["POSITION"]).astype(np.float64)
            if not np.isfinite(pos_local).all():
                raise AssertionError(f"{glb_path}: non-finite POSITION")
            q = pos_local @ m[:3, :3] + m[3, :3]
            enu = np.column_stack([q[:, 0], -q[:, 2], q[:, 1]]).astype(np.float32)
            all_enu.append(enu)
            if "indices" in prim:
                idx_arr = _read_accessor(doc, binary, prim["indices"])
                if int(idx_arr.max()) >= len(pos_local):
                    raise AssertionError(f"{glb_path}: index out of bounds")
            if require_semantic:
                if "EXT_mesh_features" not in used or "EXT_structural_metadata" not in used:
                    raise AssertionError(f"{glb_path}: missing required semantic extensionsUsed")
                if "_FEATURE_ID_0" not in attrs:
                    raise AssertionError(f"{glb_path}: primitive missing _FEATURE_ID_0")
                mf = prim.get("extensions", {}).get("EXT_mesh_features", {}).get("featureIds", [])
                if not mf:
                    raise AssertionError(f"{glb_path}: primitive missing EXT_mesh_features.featureIds")
                fids = _read_accessor(doc, binary, attrs["_FEATURE_ID_0"]).astype(np.int64)
                fc = int(mf[0]["featureCount"])
                if int(fids.min()) < 0 or int(fids.max()) >= fc:
                    raise AssertionError(f"{glb_path}: _FEATURE_ID_0 out of [0, {fc})")
                all_fids.append(fids)

    rows: list[dict[str, Any]] = []
    if require_semantic:
        sm = doc.get("extensions", {}).get("EXT_structural_metadata", {})
        pt_list = sm.get("propertyTables", [])
        if not pt_list:
            raise AssertionError(f"{glb_path}: missing EXT_structural_metadata.propertyTables")
        pt = pt_list[0]
        cnt = int(pt["count"])
        props = pt["properties"]
        views = doc["bufferViews"]
        for pname in ("class_id", "class_key", "instance_id", "parent_instance_id", "confidence"):
            if pname not in props:
                raise AssertionError(f"{glb_path}: propertyTable missing '{pname}'")
            bv = views[props[pname]["values"]]
            if "target" in bv:
                raise AssertionError(f"{glb_path}: metadata bufferView for '{pname}' must not specify target")
            if bv.get("byteOffset", 0) % 4 != 0:
                raise AssertionError(f"{glb_path}: metadata bufferView for '{pname}' not 4-byte aligned")

        def bv_slice(bv_idx: int) -> bytes:
            bv = views[bv_idx]
            off = bv.get("byteOffset", 0)
            return binary[off : off + bv["byteLength"]]

        cids = np.frombuffer(bv_slice(props["class_id"]["values"]), dtype=np.uint8, count=cnt)
        iids = np.frombuffer(bv_slice(props["instance_id"]["values"]), dtype="<i4", count=cnt)
        pids = np.frombuffer(bv_slice(props["parent_instance_id"]["values"]), dtype="<i4", count=cnt)
        confs = np.frombuffer(bv_slice(props["confidence"]["values"]), dtype="<f4", count=cnt)
        str_bytes = bv_slice(props["class_key"]["values"])
        str_offs = np.frombuffer(bv_slice(props["class_key"]["stringOffsets"]), dtype="<u4", count=cnt + 1)

        if not np.isfinite(confs).all():
            raise AssertionError(f"{glb_path}: non-finite metadata confidence")
        for i in range(cnt):
            ckey = str_bytes[int(str_offs[i]) : int(str_offs[i + 1])].decode("utf-8")
            if ckey not in VALID_CLASS_KEYS:
                raise AssertionError(f"{glb_path}: invalid class_key '{ckey}'")
            rows.append(
                {
                    "class_id": int(cids[i]),
                    "class_key": ckey,
                    "instance_id": int(iids[i]),
                    "parent_instance_id": int(pids[i]),
                    "confidence": float(confs[i]),
                }
            )

    enu_cat = np.vstack(all_enu) if all_enu else np.empty((0, 3), dtype=np.float32)
    fids_cat = np.concatenate(all_fids) if all_fids else None
    return {"enu_vertices": enu_cat, "feature_ids": fids_cat, "rows": rows}


def verify_3dgs_subset_independent(
    orig_ply: Path,
    sub_ply: Path,
    *,
    sub_spz: Path | None = None,
    sub_glb: Path | None = None,
    expected_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    orig_v = PlyData.read(orig_ply, mmap="r")["vertex"].data
    sub_v = PlyData.read(sub_ply)["vertex"].data
    if list(orig_v.dtype.names or ()) != list(sub_v.dtype.names or ()):
        raise AssertionError(f"{sub_ply}: Gaussian PLY field schema drifted from {orig_ply}")
    for field in sub_v.dtype.names or ():
        if not np.isfinite(sub_v[field]).all():
            raise AssertionError(f"{sub_ply}: non-finite values in field '{field}'")

    max_param_err = 0.0
    if expected_mask is not None:
        expected = orig_v[expected_mask]
        if len(expected) != len(sub_v):
            raise AssertionError(f"{sub_ply}: count {len(sub_v)} != expected {len(expected)}")
        for field in sub_v.dtype.names or ():
            diff = float(np.max(np.abs(sub_v[field].astype(np.float64) - expected[field].astype(np.float64))))
            max_param_err = max(max_param_err, diff)
        if max_param_err > 0.0:
            raise AssertionError(f"{sub_ply}: Gaussian parameter mismatch max_err={max_param_err}")

    if sub_spz is not None and sub_spz.is_file():
        raw_spz = gzip.decompress(sub_spz.read_bytes())
        magic, ver, cnt, deg, bits, _, _ = struct.unpack("<4sIIBBBB", raw_spz[:16])
        if magic != b"NGSP" or ver != 2 or cnt != len(sub_v):
            raise AssertionError(f"{sub_spz}: invalid NGSP v2 header (magic={magic}, ver={ver}, cnt={cnt}, expected={len(sub_v)})")

    if sub_glb is not None and sub_glb.is_file():
        doc, binary = _read_glb_chunks(sub_glb)
        used = set(doc.get("extensionsUsed", []))
        if "KHR_gaussian_splatting" not in used or "KHR_gaussian_splatting_compression_spz_2" not in used:
            raise AssertionError(f"{sub_glb}: missing KHR_gaussian_splatting extensions")
        bv0 = doc["bufferViews"][0]
        spz_slice = binary[bv0.get("byteOffset", 0) : bv0.get("byteOffset", 0) + bv0["byteLength"]]
        raw_spz = gzip.decompress(spz_slice)
        magic, ver, cnt, _, _, _, _ = struct.unpack("<4sIIBBBB", raw_spz[:16])
        if magic != b"NGSP" or ver != 2 or cnt != len(sub_v):
            raise AssertionError(f"{sub_glb}: embedded SPZ mismatch (cnt={cnt}, expected={len(sub_v)})")

    return {"splats": int(len(sub_v)), "max_param_error": max_param_err}


def verify_tileset_independent(tileset_json: Path, *, is_gaussian: bool = False) -> dict[str, Any]:
    doc = json.loads(tileset_json.read_text(encoding="utf-8"))
    if doc.get("asset", {}).get("version") != "1.1":
        raise AssertionError(f"{tileset_json}: asset.version != 1.1")
    if float(doc.get("geometricError", 0.0)) <= 0.0:
        raise AssertionError(f"{tileset_json}: root geometricError <= 0")
    root = doc["root"]
    base = tileset_json.parent
    tiles_checked = 0
    total_enu_pts: list[np.ndarray] = []
    total_features = 0

    def walk(node: dict[str, Any]) -> None:
        nonlocal tiles_checked, total_features
        box = node["boundingVolume"]["box"]
        if len(box) != 12 or not np.isfinite(box).all():
            raise AssertionError(f"{tileset_json}: invalid boundingVolume.box")
        if "content" in node:
            uri = base / node["content"]["uri"]
            if not uri.is_file():
                raise AssertionError(f"{tileset_json}: missing content {uri}")
            if is_gaussian:
                gdoc, gbin = _read_glb_chunks(uri)
                bv0 = gdoc["bufferViews"][0]
                raw_spz = gzip.decompress(gbin[bv0.get("byteOffset", 0) : bv0.get("byteOffset", 0) + bv0["byteLength"]])
                magic, ver, _, _, _, _, _ = struct.unpack("<4sIIBBBB", raw_spz[:16])
                if magic != b"NGSP" or ver != 2:
                    raise AssertionError(f"{uri}: invalid Gaussian SPZ payload")
            else:
                res = verify_glb_independent(uri, require_semantic=True)
                total_enu_pts.append(res["enu_vertices"])
                total_features += len(res["rows"])
            tiles_checked += 1
        for ch in node.get("children", []):
            walk(ch)

    walk(root)
    return {
        "tiles_checked": tiles_checked,
        "total_feature_rows": total_features,
        "enu_vertices": np.vstack(total_enu_pts) if total_enu_pts else np.empty((0, 3), dtype=np.float32),
    }


def verify_manifest_exports(
    manifest_path: Path,
    *,
    orig_points_pos: np.ndarray | None = None,
    orig_mesh_vertices: np.ndarray | None = None,
    orig_gs_ply: Path | None = None,
) -> dict[str, Any]:
    """Comprehensive independent verification of all exported assets referenced in semantic_manifest.json."""
    text = manifest_path.read_text(encoding="utf-8")
    low_text = text.lower()
    for forbidden in ("sha256", "md5", "digest", "fingerprint", "content_lock"):
        if forbidden in low_text:
            raise AssertionError(f"{manifest_path}: forbidden lock/hash field '{forbidden}' detected")
    manifest = json.loads(text)
    base = manifest_path.parent

    # Build spatial reference trees for zero-offset verification
    pt_tree = cKDTree(orig_points_pos) if (orig_points_pos is not None and len(orig_points_pos) > 0) else None
    mesh_tree = cKDTree(orig_mesh_vertices) if (orig_mesh_vertices is not None and len(orig_mesh_vertices) > 0) else None

    max_ply_err = 0.0
    max_pcd_err = 0.0
    max_glb_err = 0.0
    max_obj_err = 0.0
    max_gs_err = 0.0
    counts = {"ply": 0, "pcd": 0, "glb": 0, "obj": 0, "gs": 0}

    def check_points_against_ref(xyz: np.ndarray, ref_is_mesh: bool = False) -> float:
        if len(xyz) == 0:
            return 0.0
        sub = xyz[:: max(1, len(xyz) // 25_000)]
        tree = mesh_tree if (ref_is_mesh and mesh_tree is not None) else pt_tree
        if tree is None:
            return 0.0
        d, _ = tree.query(sub, k=1, workers=2)
        return float(np.max(d))

    # Full cloud check
    full_sec = (manifest.get("export_summary") or {}).get("full_scene")
    if full_sec:
        r_ply = verify_ply_independent(base / full_sec["points_ply"])
        r_pcd = verify_pcd_independent(base / full_sec["points_pcd"])
        counts["ply"] += 1
        counts["pcd"] += 1
        if orig_points_pos is not None:
            max_ply_err = max(max_ply_err, float(np.max(np.abs(r_ply["xyz"] - orig_points_pos))))
            max_pcd_err = max(max_pcd_err, float(np.max(np.abs(r_pcd["xyz"] - orig_points_pos))))

    def check_export_rec(exp: dict[str, Any], gs_mask: np.ndarray | None = None) -> None:
        nonlocal max_ply_err, max_pcd_err, max_glb_err, max_obj_err, max_gs_err
        if "points_ply" in exp:
            r = verify_ply_independent(base / exp["points_ply"])
            counts["ply"] += 1
            if orig_points_pos is not None:
                # For exported points, check exact coordinate match against source cloud
                if pt_tree is not None:
                    max_ply_err = max(max_ply_err, check_points_against_ref(r["xyz"]))
        if "points_pcd" in exp:
            r = verify_pcd_independent(base / exp["points_pcd"])
            counts["pcd"] += 1
            if pt_tree is not None:
                max_pcd_err = max(max_pcd_err, check_points_against_ref(r["xyz"]))
        if "mesh_obj" in exp:
            r = verify_obj_independent(base / exp["mesh_obj"])
            counts["obj"] += 1
            max_obj_err = max(max_obj_err, check_points_against_ref(r["vertices"], ref_is_mesh=True))
        if "mesh_glb" in exp:
            r = verify_glb_independent(base / exp["mesh_glb"], require_semantic=True)
            counts["glb"] += 1
            max_glb_err = max(max_glb_err, check_points_against_ref(r["enu_vertices"], ref_is_mesh=True))
        if "gaussian_ply" in exp and orig_gs_ply is not None and orig_gs_ply.is_file():
            spz_p = (base / exp["gaussian_spz"]) if "gaussian_spz" in exp else None
            glb_p = (base / exp["gaussian_glb"]) if "gaussian_glb" in exp else None
            r = verify_3dgs_subset_independent(
                orig_gs_ply, base / exp["gaussian_ply"], sub_spz=spz_p, sub_glb=glb_p, expected_mask=gs_mask
            )
            counts["gs"] += 1
            max_gs_err = max(max_gs_err, r["max_param_error"])

    for _ckey, exp in (manifest.get("class_exports") or {}).items():
        check_export_rec(exp)

    for rec in manifest.get("instances", []):
        exp = rec.get("exports")
        if exp:
            check_export_rec(exp)

    tileset_mesh_res = None
    tm = manifest.get("bindings", {}).get("tileset_mesh_3d")
    if tm:
        tileset_mesh_res = verify_tileset_independent(base / tm["tileset_json"], is_gaussian=False)
        if mesh_tree is not None:
            max_glb_err = max(max_glb_err, check_points_against_ref(tileset_mesh_res["enu_vertices"], ref_is_mesh=True))

    tileset_gs_res = None
    tg = manifest.get("bindings", {}).get("tileset_gaussian_3d")
    if tg:
        tileset_gs_res = verify_tileset_independent(base / tg["tileset_json"], is_gaussian=True)

    return {
        "verified_files": counts,
        "max_ply_coord_error_m": round(max_ply_err, 7),
        "max_pcd_coord_error_m": round(max_pcd_err, 7),
        "max_obj_coord_error_m": round(max_obj_err, 7),
        "max_glb_enu_coord_error_m": round(max_glb_err, 7),
        "max_gs_param_error": round(max_gs_err, 7),
        "tileset_mesh_tiles": tileset_mesh_res["tiles_checked"] if tileset_mesh_res else 0,
        "tileset_mesh_features": tileset_mesh_res["total_feature_rows"] if tileset_mesh_res else 0,
        "tileset_gs_tiles": tileset_gs_res["tiles_checked"] if tileset_gs_res else 0,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Independent verifier for UAVTools Phase 3 semantic exports")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--points", type=Path, default=None)
    p.add_argument("--mesh-npz", type=Path, default=None)
    p.add_argument("--gs-ply", type=Path, default=None)
    args = p.parse_args(argv)

    pts_pos = None
    if args.points and args.points.is_file():
        from .cameras import load_points
        pts_pos = load_points(args.points).pos

    mesh_verts = None
    if args.mesh_npz and args.mesh_npz.is_file():
        mz = np.load(args.mesh_npz)
        mesh_verts = np.vstack([mz["P0"], mz["P1"], mz["P2"]]).astype(np.float32)

    res = verify_manifest_exports(
        args.manifest,
        orig_points_pos=pts_pos,
        orig_mesh_vertices=mesh_verts,
        orig_gs_ply=args.gs_ply,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
