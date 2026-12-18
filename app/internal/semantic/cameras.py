"""Unified camera, depth-map, and point-cloud loaders for UAVTools native and external contracts."""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

import numpy as np
from plyfile import PlyData

# Lazy-import COLMAP depth-map reader from app/internal/gaussian/mvs_geometry.py inside load_uavtools_scene
# so external-scene runs avoid loading pycolmap alongside PyTorch's libomp.dylib on macOS.
_GAUSSIAN_DIR = Path(__file__).resolve().parent.parent / "gaussian"


@dataclass
class SemanticCamera:
    index: int
    name: str
    image_path: Path
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    C_w: np.ndarray        # (3,) float64 camera center in world/local ENU frame
    R_w2c: np.ndarray      # (3, 3) float64 world-to-camera rotation
    depth_map: np.ndarray | None = None  # (dh, dw) float32 depth in camera Z
    depth_scale_x: float = 1.0
    depth_scale_y: float = 1.0


@dataclass
class PointCloudData:
    pos: np.ndarray        # (N, 3) float32
    nrm: np.ndarray | None # (N, 3) float32 or None
    rgb: np.ndarray | None # (N, 3) float32 [0..1] or None
    source_path: str


@dataclass
class SceneData:
    scene_id: str
    coordinate_frame: dict[str, Any]
    cameras: list[SemanticCamera]
    points: PointCloudData
    mesh_tris: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    gs_align: dict[str, Any] | None = None


def load_points(path: Path) -> PointCloudData:
    """Load point cloud from .npz, .ply, or .pcd while preserving exact vertex count and order."""
    suffix = path.suffix.lower()
    if suffix == ".npz":
        data = np.load(path)
        pos = np.asarray(data["pos"], dtype=np.float32)
        nrm = np.asarray(data["nrm"], dtype=np.float32) if "nrm" in data else None
        rgb = np.asarray(data["rgb"], dtype=np.float32) if "rgb" in data else None
        if rgb is not None and rgb.max() > 1.5:
            rgb = rgb / 255.0
        return PointCloudData(pos=pos, nrm=nrm, rgb=rgb, source_path=str(path))

    if suffix == ".ply":
        ply = PlyData.read(path, mmap="r")
        v = ply["vertex"].data
        names = set(v.dtype.names or ())
        pos = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float32)
        nrm = None
        if {"nx", "ny", "nz"}.issubset(names):
            nrm = np.column_stack([v["nx"], v["ny"], v["nz"]]).astype(np.float32)
        rgb = None
        if {"red", "green", "blue"}.issubset(names):
            rgb = np.column_stack([v["red"], v["green"], v["blue"]]).astype(np.float32) / 255.0
        elif {"f_dc_0", "f_dc_1", "f_dc_2"}.issubset(names):
            dc = np.column_stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]]).astype(np.float32)
            rgb = np.clip(0.5 + 0.28209479 * dc, 0.0, 1.0)
        return PointCloudData(pos=pos, nrm=nrm, rgb=rgb, source_path=str(path))

    if suffix == ".pcd":
        return _load_pcd(path)

    if suffix == ".npy":
        arr = np.load(path)
        if arr.ndim != 2 or arr.shape[1] < 3:
            raise ValueError(f"Unsupported .npy point cloud shape {arr.shape} in {path}")
        pos = np.asarray(arr[:, :3], dtype=np.float32)
        rgb = None
        if arr.shape[1] >= 8:
            rgb = np.clip(np.asarray(arr[:, 5:8], dtype=np.float32) / 255.0, 0.0, 1.0)
        elif arr.shape[1] >= 6:
            rgb = np.asarray(arr[:, 3:6], dtype=np.float32)
            if rgb.max() > 1.5:
                rgb = rgb / 255.0
        return PointCloudData(pos=pos, nrm=None, rgb=rgb, source_path=str(path))

    raise ValueError(f"Unsupported point cloud format: {path}")


def _load_pcd(path: Path) -> PointCloudData:
    """Read ASCII or binary uncompressed .pcd preserving exact point order."""
    with path.open("rb") as f:
        header: dict[str, list[str]] = {}
        while True:
            raw_line = f.readline()
            if not raw_line:
                raise ValueError(f"Invalid PCD header in {path}")
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            key = parts[0].upper()
            header[key] = parts[1:]
            if key == "DATA":
                break
        data_mode = header["DATA"][0].lower()
        fields = header["FIELDS"]
        sizes = [int(x) for x in header["SIZE"]]
        types = header["TYPE"]
        counts = [int(x) for x in header.get("COUNT", ["1"] * len(fields))]
        n_pts = int(header["POINTS"][0])

        if data_mode == "ascii":
            arr = np.loadtxt(f, dtype=np.float64, max_rows=n_pts)
            if arr.ndim == 1:
                arr = arr[None, :]
            col_idx = {}
            offset = 0
            for name, cnt in zip(fields, counts):
                col_idx[name] = offset
                offset += cnt
            pos = arr[:, [col_idx["x"], col_idx["y"], col_idx["z"]]].astype(np.float32)
            nrm = None
            if {"normal_x", "normal_y", "normal_z"}.issubset(col_idx):
                nrm = arr[:, [col_idx["normal_x"], col_idx["normal_y"], col_idx["normal_z"]]].astype(np.float32)
            return PointCloudData(pos=pos, nrm=nrm, rgb=None, source_path=str(path))

        if data_mode == "binary":
            dtype_fields = []
            for name, sz, tp, cnt in zip(fields, sizes, types, counts):
                np_tp = {"F": "f", "I": "i", "U": "u"}[tp] + str(sz)
                dtype_fields.append((name, "<" + np_tp) if cnt == 1 else (name, "<" + np_tp, (cnt,)))
            dt = np.dtype(dtype_fields)
            buf = np.fromfile(f, dtype=dt, count=n_pts)
            pos = np.column_stack([buf["x"], buf["y"], buf["z"]]).astype(np.float32)
            nrm = None
            if {"normal_x", "normal_y", "normal_z"}.issubset(fields):
                nrm = np.column_stack([buf["normal_x"], buf["normal_y"], buf["normal_z"]]).astype(np.float32)
            rgb = None
            if "rgb" in fields:
                packed = buf["rgb"].view(np.uint32)
                r = ((packed >> 16) & 255).astype(np.float32) / 255.0
                g = ((packed >> 8) & 255).astype(np.float32) / 255.0
                b = (packed & 255).astype(np.float32) / 255.0
                rgb = np.column_stack([r, g, b])
            return PointCloudData(pos=pos, nrm=nrm, rgb=rgb, source_path=str(path))

        raise ValueError(f"Unsupported PCD DATA mode '{data_mode}' in {path}")


def build_points_zbuffer(
    pos: np.ndarray,
    cam: SemanticCamera,
    dw: int,
    dh: int,
    splat_radius: int = 1,
) -> np.ndarray:
    """Fallback Z-buffer depth map from point cloud when precomputed depth maps are absent."""
    zbuf = np.full((dh, dw), np.inf, dtype=np.float32)
    sx = dw / float(cam.width)
    sy = dh / float(cam.height)
    fx, fy, cx, cy = cam.fx * sx, cam.fy * sy, cam.cx * sx, cam.cy * sy
    # Stride large clouds to keep fallback fast while preserving occlusion envelope
    step = max(1, len(pos) // 2_000_000)
    sub = pos[::step]
    p = (sub - cam.C_w.astype(np.float32)) @ cam.R_w2c.T.astype(np.float32)
    front = p[:, 2] > 0.5
    q = p[front]
    if len(q) == 0:
        return np.zeros((dh, dw), dtype=np.float32)
    u = np.rint(fx * q[:, 0] / q[:, 2] + cx).astype(np.intp)
    v = np.rint(fy * q[:, 1] / q[:, 2] + cy).astype(np.intp)
    inside = (u >= 0) & (u < dw) & (v >= 0) & (v < dh)
    np.minimum.at(zbuf, (v[inside], u[inside]), q[inside, 2])
    if splat_radius > 0:
        from scipy.ndimage import minimum_filter
        zbuf = minimum_filter(zbuf, size=2 * splat_radius + 1)
    zbuf[~np.isfinite(zbuf)] = 0.0
    return zbuf


def load_external_scene(
    *,
    cameras_json: Path,
    images_dir: Path,
    points_path: Path,
    zmaps_npz: Path | None = None,
    scene_id: str | None = None,
    tileset_json: Path | None = None,
) -> SceneData:
    """Load FrameTrail-compatible undistorted_cams_v2.json + mesh_and_zmaps.npz + point cloud."""
    meta = json.loads(cameras_json.read_text(encoding="utf-8"))
    w_full = int(meta["W_full"])
    h_full = int(meta["H_full"])
    fx_full = float(meta["fx_full"])
    fy_full = float(meta["fy_full"])
    cx_full = float(meta["cx_full"])
    cy_full = float(meta["cy_full"])

    z_maps = None
    mesh_tris = None
    if zmaps_npz is not None and zmaps_npz.is_file():
        mz = np.load(zmaps_npz)
        if "z_maps" in mz:
            z_maps = mz["z_maps"]
        if {"P0", "P1", "P2"}.issubset(mz.keys()):
            mesh_tris = (mz["P0"], mz["P1"], mz["P2"])

    enu_to_ecef = None
    if tileset_json is not None and tileset_json.is_file():
        ts = json.loads(tileset_json.read_text(encoding="utf-8"))
        enu_to_ecef = ts.get("root", {}).get("transform")

    cameras: list[SemanticCamera] = []
    for idx, entry in enumerate(meta["cameras"]):
        name = entry["name"]
        img_path = images_dir / name
        if not img_path.is_file():
            img_path = images_dir / Path(name).name
        if not img_path.is_file():
            raise FileNotFoundError(f"Camera image not found: {images_dir / name}")

        dm = None
        sx = sy = 1.0
        if z_maps is not None and idx < len(z_maps):
            dm = np.asarray(z_maps[idx], dtype=np.float32)
            dh, dw = dm.shape
            sx = dw / float(w_full)
            sy = dh / float(h_full)

        cameras.append(
            SemanticCamera(
                index=idx,
                name=name,
                image_path=img_path,
                width=w_full,
                height=h_full,
                fx=fx_full,
                fy=fy_full,
                cx=cx_full,
                cy=cy_full,
                C_w=np.asarray(entry["C_w"], dtype=np.float64),
                R_w2c=np.asarray(entry["R_w2c"], dtype=np.float64),
                depth_map=dm,
                depth_scale_x=sx,
                depth_scale_y=sy,
            )
        )

    pts = load_points(points_path)
    gs_align = None
    if {"R_align", "t_align", "scale"}.issubset(meta.keys()):
        gs_align = {
            "R_align": meta["R_align"],
            "t_align": meta["t_align"],
            "scale": float(meta["scale"]),
        }

    return SceneData(
        scene_id=scene_id or cameras_json.parent.name,
        coordinate_frame={
            "type": "local_enu_z_up",
            "unit": "meter",
            "enu_to_ecef_column_major": enu_to_ecef,
            "local_origin_offset": [0.0, 0.0, 0.0],
        },
        cameras=cameras,
        points=pts,
        mesh_tris=mesh_tris,
        gs_align=gs_align,
    )


def load_uavtools_scene(
    work_dir: Path,
    *,
    points_path: Path | None = None,
    scene_id: str | None = None,
) -> SceneData:
    """Load UAVTools native reconstruction directory (dataset/sparse + dataset/images + scene.json)."""
    import pycolmap
    if str(_GAUSSIAN_DIR) not in sys.path:
        sys.path.insert(0, str(_GAUSSIAN_DIR))
    from mvs_geometry import _depth as read_colmap_depth

    dataset = work_dir / "dataset"
    sparse_dir = dataset / "sparse"
    images_dir = dataset / "images"
    if not sparse_dir.is_dir():
        raise FileNotFoundError(f"COLMAP sparse directory missing: {sparse_dir}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Undistorted images directory missing: {images_dir}")

    scene_json = work_dir / "scene.json"
    enu_to_ecef = None
    if scene_json.is_file():
        report = json.loads(scene_json.read_text(encoding="utf-8"))
        enu_to_ecef = (report.get("georeference") or {}).get("transform")

    if points_path is None:
        for candidate in (
            work_dir / "pcd/cloud_merged.pcd",
            work_dir / "mvs/scene_dense.ply",
            work_dir / "dense.ply",
            work_dir / "wide.npy",
            work_dir / "output/model.ply",
            work_dir / "model.ply",
        ):
            if candidate.is_file():
                points_path = candidate
                break
    if points_path is None or not points_path.is_file():
        raise FileNotFoundError(f"No point cloud found in {work_dir}; pass --points explicitly")

    model = pycolmap.Reconstruction(sparse_dir)
    cameras: list[SemanticCamera] = []
    for idx, im in enumerate(sorted(model.images.values(), key=lambda x: x.name)):
        if not im.has_pose:
            continue
        rel = PureWindowsPath(im.name).as_posix()
        img_path = images_dir / rel
        if not img_path.is_file():
            continue
        cam = im.camera
        dm = None
        sx = sy = 1.0
        depth_path = dataset / "stereo/depth_maps" / (rel + ".geometric.bin")
        if depth_path.is_file():
            dm_mmap, dw, dh = read_colmap_depth(depth_path, cam.width, cam.height)
            dm = np.asarray(dm_mmap, dtype=np.float32)
            sx = dw / float(cam.width)
            sy = dh / float(cam.height)
        cameras.append(
            SemanticCamera(
                index=len(cameras),
                name=rel,
                image_path=img_path,
                width=int(cam.width),
                height=int(cam.height),
                fx=float(cam.focal_length_x),
                fy=float(cam.focal_length_y),
                cx=float(cam.principal_point_x),
                cy=float(cam.principal_point_y),
                C_w=np.asarray(im.projection_center(), dtype=np.float64),
                R_w2c=np.asarray(im.cam_from_world().rotation.matrix(), dtype=np.float64),
                depth_map=dm,
                depth_scale_x=sx,
                depth_scale_y=sy,
            )
        )

    if not cameras:
        raise ValueError(f"No registered cameras with readable images in {work_dir}")

    return SceneData(
        scene_id=scene_id or work_dir.name,
        coordinate_frame={
            "type": "local_enu_z_up",
            "unit": "meter",
            "enu_to_ecef_column_major": enu_to_ecef,
            "local_origin_offset": [0.0, 0.0, 0.0],
        },
        cameras=cameras,
        points=load_points(points_path),
    )
