"""3D Gaussian Splatting semantic backprojection via orbit_visibility.cpp alpha-transmission."""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .cameras import SemanticCamera
from .taxonomy import NUM_CLASSES


def _lib_ext() -> str:
    if sys.platform == "darwin":
        return ".dylib"
    if os.name == "nt":
        return ".dll"
    return ".so"


def load_or_build_orbit_library(cache_dir: Path | None = None) -> ctypes.CDLL | None:
    """Locate JINGGOU_ORBIT_LIBRARY or compile orbit_visibility.cpp with observe_semantic."""
    ext = _lib_ext()
    candidates: list[Path] = []
    env_lib = os.environ.get("JINGGOU_ORBIT_LIBRARY", "").strip()
    if env_lib:
        candidates.append(Path(env_lib))
    if cache_dir is not None:
        candidates.append(cache_dir / f"orbit_visibility_semantic{ext}")
    src = Path(__file__).resolve().parent.parent.parent / "scripts/gaussian/orbit_visibility.cpp"
    for p in candidates:
        if p.is_file():
            try:
                lib = ctypes.CDLL(str(p))
                if hasattr(lib, "observe_semantic"):
                    return lib
            except OSError:
                pass
    if src.is_file() and sys.platform == "darwin":
        out_lib = (cache_dir or src.parent) / f"orbit_visibility_semantic{ext}"
        out_lib.parent.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.run(
                ["clang++", "-std=c++17", "-O3", "-dynamiclib", str(src), "-o", str(out_lib)],
                check=True,
                capture_output=True,
            )
            lib = ctypes.CDLL(str(out_lib))
            if hasattr(lib, "observe_semantic"):
                return lib
        except (OSError, subprocess.CalledProcessError):
            return None
    return None


def backproject_gaussians_ply(
    gs_ply: Path,
    cameras: list[SemanticCamera],
    load_2d_fn: Callable[[SemanticCamera], tuple[np.ndarray, np.ndarray]],
    *,
    gs_align: dict | None = None,
    eval_width: int = 1014,
    cache_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign semantic labels (uint8), confidence (float32), and visibility mass to a 3DGS PLY.

    Preserves exact Gaussian splat count and vertex ordering in gs_ply.
    """
    v = PlyData.read(gs_ply, mmap="r")["vertex"].data
    names = list(v.dtype.names or ())
    count = len(v)
    req = ["x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    if not set(req).issubset(names):
        raise ValueError(f"3DGS PLY missing required properties: {set(req) - set(names)}")

    # Build dense float32 buffer in local ENU frame (applying R_align/scale/t_align if Brush frame differs)
    buf = np.empty((count, 11), dtype=np.float32)
    pos = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float32)
    rot_q = np.column_stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]]).astype(np.float32)
    scales = np.column_stack([v["scale_0"], v["scale_1"], v["scale_2"]]).astype(np.float32)

    if gs_align is not None:
        r_al = np.asarray(gs_align["R_align"], dtype=np.float32)
        t_al = np.asarray(gs_align["t_align"], dtype=np.float32)
        sc = float(gs_align["scale"])
        pos = pos @ r_al.T * sc + t_al
        scales = scales + np.log(sc, dtype=np.float32)
        # Rotate splat quaternions: R_world = R_align @ R_splat
        r_mat = Rotation.from_quat(rot_q[:, [1, 2, 3, 0]]).as_matrix().astype(np.float32)
        q_xyzw = Rotation.from_matrix(r_al @ r_mat).as_quat().astype(np.float32)
        rot_q = q_xyzw[:, [3, 0, 1, 2]]

    buf[:, 0:3] = pos
    buf[:, 3] = np.asarray(v["opacity"], dtype=np.float32)
    buf[:, 4:7] = scales
    buf[:, 7:11] = rot_q
    buf = np.ascontiguousarray(buf, dtype=np.float32)

    lib = load_or_build_orbit_library(cache_dir=cache_dir)
    if lib is None:
        raise RuntimeError("orbit_visibility C++ library with observe_semantic could not be loaded/built")

    fn = lib.observe_semantic
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_float),   # data
        ctypes.c_int,                     # count
        ctypes.c_int,                     # stride
        ctypes.POINTER(ctypes.c_int),     # ix
        ctypes.POINTER(ctypes.c_double),  # cam (16 doubles)
        ctypes.c_int,                     # width
        ctypes.c_int,                     # height
        ctypes.POINTER(ctypes.c_float),   # transmission
        ctypes.POINTER(ctypes.c_uint8),   # pixel_class
        ctypes.POINTER(ctypes.c_float),   # pixel_conf
        ctypes.c_int,                     # num_classes
        ctypes.POINTER(ctypes.c_float),   # class_scores
        ctypes.POINTER(ctypes.c_float),   # splat_mass
    ]
    fn.restype = ctypes.c_int

    ix = np.arange(11, dtype=np.int32)
    class_scores = np.zeros((count, NUM_CLASSES), dtype=np.float32)
    splat_mass = np.zeros(count, dtype=np.float32)

    for cam in cameras:
        cls_full, conf_full = load_2d_fn(cam)
        w = min(cam.width, eval_width)
        h = max(1, int(round(cam.height * w / float(cam.width))))
        sx, sy = w / float(cam.width), h / float(cam.height)
        cls_s = np.ascontiguousarray(cv2.resize(cls_full, (w, h), interpolation=cv2.INTER_NEAREST), dtype=np.uint8)
        conf_s = np.ascontiguousarray(cv2.resize(conf_full, (w, h), interpolation=cv2.INTER_LINEAR), dtype=np.float32)
        trans = np.ones((h, w), dtype=np.float32)
        cam_vec = np.array(
            [
                *cam.R_w2c.reshape(-1),
                *cam.C_w.reshape(-1),
                cam.fx * sx,
                cam.fy * sy,
                cam.cx * sx,
                cam.cy * sy,
            ],
            dtype=np.float64,
        )
        rc = fn(
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int(count),
            ctypes.c_int(11),
            ix.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            cam_vec.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int(w),
            ctypes.c_int(h),
            trans.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cls_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            conf_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int(NUM_CLASSES),
            class_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            splat_mass.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc < 0:
            raise RuntimeError(f"observe_semantic failed on camera {cam.name} with code {rc}")

    total = class_scores[:, 1:12].sum(axis=1)
    best_cid = (class_scores[:, 1:12].argmax(axis=1) + 1).astype(np.uint8)
    best_w = class_scores[np.arange(count), best_cid]
    conf = np.divide(best_w, np.maximum(total, 1e-6), out=np.zeros(count, dtype=np.float32), where=total > 0)
    ok = (splat_mass > 0.05) & (total > 0.02) & (conf >= 0.35)
    labels = np.where(ok, best_cid, 0).astype(np.uint8)
    return labels, np.where(ok, conf, 0.0).astype(np.float32), splat_mass


def assign_splat_instances(
    gs_ply: Path,
    gs_labels: np.ndarray,
    points_pos: np.ndarray,
    points_labels: np.ndarray,
    points_instances: np.ndarray,
    *,
    gs_align: dict | None = None,
    max_dist_m: float = 1.25,
) -> np.ndarray:
    """Propagate 3D instance IDs to 3DGS splats while preserving exact splat count and order."""
    v = PlyData.read(gs_ply, mmap="r")["vertex"].data
    count = len(v)
    out = np.zeros(count, dtype=np.int32)
    if count == 0 or len(points_pos) == 0 or not np.any(points_instances > 0):
        return out

    gs_pos = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float32)
    if gs_align is not None:
        r_al = np.asarray(gs_align["R_align"], dtype=np.float32)
        t_al = np.asarray(gs_align["t_align"], dtype=np.float32)
        sc = float(gs_align["scale"])
        gs_pos = gs_pos @ r_al.T * sc + t_al

    for cid in (3, 5, 6, 7, 8, 10, 11):
        gs_idx = np.flatnonzero(gs_labels == cid)
        if len(gs_idx) == 0:
            continue
        pt_mask = (points_labels == cid) & (points_instances > 0)
        if not np.any(pt_mask) and cid in (5, 6, 7):
            pt_mask = np.isin(points_labels, [5, 6, 7]) & (points_instances > 0)
        if not np.any(pt_mask):
            continue
        pt_sub_pos = points_pos[pt_mask]
        pt_sub_inst = points_instances[pt_mask]
        if len(pt_sub_pos) > 1_500_000:
            step = max(1, len(pt_sub_pos) // 1_500_000)
            pt_sub_pos = pt_sub_pos[::step]
            pt_sub_inst = pt_sub_inst[::step]
        tree = cKDTree(pt_sub_pos)
        dists, nn = tree.query(gs_pos[gs_idx], k=1, workers=2)
        ok = dists <= max_dist_m
        out[gs_idx[ok]] = pt_sub_inst[nn[ok]]

    return out
