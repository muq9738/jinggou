"""Read per-view depth for the photo-only experiment from either depth source.

Two interchangeable backends feed one contract:

* ``openmvs`` - separately generated OpenMVS D2 files. Wire format:
  https://github.com/cdcseacave/openMVS/blob/develop/libs/IO/Interface.h
  (HeaderDepthDataRaw).
* ``geometric`` - COLMAP ``depth_maps/*.geometric.bin`` and
  ``normal_maps/*.geometric.bin`` written directly by any pluggable MVS tool
  (or replayed from an earlier run). No D2 decoding is involved and the maps
  are validated in place instead of being rewritten.

This module needs no OpenMVS bindings or executable. The input workspace uses
undistorted COLMAP pinhole cameras at map resolution.
"""

from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path, PureWindowsPath
import runpy
import struct
from typing import NamedTuple

import numpy as np
import pycolmap


_HEADER = struct.Struct("<2sBb4I3fH")
_DEPTH, _NORMAL, _CONFIDENCE, _VIEWS, _SPHERICAL = 1, 2, 4, 8, 32


class Camera(NamedTuple):
    name: str
    width: int
    height: int
    K: np.ndarray
    R: np.ndarray
    C: np.ndarray


class Observation(NamedTuple):
    camera: Camera
    image_id: int
    depth: np.ndarray
    normal: np.ndarray
    confidence: np.ndarray | None


def _model(work):
    sparse = work / "dataset/sparse"
    if (sparse / "0/cameras.bin").is_file():
        sparse /= "0"
    return pycolmap.Reconstruction(sparse)


def _cameras(work, model=None):
    dataset = work / "dataset"
    model = _model(work) if model is None else model
    cameras = {}
    for image in sorted(model.images.values(), key=lambda im: im.name):
        if not image.has_pose:
            continue
        path = PureWindowsPath(image.name)
        if (path.anchor or ".." in path.parts or not path.name
                or any(c in image.name for c in ":\n\r\0")):
            raise ValueError("Expected a relative photo name")
        name = path.as_posix()
        if name.casefold() in cameras or not (dataset / "images" / name).is_file():
            raise ValueError(f"Missing or ambiguous photo: {name}")
        cam = image.camera
        if cam.model_name not in ("PINHOLE", "SIMPLE_PINHOLE"):
            raise ValueError(f"An undistorted pinhole camera is required: {name}")
        K = cam.calibration_matrix()
        if min(K[0, 0], K[1, 1], cam.width, cam.height) <= 0 or not np.isfinite(K).all():
            raise ValueError(f"Invalid camera calibration: {name}")
        cameras[name.casefold()] = Camera(name, cam.width, cam.height, K,
                                           image.cam_from_world().rotation.matrix(),
                                           image.projection_center())
    return cameras


def _match(label, cameras):
    # A DMap can describe the input photo by an absolute Windows path or
    # relative to the external process. Never open this untrusted path.
    path = PureWindowsPath(label)
    if not path.name or any(c in label for c in "\n\r\0"):
        raise ValueError("Missing DMap image name")
    parts = [part.casefold() for part in path.parts]
    for i in range(len(parts)):
        if i and parts[i - 1] != "images":
            continue
        candidate = "/".join(parts[i:])
        if candidate in cameras:
            return cameras[candidate]
    raise ValueError(f"Unknown DMap photo: {path.name}")


def _normals(encoded):
    # Unfold octahedral coordinates, then normalize onto the unit sphere.
    sentinel = encoded == -32768
    if (sentinel[..., 0] != sentinel[..., 1]).any():
        raise ValueError("Damaged DMap normal")
    result = np.empty((*encoded.shape[:2], 3), dtype=np.float32)
    x, y, z = np.moveaxis(result, 2, 0)
    result[..., :2] = encoded
    result[..., :2] /= 32767
    z[:] = 1 - np.abs(x) - np.abs(y)
    fold = np.maximum(-z, 0)
    for axis in (x, y):
        axis -= np.copysign(fold, axis)
    result /= np.sqrt(x*x + y*y + z*z)[..., None]
    result[sentinel[..., 0]] = 0
    return result


def _read(path, cameras):
    with path.open("rb") as f:
        def read(n):
            data = f.read(n)
            if len(data) != n:
                raise ValueError(f"Truncated DMap header: {path.name}")
            return data

        kind, flags, exponent, iw, ih, w, h, lo, hi, scale, length = _HEADER.unpack(read(_HEADER.size))
        if kind != b"D2" or flags & _SPHERICAL or not (flags & _DEPTH and flags & _NORMAL):
            raise ValueError(f"Expected a pinhole D2 depth and normal map: {path.name}")
        if not (np.isfinite([lo, hi, scale]).all() and 0 <= lo <= hi and hi > 0
                and (scale > 0 or not flags & _CONFIDENCE)):
            raise ValueError(f"Invalid DMap bounds: {path.name}")
        cam = _match(read(length).decode("utf-8"), cameras)
        if (w, h) != (cam.width, cam.height) or (iw, ih) != (w, h):
            raise ValueError(f"Use full-resolution maps (--resolution-level 0): {cam.name}")
        count, = struct.unpack("<I", read(4))
        if not 1 <= count <= len(cameras):
            raise ValueError(f"Invalid DMap view count: {path.name}")
        ids = np.frombuffer(read(count * 4), dtype="<u4")
        if len(set(ids)) != count:
            raise ValueError(f"Repeated DMap view ID: {path.name}")
        pose = np.frombuffer(read(21 * 8), dtype="<f8")
        # D2 pixel centres lie at integer coordinates, COLMAP's at i+0.5.
        expected = cam.K.copy()
        expected[:2, 2] -= .5
        if (not np.allclose(pose[:9], expected.ravel(), atol=1.e-3, rtol=0)
                or not np.allclose(pose[9:18], cam.R.ravel(), atol=2.e-5, rtol=0)
                or not np.allclose(pose[18:], cam.C, atol=1.e-4, rtol=0)):
            raise ValueError(f"DMap calibration or pose mismatch: {cam.name}")
        pixels = w * h
        stride = 6 + int(bool(flags & _CONFIDENCE)) + (4 if flags & _VIEWS else 0)
        if path.stat().st_size != f.tell() + pixels * stride:
            raise ValueError(f"Wrong DMap payload size: {path.name}")
        with np.errstate(over="ignore", invalid="ignore"):
            depth = np.fromfile(f, "<f2", pixels).astype(np.float32).reshape(h, w)
            np.ldexp(depth, exponent, out=depth)
        if (not np.isfinite(depth).all() or (depth < 0).any() or (depth > hi).any()
                or ((depth > 0) & (depth < lo)).any()):
            raise ValueError(f"Invalid axial depth: {path.name}")
        normal = _normals(np.fromfile(f, "<i2", pixels * 2).reshape(h, w, 2))
        # Only confidence > 0 is needed; the positive per-map scale cancels.
        confidence = np.fromfile(f, "u1", pixels).reshape(h, w) if flags & _CONFIDENCE else None
        return Observation(cam, int(ids[0]), depth, normal, confidence)


def _maps(work, cameras):
    files = sorted(work.glob("*.dmap"))
    if not files:
        yield from _geometric(work, cameras)
        return
    seen, ids = set(), set()
    for file in files:
        view = _read(file, cameras)
        if view.camera.name in seen or view.image_id in ids:
            raise ValueError(f"Duplicate DMap for {view.camera.name} or reference ID {view.image_id}")
        seen.add(view.camera.name)
        ids.add(view.image_id)
        yield view
    if len(seen) < 3:
        raise ValueError("Need at least three registered DMaps")


def _ids(model):
    return {PureWindowsPath(image.name).as_posix().casefold(): image.image_id
            for image in model.images.values() if image.has_pose}


def _geometric_read(path, cam, channels, label):
    """Validate one COLMAP geometric map and return its planar float32 channels."""
    header = f"{cam.width}&{cam.height}&{channels}&".encode("ascii")
    values = cam.width * cam.height * channels
    with path.open("rb") as f:
        if f.read(len(header)) != header:
            raise ValueError(f"Expected a {cam.width}x{cam.height}x{channels} {label} map: {path.name}")
        if f.seek(0, 2) != len(header) + values * 4:
            raise ValueError(f"Wrong {label} map payload size: {path.name}")
        f.seek(len(header))
        data = np.fromfile(f, "<f4", values)
    if len(data) != values:
        raise ValueError(f"Truncated {label} map: {path.name}")
    return data.reshape(channels, cam.height, cam.width)


def _geometric(work, cameras):
    """Validate backends that already wrote COLMAP depth and normal maps."""
    stereo = work / "dataset/stereo"
    ids = _ids(_model(work))
    found = []
    for cam in cameras.values():
        depth_path = stereo / "depth_maps" / (cam.name + ".geometric.bin")
        normal_path = stereo / "normal_maps" / (cam.name + ".geometric.bin")
        if not depth_path.exists() and not normal_path.exists():
            continue
        if not (depth_path.is_file() and normal_path.is_file()):
            raise ValueError(f"Depth and normal maps must be written together: {cam.name}")
        depth = _geometric_read(depth_path, cam, 1, "depth")[0]
        if not np.isfinite(depth).all() or (depth < 0).any():
            raise ValueError(f"Invalid axial depth: {depth_path.name}")
        normal = _geometric_read(normal_path, cam, 3, "normal").transpose(1, 2, 0)
        if not np.isfinite(normal).all():
            raise ValueError(f"Invalid camera-space normal: {normal_path.name}")
        size = np.linalg.norm(normal, axis=2)
        if np.any((size >= 1.e-6) & (np.abs(size - 1) > 1.e-2)):
            raise ValueError(f"Camera-space normals must be unit length or zero: {normal_path.name}")
        confidence = None
        extra = stereo / "confidence_maps" / (cam.name + ".geometric.bin")
        if extra.exists():
            confidence = _geometric_read(extra, cam, 1, "confidence")[0]
            if (not np.isfinite(confidence).all() or (confidence < 0).any()
                    or (confidence > 1).any()):
                raise ValueError(f"Confidence must lie within [0, 1]: {extra.name}")
        found.append(Observation(cam, ids[cam.name.casefold()], depth, normal, confidence))
    if len(found) < 3:
        raise ValueError("Need at least three registered geometric maps")
    return found


def backend(work: Path) -> str:
    """Report the depth source of a workspace: native DMaps or geometric maps."""
    work = Path(work)
    if any(work.glob("*.dmap")):
        return "openmvs"
    folder = work / "dataset/stereo/depth_maps"
    if folder.is_dir() and any(folder.rglob("*.geometric.bin")):
        return "geometric"
    raise ValueError("找不到 OpenMVS DMap 或 COLMAP 几何深度图")


def convert(work: Path) -> int:
    """Write or validate COLMAP depth and camera-space normal channels.

    Native OpenMVS DMaps are converted once into a clean workspace. Maps that a
    pluggable backend already wrote in COLMAP form are validated in place, so
    fusion, targets and the measurement surface serve either depth source.
    """
    work = Path(work)
    cameras = _cameras(work)
    stereo = work / "dataset/stereo"
    if not stereo.resolve().is_relative_to(work.resolve()):
        raise ValueError("Expected stereo output within the workspace")
    if not sorted(work.glob("*.dmap")):
        return len(_geometric(work, cameras))
    for folder in ("depth_maps", "normal_maps"):
        if any((stereo / folder).rglob("*.geometric.bin")):
            raise FileExistsError("Use a clean geometric-map workspace")
    count = 0
    with ExitStack() as rollback:
        for view in _maps(work, cameras):
            for folder, data, channels in (("depth_maps", view.depth, 1), ("normal_maps", view.normal, 3)):
                target = stereo / folder / (view.camera.name + ".geometric.bin")
                if not target.resolve().is_relative_to(stereo.resolve()):
                    raise ValueError("Invalid map output path")
                target.parent.mkdir(parents=True, exist_ok=True)
                h, w = data.shape[:2]
                with target.open("xb") as f:
                    rollback.callback(target.unlink)
                    f.write(f"{w}&{h}&{channels}&".encode("ascii"))
                    # Planar channels, each a row-major image.
                    planar = data.reshape(h, w, channels).transpose(2, 0, 1)
                    np.ascontiguousarray(planar, dtype="<f4").tofile(f)
            count += 1
        rollback.pop_all()
    return count


def _projection(cam):
    # The Brush auxiliary renderer uses one focal length for both axes and
    # integer pixel centres. Rescale each axis independently to preserve rays.
    fx, fy = cam.K[0, 0], cam.K[1, 1]
    f = float(min(fx, fy, 448 * fx / cam.width, 448 * fy / cam.height))
    sx, sy = f / fx, f / fy
    return dict(name=cam.name, width=round(cam.width * sx), height=round(cam.height * sy),
                f=f, cx=float(cam.K[0, 2] * sx - .5), cy=float(cam.K[1, 2] * sy - .5),
                center=cam.C.tolist(), rotation=cam.R.tolist(), step=1)


def _front(xyz, cam, view):
    h, w = view["height"], view["width"]
    front = np.full((h, w), np.inf, dtype=np.float32)
    C, Rt = cam.C.astype(np.float32), cam.R.T.astype(np.float32)
    for start in range(0, len(xyz), 120000):
        points = (xyz[start:start+120000] - C) @ Rt
        x, y, z = points[points[:, 2] > 1.e-5].T
        u = x * view["f"] / z + view["cx"] + .5
        v = y * view["f"] / z + view["cy"] + .5
        inside = (u >= 0) & (v >= 0) & (u < w) & (v < h)
        np.minimum.at(front, (v[inside].astype(int), u[inside].astype(int)), z[inside])
    return front


def _sample(observation, view):
    """Intersect each training ray with the nearest observed tangent plane."""
    cam = observation.camera

    def axis(i, size, principal, limit):
        ray = (np.arange(size) - principal) / view["f"]
        focal, center = cam.K[i, i], cam.K[i, 2] - .5
        pixel = np.rint(ray * focal + center).astype(int)
        return ray, (pixel - center) / focal, pixel.clip(0, limit-1), (pixel >= 0) & (pixel < limit)

    x, ox, col, inside_x = axis(0, view["width"], view["cx"], cam.width)
    y, oy, row, inside_y = axis(1, view["height"], view["cy"], cam.height)
    ij = np.ix_(row, col)
    nx, ny, nz = observation.normal[ij].transpose(2, 0, 1)
    denom = x * nx + y[:, None] * ny + nz
    numer = ox * nx + oy[:, None] * ny + nz
    valid = inside_y[:, None] & inside_x & (np.abs(denom) > .15)
    if observation.confidence is not None:
        valid &= observation.confidence[ij] > 0
    return np.divide(observation.depth[ij] * numer, denom, where=valid, out=np.zeros_like(denom))


def _target(xyz, observation, centers):
    cam = observation.camera
    view = _projection(cam)
    if min(view["width"], view["height"]) < 3:
        return None
    depth = _sample(observation, view)
    front = _front(xyz, cam, view)
    keep = (depth > 0) & (np.abs(depth - front) <= .015 * depth)
    # Reject silhouettes, isolated estimates and points behind the visible surface.
    adjacent = np.zeros(depth.shape, dtype=np.uint8)
    for axis in (0, 1):
        for step in (-1, 1):
            adjacent += np.abs(np.roll(depth, step, axis=axis) - depth) < .02 * depth
    keep &= adjacent >= 3
    keep[[0, -1], :] = False
    keep[:, [0, -1]] = False
    count = int(keep.sum())
    if count < 128:
        return None
    distances = np.linalg.norm(centers - cam.C, axis=1)
    neighbours = np.sort(distances[distances > 1.e-6])[:4]
    if not len(neighbours):
        raise ValueError("No independent camera baseline")
    b, z0 = float(np.median(neighbours)), float(np.median(depth[keep]))
    # Brush decodes q = fb / (fb + d0 Z). The baseline scales d0; the
    # supervision comes from photo MVS, never a measured disparity pair.
    q = np.zeros(depth.shape, dtype="<f4")
    q[keep] = z0 / (z0 + depth[keep])
    if not np.all((q[keep] > 0) & (q[keep] < 1)):
        raise ValueError("Invalid Brush axial depth target")
    view.update(count=count, baseline=b, d0=view["f"] * b / z0)
    return view, q


def targets(work: Path) -> int:
    """Write all usable Brush photo targets after fusion, keeping the depth maps.

    Both depth sources are read through ``_maps``, so a backend that writes
    COLMAP geometric maps needs no OpenMVS DMap and no D2 decoder at all.
    """
    work = Path(work)
    source = work / "surface.bin"
    pipeline = Path(__file__).resolve().parents[2] / "internal/gaussian/mvs_pipeline.py"
    runpy.run_path(str(pipeline))["validate_surface"](source, source.stat().st_size // 36)
    xyz = np.memmap(source, mode="r", dtype="<f4").reshape(-1, 9)[:, :3]
    cameras = _cameras(work)
    indices = {c.name: i for i, c in enumerate(cameras.values())}
    centers = np.array([c.C for c in cameras.values()])
    folder = work / "targets"
    views = []
    with ExitStack() as rollback:
        folder.mkdir()
        rollback.callback(folder.rmdir)
        for observation in _maps(work, cameras):
            result = _target(xyz, observation, centers)
            if result is None:
                continue
            view, q = result
            i = indices[view["name"]]
            view.update(file=f"view-{i:04}.bin", index=i)
            target = folder / view["file"]
            with target.open("xb") as f:
                rollback.callback(target.unlink)
                q.tofile(f)
            views.append(view)
        if len(views) < 3:
            raise ValueError("Need at least three usable depth targets")
        manifest = folder / "targets.json"
        with manifest.open("x", encoding="utf-8") as f:
            rollback.callback(manifest.unlink)
            json.dump(sorted(views, key=lambda v: v["index"]), f, allow_nan=False, ensure_ascii=False, indent=2)
        rollback.pop_all()
    return len(views)
