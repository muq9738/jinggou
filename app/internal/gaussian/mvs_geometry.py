"""Photo-only measurement surfels and surface-aligned Gaussian initialization.

All positions and distances remain in the frame of the undistorted COLMAP
reconstruction. Only a reconstruction already georeferenced in metres may be
used for metric measurements.
"""

import os
from pathlib import Path, PureWindowsPath
from typing import NamedTuple

import numpy as np
import pycolmap
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree


MAX_SURFACE = 1_500_000
BLOCK = 131072
MIN_SUPPORT = 3
MIN_ANGLE_COS = np.cos(np.deg2rad(1.5))
NORMAL_RATIO = 0.22


class View(NamedTuple):
    center: np.ndarray
    rotation: np.ndarray
    intrinsics: tuple
    depth: np.ndarray


def _depth(path, width, height):
    with path.open("rb") as f:
        fields = []
        for _ in range(3):
            field = bytearray()
            while True:
                byte = f.read(1)
                if byte == b"&":
                    break
                if not byte or not byte.isdigit() or len(field) >= 10:
                    raise ValueError(f"COLMAP depth dimensions or size mismatch: {path.name}")
                field.extend(byte)
            fields.append(int(field))
        dw, dh, dc = fields
        offset = f.tell()
        size = f.seek(0, 2)
    if (dc != 1 or dw < 1 or dh < 1 or dw > width or dh > height
            or abs(dw * height - dh * width) > max(width, height)
            or size != offset + dw * dh * 4):
        raise ValueError(f"COLMAP depth dimensions or size mismatch: {path.name}")
    return np.memmap(path, dtype="<f4", mode="r", offset=offset, shape=(dh, dw)), dw, dh


def _views(dataset):
    model = pycolmap.Reconstruction(dataset / "sparse")
    config = dataset / "stereo/fusion.cfg"
    active = None
    if config.is_file():
        active = {
            PureWindowsPath(line).as_posix()
            for line in config.read_text(encoding="utf-8-sig").splitlines()
            if line and not line.startswith("#")
        }
    views = []
    for im in sorted(model.images.values(), key=lambda x: x.name):
        if not im.has_pose:
            continue
        name = PureWindowsPath(im.name)
        if active is not None and name.as_posix() not in active:
            continue
        if name.anchor or ".." in name.parts or not name.name:
            raise ValueError("Expected a relative COLMAP image name")
        path = dataset / "stereo/depth_maps" / (name.as_posix() + ".geometric.bin")
        if not path.exists():
            continue
        camera = im.camera
        if camera.model_name not in ("PINHOLE", "SIMPLE_PINHOLE"):
            raise ValueError("Geometric maps require undistorted pinhole images")
        depth_map, dw, dh = _depth(path, camera.width, camera.height)
        sx, sy = dw / camera.width, dh / camera.height
        intrinsics = (camera.focal_length_x * sx, camera.focal_length_y * sy,
                      camera.principal_point_x * sx, camera.principal_point_y * sy)
        center = im.projection_center()
        rotation = im.cam_from_world().rotation.matrix()
        if not (np.isfinite(intrinsics).all() and min(intrinsics[:2]) > 0
                and np.isfinite(center).all() and np.isfinite(rotation).all()):
            raise ValueError(f"Invalid camera for {im.name}")
        views.append(View(center, rotation, intrinsics, depth_map))
    if len(views) < MIN_SUPPORT:
        raise ValueError("Need at least three registered depth maps")
    return sorted(views, key=lambda v: tuple(v.center))


def _observe(xyz, normals, view):
    """Return supported point indices, axial residuals, pixel footprints and conflicts."""
    center, rotation, (fx, fy, cx, cy), depth = view
    h, w = depth.shape
    p = (xyz - center) @ rotation.T
    front = np.flatnonzero(p[:, 2] > 0)
    q = p[front]
    u = fx * q[:, 0] / q[:, 2] + cx
    v = fy * q[:, 1] / q[:, 2] + cy
    inside = (u >= 0) & (v >= 0) & (u < w) & (v < h)
    ids = front[inside]
    # COLMAP pixel centres start at (0.5, 0.5). Never interpolate across a silhouette.
    x, y = u[inside].astype(np.intp), v[inside].astype(np.intp)
    z = p[ids, 2]
    seen = depth[y, x]
    known = np.isfinite(seen) & (seen > 0)
    f = np.sqrt(fx * fy)
    relative = np.clip(2.5 / f, .003, .01)
    residual = seen - z
    support = known & (np.abs(residual) <= relative * z)
    good = ids[support]
    ray = xyz[good] - center
    ray /= np.linalg.norm(ray, axis=1)[:, None]
    facing = np.abs(np.einsum("ij,ij->i", normals[good], ray)) > .1

    # A nearer observation occludes a point and gives no vote. A farther
    # observation contradicts a point in free space only when the whole
    # local cross also sees past it, to protect silhouettes and missing data.
    far = known & (residual > 2 * relative * z) & (x > 0) & (y > 0) & (x < w-1) & (y < h-1)
    x, y, limit = x[far], y[far], (1 + 2 * relative) * z[far]
    conflict = np.ones(len(x), dtype=bool)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        neighbour = depth[y+dy, x+dx]
        conflict &= np.isfinite(neighbour) & (neighbour > limit)
    return (good[facing], ray[facing], residual[support][facing],
            z[support][facing] / f, ids[far][conflict])


def _verify(xyz, normals, views, stats, *, consensus=False):
    """Accumulate only per-point statistics. No points-by-views matrix."""
    n = len(xyz)
    votes = np.zeros(n, dtype=np.int32)
    first = np.zeros((n, 3), dtype=np.float32)
    spread = np.zeros(n, dtype=bool)
    conflicts = np.zeros(n, dtype=np.int32)
    last_conflict = np.full(n, -1, dtype=np.int32)
    square = np.zeros(n)
    pitch = np.zeros(n)
    last = np.full(n, -1, dtype=np.int32)
    # Multiple images from one optical centre add only one geometric observation.
    for view_id, view in enumerate(views):
        idx, ray, error, px, bad = _observe(xyz, normals, view)
        if view_id and np.array_equal(view.center, views[view_id-1].center):
            fresh = last[idx] != center_id
            idx, ray, error, px = (a[fresh] for a in (idx, ray, error, px))
        else:
            center_id = view_id
        fresh_bad = bad[last_conflict[bad] != center_id]
        conflicts[fresh_bad] += 1
        last_conflict[fresh_bad] = center_id
        last[idx] = center_id
        new = votes[idx] == 0
        first[idx[new]] = ray[new]
        cosine = np.einsum("ij,ij->i", first[idx], ray)
        spread[idx] |= np.abs(cosine) < MIN_ANGLE_COS
        votes[idx] += 1
        square[idx] += error * error
        pitch[idx] += px
    seen = votes >= MIN_SUPPORT
    conflict = conflicts > 0
    if consensus:
        # At a skyline an outlier disparity can carve a hole through a
        # surface seen from many other camera centres. Require a clear
        # majority even after subtracting two binomial standard deviations
        # under a tie. This is a conservative vote margin, not a statistical
        # confidence estimate (neighbouring flight images are correlated).
        strong = (votes - conflicts) > 2 * np.sqrt(votes + conflicts)
        stats["consensusRecovered"] = stats.get("consensusRecovered", 0) + int(
            (seen & spread & conflict & strong).sum())
        conflict &= ~strong
    stats["insufficientViews"] += int((~seen).sum())
    stats["weakBaseline"] += int((seen & ~spread).sum())
    stats["freeSpaceConflicts"] += int((seen & spread & conflict).sum())
    ids = np.flatnonzero(seen & spread & ~conflict)
    return ids, votes[ids], np.sqrt(square[ids] / votes[ids]), pitch[ids] / votes[ids]


def _xyz(data, keys):
    return np.column_stack([data[k] for k in keys]).astype(np.float32, copy=False)


def _verified(vertices, views, stats, *, allow_empty=False, consensus=False):
    # Cap scratch space independently of the number of images or input vertices.
    accepted = []
    for start in range(0, len(vertices), BLOCK):
        part = vertices[start:start+BLOCK]
        xyz = _xyz(part, "xyz")
        normal = _xyz(part, ("nx", "ny", "nz"))
        size = np.linalg.norm(normal, axis=1)
        valid = np.flatnonzero(np.isfinite(xyz).all(1) & np.isfinite(size) & (size > 1.e-6))
        stats["invalidPoints"] += len(part) - len(valid)
        ids, support, rms, pitch = _verify(xyz[valid], normal[valid] / size[valid, None],
                                           views, stats, consensus=consensus)
        good = valid[ids]
        out = np.empty((len(good), 12), dtype="<f4")
        out[:, :3] = xyz[good]
        out[:, 3:6] = normal[good] / size[good, None]
        out[:, 6], out[:, 7], out[:, 8] = pitch, support, rms
        out[:, 9:] = _xyz(part[good], ("red", "green", "blue"))
        accepted.append(out)
    if not accepted or not any(len(block) for block in accepted):
        if allow_empty:
            return np.empty((0, 12), dtype="<f4")
        raise ValueError("No fused points with three-view support and sufficient triangulation angle")
    return np.concatenate(accepted)


def _spatial(rows, limit):
    """Select measured records across occupied octree cells, without averaging layers."""
    if len(rows) <= limit:
        return rows
    xyz = rows[:, :3]
    low = xyz.min(0).astype(float)
    span = float((xyz.max(0) - low).max())
    if not span:
        return rows[:1]
    # Morton order. Each 3-bit prefix level corresponds to one octree split.
    index = np.arange(128, dtype=np.uint64)
    spread = sum(((index >> i) & 1) << (3*i) for i in range(7))
    code = np.zeros(len(rows), dtype=np.uint64)
    for axis in range(3):
        cell = ((xyz[:, axis] - low[axis]) * ((2**21-1) / span)).astype(np.uint32)
        for shift in (0, 7, 14):
            code |= spread[(cell >> shift) & 127] << (3*shift + axis)
    order = np.argsort(code, kind="stable")
    ordered = code[order]
    diff = ordered[:-1] ^ ordered[1:]
    # Find the finest grid that fits. Keep one observation per parent,
    # then spread the remaining budget evenly over the newly occupied children.
    lo, hi = 0, 21
    while lo < hi:
        mid = (lo + hi) // 2
        if 1 + np.count_nonzero(diff >> (3*mid)) > limit:
            lo = mid + 1
        else:
            hi = mid
    parent = np.r_[True, (diff >> (3*lo)) != 0]
    selected = np.flatnonzero(parent)
    if lo and len(selected) < limit:
        more = np.flatnonzero(~parent[1:] & ((diff >> (3*(lo-1))) != 0)) + 1
        slots = limit - len(selected)
        choices = ((np.arange(slots) + .5) * (len(more) / slots)).astype(np.intp)
        selected = np.r_[selected, more[choices]]
    return rows[order[selected]]


def _spacing(data):
    """Robust local sample pitch. Isolated points fall back to their image footprint."""
    xyz, footprint = data[:, :3], data[:, 6]
    if len(data) < 2:
        return footprint.copy()
    tree = cKDTree(xyz)
    result = np.empty_like(footprint)
    workers = min(8, max(1, (os.cpu_count() or 1) // 2))
    for start in range(0, len(xyz), BLOCK):
        s = slice(start, start+BLOCK)
        d = tree.query(xyz[s], k=list(range(2, min(4, len(data))+1)), workers=workers)[0]
        local = np.median(d, axis=1)
        result[s] = np.where(local > 0, local, footprint[s])
    return result


def _splats(data):
    spacing = _spacing(data)
    typical = float(np.median(spacing))
    radius = .54 * np.clip(spacing, .25 * typical, 3 * typical)
    nx, ny, nz = data[:, 3:6].astype(float).T
    # Rotate +Z to the measured normal. atan2 remains stable near -Z.
    xy = np.hypot(nx, ny)
    half = .5 * np.arctan2(xy, nz)
    scale = np.sin(half) / np.where(xy > 0, xy, 1.)
    fields = "x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3"
    result = np.empty(len(data), dtype=[(k, "<f4") for k in fields.split()])
    for i, k in enumerate("xyz"):
        result[k] = data[:, i]
        result[f"f_dc_{i}"] = (data[:, 9+i] / 255. - .5) / .28209479
        result[f"scale_{i}"] = np.log(radius * (NORMAL_RATIO if i == 2 else 1.))
    result["opacity"] = -1.55
    result["rot_0"] = np.cos(half)
    result["rot_1"] = np.where(xy > 0, -ny * scale, np.sin(half))
    result["rot_2"] = nx * scale
    result["rot_3"] = 0
    return result, float(np.median(radius))


def build(work: Path, max_seeds: int, *, combine=None, consensus=False) -> dict:
    """Process COLMAP's fused PLY and geometric depth maps in their shared local frame."""
    if not isinstance(max_seeds, int) or max_seeds < 1:
        raise ValueError("Need a positive seed budget")
    dataset = Path(work) / "dataset"
    cloud = PlyData.read(Path(work) / "dense.ply", mmap="r")
    if "face" in cloud and cloud["face"].count:
        raise ValueError("Expected a fused point cloud")
    vertices = cloud["vertex"].data
    rgb = ("red", "green", "blue")
    if not set(("x", "y", "z", "nx", "ny", "nz", *rgb)).issubset(vertices.dtype.names):
        raise ValueError("Fused cloud requires positions, normals and RGB")
    if any(vertices.dtype[k] != np.dtype("u1") for k in rgb):
        raise ValueError("Expected uint8 colour channels")
    views = _views(dataset)
    stats = dict(inputPoints=len(vertices), views=len(views), invalidPoints=0,
                 insufficientViews=0, weakBaseline=0, freeSpaceConflicts=0)
    verified = _verified(vertices, views, stats, consensus=consensus)
    if combine is not None:
        verified = combine(work, verified, views, stats, consensus=consensus)
    stats["verified"] = len(verified)
    seeds = _spatial(verified, max_seeds)
    surface = _spatial(verified, MAX_SURFACE)
    gaussians, seed_radius = _splats(seeds)
    spacing = _spacing(surface)
    footprint = surface[:, 6]
    surface[:, 6] = np.clip(1.45 * spacing, .65 * footprint,
                            4 * footprint * np.sqrt(len(verified) / len(surface)))
    if (not np.isfinite(surface).all() or np.any(surface[:, 6] <= 0)
            or not np.isfinite(gaussians.view("<f4")).all()):
        raise ValueError("Non-finite MVS geometry")
    np.ascontiguousarray(surface[:, :9]).tofile(Path(work) / "surface.bin")
    PlyData([PlyElement.describe(gaussians, "vertex")], byte_order="<").write(dataset / "init.ply")
    stats.update(count=len(surface), seeds=len(gaussians), seedRadiusMedian=seed_radius,
                 supportMedian=float(np.median(surface[:, 7])),
                 radiusMedian=float(np.median(surface[:, 6])),
                 rmsMedian=float(np.median(surface[:, 8])),
                 rmsP95=float(np.percentile(surface[:, 8], 95)))
    return stats
