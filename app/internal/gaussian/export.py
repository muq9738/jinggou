"""Clean Brush Gaussians in the SfM frame and export for the bundled Cesium viewer."""

import gzip
import io
import json
import runpy
import struct
import sys
from pathlib import Path

import numpy as np
import pycolmap
from PIL import Image
from plyfile import PlyData, PlyElement
from scipy.ndimage import (
    binary_closing,
    binary_fill_holes,
    gaussian_filter,
    label,
    map_coordinates,
    minimum_filter,
)
from scipy.spatial import cKDTree
from scipy.special import expit

GAUSSIAN = "KHR_gaussian_splatting"
SPZ = "KHR_gaussian_splatting_compression_spz_2"
EXTENSIONS = [GAUSSIAN, SPZ]


def columns(vertices, prefix, count):
    return np.column_stack([vertices[f"{prefix}_{i}"] for i in range(count)])


def positions(vertices):
    return np.column_stack([vertices[name] for name in ("x", "y", "z")])


def views_covering(points, model):
    """Count up to two observations per candidate, with a small edge allowance."""
    count = np.zeros(len(points), dtype=np.uint8)
    for image in model.images.values():
        if not image.has_pose:
            continue
        pending = np.flatnonzero(count < 2)
        if not len(pending):
            break
        camera = image.camera
        pose = image.cam_from_world()
        xyz = points[pending] @ pose.rotation.matrix().T + pose.translation
        z = xyz[:, 2]
        u = xyz[:, 0] * camera.focal_length_x + camera.principal_point_x * z
        v = xyz[:, 1] * camera.focal_length_y + camera.principal_point_y * z
        visible = (z > 0) & (u >= 0) & (u <= camera.width * z) & (v >= 0) & (v <= camera.height * z)
        count[pending[visible]] += 1
    return count


def project(points, projection):
    pixels = points @ projection[:, :3].T + projection[:, 3]
    return pixels[:, :2] / np.maximum(pixels[:, 2:], 1e-6), pixels[:, 2]


def visible_ground(image, projection, grid, elevated, step):
    """Reject views where the sampled terrain would project onto a roof or wall."""
    cam = image.camera
    uv, depth = project(grid, projection)
    x, y = uv.T
    border = np.minimum(np.minimum(x, cam.width - x), np.minimum(y, cam.height - y))
    weight = np.clip((border - 10) / (cam.width * 0.05), 0, 1)
    unit = max(cam.width, cam.height) / 160
    buffer = np.full((int(cam.height / unit) + 2, int(cam.width / unit) + 2), np.inf, "f")
    screen, z = project(elevated, projection)
    a, b = np.floor(screen.T / unit).astype(int)
    inside = (a >= 0) & (a < buffer.shape[1]) & (b >= 0) & (b < buffer.shape[0]) & (z > 0)
    np.minimum.at(buffer, (b[inside], a[inside]), z[inside])
    buffer = minimum_filter(buffer, 5)
    u = np.clip((x / unit).astype(int), 0, buffer.shape[1] - 1)
    v = np.clip((y / unit).astype(int), 0, buffer.shape[0] - 1)
    weight[(depth <= 0) | (depth > buffer[v, u] + step)] = 0
    direction = image.projection_center() - grid
    return weight * np.maximum(direction[:, 2], 0) / np.maximum((direction**2).sum(1), 1e-8)


def sample_ground(folder, sources, indices, points, tracks, colors):
    """Blend the best observed views, estimating gain from common SfM tracks."""
    rgb = np.zeros((len(points), 3), "f")
    total = np.zeros(len(points), "f")
    for image, projection, ids, confidence in sources:
        w = confidence.ravel()[indices]
        select = np.flatnonzero(w > 0.001)
        if not len(select):
            continue
        with Image.open(folder / image.name) as photo:
            pixels = np.asarray(photo.convert("RGB"))
        xy, _ = project(tracks[ids], projection)
        x, y = xy.astype(int).T
        good = (x >= 0) & (x < pixels.shape[1]) & (y >= 0) & (y < pixels.shape[0])
        gain = 1.0
        if good.sum() >= 30 and np.any(colors[ids[good]]):
            observed = pixels[y[good], x[good]].mean(1)
            target = colors[ids[good]].mean(1)
            gain = np.clip(np.median((target + 12) / (observed + 12)), 0.72, 1.32)
        uv, _ = project(points[select], projection)
        coords = (uv[:, ::-1] - 0.5).T
        weight = w[select]
        for channel in range(3):
            sample = map_coordinates(pixels[:, :, channel], coords, order=1, mode="nearest")
            rgb[select, channel] += sample * weight * gain
        total[select] += weight
    return np.clip(rgb / np.maximum(total[:, None], 1e-6), 0, 255), total > 0.01


def terrain(model, folder, budget):
    """Fit a height field only on predominantly downward, well-supported aerial surveys."""
    images = [im for im in model.images.values() if im.has_pose]
    if (
        not budget
        or not folder.is_dir()
        or len(images) < 8
        or np.median([im.viewing_direction()[2] for im in images]) > -0.5
    ):
        return None
    reliable = [p for p in model.points3D.values() if p.track.length() >= 3 and p.error <= 2]
    if len(reliable) < 500:
        return None
    xyz = np.array([p.xyz for p in reliable])
    low, high = np.percentile(xyz, [1, 99], axis=0)
    length = max(high[:2] - low[:2])
    if length <= 0 or min(high[:2] - low[:2]) < length * 0.22:
        return None
    center = np.median(xyz[:, 2])
    ground = np.abs(xyz[:, 2] - center) < length / 30
    if ground.mean() < 0.58 or (xyz[:, 2] > center + length / 30).sum() < 40:
        return None
    colors = np.array([p.color for p in reliable])
    observations = {im.image_id: [] for im in images}
    for j in np.flatnonzero(ground):
        for track in reliable[j].track.elements:
            if track.image_id in observations:
                observations[track.image_id].append(j)
    points, elevated = xyz[ground], xyz[xyz[:, 2] > center + length / 30]
    step = length / 192
    origin = low[:2] - length * 0.10
    shape = np.ceil((high[:2] - low[:2] + 0.2 * length) / step).astype(int)[::-1]
    grid = np.indices(shape)[::-1].reshape(2, -1).T * step + origin
    distances, nearest = cKDTree(points[:, :2]).query(grid, k=8, workers=2)
    height = np.median(points[nearest, 2], axis=1).reshape(shape)
    height = gaussian_filter(height, 0.85)
    grid = np.column_stack((grid, height.ravel()))
    supported = distances[:, 3] < step * 5.6
    # Keep only the top three views per cell to bound memory on longer flights.
    scores = np.zeros((3, len(grid)), "f")
    views = np.full((3, len(grid)), -1, np.int32)
    cameras = {}
    for i, image in enumerate(images):
        ids = np.asarray(observations[image.image_id], dtype=int)
        if len(ids) < 8:
            continue
        proj = image.camera.calibration_matrix() @ image.cam_from_world().matrix()
        cameras[i] = (image, proj, ids)
        seen = np.zeros(shape, "f")
        xy = np.rint((xyz[ids, :2] - origin) / step).astype(int)
        x, y = xy[(xy >= 0).all(1) & (xy < shape[::-1]).all(1)].T
        seen[y, x] = 1
        score = np.minimum(1, gaussian_filter(seen, 4.5).ravel() * 45)
        score *= visible_ground(image, proj, grid, elevated, step)
        candidate = np.full(len(grid), i, np.int32)
        for previous, source in zip(scores, views):
            better = score > previous
            previous[better], score[better] = score[better], previous[better]
            source[better], candidate[better] = candidate[better], source[better]
    valid = ((scores[1] > 0) & supported).reshape(shape)
    if valid.sum() < valid.size * 0.12:
        return None
    valid = binary_fill_holes(binary_closing(valid, iterations=5))
    regions, count = label(valid)
    if not count:
        return None
    footprint = regions == np.bincount(regions.ravel())[1:].argmax() + 1
    if footprint.sum() < 0.8 * valid.sum():
        return None
    # Neighbouring samples share source weights to avoid visible exposure seams.
    scores /= np.maximum(scores[:1], 1e-8)
    scores **= 7
    scores /= np.maximum(scores.sum(0), 1.0e-8)

    def patches():
        for i, camera in cameras.items():
            where = views == i
            if where.any():
                importance = np.where(where, scores, 0).sum(0).reshape(shape)
                yield (*camera, gaussian_filter(importance, 1.1))

    spacing = step * np.sqrt(footprint.sum() / budget)
    resolution = np.ceil((shape - 1) * step / spacing).astype(int)
    coords = np.indices(resolution, dtype="f").reshape(2, -1) * (spacing / step)
    mask = map_coordinates(gaussian_filter(footprint.astype("f"), 1.55), coords, order=1) > 0.5
    coords = coords[:, mask]
    flat = np.ravel_multi_index(np.rint(coords).astype(int), shape)
    xy = coords[::-1].T * step + origin
    z = map_coordinates(height, coords, order=1)
    sampled = np.column_stack((xy, z)).astype("f")
    rgb, visible = sample_ground(folder, patches(), flat, sampled, xyz, colors)
    if visible.sum() < 0.65 * budget:
        return None
    # Keep the interpolated layer just below the measured relief so that it
    # fills gaps without obscuring well-trained texture and low vegetation.
    sampled[:, 2] -= step * 0.75
    return sampled[visible], rgb[visible], spacing, (origin, step, height, footprint, elevated)


def keep_structures(xyz, major, support):
    """Preserve roofs and vertical detail, including their contact with the ground."""
    origin, step, z, footprint, elevated = support
    coords = ((xyz[:, :2] - origin) / step).T[::-1]
    height = map_coordinates(z, coords, order=1, mode="nearest")
    interior = map_coordinates(gaussian_filter(footprint.astype("f"), 2), coords, order=1)
    above = xyz[:, 2] - height
    near = cKDTree(elevated[:, :2]).query(xyz[:, :2], workers=2, distance_upper_bound=step * 4.5)[0]
    building = np.isfinite(near) & (above > -step * 1.6) & (interior > 0.88)
    building &= (interior > 0.99) | (major < np.log(step * 0.7))
    ground = (np.abs(above) < step * 3.2) & (major < np.log(step * 1.3)) & (interior > 0.95)
    keep = ground | building
    # Occluded ground need not have coverage beneath a wall. Preserve small
    # splats there only if three nearby 3D tracks confirm that structure.
    edge = np.flatnonzero(~keep & (major < np.log(step * 0.86)))
    distances = cKDTree(elevated).query(xyz[edge], k=[3], workers=2, distance_upper_bound=step * 3.4)[0]
    keep[edge] = np.isfinite(distances[:, 0])
    return keep


def merge_surface(vertices, layer):
    points, colors, spacing, _ = layer
    merged = np.zeros(len(vertices) + len(points), dtype=vertices.dtype)
    merged[: len(vertices)] = vertices
    ground = merged[len(vertices) :]
    for j, axis in enumerate("xyz"):
        ground[axis] = points[:, j]
        ground[f"f_dc_{j}"] = (colors[:, j] / 255 - 0.5) / 0.28209479177387814
        ground[f"scale_{j}"] = np.log(spacing * (0.645 if j < 2 else 0.28))
    ground["opacity"] = 3.5
    ground["rot_0"] = 1
    return merged


def clean(vertices, model, layer=None, support=None):
    sparse = np.array([p.xyz for p in model.points3D.values() if p.track.length() >= 3 and p.error < 3])
    if len(sparse) < 10:
        sparse = np.array([p.xyz for p in model.points3D.values()])
    if len(sparse) < 3:
        raise ValueError("空三稀疏点不足")
    low, high = np.percentile(sparse, [1, 99], axis=0)
    extent = float(np.max(high - low))
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("空三范围无效")
    xyz = positions(vertices)
    alpha = expit(vertices["opacity"])
    logs = np.sort(columns(vertices, "scale", 3), axis=1)
    valid = np.ones(len(vertices), dtype=bool)
    removed = {}

    def reject(reason, mask):
        removed[reason] = int(np.count_nonzero(mask & valid))
        valid[mask] = False

    for field in vertices.dtype.names:
        valid &= np.isfinite(vertices[field])
    valid &= np.linalg.norm(columns(vertices, "rot", 4), axis=1) > 1e-6
    removed["invalid"] = int((~valid).sum())
    reject("lowOpacity", alpha < 0.018)
    reject("largeScale", logs[:, 2] > np.log(extent * 0.035))
    # A thin disc is a useful surface. Only a dominant major axis indicates a spike.
    reject(
        "extremeAspect", (logs[:, 2] - logs[:, 1] > np.log(65)) & (logs[:, 2] > np.log(extent * 0.002))
    )
    # Sparse quantiles describe scene scale, not a boundary. A building
    # can have a dense patch of trained samples beyond the sparse envelope.
    indices = np.flatnonzero(valid)
    if len(indices) < 9:
        raise ValueError("清理后高斯过少，请检查空三和训练数据")
    points = xyz[indices]
    padding = np.maximum((high - low) * 0.2, extent * 0.06)
    fringe = ((points < low - padding) | (points > high + padding)).any(axis=1)
    track_distance = cKDTree(sparse).query(points, workers=2)[0]
    if support is not None:
        # Preserve trained structure beyond the sparse cloud only where
        # measured surface patches have their own neighbourhood.
        distance = cKDTree(support).query(points, k=[4], workers=2)[0][:, 0]
        track_distance = np.minimum(track_distance, distance)
    tree = cKDTree(points)
    spacing = np.empty(len(points))
    third = np.empty(len(points))
    for start in range(0, len(points), 32768):
        block = slice(start, start + 32768)
        distances = tree.query(points[block], k=9, workers=2)[0]
        spacing[block] = distances[:, 1:].mean(axis=1)
        third[block] = distances[:, 3]
    isolated = spacing > max(np.mean(spacing) + 3 * np.std(spacing), extent * 0.0015)
    far = track_distance > extent * 0.015
    clustered = third < extent * 0.003
    use_surface = False
    replace = np.zeros(len(points), dtype=bool)
    if layer is not None:
        keep = keep_structures(points, logs[indices, 2], layer[3])
        if keep.sum() >= 9:
            use_surface = True
            replace = ~keep

    # Two distinct camera frusta are a necessary visibility check, never
    # sufficient evidence for a surface without local 3D support.
    observed = np.zeros(len(points), dtype=bool)
    candidates = np.flatnonzero(far | fringe | replace)
    for start in range(0, len(candidates), 32768):
        block = candidates[start:start + 32768]
        observed[block] = views_covering(points[block], model) >= 2
    supported = observed & (~far | (clustered & ~isolated))
    outside = np.zeros(len(vertices), dtype=bool)
    outside[indices] = fringe & ~supported
    reject("outside", outside)
    if use_surface:
        # Retain compact elevated or peripheral structures even where the
        # proposed height field lacks a cell. Do not restore long needles.
        compact = logs[indices, 2] < np.log(layer[3][1] * .92)
        protected = supported & compact & (clustered | (track_distance < extent * .003))
        changed = np.zeros(len(vertices), dtype=bool)
        changed[indices] = replace & ~protected
        reject("surfaceReplaced", changed)
    unsupported = far & (isolated | ~observed)
    outlier = np.zeros(len(vertices), dtype=bool)
    outlier[indices] = unsupported
    reject("outlier", outlier)
    if valid.sum() < 9:
        raise ValueError("清理后高斯过少，请检查空三和训练数据")
    return vertices[valid], removed


def quantize(values):
    return np.clip(np.rint(values), 0, 255).astype(np.uint8).tobytes()


def stable_spz_rotation(rotation):
    """Choose a covariance-equivalent wxyz frame with |w| >= 1/2.

    SPZ v2 recovers w by square root. Near a half turn this amplifies
    rounding noise in xyz. Right multiplication by a local axis half
    turn flips two column signs without permuting scales or changing
    R diag(s^2) R^T. SH coefficients are in the world frame.
    """
    q = rotation / np.linalg.norm(rotation, axis=1, keepdims=True)
    axis = np.abs(q).argmax(axis=1)
    for i, order, signs in (
        (1, [1, 0, 3, 2], [-1, 1, 1, -1]),
        (2, [2, 3, 0, 1], [-1, -1, 1, 1]),
        (3, [3, 2, 1, 0], [-1, 1, -1, 1]),
    ):
        take = axis == i
        q[take] = q[take][:, order] * signs
    q[q[:, 0] < 0] *= -1
    return q


def pack_spz(vertices, degree):
    # SPZ v2 uses signed 24-bit positions, log scales and a positive-w quaternion.
    # Keep each intermediate bounded: a high-order SH export otherwise creates
    # several full-size copies of the structured PLY before gzip can run.
    count = len(vertices)
    chunk_size = 65536
    max_abs = max(float(np.max(np.abs(vertices[name]))) for name in ("x", "y", "z"))
    bits = 12
    while bits and max_abs * (1 << bits) > 8388607:
        bits -= 1
    scale = 1 << bits
    if max_abs * scale > 8388607:
        raise ValueError("模型坐标超出 SPZ 范围")
    compressed = io.BytesIO()
    with gzip.GzipFile(fileobj=compressed, mode="wb", compresslevel=5, mtime=0) as stream:
        stream.write(struct.pack("<4sIIBBBB", b"NGSP", 2, count, degree, bits, 0, 0))
        for start in range(0, count, chunk_size):
            stop = min(start + chunk_size, count)
            xyz = np.column_stack([vertices[name][start:stop] for name in ("x", "y", "z")])
            fixed = np.rint(xyz * scale).astype("<i4").view(np.uint8).reshape(-1, 4)
            stream.write(fixed[:, :3].tobytes())

        for start in range(0, count, chunk_size):
            stop = min(start + chunk_size, count)
            stream.write(quantize(expit(vertices["opacity"][start:stop]) * 255))

        for start in range(0, count, chunk_size):
            stop = min(start + chunk_size, count)
            colors = columns(vertices[start:stop], "f_dc", 3)
            stream.write(quantize((0.5 + 0.15 * colors) * 255))

        for start in range(0, count, chunk_size):
            stop = min(start + chunk_size, count)
            scales = columns(vertices[start:stop], "scale", 3)
            stream.write(quantize((scales + 10) * 16))

        for start in range(0, count, chunk_size):
            stop = min(start + chunk_size, count)
            rotation = stable_spz_rotation(columns(vertices[start:stop], "rot", 4))
            stream.write(quantize((rotation[:, 1:] + 1) * 127.5))

        if degree:
            n = (degree + 1) ** 2 - 1
            for start in range(0, count, chunk_size):
                stop = min(start + chunk_size, count)
                sh = columns(vertices[start:stop], "f_rest", 3 * n).reshape(-1, 3, n)
                stream.write(quantize(sh.transpose(0, 2, 1) * 128 + 128))
    return compressed.getvalue()


def make_glb(spz, xyz, degree):
    # Cesium 1.136 consumes SPZ through bufferView 0 and COLOR_0 (including alpha).
    attributes, accessors = {}, []

    def add(name, kind, component=5126, **options):
        attributes[name] = len(accessors)
        accessors.append(dict(type=kind, count=len(xyz), componentType=component, **options))

    add("POSITION", "VEC3", min=xyz.min(axis=0).tolist(), max=xyz.max(axis=0).tolist())
    add("COLOR_0", "VEC4", 5121, normalized=True)
    add(GAUSSIAN + ":SCALE", "VEC3")
    add(GAUSSIAN + ":ROTATION", "VEC4")
    for band in range(1, degree + 1):
        for i in range(2 * band + 1):
            add(f"{GAUSSIAN}:SH_DEGREE_{band}_COEF_{i}", "VEC3")
    extension = {"extensions": {SPZ: {"bufferView": 0}}}
    primitive = {"attributes": attributes, "mode": 0, "extensions": {GAUSSIAN: extension}}
    # Keep SH and rotations in the trained Z-up frame. The node cancels glTF Y-up.
    node = {"mesh": 0, "matrix": [1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1]}
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [node],
        "meshes": [{"primitives": [primitive]}],
        "extensionsUsed": EXTENSIONS,
        "extensionsRequired": EXTENSIONS,
        "accessors": accessors,
        "buffers": [{"byteLength": len(spz)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(spz)}],
    }
    data = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    data += b" " * (-len(data) % 4)
    binary = spz + bytes(-len(spz) % 4)
    header = struct.pack("<4sIIII", b"glTF", 2, 28 + len(data) + len(binary), len(data), 0x4E4F534A)
    return header + data + struct.pack("<I4s", len(binary), b"BIN\0") + binary


def tileset(xyz, scales, geo):
    radii = 3 * np.exp(scales.max(axis=1, keepdims=True))
    low, high = (xyz - radii).min(axis=0), (xyz + radii).max(axis=0)
    box = ((low + high) / 2).tolist() + np.diag((high - low) / 2).flatten().tolist()
    root = {
        "boundingVolume": {"box": box},
        "geometricError": 0,
        "refine": "REPLACE",
        "content": {"uri": "model.glb"},
    }
    if geo:
        root["transform"] = geo["transform"]
    gltf = {"extensionsUsed": EXTENSIONS, "extensionsRequired": EXTENSIONS}
    # Cesium tests the tileset error before visiting even a single leaf tile.
    return {
        "asset": {"version": "1.1"},
        "geometricError": float(np.linalg.norm(high - low)),
        "root": root,
        "extensions": {"3DTILES_content_gltf": gltf},
        "extensionsUsed": ["3DTILES_content_gltf"],
        "extensionsRequired": ["3DTILES_content_gltf"],
    }


def plane_update(center, covariance, normal, distance, variance):
    # Scalar linear Gaussian observation: n dot X = n dot center - distance.
    column = np.einsum("nij,nj->ni", covariance, normal)
    innovation = np.sum(column * normal, 1) + variance
    gain = column / innovation[:, None]
    return (center - gain * distance[:, None], covariance - gain[:, :, None] * column[:, None, :], innovation)


def condition(vertices, wide, pitch):
    # Use reliable points only. Operate on training output before any
    # texture layers. Never increase density or close unsupported regions.
    from scipy.spatial.transform import Rotation

    stats = {"eligible": 0, "moved": 0, "sumSquares": 0.0, "maximum": 0.0}
    keep = (wide[:, 3] >= 3) & (wide[:, 4] < 2 * pitch)
    observed = wide[keep]
    if len(observed) < 20:
        return stats
    tree = cKDTree(observed[:, :3])
    xyz = np.column_stack([vertices[q] for q in "xyz"]).astype(float)
    scales = np.exp(np.column_stack([vertices[f"scale_{i}"] for i in range(3)]).astype(float))
    chosen = np.flatnonzero((vertices["opacity"] > -3) & (scales.max(1) > pitch / 3))
    stats["eligible"] = len(chosen)
    for start in range(0, len(chosen), 8000):
        rows = chosen[start : start + 8000]
        d, nn = tree.query(xyz[rows], k=20, workers=2)
        cloud = observed[nn]
        pts = cloud[:, :, :3].astype(float)
        rms = cloud[:, :, 4].astype(float)
        w = np.sqrt(cloud[:, :, 3]) / (1 + (rms / pitch) ** 2)
        w /= w.sum(1, keepdims=True)
        mid = (pts * w[:, :, None]).sum(1)
        diff = pts - mid[:, None, :]
        scatter = (diff * w[:, :, None]).transpose(0, 2, 1) @ diff
        var, axis = np.linalg.eigh(scatter)
        n = axis[:, :, 0]
        delta = xyz[rows] - mid
        distance = np.sum(delta * n, 1)
        # Demand broad 2D support and low orthogonal spread. Protect
        # boundaries by never extrapolating past the local support ellipse.
        eccentricity = np.sum(
            (np.einsum("ni,nij->nj", delta, axis[:, :, 1:]) ** 2) / np.maximum(var[:, 1:], 1.0e-12), axis=1
        )
        fit = (
            (var[:, 0] < 0.15 * var[:, 1])
            & (var[:, 1] > 0.18 * var[:, 2])
            & (d[:, -1] < 7 * pitch)
            & (d[:, 0] < 2 * pitch)
            & (eccentricity < 1.0)
            & (abs(distance) < 1.8 * pitch)
        )
        if not fit.any():
            continue
        ids = rows[fit]
        # Preserve uncertainty from matching, local thickness and finite sampling.
        noise = var[fit, 0] + np.median(rms[fit], axis=1) ** 2 / 4 + (pitch / 4) ** 2
        q = np.column_stack([vertices[f"rot_{j}"][ids] for j in [1, 2, 3, 0]])
        if np.any(np.linalg.norm(q, axis=1) < 1e-10):
            continue
        rot = Rotation.from_quat(q).as_matrix()
        radii = rot * scales[ids, None, :]
        cov = radii @ radii.transpose(0, 2, 1)
        mu, post, innovation = plane_update(xyz[ids], cov, n[fit], distance[fit], noise)
        shift = np.linalg.norm(mu - xyz[ids], axis=1)
        adopt = (distance[fit] ** 2 < 4 * innovation) & (shift < pitch) & (innovation > 1.05 * noise)
        if not adopt.any():
            continue
        mu, ids, shift = mu[adopt], ids[adopt], shift[adopt]
        s, basis = np.linalg.eigh(post[adopt])
        if not np.isfinite(s).all() or np.any(s <= 0):
            continue
        basis[np.linalg.det(basis) < 0, :, 0] *= -1
        quats = np.roll(Rotation.from_matrix(basis).as_quat(), 1, axis=1)
        for j, k in enumerate("xyz"):
            vertices[k][ids] = mu[:, j]
            vertices[f"scale_{j}"][ids] = 0.5 * np.log(s[:, j])
        for j in range(4):
            vertices[f"rot_{j}"][ids] = quats[:, j]
        stats["moved"] += len(ids)
        stats["sumSquares"] += float(np.sum(shift**2))
        stats["maximum"] = max(stats["maximum"], float(np.max(shift)))
    return stats


def prior_support(work, report):
    if not report.get("surfacePrior"):
        return None
    prior = np.load(work / "wide.npy", mmap_mode="r", allow_pickle=False)
    return prior[prior[:, 3] >= 3, :3]


def export(work, quality, steps, degree, use_terrain=True, refine_steps=0, source=None):
    report = json.loads((work / "scene.json").read_text(encoding="utf-8"))
    model = pycolmap.Reconstruction(work / "dataset" / "sparse")
    raw = PlyData.read(work / "model.ply")["vertex"].data
    count = len(raw)
    budget = {"quick": 120000, "balanced": 205000, "standard": 305000, "high": 480000}
    layer = terrain(model, work / "dataset/images", budget[quality]) if use_terrain else None
    vertices, removed = clean(raw, model, layer, prior_support(work, report))
    del raw, model
    trained = len(vertices)
    if "surfaceReplaced" in removed:
        vertices = merge_surface(vertices, layer)
    del layer
    report.update(
        engine="brush",
        quality=quality,
        steps=steps,
        shDegree=degree,
        growthStop=steps * 3 // 5,
        inputSplats=count,
        trainedSplats=trained,
        surfaceSplats=len(vertices) - trained,
        splats=len(vertices),
        removed=removed,
    )
    if refine_steps and report["surfaceSplats"]:
        # Brush reads init.ply beside sparse/. Exit before GPU refinement to
        # release the SfM reconstruction and the CPU-side point buffers.
        report["refineSteps"] = refine_steps
        PlyData([PlyElement.describe(vertices, "vertex")], byte_order="<").write(
            work / "dataset/init.ply"
        )
        (work / "fusion.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
        return
    # A flight can have excellent stereo but no single ground height.
    # Preserve the explicit terrain opt-out, while allowing these flights
    # to use the same measured surface discs as refined aerial models.
    write_output(work, vertices, report, stereo_fill=bool(use_terrain and refine_steps),
                 appearance_source=source)


def stereo_support(work, model, report, include_wide=False):
    if not report.get("georeference") or report["quality"] != "balanced":
        return None, None, None, None
    # Test only the optional import. A native wheel with an unavailable
    # runtime DLL may raise ImportError or OSError even if cv2 is installed.
    # Failures while reading images or doing geometry must still propagate.
    try:
        import cv2  # noqa: F401
    except (ImportError, OSError) as error:
        report["stereo"] = {"samples": 0, "unavailable": "opencv-python-headless",
                            "importFailure": type(error).__name__}
        return None, None, None, None
    stereo = runpy.run_path(str(work / "stereo.py"))
    samples = stereo["reconstruct"](model, work / "dataset/images", report)
    # Some forward flights have no usable conventional pair. Recompute a
    # separate primary cloud with an eight-neighbour budget. Never relabel
    # the wide cloud (up to seventeen votes) as nine-vote measurements.
    retry = samples is None and report.get("wideStereo", {}).get("obliqueMaps", 0) > 0
    if retry:
        report["primaryAttempt"] = report["stereo"]
        samples = stereo["reconstruct"](model, work / "dataset/images", report,
                                        robust=True, supplement=True)
    # High-resolution matches are an alternative depth hypothesis. Their
    # cameras overlap the primary set, so these are never additional votes
    # or new surfaces to be rendered. Keep only the compact measurement rows.
    fine_points = None
    if samples is not None:
        fine_report = {}
        fine = {"width": 1728, "robust": True, "pair_limit": 80} if report.get("surfacePrior") else {"width": 1408}
        if retry:
            fine.update(robust=True, supplement=True)
        detail = stereo["reconstruct"](model, work / "dataset/images", fine_report, **fine)
        report["detailStereo"] = fine_report["stereo"]
        if detail is not None:
            fine_points = detail[:, :5].copy()
            del detail
    wide = None
    if include_wide:
        if report.get("surfacePrior"):
            wide = np.load(work / "wide.npy", mmap_mode="r", allow_pickle=False)
        elif samples is not None:
            if "wideStereo" in report:
                report["wideAttempt"] = report["wideStereo"]
            wide = stereo["reconstruct"](model, work / "dataset/images", report,
                                         width=816, budget=720000, wide=True)
    return stereo, samples, wide, fine_points


def limit_spikes(vertices, sparse):
    """Shorten only elongated axes with weak 3D support after refinement."""
    lo, hi = np.percentile(sparse, [1, 99], axis=0)
    step = float(np.max(hi[:2] - lo[:2])) / 192
    logs = np.sort(columns(vertices, "scale", 3), axis=1)
    major, middle = logs[:, 2], logs[:, 1]
    candidates = np.flatnonzero((major > np.log(step * 0.4)) & (major > middle + np.log(4)))
    xyz = np.column_stack([vertices[axis][candidates] for axis in "xyz"])
    dist = cKDTree(sparse).query(xyz, k=[3], workers=2)[0][:, 0]
    available = np.clip(1 - (dist / step - 1) / 3, 0, 1)
    limit = np.log(step * (0.35 + available * 2.4))
    # Never change the other two axes, including extremely thin flat discs.
    cap = np.maximum(middle[candidates], limit)
    for i in range(3):
        field = vertices[f"scale_{i}"]
        field[candidates] = np.minimum(field[candidates], cap)
    return int(np.count_nonzero(major[candidates] > cap))


def unsupported_highlights(vertices, sparse):
    """Discard luminous floating marks only at poorly observed outer edges."""
    lo, hi = np.percentile(sparse, [1, 99], axis=0)
    extent = float(np.max(hi[:2] - lo[:2]))
    step = extent / 192
    center = (lo[:2] + hi[:2]) / 2
    radius2 = (vertices["x"] - center[0]) ** 2 + (vertices["y"] - center[1]) ** 2
    above = vertices["z"] > np.median(sparse[:, 2]) + step * 2
    candidates = np.flatnonzero(above & (radius2 > (extent * 0.3) ** 2))
    rgb = np.column_stack([vertices[f"f_dc_{i}"][candidates] for i in range(3)]) * 0.28209479 + 0.5
    bright = (np.min(rgb, axis=1) > 0.80) | (np.max(rgb, axis=1) > 1.08)
    ids = candidates[bright]
    xyz = np.column_stack([vertices[axis][ids] for axis in "xyz"])
    distances = cKDTree(sparse).query(xyz, k=[3], workers=2)[0][:, 0]
    return ids[distances > step * 1.85]


def measurement_points(sparse, vertices, budget=160000):
    """Photo-only measurement support. Keep tracks and interpolate only on local planes."""
    # A visible splat is not itself a measured surface. Only add samples near
    # observed tracks, and project them onto a well-conditioned fitted plane.
    xyz = np.asarray(sparse, dtype=np.float64)
    if len(xyz) > budget:
        return xyz[np.linspace(0, len(xyz) - 1, budget, dtype=int)].astype("<f4")
    if len(xyz) < 12:
        return xyz.astype("<f4")
    size = np.max(np.ptp(np.percentile(xyz, [1, 99], axis=0), axis=0))
    ids = np.flatnonzero(vertices["opacity"] > 0.5)
    if not len(ids) or not size > 0:
        return xyz.astype("<f4")
    if len(ids) > 2 * budget:
        ids = ids[np.linspace(0, len(ids) - 1, 2 * budget, dtype=int)]
    tree = cKDTree(xyz)
    result = [xyz]
    # Midpoints are only admitted between close, locally coplanar tracks.
    for start in range(0, len(xyz), 16384):
        track = np.arange(start, min(start + 16384, len(xyz)))
        distances, nearest = tree.query(xyz[track], k=9, workers=2)
        patch = xyz[nearest]
        centered = patch - patch.mean(1, keepdims=True)
        eig = np.linalg.eigvalsh(centered.transpose(0, 2, 1) @ centered)
        flat = (eig[:, 0] < 0.12 * eig[:, 1]) & (eig[:, 1] > 0.04 * eig[:, 2])
        a, b = np.nonzero(
            flat[:, None]
            & (nearest > track[:, None])
            & (distances < size * 0.011)
            & (distances > size * 0.0007)
        )
        result.append((xyz[track[a]] + xyz[nearest[a, b]]) * 0.5)
    for start in range(0, len(ids), 16384):
        block = ids[start : start + 16384]
        candidates = np.column_stack([vertices[axis][block] for axis in "xyz"])
        distances, nearest = tree.query(candidates, k=9, workers=2)
        supported = (distances[:, -1] < size * 0.017) & (distances[:, 0] < size * 0.006)
        neighbours = xyz[nearest[supported]]
        center = neighbours.mean(1)
        diff = neighbours - center[:, None]
        eig, axes = np.linalg.eigh(diff.transpose(0, 2, 1) @ diff)
        normal = axes[:, :, 0]
        offset = np.sum((candidates[supported] - center) * normal, axis=1)
        stable = (
            (eig[:, 0] < 0.14 * eig[:, 1])
            & (eig[:, 1] > 0.06 * eig[:, 2])
            & (np.abs(offset) < size * 0.002)
        )
        result.append((candidates[supported] - offset[:, None] * normal)[stable])
    extra = np.concatenate(result[1:])
    # Avoid spending the point budget on multiple samples of the same tiny
    # patch. Keep every measured track and spread interpolation over surfaces.
    if len(extra) > budget - len(xyz):
        cells = np.floor((extra - xyz.min(0)) / (size / 1600)).astype(np.int64)
        packed = (cells[:, 0] * 1000003 + cells[:, 1]) * 1000003 + cells[:, 2]
        extra = extra[np.sort(np.unique(packed, return_index=True)[1])]
    if len(extra) > budget - len(xyz):
        extra = extra[np.linspace(0, len(extra) - 1, budget - len(xyz), dtype=int)]
    return np.concatenate([xyz, extra]).astype("<f4")


def detail_unavailable(sparse):
    if len(sparse) < 12:
        return "insufficientReliableTracks"
    if not np.isfinite(sparse).all():
        return "nonFiniteTracks"
    span = np.ptp(np.percentile(sparse[:, :2], [1, 99], axis=0), axis=0)
    if not np.isfinite(span).all() or np.max(span) <= 0:
        return "degenerateHorizontalExtent"
    return None


def finish_refinement(work, source=None):
    report = json.loads((work / "fusion.json").read_text(encoding="utf-8"))
    vertices = PlyData.read(work / "refined.ply")["vertex"].data
    if len(vertices) != report["splats"] or any(
        not np.isfinite(vertices[field]).all() for field in vertices.dtype.names
    ):
        raise ValueError("地表精修后高斯数量或数值异常")
    model = pycolmap.Reconstruction(work / "dataset/sparse")
    sparse = np.array([p.xyz for p in model.points3D.values() if p.track.length() >= 3 and p.error < 2])
    # A weak reconstruction can have enough points for training but no
    # reliable long tracks. Never substitute noisy tracks for metric data.
    unavailable = detail_unavailable(sparse)
    if unavailable:
        report["skippedDetail"] = unavailable
        write_output(work, vertices, report, sparse[:0])
        return
    report["shortenedSplats"] = limit_spikes(vertices, sparse)
    highlights = unsupported_highlights(vertices, sparse)
    if len(highlights):
        valid = np.ones(len(vertices), dtype=bool)
        valid[highlights] = False
        vertices = vertices[valid]
        report["removedHighlights"] = len(highlights)
        report["splats"] = len(vertices)
    stereo, samples, wide, fine_points = stereo_support(work, model, report, include_wide=source is not None)
    if wide is not None and report.get("surfacePrior"):
        report["conditioning"] = condition(vertices, wide, report["wideStereo"]["spacingMeters"])
    panels = []
    if source is not None:
        originals = pycolmap.Reconstruction(work / "aligned")
        detail = runpy.run_path(str(work / "detail.py"))
        relief = None
        if wide is not None and report.get("surfacePrior"):
            relief = detail["Relief"](wide, report["wideStereo"]["spacingMeters"], report)
        vertices = detail["restore"](vertices, model, originals, source, sparse, report,
                                      prior_support(work, report), relief=relief)
        panels = detail["supported_panels"](model, samples, originals, source)
        if panels:
            report["facadePatches"] = len(panels)
            vertices = detail["paint_walls"](vertices, panels, originals, source, report, relief=relief)
            report["splats"] = len(vertices)
        del originals
    del model
    if samples is not None or wide is not None:
        vertices = stereo["fill_gaps"](vertices, samples, sparse, report, wide)
        if report.get("visibility"):
            vertices = stereo["supported_discs"](vertices, wide, work, report)
        report["splats"] = len(vertices)
    write_output(work, vertices, report, sparse, samples, fine_points=fine_points, panels=panels,
                 appearance_source=source)


def serialize_splats(output, vertices, degree):
    spz = pack_spz(vertices, degree)
    PlyData([PlyElement.describe(vertices, "vertex")], byte_order="<").write(output / "model.ply")
    (output / "model.spz").write_bytes(spz)
    (output / "model.glb").write_bytes(make_glb(spz, positions(vertices), degree))


def appearance_resolution(model):
    # Budget decoded pixels for a full training epoch. Fewer images allow
    # larger views. Never upscale beyond the original or drop a camera.
    pixels = sum(im.camera.width * im.camera.height / max(im.camera.width, im.camera.height)**2
                 for im in model.images.values() if im.has_pose)
    return max(1600, min(4000, int(np.sqrt(450_000_000 / max(1., pixels)))))


def prepare_appearance(work, vertices, report, source):
    """Constrain the final image loss to the fused surface, including all new discs."""
    aligned = pycolmap.Reconstruction(work / "aligned")
    resolution = appearance_resolution(aligned)
    path = work / "appearance"
    pycolmap.logging.minloglevel = 2
    pycolmap.undistort_images(path, work / "aligned", source, num_threads=2, jpeg_quality=98,
                             undistort_options=pycolmap.UndistortCameraOptions(max_image_size=resolution))
    PlyData([PlyElement.describe(vertices, "vertex")], byte_order="<").write(path / "init.ply")
    report["appearance"] = {"resolutionLimit": resolution, "registered": aligned.num_reg_images(),
                            "fixedGeometry": True, "fixedOpacity": True}
    (work / "appearance.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")


def transfer_radiance(vertices, result, degree):
    # Brush has no hard freeze for exponential schedules. Check topology
    # before taking only world-frame SH values. Keep the exact input geometry.
    if len(result) != len(vertices):
        raise ValueError("原片色彩精修改变了高斯数量")
    for axis in "xyz":
        if not np.allclose(vertices[axis], result[axis], rtol=0., atol=1e-5):
            raise ValueError("原片色彩精修改变了高斯位置或顺序")
    for prefix, count in (("f_dc", 3), ("f_rest", 3 * ((degree + 1)**2 - 1))):
        for j in range(count):
            key = f"{prefix}_{j}"
            if not np.isfinite(result[key]).all():
                raise ValueError("原片色彩精修出现无效球谐系数")
            vertices[key] = result[key]


def finish_appearance(work, steps):
    report = json.loads((work / "appearance.json").read_text(encoding="utf-8"))
    vertices = PlyData.read(work / "appearance/init.ply")["vertex"].data
    result = PlyData.read(work / "radiance.ply")["vertex"].data
    if len(vertices) != report["splats"]:
        raise ValueError("原片色彩精修输入数量与融合报告不符")
    transfer_radiance(vertices, result, report["shDegree"])
    report["appearance"]["steps"] = steps
    serialize_splats(work / "output", vertices, report["shDegree"])
    (work / "output/conversion-report.json").write_text(
        json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")


def write_output(work, vertices, report, sparse=None, samples=None, stereo_fill=False,
                 fine_points=None, panels=None, appearance_source=None):
    output = work / "output"
    output.mkdir()
    if report.get("georeference"):
        if sparse is None:
            model = pycolmap.Reconstruction(work / "dataset/sparse")
            sparse = np.array(
                [p.xyz for p in model.points3D.values() if p.track.length() >= 3 and p.error < 2]
            )
            wide = None
            if len(sparse) >= 12:
                stereo, samples, wide, fine_points = stereo_support(work, model, report, include_wide=stereo_fill)
            del model
            if stereo_fill and (samples is not None or wide is not None):
                report["shortenedSplats"] = limit_spikes(vertices, sparse)
                if wide is not None and report.get("surfacePrior"):
                    report["conditioning"] = condition(vertices, wide, report["wideStereo"]["spacingMeters"])
                vertices = stereo["fill_gaps"](vertices, samples, sparse, report, wide)
                if report.get("visibility"):
                    vertices = stereo["supported_discs"](vertices, wide, work, report)
                report["splats"] = len(vertices)
                del wide
        if len(sparse) >= 12 and report.get("removedFringe"):
            # Exclude isolated tracks over empty space after removing airborne outliers.
            visible = positions(vertices[:: max(1, len(vertices) // 250000)])
            radius = np.max(np.ptp(np.percentile(sparse, [1, 99], axis=0), axis=0)) / 115
            dist = cKDTree(visible).query(sparse, workers=2)[0]
            sparse = sparse[dist < radius]
        if len(sparse) >= 12:
            points = measurement_points(sparse, vertices)
            report["measurePoints"] = len(points)
            points.tofile(output / "measure.bin")
    xyz = positions(vertices)
    tiles = tileset(xyz, columns(vertices, "scale", 3), report["georeference"])
    if report.get("measurePoints") and (samples is not None or report.get("surfacePrior")):
        extras = tiles["asset"]["extras"] = {}
        if samples is not None:
            # Float32 rows: metric XYZ, number of stereo maps, depth RMS in metres.
            samples[:, :5].astype("<f4", copy=False).tofile(output / "stereo.bin")
            extras["stereoPoints"] = len(samples)
        if report.get("surfacePrior"):
            # Use the true pre-training sampling pitch in the metric frame.
            # This optional cloud is never added to votes from another scale.
            context = np.load(work / "wide.npy", mmap_mode="r", allow_pickle=False)
            pitch = report["wideStereo"].get("spacingMeters")
            if pitch and np.isfinite(pitch) and pitch > 0:
                context[:, :5].astype("<f4", copy=False).tofile(output / "stereo-wide.bin")
                extras.update(widePoints=len(context), wideSpacing=pitch)
                if report.get("visibility"):
                    import shutil

                    records = json.loads((work / "visibility.json").read_text(encoding="utf-8"))
                    size = sum(m["height"] * m["width"] * 2 for m in records)
                    if (size != report["visibility"]["bytes"] or
                            (work / "visibility.bin").stat().st_size != size):
                        raise ValueError("多视角深度图尺寸不符")
                    shutil.copyfile(work / "visibility.bin", output / "visibility.bin")
                    extras["depthMaps"] = records
        if panels:
            tiles["asset"]["extras"]["facadePatches"] = panels
        if fine_points is not None:
            fine_points.astype("<f4", copy=False).tofile(output / "stereo-detail.bin")
            tiles["asset"]["extras"]["detailPoints"] = len(fine_points)
    (output / "tileset.json").write_text(json.dumps(tiles, allow_nan=False, indent=2), encoding="utf-8")
    if appearance_source is not None and report.get("surfacePrior") and report["quality"] == "balanced":
        prepare_appearance(work, vertices, report, appearance_source)
        return
    serialize_splats(output, vertices, report["shDegree"])
    (output / "conversion-report.json").write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[2] == "--radiance":
        finish_appearance(Path(sys.argv[1]), int(sys.argv[3]))
    elif sys.argv[2] == "--finish":
        finish_refinement(Path(sys.argv[1]), Path(sys.argv[3]) if len(sys.argv) > 3 else None)
    else:
        export(
            Path(sys.argv[1]),
            sys.argv[2],
            int(sys.argv[3]),
            int(sys.argv[4]),
            "--no-terrain" not in sys.argv[5:],
            int(sys.argv[5]),
            Path(sys.argv[7]) if len(sys.argv) > 7 and sys.argv[6] == "--source" else None,
        )
