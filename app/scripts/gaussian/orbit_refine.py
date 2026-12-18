"""Depth-aware appearance refinement for aerial 3D Gaussian models in a Z-up frame."""

from __future__ import annotations

import ctypes as ct
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

SH0 = 0.28209479177387814


def _offsets(v, fields):
    if (
        not v.flags.c_contiguous
        or v.dtype.itemsize % 4
        or any(
            k not in (v.dtype.fields or {}) or v.dtype.fields[k][0] != "<f4" or v.dtype.fields[k][1] % 4
            for k in fields
        )
    ):
        raise ValueError("Expected contiguous little-endian PLY float32 records")
    return np.array([v.dtype.fields[k][1] // 4 for k in fields], np.int32)


def _native(lib):
    stream = ct.CDLL(str(Path(lib).resolve(strict=True)))
    observe = stream.observe
    observe.argtypes = [
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
    ]
    observe.restype = ct.c_int
    return observe


def projected(cam, limit):
    h, w = cam.depth.shape
    W = min(w, limit)
    H = round(h * W / w)
    K = cam.K.copy()
    K[0] *= W / w
    K[1] *= H / h
    return H, W, K


def compute(v, cameras, lib, limit=800):
    observe = _native(lib)
    fields = list("xyz") + ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    ix = _offsets(v, fields)
    owner = np.zeros(len(v), np.int32)
    peak = np.zeros(len(v), "f")
    total = peak.copy()
    ranges = []
    for i, cam in enumerate(cameras):
        H, W, K = projected(cam, limit)
        params = np.r_[cam.R.ravel(), cam.C, K[0, 0], K[1, 1], K[0, 2], K[1, 2]].astype("d")
        depth = np.zeros((H, W), "f")
        T = np.ones_like(depth)
        mass = np.zeros_like(total)
        result = observe(
            v.ctypes.data,
            len(v),
            v.dtype.itemsize // 4,
            ix.ctypes.data,
            params.ctypes.data,
            W,
            H,
            mass.ctypes.data,
            depth.ctypes.data,
            T.ctypes.data,
            None,
            None,
        )
        if result < 0:
            raise RuntimeError("Gaussian visibility pass failed")
        total += mass
        owner[mass > peak] = i
        np.maximum(peak, mass, out=peak)
        depth[T > 0.15] = 0
        ranges.append(depth)
    return (owner, peak, total, ranges)


def _adjust(v, cameras, folder, lib, iterations=2, width=1440, threads=3):
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

    observe = _native(lib)
    fields = (
        list("xyz")
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
        + [f"f_dc_{i}" for i in range(3)]
        + [f"f_rest_{i}" for i in range(24)]
    )
    ix = _offsets(v, fields)

    def residual(views):
        correction = np.zeros((len(v), 4), "f")
        for cam in views:
            H, W, K = projected(cam, width)
            params = np.r_[cam.R.ravel(), cam.C, K[0, 0], K[1, 1], K[0, 2], K[1, 2]].astype("d")
            T = np.ones((H, W), "f")
            with Image.open(folder / cam.name) as img:
                original = np.asarray(img.convert("RGB"))
            target = cv2.resize(original, (W, H), interpolation=cv2.INTER_AREA)
            result = observe(
                v.ctypes.data,
                len(v),
                v.dtype.itemsize // 4,
                ix.ctypes.data,
                params.ctypes.data,
                W,
                H,
                None,
                None,
                T.ctypes.data,
                target.ctypes.data,
                correction.ctypes.data,
            )
            if result < 0:
                raise RuntimeError("Gaussian colour fitting failed")
        return correction

    with ThreadPoolExecutor(threads) as pool:
        for j in range(iterations):
            partial = pool.map(residual, [cameras[i::threads] for i in range(threads)])
            total = sum(partial)
            delta = total[:, :3] / (total[:, 3:] + 0.75)
            for k in range(3):
                v[f"f_dc_{k}"] += delta[:, k].clip(-0.12, 0.12) * 1.32 / 0.282094792


def xyz(v):
    return np.column_stack([v[key] for key in "xyz"])


def color(v):
    return (np.column_stack([v[f"f_dc_{j}"] for j in range(3)]) * SH0 + 0.5).clip(0.04, 0.96)


def votes(points, cameras):
    """Keep obstructed observations distinct from empty space."""
    near = np.zeros(len(points), "i2")
    agree = near.copy()
    for cam in cameras:
        u, v, z = ((points - cam.C) @ cam.R.T @ cam.K.T).T
        h, w = cam.depth.shape
        ids = np.flatnonzero((z > 0) & (u >= 0) & (v >= 0) & (u < w * z) & (v < h * z))
        d = z[ids]
        ref = cam.depth[
            np.minimum(h - 1, (v[ids] / d).astype(int)), np.minimum(w - 1, (u[ids] / d).astype(int))
        ]
        near[ids[np.isfinite(ref) & (ref > 1.02 * d)]] += 1
        agree[ids[np.abs(ref - d) < 0.01 * d]] += 1
    return agree, near


def support(dtype, p, rgb, radius, thick, alpha, yaw=0):
    v = np.zeros(len(p), dtype=dtype)
    for j, key in enumerate("xyz"):
        v[key] = p[:, j]
        v[f"f_dc_{j}"] = (rgb[:, j] - 0.5) / SH0
    v["opacity"] = np.log(alpha / (1.0 - alpha))
    for j, r in enumerate([*radius, thick]):
        v[f"scale_{j}"] = np.log(r)
    # Tangent along X; rotation around X makes the second axis vertical.
    if np.ndim(yaw) == 0:
        v["rot_0"] = 1
    else:
        co = np.cos(yaw / 2) * np.sqrt(0.5)
        si = np.sin(yaw / 2) * np.sqrt(0.5)
        for j, k in enumerate([co, co, si, si]):
            v[f"rot_{j}"] = k
    return v


def visible_from_sources(p, cameras, ranges, step, margin=1.0):
    """Reject inserts obscuring an observed surface even if PatchMatch had no depth."""
    valid = np.ones(len(p), bool)
    for cam, depth in zip(cameras, ranges):
        h, w, K = projected(cam, depth.shape[1])
        x, y, z = ((p - cam.C) @ cam.R.T @ K.T).T
        ids = np.flatnonzero(valid & (z > 0) & (x >= 0) & (y >= 0) & (x < z * w) & (y < z * h))
        if len(ids) == 0:
            continue
        u = np.minimum(w - 1, (x[ids] / z[ids]).astype(int))
        v = np.minimum(h - 1, (y[ids] / z[ids]).astype(int))
        ref = cv2.dilate(depth, np.ones((3, 3), "u1"))[v, u]
        valid[ids[(ref > 0) & (ref > z[ids] - margin * step)]] = False
    return valid


def update_covariance(c, ids, rays, ratio):
    if not len(rays):
        return
    # Compress along a viewing ray. The pinhole Jacobian annihilates that
    # direction, so neither colour nor projected ellipse needs re-fitting.
    q = np.column_stack([c[f"rot_{j}"][ids] for j in [1, 2, 3, 0]])
    rot = Rotation.from_quat(q).as_matrix()
    scale = np.exp(np.column_stack([c[f"scale_{j}"][ids] for j in range(3)]))
    rays = rays / np.maximum(1.0e-8, np.linalg.norm(rays, axis=1, keepdims=True))
    transform = np.eye(3)[None, :, :] - 0.85 * rays[:, :, None] * rays[:, None, :]
    f = (transform @ rot) * (scale * ratio[:, None])[:, None, :]
    u, s, _ = np.linalg.svd(f)
    u[:, :, 2] *= np.sign(np.linalg.det(u))[:, None]
    qq = Rotation.from_matrix(u).as_quat()
    for i, key in enumerate([1, 2, 3, 0]):
        c[f"rot_{key}"][ids] = qq[:, i]
    for i in range(3):
        c[f"scale_{i}"][ids] = np.log(s[:, i])


def surface_hits(centers, rays, z, top):
    safe = np.minimum(rays[:, 2], -0.5)
    t0 = np.maximum(0, (top + 3 - centers[:, 2]) / safe)
    t1 = -centers[:, 2] / safe
    hit = t1.copy()
    # Sweep down the local elevation field, stopping at the first intersection.
    live = np.flatnonzero((rays[:, 2] < -0.5) & (t1 > 0))
    steps = int(np.clip(top * 1.4, 24, 256))
    for f in np.linspace(0.0, 1.0, steps):
        t = t0[live] + f * (t1[live] - t0[live])
        p = centers[live] + rays[live] * t[:, None]
        u, v = np.clip(p[:, :2].round().astype(int), 0, z.shape[0] - 1).T
        accept = p[:, 2] <= z[v, u]
        hit[live[accept]] = t[accept]
        live = live[~accept]
    return hit


def harmonics(d):
    x, y, z = d.T
    return np.column_stack(
        [
            -0.488602512 * y,
            0.488602512 * z,
            -0.488602512 * x,
            1.092548431 * x * y,
            -1.092548431 * y * z,
            0.315391565 * (3 * z * z - 1),
            -1.092548431 * x * z,
            0.546274215 * (x * x - y * y),
        ]
    )


def soften(c, p, step, cameras, visibility, agree, near, top, org):
    # The colour is fitted in the measured direction, while its extrapolation
    # tends toward diffuse local radiance using a degree-two cosine lobe.
    owner, peak, total, _ = visibility
    dominance = peak / np.maximum(total, 0.0001)
    ids = np.flatnonzero((agree < 2) | (dominance > 0.80))
    if not len(ids):
        return 0
    centers = np.stack([cam.C for cam in cameras])[owner[ids]]
    rays = p[ids] - centers
    u = rays / np.maximum(1.0e-8, np.linalg.norm(rays, axis=1, keepdims=True))
    Y = harmonics(u)
    rgb = color(c)
    heights = (p[ids, 2] - org[2]) / step
    local = np.zeros((len(ids), 3), "f")
    tree = cKDTree(p)
    k = np.zeros(len(ids), "f")
    for a in range(0, len(ids), 20000):
        block = slice(a, a + 20000)
        dist, index = tree.query(p[ids[block]], k=22, workers=2)
        local[block] = np.median(rgb[index], axis=1)
        k[block] = dist[:, 8] / step
    # Give isolated high-contrast floaters less influence in oblique directions.
    large = np.exp(np.max(np.stack([c["scale_" + str(j)][ids] for j in range(3)]), axis=0)) / step
    sparse = np.clip((k - 0.44) / 1.05, 0, 1)
    weight = np.clip(0.17 + 0.55 * (agree[ids] == 0) + 0.28 * dominance[ids] + 0.44 * sparse, 0, 1)
    weight *= np.clip(0.28 + dominance[ids] ** 2 + 0.5 * sparse, 0, 1)
    elevated = np.clip(heights * 0.2, 0, 1) * np.clip((top - heights) * 0.22, 0, 1)
    ambient = rgb.mean(axis=0) * 0.85
    prior = np.maximum(sparse, 0.6 * elevated) * np.clip(0.8 + large * 0.3, 0, 1)
    diffuse = local + (ambient - local) * prior[:, None]
    scale = 1 / 0.90**2
    base = (1 / 3 + 0.01) * scale
    coefficients = Y.copy()
    coefficients[:, :3] *= -0.2 * scale * (4 * np.pi / 3)
    coefficients[:, 3:] *= scale * (8 * np.pi / 15)
    for j in range(3):
        dc = f"f_dc_{j}"
        keys = [f"f_rest_{j * 8 + i}" for i in range(8)]
        old = np.column_stack([c[key][ids] for key in keys])
        front = c[dc][ids] * SH0 + 0.5 + (Y * old).sum(axis=1)
        delta = front.clip(-0.04, 1.09) - diffuse[:, j]
        constant = (diffuse[:, j] + base * delta - 0.5) / SH0
        c[dc][ids] += weight * (constant - c[dc][ids])
        for i, key in enumerate(keys):
            c[key][ids] += weight * (coefficients[:, i] * delta - old[:, i])
    return len(ids)


def transport(v, p, g, step, org, agree, near, z, top, cameras, visibility):
    owner, peak, total, _ = visibility
    c = v.copy()
    # Only re-anchor ambiguous, single-camera centres. Never flatten an established stereo feature.
    xyz_camera = (np.stack([cam.C for cam in cameras]) - org) / step
    ids = np.flatnonzero((peak > 0.02) & (peak > total * 0.999) & (agree == 0))
    centers = xyz_camera[owner[ids]]
    rays = g[ids] - centers
    area = footprint(z, max(8, top * 0.26))
    height = np.where(area, np.minimum(z, top), 0.0).astype("f")
    height = cv2.morphologyEx(height, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    height = cv2.medianBlur(height, 5)
    t = surface_hits(centers, rays, height, top)
    proposed = ((centers + t[:, None] * rays) * step + org).astype("f")
    accepted = (t > 0.87) & (t < 1.18) & (rays[:, 2] < -1) & (np.abs((t - 1) * rays[:, 2]) > 3.0)
    _, free = votes(proposed, cameras)
    accepted &= (free == 0) & (near[ids] == 0)
    t = 1 + 0.72 * (t - 1)
    proposed = ((centers + t[:, None] * rays) * step + org).astype("f")
    for j, k in enumerate("xyz"):
        c[k][ids[accepted]] = proposed[accepted, j]
    ratio = np.where(accepted, t, 1.0)
    update_covariance(c, ids, rays, ratio)
    # Drop the view-normal length of long tails with little independent support.
    lengths = np.exp(np.column_stack([v[f"scale_{j}"] for j in range(3)]))
    major = lengths.max(1)
    other = (peak < total * 0.999) & (peak > total * 0.55) & (agree < 2) & (major > step * 0.62)
    if other.any():
        vec = g[other] - xyz_camera[owner[other]]
        update_covariance(c, other, vec, np.ones(len(vec)))
    # Keep high-confidence narrow seams on roofs; limit only long, unsupported lobes.
    axis_lengths = np.sort(np.exp(np.stack([c[f"scale_{j}"] for j in range(3)])), axis=0)
    cap = np.maximum(axis_lengths[1] * 3.0, step * 0.73)
    cap = np.where(agree == 0, np.minimum(step * 2.3, cap), np.maximum(step * 1.6, cap))
    cap = np.where(agree >= 2, np.maximum(axis_lengths[1] * 5.0, step * 2.5), cap)
    for j in range(3):
        key = f"scale_{j}"
        c[key] = np.minimum(c[key], np.log(cap))
    hidden = (peak < 0.01) & (agree == 0)
    c["opacity"][hidden] -= 5
    return c, {
        "moved": int(accepted.sum()),
        "rayFlattened": len(ids),
        "hidden": int(hidden.sum()),
        "limited": int((axis_lengths[2] > cap).sum()),
        "secondary": int(other.sum()),
    }


def quantile_map(p, shape, q):
    ij = np.rint(p[:, :2]).astype(int)
    good = ((ij >= 0) & (ij < shape[0])).all(axis=1)
    return _bins(ij[good, 1] * shape[1] + ij[good, 0], p[good, 2], shape, q)


def _bins(cell, depth, shape, q):
    v = np.lexsort((depth, cell))
    ids, a, n = np.unique(cell[v], return_index=True, return_counts=True)
    z = np.full(shape, np.nan, "f")
    z.flat[ids] = depth[v[a + ((n - 1) * q).round().astype(int)]]
    count = np.zeros(shape, "i4")
    count.flat[ids] = n
    return z, count


def context(p, v, agree, near):
    lo, hi = np.percentile(p[:, :2], [1, 99], axis=0)
    step = max(hi - lo) / 500.0
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Expected spatially distributed aerial Gaussians")
    center = np.r_[(hi + lo) / 2, np.percentile(p[:, 2], 16)]
    org = center - np.array([400.0, 400.0, 0]) * step
    g = ((p - org) / step).astype("f")
    good = (v["opacity"] > -0.5) & ((agree > 0) | (near == 0))
    roof, count = quantile_map(g[good], (800, 800), 0.63)
    strong = count >= 2
    if not strong.any():
        raise ValueError("Insufficient surface support for an aerial envelope")
    close, nn = distance_transform_edt(~strong, return_indices=True)
    z = roof[tuple(nn)]
    z[close > 5] = 0
    z = cv2.medianBlur(z, 5)
    top = np.percentile(g[good, 2], 99.25)
    return step, org, g, good, z, top


def ground(g, rgb, good, top, z):
    """Sub-surface colour field with distance-limited extrapolation."""
    valid = good & (g[:, 2] < max(4, 0.10 * top)) & (g[:, 2] > -12)
    pos = np.rint(g[valid, :2] / 2).astype(int) + 40
    col = rgb[valid]
    in_cells = ((pos >= 0) & (pos < 480)).all(axis=1)
    cell = pos[in_cells, 1] * 480 + pos[in_cells, 0]
    n = np.bincount(cell, minlength=480**2).reshape(480, 480)
    means = np.stack(
        [
            np.bincount(cell, weights=x, minlength=480**2).reshape(n.shape) / np.maximum(n, 1)
            for x in col[in_cells].T
        ],
        axis=-1,
    )
    known = n >= 2
    if not known.any():
        return None
    delta, nn = distance_transform_edt(~known, return_indices=True)
    base = means[tuple(nn)]
    # Estimate diffuse colours on two scales. Limit extension far outside the footprint.
    soft = gaussian_filter(base, (4.0, 4.0, 0))
    smooth = gaussian_filter(base, (17.0, 17.0, 0))
    a = np.clip(delta / 24.0, 0, 1)[:, :, None]
    field = soft * (1 - a) + smooth * a
    mask = delta < 137
    yy, xx = np.where(mask)
    # Under the least elevated observed terrain, not in front of the ground.
    height = np.clip(np.percentile(g[:, 2], 0.25), -27, -5)
    p = np.column_stack([xx * 2 - 80, yy * 2 - 80, np.full(len(xx), height - 2.0)])
    weight = np.clip((137.0 - delta[mask]) / 6.0, 0.02, 1)
    elevated = np.pad(footprint(z, max(8, top * 0.26)), 80)[::2, ::2]
    gap = distance_transform_edt(~elevated)
    field *= 0.94 - 0.20 * np.exp(-gap[:, :, None] / 6.0)
    return p, field[mask], 0.96 * weight


def footprint(z, level):
    mask = (z >= level).astype("u1")
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    return (stats[:, cv2.CC_STAT_AREA][labels] >= 170) & (labels != 0)


def rim(mask):
    # Inset from the measured outer edge, preserving the actual eaves.
    inner = cv2.erode(mask.astype("u1"), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    contours, _ = cv2.findContours(inner, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    edges = []
    for loop in contours:
        if cv2.contourArea(loop) < 50:
            continue
        pts = cv2.approxPolyDP(loop, 1.75, True)[:, 0].astype("f")
        edges.extend(zip(pts, np.roll(pts, -1, axis=0)))
    if not edges:
        return None
    a, b = np.transpose(np.asarray(edges), (1, 0, 2))
    u = b - a
    n = np.maximum(1, np.ceil(np.linalg.norm(u, axis=1))).astype(int)
    ids = np.repeat(np.arange(len(a)), n)
    t = (np.arange(len(ids)) + 0.5 - (n.cumsum() - n)[ids]) / n[ids]
    return a[ids] + u[ids] * t[:, None], np.arctan2(u[ids, 1], u[ids, 0])


def shell(g, rgb, good, z, top):
    if top < 12:
        return None
    # Cross-sections follow changes in the footprint with elevation.
    samples = []
    step = max(1.25, top / 68)
    for k in range(int(top / step) + 1):
        h = (k - 1) * step
        level = max(h + 2.5, 0.26 * top, 8)
        result = rim(footprint(z, level))
        if result is None:
            continue
        xy, yaw = result
        samples.append(np.column_stack([xy, np.full(len(yaw), h), yaw]))
    if not samples:
        return None
    rows = np.concatenate(samples)
    p = rows[:, :3]
    # Recessed diffuse shell. Derive tonal variation from nearby material only.
    mid = good & (g[:, 2] > top * 0.12) & (g[:, 2] < top * 0.85)
    if mid.sum() < 50:
        return None
    tree = cKDTree(g[mid])
    dist, idx = tree.query(p, k=12, workers=2)
    base = np.median(rgb[mid][idx], axis=1)
    global_color = np.median(rgb[good], axis=0)
    luma = global_color.mean()
    ambient = global_color * 0.38 + luma * 0.62
    mix = 0.52 * np.exp(-dist[:, 0:1] / 7.0)
    # Derive a low-frequency vertical albedo profile from the observed sides.
    band = np.rint(g[:, 2]).astype(int)
    ix = np.arange(int(top) + 3)
    sel = good & (band >= 0) & (band < len(ix))
    num = np.bincount(band[sel], minlength=len(ix))
    mean = np.column_stack([np.bincount(band[sel], weights=x, minlength=len(ix)) for x in rgb[sel].T])
    mean = (mean + ambient * 50) / (num[:, None] + 50)
    mean = gaussian_filter(mean, (1.0, 0))
    t = np.clip(np.rint(p[:, 2]).astype(int), 0, len(ix) - 1)
    tone = 0.5 * ambient + 0.5 * mean[t]
    mix = np.minimum(0.16, mix)
    hue = (1 - mix) * tone + mix * base
    at = np.clip(np.rint(p[:, :2]).astype(int), 0, z.shape[0] - 1)
    over = np.maximum(z[at[:, 1], at[:, 0]] - p[:, 2], 0.0)
    shade = (
        0.90
        + 0.10 * np.cos(2 * rows[:, 3])
        - 0.26 * np.exp(-np.maximum(p[:, 2], 0) / 5.0)
        - 0.28 * np.exp(-over / 4.0)
    )
    return p, hue * shade[:, None], rows[:, 3], step


def _compose(v, cameras, visibility):
    p = xyz(v)
    agree, near = votes(p, cameras)
    step, org, g, good, z, top = context(p, v, agree, near)
    body, stats = transport(v, p, g, step, org, agree, near, z, top, cameras, visibility)
    stats.update(wall=0, terrain=0, vetoed=0)
    parts = [body]
    stats["damped"] = soften(body, p, step, cameras, visibility, agree, near, top, org)
    rgb = color(v)
    field = ground(g, rgb, good, top, z)
    if field:
        pts, colors, weight = field
        parts.append(support(v.dtype, pts * step + org, colors, [2.15 * step] * 2, 0.17 * step, weight))
        stats["terrain"] = len(pts)
    section = shell(g, rgb, good, z, top)
    if section:
        pts, colors, angle, dz = section
        world = (pts * step + org).astype("f")
        _, empty = votes(world, cameras)
        valid = (empty == 0) & visible_from_sources(world, cameras, visibility[-1], step, margin=0.0)
        # Try a more deeply recessed position only for missing sections.
        normal = np.column_stack([-np.sin(angle), np.cos(angle)])
        xy = np.clip(np.rint(pts[:, :2] + normal * 4).astype(int), 0, z.shape[0] - 1)
        flip = z[xy[:, 1], xy[:, 0]] < pts[:, 2] + 0.1
        normal[flip] *= -1
        failed = np.where(~valid)[0]
        for dist in (3.0, 6.0):
            offset = pts[failed, :2] + normal[failed] * dist
            ij = np.clip(np.rint(offset).astype(int), 0, z.shape[0] - 1)
            select = z[ij[:, 1], ij[:, 0]] > pts[failed, 2] + 1
            sub = failed[select]
            candidate = world[sub].copy()
            candidate[:, :2] = org[:2] + step * offset[select]
            _, crossing = votes(candidate, cameras)
            ok = (crossing == 0) & visible_from_sources(candidate, cameras, visibility[-1], step, margin=0.5)
            world[sub[ok]] = candidate[ok]
            valid[sub[ok]] = True
            failed = np.where(~valid)[0]
        parts.append(
            support(
                v.dtype,
                world[valid],
                colors[valid],
                [1.03 * step, 1.05 * step * dz],
                0.42 * step,
                0.95,
                angle[valid],
            )
        )
        stats.update(wall=int(valid.sum()), vetoed=int((~valid).sum()))
    return np.concatenate(parts), dict(stats, step=float(step), top=float(top), original=len(v))


def validate_inputs(vertices, cameras):
    if len(cameras) < 2 or len(vertices) < 22:
        raise ValueError("Need at least two source cameras and a 22-splat neighbourhood")
    if not vertices.dtype.names or {k for k in vertices.dtype.names if k.startswith("f_rest_")} != {
        f"f_rest_{i}" for i in range(24)
    }:
        raise ValueError("Expected degree-two spherical harmonics")
    if not all(np.isfinite(vertices[k]).all() for k in vertices.dtype.names):
        raise ValueError("Non-finite fitted Gaussian")
    for cam in cameras:
        if (
            cam.depth.ndim != 2
            or not cam.depth.size
            or cam.K.shape != (3, 3)
            or cam.R.shape != (3, 3)
            or cam.C.shape != (3,)
            or not all(np.isfinite(a).all() for a in (cam.K, cam.R, cam.C))
            or cam.K[0, 0] <= 0
            or cam.K[1, 1] <= 0
        ):
            raise ValueError("Invalid depth camera")


def refine(vertices, cameras, folder, library):
    """Return an independent visual model; never change metric surface samples.

    Use after V2 extent control on a Z-up aerial reconstruction. The first
    block is the refined source model, the next two are low-confidence
    terrain and a recessed visual hull. No orbit path is used in fitting.
    """
    validate_inputs(vertices, cameras)
    visibility = compute(vertices, cameras, library)
    out, stats = _compose(vertices, cameras, visibility)
    _adjust(out, cameras, folder, library, iterations=2, width=1440, threads=4)
    if len(out) != len(vertices) + stats["terrain"] + stats["wall"] or not all(
        np.isfinite(out[k]).all() for k in out.dtype.names
    ):
        raise ValueError("Invalid orbit model")
    stats.update(colorPasses=2, fitWidth=1440, visibilityWidth=800)
    return out, stats
