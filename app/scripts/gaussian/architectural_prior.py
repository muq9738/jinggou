"""Optional architectural hypotheses. Only the returned extra block is synthetic.

The source PLY, cameras, observations and measurement geometry stay immutable.
No orbit camera, evaluation mask, scene name or user-supplied outline is used.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

UP = np.array([0.0, 0.0, 1.0])


def _grid(span, step):
    n = max(1, int(np.ceil(span / step)))
    return (np.arange(n) + 0.5) * span / n


def _project(cam, p):
    q = (p - cam.C) @ cam.R.T @ cam.K.T
    return q[..., :2] / np.maximum(q[..., 2:], 1e-6)


def _atlas(cam, folder, group, origin, tangent, height):
    # Metric rectification of the detected side wall. Exclude lettering
    # and partial / touching rectangles before estimating repetition.
    step = height / 520
    width = 2 * height
    x, y = np.meshgrid(_grid(width, step), _grid(height, step))
    p = origin + tangent * x[..., None] - UP * y[..., None]
    uv = _project(cam, p)
    with Image.open(folder / cam.name) as f:
        pic = np.asarray(f.convert("RGB"))
    mask = cv2.fillPoly(np.zeros(cam.depth.shape, "u1"), [np.int32(group["outline"])], 255)
    uv = (uv - 0.5).astype("f")
    keep = cv2.remap(mask, uv, None, cv2.INTER_NEAREST) > 0
    if keep.sum() < 3000:
        return
    img = cv2.remap(pic, uv, None, cv2.INTER_LINEAR)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    level = float(np.median(gray[keep]))
    dark = (gray < level * 0.72) & keep
    closed = cv2.morphologyEx(dark.astype("u1"), cv2.MORPH_CLOSE, np.ones((5, 5), "u1"))
    _, _, boxes, _ = cv2.connectedComponentsWithStats(closed)
    candidates = []
    for l, t, w, h, n in boxes[1:]:
        if not (26 < w < 103 and 30 < h < 110 and 0.52 < w / h < 1.32 and n > w * h * 0.6):
            continue
        patch = img[t : t + h, l : l + w].astype("f")
        if np.median(patch[:, :, 0] - patch[:, :, 1]) > 18:
            continue
        candidates.append([l + w * 0.5, t + h * 0.5, w, h])
    if len(candidates) < 5:
        return
    windows = np.array(candidates)
    wh = np.median(windows[:, 2:], 0)
    windows = windows[(np.abs(windows[:, 2:] / wh - 1) < [0.24, 0.29]).all(1)]
    if len(windows) < 5:
        return
    centers = []
    for axis in range(2):
        ordered = np.sort(windows[:, axis])
        groups = np.split(ordered, np.flatnonzero(np.diff(ordered) > 0.42 * wh[axis]) + 1)
        c = np.array([np.median(g) for g in groups if len(g) >= 2])
        if len(c) < 2:
            return
        gaps = np.diff(c)
        if np.min(gaps) < 1.26 * wh[axis] or np.max(gaps) > 1.35 * np.min(gaps):
            return
        centers.append(c)
    cols, rows = centers
    pitch = float(np.median(np.diff(cols)))
    floor = float(np.median(np.diff(rows)))
    if len(rows) < 3 or len(rows) > 10:
        return
    fit = (np.abs(windows[:, 0, None] - cols).min(1) < wh[0] * 0.25) & (
        np.abs(windows[:, 1, None] - rows).min(1) < wh[1] * 0.25
    )
    windows = windows[fit]
    if len(windows) < 5:
        return
    body = keep & (gray > level * 0.9) & (gray < level * 1.13) & (np.ptp(img, axis=2) < 35)
    if body.sum() < 500:
        return
    color = np.median(img[body], axis=0)
    glass = []
    for cx, cy, w, h in windows:
        patch = img[int(cy - 0.32 * h) : int(cy + 0.32 * h), int(cx - 0.34 * w) : int(cx + 0.34 * w)]
        glass.append(cv2.resize(patch, (16, 18), interpolation=cv2.INTER_AREA))
    # Samples of the surface finish, with all window lettering excluded.
    ceramic = np.where(body[..., None], img, color)
    grain = (ceramic - color).astype("f")
    return {
        "rows": rows * step,
        "cols": cols * step,
        "spacing": pitch * step,
        "floor": floor * step,
        "opening": wh * step,
        "glass": np.asarray(glass, "f"),
        "finish": color,
        "grain": grain,
        "step": step,
        "extent": np.percentile(x[keep], 99.65),
        "count": len(windows),
        "mask": keep,
    }


def _splat(dtype, p, rgb, tangent, down, dx, dy, step, opacity=0.992):
    """Disk axes follow the constructed surface; the normal stays thin."""
    count = len(p)
    v = np.zeros(count, dtype=dtype)
    if not count:
        return v
    for j, key in enumerate("xyz"):
        v[key] = p[:, j]
        v[f"f_dc_{j}"] = (np.clip(rgb[:, j], 0, 255) / 255 - 0.5) / 0.28209479177387814
    v["opacity"] = np.log(opacity / (1 - opacity))
    for j, r in enumerate([dx * 0.76, dy * 0.76, step * 0.13]):
        v[f"scale_{j}"] = np.log(r)
    axes = np.stack([tangent, down, np.cross(tangent, down)], axis=-1)
    quat = Rotation.from_matrix(axes).as_quat()
    for j, k in enumerate([3, 0, 1, 2]):
        v[f"rot_{j}"] = quat[k]
    return v


def _bays(dtype, start, tangent, normal, span, height, pattern, *, side=False, lum=1.0):
    # Bay dimensions and materials are fitted, placement on a new elevation
    # is conjectural. Keep individual openings recessed behind their returns.
    rows, spacing = pattern["rows"], pattern["spacing"]
    ww, hh = pattern["opening"]
    floor = pattern["floor"]
    n = max(1, round(span / spacing))
    step = max(floor / 61, span / 900, height / 540)
    cols = (np.arange(n) + 0.5) * span / n
    if side:
        cols = np.arange(pattern["cols"][0], span - ww * 0.52, spacing)
    if not len(cols):
        return np.empty(0, dtype), 0
    x, y = np.meshgrid(_grid(span, step), _grid(height, step))
    ci = np.argmin(abs(x[0, :, None] - cols), 1)[None, :]
    ri = np.argmin(abs(y[:, 0, None] - rows), 1)[:, None]
    u = x - cols[ci]
    v = y - rows[ri]
    dx = abs(u) - ww * 0.5
    dy = abs(v) - hh * 0.5
    sdf = np.maximum(dx, dy)
    inside = sdf < 0
    reveal = floor * 0.046
    offset = np.zeros_like(x)
    offset[inside] = -reveal
    offset[(sdf >= 0) & (sdf < 0.022 * floor)] = floor * 0.01
    cornice = y < floor * 0.082
    offset[cornice] = floor * 0.034
    foot = min(height - floor * 0.23, rows[-1] + floor * 0.82)
    plinth = y > foot
    offset[plinth] = 0.022 * floor
    pilaster = np.abs(((x + 0.5 * span / n) % (2 * span / n)) - 0.5 * span / n) < 0.04 * floor
    offset[pilaster] += 0.024 * floor
    sill = (abs(u) < ww * 0.58) & (v > hh * 0.50) & (v < hh * 0.50 + floor * 0.032)
    offset[sill] = 0.031 * floor
    band = np.mod(y - rows[0] + 0.5 * floor, floor)
    grain = pattern["grain"]
    iy = (y / pattern["step"]).astype(int) % grain.shape[0]
    ix = (x / pattern["step"]).astype(int) % grain.shape[1]
    base = pattern["finish"] + grain[iy, ix] * 0.85
    shade = 0.985 - 0.16 * (y / height) ** 2 - 0.085 * np.exp(-y / (0.6 * floor))
    shade -= 0.048 * (band < step * 1.13)
    shade -= 0.057 * ((x % (floor * 0.32)) < step * 0.66)
    shade -= 0.14 * np.exp(-abs(y - 0.09 * floor) / (0.023 * floor))
    shade -= 0.16 * ((abs(u) < ww * 0.58) & (v > hh * 0.5) & (v < hh * 0.50 + 0.06 * floor))
    # Carry the ceramic grid onto the base, with staggered joints and
    # contact shadows along the floor ledge and foundation.
    tile = (y - foot) / (floor * 0.138)
    joint = ((x / (floor * 0.30) + 0.5 * np.floor(tile)) % 1 < 0.064) | ((tile % 1) < 0.115)
    shade -= plinth * (0.13 + 0.105 * joint + 0.25 * np.exp(-(height - y) / (0.25 * floor)))
    shade -= 0.16 * np.exp(-np.abs(y - foot) / (0.021 * floor))
    shade += 0.07 * pilaster
    shade -= 0.085 * np.exp(
        -np.abs((x - 0.064 * floor + span / n) % (2 * span / n) - span / n) / (0.036 * floor)
    )
    shade[sill] = 1.08
    shade[cornice] = 1.06
    rgb = base * shade[..., None]
    i = (ri * 5 + ci * 7 + ri * ci) % len(pattern["glass"])
    a = np.clip((u / ww + 0.5) * 16, 0, 15).astype(int)
    b = np.clip((v / hh + 0.5) * 18, 0, 17).astype(int)
    pane = pattern["glass"][i, b, a] * np.array([0.89, 0.98, 1.065])
    pane *= (0.93 + 0.12 * np.sin(0.86 * ci + 2.45 * ri))[..., None]
    pane *= (1 - 0.21 * np.exp(-np.maximum(v + hh * 0.5, 0) / (0.095 * floor)))[..., None]
    bars = (abs(u) < step * 0.54) | (abs(v + hh * 0.24) < step * 0.60) | (sdf > -step * 0.7)
    pane[bars] = pane[bars] * 0.48 + np.array([68, 70, 72])
    rgb[inside] = pane[inside]
    rgb[(sdf >= 0) & (sdf < step * 1.15)] = pattern["finish"] * 0.75
    p = start + x[..., None] * tangent - y[..., None] * UP + offset[..., None] * normal
    valid = np.ones_like(inside)
    if side:
        mask = cv2.dilate(pattern["mask"].astype("u1"), np.ones((3, 3), "u1"))
        valid = ~mask[iy, ix].astype(bool)
    blocks = [
        _splat(dtype, p[valid], rgb[valid] * lum, tangent, -UP, span / x.shape[1], height / x.shape[0], step)
    ]
    # Bridge jumps in relief with actual jambs and sills. Their depth is
    # finite so even a tangential orbit does not see through a window edge.
    for axis, basis in [(1, -UP), (0, tangent)]:
        a0, b0 = np.nonzero(abs(np.diff(offset, axis=axis)) > step * 0.8)
        a1, b1 = a0 + (axis == 0), b0 + (axis == 1)
        ok = valid[a0, b0] & valid[a1, b1]
        a0, b0, a1, b1 = [m[ok] for m in [a0, b0, a1, b1]]
        for k in range(1, 4):
            q = p[a0, b0] * (1 - k * 0.25) + p[a1, b1] * (k * 0.25)
            col = (rgb[a0, b0] + rgb[a1, b1]) * 0.415
            blocks.append(_splat(dtype, q, col * lum, basis, normal, step, step * 0.84, step))
    return np.concatenate(blocks), len(cols)


def _guided(v, stats, cams, folder):
    rear = stats.get("inferredRear")
    if not rear or rear.get("observedOutside") != 0:
        return [], {}
    facades = [g for g in stats["detected"]["surfaces"] if g["label"] == "facade"]
    if not facades:
        return [], {}
    group = facades[0]
    c = next(cam for cam in cams if cam.name == group["photo"])
    a, b, _, d = np.array(rear["corners"])
    span = np.linalg.norm(b - a)
    height = a[2] - d[2]
    if not 0 < height or not 0.4 * height < span < 6 * height:
        return [], {}
    tangent = (b - a) / span
    inward = np.cross(UP, tangent)
    if (c.C - a) @ inward < 0:
        inward = -inward
    pattern = _atlas(c, folder, group, a, inward, height)
    if pattern is None:
        return [], {}
    rear_wall, n = _bays(v.dtype, a, tangent, -inward, span, height, pattern, lum=0.91)
    west, _ = _bays(v.dtype, a, inward, -tangent, pattern["extent"], height, pattern, side=True, lum=0.92)
    # Opposite corner depth is constrained by the elevated roof samples.
    q = np.column_stack([v[k] for k in "xyz"]) - a
    u = q @ tangent
    y = q @ inward
    rim = (abs(q[:, 2]) < height * 0.09) & (abs(u - span) < 0.05 * span) & (y > 0) & (y < height * 2)
    extent = min(np.percentile(y[rim], 90), height * 1.5) if rim.sum() > 80 else pattern["extent"]
    east, _ = _bays(v.dtype, b, inward, tangent, extent, height, pattern, lum=0.83)
    report = {
        "source": c.name,
        "windowSamples": pattern["count"],
        "observedRowCenters": pattern["rows"].tolist(),
        "estimatedColumns": n,
        "span": float(span),
        "height": float(height),
        "opening": pattern["opening"].tolist(),
        "floor": float(pattern["floor"]),
        "bay": float(pattern["spacing"]),
        "corners": rear["corners"],
        "westReturn": float(pattern["extent"]),
        "eastReturn": float(extent),
    }
    return [rear_wall, west, east], report


def _roof_insert(v, stats, cams, folder, report):
    """Reproject observed rooftop materials behind the detected parapet.

    Place the continuation below the mode of the upper deck. Do not take
    colours from ground behind the rim, skyline, or a distant building.
    """
    a, b, _, _ = np.array(report["corners"])
    span = report["span"]
    height = report["height"]
    X = (b - a) / span
    Y = np.cross(UP, X)
    cam = next(c for c in cams if c.name == report["source"])
    if (cam.C - a) @ Y < 0:
        Y = -Y
    q = np.column_stack([v[k] for k in "xyz"]) - a
    u = q @ X
    w = q @ Y
    inner = (
        (u > 0)
        & (u < span)
        & (w > 0)
        & (w < report["westReturn"])
        & (q[:, 2] < 0)
        & (q[:, 2] > -0.14 * height)
    )
    if inner.sum() < 200:
        return []
    hist, edges = np.histogram(-q[inner, 2], bins=70, range=(0, 0.14 * height))
    drop = float(edges[np.argmax(gaussian_filter1d(hist.astype(float), 2))] + 0.001 * height)
    if not 0.01 * height < drop < 0.12 * height:
        return []
    step = height / 310
    depth = report["westReturn"]
    xx, yy = np.meshgrid(_grid(span, step), _grid(depth, step))
    p = a + X * xx[..., None] + Y * yy[..., None] - drop * UP
    rgb = np.zeros_like(p)
    quality = np.zeros_like(xx)
    for c in cams:
        if c.name not in stats["inferredRear"]["sources"]:
            continue
        uv = _project(c, p)
        h, w = c.depth.shape
        inside = ((uv > 3) & (uv < [w - 3, h - 3])).all(2)
        with Image.open(folder / c.name) as f:
            pic = np.asarray(f.convert("RGB"))
        m = (uv - 0.5).astype("f")
        tex = cv2.remap(pic, m, None, cv2.INTER_LINEAR)
        z = cv2.remap(c.depth, m, None, cv2.INTER_NEAREST)
        d = (p - c.C) @ c.R[2]
        weight = inside * (0.65 + np.exp(-abs(d - z) / (0.025 * height))) * np.maximum(0, -c.R[2, 2])
        good = (weight > quality) & (d > 0)
        rgb[good] = tex[good]
        quality[good] = weight[good]
    valid = (quality > 0) & (yy > step * 0.5)
    report["roofDrop"] = drop
    return [_splat(v.dtype, p[valid] - UP * step * 2.5, rgb[valid], X, Y, step, step, step)]


def _source_veto(extra, cams, ops, footprint=1.0):
    """Guard source sight lines using the deepest return under each footprint."""
    pts = ops["xyz"](extra)
    ok = np.ones(len(pts), bool)
    scale = np.exp(np.maximum(extra["scale_0"], extra["scale_1"]))
    for cam in cams:
        x, y, z = ((pts - cam.C) @ cam.R.T @ cam.K.T).T
        h, w = cam.depth.shape
        ids = np.flatnonzero(ok & (z > 0) & (x >= 0) & (y >= 0) & (x < w * z) & (y < h * z))
        if not len(ids):
            continue
        i, j = (x[ids] / z[ids]).astype(int), (y[ids] / z[ids]).astype(int)
        rad = np.clip(np.ceil(footprint * scale[ids] * cam.K[0, 0] / z[ids]), 1, 9).astype(int)
        depth = np.zeros(len(ids), "f")
        for dx, dy in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]:
            val = cam.depth[(j + dy * rad).clip(0, h - 1), (i + dx * rad).clip(0, w - 1)]
            np.maximum(depth, val, out=depth, where=np.isfinite(val))
        ok[ids[depth > z[ids] * 1.012]] = False
    return ok


def _protect(v, extra, cams, ops, library, limit=0.06):
    """Cull predicted splats visible from the registered image set.

    Test the combined transmittance, including photographed material. Repeat
    once to catch the second layer exposed after vetoing the first one.
    """
    if not len(extra):
        return extra
    p = ops["xyz"](extra)
    active = []
    for c in cams:
        h, w = c.depth.shape
        x, y, z = ((p - c.C) @ c.R.T @ c.K.T).T
        if np.any((z > 0) & (x > -5 * z) & (x < (w + 5) * z) & (y > -5 * z) & (y < (h + 5) * z)):
            active.append(c)
    if not active:
        return extra
    for _ in range(2):
        _, peak, _, ranges = ops["compute"](np.concatenate((v, extra)), active, library, limit=2048)
        visible = peak[len(v) :] > limit
        del ranges
        if not visible.any():
            break
        extra = extra[~visible]
        if not len(extra):
            break
    return extra


def _compress(v, ids, axes, amount):
    # Transform the covariance, not the projected image. Preserve both
    # tangent directions, including a narrow mullion aligned to the edge.
    if not len(ids):
        return
    for j in range(0, len(ids), 60000):
        subset = slice(j, j + 60000)
        ii = ids[subset]
        n = axes[subset]
        s = np.exp(np.column_stack([v[f"scale_{k}"][ii] for k in range(3)]))
        q = np.column_stack([v[f"rot_{k}"][ii] for k in [1, 2, 3, 0]])
        r = Rotation.from_quat(q).as_matrix()
        a = r * s[:, None, :]
        a -= amount[subset, None, None] * n[:, :, None] * (n[:, None, :] @ a)
        u, s, _ = np.linalg.svd(a)
        u[:, :, 2] *= np.sign(np.linalg.det(u))[:, None]
        qq = Rotation.from_matrix(u).as_quat()
        for k, field in enumerate([1, 2, 3, 0]):
            v[f"rot_{field}"][ii] = qq[:, k]
        for k in range(3):
            v[f"scale_{k}"][ii] = np.log(np.maximum(s[:, k], 1e-10))


def refine_geometry(v, cams, ops):
    """Use consistent MVS normals and projected discontinuities as independent priors."""
    p = ops["xyz"](v)
    radii = np.exp(np.column_stack([v[f"scale_{k}"] for k in range(3)])).max(1)
    free = np.zeros(len(v), "i2")
    hit = free.copy()
    steps = free.copy()
    normals = np.zeros((len(v), 3), "f")
    votes = normals.copy()
    for cam in cams:
        h, w = cam.depth.shape
        x, y, z = ((p - cam.C) @ cam.R.T @ cam.K.T).T
        ids = np.flatnonzero((z > 0) & (x > 0) & (y > 0) & (x < w * z) & (y < h * z))
        if not len(ids):
            continue
        d = z[ids]
        i = np.minimum((x[ids] / d).astype("i"), w - 1)
        j = np.minimum((y[ids] / d).astype("i"), h - 1)
        ref = cam.depth[j, i]
        valid = (ref > 0) & np.isfinite(ref)
        free[ids] += valid & (ref > d * 1.022)
        ok = valid & (np.abs(ref - d) < 0.009 * d)
        n = cam.normals[:, j[ok], i[ok]].T @ cam.R
        good = np.isfinite(n).all(1) & (np.abs(np.linalg.norm(n, axis=1) - 1) < 0.04)
        sel = ids[ok][good]
        hit[sel] += 1
        normals[sel] += n[good]
        # Unproject the screen-space direction of the far-side step. A
        # projected ellipse elongated along the edge need not be shortened.
        radius = np.clip(np.ceil(1.7 * radii[ids] * cam.K[0, 0] / d), 1, 25).astype("i")
        g = np.zeros((len(ids), 2), "f")
        for ax in range(2):
            for sign in [-1, 1]:
                vals = cam.depth[
                    (j + sign * ax * radius).clip(0, h - 1), (i + sign * (1 - ax) * radius).clip(0, w - 1)
                ]
                g[:, ax] += sign * ((vals > d * 1.035) & np.isfinite(vals))
        pick = (g != 0).any(1) & (~valid | (ref >= d * 0.982))
        ix = ids[pick]
        steps[ix] += 1
        ray = np.stack([(i[pick] - cam.K[0, 2]) / cam.K[0, 0], (j[pick] - cam.K[1, 2]) / cam.K[1, 1]], 1)
        votes[ix] += np.column_stack((g[pick], -(ray * g[pick]).sum(1))) @ cam.R
    mag = np.linalg.norm(normals, axis=1)
    coherent = (hit >= 2) & (mag > hit * 0.94)
    edge_mag = np.linalg.norm(votes, axis=1)
    edge = (steps >= 2) & (edge_mag > 0.62 * steps) & (steps * 2 >= hit)
    normals /= np.maximum(mag[:, None], 1e-6)
    votes /= np.maximum(edge_mag[:, None], 1e-6)
    strong = coherent & (~edge) & (steps > 0) & (radii > np.median(radii))
    ix = np.flatnonzero(strong)
    _compress(v, ix, normals[ix], np.full(len(ix), 0.10))
    ix = np.flatnonzero(edge)
    _compress(v, ix, votes[ix], np.where(hit[ix] > 1, 0.085, 0.165))
    unsupported = (free >= 2) & (hit == 0)
    v["opacity"][unsupported] -= 0.25
    v["opacity"][edge & ~unsupported] += 0.11
    return {
        "planeConstrained": int(strong.sum()),
        "edgeConstrained": int(edge.sum()),
        "freeSpace": int(unsupported.sum()),
    }


def _guard_rear(v, blocks, report, cams, ops, library):
    surface = blocks[0]
    # Rays to a back-facing wall cross the solid before reaching it.
    # Resolve the grazing silhouette by actual alpha compositing. A
    # far MVS return at the roof silhouette alone can punch false holes.
    others = np.concatenate(blocks[1:])
    ok = _source_veto(others, cams, ops, 1.65)
    extra = np.concatenate([surface, others[ok]])
    keep = _protect(v, extra, cams, ops, library, 0.025)
    report["rawSamples"] = int(len(surface) + len(others))
    report["depthRejected"] = int((~ok).sum())
    report["visibilityRejected"] = len(extra) - len(keep)
    # A shallow interior return closes narrow cracks left by exterior
    # silhouette rejection. It has to pass the same source-view test.
    from scipy.spatial import cKDTree

    if len(keep):
        delta = report["floor"] * 0.08
        a, b, _, _ = np.array(report["corners"])
        n = np.cross(UP, b - a) / report["span"]
        if (np.mean([c.C for c in cams], axis=0) - a) @ n < 0:
            n = -n
        missing = cKDTree(ops["xyz"](keep)).query(ops["xyz"](surface), workers=1)[0] > delta * 0.1
        inside = surface[missing].copy()
        for k, axis in enumerate("xyz"):
            inside[axis] += delta * n[k]
            inside[f"f_dc_{k}"] = inside[f"f_dc_{k}"] * 0.93 - 0.07 / 0.28209479177387814 * 0.5
        inside = _protect(v, inside, cams, ops, library, 0.016)
        report["recessSamples"] = len(inside)
        keep = np.concatenate([keep, inside])
    return keep


def refine(vertices, stats, cameras, folder, library, ops, observed):
    """Return the source-based model, a separate hypothesis block, and provenance."""
    ops["validate_inputs"](vertices, cameras)
    v = vertices.copy()
    details = refine_geometry(v, cameras, ops)
    extra = np.empty(0, dtype=v.dtype)
    guided = stats.get("detected", {}).get("surfaces", [])
    if guided and (not stats.get("strict") or stats.get("sourceSamples", 0)):
        _, peak, _, _ = ops["compute"](vertices, cameras, library, limit=1280)
        trusted = peak > 0.12
        v[trusted] = vertices[trusted]
        details["sourceProtected"] = int(trusted.sum())
        observed["refine_outlines"](v, stats["detected"], cameras, folder, library, ops, iterations=8)
        details["localPasses"] = 8
    else:
        ops["_adjust"](v, cameras, folder, library, iterations=2, width=1512, threads=4)
        details.update(refitWidth=1512, refitPasses=2)
        details.update(observed["fit_detail"](v, cameras, folder, library, ops, weight=0.18))
    if guided:
        blocks, report = _guided(v, stats, cameras, folder)
        if report:
            blocks += _roof_insert(v, stats, cameras, folder, report)
            # The hypothetical rim must never change the base colour, scales or opacity.
            extra = _guard_rear(v, blocks, report, cameras, ops, library)
            details["rear"] = report
    details.update(observed=len(v), inferred=len(extra))
    return v, extra, details


def assemble_hypotheses(rear, projected, direct, estimated, cameras, ops, details):
    """Keep a fixed order and report exactly which range each hypothesis occupies.

    All inputs are separate from the trained base. Check footprint conflicts
    across views even for a source pixel with no depth of its own.
    """
    pieces = [rear]
    ranges = {"architecture": [0, len(rear)]}
    vetoes = {}
    first = len(rear)
    for name, block in (("singleViewFacade", projected), ("singleViewMargin", direct),
                        ("estimatedMargin", estimated)):
        if block.dtype != rear.dtype:
            raise ValueError("Visual layers must share a vertex layout")
        keep = _source_veto(block, cameras, ops) if len(block) else np.zeros(0, bool)
        pieces.append(block[keep])
        last = first + len(pieces[-1])
        ranges[name] = [first, last]
        vetoes[name] = len(block) - len(pieces[-1])
        first = last
    details.update(inferred=first, inferredRanges=ranges, footprintRejected=vetoes)
    return np.concatenate(pieces)


def save_layers(out, base, extra, details):
    """Explicit opt-in deliverable. Never write any estimates to surface.bin."""
    from plyfile import PlyData, PlyElement

    if (
        base.dtype != extra.dtype
        or not len(base)
        or (len(base), len(extra)) != (details["observed"], details["inferred"])
    ):
        raise ValueError("Layer counts or vertex layouts disagree")
    for name, block in [("observed", base), ("inferred", extra)]:
        if not len(block):
            continue
        if not all(np.isfinite(block[k]).all() for k in block.dtype.names):
            raise ValueError("Non-finite layer data")
        PlyData([PlyElement.describe(block, "vertex")], text=False).write(out / (name + ".ply"))
    return dict(
        details,
        observedFile="observed.ply",
        inferredFile="inferred.ply" if len(extra) else None,
        combinedOrder=["observed", "inferred"] if len(extra) else ["observed"],
        useForMeasurement=False,
        qualification="Visual hypotheses only. Single-view depths, margins and unseen window layouts are unverified."
        if len(extra)
        else "No structural hypothesis passed the evidence checks.",
    )
