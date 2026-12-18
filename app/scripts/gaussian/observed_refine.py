"""Retain photographed surfaces and correct under-constrained Gaussian sight lines."""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


def _dirs(cam, uv):
    return np.column_stack([uv, np.ones(len(uv))]) @ np.linalg.inv(cam.K).T @ cam.R


def _project(cam, points):
    m = (points - cam.C) @ cam.R.T @ cam.K.T
    return m[:, :2] / np.maximum(1.0e-6, m[:, 2:]), m[:, 2]


_DEPTH_TOL = 0.006
_MAX_COS = np.cos(np.deg2rad(2))


def _pixel_depth(cam, points):
    """Look up the original depth at the calibrated pixel, without resizing."""
    uv, z = _project(cam, points)
    h, w = cam.depth.shape
    inside = (z > 0) & ((uv >= 0) & (uv < (w, h))).all(1)
    x, y = uv[inside].astype(int).T
    d = np.zeros(len(z), "f")
    d[inside] = cam.depth[y, x]
    known = np.isfinite(d) & (d > 0)
    same = known & (abs(d - z) <= _DEPTH_TOL * z)
    return inside, same, known & ~same, d, z


def _evidence(source, points, cameras):
    """Require a matching source depth and a second independent direction.

    An occluding foreground in another view is neither support nor a veto.
    In the source it invalidates the sampled colour. Any return through the
    proposed surface to a farther depth rules out even a visual projection.
    """
    inside, source_hit, mismatch, _, _ = _pixel_depth(source, points)
    veto = ~inside | mismatch
    supported = np.zeros(len(points), bool)
    rays = points - source.C
    lengths = np.linalg.norm(rays, axis=1)
    for other in cameras:
        if other is source:
            continue
        _, hit, mismatch, d, z = _pixel_depth(other, points)
        veto |= mismatch & (d > z)
        if other.name == source.name or np.linalg.norm(other.C - source.C) < 1.0e-6:
            continue
        check = np.flatnonzero(hit & source_hit & ~supported & ~veto)
        if not len(check):
            continue
        alt = points[check] - other.C
        dot = np.abs(np.einsum("ij,ij->i", rays[check], alt))
        supported[check] = dot < _MAX_COS * lengths[check] * np.linalg.norm(alt, axis=1)
    return supported & ~veto, veto


def _retire(cam, accepted, original, owners, mask):
    """Only replace the same visible sheet under an accepted sample pixel."""
    uv, z = _project(cam, accepted)
    h, w = mask.shape
    seen = (z > 0) & ((uv >= 0) & (uv < (w, h))).all(1)
    x, y = uv[seen].astype(int).T
    cover = np.full(mask.shape, np.inf, "f")
    np.minimum.at(cover, (y, x), z[seen])
    uv, z = _project(cam, original[owners])
    inside = (z > 0) & ((uv >= 0) & (uv < (w, h))).all(1)
    x, y = uv[inside].astype(int).T
    d, ref, old = cover[y, x], cam.depth[y, x], z[inside]
    valid = (mask[y, x] != 0) & np.isfinite(d) & np.isfinite(ref) & (ref > 0)
    valid &= (abs(ref - old) <= _DEPTH_TOL * old) & (abs(d - old) <= _DEPTH_TOL * old)
    valid &= abs(d - ref) <= _DEPTH_TOL * ref
    return owners[inside][valid]


def _directional(v, p, owner, dominance, cameras, agree, ops):
    # Conserve the observed RGB exactly in the best view. Remove the unconstrained
    # part of an angular extrapolation, rather than replacing DC by a spatial mean.
    ids = np.flatnonzero((dominance > 0.78) & (agree < 2))
    if not len(ids):
        return 0
    d = p[ids] - np.stack([c.C for c in cameras])[owner[ids]]
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1.0e-6)
    y = ops["harmonics"](d)
    t = np.clip((dominance[ids] - 0.78) / 0.19, 0, 1)
    for j in range(3):
        keys = [f"f_rest_{8 * j + k}" for k in range(8)]
        old = np.column_stack([v[k][ids] for k in keys])
        v[f"f_dc_{j}"][ids] += (old * y).sum(1) * t / ops["SH0"]
        for key in keys:
            v[key][ids] *= 1 - t
    return len(ids)


def _nearby_hit(cam, p):
    # A smooth depth neighbourhood in this image is only a proposal.
    uv, z = _project(cam, p)
    h, w = cam.depth.shape
    if min(h, w) < 5:
        return np.ones(len(p), "f")
    inside = (z > 0) & (uv[:, 0] >= 2) & (uv[:, 1] >= 2) & (uv[:, 0] < w - 2) & (uv[:, 1] < h - 2)
    ij = np.where(inside[:, None], uv, 2.0).astype(int)
    x, y = ij.T
    taps = np.stack([cam.depth[y + dy, x + dx] for dy, dx in [(0, 0), (-2, 0), (2, 0), (0, -2), (0, 2)]])
    depth = np.median(taps, axis=0)
    ok = (
        inside
        & (depth > 0)
        & np.isfinite(depth)
        & (np.sum(np.abs(taps - depth) < depth * 0.006, axis=0) >= 4)
    )
    ratio = np.ones(len(p), "f")
    ratio[ok] = depth[ok] / z[ok]
    return ratio


def condition(vertices, cameras, visibility, ops, *, strict=False):
    v = vertices.copy()
    p = ops["xyz"](v)
    agree, _ = ops["votes"](p, cameras)
    owner, peak, total, _ = visibility
    dom = peak / np.maximum(total, 1.0e-8)
    spans = np.diff(np.percentile(p[:, :2], [1, 99], axis=0), axis=0)[0]
    step = spans.max() / 500
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Degenerate aerial scene")
    centers = np.stack([c.C for c in cameras])
    scale = np.exp(np.column_stack([v["scale_" + str(j)] for j in range(3)]))
    major = np.max(scale, axis=1)
    ids = np.flatnonzero((dom > 0.995) & (agree < 2) & (peak > 0.005))
    shift = np.ones(len(ids), "f")
    for k, cam in enumerate(cameras):
        sel = np.flatnonzero(owner[ids] == k)
        if len(sel):
            shift[sel] = _nearby_hit(cam, p[ids[sel]])
    rays = p[ids] - centers[owner[ids]]
    trial = centers[owner[ids]] + rays * shift[:, None]
    support, conflicts = ops["votes"](trial, cameras)
    accepted = (support >= 2) & (conflicts == 0) & (np.abs(shift - 1) < 0.22) & (np.abs(shift - 1) > 0.003)
    if strict:
        for k, cam in enumerate(cameras):
            sel = np.flatnonzero(accepted & (owner[ids] == k))
            if len(sel):
                accepted[sel] = _evidence(cam, trial[sel], cameras)[0]
    shift[~accepted] = 1.0
    moved = ids[accepted]
    p[moved] = trial[accepted]
    for j, k in enumerate("xyz"):
        v[k][moved] = p[moved, j]
    ops["update_covariance"](v, ids, rays, shift)
    other = np.flatnonzero((dom > 0.91) & (dom <= 0.995) & (agree == 0) & (major > step * 0.95))
    ops["update_covariance"](v, other, p[other] - centers[owner[other]], np.ones(len(other)))
    sizes = np.sort(np.exp(np.column_stack([v["scale_" + str(i)] for i in range(3)])), axis=1)
    cap = np.maximum(sizes[:, 1] * 4.2, step * 0.96)
    cap = np.where(agree == 0, np.minimum(step * 2.5, cap), np.maximum(step * 2.5, cap))
    cap = np.where(agree >= 2, np.maximum(sizes[:, 1] * 6.0, step * 3.5), cap)
    cap = np.maximum(cap, 0.74 * sizes[:, 2])
    logcap = np.log(cap)
    for j in range(3):
        np.minimum(v[f"scale_{j}"], logcap, out=v[f"scale_{j}"])
    count = _directional(v, p, owner, dom, cameras, agree, ops)
    # Reject isolated subterranean copies, e.g. repeating features on the
    # roof mistaken for the disparity of a much more distant surface.
    qlo, qmid, qhi = np.percentile(p[agree >= 2, 2] if (agree >= 2).any() else p[:, 2], [2, 50, 98])
    threshold = max(0.52 * (qhi - qlo), 0.22 * abs(np.median(centers[:, 2]) - qmid))
    deep = (p[:, 2] < qlo - threshold) & ((peak < 0.18) | (p[:, 2] < qlo - 3 * threshold))
    reject = deep | ((agree == 0) & (peak < 0.008))
    v["opacity"][reject] = -14.0
    stats = {
        "input": len(vertices),
        "suppressed": int(reject.sum()),
        "subsurface": int(deep.sum()),
        "stereoSnapped": len(moved),
        "compressed": len(ids) + len(other),
        "limited": int((sizes[:, 2] > cap).sum()),
        "directional": count,
    }
    return v, stats


def subdivide(v):
    lengths = np.exp(np.column_stack([v["scale_" + str(i)] for i in range(3)]))
    major_idx = lengths.argmax(1)
    sizes = np.sort(lengths, axis=1)
    selected = (
        (sizes[:, 2] > sizes[:, 1] * 3.2)
        & (sizes[:, 2] >= np.percentile(sizes[:, 2], 92))
        & (v["opacity"] > -3.5)
    )
    if not selected.any():
        return v, 0
    src = v[selected]
    major_idx = major_idx[selected]
    scale = sizes[selected, 2]
    R = Rotation.from_quat(np.column_stack([src["rot_" + str(j)] for j in (1, 2, 3, 0)])).as_matrix()
    axis = R[np.arange(len(src)), :, major_idx] * scale[:, None]
    prob = 1 / (1 + np.exp(-src["opacity"]))
    for j in range(3):
        src["scale_" + str(j)][major_idx == j] += np.log(0.47)
    blocks = [v[~selected]]
    for alpha, offset in [(0.45, -1.22), (0.954, 0), (0.45, 1.22)]:
        part = src.copy()
        a = prob * alpha
        part["opacity"] = np.log(a / (1 - a))
        for j, key in enumerate("xyz"):
            part[key] += axis[:, j] * offset
        blocks.append(part)
    return np.concatenate(blocks), len(src)


def _pixel_mask(cam, polygon):
    h, w = cam.depth.shape
    verts = np.asarray(polygon, float)
    if (
        verts.ndim != 2
        or verts.shape[1] != 2
        or len(verts) < 3
        or not np.isfinite(verts).all()
        or np.any(verts < 0)
        or np.any(verts > [w, h])
    ):
        raise ValueError("Outline is outside its calibrated source photo")
    return cv2.fillPoly(np.zeros((h, w), np.uint8), [np.rint(verts).astype("i4")], 1)


def _level(cameras, boxes):
    # Estimate each horizontal datum from a small observed roof/ledge region.
    # Use the strongest depth mode per camera, then a consensus across cameras.
    if not boxes:
        raise ValueError("Missing height region")
    levels = []
    for name, x0, y0, x1, y1 in boxes:
        cam = cameras[name]
        h, w = cam.depth.shape
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError("Invalid height region")
        dy, dx = np.where(cam.depth[y0:y1, x0:x1] > 0)
        x, y = dx + x0, dy + y0
        d = cam.depth[y, x]
        z = cam.C[2] + _dirs(cam, np.column_stack([x + 0.5, y + 0.5]))[:, 2] * d
        z = z[np.isfinite(z)]
        if len(z) < 20:
            raise ValueError("Insufficient depth for an image constraint")
        band = max(0.0015 * abs(np.median(z) - cam.C[2]), 1.0e-6)
        bins, count = np.unique(np.rint(z / band), return_counts=True)
        cluster = z[np.abs(z - bins[count.argmax()] * band) < band * 1.65]
        if len(cluster) < max(15, len(z) * 0.08):
            raise ValueError("Ambiguous roof height")
        levels.append(float(np.median(cluster)))
    if not levels or np.ptp(levels) > max(band * 5, 1.0e-5):
        raise ValueError("Inconsistent height references")
    return float(np.median(levels))


def _plane(cam, level, edge):
    if edge is None:
        return np.array([0.0, 0.0, 1.0]), level
    if np.shape(edge) != (2, 2):
        raise ValueError("Expected two roof endpoints")
    rays = _dirs(cam, np.asarray(edge))
    if (np.abs(rays[:, 2]) < 1.0e-6).any() or ((level - cam.C[2]) * rays[:, 2] <= 0).any():
        raise ValueError("Roof edge is behind camera")
    ab = cam.C + rays * ((level - cam.C[2]) / rays[:, 2:3])
    direction = ab[1] - ab[0]
    n = np.array([direction[1], -direction[0], 0.0])
    length = np.linalg.norm(n)
    if not np.isfinite(length) or length < 1.0e-6:
        raise ValueError("Roof edge must have distinct endpoints")
    n /= length
    return n, float(n @ ab[0])


def _lift(cam, uv, n, offset):
    d = _dirs(cam, uv)
    denom = d @ n
    if (np.abs(denom) < 1.0e-6).any():
        raise ValueError("Grazing plane")
    distance = (offset - n @ cam.C) / denom
    if not np.isfinite(distance).all() or (distance <= 0).any():
        raise ValueError("Surface is behind the camera")
    return cam.C + d * distance[:, None]


def _sample(dtype, p, dx, dy, rgb, ops):
    # Tangent covariance is the differential of the calibrated source pixel
    # projected on the surface. No triangles are created across mask edges.
    v = ops["support"](dtype, p, rgb, [1.0, 1.0], 1.0, 0.963)
    axes, sigma, _ = np.linalg.svd(np.stack([dx, dy], axis=2), full_matrices=False)
    normal = np.cross(axes[:, :, 0], axes[:, :, 1])
    rotation = np.concatenate([axes, normal[:, :, None]], axis=2)
    q = Rotation.from_matrix(rotation).as_quat()
    for j, key in enumerate([1, 2, 3, 0]):
        v[f"rot_{key}"] = q[:, j]
    for j in range(2):
        v[f"scale_{j}"] = np.log(np.maximum(sigma[:, j] * 0.71, 1.0e-7))
    v["scale_2"] = np.log(np.maximum(sigma[:, 1] * 0.11, 1.0e-7))
    return v


def constrain(v, cameras, folder, visibility, ops, guide, originals=None, *, estimated_heights=None, strict=False):
    names = {cam.name: cam for cam in cameras}
    levels = estimated_heights
    if levels is None:
        levels = {key: _level(names, boxes) for key, boxes in guide["levels"].items()}
    if any(not np.isfinite(levels.get(section["level"], np.nan)) for section in guide["surfaces"]):
        raise ValueError("Missing or invalid surface elevation")
    owner = visibility[0]
    p = ops["xyz"](v)
    masks = {}
    parts = []
    projected_parts = []
    drop = np.zeros(len(v), bool)
    index = {cam.name: i for i, cam in enumerate(cameras)}
    counts = []
    raw_stats = {}
    for section in guide["surfaces"]:
        cam = names[section["photo"]]
        if list(cam.depth.shape[::-1]) != guide["size"]:
            raise ValueError("Source dimensions do not match outlines")
        mask = _pixel_mask(cam, section["outline"])
        n, d = _plane(cam, levels[section["level"]], section.get("edge"))
        stride = float(section.get("spacing", 1.55))
        if not 0.45 <= stride <= 4:
            raise ValueError("Bad image spacing")
        y, x = np.where(mask)
        if not len(x):
            raise ValueError("Empty outline")
        xx, yy = np.meshgrid(
            np.arange(x.min() + 0.5, x.max() + 1, stride), np.arange(y.min() + 0.5, y.max() + 1, stride)
        )
        uv = np.c_[xx.ravel(), yy.ravel()]
        uv = uv[mask[uv[:, 1].astype(int), uv[:, 0].astype(int)] != 0]
        pos = _lift(cam, uv, n, d)
        dx = _lift(cam, uv + [stride * 0.5, 0], n, d) - _lift(cam, uv - [stride * 0.5, 0], n, d)
        dy = _lift(cam, uv + [0, stride * 0.5], n, d) - _lift(cam, uv - [0, stride * 0.5], n, d)
        with Image.open(folder / cam.name) as f:
            img = np.asarray(f.convert("RGB"))
        if img.shape[:2] != cam.depth.shape:
            raise ValueError("Expected calibrated source dimensions")
        if originals and section.get("original"):
            with Image.open(originals / cam.name) as f:
                high = np.asarray(f.convert("RGB"))
            rgb, err = _registered_crop(img, high, xx, yy)
            raw_stats[cam.name] = err
        else:
            rgb = cv2.remap(
                img,
                (xx - 0.5).astype("f"),
                (yy - 0.5).astype("f"),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
        rgb = rgb[mask[yy.astype(int), xx.astype(int)] != 0] / 255.0
        stereo_count = 0
        if "paired" in section:
            other = names[section["paired"]]
            with Image.open(folder / other.name) as f:
                ref = np.asarray(f.convert("RGB"))
            if other is cam or section.get("edge") is not None or ref.shape[:2] != other.depth.shape:
                raise ValueError(
                    "Stereo matching requires a calibrated second view and a horizontal surface"
                )
            depth, valid = _stereo_strip(cam, other, img, ref, mask, d, uv)
            proposal = cam.C + _dirs(cam, uv) * depth[:, None]
            pos = np.where(valid[:, None], proposal, pos) if strict else proposal
            stereo_count = int(valid.sum())
        if strict:
            good, veto = _evidence(cam, pos, cameras)
            # Rendered depth can veto borrowed foreground colours. It can
            # never supply a second depth vote or validate a replacement.
            if len(visibility) > 3 and visibility[3] is not None and len(visibility[3]) > index[cam.name]:
                front = visibility[3][index[cam.name]]
                x, y = (uv * np.array(front.shape[::-1]) / guide["size"]).astype(int).T
                nearest = front[y, x]
                z = (pos - cam.C) @ cam.R[2]
                hidden = (nearest > 0) & (nearest < 0.98 * z)
                good &= ~hidden
                veto |= hidden
            uncertain = ~good & ~veto
            if uncertain.any():
                projected_parts.append(
                    _sample(v.dtype, pos[uncertain], dx[uncertain], dy[uncertain], rgb[uncertain], ops)
                )
            if good.any():
                accepted = pos[good]
                parts.append(_sample(v.dtype, accepted, dx[good], dy[good], rgb[good], ops))
                views = [(cam, mask)]
                if "paired" in section:
                    views.append((other, _pixel_mask(other, section["pairedOutline"])))
                for view, area in views:
                    owners = np.flatnonzero(owner == index[view.name])
                    old = _retire(view, accepted, p, owners, area)
                    if len(old):
                        # Do not retire a silhouette neighbour whose parallax
                        # maps it to an unverified pixel in the second view.
                        confirmed, _ = _evidence(view, p[old], cameras)
                        drop[old[confirmed]] = True
            counts.append(dict(photo=cam.name, section=section["label"], stereo=stereo_count,
                               accepted=int(good.sum()), twoDepth=int(good.sum()),
                               projected=int(uncertain.sum()), conflicts=int(veto.sum())))
            continue
        if "paired" in section:
            # A second calibrated observation resolves the brightness at
            # seams without changing foreground/background ownership.
            xy, _ = _project(other, pos)
            uu, vv = np.nonzero(mask[yy.astype(int), xx.astype(int)] != 0)
            mapping = np.zeros((*xx.shape, 2), "f")
            mapping[uu, vv] = xy - 0.5
            alt = cv2.remap(ref, mapping, None, cv2.INTER_CUBIC)[uu, vv] / 255.0
            same = valid & (np.abs(rgb - alt).max(1) < 0.13)
            rgb[same] = 0.6 * rgb[same] + 0.4 * alt[same]
            # Only remove the second-view layer where both images see the same surface.
            cam_mask = _pixel_mask(other, section["pairedOutline"])
            projected, _ = _project(other, pos)
            xy = np.floor(projected).astype(int)
            h, w = cam_mask.shape
            xy = xy[((xy >= 0) & (xy < [w, h])).all(axis=1)]
            coverage = np.zeros_like(cam_mask)
            coverage[xy[:, 1], xy[:, 0]] = 1
            masks[other.name] = np.maximum(
                masks.get(other.name, 0), cv2.dilate(coverage, np.ones((3, 3), "u1")) & cam_mask
            )
        support, conflicts = ops["votes"](pos, cameras)
        good = (conflicts < 2) | (support >= 2)
        if "paired" in section:
            good |= valid
        if not good.any():
            raise ValueError("All outline samples conflict with measured depths")
        parts.append(_sample(v.dtype, pos[good], dx[good], dy[good], rgb[good], ops))
        counts.append(
            {
                "photo": cam.name,
                "section": section["label"],
                "accepted": int(good.sum()),
                "stereo": stereo_count,
                "twoDepth": int(((support >= 2) & good).sum()),
                "conflicts": int((~good).sum()),
            }
        )
        masks[cam.name] = np.maximum(masks.get(cam.name, 0), mask)
    # Retire the old layer seen in the traced image, not every point inside
    # its viewing cone. Retain points mainly responsible for other views.
    for idx, cam in enumerate(cameras):
        if cam.name not in masks:
            continue
        mask = masks[cam.name]
        ids = np.flatnonzero(owner == idx)
        uv, z = _project(cam, p[ids])
        h, w = mask.shape
        within = (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < w) & (uv[:, 1] < h) & (z > 0)
        ids = ids[within]
        x, y = uv[within].astype(int).T
        drop[ids] = mask[y, x] > 0
    result = np.concatenate([v[~drop], *parts])
    stats = {
        "originalRegistrationPx": raw_stats,
        "levels": levels,
        "sections": counts,
        "retired": int(drop.sum()),
        "sourceSamples": sum(map(len, parts)),
    }
    if strict:
        projected = np.concatenate(projected_parts) if projected_parts else v[:0].copy()
        stats["projectedSamples"] = len(projected)
        return result, stats, projected
    return result, stats


def detail(v, cameras, folder, library, ops, width=1440, threads=4, *, strict=False):
    """Resample insufficient opacity on existing surfaces, always from a photograph.

    The final depth of a fading ray is a poor estimate at discontinuities.
    Use the local robust depth, and an independent map for a missing tail.
    """
    observe = ops["_native"](library)
    fields = list("xyz") + ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    ix = ops["_offsets"](v, fields)
    lo, md, hi = np.percentile(v["z"], [3, 50, 97])

    def sample(cam):
        h, w, K = ops["projected"](cam, width)
        params = np.r_[cam.R.ravel(), cam.C, K[0, 0], K[1, 1], K[0, 2], K[1, 2]].astype("d")
        depth = np.zeros((h, w), "f")
        T = np.ones_like(depth)
        mass = np.zeros(len(v), "f")
        result = observe(
            v.ctypes.data,
            len(v),
            v.dtype.itemsize // 4,
            ix.ctypes.data,
            params.ctypes.data,
            w,
            h,
            mass.ctypes.data,
            depth.ctypes.data,
            T.ctypes.data,
            None,
            None,
        )
        if result < 0:
            raise RuntimeError("Surface visibility failed")
        # Select sparse maxima of the measured transmission rather than
        # constructing a dense layer behind the model.
        pooled = cv2.dilate(T, np.ones((3, 3), "u1"))
        y, x = np.where((T >= pooled) & (T > 0.011) & (T < 0.7))
        limit = max(500, 365000 // len(cameras))
        if len(x) > limit:
            take = np.argpartition(T[y, x], -limit)[-limit:]
            y, x = y[take], x[take]
        if not len(x):
            return v[:0]
        med = cv2.medianBlur(depth, 3)[y, x]
        d = depth[y, x]
        if strict:
            height, width0 = cam.depth.shape
            sx, sy = (x + 0.5) * width0 / w, (y + 0.5) * height / h
            ref = cam.depth[sy.astype(int), sx.astype(int)]
        else:
            original = cv2.resize(cam.depth, (w, h), interpolation=cv2.INTER_NEAREST)
            ref = original[y, x]
        use = (ref > 0) & np.isfinite(ref) & (np.abs(ref - med) < 0.014 * med)
        same = (med > 0) & (np.abs(d - med) < 0.012 * med)
        ok = (use & same) if strict else (use | same)
        z = ref[ok] if strict else np.maximum(d, np.maximum(med, np.where(use, ref, 0.0)))[ok]
        x, y = x[ok], y[ok]
        if not len(x):
            return v[:0]
        dirs = np.column_stack([x + 0.5, y + 0.5, np.ones(len(x))]) @ np.linalg.inv(K).T @ cam.R
        pitch = z / K[0, 0]
        p = cam.C + dirs * (z if strict else z + 5.0 * pitch)[:, None]
        if strict:
            confirmed, _ = _evidence(cam, p, cameras)
            if not confirmed.any():
                return v[:0]
            p, pitch = p[confirmed], pitch[confirmed]
        with Image.open(folder / cam.name) as f:
            image = np.asarray(f.convert("RGB"))
            if strict:
                rgb = image[sy[ok][confirmed].astype(int), sx[ok][confirmed].astype(int)] / 255.0
            else:
                rgb = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)[y, x] / 255.0
        out = ops["support"](v.dtype, p, rgb, [pitch * 2.05, pitch * 2.05], pitch * 0.24, 0.96)
        q = Rotation.from_matrix(cam.R.T).as_quat()
        for i, key in enumerate([1, 2, 3, 0]):
            out[f"rot_{key}"] = q[i]
        return out[p[:, 2] >= lo - max(hi - lo, 0.35 * abs(cam.C[2] - md))]

    with ThreadPoolExecutor(threads) as pool:
        blocks = list(pool.map(sample, cameras))
    return np.concatenate([v, *blocks]), sum(map(len, blocks))


def _registered_crop(image, original, xx, yy):
    """Recover high-frequency input samples after fitting residual lens warp."""
    h, w = image.shape[:2]
    a = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    b = cv2.resize(cv2.cvtColor(original, cv2.COLOR_RGB2GRAY), (w, h), interpolation=cv2.INTER_AREA)
    pts = cv2.goodFeaturesToTrack(a, 5000, 0.001, 8)
    if pts is None or len(pts) < 80:
        raise ValueError("Insufficient image features")
    other, ok, err = cv2.calcOpticalFlowPyrLK(a, b, pts, None, winSize=(19, 19))
    idx = (ok[:, 0] > 0) & (err[:, 0] < 7)
    uv = pts[idx, 0]
    delta = other[idx, 0] - uv
    if len(uv) < 80:
        raise ValueError("Cannot register full resolution original")

    def basis(uv):
        x = (uv - [(w - 1) / 2, (h - 1) / 2]) / (0.5 * w)
        r = (x * x).sum(axis=1, keepdims=True)
        return np.column_stack([np.ones(len(x)), x, x * r, x * r * r])

    A = basis(uv)
    keep = np.arange(len(uv)) % 5 != 0
    train = keep.copy()
    for i in range(3):
        if keep.sum() < 50:
            raise ValueError("Unstable full resolution mapping")
        C = np.linalg.lstsq(A[keep], delta[keep], rcond=None)[0]
        residual = np.linalg.norm(delta - A @ C, axis=1)
        keep = train & (residual < 0.4)
    p90 = float(np.percentile(residual[~train], 90))
    if not np.isfinite(p90) or p90 > 0.35:
        raise ValueError("Full resolution photo does not align")
    target = np.column_stack([xx.ravel(), yy.ravel()])
    target += basis(target - 0.5) @ C
    coords = target * [original.shape[1] / w, original.shape[0] / h] - 0.5
    mapped = cv2.remap(
        original,
        coords.astype("f").reshape(*xx.shape, 2),
        None,
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return mapped, p90


def _stereo_strip(cam, other, source, target, mask, height, uv):
    """Sweep parallel surfaces across an annotated narrow depth interval."""
    y, x = np.where(mask)
    left, top = max(0, x.min() - 6), max(0, y.min() - 6)
    right, bottom = min(mask.shape[1], x.max() + 7), min(mask.shape[0], y.max() + 7)
    sy, sx = np.mgrid[top:bottom, left:right]
    pix = np.stack([sx + 0.5, sy + 0.5, np.ones_like(sy)], axis=2).astype("f")
    # Project the source ray via the inverse plane homography into the other view.
    rays = pix @ np.linalg.inv(cam.K).T @ cam.R
    d = rays @ other.R.T @ other.K.T
    t = other.K @ other.R @ (cam.C - other.C)
    a = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)[top:bottom, left:right].astype("f")
    b = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY).astype("f")

    def smooth(x):
        return cv2.boxFilter(x, -1, (7, 7))

    base = a - smooth(a)
    ref = cam.depth[top:bottom, left:right]
    alt = cam.C[2] + rays[:, :, 2] * ref
    scale = abs(height - cam.C[2])
    dz = np.arange(-7, 18) * scale * 0.00135
    costs = []
    for gap in dz:
        z = (height + gap - cam.C[2]) / rays[:, :, 2]
        h = d * z[:, :, None] + t
        pos = (h[:, :, :2] / np.maximum(h[:, :, 2:], 1.0e-5) - 0.5).astype("f")
        aligned = cv2.remap(b, pos, None, cv2.INTER_LINEAR)
        diff = aligned - a
        high = (aligned - smooth(aligned)) - base
        penalty = smooth(np.minimum(np.abs(diff), 35.0) * 0.46 + np.minimum(np.abs(high), 18.0))
        prior = np.minimum(np.abs(alt - height - gap) / scale * 110, 1.5)
        valid = (
            (h[:, :, 2] > 0)
            & (pos[:, :, 0] >= 0)
            & (pos[:, :, 0] < b.shape[1] - 1)
            & (pos[:, :, 1] >= 0)
            & (pos[:, :, 1] < b.shape[0] - 1)
        )
        costs.append(np.where(valid, penalty + prior + abs(gap) / scale * 27, 1.0e5))
    costs = np.stack(costs)
    ix = costs.argmin(0)
    best = costs.min(0)
    delta = dz[ix].astype("f")
    # Sub-pixel interpolation of the matching minimum.
    row, col = np.indices(ix.shape)
    minus = costs[np.maximum(0, ix - 1), row, col]
    plus = costs[np.minimum(len(dz) - 1, ix + 1), row, col]
    delta += np.clip(0.5 * (minus - plus) / np.maximum(0.02, plus + minus - 2 * best), -0.5, 0.5) * (
        dz[1] - dz[0]
    )
    delta = cv2.medianBlur(delta, 5)
    good = (best < 11) & (ix > 0) & (ix < len(dz) - 1)
    delta = np.where(good, delta, np.where(np.abs(alt - height) < scale * 0.02, alt - height, 0.0))
    # Preserve the height discontinuity at the lip while smoothing matching jitter.
    delta = cv2.bilateralFilter(delta.astype("f"), 7, scale * 0.004, 2)
    xx, yy = uv.astype(int).T
    levels = height + delta[yy - top, xx - left]
    return (levels - cam.C[2]) / _dirs(cam, uv)[:, 2], good[yy - top, xx - left]


def refine_outlines(v, regions, cameras, folder, library, ops, iterations=7):
    # Solve for DC only using visible colour residuals at source resolution.
    ranges = regions.get("verifiedRanges")
    if ranges is not None:
        if len(ranges) != len(regions["surfaces"]) or any(
            not 0 <= start <= stop <= len(v) for start, stop in ranges
        ):
            raise ValueError("Invalid verified source ranges")
        if all(start == stop for start, stop in ranges):
            return 0
    observe = ops["_native"](library)
    fields = (
        list("xyz")
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
        + [f"f_dc_{i}" for i in range(3)]
        + [f"f_rest_{i}" for i in range(24)]
    )
    ix = ops["_offsets"](v, fields)
    p = ops["xyz"](v)
    views = []
    names = {cam.name: cam for cam in cameras}
    for i, section in enumerate(regions["surfaces"]):
        if ranges is not None:
            # Only the accepted samples of this source can receive its local
            # residual. A mixed polygon must never retint the old background.
            start, stop = ranges[i]
            if start < stop:
                views.append((names[section["photo"]], np.arange(start, stop)))
            continue
        views.append((names[section["photo"]], section["outline"]))
        if "paired" in section:
            views.append((names[section["paired"]], section["pairedOutline"]))

    def prepare(item):
        cam, line = item
        ids = line
        if ranges is None:
            mask = cv2.dilate(_pixel_mask(cam, line), np.ones((5, 5), "u1"))
            uv, d = _project(cam, p)
            H, W = mask.shape
            sel = np.flatnonzero((d > 0) & (uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < H))
            x, y = uv[sel].astype(int).T
            ids = sel[mask[y, x] > 0]
        with Image.open(folder / cam.name) as f:
            image = np.ascontiguousarray(np.asarray(f.convert("RGB")))
        if image.shape[:2] != cam.depth.shape:
            raise ValueError("Source resolution mismatch")
        K = cam.K
        params = np.r_[cam.R.ravel(), cam.C, K[0, 0], K[1, 1], K[0, 2], K[1, 2]].astype("d")
        return params, image, ids

    prepared = [prepare(item) for item in views]

    def gradient(obs):
        params, image, ids = obs
        H, W = image.shape[:2]
        t = np.ones((H, W), "f")
        grad = np.zeros((len(v), 4), "f")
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
            t.ctypes.data,
            image.ctypes.data,
            grad.ctypes.data,
        )
        if result < 0:
            raise RuntimeError("Source refinement failed")
        return grad[ids]

    with ThreadPoolExecutor(max_workers=3) as pool:
        for _ in range(iterations):
            sums = np.zeros((len(v), 4), "f")
            for (_, _, ids), g in zip(prepared, pool.map(gradient, prepared)):
                sums[ids] += g
            sel = np.flatnonzero(sums[:, 3] > 0.01)
            delta = sums[sel, :3] / (sums[sel, 3:] + 0.08)
            for j in range(3):
                v[f"f_dc_{j}"][sel] += delta[:, j].clip(-0.075, 0.075) * (1.35 / ops["SH0"])
    return len(sel)


def suppress_underground(v, cameras, ops):
    # For sites on level terrain only. Leave measured surfaces intact even in
    # the lower tail. Do this after fitting, so it cannot move the roof.
    z = v["z"]
    height = np.median([c.C[2] for c in cameras]) - np.median(z)
    if height <= 0:
        raise ValueError("Expected an aerial reconstruction in a Z-up frame")
    low = np.percentile(z, 3) - 0.027 * height
    candidates = np.flatnonzero(z < low)
    agree, _ = ops["votes"](ops["xyz"](v[candidates]), cameras)
    ids = candidates[(agree == 0) & (v["opacity"][candidates] > -14.0)]
    v["opacity"][ids] = -14.0
    return {"cutoff": float(low), "suppressed": len(ids)}


def fit_detail(v, cameras, folder, library, ops, weight=0.2):
    """Keep the coarse fit as a prior on three full-resolution DC updates."""
    fields = [f"f_dc_{i}" for i in range(3)]
    base = [v[key].copy() for key in fields]
    ops["_adjust"](v, cameras, folder, library, iterations=3, width=2048, threads=5)
    for key, initial in zip(fields, base):
        v[key] = initial + weight * (v[key] - initial)
    return {"nativePasses": 3, "nativeWidth": 2048, "nativeWeight": weight}


def refine(
    vertices,
    cameras,
    folder,
    library,
    ops,
    guide=None,
    originals=None,
    flat_ground=False,
    native_detail=False,
    *,
    estimated_heights=None,
    strict=False,
):
    """Strict mode returns (base, stats, projected) with separate single-view samples."""
    ops["validate_inputs"](vertices, cameras)
    if guide is not None:
        if not guide.get("surfaces") or not (estimated_heights or guide.get("levels")):
            raise ValueError("Expected labelled source outlines and height regions")
        if any(s.get("original") for s in guide["surfaces"]) and originals is None:
            raise ValueError("Original photos required by outline")
        if any(list(cam.depth.shape[::-1]) != guide["size"] for cam in cameras):
            raise ValueError("Source dimensions do not match outlines")
    visibility = ops["compute"](vertices, cameras, library)
    v, stats = condition(vertices, cameras, visibility, ops, strict=strict)
    if strict:
        stats.update(strict=True, projectedSamples=0, sourceSamples=0)
        projected = vertices[:0].copy()
    if guide is not None:
        result = constrain(
            v, cameras, folder, visibility, ops, guide, originals, estimated_heights=estimated_heights,
            strict=strict,
        )
        v, extra = result[:2]
        if strict:
            projected = result[2]
        stats.update(extra)
    del visibility
    if strict and guide:
        # Split the original model only. Keep verified samples on their
        # measured rays and preserve stable indices throughout all refits.
        offset = len(v) - stats["sourceSamples"]
        core, stats["subdivided"] = subdivide(v[:offset]) if offset else (v[:0], 0)
        v = np.concatenate((core, v[offset:]))
        cursor, ranges = len(core), []
        for part in stats["sections"]:
            count = part["accepted"]
            ranges.append([cursor, cursor + count])
            cursor += count
        if cursor != len(v):
            raise ValueError("Verified samples do not match the fitted model")
        stats["detected"] = dict(guide, verifiedRanges=ranges)
        guide = stats["detected"] if stats["sourceSamples"] else None
    else:
        v, stats["subdivided"] = subdivide(v)
    v, stats["photoSamples"] = detail(v, cameras, folder, library, ops, strict=strict)
    width = 1600 if guide else 1496
    ops["_adjust"](v, cameras, folder, library, iterations=5, width=width, threads=4)
    if guide:
        stats["localColors"] = refine_outlines(v, guide, cameras, folder, library, ops)
        stats["localPasses"] = 7
    if flat_ground:
        stats["flatGround"] = suppress_underground(v, cameras, ops)
    if native_detail:
        stats.update(fit_detail(v, cameras, folder, library, ops))
    expected = (
        len(vertices)
        + 2 * stats["subdivided"]
        + stats["photoSamples"]
        + stats.get("sourceSamples", 0)
        - stats.get("retired", 0)
    )
    if len(v) != expected or not all(np.isfinite(v[k]).all() for k in v.dtype.names):
        raise ValueError("Invalid photo-refined Gaussian model")
    stats.update(colorPasses=5, fitWidth=width, splats=len(v), visibilityWidth=800)
    if strict:
        if not all(np.isfinite(projected[key]).all() for key in projected.dtype.names):
            raise ValueError("Invalid single-view projection")
        return v, stats, projected
    return v, stats
