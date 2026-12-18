"""Calibrated photo stereo for metric surface picking.

Only the undistorted SfM workspace is consumed here. No map, geodetic model
or rendered depth is an input. Distances are in the reconstruction frame.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from time import monotonic

import numpy as np
from PIL import Image


@dataclass
class View:
    name: str
    center: np.ndarray
    rotation: np.ndarray
    calibration: np.ndarray
    size: tuple
    tracks: set


@dataclass
class Depth:
    pair: tuple
    center: np.ndarray
    rotation: np.ndarray
    f: float
    cx: float
    cy: float
    z: np.ndarray
    color: np.ndarray
    baseline: float


def cameras(model):
    views, xyz = {}, []
    for i, im in model.images.items():
        if im.has_pose:
            k = im.camera.calibration_matrix().copy()
            k[:2, 2] -= .5  # COLMAP centres the first pixel at (0.5, 0.5).
            views[i] = View(im.name, im.projection_center(), im.cam_from_world().rotation.matrix(),
                            k, (im.camera.width, im.camera.height), set())
    for p in model.points3D.values():
        if p.error > 2.5 or p.track.length() < 2:
            continue
        for el in p.track.elements:
            if el.image_id in views:
                views[el.image_id].tracks.add(len(xyz))
        xyz.append(p.xyz)
    return views, np.asarray(xyz)


def nearby_pairs(views):
    # Bound the pair search independently of the original survey length.
    ids = sorted(views, key=lambda i: views[i].name)
    if len(ids) > 140:
        from scipy.spatial import cKDTree
        centers = np.array([views[i].center for i in ids])
        nearest = cKDTree(centers).query(centers, k=13)[1]
        pairs = sorted({tuple(sorted((i, ids[j]))) for i, row in zip(ids, nearest)
                        for j in row if i != ids[j]})
        return pairs
    return combinations(ids, 2)


def choose_pairs(views, xyz, limit=52, extend=False):
    """Prefer strong covisibility and useful triangulation over flight order."""
    ranked = []
    for i, j in nearby_pairs(views):
        a, b = views[i], views[j]
        shared = a.tracks & b.tracks
        if len(shared) < 40 or a.rotation[2] @ b.rotation[2] < .75:
            continue
        ray = xyz[list(shared)].mean(0) - (a.center + b.center) * .5
        delta = b.center - a.center
        span = np.linalg.norm(delta)
        distance = np.linalg.norm(ray)
        if min(span, distance) < 1e-6:
            continue
        cosine = abs(ray @ delta) / (distance * span)
        ratio = span / distance
        if cosine > .49 or not .065 < ratio < .40:
            continue
        score = np.sqrt(len(shared)) * min(1., ratio / .16, .24 / ratio) * (1 - cosine)
        ranked.append((score, i, j))
    used = dict.fromkeys(views, 0)
    selected = []
    for degree in (1, 2, 3, 4):
        for _, i, j in sorted(ranked, reverse=True):
            if min(used[i], used[j]) >= degree or max(used[i], used[j]) > degree + 1:
                continue
            if (i, j) in selected:
                continue
            selected.append((i, j))
            used[i] += 1
            used[j] += 1
            if len(selected) >= limit:
                return selected
    if extend and len(selected) < limit:
        # Cover landmarks with fewer observations after the first pass.
        # Do not disturb the initial, strongly covisible pairs.
        degree = np.zeros(len(xyz), dtype=np.int32)

        def common(i, j):
            return np.fromiter(views[i].tracks & views[j].tracks, dtype=np.intp)

        for i, j in selected:
            degree[common(i, j)] += 1
        available = [(score, i, j, common(i, j)) for score, i, j in ranked
                     if (i, j) not in selected]
        while available and len(selected) < limit:
            gain = 1 / (1 + degree)**1.5
            index = np.argmax([
                score * gain[idx].mean() / np.sqrt(1 + min(used[i], used[j]))
                for score, i, j, idx in available
            ])
            _, i, j, idx = available.pop(index)
            if min(used[i], used[j]) >= 9:
                continue
            degree[idx] += 1
            selected.append((i, j))
            used[i] += 1
            used[j] += 1
    return selected


def oblique_pairs(views, xyz, selected, limit, width):
    """Find useful parallax in covisible tracks, including forward flight.

    Converging cameras can see the same patch under a small relative angle
    despite very different optical axes. Very close to the epipole even a
    long baseline brings little useful information and severe distortion.
    """
    missing = set(views).difference(i for pair in selected for i in pair)
    spare = limit - len(selected)
    if not spare and not missing:
        return {}
    # Keep the entire first pass. When the budget is full, make room only
    # for uncovered photos, from the end of the redundancy pass.
    backups = []
    if missing and spare < 2 * len(missing):
        primary = len(choose_pairs(views, xyz, limit))
        backups = list(reversed(selected[primary:]))
    if not spare and not backups:
        return {}
    covered = {frozenset(pair) for pair in selected}
    used = dict.fromkeys(views, 0)
    degree = np.zeros(len(xyz), np.int32)
    for i, j in selected:
        degree[list(views[i].tracks & views[j].tracks)] += 1
        used[i] += 1
        used[j] += 1
    offers = []
    for i, j in nearby_pairs(views):
        if (frozenset((i, j)) in covered or min(used[i], used[j]) >= 6
                or (not spare and i not in missing and j not in missing)):
            continue
        a, b = views[i], views[j]
        shared = a.tracks & b.tracks
        if len(shared) < 40:
            continue
        base = b.center - a.center
        span = np.linalg.norm(base)
        if span < 1.e-6:
            continue
        ids = np.fromiter(shared, np.intp)
        rays = xyz[ids] - a.center
        u = rays @ (base / span)
        z = np.sqrt(np.maximum(np.sum(rays * rays, 1) - u*u, 0))
        angle = np.arctan2(span * z, z*z + u*(u - span))
        incidence = z / np.maximum(1.e-8, np.hypot(z, np.maximum(abs(u), abs(u - span))))
        ok = (angle > np.deg2rad(3.5)) & (angle < np.deg2rad(29)) & (incidence > .43)
        if ok.sum() < max(40, len(ids) * .46):
            continue
        leverage = np.minimum(1., np.minimum(angle[ok] / .15, .30 / angle[ok]))
        quality = np.median(incidence[ok]**1.5 * leverage)
        offers.append((i, j, ids[ok], quality))
    def useful(i, j, ids, full):
        lowest = min(used[i], used[j])
        if full:
            return (i in missing or j in missing) and lowest < 2
        return lowest < 2 or (lowest < 6 and (degree[ids] < 3).sum() >= 24)

    result = {}
    while offers and len(result) < min(spare + len(backups), 2 * len(views)):
        full = len(result) >= spare
        # Degree and use counts are monotonic. Drop all ineligible pairs in
        # one pass instead of rescoring the whole graph for each rejection.
        offers = [(i, j, ids, q) for i, j, ids, q in offers if useful(i, j, ids, full)]
        if not offers:
            break
        gain = 1 / (1 + degree)**1.5
        scores = [q * gain[ids].sum() / np.sqrt(len(ids) * (1 + min(used[i], used[j])))
                  for i, j, ids, q in offers]
        i, j, ids, _ = offers.pop(int(np.argmax(scores)))
        params = rectify_oblique(views[i], views[j], xyz[ids], width)
        if params is None:
            continue
        backup = backups[len(result) - spare] if full else None
        result[i, j] = (params, backup)
        degree[ids] += 1
        used[i] += 1
        used[j] += 1
    return result


def rectify_oblique(a, b, shared, width):
    """Centre epipolar rectification on actual overlap and bound warp scale."""
    baseline = np.linalg.norm(b.center - a.center)
    if baseline < 1.e-6 or len(shared) < 24:
        return None
    x = (b.center - a.center) / baseline
    ray = np.median(shared, axis=0) - (a.center + b.center) * .5
    y = np.cross(ray, x)
    if np.linalg.norm(y) < 1.e-6:
        return None
    y /= np.linalg.norm(y)
    rot = np.stack([x, y, np.cross(x, y)])
    local = (shared - a.center) @ rot.T
    local = local[local[:, 2] > 1.e-6]
    if len(local) < 24:
        return None
    right = local.copy()
    right[:, 0] -= baseline
    # Projecting a solid angle to a pinhole sensor costs f² / cos³ pixels.
    # Reduce f at grazing incidence. The same focal length, baseline and
    # principal point are used for back-projection and visibility checks.
    cosine = local[:, 2] / np.sqrt(np.maximum((local*local).sum(1), (right*right).sum(1)))
    f = min(v.calibration[0, 0] * width / max(v.size) for v in (a, b)) * np.median(cosine)**1.5
    lo, hi = np.percentile(baseline / local[:, 2], [1, 99])
    cap = 352 if width >= 2048 else 256
    f = min(f, (cap - 12) / (1.05 * hi - .94 * lo))
    if f < 80 or lo * f < 12:
        return None
    low = max(1, int(f * lo * .94) - 4)
    bins = min(cap, max(32, int(np.ceil((f * hi * 1.05 - low + 5) / 16)) * 16))
    w, h = int(width * 1.54) + bins, int(width * 1.18)
    mid = np.median(local[:, :2] / local[:, 2:], axis=0) * f
    cx, cy = w * .5 - mid[0] + bins * .5, h * .5 - mid[1]
    return rot, baseline, f, cx, cy, w, h, low, bins


def rectify(a, b, shared, width, wide=False):
    """Make an epipolar camera with horizontal disparity even for rolled oblique views."""
    baseline = np.linalg.norm(b.center - a.center)
    x = (b.center - a.center) / baseline
    y = np.cross(a.rotation[2] + b.rotation[2], x)
    if np.linalg.norm(y) < 1e-6:
        return None
    y /= np.linalg.norm(y)
    rot = np.stack([x, y, np.cross(x, y)])
    local = (shared - a.center) @ rot.T
    local = local[local[:, 2] > baseline]
    if len(local) < 24:
        return None
    f = min(v.calibration[0, 0] * width / max(v.size) for v in (a, b))
    if f < 80:
        return None
    disp = baseline * f / local[:, 2]
    lo, hi = np.percentile(disp, [.5, 99.5])
    low = max(1, int(lo * (.72 if wide else .88)) - 3)
    bins = min(352 if wide and width >= 2048 else 256, max(32, int(np.ceil((hi * (1.13 if wide else 1.09) - low + 4) / 16)) * 16))
    w, h = (int(width * 1.54) + bins, int(width * 1.18)) if wide else (width + bins, int(width * .74))
    mid = np.median(local[:, :2] / local[:, 2:], axis=0) * f
    cx, cy = w * .5 - mid[0] + bins * (.30 if wide else .45), h * .5 - mid[1]
    return rot, baseline, f, cx, cy, w, h, low, bins


def refine_disparity(left, right, disp, valid, cv):
    """Subpixel translation fit, confined to a continuous disparity sheet.

    Fit the residual between rectified luminances with a local horizontal
    gradient. Reject inconsistent patches instead of spreading texture over
    the foreground silhouette. The SGBM result supplies the initial warp.
    """
    y, x = np.indices(disp.shape, dtype='f')
    x -= disp
    warped = cv.remap(right, x, y, cv.INTER_LINEAR)
    grad = cv.Sobel(right, cv.CV_32F, 1, 0, ksize=3, scale=1/8)
    grad = cv.remap(grad, x, y, cv.INTER_LINEAR)
    residual = warped.astype('f') - left
    weight = valid.astype('f') / (1 + (residual / 14.)**2)

    def box(field):
        return cv.boxFilter(field, -1, (5, 5), normalize=False)

    mass = np.maximum(box(weight), 1)
    # Remove the constant brightness offset in the two-view patch.
    g = box(weight * grad)
    energy = box(weight * grad * grad) - g*g/mass
    cross = box(weight * grad * residual) - g * box(weight * residual)/mass
    shift = cross / np.maximum(energy, 1)
    # The continuity test must cover every residual in the normal equations.
    kernel = np.ones((5, 5), np.uint8)
    stable = (cv.dilate(disp, kernel) - cv.erode(disp, kernel)) < 1.5
    use = valid & stable & (mass > 12) & (energy > 200) & (np.abs(shift) < .7)
    disp[use] += shift[use]


def warp_forward(raw, homography, size, cv):
    """Warp only rays pointing into the source camera's positive half-space."""
    warped = cv.warpPerspective(raw, homography, size, flags=cv.INTER_LINEAR)
    a, b, c = np.linalg.inv(homography)[2]
    w, h = size
    if c + min(0., (w - 1) * a) + min(0., (h - 1) * b) <= 0:
        # The homogeneous division also projects rays behind the camera.
        # Zeroed pixels are excluded by the matching window's border mask.
        x = np.arange(w) * a + c
        for row in range(0, h, 128):
            y = np.arange(row, min(row + 128, h)) * b
            warped[row:row + 128][y[:, None] + x <= 0] = 0
    return warped


def stereo_pair(views, pair, xyz, load, width, cv, wide=False, refine=False, params=None):
    a, b = (views[i] for i in pair)
    if params is None:
        params = rectify(a, b, xyz[list(a.tracks & b.tracks)], width, wide)
    if params is None:
        return None
    rot, baseline, f, cx, cy, w, h, low, bins = params

    def warp(view, shift, color):
        k = np.array([[f, 0., cx + shift], [0., f, cy], [0., 0., 1.]])
        H = k @ rot @ view.rotation.T @ np.linalg.inv(view.calibration)
        rgb = load(view.name)
        raw = rgb if color else cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        return warp_forward(raw, H, (w, h), cv)

    rgb = warp(a, 0, True)
    left, right = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), warp(b, low, False)
    matcher = cv.StereoSGBM_create(
        minDisparity=0, numDisparities=bins, blockSize=5, P1=160, P2=720,
        disp12MaxDiff=1, preFilterCap=31, uniquenessRatio=10,
        speckleWindowSize=55, speckleRange=2, mode=cv.STEREO_SGBM_MODE_SGBM_3WAY)
    disp = matcher.compute(left, right).astype('f') / 16
    # Reject the invalid warp border and unsupported/textureless matches.
    yy, xx = np.indices(disp.shape, dtype=np.int32)
    ix = np.maximum(0, xx - np.rint(disp).astype(np.int32))
    np.minimum(ix, w - 1, out=ix)
    kernel = np.ones((5, 5), np.uint8)
    spread = cv.dilate(left, kernel) - cv.erode(left, kernel)
    good = ((disp > 1) & (disp < bins - 2) & (spread >= 7)
            & (cv.erode(left, kernel) > 1) & (cv.erode(right, kernel)[yy, ix] > 1)
            & (cv.absdiff(left, right[yy, ix]) < 38))
    if refine:
        del ix, yy, xx, spread
        refine_disparity(left, right, disp, good, cv)
    z = np.zeros_like(disp)
    z[good] = baseline * f / (disp[good] + low)
    # The wide rectification contains substantial empty padding. Keep a
    # one-pixel guard for round trips and keep the original sampling phase.
    if wide and good.any():
        ys, xs = np.flatnonzero(good.any(axis=1)), np.flatnonzero(good.any(axis=0))
        x0, y0 = max(0, (xs[0] - 1) // 4 * 4), max(0, (ys[0] - 1) // 4 * 4)
        x1, y1 = xs[-1] + 2, ys[-1] + 2
        cx, cy = cx - x0, cy - y0
        z = z[y0:y1, x0:x1].copy()
        rgb = rgb[y0:y1, x0:x1]
    return Depth(pair, a.center, rot, f, cx, cy, z, rgb[::4, ::4].copy(), baseline)


def consistency(src, neighbours, robust=False):
    """Back-project and round-trip through other rectified depth maps.

    A closer depth occludes the candidate and cannot vote for it. A single
    pair never counts twice. Every survivor uses at least three photographs.
    """
    def sample(other, u, v):
        # Inverse depth is affine on a plane in a pinhole image. Keep the
        # original pixel AND its ray if the interpolation stencil crosses
        # a gap or a depth step. Never interpolate through an occluder.
        x, y = np.rint(u), np.rint(v)
        depth = other.z[y.astype(int), x.astype(int)].astype(float)
        i, j = u.astype(int), v.astype(int)
        a, b = other.z[j, i], other.z[j, i + 1]
        c, d = other.z[j + 1, i], other.z[j + 1, i + 1]
        low = np.minimum(np.minimum(a, b), np.minimum(c, d))
        high = np.maximum(np.maximum(a, b), np.maximum(c, d))
        with np.errstate(invalid='ignore'):
            smooth = ((low > 0) & np.isfinite(high) & (high - low < .008 * low)
                      & ((high - low) * (other.f * other.baseline) < 1.25 * low * high))
        dx, dy = u[smooth] - i[smooth], v[smooth] - j[smooth]
        top = (1 - dx) / a[smooth] + dx / b[smooth]
        bottom = (1 - dx) / c[smooth] + dx / d[smooth]
        depth[smooth] = 1 / ((1 - dy) * top + dy * bottom)
        x[smooth], y[smooth] = u[smooth], v[smooth]
        return x, y, depth

    step = 4
    sampled = src.z[::step, ::step]
    y, x = np.nonzero(np.isfinite(sampled) & (sampled > 0))
    y, x = y * step, x * step
    z = src.z[y, x]
    rays = np.stack([(x - src.cx) / src.f, (y - src.cy) / src.f, np.ones(len(x))], 1)
    points = src.center + (rays * z[:, None]) @ src.rotation
    count = np.ones(len(x), dtype=np.int32)
    total, sq = z.copy(), np.zeros(len(z), dtype='f')
    if robust:
        # Disparity precision is approximately proportional to f * B / z².
        # Clamp leverage so that one wide pair cannot decide the estimate.
        weight = np.ones(len(x), dtype='f')
        conflicts = np.zeros(len(x), dtype=np.int16)
        seen = {frozenset(src.pair)}
        diverse = np.zeros(len(x), dtype=bool)
    for other in neighbours:
        if robust:
            pair = frozenset(other.pair)
            if pair in seen:
                continue
            seen.add(pair)
        p = (points - other.center) @ other.rotation.T
        scale = other.f / np.maximum(p[:, 2], 1e-6)
        u, v = p[:, 0] * scale + other.cx, p[:, 1] * scale + other.cy
        h, w = other.z.shape
        ids = np.flatnonzero((u > .5) & (v > .5) & (u < w - 1) & (v < h - 1) &
                             np.isfinite(p[:, 2]) & (p[:, 2] > 0))
        if robust:
            u, v, depth = sample(other, u[ids], v[ids])
            # A depth behind the hypothesis observes free space. A nearer
            # one merely hides it. Invalid and off-image pixels are neutral.
            behind = np.isfinite(depth) & (depth > p[ids, 2] * 1.012)
            conflicts[ids[behind]] += 1
        else:
            u, v = np.rint(u[ids]).astype(int), np.rint(v[ids]).astype(int)
            depth = other.z[v, u]
        # An oblique rectification can have much smaller axial Z than the
        # source. Do not accept a free-space contradiction as support by
        # applying the source's larger depth tolerance in the target frame.
        limit = np.minimum(z[ids], p[ids, 2]) if robust else z[ids]
        valid = (np.isfinite(depth) & (depth > 0) &
                 (np.abs(depth - p[ids, 2]) < limit * .005))
        ids, u, v, depth = ids[valid], u[valid], v[valid], depth[valid]
        back = np.column_stack(((u - other.cx) / other.f, (v - other.cy) / other.f,
                                np.ones(len(ids)))) * depth[:, None]
        q = (back @ other.rotation + (other.center - src.center)) @ src.rotation.T
        dz = q[:, 2] - z[ids]
        err = q[:, :2] - rays[ids, :2] * q[:, 2:]
        good = (np.isfinite(q).all(axis=1) & (q[:, 2] > 0) &
                (np.sum(err * err, 1) < (1.45 * z[ids] / src.f) ** 2))
        sel = ids[good]
        count[sel] += 1
        if robust:
            precision = (other.baseline * other.f / (src.baseline * src.f)) * (z[sel] / depth[good])**2
            w = np.clip(precision**2, .4, 2.5) / (1 + (dz[good] / (.003 * z[sel]))**2)
            weight[sel] += w
            total[sel] += q[good, 2] * w
            if not pair.intersection(src.pair):
                diverse[sel] = True
        else:
            total[sel] += q[good, 2]
        sq[sel] += dz[good] ** 2
    ok = count >= 2
    if robust:
        ok &= (conflicts < count) & (diverse | (count >= 3) | (conflicts == 0))
    denominator = weight if robust else count
    pos = src.center + (rays[ok] * (total[ok] / denominator[ok])[:, None]) @ src.rotation
    rms = np.sqrt(sq[ok] / (count[ok] - 1))
    return np.column_stack([pos, count[ok], rms, src.color[y[ok] // 4, x[ok] // 4]]).astype('<f4')


def distribute(samples, cells, chosen, budget):
    """Allocate one observation per wider cell before finer samples.

    Keep the representative with the best vote count and depth agreement.
    A change at a remote boundary should not change the deliberate spatial
    phase of every selected sample.
    """
    grid = cells[chosen]
    points = samples[chosen]
    stride = 2
    while True:
        parent = grid // stride
        order = np.lexsort((points[:, 4], -points[:, 3], *parent.T))
        first = np.r_[True, np.any(np.diff(parent[order], axis=0), axis=1)]
        if first.sum() <= budget or stride >= 128:
            break
        stride *= 2
    offset = np.arange(len(order))
    rank = offset - np.maximum.accumulate(np.where(first, offset, 0))
    # Prefer reliable observations within the same occupancy rank.
    priority = np.lexsort((points[order, 4], -points[order, 3], rank))
    return chosen[np.sort(order[priority[:budget]])]


def compact(samples, spacing, budget, regional=False):
    """One best observation per spatial bin, without discarding peripheral cells."""
    if len(samples) == 0:
        return samples
    cells = np.floor(samples[:, :3] / spacing).astype(np.int64)
    order = np.lexsort((samples[:, 4], -samples[:, 3], *cells.T))
    chosen = order[np.r_[True, np.any(np.diff(cells[order], axis=0), axis=1)]]
    if len(chosen) > budget:
        chosen = (distribute(samples, cells, chosen, budget) if regional else
                  chosen[np.linspace(0, len(chosen) - 1, budget, dtype=int)])
    return samples[chosen]


def encode_disparity(z, fb, step):
    """Encode a center disparity only if it represents the whole lookup cell."""
    start = (step - 2) // 2
    # Preserve the existing row stride, leaving partial edge cells unknown.
    code = np.zeros(z[start:-1:step, start:-1:step].shape, dtype="<u2")
    h, w = z.shape[0] // step, z.shape[1] // step
    if not h or not w:
        return code
    cells = z[:h * step, :w * step].reshape(h, step, w, step)
    # Check all adjacent 2x2 stencils. A smooth slope may span more depth
    # across the whole cell than across an individual pixel interval.
    low = np.minimum(cells[..., :-1], cells[..., 1:])
    high = np.maximum(cells[..., :-1], cells[..., 1:])
    low = np.minimum(low[:, :-1], low[:, 1:])
    high = np.maximum(high[:, :-1], high[:, 1:])
    with np.errstate(invalid='ignore'):
        smooth = ((low > 0) & np.isfinite(high) & (high - low < .008 * low)
                  & ((high - low) * fb < 1.25 * low * high))
    good = smooth.all(axis=(1, 3))
    a, b = cells[:, start, :, start], cells[:, start, :, start + 1]
    c, d = cells[:, start + 1, :, start], cells[:, start + 1, :, start + 1]
    inverse = (1 / a[good] + 1 / b[good] + 1 / c[good] + 1 / d[good]) * 0.25
    value = np.rint(inverse * (32 * fb))
    # Match depthEvidence's ±0.75 px support after quantization. A single
    # code cannot represent this cell if either extreme lies outside it.
    nearest = low.min(axis=(1, 3))[good]
    farthest = high.max(axis=(1, 3))[good]
    fits = (fb / nearest <= value / 32 + .75) & (fb / farthest >= value / 32 - .75)
    code[:h, :w][good] = np.where(fits & (value > 0) & (value <= 65535), value, 0)
    return code


def save_visibility(directory, maps, report):
    """Store only spatially continuous, calibrated inverse-depth samples."""
    import json

    step = 4
    records = []
    pixels = sum(((d.z.shape[0] + step - 1) // step) * ((d.z.shape[1] + step - 1) // step) for d in maps)
    if pixels > 64 * 1024 * 1024 or len(maps) > 160:
        report['skippedVisibility'] = {'reason': 'budget', 'maps': len(maps), 'cells': pixels}
        return
    with (directory / "visibility.bin").open("wb") as f:
        for d in maps:
            encoded = encode_disparity(d.z, d.f * d.baseline, step)
            encoded.tofile(f)
            records.append(
                {
                    'pair': list(map(int, d.pair)),
                    'center': d.center.tolist(),
                    'rotation': d.rotation.tolist(),
                    'f': float(d.f),
                    'cx': float(d.cx),
                    'cy': float(d.cy),
                    'baseline': float(d.baseline),
                    'step': step,
                    'height': encoded.shape[0],
                    'width': encoded.shape[1],
                }
            )
        size = f.tell()
    (directory / "visibility.json").write_text(json.dumps(records, allow_nan=False), encoding="utf-8")
    report["visibility"] = {'maps': len(maps), 'step': step, 'bytes': size}


def reconstruct(model, directory, report, width=1056, budget=375000, wide=False,
                robust=False, pair_limit=None, visibility=None, supplement=False):
    import cv2 as cv

    cv.setNumThreads(2)
    start = monotonic()
    views, xyz = cameras(model)
    limit = pair_limit or (88 if wide else 52)
    options = {'extend': True} if wide and robust else {}
    pairs = choose_pairs(views, xyz, limit=limit, **options)
    adaptive = robust and (wide or supplement)
    oblique = oblique_pairs(views, xyz, pairs, limit, width) if adaptive else {}
    pairs = pairs[:limit - len(oblique)] + list(oblique)
    stats = report['wideStereo' if wide else 'stereo'] = {'selectedPairs': len(pairs), 'depthMaps': 0, 'samples': 0}
    if adaptive:
        stats.update(obliquePairs=len(oblique), obliqueMaps=0, restoredPairs=0)
    if len(pairs) < 2:
        return None

    @lru_cache(maxsize=3)
    def load(name):
        with Image.open(directory / name) as im:
            return np.asarray(im.convert('RGB'))

    depths = []
    stats.update(width=width, robust=robust)
    for pair in pairs:
        options = {'refine': True} if robust else {}
        if pair in oblique:
            params, backup = oblique[pair]
            item = stereo_pair(views, pair, xyz, load, width, cv, wide, params=params, **options)
            if item is not None and np.count_nonzero(item.z) >= 500:
                stats['obliqueMaps'] += 1
                depths.append(item)
                continue
            if backup is None:
                continue
            pair = backup
            restored = True
        else:
            restored = False
        item = stereo_pair(views, pair, xyz, load, width, cv, wide, **options)
        if item is not None and np.count_nonzero(item.z) >= 500:
            depths.append(item)
            if restored:
                stats['restoredPairs'] += 1
    load.cache_clear()
    stats.update(depthMaps=len(depths), matchSeconds=round(monotonic() - start, 3))
    if len(depths) < 2:
        return None
    if visibility is not None:
        save_visibility(visibility, depths, report)
    # Each depth map is used only by a small neighbourhood. Plan its
    # last consumer before fusing, then release it immediately in the
    # original source order. This preserves tie-breaking in compact().
    neighbours = []
    last_use = list(range(len(depths)))
    for i, src in enumerate(depths):
        def overlap(j, src=src):
            d = depths[j]
            distance = np.linalg.norm(src.center - d.center)
            return (src.rotation[2] @ d.rotation[2]) / (1 + distance / (src.baseline * 4))

        other = sorted((j for j in range(len(depths)) if i != j),
                       key=overlap, reverse=True)
        selected = other[:16 if wide and robust else (12 if wide else 8)]
        neighbours.append(selected)
        for j in selected:
            last_use[j] = max(i, last_use[j])
    del src, item, overlap
    blocks = []
    for i, indices in enumerate(neighbours):
        options = {'robust': True} if robust else {}
        blocks.append(consistency(depths[i], [depths[j] for j in indices], **options))
        for j in [i, *indices]:
            if last_use[j] == i:
                depths[j] = None
    spacing = np.max(np.ptp(np.percentile(xyz, [1, 99], axis=0), axis=0)) / 950
    samples = np.concatenate(blocks)
    del blocks
    if not len(samples) or spacing < 1e-7:
        return None
    stats['consistentPixels'] = len(samples)
    stats['spacingMeters'] = float(spacing)
    options = {'regional': True} if robust and wide else {}
    samples = compact(samples, spacing, budget, **options)
    stats.update(samples=len(samples), medianPairs=float(np.median(samples[:, 3])),
                 medianScatter=float(np.median(samples[:, 4])),
                 seconds=round(monotonic() - start, 3))
    return samples


def fill_gaps(vertices, samples, sparse, report, wide=None):
    """Place small tangent discs only at photographed, locally planar gaps."""
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    if samples is None or len(samples) < 32 or len(sparse) < 12:
        return vertices
    unit = np.max(np.ptp(np.percentile(sparse, [1, 99], axis=0), axis=0)) / 400
    if not unit > 0:
        return vertices
    if wide is not None and report.get('surfacePrior'):
        # Start from the denser multi-view cloud. Preserve measurements
        # unique to the primary rectification without accumulating votes.
        distances = cKDTree(wide[:, :3]).query(samples[:, :3], workers=2)[0]
        extra = samples[distances > .48 * unit]
        report['wideStereo']['primaryOnly'] = len(extra)
        samples = np.concatenate([wide, extra])
    elif wide is not None:
        # Merge only genuinely new positions. The second rectification may
        # include the same cameras, so never add their votes together.
        distances = cKDTree(samples[:, :3]).query(wide[:, :3], workers=2)[0]
        extra = wide[(distances > .53 * unit) & (wide[:, 3] >= 3)]
        report['wideStereo']['additionalSamples'] = len(extra)
        samples = np.concatenate([samples, extra])
    pts = samples[:, :3]
    tree = cKDTree(pts)
    visible = vertices['opacity'] > -1.5
    anchors = np.column_stack([vertices[q][visible] for q in 'xyz'])
    if not len(anchors):
        return vertices
    trained = cKDTree(anchors)
    candidates = np.flatnonzero((samples[:, 4] < .85 * unit) & (samples[:, 3] >= 2))
    dist = trained.query(pts[candidates], k=[1, 5], workers=2)[0]
    # Keep the trained colour in well sampled areas. The denser wide
    # cloud may also recover remote areas with four or more agreeing maps.
    adaptive = wide is not None and report.get('surfacePrior')
    pairs = samples[candidates, 3]
    distant = pairs >= 4 if adaptive else ((dist[:, 0] < 24 * unit) & (pairs >= 3))
    ids = candidates[(dist[:, 0] > .32 * unit) & (dist[:, 1] > .77 * unit)
                     & ((dist[:, 0] < 12 * unit) | distant)]
    if adaptive and len(ids) > 360000:
        cells = np.floor(samples[:, :3] / unit).astype(np.int32)
        ids = distribute(samples, cells, ids, 360000)
    panels = []
    for start in range(0, len(ids), 16000):
        idx = ids[start:start + 16000]
        d, nn = tree.query(pts[idx], k=14, workers=2)
        patch = pts[nn]
        center = patch.mean(axis=1)
        delta = patch - center[:, None, :]
        values, axes = np.linalg.eigh(delta.transpose(0, 2, 1) @ delta)
        normal = axes[:, :, 0]
        off = np.sum((pts[idx] - center) * normal, axis=1)
        good = ((values[:, 0] < .24 * values[:, 1]) & (values[:, 1] > .12 * values[:, 2])
                & (d[:, -1] < 2.55 * unit) & (np.abs(off) < .48 * unit)
                & (samples[nn, 3].mean(1) >= 2.45))
        if not good.any():
            continue
        # Normal orientation is immaterial for a symmetric disc.
        n = normal[good]
        x = axes[good, :, 2]
        rotations = Rotation.from_matrix(np.stack([x, np.cross(n, x), n], axis=2))
        quats = np.roll(rotations.as_quat(), 1, axis=1)
        xyz = pts[idx[good]] - n * off[good, None] * .65
        colors = samples[idx[good], 5:8]
        # Suppress isolated glints and mixed edge pixels without blurring
        # the source texture shared by neighbouring observations.
        local = np.median(samples[nn[good, :7], 5:8], axis=1)
        colors = local + np.clip(colors - local, -36, 36)
        radius = np.clip(d[good, 4] * .58, .21 * unit, .66 * unit)
        block = np.zeros(len(xyz), dtype=vertices.dtype)
        for j, key in enumerate('xyz'):
            block[key] = xyz[:, j]
            block[f'f_dc_{j}'] = (colors[:, j]/255 - .5) / .28209479
            block[f'scale_{j}'] = np.log(radius * (.21 if j == 2 else 1.))
        for j in range(4):
            block[f'rot_{j}'] = quats[:, j]
        block['opacity'] = np.clip(.45 * (samples[idx[good], 3] - 3), -.6, 1.3)
        panels.append(block)
    if panels:
        result = np.concatenate([vertices, *panels])
        report['stereo']['gapSplats'] = len(result) - len(vertices)
        return result
    return vertices


def surface_seeds(samples, spacing, budget):
    """Estimate tangent discs from measured support, without growing a hull.

    Select samples in 3-D bins before the local fit. A bounded budget must
    not concentrate the new primitives in the densest parts of the survey.
    """
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    points = samples[:, :3]
    tree = cKDTree(points)
    chosen = compact(samples, spacing, budget, regional=True)
    for start in range(0, len(chosen), 12000):
        patch = chosen[start:start+12000]
        d, indices = tree.query(patch[:, :3], k=16, workers=2)
        xyz = points[indices].astype(float)
        middle = xyz.mean(1)
        delta = xyz - middle[:, None]
        eig, basis = np.linalg.eigh(delta.transpose(0, 2, 1) @ delta)
        n = basis[:, :, 0]
        displacement = np.sum(n * (patch[:, :3] - middle), axis=1)
        # Demand a local 2-D footprint. Never bridge an empty gap, a line
        # along a silhouette or an isolated pair of intersecting rays.
        keep = ((eig[:, 0] < .28 * eig[:, 1]) & (eig[:, 1] > .12 * eig[:, 2])
                & (d[:, -1] < 3 * spacing) & (np.abs(displacement) < .58 * spacing)
                & (patch[:, 4] < spacing) & (samples[indices, 3].mean(1) >= 2.35))
        if not keep.any():
            continue
        pos = patch[keep, :3] - .75 * n[keep] * displacement[keep, None]
        x = basis[keep, :, 2]
        rot = Rotation.from_matrix(np.stack([x, np.cross(n[keep], x), n[keep]], axis=2))
        radius = np.clip(.65*d[keep, 5], spacing*.43, spacing*.85)
        yield pos, patch[keep, 5:8], radius, np.roll(rot.as_quat(), 1, axis=1)


def initialize(model, work, report, original=None):
    """Use wide-field MVS to initialize Brush in the calibrated SfM frame."""
    from plyfile import PlyData, PlyElement
    from scipy.spatial import cKDTree

    start = monotonic()
    dense = reconstruct(model, work / "dataset/images", report, width=2048,
                        budget=1450000, wide=True, robust=True, pair_limit=160, visibility=work)
    if dense is None or len(dense) < 64:
        return
    np.save(work / "wide.npy", dense, allow_pickle=False)
    tracks = [p for p in model.points3D.values() if p.track.length() >= 2 and p.error <= 3]
    if len(tracks) < 12:
        return
    xyz = np.array([p.xyz for p in tracks])
    length = np.ptp(np.percentile(xyz, [1, 99], axis=0), axis=0).max()
    if not np.isfinite(length) or length < 1e-5:
        return
    patches = list(surface_seeds(dense, length/380., min(145000, len(tracks)*5)))
    if not patches:
        return
    centers, colors, radius, rotation = (np.concatenate(group) for group in zip(*patches))
    # Preserve sparse landmarks (including non-planar features). Estimate
    # their support with the same two-neighbour rule as Brush's SfM loader.
    if original is not None:
        import runpy

        prior = runpy.run_path(str(work / "seed_prior.py"))
        xyz = prior["seed_positions"](original, tracks, report)
    positions = np.concatenate((xyz, centers))
    spacing = cKDTree(positions).query(xyz, k=3, workers=2)[0][:, 1:].mean(1)
    isotropic = np.clip(.5*spacing, .001, length/150.)
    fields = ['x', 'y', 'z', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity',
              'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']
    data = np.zeros(len(positions), dtype=[(name, '<f4') for name in fields])
    rgb = np.concatenate((np.array([p.color for p in tracks]), colors))
    extra = data[len(xyz):]
    for j, key in enumerate('xyz'):
        data[key] = positions[:, j]
        data[f'f_dc_{j}'] = (rgb[:, j] / 255 - .5) / .28209479
        data[f'scale_{j}'][:len(xyz)] = np.log(isotropic)
        extra[f'scale_{j}'] = np.log(radius * (.22 if j == 2 else 1))
    data['rot_0'] = 1
    for j in range(4):
        extra[f'rot_{j}'] = rotation[:, j]
    data['opacity'] = -1.55
    PlyData([PlyElement.describe(data, "vertex")], byte_order="<").write(work / "dataset/init.ply")
    report['surfacePrior'] = {'tracks': len(xyz), 'discs': len(extra),
                                  'seconds': round(monotonic() - start, 3)}


def support_statistics(points, work):
    """Return disparity support, free space contradictions and disjoint stereo evidence."""
    import json

    # A family of pairwise intersecting image pairs is a star or a triangle.
    # Exclude both, independent of the order of the stored depth maps.
    maps = json.loads((work / "visibility.json").read_text())
    data = np.memmap(work / "visibility.bin", dtype="<u2", mode="r")
    count = np.zeros(len(points), np.int16)
    conflict = np.zeros_like(count)
    a, b = np.full(len(points), -1), np.full(len(points), -1)
    third = np.full_like(a, -1)
    common_a, common_b = np.ones(len(points), bool), np.ones(len(points), bool)
    four = np.zeros(len(points), bool)
    cursor = 0
    for m in maps:
        i, j = m["pair"]
        w, h = m["width"], m["height"]
        codes = data[cursor : cursor + w * h].reshape(h, w)
        cursor += w * h
        p = (points - m["center"]) @ np.array(m["rotation"]).T
        f = m["f"] / np.maximum(p[:, 2], 1.0e-6)
        x = np.floor((p[:, 0] * f + m["cx"] + 0.5) / m["step"]).astype(int)
        y = np.floor((p[:, 1] * f + m["cy"] + 0.5) / m["step"]).astype(int)
        ids = np.flatnonzero((x >= 0) & (y >= 0) & (x < w) & (y < h) & (p[:, 2] > 0))
        code = codes[y[ids], x[ids]]
        ids = ids[code > 0]
        residual = f[ids] * m["baseline"] - code[code > 0] / 32
        conflict[ids[residual > 1.5]] += 1
        ok = ids[abs(residual) <= 0.75]
        first = ok[count[ok] == 0]
        a[first], b[first] = i, j
        touches_a = (a[ok] == i) | (a[ok] == j)
        touches_b = (b[ok] == i) | (b[ok] == j)
        common_a[ok] &= touches_a
        common_b[ok] &= touches_b
        four[ok] |= ~(touches_a | touches_b)
        incident = ok[touches_a ^ touches_b]
        other = np.where((a[incident] == i) | (b[incident] == i), j, i)
        seen = third[incident] >= 0
        four[incident] |= seen & (third[incident] != other)
        third[incident] = other
        count[ok] += 1
    if cursor != len(data):
        raise ValueError("多视角视差尺寸不匹配")
    return count, conflict, four & ~common_a & ~common_b


def supported_discs(v, wide, work, report):
    """Add measured surfels with two disjoint stereo supports, never extrapolate."""
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    if wide is None or not report.get("visibility"):
        return v
    p = report["wideStereo"]["spacingMeters"]
    support = wide[(wide[:, 3] >= 2) & (wide[:, 4] < 3 * p)]
    if len(support) < 20:
        return v
    xyz = support[:, :3].astype(float)
    visible = v["opacity"] > -1.5
    if not visible.any():
        return v
    trained = cKDTree(np.column_stack([v[k][visible] for k in "xyz"]))
    d = trained.query(xyz, k=[1, 4], workers=2)[0]
    ids = np.flatnonzero((d[:, 0] > p) & (d[:, 1] > 1.5 * p))
    if not len(ids):
        return v
    if len(ids) > 400000:
        ids = ids[np.linspace(0, len(ids) - 1, 400000, dtype=int)]
    count, conflict, independent = support_statistics(xyz[ids], work)
    vote = independent & (count > 2 * conflict)
    meta = report["observedDiscs"] = {
        "probed": len(ids),
        "independent": int(independent.sum()),
        "tested": int(vote.sum()),
        "added": 0,
    }
    ids = ids[vote]
    count, conflict = count[vote], conflict[vote]
    cloud = cKDTree(xyz)
    layers = []
    for start in range(0, len(ids), 12000):
        sl = slice(start, start + 12000)
        sel = ids[sl]
        dist, idx = cloud.query(xyz[sel], k=16, workers=2)
        near = xyz[idx]
        delta = near - near.mean(1, keepdims=True)
        eig, axis = np.linalg.eigh(delta.transpose(0, 2, 1) @ delta / len(idx[0]))
        off = np.sum(delta[:, 0] * axis[:, :, 0], 1)
        # True local tangent data or a compact footprint with no extrapolation.
        sheet = (
            (eig[:, 0] < 0.23 * eig[:, 1])
            & (eig[:, 1] > 0.12 * eig[:, 2])
            & (dist[:, -1] < 6 * p)
            & (abs(off) < 0.85 * p)
        )
        compact = (dist[:, 4] < 4 * p) & (count[sl] >= 3) & (conflict[sl] == 0)
        keep = sheet | compact
        if not keep.any():
            continue
        sel = sel[keep]
        plane = sheet[keep]
        rotation = axis[keep][:, :, [2, 1, 0]].copy()
        rotation[np.linalg.det(rotation) < 0, :, 0] *= -1
        q = np.roll(Rotation.from_matrix(rotation).as_quat(), 1, axis=1)
        # Disordered support (e.g. foliage) receives a small isotropic kernel
        # instead of a sloping patch over a possible depth edge.
        radius = np.clip(0.47 * dist[keep, 3], 0.36 * p, 1.28 * p)
        radius[~plane] = np.minimum(radius[~plane], 0.70 * p)
        colors = support[sel, 5:8]
        local = np.median(support[idx[keep, :5], 5:8], axis=1)
        colors = local + np.clip(colors - local, -45, 45)
        block = np.zeros(len(sel), dtype=v.dtype)
        for j, k in enumerate("xyz"):
            block[k] = xyz[sel, j]
            block[f"f_dc_{j}"] = (colors[:, j] / 255 - 0.5) / 0.28209479
            scale = radius.copy()
            if j == 2:
                scale[plane] *= 0.24
            block[f"scale_{j}"] = np.log(scale)
        for j in range(4):
            block[f"rot_{j}"] = q[:, j]
        block["opacity"] = np.clip(
            0.35 * (count[sl][keep] - 3) - 0.40 * conflict[sl][keep] - 0.6 * (~plane),
            -1.0,
            1.0,
        )
        layers.append(block)
    if not layers:
        return v
    meta["added"] = sum(map(len, layers))
    report["stereo"]["gapSplats"] = report["stereo"].get("gapSplats", 0) + meta["added"]
    return np.concatenate([v, *layers])
