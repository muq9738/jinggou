"""Restore observed aerial detail from the calibrated source views."""

import warnings
from collections import Counter

import numpy as np
from PIL import Image
from scipy.ndimage import (
    binary_closing,
    binary_fill_holes,
    gaussian_filter,
    label,
    map_coordinates,
)
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def walls(points, length, ground):
    # Vote for vertical planes in horizontal cross-section, then refine their normals.
    unit = length / 400
    xy = points[:, :2]
    center = np.median(xy, axis=0)
    eligible = (points[:, 2] > ground + unit * 5) & (np.linalg.norm(xy - center, axis=1) < length * 0.72)
    subset_ids = np.flatnonzero(eligible)
    if len(subset_ids) > 60000:
        subset_ids = subset_ids[:: int(np.ceil(len(subset_ids) / 60000))]
        eligible[:] = False
    if len(subset_ids) < 80:
        return
    samples = points[subset_ids]
    neighbours = samples[cKDTree(samples).query(samples, k=14, workers=2)[1]]
    offsets = neighbours - neighbours.mean(axis=1, keepdims=True)
    eig, axes = np.linalg.eigh(offsets.transpose(0, 2, 1) @ offsets)
    eligible[subset_ids] = (np.abs(axes[:, 2, 0]) < 0.42) & (eig[:, 0] < eig[:, 1] * 0.52)
    theta = np.deg2rad(np.arange(180))
    directions = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    for _ in range(18):
        ids = np.flatnonzero(eligible)
        if len(ids) < 42:
            return
        # Bound voting memory on larger jobs.
        subset = xy[ids[:: max(1, len(ids) // 5500)]] - center

        def vote(normal, subset=subset):
            histogram = np.bincount(np.rint(subset @ normal / unit).astype(int) + 350, minlength=701)
            index = np.argmax(histogram)
            return histogram[index], index

        votes = [vote(n) for n in directions]
        best = np.argmax([v[0] for v in votes])
        normal = directions[best]
        offset = (votes[best][1] - 350) * unit + normal @ center
        for scale in [1.4, 1.05, 0.85]:
            hits = ids[np.abs(xy[ids] @ normal - offset) < unit * scale]
            if len(hits) < 10:
                return
            normal = np.linalg.eigh(np.cov(xy[hits].T))[1][:, 0]
            offset = np.median(xy[hits] @ normal)
        eligible[hits] = False
        if len(hits) < 42:
            continue
        if normal @ center > offset:
            normal, offset = -normal, -offset
        tangent = np.array([-normal[1], normal[0]])
        uv = np.column_stack([xy[hits] @ tangent, points[hits, 2]])
        # Split collinear but separated buildings; reject roof ridges and fences.
        d = cKDTree(uv).query(uv, k=[5], workers=2)[0][:, 0]
        supported = d < unit * 10
        uv, hits = uv[supported], hits[supported]
        if len(hits) < 40:
            continue
        lo, hi = np.percentile(uv, [1, 99], axis=0)
        if min(hi - lo) < unit * 22 or np.ptp(uv[:, 1]) < unit * 25:
            continue
        yield normal, offset, tangent, hits, uv, lo, hi


class Relief:
    def __init__(self, wide, pitch, report):
        self.pitch = pitch
        valid = (wide[:, 3] >= 3) & (wide[:, 4] < 3 * pitch)
        self.rows = wide[valid, :5]
        self.stats = report["relief"] = {
            "planes": 0,
            "controls": 0,
            "samples": 0,
            "sumAbs": 0.0,
            "maxAbs": 0.0,
        }

    def displace(self, pts, frame):
        """Regularized normal displacement, never extending the patch footprint."""
        if len(pts) == 0:
            return pts
        p = self.pitch
        normal = frame[:, 2]
        basis = frame[:, :2]
        uv = pts @ basis
        lo, hi = uv.min(0) - 3 * p, uv.max(0) + 3 * p
        shape = np.ceil((hi - lo) / p).astype(int) + 1
        if np.prod(shape) > 500000:
            return pts
        distance = self.rows[:, :3] @ normal - pts[0] @ normal
        ids = np.flatnonzero(np.abs(distance) < 5 * p)
        xy = (self.rows[ids, :3] @ basis - lo) / p
        inside = ((xy >= 0) & (xy <= shape - 1)).all(1)
        xy, ids = xy[inside], ids[inside]
        if len(ids) < 18:
            return pts
        tree = cKDTree(xy)
        grid = np.indices(shape).reshape(2, -1).T
        heights = np.zeros(len(grid))
        for start in range(0, len(grid), 8192):
            cell = grid[start : start + 8192]
            d, j = tree.query(cell, k=18, workers=2)
            sample = ids[j]
            z = distance[sample] / p
            # IRLS robust location. A broad prior on the tracked plane
            # prevents a lone nearby point displacing the texture.
            confidence = np.sqrt(self.rows[sample, 3]) / (
                1 + (self.rows[sample, 4] / p) ** 2
            )
            w = np.exp(-0.5 * (d / 2.1) ** 2) * confidence
            mu = np.zeros(len(cell))
            for scale in (2.25, 1.45, 0.90):
                a = w / (1 + ((z - mu[:, None]) / scale) ** 2)
                mu = (a * z).sum(1) / (a.sum(1) + 0.7)
            # Require real 2-D evidence around a control, not a thin
            # line of inliers along a depth discontinuity.
            mass = a.sum(1)
            a /= np.maximum(mass[:, None], 1e-12)
            dv = xy[j] - cell[:, None, :]
            center = (a[:, :, None] * dv).sum(1)
            dv -= center[:, None, :]
            cov = (a[:, :, None] * dv).transpose(0, 2, 1) @ dv
            weak = np.linalg.eigvalsh(cov)[:, 0]
            rms2 = (a * (z - mu[:, None]) ** 2).sum(1)
            reach = np.sum(center**2, axis=1)
            trust = (
                np.clip(weak, 0, 1)
                * np.clip(mass / 5, 0, 1)
                / (1 + reach / 3 + rms2 / 1.5)
            )
            heights[start : start + len(cell)] = p * trust * mu
            self.stats["controls"] += int((trust > 0.15).sum())
        off = map_coordinates(heights.reshape(shape), ((uv - lo) / p).T, order=1)
        self.stats["planes"] += 1
        self.stats["samples"] += len(off)
        self.stats["sumAbs"] += float(np.abs(off).sum())
        self.stats["maxAbs"] = max(self.stats["maxAbs"], float(np.max(np.abs(off))))
        return pts + off[:, None] * normal


def facade_sections(points, length, ground):
    """Recover supported wall bases and short, disconnected entry sections."""
    primary = list(walls(points, length, ground))
    if not primary:
        return
    cell = length / 400
    xy = points[:, :2]
    height = (points[:, 2] - ground) / cell
    for n, a, t, ids, uv, lo, hi in primary:
        # Fill the gaps left by normal estimation at window jambs and wall bases.
        along = xy @ t
        inlier = (abs(xy @ n - a) < cell) & (along > lo[0] - 2 * cell) & (along < hi[0] + 2 * cell)
        inlier &= (height > 2.5) & (points[:, 2] < hi[1] + cell)
        extra = np.flatnonzero(inlier)
        if len(extra) > len(ids):
            ids = extra
            uv = np.column_stack([along[ids], points[ids, 2]])
            lo, hi = np.percentile(uv, [1, 99], axis=0)
        yield n, a, t, ids, uv, lo, hi

    n = primary[0][0]
    low = (height > 2.5) & (height < 23)
    for normal in [n, np.array([-n[1], n[0]])]:
        t = np.array([-normal[1], normal[0]])
        distance = xy @ normal
        bins, count = np.unique(np.rint(distance[low & (height > 8)] / cell), return_counts=True)
        for i in np.argsort(-count)[:12]:
            if count[i] < 13:
                break
            a = bins[i] * cell
            if any(
                abs(normal @ other) > 0.995 and abs(a - np.sign(normal @ other) * b) < 2.7 * cell
                for other, b, *_ in primary
            ):
                continue
            ids = np.flatnonzero(low & (abs(distance - a) < cell))
            along = xy[ids] @ t
            order = np.argsort(along)
            for group in np.split(order, np.flatnonzero(np.diff(along[order]) > 9 * cell) + 1):
                hits = ids[group]
                if len(hits) < 24:
                    continue
                uv = np.column_stack([along[group], points[hits, 2]])
                lo, hi = np.percentile(uv, [1, 99], axis=0)
                span = (hi - lo) / cell
                if span[1] > 9 and 7 < span[0] < 55:
                    yield normal, np.median(distance[hits]), t, hits, uv, lo, hi


def source_pixels(path, draft=None):
    # An original can disappear after pose estimation. Exclude that view
    # from all colour votes without inventing a replacement observation.
    try:
        with Image.open(path) as image:
            if draft:
                image.draft("RGB", draft)
            return np.asarray(image.convert("RGB"))
    except (OSError, Image.DecompressionBombError) as error:
        warnings.warn(f"Cannot sample {path.name} for photo detail: {error}", RuntimeWarning)
        return None


def sample_source(im, source, points):
    cam = im.camera
    pose = im.cam_from_world()
    xyz = points @ pose.rotation.matrix().T + pose.translation
    uv = cam.img_from_cam(xyz)
    front = (xyz[:, 2] > 0) & np.isfinite(uv).all(axis=1)
    uv[~front] = 0
    pixels = source_pixels(source / im.name)
    if pixels is None:
        return np.zeros((len(points), 3), dtype="f"), np.zeros(len(points), dtype=bool)
    inside = np.min(np.minimum(uv, np.array([cam.width, cam.height]) - uv), axis=1) > 4
    coords = (uv[:, ::-1] - 0.5).T
    return np.stack(
        [map_coordinates(pixels[:, :, c], coords, order=1, mode="nearest") for c in range(3)],
        axis=1,
    ).astype("f"), inside


def footprint(im, center, normal):
    """Geometric mean size of a source pixel projected onto a plane."""
    ray = im.projection_center() - center
    distance = np.linalg.norm(ray)
    incidence = abs(normal @ ray) / max(distance, 1.e-8)
    return distance / (max(im.camera.mean_focal_length(), 1) * np.sqrt(max(incidence, .10)))


def add_detail(v, model, original, source, adaptive=False, relief=None):
    reliable = [p for p in model.points3D.values() if p.error <= 2 and p.track.length() >= 3]
    s = np.array([p.xyz for p in reliable])
    length = np.max(np.ptp(np.percentile(s, [1, 99], 0)[:, :2], 0))
    ground = np.median(s[:, 2])
    cell = length / 280
    xyz = np.stack([v[axis] for axis in "xyz"], 1)
    candidates = np.flatnonzero(xyz[:, 2] > ground + 3 * cell)
    data = xyz[candidates]
    attenuate = np.zeros(len(data), dtype=bool)
    panels = []
    planes = []
    capacity = 830000 if adaptive else 510000
    for n, a, t, ids, uv, lo, hi in facade_sections(s, length, ground):
        if any(
            abs(n @ normal) > 0.996 and abs(a - np.sign(n @ normal) * offset) < 1.8 * cell
            for normal, offset in planes
        ):
            continue
        votes = Counter(track.image_id for idx in ids for track in reliable[idx].track.elements)
        # Neighbouring facades may face into the camera orbit.
        sides = {i: model.images[i].projection_center()[:2] @ n - a for i in votes}
        orientation = sum(count * np.sign(sides[i]) for i, count in votes.items())
        short = hi[1] < ground + length * 0.06
        if abs(orientation) < (0.2 if short else 0.45) * sum(votes.values()):
            continue
        if short:
            # Low, two-sided walls can be seen from both sides. Prefer the
            # exterior view if multiple tracks witness that face.
            outer = np.sign(a - np.median(s[:, :2], axis=0) @ n)
            exterior = [i for i, count in votes.items() if sides[i] * outer > length * 0.1 and count >= 8]
            if len(exterior) >= 3 and abs(orientation) < 0.6 * sum(votes.values()):
                orientation = outer
        if orientation < 0:
            n, a, t = -n, -a, -t
            uv[:, 0] *= -1
            lo[0], hi[0] = -hi[0], -lo[0]
            sides = {i: -value for i, value in sides.items()}
        best = [
            (i, count)
            for i, count in votes.most_common(12)
            if count >= max(7 if short else 12, len(ids) * 0.095) and sides[i] > length * 0.1
        ]
        if len(best) < 2:
            continue
        # Require a dense band at the plane and enough tracks across its surface.
        delta = data[:, :2] @ n - a
        local = np.column_stack([data[:, :2] @ t, data[:, 2]])
        start = lo - cell * 4
        shape = np.ceil((hi - lo) / cell).astype(int) + 9
        if shape.max() > 380:
            continue

        def density(points, blur, start=start, shape=shape):
            bins = np.rint((points - start) / cell).astype(int)
            bins = bins[((bins >= 0) & (bins < shape)).all(axis=1)]
            return gaussian_filter(
                np.bincount(np.ravel_multi_index(bins.T, shape), minlength=np.prod(shape))
                .reshape(shape)
                .astype("f"),
                blur,
            )

        bands = density(local[abs(delta) < cell], 1.25)
        confirmed = density(uv, 2.5)
        # Where the camera track votes extend over long facades, smooth
        # low-texture walls can have few learned centres between windows.
        # Accept gaps only near tracks and validate every patch in RGB below.
        extended = not short and np.ptp(uv[:, 0]) > length * 0.36
        valid = (bands > 0.35) & (confirmed > 0.012)
        if extended:
            valid |= (density(local[abs(delta) < 1.6 * cell], 3.2) > 0.09) & (density(uv, 4.2) > 0.010)
            valid = binary_closing(valid, iterations=3)
        valid = binary_fill_holes(binary_closing(valid, iterations=2))
        regions, k = label(valid)
        if not k:
            continue
        counts = np.bincount(regions.ravel())
        mask = (regions > 0) & (counts[regions] > (35 if short else 135))
        if mask.sum() < (45 if short else 200):
            continue
        # Bound memory even when the few tracks on a plane span the entire survey.
        plane = a
        if adaptive:
            anchor = original.find_image_with_name(model.images[best[0][0]].name)
            if anchor is None or not anchor.has_pose:
                continue
            pitch = footprint(anchor, np.median(s[ids], axis=0), np.r_[n, 0])
            budget = capacity - sum(len(panel) for panel in panels)
            if budget < 2500:
                break
            spacing = max(
                length / (1830 if extended else 3180),
                1.28 * pitch,
                cell * np.sqrt(np.prod(shape) / min(580000, budget)),
            )
        else:
            plane += cell * (0.38 if short else 0.27)
            spacing = max(length / (1190 if extended else 2110), cell * np.sqrt(np.prod(shape) / 460000))
        grid = np.indices(np.ceil((shape - 1) * cell / spacing).astype(int), dtype="f").reshape(2, -1) * (
            spacing / cell
        )
        grid = grid[
            :,
            map_coordinates(gaussian_filter(mask.astype("f"), 1), grid, order=1) > 0.55,
        ]
        coords = start + cell * grid.T
        wall = np.column_stack(
            [
                plane * n + coords[:, :1] * t,
                coords[:, 1],
            ]
        )
        # Limit facade extensions beyond observed tracks.
        views = [
            original.find_image_with_name(model.images[i].name) for i, _ in best[: 7 if extended else 4]
        ]
        views = [im for im in views if im is not None and im.has_pose]
        if len(views) < 2 or not len(wall):
            continue
        if relief is not None:
            frame = np.array([[t[0], 0, n[0]], [t[1], 0, n[1]], [0, 1, 0]])
            wall = relief.displace(wall, frame)
        c0, ok = sample_source(views[0], source, wall)
        best_diff = np.full(len(wall), 255.0, dtype="f")
        previous = None
        for other in views[1:]:
            c1, visible = sample_source(other, source, wall)
            diff = np.abs(c0 - c1).mean(1)
            both = visible & ok
            best_diff[both] = np.minimum(best_diff[both], diff[both])
            if extended:
                # A single image need not cover an entire street. Recover
                # occluded or off-frame portions from another agreeing pair.
                if previous is not None:
                    prev_rgb, prev_visible = previous
                    pair_diff = np.abs(prev_rgb - c1).mean(1)
                    fill = prev_visible & visible & (best_diff > 42) & (pair_diff < 24)
                    c0[fill] = prev_rgb[fill]
                    ok[fill] = True
                    best_diff[fill] = pair_diff[fill]
                previous = c1, visible
        agree = best_diff < (31 if short else 37)
        support = np.zeros(shape, "f")
        denom = np.zeros(shape, "f")
        where = tuple(np.rint(grid).astype(int))
        np.add.at(support, where, agree & ok)
        np.add.at(denom, where, 1)
        support = gaussian_filter(support, 0.85) / np.maximum(gaussian_filter(denom, 0.85), 1)
        # Gradually fade out where camera colors diverge or support ends.
        confidence = gaussian_filter(mask.astype("f"), 1.25) * support
        strength = np.clip((confidence[where] - 0.41) / 0.39, 0, 1)
        strength *= np.clip((66.0 - best_diff) / 36.0, 0.08, 1.0)
        agreement = np.clip((coords[:, 0] - lo[0] + cell) / (cell * 2.5), 0, 1) * np.clip(
            (hi[0] - coords[:, 0] + cell) / (cell * 2.5), 0, 1
        )
        strength *= agreement
        if short:
            # Reject projections of nearby walls and roofs onto an occluded fence.
            near = cKDTree(data).query(wall, k=[1], workers=2)[1][:, 0]
            ref = np.column_stack([v[f"f_dc_{j}"][candidates[near]] for j in range(3)])
            ref = (ref * 0.28209479 + 0.5) * 255
            strength *= np.clip((75 - np.abs(ref - c0).mean(1)) / 40, 0, 1)
        strength *= np.clip((c0.mean(1) - 22.0) / 45.0, 0.2, 1.0)
        good = ok & (strength > 0.12)
        if short:
            strength *= 0.68
        if good.sum() < (0.2 if short else 0.35) * len(wall):
            continue
        wall, colors = wall[good], c0[good]
        # Photograph the fitted surface at its actual depth. Keep the
        # rendered layer within one source texel of the plane.
        if adaptive:
            wall[:, :2] += n * min(.72 * pitch, .11 * cell)
        tree = cKDTree(wall)
        level = colors.mean(1)
        for start_idx in range(0, len(wall), 24000):
            sl = slice(start_idx, start_idx + 24000)
            near = tree.query(wall[sl], k=min(len(wall), 15), workers=2)[1]
            boost = np.clip((level[sl] - level[near].mean(1)) * 0.58, -21, 21)
            colors[sl] = np.clip(colors[sl] + boost[:, None], 0, 255)

        # Suppress near-plane clouds where the observed facade covers the wall.
        coverage = map_coordinates(
            gaussian_filter(mask.astype("f"), 0.8) * support,
            ((local - start) / cell).T,
            order=1,
        )
        attenuate |= (abs(delta) < cell * 1.36) & (coverage > (0.88 if short else 0.76))
        if not short:
            haze = (delta > 0) & (delta < 3.4 * cell) & (coverage > 0.64)
            # Limit the overlap of fuzzy, wide lobes that sit in front of a
            # photo-supported wall, preserving protruding small features.
            for j in range(3):
                scale = v[f"scale_{j}"]
                scale[candidates[haze]] = np.minimum(scale[candidates[haze]], np.log(cell * 0.33))
        block = np.zeros(len(wall), dtype=v.dtype)
        for j, axis in enumerate("xyz"):
            block[axis] = wall[:, j]
            block[f"f_dc_{j}"] = (colors[:, j] / 255 - 0.5) / 0.28209479177
            block[f"scale_{j}"] = np.log(spacing * (0.66 if j < 2 else 0.17))
        alpha = np.clip(strength[good] * 0.84, 0.02, 0.84)
        block["opacity"] = np.log(alpha / (1 - alpha))
        rot = Rotation.from_matrix(np.array([[t[0], 0, n[0]], [t[1], 0, n[1]], [0, 1, 0]])).as_quat()
        for i, num in enumerate(np.roll(rot, 1)):
            block[f"rot_{i}"] = num
        planes.append((n, a))
        panels.append(block)
        if sum(len(panel) for panel in panels) >= capacity:
            break
    if not panels:
        return v, 0, 0
    # Keep the trained layer behind the photographic samples. At corners two
    # panels can share splats, so reduce their log-odds only once.
    v["opacity"][candidates[attenuate]] -= 1.6
    return (
        np.concatenate([v] + panels),
        int(attenuate.sum()),
        sum(len(panel) for panel in panels),
    )


def contour(v, sparse, support=None):
    if len(sparse) < 12:
        return v
    xyz = np.column_stack([v[q] for q in "xyz"])
    lo, hi = np.percentile(sparse, [1, 99], axis=0)
    length = np.max(hi[:2] - lo[:2])
    if length <= 0:
        return v
    step = length / 192
    z = np.median(sparse[:, 2])
    radius = np.linalg.norm(xyz[:, :2] - np.median(sparse[:, :2], axis=0), axis=1) / length
    height = (xyz[:, 2] - z) / step
    # Filter individual airborne points against observed 3D tracks. Disconnected
    # buildings and roads are legitimate parts of an aerial survey.
    ids = np.flatnonzero((radius > 0.235) & (height > 1.5))
    tree = cKDTree(sparse)
    dist = tree.query(xyz[ids], k=[1, 4, 5], workers=2)[0] / step
    nearby = cKDTree(sparse[:, :2]).query(xyz[ids, :2], k=12, workers=2)[1]
    top = np.max(sparse[nearby, 2], axis=1)
    if support is not None and len(support) >= 5:
        measured = cKDTree(support).query(xyz[ids], k=[1, 4, 5], workers=2)[0] / step
        confirmed = measured[:, 2] < 1.5
        dist[confirmed] = np.minimum(dist[confirmed], measured[confirmed])
        top[confirmed] = np.maximum(top[confirmed], xyz[ids[confirmed], 2])
    keep = np.ones(len(v), bool)
    keep[ids] = (xyz[ids, 2] < top + step * 2.5) & ((dist[:, 2] < 5.4) | (dist[:, 0] < 2.7))
    # Limit long axes in weakly constrained patches without enlarging small splats.
    ceiling = np.full(len(v), np.inf, dtype="f")
    # A broad, flat roof splat can be the only occluder of the wall below.
    # Height alone is not evidence of a spike. limit_spikes already handles
    # unsupported long axes inside the scene without shrinking both tangents.
    ceiling[radius > 0.30] = np.log(step * 0.58)
    ceiling[ids] = np.log(step * np.clip(0.57 - 0.145 * dist[:, 0], 0.22, 0.57))
    # A cluster of sparse points may describe a fence or column. Test the
    # observed local thickness before accepting a detached highlight.
    weak = (dist[:, 0] > 1.45) & (dist[:, 2] > 3.7)
    keep[ids[weak]] &= xyz[ids[weak], 2] < top[weak] + step * 0.5
    isolated = (radius[ids] > 0.4) & (dist[:, 0] > 1.8) & (dist[:, 1] > 3.3)
    keep[ids[isolated]] = False
    for i in range(3):
        axis = v[f"scale_{i}"]
        np.minimum(axis, ceiling, out=axis)
    return v[keep]


def enhance(v, sparse):
    xyz = np.column_stack([v[q] for q in "xyz"])
    lo, hi = np.percentile(sparse, [1, 99], axis=0)
    step = np.max(hi[:2] - lo[:2]) / 192
    z = np.median(sparse[:, 2])
    ids = np.flatnonzero((xyz[:, 2] < z + step * 12) & (v["opacity"] > -0.8))
    color = np.column_stack([v[f"f_dc_{i}"][ids] for i in range(3)])
    # Local detail boost relative to neighbouring 3D radiance, without blending around silhouette gaps.
    tree = cKDTree(xyz[ids])
    for start in range(0, len(ids), 30000):
        sl = slice(start, start + 30000)
        dist, index = tree.query(xyz[ids[sl]], k=12, workers=2, distance_upper_bound=step * 0.92)
        index = np.where(np.isfinite(dist), index, index[:, :1])
        delta = color[sl] - color[index].mean(1)
        amount = np.clip(delta.mean(1) * 0.55, -0.23, 0.23)
        for j in range(3):
            v[f"f_dc_{j}"][ids[sl]] += amount
    return v


def canopy_grid(mask, budget=385000):
    """Interleave adjacent grid resolutions without dropping active cells.

    A single global integer factor can cut the entire canopy from 3x3
    to 2x2 samples on a one-cell change in the support mask. Allocate
    whole subgrids across occupied cells and preserve their physical area.
    """
    cells = np.column_stack(np.nonzero(mask))
    n = len(cells)
    if not n:
        return np.empty((2, 0)), np.empty(0)
    # The coarse map is at most 371 x 371, smaller than the normal budget.
    if n > budget:
        raise ValueError("canopy budget cannot cover all active cells")
    low = min(7, int(np.sqrt(budget / n)))
    extra = 0 if low == 7 else (budget - n * low**2) // (2 * low + 1)
    index = np.arange(n, dtype=np.int64)
    dense = (index + 1) * extra // n > index * extra // n
    grids = []
    scales = []
    for factor, selected in ((low, ~dense), (low + 1, dense)):
        if not np.any(selected):
            continue
        offsets = (np.indices((factor, factor)).reshape(2, -1) + 0.5) / factor - 0.5
        xy = (cells[selected].T[:, :, None] + offsets[:, None, :]).reshape(2, -1)
        grids.append(xy)
        scales.append(np.full(xy.shape[1], 1.0 / factor))
    return np.concatenate(grids, axis=1), np.concatenate(scales)


def canopy(v, s, original, source):
    lo, hi = np.percentile(s, [1, 99], axis=0)
    length = np.max(hi[:2] - lo[:2])
    step = length / 360
    center = np.median(s, axis=0)
    origin = lo[:2] - step * 5
    shape = np.ceil((hi[:2] - lo[:2]) / step).astype(int) + 11
    xyz = np.column_stack([v[q] for q in "xyz"])
    ij = np.rint((xyz[:, :2] - origin) / step).astype(int)
    valid = (
        ((ij >= 0) & (ij < shape)).all(axis=1)
        & (v["opacity"] > -0.25)
        & (xyz[:, 2] > center[2] - length * 0.055)
    )
    ijv = tuple(ij[valid].T)
    top = np.full(shape, -np.inf)
    np.maximum.at(top, ijv, xyz[valid, 2])
    valid_top = np.isfinite(top)

    def smooth(weights):
        return gaussian_filter(weights.astype("f"), 1.3)

    z = smooth(np.where(valid_top, top, 0)) / np.maximum(smooth(valid_top), 1e-5)
    rough = np.sqrt(np.maximum(0, smooth((z - smooth(z)) ** 2)))
    co = np.indices(shape).reshape(2, -1).T * step + origin
    near = cKDTree(s[:, :2]).query(co, k=5, workers=2)[1]
    supported = (np.abs(z.ravel() - np.median(s[near, 2], axis=1)) < step * 8).reshape(shape)
    candidate = (
        valid_top & (z > center[2] - step * 5) & (z < center[2] + step * 28) & (rough > step * 0.068)
    )
    candidate &= (smooth(valid_top) > 0.66) & supported
    mask = gaussian_filter(candidate.astype("f"), 1.3) > 0.5
    if mask.sum() < 200:
        return v
    coords, relative_spacing = canopy_grid(mask)
    pts = np.column_stack((coords.T * step + origin, map_coordinates(z, coords, order=1) + step * 0.77))
    # Prefer near-nadir views for the upper surface.
    views = sorted(
        (im for im in original.images.values() if im.has_pose),
        key=lambda im: im.viewing_direction()[2],
    )
    pixels = np.zeros((len(pts), 3), "f")
    seen = np.zeros(len(pts), np.uint8)
    agreement = np.zeros(len(pts), bool)
    for im in views[:7]:
        remaining = np.flatnonzero(~agreement)
        if not len(remaining):
            break
        check, inside = sample_source(im, source, pts[remaining])
        idx = remaining[inside]
        ok = (seen[idx] > 0) & (np.abs(pixels[idx] - check[inside]).mean(1) < 59)
        agreement[idx[ok]] = True
        new = seen[idx] == 0
        pixels[idx[new]] = check[inside][new]
        seen[idx] += 1
    green = (pixels[:, 1] > pixels[:, 2] * 1.13) & (pixels[:, 1] > pixels[:, 0] * 0.80)
    chosen = green & agreement
    spacing = step * relative_spacing[chosen]
    pts, pixels = pts[chosen], pixels[chosen]

    # Add luminance detail only on the multi-view supported canopy.
    if len(pts):
        level = pixels.mean(1)
        tree = cKDTree(pts)
        for start in range(0, len(pts), 24000):
            sl = slice(start, start + 24000)
            near = tree.query(pts[sl], k=min(len(pts), 15), workers=2)[1]
            if near.ndim == 2:
                delta = np.clip((level[sl] - level[near].mean(1)) * 0.96, -38, 38)
                pixels[sl] = np.clip(pixels[sl] + delta[:, None], 0, 255)
    leaf = np.zeros(len(pts), dtype=v.dtype)
    for j, axis in enumerate("xyz"):
        leaf[axis] = pts[:, j]
        leaf[f"f_dc_{j}"] = (pixels[:, j] / 255 - 0.5) / 0.28209479
        leaf[f"scale_{j}"] = np.log(spacing * (0.73 if j < 2 else 0.47))
    leaf["rot_0"] = 1
    leaf["opacity"] = 0.6
    return np.concatenate((v, leaf))


def inclined_planes(points, length, ground):
    """Find sloped roof faces from track consensus; never infer unseen eaves."""
    tolerance = length / 1050
    active = np.flatnonzero(points[:, 2] > ground + 0.065 * length)
    rng = np.random.default_rng(19)
    for _ in range(12):
        if len(active) < 90:
            break
        anchors = points[active]
        probe = anchors[:: max(1, len(active) // 2500)]
        tri = probe[rng.integers(0, len(probe), size=(640, 3))]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        ok = (np.abs(n[:, 2]) > 0.68) & (np.abs(n[:, 2]) < 0.97)
        if not np.any(ok):
            break
        normals = n[ok]
        offset = (normals * tri[ok, 0]).sum(1)
        votes = (np.abs(probe @ normals.T - offset) < tolerance).sum(0)
        best = votes.argmax()
        normal, a = normals[best], offset[best]
        for _ in range(2):
            support = np.abs(anchors @ normal - a) < tolerance
            if support.sum() < 65:
                return
            patch = anchors[support]
            values, basis = np.linalg.eigh(np.cov(patch.T))
            normal = basis[:, 0] * np.sign(basis[2, 0])
            a = np.median(patch @ normal)
        ids = active[support]
        active = active[~support]
        if 0.68 < normal[2] < 0.97 and values[1] > (length / 160) ** 2:
            yield normal, a, ids


def roof_detail_alpha(detail, level, means, weight):
    """Favor observed tile edges; preserve learned radiance on uniform areas."""
    signal = np.abs(detail) + 0.3 * np.abs(level - means)
    return np.clip((weight - 0.79) * 3.9, 0, 1) * np.clip((signal - 2) / 12, 0, 1) * 0.32


def roof_detail(vertices, sparse, original, source, adaptive=False, relief=None):
    length = np.max(np.ptp(np.percentile(sparse, [1, 99], 0)[:, :2], 0))
    ground = np.median(sparse[:, 2])
    cell = length / 440
    xyz = np.column_stack([vertices[q] for q in "xyz"])
    valid_data = (xyz[:, 2] > ground + 0.055 * length) & (vertices["opacity"] > -3.4)
    data = xyz[valid_data]
    diffuse = np.column_stack([vertices[f"f_dc_{j}"][valid_data] for j in range(3)])
    diffuse = np.clip((diffuse * 0.28209479 + 0.5) * 255, 0, 255)
    tree = cKDTree(data)
    panels = []
    budget = 325000 if adaptive else 175000
    for n, a, ids in inclined_planes(sparse, length, ground):
        if len(ids) < 140 or n[2] > 0.916:
            continue
        u = np.array([n[1], -n[0], 0])
        u /= np.linalg.norm(u)
        basis = np.column_stack([u, np.cross(n, u), n])
        uv = sparse[ids] @ basis[:, :2]
        lo, hi = np.percentile(uv, [1, 99], 0)
        origin = lo - 4 * cell
        shape = np.ceil((hi - lo) / cell).astype(int) + 9
        if np.max(shape) > 390:
            continue
        coords = data[np.abs(data @ n - a) < 1.15 * cell] @ basis[:, :2]

        def counts(xy, sigma, origin=origin, shape=shape):
            index = np.rint((xy - origin) / cell).astype(int)
            index = index[((index >= 0) & (index < shape)).all(1)]
            observed = np.zeros(shape, "f")
            np.add.at(observed, tuple(index.T), 1)
            return gaussian_filter(observed, sigma)

        density = counts(coords, 1.35)
        mask = (density > 0.26) & (counts(uv, 3.2) > 0.021)
        # Low-texture and reflective tiles can have tracks only along the
        # ridge and eave. Allow small gaps when the learned plane is nearby.
        mask |= (counts(coords, 3.5) > 0.04) & (counts(uv, 7.5) > 0.007)
        mask = binary_fill_holes(binary_closing(mask, iterations=4))
        regions, count = label(binary_fill_holes(binary_closing(mask, iterations=2)))
        if not count:
            continue
        mask = (regions > 0) & (np.bincount(regions.ravel())[regions] > 125)
        if mask.sum() < 150:
            continue
        # Rasterize only supported cells at source-photo spacing.
        density_limit = 5
        offset = cell * .39
        if adaptive:
            center = np.median(sparse[ids], axis=0)
            pitches = [footprint(im, center, n) for im in original.images.values()
                       if im.has_pose and (im.projection_center()-center) @ n > 0]
            if len(pitches) < 3:
                continue
            pitch = np.percentile(pitches, 20)
            density_limit = min(9, max(2, int(np.rint(cell / max(pitch, 1.e-6)))))
            offset = min(.72 * pitch, cell * .22)
        factor = min(density_limit, int(np.sqrt(budget / mask.sum())))
        if factor < 2:
            continue
        spacing = cell / factor
        offsets = (np.indices((factor, factor)).reshape(2, -1) + 0.5) / factor - 0.5
        grid = (np.array(np.nonzero(mask))[:, :, None] + offsets[:, None, :]).reshape(2, -1)
        weight = map_coordinates(gaussian_filter(mask.astype("f"), 1), grid, order=1)
        pts = (origin + grid.T * cell) @ basis[:, :2].T + n * a
        if relief is not None:
            pts = relief.displace(pts, basis)
        center = pts.mean(0)
        rays = [(im, im.projection_center() - center) for im in original.images.values() if im.has_pose]
        views = sorted(
            rays,
            key=lambda pair: pair[1] @ n / max(np.linalg.norm(pair[1]), 1e-6) ** 1.6,
            reverse=True,
        )
        samples = []
        for im, ray in views[:8]:
            if ray @ n < 0.1 * length:
                break
            rgb, inside = sample_source(im, source, pts)
            if inside.mean() < 0.91:
                continue
            samples.append((rgb, inside))
            if len(samples) == 4:
                break
        if len(samples) < 3:
            continue
        # Choose one coherent photo per face. Use the others for occlusion
        # checks, never to average away the tile pattern.
        median = np.median(np.stack([rgb for rgb, _ in samples]), 0)
        diffs = [np.abs(rgb - median).mean(1) for rgb, _ in samples]
        key = np.argmin([np.mean(np.minimum(d, 70)) for d in diffs])
        pixels, inside = samples[key]
        agree = np.sum(
            [visible & (np.abs(rgb - pixels).mean(1) < 34) for rgb, visible in samples],
            0,
        )
        good = inside & (agree >= 2) & (weight > 0.62) & (diffs[key] < 48)
        if good.sum() < 0.36 * len(pts):
            continue
        # Sharpen in the plane's tangent space without darkening mask boundaries.
        level = pixels.mean(1)
        ij = tuple(np.rint((grid + 0.5) * factor - 0.5).astype(int))
        image = np.zeros(shape * factor, "f")
        image[ij] = level
        valid = np.zeros_like(image)
        valid[ij] = 1
        blur = gaussian_filter(image, 1.45)[ij] / np.maximum(gaussian_filter(valid, 1.45)[ij], 1e-5)
        # Reject glints at ridges and rays that actually see the wall behind
        # the eave. Compare with a local radiance estimate before adding detail.
        if len(data) < 8:
            break
        dist, nearest = tree.query(pts, k=8, workers=2)
        base = diffuse[nearest].mean(1)
        delta = pixels - base
        good &= (dist[:, 0] < cell * 1.6) & (np.abs(delta).mean(1) < 42)
        # Attenuate isolated specular lines relative to the local face.
        means = gaussian_filter(image, factor * 2.4)[ij] / np.maximum(
            gaussian_filter(valid, factor * 2.4)[ij], 1e-5
        )
        detail = np.clip(level - blur, -18, 18)
        excess = np.clip(level - means - 16, 0, 95)
        if not good.any():
            continue
        exposure = level - np.median(level[good])
        adjusted = np.clip(
            pixels + (detail - excess - 0.58 * np.clip(exposure - 8, 0, 80))[:, None],
            0,
            255,
        )
        good &= (np.abs(level - means) < 37) & (means > 34) & (exposure < 32)
        # Concentrate the finite splat budget on local contrast, preserving
        # learned view dependence on uniform and specular areas.
        alpha = roof_detail_alpha(detail, level, means, weight)
        # Only texture a continuous face where three photographs agree.
        fill = (agree >= 3) & (diffs[key] < 29) & (weight > 0.86)
        if not adaptive:
            fill &= map_coordinates(density, grid, order=1) < 3.8
        # Avoid painting walls or lower roof extensions beyond a sloping edge.
        fill &= np.abs((data[nearest[:, 0]] - pts) @ n) < cell * 1.8
        alpha[fill] = np.maximum(alpha[fill], 0.74 * weight[fill])
        good |= (
            fill
            & inside
            & (dist[:, 0] < cell * 4.1)
            & (np.abs(delta).mean(1) < 54)
            & (np.abs(exposure) < 34)
        )
        # Only reduce the foreground blur where a continuous patch of
        # mutually consistent rays has actually been retained.
        confidence = np.zeros(shape, "f")
        np.add.at(confidence, tuple(np.rint(grid[:, good & fill]).astype(int)), 1 / factor**2)
        nearby = np.flatnonzero(valid_data & (abs(xyz @ n - a) < cell * 2.2))
        local = ((xyz[nearby] @ basis[:, :2] - origin) / cell).T
        covered = map_coordinates(gaussian_filter(confidence, 1.2), local, order=1) > 0.52
        for j in range(3):
            scale = vertices[f"scale_{j}"]
            scale[nearby[covered]] = np.minimum(scale[nearby[covered]], np.log(cell * 0.62))
        good &= alpha > 0.04
        if not good.any():
            continue
        layer = np.zeros(good.sum(), dtype=vertices.dtype)
        for j, q in enumerate("xyz"):
            layer[q] = pts[good, j] + n[j] * offset
            layer[f"scale_{j}"] = np.log(spacing * (0.68 if j < 2 else 0.15))
            layer[f"f_dc_{j}"] = (adjusted[good, j] / 255 - 0.5) / 0.28209479
        alpha = alpha[good]
        layer["opacity"] = np.log(alpha / (1 - alpha))
        for j, val in enumerate(np.roll(Rotation.from_matrix(basis).as_quat(), 1)):
            layer[f"rot_{j}"] = val
        panels.append(layer)
        budget -= len(layer)
        if budget < 3000:
            break
    return np.concatenate([vertices, *panels]) if panels else vertices


def restore(vertices, model, originals, source, sparse, report, support=None, relief=None):
    data = contour(vertices, sparse, support)
    report["removedFringe"] = len(vertices) - len(data)
    data = enhance(data, sparse)
    before = len(data)
    data = canopy(data, sparse, originals, source)
    report["canopySplats"] = len(data) - before
    adaptive = bool(report.get("surfacePrior"))
    data, attenuated, added = add_detail(data, model, originals, source, adaptive, relief)
    report["attenuatedFacadeSplats"] = attenuated
    report["facadeSplats"] = added
    before = len(data)
    data = roof_detail(data, sparse, originals, source, adaptive, relief)
    report["roofSplats"] = len(data) - before
    report["splats"] = len(data)
    return data


def supported_panels(model, samples, originals, source, sections=facade_sections):
    """Find limited wall patches from posed tracks and corroborated stereo depths.

    Mask codes in UV row-major order: 0 unknown, 1 enclosed with three
    confirming photos, 2 directly observed, 3 directly observed and enclosed.
    """
    # Every candidate originates at a set of tracks with registered cameras.
    if samples is None or len(samples) < 120:
        return []
    tracks = [
        p for p in model.points3D.values() if p.track.length() >= 3 and p.error <= 2
    ]
    if len(tracks) < 80:
        return []
    cloud = np.array([p.xyz for p in tracks])
    length = np.ptp(np.percentile(cloud[:, :2], [1, 99], axis=0), axis=0).max()
    if not np.isfinite(length) or length <= 0:
        return []
    ground = np.median(cloud[:, 2])
    centers = {
        i: im.projection_center()[:2] for i, im in model.images.items() if im.has_pose
    }
    step = min(0.30, max(0.08, length / 350))
    valid = np.isfinite(samples[:, :5]).all(axis=1)
    xyz = samples[valid & (samples[:, 3] >= 2) & (samples[:, 4] < 0.13), :3].astype("f")
    if len(xyz) < 120:
        return []
    panels = []
    verify = []
    cameras = {}
    cost = 0
    for n, a, t, ids, uv, lo, hi in sections(cloud, length, ground):
        if len(ids) < 40 or np.min(hi - lo) < 12 * step:
            continue
        votes = [
            np.sign(centers[e.image_id] @ n - a)
            for idx in ids
            for e in tracks[idx].track.elements
            if e.image_id in centers
        ]
        if not votes or abs(sum(votes)) < 0.45 * len(votes):
            continue
        if sum(votes) < 0:
            n, a = -n, -a
        if any(
            abs(n @ other["n"]) > 0.997
            and abs(a - np.sign(n @ other["n"]) * other["a"]) < step
            for other in panels
        ):
            continue
        size = np.ceil((hi - lo) / step).astype(int) + 1
        if len(panels) >= 64:
            break
        if np.max(size) > 300 or cost + np.prod(size) > 130000:
            continue
        depth = xyz[:, 0] * n[0] + xyz[:, 1] * n[1] - a
        near = np.flatnonzero(np.abs(depth) < min(0.27, max(0.12, step * 1.15)))
        if len(near) < 120:
            continue
        patch = np.column_stack([xyz[near, :2] @ t, xyz[near, 2]])
        inside = np.all((patch >= lo) & (patch <= hi), axis=1)
        if np.count_nonzero(inside) < 120:
            continue
        offset = np.median(depth[near[inside]])
        residual = depth[near] - offset
        reliable = np.abs(residual) < min(0.16, max(0.08, step * 0.8))
        if np.sum(reliable & inside) < max(100, 0.5 * inside.sum()):
            continue
        # Work in facade UV coordinates. A scattered set of edge observations
        # alone cannot support a large wall or an extension past the perimeter.
        size = size.astype(int)
        xy = np.indices(size).reshape(2, -1).T * step + lo
        dist, nearest = cKDTree(uv).query(xy, k=24, workers=1)
        delta = uv[nearest] - xy[:, None, :]
        angles = np.sort(np.arctan2(delta[:, :, 1], delta[:, :, 0]), axis=1)
        gap = np.diff(angles, axis=1, append=angles[:, :1] + 2 * np.pi).max(axis=1)
        d, _ = cKDTree(patch[reliable]).query(xy, k=12, workers=1)
        bounds = np.minimum(xy - lo, hi - xy).min(axis=1)
        observed = (d[:, 0] < step * 1.25) & (d[:, 7] < step * 2.8)
        interior = (gap < np.pi * 0.87) & (bounds > 3 * step) & (dist[:, 0] < step * 12)
        # Require measurements within the same bounded patch, even in
        # low-texture recesses where the closest stereo samples are sparse.
        enclosed = interior & (d[:, 0] < step * 4) & (d[:, 7] < step * 6)
        mask = np.where(observed & (dist[:, 0] < 8 * step), 2, 0)
        mask[enclosed] = 1
        mask[enclosed & observed] = 3
        if (mask > 0).mean() < 0.18:
            continue
        # In a smooth recess require agreement in independent photographs.
        # Pass only locations where there are sparse depth measurements to
        # the photometric test. Other locations keep their direct support.
        holes = np.flatnonzero(mask == 1)
        if len(holes):
            names = Counter(
                e.image_id
                for idx in ids
                for e in tracks[idx].track.elements
                if e.image_id in centers and centers[e.image_id] @ n - a > 4 * step
            )
            center = (a + offset) * n + t * (lo[0] + hi[0]) * 0.5
            for camera, count in names.most_common(6):
                eye = centers[camera] - center
                if count < 4 or eye @ n < 0.16 * np.linalg.norm(eye):
                    continue
                cameras.setdefault(model.images[camera].name, []).append(len(panels))
        xyz_patch = np.column_stack(
            [(a + offset) * n + xy[holes, 0:1] * t, xy[holes, 1]]
        )
        verify.append((holes, xyz_patch, []))
        panels.append(
            {
                "n": n.tolist(),
                "a": float(a + offset),
                "t": t.tolist(),
                "origin": lo.tolist(),
                "shape": size.tolist(),
                "step": float(step),
                "mask": (mask.astype("u1") + 48).tobytes().decode("ascii"),
            }
        )
        cost += len(mask)
    # Decode one quarter-size original at a time, sharing it across walls.
    for name, candidates in cameras.items():
        if originals is None or source is None:
            continue
        image = originals.find_image_with_name(name)
        if image is None or not image.has_pose:
            continue
        pose, cam = image.cam_from_world(), image.camera
        draft = (max(1, cam.width // 4), max(1, cam.height // 4))
        pixels = source_pixels(source / name, draft)
        if pixels is None:
            continue
        size = np.array([cam.width, cam.height])
        for i in candidates:
            _, positions, readings = verify[i]
            camera_xyz = positions @ pose.rotation.matrix().T + pose.translation
            uv = cam.img_from_cam(camera_xyz)
            inside = (camera_xyz[:, 2] > 0) & np.isfinite(uv).all(axis=1)
            inside &= ((uv > 8) & (uv < size - 8)).all(axis=1)
            colors = np.full((len(positions), 3), np.nan, dtype="f")
            if inside.any():
                coords = (uv[inside] / size * pixels.shape[1::-1] - 0.5)[:, ::-1].T
                for c in range(3):
                    colors[inside, c] = map_coordinates(
                        pixels[:, :, c], coords, order=1
                    )
            readings.append(colors)
    for panel, (holes, _, readings) in zip(panels, verify):
        if not len(holes):
            continue
        confirmed = np.zeros(len(holes), dtype=bool)
        for c in readings:
            compatible = sum(np.abs(c - other).mean(axis=1) < 25 for other in readings)
            confirmed |= compatible >= 3
        mask = bytearray(panel["mask"], "ascii")
        for index in holes[~confirmed]:
            mask[index] = 48
        panel["mask"] = mask.decode("ascii")
    return panels


def wall_positions(patch, grid, relief):
    """Use the same measured relief for the coverage test and image lookup."""
    uv = np.asarray(patch["origin"]) + grid * patch["step"]
    n = np.r_[patch["n"], 0.0]
    t = np.r_[patch["t"], 0.0]
    up = np.array([0., 0., 1.])
    points = n * patch["a"] + uv[:, :1] * t + uv[:, 1:] * up
    if relief is None:
        return points
    return relief.displace(points, np.column_stack([t, up, n]))


def paint_walls(v, patches, originals, source, report, relief=None):
    """Add thin photo-coloured splats only on supported, untextured facade cells."""
    budget = 240000
    seen = []
    panels = []
    facade_count = report.get("facadeSplats", 0)
    end = len(v) - report.get("roofSplats", 0)
    prior = v[end - facade_count : end]
    textured = (
        cKDTree(np.column_stack([prior[q] for q in "xyz"])) if len(prior) else None
    )
    for p in patches:
        n = np.r_[p["n"], 0.0]
        offset = p["a"]
        if any(
            abs(n @ prev) > 0.996 and abs(offset - a * np.sign(n @ prev)) < p["step"]
            for prev, a in seen
        ):
            continue
        mask = np.frombuffer(p["mask"].encode("ascii"), "u1").reshape(p["shape"]) > 48
        centers = np.array(np.nonzero(mask)).T
        if not len(centers):
            continue
        step = p["step"]

        mid = wall_positions(p, centers, relief)
        if textured is not None:
            missing = textured.query(mid, workers=2)[0] > step * 0.70
            centers, mid = centers[missing], mid[missing]
        if not len(mid) or len(mid) < 0.08 * mask.sum():
            continue
        center = np.mean(mid, axis=0)
        angles = []
        for im in originals.images.values():
            if not im.has_pose:
                continue
            ray = im.projection_center() - center
            distance = np.linalg.norm(ray)
            if distance <= 0:
                continue
            incidence = ray @ n / distance
            if incidence < 0.25:
                continue
            c = im.camera
            pose = im.cam_from_world()
            camera_xyz = mid @ pose.rotation.matrix().T + pose.translation
            pixels = c.img_from_cam(camera_xyz)
            inside = (camera_xyz[:, 2] > 0) & np.all(
                (pixels > 8) & (pixels < [c.width - 8, c.height - 8]), 1
            )
            if inside.mean() < 0.25:
                continue
            score = np.sqrt(incidence) * c.mean_focal_length() / distance
            angles.append((score * inside.mean(), im, ray / distance))
        best = []
        for _, im, axis in sorted(angles, key=lambda v: -v[0]):
            if all(axis @ v < 0.9986 for _, v in best):
                best.append((im, axis))
            if len(best) == 5:
                break
        if len(best) < 3:
            continue
        factor = min(6, int(np.sqrt(budget / len(mid))))
        if factor < 2:
            continue
        spacing = step / factor
        ij = (np.indices((factor, factor)).reshape(2, -1).T + 0.5) / factor - 0.5
        grid = (centers[:, None, :] + ij[None, :, :]).reshape(-1, 2)
        weight = map_coordinates(
            gaussian_filter(mask.astype("f"), 0.78), grid.T, order=1
        )
        xyz = wall_positions(p, grid, relief)
        images = [sample_source(im, source, xyz) for im, _ in best]
        # Select a single front-facing photograph, with other views as
        # independent occlusion checks. Keep the source exposure unchanged.
        support = []
        for pixels, ok in images:
            differences = [np.abs(rgb - pixels).mean(axis=1) for rgb, _ in images]
            agrees = np.sum(
                [
                    visible & (diff < 34)
                    for (_, visible), diff in zip(images, differences)
                ],
                axis=0,
            )
            mask0 = ok & (agrees >= 3)
            support.append((mask0, agrees))
        idx = max(
            range(len(images)), key=lambda i: support[i][0].sum() / (1 + 0.08 * i)
        )
        pixels, inside = images[idx]
        good, count = support[idx]
        # Allow high-contrast frames with two agreeing views in a region
        # where the adjoining samples have excellent multiview coverage.
        avg = good.reshape(-1, factor * factor).mean(1).repeat(factor * factor)
        good = (good | (inside & (count >= 2) & (avg > 0.70))) & (weight > 0.62)
        if good.sum() < len(xyz) * 0.22:
            continue
        block = np.zeros(good.sum(), dtype=v.dtype)
        for j, axis in enumerate("xyz"):
            block[axis] = xyz[good, j] + n[j] * spacing * 0.52
            block[f"f_dc_{j}"] = (pixels[good, j] / 255 - 0.50) / 0.28209479
            block[f"scale_{j}"] = np.log(spacing * (0.70 if j < 2 else 0.11))
        tangent = np.array([-n[1], n[0], 0])
        basis = np.column_stack([tangent, [0, 0, 1], n])
        for j, a in enumerate(np.roll(Rotation.from_matrix(basis).as_quat(), 1)):
            block[f"rot_{j}"] = a
        alpha = np.clip((weight[good] - 0.50) * 1.9, 0.08, 0.90) * np.clip(
            avg[good] * 1.5, 0.20, 1.0
        )
        block["opacity"] = np.log(alpha / (1 - alpha))
        panels.append(block)
        budget -= len(block)
        seen.append((n, offset))
        if budget < 3000:
            break
    report["verifiedWallSplats"] = sum(map(len, panels))
    return np.concatenate([v] + panels) if panels else v
