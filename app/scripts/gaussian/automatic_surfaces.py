"""Automatic surface proposals from aligned images and source photogrammetry."""

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def _height(c):
    h, w = c.depth.shape
    a = c.R[:2, 2] / np.diag(c.K)[:2]
    scale = (
        (np.arange(w, dtype="f") + 0.5 - c.K[0, 2]) * a[0]
        + (np.arange(h, dtype="f")[:, None] + 0.5 - c.K[1, 2]) * a[1]
        + c.R[2, 2]
    )
    return np.where(c.depth > 0, c.C[2] + scale * c.depth, np.nan)


def _read(path, c):
    with Image.open(path / c.name) as im:
        return np.array(im.convert("RGB"))


def _groups(c, Z, ground):
    h, w = Z.shape
    dz = (c.C[2] - ground) / 720
    z = Z[np.isfinite(Z)]
    if len(z) < w * h * 0.02 or dz <= 0:
        return
    idx = np.rint((z - ground) / dz).astype(int)
    v = gaussian_filter1d(np.bincount(idx.clip(0, 719), minlength=720).astype("f"), 1.25)
    ids = find_peaks(v, distance=18, height=h * w * 0.002)[0]
    for i in ids:
        if not 32 < i < 390:
            continue
        local = abs(Z - (ground + i * dz)) < 4.5 * dz
        area = cv2.morphologyEx(local.astype("u1"), cv2.MORPH_CLOSE, np.ones((11, 11), "u1"))
        _N, L, B, _ = cv2.connectedComponentsWithStats(area, 8)
        for k in np.argsort(-B[1:, 4])[:4] + 1:
            if B[k, 4] < h * w * 0.016:
                break
            good = local & (L == k)
            if good.sum() < h * w * 0.009:
                continue
            yield float(np.median(Z[good])), good


def _project(c, p):
    q = (p - c.C) @ c.R.T @ c.K.T
    return q[..., :2] / np.maximum(q[..., 2:], 1e-6)


def _lift(c, uv, z):
    r = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(c.K).T @ c.R
    t = np.divide(z - c.C[2], r[:, 2], out=np.full(len(r), np.nan), where=np.abs(r[:, 2]) > 1e-7)
    return c.C + r * t[:, None]


def _roof(cam, mask, z):
    if not np.any(mask):
        return
    y, x = np.where(mask)
    world = _lift(cam, np.c_[x + 0.5, y + 0.5], z)[:, :2]
    pitch = abs(cam.C[2] - z) / cam.K[0, 0] * 1.25
    if pitch <= 0 or not np.isfinite(world).all():
        return
    org = world.min(0) - 10 * pitch
    if np.ptp(world, axis=0).max() / pitch > 4000:
        return
    ij = np.rint((world - org) / pitch).astype("i")
    if ij.max() > 4000:
        return
    grid = np.zeros(ij.max(0)[::-1] + 12, "u1")
    grid[ij[:, 1], ij[:, 0]] = 1
    grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((13, 13), "u1"))
    contours = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return
    contour = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(contour)
    if min(rect[1]) <= 0:
        return
    box = cv2.boxPoints(rect) * pitch + org
    return box, cv2.contourArea(contour) / np.prod(rect[1])


def _edge(c, box, z, ground, j):
    p1, p2 = box[[j, (j + 1) % 4]]
    n = p2 - p1
    size = np.linalg.norm(n)
    if size < 1e-8:
        return
    n /= size
    outside = np.array([n[1], -n[0]])
    if ((p1 - box.mean(0)) @ outside) < 0:
        outside = -outside
    if (c.C[:2] - p1) @ outside < 0.095 * (c.C[2] - z):
        return
    upper = _project(c, np.c_[[p1, p2], [z, z]])
    lower = _project(c, np.c_[[p1, p2], [ground, ground]])
    if not np.isfinite([upper, lower]).all():
        return
    d = upper[1] - upper[0]
    length = np.linalg.norm(d)
    if length < c.depth.shape[1] * 0.05 or length > 2 * c.depth.shape[1]:
        return
    d = d / length
    ortho = np.array([d[1], -d[0]])
    if np.mean((lower - upper) @ ortho) < 0:
        ortho = -ortho
    depth = np.mean((lower - upper) @ ortho)
    if depth < 0.025 * c.depth.shape[1]:
        return
    return upper, d, ortho, length, depth


def _scan(im, uv):
    return cv2.remap(im, (uv - 0.5).astype("f"), None, cv2.INTER_LINEAR)


def _cross(c, im, Z, box, z, ground, j):
    region = _edge(c, box, z, ground, j)
    if region is None:
        return
    start, d, ortho, length, depth = region
    gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    _h, w = gray.shape
    radius = max(1, int(0.034 * w))
    a, b = np.meshgrid(np.arange(int(length)), np.arange(-radius, radius))
    uv = start[0] + a[:, :, None] * d + b[:, :, None] * ortho
    g = _scan(gray, uv).astype("f")
    zmap = _scan(np.nan_to_num(Z), uv)
    sm = cv2.GaussianBlur(g, (5, 5), 1.1)
    diff = cv2.Sobel(sm, -1, 0, 1, ksize=3)
    ds = abs(c.C[2] - z) / 100
    inside = np.abs(zmap - z) < 0.68 * ds
    # Look for the outer step into bright masonry at the edge of a roof.
    bnear = cv2.boxFilter(inside.astype("f"), -1, (5, 21), anchor=(2, 20))
    bright = cv2.blur((g > 155).astype("f"), (5, 11), anchor=(2, 0))
    choice = (bnear > 0.27) & (bright > 0.62) & (diff > 35) & (g > 105)
    score = np.where(choice, np.minimum(diff, 180) * np.exp(-0.55 * (b / (0.019 * w)) ** 2), 0.0)
    sk = score.argmax(0)
    best = score.max(0)
    i = np.flatnonzero(best > 0)
    if len(i) < max(0.14 * length, 24):
        return
    # Vote for a line within a small angular range about the measured roof edge.
    yy = sk[i] - radius
    candidates = np.linspace(-0.16, 0.16, 65)
    votes = np.rint(yy[None, :] - (i - 0.5 * length) * candidates[:, None]).astype(int)
    shift = radius + int(length * 0.2) + 3
    weight = np.minimum(best[i], 125.0)
    smoothed = np.stack(
        [gaussian_filter1d(np.bincount(v + shift, weight, minlength=2 * shift), 1.4) for v in votes]
    )
    idx, mode = np.unravel_index(smoothed.argmax(), smoothed.shape)
    near = abs(votes[idx] - (mode - shift)) < 3.5
    if near.sum() < max(22, length * 0.13):
        return
    x = i[near]
    y = yy[near]
    m, t = np.polyfit(x, y, 1)
    fit = np.array([x.min(), x.max()])
    uv0 = start[0] + fit[:, None] * d + (m * fit + t)[:, None] * ortho
    if (fit[1] - fit[0]) < 0.27 * length:
        return
    return x, uv0, start, d, ortho, m, t, length, depth


def _polygon(mask, tolerance=1.1):
    cs = cv2.findContours(mask.astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not cs:
        return []
    return cv2.approxPolyDP(max(cs, key=cv2.contourArea), tolerance, True).reshape(-1, 2).tolist()


def _side(cam, image, Z, roof, z, ground, j, *, references=None):
    hit = _cross(cam, image, Z, roof, z, ground, j)
    if hit is None:
        return
    x, edge, ab, d, n, m, t, length, _depth = hit
    if references is not None:
        references.append((z, edge))
    # Robustly estimate the elevation of the visible parapet.
    edge_samples = ab[0] + x[:, None] * d + (m * x + t)[:, None] * n
    offsets = np.arange(-3, 4)[:, None, None]
    loc = np.floor(edge_samples + offsets * n).astype("i").reshape(-1, 2)
    h, w = Z.shape
    xy = loc[((loc >= 0) & (loc < [w, h])).all(1)]
    zz = Z[xy[:, 1], xy[:, 0]]
    unit = abs(z - cam.C[2]) * 0.001
    zz = zz[np.isfinite(zz) & (zz > z - 4 * unit) & (zz < z + 22 * unit)]
    if len(zz) < len(x) * 1.25:
        return
    bins, count = np.unique(np.rint(zz / unit), return_counts=True)
    core = zz[abs(zz - unit * bins[np.argmax(count)]) < unit * 1.7]
    if len(core) < len(zz) * 0.26:
        return
    top = float(np.median(core))
    # Intersect the measured top edge with the projected gravity lines.
    k = np.arange(max(0, x.min() - int(0.015 * w)), min(int(length), x.max() + int(0.018 * w)))
    line = ab[0] + k[:, None] * d + (m * k + t)[:, None] * n
    ptop = _lift(cam, line, top)
    if not ground < top < cam.C[2] or not np.isfinite(ptop).all():
        return
    rows = int((top - ground) * cam.K[0, 0] / (cam.C[2] - top)) + 1
    if not 12 <= rows <= 4096 or rows * len(k) > 4000000:
        return
    u = np.linspace(0, 1, rows)
    pts = ptop[None, :, :] + (u * (ground - top))[:, None, None] * np.array([0.0, 0.0, 1.0])
    uv = _project(cam, pts)
    g = _scan(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), uv)
    H, W = g.shape
    height = _scan(np.nan_to_num(Z), uv)
    # Stable edge runs in the first section of the facade. Large gaps
    # into the street terminate a run. Enclosed dark windows are retained.
    ref = g[2 : max(8, H // 3)]
    white = ref > 150
    support = white.mean(0) > 0.47
    b = (k >= x.min()) & (k <= x.max())
    support = cv2.morphologyEx(support.astype("u1")[None], cv2.MORPH_CLOSE, np.ones((1, 11), "u1"))[0]
    nr, L, B, _ = cv2.connectedComponentsWithStats(support[None])
    if nr < 2:
        return
    col = L[0] == np.argmax(B[1:, 4]) + 1
    if np.sum(col & b) < len(x) * 0.43:
        return
    valid = (g > 150) & (g < 236)
    # Stop at foreground objects or measured platform edges.
    valid = cv2.morphologyEx(valid.astype("u1"), cv2.MORPH_CLOSE, np.ones((max(5, int(0.08 * H)), 9), "u1"))
    pad = valid.copy()
    pad[0] = 1
    local = cv2.morphologyEx(
        pad, cv2.MORPH_CLOSE, np.ones((max(5, int(0.105 * H)), max(5, int(0.12 * W))), "u1")
    )
    near = (height < 0) & (height > pts[:, :, 2] + unit * 30)
    opened = cv2.morphologyEx(near.astype("u1"), cv2.MORPH_OPEN, np.ones((9, 7), "u1"))
    col = (
        cv2.erode(
            col.astype("u1")[None], np.ones((1, 11), "u1"), borderType=cv2.BORDER_CONSTANT, borderValue=0
        )[0]
        > 0
    )
    # At a curved return the roof contrast continues beyond the straight wall.
    # Keep the contiguous part with little depth support below the parapet.
    occupancy = cv2.blur(((np.abs(height - pts[:, :, 2]) < unit * 18).mean(0)).astype("f")[None], (15, 1))[0]
    covered = np.where((occupancy > 0.117) & col)[0]
    if not col.any():
        return
    center = np.median(np.where(col)[0])
    if len(covered):
        before = covered[covered < center]
        after = covered[covered > center]
        if len(before):
            col[: before.max() + 1] = False
        if len(after):
            col[after.min() :] = False
    if col.sum() < 0.38 * W:
        return
    obstruction = cv2.boxFilter((g > 220).astype("f"), -1, (7, 11)) > 0.48
    stop = np.cumsum(obstruction, axis=0)
    ids = (stop <= 4) & col[None, :] & (local > 0) & (np.cumsum(opened, axis=0) < 6)
    # Reject patches with abundant measured support; leave fused surfaces alone.
    supported = (abs(height - pts[:, :, 2]) < unit * 18) & ids
    if ids.sum() < 0.34 * H * W or supported.sum() > 0.55 * ids.sum():
        return
    mask = np.zeros_like(Z, dtype="u1")
    xy = np.floor(uv[ids]).astype("i")
    xy = xy[((xy >= 0) & (xy < [w, h])).all(1)]
    mask[xy[:, 1], xy[:, 0]] = 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), "u1"))
    outline = _polygon(mask)
    if len(outline) < 3:
        return
    area = cv2.contourArea(np.int32(outline))
    if not h * w * 0.002 < area < h * w * 0.055:
        return
    return (
        top,
        {
            "label": "facade",
            "photo": cam.name,
            "edge": edge.tolist(),
            "outline": outline,
            "spacing": 0.50,
            "original": True,
        },
        int(area),
    )


def _deck(c, rgb, Z, m):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = Z.shape
    # Find a luminous continuous surface supported by a single height mode.
    high = (gray >= 205) & m
    if high.sum() < h * w * 0.012:
        return
    core = cv2.morphologyEx(high.astype("u1"), cv2.MORPH_CLOSE, np.ones((13, 13), "u1"))
    n, L, B, _ = cv2.connectedComponentsWithStats(core)
    if n < 2:
        return
    idx = np.argmax(B[1:, 4]) + 1
    if B[idx, 4] < 0.017 * w * h:
        return
    keep = L == idx
    if not (keep & high).any():
        return
    level = float(np.median(Z[keep & high]))
    near = cv2.dilate(keep.astype("u1"), np.ones((63, 63), "u1"))
    # Grow across seams but not incompatible depths or dark parapets.
    allowed = (gray > 161) & ((abs(Z - level) < abs(level - c.C[2]) * 0.021) | ~np.isfinite(Z))
    area = cv2.morphologyEx((allowed & (near > 0)).astype("u1"), cv2.MORPH_CLOSE, np.ones((13, 11), "u1"))
    area = cv2.morphologyEx(area, cv2.MORPH_OPEN, np.ones((27, 27), "u1"))
    # Keep the connected canopy with the largest projected area.
    outline = _polygon(area)
    if len(outline) < 3:
        return
    count = cv2.contourArea(np.int32(outline))
    if count < 0.02 * h * w or count > 0.15 * w * h:
        return
    y, x = np.where(keep & high)
    center = _lift(c, np.c_[x[::10] + 0.5, y[::10] + 0.5], level)
    if not np.isfinite(center).all():
        return
    return level, outline, count, center


def _paired_footprint(cam, second, outline, other, z):
    """Clip a proposed canopy at unsupported projections of the other roof boundary."""
    h, w = cam.depth.shape
    mask = cv2.fillPoly(np.zeros((h, w), "u1"), [np.int32(outline)], 1)
    second_mask = cv2.fillPoly(np.zeros_like(second.depth, "u1"), [np.int32(other)], 1)
    r = max(2, int(w * 0.002))
    second_mask = cv2.dilate(second_mask, np.ones((2 * r + 1, 2 * r + 1), "u1"))
    yy, xx = np.where(mask)
    p = _lift(cam, np.column_stack([xx, yy]) + 0.5, z)
    q = _project(second, p)
    visible = (
        np.isfinite(q).all(1)
        & (q >= 0).all(1)
        & (q < np.array(second.depth.shape[::-1])).all(1)
        & ((p - second.C) @ second.R[2] > 0)
    )
    y, x = yy[visible], xx[visible]
    u, v = q[visible].astype(int).T
    # Keep directly measured roof surface even if the other image is partially blocked.
    direct = np.abs(_height(cam)[y, x] - z) < 0.009 * abs(cam.C[2] - z)
    mask[y, x] = direct | (second_mask[v, u] > 0)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((r + 1, r + 1), "u1"))
    clipped = _polygon(mask)
    if len(clipped) < 3 or cv2.contourArea(np.int32(clipped)) < len(yy) * 0.6:
        return []
    return clipped


def _cross_match(edge, reference, width):
    """Eave contours at different scales must agree in native image coordinates."""
    d = np.subtract(reference[1], reference[0], dtype=float)
    length = np.linalg.norm(d)
    if length < 1:
        return False
    d /= length
    p = edge - reference[0]
    lo, hi = np.sort(p @ d)
    overlap = min(length, hi) - max(0, lo)
    if hi - lo < 1 or overlap < 0.6 * min(length, hi - lo):
        return False
    return np.max(np.abs(p @ [-d[1], d[0]])) <= max(2, width * 0.002)


def _coarse_sides(cam, image, ground, references):
    """Look for continuous silhouette proposals across an octave.

    Depth discontinuities are sampled without interpolation. A coarse outline
    is only a proposal. The eave must be detected independently in the original
    image, and the full-resolution cameras are used for all subsequent checks.
    """
    from types import SimpleNamespace

    h, w = image.shape[:2]
    if min(w, h) < 480 or not references:
        return
    best = None
    for factor in (2 ** -0.5, 2 ** -0.75, 0.5):
        size = (round(w * factor), round(h * factor))
        scale = np.array([w, h]) / size
        K = np.diag([1 / scale[0], 1 / scale[1], 1]) @ cam.K
        view = SimpleNamespace(
            C=cam.C, R=cam.R, K=K, name=cam.name,
            depth=cv2.resize(cam.depth, size, interpolation=cv2.INTER_NEAREST_EXACT),
        )
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        Z = _height(view)
        for z, mask in _groups(view, Z, ground):
            same = [r for level, r in references if abs(z - level) < 0.004 * (cam.C[2] - level)]
            if not same:
                continue
            roof = _roof(view, mask, z)
            if roof is None or roof[1] < 0.53:
                continue
            for j in range(4):
                proposal = _side(view, small, Z, roof[0], z, ground, j)
                if proposal is None:
                    continue
                top, group, _ = proposal
                edge = np.asarray(group["edge"]) * scale
                if not any(_cross_match(edge, r, w) for r in same):
                    continue
                # Pixel centres for masks, continuous COLMAP coordinates for eaves.
                polygon = np.rint((np.asarray(group["outline"]) + 0.5) * scale - 0.5).astype("i")
                group.update(edge=edge.tolist(), outline=polygon.tolist(), detectionWidth=size[0])
                area = cv2.contourArea(polygon)
                # A source pixel is assigned at most once, even when multiple
                # scales describe the same facade. Compare native footprint.
                if best is None or area > best[2]:
                    best = top, group, area
    if best:
        yield best


def detect(v, cameras, folder):
    """Find bright, under-observed facades and paired canopies in calibrated views.

    This pass uses a gravity-aligned reconstruction. Coordinates in the returned
    polygons are outputs of detection and never supplied by the operator.
    """
    ground = float(np.percentile(v["z"], 12))
    h, w = cameras[0].depth.shape
    if min(h, w) < 48 or any(cam.depth.shape != (h, w) for cam in cameras):
        return {"size": [w, h], "surfaces": [], "heights": {}}
    decks = []
    walls = []
    for c in cameras:
        h, w = c.depth.shape
        Z = _height(c)
        rgb = None
        references = []
        found = False
        for z, good in _groups(c, Z, ground):
            if z - ground < 0.07 * (c.C[2] - ground):
                continue
            if rgb is None:
                rgb = _read(folder, c)
                if rgb.shape[:2] != (h, w):
                    raise ValueError("Image and depth dimensions disagree")
            deck = _deck(c, rgb, Z, good)
            if deck:
                decks.append((c, *deck))
            result = _roof(c, good, z)
            if result is None:
                continue
            box, ratio = result
            if ratio < 0.53:
                continue
            for j in range(4):
                side = _side(c, rgb, Z, box, z, ground, j, references=references)
                if side:
                    walls.append(side)
                    found = True
        if not found and references:
            walls.extend(_coarse_sides(c, rgb, ground, references))
    sections = []
    heights = {}

    # A single view with a strong prior can help only where other views
    # are sparse. Prefer unconstrained multi-view training elsewhere.
    def sparse(p):
        votes = 0
        for c in cameras:
            q = (p - c.C) @ c.R.T
            if q[2] <= 0:
                continue
            pix = c.K @ q
            if np.all((pix[:2] > 0) & (pix[:2] < np.array(c.depth.shape[::-1]) * pix[2])):
                votes += 1
        return votes <= 3

    names = {c.name: c for c in cameras}
    for z, cnt, area in sorted(walls, key=lambda r: -r[-1])[:4]:
        p = _lift(names[cnt["photo"]], np.array(cnt["edge"]), z).mean(0)
        if not sparse(p):
            continue
        cnt["level"] = "wall" + str(len(sections))
        heights[cnt["level"]] = z
        sections.append(cnt)
    done = set()
    for cam, z, out, count, p in sorted(decks, key=lambda d: -d[3]):
        if cam.name in done or not sparse(np.median(p, axis=0)):
            continue
        candidates = []
        for b, z2, line, ct, other in decks:
            if cam is b or b.name in done or abs(z - z2) > abs(cam.C[2] - z) * 0.006:
                continue
            baseline = np.linalg.norm(cam.C - b.C) / abs(cam.C[2] - z)
            if baseline < 0.04 or baseline > 0.68:
                continue
            mask = cv2.fillPoly(np.zeros_like(b.depth, "u1"), [np.int32(line)], 1)
            xy = np.floor(_project(b, p)).astype(int)
            inside = ((xy >= 0) & (xy < mask.shape[::-1])).all(1)
            x, y = xy[inside].T
            overlap = float(mask[y, x].sum() / len(xy))
            if overlap > 0.55:
                candidates.append((overlap, b.name, line, z2))
        if not candidates:
            continue
        overlap, name, second, z2 = max(candidates)
        out = _paired_footprint(cam, names[name], out, second, (z + z2) * 0.5)
        if not out:
            continue
        done.update((cam.name, name))
        key = "deck" + str(len(sections))
        heights[key] = (z + z2) * 0.5
        sections.append(
            {
                "label": "deck",
                "photo": cam.name,
                "outline": out,
                "spacing": 0.72,
                "original": True,
                "paired": name,
                "pairedOutline": second,
                "level": key,
            }
        )
    return {"size": [w, h], "surfaces": sections, "heights": heights}


def rear(cams, v, cfg):
    """Report the far roof edge and a vertical extent hypothesis as metadata only."""
    sections = [s for s in cfg["surfaces"] if s["label"] == "facade"]
    if not sections:
        return
    sec = sections[0]
    c = next(c for c in cams if c.name == sec["photo"])
    top = cfg["heights"][sec["level"]]
    ground = float(np.percentile(v["z"], 12))
    unit = abs(top - c.C[2]) * 0.001
    edge = _lift(c, np.asarray(sec["edge"]), top)[:, :2]
    midpoint = edge.mean(0)
    along = edge[1] - edge[0]
    along /= np.linalg.norm(along)
    if not np.isfinite(edge).all() or not np.isfinite(along).all():
        return
    # Orient the normal to the side facing away from all cameras.
    centers = np.array([b.C[:2] for b in cams])
    if (centers - midpoint).mean(0) @ along > 0:
        along = -along
    east = np.array([along[1], -along[0]])
    if (c.C[:2] - midpoint) @ east > 0:
        east = -east
    line_points = []
    images = []
    extents = []
    local_ground = []
    for b in cams:
        world = np.r_[midpoint, top]
        if (world - b.C) @ b.R[2] <= 0:
            continue
        uv = _project(b, world)
        if ((uv < 0) | (uv >= b.depth.shape[::-1])).any():
            continue
        Z = _height(b)
        for z, mask in _groups(b, Z, ground):
            if not top - unit * 26 < z < top + unit * 1.25:
                continue
            y, x = np.where(mask)
            q = _lift(b, np.c_[x + 0.5, y + 0.5], z)[:, :2] - midpoint
            if np.min(np.linalg.norm(q, axis=1)) > unit * 25:
                continue
            p = q @ east
            end = float(np.percentile(p, 99.3))
            if end < 80 * unit:
                continue
            # Refine the line by the depth-supported upper rim, excluding equipment.
            rim = abs(Z - top) < unit * 3.1
            y, x = np.where(rim)
            q = _lift(b, np.c_[x + 0.5, y + 0.5], top)[:, :2] - midpoint
            s = q @ east
            depth = q @ along
            outer = float(
                np.percentile(
                    (_lift(b, np.column_stack(np.where(mask)[::-1]) + 0.5, z)[:, :2] - midpoint) @ along,
                    99.5,
                )
            )
            use = (s < end) & (s > unit * 5) & (abs(depth - outer) < 36 * unit)
            if use.sum() < 80:
                continue
            line_points.append(q[use])
            extents.append(end)
            images.append(b.name)
            y, x = np.where(np.abs(Z - ground) < unit * 55)
            q = _lift(b, np.c_[x + 0.5, y + 0.5], ground)[:, :2] - midpoint
            good = (q @ east > -end * 0.5) & (q @ east < end * 1.5) & (abs(q @ along - outer) < end * 1.5)
            local_ground.extend(Z[y[good], x[good]][::19])
    if len(set(images)) < 2 or len(local_ground) < 100:
        return
    q = np.vstack(line_points)
    s = q @ east
    d = q @ along
    # Maximal line consensus then re-estimate the inliers continuously.
    slopes = np.linspace(-0.17, 0.17, 71)
    vote = []
    for slope in slopes:
        bins, count = np.unique(np.rint((d - s * slope) / (unit * 3)), return_counts=True)
        vote.append((count.max(), slope, bins[count.argmax()] * 3 * unit))
    _n, slope, offset = max(vote)
    keep = abs(d - s * slope - offset) < unit * 4
    if keep.sum() < 2 or np.ptp(s[keep]) < np.median(extents) * 0.45:
        return
    slope, offset = np.polyfit(s[keep], d[keep], 1)
    base = midpoint + along * offset
    far = base + (east + along * slope) * np.median(extents)
    normal = along - east * slope
    normal /= np.linalg.norm(normal)
    clearance = (base - centers) @ normal
    if clearance.min() <= 0:
        return
    floor = float(np.median(local_ground))
    corners = np.array([[*base, top], [*far, top], [*far, floor], [*base, floor]])
    return {
        "corners": corners.tolist(),
        "sources": images,
        "roofInliers": int(keep.sum()),
        "minInside": float(clearance.min()),
        "height": top - floor,
        "span": float(np.linalg.norm(far - base)),
        "observedOutside": 0,
    }


def screen(v, cameras, ops, stats):
    """Reduce splats crossing a depth boundary in multiple source views."""
    p = ops["xyz"](v)
    # Probe both sides of the footprint in calibrated depth maps.
    scale = np.exp(np.stack([v[f"scale_{j}"] for j in range(3)], 1))
    size = scale.max(1)
    agree = np.zeros(len(v), "i2")
    free = agree.copy()
    over = agree.copy()
    for cam in cameras:
        h, w = cam.depth.shape
        u, y, z = ((p - cam.C) @ (cam.R.T @ cam.K.T)).T
        ii = np.flatnonzero((z > 0) & (u > 0) & (u < w * z) & (y > 0) & (y < h * z))
        if not len(ii):
            continue
        d = z[ii]
        i = np.minimum(w - 1, (u[ii] / d).astype("i"))
        j = np.minimum(h - 1, (y[ii] / d).astype("i"))
        ref = cam.depth[j, i]
        valid = (ref > 0) & np.isfinite(ref)
        ok = valid & (np.abs(ref - d) < 0.01 * d)
        agree[ii] += ok
        free[ii] += valid & (ref > d * 1.025)
        radius = np.clip(np.ceil(1.6 * size[ii] * cam.K[0, 0] / d), 1, 28).astype("i")
        hits = np.zeros(len(ii), "u1")
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            depth = cam.depth[np.clip(j + dy * radius, 0, h - 1), np.clip(i + dx * radius, 0, w - 1)]
            hits += (depth > d * 1.045) & np.isfinite(depth)
        over[ii] += hits >= 1
    # Protect approved measured surfaces. Treat missing depth and blocked
    # rays as unknown. Contradictory views can constrain foreground leakage.
    unsupported = agree == 0
    bleed = (over >= 2) & (over * 2 > agree)
    weak = (agree < 2) & (free > agree) & (free >= 2)
    bad = (free >= 2) & unsupported
    attenuation = np.ones(len(v), "f")
    attenuation[bleed] = 0.89
    attenuation[bleed & unsupported] = 0.79
    attenuation[weak] = 0.76
    attenuation[bad] = 0.6
    # Partially compensate for shrinking the footprint in logit space.
    attenuation = 1 - (1 - attenuation) * 0.52
    cells = attenuation < 1.0
    a = v["opacity"][cells]
    v["opacity"][cells] = a - 1.8 * np.log(attenuation[cells])
    for k in range(3):
        v[f"scale_{k}"] += np.log(attenuation)
    v["opacity"][bad] -= 0.44
    stats["occlusion"] = {
        "shrunk": int((attenuation < 1).sum()),
        "veto": int(bad.sum()),
        "one": int((free == 1).sum()),
        "many": int((over > 1).sum()),
    }
    return v


def refine(
    vertices, cameras, folder, library, ops, observed, originals, flat_ground=False, native_detail=False,
    *, strict=False,
):
    """With strict=True return (base, stats, projected) for layer-aware callers.

    Append projected only after all base refinement, including architectural
    priors. The source outlines remain in stats["detected"] for estimating
    the rear. Verified index ranges depend on the original base order.
    """
    ops["validate_inputs"](vertices, cameras)
    cfg = detect(vertices, cameras, folder)
    guide = cfg if cfg["surfaces"] else None
    estimate = rear(cameras, vertices, cfg)
    result = observed["refine"](
        vertices,
        cameras,
        folder,
        library,
        ops,
        guide,
        originals,
        flat_ground,
        native_detail,
        estimated_heights=cfg["heights"] if guide else None,
        strict=strict,
    )
    v, stats = result[:2]
    if strict:
        projected = result[2]
        cfg = stats.get("detected", cfg)
        guide = cfg if stats["sourceSamples"] else None
    screen(v, cameras, ops, stats)
    ops["_adjust"](v, cameras, folder, library, iterations=3, width=1504, threads=5)
    if guide:
        stats["localColors"] = observed["refine_outlines"](
            v, guide, cameras, folder, library, ops, iterations=10
        )
        stats["localPasses"] += 10
    else:
        if native_detail:
            stats["baseNativeWeight"] = stats["nativeWeight"]
        stats.update(observed["fit_detail"](v, cameras, folder, library, ops, weight=0.26))
    stats.update(automatic=True, detected=cfg, refitWidth=1504, refitPasses=3)
    if estimate is not None:
        stats["inferredRear"] = estimate
    if len(v) != stats["splats"] or not all(np.isfinite(v[key]).all() for key in v.dtype.names):
        raise ValueError("Invalid automatically refined Gaussian model")
    if strict:
        return v, stats, projected
    return v, stats
