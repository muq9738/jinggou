"""Photo-derived appearance support for Brush. Never edits the measurement surface."""
from __future__ import annotations

import json
from pathlib import Path, PureWindowsPath
import runpy
from typing import NamedTuple

import numpy as np
import pycolmap
from PIL import Image
from plyfile import PlyData, PlyElement
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

GEOMETRY = Path(__file__).resolve().parents[2] / "internal/gaussian/mvs_geometry.py"


class Camera(NamedTuple):
    name: str
    K: np.ndarray
    R: np.ndarray
    C: np.ndarray
    depth: np.ndarray
    normals: np.ndarray


def _plane(path, w, h, channels):
    prefix = f"{w}&{h}&{channels}&".encode("ascii")
    with path.open("rb") as f:
        if f.read(len(prefix)) != prefix or f.seek(0, 2) != len(prefix) + w*h*channels*4:
            raise ValueError(f"Invalid observation {path.name}")
    return np.memmap(path, dtype="<f4", mode="r", offset=len(prefix), shape=(channels, h, w))


def _name(image):
    name = PureWindowsPath(image.name)
    if name.anchor or ".." in name.parts or not name.name or any(c in image.name for c in ":\r\n"):
        raise ValueError("Expected a relative photo name")
    return name.as_posix()


def cameras(dataset, model):
    stereo = dataset / "stereo"
    active = {PureWindowsPath(n).as_posix()
              for n in (stereo / "fusion.cfg").read_text(encoding="utf-8-sig").splitlines()}
    result = []
    for image in sorted(model.images.values(), key=lambda im: im.name):
        if not image.has_pose or _name(image) not in active:
            continue
        name = _name(image)
        cam = image.camera
        if cam.model_name not in ("PINHOLE", "SIMPLE_PINHOLE"):
            raise ValueError("Need undistorted images")
        suffix = name + ".geometric.bin"
        z = _plane(stereo / "depth_maps" / suffix, cam.width, cam.height, 1)[0]
        n = _plane(stereo / "normal_maps" / suffix, cam.width, cam.height, 3)
        result.append(Camera(name, cam.calibration_matrix().astype('f'),
                             image.cam_from_world().rotation.matrix().astype('f'),
                             image.projection_center().astype('f'), z, n))
    if len(result) < 2:
        raise ValueError("Need at least two depth observations")
    return result


def supported(xyz, source, references):
    """A different station must confirm depth. Reject inconsistent free space."""
    rays = xyz - source.C
    distance = np.linalg.norm(rays, axis=1)
    positive = np.zeros(len(xyz), bool)
    negative = np.zeros(len(xyz), bool)
    for camera in references:
        if camera is source or np.linalg.norm(source.C - camera.C) < 1e-6:
            continue
        other = xyz - camera.C
        u, v, z = ((other @ camera.R.T) @ camera.K.T).T
        h, w = camera.depth.shape
        ids = np.flatnonzero((z > 0) & (u >= 0) & (u < w*z) & (v >= 0) & (v < h*z))
        if not len(ids):
            continue
        d = z[ids]
        x = np.minimum(w-1, (u[ids]/d).astype(int))
        y = np.minimum(h-1, (v[ids]/d).astype(int))
        seen = camera.depth[y, x]
        known = (seen > 0) & np.isfinite(seen)
        agree = known & (np.abs(seen-d) < .006*d)
        good = ids[agree]
        dot = np.abs(np.einsum("ij,ij->i", rays[good], other[good]))
        spread = dot < np.cos(np.deg2rad(2))*distance[good]*np.linalg.norm(other[good], axis=1)
        positive[good[spread]] = True
        negative[ids[known & (seen > 1.02*d)]] = True
    return positive & ~negative


def _anchors(xyz):
    """Uniform subset of the verified core, independent of visual seed density."""
    size = min(len(xyz), max(24*128, len(xyz)//12))
    if size == len(xyz):
        return xyz
    ids = np.random.default_rng(895).choice(len(xyz), size=size, replace=False)
    return xyz[np.sort(ids)]


def _project(cam, xyz):
    q = (xyz - cam.C) @ cam.R.T
    z = q[:, 2]
    uv = (q @ cam.K.T)[:, :2] / np.maximum(z, 1e-6)[:, None]
    h, w = cam.depth.shape
    visible = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    return uv, z, visible


def _height_support(cam, core, uv, down):
    """Local drop, axial depth and uncertainty from real three-station anchors only."""
    pix, _, inside = _project(cam, core)
    if inside.sum() < 24:
        return None
    tree = cKDTree(pix[inside])
    heights = cam.C[2] - core[inside, 2]
    f = np.sqrt(cam.K[0, 0]*cam.K[1, 1])
    out = np.empty((len(uv), 3), dtype=float)
    for start in range(0, len(uv), 16384):
        block = slice(start, start+16384)
        distance, nearest = tree.query(uv[block], k=24, workers=1)
        local = heights[nearest]
        drop = np.median(local, axis=1)
        scatter = 1.4826*np.median(np.abs(local-drop[:, None]), axis=1)
        depth = drop / np.maximum(down[block], .35)
        # Include angular extrapolation and the two stations' relative depth noise.
        margin = 3*scatter + depth*(np.median(distance, axis=1)/f + 2*.006)
        out[block] = np.column_stack((drop, depth, margin))
    return out.T


def _patch_support(cam, xyz):
    """A confirming center pixel and a majority of its 3x3 neighborhood."""
    uv, z, inside = _project(cam, xyz)
    ids = np.flatnonzero(inside)
    h, w = cam.depth.shape
    x, y = np.floor(uv[ids]).astype(int).T
    agree = np.abs(cam.depth[y, x]-z[ids]) <= .006*z[ids]
    ids, x, y = ids[agree], x[agree], y[agree]
    votes = np.zeros(len(xyz), dtype=np.uint8)
    for dx in (-2, 0, 2):
        for dy in (-2, 0, 2):
            a, b = x+dx, y+dy
            valid = (a >= 0) & (a < w) & (b >= 0) & (b < h)
            k = ids[valid]
            votes[k] += np.abs(cam.depth[b[valid], a[valid]]-z[k]) <= .006*z[k]
    return votes >= 5


def _transfer_patch(cam, other, xyz):
    """Allow a true slope or valley with a coherent, independently reprojected area."""
    uv, z, _ = _project(cam, xyz)
    h, w = cam.depth.shape
    x, y = np.floor(uv).astype(int).T
    f = cam.K
    votes = np.zeros(len(xyz), dtype=np.uint8)
    for dx in (-8, 0, 8):
        for dy in (-8, 0, 8):
            a, b = x+dx, y+dy
            ids = np.flatnonzero((a >= 0) & (a < w) & (b >= 0) & (b < h))
            d = cam.depth[b[ids], a[ids]]
            # Only transfer a continuous local patch, never an unrelated foreground.
            keep = (d > 0) & (np.abs(d-z[ids]) <= z[ids]*(.006 + 4*np.hypot(dx, dy)/f[0, 0]))
            ids, d = ids[keep], d[keep]
            ray = np.column_stack(((a[ids]+.5-f[0, 2])/f[0, 0], (b[ids]+.5-f[1, 2])/f[1, 1],
                                   np.ones(len(ids))))
            pix, dep, visible = _project(other, cam.C + (ray*d[:, None]) @ cam.R)
            xx, yy = np.floor(pix[visible]).astype(int).T
            votes[ids[visible]] += np.abs(other.depth[yy, xx]-dep[visible]) <= .006*dep[visible]
    return votes >= 8


def _far_jump(cam, views, core, xyz):
    """Flag only unsupported, positive depth excursions. Never bound world coordinates."""
    uv, z, inside = _project(cam, xyz)
    down = (cam.C[2]-xyz[:, 2])/np.maximum(z, 1e-6)
    support = _height_support(cam, core, uv, down)
    if support is None:
        return np.zeros(len(xyz), bool)
    drop, _, margin = support
    excess = down*z-drop
    reject = inside & (down > .35) & (drop > 0) & (excess > margin)
    ids = np.flatnonzero(reject)
    ids = ids[_patch_support(cam, xyz[ids])]
    if not len(ids):
        return reject
    points = xyz[ids]
    first = points-cam.C
    first /= np.linalg.norm(first, axis=1)[:, None]
    seen = np.zeros(len(ids), dtype=int)
    centers = [cam.C]
    for other in views:
        if any(np.linalg.norm(other.C-c) < 1e-6 for c in centers):
            continue
        centers.append(other.C)
        ray = points-other.C
        ray /= np.maximum(1e-9, np.linalg.norm(ray, axis=1))[:, None]
        angle = np.abs(np.einsum("ij,ij->i", first, ray)) < np.cos(np.deg2rad(2))
        stable = _patch_support(other, points) & angle
        seen += stable
        reject[ids[stable & ((seen >= 2) | (excess[ids] <= 2*margin[ids]))]] = False
        check = np.flatnonzero(stable & reject[ids])
        if len(check):
            rescue = _transfer_patch(cam, other, points[check])
            reject[ids[check[rescue]]] = False
    return reject


def candidates(dataset, views, tree, stride, *, anchors=None, stats=None):
    for i, cam in enumerate(views):
        z = cam.depth
        h, w = z.shape
        y, x = np.mgrid[(i*3+1)%stride:h:stride, (i*5+1)%stride:w:stride]
        y, x = y.ravel(), x.ravel()
        d = z[y, x]
        known = np.isfinite(d) & (d > 0)
        y, x, d = y[known], x[known], d[known]
        f = cam.K
        ray = np.column_stack(((x+.5-f[0,2])/f[0,0], (y+.5-f[1,2])/f[1,1], np.ones(len(x)))).astype('f')
        xyz = (ray*d[:, None]) @ cam.R + cam.C
        pitch = d / np.sqrt(f[0,0]*f[1,1])
        normal = cam.normals[:, y, x].T
        facing = np.abs(np.einsum("ij,ij->i", ray, normal)) > .13
        # Retain the original verified core. Add disk centres where it undersamples the image.
        gap = tree.query(xyz, workers=1 if anchors is not None else 2)[0] > 1.85*pitch
        ids = np.flatnonzero(gap & facing)
        ids = ids[supported(xyz[ids], cam, views)]
        if anchors is not None and len(ids):
            reject = _far_jump(cam, views, anchors, xyz[ids])
            if stats is not None:
                stats["farRejected"] += int(reject.sum())
            ids = ids[~reject]
        if not len(ids):
            continue
        with Image.open(dataset/"images"/cam.name) as im:
            rgb = np.asarray(im.convert("RGB"))[y[ids], x[ids]]
        rows = np.zeros((len(ids), 12), dtype='f')
        rows[:, :3] = xyz[ids]
        rows[:, 3:6] = normal[ids] @ cam.R
        rows[:, 6] = pitch[ids]
        rows[:, 9:] = rgb
        yield rows


def sheet_weights(folder, view, size):
    """Scale RGB and opacity losses, never discard pixels outside stereo coverage."""
    if view is None:
        return Image.new("L", size, 64)
    file = view["file"]
    if not file or PureWindowsPath(file).name != file or ":" in file:
        raise ValueError("Invalid depth target name")
    q = np.fromfile(folder / file, dtype="<f4").reshape(view["height"], view["width"])
    seen = q > 0
    if (not np.isfinite(q).all() or np.any((q < 0) | (q >= 1))
            or not seen.any() or int(seen.sum()) != view["count"]):
        raise ValueError("Invalid depth support for appearance training")
    distance = distance_transform_edt(~seen)
    weights = np.rint(64 + 191 * np.exp(-distance / 4)).astype(np.uint8)
    return Image.fromarray(weights).resize(size, Image.Resampling.BILINEAR)


def rgba_dataset(source, dest, model, targets=None):
    """Keep the decoded colour unchanged. Alpha is observed coverage, not a loss mask."""
    folder = dest / "images"
    folder.mkdir(parents=True)
    sparse = dest / "sparse"
    sparse.mkdir()
    weights = []
    if targets is not None:
        (dest / "masks").mkdir()
        records = json.loads((targets / "targets.json").read_text(encoding="utf-8"))
        by_name = {r["name"]: r for r in records}
        if len(by_name) != len(records) or len(records) < 3:
            raise ValueError("Missing or duplicated depth targets")
    for i, im in enumerate(sorted(model.images.values(), key=lambda a: a.name)):
        if not im.has_pose:
            continue
        new = f"view-{i:06}.png"
        with Image.open(source / "images" / _name(im)) as photo:
            if photo.size != (im.camera.width, im.camera.height):
                raise ValueError("Image and camera dimensions do not match")
            photo.convert("RGBA").save(folder / new, compress_level=1)
            if targets is not None:
                mask = sheet_weights(targets, by_name.pop(_name(im), None), photo.size)
                mask.save(dest / "masks" / new, compress_level=1)
                weights.append(float(np.asarray(mask).mean()) / 255)
        im.name = new
    if targets is not None and by_name:
        raise ValueError("Depth target without a registered photo")
    model.write_binary(sparse)
    return weights


def _outside_observations(xyz, source, cameras):
    """An uncertain initializer may not obstruct another station's measured rays."""
    ok = np.ones(len(xyz), bool)
    for other in cameras:
        if other is source:
            continue
        u, v, z = ((xyz - other.C) @ other.R.T @ other.K.T).T
        h, w = other.depth.shape
        ids = np.flatnonzero(ok & (z > 0) & (u >= 0) & (u < w*z) & (v >= 0) & (v < h*z))
        if not len(ids):
            continue
        x = np.minimum(w-1, (u[ids]/z[ids]).astype(int))
        y = np.minimum(h-1, (v[ids]/z[ids]).astype(int))
        d = other.depth[y, x]
        ok[ids[d > .98*z[ids]]] = False
    return ok


def _periphery(source, views, xyz, step, *, anchors=None, stats=None):
    """Low-confidence colour initialization for aerial margins without stereo.

    Use only downward rays through gaps in the projected core. Prefer the
    observed depth, otherwise extrapolate the local elevation from supported
    neighbours. These samples are never used as supervision or surface points.
    """
    for cam in views:
        h, w = cam.depth.shape
        u, v, z = ((xyz - cam.C) @ cam.R.T @ cam.K.T).T
        seen = (z > 0) & (u >= 0) & (u < w*z) & (v >= 0) & (v < h*z)
        if seen.sum() < 64:
            continue
        shape = ((h+step-1)//step, (w+step-1)//step)
        front = np.full(shape, np.inf, 'f')
        xi = np.minimum(((u[seen]/z[seen])/step).astype(int), shape[1]-1)
        yi = np.minimum(((v[seen]/z[seen])/step).astype(int), shape[0]-1)
        np.minimum.at(front, (yi, xi), z[seen])
        f = cam.K
        distance = distance_transform_edt(~np.isfinite(front))
        gap = (distance > 2.5) & (distance*step < .65*f[0,0])
        if not gap.any():
            continue
        gy, gx = np.nonzero(gap)
        y, x = np.minimum(gy*step+step//2, h-1), np.minimum(gx*step+step//2, w-1)
        ray = np.column_stack(((x+.5-f[0,2])/f[0,0], (y+.5-f[1,2])/f[1,1], np.ones(len(x)))).astype('f') @ cam.R
        if anchors is not None:
            # xyz can mark occupied pixels but cannot supply a depth or an elevation.
            support = _height_support(cam, anchors, np.column_stack((x+.5, y+.5)), -ray[:, 2])
            if support is None:
                continue
            drop, estimate, margin = support
            d = cam.depth[y, x]
            measured = np.isfinite(d) & (d > 0)
            direct = measured & (np.abs(-ray[:, 2]*d-drop) <= margin)
            # Never invent a competing height over a contradictory source depth.
            eligible = (drop > 0) & (~measured | direct)
            if stats is not None:
                stats["sourceConflicts"] += int((measured & ~direct & (ray[:, 2] < -.35)).sum())
        else:
            eligible = True
            # Fit a robust local horizontal support from a coarser z-buffer.
            ay, ax = np.nonzero(np.isfinite(front))
            keep = slice(None, None, max(1, len(ay)//10000))
            ay, ax = ay[keep], ax[keep]
            local_z = front[ay, ax] * (((ax+.5)*step-f[0,2])/f[0,0]*cam.R[0,2]
                                       + ((ay+.5)*step-f[1,2])/f[1,1]*cam.R[1,2]+cam.R[2,2])
            tree = cKDTree(np.column_stack((ay, ax)))
            nearest = tree.query(np.column_stack((gy, gx)), k=min(len(ay), 24), workers=2)[1]
            estimate = np.median(local_z[nearest.reshape(len(y), -1)], axis=1) / np.minimum(ray[:, 2], -.25)
            d = cam.depth[y, x]
            direct = (d > .7*estimate) & (d < 1.3*estimate)
        depth = np.where(direct, d, estimate)
        mask = eligible & (ray[:, 2] < -.35) & np.isfinite(depth) & (depth > 0)
        ids = np.flatnonzero(mask)
        points = (cam.C + ray*depth[:, None]).astype('f')
        clear = _outside_observations(points[ids], cam, views)
        if stats is not None:
            stats["conflicts"] += int((~clear).sum())
        ids = ids[clear]
        if not len(ids):
            continue
        rows = np.zeros((len(ids), 12), dtype='f')
        rows[:, :3] = points[ids]
        rows[:, 5] = 1.
        rows[:, 6] = depth[ids] * step / np.sqrt(f[0,0]*f[1,1])
        rows[:, 7] = direct[ids]
        with Image.open(source/"images"/cam.name) as photo:
            rows[:, 9:] = np.asarray(photo.convert("RGB"))[y[ids], x[ids]]
        yield rows


def periphery(source, views, visual, limit):
    geo = runpy.run_path(str(GEOMETRY))
    xyz = np.column_stack([visual[k] for k in "xyz"])
    step = max(4, int(np.ceil(np.sqrt(sum(c.depth.size for c in views)/2_000_000))))
    rows = list(_periphery(source, views, xyz, step)) if limit > 0 else []
    if not rows:
        return visual, dict(peripheral=0, estimated=0)
    selected = geo["_spatial"](np.concatenate(rows), limit)
    boundary = _boundary_splats(geo, selected)
    stats = dict(peripheral=len(boundary), estimated=int((selected[:, 7]==0).sum()))
    return np.concatenate([visual, boundary]), stats


def _boundary_splats(geo, selected):
    boundary, _ = geo["_splats"](selected)
    radius = np.clip(np.exp(boundary["scale_0"])*1.5, .78*selected[:, 6], 1.9*selected[:, 6])
    for j in range(3):
        boundary[f"scale_{j}"] = np.log(radius*(.48 if j==2 else 1.))
    boundary["opacity"] = -.65
    return boundary


def peripheral_layers(source, views, visual, limit, *, dtype=None):
    """Post-training only. Return separate one-view and inferred arrays, never mutate seeds.

    source is the original photo dataset. Its init.ply is the three-station
    core. visual tracks occupied pixels only. Neither output is a measured layer.
    """
    stats = dict(peripheral=0, direct=0, estimated=0, conflicts=0, sourceConflicts=0)
    target = np.dtype(visual.dtype if dtype is None else dtype)
    empty = np.empty(0, dtype=target)
    if limit <= 0:
        return empty, empty.copy(), stats
    core = PlyData.read(source / "init.ply", mmap="r")["vertex"].data
    anchors = _anchors(np.column_stack([core[k] for k in "xyz"]))
    xyz = np.column_stack([visual[k] for k in "xyz"])
    step = max(4, int(np.ceil(np.sqrt(sum(c.depth.size for c in views)/2_000_000))))
    rows = list(_periphery(source, views, xyz, step, anchors=anchors, stats=stats))
    if not rows:
        return empty, empty.copy(), stats
    geo = runpy.run_path(str(GEOMETRY))
    selected = geo["_spatial"](np.concatenate(rows), limit)
    boundary = _boundary_splats(geo, selected)
    if not np.isfinite(boundary.view("<f4")).all():
        raise ValueError("Non-finite peripheral proposals")
    out = np.zeros(len(boundary), dtype=target)
    for field in boundary.dtype.names:
        out[field] = boundary[field]
    direct = selected[:, 7] > 0
    stats.update(peripheral=len(out), direct=int(direct.sum()), estimated=int((~direct).sum()))
    return out[direct], out[~direct], stats


def limit_extents(vertices, seeds):
    """Bound runaway axes in world space before creating any preview or tiles.

    Use the initial disk size distribution so sparse margins get some leeway.
    Preserve all centres, orientations, colours and axes below the limit.
    No evaluation images or camera trajectory enter the bound.
    """
    columns = ("scale_0", "scale_1", "scale_2")
    source = np.maximum.reduce([seeds[k] for k in columns])
    if not len(source) or not np.all(np.isfinite(source)):
        raise ValueError("Invalid visual seed scales")
    median, outer = np.quantile(source, [.5, .99])
    cap = max(median + np.log(16.), outer + np.log(4.))
    longest = np.maximum.reduce([vertices[k] for k in columns])
    if not len(longest) or not np.all(np.isfinite(longest)):
        raise ValueError("Invalid trained scales")
    # PLY axes are float32. Count changes at the same precision we can write.
    cap = longest.dtype.type(cap)
    changed = int(np.count_nonzero(longest > cap))
    for key in columns:
        np.minimum(vertices[key], cap, out=vertices[key])
    return dict(maxRadius=float(np.exp(cap)), limited=changed)


def build(source, dest, max_seeds, peripheral_budget=0, *, strict=False, targets=None):
    """A separate training dataset permits a wider visual hull with unchanged metric inputs."""
    geo = runpy.run_path(str(GEOMETRY))
    model = pycolmap.Reconstruction(source / "sparse")
    views = cameras(source, model)
    base = PlyData.read(source / "init.ply")["vertex"].data.copy()
    if not 0 < len(base) <= max_seeds:
        raise ValueError("Invalid core budget")
    xyz = np.column_stack([base[k] for k in "xyz"])
    stride = max(2, int(np.ceil(np.sqrt(sum(c.depth.size for c in views)/4_500_000))))
    anchors = _anchors(xyz) if strict else None
    stats = dict(strict=True, farRejected=0, priorAnchors=len(anchors)) if strict else {}
    parts = (list(candidates(source, views, cKDTree(xyz), stride, anchors=anchors, stats=stats))
             if max_seeds > len(base) else [])
    base["opacity"] = -.05
    for k in range(3):
        base[f"scale_{k}"] += np.log(1.48)
    visual = base
    if parts and max_seeds > len(base):
        rows = geo["_spatial"](np.concatenate(parts), max_seeds-len(base))
        extra, _ = geo["_splats"](rows)
        rad = np.clip(np.exp(extra["scale_0"])*1.6, rows[:, 6]*1.35, rows[:, 6]*5)
        for j in range(3):
            extra[f"scale_{j}"] = np.log(rad*(.22 if j==2 else 1))
        extra["opacity"] = -.15
        visual = np.concatenate((base, extra))
    added = len(visual) - len(base)
    if strict:
        # Both one-view and inferred proposals are deferred until after training
        # and limit_extents. They can never contribute to the base scale cap.
        outer = dict(peripheral=0, estimated=0)
    else:
        visual, outer = periphery(source, views, visual, peripheral_budget)
    if not np.isfinite(visual.view("<f4")).all():
        raise ValueError("Non-finite initialization")
    if targets is None:
        rgba_dataset(source, dest, model)
    else:
        weights = rgba_dataset(source, dest, model, targets)
        stats.update(weightedPhotos=len(weights), meanPhotoWeight=float(np.mean(weights)))
    PlyData([PlyElement.describe(visual, "vertex")], byte_order="<").write(dest / "init.ply")
    return dict(core=len(base), stride=stride, candidates=sum(map(len, parts)),
                added=added, total=len(visual), cameras=len(views), **outer, **stats)
