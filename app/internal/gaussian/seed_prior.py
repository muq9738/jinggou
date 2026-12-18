"""Soft photo-only Gaussian seed placement. No updates to cameras or landmarks."""

import numpy as np
from scipy.spatial import cKDTree


def _covariance(model, tracks, xyz):
    """Triangulation covariance for a one-native-pixel perturbation per axis."""
    views = {}
    for i, im in model.images.items():
        if not im.has_pose or im.camera.model_name != "SIMPLE_RADIAL":
            continue
        f, _, _, k = im.camera.params
        if np.isfinite([f, k]).all() and f > 0:
            views[i] = (
                im.projection_center(),
                im.cam_from_world().rotation.matrix(),
                f,
                k,
            )
    cov = np.zeros((len(xyz), 3, 3))
    if not views:
        return cov
    index = {i: j for j, i in enumerate(views)}
    centers, rot, focal, radial = (
        np.asarray(x) for x in zip(*views.values(), strict=True)
    )
    # Keep a bounded number of observations live; use the original image ids.
    for start in range(0, len(tracks), 2048):
        block = tracks[start : start + 2048]
        obs = []
        for j, p in enumerate(block):
            ids = [
                index[el.image_id] for el in p.track.elements if el.image_id in index
            ]
            if (
                len(ids) == p.track.length()
                and len(ids) >= 2
                and len(set(ids)) == len(ids)
            ):
                obs.extend((j, i) for i in ids)
        if not obs:
            continue
        row, cam = np.asarray(obs).T
        ray = xyz[start + row] - centers[cam]
        r = rot[cam]
        p = np.einsum("bij,bj->bi", r, ray)
        good = np.isfinite(p).all(1) & (p[:, 2] > 1e-8)
        valid = np.ones(len(block), bool)
        valid[row[~good]] = False
        if not good.any():
            continue
        p, row, cam, r = p[good], row[good], cam[good], r[good]
        xy = p[:, :2] / p[:, 2:]
        k = radial[cam]
        d = (1 + k * (xy * xy).sum(1))[:, None, None] * np.eye(2)
        d += 2 * k[:, None, None] * xy[:, :, None] * xy[:, None, :]
        j = (d @ (r[:, :2] - xy[:, :, None] * r[:, 2:])) * (focal[cam] / p[:, 2])[
            :, None, None
        ]
        starts = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
        h = np.add.reduceat(j.transpose(0, 2, 1) @ j, starts, axis=0)
        ids = row[starts]
        mask = np.isfinite(h).all(axis=(1, 2)) & valid[ids]
        if not mask.any():
            continue
        eig, basis = np.linalg.eigh(h[mask])
        ok = eig[:, 0] > np.maximum(eig[:, 2] * 1e-12, 0)
        inv = basis[ok] / eig[ok, None, :]
        cov[start + ids[mask][ok]] = inv @ basis[ok].transpose(0, 2, 1)
    return cov


def _fit(neighbors, weights):
    weights = weights / weights.sum(axis=1, keepdims=True)
    center = np.sum(neighbors * weights[:, :, None], axis=1)
    d = neighbors - center[:, None]
    eig, axes = np.linalg.eigh(d.transpose(0, 2, 1) @ (d * weights[:, :, None]))
    return center, axes[:, :, 0], eig


def constrained_step(points, cov, neighbors, neighbor_cov, limit):
    """Project along the least constrained component of the plane normal."""
    # A compact biweight kernel fades a neighbour out continuously as the
    # support boundary changes. Scale must vary smoothly with it as well.
    distance2 = np.sum((points[:, None] - neighbors) ** 2, axis=2)
    radius2 = np.maximum(distance2.max(axis=1, keepdims=True), 1e-14)
    kernel = np.maximum(1.0 - distance2 / radius2, 0.0) ** 2
    valid = kernel.sum(1) > 1e-12
    kernel[~valid] = 1.0
    center, n, eig = _fit(neighbors, kernel)
    planarity = np.clip((eig[:, 1] - eig[:, 0]) / np.maximum(eig[:, 2], 1e-14), 0, 1)
    planarity[~valid] = 0
    for _ in range(3):
        d = np.einsum("bni,bi->bn", neighbors - center[:, None], n)
        var = np.einsum("bi,bkij,bj->bk", n, neighbor_cov, n)
        var = np.maximum(var + eig[:, :1], 1e-14)
        w = kernel / np.sqrt(var * (var + d * d))
        center, n, eig = _fit(neighbors, w)
    thickness = np.sqrt(np.maximum(eig[:, 0], 0))
    signed = np.einsum("bi,bi->b", points - center, n)
    cn = np.einsum("bij,bj->bi", cov, n)
    variance = np.einsum("bi,bi->b", cn, n) + thickness**2
    step = -cn * (signed * planarity / np.maximum(variance + signed**2, 1e-14))[:, None]
    # Smoothly cap the update with measured support spacing. A distant or
    # isolated point cannot inflate the limit with its own distance.
    limit = np.asarray(limit)
    return step * (limit / np.sqrt(limit**2 + np.sum(step**2, axis=1) + 1e-20))[:, None]


def offsets(points, cov, anchors, anchor_cov, own=None):
    """Use 24 independent nearby landmarks; never include the query itself."""
    delta = np.zeros_like(points, dtype=float)
    if len(anchors) < 25 or not len(points):
        return delta
    tree = cKDTree(anchors)
    spacing = tree.query(anchors, k=[2, 3], workers=1)[0].mean(1)
    nominal = np.median(spacing)
    if not np.isfinite(nominal) or nominal <= 0:
        return delta
    for start in range(0, len(points), 2048):
        s = slice(start, start + 2048)
        q = points[s]
        distance, idx = tree.query(q, k=25, workers=1)
        if own is not None:
            distance[idx == own[s, None]] = np.inf
            order = np.argsort(distance, axis=1, kind="stable")
            idx = np.take_along_axis(idx, order, axis=1)
        idx = idx[:, :24]
        limit = np.minimum(nominal, np.median(spacing[idx], axis=1))
        delta[s] = constrained_step(q, cov[s], anchors[idx], anchor_cov[idx], limit)
    return delta


def seed_positions(original_model, tracks, report):
    """Return an independent XYZ array in input order, for Brush init.ply only.

    original_model is the aligned native-resolution COLMAP reconstruction.
    tracks is the existing list in stereo.initialize, in the same world frame.
    Unsupported camera models, invalid data and singular tracks are unchanged.
    """
    xyz = np.asarray([p.xyz for p in tracks], dtype=np.float64).reshape(-1, 3)
    stats = report["seedPrior"] = {"tracks": len(tracks), "anchors": 0, "moved": 0}
    if len(tracks) < 25:
        return xyz
    cov = _covariance(original_model, tracks, xyz)
    good = (cov[:, 0, 0] > 0) & np.isfinite(xyz).all(1)
    support = np.flatnonzero(
        good & np.asarray([p.track.length() >= 3 and 0 <= p.error <= 2 for p in tracks])
    )
    stats["anchors"] = len(support)
    if len(support) < 25:
        return xyz
    own = np.full(len(tracks), -1, dtype=int)
    own[support] = np.arange(len(support))
    delta = offsets(xyz[good], cov[good], xyz[support], cov[support], own[good])
    moved = np.linalg.norm(delta, axis=1)
    stats.update(
        moved=int(np.sum(moved > 1e-8)),
        medianM=float(np.median(moved)),
        p95M=float(np.percentile(moved, 95)),
        maxM=float(moved.max()),
    )
    xyz[good] += delta
    return xyz
