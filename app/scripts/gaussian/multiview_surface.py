"""Fuse independent PatchMatch sample sets before seeding the training and measurement layers.

The native and COLMAP fusion passes use the same observations. Rechecking all
new points in camera space avoids counting the two passes as separate votes.
"""
from pathlib import Path
import runpy

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree

GEO = Path(__file__).resolve().parents[2] / "internal/gaussian/mvs_geometry.py"

# Shape of the optional fused candidate cloud, used when a depth backend
# produces only COLMAP geometric maps and no extra point cloud.
_EMPTY = [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("nx", "<f4"), ("ny", "<f4"),
          ("nz", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]


def complement(native, core, geo, budget):
    """Keep candidates outside the dense core or across a depth discontinuity."""
    entries = PlyData.read(native, mmap="r")["vertex"].data
    if not set("x y z nx ny nz red green blue".split()).issubset(entries.dtype.names):
        raise ValueError("OpenMVS 点云缺少法向或颜色")
    if any(entries.dtype[k] != np.dtype("u1") for k in ("red", "green", "blue")):
        raise ValueError("OpenMVS 颜色格式不符合预期")
    tree = cKDTree(core[:, :3])
    chosen = []
    # Use each neighbour's projected pixel pitch. Scene units and range can vary.
    for start in range(0, len(entries), geo["BLOCK"]):
        pts = geo["_xyz"](entries[start:start+geo["BLOCK"]], "xyz")
        good = np.flatnonzero(np.isfinite(pts).all(axis=1))
        d, idx = tree.query(pts[good], workers=3)
        add = good[d > 1.25 * core[idx, 6]]
        if len(add):
            # Compact 3D coordinates and original indices before octree sampling.
            chosen.append((pts[add], start + add))
    if not chosen:
        return entries[:0]
    points, indices = (np.concatenate(items) for items in zip(*chosen))
    if len(indices) > budget:
        points = geo["_spatial"](np.column_stack((points, indices)), budget)
        indices = points[:, 3].astype(np.intp)
    return entries[indices]


def local_frames(rows, block=32768):
    """Fit local normal directions from compatible neighbours, preserving measured centres.

    Do not flatten near occlusion edges. A well-conditioned patch needs a
    substantial second tangent direction and small out-of-plane scatter.
    """
    if len(rows) < 12:
        return 0
    tree = cKDTree(rows[:, :3])
    normals = rows[:, 3:6].copy()
    changed = 0
    for start in range(0, len(rows), block):
        sel = slice(start, start + block)
        patch = rows[sel]
        d, idx = tree.query(patch[:, :3], k=min(20, len(rows)), workers=3)
        delta = rows[idx, :3] - patch[:, None, :3]
        n = normals[sel]
        pitch = patch[:, 6:7]
        agreement = np.abs(np.einsum("ijk,ik->ij", normals[idx], n))
        residual = np.einsum("ijk,ik->ij", delta, n)
        sigma = np.hypot(pitch, patch[:, 8:9])
        # A robust tangent fit. Never reuse already-refined neighbour normals.
        w = agreement**2 / (1 + (residual / (1.6*sigma))**2)
        w *= (agreement > .65) & (d < 8*pitch) & (np.abs(residual) <= 3*sigma)
        weights = w / np.maximum(1, w.sum(1, keepdims=True))
        mean = np.einsum("ijk,ij->ik", delta, weights)
        offset = delta - mean[:, None, :]
        cov = np.einsum("ijk,ijl,ij->ikl", offset, offset, weights)
        eigen, axes = np.linalg.eigh(cov)
        normal = axes[:, :, 0]
        cosine = np.einsum("ij,ij->i", normal, n)
        fit = ((w.sum(1) >= 6) & (eigen[:, 1] > .12 * eigen[:, 2])
               & (eigen[:, 0] < .10 * eigen[:, 1]) & (np.abs(cosine) > .8))
        patch[fit, 3:6] = normal[fit] * np.sign(cosine[fit, None])
        changed += int(fit.sum())
    return changed


def verify_frames(rows, previous, views, geo, *, consensus):
    """Keep a tangent fit only if its final orientation has real camera support.

    Facing tests depend on the normal, so a previous vote count, residual or
    pixel footprint cannot be carried over to the newly oriented observation.
    Rejected fits revert to the original verified samples without deleting them.
    """
    totals = dict(insufficientViews=0, weakBaseline=0, freeSpaceConflicts=0)
    accepted = rejected = 0
    for start in range(0, len(rows), geo["BLOCK"]):
        sl = slice(start, start + geo["BLOCK"])
        block = rows[sl]
        normal = previous[sl]
        idx = np.flatnonzero(np.any(block[:, 3:6] != normal, axis=1))
        if not len(idx):
            continue
        ids, votes, rms, pitch = geo["_verify"](
            block[idx, :3], block[idx, 3:6], views, totals, consensus=consensus
        )
        keep = idx[ids]
        block[keep, 6] = pitch
        block[keep, 7] = votes
        block[keep, 8] = rms
        revert = np.ones(len(idx), dtype=bool)
        revert[ids] = False
        undo = idx[revert]
        block[undo, 3:6] = normal[undo]
        accepted += len(keep)
        rejected += len(undo)
    return accepted, rejected


def combine(work, core, views, stats, *, consensus, fit=True):
    """Return one cloud, retaining both camera support and the original residuals.

    A pluggable depth backend may write only COLMAP geometric maps and no
    fused candidate cloud. The verified primary cloud is then the complete
    measurement surface; nothing is invented and no stage fails.
    """
    geo = runpy.run_path(str(GEO))
    native = work / "openmvs.ply"
    candidates = (complement(native, core, geo, geo["MAX_SURFACE"]) if native.is_file()
                  else np.zeros(0, dtype=_EMPTY))
    extra = geo["_verified"](candidates, views, stats, allow_empty=True, consensus=consensus)
    rows = np.concatenate((core, extra)) if len(extra) else core
    stats.update(primaryVerified=len(core), candidatePoints=len(candidates),
                 complementaryPoints=len(extra), inputPoints=stats["inputPoints"]+len(candidates))
    if fit:
        previous = rows[:, 3:6].copy()
        local_frames(rows)
        stats["localNormals"], stats["revertedNormals"] = verify_frames(
            rows, previous, views, geo, consensus=consensus
        )
    print("surface", len(core), "+", len(extra), flush=True)
    return rows
