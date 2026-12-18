"""Occlusion-aware 2D-to-3D semantic backprojection and geometric consistency fusion."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, label as cc_label_3d, maximum_filter, minimum_filter
from scipy.spatial import cKDTree

from .cameras import SemanticCamera, build_points_zbuffer
from .taxonomy import NUM_CLASSES


@dataclass
class BackprojectionConfig:
    min_total_weight: float = 0.15
    min_confidence: float = 0.38
    min_depth_m: float = 0.5
    spatial_voxel_smooth_m: float = 0.14
    fallback_depth_width: int = 1024
    use_geometric_priors: bool = True
    filter_sparse_structural_noise: bool = True


@dataclass
class BackprojectionResult:
    labels: np.ndarray          # (N,) uint8
    confidence: np.ndarray      # (N,) float32
    support_views: np.ndarray   # (N,) uint16
    conflict_views: np.ndarray  # (N,) uint16
    ndsm: np.ndarray            # (N,) float32
    normals: np.ndarray | None = None  # (N, 3) float32


def estimate_point_spacing(pos: np.ndarray, sample_size: int = 40_000) -> float:
    """Estimate typical 3D nearest-neighbor point spacing in meters."""
    n = len(pos)
    if n < 8:
        return 0.08
    step = max(1, n // sample_size)
    sub = pos[::step]
    if len(sub) < 8:
        return 0.08
    dists, _ = cKDTree(sub).query(sub, k=2)
    med = float(np.median(dists[:, 1]))
    return float(np.clip(med, 0.015, 0.60))


def estimate_point_normals(
    pos: np.ndarray,
    cameras: list[SemanticCamera] | None = None,
    k: int = 10,
) -> np.ndarray:
    """Fast chunked kNN PCA normals oriented toward camera centers (or +Z fallback)."""
    n = len(pos)
    if n == 0:
        return np.empty((0, 3), dtype=np.float32)
    if n < k + 1:
        nrm = np.zeros((n, 3), dtype=np.float32)
        nrm[:, 2] = 1.0
        return nrm

    tree = cKDTree(pos)
    nrm = np.empty((n, 3), dtype=np.float32)
    cam_center = (
        np.mean([c.C_w for c in cameras], axis=0).astype(np.float32)
        if cameras
        else None
    )
    chunk = 80_000
    for s0 in range(0, n, chunk):
        s1 = min(n, s0 + chunk)
        _, idx = tree.query(pos[s0:s1], k=k, workers=2)
        nbr = pos[idx]
        centered = nbr - nbr.mean(axis=1, keepdims=True)
        cov = np.einsum("nki,nkj->nij", centered, centered)
        _, eigvecs = np.linalg.eigh(cov)
        v = eigvecs[:, :, 0].astype(np.float32)
        if cam_center is not None:
            to_cam = cam_center[None, :] - pos[s0:s1]
            flip = np.einsum("ij,ij->i", v, to_cam) < 0
        else:
            flip = v[:, 2] < 0
        v[flip] *= -1.0
        nrm[s0:s1] = v
    return nrm


def estimate_local_ground_ndsm(
    pos: np.ndarray,
    prelim_labels: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate adaptive DTM ground surface and return nDSM (height above local ground, meters).

    When preliminary ground/road/vehicle labels exist, anchors the DTM directly on
    observed ground-level cells (preventing retaining-wall/cliff opening from dragging
    elevated terraces down) and smoothly interpolates across building/tree footprints.
    """
    xy = pos[:, :2]
    lo = np.percentile(xy, 0.5, axis=0)
    hi = np.percentile(xy, 99.5, axis=0)
    span = float(max(hi[0] - lo[0], hi[1] - lo[1], 10.0))
    cell = float(np.clip(span / 260.0, 0.35, 1.0))

    nx = max(16, int(np.ceil((hi[0] - lo[0]) / cell)) + 1)
    ny = max(16, int(np.ceil((hi[1] - lo[1]) / cell)) + 1)
    ix = np.clip(np.floor((xy[:, 0] - lo[0]) / cell).astype(np.intp), 0, nx - 1)
    iy = np.clip(np.floor((xy[:, 1] - lo[1]) / cell).astype(np.intp), 0, ny - 1)

    grid = np.full((ny, nx), np.inf, dtype=np.float32)
    has_ground_anchors = False
    if prelim_labels is not None:
        # Include vehicles (10) & pedestrians (11) as ground-level surface anchors
        gmask = np.isin(prelim_labels, [1, 2, 4, 9, 10, 11])
        if np.count_nonzero(gmask) > max(300, len(pos) // 250):
            np.minimum.at(grid, (iy[gmask], ix[gmask]), pos[gmask, 2])
            has_ground_anchors = np.count_nonzero(np.isfinite(grid)) >= max(20, (nx * ny) // 40)

    if has_ground_anchors:
        valid = np.isfinite(grid)
        # Fill non-ground footprints (buildings/trees) from nearest ground-level anchors,
        # then lightly smooth so terrace retaining walls stay crisp at ground elevation.
        if not np.all(valid):
            _, nearest_idx = distance_transform_edt(~valid, return_indices=True)
            work = grid[nearest_idx[0], nearest_idx[1]].astype(np.float32)
        else:
            work = grid.astype(np.float32)
        # Small opening removes isolated mislabeled ground specks (e.g. a shrub on a roof)
        k_small = max(3, int(round(3.0 / cell)) | 1)
        cleaned = maximum_filter(minimum_filter(work, size=k_small, mode="nearest"), size=k_small, mode="nearest")
        # Never drag valid road/terrain terraces far below their observed ground cells
        cleaned = np.where(valid, np.maximum(cleaned, grid - 0.35), cleaned)
        smooth = gaussian_filter(cleaned, sigma=max(1.0, 1.4 / cell))
    else:
        all_min = np.full((ny, nx), np.inf, dtype=np.float32)
        np.minimum.at(all_min, (iy, ix), pos[:, 2])
        valid = np.isfinite(all_min)
        if not np.any(valid):
            return np.zeros(len(pos), dtype=np.float32)
        if not np.all(valid):
            _, nearest_idx = distance_transform_edt(~valid, return_indices=True)
            work = all_min[nearest_idx[0], nearest_idx[1]].astype(np.float32)
        else:
            work = all_min.astype(np.float32)
        k_cells = max(5, int(round(11.0 / cell)) | 1)
        opened = maximum_filter(minimum_filter(work, size=k_cells, mode="nearest"), size=k_cells, mode="nearest")
        smooth = gaussian_filter(opened, sigma=max(1.5, 2.5 / cell))

    ground_z = smooth[iy, ix]
    return (pos[:, 2] - ground_z).astype(np.float32)


def _voxel_smooth_labels(
    pos: np.ndarray,
    labels: np.ndarray,
    confidence: np.ndarray,
    voxel_size: float,
) -> np.ndarray:
    """Fast 3D spatial voxel majority smoothing on confident labeled points (preserves 0 and 12)."""
    if voxel_size <= 0 or len(pos) < 16:
        return labels
    active = (labels > 0) & (labels < 12)
    idx = np.flatnonzero(active)
    if len(idx) < 16:
        return labels

    sub = pos[idx]
    lo = sub.min(axis=0)
    q = np.floor((sub - lo) / voxel_size).astype(np.int64)
    # Pack 3D coordinates into a 64-bit key (21 bits per axis, up to ~2e6 voxels per axis)
    q = np.clip(q, 0, (1 << 20) - 1)
    keys = (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]
    order = np.argsort(keys, kind="mergesort")
    sorted_keys = keys[order]
    sorted_idx = idx[order]
    sorted_lbl = labels[sorted_idx]
    sorted_conf = confidence[sorted_idx]

    splits = np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, len(sorted_keys)]
    counts = ends - starts
    # Only smooth voxels with >= 4 points so thin poles/small vehicles remain intact
    multi = counts >= 4
    out = labels.copy()
    if not np.any(multi):
        return out

    # Vectorized per-class voxel weight sum via bincount over (voxel_id * NUM_CLASSES + class)
    multi_ids = np.flatnonzero(multi)
    vox_idx_all = np.repeat(np.arange(len(starts), dtype=np.int64), counts)
    keep = counts[vox_idx_all] >= 4
    remap = np.full(len(starts), -1, dtype=np.int64)
    remap[multi_ids] = np.arange(len(multi_ids), dtype=np.int64)
    target_vox = remap[vox_idx_all[keep]]
    flat_bin = target_vox * NUM_CLASSES + sorted_lbl[keep].astype(np.int64)
    vox_scores = np.bincount(flat_bin, weights=sorted_conf[keep], minlength=len(multi_ids) * NUM_CLASSES)
    vox_scores = vox_scores.reshape(len(multi_ids), NUM_CLASSES)
    # Never smooth tiny high-priority classes (vehicle=10, person=11, solar_panel=7) away if strong locally
    vox_best = vox_scores[:, 1:12].argmax(axis=1) + 1
    vox_total = np.maximum(vox_scores[:, 1:12].sum(axis=1), 1e-6)
    vox_dom_ratio = vox_scores[np.arange(len(multi_ids)), vox_best] / vox_total

    # Apply smoothed label where voxel consensus is clear (> 0.55) and point isn't a small object
    strong = vox_dom_ratio > 0.55
    target_pts = sorted_idx[keep]
    protect = np.isin(out[target_pts], [7, 10, 11]) & (confidence[target_pts] > 0.72)
    apply_mask = strong[target_vox] & (~protect)
    out[target_pts[apply_mask]] = vox_best[target_vox[apply_mask]].astype(np.uint8)
    return out


def _filter_sparse_structural_noise(
    pos: np.ndarray,
    labels: np.ndarray,
    confidence: np.ndarray,
    support_views: np.ndarray,
    conflict_views: np.ndarray,
    ndsm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Suppress isolated sparse structural fragments (e.g. foggy slope perimeter building noise).

    Adapts density expectations to the scene's own structural voxel density and preserves
    honest 0 (unknown) and 12 (anomaly_low_support).
    """
    if len(pos) < 256:
        return labels, confidence
    struct_mask = np.isin(labels, [5, 6, 7])
    s_idx = np.flatnonzero(struct_mask)
    if len(s_idx) < 64:
        return labels, confidence

    spacing = estimate_point_spacing(pos)
    vs = float(np.clip(4.5 * spacing, 0.38, 0.65))
    sub = pos[s_idx]
    lo = np.percentile(sub, 0.1, axis=0)
    hi = np.percentile(sub, 99.9, axis=0)
    q = np.floor((sub - lo) / vs).astype(np.int64)
    # Clamp grid dimensions to prevent blowup on outlier points
    max_dim = 1024
    nx, ny, nz = [int(np.clip(np.ceil((hi[a] - lo[a]) / vs) + 2, 4, max_dim)) for a in range(3)]
    q[:, 0] = np.clip(q[:, 0], 0, nx - 1)
    q[:, 1] = np.clip(q[:, 1], 0, ny - 1)
    q[:, 2] = np.clip(q[:, 2], 0, nz - 1)

    grid = np.zeros((nx, ny, nz), dtype=bool)
    grid[q[:, 0], q[:, 1], q[:, 2]] = True
    cc, n_cc = cc_label_3d(grid, structure=np.ones((3, 3, 3), dtype=int))
    if n_cc == 0:
        return labels, confidence

    pt_cc = cc[q[:, 0], q[:, 1], q[:, 2]]
    pt_counts = np.bincount(pt_cc, minlength=n_cc + 1)
    vox_counts = np.bincount(cc[grid], minlength=n_cc + 1)

    # Scene-adaptive structural density baseline from substantial components
    big = vox_counts[1:] >= 12
    if np.any(big):
        med_density = float(np.median(pt_counts[1:][big] / np.maximum(vox_counts[1:][big], 1)))
    else:
        med_density = float(np.median(pt_counts[1:] / np.maximum(vox_counts[1:], 1)))

    # Per-component mean support & confidence
    sum_sup = np.bincount(pt_cc, weights=support_views[s_idx].astype(np.float64), minlength=n_cc + 1)
    sum_conf = np.bincount(pt_cc, weights=confidence[s_idx].astype(np.float64), minlength=n_cc + 1)
    mean_sup = sum_sup / np.maximum(pt_counts, 1)
    mean_conf = sum_conf / np.maximum(pt_counts, 1)
    dens = pt_counts / np.maximum(vox_counts, 1)

    bad_cc = np.zeros(n_cc + 1, dtype=bool)
    min_tiny_pts = max(35.0, 2.5 * med_density)
    sparse_thresh = max(1.8, 0.08 * med_density)
    for cid in range(1, n_cc + 1):
        vc = int(vox_counts[cid])
        pc = int(pt_counts[cid])
        if vc < 10 and pc < min_tiny_pts:
            bad_cc[cid] = True
        elif dens[cid] < sparse_thresh and (mean_sup[cid] < 4.5 or mean_conf[cid] < 0.56):
            bad_cc[cid] = True

    # Also prune isolated low-support perimeter voxels attached weakly via diagonal corners
    from scipy.ndimage import convolve
    nbr_cnt = convolve(grid.astype(np.int16), np.ones((3, 3, 3), dtype=np.int16), mode="constant", cval=0) - grid.astype(np.int16)
    pt_nbr = nbr_cnt[q[:, 0], q[:, 1], q[:, 2]]
    weak_edge = (
        (labels[s_idx] == 5)
        & (pt_nbr <= 2)
        & (support_views[s_idx] <= 3)
        & (confidence[s_idx] < 0.55)
    )

    drop_local = bad_cc[pt_cc] | weak_edge
    if not np.any(drop_local):
        return labels, confidence

    out_lbl = labels.copy()
    out_conf = confidence.copy()
    drop_idx = s_idx[drop_local]
    anom = (conflict_views[drop_idx] > 0) | ((support_views[drop_idx] <= 1) & (ndsm[drop_idx] > 1.2))
    out_lbl[drop_idx] = np.where(anom, np.uint8(12), np.uint8(0))
    out_conf[drop_idx] = 0.0
    return out_lbl, out_conf


def backproject_2d_to_3d(
    pos: np.ndarray,
    cameras: list[SemanticCamera],
    load_2d_fn: Callable[[SemanticCamera], tuple[np.ndarray, np.ndarray]],
    *,
    normals: np.ndarray | None = None,
    config: BackprojectionConfig | None = None,
) -> BackprojectionResult:
    """Fuse multi-view 2D semantic maps into 3D points with Z-buffer occlusion and nDSM refinement.

    Strictly preserves vertex count N = len(pos) and 1:1 vertex ordering.
    """
    cfg = config or BackprojectionConfig()
    n_pts = len(pos)
    if n_pts == 0:
        return BackprojectionResult(
            labels=np.empty(0, dtype=np.uint8),
            confidence=np.empty(0, dtype=np.float32),
            support_views=np.empty(0, dtype=np.uint16),
            conflict_views=np.empty(0, dtype=np.uint16),
            ndsm=np.empty(0, dtype=np.float32),
            normals=np.empty((0, 3), dtype=np.float32),
        )

    if normals is not None and len(normals) == n_pts:
        nsize = np.linalg.norm(normals, axis=1, keepdims=True)
        norm_unit = np.divide(normals, np.maximum(nsize, 1e-6), out=np.zeros_like(normals, dtype=np.float32), where=nsize > 1e-6)
    else:
        norm_unit = estimate_point_normals(pos, cameras=cameras)

    # Process in mega-batches (20M points fits ~1.3 GB for scores + class_views) so each camera image is decoded once
    mega_batch = 20_000_000
    labels_out = np.zeros(n_pts, dtype=np.uint8)
    conf_out = np.zeros(n_pts, dtype=np.float32)
    support_out = np.zeros(n_pts, dtype=np.uint16)
    conflict_out = np.zeros(n_pts, dtype=np.uint16)

    for b_start in range(0, n_pts, mega_batch):
        b_end = min(n_pts, b_start + mega_batch)
        b_pos = pos[b_start:b_end]
        b_nrm = norm_unit[b_start:b_end]
        m = len(b_pos)
        scores = np.zeros((m, NUM_CLASSES), dtype=np.float32)
        class_views = np.zeros((m, NUM_CLASSES), dtype=np.uint16)
        geo_weight_sum = np.zeros(m, dtype=np.float32)
        voted_views = np.zeros(m, dtype=np.uint16)
        sup = np.zeros(m, dtype=np.uint16)
        conf_v = np.zeros(m, dtype=np.uint16)

        for cam in cameras:
            loaded = load_2d_fn(cam)
            class_map, conf_map = loaded[0], loaded[1]
            if class_map.shape != (cam.height, cam.width):
                raise ValueError(
                    f"2D class_map shape {class_map.shape} != camera {(cam.height, cam.width)} for {cam.name}"
                )

            depth = cam.depth_map
            if depth is None:
                dw = min(cam.width, cfg.fallback_depth_width)
                dh = max(1, int(round(cam.height * dw / float(cam.width))))
                depth = build_points_zbuffer(pos, cam, dw, dh, splat_radius=1)
                sx = dw / float(cam.width)
                sy = dh / float(cam.height)
            else:
                dh, dw = depth.shape
                sx, sy = cam.depth_scale_x, cam.depth_scale_y

            f_mean = float(np.sqrt(cam.fx * cam.fy))
            c_w = cam.C_w.astype(np.float32)
            r_w2c = cam.R_w2c.astype(np.float32)

            # Sub-chunk projection to keep temporary arrays tiny
            sub_chunk = 2_000_000
            for s0 in range(0, m, sub_chunk):
                s1 = min(m, s0 + sub_chunk)
                pts_c = b_pos[s0:s1]
                p = (pts_c - c_w) @ r_w2c.T
                z = p[:, 2]
                front = np.flatnonzero(z > cfg.min_depth_m)
                if len(front) == 0:
                    continue
                q = p[front]
                zf = q[:, 2]
                u = cam.fx * q[:, 0] / zf + cam.cx
                v = cam.fy * q[:, 1] / zf + cam.cy
                inside = (u >= 0.0) & (u < cam.width) & (v >= 0.0) & (v < cam.height)
                if not np.any(inside):
                    continue

                ids = front[inside]
                ui = u[inside]
                vi = v[inside]
                zi = zf[inside]

                xd = np.clip((ui * sx).astype(np.intp), 0, dw - 1)
                yd = np.clip((vi * sy).astype(np.intp), 0, dh - 1)
                z_ref = depth[yd, xd]
                known = np.isfinite(z_ref) & (z_ref > 0.0) & (z_ref < 5000.0)
                res = z_ref - zi

                tol_behind = np.maximum(0.40, 0.014 * zi)
                tol_front = np.maximum(0.65, 0.022 * zi)
                vis_mask = known & (res >= -tol_behind) & (res <= tol_front)

                # Free-space conflict detection (4-neighbor cross sees past the 3D point)
                far_mask = (
                    known
                    & (res > np.maximum(1.5, 0.04 * zi))
                    & (xd > 0)
                    & (yd > 0)
                    & (xd < dw - 1)
                    & (yd < dh - 1)
                )
                if np.any(far_mask):
                    fx_i, fy_i = xd[far_mask], yd[far_mask]
                    limit = zi[far_mask] + np.maximum(1.5, 0.04 * zi[far_mask])
                    cross_ok = np.ones(len(fx_i), dtype=bool)
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nb = depth[fy_i + dy, fx_i + dx]
                        cross_ok &= np.isfinite(nb) & (nb > limit)
                    bad_ids = s0 + ids[far_mask][cross_ok]
                    conf_v[bad_ids] += 1

                if not np.any(vis_mask):
                    continue

                vis_local = ids[vis_mask]
                vis_global = s0 + vis_local
                u_vis = ui[vis_mask]
                v_vis = vi[vis_mask]
                z_vis = zi[vis_mask]

                ray = c_w - pts_c[vis_local]
                dist = np.linalg.norm(ray, axis=1, keepdims=True)
                ray_u = ray / np.maximum(dist, 1e-6)
                cos_n = np.einsum("ij,ij->i", b_nrm[vis_local], ray_u)
                front_n = cos_n >= -0.22
                if not np.any(front_n):
                    continue
                vis_global = vis_global[front_n]
                u_vis = u_vis[front_n]
                v_vis = v_vis[front_n]
                z_vis = z_vis[front_n]
                cos_n = cos_n[front_n]
                w_cos = np.clip(np.where(cos_n >= 0.0, cos_n, 0.25 * np.abs(cos_n)), 0.08, 1.0)

                sup[vis_global] += 1

                border = np.minimum(
                    np.minimum(u_vis, cam.width - 1.0 - u_vis),
                    np.minimum(v_vis, cam.height - 1.0 - v_vis),
                )
                w_border = np.clip(border / (0.03 * min(cam.width, cam.height)), 0.1, 1.0)
                pixel_size = z_vis / max(f_mean, 1.0)
                w_fp = np.clip(0.03 / np.maximum(pixel_size, 0.005), 0.2, 2.5)
                geo_w = (w_cos * w_border * w_fp).astype(np.float32)
                geo_weight_sum[vis_global] += geo_w

                px = np.clip(u_vis.astype(np.intp), 0, cam.width - 1)
                py = np.clip(v_vis.astype(np.intp), 0, cam.height - 1)
                c2d = class_map[py, px]
                p2d = conf_map[py, px]
                valid_vote = (c2d > 0) & (c2d < 12) & (p2d > 0.01)
                if not np.any(valid_vote):
                    continue

                vg = vis_global[valid_vote]
                c2v = c2d[valid_vote]
                p2v = p2d[valid_vote]
                w = (geo_w[valid_vote] * p2v).astype(np.float32)
                clear_v = p2v >= 0.20
                voted_views[vg[clear_v]] += 1

                # Vectorized indexed add per class (indices vg are unique within one camera)
                for cid in range(1, 12):
                    cm = c2v == cid
                    if np.any(cm):
                        scores[vg[cm], cid] += w[cm]
                        cm_clear = cm & clear_v & (w_cos[valid_vote] >= 0.12)
                        if np.any(cm_clear):
                            class_views[vg[cm_clear], cid] += 1

        # Cross-view consistency gate for detector-prone small classes (solar_panel, vehicle, person)
        # Eliminates single-view false positives (e.g. shadowed roofs misboxed once as solar_panel)
        solar_low_views = (sup >= 2) & (class_views[:, 7] < 2)
        solar_low_share = (voted_views >= 4) & (class_views[:, 7].astype(np.float32) < 0.22 * voted_views)
        solar_single_edge = (sup == 1) & (scores[:, 7] < 0.78 * np.maximum(geo_weight_sum, 1e-6))
        solar_reject = solar_low_views | solar_low_share | solar_single_edge
        if np.any(solar_reject):
            # Route rejected solar vote partially to roof (6) only if roof had votes; else suppress solar
            has_roof = class_views[solar_reject, 6] > 0
            leak = scores[solar_reject, 7]
            scores[solar_reject, 7] *= 0.04
            if np.any(has_roof):
                idx_r = np.flatnonzero(solar_reject)[has_roof]
                scores[idx_r, 6] += 0.35 * leak[has_roof]

        for rare_cid in (10, 11):
            rare_reject = (sup >= 3) & (class_views[:, rare_cid] < 2)
            if np.any(rare_reject):
                scores[rare_reject, rare_cid] *= 0.08

        # Preliminary argmax before geometric nDSM estimation
        prelim_total = scores[:, 1:12].sum(axis=1)
        prelim_cls = np.where(prelim_total > 0, scores[:, 1:12].argmax(axis=1) + 1, 0).astype(np.uint8)
        ndsm_batch = estimate_local_ground_ndsm(b_pos, prelim_cls)

        if cfg.use_geometric_priors:
            nz_abs = np.abs(b_nrm[:, 2])
            # 1) Ground-level constraint: horizontal surfaces at local ground level cannot be
            #    multi-meter buildings, roofs, or roof-mounted solar panels.
            low_flat = (ndsm_batch < 0.65) & (nz_abs > 0.68)
            if np.any(low_flat):
                leak_mass = scores[low_flat, 5] + scores[low_flat, 6] + scores[low_flat, 7]
                scores[low_flat, 5] *= 0.12
                scores[low_flat, 6] *= 0.08
                scores[low_flat, 7] *= 0.04
                road_dom = scores[low_flat, 2] > scores[low_flat, 1]
                r_share = np.where(road_dom, 0.55, 0.15).astype(np.float32)
                g_share = (0.70 - r_share).astype(np.float32)
                scores[low_flat, 2] += r_share * leak_mass
                scores[low_flat, 1] += g_share * leak_mass
                low_veg = (ndsm_batch < 0.45) & (nz_abs > 0.60)
                if np.any(low_veg):
                    scores[low_veg, 9] += 0.85 * scores[low_veg, 8]
                    scores[low_veg, 8] *= 0.15
                low_paved = (ndsm_batch < 0.40) & (nz_abs > 0.82)
                if np.any(low_paved):
                    # Flat ground-level courtyard pavement is road_paved, not vertical courtyard wall
                    scores[low_paved, 2] += 0.75 * scores[low_paved, 3]
                    scores[low_paved, 3] *= 0.25

            # 2) Elevated non-ground constraint: high points (> 2.0m) are not paved road or terrain
            elevated = ndsm_batch > 2.0
            if np.any(elevated):
                scores[elevated, 1] *= 0.15
                scores[elevated, 2] *= 0.15

            # 3) Normal-assisted wall vs roof/solar separation
            vert = (ndsm_batch > 1.2) & (nz_abs < 0.42)
            if np.any(vert):
                scores[vert, 5] *= 1.35
                scores[vert, 6] *= 0.25
                scores[vert, 7] *= 0.08
            # Upward-facing elevated building tops physically belong to roof (6), not vertical wall (5)
            upper = (ndsm_batch > 1.8) & (b_nrm[:, 2] >= 0.52)
            if np.any(upper):
                bldg_dom = (scores[:, 5] + scores[:, 6]) > (scores[:, 8] + scores[:, 1])
                roof_top = upper & bldg_dom & ((class_views[:, 6] >= 1) | (b_nrm[:, 2] >= 0.65))
                if np.any(roof_top):
                    transfer = 0.65 * scores[roof_top, 5]
                    scores[roof_top, 6] += transfer
                    scores[roof_top, 5] -= transfer
                scores[upper, 6] *= 1.20
                solar_ok = upper & (class_views[:, 7] >= 2)
                scores[solar_ok, 7] *= 1.18

            # 4) Courtyard wall height ceiling -> promote tall walls to building
            tall_wall = ndsm_batch > 3.8
            if np.any(tall_wall):
                scores[tall_wall, 5] += 0.80 * scores[tall_wall, 3]
                scores[tall_wall, 3] *= 0.20

        total_w = scores[:, 1:12].sum(axis=1)
        best_cid = (scores[:, 1:12].argmax(axis=1) + 1).astype(np.uint8)
        best_w = scores[np.arange(m), best_cid]
        best_prob = np.divide(best_w, np.maximum(total_w, 1e-6), out=np.zeros(m, dtype=np.float32), where=total_w > 0)
        mean_2d_conf = np.clip(
            np.divide(total_w, np.maximum(geo_weight_sum, 1e-6), out=np.zeros(m, dtype=np.float32), where=geo_weight_sum > 0),
            0.0,
            1.0,
        )
        calibrated_conf = (best_prob * np.clip(0.55 + 0.45 * mean_2d_conf, 0.0, 1.0)).astype(np.float32)

        # Haze-margin gate: reject structural guesses where most visible views were fog-masked or ultra-low contrast
        haze_struct_reject = (
            np.isin(best_cid, [3, 5, 6])
            & (
                (mean_2d_conf < 0.14)
                | ((sup >= 3) & (voted_views.astype(np.float32) < 0.38 * sup) & (mean_2d_conf < 0.24))
            )
        )
        haze_general_reject = (sup >= 3) & (voted_views.astype(np.float32) < 0.22 * sup) & (mean_2d_conf < 0.12)

        # Preserve unknown (0) and anomaly_low_support (12) honestly
        anomaly = (conf_v > sup) & ((sup <= 2) | (conf_v >= 2 * np.maximum(sup, 1)))
        known_ok = (
            (sup > 0)
            & (total_w >= cfg.min_total_weight)
            & (best_prob >= cfg.min_confidence)
            & (~anomaly)
            & (~haze_struct_reject)
            & (~haze_general_reject)
        )

        b_labels = np.zeros(m, dtype=np.uint8)
        b_labels[known_ok] = best_cid[known_ok]
        b_labels[anomaly] = 12

        labels_out[b_start:b_end] = b_labels
        conf_out[b_start:b_end] = np.where(known_ok, calibrated_conf, 0.0).astype(np.float32)
        support_out[b_start:b_end] = sup
        conflict_out[b_start:b_end] = conf_v

    if cfg.spatial_voxel_smooth_m > 0:
        labels_out = _voxel_smooth_labels(pos, labels_out, conf_out, cfg.spatial_voxel_smooth_m)

    ndsm_full = estimate_local_ground_ndsm(pos, labels_out)
    if cfg.filter_sparse_structural_noise:
        labels_out, conf_out = _filter_sparse_structural_noise(
            pos, labels_out, conf_out, support_out, conflict_out, ndsm_full
        )

    return BackprojectionResult(
        labels=labels_out,
        confidence=conf_out,
        support_views=support_out,
        conflict_views=conflict_out,
        ndsm=ndsm_full,
        normals=norm_unit,
    )
