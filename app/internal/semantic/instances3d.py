"""Cross-view 3D instance segmentation via superpoint growth, mask graph clustering, and building-roof-solar hierarchy."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np
from scipy.ndimage import binary_closing, gaussian_filter, label as cc_label_2d, maximum_filter
from scipy.spatial import cKDTree

from .backproject3d import estimate_point_spacing
from .cameras import SemanticCamera, build_points_zbuffer
from .taxonomy import CLASS_BY_ID

INSTANCE_CLASS_IDS = (3, 5, 6, 7, 8, 10, 11)
BUILDING_FAMILY_IDS = (5, 6, 7)


@dataclass
class InstanceConfig:
    voxel_size_m: float = 0.0  # 0 => adaptive from point spacing
    max_rep_per_superpoint: int = 24
    min_building_area_m2: float = 5.5
    min_roof_area_m2: float = 1.5
    min_solar_area_m2: float = 0.35
    min_tree_area_m2: float = 0.8
    min_vehicle_area_m2: float = 1.1
    max_vehicle_area_m2: float = 48.0
    min_courtyard_pts: int = 40
    min_person_pts: int = 15


@dataclass
class InstanceSegmentationResult:
    instance_ids: np.ndarray          # (N,) int32, 0 = background / unknown / non-instance
    labels: np.ndarray                # (N,) uint8 (may demote tiny invalid solar/building fragments)
    instances: list[dict]             # Manifest-ready instance records


@dataclass
class _ClusterNode:
    cid: int
    sp_indices: list[int] = field(default_factory=list)
    family_id: int = 0
    parent_id: int | None = None
    children_ids: list[int] = field(default_factory=list)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: int, b: int) -> int:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return ra


def _voxelize_active_points(
    pos: np.ndarray,
    normals: np.ndarray,
    labels: np.ndarray,
    ndsm: np.ndarray,
    vs: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantize active instance points into (ix, iy, iz, cid) super-voxels."""
    act_idx = np.flatnonzero(np.isin(labels, INSTANCE_CLASS_IDS))
    if len(act_idx) == 0:
        empty_i = np.empty(0, dtype=np.int64)
        return act_idx, empty_i, np.empty((0, 3), np.int32), np.empty(0, np.uint8), np.empty((0, 3), np.float32), np.empty((0, 3), np.float32), np.empty(0, np.float32), np.empty(0, np.int32)

    sub_pos = pos[act_idx]
    sub_nrm = normals[act_idx]
    sub_lbl = labels[act_idx]
    sub_ndsm = ndsm[act_idx]

    lo = np.min(sub_pos, axis=0)
    q = np.floor((sub_pos - lo) / vs).astype(np.int64)
    q = np.clip(q, 0, (1 << 19) - 1)
    keys = (q[:, 0] << 44) | (q[:, 1] << 24) | (q[:, 2] << 4) | sub_lbl.astype(np.int64)

    order = np.argsort(keys, kind="mergesort")
    s_keys = keys[order]
    splits = np.flatnonzero(s_keys[1:] != s_keys[:-1]) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, len(s_keys)]
    counts = (ends - starts).astype(np.int32)
    n_vox = len(starts)

    pt_vox_sorted = np.repeat(np.arange(n_vox, dtype=np.int64), counts)
    pt_to_vox = np.empty(len(act_idx), dtype=np.int64)
    pt_to_vox[order] = pt_vox_sorted

    v_coords = q[order[starts]].astype(np.int32)
    v_class = sub_lbl[order[starts]].astype(np.uint8)

    # Vectorized voxel centroids, mean normals, mean nDSM
    s_pos = sub_pos[order]
    s_nrm = sub_nrm[order]
    s_ndsm = sub_ndsm[order]
    v_centroid = np.column_stack([
        np.bincount(pt_vox_sorted, weights=s_pos[:, d], minlength=n_vox) for d in range(3)
    ]).astype(np.float32) / counts[:, None]
    v_nrm_raw = np.column_stack([
        np.bincount(pt_vox_sorted, weights=s_nrm[:, d], minlength=n_vox) for d in range(3)
    ]).astype(np.float32)
    n_norm = np.linalg.norm(v_nrm_raw, axis=1, keepdims=True)
    v_normal = np.divide(v_nrm_raw, np.maximum(n_norm, 1e-6), out=np.zeros_like(v_nrm_raw), where=n_norm > 1e-6)
    v_ndsm = (np.bincount(pt_vox_sorted, weights=s_ndsm, minlength=n_vox) / counts).astype(np.float32)

    return act_idx, pt_to_vox, v_coords, v_class, v_centroid, v_normal, v_ndsm, counts


def _compute_valley_and_crown_grids(
    v_coords: np.ndarray,
    v_class: np.ndarray,
    v_centroid: np.ndarray,
    vs: float,
) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int], int]]:
    """Compute XY building-valley flags and canopy crown watershed labels on voxel XY grid."""
    n_vox = len(v_coords)
    is_valley = np.zeros(n_vox, dtype=bool)
    crown_id = np.zeros(n_vox, dtype=np.int32)
    if n_vox == 0:
        return is_valley, crown_id, {}

    max_x = int(v_coords[:, 0].max()) + 3
    max_y = int(v_coords[:, 1].max()) + 3
    b_mask = np.isin(v_class, BUILDING_FAMILY_IDS)
    if np.any(b_mask) and max_x <= 4096 and max_y <= 4096:
        z_max = np.full((max_y, max_x), -np.inf, dtype=np.float32)
        bx = v_coords[b_mask, 0] + 1
        by = v_coords[b_mask, 1] + 1
        np.maximum.at(z_max, (by, bx), v_centroid[b_mask, 2])
        occ = np.isfinite(z_max)
        work = np.where(occ, z_max, np.nanmin(v_centroid[b_mask, 2]))
        k_win = max(5, int(round(3.5 / vs)) | 1)
        loc_max = maximum_filter(work, size=k_win, mode="nearest")
        # Valley/alley crease: cell dips noticeably below nearby dual roof peaks or steps sharply
        dz_dip = loc_max - z_max
        nbr_min = -maximum_filter(-np.where(occ, z_max, 1e9), size=3, mode="nearest")
        step = loc_max - np.where(nbr_min < 1e8, nbr_min, z_max)
        valley_grid = occ & ((dz_dip > 1.45) | (step > 2.4))
        is_valley[b_mask] = valley_grid[by, bx]

    t_mask = v_class == 8
    if np.any(t_mask) and max_x <= 4096 and max_y <= 4096:
        chm = np.full((max_y, max_x), -np.inf, dtype=np.float32)
        tx = v_coords[t_mask, 0] + 1
        ty = v_coords[t_mask, 1] + 1
        np.maximum.at(chm, (ty, tx), v_centroid[t_mask, 2])
        occ_t = np.isfinite(chm)
        fill = float(np.median(v_centroid[t_mask, 2]))
        sm_chm = gaussian_filter(np.where(occ_t, chm, fill - 3.0), sigma=max(0.8, 0.7 / vs))
        pk_win = max(5, int(round(2.8 / vs)) | 1)
        peaks = occ_t & (sm_chm >= maximum_filter(sm_chm, size=pk_win, mode="nearest") - 1e-4)
        pk_lbl, _ = cc_label_2d(peaks, structure=np.ones((3, 3), dtype=int))
        # Assign each tree XY cell to nearest canopy peak via simple greedy ascent along smoothed CHM
        py_idx, px_idx = np.nonzero(occ_t)
        # Fast steepest-ascent pointer on 2D grid
        cur_y, cur_x = py_idx.copy(), px_idx.copy()
        for _ in range(12):
            best_z = sm_chm[cur_y, cur_x]
            ny_best, nx_best = cur_y.copy(), cur_x.copy()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    yy = np.clip(cur_y + dy, 0, max_y - 1)
                    xx = np.clip(cur_x + dx, 0, max_x - 1)
                    z_nb = sm_chm[yy, xx]
                    better = occ_t[yy, xx] & (z_nb > best_z + 1e-4)
                    best_z[better] = z_nb[better]
                    ny_best[better] = yy[better]
                    nx_best[better] = xx[better]
            if np.array_equal(ny_best, cur_y) and np.array_equal(nx_best, cur_x):
                break
            cur_y, cur_x = ny_best, nx_best
        basin_grid = np.zeros((max_y, max_x), dtype=np.int32)
        basin_grid[py_idx, px_idx] = pk_lbl[cur_y, cur_x]
        crown_id[t_mask] = basin_grid[ty, tx]

    return is_valley, crown_id, {}


def _build_superpoints(
    v_coords: np.ndarray,
    v_class: np.ndarray,
    v_centroid: np.ndarray,
    v_normal: np.ndarray,
    counts: np.ndarray,
    is_valley: np.ndarray,
    crown_id: np.ndarray,
    vs: float,
) -> tuple[np.ndarray, int]:
    """Region-grow geometric superpoints over same-class 26-neighbor voxels."""
    n_vox = len(v_coords)
    if n_vox == 0:
        return np.empty(0, dtype=np.int32), 0

    uf = _UnionFind(n_vox)
    # Build fast hash lookup: (ix, iy, iz, cid) -> voxel_idx
    vox_lookup: dict[tuple[int, int, int, int], int] = {}
    for i in range(n_vox):
        vox_lookup[(int(v_coords[i, 0]), int(v_coords[i, 1]), int(v_coords[i, 2]), int(v_class[i]))] = i

    # Track superpoint root bounds so superpoints stay compact (~3.5-4.5m) for Mask Graph split/merge
    max_span_by_cls = {
        5: max(8, int(round(4.5 / vs))),
        6: max(6, int(round(3.5 / vs))),
        7: max(5, int(round(3.0 / vs))),
    }
    b_min = v_coords.copy()
    b_max = v_coords.copy()

    offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) > (0, 0, 0)]
    for i in range(n_vox):
        cid = int(v_class[i])
        cx, cy, cz = int(v_coords[i, 0]), int(v_coords[i, 1]), int(v_coords[i, 2])
        ni = v_normal[i]
        ci = v_centroid[i]
        for dx, dy, dz in offsets:
            j = vox_lookup.get((cx + dx, cy + dy, cz + dz, cid))
            if j is None:
                continue
            ri, rj = uf.find(i), uf.find(j)
            if ri == rj:
                continue
            nj = v_normal[j]
            dot_n = float(np.dot(ni, nj))

            if cid == 6:
                # Split roof facets across roof ridges (normal change) and stepped height drops
                if dot_n < 0.87:
                    continue
                n_avg = ni + nj
                n_len = float(np.linalg.norm(n_avg))
                if n_len > 1e-4:
                    plane_off = abs(float(np.dot(v_centroid[j] - ci, n_avg / n_len)))
                    if plane_off > max(0.35, 1.15 * vs):
                        continue
            elif cid == 7:
                if dot_n < 0.88 or abs(float(v_centroid[j, 2] - ci[2])) > max(0.45, 1.4 * vs):
                    continue
            elif cid == 5:
                # Split wall patches at corners, valley creases, and compact ~4.5m diameter limit
                if is_valley[i] != is_valley[j] or (is_valley[i] and is_valley[j]):
                    if dot_n < 0.70:
                        continue
                if dot_n < 0.50:
                    continue
            elif cid == 8:
                # Respect canopy crown watershed basins where distinct peaks exist
                if crown_id[i] > 0 and crown_id[j] > 0 and crown_id[i] != crown_id[j]:
                    continue
            elif cid == 3:
                if dot_n < 0.45 or abs(float(v_centroid[j, 2] - ci[2])) > 1.0:
                    continue

            max_span = max_span_by_cls.get(cid)
            if max_span is not None:
                n_lo = np.minimum(b_min[ri], b_min[rj])
                n_hi = np.maximum(b_max[ri], b_max[rj])
                if int(np.max(n_hi - n_lo)) > max_span:
                    continue

            new_r = uf.union(ri, rj)
            if max_span is not None:
                b_min[new_r] = np.minimum(b_min[ri], b_min[rj])
                b_max[new_r] = np.maximum(b_max[ri], b_max[rj])

    roots = np.array([uf.find(i) for i in range(n_vox)], dtype=np.int32)
    _, sp_ids = np.unique(roots, return_inverse=True)
    sp_ids = sp_ids.astype(np.int32)
    n_sp = int(sp_ids.max()) + 1 if n_vox > 0 else 0
    return sp_ids, n_sp


def _sample_superpoint_reps(
    v_centroid: np.ndarray,
    v_normal: np.ndarray,
    counts: np.ndarray,
    vox_sp: np.ndarray,
    n_sp: int,
    max_rep: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select up to max_rep voxel centroids per superpoint for fast multi-view projection."""
    order = np.argsort(vox_sp, kind="mergesort")
    sorted_sp = vox_sp[order]
    splits = np.flatnonzero(sorted_sp[1:] != sorted_sp[:-1]) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, len(sorted_sp)]

    rep_pos_list: list[np.ndarray] = []
    rep_nrm_list: list[np.ndarray] = []
    rep_sp_list: list[np.ndarray] = []
    for sp_id, st, en in zip(sorted_sp[starts], starts, ends):
        v_ids = order[st:en]
        if len(v_ids) > max_rep:
            # Prefer denser voxels spaced across the sorted list
            pick = np.linspace(0, len(v_ids) - 1, max_rep, dtype=int)
            v_ids = v_ids[pick]
        rep_pos_list.append(v_centroid[v_ids])
        rep_nrm_list.append(v_normal[v_ids])
        rep_sp_list.append(np.full(len(v_ids), sp_id, dtype=np.int32))

    if not rep_pos_list:
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.float32), np.empty(0, np.int32)
    return np.vstack(rep_pos_list), np.vstack(rep_nrm_list), np.concatenate(rep_sp_list)


def _collect_cross_view_masks(
    rep_pos: np.ndarray,
    rep_nrm: np.ndarray,
    rep_sp: np.ndarray,
    n_sp: int,
    sp_class: np.ndarray,
    pos_full: np.ndarray,
    cameras: list[SemanticCamera],
    load_2d_inst_fn: Callable[[SemanticCamera], tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]],
) -> tuple[list[dict[int, int]], list[dict[int, int]], list[set[int]]]:
    """Project superpoint representatives into every camera to extract 2D mask observations."""
    sp_bldg_obs: list[dict[int, int]] = [{} for _ in range(n_sp)]
    sp_inst_obs: list[dict[int, int]] = [{} for _ in range(n_sp)]
    sp_visible_cams: list[set[int]] = [set() for _ in range(n_sp)]
    if len(rep_pos) == 0 or not cameras:
        return sp_bldg_obs, sp_inst_obs, sp_visible_cams

    rep_counts = np.bincount(rep_sp, minlength=n_sp)

    for cam in cameras:
        inst_map, inst_classes, bldg_map, _ = load_2d_inst_fn(cam)
        depth = cam.depth_map
        if depth is None:
            dw = min(cam.width, 1024)
            dh = max(1, int(round(cam.height * dw / float(cam.width))))
            depth = build_points_zbuffer(pos_full, cam, dw, dh, splat_radius=1)
            sx, sy = dw / float(cam.width), dh / float(cam.height)
        else:
            dh, dw = depth.shape
            sx, sy = cam.depth_scale_x, cam.depth_scale_y

        c_w = cam.C_w.astype(np.float32)
        r_w2c = cam.R_w2c.astype(np.float32)
        p = (rep_pos - c_w) @ r_w2c.T
        z = p[:, 2]
        front = np.flatnonzero(z > 0.5)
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
        ui, vi, zi = u[inside], v[inside], zf[inside]
        xd = np.clip((ui * sx).astype(np.intp), 0, dw - 1)
        yd = np.clip((vi * sy).astype(np.intp), 0, dh - 1)
        z_ref = depth[yd, xd]
        known = np.isfinite(z_ref) & (z_ref > 0.0) & (z_ref < 5000.0)
        res = z_ref - zi
        vis = known & (res >= -np.maximum(0.45, 0.015 * zi)) & (res <= np.maximum(0.75, 0.024 * zi))
        if not np.any(vis):
            continue

        vis_ids = ids[vis]
        ray = c_w - rep_pos[vis_ids]
        ray_u = ray / np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-6)
        cos_n = np.einsum("ij,ij->i", rep_nrm[vis_ids], ray_u)
        ok = cos_n >= -0.18
        if not np.any(ok):
            continue

        vis_ids = vis_ids[ok]
        px = np.clip(ui[vis][ok].astype(np.intp), 0, cam.width - 1)
        py = np.clip(vi[vis][ok].astype(np.intp), 0, cam.height - 1)
        vis_sp = rep_sp[vis_ids]

        # Group by visible superpoint in this camera
        order = np.argsort(vis_sp)
        s_sp = vis_sp[order]
        s_px = px[order]
        s_py = py[order]
        splits = np.flatnonzero(s_sp[1:] != s_sp[:-1]) + 1
        starts = np.r_[0, splits]
        ends = np.r_[splits, len(s_sp)]

        for sp_id, st, en in zip(s_sp[starts], starts, ends):
            n_vis = en - st
            if n_vis < max(2, int(np.ceil(0.18 * rep_counts[sp_id]))):
                continue
            sp_visible_cams[sp_id].add(cam.index)
            ys, xs = s_py[st:en], s_px[st:en]
            cid = int(sp_class[sp_id])

            if bldg_map is not None and cid in BUILDING_FAMILY_IDS:
                b_vals = bldg_map[ys, xs]
                pos_b = b_vals[b_vals > 0]
                if len(pos_b) >= max(2, int(np.ceil(0.35 * n_vis))):
                    ub, cb = np.unique(pos_b, return_counts=True)
                    best_i = int(np.argmax(cb))
                    if cb[best_i] >= max(2, int(np.ceil(0.32 * n_vis))):
                        sp_bldg_obs[sp_id][cam.index] = int(ub[best_i])

            if inst_map is not None:
                i_vals = inst_map[ys, xs]
                pos_i = i_vals[i_vals > 0]
                if len(pos_i) >= max(2, int(np.ceil(0.35 * n_vis))):
                    if inst_classes is not None:
                        p_cls = inst_classes[pos_i]
                        if cid in (6, 7):
                            match = np.isin(p_cls, [6, 7])
                        else:
                            match = p_cls == cid
                        pos_i = pos_i[match]
                    if len(pos_i) >= max(2, int(np.ceil(0.32 * n_vis))):
                        ui_v, ci_v = np.unique(pos_i, return_counts=True)
                        best_i = int(np.argmax(ci_v))
                        if ci_v[best_i] >= max(2, int(np.ceil(0.30 * n_vis))):
                            sp_inst_obs[sp_id][cam.index] = int(ui_v[best_i])

    return sp_bldg_obs, sp_inst_obs, sp_visible_cams


def _pair_mask_agreement(obs_u: dict[int, int], obs_v: dict[int, int]) -> tuple[int, int]:
    """Return (same_mask_views, diff_mask_views) over cameras observing both u and v."""
    same = 0
    diff = 0
    if len(obs_u) > len(obs_v):
        obs_u, obs_v = obs_v, obs_u
    for cam_id, mu in obs_u.items():
        mv = obs_v.get(cam_id)
        if mv is None:
            continue
        if mu == mv:
            same += 1
        else:
            diff += 1
    return same, diff


def _cluster_mask_graph(
    sp_subset: np.ndarray,
    v_centroid: np.ndarray,
    vox_sp: np.ndarray,
    sp_obs: list[dict[int, int]],
    *,
    prox_radius_m: float,
    sp_class: np.ndarray | None = None,
    sp_valley_frac: np.ndarray | None = None,
    sp_footprint_tree: dict[int, cKDTree] | None = None,
    allow_vertical_wall_roof_bind: bool = False,
    min_affinity: float = 0.05,
    diff_veto_ratio: float = 1.25,
) -> dict[int, int]:
    """Cluster a subset of superpoints using 3D proximity + cross-view 2D mask graph."""
    if len(sp_subset) == 0:
        return {}
    if len(sp_subset) == 1:
        return {int(sp_subset[0]): 0}

    subset_set = set(int(x) for x in sp_subset)
    v_mask = np.isin(vox_sp, sp_subset)
    v_pts = v_centroid[v_mask]
    v_ids = vox_sp[v_mask]
    tree = cKDTree(v_pts)
    pairs_vox = tree.query_pairs(r=prox_radius_m)

    edge_min_dist: dict[tuple[int, int], float] = {}
    for a, b in pairs_vox:
        sa, sb = int(v_ids[a]), int(v_ids[b])
        if sa == sb:
            continue
        key = (sa, sb) if sa < sb else (sb, sa)
        d = float(np.linalg.norm(v_pts[a] - v_pts[b]))
        prev = edge_min_dist.get(key)
        if prev is None or d < prev:
            edge_min_dist[key] = d

    # Vertical overhang binding for walls directly beneath a roof of the same building
    if allow_vertical_wall_roof_bind and sp_class is not None:
        roof_sps = [s for s in sp_subset if sp_class[s] in (6, 7)]
        wall_sps = [s for s in sp_subset if sp_class[s] == 5]
        if roof_sps and wall_sps:
            r_vox_m = np.isin(vox_sp, roof_sps)
            r_xy_tree = cKDTree(v_centroid[r_vox_m, :2])
            r_sp_ids = vox_sp[r_vox_m]
            r_z = v_centroid[r_vox_m, 2]
            for ws in wall_sps:
                w_m = vox_sp == ws
                w_xy = v_centroid[w_m, :2]
                w_z = v_centroid[w_m, 2]
                dists, r_idx = r_xy_tree.query(w_xy, k=1)
                close = (dists < 1.1) & (r_z[r_idx] >= w_z - 0.3)
                if np.any(close):
                    cand_rs, cnts = np.unique(r_sp_ids[r_idx[close]], return_counts=True)
                    best_r = int(cand_rs[int(np.argmax(cnts))])
                    key = (ws, best_r) if ws < best_r else (best_r, ws)
                    if key not in edge_min_dist:
                        edge_min_dist[key] = float(np.min(dists[close]))

    # Score every candidate edge using cross-view mask agreement + geometric priors
    scored_edges: list[tuple[float, int, int, int, int]] = []
    for (u, v), dist_m in edge_min_dist.items():
        same, diff = _pair_mask_agreement(sp_obs[u], sp_obs[v])
        n_both = same + diff
        if n_both >= 2:
            aff = (same - diff_veto_ratio * diff) / float(n_both)
        elif n_both == 1:
            aff = 0.25 if same == 1 else -0.45
        else:
            # No co-visible 2D mask observations: allow tight 3D continuity if not across valley
            aff = 0.18 if dist_m <= 0.65 * prox_radius_m else 0.0

        if allow_vertical_wall_roof_bind and sp_class is not None:
            cu, cv = int(sp_class[u]), int(sp_class[v])
            if (cu == 5 and cv in (6, 7)) or (cv == 5 and cu in (6, 7)):
                if diff <= same:
                    aff += 0.30
            if cu in (6, 7) and cv == 7 or (cv in (6, 7) and cu == 7):
                if dist_m <= 0.9 and diff <= same:
                    aff += 0.25

        if sp_valley_frac is not None and (sp_valley_frac[u] > 0.45 or sp_valley_frac[v] > 0.45):
            if same <= diff:
                aff -= 0.35

        if aff > min_affinity:
            scored_edges.append((aff, u, v, same, diff))

    # Greedy agglomerative merging ordered by highest affinity while checking cluster-level diff veto
    scored_edges.sort(key=lambda x: -x[0])
    local_idx = {int(s): idx for idx, s in enumerate(sp_subset)}
    uf = _UnionFind(len(sp_subset))
    cluster_members: dict[int, list[int]] = {i: [int(s)] for i, s in enumerate(sp_subset)}

    for _aff, u, v, _s, _d in scored_edges:
        ru, rv = uf.find(local_idx[u]), uf.find(local_idx[v])
        if ru == rv:
            continue
        # Cluster-level cross-view separation check: do not merge if majority of co-observed pairs conflict
        tot_same = 0
        tot_diff = 0
        m_u = cluster_members[ru]
        m_v = cluster_members[rv]
        # Sample up to 12 pairs for speed when clusters grow large
        step_u = max(1, len(m_u) // 4)
        step_v = max(1, len(m_v) // 4)
        for a in m_u[::step_u]:
            for b in m_v[::step_v]:
                s_ab, d_ab = _pair_mask_agreement(sp_obs[a], sp_obs[b])
                tot_same += s_ab
                tot_diff += d_ab
        if tot_same + tot_diff >= 3 and tot_diff > diff_veto_ratio * tot_same:
            continue
        merged = uf.union(ru, rv)
        other = rv if merged == ru else ru
        cluster_members[merged].extend(cluster_members.pop(other))

    roots = [uf.find(i) for i in range(len(sp_subset))]
    uniq_roots: dict[int, int] = {}
    out: dict[int, int] = {}
    for s, r in zip(sp_subset, roots):
        cid = uniq_roots.get(r)
        if cid is None:
            cid = len(uniq_roots)
            uniq_roots[r] = cid
        out[int(s)] = cid
    return out


def _estimate_footprint_area_m2(pts_xy: np.ndarray, cell: float = 0.28) -> float:
    if len(pts_xy) == 0:
        return 0.0
    if len(pts_xy) > 30_000:
        pts_xy = pts_xy[:: max(1, len(pts_xy) // 30_000)]
    lo = pts_xy.min(axis=0)
    hi = pts_xy.max(axis=0)
    nx = int(np.clip(np.ceil((hi[0] - lo[0]) / cell) + 3, 3, 1024))
    ny = int(np.clip(np.ceil((hi[1] - lo[1]) / cell) + 3, 3, 1024))
    ix = np.clip(np.floor((pts_xy[:, 0] - lo[0]) / cell).astype(np.intp) + 1, 0, nx - 1)
    iy = np.clip(np.floor((pts_xy[:, 1] - lo[1]) / cell).astype(np.intp) + 1, 0, ny - 1)
    grid = np.zeros((ny, nx), dtype=bool)
    grid[iy, ix] = True
    closed = binary_closing(grid, structure=np.ones((3, 3), dtype=bool))
    return float(np.count_nonzero(closed)) * cell * cell


def _compute_oriented_bbox(pts: np.ndarray) -> dict:
    if len(pts) > 15_000:
        pts = pts[:: max(1, len(pts) // 15_000)]
    z_min = float(pts[:, 2].min())
    z_max = float(pts[:, 2].max())
    dz = max(0.05, z_max - z_min)
    xy = pts[:, :2].astype(np.float32)
    if len(xy) >= 3 and float(np.max(np.ptp(xy, axis=0))) > 0.05:
        rect = cv2.minAreaRect(xy)
        (cx, cy), (w, h), angle_deg = rect
        if w < h:
            w, h = h, w
            angle_deg += 90.0
        yaw_rad = float(np.deg2rad(angle_deg))
        # Normalize yaw into [-pi/2, pi/2]
        yaw_rad = float((yaw_rad + np.pi * 0.5) % np.pi - np.pi * 0.5)
        lx, ly = max(0.05, float(w)), max(0.05, float(h))
    else:
        lo = xy.min(axis=0)
        hi = xy.max(axis=0)
        cx, cy = float(0.5 * (lo[0] + hi[0])), float(0.5 * (lo[1] + hi[1]))
        lx, ly = max(0.05, float(hi[0] - lo[0])), max(0.05, float(hi[1] - lo[1]))
        yaw_rad = 0.0
    return {
        "center": [round(float(cx), 3), round(float(cy), 3), round(0.5 * (z_min + z_max), 3)],
        "size": [round(lx, 3), round(ly, 3), round(dz, 3)],
        "yaw_rad": round(yaw_rad, 4),
    }


def _build_instance_record(
    *,
    inst_id: int,
    object_id: str,
    cid: int,
    parent_id: int | None,
    children_ids: list[int],
    geom_pts: np.ndarray,
    geom_nrm: np.ndarray,
    own_conf: np.ndarray,
    own_sup: np.ndarray,
    own_conflict: np.ndarray,
    cam_names: list[str],
    sloped_surface: bool = False,
) -> dict:
    bmin = geom_pts.min(axis=0)
    bmax = geom_pts.max(axis=0)
    cent = geom_pts.mean(axis=0)
    fp_area = _estimate_footprint_area_m2(geom_pts[:, :2])
    if sloped_surface and len(geom_nrm) > 0:
        med_nz = max(0.30, float(np.median(np.abs(geom_nrm[:, 2]))))
        area_m2 = fp_area / med_nz
    else:
        area_m2 = fp_area

    conf_val = float(np.mean(own_conf)) if len(own_conf) > 0 else 0.0
    sup_ok = (own_sup >= 2) & (own_conflict <= own_sup)
    sup_ratio = float(np.mean(sup_ok)) if len(own_sup) > 0 else 0.0
    eff_views = len(cam_names)

    if eff_views >= 5 and sup_ratio >= 0.72 and conf_val >= 0.58:
        q_hint = "well_observed"
    elif eff_views >= 3 and sup_ratio >= 0.45:
        q_hint = "partially_occluded"
    else:
        q_hint = "low_view_support"

    return {
        "instance_id": int(inst_id),
        "object_id": object_id,
        "semantic_class_id": int(cid),
        "semantic_class_key": CLASS_BY_ID[cid].key,
        "parent_instance_id": int(parent_id) if parent_id is not None else None,
        "children_instance_ids": [int(c) for c in children_ids],
        "bbox_min": [round(float(x), 3) for x in bmin],
        "bbox_max": [round(float(x), 3) for x in bmax],
        "centroid": [round(float(x), 3) for x in cent],
        "oriented_bbox": _compute_oriented_bbox(geom_pts),
        "area_m2": round(float(area_m2), 2),
        "point_count": int(len(own_sup)),
        "family_point_count": int(len(geom_pts)),
        "confidence": round(conf_val, 4),
        "effective_views": int(eff_views),
        "support_ratio": round(sup_ratio, 4),
        "quality_hint": q_hint,
        "source_images": sorted(cam_names),
    }


def segment_3d_instances(
    pos: np.ndarray,
    normals: np.ndarray,
    labels: np.ndarray,
    confidence: np.ndarray,
    support_views: np.ndarray,
    conflict_views: np.ndarray,
    ndsm: np.ndarray,
    cameras: list[SemanticCamera],
    load_2d_inst_fn: Callable[[SemanticCamera], tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]],
    *,
    config: InstanceConfig | None = None,
) -> InstanceSegmentationResult:
    """Segment cross-view 3D instances and infer building -> roof -> solar_panel hierarchy."""
    cfg = config or InstanceConfig()
    n_pts = len(pos)
    out_inst = np.zeros(n_pts, dtype=np.int32)
    out_lbl = labels.copy()
    if n_pts == 0:
        return InstanceSegmentationResult(instance_ids=out_inst, labels=out_lbl, instances=[])

    spacing = estimate_point_spacing(pos)
    vs = cfg.voxel_size_m if cfg.voxel_size_m > 0 else float(np.clip(4.5 * spacing, 0.25, 0.42))

    act_idx, pt_to_vox, v_coords, v_class, v_centroid, v_normal, v_ndsm, v_counts = _voxelize_active_points(
        pos, normals, out_lbl, ndsm, vs
    )
    if len(v_coords) == 0:
        return InstanceSegmentationResult(instance_ids=out_inst, labels=out_lbl, instances=[])

    is_valley, crown_id, _ = _compute_valley_and_crown_grids(v_coords, v_class, v_centroid, vs)
    vox_sp, n_sp = _build_superpoints(v_coords, v_class, v_centroid, v_normal, v_counts, is_valley, crown_id, vs)
    if n_sp == 0:
        return InstanceSegmentationResult(instance_ids=out_inst, labels=out_lbl, instances=[])

    # Per-superpoint metadata
    sp_class = np.zeros(n_sp, dtype=np.uint8)
    sp_pts = np.bincount(vox_sp, weights=v_counts, minlength=n_sp).astype(np.int64)
    sp_valley_pts = np.bincount(vox_sp, weights=np.where(is_valley, v_counts, 0), minlength=n_sp)
    sp_valley_frac = sp_valley_pts / np.maximum(sp_pts, 1)
    for v_idx in range(len(vox_sp)):
        sp_class[vox_sp[v_idx]] = v_class[v_idx]

    rep_pos, rep_nrm, rep_sp = _sample_superpoint_reps(
        v_centroid, v_normal, v_counts, vox_sp, n_sp, cfg.max_rep_per_superpoint
    )
    sp_bldg_obs, sp_inst_obs, sp_vis_cams = _collect_cross_view_masks(
        rep_pos, rep_nrm, rep_sp, n_sp, sp_class, pos, cameras, load_2d_inst_fn
    )

    # Point -> superpoint index for active points
    act_sp = vox_sp[pt_to_vox]

    # --- 1) Whole-building family clustering across {5, 6, 7} ---
    bldg_sps = np.flatnonzero(np.isin(sp_class, BUILDING_FAMILY_IDS))
    sp_to_family = _cluster_mask_graph(
        bldg_sps,
        v_centroid,
        vox_sp,
        sp_bldg_obs,
        prox_radius_m=max(1.5, 4.0 * vs),
        sp_class=sp_class,
        sp_valley_frac=sp_valley_frac,
        allow_vertical_wall_roof_bind=True,
        min_affinity=0.05,
        diff_veto_ratio=1.20,
    )

    # Merge tiny wall-only families that touch a larger roofed family within 1.4m
    family_sps: dict[int, list[int]] = defaultdict(list)
    for s, fid in sp_to_family.items():
        family_sps[fid].append(s)

    roofed_fids = [fid for fid, sps in family_sps.items() if any(sp_class[s] in (6, 7) for s in sps)]
    wall_only_fids = [fid for fid, sps in family_sps.items() if not any(sp_class[s] in (6, 7) for s in sps)]
    if roofed_fids and wall_only_fids:
        r_sps_all = [s for fid in roofed_fids for s in family_sps[fid]]
        r_vm = np.isin(vox_sp, r_sps_all)
        r_tree = cKDTree(v_centroid[r_vm])
        r_vox_sps = vox_sp[r_vm]
        for wfid in wall_only_fids:
            wsps = family_sps[wfid]
            w_vm = np.isin(vox_sp, wsps)
            dists, ridx = r_tree.query(v_centroid[w_vm], k=1)
            close = dists <= 2.2
            if not np.any(close):
                continue
            cand_fids = [sp_to_family[int(r_vox_sps[ri])] for ri in ridx[close]]
            ufid, ucnt = np.unique(cand_fids, return_counts=True)
            best_fid = int(ufid[int(np.argmax(ucnt))])
            # Verify 2D building masks do not strongly separate them
            s_tot = d_tot = 0
            for ws in wsps:
                for rs in family_sps[best_fid][::max(1, len(family_sps[best_fid]) // 6)]:
                    sa, da = _pair_mask_agreement(sp_bldg_obs[ws], sp_bldg_obs[rs])
                    s_tot += sa
                    d_tot += da
            if d_tot <= max(1, s_tot):
                for ws in wsps:
                    sp_to_family[ws] = best_fid
        family_sps.clear()
        for s, fid in sp_to_family.items():
            family_sps[fid].append(s)

    # --- 2) Sub-instances inside each building family: wall (5), roof (6), solar_panel (7) ---
    sp_to_inst_key: dict[int, tuple[int, int]] = {}  # sp_id -> (cid, local_group_id)
    family_wall_group: dict[int, tuple[int, int]] = {}
    roof_groups: dict[tuple[int, int], list[int]] = {}  # (5 or 6, key) -> sp list
    roof_group_family: dict[int, int] = {}
    solar_groups: dict[int, list[int]] = {}
    solar_group_family: dict[int, int] = {}

    next_roof_gid = 1
    next_solar_gid = 1
    for fid, sps in sorted(family_sps.items()):
        w_sps = [s for s in sps if sp_class[s] == 5]
        r_sps = np.array([s for s in sps if sp_class[s] == 6], dtype=np.int32)
        p_sps = np.array([s for s in sps if sp_class[s] == 7], dtype=np.int32)

        if w_sps:
            for ws in w_sps:
                sp_to_inst_key[ws] = (5, fid)
            family_wall_group[fid] = (5, fid)

        if len(r_sps) > 0:
            r_map = _cluster_mask_graph(
                r_sps,
                v_centroid,
                vox_sp,
                sp_inst_obs,
                prox_radius_m=max(2.2, 5.5 * vs),
                sp_class=sp_class,
                min_affinity=0.04,
                diff_veto_ratio=1.35,
            )
            local_r: dict[int, list[int]] = defaultdict(list)
            for s, rg in r_map.items():
                local_r[rg].append(s)
            for _rg, rsps in local_r.items():
                gid = next_roof_gid
                next_roof_gid += 1
                roof_groups[(6, gid)] = rsps
                roof_group_family[gid] = fid
                for s in rsps:
                    sp_to_inst_key[s] = (6, gid)

        if len(p_sps) > 0:
            p_map = _cluster_mask_graph(
                p_sps,
                v_centroid,
                vox_sp,
                sp_inst_obs,
                prox_radius_m=max(0.9, 2.4 * vs),
                sp_class=sp_class,
                min_affinity=0.04,
                diff_veto_ratio=1.25,
            )
            local_p: dict[int, list[int]] = defaultdict(list)
            for s, pg in p_map.items():
                local_p[pg].append(s)
            for _pg, psps in local_p.items():
                gid = next_solar_gid
                next_solar_gid += 1
                solar_groups[gid] = psps
                solar_group_family[gid] = fid
                for s in psps:
                    sp_to_inst_key[s] = (7, gid)

    # --- 3) Other instance classes: tree_canopy (8), vehicle (10), courtyard_wall (3), person (11) ---
    other_groups: dict[tuple[int, int], list[int]] = {}
    for cid, prox, min_aff, veto in (
        (8, max(1.1, 3.0 * vs), 0.06, 1.15),
        (10, max(0.65, 1.8 * vs), 0.02, 1.30),
        (3, max(1.0, 2.6 * vs), 0.04, 1.30),
        (11, max(0.55, 1.5 * vs), 0.02, 1.30),
    ):
        c_sps = np.flatnonzero(sp_class == cid)
        if len(c_sps) == 0:
            continue
        c_map = _cluster_mask_graph(
            c_sps,
            v_centroid,
            vox_sp,
            sp_inst_obs,
            prox_radius_m=prox,
            sp_class=sp_class,
            min_affinity=min_aff,
            diff_veto_ratio=veto,
        )
        local_c: dict[int, list[int]] = defaultdict(list)
        for s, cg in c_map.items():
            local_c[cg].append(s)
        for cg, csps in local_c.items():
            key = (cid, cg + 1)
            other_groups[key] = csps
            for s in csps:
                sp_to_inst_key[s] = key

    # Pre-index active point indices per superpoint for fast lookup
    sp_order = np.argsort(act_sp, kind="mergesort")
    sorted_act_sp = act_sp[sp_order]
    sp_splits = np.flatnonzero(sorted_act_sp[1:] != sorted_act_sp[:-1]) + 1
    sp_starts = np.r_[0, sp_splits]
    sp_ends = np.r_[sp_splits, len(sorted_act_sp)]
    sp_pt_slices: dict[int, np.ndarray] = {}
    for s_id, st, en in zip(sorted_act_sp[sp_starts], sp_starts, sp_ends):
        sp_pt_slices[int(s_id)] = act_idx[sp_order[st:en]]

    def gather_pts(sps: list[int]) -> np.ndarray:
        chunks = [sp_pt_slices[s] for s in sps if s in sp_pt_slices]
        return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64)

    def gather_cams(sps: list[int]) -> list[str]:
        cams_hit: set[int] = set()
        for s in sps:
            cams_hit.update(sp_vis_cams[s])
        return [cameras[ci].name for ci in sorted(cams_hit) if ci < len(cameras)]

    # --- 4) Validate minimum physical areas & infer solar -> roof -> building parent links ---
    valid_buildings: dict[int, list[int]] = {}  # fid -> all family sps
    valid_roofs: dict[int, list[int]] = {}      # rgid -> roof sps
    roof_to_bldg_fid: dict[int, int] = {}
    valid_solars: dict[int, list[int]] = {}     # sgid -> solar sps
    solar_to_parent: dict[int, tuple[str, int]] = {}  # sgid -> ("roof", rgid) or ("building", fid)

    # Validate roofs first
    for (_, rgid), rsps in roof_groups.items():
        pts_idx = gather_pts(rsps)
        if len(pts_idx) < 15:
            continue
        area = _estimate_footprint_area_m2(pos[pts_idx, :2])
        if area < cfg.min_roof_area_m2:
            continue
        valid_roofs[rgid] = rsps
        roof_to_bldg_fid[rgid] = roof_group_family[rgid]

    # Validate solar panels and link to parent roof (or building)
    roof_trees: dict[int, cKDTree] = {}
    for rgid, rsps in valid_roofs.items():
        r_pts = pos[gather_pts(rsps)]
        if len(r_pts) > 8_000:
            r_pts = r_pts[:: max(1, len(r_pts) // 8_000)]
        roof_trees[rgid] = cKDTree(r_pts)

    for sgid, psps in solar_groups.items():
        pts_idx = gather_pts(psps)
        if len(pts_idx) < 10:
            continue
        s_pts = pos[pts_idx]
        area = _estimate_footprint_area_m2(s_pts[:, :2])
        eff_v = len(gather_cams(psps))
        if area < cfg.min_solar_area_m2 or (len(cameras) >= 2 and eff_v < 2):
            # Demote spurious tiny solar fragment to parent roof if attached, else unknown
            fid = solar_group_family[sgid]
            if any(rf == fid for rf in roof_to_bldg_fid.values()):
                out_lbl[pts_idx] = 6
            else:
                out_lbl[pts_idx] = 0
            continue

        # Find best matching roof (prefer same building family, 3D proximity <= 2.0m)
        s_sub = s_pts[:: max(1, len(s_pts) // 2_000)]
        fid = solar_group_family[sgid]
        best_r = None
        best_score = -1.0
        for rgid, rtree in roof_trees.items():
            d3, _ = rtree.query(s_sub, k=1)
            close_frac = float(np.mean(d3 < 1.8))
            if close_frac < 0.08 and float(np.min(d3)) > 1.6:
                continue
            fam_bonus = 0.45 if roof_to_bldg_fid.get(rgid) == fid else 0.0
            sc = close_frac + fam_bonus - 0.1 * float(np.median(d3))
            if sc > best_score:
                best_score = sc
                best_r = rgid

        if best_r is not None:
            valid_solars[sgid] = psps
            solar_to_parent[sgid] = ("roof", best_r)
            # Keep family consistent
            solar_group_family[sgid] = roof_to_bldg_fid[best_r]
        elif fid in family_sps:
            valid_solars[sgid] = psps
            solar_to_parent[sgid] = ("building", fid)

    # Validate building families (union of wall, valid roof, and valid solar points)
    fam_child_roofs: dict[int, list[int]] = defaultdict(list)
    for rgid, fid in roof_to_bldg_fid.items():
        fam_child_roofs[fid].append(rgid)
    fam_direct_solars: dict[int, list[int]] = defaultdict(list)
    for sgid, (ptype, pid) in solar_to_parent.items():
        if ptype == "building":
            fam_direct_solars[pid].append(sgid)

    for fid, sps in family_sps.items():
        wall_sps = [s for s in sps if sp_class[s] == 5]
        child_r_sps = [s for rgid in fam_child_roofs[fid] for s in valid_roofs[rgid]]
        child_s_sps = [
            s
            for sgid, (ptype, pid) in solar_to_parent.items()
            if (ptype == "building" and pid == fid) or (ptype == "roof" and roof_to_bldg_fid.get(pid) == fid)
            for s in valid_solars[sgid]
        ]
        all_fam_sps = wall_sps + child_r_sps + child_s_sps
        if not all_fam_sps:
            continue
        fam_pts = gather_pts(all_fam_sps)
        area = _estimate_footprint_area_m2(pos[fam_pts, :2])
        has_children = bool(child_r_sps or child_s_sps)
        min_area = 2.5 if has_children else cfg.min_building_area_m2
        if area < min_area or len(fam_pts) < 40:
            continue
        valid_buildings[fid] = all_fam_sps

    # --- 5) Assign collision-free instance_ids & build manifest records ---
    # Dynamic non-overlapping ID blocks by class category
    bldg_id_map: dict[int, int] = {}
    roof_id_map: dict[int, int] = {}
    solar_id_map: dict[int, int] = {}

    next_id = 101
    for fid in sorted(valid_buildings):
        bldg_id_map[fid] = next_id
        next_id += 1

    next_id = max(201, ((next_id + 99) // 100) * 100 + 1)
    for rgid in sorted(valid_roofs):
        if roof_to_bldg_fid.get(rgid) not in bldg_id_map:
            continue
        roof_id_map[rgid] = next_id
        next_id += 1

    next_id = max(301, ((next_id + 99) // 100) * 100 + 1)
    for sgid in sorted(valid_solars):
        ptype, pid = solar_to_parent[sgid]
        if ptype == "roof" and pid not in roof_id_map:
            continue
        if ptype == "building" and pid not in bldg_id_map:
            continue
        solar_id_map[sgid] = next_id
        next_id += 1

    # Write instance_ids onto points (strictly preserving N and vertex order)
    for fid in sorted(bldg_id_map):
        b_inst_id = bldg_id_map[fid]
        w_sps = [s for s in valid_buildings[fid] if sp_class[s] == 5]
        w_pts = gather_pts(w_sps)
        if len(w_pts) > 0:
            out_inst[w_pts] = b_inst_id

    for rgid, r_inst_id in roof_id_map.items():
        r_pts = gather_pts(valid_roofs[rgid])
        out_inst[r_pts] = r_inst_id

    for sgid, s_inst_id in solar_id_map.items():
        s_pts = gather_pts(valid_solars[sgid])
        out_inst[s_pts] = s_inst_id

    manifest_instances: list[dict] = []

    # Building records
    for b_seq, fid in enumerate(sorted(bldg_id_map), start=1):
        b_inst_id = bldg_id_map[fid]
        w_sps = [s for s in valid_buildings[fid] if sp_class[s] == 5]
        w_pts = gather_pts(w_sps)
        fam_pts = gather_pts(valid_buildings[fid])
        child_ids = [roof_id_map[r] for r in fam_child_roofs[fid] if r in roof_id_map]
        child_ids.extend(solar_id_map[s] for s in fam_direct_solars[fid] if s in solar_id_map)
        own_pts = w_pts if len(w_pts) > 0 else fam_pts
        manifest_instances.append(
            _build_instance_record(
                inst_id=b_inst_id,
                object_id=f"building_{b_seq:03d}",
                cid=5,
                parent_id=None,
                children_ids=sorted(child_ids),
                geom_pts=pos[fam_pts],
                geom_nrm=normals[fam_pts],
                own_conf=confidence[own_pts],
                own_sup=support_views[own_pts],
                own_conflict=conflict_views[own_pts],
                cam_names=gather_cams(valid_buildings[fid]),
                sloped_surface=False,
            )
        )

    # Roof records
    roof_child_solars: dict[int, list[int]] = defaultdict(list)
    for sgid, (ptype, pid) in solar_to_parent.items():
        if ptype == "roof" and sgid in solar_id_map:
            roof_child_solars[pid].append(sgid)

    for r_seq, rgid in enumerate(sorted(roof_id_map), start=1):
        r_inst_id = roof_id_map[rgid]
        parent_b = bldg_id_map[roof_to_bldg_fid[rgid]]
        c_sgids = roof_child_solars[rgid]
        c_ids = [solar_id_map[sg] for sg in c_sgids]
        r_sps = valid_roofs[rgid]
        r_pts = gather_pts(r_sps)
        geom_sps = list(r_sps) + [s for sg in c_sgids for s in valid_solars[sg]]
        geom_pts = gather_pts(geom_sps)
        manifest_instances.append(
            _build_instance_record(
                inst_id=r_inst_id,
                object_id=f"roof_{r_seq:03d}",
                cid=6,
                parent_id=parent_b,
                children_ids=sorted(c_ids),
                geom_pts=pos[geom_pts],
                geom_nrm=normals[geom_pts],
                own_conf=confidence[r_pts],
                own_sup=support_views[r_pts],
                own_conflict=conflict_views[r_pts],
                cam_names=gather_cams(geom_sps),
                sloped_surface=True,
            )
        )

    # Solar panel records
    for s_seq, sgid in enumerate(sorted(solar_id_map), start=1):
        s_inst_id = solar_id_map[sgid]
        ptype, pid = solar_to_parent[sgid]
        parent_id = roof_id_map[pid] if ptype == "roof" else bldg_id_map[pid]
        s_sps = valid_solars[sgid]
        s_pts = gather_pts(s_sps)
        manifest_instances.append(
            _build_instance_record(
                inst_id=s_inst_id,
                object_id=f"solar_panel_{s_seq:03d}",
                cid=7,
                parent_id=parent_id,
                children_ids=[],
                geom_pts=pos[s_pts],
                geom_nrm=normals[s_pts],
                own_conf=confidence[s_pts],
                own_sup=support_views[s_pts],
                own_conflict=conflict_views[s_pts],
                cam_names=gather_cams(s_sps),
                sloped_surface=True,
            )
        )

    # Other instance classes (trees, vehicles, courtyard_wall, person)
    class_seq: dict[int, int] = defaultdict(int)
    for cid in (8, 10, 3, 11):
        next_id = max(next_id, ((next_id + 99) // 100) * 100 + 1)
        keys_c = sorted(k for k in other_groups if k[0] == cid)
        for key in keys_c:
            csps = other_groups[key]
            pts_idx = gather_pts(csps)
            if len(pts_idx) < 8:
                continue
            area = _estimate_footprint_area_m2(pos[pts_idx, :2])
            if cid == 8 and (area < cfg.min_tree_area_m2 and len(pts_idx) < 40):
                continue
            if cid == 10 and (area < cfg.min_vehicle_area_m2 or area > cfg.max_vehicle_area_m2):
                continue
            if cid == 3 and len(pts_idx) < cfg.min_courtyard_pts:
                continue
            if cid == 11 and len(pts_idx) < cfg.min_person_pts:
                continue
            inst_id = next_id
            next_id += 1
            class_seq[cid] += 1
            out_inst[pts_idx] = inst_id
            manifest_instances.append(
                _build_instance_record(
                    inst_id=inst_id,
                    object_id=f"{CLASS_BY_ID[cid].key}_{class_seq[cid]:03d}",
                    cid=cid,
                    parent_id=None,
                    children_ids=[],
                    geom_pts=pos[pts_idx],
                    geom_nrm=normals[pts_idx],
                    own_conf=confidence[pts_idx],
                    own_sup=support_views[pts_idx],
                    own_conflict=conflict_views[pts_idx],
                    cam_names=gather_cams(csps),
                    sloped_surface=False,
                )
            )

    return InstanceSegmentationResult(
        instance_ids=out_inst,
        labels=out_lbl,
        instances=manifest_instances,
    )
