"""Visual QA rendering for 2D semantic overlays and 3D multi-angle / isolated class views."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .cameras import SemanticCamera
from .taxonomy import CLASS_BY_ID, NUM_CLASSES, TAXONOMY_V1, palette_array


def save_2d_overlay(
    img_rgb: np.ndarray,
    class_map: np.ndarray,
    out_path: Path,
    title: str = "",
    max_width: int = 1440,
    inst_map: np.ndarray | None = None,
) -> None:
    """Save original aerial photo blended with semantic class mask, instance boundaries, and legend."""
    h, w = img_rgb.shape[:2]
    pal = np.asarray(palette_array(), dtype=np.uint8)
    color = pal[np.clip(class_map, 0, NUM_CLASSES - 1)]
    fg = class_map > 0
    blend = img_rgb.copy()
    blend[fg] = (0.45 * img_rgb[fg] + 0.55 * color[fg]).astype(np.uint8)
    if inst_map is not None and inst_map.shape == (h, w):
        # Crisp bright boundaries between adjacent 2D instances
        edge = np.zeros((h, w), dtype=bool)
        edge[:, 1:] |= inst_map[:, 1:] != inst_map[:, :-1]
        edge[1:, :] |= inst_map[1:, :] != inst_map[:-1, :]
        edge &= (inst_map > 0) | np.roll(inst_map > 0, 1, axis=0) | np.roll(inst_map > 0, 1, axis=1)
        blend[edge] = np.array([255, 255, 255], dtype=np.uint8)
    if w > max_width:
        nh = int(round(h * max_width / float(w)))
        vis = cv2.resize(blend, (max_width, nh), interpolation=cv2.INTER_AREA)
    else:
        vis = blend
    vw = vis.shape[1]
    banner = np.full((62, vw, 3), 20, dtype=np.uint8)
    if title:
        cv2.putText(banner, title, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2)
    x_cur = 14
    for c in TAXONOMY_V1:
        if c.id == 0:
            continue
        if not np.any(class_map == c.id):
            continue
        cv2.rectangle(banner, (x_cur, 36), (x_cur + 14, 50), c.rgb, -1)
        lbl = f"{c.id}:{c.key.split('_')[0]}"
        cv2.putText(banner, lbl, (x_cur + 18, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1)
        x_cur += 18 + len(lbl) * 8 + 10
        if x_cur > vw - 100:
            break
    out_img = np.vstack([banner, vis])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out_img).save(out_path, quality=92)


def _render_view(
    pos: np.ndarray,
    colors_rgb: np.ndarray,
    eye: np.ndarray,
    target: np.ndarray,
    up: np.ndarray,
    width: int = 960,
    height: int = 640,
    fov_deg: float = 48.0,
    bg_rgb: tuple[int, int, int] = (16, 18, 24),
    point_radius: int = 1,
) -> np.ndarray:
    """Fast Z-buffered point rasterizer for visual QA renders."""
    fwd = target - eye
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-8)
    right = np.cross(fwd, up)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right = right / np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    r_w2c = np.stack([right, -cam_up, fwd], axis=0).astype(np.float32)

    p = (pos - eye.astype(np.float32)) @ r_w2c.T
    front = p[:, 2] > 0.5
    p = p[front]
    c = colors_rgb[front]
    if len(p) == 0:
        return np.full((height, width, 3), bg_rgb, dtype=np.uint8)

    f = 0.5 * width / np.tan(np.deg2rad(fov_deg) * 0.5)
    u = np.rint(f * p[:, 0] / p[:, 2] + width * 0.5).astype(np.intp)
    v = np.rint(f * p[:, 1] / p[:, 2] + height * 0.5).astype(np.intp)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u, v, z, c = u[inside], v[inside], p[inside, 2], c[inside]

    # Sort back-to-front so nearer points overwrite farther ones cleanly with splat radius
    order = np.argsort(-z, kind="mergesort")
    u, v, c = u[order], v[order], c[order]
    canvas = np.full((height, width, 3), bg_rgb, dtype=np.uint8)
    if point_radius <= 0:
        canvas[v, u] = c
    else:
        for dy in range(-point_radius, point_radius + 1):
            for dx in range(-point_radius, point_radius + 1):
                if dx * dx + dy * dy > point_radius * point_radius + 1:
                    continue
                vv = np.clip(v + dy, 0, height - 1)
                uu = np.clip(u + dx, 0, width - 1)
                canvas[vv, uu] = c
    return canvas


def _instance_palette(max_id: int, seed: int = 42) -> np.ndarray:
    """Deterministic vivid RGB palette for instance IDs (0 -> dark gray background)."""
    rng = np.random.default_rng(seed)
    pal = np.full((max(max_id + 1, 2), 3), [38, 40, 46], dtype=np.uint8)
    if max_id >= 1:
        hsv = np.zeros((max_id, 1, 3), dtype=np.uint8)
        hsv[:, 0, 0] = rng.integers(0, 180, size=max_id, dtype=np.uint8)
        hsv[:, 0, 1] = rng.integers(155, 255, size=max_id, dtype=np.uint8)
        hsv[:, 0, 2] = rng.integers(165, 255, size=max_id, dtype=np.uint8)
        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[:, 0, :]
        pal[1 : max_id + 1] = rgb
    return pal


def render_3d_qa_suite(
    pos: np.ndarray,
    labels: np.ndarray,
    out_dir: Path,
    *,
    rgb: np.ndarray | None = None,
    layering_labels: np.ndarray | None = None,
    heuristic_layers: np.ndarray | None = None,
    instance_ids: np.ndarray | None = None,
    instances: list[dict] | None = None,
    confidence: np.ndarray | None = None,
    support_views: np.ndarray | None = None,
    max_render_points: int = 3_000_000,
) -> dict[str, Path]:
    """Render multi-angle semantic overview, isolated classes, instances, hierarchy, and failure diagnostics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    step = max(1, len(pos) // max_render_points)
    sub_pos = pos[::step].astype(np.float32)
    sub_lbl = labels[::step]
    pal = np.asarray(palette_array(), dtype=np.uint8)
    sem_rgb = pal[np.clip(sub_lbl, 0, NUM_CLASSES - 1)]

    if rgb is not None:
        sub_rgb = np.clip(rgb[::step] * (255.0 if rgb.max() <= 1.5 else 1.0), 0, 255).astype(np.uint8)
    else:
        sub_rgb = sem_rgb

    center = np.median(sub_pos, axis=0)
    span = float(np.max(np.ptp(np.percentile(sub_pos, [2, 98], axis=0), axis=0)[:2]))

    views = [
        ("Top-Down RGB", sub_rgb, center + np.array([0.0, -0.01, span * 1.25]), center, np.array([0.0, 1.0, 0.0])),
        ("Top-Down Semantic", sem_rgb, center + np.array([0.0, -0.01, span * 1.25]), center, np.array([0.0, 1.0, 0.0])),
        ("Oblique SW Semantic", sem_rgb, center + np.array([-span * 0.65, -span * 0.65, span * 0.55]), center, np.array([0.0, 0.0, 1.0])),
        ("Close-Up NE Semantic", sem_rgb, center + np.array([span * 0.36, span * 0.36, span * 0.28]), center, np.array([0.0, 0.0, 1.0])),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(16, 11), facecolor="#101218")
    for ax, (title, col, eye, tgt, up) in zip(axes.flat, views):
        img = _render_view(sub_pos, col, eye, tgt, up, width=900, height=600, point_radius=1)
        ax.imshow(img)
        ax.set_title(title, color="white", fontsize=13, pad=8)
        ax.axis("off")

    # Legend strip at bottom
    handles = []
    for c in TAXONOMY_V1:
        cnt = int(np.count_nonzero(labels == c.id))
        if cnt == 0:
            continue
        pct = 100.0 * cnt / max(len(labels), 1)
        patch = plt.Line2D([0], [0], marker="s", color="w", label=f"{c.id}:{c.key} ({pct:.1f}%)",
                           markerfacecolor=np.array(c.rgb) / 255.0, markersize=9, linestyle="None")
        handles.append(patch)
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, labelcolor="white", fontsize=9.5)
    plt.tight_layout(rect=[0, 0.07, 1, 1])
    overview_path = out_dir / "render_3d_overview.png"
    fig.savefig(overview_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Isolated class views (3x3 grid)
    iso_specs = [
        ("5: building", [5]),
        ("6: roof", [6]),
        ("7: solar_panel", [7]),
        ("2: road_paved", [2]),
        ("8: tree_canopy", [8]),
        ("9: shrub_grass", [9]),
        ("1: ground_terrain", [1]),
        ("3: courtyard_wall + 10: vehicle", [3, 10, 11]),
        ("0: unknown + 12: anomaly", [0, 12]),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(17, 12), facecolor="#101218")
    eye_iso = center + np.array([-span * 0.55, -span * 0.65, span * 0.65])
    for ax, (title, cids) in zip(axes.flat, iso_specs):
        mask = np.isin(sub_lbl, cids)
        if np.any(mask):
            img = _render_view(
                sub_pos[mask], sem_rgb[mask], eye_iso, center, np.array([0.0, 0.0, 1.0]),
                width=640, height=440, point_radius=1,
            )
            full_cnt = int(np.count_nonzero(np.isin(labels, cids)))
            ax.imshow(img)
            ax.set_title(f"{title} ({full_cnt:,} pts)", color="white", fontsize=11)
        else:
            ax.set_facecolor("#101218")
            ax.set_title(f"{title} (0 pts)", color="#888888", fontsize=11)
        ax.axis("off")
    plt.tight_layout()
    isolated_path = out_dir / "render_3d_isolated.png"
    fig.savefig(isolated_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)

    outputs = {"overview": overview_path, "isolated": isolated_path}

    # Optional 3-layer comparison for FrameTrail (ground=0 blue, buildings=1 amber, canopy=2 mint)
    if layering_labels is not None:
        layer_pal = np.array([[66, 143, 184], [255, 189, 107], [189, 237, 222]], dtype=np.uint8)
        sub_l = np.clip(layering_labels[::step].astype(np.intp), 0, 2)
        panels = [
            ("Top-Down RGB", sub_rgb),
            ("FrameTrail 3-Layer (Semantic Mask)", layer_pal[sub_l]),
        ]
        if heuristic_layers is not None:
            sub_h = np.clip(heuristic_layers[::step].astype(np.intp), 0, 2)
            panels.append(("FrameTrail 3-Layer (Old Heuristic Footprints)", layer_pal[sub_h]))

        fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 6.2), facecolor="#101218")
        eye_top = center + np.array([-span * 0.15, -span * 0.20, span * 1.15])
        for ax, (title, col) in zip(axes, panels):
            img = _render_view(sub_pos, col, eye_top, center, np.array([0.0, 0.0, 1.0]), width=800, height=640, point_radius=1)
            ax.imshow(img)
            ax.set_title(title, color="white", fontsize=11)
            ax.axis("off")
        handles_l = [
            plt.Line2D([0], [0], marker="s", color="w", label="Layer 0: Ground/Road", markerfacecolor=layer_pal[0] / 255.0, markersize=10, linestyle="None"),
            plt.Line2D([0], [0], marker="s", color="w", label="Layer 1: Building/Roof/Solar", markerfacecolor=layer_pal[1] / 255.0, markersize=10, linestyle="None"),
            plt.Line2D([0], [0], marker="s", color="w", label="Layer 2: Canopy/Vegetation", markerfacecolor=layer_pal[2] / 255.0, markersize=10, linestyle="None"),
        ]
        fig.legend(handles=handles_l, loc="lower center", ncol=3, frameon=False, labelcolor="white", fontsize=10)
        plt.tight_layout(rect=[0, 0.08, 1, 1])
        cmp_path = out_dir / "render_3d_layers_compare.png"
        fig.savefig(cmp_path, dpi=140, facecolor=fig.get_facecolor())
        plt.close(fig)
        outputs["layers_compare"] = cmp_path

    # Phase 2: Cross-view 3D instance views & building-family separation
    if instance_ids is not None and np.any(instance_ids > 0):
        sub_inst = instance_ids[::step]
        max_iid = int(sub_inst.max())
        inst_pal = _instance_palette(max_iid, seed=77)
        inst_rgb = inst_pal[np.clip(sub_inst, 0, max_iid)]

        # Building-family colored map: children inherit parent building's color so split buildings pop clearly
        fam_ids = sub_inst.copy()
        if instances:
            rec_by_id = {int(r["instance_id"]): r for r in instances}
            root_lut = np.arange(max_iid + 1, dtype=np.int32)
            for iid, rec in rec_by_id.items():
                cur = iid
                while rec_by_id.get(cur, {}).get("parent_instance_id") is not None:
                    cur = int(rec_by_id[cur]["parent_instance_id"])
                if iid <= max_iid:
                    root_lut[iid] = cur
            fam_ids = root_lut[np.clip(sub_inst, 0, max_iid)]
        fam_rgb = inst_pal[np.clip(fam_ids, 0, max_iid)]

        b_only = np.isin(sub_lbl, [5, 6, 7]) & (sub_inst > 0)
        t_only = (sub_lbl == 8) & (sub_inst > 0)
        v_only = (sub_lbl == 10) & (sub_inst > 0)
        n_bldgs = sum(1 for r in (instances or []) if r["semantic_class_id"] == 5)
        n_roofs = sum(1 for r in (instances or []) if r["semantic_class_id"] == 6)
        n_solar = sum(1 for r in (instances or []) if r["semantic_class_id"] == 7)
        n_trees = sum(1 for r in (instances or []) if r["semantic_class_id"] == 8)
        n_veh = sum(1 for r in (instances or []) if r["semantic_class_id"] == 10)

        fig, axes = plt.subplots(2, 2, figsize=(16, 11), facecolor="#101218")
        inst_views = [
            (
                f"Whole Building Families ({n_bldgs} buildings)",
                sub_pos[b_only] if np.any(b_only) else sub_pos,
                fam_rgb[b_only] if np.any(b_only) else fam_rgb,
                center + np.array([0.0, -0.01, span * 1.20]),
                center,
                np.array([0.0, 1.0, 0.0]),
            ),
            (
                f"Oblique SW Building Families ({n_bldgs} bldg / {n_roofs} roof / {n_solar} solar)",
                sub_pos[b_only] if np.any(b_only) else sub_pos,
                fam_rgb[b_only] if np.any(b_only) else fam_rgb,
                center + np.array([-span * 0.65, -span * 0.65, span * 0.55]),
                center,
                np.array([0.0, 0.0, 1.0]),
            ),
            (
                f"All Instances (Fine: Roof/Solar/Wall/Tree/Vehicle)",
                sub_pos[sub_inst > 0],
                inst_rgb[sub_inst > 0],
                center + np.array([span * 0.45, -span * 0.45, span * 0.48]),
                center,
                np.array([0.0, 0.0, 1.0]),
            ),
            (
                f"Isolated Trees ({n_trees}) & Vehicles ({n_veh}) Instances",
                sub_pos[t_only | v_only] if np.any(t_only | v_only) else sub_pos,
                inst_rgb[t_only | v_only] if np.any(t_only | v_only) else inst_rgb,
                center + np.array([0.0, -0.01, span * 1.20]),
                center,
                np.array([0.0, 1.0, 0.0]),
            ),
        ]
        for ax, (title, p_v, c_v, eye, tgt, up) in zip(axes.flat, inst_views):
            img = _render_view(p_v, c_v, eye, tgt, up, width=900, height=600, point_radius=1)
            ax.imshow(img)
            ax.set_title(title, color="white", fontsize=11.5, pad=8)
            ax.axis("off")
        plt.tight_layout()
        inst_path = out_dir / "render_3d_instances.png"
        fig.savefig(inst_path, dpi=140, facecolor=fig.get_facecolor())
        plt.close(fig)
        outputs["instances"] = inst_path

        # Hierarchy isolation showcase: pick up to 3 buildings (prioritizing ones with solar/roof children)
        if instances:
            rec_by_id = {int(r["instance_id"]): r for r in instances}
            bldgs = [r for r in instances if r["semantic_class_id"] == 5]

            def bldg_rank(r: dict) -> tuple[int, int, float]:
                ch = [rec_by_id[c] for c in r.get("children_instance_ids", []) if c in rec_by_id]
                has_solar = any(
                    c["semantic_class_id"] == 7 or any(rec_by_id.get(gc, {}).get("semantic_class_id") == 7 for gc in c.get("children_instance_ids", []))
                    for c in ch
                )
                return (1 if has_solar else 0, len(ch), float(r.get("area_m2", 0.0)))

            bldgs_sorted = sorted(bldgs, key=bldg_rank, reverse=True)[:3]
            if bldgs_sorted:
                fig, axes = plt.subplots(len(bldgs_sorted), 3, figsize=(15, 4.8 * len(bldgs_sorted)), facecolor="#101218")
                if len(bldgs_sorted) == 1:
                    axes = axes[None, :]
                for row_idx, b_rec in enumerate(bldgs_sorted):
                    # Collect all descendant instance IDs for this building
                    desc_ids = {int(b_rec["instance_id"])}
                    queue = list(b_rec.get("children_instance_ids", []))
                    while queue:
                        cid_cur = int(queue.pop(0))
                        desc_ids.add(cid_cur)
                        if cid_cur in rec_by_id:
                            queue.extend(rec_by_id[cid_cur].get("children_instance_ids", []))
                    b_mask = np.isin(sub_inst, list(desc_ids))
                    if not np.any(b_mask):
                        continue
                    b_pts = sub_pos[b_mask]
                    b_ctr = np.array(b_rec["centroid"], dtype=np.float32)
                    b_size = float(max(b_rec["oriented_bbox"]["size"][0], b_rec["oriented_bbox"]["size"][1], 6.0))
                    eye_b = b_ctr + np.array([-b_size * 0.95, -b_size * 1.05, b_size * 0.95], dtype=np.float32)

                    n_roofs_c = sum(1 for d in desc_ids if rec_by_id.get(d, {}).get("semantic_class_id") == 6)
                    n_solar_c = sum(1 for d in desc_ids if rec_by_id.get(d, {}).get("semantic_class_id") == 7)
                    child_summary = f"{n_roofs_c} roofs, {n_solar_c} solar"
                    panels_b = [
                        (f"{b_rec['object_id']} RGB ({b_rec['area_m2']}m2, {b_rec['effective_views']} views)", sub_rgb[b_mask]),
                        (f"Semantic Parts (Wall/Roof/Solar)", sem_rgb[b_mask]),
                        (f"Hierarchy ({child_summary})", inst_rgb[b_mask]),
                    ]
                    for col_idx, (ptitle, pcol) in enumerate(panels_b):
                        img_b = _render_view(b_pts, pcol, eye_b, b_ctr, np.array([0.0, 0.0, 1.0]), width=640, height=440, point_radius=2)
                        axes[row_idx, col_idx].imshow(img_b)
                        axes[row_idx, col_idx].set_title(ptitle, color="white", fontsize=10)
                        axes[row_idx, col_idx].axis("off")

                plt.tight_layout()
                hier_path = out_dir / "render_3d_hierarchy.png"
                fig.savefig(hier_path, dpi=140, facecolor=fig.get_facecolor())
                plt.close(fig)
                outputs["hierarchy"] = hier_path

    # Quality / failure diagnostic view (unknown + anomaly + low confidence)
    if confidence is not None:
        sub_conf = confidence[::step]
        diag_rgb = np.full((len(sub_pos), 3), [42, 44, 52], dtype=np.uint8)
        # Green = confident (>=0.65), Yellow = medium (0.38..0.65), Orange = unknown (0), Red = anomaly (12)
        diag_rgb[sub_conf >= 0.65] = np.array([50, 185, 95], dtype=np.uint8)
        diag_rgb[(sub_conf > 0.0) & (sub_conf < 0.65)] = np.array([245, 200, 45], dtype=np.uint8)
        diag_rgb[sub_lbl == 0] = np.array([235, 115, 35], dtype=np.uint8)
        diag_rgb[sub_lbl == 12] = np.array([235, 35, 45], dtype=np.uint8)

        low_mask = (sub_lbl == 0) | (sub_lbl == 12) | (sub_conf < 0.55)
        fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), facecolor="#101218")
        eye_top = center + np.array([0.0, -0.01, span * 1.25])
        img_d1 = _render_view(sub_pos, diag_rgb, eye_top, center, np.array([0.0, 1.0, 0.0]), width=800, height=600, point_radius=1)
        axes[0].imshow(img_d1)
        axes[0].set_title("Confidence & Unknown/Anomaly Map (Green=High, Yellow=Mid, Orange=Unknown, Red=Anomaly)", color="white", fontsize=10)
        axes[0].axis("off")

        if np.any(low_mask):
            img_d2 = _render_view(sub_pos[low_mask], diag_rgb[low_mask], eye_top, center, np.array([0.0, 1.0, 0.0]), width=800, height=600, point_radius=1)
            axes[1].imshow(img_d2)
            axes[1].set_title("Isolated Unknown / Low-Conf / Anomaly Regions", color="white", fontsize=10)
        else:
            axes[1].set_facecolor("#101218")
            axes[1].set_title("No low-confidence regions", color="#888888", fontsize=10)
        axes[1].axis("off")
        plt.tight_layout()
        fail_path = out_dir / "render_3d_quality_failures.png"
        fig.savefig(fail_path, dpi=140, facecolor=fig.get_facecolor())
        plt.close(fig)
        outputs["quality_failures"] = fail_path

    return outputs


def render_phase3_export_qa(
    manifest_path: Path,
    out_dir: Path,
    *,
    orig_pos: np.ndarray | None = None,
    orig_rgb: np.ndarray | None = None,
) -> dict[str, Path]:
    """Render visual QA comparisons directly from exported Phase 3 files (PLY, GLB, 3DGS, 3D Tiles)."""
    import json
    from plyfile import PlyData
    from .verify_exports import (
        verify_glb_independent,
        verify_ply_independent,
        verify_tileset_independent,
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = manifest_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    pal = np.asarray(palette_array(), dtype=np.uint8)
    outputs: dict[str, Path] = {}

    # 1) Extracted single assets showcase (Building, Roof, Solar, Tree, Road)
    asset_panels: list[tuple[str, np.ndarray, np.ndarray]] = []
    # Pick representative instances from manifest
    instances = manifest.get("instances", [])
    by_cid: dict[int, list[dict]] = {}
    for r in instances:
        if r.get("exports"):
            by_cid.setdefault(int(r["semantic_class_id"]), []).append(r)

    for cid, label_name in ((5, "Building Asset"), (6, "Roof Asset"), (7, "Solar Array Asset"), (8, "Tree Asset")):
        cands = sorted(by_cid.get(cid, []), key=lambda x: float(x.get("area_m2", 0.0)), reverse=True)
        if not cands:
            continue
        rec = cands[0]
        exp = rec["exports"]
        if "points_ply" in exp:
            rp = verify_ply_independent(base / exp["points_ply"])
            p_raw = PlyData.read(base / exp["points_ply"])["vertex"].data
            if {"red", "green", "blue"}.issubset(p_raw.dtype.names or ()):
                col = np.column_stack([p_raw["red"], p_raw["green"], p_raw["blue"]]).astype(np.uint8)
            else:
                col = pal[np.clip(rp["class"], 0, NUM_CLASSES - 1)]
            asset_panels.append((f"{label_name}: {rec['object_id']} (PLY {rp['count']:,} pts)", rp["xyz"], col))
        if "mesh_glb" in exp:
            rg = verify_glb_independent(base / exp["mesh_glb"], require_semantic=True)
            fids = rg["feature_ids"]
            rows = rg["rows"]
            c_lut = np.array([pal[min(r["class_id"], NUM_CLASSES - 1)] for r in rows], dtype=np.uint8)
            asset_panels.append((f"{label_name}: {rec['object_id']} (GLB _FEATURE_ID_0)", rg["enu_vertices"], c_lut[fids]))
        if "gaussian_ply" in exp:
            gv = PlyData.read(base / exp["gaussian_ply"])["vertex"].data
            g_pos = np.column_stack([gv["x"], gv["y"], gv["z"]]).astype(np.float32)
            dc = np.column_stack([gv["f_dc_0"], gv["f_dc_1"], gv["f_dc_2"]]).astype(np.float32)
            g_col = np.clip((0.5 + 0.28209479 * dc) * 255.0, 0, 255).astype(np.uint8)
            asset_panels.append((f"{label_name}: {rec['object_id']} (3DGS {len(gv):,} splats)", g_pos, g_col))

    # Also include road_paved class export if present
    road_exp = (manifest.get("class_exports") or {}).get("road_paved")
    if road_exp and "points_ply" in road_exp:
        rp = verify_ply_independent(base / road_exp["points_ply"])
        asset_panels.append((f"Road Class PLY ({rp['count']:,} pts)", rp["xyz"], pal[np.clip(rp["class"], 0, NUM_CLASSES - 1)]))

    if asset_panels:
        cols = 3
        rows_n = int(np.ceil(len(asset_panels) / cols))
        fig, axes = plt.subplots(rows_n, cols, figsize=(16, 4.8 * rows_n), facecolor="#101218")
        axes_flat = np.atleast_1d(axes).ravel()
        for ax, (title, p_v, c_v) in zip(axes_flat, asset_panels):
            ctr = np.median(p_v, axis=0)
            sp = max(float(np.max(np.ptp(p_v, axis=0))), 3.0)
            eye = ctr + np.array([-sp * 0.95, -sp * 1.05, sp * 0.95], dtype=np.float32)
            img = _render_view(p_v, c_v, eye, ctr, np.array([0.0, 0.0, 1.0]), width=640, height=440, point_radius=2)
            ax.imshow(img)
            ax.set_title(title, color="white", fontsize=10)
            ax.axis("off")
        for ax in axes_flat[len(asset_panels):]:
            ax.set_facecolor("#101218")
            ax.axis("off")
        plt.tight_layout()
        p_assets = out_dir / "render_phase3_extracted_assets.png"
        fig.savefig(p_assets, dpi=140, facecolor=fig.get_facecolor())
        plt.close(fig)
        outputs["extracted_assets"] = p_assets

    # 2) Reassembled class/instance exports vs Original Scene comparison (zero-offset check)
    reasm_pts: list[np.ndarray] = []
    reasm_cols: list[np.ndarray] = []
    for _ckey, exp in (manifest.get("class_exports") or {}).items():
        if "points_ply" in exp:
            rp = verify_ply_independent(base / exp["points_ply"])
            step = max(1, len(rp["xyz"]) // 400_000)
            reasm_pts.append(rp["xyz"][::step])
            reasm_cols.append(pal[np.clip(rp["class"][::step], 0, NUM_CLASSES - 1)])

    if reasm_pts and orig_pos is not None:
        r_pos = np.vstack(reasm_pts)
        r_col = np.vstack(reasm_cols)
        step_o = max(1, len(orig_pos) // 1_500_000)
        o_pos = orig_pos[::step_o].astype(np.float32)
        if orig_rgb is not None:
            o_col = np.clip(orig_rgb[::step_o] * (255.0 if orig_rgb.max() <= 1.5 else 1.0), 0, 255).astype(np.uint8)
        else:
            o_col = np.full((len(o_pos), 3), 200, dtype=np.uint8)

        ctr = np.median(o_pos, axis=0)
        sp = float(np.max(np.ptp(np.percentile(o_pos, [2, 98], axis=0), axis=0)[:2]))
        eye_top = ctr + np.array([0.0, -0.01, sp * 1.25], dtype=np.float32)
        eye_obl = ctr + np.array([-sp * 0.65, -sp * 0.65, sp * 0.55], dtype=np.float32)

        fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), facecolor="#101218")
        panels = [
            ("Original Scene (Top-Down)", o_pos, o_col, eye_top, np.array([0.0, 1.0, 0.0])),
            ("Reassembled Exported Assets (Top-Down)", r_pos, r_col, eye_top, np.array([0.0, 1.0, 0.0])),
            ("Original Scene (Oblique SW)", o_pos, o_col, eye_obl, np.array([0.0, 0.0, 1.0])),
            ("Reassembled Exported Assets (Oblique SW)", r_pos, r_col, eye_obl, np.array([0.0, 0.0, 1.0])),
        ]
        for ax, (title, p_v, c_v, eye, up) in zip(axes.flat, panels):
            img = _render_view(p_v, c_v, eye, ctr, up, width=820, height=560, point_radius=1)
            ax.imshow(img)
            ax.set_title(title, color="white", fontsize=11)
            ax.axis("off")
        plt.tight_layout()
        p_reasm = out_dir / "render_phase3_reassembly_compare.png"
        fig.savefig(p_reasm, dpi=140, facecolor=fig.get_facecolor())
        plt.close(fig)
        outputs["reassembly_compare"] = p_reasm

    # 3) 3D Tiles 1.1 _FEATURE_ID_0 + EXT_structural_metadata Cesium-style coloring verification
    tm = (manifest.get("bindings") or {}).get("tileset_mesh_3d")
    if tm and (base / tm["tileset_json"]).is_file():
        ts_doc = json.loads((base / tm["tileset_json"]).read_text(encoding="utf-8"))
        ts_base = (base / tm["tileset_json"]).parent
        tile_pts: list[np.ndarray] = []
        tile_cls_col: list[np.ndarray] = []
        tile_inst_col: list[np.ndarray] = []
        inst_pal = _instance_palette(max([int(r["instance_id"]) for r in instances] + [10]), seed=99)

        def collect_tiles(node: dict) -> None:
            if "content" in node:
                res = verify_glb_independent(ts_base / node["content"]["uri"], require_semantic=True)
                rows = res["rows"]
                fids = res["feature_ids"]
                c_lut = np.array([pal[min(r["class_id"], NUM_CLASSES - 1)] for r in rows], dtype=np.uint8)
                i_lut = np.array([inst_pal[min(max(r["instance_id"], 0), len(inst_pal) - 1)] for r in rows], dtype=np.uint8)
                tile_pts.append(res["enu_vertices"])
                tile_cls_col.append(c_lut[fids])
                tile_inst_col.append(i_lut[fids])
            for ch in node.get("children", []):
                collect_tiles(ch)

        collect_tiles(ts_doc["root"])
        if tile_pts:
            tp = np.vstack(tile_pts)
            tc = np.vstack(tile_cls_col)
            ti = np.vstack(tile_inst_col)
            ctr = np.median(tp, axis=0)
            sp = float(np.max(np.ptp(np.percentile(tp, [2, 98], axis=0), axis=0)[:2]))
            eye_obl = ctr + np.array([-sp * 0.65, -sp * 0.65, sp * 0.58], dtype=np.float32)
            fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), facecolor="#101218")
            for ax, title, col in (
                (axes[0], "3D Tiles 1.1 GLB EXT_structural_metadata: class_id Style", tc),
                (axes[1], "3D Tiles 1.1 GLB _FEATURE_ID_0: instance_id Picking", ti),
            ):
                img = _render_view(tp, col, eye_obl, ctr, np.array([0.0, 0.0, 1.0]), width=860, height=600, point_radius=1)
                ax.imshow(img)
                ax.set_title(title, color="white", fontsize=11)
                ax.axis("off")
            plt.tight_layout()
            p_tiles = out_dir / "render_phase3_3dtiles_metadata.png"
            fig.savefig(p_tiles, dpi=140, facecolor=fig.get_facecolor())
            plt.close(fig)
            outputs["tiles_metadata"] = p_tiles

    return outputs
