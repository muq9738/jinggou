"""2D semantic segmentation backends with haze/contrast quality weighting for aerial imagery."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import torch
from PIL import Image


def default_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def compute_haze_and_contrast_weight(img_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (haze_mask bool HxW, contrast_weight float32 HxW in [0.08, 1.0]).

    Only bright, low-saturation (achromatic) low-contrast regions are downweighted or
    masked as fog/white-out; smooth dark/colored surfaces (flat roofs, tiles, asphalt)
    retain full weight.
    """
    h, w = img_rgb.shape[:2]
    sw = 512
    sh = max(64, int(round(h * sw / max(w, 1))))
    small_rgb = cv2.resize(img_rgb, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    gray_small = cv2.cvtColor(small_rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    loc_mean = cv2.GaussianBlur(gray_small, (31, 31), 0)
    loc_sq = cv2.GaussianBlur(gray_small * gray_small, (31, 31), 0)
    loc_std = np.sqrt(np.maximum(loc_sq - loc_mean * loc_mean, 0.0))

    chroma_raw = small_rgb.max(axis=2) - small_rgb.min(axis=2)
    loc_chroma = cv2.GaussianBlur(chroma_raw, (21, 21), 0)

    haze_prob = (
        np.clip((loc_mean - 122.0) / 42.0, 0.0, 1.0)
        * np.clip(1.0 - loc_chroma / 28.0, 0.0, 1.0)
    )
    std_w = np.clip((loc_std - 10.0) / 22.0, 0.08, 1.0)
    weight_small = (1.0 - haze_prob * (1.0 - std_w)).astype(np.float32)

    haze_small = (loc_mean > 158.0) & (loc_std < 13.5) & (loc_chroma < 20.0)
    weight_small[haze_small] = 0.0

    haze_mask = cv2.resize(haze_small.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    contrast_w = cv2.resize(weight_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return haze_mask, contrast_w


def _ade20k_lookup(id2label: dict[int, str]) -> np.ndarray:
    tbl = np.zeros(max(id2label.keys()) + 1, dtype=np.uint8)
    for k, v in id2label.items():
        s = v.lower().strip()
        if s in ("building", "house", "skyscraper", "hovel", "booth", "awning", "tower"):
            tbl[k] = 5
        elif s in ("roof",):
            tbl[k] = 6
        elif s in ("wall", "fence", "railing"):
            tbl[k] = 3
        elif s in ("road", "path", "sidewalk", "runway", "dirt track"):
            tbl[k] = 2
        elif s in ("earth", "ground", "field", "sand", "land", "rock", "mountain", "hill", "floor"):
            tbl[k] = 1
        elif s in ("water", "river", "lake", "sea"):
            tbl[k] = 4
        elif s in ("tree", "palm"):
            tbl[k] = 8
        elif s in ("grass", "plant", "flower"):
            tbl[k] = 9
        elif s in ("car", "truck", "bus", "van", "minibike", "bicycle"):
            tbl[k] = 10
        elif s in ("person",):
            tbl[k] = 11
    return tbl


@dataclass
class Segment2DResult:
    class_map: np.ndarray               # (H, W) uint8
    conf_map: np.ndarray                # (H, W) float32 in [0, 1]
    inst_map: np.ndarray | None = None          # (H, W) uint16 fine-grained 2D instance ID
    inst_classes: np.ndarray | None = None      # (K+1,) uint8 semantic class per inst ID
    inst_scores: np.ndarray | None = None       # (K+1,) float32 confidence per inst ID
    bldg_inst_map: np.ndarray | None = None     # (H, W) uint16 whole-building 2D instance ID
    bldg_inst_scores: np.ndarray | None = None  # (M+1,) float32 confidence per whole-building ID


def _nms_boxes_by_class(
    boxes: list[list[float]],
    cids: list[int],
    scores: list[float],
    iou_thresh: float = 0.65,
) -> list[int]:
    """Per-class greedy NMS returning kept indices."""
    if not boxes:
        return []
    b_arr = np.asarray(boxes, dtype=np.float32)
    s_arr = np.asarray(scores, dtype=np.float32)
    c_arr = np.asarray(cids, dtype=np.int32)
    areas = np.maximum(0.0, b_arr[:, 2] - b_arr[:, 0]) * np.maximum(0.0, b_arr[:, 3] - b_arr[:, 1])
    kept: list[int] = []
    for cid in np.unique(c_arr):
        idx = np.flatnonzero(c_arr == cid)
        order = idx[np.argsort(-s_arr[idx])]
        while len(order) > 0:
            cur = int(order[0])
            kept.append(cur)
            if len(order) == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(b_arr[cur, 0], b_arr[rest, 0])
            yy1 = np.maximum(b_arr[cur, 1], b_arr[rest, 1])
            xx2 = np.minimum(b_arr[cur, 2], b_arr[rest, 2])
            yy2 = np.minimum(b_arr[cur, 3], b_arr[rest, 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            union = areas[cur] + areas[rest] - inter
            iou = np.divide(inter, np.maximum(union, 1e-6))
            order = rest[iou <= iou_thresh]
    return kept


class Segmenter2D(Protocol):
    model_names: list[str]
    device: str

    def predict(self, img_rgb: np.ndarray) -> Segment2DResult:
        ...


class HybridGroundedSAM2M2FSegmenter:
    """Open-vocab GroundingDINO-base + SAM2.1-small + dense Mask2Former-Swin-Base-ADE20K."""

    def __init__(
        self,
        device: str | None = None,
        gdino_id: str = "IDEA-Research/grounding-dino-base",
        sam_id: str = "facebook/sam2.1-hiera-small",
        m2f_id: str = "facebook/mask2former-swin-base-ade-semantic",
        downscale_max_dim: int = 2048,
    ) -> None:
        from transformers import (
            AutoImageProcessor,
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
            Mask2FormerForUniversalSegmentation,
            Sam2Model,
            Sam2Processor,
        )

        self.device = device or default_device()
        self.downscale_max_dim = downscale_max_dim
        self.model_names = [gdino_id, sam_id, m2f_id]

        self.gd_proc = AutoProcessor.from_pretrained(gdino_id)
        self.gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(gdino_id).to(self.device).eval()
        self.sam_proc = Sam2Processor.from_pretrained(sam_id)
        self.sam_model = Sam2Model.from_pretrained(sam_id).to(self.device).eval()
        self.m2f_proc = AutoImageProcessor.from_pretrained(m2f_id)
        self.m2f_model = Mask2FormerForUniversalSegmentation.from_pretrained(m2f_id).to(self.device).eval()
        self.ade_tbl = _ade20k_lookup(self.m2f_model.config.id2label)

        # Focused prompt groups avoid cross-category attention dilution
        self.prompt_groups = [
            (["solar panel", "photovoltaic panel"], {"solar": 7, "photovoltaic": 7}, 0.24, 0.18),
            (["roof", "pitched roof", "flat roof"], {"roof": 6}, 0.24, 0.38),
            (["building", "house"], {"building": 5, "house": 5}, 0.25, 0.45),
            (["tree"], {"tree": 8}, 0.26, 0.25),
            (
                ["car", "truck", "person", "stone wall", "courtyard wall"],
                {"car": 10, "truck": 10, "person": 11, "wall": 3},
                0.24,
                0.12,
            ),
        ]

    def predict(self, img_rgb: np.ndarray) -> Segment2DResult:
        h0, w0 = img_rgb.shape[:2]
        scale = min(1.0, self.downscale_max_dim / float(max(h0, w0)))
        if scale < 1.0:
            wi, hi = int(round(w0 * scale)), int(round(h0 * scale))
            work_arr = cv2.resize(img_rgb, (wi, hi), interpolation=cv2.INTER_AREA)
        else:
            wi, hi = w0, h0
            work_arr = img_rgb
        pil_img = Image.fromarray(work_arr)
        img_area = float(wi * hi)

        # 1) Dense semantic backbone (Mask2Former ADE20K)
        m_in = self.m2f_proc(images=pil_img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            m_out = self.m2f_model(**m_in)
        seg = self.m2f_proc.post_process_semantic_segmentation(m_out, target_sizes=[(hi, wi)])[0].cpu().numpy()
        cls_map = self.ade_tbl[seg].copy()
        conf_map = np.where(cls_map > 0, np.float32(0.62), np.float32(0.0))

        # 2) Open-vocab detection + per-class NMS + SAM2 instance mask extraction
        raw_boxes: list[list[float]] = []
        raw_cids: list[int] = []
        raw_scores: list[float] = []
        for words, kw_map, thresh, max_area in self.prompt_groups:
            text = ". ".join(words) + "."
            inp = self.gd_proc(images=pil_img, text=text, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self.gd_model(**inp)
            res = self.gd_proc.post_process_grounded_object_detection(
                out, inp.input_ids, threshold=thresh, text_threshold=thresh, target_sizes=[(hi, wi)]
            )[0]
            boxes = res["boxes"].cpu().numpy()
            scores = res["scores"].cpu().numpy()
            labels = res["labels"]
            for box, sc, lbl in zip(boxes, scores, labels):
                bw = max(0.0, float(box[2] - box[0]))
                bh = max(0.0, float(box[3] - box[1]))
                frac = (bw * bh) / img_area
                if frac < 0.00010 or frac > max_area:
                    continue
                low = lbl.lower()
                cid = 0
                for key, val in kw_map.items():
                    if key in low:
                        cid = val
                        break
                if cid == 0:
                    continue
                raw_boxes.append([float(x) for x in box])
                raw_cids.append(cid)
                raw_scores.append(float(sc))

        kept = _nms_boxes_by_class(raw_boxes, raw_cids, raw_scores, iou_thresh=0.65)
        all_boxes = [raw_boxes[i] for i in kept]
        all_cids = [raw_cids[i] for i in kept]
        all_scores = [raw_scores[i] for i in kept]

        inst_map = np.zeros((hi, wi), dtype=np.uint16)
        bldg_inst_map = np.zeros((hi, wi), dtype=np.uint16)
        inst_classes_list: list[int] = [0]
        inst_scores_list: list[float] = [0.0]
        bldg_scores_list: list[float] = [0.0]

        if all_boxes:
            masks_all: list[np.ndarray] = []
            for start in range(0, len(all_boxes), 24):
                chunk = all_boxes[start : start + 24]
                sam_in = self.sam_proc(images=pil_img, input_boxes=[chunk], return_tensors="pt").to(self.device)
                with torch.no_grad():
                    sam_out = self.sam_model(**sam_in, multimask_output=False)
                ms = self.sam_proc.post_process_masks(sam_out.pred_masks.cpu(), sam_in["original_sizes"])[0]
                for k in range(len(chunk)):
                    masks_all.append(ms[k, 0].numpy() > 0)

            # Layer priority: building (whole envelope) < courtyard_wall < tree < roof < solar < vehicle < person
            prio = {5: 1, 3: 2, 8: 3, 6: 4, 7: 5, 10: 6, 11: 7}
            order = sorted(range(len(all_boxes)), key=lambda i: (prio.get(all_cids[i], 0), all_scores[i]))
            roof_masks_for_bldg_fallback: list[tuple[np.ndarray, float]] = []

            for idx in order:
                cid = all_cids[idx]
                sc = all_scores[idx]
                m = masks_all[idx]
                if not np.any(m):
                    continue
                det_conf = np.float32(np.clip(0.55 + 0.65 * sc, 0.55, 0.98))

                if cid == 5:
                    # Preserve whole-building mask (walls + roof) for cross-view building grouping
                    b_id = len(bldg_scores_list)
                    if b_id < 65535:
                        bldg_inst_map[m] = b_id
                        bldg_scores_list.append(float(sc))
                    # Do not let generic building box masks overwrite dense clear tree/grass predictions
                    m_sem = m & (~np.isin(cls_map, [8, 9]))
                elif cid == 8:
                    # Restrict tree box masks to vegetation/ground/unknown pixels so roofs aren't overwritten
                    m_sem = m & np.isin(cls_map, [0, 1, 8, 9])
                else:
                    m_sem = m

                if not np.any(m_sem):
                    continue

                cls_map[m_sem] = cid
                conf_map[m_sem] = np.maximum(conf_map[m_sem], det_conf)
                i_id = len(inst_classes_list)
                if i_id < 65535:
                    inst_map[m_sem] = i_id
                    inst_classes_list.append(cid)
                    inst_scores_list.append(float(sc))

                if cid == 6:
                    roof_masks_for_bldg_fallback.append((m_sem, sc))

            # Ensure nadir-only roofs without explicit building detections still anchor a building envelope
            for rm, rsc in roof_masks_for_bldg_fallback:
                area_r = int(np.count_nonzero(rm))
                if area_r < 32:
                    continue
                cov = float(np.count_nonzero(bldg_inst_map[rm] > 0)) / float(area_r)
                if cov < 0.25 and len(bldg_scores_list) < 65535:
                    b_id = len(bldg_scores_list)
                    bldg_inst_map[rm] = b_id
                    bldg_scores_list.append(float(rsc) * 0.85)

        # Fallback 2D tree instances from Mask2Former canopy regions not covered by GDINO tree boxes
        uncovered_trees = ((cls_map == 8) & (inst_map == 0)).astype(np.uint8)
        if np.count_nonzero(uncovered_trees) > 64:
            n_cc, cc_map, stats, _ = cv2.connectedComponentsWithStats(uncovered_trees, connectivity=8)
            min_tree_px = max(48, int(0.0003 * img_area))
            for k in range(1, n_cc):
                if stats[k, cv2.CC_STAT_AREA] < min_tree_px:
                    continue
                if len(inst_classes_list) >= 65535:
                    break
                i_id = len(inst_classes_list)
                inst_map[cc_map == k] = i_id
                inst_classes_list.append(8)
                inst_scores_list.append(0.55)

        if scale < 1.0:
            cls_map = cv2.resize(cls_map, (w0, h0), interpolation=cv2.INTER_NEAREST)
            conf_map = cv2.resize(conf_map, (w0, h0), interpolation=cv2.INTER_LINEAR)
            inst_map = cv2.resize(inst_map, (w0, h0), interpolation=cv2.INTER_NEAREST)
            bldg_inst_map = cv2.resize(bldg_inst_map, (w0, h0), interpolation=cv2.INTER_NEAREST)

        haze_mask, contrast_w = compute_haze_and_contrast_weight(img_rgb)
        cls_map[haze_mask] = 0
        inst_map[haze_mask] = 0
        bldg_inst_map[haze_mask] = 0
        conf_map = (conf_map * contrast_w).astype(np.float32)
        return Segment2DResult(
            class_map=cls_map,
            conf_map=conf_map,
            inst_map=inst_map,
            inst_classes=np.asarray(inst_classes_list, dtype=np.uint8),
            inst_scores=np.asarray(inst_scores_list, dtype=np.float32),
            bldg_inst_map=bldg_inst_map,
            bldg_inst_scores=np.asarray(bldg_scores_list, dtype=np.float32),
        )


class Mask2FormerSegmenter:
    """Fast dense Mask2Former-Swin-Base-ADE20K fallback."""

    def __init__(self, device: str | None = None, m2f_id: str = "facebook/mask2former-swin-base-ade-semantic") -> None:
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

        self.device = device or default_device()
        self.model_names = [m2f_id]
        self.proc = AutoImageProcessor.from_pretrained(m2f_id)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(m2f_id).to(self.device).eval()
        self.ade_tbl = _ade20k_lookup(self.model.config.id2label)

    def predict(self, img_rgb: np.ndarray) -> Segment2DResult:
        h0, w0 = img_rgb.shape[:2]
        inp = self.proc(images=Image.fromarray(img_rgb), return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model(**inp)
        seg = self.proc.post_process_semantic_segmentation(out, target_sizes=[(h0, w0)])[0].cpu().numpy()
        cls_map = self.ade_tbl[seg].copy()
        haze_mask, contrast_w = compute_haze_and_contrast_weight(img_rgb)
        cls_map[haze_mask] = 0
        conf_map = np.where(cls_map > 0, np.float32(0.68), np.float32(0.0)) * contrast_w
        # Build connected-component 2D instances per instance-bearing class
        inst_map = np.zeros((h0, w0), dtype=np.uint16)
        bldg_inst_map = np.zeros((h0, w0), dtype=np.uint16)
        inst_classes = [0]
        inst_scores = [0.0]
        bldg_scores = [0.0]
        min_px = max(48, int(0.0002 * h0 * w0))
        for cid in (5, 6, 7, 8, 10, 3):
            n_cc, cc_map, stats, _ = cv2.connectedComponentsWithStats((cls_map == cid).astype(np.uint8), 8)
            for k in range(1, n_cc):
                if stats[k, cv2.CC_STAT_AREA] < min_px or len(inst_classes) >= 65535:
                    continue
                i_id = len(inst_classes)
                inst_map[cc_map == k] = i_id
                inst_classes.append(cid)
                inst_scores.append(0.68)
                if cid == 5 and len(bldg_scores) < 65535:
                    b_id = len(bldg_scores)
                    bldg_inst_map[cc_map == k] = b_id
                    bldg_scores.append(0.68)
        return Segment2DResult(
            class_map=cls_map,
            conf_map=conf_map.astype(np.float32),
            inst_map=inst_map,
            inst_classes=np.asarray(inst_classes, dtype=np.uint8),
            inst_scores=np.asarray(inst_scores, dtype=np.float32),
            bldg_inst_map=bldg_inst_map,
            bldg_inst_scores=np.asarray(bldg_scores, dtype=np.float32),
        )


def create_segmenter(backend: str = "hybrid", device: str | None = None) -> Segmenter2D:
    if backend == "hybrid":
        return HybridGroundedSAM2M2FSegmenter(device=device)
    if backend == "mask2former":
        return Mask2FormerSegmenter(device=device)
    raise ValueError(f"Unsupported 2D segmentation backend: {backend}")


def _cache_has_instances(npz_path: Path) -> bool:
    try:
        with np.load(npz_path) as d:
            return "inst_map" in d and "bldg_inst_map" in d
    except Exception:
        return False


def infer_or_load_2d_cache(
    cameras,
    *,
    backend: str = "hybrid",
    device: str | None = None,
    cache_dir: Path | None = None,
    overwrite: bool = False,
    require_instances: bool = True,
) -> tuple[list[Path], dict]:
    """Run 2D inference for all cameras (or load cached .npz maps) and return paths & stats."""
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    segmenter: Segmenter2D | None = None
    paths: list[Path] = []
    per_cam_times: list[float] = []
    model_names: list[str] = []
    used_device = device or default_device()

    t_all = time.perf_counter()
    for cam in cameras:
        stem = Path(cam.name).stem
        out_p = (cache_dir / f"{cam.index:04d}_{stem}.npz") if cache_dir is not None else None
        cache_ok = out_p is not None and out_p.is_file() and not overwrite
        if cache_ok and require_instances and not _cache_has_instances(out_p):
            cache_ok = False
        if cache_ok:
            paths.append(out_p)
            continue
        if segmenter is None:
            segmenter = create_segmenter(backend=backend, device=device)
            model_names = segmenter.model_names
            used_device = segmenter.device
        with Image.open(cam.image_path) as im:
            img_rgb = np.asarray(im.convert("RGB"))
        t0 = time.perf_counter()
        res = segmenter.predict(img_rgb)
        per_cam_times.append(time.perf_counter() - t0)
        if out_p is not None:
            conf_q = np.rint(np.clip(res.conf_map, 0.0, 1.0) * 255.0).astype(np.uint8)
            payload: dict[str, np.ndarray] = {"class_map": res.class_map, "conf_q": conf_q}
            if res.inst_map is not None:
                payload["inst_map"] = res.inst_map.astype(np.uint16, copy=False)
            if res.inst_classes is not None:
                payload["inst_classes"] = res.inst_classes.astype(np.uint8, copy=False)
            if res.inst_scores is not None:
                payload["inst_scores"] = res.inst_scores.astype(np.float32, copy=False)
            if res.bldg_inst_map is not None:
                payload["bldg_inst_map"] = res.bldg_inst_map.astype(np.uint16, copy=False)
            if res.bldg_inst_scores is not None:
                payload["bldg_inst_scores"] = res.bldg_inst_scores.astype(np.float32, copy=False)
            np.savez_compressed(out_p, **payload)
            paths.append(out_p)

    if cache_dir is not None:
        meta_p = cache_dir / "cache_meta.json"
        if not model_names and meta_p.is_file():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            model_names = meta.get("models", [])
            used_device = meta.get("device", used_device)
        elif model_names:
            meta_p.write_text(
                json.dumps({"backend": backend, "models": model_names, "device": used_device}, indent=2),
                encoding="utf-8",
            )

    return paths, {
        "models": model_names,
        "backend": used_device,
        "segmenter": backend,
        "inferred_views": len(per_cam_times),
        "total_views": len(cameras),
        "avg_view_seconds": round(float(np.mean(per_cam_times)), 3) if per_cam_times else 0.0,
        "inference_seconds": round(time.perf_counter() - t_all, 2),
    }
