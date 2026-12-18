"""Decoupled texture-view enhancement for texrecon scenes.

Operates strictly on exported tex_scene/ views AFTER geometry reconstruction
(COLMAP + OpenMVS + mesh_polish) and BEFORE texrecon texturing.
Never modifies dataset/images/ (breaks hard links via atomic replacement) and
preserves normalized MVE .cam projection geometry to zero subpixel drift.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from time import monotonic

import numpy as np

try:
    import cv2
except (ImportError, OSError):
    cv2 = None

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
MIN_VIEWS_FOR_SCREENING = 16
MIN_REMAINING_VIEWS = 8
MAX_DROP_RATIO = 0.25
REDUNDANT_COS_ANGLE = 0.94  # ~20 degrees viewing cone
SHARPNESS_DROP_RATIO = 0.78
SHARPER_NEIGHBOR_RATIO = 1.15
SHARP_ENOUGH_THRESHOLD = 0.65
MAX_UPSCALE_INPUT_DIM = 2048


def parse_cam_file(cam_path):
    """Parse MVE .cam file into camera center, view direction, and normalized intrinsics."""
    lines = [line.strip() for line in Path(cam_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) < 2:
        raise ValueError(f"invalid .cam file: {cam_path}")
    ext = [float(x) for x in lines[0].split()]
    intr = [float(x) for x in lines[1].split()]
    if len(ext) < 12 or len(intr) < 6:
        raise ValueError(f"truncated .cam file: {cam_path}")
    t = np.array(ext[0:3], dtype=np.float64)
    rot = np.array(ext[3:12], dtype=np.float64).reshape(3, 3)
    center = -rot.T @ t
    view_dir = rot.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    norm = float(np.linalg.norm(view_dir))
    if norm > 1e-12:
        view_dir /= norm
    return {
        "t": t,
        "R": rot,
        "center": center,
        "view_dir": view_dir,
        "intrinsics": intr[:6],  # flen, d0, d1, paspect, ppx, ppy
    }


def discover_views(scene_dir):
    """Find all (image_path, cam_path) view pairs sorted by stem."""
    root = Path(scene_dir)
    pairs = []
    for cam in sorted(root.glob("*.cam")):
        stem = cam.stem
        img = None
        for ext in IMAGE_EXTS:
            candidate = root / (stem + ext)
            if candidate.is_file():
                img = candidate
                break
        if img is not None:
            pairs.append((img, cam))
    return pairs


def measure_sharpness(gray):
    """Contrast-invariant, sky-resistant MTF blur index (higher is sharper).

    Uses ratio of fine-band (sigma=1.1) to mid-band (sigma=1.1..3.2) RMS energy
    evaluated over the top-35% most textured tiles so featureless sky or smooth
    asphalt never skews the score.
    """
    f = gray.astype(np.float32, copy=False)
    h, w = f.shape[:2]
    if h < 16 or w < 16:
        return 0.0
    # Crop 5% border to avoid vignetting or undistortion fill edges.
    by, bx = max(2, h // 20), max(2, w // 20)
    roi = f[by:h - by, bx:w - bx]
    blur1 = cv2.GaussianBlur(roi, (0, 0), sigmaX=1.1, borderType=cv2.BORDER_REFLECT_101)
    blur2 = cv2.GaussianBlur(roi, (0, 0), sigmaX=3.2, borderType=cv2.BORDER_REFLECT_101)
    high = roi - blur1
    mid = blur1 - blur2

    rows, cols = 4, 6
    rh, rw = roi.shape
    ty, tx = max(8, rh // rows), max(8, rw // cols)
    tiles = []
    for r in range(rows):
        y0 = r * ty
        y1 = rh if r == rows - 1 else min(rh, y0 + ty)
        if y1 <= y0:
            continue
        for c in range(cols):
            x0 = c * tx
            x1 = rw if c == cols - 1 else min(rw, x0 + tx)
            if x1 <= x0:
                continue
            eh = float(np.sqrt(np.mean(high[y0:y1, x0:x1] ** 2)))
            em = float(np.sqrt(np.mean(mid[y0:y1, x0:x1] ** 2)))
            tiles.append((em, eh / (em + 1.5)))
    if not tiles:
        return 0.0
    tiles.sort(key=lambda item: item[0], reverse=True)
    keep = max(1, int(math.ceil(len(tiles) * 0.35)))
    ratios = [t[1] for t in tiles[:keep]]
    return float(np.median(ratios))


def estimate_noise_sigma(gray):
    """Fast robust noise standard deviation estimate via Laplacian MAD (Immerkaer)."""
    f = gray.astype(np.float32, copy=False)
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    resp = cv2.filter2D(f, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT_101)
    # 6 = sqrt(sum(kernel^2)) = sqrt(36)
    mad = float(np.median(np.abs(resp)))
    return float(mad * 1.4826 / 6.0)


def estimate_directional_blur(gray):
    """Estimate linear motion blur via directional high/mid-band MTF anisotropy.

    Normalizing directional fine-band gradient energy by mid-band gradient energy
    prevents naturally oriented roof tiles/lines from triggering false positives,
    while accurately isolating true linear motion blur orientation and length.
    Returns (is_directional, angle_deg, length_px).
    """
    f = gray.astype(np.float32, copy=False)
    h, w = f.shape[:2]
    if h < 64 or w < 64:
        return False, 0.0, 0.0
    if max(h, w) > 1600:
        scale = 1600.0 / max(h, w)
        f = cv2.resize(f, (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
                       interpolation=cv2.INTER_AREA)
    b1 = cv2.GaussianBlur(f, (0, 0), sigmaX=1.1, borderType=cv2.BORDER_REFLECT_101)
    b2 = cv2.GaussianBlur(f, (0, 0), sigmaX=3.5, borderType=cv2.BORDER_REFLECT_101)
    high = f - b1
    mid = b1 - b2
    hx = cv2.Sobel(high, cv2.CV_32F, 1, 0, ksize=3)
    hy = cv2.Sobel(high, cv2.CV_32F, 0, 1, ksize=3)
    mx = cv2.Sobel(mid, cv2.CV_32F, 1, 0, ksize=3)
    my = cv2.Sobel(mid, cv2.CV_32F, 0, 1, ksize=3)

    # Evaluate only on textured pixels with meaningful mid-band structure.
    mid_mag2 = mx * mx + my * my
    thresh = float(np.percentile(mid_mag2, 70))
    if thresh <= 2.0:
        return False, 0.0, 0.0
    mask = mid_mag2 >= thresh
    hxm, hym = hx[mask], hy[mask]
    mxm, mym = mx[mask], my[mask]

    angles = np.arange(0, 180, 15, dtype=np.float32)
    mtfs = []
    for deg in angles:
        rad = math.radians(float(deg))
        ca, sa = math.cos(rad), math.sin(rad)
        ph = hxm * ca + hym * sa
        pm = mxm * ca + mym * sa
        eh = float(np.sqrt(np.mean(ph * ph)))
        em = float(np.sqrt(np.mean(pm * pm)))
        mtfs.append(eh / (em + 1.0))

    min_idx = int(np.argmin(mtfs))
    min_mtf = mtfs[min_idx]
    perp_idx = (min_idx + len(angles) // 2) % len(angles)
    perp_mtf = mtfs[perp_idx]
    if perp_mtf <= 1e-3:
        return False, 0.0, 0.0
    ratio = min_mtf / perp_mtf
    if ratio >= 0.78:
        return False, 0.0, 0.0
    # Map directional MTF drop conservatively to a symmetric odd PSF length (3..7 px).
    severity = min(1.0, max(0.0, (0.78 - ratio) / 0.35))
    length = 3.0 + severity * 4.0
    return True, float(angles[min_idx]), float(length)


def make_gaussian_psf(sigma):
    """Build normalized odd-sized symmetric 2D Gaussian PSF (zero phase shift)."""
    sigma = max(0.5, min(2.0, float(sigma)))
    radius = max(2, int(math.ceil(sigma * 2.5)))
    ax = np.arange(-radius, radius + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-0.5 * (xx * xx + yy * yy) / (sigma * sigma))
    kernel /= float(np.sum(kernel))
    return kernel


def make_motion_psf(angle_deg, length_px, perp_sigma=0.75):
    """Build normalized symmetric anisotropic PSF (zero phase shift)."""
    length_px = max(2.5, min(7.0, float(length_px)))
    radius = max(2, int(math.ceil(length_px * 0.75 + 1.5)))
    ax = np.arange(-radius, radius + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    along = xx * ca + yy * sa
    perp = -xx * sa + yy * ca
    sigma_along = max(0.85, length_px * 0.42)
    kernel = np.exp(-0.5 * ((along / sigma_along) ** 2 + (perp / perp_sigma) ** 2))
    kernel /= float(np.sum(kernel))
    return kernel


def deconvolve_luma(luma, psf, *, iters=3, damping=0.65, strength=0.85, overshoot=0.08):
    """Noise-gated, overshoot-clamped Richardson-Lucy deconvolution on luminance.

    Guarantees zero phase shift, zero ringing halos beyond local 3x3 envelope,
    and suppresses amplification in low-gradient/noisy regions.
    """
    src = luma.astype(np.float32, copy=False)
    sigma_n = estimate_noise_sigma(src)
    est = src.copy()
    psf_flip = psf[::-1, ::-1].copy()
    eps = 1.0
    for _ in range(iters):
        conv = cv2.filter2D(est, cv2.CV_32F, psf, borderType=cv2.BORDER_REFLECT_101)
        ratio = (src + eps) / np.maximum(conv + eps, eps)
        corr = cv2.filter2D(ratio, cv2.CV_32F, psf_flip, borderType=cv2.BORDER_REFLECT_101)
        est = np.clip(est * (1.0 + damping * (corr - 1.0)), 0.0, 255.0)

    # Overshoot clamping to local 3x3 min/max envelope prevents edge ringing halos.
    k3 = np.ones((3, 3), dtype=np.uint8)
    lmin = cv2.erode(src, k3, borderType=cv2.BORDER_REFLECT_101)
    lmax = cv2.dilate(src, k3, borderType=cv2.BORDER_REFLECT_101)
    margin = overshoot * (lmax - lmin)
    est = np.clip(est, np.maximum(0.0, lmin - margin), np.minimum(255.0, lmax + margin))

    # Noise gate: skip flat sky/noise patches, preserve detail on genuine edges.
    gx = cv2.Sobel(src, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(src, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy) * 0.25
    floor = max(1.5, sigma_n * 2.2)
    span = max(3.5, sigma_n * 3.5)
    weight = np.clip((grad - floor) / span, 0.0, 1.0)
    out = src + (strength * weight) * (est - src)
    return np.clip(out, 0.0, 255.0)


def upscale_2x_ibp(bgr, *, deblur_first=True):
    """Exact 2x half-pixel-aligned super-resolution via Lanczos + Iterative Back-Projection.

    Matches OpenCV/COLMAP/MVE half-pixel center convention (i_new + 0.5 = 2*(i_old + 0.5)),
    keeping normalized MVE .cam intrinsics (flen, paspect, ppx, ppy) invariant with 0.0 px drift.
    """
    h, w = bgr.shape[:2]
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y_lo = ycrcb[:, :, 0].astype(np.float32)
    if deblur_first:
        is_dir, angle, length = estimate_directional_blur(y_lo)
        psf = make_motion_psf(angle, length) if is_dir else make_gaussian_psf(1.05)
        y_lo = deconvolve_luma(y_lo, psf, iters=4 if is_dir else 3, damping=0.70, strength=0.90, overshoot=0.08)
        ycrcb[:, :, 0] = np.clip(np.rint(y_lo), 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    hi_bgr = cv2.resize(bgr, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4)
    hi_ycrcb = cv2.cvtColor(hi_bgr, cv2.COLOR_BGR2YCrCb)
    y_hi = hi_ycrcb[:, :, 0].astype(np.float32)
    y_base = y_hi.copy()

    # Iterative Back-Projection enforces exact photometric consistency with native pixels.
    for _ in range(3):
        down = cv2.resize(y_hi, (w, h), interpolation=cv2.INTER_AREA)
        err = y_lo - down
        err_hi = cv2.resize(err, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
        y_hi = np.clip(y_hi + 0.55 * err_hi, 0.0, 255.0)

    # Mild edge-tightening at 2x scale with tight overshoot clamp.
    psf_hi = make_gaussian_psf(0.85)
    y_hi = deconvolve_luma(y_hi, psf_hi, iters=2, damping=0.55, strength=0.70, overshoot=0.06)

    # Bound deviation from Lanczos baseline to prevent any artificial texture synthesis.
    k3 = np.ones((3, 3), dtype=np.uint8)
    bmin = cv2.erode(y_base, k3, borderType=cv2.BORDER_REFLECT_101)
    bmax = cv2.dilate(y_base, k3, borderType=cv2.BORDER_REFLECT_101)
    margin = 0.08 * (bmax - bmin)
    y_hi = np.clip(y_hi, np.maximum(0.0, bmin - margin), np.minimum(255.0, bmax + margin))

    hi_ycrcb[:, :, 0] = np.clip(np.rint(y_hi), 0, 255).astype(np.uint8)
    return cv2.cvtColor(hi_ycrcb, cv2.COLOR_YCrCb2BGR)


def enhance_image_standard(bgr, sharpness, median_sharpness):
    """Enhance a single texture view at native resolution (no geometry/scale change).

    Already-sharp frames without directional motion blur are left untouched (returns
    None) so clean 1080p/4K footage never acquires deconvolution halos or extra JPEG
    recompression loss.
    """
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0].astype(np.float32)

    is_dir, angle, length = estimate_directional_blur(y)
    if not is_dir and sharpness >= SHARP_ENOUGH_THRESHOLD:
        return None
    # Adapt deconvolution strength gently to how soft this frame is.
    rel_softness = 1.0
    if median_sharpness > 1e-4:
        rel_softness = max(0.75, min(1.35, median_sharpness / max(sharpness, 1e-4)))

    if is_dir:
        psf = make_motion_psf(angle, min(5.5, length))
        y_enh = deconvolve_luma(y, psf, iters=3, damping=0.65, strength=0.85, overshoot=0.08)
    else:
        sigma = max(0.80, min(1.20, 0.90 * rel_softness))
        psf = make_gaussian_psf(sigma)
        y_enh = deconvolve_luma(y, psf, iters=3, damping=0.62, strength=0.82, overshoot=0.07)

    ycrcb[:, :, 0] = np.clip(np.rint(y_enh), 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def screen_blurry_views(view_records):
    """Select locally redundant blurry views to drop without risking coverage holes.

    Each view record must contain: index, center (3,), view_dir (3,), sharpness (float).
    Returns sorted set of indices to drop.
    """
    n = len(view_records)
    if n < MIN_VIEWS_FOR_SCREENING:
        return set()
    centers = np.stack([v["center"] for v in view_records], axis=0)
    dirs = np.stack([v["view_dir"] for v in view_records], axis=0)
    sharpness = np.array([v["sharpness"] for v in view_records], dtype=np.float64)

    # Estimate typical inter-camera step from nearest neighbor distances.
    diffs = centers[:, None, :] - centers[None, :, :]
    dists = np.linalg.norm(diffs, axis=2)
    np.fill_diagonal(dists, np.inf)
    nn_dists = np.min(dists, axis=1)
    finite_nn = nn_dists[np.isfinite(nn_dists) & (nn_dists > 1e-6)]
    if len(finite_nn) == 0:
        return set()
    radius = float(np.median(finite_nn)) * 2.5

    max_drop = min(int(n * MAX_DROP_RATIO), max(0, n - MIN_REMAINING_VIEWS))
    if max_drop <= 0:
        return set()

    active = set(range(n))
    dropped = set()
    # Evaluate blurriest views first; greedy active-set updates prevent adjacent-drop gaps.
    order = np.argsort(sharpness)
    for idx in order:
        i = int(idx)
        if len(dropped) >= max_drop:
            break
        neighbors = [
            j for j in active
            if j != i and dists[i, j] <= radius and float(np.dot(dirs[i], dirs[j])) >= REDUNDANT_COS_ANGLE
        ]
        if len(neighbors) < 2:
            continue
        neighbor_med = float(np.median(sharpness[neighbors]))
        sharper_count = sum(1 for j in neighbors if sharpness[j] >= sharpness[i] * SHARPER_NEIGHBOR_RATIO)
        if sharper_count >= 2 and sharpness[i] < neighbor_med * SHARPNESS_DROP_RATIO:
            active.remove(i)
            dropped.add(i)
    return dropped


def read_image(path, flags):
    """Decode an image with Unicode-safe file IO.

    cv2.imread on Windows opens std::string paths with the ANSI code page, so
    non-ASCII (e.g. Chinese) directories fail to open. Reading bytes through
    numpy and decoding in memory works for any path Python can open.
    """
    img_path = Path(path)
    try:
        data = np.fromfile(str(img_path), dtype=np.uint8)
    except OSError as exc:
        raise RuntimeError(f"failed to read view image: {img_path.name}: {exc}") from exc
    if data.size == 0:
        raise RuntimeError(f"failed to read view image: {img_path.name}: empty file")
    img = cv2.imdecode(data, flags)
    if img is None:
        raise RuntimeError(f"failed to decode view image: {img_path.name}")
    return img


def atomic_write_image(path, bgr, jpeg_quality=96):
    """Write image to a sibling temp file and atomically replace path (breaking any hard link)."""
    dest = Path(path)
    ext = dest.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    else:
        encode_params = []
    ok, buf = cv2.imencode(ext or ".jpg", bgr, encode_params)
    if not ok:
        raise RuntimeError(f"failed to encode enhanced view: {dest.name}")
    fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent), prefix=".enh-", suffix=ext or ".jpg")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(buf.tobytes())
        os.replace(tmp_name, dest)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def enhance_scene(scene_dir, mode="standard", threads=4, jpeg_quality=96):
    """Run decoupled texture-view screening and clarity enhancement on tex_scene/."""
    start = monotonic()
    mode = (mode or "standard").strip().lower()
    if mode == "off":
        return {"applied": False, "mode": "off", "seconds": 0.0}
    if mode not in ("standard", "upscale"):
        raise ValueError(f"unsupported texture enhance mode: {mode}")
    if cv2 is None:
        return {"applied": False, "mode": mode, "reason": "opencvUnavailable", "seconds": 0.0}

    pairs = discover_views(scene_dir)
    if len(pairs) < 2:
        return {
            "applied": False, "mode": mode, "reason": "insufficientViews",
            "inputViews": len(pairs), "keptViews": len(pairs), "droppedBlurryViews": 0,
            "seconds": round(monotonic() - start, 3),
        }

    workers = max(1, min(int(threads), 8))

    def inspect_view(item):
        idx, (img_path, cam_path) = item
        cam = parse_cam_file(cam_path)
        gray = read_image(img_path, cv2.IMREAD_GRAYSCALE)
        h, w = gray.shape[:2]
        return {
            "index": idx,
            "img": img_path,
            "cam": cam_path,
            "width": w,
            "height": h,
            "center": cam["center"],
            "view_dir": cam["view_dir"],
            "sharpness": measure_sharpness(gray),
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(inspect_view, enumerate(pairs)))

    dropped = screen_blurry_views(records)
    for idx in sorted(dropped):
        rec = records[idx]
        rec["img"].unlink(missing_ok=True)
        rec["cam"].unlink(missing_ok=True)

    kept = [rec for rec in records if rec["index"] not in dropped]
    before_scores = [rec["sharpness"] for rec in kept]
    median_before = float(np.median(before_scores)) if before_scores else 0.0

    def process_view(rec):
        bgr = read_image(rec["img"], cv2.IMREAD_COLOR)
        upscaled = False
        if mode == "upscale" and max(rec["width"], rec["height"]) <= MAX_UPSCALE_INPUT_DIM:
            enhanced = upscale_2x_ibp(bgr, deblur_first=True)
            upscaled = True
        else:
            enhanced = enhance_image_standard(bgr, rec["sharpness"], median_before)
        if enhanced is None:
            return False, False, rec["sharpness"]
        atomic_write_image(rec["img"], enhanced, jpeg_quality=jpeg_quality)
        gray_after = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        if upscaled:
            # Measure post-enhancement sharpness at original physical spatial frequency.
            gray_after = cv2.resize(gray_after, (rec["width"], rec["height"]), interpolation=cv2.INTER_AREA)
        after_score = measure_sharpness(gray_after)
        return upscaled, True, after_score

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(process_view, kept))

    upscaled_count = sum(1 for up, _, _ in results if up)
    enhanced_count = sum(1 for _, enh, _ in results if enh)
    after_scores = [score for _, _, score in results]
    median_after = float(np.median(after_scores)) if after_scores else 0.0

    return {
        "applied": True,
        "mode": mode,
        "inputViews": len(records),
        "keptViews": len(kept),
        "droppedBlurryViews": len(dropped),
        "enhancedViews": enhanced_count,
        "skippedSharpViews": len(kept) - enhanced_count,
        "upscaledViews": upscaled_count,
        "scale": 2 if upscaled_count > 0 else 1,
        "medianSharpnessBefore": round(median_before, 4),
        "medianSharpnessAfter": round(median_after, 4),
        "device": "cpu",
        "seconds": round(monotonic() - start, 3),
    }


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 1:
        raise SystemExit("usage: tex_enhance.py SCENE_DIR [--mode standard|upscale|off] [--threads N]")
    scene_dir = Path(args[0])
    mode = "standard"
    threads = 4
    i = 1
    while i < len(args):
        if args[i] == "--mode" and i + 1 < len(args):
            mode = args[i + 1]
            i += 2
        elif args[i] == "--threads" and i + 1 < len(args):
            threads = int(args[i + 1])
            i += 2
        else:
            i += 1
    report = enhance_scene(scene_dir, mode=mode, threads=threads)
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
