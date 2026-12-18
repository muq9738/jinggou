"""Unit tests for decoupled texture-view screening and clarity enhancement."""
import os
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

import tex_enhance


def write_cam(path, center, view_dir=(0.0, 0.0, -1.0), focal=0.85, ppx=0.5, ppy=0.5):
    """Write a valid MVE .cam file for a camera at world center looking along view_dir."""
    z = np.asarray(view_dir, dtype=np.float64)
    z = z / np.linalg.norm(z)
    up_hint = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(up_hint, z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=0)
    t = -R @ np.asarray(center, dtype=np.float64)
    line1 = " ".join(f"{v:.12f}" for v in [
        t[0], t[1], t[2],
        R[0, 0], R[0, 1], R[0, 2],
        R[1, 0], R[1, 1], R[1, 2],
        R[2, 0], R[2, 1], R[2, 2],
    ])
    line2 = f"{focal:.12f} 0.0 0.0 1.000000000000 {ppx:.12f} {ppy:.12f}"
    Path(path).write_text(line1 + "\n" + line2 + "\n", encoding="utf-8")


def synthetic_roof_image(width=640, height=360, *, blur_sigma=0.0, motion_len=0):
    """Build a textured roof + sky image with crisp roof tiles and sharp eaves."""
    img = np.full((height, width, 3), (210, 195, 180), dtype=np.uint8)  # sky in upper third
    # Textured tiled roof in lower two thirds
    y0 = height // 3
    img[y0:, :] = (90, 105, 130)
    for y in range(y0 + 8, height - 8, 12):
        cv2.line(img, (20, y), (width - 20, y), (55, 65, 85), 2)
    for x in range(24, width - 20, 16):
        cv2.line(img, (x, y0 + 8), (x, height - 8), (145, 155, 175), 1)
    # High-contrast roof tile grid
    cv2.rectangle(img, (width // 4, y0 + 30), (width * 3 // 4, height - 40), (45, 50, 60), -1)
    for x in range(width // 4 + 12, width * 3 // 4, 14):
        cv2.line(img, (x, y0 + 30), (x, height - 40), (200, 210, 220), 1)
    for y in range(y0 + 44, height - 40, 18):
        cv2.line(img, (width // 4, y), (width * 3 // 4, y), (200, 210, 220), 1)
    if motion_len >= 3:
        k = np.zeros((motion_len, motion_len), dtype=np.float32)
        k[motion_len // 2, :] = 1.0 / motion_len
        img = cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT_101)
    if blur_sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=blur_sigma, borderType=cv2.BORDER_REFLECT_101)
    return img


class TestTexEnhance(unittest.TestCase):
    def test_sharpness_metric_distinguishes_blur_and_is_sky_resistant(self):
        sharp = cv2.cvtColor(synthetic_roof_image(blur_sigma=0.0), cv2.COLOR_BGR2GRAY)
        soft = cv2.cvtColor(synthetic_roof_image(blur_sigma=1.8), cv2.COLOR_BGR2GRAY)
        very_blurry = cv2.cvtColor(synthetic_roof_image(blur_sigma=3.5), cv2.COLOR_BGR2GRAY)
        s_sharp = tex_enhance.measure_sharpness(sharp)
        s_soft = tex_enhance.measure_sharpness(soft)
        s_blur = tex_enhance.measure_sharpness(very_blurry)
        self.assertGreater(s_sharp, s_soft * 1.25)
        self.assertGreater(s_soft, s_blur * 1.20)

    def test_screen_blurry_views_only_drops_locally_redundant_blur(self):
        records = []
        # Dense flight line: 18 views 1 m apart, all looking straight down.
        for i in range(18):
            records.append({
                "index": i,
                "center": np.array([float(i), 0.0, 50.0]),
                "view_dir": np.array([0.0, 0.0, -1.0]),
                "sharpness": 0.45 if i in (5, 11) else 1.00,
            })
        # One blurry view at an isolated viewing angle (45 deg tilted) — MUST NOT be dropped!
        records.append({
            "index": 18,
            "center": np.array([6.0, 0.0, 50.0]),
            "view_dir": np.array([0.7071, 0.0, -0.7071]),
            "sharpness": 0.40,
        })
        # One blurry view far away spatially — MUST NOT be dropped!
        records.append({
            "index": 19,
            "center": np.array([100.0, 0.0, 50.0]),
            "view_dir": np.array([0.0, 0.0, -1.0]),
            "sharpness": 0.35,
        })
        dropped = tex_enhance.screen_blurry_views(records)
        self.assertEqual(dropped, {5, 11})

    def test_screen_blurry_views_never_drops_uniformly_soft_sequence(self):
        records = [
            {
                "index": i,
                "center": np.array([float(i), 0.0, 50.0]),
                "view_dir": np.array([0.0, 0.0, -1.0]),
                "sharpness": 0.42 + (i % 3) * 0.01,
            }
            for i in range(20)
        ]
        self.assertEqual(tex_enhance.screen_blurry_views(records), set())

    def test_standard_mode_preserves_geometry_source_hardlink_and_avoids_ringing(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dataset_imgs = root / "dataset" / "images"
            views = root / "tex_scene"
            dataset_imgs.mkdir(parents=True)
            views.mkdir(parents=True)

            soft = synthetic_roof_image(blur_sigma=1.3)
            orig_bytes = {}
            orig_inodes = {}
            for i in range(4):
                src = dataset_imgs / f"frame_{i:03d}.jpg"
                cv2.imwrite(str(src), soft, [int(cv2.IMWRITE_JPEG_QUALITY), 97])
                orig_bytes[i] = src.read_bytes()
                orig_inodes[i] = os.stat(src).st_ino
                dst = views / f"view_{i:05d}.jpg"
                os.link(src, dst)
                write_cam(views / f"view_{i:05d}.cam", center=(float(i * 2), 0.0, 50.0))

            report = tex_enhance.enhance_scene(views, mode="standard", threads=2)
            self.assertTrue(report["applied"])
            self.assertEqual(report["mode"], "standard")
            self.assertEqual(report["inputViews"], 4)
            self.assertEqual(report["keptViews"], 4)
            self.assertEqual(report["droppedBlurryViews"], 0)
            self.assertEqual(report["enhancedViews"], 4)
            self.assertEqual(report["skippedSharpViews"], 0)
            self.assertEqual(report["upscaledViews"], 0)
            self.assertGreater(report["medianSharpnessAfter"], report["medianSharpnessBefore"])

            # Critical decoupling check: dataset/images MUST be 100% untouched!
            for i in range(4):
                src = dataset_imgs / f"frame_{i:03d}.jpg"
                dst = views / f"view_{i:05d}.jpg"
                self.assertEqual(src.read_bytes(), orig_bytes[i])
                self.assertEqual(os.stat(src).st_ino, orig_inodes[i])
                self.assertNotEqual(os.stat(dst).st_ino, orig_inodes[i])
                enh = cv2.imread(str(dst), cv2.IMREAD_COLOR)
                self.assertEqual(enh.shape, soft.shape)
                # Mean brightness stays anchored so seam leveling stays stable.
                self.assertLess(abs(float(enh.mean()) - float(soft.mean())), 1.5)
                # No extreme global clipping / ringing halo blowup.
                diff = np.abs(enh.astype(np.float32) - soft.astype(np.float32))
                self.assertLess(float(np.percentile(diff, 99)), 35.0)

    def test_upscale_mode_deblurs_motion_and_keeps_exact_2x_cam_invariance(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            views = root / "tex_scene"
            views.mkdir()
            smeared = synthetic_roof_image(width=640, height=360, motion_len=5)
            sharp_gray = cv2.cvtColor(synthetic_roof_image(width=640, height=360), cv2.COLOR_BGR2GRAY)
            sharp_dir, _, _ = tex_enhance.estimate_directional_blur(sharp_gray)
            self.assertFalse(sharp_dir)
            gray = cv2.cvtColor(smeared, cv2.COLOR_BGR2GRAY)
            is_dir, angle, length = tex_enhance.estimate_directional_blur(gray)
            self.assertTrue(is_dir)
            self.assertGreaterEqual(length, 3.0)
            # Horizontal motion smear has angle near 0 / 180 deg.
            self.assertLess(min(angle, 180.0 - angle), 20.0)

            cam_before = {}
            for i in range(3):
                cv2.imwrite(str(views / f"view_{i:05d}.jpg"), smeared, [int(cv2.IMWRITE_JPEG_QUALITY), 97])
                cam_path = views / f"view_{i:05d}.cam"
                write_cam(cam_path, center=(float(i), 0.0, 40.0), focal=0.82, ppx=0.51, ppy=0.49)
                cam_before[i] = cam_path.read_text(encoding="utf-8")

            report = tex_enhance.enhance_scene(views, mode="upscale", threads=2)
            self.assertTrue(report["applied"])
            self.assertEqual(report["mode"], "upscale")
            self.assertEqual(report["upscaledViews"], 3)
            self.assertEqual(report["scale"], 2)

            for i in range(3):
                enh = cv2.imread(str(views / f"view_{i:05d}.jpg"), cv2.IMREAD_COLOR)
                self.assertEqual(enh.shape[:2], (720, 1280))
                # Normalized MVE .cam stays identical under exact 2x half-pixel scaling.
                cam_after = (views / f"view_{i:05d}.cam").read_text(encoding="utf-8")
                self.assertEqual(cam_after, cam_before[i])

                # Verify exact 0.0 px reprojection alignment under half-pixel convention:
                # u_old = f*W*x + ppx*W - 0.5 -> u_new = 2*f*W*x + 2*ppx*W - 0.5 = 2*u_old + 0.5
                cam = tex_enhance.parse_cam_file(views / f"view_{i:05d}.cam")
                flen, _, _, paspect, ppx, ppy = cam["intrinsics"]
                x_cam, y_cam = 0.17, -0.11
                u_old = flen * 640 * x_cam + ppx * 640 - 0.5
                v_old = (flen * 640 / paspect) * y_cam + ppy * 360 - 0.5
                u_new = flen * 1280 * x_cam + ppx * 1280 - 0.5
                v_new = (flen * 1280 / paspect) * y_cam + ppy * 720 - 0.5
                self.assertAlmostEqual(u_new, 2.0 * u_old + 0.5, places=9)
                self.assertAlmostEqual(v_new, 2.0 * v_old + 0.5, places=9)

    def test_upscale_mode_does_not_upscale_already_4k_views(self):
        with tempfile.TemporaryDirectory() as td:
            views = Path(td)
            big = np.full((1280, 2400, 3), 128, dtype=np.uint8)
            cv2.rectangle(big, (200, 200), (2200, 1080), (60, 140, 200), 4)
            for i in range(2):
                cv2.imwrite(str(views / f"view_{i:05d}.jpg"), big)
                write_cam(views / f"view_{i:05d}.cam", center=(float(i), 0.0, 50.0))
            report = tex_enhance.enhance_scene(views, mode="upscale", threads=2)
            self.assertTrue(report["applied"])
            self.assertEqual(report["upscaledViews"], 0)
            self.assertEqual(report["scale"], 1)
            enh = cv2.imread(str(views / "view_00000.jpg"), cv2.IMREAD_COLOR)
            self.assertEqual(enh.shape[:2], (1280, 2400))

    def _run_in_non_ascii_scene(self, mode, motion_len):
        """Run enhance_scene under a Chinese directory with Windows-like cv2.imread behavior.

        On Windows cv2.imread decodes std::string paths with the ANSI code page,
        so UTF-8 Chinese paths cannot be opened and imread returns None. Simulate
        that everywhere so this regression also guards Linux/macOS CI.
        """
        original_imread = cv2.imread

        def ansi_only_imread(path, *args, **kwargs):
            if not str(path).isascii():
                return None
            return original_imread(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as td:
            views = Path(td) / "中文目录" / "测试" / "tex_scene"
            views.mkdir(parents=True)
            src = synthetic_roof_image(width=640, height=360, blur_sigma=1.2, motion_len=motion_len)
            ok, buf = cv2.imencode(".jpg", src, [int(cv2.IMWRITE_JPEG_QUALITY), 97])
            self.assertTrue(ok)
            cam_before = {}
            for i in range(3):
                (views / f"view_{i:05d}.jpg").write_bytes(buf.tobytes())
                cam_path = views / f"view_{i:05d}.cam"
                write_cam(cam_path, center=(float(i), 0.0, 40.0), focal=0.82, ppx=0.51, ppy=0.49)
                cam_before[i] = cam_path.read_text(encoding="utf-8")

            tex_enhance.cv2.imread = ansi_only_imread
            try:
                report = tex_enhance.enhance_scene(views, mode=mode, threads=2)
            finally:
                tex_enhance.cv2.imread = original_imread

            self.assertTrue(report["applied"])
            self.assertEqual(report["inputViews"], 3)
            self.assertEqual(report["keptViews"], 3)
            shapes = []
            for i in range(3):
                data = np.frombuffer((views / f"view_{i:05d}.jpg").read_bytes(), dtype=np.uint8)
                enh = cv2.imdecode(data, cv2.IMREAD_COLOR)
                self.assertIsNotNone(enh)
                shapes.append(enh.shape[:2])
                cam_after = (views / f"view_{i:05d}.cam").read_text(encoding="utf-8")
                self.assertEqual(cam_after, cam_before[i])
            leftovers = [p.name for p in views.iterdir() if p.name.startswith(".enh-")]
            self.assertEqual(leftovers, [])
            return report, shapes

    def test_standard_mode_reads_views_under_non_ascii_directory(self):
        report, shapes = self._run_in_non_ascii_scene("standard", motion_len=0)
        self.assertEqual(report["upscaledViews"], 0)
        self.assertEqual(shapes, [(360, 640)] * 3)

    def test_upscale_mode_reads_views_under_non_ascii_directory(self):
        report, shapes = self._run_in_non_ascii_scene("upscale", motion_len=5)
        self.assertEqual(report["upscaledViews"], 3)
        self.assertEqual(report["scale"], 2)
        self.assertEqual(shapes, [(720, 1280)] * 3)

    def test_standard_mode_skips_already_sharp_views_without_reencoding(self):
        with tempfile.TemporaryDirectory() as td:
            views = Path(td)
            crisp = synthetic_roof_image(blur_sigma=0.0)
            orig_bytes = {}
            for i in range(3):
                p = views / f"view_{i:05d}.jpg"
                cv2.imwrite(str(p), crisp, [int(cv2.IMWRITE_JPEG_QUALITY), 97])
                orig_bytes[i] = p.read_bytes()
                write_cam(views / f"view_{i:05d}.cam", center=(float(i * 2), 0.0, 50.0))

            report = tex_enhance.enhance_scene(views, mode="standard", threads=2)
            self.assertTrue(report["applied"])
            self.assertEqual(report["enhancedViews"], 0)
            self.assertEqual(report["skippedSharpViews"], 3)
            self.assertEqual(report["upscaledViews"], 0)
            for i in range(3):
                self.assertEqual((views / f"view_{i:05d}.jpg").read_bytes(), orig_bytes[i])

    def test_read_image_reports_missing_and_corrupt_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "中文目录"
            root.mkdir()
            with self.assertRaisesRegex(RuntimeError, "failed to read view image: missing.jpg"):
                tex_enhance.read_image(root / "missing.jpg", cv2.IMREAD_COLOR)
            empty = root / "empty.jpg"
            empty.write_bytes(b"")
            with self.assertRaisesRegex(RuntimeError, "failed to read view image: empty.jpg"):
                tex_enhance.read_image(empty, cv2.IMREAD_COLOR)
            corrupt = root / "corrupt.jpg"
            corrupt.write_bytes(b"not a jpeg")
            with self.assertRaisesRegex(RuntimeError, "failed to decode view image: corrupt.jpg"):
                tex_enhance.read_image(corrupt, cv2.IMREAD_GRAYSCALE)


if __name__ == "__main__":
    unittest.main()
