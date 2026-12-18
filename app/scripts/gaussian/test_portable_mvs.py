"""Exercise the portable workflow without executables, a network or a GPU."""

import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from plyfile import PlyData, PlyElement

import multiview_surface as surface
import openmvs_maps as maps
import portable_mvs as flow

W, H = 32, 24


def scene(work):
    """A tiny undistorted pinhole dataset with a synthetic measured surface."""
    sparse = work / "dataset/sparse"
    sparse.mkdir(parents=True)
    (sparse / "cameras.txt").write_text(f"1 PINHOLE {W} {H} 32 32 16.5 12.5\n", encoding="utf-8")
    (sparse / "points3D.txt").touch()
    rows = []
    for n in range(3):
        _photo(work, n).touch()
        rows.append(f"{n+1} 1 0 0 0 {-n} 0 0 1 组{n}/屋顶.jpg\n\n")
    (sparse / "images.txt").write_text("".join(rows), encoding="utf-8")
    y, x = np.mgrid[-12:12, -16:16]
    points = np.zeros((x.size, 9), dtype="<f4")
    points[:, 0], points[:, 1] = x.ravel() / 4, y.ravel() / 4
    points[:, 2:] = [8, 0, 0, -1, .25, 3, .001]
    points.tofile(work / "surface.bin")
    return work


def _photo(work, n):
    path = work / "dataset/images" / f"组{n}/屋顶.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def deliver(work, depth=8., normal=(0., 0., -1.)):
    """What a pluggable depth backend must leave behind: COLMAP maps only."""
    z = np.full((H, W), depth, dtype="<f4")
    n = np.zeros((H, W, 3), dtype="<f4")
    n[:] = normal
    for i in range(3):
        for kind, data, channels in (("depth_maps", z, 1), ("normal_maps", n, 3)):
            path = work / "dataset/stereo" / kind / f"组{i}/屋顶.jpg.geometric.bin"
            path.parent.mkdir(parents=True, exist_ok=True)
            planar = data[None] if data.ndim == 2 else data.transpose(2, 0, 1)
            with path.open("wb") as f:
                f.write(f"{W}&{H}&{channels}&".encode("ascii"))
                np.ascontiguousarray(planar, dtype="<f4").tofile(f)


def training_log(samples=9):
    return "Loaded dataset with 3 training, 0 eval views\n" + "".join(
        f"depth_step {i*4} {i%3} 20 16 13 11 {samples} 0.00001 0.001\n" for i in range(30)
    )


class TestPortableMVS(unittest.TestCase):
    def test_default_backend_keeps_the_legacy_make_depth_contract(self):
        # Go and older callers pass four positional arguments and no backend
        # flag; that must still reach InterfaceCOLMAP and DensifyPointCloud.
        with patch.object(flow, "openmvs_depth", side_effect=["log"]) as legacy:
            self.assertEqual(flow.make_depth(self.work, self.work, "cpu", 960), "log")
            legacy.assert_called_once_with(self.work, self.work, "cpu", 960)

    @unittest.skipIf(os.name == "nt", "uses a POSIX executable fixture")
    def test_external_backend_delivers_the_documented_geometric_contract(self):
        work = scene(self.work / "外部 后端")
        tool = self.work / "mvs_patchmatch"
        tool.write_text(f'''#!{sys.executable}
import argparse
from pathlib import Path
import numpy as np
W, H = {W}, {H}
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--backend", required=True)
parser.add_argument("--max-resolution", type=int, required=True)
a = parser.parse_args()
assert (a.dataset / "sparse/cameras.txt").is_file(), a.dataset
assert a.max_resolution == 960, a.max_resolution
print(f"adapter: mock-mvs backend={{a.backend}} name=mock")
z = np.full((H, W), 8, dtype="<f4")
n = np.zeros((H, W, 3), dtype="<f4")
n[..., 2] = -1
for i in range(3):
    for kind, data, channels in (("depth_maps", z, 1), ("normal_maps", n, 3)):
        p = a.output / kind / f"组{{i}}/屋顶.jpg.geometric.bin"
        p.parent.mkdir(parents=True, exist_ok=True)
        planar = data[None] if data.ndim == 2 else data.transpose(2, 0, 1)
        with p.open("wb") as f:
            f.write(f"{{W}}&{{H}}&{{channels}}&".encode("ascii"))
            np.ascontiguousarray(planar, dtype="<f4").tofile(f)
''', encoding="utf-8")
        tool.chmod(0o755)
        log = flow.make_depth(work, None, "wgpu", 960, depth_backend="external", tool=tool)
        self.assertIn("backend=wgpu", " ".join(log))
        self.assertEqual(maps.convert(work), 3)
        self.assertEqual(maps.backend(work), "geometric")
        self.assertEqual(maps.targets(work), 3)
        views = flow.load(work / "targets/targets.json")
        self.assertEqual([v["name"] for v in views], [f"组{i}/屋顶.jpg" for i in range(3)])
        q = np.fromfile(work / "targets" / views[0]["file"], "<f4").reshape(H, W)
        self.assertEqual(np.count_nonzero(q), views[0]["count"])
        # A second run must never mix new maps into an existing stereo folder.
        with self.assertRaises(FileExistsError):
            flow.make_depth(work, None, "wgpu", 960, depth_backend="external", tool=tool)

    def test_external_backend_requires_a_confirming_adapter_log(self):
        work = scene(self.work / "未确认后端")
        tool = self.work / "silent"
        tool.write_text(f'''#!{sys.executable}
print("adapter: mock backend=cpu")
''', encoding="utf-8")
        tool.chmod(0o755)
        if os.name == "nt":
            self.skipTest("uses a POSIX executable fixture")
        with self.assertRaises(RuntimeError):
            flow.make_depth(work, None, "vulkan", 960, depth_backend="external", tool=tool)
        self.assertFalse(list((work / "dataset/stereo").rglob("depth_maps/*")))

    def test_precomputed_backend_validates_maps_an_offline_run_produced(self):
        work = scene(self.work / "离线 回放")
        with self.assertRaisesRegex(ValueError, "precomputed"):
            flow.make_depth(work, None, "cpu", 960, depth_backend="precomputed")
        deliver(work)
        log = flow.make_depth(work, None, "cpu", 960, depth_backend="precomputed")
        self.assertIn("3", " ".join(log))
        self.assertEqual(maps.convert(work), 3)
        self.assertEqual(maps.targets(work), 3)

    def test_depth_backend_configuration_fails_before_any_work(self):
        work = scene(self.work / "配置")
        for kwargs in (dict(depth_backend="magic"), dict(depth_backend="external"),
                       dict(backend="vulkan")):
            options = dict(backend="cpu", depth_backend="openmvs") | kwargs
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    flow.make_depth(work, None, options.pop("backend"), 960, **options)
        self.assertFalse((work / "dataset/stereo").exists())
        photos, brush = work / "photos", self.work / "brush"
        photos.mkdir()
        brush.touch()
        for values in (dict(depth_backend="external", backend="cpu"),
                       dict(depth_backend="openmvs", backend="vulkan"),
                       dict(depth_backend="openmvs", backend="cpu")):
            args = SimpleNamespace(input=photos, output=self.work / "out", brush=brush, smoke=True,
                                   openmvs_bin=None, **values)
            with self.subTest(values=values), self.assertRaises(ValueError):
                flow.run_pipeline(args)
        self.assertFalse((self.work / "out").exists())

    def test_combine_degrades_gracefully_without_openmvs_ply(self):
        work = self.work / "无补充云"
        work.mkdir()
        core = np.array([[0, 0, 8, 0, 0, -1, .25, 3, .001, 1, 2, 3]], dtype="f")
        stats = dict(inputPoints=1, invalidPoints=0, insufficientViews=0,
                     weakBaseline=0, freeSpaceConflicts=0)
        rows = surface.combine(work, core, [], stats, consensus=True)
        np.testing.assert_array_equal(rows, core)
        self.assertEqual((stats["candidatePoints"], stats["complementaryPoints"]), (0, 0))
        self.assertEqual(stats["inputPoints"], 1)
        self.assertEqual(stats["primaryVerified"], 1)

    def test_navigation_tracks_encoded_visibility_without_removing_splats(self):
        export = runpy.run_path(str(flow.SOURCE / "export.py"))
        keys = "x y z scale_0 scale_1 scale_2 opacity".split()
        v = np.zeros(3, [(k, "<f4") for k in keys])
        v["x"] = [-1200, -1, 71]
        v["opacity"] = [-14, 0, -6]
        before = v.copy()
        sphere = flow.navigation_sphere(v, export)
        # Even the dim point that quantizes to 1 must be included.
        np.testing.assert_allclose(sphere, [35, 0, 0, np.linalg.norm([39, 3, 3])])
        np.testing.assert_array_equal(before, v)
        v["opacity"] = -14
        self.assertIsNone(flow.navigation_sphere(v, export))

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name).resolve() / "航拍 样本"
        self.work.mkdir()

    def test_cpu_options_support_both_device_forms_and_cpu_only_builds(self):
        for help_text, value in (("--gpu-device", "cpu"), ("--cuda-device", -2), ("", None)):
            items = flow.depth_options(help_text, "cpu", 960)
            opts = dict(zip(items[::2], items[1::2]))
            self.assertEqual(opts.get(help_text), value)
            self.assertEqual(opts["--resolution-level"], 0)
            self.assertEqual(opts["--normalize-coordinates"], 0)
            self.assertEqual(opts["--remove-dmaps"], 0)
            self.assertEqual(opts["--max-resolution"], 960)
        with self.assertRaises(ValueError):
            flow.depth_options("--cuda-device", "metal", 960)

    def test_no_synthetic_tower_in_photogrammetry(self):
        for backend in ("cpu", "metal"):
            options = flow.depth_options("--tower-mode --gpu-device", backend, 2560)
            self.assertEqual(dict(zip(options[::2], options[1::2]))["--tower-mode"], 0)
            self.assertNotIn("--tower-mode", flow.depth_options("--gpu-device", backend, 2560))

    def test_windows_paths_cpu_and_mac_backend_mismatch(self):
        folder = self.work / "工具"
        with patch.object(flow, "os", SimpleNamespace(name="nt", environ={})), \
                patch.object(flow.sys, "platform", "win32"), patch.object(flow.subprocess, "run") as help_cmd, \
                patch.object(flow, "run", side_effect=["", "CPU: synthetic\n"]) as cmd:
            help_cmd.return_value.stdout = "--resolution-level --gpu-device"
            flow.make_depth(self.work, folder, "cpu", 960)
            convert, dense = cmd.call_args_list
            self.assertEqual(convert.args[0], folder / "InterfaceCOLMAP.exe")
            self.assertEqual(dense.args[0], folder / "DensifyPointCloud.exe")
            self.assertIn("cpu", dense.args[1])
        with patch.object(flow.sys, "platform", "darwin"), patch.object(flow.subprocess, "run") as help_cmd, \
                patch.object(flow, "run", side_effect=["", "Using CUDA compute backend\n"]):
            help_cmd.return_value.stdout = "--resolution-level --gpu-device"
            with self.assertRaises(RuntimeError):
                flow.make_depth(self.work, folder, "metal", 2048)

    def test_guided_short_training_counts_valid_depth_and_clears_inherited_options(self):
        with patch.dict(os.environ, {"BRUSH_PHOTO_TARGETS": "stale", "BRUSH_OLD": "stale"}), \
                patch.object(flow, "run", return_value=training_log()) as run:
            result = flow.train(self.work, "brush", True, 3, True, 3)
            env = run.call_args.args[3]
            args = run.call_args.args[1]
            self.assertEqual(Path(args[0]), self.work / "visual")
            self.assertGreater(float(args[args.index("--match-alpha-weight")+1]), 0)
            self.assertNotIn("BRUSH_OLD", env)
            self.assertEqual(env["BRUSH_PHOTO_TARGETS"], str(self.work / "targets"))
            self.assertEqual(result["depthViews"], 3)
            self.assertEqual(result["depthUpdates"], 30)
            self.assertEqual(result["depthSamples"], 270)
            self.assertEqual(result["steps"], 120)
            run.return_value = "Loaded dataset with 3 training, 0 eval views\n"
            result = flow.train(self.work, "brush", False, 0, False, 3)
            self.assertFalse(any(k.upper().startswith("BRUSH_") for k in run.call_args.args[3]))
            self.assertEqual(result["steps"], 4200)
            self.assertEqual(result["maxSplats"], 1250000)
            self.assertEqual(result["depthUpdates"], 0)

    def test_sheet_training_requires_real_trainer_and_confidence(self):
        log = training_log()
        marker = "photo sheets: 3 verified pairs\n"
        with patch.object(flow, "run", return_value=log) as run:
            for prefix in ("", marker):
                run.return_value = prefix + log
                with self.assertRaisesRegex(RuntimeError, "表面约束"):
                    flow.train(self.work, "brush", True, 3, True, 3, sheets=True)
            run.return_value = marker + "photo sheet confidence enabled\n" + log
            stats = flow.train(self.work, "brush", True, 3, True, 3, sheets=True)
            self.assertEqual(run.call_args.args[3]["BRUSH_PHOTO_SHEETS"], "1")
            self.assertTrue(stats["sheetSupervision"])
            with self.assertRaisesRegex(RuntimeError, "表面约束"):
                flow.train(self.work, "brush", True, 3, True, 3)
            with self.assertRaises(ValueError):
                flow.train(self.work, "brush", False, 0, True, 3, sheets=True)

    def test_guided_training_rejects_lost_targets_and_bad_diagnostics(self):
        log = training_log()
        for bad in (log.splitlines()[0], log.replace("3 training", "2 training"), training_log(0),
                    training_log(17), log.replace("depth_step 4 1", "depth_step 4 2"),
                    log.replace("0.001\n", "nan\n")):
            with self.subTest(example=bad[:120]), patch.object(flow, "run", return_value=bad):
                with self.assertRaises((RuntimeError, ValueError)):
                    flow.train(self.work, "brush", True, 3, True, 3)

    def test_output_never_replaces_existing_data_and_metal_requires_macos(self):
        photos = self.work / "photos"
        photos.mkdir()
        args = SimpleNamespace(input=photos, backend="metal")
        with patch.object(flow.sys, "platform", "win32"), patch.object(flow.subprocess, "Popen") as launch:
            for out in (self.work, photos / "inside", self.work / "new"):
                args.output = out
                with self.assertRaises(ValueError):
                    flow.run_pipeline(args)
            launch.assert_not_called()

    def test_failed_photo_stage_does_not_publish_or_invoke_external_commands(self):
        photos = self.work / "photos"
        photos.mkdir()
        brush = self.work / "brush"
        brush.touch()
        args = SimpleNamespace(input=photos, output=self.work / "new", openmvs_bin=self.work,
                               brush=brush, backend="cpu", guided=True, smoke=True)

        def prepare(source, work, width, features, patch_match):
            self.assertEqual(source, photos)
            self.assertEqual(width, 960)
            self.assertTrue(patch_match)
            (work / "partial").touch()
            raise ValueError("照片不足")

        with patch.object(flow.runpy, "run_path", return_value={"prepare": prepare}), \
                patch.object(flow, "make_depth") as depth, patch.object(flow, "train") as train:
            with self.assertRaisesRegex(ValueError, "照片不足"):
                flow.run_pipeline(args)
            depth.assert_not_called()
            train.assert_not_called()
        self.assertFalse(args.output.exists())
        self.assertFalse(list(self.work.glob(".photo-mvs-*")))

    def test_metric_export_uses_independent_surface_and_nonmetric_export_disables_it(self):
        pipeline = runpy.run_path(str(flow.SOURCE / "mvs_pipeline.py"))
        names = ["x", "y", "z", "opacity"]
        for key, count in (("scale", 3), ("rot", 4), ("f_dc", 3), ("f_rest", 24)):
            names.extend(f"{key}_{i}" for i in range(count))
        points = np.zeros(2, dtype=[(key, "<f4") for key in names])
        points["rot_0"] = 1
        points["x"] = [1, 2]
        frame = np.eye(4)
        frame[0, 3] = 6378137.
        for metric in (True, False):
            work = self.work / str(metric)
            work.mkdir()
            PlyData([PlyElement.describe(points, "vertex")]).write(work / "model.ply")
            np.array([0, 0, 1, 0, 0, -1, .05, 3, .01], "<f4").tofile(work / "surface.bin")
            report = dict(georeference={"transform": frame.T.ravel().tolist()} if metric else None)
            (work / "visual").mkdir()
            PlyData([PlyElement.describe(points, "vertex")]).write(work / "visual/init.ply")
            trained = points.copy()
            trained["scale_0"][1] = np.log(200.)
            PlyData([PlyElement.describe(trained, "vertex")]).write(work / "model.ply")
            info = dict(steps=120, maxSplats=10, inputSplats=2, seeding=dict(core=1, added=1))
            out = flow.package(work, report, dict(count=1, seeds=1), info, pipeline)
            result = flow.load(out / "conversion-report.json")
            tiles = flow.load(out / "tileset.json")
            self.assertEqual(result["engine"], "brush-openmvs")
            self.assertEqual(result["splats"], 2)
            self.assertEqual(result["inputSplats"], 2)
            self.assertEqual(result["mvs"]["seeds"], 1)
            self.assertEqual(result["training"]["extentControl"]["limited"], 1)
            packed = PlyData.read(out / "model.ply")["vertex"].data.copy()
            self.assertAlmostEqual(np.exp(packed["scale_0"][1]), 16., places=4)
            self.assertEqual((out / "surface.bin").exists(), metric)
            self.assertFalse((out / "measure.bin").exists())
            self.assertTrue((out / "model.glb").read_bytes().startswith(b"glTF"))
            self.assertTrue((out / "model.spz").is_file())
            if metric:
                self.assertEqual(tiles["asset"]["extras"]["mvsSurface"], dict(version=1, count=1))
                self.assertEqual(result["measurePoints"], 1)
            else:
                self.assertNotIn("extras", tiles["asset"])
                self.assertNotIn("transform", tiles["root"])
                self.assertNotIn("measurePoints", result)
        points["rot_0"] = 0
        PlyData([PlyElement.describe(points, "vertex")]).write(self.work / "model.ply")
        with self.assertRaises(ValueError):
            flow.package(self.work, dict(georeference=None), dict(count=1, seeds=2),
                         dict(steps=120, maxSplats=10), pipeline)
        self.assertFalse((self.work / "output").exists())


    def test_colmap_cuda_backend_validates_probe_arguments_and_maps(self):
        fake_colmap = self.work / "colmap"
        fake_colmap.write_text("#!/bin/sh\n", encoding="utf-8")
        stereo = self.work / "dataset/stereo"
        (stereo / "depth_maps").mkdir(parents=True)
        (stereo / "normal_maps").mkdir(parents=True)

        # Reject non-CUDA device or missing tool before invoking subprocess.
        with self.assertRaisesRegex(ValueError, "cuda"):
            flow.make_depth(self.work, None, "cpu", 2560, depth_backend="colmap-cuda", tool=fake_colmap)
        with self.assertRaisesRegex(ValueError, "mvs-tool"):
            flow.make_depth(self.work, None, "cuda", 2560, depth_backend="colmap-cuda", tool=None)
        with self.assertRaisesRegex(ValueError, "外部"):
            flow.make_depth(self.work, None, "cuda", 2560, depth_backend="external", tool=fake_colmap)

        # Fail closed when COLMAP lacks CUDA support.
        no_cuda = SimpleNamespace(stdout="PatchMatchStereo.geom_consistency\nCOLMAP was compiled without CUDA")
        with patch.object(flow.subprocess, "run", return_value=no_cuda):
            with self.assertRaisesRegex(RuntimeError, "不支持 CUDA"):
                flow.make_depth(self.work, None, "cuda", 2560, depth_backend="colmap-cuda", tool=fake_colmap)

        # Successful run writes >=3 geometric depth + normal maps and logs confirmation.
        ok_probe = SimpleNamespace(stdout="Options:\n  --PatchMatchStereo.geom_consistency arg (=1)\n")
        captured = {}

        def fake_run(exe, args, work, env, title, verbose=False):
            captured.update(exe=exe, args=args, title=title)
            for i in range(3):
                (stereo / "depth_maps" / f"img{i}.jpg.geometric.bin").write_bytes(b"stub")
                (stereo / "normal_maps" / f"img{i}.jpg.geometric.bin").write_bytes(b"stub")
            return "Processing view 1 / 3\nElapsed time: 0.42 [minutes]\n"

        with patch.object(flow.subprocess, "run", return_value=ok_probe), \
                patch.object(flow, "run", side_effect=fake_run):
            lines = flow.make_depth(self.work, None, "cuda", 2560, depth_backend="colmap-cuda", tool=fake_colmap)
        self.assertEqual(captured["exe"], fake_colmap.resolve())
        self.assertEqual(captured["args"][0], "patch_match_stereo")
        self.assertIn("--PatchMatchStereo.geom_consistency", captured["args"])
        self.assertIn("--PatchMatchStereo.max_image_size", captured["args"])
        self.assertIn("-1", captured["args"])
        self.assertTrue(any("backend=cuda" in line for line in lines))

        # Refuse to overwrite an existing stereo directory.
        with self.assertRaises(FileExistsError):
            flow.make_depth(self.work, None, "cuda", 2560, depth_backend="colmap-cuda", tool=fake_colmap)


if __name__ == "__main__":
    unittest.main()
