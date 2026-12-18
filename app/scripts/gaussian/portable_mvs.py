"""Experimental OpenMVS + Brush workflow using only photo data and local CLIs.

Run from the source tree or the portable scripts folder. External tools are
installed separately. No PyTorch, gsplat or CUDA Python packages are used.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import platform
import re
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
from plyfile import PlyData

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "internal/gaussian"

# Where the per-view depth maps come from. "openmvs" keeps the historical
# InterfaceCOLMAP + DensifyPointCloud pair; "colmap-cuda" runs COLMAP's BSD
# CUDA patch_match_stereo directly into geometric.bin (lightweight NVIDIA
# path with no AGPL OpenMVS and no PyTorch/gsplat); "external" runs any tool
# that implements the documented COLMAP geometric-map contract; "precomputed"
# validates maps an earlier run or an offline replay already produced.
DEPTH_BACKENDS = ("openmvs", "colmap-cuda", "external", "precomputed")
# Every backend reports its compute device, so a silent downgrade is visible.
MVS_BACKENDS = ("cpu", "metal", "vulkan", "dx12", "wgpu", "cuda")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(exe, args, work, env, title, verbose=False):
    print(title, flush=True)
    with subprocess.Popen([exe, *map(str, args)], env=env, cwd=work, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, encoding="utf-8", errors="replace") as proc:
        lines = []
        try:
            for line in proc.stdout:
                lines.append(line)
                if verbose or "Refine iter " in line:
                    print(line.rstrip(), flush=True)
            code = proc.wait()
        except BaseException:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            raise
    if code:
        raise RuntimeError(f"{title} 失败 ({code})\n" + "".join(lines[-10:]))
    return "".join(lines)


def depth_options(help_text, backend, width):
    opts = ["--archive-type", 1, "--resolution-level", 0, "--max-resolution", width,
            "--number-views", 8, "--number-views-fuse", 3, "--geometric-iters", 2,
            "--estimate-roi", 0, "--crop-to-roi", 0, "--normalize-coordinates", 0,
            "--remove-dmaps", 0, "--estimate-colors", 2, "--estimate-normals", 2]
    # Some builds initialise tower-shaped flights with a synthetic cylinder.
    # Keep such proposals out of the photo-derived geometry path.
    if "--tower-mode" in help_text:
        opts += ["--tower-mode", 0]
    if backend == "cpu":
        if "--gpu-device" in help_text:
            opts += ["--gpu-device", "cpu"]
        elif "--cuda-device" in help_text:
            opts += ["--cuda-device", -2]
        # CPU-only builds omit the GPU selection option altogether.
    elif backend != "metal" or "--gpu-device" not in help_text:
        raise ValueError("当前 OpenMVS 不支持指定的深度后端")
    return opts


def openmvs_depth(work, folder, backend, width):
    suffix = ".exe" if os.name == "nt" else ""
    convert = folder / ("InterfaceCOLMAP" + suffix)
    dense = folder / ("DensifyPointCloud" + suffix)
    env = dict(os.environ)
    if sys.platform == "darwin":
        env["DYLD_LIBRARY_PATH"] = str(folder)
    info = subprocess.run([dense, "--help"], cwd=work, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", timeout=30)
    if "--resolution-level" not in info.stdout:
        raise RuntimeError("无法获取 OpenMVS 参数，请检查可执行文件和动态库")
    limits = ["--max-threads", 8, "--verbosity", 2]
    run(convert, ["-i", "dataset/", "-o", "scene.mvs", "--normalize", 0, *limits],
        work, env, "导入去畸变相机")
    opts = depth_options(info.stdout, backend, width)
    log = run(dense, ["-i", "scene.mvs", "-o", "openmvs.mvs", *opts, *limits],
              work, env, f"OpenMVS PatchMatch ({backend})")
    used_metal = "Using Metal compute backend" in log
    if (backend == "metal") != used_metal or "Using CUDA compute backend" in log:
        raise RuntimeError("深度计算日志与指定后端不符")
    return [v.strip() for v in log.splitlines() if "compute backend" in v or "CPU:" in v][:5]


def external_depth(work, tool, backend, width):
    """Run a pluggable MVS tool that writes COLMAP geometric maps directly.

    Contract: ``--dataset <work/dataset> --output <work/dataset/stereo>
    --backend <device> --max-resolution <width>``. The tool writes
    ``depth_maps/<name>.geometric.bin`` and ``normal_maps/<name>.geometric.bin``
    for every registered view and must print the adapter it really used.
    """
    if tool is None:
        raise ValueError("--depth-backend external 需要 --mvs-tool 指定外部 MVS 工具")
    tool = Path(tool).resolve(strict=True)
    if not tool.is_file():
        raise ValueError("请把 --mvs-tool 指向一个 MVS 可执行文件")
    stereo = work / "dataset/stereo"
    if any(stereo.rglob("*.geometric.bin")):
        raise FileExistsError("外部深度后端需要全新的 stereo 输出目录")
    args = ["--dataset", work / "dataset", "--output", stereo,
            "--backend", backend, "--max-resolution", width]
    log = run(tool, args, work, {k: v for k, v in os.environ.items() if not k.startswith("WGPU_")},
              f"外部 MVS PatchMatch ({backend})")
    lines = [v.strip() for v in log.splitlines() if v.strip()]
    # Never accept a silently downgraded device, e.g. a CPU fallback on a
    # machine that was supposed to use its Vulkan adapter.
    if not any(f"backend={backend}" in v.casefold() for v in lines):
        raise RuntimeError(f"外部 MVS 工具未确认实际计算后端 {backend}")
    return lines[:8]


def colmap_cuda_depth(work, tool, backend, width):
    """Run COLMAP's BSD CUDA patch_match_stereo directly into geometric maps.

    Produces dataset/stereo/{depth,normal}_maps/*.geometric.bin at the exact
    undistorted camera resolution, with no OpenMVS (AGPL) or PyTorch/gsplat
    dependency.
    """
    if tool is None:
        raise ValueError("--depth-backend colmap-cuda 需要 --mvs-tool 指定支持 CUDA 的 COLMAP 可执行文件")
    if backend != "cuda":
        raise ValueError("COLMAP CUDA 深度后端只支持 cuda 设备")
    tool = Path(tool).resolve(strict=True)
    if not tool.is_file():
        raise ValueError("请把 --mvs-tool 指向支持 CUDA 的 COLMAP 可执行文件")
    stereo = work / "dataset/stereo"
    if any(stereo.rglob("*.geometric.bin")):
        raise FileExistsError("COLMAP CUDA 深度后端需要全新的 stereo 输出目录")
    env = dict(os.environ)
    if os.name == "nt":
        # Mirror COLMAP's Windows launcher for this child process alone so its
        # bundled DLLs and Qt plugins never leak into Python or Brush.
        bin_dir = str(tool.parent)
        env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
        env["QT_PLUGIN_PATH"] = str(tool.parent.parent / "plugins")
    probe = subprocess.run([str(tool), "patch_match_stereo", "-h"], cwd=work, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           encoding="utf-8", errors="replace", timeout=30)
    if ("PatchMatchStereo.geom_consistency" not in probe.stdout
            or "without CUDA" in probe.stdout):
        raise RuntimeError("当前 COLMAP 不支持 CUDA PatchMatch，请使用带 CUDA 的 colmap 可执行文件")
    # Images in work/dataset/images are already undistorted to the target width
    # by prepare.py; -1 preserves the exact camera dimensions required downstream.
    args = [
        "patch_match_stereo",
        "--workspace_path", str(work / "dataset"),
        "--workspace_format", "COLMAP",
        "--PatchMatchStereo.geom_consistency", "1",
        "--PatchMatchStereo.filter", "1",
        "--PatchMatchStereo.window_radius", "7",
        "--PatchMatchStereo.window_step", "2",
        "--PatchMatchStereo.filter_min_ncc", "0.18",
        "--PatchMatchStereo.filter_min_triangulation_angle", "4.0",
        "--PatchMatchStereo.filter_min_num_consistent", "3",
        "--PatchMatchStereo.filter_geom_consistency_max_cost", "0.75",
        "--PatchMatchStereo.max_image_size", "-1",
        "--PatchMatchStereo.gpu_index", "0",
    ]
    log = run(tool, args, work, env, f"COLMAP CUDA PatchMatch ({backend})")
    depth_maps = sorted((stereo / "depth_maps").rglob("*.geometric.bin")) if (stereo / "depth_maps").is_dir() else []
    normal_maps = sorted((stereo / "normal_maps").rglob("*.geometric.bin")) if (stereo / "normal_maps").is_dir() else []
    if len(depth_maps) < 3 or len(normal_maps) < 3:
        raise RuntimeError("COLMAP CUDA PatchMatch 未生成足够的几何深度图与法向图")
    useful = [v.strip() for v in log.splitlines()
              if any(tag in v for tag in ("Processing view", "Elapsed time", "GPU", "CUDA"))]
    return [f"COLMAP CUDA PatchMatch {len(depth_maps)} 张 backend=cuda", *useful[-6:]]


def precomputed_depth(work, backend):
    """Accept geometric maps that already exist, for replay and unit tests."""
    folder = work / "dataset/stereo/depth_maps"
    maps = sorted(folder.rglob("*.geometric.bin")) if folder.is_dir() else []
    if not maps:
        raise ValueError("--depth-backend precomputed 需要 dataset/stereo/depth_maps 中已有几何深度图")
    return [f"几何深度图直通 {len(maps)} 张 backend={backend}"]


def make_depth(work, folder, backend, width, depth_backend="openmvs", tool=None):
    """Estimate per-view depth through the selected pluggable backend."""
    if depth_backend not in DEPTH_BACKENDS:
        raise ValueError("请选择 openmvs、colmap-cuda、external 或 precomputed 深度后端")
    if backend not in MVS_BACKENDS:
        raise ValueError("请选择受支持的深度计算设备")
    if backend == "metal" and sys.platform != "darwin":
        raise ValueError("Metal 深度后端仅供 macOS 使用")
    if depth_backend == "openmvs" and backend not in ("cpu", "metal"):
        raise ValueError("OpenMVS 深度后端只支持 cpu 或 metal")
    if depth_backend == "colmap-cuda" and backend != "cuda":
        raise ValueError("COLMAP CUDA 深度后端只支持 cuda 设备")
    if depth_backend == "external" and backend == "cuda":
        raise ValueError("外部 wgpu/通用 MVS 深度后端请使用 cpu、wgpu、vulkan、dx12 或 metal")
    print(f"深度后端 {depth_backend} ({backend})", flush=True)
    if depth_backend == "openmvs":
        return openmvs_depth(work, folder, backend, width)
    if depth_backend == "colmap-cuda":
        return colmap_cuda_depth(work, tool, backend, width)
    if depth_backend == "precomputed":
        return precomputed_depth(work, backend)
    return external_depth(work, tool, backend, width)


def training_options(quick):
    steps, resolution, budget = (120, 960, 250000) if quick else (4200, 1920, 1250000)
    return dict(total_steps=steps, max_resolution=resolution, sh_degree=2, max_splats=budget,
                refine_every=85, growth_stop_iter=steps*3//5, mean_noise_weight=3,
                lr_scale=.0045, lr_scale_end=.001, lr_mean=1.35e-5, lr_mean_end=8.e-7,
                lr_rotation=.0007, lr_coeffs_dc=.0035, lr_opac=.018, match_alpha_weight=.18,
                scale_loss_weight=4.e-7, opac_loss_weight=1.e-10, aux_loss_time=1.)


def train(work, brush, guided, targets, quick, registered, *, sheets=False):
    if sheets and not guided:
        raise ValueError("表面约束训练需要多视深度监督")
    options = training_options(quick)
    steps = options["total_steps"]
    options.update(export_path=str(work), export_every=steps, export_name="model.ply")
    args = [str(work/"visual")]
    for name, value in options.items():
        args.extend(("--" + name.replace("_", "-"), str(value)))
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("BRUSH_")}
    env.update(RAYON_NUM_THREADS="2", RUST_LOG="brush_cli=info,brush_dataset=warn")
    if sys.platform == "darwin":
        env["WGPU_BACKEND"] = "metal"
    elif sys.platform == "win32":
        env["WGPU_BACKEND"] = "vulkan"
    if guided:
        env.update(BRUSH_PHOTO_TARGETS=str(work/"targets"), BRUSH_PHOTO_WEIGHT=".003",
                   BRUSH_PHOTO_LOG="1", BRUSH_PHOTO_EVERY="4")
    if sheets:
        env["BRUSH_PHOTO_SHEETS"] = "1"
    start = time.monotonic()
    log = run(brush, args, work, env, "Brush 多视深度训练" if guided else "Brush 多视初始化及颜色训练")
    if not re.search(rf"Loaded dataset with {registered} training, 0 eval views", log):
        raise RuntimeError("训练视图与配准相机数量不符")
    uses_sheets = "photo sheets:" in log
    if uses_sheets != sheets or (sheets and "photo sheet confidence enabled" not in log):
        raise RuntimeError("Brush 表面约束模式与训练配置不符，请检查定制训练器和多视权重")
    records = [line.split() for line in log.splitlines() if line.startswith("depth_step ")]
    count = 0
    if guided:
        if len(records) != steps // 4 or targets < 3:
            raise RuntimeError("未确认深度监督，请使用具备 BRUSH_PHOTO_TARGETS 接口的实验版 Brush")
        for i, row in enumerate(records):
            if (len(row) != 10 or int(row[1]) != i * 4 or int(row[2]) != i % targets
                    or not 0 <= int(row[7]) <= int(row[4]) or not np.isfinite(float(row[9]))):
                raise ValueError("训练的深度监督记录无效")
            count += int(row[7])
        if not count:
            raise ValueError("没有通过可见性检查的训练样本")
    return dict(steps=steps, maxResolution=options["max_resolution"], maxSplats=options["max_splats"],
                shDegree=options["sh_degree"], alphaWeight=options["match_alpha_weight"],
                guided=guided, sheetSupervision=sheets, depthViews=targets, depthUpdates=len(records), depthSamples=count,
                seconds=round(time.monotonic() - start, 3))


def navigation_sphere(vertices, export):
    """Initial camera only. Keep all splats and the complete culling bounds.

    The SPZ alpha channel is an unsigned byte. A few fully transparent
    outliers can lie many scene diameters away from the photographed area.
    Include every single nonzero encoded alpha at its full three-sigma extent.
    """
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for start in range(0, len(vertices), 131072):
        part = vertices[start:start + 131072]
        alpha = export["quantize"](export["expit"](part["opacity"]) * 255)
        visible = np.frombuffer(alpha, dtype="u1") > 0
        if visible.any():
            xyz = export["positions"](part)[visible]
            radius = 3 * np.exp(export["columns"](part, "scale", 3)[visible].max(1, keepdims=True))
            lo = np.minimum(lo, (xyz - radius).min(axis=0))
            hi = np.maximum(hi, (xyz + radius).max(axis=0))
    if not np.isfinite([lo, hi]).all():
        return None
    return [*((hi + lo) / 2).tolist(), float(np.linalg.norm(hi - lo) / 2)]


def write_observed(out, tiles, base, inferred, export, pipe, *, independent=False):
    """Two renderable tilesets share one coordinate frame and one photo measurement file."""
    if not inferred:
        return
    extras = tiles["asset"]["extras"]
    if "mvsSurface" not in extras:
        raise ValueError("缺少独立的多视测量表面")
    extras["visualLayers"] = dict(version=1, mode="combined", inferred=inferred)
    observed = copy.deepcopy(tiles)
    if independent:
        # Keep even the base culling bounds independent of the inferred layer.
        own = export["tileset"](export["positions"](base), export["columns"](base, "scale", 3), None)
        observed["root"]["boundingVolume"] = own["root"]["boundingVolume"]
        observed["geometricError"] = own["geometricError"]
    observed["asset"]["extras"]["visualLayers"]["mode"] = "observed"
    observed["root"]["content"]["uri"] = "observed.glb"
    spz = export["pack_spz"](base, 2)
    (out / "observed.glb").write_bytes(export["make_glb"](spz, export["positions"](base), 2))
    pipe["write_json"](out / "observed.json", observed)


def package(work, report, mvs, trainer, pipe, orbit_library=None, *, observed=False,
            guide=None, originals=None, flat_ground=False, native_detail=False, automatic=False,
            structures=False, separate_priors=False):
    export = runpy.run_path(str(SOURCE / "export.py"))
    vertices = PlyData.read(work / "model.ply")["vertex"].data
    if (not 0 < len(vertices) <= trainer["maxSplats"]
            or sum(k.startswith("f_rest_") for k in vertices.dtype.names) != 24
            or any(not np.isfinite(vertices[k]).all() for k in vertices.dtype.names)):
        raise ValueError("高斯输出数量、球谐阶数或参数无效")
    scales = export["columns"](vertices, "scale", 3)
    rotation = export["columns"](vertices, "rot", 4)
    if np.max(scales) > 30 or np.any(np.linalg.norm(rotation, axis=1) < 1e-6):
        raise ValueError("高斯尺度或四元数无效")
    if "seeding" in trainer:
        visual = runpy.run_path(str(HERE / "visual_seeds.py"))
        seeds = PlyData.read(work / "visual/init.ply")["vertex"].data
        if len(seeds) != trainer["inputSplats"]:
            raise ValueError("视觉初值与实际训练数量不一致")
        vertices = vertices.copy()
        trainer["extentControl"] = visual["limit_extents"](vertices, seeds)
        scales = export["columns"](vertices, "scale", 3)
    trainer["splats"] = len(vertices)
    report.update(engine="brush-openmvs", training=trainer, mvs=mvs, splats=len(vertices),
                  shDegree=2, inputSplats=trainer.get("inputSplats", mvs["seeds"]), steps=trainer["steps"])
    if separate_priors and (not structures or not trainer.get("seeding", {}).get("strict")
                            or trainer["seeding"]["peripheral"]):
        raise ValueError("独立推测层要求使用纯多视初值训练")
    if structures and (orbit_library is None or guide is not None):
        raise ValueError("自动结构推测需要可见性模块，不能使用人工轮廓")
    automatic = automatic or structures
    out = work / "output"
    out.mkdir()
    if orbit_library is not None:
        import pycolmap
        if not report.get("georeference"):
            raise ValueError("环绕优化需要具有可靠高程方向的地理参考")
        dataset = work / "dataset"
        model = pycolmap.Reconstruction(dataset / "sparse")
        cameras = runpy.run_path(str(HERE / "visual_seeds.py"))["cameras"](dataset, model)
        orbit = runpy.run_path(str(HERE / "orbit_refine.py"))
        if observed or automatic:
            observed_ops = runpy.run_path(str(HERE / "observed_refine.py"))
            if automatic:
                fit = runpy.run_path(str(HERE / "automatic_surfaces.py"))["refine"]
                result = fit(vertices, cameras, dataset / "images", orbit_library,
                             orbit, observed_ops, originals, flat_ground, native_detail, strict=separate_priors)
                vertices, stats = result[:2]
                engine = "brush-openmvs-auto"
                if structures:
                    prior = runpy.run_path(str(HERE / "architectural_prior.py"))
                    base, extra, details = prior["refine"](
                        vertices, stats, cameras, dataset / "images", orbit_library, orbit, observed_ops
                    )
                    if separate_priors:
                        # The real-image fit is now final. Neither guessed geometry nor
                        # its visibility can affect base colours, training or measurements.
                        budget = 35000 if report.get("quality") == "smoke" else 175000
                        direct, estimated, details["margin"] = visual["peripheral_layers"](
                            dataset, cameras, seeds, budget, dtype=base.dtype
                        )
                        extra = prior["assemble_hypotheses"](
                            extra, result[2], direct, estimated, cameras, orbit, details
                        )
                    report["layers"] = prior["save_layers"](out, base, extra, details)
                    vertices = np.concatenate((base, extra)) if len(extra) else base
                    engine = "brush-openmvs-structure"
                    print(f"实拍基底 {len(base)} 个高斯，独立推测结构 {len(extra)} 个，仅供漫游", flush=True)
            else:
                vertices, stats = observed_ops["refine"](vertices, cameras, dataset / "images", orbit_library,
                                                         orbit, guide, originals, flat_ground, native_detail)
                engine = "brush-openmvs-observed"
            print(f"按实拍细分 {stats['subdivided']} 个高斯，增加 {stats['photoSamples']} 个"
                  f"照片采样点、{stats.get('sourceSamples', 0)} 个轮廓采样点，测量表面保持独立", flush=True)
        else:
            vertices, stats = orbit["refine"](vertices, cameras, dataset / "images", orbit_library)
            engine = "brush-openmvs-orbit"
            print(f"环绕外观新增估计地面 {stats['terrain']}、遮挡层 {stats['wall']}，测量表面保持独立", flush=True)
        scales = export["columns"](vertices, "scale", 3)
        report.update(engine=engine, orbit=stats, splats=len(vertices))
    tiles = export["tileset"](export["positions"](vertices), scales, report["georeference"])
    if report["georeference"]:
        pipe["validate_surface"](work / "surface.bin", mvs["count"])
        (work / "surface.bin").rename(out / "surface.bin")
        tiles["asset"]["extras"] = dict(mvsSurface=dict(version=1, count=mvs["count"]))
        sphere = navigation_sphere(base if separate_priors else vertices, export)
        if sphere:
            tiles["asset"]["extras"]["navigationSphere"] = sphere
        report["measurePoints"] = mvs["count"]
    export["serialize_splats"](out, vertices, 2)
    if structures:
        write_observed(out, tiles, base, len(extra), export, pipe, independent=separate_priors)
    pipe["write_json"](out / "tileset.json", tiles)
    pipe["write_json"](out / "conversion-report.json", report)
    return out


def run_pipeline(args):
    photos, output = args.input.resolve(strict=True), args.output.resolve()
    if not photos.is_dir() or output.exists() or photos == output or photos in output.parents:
        raise ValueError("请指定照片目录和位于其外的全新输出路径")
    depth_backend = getattr(args, "depth_backend", None) or "openmvs"
    default_device = "cuda" if depth_backend == "colmap-cuda" else ("metal" if sys.platform == "darwin" else "cpu")
    backend = args.backend or default_device
    tool = getattr(args, "mvs_tool", None)
    if depth_backend not in DEPTH_BACKENDS:
        raise ValueError("请选择 openmvs、colmap-cuda、external 或 precomputed 深度后端")
    if backend not in MVS_BACKENDS:
        raise ValueError("请选择受支持的深度计算设备")
    if backend == "metal" and sys.platform != "darwin":
        raise ValueError("Metal 深度后端仅供 macOS 使用")
    if depth_backend == "openmvs" and backend not in ("cpu", "metal"):
        raise ValueError("OpenMVS 深度后端只支持 cpu 或 metal")
    if depth_backend == "colmap-cuda" and backend != "cuda":
        raise ValueError("COLMAP CUDA 深度后端只支持 cuda 设备")
    if depth_backend == "external" and backend == "cuda":
        raise ValueError("外部 wgpu/通用 MVS 深度后端请使用 cpu、wgpu、vulkan、dx12 或 metal")
    if depth_backend in ("external", "colmap-cuda") and tool is None:
        raise ValueError(f"--depth-backend {depth_backend} 需要 --mvs-tool 指定 MVS 可执行文件")
    folder = getattr(args, "openmvs_bin", None)
    if depth_backend == "openmvs" and folder is None:
        raise ValueError("请用 --openmvs-bin 指定 OpenMVS 可执行文件所在目录")
    folder = folder.resolve(strict=True) if folder is not None else None
    brush = args.brush.resolve(strict=True)
    orbit_library = getattr(args, "orbit_library", None)
    outlines = getattr(args, "photo_outlines", None)
    flat_ground = getattr(args, "flat_ground", False)
    native_detail = getattr(args, "native_detail", False)
    structures = getattr(args, "complete_structures", False)
    sheets = getattr(args, "photo_sheets", False)
    separate = getattr(args, "separate_priors", False) or sheets
    guided = getattr(args, "guided", False) or sheets
    if separate and not structures:
        raise ValueError("--separate-priors 需要 --complete-structures")
    automatic = getattr(args, "auto_surfaces", False) or structures
    if automatic and outlines is not None:
        raise ValueError("--complete-structures 或 --auto-surfaces 不能与 --photo-outlines 一起使用")
    observed = automatic or getattr(args, "observed_only", False) or outlines is not None or flat_ground or native_detail
    if observed and orbit_library is None:
        raise ValueError("V4/V5/V6 需要通过 --orbit-library 指定可见性动态库")
    guide = load(outlines) if outlines is not None else None
    if outlines is not None and (not isinstance(guide, dict) or not guide.get("surfaces")):
        raise ValueError("请提供包含实拍轮廓的 JSON 文件")
    if orbit_library is not None:
        orbit_library = orbit_library.resolve(strict=True)
        if not orbit_library.is_file():
            raise ValueError("请指定本地编译的环绕可见性动态库")
    output.parent.mkdir(parents=True, exist_ok=True)
    pipe = runpy.run_path(str(SOURCE / "mvs_pipeline.py"))
    maps = runpy.run_path(str(HERE / "openmvs_maps.py"))
    width, features, seeds = (960, 4096, 120000) if args.smoke else (2560 if structures else 2048, 7168, 510000)
    with TemporaryDirectory(prefix=".photo-mvs-", dir=output.parent) as tmp:
        work = Path(tmp)
        times = {}
        def timed(name, fn, *a, **kw):
            start = time.monotonic()
            result = fn(*a, **kw)
            times[name] = round(time.monotonic() - start, 3)
            print(f"timing {name} {times[name]}s", flush=True)
            return result
        timed("sfm", runpy.run_path(str(SOURCE / "prepare.py"))["prepare"],
              photos, work, width, features, patch_match=True)
        report = load(work / "scene.json")
        if orbit_library is not None and not report.get("georeference"):
            raise ValueError("照片 GPS 定位不足，无法确定立面方向和米制尺度。请检查 EXIF 和航线覆盖。")
        report.update(platform=platform.system(), quality="smoke" if args.smoke else "full",
                      depthBackend=backend, depthSource=depth_backend,
                      backendLog=timed("patchMatch", make_depth, work, folder, backend, width,
                                       depth_backend=depth_backend, tool=tool))
        n = timed("maps", maps["convert"], work)
        print(f"已验证 {n} 张深度与法向图", flush=True)
        combine = runpy.run_path(str(HERE / "multiview_surface.py"))["combine"] if structures else None
        mvs = timed("fusion", pipe["fuse"], work, seeds, combine=combine, consensus=structures)
        count = timed("targets", maps["targets"], work) if guided else 0
        visual = runpy.run_path(str(HERE / "visual_seeds.py"))
        init = timed("initialization", visual["build"], work / "dataset", work / "visual",
                     175000 if args.smoke else 815000, peripheral_budget=35000 if args.smoke else 175000,
                     strict=separate, targets=work / "targets" if sheets else None)
        if init["core"] != mvs["seeds"] or init["cameras"] != mvs["fusionViews"]:
            raise ValueError("视觉初值与原始多视匹配不一致")
        print(f"视觉层新增 {init['added']} 个多视初值和 {init['peripheral']} 个外围初值，"
              f"测量层保留 {mvs['count']} 点", flush=True)
        if sheets and init.get("weightedPhotos") != report["registered"]:
            raise ValueError("多视权重未覆盖所有已配准照片")
        trainer = timed("training", train, work, brush, guided, count, args.smoke, report["registered"],
                        sheets=sheets)
        trainer.update(seeding=init, inputSplats=init["total"])
        print("structure" if structures else "export", flush=True)
        out = timed("refinementExport", package, work, report, mvs, trainer, pipe, orbit_library, observed=observed,
                      guide=guide, originals=photos, flat_ground=flat_ground, native_detail=native_detail or structures,
                      automatic=automatic, structures=structures, separate_priors=separate)
        report["stageSeconds"] = times
        pipe["write_json"](out / "conversion-report.json", report)
        if output.exists():
            raise FileExistsError(output)
        out.rename(output)
    print(output / "conversion-report.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "output", "brush"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--openmvs-bin", type=Path, help="OpenMVS 可执行文件目录，仅 openmvs 深度后端需要")
    parser.add_argument("--depth-backend", choices=DEPTH_BACKENDS, default="openmvs",
                        help="深度图来源，默认沿用 OpenMVS，可换成外部工具或已有几何图")
    parser.add_argument("--mvs-tool", type=Path,
                        help="实现 COLMAP geometric 深度契约的外部 MVS 可执行文件")
    parser.add_argument("--backend", choices=MVS_BACKENDS, help="深度计算设备，Windows 默认 CPU")
    parser.add_argument("--guided", action="store_true", help="启用定制 Brush 的多视深度损失")
    parser.add_argument("--photo-sheets", action="store_true",
                        help="实验性厚度和坡度监督，需要 --complete-structures，自动分离推测层")
    parser.add_argument("--orbit-library", type=Path, help="可见性动态库，单独传入时启用 V3")
    parser.add_argument("--observed-only", action="store_true", help="V4 按实拍细化高斯，不生成估计地面和封墙")
    parser.add_argument("--auto-surfaces", action="store_true", help="V5 从照片和深度自动提取稀疏立面，检查遮挡错层")
    parser.add_argument("--separate-priors", action="store_true",
                        help="用多视初值训练，单视立面、外围和结构推测仅在基底定稿后合成")
    parser.add_argument("--complete-structures", action="store_true",
                        help="V6 自动估计建筑结构并分层导出，推测层仅供可视化，包含 V5 自动处理")
    parser.add_argument("--photo-outlines", type=Path, help="启用 V4 并按去畸变相机的像素轮廓约束窗墙和檐面")
    parser.add_argument("--flat-ground", action="store_true", help="启用 V4 并抑制地下错层，仅限平坦场地")
    parser.add_argument("--native-detail", action="store_true", help="启用 V4 并在原片分辨率下微调高斯颜色")
    parser.add_argument("--smoke", action="store_true", help="低分辨率、120 步，仅核对端到端流程")
    run_pipeline(parser.parse_args())


if __name__ == "__main__":
    main()
