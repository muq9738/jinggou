"""Fuse CUDA PatchMatch observations and package independent geometry and radiance."""
import runpy
import shutil
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData

SCRIPTS = Path(__file__).resolve().parent


mvs_pipeline = runpy.run_path(str(SCRIPTS / "mvs_pipeline.py"))
write_json = mvs_pipeline["write_json"]
read_json = mvs_pipeline["read_json"]
validate_surface = mvs_pipeline["validate_surface"]
fusion_views = mvs_pipeline["fusion_views"]


def fuse(work, max_seeds):
    mvs_pipeline["fuse"](work, max_seeds)
    # Keep pycolmap and torch in separate processes (different OpenMP runtimes).
    runpy.run_path(str(SCRIPTS / "cuda_train.py"))["save_cameras"](work)


def export(work, quality, steps, degree):
    report = read_json(work / "scene.json")
    training = read_json(work / "training.json")
    mvs = read_json(work / "mvs.json")
    validate_surface(work / "surface.bin", mvs["count"])
    vertices = PlyData.read(work / "model.ply")["vertex"].data
    if (not len(vertices) or len(vertices) != training["splats"]
            or training["steps"] != steps or training["shDegree"] != degree
            or not 0 < training["depthUpdates"] <= steps or not 0 < training["normalUpdates"] <= steps
            or not 3 <= training["supervisedViews"] <= mvs["fusionViews"] or not training["device"]):
        raise ValueError("训练未完成或缺少有效几何监督")
    if (sum(name.startswith("f_rest_") for name in vertices.dtype.names) != 3*((degree+1)**2-1)
            or any(not np.all(np.isfinite(vertices[k])) for k in vertices.dtype.names)):
        raise ValueError("高斯参数或球谐阶数无效")
    writer = runpy.run_path(str(SCRIPTS / "export.py"))
    xyz = writer["positions"](vertices)
    scales = writer["columns"](vertices, "scale", 3)
    rot = writer["columns"](vertices, "rot", 4)
    if np.max(scales) > 30 or np.any(np.linalg.norm(rot, axis=1) < 1e-6):
        raise ValueError("高斯尺度或四元数无效")
    geo = report["georeference"]
    tiles = writer["tileset"](xyz, scales, geo)
    output = work / "output"
    output.mkdir()
    report.update(engine="cpu" if training["device"] == "cpu" else "cuda",
                  quality=quality, steps=steps, shDegree=degree,
                  splats=len(vertices), mvs=mvs, training=training)
    if geo:
        if len(geo["transform"]) != 16:
            raise ValueError("缺少有效地理坐标变换")
        shutil.copyfile(work / "surface.bin", output / "surface.bin")
        tiles["asset"]["extras"] = {"mvsSurface": {"version": 1, "count": mvs["count"]}}
        report["measurePoints"] = mvs["count"]
    writer["serialize_splats"](output, vertices, degree)
    write_json(output / "tileset.json", tiles)
    write_json(output / "conversion-report.json", report)


if __name__ == "__main__":
    if sys.argv[1] == "fuse":
        fuse(Path.cwd(), int(sys.argv[2]))
    elif sys.argv[1] == "export":
        export(Path.cwd(), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        raise ValueError("未知 CUDA 阶段")
