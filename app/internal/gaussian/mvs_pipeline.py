"""Fuse pinhole depth and normal observations into an independent measured surface."""
import json
import os
import runpy
from pathlib import Path, PureWindowsPath

import numpy as np
import pycolmap

SCRIPTS = Path(__file__).resolve().parent


def write_json(path, data):
    path.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _map_header(path, max_w, max_h, channels):
    with path.open("rb") as f:
        fields = []
        for _ in range(3):
            field = bytearray()
            while True:
                byte = f.read(1)
                if byte == b"&":
                    break
                if not byte or not byte.isdigit() or len(field) >= 10:
                    raise ValueError(f"深度或法向图尺寸无效 {path.name}")
                field.extend(byte)
            fields.append(int(field))
        dw, dh, dc = fields
        header_len = f.tell()
        size = f.seek(0, 2)
    if (dc != channels or dw < 1 or dh < 1 or dw > max_w or dh > max_h
            or abs(dw * max_h - dh * max_w) > max(max_w, max_h)
            or size != header_len + dw * dh * channels * 4):
        raise ValueError(f"深度或法向图尺寸无效 {path.name}")
    return dw, dh


def fusion_views(dataset):
    """Filter incomplete pairs before native fusion. Never silently read a truncated map."""
    model = pycolmap.Reconstruction(dataset / "sparse")
    stereo = dataset / "stereo"
    names = []
    for im in sorted(model.images.values(), key=lambda i: i.name):
        if not im.has_pose:
            continue
        name = PureWindowsPath(im.name)
        if name.anchor or ".." in name.parts or any(c in im.name for c in "\r\n"):
            raise ValueError("相片路径无效")
        w, h = im.camera.width, im.camera.height
        dims = None
        for folder, channels in (("depth_maps", 1), ("normal_maps", 3)):
            path = stereo / folder / (name.as_posix() + ".geometric.bin")
            if not path.is_file():
                break
            cur = _map_header(path, w, h, channels)
            if dims is not None and cur != dims:
                raise ValueError(f"深度或法向图尺寸无效 {path.name}")
            dims = cur
        else:
            names.append(im.name)
    if len(names) < 3:
        raise ValueError("至少需要三张同时拥有几何深度和法向的已配准照片")
    (stereo / "fusion.cfg").write_text("".join(n + "\n" for n in names), encoding="utf-8", newline="\n")
    return len(names)


def validate_surface(path, count):
    if not 0 < count <= 1_500_000 or path.stat().st_size != count * 36:
        raise ValueError("多视表面的长度无效")
    with path.open("rb") as f:
        for start in range(0, count, 65536):
            block = np.fromfile(f, "<f4", count=min(65536, count-start)*9).reshape(-1, 9)
            support = block[:, 7]
            if (not np.isfinite(block).all() or np.any(block[:, 6] <= 0)
                    or np.any((support < 3) | (support != np.floor(support))) or np.any(block[:, 8] < 0)
                    or np.any(np.abs(np.sum(block[:, 3:6]**2, axis=1) - 1) >= .001)):
                raise ValueError("多视表面包含无效的法向、支持数或误差")


def fuse(work, max_seeds, *, combine=None, consensus=False):
    print("fusion", flush=True)
    dataset = work / "dataset"
    views = fusion_views(dataset)
    fusion_threads = min(12, max(4, (os.cpu_count() or 4) // 2))
    pycolmap.stereo_fusion(output_path=work / "dense.ply", workspace_path=dataset,
                           input_type="geometric", output_type="ply",
                           options=pycolmap.StereoFusionOptions(
                               num_threads=fusion_threads, max_reproj_error=2.0, max_normal_error=10.0))
    print("surface", flush=True)
    mvs = runpy.run_path(str(SCRIPTS / "mvs_geometry.py"))["build"](
        work, max_seeds, combine=combine, consensus=consensus)
    validate_surface(work / "surface.bin", mvs["count"])
    if not 0 < mvs["seeds"] <= max_seeds or mvs["count"] > mvs["inputPoints"]:
        raise ValueError("多视表面和高斯初始点数量无效")
    mvs["fusionViews"] = views
    write_json(work / "mvs.json", mvs)
    return mvs
