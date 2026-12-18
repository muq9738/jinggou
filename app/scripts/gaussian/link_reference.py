"""Build an independently viewable mesh reference aligned to a photo Gaussian.

The photo Gaussian tileset is the only target coordinate system.  This command
copies the reference 3D Tiles tree, keeps the Gaussian root transform verbatim,
and places the reference subtree with a rigid child-tile transform.  It never
copies or modifies Gaussian geometry, measurement points, or sidecars.
"""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

IDENTITY = np.eye(4)


def _flat(matrix):
    """Return a 4x4 column-major JSON transform."""

    return np.asarray(matrix, dtype=float).T.reshape(-1).tolist()


def _as_list(values):
    return np.asarray(values, dtype=float).tolist()


def read_transform(values):
    """Read and validate a column-major, metre-unit rigid transform."""

    try:
        matrix = np.asarray(values, dtype=float).reshape(4, 4, order="F")
    except (TypeError, ValueError) as exc:
        raise ValueError("需要单位为米的 4x4 刚体坐标变换") from exc
    rotation = matrix[:3, :3]
    determinant = np.linalg.det(rotation) if np.isfinite(rotation).all() else np.nan
    if (
        not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], [0, 0, 0, 1])
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
        or not np.isclose(determinant, 1.0, atol=1e-5)
    ):
        raise ValueError("需要单位为米的刚体坐标变换，禁止缩放或镜像")
    return matrix


def _apply(matrix, points):
    """Apply a column-vector transform to an N x 3 array."""

    matrix = np.asarray(matrix, dtype=float)
    return np.asarray(points, dtype=float) @ matrix[:3, :3].T + matrix[:3, 3]


def _bounds(points):
    points = np.asarray(points, dtype=float)
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    return {
        "minMeters": _as_list(minimum),
        "maxMeters": _as_list(maximum),
        "centerMeters": _as_list((minimum + maximum) / 2),
        "sizeMeters": _as_list(maximum - minimum),
    }


def fit(points, triangles):
    """Conservative point-to-plane ICP, initialized from the two ENU frames."""

    centers = triangles.mean(1)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-12)
    tree = cKDTree(centers)
    span = np.max(np.ptp(np.percentile(points[:, :2], [1, 99], axis=0), axis=0))
    radius = np.linalg.norm(points[:, :2] - np.median(points[:, :2], axis=0), axis=1)
    inner = points[radius < span * 0.40]
    if len(inner) < 500 or span < 1:
        raise ValueError("场景内可供对齐的测量点不足")
    rng = np.random.default_rng(20261212)
    sample = inner[rng.choice(len(inner), min(15000, len(inner)), replace=False)]
    shift = np.array(
        [0.0, 0.0, np.percentile(centers[:, 2], 97) - np.percentile(sample[:, 2], 97)]
    )
    rotation = np.eye(3)
    for i in range(64):
        x = sample @ rotation.T + shift
        distance, index = tree.query(x, workers=2)
        n = normals[index]
        error = np.einsum("ij,ij->i", centers[index] - x, n)
        cutoff = max(0.12, 1.5 * 0.932**i)
        valid = (
            (distance < cutoff + 0.32)
            & (abs(error) < cutoff)
            & (np.linalg.norm(n, axis=1) > 0.9)
        )
        if valid.sum() < max(100, 0.25 * len(sample)):
            raise ValueError("共同覆盖不足，请核实模型是否来自同一地点")
        system = np.column_stack((np.cross(x[valid], n[valid]), n[valid]))
        step, _, rank, _ = np.linalg.lstsq(system, error[valid], rcond=None)
        if rank < 6:
            raise ValueError("共同表面的方向不足，无法确定刚体位姿")
        change = Rotation.from_rotvec(step[:3]).as_matrix()
        rotation = change @ rotation
        shift = change @ shift + step[3:]
    x = sample @ rotation.T + shift
    distance, index = tree.query(x, workers=2)
    residual = abs(np.einsum("ij,ij->i", centers[index] - x, normals[index]))
    covered = (distance < 0.44) & (residual < 0.12) & (np.linalg.norm(normals[index], axis=1) > 0.9)
    if (
        covered.mean() < 0.60
        or np.linalg.norm(shift) > span * 0.5
        or Rotation.from_matrix(rotation).magnitude() > np.deg2rad(20)
    ):
        raise ValueError("参考网格与照片模型的对齐置信度不足，未生成关联模型")
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, shift
    # These are fitting statistics. Survey accuracy needs independent control.
    stats = {
        "samples": len(sample),
        "inliers": int(covered.sum()),
        "medianPointPlaneMeters": float(np.median(residual)),
        "tiltDegrees": float(np.rad2deg(np.arccos(np.clip(rotation[2, 2], -1., 1.)))),
    }
    # The ICP sample is deliberately central. Report the same point-to-plane
    # check outside the fit region too, without moving or rescaling anything.
    check = {}
    for name, mask in (("whole", np.ones(len(points), bool)), ("outer", radius >= span * .40)):
        region = points[mask]
        if len(region) == 0:
            continue
        transformed = region @ rotation.T + shift
        d, idx = tree.query(transformed, workers=2)
        diff = np.abs(np.einsum("ij,ij->i", centers[idx] - transformed, normals[idx]))
        ok = (d < .44) & (diff < .12) & (np.linalg.norm(normals[idx], axis=1) > .9)
        check[name] = dict(samples=len(d), inliers=int(ok.sum()), ratio=float(ok.mean()),
                           medianPointPlaneMeters=float(np.median(diff)))
    stats["spatialCheck"] = check
    stats["reviewRecommended"] = any(region["ratio"] < .60 for region in check.values())
    return pose, stats


def read_points(path, width, limit):
    """Read little-endian XYZ float32 data with a strict size limit."""

    path = Path(path)
    size = path.stat().st_size
    if not size or size % (width * 4) or size > width * 4 * limit:
        raise ValueError(f"测量数据长度无效或超出上限 {path.name}")
    data = np.fromfile(path, "<f4").reshape(-1, 3)
    if not np.isfinite(data).all():
        raise ValueError(f"坐标包含非有限值 {path.name}")
    return data


def measurement_xyz(source, tileset):
    extras = tileset.get("asset", {}).get("extras", {})
    if "mvsSurface" not in extras:
        return read_points(source / "measure.bin", 3, 400_000)
    spec = extras["mvsSurface"]
    if (not isinstance(spec, dict) or spec.get("version") != 1
            or type(spec.get("count")) is not int or not 0 < spec["count"] <= 1_500_000):
        raise ValueError("多视测量表面描述无效")
    path = source / "surface.bin"
    if path.stat().st_size != 36 * spec["count"]:
        raise ValueError("测量数据长度与多视表面点数不符")
    samples = np.fromfile(path, "<f4").reshape(-1, 9)
    if (not np.isfinite(samples).all() or np.any(samples[:, 6] <= 0)
            or np.any(samples[:, 7] < 3) or np.any(samples[:, 7] != np.floor(samples[:, 7]))
            or np.any(samples[:, 8] < 0)
            or np.any(np.abs(np.sum(samples[:, 3:6]**2, axis=1) - 1) >= .001)):
        raise ValueError("多视测量表面数据无效")
    return samples[:, :3].copy()


def _reference_dir(reference):
    reference = Path(reference)
    directory = reference if reference.is_dir() else reference.parent
    tileset = directory / "tileset.json"
    if not tileset.is_file():
        raise FileNotFoundError(f"参考网格缺少 tileset.json: {tileset}")
    return directory, tileset


def _resolve_decoded(reference_dir, decoded):
    if decoded is not None:
        directory = Path(decoded)
        if not directory.is_dir():
            raise FileNotFoundError(f"解码目录不存在: {directory}")
        return directory
    candidates = (
        reference_dir,
        reference_dir.parent / "decoded",
    )
    for directory in candidates:
        if (directory / "reference_triangles_local.f32").is_file() and (
            directory / "reference_meta.json"
        ).is_file():
            return directory
    raise FileNotFoundError(
        "找不到已解码参考网格，请通过 --decoded 指定包含 "
        "reference_triangles_local.f32/reference_meta.json 的目录"
    )


def _content_uris(tile):
    content = tile.get("content")
    if isinstance(content, dict) and content.get("uri"):
        yield content["uri"]
    for item in tile.get("contents", []):
        if isinstance(item, dict) and item.get("uri"):
            yield item["uri"]
    for child in tile.get("children", []):
        yield from _content_uris(child)


def _validate_reference_assets(reference_dir, tileset):
    for uri in _content_uris(tileset["root"]):
        path = Path(uri)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"参考网格包含越界资源路径: {uri}")
        if reference_dir.resolve() not in (reference_dir / path).resolve().parents:
            raise ValueError("参考网格资源指向外部目录")
        if not (reference_dir / path).is_file():
            raise FileNotFoundError(f"参考网格资源不存在: {reference_dir / path}")


def _transform_box(volume, matrix):
    """Transform a 3D Tiles box while preserving its rigid metre scale."""

    if not isinstance(volume, dict):
        raise TypeError("参考网格根包围体缺失")
    if "box" in volume:
        values = np.asarray(volume["box"], dtype=float)
        if values.size != 12 or not np.isfinite(values).all():
            raise ValueError("参考网格根包围盒不是 12 元素 box")
        center = _apply(matrix, values[:3][None, :])[0]
        axes = values[3:].reshape(3, 3) @ matrix[:3, :3].T
        return {"box": _as_list(np.concatenate((center, axes.reshape(-1))))}
    if "sphere" in volume:
        values = np.asarray(volume["sphere"], dtype=float)
        if values.size != 4 or not np.isfinite(values).all() or values[3] < 0:
            raise ValueError("参考网格根包围盒不是有效 sphere")
        center = _apply(matrix, values[:3][None, :])[0]
        return {"sphere": _as_list(np.concatenate((center, values[3:])))}
    raise ValueError("暂不支持 region 根包围体，避免无声改变参考网格空间范围")


def _align_reference_tileset(reference_tileset, gaussian_values, child_transform):
    root = reference_tileset.get("root")
    if not isinstance(root, dict):
        raise TypeError("参考网格 tileset.root 无效")
    children = root.get("children")
    if root.get("content") or root.get("contents"):
        raise ValueError("需要无根内容的分层参考网格")
    if not children:
        raise ValueError("参考网格根节点没有子节点，无法写入子节点刚体变换")

    # Keep the exact JSON values from the Gaussian tileset.  Re-serializing a
    # matrix computed here could introduce a visible origin/rounding delta.
    root["transform"] = list(gaussian_values)
    root["boundingVolume"] = _transform_box(root.get("boundingVolume"), child_transform)
    for child in children:
        old_values = child.get("transform", _flat(IDENTITY))
        old_transform = read_transform(old_values)
        child["transform"] = _flat(child_transform @ old_transform)
    return reference_tileset


def _load_decoded(decoded_dir):
    meta_path = decoded_dir / "reference_meta.json"
    triangles_path = decoded_dir / "reference_triangles_local.f32"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    triangles = read_points(triangles_path, 9, 1_000_000)
    triangle_count = int(meta.get("triangles", -1))
    if triangle_count <= 0 or len(triangles) != triangle_count * 3:
        raise ValueError("三角形数与解码参考数据描述不一致")
    return meta, triangles.reshape(-1, 3, 3).astype(float)


def _report(
    source,
    reference_dir,
    decoded_dir,
    gaussian_values,
    reference_values,
    child_transform,
    fit_stats,
    reference_points,
):
    gaussian_root = read_transform(gaussian_values)
    reference_root = read_transform(reference_values)
    total_transform = gaussian_root @ child_transform
    before_world = _apply(reference_root, reference_points)
    after_world = _apply(total_transform, reference_points)
    displacement = np.linalg.norm(after_world - before_world, axis=1)
    root_delta = reference_root[:3, 3] - gaussian_root[:3, 3]
    return {
        "schema": "jinggou.reference-alignment.v2",
        "units": "meters",
        "sourceGaussianTileset": str(Path(source) / "tileset.json"),
        "sourceReferenceTileset": str(reference_dir / "tileset.json"),
        "decodedReferenceDirectory": str(decoded_dir),
        "gaussianRootTransform": list(gaussian_values),
        "originalReferenceRootTransform": list(reference_values),
        "referenceChildRigidTransform": _as_list(child_transform),
        "referenceToWorldTransform": _as_list(total_transform),
        "scale": 1.0,
        "triangles": int(len(reference_points) // 3),
        "originalReferenceWorldBounds": _bounds(before_world),
        "alignedReferenceWorldBounds": _bounds(after_world),
        "worldCoordinateDifference": {
            "rootTranslationReferenceMinusGaussianMeters": _as_list(root_delta),
            "rootTranslationNormMeters": float(np.linalg.norm(root_delta)),
            "pairedVertexDisplacementMeters": {
                "min": float(displacement.min()),
                "median": float(np.median(displacement)),
                "p95": float(np.percentile(displacement, 95)),
                "max": float(displacement.max()),
            },
        },
        "fit": fit_stats,
    }


def link(source, reference, output, decoded=None):
    """Create an aligned reference copy without mutating the Gaussian output."""

    source = Path(source)
    output = Path(output)
    if output.exists():
        raise FileExistsError("请指定尚不存在的输出目录")
    gaussian_tileset_path = source / "tileset.json"
    if not gaussian_tileset_path.is_file():
        raise FileNotFoundError(f"照片高斯成果缺少 tileset.json: {gaussian_tileset_path}")
    gaussian_tileset = json.loads(gaussian_tileset_path.read_text(encoding="utf-8"))
    gaussian_root = gaussian_tileset.get("root", {})
    gaussian_values = gaussian_root.get("transform")
    gaussian_transform = read_transform(gaussian_values)

    reference_dir, reference_tileset_path = _reference_dir(reference)
    reference_tileset = json.loads(reference_tileset_path.read_text(encoding="utf-8"))
    if any(parent.resolve() in output.resolve().parents for parent in (reference_dir, source)):
        raise ValueError("对照副本请放在两个源目录之外")
    _validate_reference_assets(reference_dir, reference_tileset)
    reference_root = reference_tileset.get("root", {})
    reference_values = reference_root.get("transform")
    reference_transform = read_transform(reference_values)
    decoded_dir = _resolve_decoded(reference_dir, decoded)
    meta, reference_points = _load_decoded(decoded_dir)
    meta_transform = read_transform(meta.get("rootTransform"))
    if not np.allclose(reference_transform, meta_transform, rtol=0, atol=1e-5):
        raise ValueError("tileset 根坐标与 reference_meta.json 的 rootTransform 不一致")

    points = measurement_xyz(source, gaussian_tileset).astype(float)
    initial = np.linalg.inv(gaussian_transform) @ reference_transform
    initial_points = _apply(initial, reference_points)
    adjustment, fit_stats = fit(points, initial_points.reshape(-1, 3, 3))
    # fit() maps photo-local points into the reference's initial Gaussian
    # frame.  The reference subtree needs the inverse map to land in the
    # photo-Gaussian frame, followed by the root-frame initialization.
    child_transform = np.linalg.inv(adjustment) @ initial
    # Explicitly validate that the output placement is rigid and scale 1.0.
    read_transform(_flat(child_transform))
    aligned_tileset = _align_reference_tileset(
        reference_tileset,
        gaussian_values,
        child_transform,
    )
    alignment_report = _report(
        source,
        reference_dir,
        decoded_dir,
        gaussian_values,
        reference_values,
        child_transform,
        fit_stats,
        reference_points.reshape(-1, 3),
    )
    aligned_tileset.setdefault("extras", {})["jinggouReferenceAlignment"] = {
        "report": "alignment-report.json",
        "scale": 1.0,
        "coordinateSystem": "photo-gaussian-root",
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=str(output.parent)) as staging:
        temp = Path(staging) / "reference"
        temp.mkdir()
        for uri in set(_content_uris(reference_tileset["root"])):
            target = temp / uri
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(reference_dir / uri, target)
        (temp / "tileset.json").write_text(
            json.dumps(aligned_tileset, indent=2, allow_nan=False), encoding="utf-8"
        )
        (temp / "alignment-report.json").write_text(
            json.dumps(alignment_report, indent=2, allow_nan=False), encoding="utf-8"
        )
        temp.rename(output)
    return alignment_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="照片高斯 tileset 目录")
    parser.add_argument("reference", type=Path, help="原始 3D Tiles 参考网格目录")
    parser.add_argument("output", type=Path, help="独立的对齐参考网格输出目录")
    parser.add_argument(
        "--decoded",
        type=Path,
        default=None,
        help="已解码参考三角形目录，默认在 reference 附近自动查找",
    )
    args = parser.parse_args()
    print(json.dumps(link(args.source, args.reference, args.output, args.decoded), ensure_ascii=False))
