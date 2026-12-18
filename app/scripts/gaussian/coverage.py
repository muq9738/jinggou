#!/usr/bin/env python3
"""Compare Gaussian scene coverage against the decoded reference mesh.

The reference mesh is used for evaluation only.  This tool never writes to a
model directory and never changes either model's point data.  All local XY
comparisons use the selected model's root transform, while world bounds are
reported after applying each root transform so callers can verify the ECEF
frame independently.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

DEFAULT_CELL_METERS = 0.5
DEFAULT_SUPPORT_RADIUS_METERS = 0.75
VISIBLE_OPACITY_LOGIT = -2.2
MAX_REFERENCE_TRIANGLES = 1_000_000
MODEL_TREE_SAMPLE_LIMIT = 360_000
FRINGE_SAMPLE_LIMIT = 180_000


def matrix_from_tileset(path: Path) -> np.ndarray:
    path = Path(path).expanduser().resolve()
    tileset_path = path / "tileset.json"
    if not tileset_path.is_file():
        raise FileNotFoundError(f"model directory must contain tileset.json: {path}")
    try:
        document = json.loads(tileset_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid tileset JSON: {tileset_path}: {exc.msg}") from exc
    values = document.get("root", {}).get("transform")
    if values is None:
        raise ValueError(f"tileset root.transform is required for world-frame comparison: {tileset_path}")
    try:
        matrix = np.asarray(values, dtype=np.float64).reshape(4, 4, order="F")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"tileset root.transform must contain 16 numbers: {tileset_path}") from exc
    rotation = matrix[:3, :3]
    if (
        not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], [0, 0, 0, 1])
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5)
    ):
        raise ValueError(f"tileset root.transform must be a finite rigid world transform: {tileset_path}")
    return matrix


def load_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read only XYZ and opacity through a read-only structured memmap."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"model directory must contain model.ply: {path}")
    names: list[str] = []
    vertex_count = None
    offset = None
    in_vertex = False
    format_name = None
    with path.open("rb") as stream:
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"PLY header is incomplete: {path}")
            try:
                text = line.decode("ascii", errors="strict").strip()
            except UnicodeDecodeError as exc:
                raise ValueError(f"PLY header is not ASCII: {path}") from exc
            if text.startswith("format "):
                format_name = text
            elif text.startswith("element vertex "):
                try:
                    vertex_count = int(text.rsplit(" ", 1)[1])
                except ValueError as exc:
                    raise ValueError(f"PLY vertex count is invalid: {path}") from exc
                in_vertex = True
            elif text.startswith("element "):
                in_vertex = False
            elif in_vertex and text.startswith("property float "):
                names.append(text.rsplit(" ", 1)[1])
            elif text == "end_header":
                offset = stream.tell()
                break
    if format_name != "format binary_little_endian 1.0":
        raise ValueError(f"PLY must use binary_little_endian 1.0: {path}")
    if vertex_count is None or vertex_count < 0 or offset is None:
        raise ValueError(f"PLY has no valid vertex element: {path}")
    if len(names) != len(set(names)) or not {"x", "y", "z", "opacity"} <= set(names):
        raise ValueError(f"PLY vertex fields must include unique float x,y,z,opacity: {path}")
    dtype = np.dtype([(name, "<f4") for name in names])
    if path.stat().st_size < offset + vertex_count * dtype.itemsize:
        raise ValueError(f"PLY is shorter than its header declares: {path}")
    data = np.memmap(path, mode="r", dtype=dtype, offset=offset, shape=(vertex_count,))
    xyz = np.column_stack((data["x"], data["y"], data["z"])).astype(np.float32, copy=False)
    opacity = np.asarray(data["opacity"])
    if not np.isfinite(xyz).all() or not np.isfinite(opacity).all():
        raise ValueError(f"PLY contains non-finite values: {path}")
    return xyz, opacity


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    # Keep local-frame work in float32.  World bounds explicitly pass float64
    # points below, where ECEF precision matters more than the extra memory.
    dtype = np.dtype("<f8") if points.dtype == np.dtype("<f8") else np.dtype("<f4")
    points = points.astype(dtype, copy=False)
    linear = matrix[:3, :3].astype(dtype, copy=False)
    translation = matrix[:3, 3].astype(dtype, copy=False)
    return points @ linear.T + translation


def resolve_report_path(report_path: Path, value: str) -> Path:
    """Resolve a report path from either the repository root or report dir."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    candidates: list[Path] = []
    repository_root = Path(__file__).resolve().parents[3]
    for base in (Path.cwd(), report_path.parent, repository_root):
        candidate = (base / path).resolve()
        if candidate not in candidates:
            candidates.append(candidate)
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    # Return the repository-root interpretation for a useful error message.
    return candidates[0]


def load_reference(directory: Path) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Load decoded triangles and their world transform.

    A plain decoded directory stores the original tileset root.  An aligned
    reference copy made by ``link_reference.py`` stores a child rigid transform
    in ``alignment-report.json``; in that case use its composed
    ``referenceToWorldTransform`` rather than the old, tilted root.
    """
    directory = Path(directory).expanduser().resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"reference directory does not exist: {directory}")
    meta_path = directory / "reference_meta.json"
    triangles_path = directory / "reference_triangles_local.f32"
    report_path = directory / "alignment-report.json"
    if meta_path.is_file() and triangles_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid reference metadata JSON: {meta_path}: {exc.msg}") from exc
        root_values = meta.get("rootTransform")
        try:
            matrix = np.asarray(root_values, dtype=np.float64).reshape(4, 4, order="F")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"reference_meta.rootTransform must contain 16 numbers: {meta_path}") from exc
        mode = "decoded-root"
        report = None
    elif report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid alignment report JSON: {report_path}: {exc.msg}") from exc
        decoded_value = report.get("decodedReferenceDirectory")
        if not decoded_value:
            raise ValueError(
                f"alignment report must name decodedReferenceDirectory: {report_path}"
            )
        decoded = resolve_report_path(report_path, str(decoded_value))
        if not (decoded / "reference_meta.json").is_file() or not (
            decoded / "reference_triangles_local.f32"
        ).is_file():
            raise FileNotFoundError(
                f"alignment report decodedReferenceDirectory is missing required files: {decoded}"
            )
        try:
            meta = json.loads((decoded / "reference_meta.json").read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid reference metadata JSON: {decoded / 'reference_meta.json'}: {exc.msg}") from exc
        values = report.get("referenceToWorldTransform")
        try:
            matrix_values = np.asarray(values, dtype=np.float64)
            if matrix_values.size != 16:
                raise ValueError
            matrix = matrix_values.reshape(4, 4, order="F" if matrix_values.ndim == 1 else "C")
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"alignment report referenceToWorldTransform must be a 4x4 matrix: {report_path}"
            ) from exc
        triangles_path = decoded / "reference_triangles_local.f32"
        mode = "aligned-child-transform"
    else:
        raise FileNotFoundError(
            f"reference directory needs reference_meta.json/reference_triangles_local.f32 "
            f"or alignment-report.json: {directory}"
        )
    rotation = matrix[:3, :3]
    if (
        not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], [0, 0, 0, 1])
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5)
    ):
        raise ValueError(f"reference world transform must be a finite rigid matrix: {directory}")
    values = np.fromfile(triangles_path, dtype="<f4")
    if len(values) % 9:
        raise ValueError(f"reference triangle stream is not divisible by 9 floats: {triangles_path}")
    triangles = values.reshape(-1, 3, 3)
    expected = int(meta.get("triangles", len(triangles)))
    if len(triangles) != expected:
        raise ValueError(f"reference triangle count mismatch: {triangles_path}")
    info: dict[str, object] = {
        "path": str(directory),
        "mode": mode,
        "triangles": len(triangles),
    }
    if report is not None:
        info["alignmentReport"] = str(report_path)
        info["decodedSource"] = str(triangles_path.parent)
    return triangles, matrix, info


def bounds(points: np.ndarray) -> dict[str, list[float]]:
    return {"min": points.min(axis=0).astype(float).tolist(), "max": points.max(axis=0).astype(float).tolist()}


def transformed_bounds(points: np.ndarray, matrix: np.ndarray) -> dict[str, list[float]]:
    """Transform an axis-aligned local box without allocating all world points."""
    local_min = points.min(axis=0).astype(np.float64)
    local_max = points.max(axis=0).astype(np.float64)
    center = (local_min + local_max) * 0.5
    half = (local_max - local_min) * 0.5
    linear = matrix[:3, :3]
    world_center = linear @ center + matrix[:3, 3]
    world_half = np.abs(linear) @ half
    return {"min": (world_center - world_half).tolist(), "max": (world_center + world_half).tolist()}


def thin(points: np.ndarray, limit: int = FRINGE_SAMPLE_LIMIT) -> np.ndarray:
    if len(points) <= limit:
        return points
    indices = np.linspace(0, len(points) - 1, limit, dtype=np.int64)
    return points[indices]


def parse_box(value: str | None) -> tuple[float, float, float, float] | None:
    if not value:
        return None
    values = tuple(float(part) for part in value.split(","))
    if len(values) != 4 or values[2] <= values[0] or values[3] <= values[1]:
        raise ValueError("box must be x0,y0,x1,y1 in the model local metre frame")
    return values


def in_box(points: np.ndarray, box: tuple[float, float, float, float] | None) -> np.ndarray:
    if box is None:
        return np.ones(len(points), dtype=bool)
    return (
        (points[:, 0] >= box[0])
        & (points[:, 0] <= box[2])
        & (points[:, 1] >= box[1])
        & (points[:, 1] <= box[3])
    )


def hit_stats(reference: np.ndarray, model: np.ndarray, radius: float) -> dict[str, float | int]:
    reference = thin(reference)
    if not len(reference) or not len(model):
        return {"reference": len(reference), "hits": 0, "coverage": 0.0, "p95NearestMeters": None}
    tree = cKDTree(model[:, :2])
    distances = tree.query(reference[:, :2], k=1, workers=2)[0]
    return {
        "reference": len(reference),
        "hits": int(np.count_nonzero(distances <= radius)),
        "coverage": float(np.mean(distances <= radius)),
        "p95NearestMeters": float(np.percentile(distances, 95)),
    }


def component_blocks(
    ref: np.ndarray,
    model: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    radius: float,
    count: int = 4,
) -> list[dict[str, float | int]]:
    """Report fixed XY blocks so a scene can name road/facade areas afterward."""
    span = np.maximum(hi - lo, 1e-6)
    rows: list[dict[str, float | int]] = []
    tree = cKDTree(model[:, :2]) if len(model) else None
    for row in range(count):
        for col in range(count):
            x0, x1 = lo[0] + span[0] * col / count, lo[0] + span[0] * (col + 1) / count
            y0, y1 = lo[1] + span[1] * row / count, lo[1] + span[1] * (row + 1) / count
            selection = (ref[:, 0] >= x0) & (ref[:, 0] < x1) & (ref[:, 1] >= y0) & (ref[:, 1] < y1)
            selected = ref[selection]
            if tree is None or not len(selected):
                hit = 0
                p95 = None
            else:
                distance = tree.query(selected[:, :2], k=1, workers=2)[0]
                hit = int(np.count_nonzero(distance <= radius))
                p95 = float(np.percentile(distance, 95))
            rows.append(
                {
                    "row": row,
                    "column": col,
                    "bounds": [float(x0), float(y0), float(x1), float(y1)],
                    "reference": len(selected),
                    "hits": hit,
                    "coverage": float(hit / len(selected)) if len(selected) else 0.0,
                    "p95NearestMeters": p95,
                }
            )
    return rows


def evaluate_model(
    model_dir: Path,
    ref_triangles_local: np.ndarray,
    ref_matrix: np.ndarray,
    base_root: np.ndarray,
    edge_mask: np.ndarray,
    reference_cells_base: np.ndarray,
    cell: float,
    radius: float,
    facade_box: tuple[float, float, float, float] | None,
    road_box: tuple[float, float, float, float] | None,
) -> dict[str, object]:
    root = matrix_from_tileset(model_dir)
    xyz, opacity = load_ply(model_dir / "model.ply")
    visible = opacity > VISIBLE_OPACITY_LOGIT
    # Drop the structured memmap view once visibility is decided. Keeping it
    # alive would retain the full interleaved PLY mapping beside the compact
    # XYZ copy and needlessly increase the process RSS.
    del opacity
    model_points = xyz[visible]
    model_points = model_points[np.isfinite(model_points).all(axis=1)]
    ref_to_model = np.linalg.inv(root) @ ref_matrix
    ref_points = transform_points(ref_triangles_local.reshape(-1, 3), ref_to_model).reshape(-1, 3, 3)
    centers = ref_points.mean(axis=1)
    normals = np.cross(
        ref_points[:, 1] - ref_points[:, 0],
        ref_points[:, 2] - ref_points[:, 0],
    )
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-8)
    ground = float(np.percentile(centers[:, 2], 15))
    fac = (np.abs(normals[:, 2]) < 0.35) & (centers[:, 2] > ground + 2.0)
    surface = (np.abs(normals[:, 2]) > 0.8) & (centers[:, 2] < ground + 2.5)
    facade = thin(centers[fac])
    surfaces = thin(centers[surface])
    # A single sampled 3-D tree is shared by facade/surface queries. The
    # deterministic cap avoids allocating several million tree nodes on large
    # PLYs while preserving the same sample for every regression run. The
    # nearest point in full 3-D naturally rejects a ground point for a facade
    # and vice versa.
    tree_points = thin(model_points, MODEL_TREE_SAMPLE_LIMIT)
    model_tree_3d = cKDTree(tree_points) if len(tree_points) else None
    if model_tree_3d is not None:
        facade_distance = model_tree_3d.query(facade, k=1, workers=2)[0]
    else:
        facade_distance = np.full(len(facade), np.inf)
    if model_tree_3d is not None:
        surface_distance = model_tree_3d.query(surfaces, k=1, workers=2)[0]
    else:
        surface_distance = np.full(len(surfaces), np.inf)

    # The grid is generated once in the balanced local frame. Convert its cell
    # centres to this model's local frame before every query. This matters when
    # a new result has a slightly different root pose or origin.
    base_to_model = np.linalg.inv(root) @ base_root
    reference_cells = transform_points(reference_cells_base, base_to_model)
    ref_xy = reference_cells[:, :2]
    model_tree = cKDTree(tree_points[:, :2]) if len(tree_points) else None
    cell_distance = model_tree.query(ref_xy, k=1, workers=2)[0] if model_tree is not None else np.full(len(ref_xy), np.inf)
    edge_distance = cell_distance[edge_mask]

    # This inverse query measures the fringe directly: how many visible model
    # points lie farther than the support radius from any reference footprint
    # cell. It is deliberately reported separately from reference coverage so
    # retaining the full scene is not penalized by silently cropping it.
    model_sample = thin(model_points, FRINGE_SAMPLE_LIMIT)
    reference_tree = cKDTree(ref_xy) if len(ref_xy) else None
    model_to_reference = (
        reference_tree.query(model_sample[:, :2], k=1, workers=2)[0]
        if reference_tree is not None and len(model_sample)
        else np.full(len(model_sample), np.inf)
    )
    outside = model_to_reference > radius
    grid_lo = reference_cells[:, :2].min(axis=0) - cell * 0.5
    grid_hi = reference_cells[:, :2].max(axis=0) + cell * 0.5
    result: dict[str, object] = {
        "path": str(model_dir),
        "rootTransformColumnMajor": root.T.flatten().tolist(),
        "localBounds": bounds(xyz),
        "worldBounds": transformed_bounds(xyz, root),
        "splats": len(xyz),
        "visibleSplatsOpacityGtLogitMinus2_2": len(model_points),
        "thresholds": {
            "cellMeters": cell,
            "xyRadiusMeters": radius,
            "opacityLogit": VISIBLE_OPACITY_LOGIT,
            "facadeNormalAbsZ": 0.35,
            "facadeHeightAboveReferenceP15Meters": 2.0,
            "surfaceNormalAbsZ": 0.8,
            "modelTreeSampleLimit": MODEL_TREE_SAMPLE_LIMIT,
        },
        "footprint": {
            "referenceCells": len(ref_xy),
            "coveredCells": int(np.count_nonzero(cell_distance <= radius)),
            "coverage": float(np.mean(cell_distance <= radius)),
            "edgeCells": int(np.count_nonzero(edge_mask)),
            "edgeCoveredCells": int(np.count_nonzero(edge_distance <= radius)),
            "edgeCoverage": float(np.mean(edge_distance <= radius)) if len(edge_distance) else 0.0,
            "p95NearestMeters": float(np.percentile(cell_distance, 95)),
            "p95EdgeNearestMeters": float(np.percentile(edge_distance, 95)) if len(edge_distance) else None,
        },
        "fringe": {
            "sampledVisibleSplats": len(model_sample),
            "outsideSupportSplats": int(np.count_nonzero(outside)),
            "outsideSupportFraction": float(np.mean(outside)) if len(outside) else 0.0,
            "p95NearestReferenceMeters": float(np.percentile(model_to_reference, 95)) if len(model_to_reference) else None,
            "p99NearestReferenceMeters": float(np.percentile(model_to_reference, 99)) if len(model_to_reference) else None,
        },
        "facade": {
            "referenceSamples": len(facade),
            "coveredSamples": int(np.count_nonzero(facade_distance <= 1.0)),
            "coverageWithin1m": float(np.mean(facade_distance <= 1.0)) if len(facade) else 0.0,
            "p95NearestMeters": float(np.percentile(facade_distance, 95)) if len(facade) else None,
            "box": list(facade_box) if facade_box else None,
        },
        "surface": {
            "referenceSamples": len(surfaces),
            "coveredSamples": int(np.count_nonzero(surface_distance <= 1.0)),
            "coverageWithin1m": float(np.mean(surface_distance <= 1.0)) if len(surfaces) else 0.0,
            "p95NearestMeters": float(np.percentile(surface_distance, 95)) if len(surfaces) else None,
            "box": list(road_box) if road_box else None,
        },
        "blocks4x4": component_blocks(reference_cells, model_points, grid_lo, grid_hi, radius),
    }
    if facade_box:
        selected = in_box(facade, facade_box)
        selected_distance = model_tree_3d.query(facade[selected], k=1, workers=2)[0] if model_tree_3d is not None else np.full(selected.sum(), np.inf)
        result["facade"]["selectedBox"] = {
            "reference": int(selected.sum()),
            "hits": int(np.count_nonzero(selected_distance <= 1.0)),
            "coverage": float(np.mean(selected_distance <= 1.0)) if len(selected_distance) else 0.0,
            "p95NearestMeters": float(np.percentile(selected_distance, 95)) if len(selected_distance) else None,
        }
    if road_box:
        selected = in_box(surfaces, road_box)
        selected_distance = model_tree_3d.query(surfaces[selected], k=1, workers=2)[0] if model_tree_3d is not None else np.full(selected.sum(), np.inf)
        result["surface"]["selectedBox"] = {
            "reference": int(selected.sum()),
            "hits": int(np.count_nonzero(selected_distance <= 1.0)),
            "coverage": float(np.mean(selected_distance <= 1.0)) if len(selected_distance) else 0.0,
            "p95NearestMeters": float(np.percentile(selected_distance, 95)) if len(selected_distance) else None,
        }
    return result


def main(args: argparse.Namespace) -> None:
    if args.cell <= 0 or not np.isfinite(args.cell):
        raise ValueError(f"--cell must be a finite positive metre value, got {args.cell!r}")
    if args.radius <= 0 or not np.isfinite(args.radius):
        raise ValueError(f"--radius must be a finite positive metre value, got {args.radius!r}")
    reference = Path(args.reference).expanduser().resolve()
    balanced = Path(args.balanced).expanduser().resolve()
    baseline = Path(args.baseline).expanduser().resolve()
    ref_triangles, ref_matrix, reference_info = load_reference(reference)
    if len(ref_triangles) > MAX_REFERENCE_TRIANGLES:
        raise ValueError(
            f"reference triangle count {len(ref_triangles)} exceeds the safety limit "
            f"{MAX_REFERENCE_TRIANGLES}: {reference}"
        )
    # Use the balanced pose for the evaluation grid. The per-model conversion
    # below keeps comparison valid if a model's world pose differs.
    base_root = matrix_from_tileset(balanced)
    base_to_ref = np.linalg.inv(base_root) @ ref_matrix
    base_triangles = transform_points(ref_triangles.reshape(-1, 3), base_to_ref).reshape(-1, 3, 3)
    centers = base_triangles.mean(axis=1)
    lo = np.floor(centers[:, :2].min(axis=0) / args.cell) * args.cell - args.cell
    hi = np.ceil(centers[:, :2].max(axis=0) / args.cell) * args.cell + args.cell
    indices = np.floor((centers[:, :2] - lo) / args.cell).astype(np.int32)
    shape = np.ceil((hi - lo) / args.cell).astype(np.int32) + 1
    valid = (indices >= 0).all(axis=1) & (indices < shape).all(axis=1)
    reference_mask = np.zeros(tuple(shape), dtype=bool)
    reference_mask[indices[valid, 0], indices[valid, 1]] = True
    edge_mask_grid = reference_mask & ~binary_erosion(reference_mask, structure=np.ones((3, 3), bool))
    reference_cells = np.argwhere(reference_mask).astype(np.float64) * args.cell + lo + args.cell * 0.5
    edge_selector = edge_mask_grid[reference_mask]
    # Ensure local grid cells are 3D for the shared block helper.
    reference_cells = np.column_stack((reference_cells, np.zeros(len(reference_cells))))
    facade_box = parse_box(args.facade_box)
    road_box = parse_box(args.road_box)
    outputs = {
        "reference": {
            **reference_info,
            "path": str(reference),
            "mode": reference_info["mode"],
            "triangles": len(ref_triangles),
            "rootTransformColumnMajor": ref_matrix.T.flatten().tolist(),
            "localBoundsInBalancedFrame": bounds(base_triangles.reshape(-1, 3)),
            "grid": {"cellMeters": args.cell, "shape": shape.tolist(), "origin": lo.tolist()},
        },
        "models": [
            evaluate_model(
                balanced,
                ref_triangles,
                ref_matrix,
                base_root,
                edge_selector,
                reference_cells,
                args.cell,
                args.radius,
                facade_box,
                road_box,
            ),
            evaluate_model(
                baseline,
                ref_triangles,
                ref_matrix,
                base_root,
                edge_selector,
                reference_cells,
                args.cell,
                args.radius,
                facade_box,
                road_box,
            ),
        ],
        "limitations": [
            "Coverage is a geometric support comparison against decoded triangle centers, not a photogrammetric accuracy certificate.",
            "The footprint radius and opacity threshold are explicit heuristics. Change --cell, --radius, and optional boxes for a new scene.",
            "Facade and surface labels use triangle normals and height bands. Texture or semantic classification is unavailable in the decoded position stream.",
            "The 4x4 blocks are stable local-frame regions so a caller can identify the neighbor building and road after inspecting one report.",
            "When an aligned reference copy is supplied, alignment-report.json's composed child transform is used; this evaluates the reference in the photo-Gaussian world frame without changing Gaussian geometry.",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(outputs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "referenceTriangles": len(ref_triangles),
        "models": [
            {
                "path": model["path"],
                "footprint": model["footprint"],
                "fringe": model["fringe"],
                "facade": model["facade"],
                "surface": model["surface"],
            }
            for model in outputs["models"]
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference",
        required=True,
        help="aligned reference directory (alignment-report.json) or decoded reference directory",
    )
    parser.add_argument(
        "--balanced",
        required=True,
        help="candidate Gaussian directory containing model.ply and tileset.json",
    )
    parser.add_argument(
        "--baseline",
        required=True,
        help="comparison Gaussian directory containing model.ply and tileset.json",
    )
    parser.add_argument("--output", required=True, help="JSON report path")
    parser.add_argument(
        "--cell",
        type=float,
        default=DEFAULT_CELL_METERS,
        help=f"XY reference raster size in metres (default: {DEFAULT_CELL_METERS})",
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=DEFAULT_SUPPORT_RADIUS_METERS,
        help=f"XY support radius in metres (default: {DEFAULT_SUPPORT_RADIUS_METERS})",
    )
    parser.add_argument("--facade-box", help="optional model-local x0,y0,x1,y1 facade box")
    parser.add_argument("--road-box", help="optional model-local x0,y0,x1,y1 low-surface box")
    try:
        main(parser.parse_args())
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.exit(2, f"coverage: {exc}\n")

