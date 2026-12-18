#!/usr/bin/env python3
"""Plan, run, and summarize a stratified photo-only Gaussian benchmark.

The manifest and photo directories are the only inputs used to build a plan or
to start a reconstruction.  Reference tiles and ``pos.csv`` are recorded only
as validation metadata and are never sent to the Gaussian API.  A separate
evaluator can be called after a successful photo reconstruction through the
environment variables documented in :func:`run_evaluator`.

The default execution is deliberately serial.  A Gaussian reconstruction is a
large shared-memory workload, so serial execution keeps a batch reproducible
and avoids two jobs competing for the same Apple Silicon unified memory.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


PHOTO_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"})
PLAN_VERSION = 1
GAUSSIAN_ENGINES = ("cuda", "brush")
DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[3] / "data" / "UAV-20261212"
DEFAULT_BATCH_ROOT = Path(__file__).resolve().parents[3] / ".agent" / "station" / "v4" / "batch"
DEFAULT_MANIFEST_NAME = "下载清单.csv"
DEFAULT_POLL_SECONDS = 2.0
DEFAULT_EVALUATOR_TIMEOUT = 3600.0
TERMINAL_STATES = frozenset({"succeeded", "failed", "canceled"})
# These checkpoints may have been written immediately before or during an API
# request.  On resume, reconcile the recorded job before submitting another
# heavy task.  ``failed`` is intentionally not included: the normal terminal
# response already proves that it is safe to retry.
INTERRUPTED_STATES = frozenset({"running", "submitted", "interrupted", "timeout"})


class BatchError(RuntimeError):
    """A user-actionable batch planning or execution error."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    """Write a checkpoint without leaving a half-written JSON file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise BatchError(f"缺少 JSON 文件：{path}") from exc
    except json.JSONDecodeError as exc:
        raise BatchError(f"JSON 无效：{path}: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise BatchError(f"JSON 顶层必须是对象：{path}")
    return value


def photo_files(directory: Path) -> list[Path]:
    """Return supported photo files without inspecting any reference files."""

    if not directory.is_dir():
        return []
    return sorted(
        (item for item in directory.iterdir() if item.is_file() and item.suffix.lower() in PHOTO_EXTENSIONS),
        key=lambda item: item.name,
    )


def _gps_value(exif: Any) -> tuple[float | None, float | None, float | None] | None:
    """Read the EXIF GPS tuple without retaining image pixels.

    Pillow is already a Gaussian runtime dependency.  Batch planning still
    works when it is unavailable, using the filename and file-size sequence as
    a conservative fallback and marking the weaker evidence in the plan.
    """

    try:
        gps = exif.get_ifd(34853)
    except (AttributeError, KeyError, ValueError, TypeError):
        return None
    if not isinstance(gps, dict) or not {2, 4} <= set(gps):
        return None

    def rational(value: Any) -> float | None:
        try:
            if isinstance(value, (tuple, list)):
                # Pillow exposes GPS degrees as three IFDRational values.  A
                # few cameras use ``(numerator, denominator)`` for one value.
                if len(value) == 2 and all(isinstance(part, (int, float)) for part in value):
                    return float(value[0]) / float(value[1])
                return sum(float(part) / (60**index) for index, part in enumerate(value))
            return float(value)
        except (TypeError, ValueError, ZeroDivisionError):
            return None

    latitude = rational(gps.get(2))
    longitude = rational(gps.get(4))
    altitude = rational(gps.get(6)) if 6 in gps else None
    if latitude is None or longitude is None:
        return None
    if str(gps.get(1, "")).upper() == "S":
        latitude = -latitude
    if str(gps.get(3, "")).upper() == "W":
        longitude = -longitude
    # GPS coordinates are evidence for the acquisition group, not a geometry
    # input.  Rounding avoids treating insignificant EXIF rational noise as a
    # different flight while preserving sub-metre movement.
    return tuple(None if value is None else round(value, 7) for value in (latitude, longitude, altitude))


def visual_complexity(files: Sequence[Path]) -> dict[str, Any]:
    """Estimate complexity from at most eight tiny grayscale thumbnails.

    This cheap acquisition proxy is independent of photo count.  It combines
    edge density, gradient-direction entropy, and center brightness variation
    and never enters reconstruction.
    """

    if not files:
        return {"source": "missing", "sampleCount": 0, "tier": "unknown"}
    try:
        from PIL import Image  # type: ignore
    except ImportError:
        return {"source": "unavailable", "sampleCount": 0, "tier": "unknown"}
    limit = min(4, len(files))
    indices = sorted({min(len(files) - 1, (index * len(files)) // limit) for index in range(limit)})
    edge_values: list[float] = []
    entropy_values: list[float] = []
    brightness_values: list[float] = []
    for index in indices:
        try:
            with Image.open(files[index]) as image:
                if hasattr(image, "draft"):
                    image.draft("L", (48, 27))
                image = image.convert("L").resize((48, 27))
                pixels = image.load()
                width, height = image.size
                bins = [0] * 8
                total = 0
                strong = 0
                values: list[int] = []
                for y in range(height):
                    for x in range(width):
                        values.append(int(pixels[x, y]))
                        if x >= width - 1 or y >= height - 1:
                            continue
                        gx = int(pixels[x + 1, y]) - int(pixels[x, y])
                        gy = int(pixels[x, y + 1]) - int(pixels[x, y])
                        magnitude = abs(gx) + abs(gy)
                        if magnitude >= 24:
                            strong += 1
                            angle = math.atan2(abs(gy), abs(gx) + 1e-9)
                            bins[min(7, int(angle / (math.pi / 2) * 8))] += 1
                            total += 1
                edge_values.append(strong / max(1, (width - 1) * (height - 1)))
                if total:
                    entropy = 0.0
                    for count in bins:
                        if count:
                            probability = count / total
                            entropy -= probability * math.log(probability)
                    entropy_values.append(entropy / math.log(8))
                else:
                    entropy_values.append(0.0)
                mean = sum(values) / max(1, len(values))
                brightness_values.append(
                    math.sqrt(sum((value - mean) ** 2 for value in values) / max(1, len(values)))
                )
        except Exception:
            continue
    if not edge_values:
        return {"source": "thumbnail-gradient", "sampleCount": 0, "tier": "unknown"}
    edge = sum(edge_values) / len(edge_values)
    entropy = sum(entropy_values) / len(entropy_values)
    brightness = sum(brightness_values) / len(brightness_values)
    score = edge * 8.0 + entropy + brightness / 64.0
    # The tier is replaced by dataset-level score quantiles after all rows are
    # read.  This initial value is useful when this helper is called alone.
    tier = "raw"
    return {
        "source": "thumbnail-gradient",
        "sampleCount": len(edge_values),
        "edgeDensity": round(edge, 5),
        "directionEntropy": round(entropy, 5),
        "brightnessStd": round(brightness, 3),
        "score": round(score, 5),
        "tier": tier,
    }


def capture_metadata(files: Sequence[Path]) -> tuple[tuple[Any, ...] | None, dict[str, Any]]:
    """Build a business-level acquisition signature without hashing bytes.

    The signature compares ordered filenames, file sizes, image dimensions,
    EXIF capture times, and GPS.  It is retained only in memory.  The plan
    records the human-auditable first/last evidence and the metadata source.
    """

    if not files:
        return None, {"source": "missing", "photoCount": 0}
    try:
        from PIL import Image  # type: ignore
    except ImportError:
        Image = None  # type: ignore[assignment]
    entries: list[tuple[Any, ...]] = []
    exif_available = Image is not None
    for path in files:
        capture_time: str | None = None
        gps: tuple[float | None, float | None, float | None] | None = None
        dimensions: tuple[int, int] | None = None
        if Image is not None:
            try:
                with Image.open(path) as image:
                    dimensions = tuple(int(part) for part in image.size)
                    exif = image.getexif()
                    capture_time = exif.get(306) or exif.get(36867) or exif.get(36868)
                    if capture_time is not None:
                        capture_time = str(capture_time)
                    gps = _gps_value(exif)
            except Exception:
                # A malformed optional EXIF block does not prevent planning.
                exif_available = False
        entries.append((path.name, int(path.stat().st_size), dimensions, capture_time, gps))
    first, last = entries[0], entries[-1]
    times = [entry[3] for entry in entries if entry[3]]
    gps_values = [entry[4] for entry in entries if entry[4] is not None]
    evidence = {
        "source": "filename-size-exif" if exif_available else "filename-size",
        "photoCount": len(entries),
        "filenameFirst": first[0],
        "filenameLast": last[0],
        "fileSizeFirst": first[1],
        "fileSizeLast": last[1],
        "dimensionsFirst": list(first[2]) if first[2] else None,
        "dimensionsLast": list(last[2]) if last[2] else None,
        "captureTimeFirst": times[0] if times else None,
        "captureTimeLast": times[-1] if times else None,
        "gpsFirst": list(gps_values[0]) if gps_values else None,
        "gpsLast": list(gps_values[-1]) if gps_values else None,
        "orderedMetadataEntries": len(entries),
    }
    return tuple(entries), evidence


def photo_tier(count: int) -> str:
    """A stable complexity proxy based solely on photo count."""

    if count <= 24:
        return "small"
    if count <= 59:
        return "medium"
    return "large"


def _required(row: Mapping[str, str], name: str, row_number: int) -> str:
    value = str(row.get(name, "")).strip()
    if not value:
        raise BatchError(f"清单第 {row_number} 行缺少字段：{name}")
    return value


def _integer(row: Mapping[str, str], name: str, row_number: int) -> int:
    value = _required(row, name, row_number)
    try:
        number = int(value)
    except ValueError as exc:
        raise BatchError(f"清单第 {row_number} 行字段 {name} 不是整数：{value}") from exc
    if number <= 0:
        raise BatchError(f"清单第 {row_number} 行字段 {name} 必须为正数：{value}")
    return number


def manifest_rows(manifest: Path, data_root: Path) -> list[dict[str, Any]]:
    """Read and validate one row per drawing number from the UTF-8-BOM CSV."""

    manifest = Path(manifest).expanduser().resolve()
    data_root = Path(data_root).expanduser().resolve()
    if not manifest.is_file():
        raise BatchError(f"找不到下载清单：{manifest}")
    rows: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    with manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise BatchError(f"下载清单没有表头：{manifest}")
        required = {"图纸编号", "场景", "原片数"}
        missing = sorted(required - set(reader.fieldnames))
        if missing:
            raise BatchError(f"下载清单缺少字段：{', '.join(missing)}")
        for row_number, row in enumerate(reader, start=2):
            identifier = _required(row, "图纸编号", row_number)
            scene = _required(row, "场景", row_number)
            count = _integer(row, "原片数", row_number)
            if identifier in seen:
                raise BatchError(
                    f"图纸编号重复：{identifier}（清单第 {seen[identifier]} 行和第 {row_number} 行）"
                )
            seen[identifier] = row_number
            input_directory = data_root / "按编号" / identifier / "photos"
            scanned = photo_files(input_directory)
            signature, evidence = capture_metadata(scanned)
            evidence["visualComplexity"] = visual_complexity(scanned)
            rows.append(
                {
                    "id": identifier,
                    "scene": scene,
                    "photo_count": count,
                    "photo_tier": photo_tier(count),
                    "photo_count_scanned": len(scanned),
                    "photo_count_matches_manifest": len(scanned) == count,
                    "capture_evidence": evidence,
                    "visual_complexity": evidence["visualComplexity"],
                    "_capture_signature": signature,
                    "input": str(input_directory),
                    # These paths are metadata for a later, independent
                    # validation command.  run_plan() never reads either one.
                    "validation_tileset": str(data_root / "按编号" / identifier / "3dtiles" / "tileset.json"),
                    "validation_pos": str(data_root / "按编号" / identifier / "pos.csv"),
                    "manifest_row": row_number,
                }
            )
    if not rows:
        raise BatchError(f"下载清单没有场景行：{manifest}")
    # Use only the thumbnail score to form three visual-complexity buckets.
    # Quantiles keep the proxy useful across cameras and resolutions while
    # remaining independent from the photo-count tier.
    scores = sorted(
        row["visual_complexity"]["score"]
        for row in rows
        if row["visual_complexity"].get("score") is not None
    )
    if scores:
        low = scores[max(0, len(scores) // 3 - 1)]
        high = scores[max(0, (2 * len(scores)) // 3 - 1)]
        for row in rows:
            proxy = row["visual_complexity"]
            score = proxy.get("score")
            if score is None:
                proxy["tier"] = "unknown"
            elif score <= low:
                proxy["tier"] = "simple"
            elif score <= high:
                proxy["tier"] = "mixed"
            else:
                proxy["tier"] = "complex"
    # Identical acquisition metadata is treated as one capture group.  This
    # prevents duplicated photo folders from being split between development
    # and holdout while keeping the comparison auditable without a digest.
    representatives: list[tuple[tuple[Any, ...], str]] = []
    for row in sorted(rows, key=lambda item: item["id"]):
        signature = row.pop("_capture_signature")
        if signature is None:
            row["capture_group"] = row["id"]
            row["duplicate_of"] = None
            continue
        representative = next((item[1] for item in representatives if item[0] == signature), None)
        if representative is None:
            representative = row["id"]
            representatives.append((signature, representative))
            row["duplicate_of"] = None
        else:
            row["duplicate_of"] = representative
        row["capture_group"] = representative
    return rows


def _holdout_indices(length: int) -> set[int]:
    """Choose an even, deterministic 20% holdout without a content hash."""

    if length < 2:
        return set()
    target = max(1, round(length * 0.2))
    # Evenly spread selections through the lexicographically sorted stratum.
    return {min(length - 1, (index * length) // target) for index in range(target)}


def split_rows(rows: Iterable[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Assign development/holdout rows using scene and photo-count strata."""

    ordered = [dict(row) for row in rows]
    # A capture group can contain multiple manifest rows.  Assign groups as a
    # unit so a duplicate photo sequence can never leak across the split.
    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ordered:
        clusters[str(row["capture_group"])].append(row)
    strata: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    for representative, cluster in clusters.items():
        cluster.sort(key=lambda row: row["id"])
        first = cluster[0]
        complexity = first.get("visual_complexity", {}).get("tier", "unknown")
        scene_names = {str(row["scene"]) for row in cluster}
        scene_label = first["scene"] if len(scene_names) == 1 else "跨场景采集组"
        strata[f"{scene_label}::{first['photo_tier']}::{complexity}"].append(cluster)
    for key in strata:
        strata[key].sort(key=lambda cluster: cluster[0]["id"])

    split_by_id: dict[str, str] = {}
    stratum_summary: dict[str, Any] = {}
    for key in sorted(strata):
        groups = strata[key]
        holdout = _holdout_indices(len(groups))
        for index, cluster in enumerate(groups):
            split = "holdout" if index in holdout else "development"
            for row in cluster:
                split_by_id[row["id"]] = split
        rows_in_stratum = [row for cluster in groups for row in cluster]
        scene_counts = Counter(row["scene"] for row in rows_in_stratum)
        stratum_summary[key] = {
            "count": len(rows_in_stratum),
            "captureGroups": len(groups),
            "development": sum(len(cluster) for index, cluster in enumerate(groups) if index not in holdout),
            "holdout": sum(len(cluster) for index, cluster in enumerate(groups) if index in holdout),
            "scene": rows_in_stratum[0]["scene"] if len(scene_counts) == 1 else "混合采集组",
            "sceneCounts": dict(sorted(scene_counts.items())),
            "photoTier": rows_in_stratum[0]["photo_tier"],
            "visualComplexityTier": rows_in_stratum[0].get("visual_complexity", {}).get("tier", "unknown"),
            "photoCountMin": min(row["photo_count"] for row in rows_in_stratum),
            "photoCountMax": max(row["photo_count"] for row in rows_in_stratum),
        }

    final_rows: list[dict[str, Any]] = []
    for row in sorted(ordered, key=lambda item: item["id"]):
        result = dict(row)
        result.pop("_capture_signature", None)
        result["split"] = split_by_id[row["id"]]
        result["stratum"] = (
            f"{row['scene']}::{row['photo_tier']}::"
            f"{row.get('visual_complexity', {}).get('tier', 'unknown')}"
        )
        final_rows.append(result)
    summary = {
        "strata": stratum_summary,
        "splits": dict(Counter(row["split"] for row in final_rows)),
        "scenes": dict(Counter(row["scene"] for row in final_rows)),
        "photoTiers": dict(Counter(row["photo_tier"] for row in final_rows)),
        "visualComplexityTiers": dict(
            Counter(row.get("visual_complexity", {}).get("tier", "unknown") for row in final_rows)
        ),
    }
    return final_rows, summary


def _path_is_inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _engine_options(settings: Mapping[str, Any]) -> dict[str, str]:
    """Omit the field for old plans so the service keeps choosing the engine."""

    if "gaussianEngine" not in settings:
        return {}
    engine = settings["gaussianEngine"]
    if engine not in GAUSSIAN_ENGINES:
        raise BatchError(f"未知高斯引擎：{engine}")
    if engine == "cuda" and settings.get("disableTerrain"):
        raise BatchError("CUDA 不支持 disableTerrain，请去掉 --disable-terrain 或使用 --engine brush")
    return {"gaussianEngine": engine}


def create_plan(
    data_root: Path,
    manifest: Path,
    batch_root: Path,
    quality: str = "balanced",
    disable_terrain: bool = False,
    engine: str | None = None,
) -> dict[str, Any]:
    data_root = Path(data_root).expanduser().resolve()
    manifest = Path(manifest).expanduser().resolve()
    batch_root = Path(batch_root).expanduser().resolve()
    if _path_is_inside(batch_root, data_root):
        raise BatchError(f"批量输出不能放在只读数据根目录内：{batch_root}")
    if quality not in {"quick", "balanced", "standard", "high"}:
        raise BatchError(f"未知高斯质量档位：{quality}")
    settings = {"type": "gaussian", "quality": quality, "disableTerrain": bool(disable_terrain)}
    if engine is not None:
        settings["gaussianEngine"] = engine
    _engine_options(settings)
    rows, summary = split_rows(manifest_rows(manifest, data_root))
    models_root = batch_root / "models"
    for row in rows:
        row["output"] = str(models_root / row["split"] / row["scene"] / row["id"])
        row["ready"] = bool(
            row["photo_count_scanned"]
            and row["photo_count_matches_manifest"]
            and Path(row["input"]).is_dir()
        )
        row["status_file"] = str(batch_root / "status" / f"{row['id']}.json")
    return {
        "schema": "uavtools-gaussian-batch-plan",
        "plan_version": PLAN_VERSION,
        "created_at": utc_now(),
        "data_root": str(data_root),
        "manifest": str(manifest),
        "batch_root": str(batch_root),
        "models_root": str(models_root),
        "reconstruction": {
            **settings,
            "uses": ["photos", "photo_count", "photo_count_tier", "visual_thumbnail_proxy", "scene"],
            "forbidden_inputs": ["3dtiles", "pos.csv", "reference_geometry", "reference_depth"],
        },
        "validation": {
            "reference_use": "post-reconstruction-only",
            "tilesets_are_metadata_only": True,
            "pos_files_are_metadata_only": True,
            "external_evaluator": "optional callback after successful photo reconstruction",
        },
        "summary": summary,
        "groups": rows,
    }


def write_plan(plan: Mapping[str, Any], path: Path, force: bool = False) -> None:
    path = Path(path).expanduser().resolve()
    if path.exists() and not force:
        raise BatchError(f"计划已存在，为保持开发/留出集冻结请使用 --force 才能替换：{path}")
    atomic_write_json(path, dict(plan))


def load_plan(path: Path) -> dict[str, Any]:
    plan = read_json(Path(path).expanduser().resolve())
    if plan.get("schema") != "uavtools-gaussian-batch-plan" or plan.get("plan_version") != PLAN_VERSION:
        raise BatchError(f"不是当前版本的批量计划：{path}")
    groups = plan.get("groups")
    if not isinstance(groups, list) or not groups:
        raise BatchError(f"批量计划没有 groups：{path}")
    _engine_options(plan["reconstruction"])
    return plan


def reconstruction_complete(output: Path) -> bool:
    output = Path(output)
    return all((output / name).is_file() and (output / name).stat().st_size > 0 for name in ("tileset.json", "conversion-report.json"))


def _check_engine(
    options: Mapping[str, str], output: Path, status: Mapping[str, Any] | None,
    *, job: Mapping[str, Any] | None = None, product: bool = False,
) -> None:
    """Avoid reusing a different engine's product, including after a lost job."""

    if not options:
        return
    expected = options["gaussianEngine"]

    def check(record: Any, field: str) -> None:
        if isinstance(record, Mapping) and field in record and record[field] != expected:
            raise BatchError(f"高斯引擎不符，计划为 {expected}，实际为 {record[field]}。"
                             f"请为不同引擎使用不同的 --batch-root，当前输出为 {output}")

    check(status, "gaussianEngine")
    for item in (job, (status or {}).get("job")):
        if isinstance(item, Mapping):
            check(item.get("spec"), "gaussianEngine")
            check(item.get("report"), "engine")
    if product:
        report = read_json(output / "conversion-report.json")
        # Older Brush exports omit this field. CUDA always writes it, so a
        # checkpoint's requested engine alone can never prove a CUDA result.
        check({"engine": report.get("engine", "brush")}, "engine")


def status_path(group: Mapping[str, Any], plan: Mapping[str, Any]) -> Path:
    value = group.get("status_file")
    return Path(value) if value else Path(plan["batch_root"]) / "status" / f"{group['id']}.json"


def read_status(group: Mapping[str, Any], plan: Mapping[str, Any]) -> dict[str, Any] | None:
    path = status_path(group, plan)
    if not path.is_file():
        return None
    try:
        value = read_json(path)
    except BatchError:
        # A truncated checkpoint is treated as interrupted and rerun.  Keep it
        # on disk so the operator can inspect the failure after the next run.
        return {"state": "interrupted", "checkpoint": str(path)}
    return value


def _json_request(base_url: str, method: str, path: str, payload: Mapping[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
    url = base_url.rstrip("/") + path
    body = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise BatchError(f"景构 API {method} {path} 返回 HTTP {exc.code}: {detail[:500]}") from exc
    except urllib.error.URLError as exc:
        raise BatchError(f"无法访问景构 API {url}: {exc.reason}") from exc
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BatchError(f"景构 API 返回不是 JSON：{url}") from exc
    if not isinstance(value, dict):
        raise BatchError(f"景构 API 返回不是对象：{url}")
    return value


def run_evaluator(command: Sequence[str] | None, group: Mapping[str, Any], plan: Mapping[str, Any], timeout: float) -> dict[str, Any] | None:
    """Run an optional post-build callback with no reference data attached.

    The callback receives ``UAV_BATCH_SCENE_ID``, ``UAV_BATCH_SCENE``,
    ``UAV_BATCH_SPLIT``, ``UAV_BATCH_INPUT``, ``UAV_BATCH_OUTPUT``,
    ``UAV_BATCH_PHOTO_COUNT``, ``UAV_BATCH_PLAN`` and post-build-only
    ``UAV_BATCH_REFERENCE_TILESET`` / ``UAV_BATCH_REFERENCE_POS`` paths.  The
    last two variables are never sent to the reconstruction API.
    """

    if not command:
        return None
    environment = os.environ.copy()
    values = {
        "UAV_BATCH_SCENE_ID": str(group["id"]),
        "UAV_BATCH_SCENE": str(group["scene"]),
        "UAV_BATCH_SPLIT": str(group["split"]),
        "UAV_BATCH_INPUT": str(group["input"]),
        "UAV_BATCH_OUTPUT": str(group["output"]),
        "UAV_BATCH_PHOTO_COUNT": str(group["photo_count"]),
        "UAV_BATCH_PLAN": str(plan.get("plan_path", "")),
        "UAV_BATCH_REFERENCE_TILESET": str(group.get("validation_tileset", "")),
        "UAV_BATCH_REFERENCE_POS": str(group.get("validation_pos", "")),
    }
    environment.update(values)
    started = time.monotonic()
    try:
        result = subprocess.run(
            list(command),
            cwd=str(Path(plan["batch_root"])),
            env=environment,
            text=True,
            capture_output=True,
            timeout=timeout if timeout > 0 else None,
            check=False,
        )
        return {
            "state": "succeeded" if result.returncode == 0 else "failed",
            "returncode": result.returncode,
            "seconds": round(time.monotonic() - started, 3),
            "stdout": result.stdout[-10000:],
            "stderr": result.stderr[-10000:],
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "state": "timeout",
            "returncode": None,
            "seconds": round(time.monotonic() - started, 3),
            "stdout": (exc.stdout or "")[-10000:] if isinstance(exc.stdout, str) else "",
            "stderr": (exc.stderr or "")[-10000:] if isinstance(exc.stderr, str) else "",
        }


class AppProcess:
    """Start a headless Jinggou app and discover its ephemeral HTTP address."""

    _URL = re.compile(r"https?://[^\s]+")

    def __init__(self, executable: Path, data_dir: Path | None = None, sidecar: Path | None = None):
        self.executable = Path(executable).expanduser().resolve()
        self.data_dir = Path(data_dir).expanduser().resolve() if data_dir else None
        self.sidecar = Path(sidecar).expanduser().resolve() if sidecar else None
        self.process: subprocess.Popen[str] | None = None
        self._lines: list[str] = []
        self._lock = threading.Lock()

    def start(self, timeout: float = 30.0) -> str:
        if not self.executable.is_file():
            raise BatchError(f"找不到景构应用：{self.executable}")
        args = [str(self.executable), "--headless", "--addr", "127.0.0.1:0", "--https-addr", "off"]
        if self.data_dir:
            args += ["--data-dir", str(self.data_dir)]
        if self.sidecar:
            args += ["--sidecar", str(self.sidecar)]
        self.process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

        def consume() -> None:
            assert self.process is not None and self.process.stdout is not None
            for line in self.process.stdout:
                with self._lock:
                    self._lines.append(line.rstrip())

        threading.Thread(target=consume, daemon=True).start()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                text = "\n".join(self._lines)
            match = self._URL.search(text)
            if match:
                return match.group(0).rstrip(".,)")
            if self.process.poll() is not None:
                detail = text[-1000:]
                raise BatchError(f"景构应用提前退出（{self.process.returncode}）：{detail}")
            time.sleep(0.1)
        self.stop()
        raise BatchError("等待景构 HTTP 地址超时")

    def stop(self) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=10)


def _select_groups(plan: Mapping[str, Any], split: str, limit: int | None, ids: set[str] | None) -> list[dict[str, Any]]:
    if split not in {"all", "development", "holdout"}:
        raise BatchError(f"未知数据集划分：{split}")
    groups = [dict(row) for row in plan["groups"] if split == "all" or row.get("split") == split]
    if ids is not None:
        groups = [row for row in groups if row["id"] in ids]
    if limit is not None:
        if limit < 0:
            raise BatchError("--limit 不能为负数")
        groups = groups[:limit]
    return groups


def _is_http_404(error: BatchError) -> bool:
    """Recognize an explicit missing-job response after an app restart."""

    return "HTTP 404" in str(error)


def _reconcile_interrupted_job(
    base_url: str,
    job_id: str | None,
    poll_seconds: float,
    wait_seconds: float,
) -> tuple[str, dict[str, Any] | None]:
    """Observe an old task before a resumed run can submit another one.

    The returned action is one of ``terminal`` (with the terminal API object),
    ``missing`` (the API explicitly forgot the job after an app restart), or
    ``active`` (the job remained non-terminal for the bounded wait).  A missing
    job is safe to replace only when the caller has no finished product to
    reuse; otherwise the product can go directly to the evaluator.
    """

    if not job_id:
        return "missing", None
    deadline = time.monotonic() + max(0.1, wait_seconds)
    while True:
        try:
            job = _json_request(base_url, "GET", f"/api/gaussian/jobs/{job_id}")
        except BatchError as exc:
            if _is_http_404(exc):
                return "missing", None
            raise
        state = str(job.get("state", ""))
        if state in TERMINAL_STATES:
            return "terminal", job
        if time.monotonic() >= deadline:
            return "active", job
        time.sleep(max(0.1, poll_seconds))


def _recovered_product_status(
    group: Mapping[str, Any],
    old: Mapping[str, Any],
    selected_quality: str,
    reason: str,
) -> dict[str, Any]:
    """Normalize an interrupted checkpoint whose finished product is usable."""

    status = dict(old)
    status.update(
        {
            "scene_id": group["id"],
            "split": group["split"],
            "scene": group["scene"],
            "photo_count": group["photo_count"],
            "photo_tier": group["photo_tier"],
            "input": group["input"],
            "output": str(group["output"]),
            "quality": selected_quality,
            "state": "succeeded",
            "recovered_from_interrupted": True,
            "recovery_reason": reason,
            "finished_at": old.get("finished_at") or utc_now(),
            "updated_at": utc_now(),
        }
    )
    return status


def _resume_existing_product(
    status: dict[str, Any],
    group: Mapping[str, Any],
    plan: Mapping[str, Any],
    checkpoint: Path,
    evaluator: Sequence[str] | None,
    evaluator_timeout: float,
) -> dict[str, Any]:
    """Persist and, when requested, validate a product recovered from a crash."""

    old_evaluation = status.get("evaluation")
    if evaluator and (not isinstance(old_evaluation, dict) or old_evaluation.get("state") != "succeeded"):
        evaluation = run_evaluator(evaluator, group, plan, evaluator_timeout)
        if evaluation is not None:
            status["evaluation"] = evaluation
            status["updated_at"] = utc_now()
    atomic_write_json(checkpoint, status)
    return status


def _cancel_job_and_wait(base_url: str, job_id: str, poll_seconds: float, wait_seconds: float) -> dict[str, Any] | None:
    """Cancel a timed-out job and wait for its terminal state.

    Returning ``None`` means the service did not acknowledge cancellation in
    time.  The caller must stop the batch in that case so a second heavy job is
    never submitted while the first may still be training.
    """

    _json_request(base_url, "POST", f"/api/gaussian/jobs/{job_id}/cancel")
    deadline = time.monotonic() + max(0.1, wait_seconds)
    while time.monotonic() < deadline:
        job = _json_request(base_url, "GET", f"/api/gaussian/jobs/{job_id}")
        if str(job.get("state", "")) in TERMINAL_STATES:
            return job
        time.sleep(max(0.1, poll_seconds))
    return None


def run_plan(
    plan: Mapping[str, Any],
    base_url: str,
    split: str = "development",
    quality: str | None = None,
    poll_seconds: float = DEFAULT_POLL_SECONDS,
    timeout: float = 0.0,
    evaluator: Sequence[str] | None = None,
    evaluator_timeout: float = DEFAULT_EVALUATOR_TIMEOUT,
    cancel_wait_seconds: float = 120.0,
    limit: int | None = None,
    ids: set[str] | None = None,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Run selected plan rows sequentially and update one status per row."""

    groups = _select_groups(plan, split, limit, ids)
    if not groups:
        raise BatchError("筛选后没有场景")
    base_url = base_url.rstrip("/")
    engine = _engine_options(plan["reconstruction"])
    selected_quality = quality or str(plan["reconstruction"].get("quality", "balanced"))
    if selected_quality not in {"quick", "balanced", "standard", "high"}:
        raise BatchError(f"未知高斯质量档位：{selected_quality}")
    results: list[dict[str, Any]] = []
    for group in groups:
        checkpoint = status_path(group, plan)
        old = read_status(group, plan)
        output = Path(group["output"])
        complete = reconstruction_complete(output)
        _check_engine(engine, output, old, product=complete)
        if old and old.get("state") == "succeeded" and complete:
            # A failed evaluator never invalidates a completed photo model.
            # Resume only the callback, keeping reconstruction immutable.
            old.update(engine)
            old_evaluation = old.get("evaluation")
            if not dry_run and evaluator and (not isinstance(old_evaluation, dict) or old_evaluation.get("state") != "succeeded"):
                evaluation = run_evaluator(evaluator, group, plan, evaluator_timeout)
                if evaluation is not None:
                    old["evaluation"] = evaluation
                    old["updated_at"] = utc_now()
                    atomic_write_json(checkpoint, old)
            results.append(old)
            continue
        if not group.get("ready", False):
            status = {
                "scene_id": group["id"],
                "split": group["split"],
                "state": "blocked",
                **engine,
                "reason": "照片目录缺失或照片数量与清单不符",
                "photo_count": group["photo_count"],
                "photo_count_scanned": group["photo_count_scanned"],
                "updated_at": utc_now(),
            }
            if not dry_run:
                atomic_write_json(checkpoint, status)
            results.append(status)
            continue
        if dry_run:
            results.append({"scene_id": group["id"], "split": group["split"], "state": "planned",
                            "output": str(output), **engine})
            continue
        interrupted_at = None
        previous_job: dict[str, Any] | None = None
        if old and str(old.get("state", "")) in INTERRUPTED_STATES:
            interrupted_at = old.get("updated_at")
            try:
                reconcile_action, previous_job = _reconcile_interrupted_job(
                    base_url,
                    str(old.get("job_id")) if old.get("job_id") else None,
                    poll_seconds,
                    cancel_wait_seconds,
                )
            except (BatchError, OSError, urllib.error.URLError) as exc:
                # The old job cannot be inspected, so submitting another one
                # would be an unsafe duplicate.  Stop at this group and leave
                # an actionable checkpoint for the next operator run.
                status = dict(old)
                status.update(
                    {
                        "scene_id": group["id"],
                        "split": group["split"],
                        "scene": group["scene"],
                        "state": "interrupted",
                        "batch_stopped": True,
                        "error": f"恢复旧任务状态失败，拒绝重复提交：{exc}",
                        "updated_at": utc_now(),
                    }
                )
                atomic_write_json(checkpoint, status)
                results.append(status)
                break

            if reconcile_action == "active":
                status = dict(old)
                status.update(
                    {
                        "scene_id": group["id"],
                        "split": group["split"],
                        "scene": group["scene"],
                        "state": "interrupted",
                        "batch_stopped": True,
                        "error": "旧任务仍未进入终态，为避免重复训练已停止批量运行",
                        "updated_at": utc_now(),
                    }
                )
                if previous_job is not None:
                    status["job"] = previous_job
                atomic_write_json(checkpoint, status)
                results.append(status)
                break

            # A terminal success or an explicitly missing task after an app
            # restart may leave a complete product behind.  Reuse it instead
            # of creating a second reconstruction request.  The 404 path is
            # deliberately limited to a complete product; otherwise a lost
            # task is safe to submit again.
            if reconstruction_complete(output) and (
                reconcile_action == "missing"
                or (reconcile_action == "terminal" and previous_job and previous_job.get("state") == "succeeded")
            ):
                _check_engine(engine, output, old, job=previous_job, product=True)
                status = _recovered_product_status(
                    group,
                    old,
                    selected_quality,
                    "旧任务已成功但状态未落盘，复用完整照片成品"
                    if reconcile_action == "terminal"
                    else "旧任务 GET 404，复用完整照片成品",
                )
                status.update(engine)
                if previous_job is not None:
                    status["job"] = previous_job
                results.append(
                    _resume_existing_product(
                        status,
                        group,
                        plan,
                        checkpoint,
                        evaluator,
                        evaluator_timeout,
                    )
                )
                continue

            if not old.get("job_id") and not reconstruction_complete(output):
                # A checkpoint written before the POST response has no way to
                # identify the possibly accepted server job.  Never guess.
                status = dict(old)
                status.update(
                    {
                        "scene_id": group["id"],
                        "split": group["split"],
                        "scene": group["scene"],
                        "state": "interrupted",
                        "batch_stopped": True,
                        "error": "中断检查点没有 job_id 且没有完整成品，拒绝重复提交",
                        "updated_at": utc_now(),
                    }
                )
                atomic_write_json(checkpoint, status)
                results.append(status)
                break

        status = {
            "scene_id": group["id"],
            "split": group["split"],
            "scene": group["scene"],
            "photo_count": group["photo_count"],
            "photo_tier": group["photo_tier"],
            "input": group["input"],
            "output": str(output),
            "quality": selected_quality,
            **engine,
            "state": "submitted",
            "updated_at": utc_now(),
        }
        if interrupted_at:
            status["resumed_from_interrupted"] = interrupted_at
        if previous_job is not None:
            status["previous_job"] = previous_job
        atomic_write_json(checkpoint, status)
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": "gaussian",
            "input": group["input"],
            "output": str(output),
            "quality": selected_quality,
            **engine,
            "disableTerrain": bool(plan["reconstruction"].get("disableTerrain", False)),
        }
        started = time.monotonic()
        try:
            created = _json_request(base_url, "POST", "/api/gaussian/jobs", payload)
            job_id = created.get("id")
            if not job_id:
                raise BatchError("景构 API 创建任务没有返回 id")
            status.update({"state": "running", "job_id": job_id, "submitted_at": utc_now()})
            atomic_write_json(checkpoint, status)
            deadline = time.monotonic() + timeout if timeout > 0 else None
            while True:
                job = _json_request(base_url, "GET", f"/api/gaussian/jobs/{job_id}")
                state = str(job.get("state", ""))
                if state in TERMINAL_STATES:
                    status.update(
                        {
                            "state": state,
                            "finished_at": utc_now(),
                            "seconds": round(time.monotonic() - started, 3),
                            "job": job,
                        }
                    )
                    if state == "succeeded":
                        if not reconstruction_complete(output):
                            status["state"] = "failed"
                            status["error"] = "任务报告成功但成品缺少 tileset.json 或 conversion-report.json"
                        else:
                            _check_engine(engine, output, status, job=created, product=True)
                            # Persist the finished photo task before launching a potentially
                            # long validation. A crash here must only retry the evaluator.
                            status["updated_at"] = utc_now()
                            atomic_write_json(checkpoint, status)
                            evaluation = run_evaluator(evaluator, group, plan, evaluator_timeout)
                            if evaluation is not None:
                                status["evaluation"] = evaluation
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    status.update({"state": "timeout", "seconds": round(time.monotonic() - started, 3), "job": job})
                    try:
                        canceled = _cancel_job_and_wait(base_url, str(job_id), poll_seconds, cancel_wait_seconds)
                    except BatchError as exc:
                        status["cancel_error"] = str(exc)
                        canceled = None
                    if canceled is None:
                        status["batch_stopped"] = True
                        status["error"] = "超时后取消任务未进入终态，为避免并行争抢已停止批量运行"
                    else:
                        status["cancel_job"] = canceled
                    break
                time.sleep(max(0.1, poll_seconds))
        except (BatchError, OSError, urllib.error.URLError) as exc:
            status.update({"state": "failed", "error": str(exc), "seconds": round(time.monotonic() - started, 3)})
        atomic_write_json(checkpoint, status)
        results.append(status)
        if status.get("batch_stopped"):
            break
    return results


def collect_report(plan: Mapping[str, Any]) -> dict[str, Any]:
    """Aggregate reconstruction and evaluator states without reading references."""

    engine = _engine_options(plan["reconstruction"])
    rows: list[dict[str, Any]] = []
    state_counts: Counter[str] = Counter()
    by_split: dict[str, Counter[str]] = defaultdict(Counter)
    by_scene: dict[str, Counter[str]] = defaultdict(Counter)
    by_tier: dict[str, Counter[str]] = defaultdict(Counter)
    eval_counts: Counter[str] = Counter()
    for group in sorted(plan["groups"], key=lambda row: row["id"]):
        status = read_status(group, plan)
        state = str(status.get("state", "pending")) if status else "pending"
        if state == "succeeded":
            _check_engine(engine, Path(group["output"]), status, product=True)
        state_counts[state] += 1
        by_split[group["split"]][state] += 1
        by_scene[group["scene"]][state] += 1
        by_tier[group["photo_tier"]][state] += 1
        evaluation = status.get("evaluation") if status else None
        if isinstance(evaluation, dict):
            eval_counts[str(evaluation.get("state", "unknown"))] += 1
        rows.append(
            {
                "scene_id": group["id"],
                "scene": group["scene"],
                "split": group["split"],
                "photo_count": group["photo_count"],
                "photo_tier": group["photo_tier"],
                "state": state,
                **engine,
                "output": group["output"],
                "status_file": str(status_path(group, plan)),
                "evaluation_state": evaluation.get("state") if isinstance(evaluation, dict) else None,
            }
        )

    def nested(value: Mapping[str, Counter[str]]) -> dict[str, dict[str, int]]:
        return {key: dict(sorted(counts.items())) for key, counts in sorted(value.items())}

    return {
        "schema": "uavtools-gaussian-batch-report",
        "generated_at": utc_now(),
        "plan": plan.get("plan_path"),
        "plan_created_at": plan.get("created_at"),
        "summary": {
            "total": len(rows),
            "states": dict(sorted(state_counts.items())),
            "by_split": nested(by_split),
            "by_scene": nested(by_scene),
            "by_photo_tier": nested(by_tier),
            "evaluations": dict(sorted(eval_counts.items())),
        },
        "groups": rows,
    }


def write_report(report: Mapping[str, Any], path: Path, csv_path: Path | None = None) -> None:
    path = Path(path).expanduser().resolve()
    atomic_write_json(path, dict(report))
    if csv_path is None:
        csv_path = path.with_suffix(".csv")
    csv_path = Path(csv_path).expanduser().resolve()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows = report.get("groups", [])
    fields = ["scene_id", "scene", "split", "photo_count", "photo_tier", "state", "evaluation_state", "output", "status_file"]
    if any("gaussianEngine" in row for row in rows):
        fields.append("gaussianEngine")
    temporary = csv_path.with_name(csv_path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, csv_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="景构纯照片高斯跨场景批量评测")
    sub = parser.add_subparsers(dest="command", required=True)

    plan_parser = sub.add_parser("plan", help="从下载清单建立并冻结开发/留出分层")
    plan_parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    plan_parser.add_argument("--manifest", type=Path)
    plan_parser.add_argument("--batch-root", type=Path, default=DEFAULT_BATCH_ROOT)
    plan_parser.add_argument("--quality", choices=("quick", "balanced", "standard", "high"), default="balanced")
    plan_parser.add_argument("--engine", choices=GAUSSIAN_ENGINES,
                             help="指定高斯引擎，默认由服务选择。横评时为两种引擎分别指定 --batch-root")
    plan_parser.add_argument("--disable-terrain", action="store_true")
    plan_parser.add_argument("--output", type=Path, help="计划 JSON，默认 batch-root/plan.json")
    plan_parser.add_argument("--force", action="store_true", help="显式替换已有计划")

    run_parser = sub.add_parser("run", help="按计划串行调用现有景构 HTTP API")
    run_parser.add_argument("--plan", type=Path, default=DEFAULT_BATCH_ROOT / "plan.json")
    run_parser.add_argument("--server-url", help="已运行景构的 HTTP 地址")
    run_parser.add_argument("--app", type=Path, help="启动 headless 景构应用并自动发现地址")
    run_parser.add_argument("--sidecar", type=Path)
    run_parser.add_argument("--data-dir", type=Path)
    run_parser.add_argument("--split", choices=("development", "holdout", "all"), default="development")
    run_parser.add_argument("--quality", choices=("quick", "balanced", "standard", "high"))
    run_parser.add_argument("--poll-seconds", type=float, default=DEFAULT_POLL_SECONDS)
    run_parser.add_argument("--timeout", type=float, default=0, help="单场景重建超时秒数，0 表示不限")
    run_parser.add_argument("--cancel-wait-seconds", type=float, default=120.0, help="重建超时后等待取消终态的秒数")
    run_parser.add_argument("--evaluator-timeout", type=float, default=DEFAULT_EVALUATOR_TIMEOUT)
    run_parser.add_argument("--limit", type=int)
    run_parser.add_argument("--id", dest="ids", action="append")
    run_parser.add_argument("--dry-run", action="store_true")
    run_parser.add_argument("--evaluator", nargs=argparse.REMAINDER, help="最后一个选项，后接外部测距/评测命令")

    report_parser = sub.add_parser("report", help="汇总每组状态、失败和未跑数量")
    report_parser.add_argument("--plan", type=Path, default=DEFAULT_BATCH_ROOT / "plan.json")
    report_parser.add_argument("--output", type=Path, help="JSON 报告，默认 batch-root/report.json")
    report_parser.add_argument("--csv", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "plan":
            data_root = args.data_root.expanduser().resolve()
            manifest = (args.manifest or data_root / DEFAULT_MANIFEST_NAME).expanduser().resolve()
            batch_root = args.batch_root.expanduser().resolve()
            output = (args.output or batch_root / "plan.json").expanduser().resolve()
            plan = create_plan(data_root, manifest, batch_root, args.quality, args.disable_terrain, args.engine)
            plan["plan_path"] = str(output)
            write_plan(plan, output, args.force)
            print(json.dumps({"plan": str(output), "summary": plan["summary"]}, ensure_ascii=False, indent=2))
            return 0
        if args.command == "run":
            plan_path = args.plan.expanduser().resolve()
            plan = load_plan(plan_path)
            plan["plan_path"] = str(plan_path)
            app_process: AppProcess | None = None
            base_url = args.server_url
            if args.app:
                if base_url:
                    raise BatchError("--server-url 与 --app 只能选一个")
                app_process = AppProcess(args.app, args.data_dir, args.sidecar)
                base_url = app_process.start()
            if not base_url:
                raise BatchError("run 需要 --server-url 或 --app")
            try:
                statuses = run_plan(
                    plan,
                    base_url,
                    args.split,
                    args.quality,
                    args.poll_seconds,
                    args.timeout,
                    args.evaluator,
                    args.evaluator_timeout,
                    args.cancel_wait_seconds,
                    args.limit,
                    set(args.ids) if args.ids else None,
                    args.dry_run,
                )
            finally:
                if app_process:
                    app_process.stop()
            print(json.dumps(statuses, ensure_ascii=False, indent=2))
            ok = all(
                item.get("state") in {"succeeded", "planned"}
                and (
                    not args.evaluator
                    or not isinstance(item.get("evaluation"), dict)
                    or item["evaluation"].get("state") == "succeeded"
                )
                for item in statuses
            )
            return 0 if ok else 2
        if args.command == "report":
            plan_path = args.plan.expanduser().resolve()
            plan = load_plan(plan_path)
            plan["plan_path"] = str(plan_path)
            output = (args.output or Path(plan["batch_root"]) / "report.json").expanduser().resolve()
            report = collect_report(plan)
            write_report(report, output, args.csv)
            print(json.dumps({"report": str(output), "summary": report["summary"]}, ensure_ascii=False, indent=2))
            return 0
    except BatchError as exc:
        print(f"batch_eval: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
