"""Recover camera poses, align to a local frame and undistort from original photos."""
import json
import os
import re
import runpy
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from threading import Timer
from time import monotonic

import numpy as np
import pycolmap as colmap
from PIL import Image
from pyproj import Transformer

THREADS = 2
SFM_SEED = 0
SPATIAL_MIN_IMAGES = 32
SPATIAL_MIN_COVERAGE = 0.9
SPATIAL_MAX_NEIGHBORS = 9
SPATIAL_MIN_NEIGHBORS = 6
MESH_EXHAUSTIVE_LIMIT = 160
MESH_SPATIAL_MAX_NEIGHBORS = 20
EARTH_RADIUS_METERS = 6378137.0
GPS_MAX_ERROR = 3.0
VIDEO_COARSE_GPS_MAX_ERROR = 10.0
VIDEO_GPS_FALLBACK_MAX_ERROR = 6.0
VIDEO_SEQUENTIAL_OVERLAP = 15
VIDEO_SPATIAL_MAX_NEIGHBORS = 12
VIDEO_EXHAUSTIVE_LIMIT = 40
GUIDED_PAIR_BUDGET = 200
GUIDED_TIME_LIMIT = 90


def _read_xmp_text(image):
    """Return decoded XMP metadata string from a Pillow image or its file header."""
    xmp = image.info.get("xmp")
    if not xmp:
        fn = getattr(image, "filename", None)
        if fn:
            try:
                with open(fn, "rb") as f:
                    m = re.search(rb"<x:xmpmeta.*?</x:xmpmeta>", f.read(262144), re.S)
                xmp = m.group(0) if m else None
            except OSError:
                xmp = None
    if not xmp:
        return ""
    return xmp.decode("utf-8", errors="ignore") if isinstance(xmp, (bytes, bytearray)) else str(xmp)


def dji_xmp_altitudes(image, xmp_text=None):
    """Return DJI XMP (AbsoluteAltitude, RelativeAltitude); either may be None."""
    text = _read_xmp_text(image) if xmp_text is None else xmp_text
    if not text:
        return None, None

    def tag(name):
        m = (re.search(r'drone-dji:%s="([^"]+)"' % name, text)
             or re.search(r"<drone-dji:%s>\s*([^<\s]+)\s*<" % name, text))
        try:
            value = float(m.group(1)) if m else None
        except ValueError:
            return None
        return value if value is not None and np.isfinite(value) else None

    return tag("AbsoluteAltitude"), tag("RelativeAltitude")


def video_frame_time_ms(image, xmp_text=None):
    """Return uav-video:FrameTimeMilliseconds as int, or None for regular photos."""
    text = _read_xmp_text(image) if xmp_text is None else xmp_text
    if not text:
        return None
    m = (re.search(r'uav-video:FrameTimeMilliseconds="(\d+)"', text)
         or re.search(r"<uav-video:FrameTimeMilliseconds>\s*(\d+)\s*<", text))
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def is_coarse_gps(names, locations):
    """Detect 4-decimal-place (~11 m grid) quantized GPS such as Mini 2 SRT subtitles."""
    coords = [locations[n] for n in names if n in locations]
    if len(coords) < 4:
        return False
    arr = np.asarray(coords, dtype=np.float64)
    if arr.shape[1] < 2 or not np.isfinite(arr[:, :2]).all():
        return False
    q_lon = np.abs(arr[:, 0] * 1e4 - np.round(arr[:, 0] * 1e4)) < 1e-3
    q_lat = np.abs(arr[:, 1] * 1e4 - np.round(arr[:, 1] * 1e4)) < 1e-3
    return bool(np.mean(q_lon & q_lat) >= 0.8)


def apply_altitude_datum(locations, altitudes):
    """Choose per-photo heights that keep the block level and match DJI Terra's vertical datum.

    Consumer DJI drones (e.g. FC7303) write the take-off altitude as a constant XMP
    AbsoluteAltitude for every photo. DJI Terra uses that constant, which forces all cameras
    onto one plane and tilted the red-house block by 5.4 degrees. The barometric
    RelativeAltitude keeps the real height differences, so heights become
    AbsoluteAltitude + RelativeAltitude - mean(RelativeAltitude): level geometry with the
    same mean camera height as Terra. Per-photo AbsoluteAltitude (RTK) is used as-is.
    """
    names = [n for n in locations if n in altitudes]
    if len(names) != len(locations) or not names:
        return locations, "exif"
    absolute = np.array([altitudes[n][0] if altitudes[n][0] is not None else np.nan for n in names])
    relative = np.array([altitudes[n][1] if altitudes[n][1] is not None else np.nan for n in names])
    if not np.isfinite(absolute).all():
        return locations, "exif"
    if np.ptp(absolute) >= 0.05:
        return {n: (*locations[n][:2], float(a)) for n, a in zip(names, absolute)}, "xmpAbsolute"
    if not np.isfinite(relative).all() or np.ptp(relative) < 0.05:
        return locations, "exif"
    heights = absolute[0] + relative - relative.mean()
    return {n: (*locations[n][:2], float(h)) for n, h in zip(names, heights)}, "xmpTakeoffRelative"


def gps_position(image):
    def degrees(dms, ref):
        d, m, s = map(float, dms)
        return (d + m / 60 + s / 3600) * (-1 if ref in ("S", "W") else 1)

    try:
        gps = image.getexif().get_ifd(34853)
        lon = degrees(gps[4], gps[3])
        lat = degrees(gps[2], gps[1])
        alt = float(gps[6]) * (-1 if gps.get(5) in (1, b"\x01") else 1)
        if abs(lon) <= 180 and abs(lat) <= 90 and np.isfinite(alt):
            return lon, lat, alt
    except (KeyError, ValueError, TypeError, ZeroDivisionError):
        pass
    return None


def _local_gps_coordinates(names, locations):
    """Return local east/north/up-like coordinates, or None for invalid GPS."""
    try:
        coords = np.asarray([locations[name] for name in names], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return None
    if coords.shape != (len(names), 3) or not np.isfinite(coords).all():
        return None
    if ((coords[:, 0] < -180).any() or (coords[:, 0] > 180).any()
            or (coords[:, 1] < -90).any() or (coords[:, 1] > 90).any()):
        return None

    lon = np.deg2rad(coords[:, 0])
    # A circular mean keeps a local survey spanning +/-180 degrees together.
    mean_lon = np.mean(np.exp(1j * lon))
    lon0 = np.angle(mean_lon)
    if abs(mean_lon) < 1e-12 or not np.isfinite(lon0):
        lon0 = np.deg2rad(np.median(coords[:, 0]))
    lat0 = np.deg2rad(np.median(coords[:, 1]))
    lat = np.deg2rad(coords[:, 1])
    # Keep longitude differences short around the antimeridian.
    dlon = (lon - lon0 + np.pi) % (2 * np.pi) - np.pi
    local = np.column_stack((
        dlon * np.cos(lat0) * EARTH_RADIUS_METERS,
        (lat - lat0) * EARTH_RADIUS_METERS,
        coords[:, 2] - np.median(coords[:, 2]),
    ))
    return local if np.isfinite(local).all() else None


def _has_non_degenerate_gps(names, locations):
    """Check that horizontal GPS positions contain useful separation.

    Spatial pairing ignores altitude by default, so vertical-only movement and
    identical GPS tags must not select the spatial matcher. A one-dimensional
    flight line is still useful and is intentionally accepted.
    """
    local = _local_gps_coordinates(names, locations)
    if local is None or len(local) < 2:
        return False
    horizontal_span = np.ptp(local[:, :2], axis=0)
    return bool(np.linalg.norm(horizontal_span) >= 1.0)


def should_use_spatial(names, locations, resolution):
    """Select GPS-neighbour matching only for sufficiently safe large inputs."""
    image_count = len(names)
    if image_count < SPATIAL_MIN_IMAGES:
        return False
    if len(locations) != image_count or not _has_non_degenerate_gps(names, locations):
        return False
    # Keep standard/high-resolution small jobs exhaustive; spatial matching is
    # useful for quick/balanced jobs and genuinely large datasets.
    return resolution <= 1600 or image_count >= 100


def _model_stats(model):
    try:
        registered = int(model.num_reg_images())
        points = int(model.num_points3D())
    except (AttributeError, TypeError, ValueError):
        return 0, 0
    return registered, points


def _best_model(candidates):
    """Choose coverage first, then sparse-point count, ignoring empty models."""
    if candidates is None:
        return None
    values = candidates.values() if hasattr(candidates, "values") else candidates
    usable = [model for model in values if _model_stats(model)[1] > 0]
    return max(usable, key=_model_stats, default=None)


def _verification(surface_prior):
    options = colmap.TwoViewGeometryOptions()
    if surface_prior:
        # Each pair has its own estimator. Seeding only the mapper leaves
        # its input inliers dependent on the verifier's scheduling.
        options.ransac.random_seed = SFM_SEED
    return options


def _cuda_threads():
    """Worker budget shared with the Go mesh stages: about half the cores, at most 12."""
    cpus = os.cpu_count() or THREADS
    return max(THREADS, min(12, cpus // 2 if cpus >= 16 else cpus - 2))


def _colmap_env(colmap_exe):
    env = os.environ.copy()
    if os.name == "nt":
        bin_dir = str(Path(colmap_exe).resolve().parent)
        plugins = str(Path(colmap_exe).resolve().parent.parent / "plugins")
        env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
        env["QT_PLUGIN_PATH"] = plugins
    return env


def select_camera_model(patch_match, single_camera, image_count, video_frames=False):
    """Select Brown-Conrady distortion for multi-view mesh flights without introducing orbit aspect drift."""
    if not patch_match:
        return "SIMPLE_RADIAL"
    if video_frames:
        return "RADIAL"
    if single_camera and image_count >= 12:
        return "OPENCV"
    return "RADIAL" if image_count >= 6 else "SIMPLE_RADIAL"


def estimate_scene_gsd(model):
    """Estimate median ground sample distance (meters/pixel) at full photo resolution."""
    images = getattr(model, "images", None)
    if not images:
        return None
    samples = []
    for im in images.values():
        if not getattr(im, "has_pose", False):
            continue
        cam = getattr(im, "camera", None)
        if cam is None:
            continue
        focal = float(getattr(cam, "mean_focal_length", lambda: cam.params[0])())
        if not np.isfinite(focal) or focal <= 0:
            continue
        try:
            obs = [p for p in im.get_observation_points2D() if p.has_point3D()]
        except (AttributeError, RuntimeError):
            continue
        if not obs:
            continue
        step = max(1, len(obs) // 48)
        pts = np.array([model.point3D(p.point3D_id).xyz for p in obs[::step]], dtype=np.float64)
        if pts.size == 0:
            continue
        depths = (im.cam_from_world() * pts)[:, 2]
        depths = depths[np.isfinite(depths) & (depths > 0)]
        if depths.size:
            samples.append(float(np.median(depths)) / focal)
    if not samples:
        return None
    gsd = float(np.median(samples))
    return gsd if np.isfinite(gsd) and gsd > 0 else None


def _gpu_extract_and_match(colmap_exe, db, source, work, names, single_camera, image_size, features, use_spatial,
                           threads, video_frames=False, coarse_gps=False, camera_model="SIMPLE_RADIAL",
                           exhaustive_limit=100, spatial_neighbors=None):
    """Accelerate SIFT extraction and matching via CUDA COLMAP CLI; return False to fall back to pycolmap.
    COLMAP defaults num_threads to every core; FeatureMatching.num_threads also bounds geometric verification."""
    exe = Path(colmap_exe)
    if not exe.is_file():
        return False
    if spatial_neighbors is None:
        spatial_neighbors = max(SPATIAL_MAX_NEIGHBORS, 12)
    image_list = work / "sfm-images.txt"
    image_list.write_text("\n".join(names) + "\n", encoding="utf-8", newline="\n")
    env = _colmap_env(exe)
    extract_cmd = [
        str(exe), "feature_extractor",
        "--database_path", str(db),
        "--image_path", str(source),
        "--image_list_path", str(image_list),
        "--ImageReader.single_camera", "1" if single_camera else "0",
        "--ImageReader.camera_model", camera_model,
        "--FeatureExtraction.use_gpu", "1",
        "--FeatureExtraction.num_threads", str(threads),
        "--FeatureExtraction.max_image_size", str(image_size),
        "--SiftExtraction.max_num_features", str(features),
    ]
    try:
        res = subprocess.run(extract_cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0 or not db.is_file():
            return False
        print("matching", flush=True)
        if video_frames and len(names) > VIDEO_EXHAUSTIVE_LIMIT:
            # Ordered video frames benefit from guaranteed temporal continuity
            # (handling turns and oblique sweeps) plus optional GPS loop closures.
            seq_cmd = [
                str(exe), "sequential_matcher",
                "--database_path", str(db),
                "--FeatureMatching.use_gpu", "1",
                "--SequentialMatching.overlap", str(VIDEO_SEQUENTIAL_OVERLAP),
                "--SequentialMatching.quadratic_overlap", "1",
                "--FeatureMatching.num_threads", str(threads),
            ]
            res = subprocess.run(seq_cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if res.returncode != 0:
                return False
            if use_spatial:
                neighbors = max(VIDEO_SPATIAL_MAX_NEIGHBORS, 16 if coarse_gps else 12)
                spatial_cmd = [
                    str(exe), "spatial_matcher",
                    "--database_path", str(db),
                    "--FeatureMatching.use_gpu", "1",
                    "--SpatialMatching.max_num_neighbors", str(neighbors),
                    "--FeatureMatching.num_threads", str(threads),
                ]
                sp_res = subprocess.run(spatial_cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                if sp_res.returncode != 0:
                    print("视频 GPS 空间补充匹配跳过，继续使用有序时序匹配", flush=True)
        else:
            if len(names) <= exhaustive_limit:
                match_cmd = [str(exe), "exhaustive_matcher", "--database_path", str(db),
                             "--FeatureMatching.use_gpu", "1"]
            elif use_spatial:
                match_cmd = [str(exe), "spatial_matcher", "--database_path", str(db),
                             "--FeatureMatching.use_gpu", "1",
                             "--SpatialMatching.max_num_neighbors", str(spatial_neighbors)]
            else:
                match_cmd = [str(exe), "sequential_matcher", "--database_path", str(db),
                             "--FeatureMatching.use_gpu", "1"]
            match_cmd += ["--FeatureMatching.num_threads", str(threads)]
            res = subprocess.run(match_cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if res.returncode != 0:
                return False
        with colmap.Database.open(db) as database:
            return database.num_images() == len(names) and database.num_matched_image_pairs() > 0
    except (OSError, RuntimeError, ValueError):
        return False


def _mapper(count, surface_prior, threads=None, **options):
    # Small floating point differences in BA can change later depth tests.
    num_threads = 1 if surface_prior else (THREADS if threads is None else threads)
    config = colmap.IncrementalPipelineOptions(
        num_threads=num_threads, min_model_size=min(10, count), **options)
    if surface_prior:
        config.random_seed = SFM_SEED
    return config


def _fallback_match(db, image_count, matching, verification, *, video_frames=False, threads=None):
    """Append the fallback matcher to the existing database."""
    if video_frames and image_count > 120:
        pairing = colmap.SequentialPairingOptions(
            overlap=max(30, VIDEO_SEQUENTIAL_OVERLAP * 2),
            quadratic_overlap=True,
            num_threads=matching.num_threads if threads is None else threads,
        )
        colmap.match_sequential(db, matching_options=matching, verification_options=verification,
                                pairing_options=pairing, device=colmap.Device.cpu)
        return
    match = colmap.match_exhaustive if image_count <= (120 if video_frames else 100) else colmap.match_sequential
    match(db, matching_options=matching, verification_options=verification, device=colmap.Device.cpu)


def refine_principal_point(model, threads=THREADS):
    """Unlock principal point in a guarded final global BA to remove sensor offset."""
    if model is None or model.num_reg_images() < 12 or len(model.cameras) != 1:
        return model, {"applied": False, "reason": "skipped"}
    candidate = colmap.Reconstruction(model)
    candidate.update_point_3d_errors()
    initial = float(candidate.compute_mean_reprojection_error())
    opts = colmap.BundleAdjustmentOptions(print_summary=False, refine_sensor_from_rig=False)
    opts.refine_focal_length = True
    opts.refine_principal_point = True
    opts.refine_extra_params = True
    opts.ceres.solver_options.num_threads = threads
    try:
        colmap.bundle_adjustment(candidate, opts)
    except (AttributeError, RuntimeError, ValueError) as exc:
        return model, {"applied": False, "reason": type(exc).__name__}
    candidate.update_point_3d_errors()
    final = float(candidate.compute_mean_reprojection_error())
    mapper = colmap.IncrementalMapperOptions()
    for cam in candidate.cameras.values():
        if (not np.isfinite(cam.params).all()
                or cam.has_bogus_params(mapper.min_focal_length_ratio,
                                        mapper.max_focal_length_ratio,
                                        mapper.max_extra_param)):
            return model, {"applied": False, "reason": "invalidCamera"}
        if (abs(cam.principal_point_x - cam.width * 0.5) > cam.width * 0.05
                or abs(cam.principal_point_y - cam.height * 0.5) > cam.height * 0.05):
            return model, {"applied": False, "reason": "principalPointDrift"}
        if cam.model.name in ("OPENCV", "PINHOLE") and cam.params.size >= 2:
            fx, fy = float(cam.params[0]), float(cam.params[1])
            if abs(fx - fy) > max(fx, fy, 1.0) * 0.015:
                return model, {"applied": False, "reason": "aspectDrift"}
    if not np.isfinite(final) or final > initial + 1e-4:
        return model, {"applied": False, "reason": "residuals",
                       "initialReprojection": initial, "finalReprojection": final}
    return candidate, {"applied": True, "initialReprojection": initial, "finalReprojection": final}


def align(model, locations, *, recovered=(), max_error=GPS_MAX_ERROR):
    # Keep coordinates near zero while training, and publish the inverse ENU transform.
    names = [im.name for im in model.images.values() if im.has_pose and im.name in locations]
    if len(names) < 4:
        return None
    coords = np.array([locations[name] for name in names])
    xyz = np.array(Transformer.from_crs(4979, 4978, always_xy=True).transform(*coords.T)).T
    lon, lat = np.deg2rad(np.median(coords[:, :2], axis=0))
    origin = np.median(xyz, axis=0)
    east = np.array([-np.sin(lon), np.cos(lon), 0])
    up = np.array([np.cos(lon) * np.cos(lat), np.sin(lon) * np.cos(lat), np.sin(lat)])
    axes = np.stack([east, np.cross(up, east), up])
    local = (xyz - origin) @ axes.T
    spread = np.linalg.svd(local - np.mean(local, axis=0), compute_uv=False)
    if spread[1] < 1:
        return None
    opts = colmap.RANSACOptions(max_error=max_error, random_seed=42)
    transform = colmap.align_reconstruction_to_locations(model, names, local, 4, opts)
    if transform is None or not np.isfinite(transform.scale) or transform.scale <= 0:
        return None
    centers = np.array([model.find_image_with_name(n).projection_center() for n in names])
    errors = np.linalg.norm(transform * centers - local, axis=1)
    if not np.isfinite(errors).all() or np.median(errors) > max_error:
        return None
    # RANSAC may fit the old flight while discarding every recovered camera.
    if any(error > max_error for name, error in zip(names, errors) if name in recovered):
        return None
    model.transform(transform)
    frame = np.eye(4)
    frame[:3, :3], frame[:3, 3] = axes.T, origin
    result = {"transform": frame.T.flatten().tolist(), "gpsImages": len(names),
              "medianGpsErrorMeters": float(np.median(errors))}
    if max_error != GPS_MAX_ERROR:
        result["maxErrorMeters"] = float(max_error)
    return result


def adjust_with_gps(model, locations, geo, threads=THREADS, max_error=GPS_MAX_ERROR):
    """Use only inlier photo EXIF positions as soft priors, keeping an untouched SfM solution."""
    candidate = colmap.Reconstruction(model)
    names = sorted(im.name for im in candidate.images.values() if im.has_pose and im.name in locations)
    frame = np.array(geo["transform"]).reshape(4, 4).T
    coordinates = np.array([locations[n] for n in names])
    xyz = np.array(Transformer.from_crs(4979, 4978, always_xy=True).transform(*coordinates.T)).T
    local = (xyz - frame[:3, 3]) @ frame[:3, :3]
    images = [candidate.find_image_with_name(n) for n in names]

    # EXIF altitude can be noisier than horizontal positioning. Use the
    # same covariance for solver priors and the held-back SfM comparison.
    sigma = np.array([1., 1., 2.]) if max_error <= GPS_MAX_ERROR else np.array([2., 2., 3.])

    def errors():
        centers = np.array([im.projection_center() for im in images])
        delta = centers - local
        return np.linalg.norm(delta, axis=1), np.sum((delta / sigma)**2, axis=1)

    before, initial_cost = errors()
    ids = np.flatnonzero(before <= max_error)
    stats = {"applied": False, "priors": len(ids), "initialMedianMeters": float(np.median(before))}
    if len(ids) < 4 or np.linalg.svd(local[ids] - local[ids].mean(0), compute_uv=False)[1] < 1:
        return model, dict(stats, reason="insufficientBaseline")
    priors = [colmap.PosePrior(corr_data_id=images[i].data_id, position=local[i],
                               position_covariance=np.diag(sigma**2),
                               coordinate_system=colmap.PosePriorCoordinateSystem.CARTESIAN)
              for i in ids]
    config = colmap.BundleAdjustmentConfig()
    for image_id in candidate.reg_image_ids():
        config.add_image(image_id)
    options = colmap.BundleAdjustmentOptions(print_summary=False, refine_sensor_from_rig=False)
    options.ceres.solver_options.num_threads = threads
    prior = colmap.PosePriorBundleAdjustmentOptions()
    prior.alignment_ransac.max_error = max_error
    prior.alignment_ransac.random_seed = SFM_SEED
    prior.ceres.prior_position_loss_function_type = colmap.LossFunctionType.HUBER
    candidate.update_point_3d_errors()
    initial = candidate.compute_mean_reprojection_error()
    solver = colmap.create_pose_prior_bundle_adjuster(options, prior, config, priors, candidate)
    summary = solver.solve()
    del solver
    if not summary.is_solution_usable():
        return model, dict(stats, reason="solver")
    candidate.update_point_3d_errors()
    final = candidate.compute_mean_reprojection_error()
    after, final_cost = errors()
    if (not np.isfinite(after).all() or not np.isfinite(final) or final > initial * 1.05 + .01
            or np.max(after[ids]) > max_error or np.mean(final_cost[ids]) > np.mean(initial_cost[ids])):
        return model, dict(stats, reason="residuals")
    geo["medianGpsErrorMeters"] = float(np.median(after))
    return candidate, dict(stats, applied=True, initialReprojection=initial, finalReprojection=final)


def _guided_models(db, source, count, token):
    # Snapshot committed features including WAL contents. Never clear the
    # first pass, or let its verified pairs suppress fresh guided matching.
    folder = Path(tempfile.mkdtemp(dir=db.parent, prefix="guided-"))
    retry = folder / "sfm.db"

    def check_timeout(_status, _remaining, _total):
        if token.is_cancelled:
            raise TimeoutError("guided matching budget exhausted")

    uri = db.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as src, closing(sqlite3.connect(retry)) as dst:
        src.backup(dst, pages=256, progress=check_timeout)
    with colmap.Database.open(retry) as copy:
        copy.clear_matches()
        copy.clear_two_view_geometries()
    print("matching guided", flush=True)
    # CPU guided SIFT builds several full pairwise descriptor matrices.
    # Keep one pair active at a time without trimming the original tracks.
    colmap.match_exhaustive(
        retry, device=colmap.Device.cpu, cancellation_token=token,
        verification_options=_verification(True),
        matching_options=colmap.FeatureMatchingOptions(num_threads=1, guided_matching=True))
    if token.is_cancelled:
        return {}
    models = folder / "models"
    models.mkdir()
    print("mapping guided", flush=True)
    options = _mapper(count, True, max_num_models=2, max_runtime_seconds=GUIDED_TIME_LIMIT)
    return colmap.incremental_mapping(retry, source, models, options=options, cancellation_token=token)


def _registered_names(model):
    return {im.name for im in model.images.values() if im.has_pose} if model is not None else set()


def _guided_quality(candidate, previous, recovered):
    """Do not trade the original structure for weakly supported new poses."""
    if not candidate.is_valid() or candidate.num_points3D() < _model_stats(previous)[1]:
        return "sparseGeometry"
    mapper = colmap.IncrementalMapperOptions()
    # Keep the mean below half the mapper's outlier limit and allow at most
    # half a pixel of extra reprojection error when extending the scene.
    limit = mapper.filter_max_reproj_error / 2
    if previous is not None:
        limit = min(limit, previous.compute_mean_reprojection_error() + .5)
    if not 0 <= candidate.compute_mean_reprojection_error() <= limit:
        return "reprojectionError"
    for im in candidate.images.values():
        if not im.has_pose:
            continue
        if (not np.isfinite(im.camera.params).all() or not np.isfinite(im.projection_center()).all()
                or im.camera.has_bogus_params(mapper.min_focal_length_ratio, mapper.max_focal_length_ratio,
                                              mapper.max_extra_param)):
            return "invalidCamera"
        if im.name not in recovered:
            continue
        # A registered pose can still rest on a nearly isolated two-view pair.
        observations = [p for p in im.get_observation_points2D()
                        if candidate.point3D(p.point3D_id).track.length() >= 3]
        if len(observations) < mapper.abs_pose_min_num_inliers:
            return "weakTracks"
        xyz = np.array([candidate.point3D(p.point3D_id).xyz for p in observations])
        local = im.cam_from_world() * xyz
        uv = im.camera.img_from_cam(local)
        error = np.linalg.norm(uv - np.array([p.xy for p in observations]), axis=1)
        if ((local[:, 2] <= 0).any() or not np.isfinite(error).all()
                or np.median(error) > mapper.filter_max_reproj_error / 2
                or np.percentile(error, 95) > mapper.filter_max_reproj_error):
            return "recoveredReprojection"
    return None


def _guided_retry(db, source, names, locations, model):
    """One bounded CPU retry, only for small incomplete geotagged flights."""
    count = len(names)
    registered = _model_stats(model)[0]
    if (registered >= count or count * (count - 1) // 2 > GUIDED_PAIR_BUDGET
            or len(locations) < 4 or not _has_non_degenerate_gps(list(locations), locations)):
        return model, None, None
    start = monotonic()
    stats = {"initialRegistered": registered, "accepted": False}
    token = None
    try:
        token = colmap.CancellationToken()
        timer = Timer(GUIDED_TIME_LIMIT, token.cancel)
        timer.start()
        try:
            candidates = _guided_models(db, source, count, token)
        finally:
            timer.cancel()
            timer.join()
        if token.is_cancelled or monotonic() - start >= GUIDED_TIME_LIMIT:
            stats["reason"] = "timeLimit"
            return model, None, stats
        original = _registered_names(model)
        expected = set(names)
        stats["reason"] = "noCoverageGain"
        for candidate in sorted(candidates.values(), key=_model_stats, reverse=True):
            posed = _registered_names(candidate)
            if (not original < posed <= expected or len(posed) != candidate.num_reg_images()
                    or len(posed) < max(3, count * .5) or not candidate.num_points3D()):
                continue
            recovered = posed - original
            stats["candidateRegistered"] = len(posed)
            reason = _guided_quality(candidate, model, recovered)
            if reason:
                stats["reason"] = reason
                continue
            geo = align(candidate, locations, recovered=recovered)
            if geo is None:
                stats["reason"] = "gpsAlignment"
                continue
            stats.pop("reason")
            stats["accepted"] = True
            return candidate, geo, stats
    except (OSError, sqlite3.Error, AttributeError, TypeError, ValueError, RuntimeError,
            np.linalg.LinAlgError) as error:
        stats["reason"] = "timeLimit" if token is not None and token.is_cancelled else type(error).__name__
    finally:
        stats["seconds"] = round(monotonic() - start, 3)
    return model, None, stats


def orient_local(model):
    """Estimate vertical from camera roll without inventing geographic coordinates."""
    rotations = np.stack([im.cam_from_world().rotation.matrix()
                          for im in model.images.values() if im.has_pose])
    # Horizontal image axes from different headings should span a level plane.
    _, values, axes = np.linalg.svd(rotations[:, 0], full_matrices=False)
    image_up = -rotations[:, 1].mean(axis=0)
    if values[1] > values[0] * 0.1:
        up = axes[-1]
        # Nadir surveys have no consistent image-up direction.
        if up @ (image_up - rotations[:, 2].mean(axis=0)) < 0:
            up = -up
    else:
        up = image_up
        if np.linalg.norm(up) < 1e-6:
            up = -rotations[:, 2].mean(axis=0)
        if np.linalg.norm(up) < 1e-6:
            return
        up /= np.linalg.norm(up)
    right = np.cross(np.eye(3)[np.argmin(np.abs(up))], up)
    right /= np.linalg.norm(right)
    rotation = colmap.Rotation3d(np.stack([right, np.cross(up, right), up]))
    model.transform(colmap.Sim3d(1.0, rotation, np.zeros(3)))


def prepare(source, work, resolution, features, surface_prior=False, patch_match=False, colmap_exe=None,
            video_frames=False):
    if surface_prior and patch_match:
        raise ValueError("CUDA 重建与 Brush 表面先验不能同时启用")
    colmap.logging.minloglevel = 2
    photos = sorted(p for p in source.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")
                    and p.is_file() and not p.is_symlink() and not p.name.startswith("."))
    if len(photos) < 3:
        raise ValueError("至少需要 3 张有重叠视野的 JPEG 或 PNG 照片")
    locations, altitudes, cameras, video_cameras, frame_times = {}, {}, set(), set(), {}
    names = []
    max_photo_width = 0
    for path in photos:
        name = path.relative_to(source).as_posix()
        with Image.open(path) as im:
            max_photo_width = max(max_photo_width, int(im.size[0]))
            xmp_text = _read_xmp_text(im)
            pos = gps_position(im)
            if pos is not None:
                locations[name] = pos
                altitudes[name] = dji_xmp_altitudes(im, xmp_text=xmp_text)
            ms = video_frame_time_ms(im, xmp_text=xmp_text)
            if ms is not None:
                frame_times[name] = ms
            exif = im.getexif()
            cameras.add((im.size, exif.get(272), exif.get_ifd(34665).get(37386)))
            video_cameras.add((im.size, exif.get(272)))
        names.append(name)
    detected_video = len(frame_times) >= max(3, int(len(names) * 0.5))
    is_video = bool(video_frames or detected_video)
    if is_video and frame_times:
        names.sort(key=lambda n: (str(Path(n).parent), frame_times.get(n, float("inf")), n))
    locations, altitude_source = apply_altitude_datum(locations, altitudes)
    single_camera = (len(video_cameras) == 1) if is_video else (len(cameras) == 1)
    camera_model = select_camera_model(patch_match, single_camera, len(names), video_frames=is_video)
    db = work / "sfm.db"
    print("features", len(names), flush=True)
    image_size = max(resolution, 2048 if surface_prior or patch_match else 1600)
    work_threads = _cuda_threads() if patch_match else THREADS
    # COLMAP assigns database image IDs as feature workers finish. The
    # surface pipeline also uses those IDs for pair order and depth maps.
    extract = colmap.FeatureExtractionOptions(max_image_size=image_size,
                                              num_threads=1 if surface_prior else work_threads)
    extract.sift.max_num_features = features
    matching = colmap.FeatureMatchingOptions(num_threads=work_threads)
    verification = _verification(surface_prior)
    has_gps = len(locations) == len(names) and _has_non_degenerate_gps(names, locations)
    coarse_gps = is_video and has_gps and is_coarse_gps(names, locations)
    exhaustive_limit = MESH_EXHAUSTIVE_LIMIT if (patch_match and colmap_exe and not is_video) else 100
    spatial = should_use_spatial(names, locations, resolution) or (
        patch_match and len(names) >= SPATIAL_MIN_IMAGES and has_gps and len(names) > exhaustive_limit)
    models = work / "models"
    models.mkdir()
    options = _mapper(len(names), surface_prior, threads=work_threads)

    if is_video:
        if len(names) <= VIDEO_EXHAUSTIVE_LIMIT:
            match_strategy = "video-exhaustive"
        elif has_gps:
            match_strategy = "video-sequential+spatial"
        else:
            match_strategy = "video-sequential"
    elif len(names) <= exhaustive_limit and patch_match and colmap_exe:
        match_strategy = "exhaustive"
    elif spatial:
        match_strategy = "spatial"
    else:
        match_strategy = "exhaustive" if len(names) <= 100 else "sequential"

    gpu_features = False
    if patch_match and colmap_exe:
        gpu_features = _gpu_extract_and_match(
            colmap_exe, db, source, work, names, single_camera, image_size, features, has_gps, work_threads,
            video_frames=is_video, coarse_gps=coarse_gps, camera_model=camera_model,
            exhaustive_limit=exhaustive_limit, spatial_neighbors=MESH_SPATIAL_MAX_NEIGHBORS)
        if not gpu_features:
            for suffix in ("", "-wal", "-shm"):
                stale = Path(str(db) + suffix)
                if stale.exists():
                    stale.unlink()

    if patch_match:
        if gpu_features:
            print("特征提取与匹配使用 COLMAP GPU 路径", flush=True)
        else:
            reason = "GPU 提取或匹配失败" if colmap_exe else "未找到 COLMAP 可执行文件"
            print(f"{reason}，改用 CPU 提取和匹配，可能耗时较长", flush=True)
    cpu_retry = False
    if gpu_features:
        print("mapping", flush=True)
        candidates = colmap.incremental_mapping(db, source, models, options=options)
        model = _best_model(candidates)
        needs_retry = (
            (is_video and len(names) > VIDEO_EXHAUSTIVE_LIMIT)
            or (len(names) > exhaustive_limit and has_gps)
        )
        if needs_retry and (model is None or _model_stats(model)[0] < len(names) * SPATIAL_MIN_COVERAGE):
            print("matching fallback", flush=True)
            cpu_retry = True
            print("配准覆盖不足，使用 CPU 补充匹配", flush=True)
            _fallback_match(db, len(names), matching, verification, video_frames=is_video, threads=work_threads)
            print("mapping fallback", flush=True)
            fallback_candidates = colmap.incremental_mapping(db, source, models, options=options)
            model = _best_model(list(candidates.values()) + list(fallback_candidates.values()))
    else:
        mode = colmap.CameraMode.SINGLE if single_camera else colmap.CameraMode.AUTO
        extract_kwargs = {"image_names": names, "camera_mode": mode,
                          "extraction_options": extract, "device": colmap.Device.cpu}
        if camera_model != "SIMPLE_RADIAL" and hasattr(colmap, "ImageReaderOptions"):
            extract_kwargs["reader_options"] = colmap.ImageReaderOptions(camera_model=camera_model)
        colmap.extract_features(db, source, **extract_kwargs)
        print("matching", flush=True)
        candidates = {}
        if is_video and len(names) > VIDEO_EXHAUSTIVE_LIMIT:
            colmap.match_sequential(
                db,
                matching_options=matching,
                verification_options=verification,
                device=colmap.Device.cpu,
                pairing_options=colmap.SequentialPairingOptions(
                    overlap=VIDEO_SEQUENTIAL_OVERLAP,
                    quadratic_overlap=True,
                    num_threads=work_threads),
            )
            if has_gps:
                try:
                    colmap.match_spatial(
                        db,
                        matching_options=matching,
                        verification_options=verification,
                        device=colmap.Device.cpu,
                        pairing_options=colmap.SpatialPairingOptions(
                            max_num_neighbors=max(VIDEO_SPATIAL_MAX_NEIGHBORS, 16 if coarse_gps else 12),
                            min_num_neighbors=SPATIAL_MIN_NEIGHBORS,
                            num_threads=work_threads),
                    )
                except (AttributeError, TypeError, ValueError, RuntimeError) as error:
                    print(f"video spatial loop matching skipped: {error}", flush=True)
            print("mapping", flush=True)
            candidates = colmap.incremental_mapping(db, source, models, options=options)
            model = _best_model(candidates)
            if model is None or _model_stats(model)[0] < len(names) * SPATIAL_MIN_COVERAGE:
                print("matching fallback", flush=True)
                _fallback_match(db, len(names), matching, verification, video_frames=True, threads=work_threads)
                print("mapping fallback", flush=True)
                fallback_candidates = colmap.incremental_mapping(db, source, models, options=options)
                model = _best_model(list(candidates.values()) + list(fallback_candidates.values()))
        elif spatial:
            # Neighbouring flight lines often have overlapping views despite distant names.
            try:
                colmap.match_spatial(
                    db,
                    matching_options=matching,
                    verification_options=verification,
                    device=colmap.Device.cpu,
                    pairing_options=colmap.SpatialPairingOptions(
                        max_num_neighbors=SPATIAL_MAX_NEIGHBORS,
                        min_num_neighbors=SPATIAL_MIN_NEIGHBORS,
                        num_threads=work_threads),
                )
                print("mapping spatial", flush=True)
                candidates = colmap.incremental_mapping(db, source, models, options=options)
            except (AttributeError, TypeError, ValueError, RuntimeError) as error:
                # pycolmap versions and malformed GPS metadata can reject spatial
                # pairing. The original matcher remains the safe fallback.
                print(f"spatial matching unavailable: {error}; falling back", flush=True)
                candidates = {}

            spatial_model = _best_model(candidates)
            spatial_registered = (_model_stats(spatial_model)[0]
                                  if spatial_model is not None else 0)
            if (spatial_model is None
                    or spatial_registered < len(names) * SPATIAL_MIN_COVERAGE):
                print("matching fallback", flush=True)
                _fallback_match(db, len(names), matching, verification)
                print("mapping fallback", flush=True)
                fallback_candidates = colmap.incremental_mapping(
                    db, source, models, options=options)
                all_candidates = list(candidates.values()) + list(fallback_candidates.values())
                model = _best_model(all_candidates)
            else:
                model = spatial_model
        else:
            _fallback_match(db, len(names), matching, verification, video_frames=is_video, threads=work_threads)
            print("mapping", flush=True)
            candidates = colmap.incremental_mapping(db, source, models, options=options)
            model = _best_model(candidates)

    geo = retry = None
    if surface_prior or patch_match:
        model, geo, retry = _guided_retry(db, source, names, locations, model)
    if model is None or model.num_reg_images() < max(3, len(names) * 0.5) or not model.num_points3D():
        raise ValueError("空三配准不足，请检查照片重叠度、清晰度和拍摄顺序")
    pp_refinement = None
    if patch_match:
        model, pp_refinement = refine_principal_point(model, threads=work_threads)
        if pp_refinement.get("applied"):
            geo = None
    if geo is None:
        if is_video and coarse_gps:
            geo = align(model, locations, max_error=VIDEO_COARSE_GPS_MAX_ERROR)
            if geo is not None:
                geo["gpsPrecision"] = "coarse"
        elif is_video:
            geo = align(model, locations, max_error=GPS_MAX_ERROR)
            if geo is None:
                geo = align(model, locations, max_error=VIDEO_GPS_FALLBACK_MAX_ERROR)
                if geo is not None:
                    geo["gpsPrecision"] = "relaxed"
            else:
                geo["gpsPrecision"] = "strict"
        else:
            geo = align(model, locations)
    adjustment = None
    if geo is None:
        orient_local(model)
    elif patch_match:
        if is_video and coarse_gps:
            adjustment = {"applied": False, "reason": "coarseVideoGps"}
        else:
            print("adjust", flush=True)
            model, adjustment = adjust_with_gps(
                model, locations, geo, threads=work_threads,
                max_error=geo.get("maxErrorMeters", GPS_MAX_ERROR))
    aligned = work / "aligned"
    aligned.mkdir()
    model.write(aligned)
    print("undistort", model.num_reg_images(), flush=True)
    colmap.undistort_images(work / "dataset", aligned, source, num_threads=work_threads, jpeg_quality=97,
                            num_patch_match_src_images=8 if patch_match else -1,
                            undistort_options=colmap.UndistortCameraOptions(
                                max_image_size=image_size if surface_prior else resolution))
    report = {"photos": len(names), "registered": model.num_reg_images(),
              "featureThreads": extract.num_threads, "siftFeatures": features,
              "matchingThreads": matching.num_threads, "mappingThreads": options.num_threads,
              "verificationSeed": verification.ransac.random_seed, "mappingSeed": options.random_seed,
              "sparsePoints": model.num_points3D(), "reprojectionError": model.compute_mean_reprojection_error(),
              "georeference": geo, "featureResolution": image_size,
              "altitudeSource": altitude_source, "videoFrames": is_video,
              "singleCamera": single_camera, "cameraModel": camera_model,
              "matchingStrategy": match_strategy, "maxPhotoWidth": max_photo_width}
    gsd_meters = estimate_scene_gsd(model)
    if gsd_meters is not None:
        report["gsdMeters"] = gsd_meters
    if coarse_gps:
        report["coarseGps"] = True
    if patch_match:
        report["gpuFeatures"] = gpu_features
        report["cpuMatchingRetry"] = cpu_retry
    if retry is not None:
        report["guidedMatching"] = retry
    if pp_refinement is not None:
        report["principalPointRefinement"] = pp_refinement
    if patch_match and geo:
        report["gpsAdjustment"] = adjustment
    if surface_prior and geo:
        try:
            import cv2  # noqa: F401
        except (ImportError, OSError):
            report["skippedPrior"] = "opencvUnavailable"
        else:
            print("stereo", flush=True)
            scene = colmap.Reconstruction(work / "dataset/sparse")
            stereo = runpy.run_path(str(work / "stereo.py"))
            stereo["initialize"](scene, work, report, original=model)
    (work / "scene.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    extra = sys.argv[5:]
    colmap_exe = None
    if "--colmap" in extra:
        idx = extra.index("--colmap")
        if idx + 1 < len(extra):
            colmap_exe = extra[idx + 1]
    prepare(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]),
            "--surface-prior" in extra, "--patch-match" in extra, colmap_exe=colmap_exe,
            video_frames="--video-frames" in extra)
