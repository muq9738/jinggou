"""GPS matching, model ranking and isolated guided recovery on synthetic data."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pycolmap as colmap

import prepare


def gps_locations(count, duplicate=False):
    names = [f"image-{index:03d}.jpg" for index in range(count)]
    if duplicate:
        values = [(120.0, 30.0, 100.0)] * count
    else:
        values = [(120.0 + index * 0.00001, 30.0 + (index % 4) * 0.00001, 100.0)
                  for index in range(count)]
    return names, dict(zip(names, values))


class Model:
    def __init__(self, registered, points):
        self.registered = registered
        self.points = points

    def num_reg_images(self):
        return self.registered

    def num_points3D(self):
        return self.points


class TestPrepare(unittest.TestCase):
    def test_matching_threads_and_pair_caps(self):
        self.assertEqual(prepare.THREADS, 2)
        self.assertEqual(prepare.SPATIAL_MAX_NEIGHBORS, 9)
        self.assertEqual(prepare.SPATIAL_MIN_NEIGHBORS, 6)
        self.assertLessEqual(prepare.SPATIAL_MIN_NEIGHBORS,
                             prepare.SPATIAL_MAX_NEIGHBORS)

    def test_surface_sfm_controls_verification_mapper_and_triangulation(self):
        mapper = prepare._mapper(50, True)
        self.assertGreaterEqual(prepare.SFM_SEED, 0)
        self.assertEqual(prepare._verification(True).ransac.random_seed, prepare.SFM_SEED)
        for settings in (mapper, mapper.get_mapper(), mapper.get_triangulation()):
            self.assertEqual(settings.random_seed, prepare.SFM_SEED)
        for ba in (mapper.get_local_bundle_adjustment(), mapper.get_global_bundle_adjustment()):
            self.assertEqual(ba.ceres.solver_options.num_threads, 1)
        self.assertEqual(prepare._mapper(50, False).random_seed,
                         colmap.IncrementalPipelineOptions().random_seed)
        self.assertEqual(prepare._verification(False).ransac.random_seed,
                         colmap.TwoViewGeometryOptions().ransac.random_seed)

    def test_both_fallback_matchers_pass_the_verifier(self):
        for n, method in ((100, "match_exhaustive"), (101, "match_sequential")):
            verify = prepare._verification(True)
            with mock.patch.object(colmap, method) as match:
                prepare._fallback_match("sfm.db", n, colmap.FeatureMatchingOptions(), verify)
            self.assertIs(match.call_args.kwargs["verification_options"], verify)

    def test_spatial_requires_usable_gps_and_resolution_or_scale(self):
        names, locations = gps_locations(32)
        self.assertTrue(prepare.should_use_spatial(names, locations, 1600))
        self.assertFalse(prepare.should_use_spatial(names, locations, 1920))

        names, locations = gps_locations(100)
        self.assertTrue(prepare.should_use_spatial(names, locations, 2400))

    def test_spatial_rejects_missing_or_duplicate_horizontal_gps(self):
        names, locations = gps_locations(32, duplicate=True)
        self.assertFalse(prepare.should_use_spatial(names, locations, 1280))

        names, locations = gps_locations(32)
        locations.pop(names[-1])
        self.assertFalse(prepare.should_use_spatial(names, locations, 1280))

        # Altitude-only changes are not useful because spatial pairing ignores Z.
        locations = {name: (120.0, 30.0, 100.0 + index)
                     for index, name in enumerate(names)}
        self.assertFalse(prepare.should_use_spatial(names, locations, 1280))

    def test_best_model_prefers_coverage_then_points_and_ignores_empty(self):
        models = {
            0: Model(30, 1000),
            1: Model(31, 100),
            2: Model(31, 200),
            3: Model(32, 0),
        }
        self.assertIs(prepare._best_model(models), models[2])

    def test_constant_takeoff_altitude_uses_relative_heights_with_terra_datum(self):
        # Red-house FC7303 photos: XMP AbsoluteAltitude is the take-off value for every photo.
        rel = [26.1, 27.1, 26.0, 30.4, 35.0, 38.6]
        locations = {f"p{i}": (120.27, 29.83, -120.372 + r) for i, r in enumerate(rel)}
        altitudes = {f"p{i}": (-94.27, r) for i, r in enumerate(rel)}
        result, source = prepare.apply_altitude_datum(locations, altitudes)
        self.assertEqual(source, "xmpTakeoffRelative")
        heights = np.array([result[f"p{i}"][2] for i in range(len(rel))])
        self.assertAlmostEqual(heights.mean(), -94.27, places=9)
        np.testing.assert_allclose(np.diff(heights), np.diff(rel), atol=1e-9)
        self.assertEqual(result["p0"][:2], (120.27, 29.83))

    def test_altitude_datum_keeps_rtk_absolute_and_falls_back_to_exif(self):
        locations = {"a": (1.0, 2.0, 10.0), "b": (1.0, 2.0, 11.0)}
        result, source = prepare.apply_altitude_datum(locations, {"a": (50.0, 20.0), "b": (52.5, 22.0)})
        self.assertEqual((source, result["b"][2]), ("xmpAbsolute", 52.5))
        for altitudes in ({"a": (None, None), "b": (None, None)}, {"a": (50.0, 20.0)},
                          {"a": (50.0, 20.0), "b": (50.0, 20.0)}):
            self.assertEqual(prepare.apply_altitude_datum(locations, altitudes), (locations, "exif"))

    def test_antimeridian_longitude_is_not_degenerate(self):
        names = [f"image-{index:03d}.jpg" for index in range(32)]
        locations = {
            name: (179.999 + index * 0.00001 if index < 16
                   else -180.0 + (index - 16) * 0.00001, 10.0, 100.0)
            for index, name in enumerate(names)
        }
        self.assertTrue(prepare.should_use_spatial(names, locations, 1280))


def synthetic_model(names, *, offset=None, points=40):
    """Exact multi-view tracks with optional per-camera pixel offsets."""
    model = colmap.Reconstruction()
    camera = colmap.Camera.create_from_model_id(1, colmap.CameraModelId.PINHOLE, 800, 1200, 800)
    model.add_camera_with_trivial_rig(camera)
    xyz = np.array([[i % 8 - 4, i // 8 - 2, 20 + i % 3] for i in range(points)], dtype=float)
    for i, name in enumerate(names):
        center = np.array([i * .965, (i % 4) * 1.11, (i % 3) * .5])
        pose = colmap.Rigid3d(colmap.Rotation3d(), -center)
        pixels = camera.img_from_cam(pose * xyz)
        pixels[:, 0] += (offset or {}).get(name, 0)
        image = colmap.Image(name=name, camera_id=1, image_id=i + 1, keypoints=pixels)
        model.add_image_with_trivial_frame(image, pose)
    for j, p in enumerate(xyz):
        track = colmap.Track([colmap.TrackElement(i + 1, j) for i in range(len(names))])
        model.add_point3D(p, track)
    model.update_point_3d_errors()
    return model


class TestGuidedRetry(unittest.TestCase):
    def setUp(self):
        self.names, self.locations = gps_locations(8)
        for i, name in enumerate(self.names):
            self.locations[name] = (*self.locations[name][:2], 100 + (i % 3) * .5)
        self.base = synthetic_model(self.names[:6])

    def retry(self, candidate):
        with mock.patch.object(prepare, "_guided_models", return_value={0: candidate}):
            return prepare._guided_retry(None, None, self.names, self.locations, self.base)

    def test_photo_prior_adjustment_preserves_frame_and_skips_bad_exif(self):
        model = synthetic_model(self.names)
        geo = prepare.align(model, self.locations)
        before = np.array([model.find_image_with_name(n).projection_center() for n in self.names])
        self.locations[self.names[-1]] = (121., 29., 22.)
        result, stats = prepare.adjust_with_gps(model, self.locations, geo)
        self.assertEqual(stats["priors"], 7)
        after = np.array([result.find_image_with_name(n).projection_center() for n in self.names])
        np.testing.assert_allclose(after, before, atol=.05)
        self.assertLess(result.compute_mean_reprojection_error(), .01)
        self.assertEqual(result.num_reg_images(), len(self.names))
        np.testing.assert_array_equal(before, [model.find_image_with_name(n).projection_center() for n in self.names])

    def test_gps_priors_never_enable_brush_surface_in_patchmatch_mode(self):
        with self.assertRaisesRegex(ValueError, "不能同时启用"):
            prepare.prepare(None, None, 1600, 7168, surface_prior=True, patch_match=True)

    def test_registers_superset_and_returns_only_candidate_alignment(self):
        candidate = synthetic_model(self.names)
        original = self.base.image(1).projection_center()
        result, geo, stats = self.retry(candidate)
        self.assertIs(result, candidate)
        self.assertEqual(geo["gpsImages"], len(self.names))
        self.assertLess(geo["medianGpsErrorMeters"], .01)
        self.assertTrue(stats["accepted"])
        self.assertEqual(stats["initialRegistered"], 6)
        self.assertEqual(stats["candidateRegistered"], 8)
        self.assertNotIn("reason", stats)
        np.testing.assert_array_equal(self.base.image(1).projection_center(), original)

    def test_no_new_work_when_complete_large_or_gps_unusable(self):
        large, gps = gps_locations(prepare.SPATIAL_MIN_IMAGES)
        with mock.patch.object(prepare, "_guided_models") as run:
            for names, locations in [(self.names[:6], self.locations), (large, gps),
                                     gps_locations(21), (self.names, {}), gps_locations(8, duplicate=True)]:
                result = prepare._guided_retry(None, None, names, locations, self.base)
                self.assertEqual(result, (self.base, None, None))
            run.assert_not_called()

    def test_prepare_runs_only_with_surface_prior_and_does_not_align_twice(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "photos"
            source.mkdir()
            for name in self.names:
                prepare.Image.new("RGB", (8, 8)).save(source / name)
            for enabled in (False, True):
                work = root / str(enabled)
                work.mkdir()
                with (mock.patch.object(prepare, "gps_position", side_effect=self.locations.values()),
                      mock.patch.object(colmap, "extract_features") as extract,
                      mock.patch.object(colmap, "match_exhaustive") as match,
                      mock.patch.object(colmap, "incremental_mapping", return_value={0: synthetic_model(self.names[:6])}),
                      mock.patch.object(colmap, "undistort_images"),
                      mock.patch.object(prepare, "align", wraps=prepare.align) as align,
                      mock.patch.object(prepare, "_guided_models", return_value={0: synthetic_model(self.names)}) as run,
                      mock.patch.dict("sys.modules", {"cv2": None})):
                    prepare.prepare(source, work, 1600, 7168, surface_prior=enabled)
                report = json.loads((work / "scene.json").read_text())
                self.assertEqual(report["featureThreads"], 1 if enabled else prepare.THREADS)
                self.assertEqual(report["featureThreads"], extract.call_args.kwargs["extraction_options"].num_threads)
                self.assertEqual(report["mappingThreads"], 1 if enabled else prepare.THREADS)
                self.assertEqual(report["matchingThreads"], prepare.THREADS)
                self.assertEqual(report["verificationSeed"],
                                 match.call_args.kwargs["verification_options"].ransac.random_seed)
                self.assertEqual(run.call_count, int(enabled))
                self.assertEqual(align.call_count, 1)
                self.assertEqual(report["registered"], 8 if enabled else 6)
                self.assertEqual(report["georeference"]["gpsImages"], report["registered"])
                self.assertEqual("guidedMatching" in report, enabled)

    def test_more_cameras_cannot_displace_a_registered_photo(self):
        for names in [self.names[:6], self.names[1:], self.names[:6] + ["missing.jpg"]]:
            result, geo, stats = self.retry(synthetic_model(names))
            self.assertIs(result, self.base)
            self.assertIsNone(geo)
            self.assertEqual(stats["reason"], "noCoverageGain")

    def test_rejects_lost_structure_high_global_error_or_one_bad_new_pose(self):
        bad = synthetic_model(self.names, offset={self.names[-1]: 3.})
        self.assertLess(bad.compute_mean_reprojection_error(), .5)
        for candidate, reason in [
            (synthetic_model(self.names, points=30), "sparseGeometry"),
            (synthetic_model(self.names, offset=dict.fromkeys(self.names, 1.)), "reprojectionError"),
            (bad, "recoveredReprojection"),
        ]:
            result, geo, stats = self.retry(candidate)
            self.assertIs(result, self.base)
            self.assertIsNone(geo)
            self.assertEqual(stats["reason"], reason)

    def test_weak_new_poses_cannot_rely_on_a_handful_of_points(self):
        self.base = synthetic_model(self.names[:6], points=12)
        result, geo, stats = self.retry(synthetic_model(self.names, points=13))
        self.assertIs(result, self.base)
        self.assertIsNone(geo)
        self.assertEqual(stats["reason"], "weakTracks")

    def test_alignment_cannot_silently_drop_a_recovered_gps_outlier(self):
        self.locations[self.names[-1]] = (120.004, 30., 100.)
        result, geo, stats = self.retry(synthetic_model(self.names))
        self.assertIs(result, self.base)
        self.assertIsNone(geo)
        self.assertEqual(stats["reason"], "gpsAlignment")

    def test_failure_or_cancellation_never_promotes_a_partial_model(self):
        def cancelled(_db, _source, _count, token):
            token.cancel()
            return {0: synthetic_model(self.names)}

        def interrupted(_db, _source, _count, token):
            token.cancel()
            raise RuntimeError("cancelled mapper")

        for failure, reason in [(RuntimeError("mapper"), "RuntimeError"), (cancelled, "timeLimit"),
                                (interrupted, "timeLimit")]:
            with mock.patch.object(prepare, "_guided_models", side_effect=failure):
                result, geo, stats = prepare._guided_retry(None, None, self.names, self.locations, self.base)
            self.assertIs(result, self.base)
            self.assertIsNone(geo)
            self.assertFalse(stats["accepted"])
            self.assertEqual(stats["reason"], reason)

    def test_late_result_is_rejected_even_if_native_code_delayed_the_timer(self):
        with mock.patch.object(prepare, "monotonic", side_effect=[0, 91, 92]):
            result, geo, stats = self.retry(synthetic_model(self.names))
        self.assertIs(result, self.base)
        self.assertIsNone(geo)
        self.assertEqual(stats["reason"], "timeLimit")

    def test_only_the_new_database_loses_pairs_and_the_mapper_starts_empty(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original = root / "original.db"
            with colmap.Database.open(original) as db:
                camera = colmap.Camera.create_from_model_id(1, colmap.CameraModelId.PINHOLE, 800, 1200, 800)
                camera_id = db.write_camera(camera)
                ids = []
                for name in self.names:
                    image_id = db.write_image(colmap.Image(name=name, camera_id=camera_id))
                    ids.append(image_id)
                    db.write_keypoints(image_id, np.ones((2, 2), dtype=np.float32))
                    desc = colmap.FeatureDescriptors(colmap.FeatureExtractorType.SIFT, np.ones((2, 128), dtype="u1"))
                    db.write_descriptors(image_id, desc)
                matches = np.array([[0, 0], [1, 1]], dtype=np.uint32)
                db.write_matches(*ids[:2], matches)
                db.write_two_view_geometry(*ids[:2], colmap.TwoViewGeometry(inlier_matches=matches))

            token = colmap.CancellationToken()
            with mock.patch.object(colmap, "match_exhaustive") as match, \
                    mock.patch.object(colmap, "incremental_mapping", return_value={}) as mapping:
                prepare._guided_models(original, root, len(self.names), token)
            copy, = match.call_args.args
            self.assertNotEqual(copy.parent, root)
            self.assertTrue(match.call_args.kwargs["matching_options"].guided_matching)
            self.assertEqual(match.call_args.kwargs["matching_options"].num_threads, 1)
            self.assertEqual(match.call_args.kwargs["verification_options"].ransac.random_seed, prepare.SFM_SEED)
            self.assertEqual(mapping.call_args.kwargs["options"].random_seed, prepare.SFM_SEED)
            self.assertEqual(mapping.call_args.kwargs["options"].num_threads, 1)
            self.assertEqual(match.call_args.kwargs["device"], colmap.Device.cpu)
            self.assertIs(match.call_args.kwargs["cancellation_token"], token)
            self.assertEqual(mapping.call_args.args, (copy, root, copy.parent / "models"))
            self.assertNotIn("input_path", mapping.call_args.kwargs)
            self.assertIs(mapping.call_args.kwargs["cancellation_token"], token)
            with colmap.Database.open(copy) as db:
                self.assertEqual(db.num_images(), len(self.names))
                self.assertEqual(db.num_keypoints(), 2 * len(self.names))
                self.assertEqual(db.num_descriptors(), 2 * len(self.names))
                self.assertEqual(db.num_matched_image_pairs(), 0)
                self.assertEqual(db.num_verified_image_pairs(), 0)
            with colmap.Database.open(original) as db:
                self.assertEqual(db.num_matches(), len(matches))
                self.assertEqual(db.num_verified_image_pairs(), 1)


class TestThreadBudget(unittest.TestCase):
    def test_budget_matches_mesh_stages(self):
        for cpus, want in [(4, 2), (8, 6), (16, 8), (32, 12), (64, 12)]:
            with mock.patch.object(prepare.os, "cpu_count", return_value=cpus):
                self.assertEqual(prepare._cuda_threads(), want)

    def test_colmap_cli_threads_are_bounded(self):
        calls = []

        def fake_run(cmd, **_):
            calls.append(cmd)
            return mock.Mock(returncode=1)

        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "colmap"
            exe.write_bytes(b"")
            with mock.patch.object(prepare.subprocess, "run", fake_run):
                self.assertFalse(prepare._gpu_extract_and_match(
                    exe, Path(td) / "db", Path(td), Path(td), ["a.jpg"], True, 4000, 8192, False, 7))
        extract = calls[0]
        self.assertEqual(extract[extract.index("--FeatureExtraction.num_threads") + 1], "7")

    def test_colmap_matcher_threads_are_bounded(self):
        calls = []

        def fake_run(cmd, **_):
            calls.append(cmd)
            if cmd[1] == "feature_extractor":
                Path(cmd[cmd.index("--database_path") + 1]).write_bytes(b"")
                return mock.Mock(returncode=0)
            return mock.Mock(returncode=1)

        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "colmap"
            exe.write_bytes(b"")
            with mock.patch.object(prepare.subprocess, "run", fake_run):
                prepare._gpu_extract_and_match(
                    exe, Path(td) / "db", Path(td), Path(td), ["a.jpg"], True, 4000, 8192, False, 7)
        match = calls[1]
        self.assertEqual(match[1], "exhaustive_matcher")
        self.assertEqual(match[match.index("--FeatureMatching.num_threads") + 1], "7")


class TestVideoFrameAdaptation(unittest.TestCase):
    def test_video_xmp_detection_and_chronological_sort_with_single_camera(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "frames"
            work = root / "work"
            source.mkdir()
            work.mkdir()
            # Intentionally create filenames out of chronological order and with slight focal jitter.
            spec = [
                ("z_clip_a.jpg", 3000, (1444, 100)),
                ("a_clip_b.jpg", 1000, (1445, 100)),
                ("m_clip_c.jpg", 2000, (1446, 100)),
                ("b_clip_d.jpg", 4000, (1445, 100)),
            ]
            for name, ms, focal in spec:
                im = prepare.Image.new("RGB", (32, 18))
                exif = im.getexif()
                exif[272] = "L3D-100c"
                xmp = (
                    b'<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>'
                    b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
                    b'<rdf:Description xmlns:uav-video="urn:aioutputchart:uav-video:1.0" '
                    + f'uav-video:FrameTimeMilliseconds="{ms}"/>'.encode("ascii")
                    + b'</rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
                )
                im.save(source / name, format="JPEG", exif=exif, xmp=xmp)
                with prepare.Image.open(source / name) as check_im:
                    self.assertEqual(prepare.video_frame_time_ms(check_im), ms)

            expected_order = ["a_clip_b.jpg", "m_clip_c.jpg", "z_clip_a.jpg", "b_clip_d.jpg"]
            locs = {n: (120.0 + i * 0.00001, 30.0 + (i % 2) * 0.00001, 50.0) for i, n in enumerate(expected_order)}
            with (mock.patch.object(prepare, "gps_position", side_effect=lambda im: locs[Path(im.filename).name]),
                  mock.patch.object(colmap, "extract_features") as extract,
                  mock.patch.object(colmap, "match_exhaustive"),
                  mock.patch.object(colmap, "incremental_mapping", return_value={0: synthetic_model(expected_order)}),
                  mock.patch.object(colmap, "undistort_images")):
                prepare.prepare(source, work, 2560, 8192, patch_match=True)

            self.assertEqual(extract.call_args.kwargs["image_names"], expected_order)
            self.assertEqual(extract.call_args.kwargs["camera_mode"], colmap.CameraMode.SINGLE)
            report = json.loads((work / "scene.json").read_text())
            self.assertTrue(report["videoFrames"])
            self.assertTrue(report["singleCamera"])
            self.assertEqual(report["matchingStrategy"], "video-exhaustive")

    def test_coarse_gps_detection_and_adaptive_alignment(self):
        names = [f"v_{i:03d}.jpg" for i in range(12)]
        # Exact 4-decimal-place Mini 2 SRT style GPS (~11 m grid)
        coarse_locs = {
            name: (round(120.1234 + (i // 3) * 0.0002, 4), round(30.5678 + (i % 3) * 0.0002, 4), 45.0 + i * 0.2)
            for i, name in enumerate(names)
        }
        fine_locs = {
            name: (120.123456 + i * 0.000017, 30.567891 + (i % 4) * 0.000013, 45.0 + i * 0.2)
            for i, name in enumerate(names)
        }
        self.assertTrue(prepare.is_coarse_gps(names, coarse_locs))
        self.assertFalse(prepare.is_coarse_gps(names, fine_locs))

        # Build a synthetic model and add ~4.3 m XY quantization noise to its GPS locations.
        model = synthetic_model(names)
        # Project synthetic model centers into WGS84 around (120.1234, 30.5678, 50.0)
        lat0, lon0 = 30.5678, 120.1234
        noisy_locs = {}
        rng = np.random.default_rng(7)
        for name in names:
            c = model.find_image_with_name(name).projection_center()
            # Scale up 5x so baseline is ~50m, then add +/-4.5m quantization noise
            ex = c[0] * 5.0 + rng.uniform(-4.8, 4.8)
            ny = c[1] * 5.0 + rng.uniform(-4.8, 4.8)
            uz = c[2] * 5.0 + rng.uniform(-0.5, 0.5)
            dlat = ny / 111320.0
            dlon = ex / (111320.0 * np.cos(np.deg2rad(lat0)))
            noisy_locs[name] = (lon0 + dlon, lat0 + dlat, 50.0 + uz)

        # Strict 3.0 m alignment rejects ~4.5 m errors (normal photos stay strict).
        strict_model = colmap.Reconstruction(model)
        # Shift errors deterministically to ~4.2 m radial error to guarantee strict fails.
        for idx, name in enumerate(names):
            c = model.find_image_with_name(name).projection_center()
            angle = idx * 1.7
            ex = c[0] * 10.0 + 4.3 * np.cos(angle)
            ny = c[1] * 10.0 + 4.3 * np.sin(angle)
            uz = c[2] * 10.0
            noisy_locs[name] = (
                lon0 + ex / (111320.0 * np.cos(np.deg2rad(lat0))),
                lat0 + ny / 111320.0,
                50.0 + uz,
            )
        self.assertIsNone(prepare.align(strict_model, noisy_locs))
        # Adaptive coarse video tolerance succeeds and keeps metric scale (~10.0).
        coarse_model = colmap.Reconstruction(model)
        geo = prepare.align(coarse_model, noisy_locs, max_error=prepare.VIDEO_COARSE_GPS_MAX_ERROR)
        self.assertIsNotNone(geo)
        self.assertEqual(geo["maxErrorMeters"], prepare.VIDEO_COARSE_GPS_MAX_ERROR)
        self.assertGreater(geo["medianGpsErrorMeters"], 3.0)
        self.assertLess(geo["medianGpsErrorMeters"], 6.0)

    def test_video_gpu_hybrid_runs_sequential_then_spatial(self):
        calls = []
        names = [f"clip_frame_{i:09d}.jpg" for i in range(60)]

        def fake_run(cmd, **_):
            calls.append(cmd)
            if cmd[1] == "feature_extractor":
                Path(cmd[cmd.index("--database_path") + 1]).write_bytes(b"")
            return mock.Mock(returncode=0)

        fake_db = mock.MagicMock()
        fake_db.__enter__.return_value.num_images.return_value = len(names)
        fake_db.__enter__.return_value.num_matched_image_pairs.return_value = 250

        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "colmap"
            exe.write_bytes(b"")
            with (mock.patch.object(prepare.subprocess, "run", fake_run),
                  mock.patch.object(colmap.Database, "open", return_value=fake_db)):
                ok = prepare._gpu_extract_and_match(
                    exe, Path(td) / "sfm.db", Path(td), Path(td), names,
                    True, 4000, 8192, True, 6, video_frames=True, coarse_gps=True)
        self.assertTrue(ok)
        self.assertEqual([c[1] for c in calls], ["feature_extractor", "sequential_matcher", "spatial_matcher"])
        seq = calls[1]
        self.assertEqual(seq[seq.index("--SequentialMatching.overlap") + 1], str(prepare.VIDEO_SEQUENTIAL_OVERLAP))
        self.assertEqual(seq[seq.index("--SequentialMatching.quadratic_overlap") + 1], "1")
        sp = calls[2]
        self.assertEqual(sp[sp.index("--SpatialMatching.max_num_neighbors") + 1], "16")


class TestMeshCameraAndGsd(unittest.TestCase):
    def test_select_camera_model_by_pipeline_and_media(self):
        self.assertEqual(prepare.select_camera_model(False, True, 80), "SIMPLE_RADIAL")
        self.assertEqual(prepare.select_camera_model(True, True, 123, video_frames=True), "RADIAL")
        self.assertEqual(prepare.select_camera_model(True, True, 12), "OPENCV")
        self.assertEqual(prepare.select_camera_model(True, False, 50), "RADIAL")
        self.assertEqual(prepare.select_camera_model(True, True, 5), "SIMPLE_RADIAL")

    def _run_gpu_match(self, count, **kwargs):
        calls = []
        names = [f"img_{i:04d}.jpg" for i in range(count)]

        def fake_run(cmd, **_):
            calls.append(cmd)
            if cmd[1] == "feature_extractor":
                Path(cmd[cmd.index("--database_path") + 1]).write_bytes(b"")
            return mock.Mock(returncode=0)

        fake_db = mock.MagicMock()
        fake_db.__enter__.return_value.num_images.return_value = count
        fake_db.__enter__.return_value.num_matched_image_pairs.return_value = count * 4
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "colmap"
            exe.write_bytes(b"")
            with (mock.patch.object(prepare.subprocess, "run", fake_run),
                  mock.patch.object(colmap.Database, "open", return_value=fake_db)):
                ok = prepare._gpu_extract_and_match(
                    exe, Path(td) / "sfm.db", Path(td), Path(td), names,
                    True, 4000, 8192, True, 8, **kwargs)
        self.assertTrue(ok)
        return calls

    def test_mesh_gpu_matching_exhaustive_cutoff_and_camera_model(self):
        calls_132 = self._run_gpu_match(
            132, camera_model="OPENCV", exhaustive_limit=prepare.MESH_EXHAUSTIVE_LIMIT,
            spatial_neighbors=prepare.MESH_SPATIAL_MAX_NEIGHBORS)
        self.assertEqual([c[1] for c in calls_132], ["feature_extractor", "exhaustive_matcher"])
        ext = calls_132[0]
        self.assertEqual(ext[ext.index("--ImageReader.camera_model") + 1], "OPENCV")

        calls_161 = self._run_gpu_match(
            161, camera_model="OPENCV", exhaustive_limit=prepare.MESH_EXHAUSTIVE_LIMIT,
            spatial_neighbors=prepare.MESH_SPATIAL_MAX_NEIGHBORS)
        self.assertEqual([c[1] for c in calls_161], ["feature_extractor", "spatial_matcher"])
        sp = calls_161[1]
        self.assertEqual(sp[sp.index("--SpatialMatching.max_num_neighbors") + 1],
                         str(prepare.MESH_SPATIAL_MAX_NEIGHBORS))

    def test_refine_principal_point_rejects_aspect_and_5pct_drift(self):
        model = synthetic_model([f"p{i}.jpg" for i in range(12)])

        def drift_pp(candidate, _opts):
            candidate.cameras[1].params = np.array([800.0, 800.0, 670.0, 400.0])

        with mock.patch.object(colmap, "bundle_adjustment", side_effect=drift_pp):
            out, info = prepare.refine_principal_point(model, threads=2)
        self.assertIs(out, model)
        self.assertFalse(info["applied"])
        self.assertEqual(info["reason"], "principalPointDrift")

        def drift_aspect(candidate, _opts):
            candidate.cameras[1].params = np.array([800.0, 825.0, 600.0, 400.0])

        with mock.patch.object(colmap, "bundle_adjustment", side_effect=drift_aspect):
            out, info = prepare.refine_principal_point(model, threads=2)
        self.assertIs(out, model)
        self.assertFalse(info["applied"])
        self.assertEqual(info["reason"], "aspectDrift")

    def test_estimate_scene_gsd_handles_poses_and_mocks(self):
        self.assertIsNone(prepare.estimate_scene_gsd(None))
        self.assertIsNone(prepare.estimate_scene_gsd(Model(12, 40)))
        model = synthetic_model([f"p{i}.jpg" for i in range(12)])
        gsd = prepare.estimate_scene_gsd(model)
        self.assertIsNotNone(gsd)
        self.assertAlmostEqual(gsd, 20.5 / 800.0, delta=0.01)


if __name__ == "__main__":
    unittest.main()
