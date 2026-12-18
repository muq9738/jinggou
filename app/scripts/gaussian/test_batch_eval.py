"""Lightweight tests for the cross-scene photo-only batch harness."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import batch_eval


class TestBatchPlan(unittest.TestCase):
    def _manifest(self, root: Path, rows: list[tuple[str, str, int]]) -> Path:
        data = root / "data"
        (data / "按编号").mkdir(parents=True)
        path = data / "下载清单.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["图纸编号", "场景", "原片数"])
            writer.writeheader()
            for identifier, scene, count in rows:
                writer.writerow({"图纸编号": identifier, "场景": scene, "原片数": count})
                photos = data / "按编号" / identifier / "photos"
                photos.mkdir(parents=True)
                # File names, sizes, and ordering are sufficient for the
                # fallback acquisition evidence when Pillow is unavailable.
                for index in range(count):
                    (photos / f"DJI_{index:04d}.JPG").write_bytes(bytes([index % 251]) * 10)
        return path

    def test_duplicate_capture_group_stays_in_one_split(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = [
                ("A", "阳光房", 12),
                ("B", "阳光房", 12),
                ("C", "阳光房", 31),
                ("D", "阳光房", 31),
                ("E", "斜屋面", 41),
            ]
            manifest = self._manifest(root, rows)
            # Make B a metadata duplicate of A.  No content digest is used.
            a = root / "data" / "按编号" / "A" / "photos"
            b = root / "data" / "按编号" / "B" / "photos"
            for source, target in zip(sorted(a.iterdir()), sorted(b.iterdir())):
                target.write_bytes(source.read_bytes())
            plan = batch_eval.create_plan(root / "data", manifest, root / "batch")
            by_id = {row["id"]: row for row in plan["groups"]}
            self.assertEqual(by_id["A"]["capture_group"], by_id["B"]["capture_group"])
            self.assertEqual(by_id["A"]["split"], by_id["B"]["split"])
            self.assertEqual(plan["summary"]["splits"]["development"] + plan["summary"]["splits"].get("holdout", 0), 5)

    def test_plan_is_frozen_and_reports_photo_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = self._manifest(root, [("A", "庭院", 2)])
            # Remove one supported photo after writing the manifest.
            (root / "data" / "按编号" / "A" / "photos" / "DJI_0001.JPG").unlink()
            plan = batch_eval.create_plan(root / "data", manifest, root / "batch")
            self.assertFalse(plan["groups"][0]["ready"])
            output = root / "batch" / "plan.json"
            batch_eval.write_plan(plan, output)
            with self.assertRaises(batch_eval.BatchError):
                batch_eval.write_plan(plan, output)
            batch_eval.write_plan(plan, output, force=True)

    def test_explicit_engine_plan_cli_and_incompatible_options(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = self._manifest(root, [("A", "庭院", 3)])
            for engine in ("brush", "cuda"):
                dest = root / engine
                with patch("builtins.print"):
                    result = batch_eval.main(["plan", "--data-root", str(root / "data"),
                                              "--batch-root", str(dest), "--engine", engine])
                self.assertEqual(result, 0)
                plan = batch_eval.load_plan(dest / "plan.json")
                self.assertEqual(plan["reconstruction"]["gaussianEngine"], engine)
                self.assertTrue(Path(plan["groups"][0]["output"]).is_relative_to(dest.resolve()))
            legacy = batch_eval.create_plan(manifest.parent, manifest, root / "auto")
            self.assertNotIn("gaussianEngine", legacy["reconstruction"])
            with self.assertRaisesRegex(batch_eval.BatchError, "disableTerrain"):
                batch_eval.create_plan(manifest.parent, manifest, root / "invalid",
                                       engine="cuda", disable_terrain=True)


class TestBatchRun(unittest.TestCase):
    def _plan(self, root: Path) -> dict:
        output = root / "models" / "development" / "阳光房" / "A"
        return {
            "schema": "uavtools-gaussian-batch-plan",
            "plan_version": 1,
            "plan_path": str(root / "plan.json"),
            "batch_root": str(root),
            "reconstruction": {"quality": "balanced", "disableTerrain": False},
            "groups": [
                {
                    "id": "A",
                    "scene": "阳光房",
                    "split": "development",
                    "photo_count": 12,
                    "photo_tier": "small",
                    "input": str(root / "photos"),
                    "output": str(output),
                    "status_file": str(root / "status" / "A.json"),
                    "ready": True,
                }
            ],
        }

    def test_run_sends_photo_only_payload_and_resumes_finished_product(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plan = self._plan(root)
            calls: list[tuple[str, str, dict | None]] = []

            def fake_request(base, method, path, payload=None, timeout=30):
                calls.append((method, path, payload))
                if method == "POST":
                    self.assertNotIn("gaussianEngine", payload)
                    self.assertNotIn("3dtiles", json.dumps(payload, ensure_ascii=False))
                    self.assertNotIn("pos.csv", json.dumps(payload, ensure_ascii=False))
                    return {"id": "job-a"}
                if len(calls) == 2:
                    return {"id": "job-a", "state": "running"}
                output = Path(plan["groups"][0]["output"])
                output.mkdir(parents=True)
                (output / "tileset.json").write_text("{}", encoding="utf-8")
                (output / "conversion-report.json").write_text("{}", encoding="utf-8")
                return {"id": "job-a", "state": "succeeded", "report": {}}

            with patch.object(batch_eval, "_json_request", side_effect=fake_request):
                states = batch_eval.run_plan(plan, "http://127.0.0.1:1", poll_seconds=0.01)
            self.assertEqual(states[0]["state"], "succeeded")
            self.assertTrue((root / "status" / "A.json").is_file())
            with patch.object(batch_eval, "_json_request", side_effect=AssertionError("must resume without API")):
                resumed = batch_eval.run_plan(plan, "http://127.0.0.1:1")
            self.assertEqual(resumed[0]["state"], "succeeded")

    def _complete_output(self, plan, report):
        output = Path(plan["groups"][0]["output"])
        batch_eval.atomic_write_json(output / "tileset.json", {})
        batch_eval.atomic_write_json(output / "conversion-report.json", report)

    def test_engine_selected_for_submission_checkpoint_resume_and_report(self):
        for engine in ("brush", "cuda"):
            with self.subTest(engine=engine), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                plan = self._plan(root)
                plan["reconstruction"].update(gaussianEngine=engine, disableTerrain=engine == "brush")
                planned, = batch_eval.run_plan(plan, "mock", dry_run=True)
                self.assertEqual(planned["gaussianEngine"], engine)
                self.assertFalse((root / "status").exists())

                def respond(base, method, path, payload=None):
                    job = {"id": "test", "spec": {"gaussianEngine": engine}}
                    if method == "POST":
                        self.assertEqual(payload["gaussianEngine"], engine)
                        self.assertEqual(payload["disableTerrain"], engine == "brush")
                        self.assertEqual(set(payload), {"type", "input", "output", "quality",
                                                        "gaussianEngine", "disableTerrain"})
                        return job
                    self._complete_output(plan, {"engine": engine})
                    return dict(job, state="succeeded")

                with patch.object(batch_eval, "_json_request", side_effect=respond) as api:
                    for _ in range(2):
                        result, = batch_eval.run_plan(plan, "mock")
                        self.assertEqual(result["state"], "succeeded")
                        self.assertEqual(result["gaussianEngine"], engine)
                    self.assertEqual(api.call_count, 2)
                report = batch_eval.collect_report(plan)
                self.assertEqual(report["groups"][0]["gaussianEngine"], engine)
                batch_eval.write_report(report, root / "report.json")
                with (root / "report.csv").open(encoding="utf-8-sig") as stream:
                    self.assertEqual(next(csv.DictReader(stream))["gaussianEngine"], engine)

    def test_invalid_plan_engine_or_cuda_disable_terrain_never_submits(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(batch_eval, "_json_request") as request:
            plan = self._plan(Path(folder))
            for name in ("cuda", "unknown"):
                plan["reconstruction"].update(gaussianEngine=name, disableTerrain=True)
                batch_eval.atomic_write_json(Path(plan["plan_path"]), plan)
                with self.assertRaises(batch_eval.BatchError):
                    batch_eval.load_plan(Path(plan["plan_path"]))
                with self.assertRaises(batch_eval.BatchError):
                    batch_eval.run_plan(plan, "mock")
            request.assert_not_called()

    def test_cuda_never_relabels_existing_brush_or_unmarked_product(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(batch_eval, "_json_request") as request, \
                patch.object(batch_eval, "run_evaluator") as evaluator:
            root = Path(folder)
            plan = self._plan(root)
            plan["reconstruction"]["gaussianEngine"] = "cuda"
            checkpoint = root / "status" / "A.json"
            for state in ("succeeded", "interrupted"):
                old = {"state": state, "job_id": "old"}
                batch_eval.atomic_write_json(checkpoint, old)
                for contents in ({"engine": "brush"}, {}):
                    self._complete_output(plan, contents)
                    with self.assertRaisesRegex(batch_eval.BatchError, "引擎不符"):
                        batch_eval.run_plan(plan, "mock", evaluator=["unused"])
                    if state == "succeeded":
                        with self.assertRaisesRegex(batch_eval.BatchError, "引擎不符"):
                            batch_eval.collect_report(plan)
                    self.assertEqual(batch_eval.read_json(checkpoint), old)
            plan["reconstruction"]["gaussianEngine"] = "brush"
            batch_eval.atomic_write_json(checkpoint, {"state": "succeeded"})
            resumed, = batch_eval.run_plan(plan, "mock")
            self.assertEqual(resumed["gaussianEngine"], "brush")
            request.assert_not_called()
            evaluator.assert_not_called()

    def test_interrupted_cuda_checks_terminal_job_and_new_product_before_callback(self):
        for spec, report in (("brush", "cuda"), ("cuda", "brush")):
            with self.subTest(spec=spec), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                plan = self._plan(root)
                plan["reconstruction"]["gaussianEngine"] = "cuda"
                batch_eval.atomic_write_json(root / "status" / "A.json", {"state": "running", "job_id": "old"})

                def complete(base, method, path):
                    self.assertEqual(method, "GET")
                    self._complete_output(plan, {"engine": report})
                    return {"state": "succeeded", "spec": {"gaussianEngine": spec}}

                with patch.object(batch_eval, "_json_request", side_effect=complete), \
                        patch.object(batch_eval, "run_evaluator") as evaluator:
                    with self.assertRaisesRegex(batch_eval.BatchError, "引擎不符"):
                        batch_eval.run_plan(plan, "mock", evaluator=["unused"])
                    evaluator.assert_not_called()

    def test_new_cuda_rejects_silent_service_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = self._plan(Path(folder))
            plan["reconstruction"]["gaussianEngine"] = "cuda"

            def fallback(base, method, path, payload=None):
                if method == "POST":
                    return {"id": "test"}
                self._complete_output(plan, {})
                return {"state": "succeeded"}

            with patch.object(batch_eval, "_json_request", side_effect=fallback), \
                    patch.object(batch_eval, "run_evaluator") as evaluator:
                result, = batch_eval.run_plan(plan, "mock", evaluator=["unused"])
                self.assertEqual(result["state"], "failed")
                self.assertIn("引擎不符", result["error"])
                evaluator.assert_not_called()

    def test_report_counts_pending_and_failed_without_reference_reads(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plan = self._plan(root)
            report = batch_eval.collect_report(plan)
            self.assertEqual(report["summary"]["states"], {"pending": 1})
            self.assertEqual(report["groups"][0]["state"], "pending")

    def test_failed_evaluator_resumes_callback_without_rebuilding(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plan = self._plan(root)
            output = Path(plan["groups"][0]["output"])
            output.mkdir(parents=True)
            (output / "tileset.json").write_text("{}", encoding="utf-8")
            (output / "conversion-report.json").write_text("{}", encoding="utf-8")
            status_path = root / "status" / "A.json"
            batch_eval.atomic_write_json(
                status_path,
                {"scene_id": "A", "split": "development", "state": "succeeded", "evaluation": {"state": "failed"}},
            )
            marker = root / "callback.txt"
            command = [
                sys.executable,
                "-c",
                "from pathlib import Path; Path(__import__('os').environ['MARKER']).write_text(__import__('os').environ['UAV_BATCH_OUTPUT'])",
            ]
            import os

            old_marker = os.environ.get("MARKER")
            os.environ["MARKER"] = str(marker)
            try:
                with patch.object(batch_eval, "_json_request", side_effect=AssertionError("rebuild must not run")):
                    states = batch_eval.run_plan(plan, "http://127.0.0.1:1", evaluator=command)
            finally:
                if old_marker is None:
                    os.environ.pop("MARKER", None)
                else:
                    os.environ["MARKER"] = old_marker
            self.assertEqual(states[0]["state"], "succeeded")
            self.assertEqual(states[0]["evaluation"]["state"], "succeeded")
            self.assertEqual(marker.read_text(encoding="utf-8"), str(output))

    def test_interrupted_job_waits_for_terminal_success_without_duplicate_submit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plan = self._plan(root)
            status_path = root / "status" / "A.json"
            batch_eval.atomic_write_json(
                status_path,
                {
                    "scene_id": "A",
                    "split": "development",
                    "state": "running",
                    "job_id": "old-job",
                    "updated_at": "2026-12-12T00:00:00+00:00",
                },
            )
            calls: list[tuple[str, str]] = []
            old_gets = 0

            def fake_request(base, method, path, payload=None, timeout=30):
                nonlocal old_gets
                calls.append((method, path))
                self.assertEqual(method, "GET")
                if path.endswith("/old-job"):
                    old_gets += 1
                    if old_gets == 1:
                        return {"id": "old-job", "state": "running"}
                    output = Path(plan["groups"][0]["output"])
                    output.mkdir(parents=True)
                    (output / "tileset.json").write_text("{}", encoding="utf-8")
                    (output / "conversion-report.json").write_text("{}", encoding="utf-8")
                    return {"id": "old-job", "state": "succeeded", "report": {}}
                self.fail(f"unexpected API path: {path}")

            with patch.object(batch_eval, "_json_request", side_effect=fake_request):
                states = batch_eval.run_plan(
                    plan,
                    "http://127.0.0.1:1",
                    poll_seconds=0,
                    cancel_wait_seconds=0.01,
                )
            self.assertEqual(states[0]["state"], "succeeded")
            self.assertTrue(states[0]["recovered_from_interrupted"])
            self.assertEqual(len(calls), 2)
            self.assertTrue(all(method == "GET" for method, _ in calls))

    def test_interrupted_job_404_reuses_product_and_only_runs_evaluator(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plan = self._plan(root)
            output = Path(plan["groups"][0]["output"])
            output.mkdir(parents=True)
            (output / "tileset.json").write_text("{}", encoding="utf-8")
            (output / "conversion-report.json").write_text("{}", encoding="utf-8")
            batch_eval.atomic_write_json(
                root / "status" / "A.json",
                {
                    "scene_id": "A",
                    "split": "development",
                    "state": "running",
                    "job_id": "forgotten-job",
                },
            )

            def missing_job(base, method, path, payload=None, timeout=30):
                self.assertEqual(method, "GET")
                self.assertTrue(path.endswith("/forgotten-job"))
                raise batch_eval.BatchError("景构 API GET /api/gaussian/jobs/forgotten-job 返回 HTTP 404: gone after restart")

            with patch.object(batch_eval, "_json_request", side_effect=missing_job) as request:
                with patch.object(
                    batch_eval,
                    "run_evaluator",
                    return_value={"state": "succeeded", "returncode": 0},
                ) as evaluator:
                    states = batch_eval.run_plan(
                        plan,
                        "http://127.0.0.1:1",
                        evaluator=["synthetic-evaluator"],
                    )
            self.assertEqual(states[0]["state"], "succeeded")
            self.assertEqual(states[0]["recovery_reason"], "旧任务 GET 404，复用完整照片成品")
            request.assert_called_once()
            evaluator.assert_called_once()

    def test_interrupted_job_404_without_product_submits_once(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plan = self._plan(root)
            batch_eval.atomic_write_json(
                root / "status" / "A.json",
                {
                    "scene_id": "A",
                    "split": "development",
                    "state": "submitted",
                    "job_id": "forgotten-job",
                },
            )
            calls: list[tuple[str, str]] = []

            def fake_request(base, method, path, payload=None, timeout=30):
                calls.append((method, path))
                if method == "GET" and path.endswith("/forgotten-job"):
                    raise batch_eval.BatchError("景构 API GET /api/gaussian/jobs/forgotten-job 返回 HTTP 404: gone after restart")
                if method == "POST" and path == "/api/gaussian/jobs":
                    return {"id": "new-job"}
                if method == "GET" and path.endswith("/new-job"):
                    output = Path(plan["groups"][0]["output"])
                    output.mkdir(parents=True)
                    (output / "tileset.json").write_text("{}", encoding="utf-8")
                    (output / "conversion-report.json").write_text("{}", encoding="utf-8")
                    return {"id": "new-job", "state": "succeeded", "report": {}}
                self.fail(f"unexpected API call: {method} {path}")

            with patch.object(batch_eval, "_json_request", side_effect=fake_request):
                states = batch_eval.run_plan(plan, "http://127.0.0.1:1")
            self.assertEqual(states[0]["state"], "succeeded")
            self.assertEqual([method for method, _ in calls], ["GET", "POST", "GET"])

    def test_interrupted_active_job_stops_without_duplicate_submit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plan = self._plan(root)
            batch_eval.atomic_write_json(
                root / "status" / "A.json",
                {"scene_id": "A", "split": "development", "state": "running", "job_id": "old-job"},
            )

            def still_running(base, method, path, payload=None, timeout=30):
                self.assertEqual(method, "GET")
                return {"id": "old-job", "state": "running"}

            with patch.object(batch_eval, "_json_request", side_effect=still_running):
                states = batch_eval.run_plan(
                    plan,
                    "http://127.0.0.1:1",
                    poll_seconds=0,
                    cancel_wait_seconds=0.01,
                )
            self.assertEqual(states[0]["state"], "interrupted")
            self.assertTrue(states[0]["batch_stopped"])
            self.assertIn("旧任务仍未进入终态", states[0]["error"])

    def test_interrupted_checkpoint_without_job_or_product_stops(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plan = self._plan(root)
            batch_eval.atomic_write_json(
                root / "status" / "A.json",
                {"scene_id": "A", "split": "development", "state": "interrupted"},
            )
            with patch.object(batch_eval, "_json_request", side_effect=AssertionError("must not submit")):
                states = batch_eval.run_plan(plan, "http://127.0.0.1:1")
            self.assertEqual(states[0]["state"], "interrupted")
            self.assertTrue(states[0]["batch_stopped"])
            self.assertIn("没有 job_id", states[0]["error"])


if __name__ == "__main__":
    unittest.main()
