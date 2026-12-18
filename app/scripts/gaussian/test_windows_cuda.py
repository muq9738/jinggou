import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import windows_cuda as setup


class TestWindowsCUDA(unittest.TestCase):
    def test_cli_inherits_isolated_runtime_and_arguments(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            exe = root / "colmap.exe"
            exe.touch()
            python = root / "Scripts/python.exe"
            python.parent.mkdir()
            python.touch()
            app = root / "gaussian-reconstruct.exe"
            rest = ["-input", "D:/照片 01", "-output", "D:/结果"]
            args = ["windows_cuda.py", "--venv", str(root), "--colmap", str(exe),
                    "--run", str(app), *rest]
            help_text = b"PatchMatchStereo.geom_consistency PatchMatchStereo.filter PatchMatchStereo.gpu_index"
            with patch.object(sys, "argv", args), patch.object(sys, "platform", "win32"), \
                    patch.object(subprocess, "run") as run:
                run.return_value.stdout = help_text
                setup.main()
                self.assertEqual(run.call_count, 4)
                probe, sfm, gpu, launched = run.call_args_list
                self.assertIn("QT_PLUGIN_PATH", probe.kwargs["env"])
                self.assertEqual(gpu.args[0][-1], "--check")
                self.assertIn("pycolmap", sfm.args[0][-1])
                self.assertEqual(launched.args[0], [app.resolve(), *rest])
                self.assertEqual(launched.kwargs["env"]["JINGGOU_PYTHON"], str(python.resolve()))
                self.assertEqual(launched.kwargs["env"]["JINGGOU_COLMAP"], str(exe.resolve()))

    def test_missing_patchmatch(self):
        with tempfile.TemporaryDirectory() as d, patch.object(subprocess, "run") as run:
            path = Path(d) / "colmap.exe"
            path.touch()
            run.return_value.stdout = b"CPU only"
            with self.assertRaisesRegex(ValueError, "PatchMatch"):
                setup.check_colmap(path)
