"""Exercise dispatch and evidence handling with fixture files only."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import cli
import integrations


class NativeTools(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(folder.name)
        self.parser = cli.parser()
        self.build = Path("build/release")
        self.build.mkdir(parents=True)
        (self.build / "CMakeCache.txt").write_text(f"CMAKE_HOME_DIRECTORY:INTERNAL={Path.cwd()}\n")
        (self.build / "phosphor").touch()
        Path("tools").mkdir()
        for name in ("heavy_lock.py", "gpu_lock.py", "run_checked.py", "archive_check.sh", "visual_check.sh"):
            Path("tools", name).touch()

    def args(self, *args):
        return self.parser.parse_args(["run", *args])

    def test_driver_writes_are_isolated_even_with_old_output_as_reference(self):
        for name in ("archive", "visual"):
            baseline = self.build / (name + "-check")
            baseline.mkdir()
            for n in range(1, 9):
                (baseline / f"bench{n}.png").write_text("baseline")
            out = Path("run-" + name)
            out.mkdir()
            args = self.args(name, "--execute", "--reference", str(baseline))
            command, = integrations.commands(args, out)
            self.assertEqual(command[-1], str(baseline.resolve()))
            self.assertEqual(Path(command[-2]), out / "inputs")
            self.assertTrue((out / "inputs/phosphor").samefile(self.build / "phosphor"))
            self.assertFalse((out / "inputs" / baseline.name).exists())
            self.assertEqual(command.count("tools/heavy_lock.py"), 1)
            self.assertEqual(command.count("tools/gpu_lock.py"), 1)

    def test_existing_cache_for_another_worktree_refused(self):
        (self.build / "CMakeCache.txt").write_text("CMAKE_HOME_DIRECTORY:INTERNAL=/another")
        with self.assertRaisesRegex(ValueError, "exact checkout"):
            integrations.run(self.args("graph"))

    def test_missing_result_cannot_pass_even_if_driver_succeeds(self):
        (self.build / "tests").mkdir()
        (self.build / "tests/phosphor_tests").touch()
        (self.build / "tests/phosphor_tests").chmod(0o755)
        with patch("integrations.subprocess.run", return_value=subprocess.CompletedProcess([], 0)):
            for name in ("capture", "validation", "graph", "properties"):
                result = integrations.run(self.args(name, "--execute"))
                self.assertEqual(result["status"], "incomplete", name)

    def test_profiles_use_separate_cpu_builds(self):
        Path("CMakeLists.txt").write_text("option(PHOSPHOR_SANITIZE OFF)\n")
        for profile in integrations.PROFILES:
            data = integrations.run(self.args(profile))
            self.assertEqual(data["status"], "planned")
            configure = data["steps"][0]["command"]
            self.assertIn("PHOSPHOR_BUILD_APP=OFF", configure)
            self.assertNotIn("build/release", configure)
            self.assertEqual("PHOSPHOR_SANITIZE=ON" in configure, profile == "asan")
            self.assertEqual("fsanitize=thread" in configure, profile == "tsan")
            self.assertEqual("fcoverage-mapping" in configure, profile == "coverage")
        self.assertFalse(Path(".cache").exists())

    def test_missing_performance_comparison_is_incomplete(self):
        def empty_comparison(cmd, **kwargs):
            kwargs["stdout"].write(b"_no bench/config in common_\n")
            return subprocess.CompletedProcess(cmd, 0)
        with patch("integrations.snapshot.revision", side_effect=["a"*40, "b"*40]), \
                patch("integrations.subprocess.run", side_effect=empty_comparison):
            data = integrations.run(self.args("perf", "--base", "a", "--head", "b", "--execute"))
        self.assertEqual(data["status"], "incomplete")
