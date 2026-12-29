"""Exercise dispatch and evidence handling with fixture files only."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import cli
import integrations
import policy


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

    def test_profile_receipt_distinguishes_ctest_and_doctest(self):
        Path("CMakeLists.txt").write_text("option(PHOSPHOR_SANITIZE OFF)\n")
        args = self.args("asan", "--execute")

        def fake_step(cmd, stdout, **kwargs):
            build = Path(stdout.name).parent / "build"
            exe = build / "tests/phosphor_tests"
            if "--build" in cmd:
                exe.parent.mkdir(parents=True)
                exe.write_bytes(b"test binary")
                (build / "CMakeCache.txt").write_text("PHOSPHOR_SANITIZE:BOOL=ON\n")
            if "--test-dir" in cmd:
                log = build / "Testing/Temporary/LastTest.log"
                log.parent.mkdir(parents=True)
                log.write_text("[doctest] test cases: 12 | 12 passed | 0 failed | 1 skipped\n")
                stdout.write(b"100% tests passed out of 1\n")
                if replace_binary:
                    exe.write_bytes(b"different binary")
            return subprocess.CompletedProcess(cmd, 0)

        with patch("integrations.run_lease.run", side_effect=fake_step):
            replace_binary = False
            result = integrations.run(args)
            row = policy.receipt(args, result, "a"*40, {})
            build = Path(result["artifacts"]) / "build"
            self.assertEqual(row["tests"], 1)
            self.assertEqual(row["doctest"], dict(cases=12, passed=12, failed=0, skipped=1))
            self.assertEqual(row["binaries"]["tests/phosphor_tests"], policy.digest(build / "tests/phosphor_tests"))
            self.assertEqual(row["cmake_cache_sha256"], policy.digest(build / "CMakeCache.txt"))
            self.assertTrue(policy.valid(row))
            log = build / "Testing/Temporary/LastTest.log"
            log.write_text("changed")
            self.assertFalse(policy.valid(row))
            replace_binary = True
            self.assertEqual(integrations.run(args)["status"], "incomplete")

    def test_ctest_success_cannot_mask_bad_inner_counts(self):
        log = Path("build/Testing/Temporary/LastTest.log")
        log.parent.mkdir(parents=True)
        for cases, passed, failed in ((0, 0, 0), (12, 11, 1), (12, 11, 0)):
            log.write_text(f"[doctest] test cases: {cases} | {passed} passed | {failed} failed | 1 skipped\n")
            with patch("integrations.profile_inputs", return_value={}), self.assertRaises(ValueError):
                integrations.profile_evidence(Path.cwd(), {})

    def test_missing_performance_comparison_is_incomplete(self):
        def empty_comparison(cmd, **kwargs):
            kwargs["stdout"].write(b"_no bench/config in common_\n")
            return subprocess.CompletedProcess(cmd, 0)
        with patch("integrations.snapshot.revision", side_effect=["a"*40, "b"*40]), \
                patch("integrations.subprocess.run", side_effect=empty_comparison):
            data = integrations.run(self.args("perf", "--base", "a", "--head", "b", "--execute"))
        self.assertEqual(data["status"], "incomplete")
