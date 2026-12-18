#!/usr/bin/env python3
"""Tests for tools/f16_build.sh with a fake cmake on PATH (no real build)."""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

TOOLS = os.path.dirname(os.path.abspath(__file__))

FAKE_CMAKE = """#!/bin/sh
echo "$@" >> "$FAKE_CMAKE_CALLS"
echo "fake cmake output: $@"
exit "${FAKE_CMAKE_EXIT:-0}"
"""


class BuildScriptTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = os.path.join(self.tmp.name, "repo-x")
        os.makedirs(os.path.join(self.root, "tools"))
        for name in ("f16_build.sh", "heavy_lock.py"):
            shutil.copy(os.path.join(TOOLS, name), os.path.join(self.root, "tools", name))
        self.bin = os.path.join(self.tmp.name, "bin")
        os.makedirs(self.bin)
        fake = os.path.join(self.bin, "cmake")
        with open(fake, "w") as f:
            f.write(FAKE_CMAKE)
        os.chmod(fake, 0o755)
        self.calls = os.path.join(self.tmp.name, "calls.txt")
        self.lockdir = os.path.join(self.tmp.name, "locks")
        self.env = dict(os.environ, PATH=self.bin + os.pathsep + os.environ["PATH"], FAKE_CMAKE_CALLS=self.calls,
                        F16_HEAVY_LOCK_DIR=self.lockdir, F16_GPU_LOCK_FILE=os.path.join(self.tmp.name, "gpu.lock"))
        self.env.pop("F16_BUILD_ALLOW_ANY_PRESET", None)

    def tearDown(self):
        self.tmp.cleanup()

    def build(self, *args, **env):
        e = dict(self.env, **env)
        return subprocess.run(["bash", os.path.join(self.root, "tools", "f16_build.sh"), *args], env=e,
                              capture_output=True, text=True, timeout=60)

    def cmake_calls(self):
        return open(self.calls).read().splitlines() if os.path.exists(self.calls) else []

    def lock_log(self):
        path = os.path.join(self.lockdir, "log.jsonl")
        return [json.loads(line) for line in open(path)] if os.path.exists(path) else []

    def test_existing_cache_builds_without_configuring(self):
        os.makedirs(os.path.join(self.root, "build", "f16-writer"))
        open(os.path.join(self.root, "build", "f16-writer", "CMakeCache.txt"), "w").close()
        r = self.build("f16-writer")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.cmake_calls(), ["--build --preset f16-writer"])

    def test_build_takes_the_lock_and_logs(self):
        r = self.build("f16-writer", "-j", "4", "--target", "foo")
        self.assertEqual(r.returncode, 0, r.stderr)
        # No cache yet: configure once, then build (both inside the lock).
        self.assertEqual(self.cmake_calls(), ["--preset f16-writer", "--build --preset f16-writer -j 4 --target foo"])
        recs = self.lock_log()
        self.assertEqual([x["event"] for x in recs], ["acquired", "released"])
        self.assertEqual(recs[0]["weight"], 1)
        self.assertEqual(recs[0]["holder"], "build:f16-writer:repo-x")
        logs = glob.glob(os.path.join(self.root, "build", "f16-build-logs", "f16-writer-*.log"))
        self.assertEqual(len(logs), 1)
        self.assertIn(logs[0], r.stdout)                      # the path is printed
        self.assertIn("fake cmake output", open(logs[0]).read())
        # log name carries the acquisition time of the lock log
        stamp = recs[0]["acquired_utc"].replace(":", "").replace("-", "")
        self.assertTrue(logs[0].endswith("f16-writer-%s.log" % stamp))

    def test_failure_exit_code_and_tail(self):
        r = self.build("f16-writer-asan", FAKE_CMAKE_EXIT="3")
        self.assertEqual(r.returncode, 3)
        self.assertIn("FAILED", r.stderr)
        self.assertIn("fake cmake output", r.stderr)
        self.assertEqual(self.lock_log()[-1]["exit"], 3)

    def test_job_limits_negative_controls(self):
        for args in (["-j", "8"], ["-j8"], ["--parallel", "5"], ["--parallel=16"], ["-j"], ["--parallel"],
                     ["--", "-j", "9"], ["-j", "0"], ["-j", "x"]):
            with self.subTest(args=args):
                r = self.build("f16-writer", *args)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertIn("refused", r.stderr)
        self.assertEqual(self.cmake_calls(), [])              # cmake never ran
        self.assertEqual(self.lock_log(), [])                 # and the lock was never taken
        for args in (["-j", "4"], ["-j1"], ["--parallel", "3"], ["--parallel=2"]):
            with self.subTest(ok=args):
                self.assertEqual(self.build("f16-writer", *args).returncode, 0)

    def test_preset_refused_unless_override(self):
        r = self.build("release")
        self.assertEqual(r.returncode, 2)
        self.assertIn("refused", r.stderr)
        self.assertEqual(self.cmake_calls(), [])
        self.assertEqual(self.lock_log(), [])
        r = self.build("release", F16_BUILD_ALLOW_ANY_PRESET="1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.cmake_calls(), ["--preset release", "--build --preset release"])
        self.assertEqual(self.lock_log()[0]["holder"], "build:release:repo-x")

    def test_no_preset(self):
        self.assertEqual(self.build().returncode, 2)

    def test_waits_while_gpu_run_holds_both_slots(self):
        hold = subprocess.Popen([sys.executable, "-I", os.path.join(TOOLS, "heavy_lock.py"), "run", "--weight", "2",
                                 "--holder", "gpu", "--dir", self.lockdir, "--gpu-lock", self.env["F16_GPU_LOCK_FILE"],
                                 "--", "sleep", "30"])
        try:
            import time
            time.sleep(1.0)
            with self.assertRaises(subprocess.TimeoutExpired):
                subprocess.run(["bash", os.path.join(self.root, "tools", "f16_build.sh"), "f16-writer"],
                               env=self.env, capture_output=True, timeout=1.5)
            self.assertEqual(self.cmake_calls(), [])
        finally:
            hold.terminate()
            hold.wait()


if __name__ == "__main__":
    unittest.main()
