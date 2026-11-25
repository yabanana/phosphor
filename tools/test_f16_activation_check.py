#!/usr/bin/env python3
"""F16 ticket 04: tests of tools/f16_activation_check.sh (stdlib only; a fake `phosphor` in a temporary build directory echoes its
argv and prints a scripted SWITCH line; no GPU process, no lock)."""
import os
import pathlib
import shutil
import stat
import subprocess
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = REPO / "tools" / "f16_activation_check.sh"

FAKE_APP = """#!/bin/sh
printf '%s\\n' "$@" > "$(dirname "$0")/argv.txt"
cat "$(dirname "$0")/scripted.txt"
exit "$(cat "$(dirname "$0")/exit.txt" 2>/dev/null || echo 0)"
"""


def argv_problems(argv, caller=()):
    """The argv contract of the script: --frame-trace and `--warmup 120`; neither --switch-every nor --pipeline-sync unless the caller
    passed it."""
    problems = []
    if "--frame-trace" not in argv:
        problems.append("no --frame-trace")
    if "--warmup" not in argv or argv[argv.index("--warmup") + 1] != "120":
        problems.append("no --warmup 120")
    if "--switch-every" in argv:
        problems.append("--switch-every present")
    if "--pipeline-sync" in argv and "--pipeline-sync" not in caller:
        problems.append("--pipeline-sync present without the caller")
    return problems


class ActivationCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-activation-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.build = self.tmp / "build"
        self.build.mkdir()
        app = self.build / "phosphor"
        app.write_text(FAKE_APP)
        app.chmod(app.stat().st_mode | stat.S_IXUSR)

    def run_script(self, scripted, *app_args, script=SCRIPT, frames="300", exit_code=0):
        (self.build / "scripted.txt").write_text(scripted)
        (self.build / "exit.txt").write_text(str(exit_code))
        done = subprocess.run(["bash", str(script), str(self.build), frames, *app_args], capture_output=True, text=True, timeout=60)
        argv_file = self.build / "argv.txt"
        self.argv = argv_file.read_text().splitlines() if argv_file.is_file() else []
        return done

    def test_switch_records_without_hitches_exit_0(self):
        done = self.run_script("SWITCH n=3 hitches 0 | load ms mean/max: total 0.00/0.00\nPIPELINES requests 1\n", "--material-toggle-every", "20")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("SWITCH n=3 hitches 0", done.stdout)
        self.assertIn("OK", done.stdout)
        for pattern in ("error:", "[ERROR]", "| FAIL", "failed assertion"):  # the gate log rule: nothing on a success path
            self.assertNotIn(pattern, done.stdout + done.stderr)

    def test_hitches_exit_1(self):
        done = self.run_script("SWITCH n=3 hitches 2 | load ms mean/max: total 9.00/9.00\n")
        self.assertEqual(done.returncode, 1)
        self.assertIn("2 switch(es) with hitches", done.stderr)

    def test_no_switch_record_and_a_missing_line_exit_1(self):
        done = self.run_script("SWITCH n=0 hitches 0 | load ms mean/max: total 0.00/0.00\n")
        self.assertEqual(done.returncode, 1)
        self.assertIn("no switch record", done.stderr)
        done = self.run_script("PIPELINES requests 1\n")
        self.assertEqual(done.returncode, 1)
        self.assertIn("no switch record", done.stderr)

    def test_a_failing_app_exits_1(self):
        done = self.run_script("SWITCH n=3 hitches 0\n", exit_code=3)
        self.assertEqual(done.returncode, 1)

    def test_usage_and_a_missing_app(self):
        done = subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 2)
        self.assertIn("usage", done.stderr)
        (self.build / "phosphor").unlink()
        done = subprocess.run(["bash", str(SCRIPT), str(self.build), "10"], capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 1)

    def test_the_recorded_argv_has_frame_trace_and_warmup_and_neither_switch_every_nor_pipeline_sync(self):
        done = self.run_script("SWITCH n=1 hitches 0\n", "--scene", "procedural", "--bench", "2")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(argv_problems(self.argv), [])
        self.assertIn("--frame-trace", self.argv)
        self.assertEqual(self.argv[self.argv.index("--warmup") + 1], "120")
        self.assertEqual(self.argv[self.argv.index("--frames") + 1], "300")
        self.assertEqual(self.argv[-4:], ["--scene", "procedural", "--bench", "2"])  # the app arguments follow
        self.assertTrue(self.argv[self.argv.index("--frame-trace") + 1].endswith("activation-trace.csv"))

    def test_pipeline_sync_is_present_only_when_the_caller_passes_it(self):
        done = self.run_script("SWITCH n=1 hitches 0\n", "--pipeline-sync")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("--pipeline-sync", self.argv)
        self.assertEqual(argv_problems(self.argv, caller=["--pipeline-sync"]), [])
        self.assertNotEqual(argv_problems(self.argv), [])  # without the caller's flag it would be a problem

    def test_control_a_copy_of_the_script_with_switch_every_fails_the_argv_check(self):
        text = SCRIPT.read_text()
        self.assertIn("--no-vsync --no-ui", text)
        mutated = self.tmp / "mutated.sh"
        mutated.write_text(text.replace("--no-vsync --no-ui", "--switch-every 20 --no-vsync --no-ui"))
        done = self.run_script("SWITCH n=1 hitches 0\n", script=mutated)
        self.assertEqual(done.returncode, 0)  # the copy still runs ...
        self.assertIn("--switch-every", self.argv)
        self.assertEqual(argv_problems(self.argv), ["--switch-every present"])  # ... and the argv check rejects it
        original = self.run_script("SWITCH n=1 hitches 0\n")
        self.assertEqual(argv_problems(self.argv), [], original.stderr)

    def test_the_script_takes_no_lock_and_starts_one_process(self):
        text = SCRIPT.read_text()
        code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
        for forbidden in ("flock", "gpu_lock", "gpu-verification", "pgrep", "sleep"):
            self.assertNotIn(forbidden, code)
        self.assertEqual(code.count('"$app" --frames'), 1)  # exactly one process start
        self.assertFalse(os.access(SCRIPT, os.X_OK), "committed without the executable bit: callers invoke it with bash")


if __name__ == "__main__":
    unittest.main(verbosity=1)
