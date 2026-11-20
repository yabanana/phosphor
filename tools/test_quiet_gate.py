#!/usr/bin/env python3
"""Tests for tools/quiet_gate.py (01a).  No GPU.  The process list of the command form comes from a file
(F16_QUIET_GATE_PS_FILE, test-only) so the tests do not depend on what runs on the machine."""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quiet_gate  # noqa: E402

TOOL = Path(__file__).resolve().parent / "quiet_gate.py"

PS = """  12.0 /usr/bin/clang++
  60.0 /bin/python3
  99.0 /x/phosphor
   1.0 /usr/bin/ninja
   0.5 /bin/zsh
"""


class BusyProcsTest(unittest.TestCase):
    def test_busy_names_and_cpu_threshold_phosphor_ignored(self):
        self.assertEqual(quiet_gate.busy_procs(ps_output=PS), ["clang++:12", "python3:60", "ninja:1"])

    def test_allow_skips_only_non_builder_processes_at_the_gate(self):
        hits = quiet_gate.busy_procs(gate=True, allow={"python3", "clang++"}, ps_output=PS)
        self.assertEqual(hits, ["clang++:12", "ninja:1"])

    def test_allow_does_not_apply_to_the_run_sampling(self):
        hits = quiet_gate.busy_procs(gate=False, allow={"python3"}, ps_output=PS)
        self.assertIn("python3:60", hits)


class WaitQuietTest(unittest.TestCase):
    def test_quiet_machine_returns_a_record(self):
        rec = quiet_gate.wait_quiet(max_load=4, settle=0, timeout=2, interval=0.01,
                                    load_fn=lambda: 0.5, busy_fn=lambda: [])
        self.assertIsNotNone(rec)
        self.assertIn("waited_s", rec)
        self.assertEqual(rec["load_before"], 0.5)

    def test_no_window_returns_none(self):
        rec = quiet_gate.wait_quiet(max_load=4, settle=0, timeout=0.2, interval=0.01,
                                    load_fn=lambda: 0.5, busy_fn=lambda: ["clang:80"])
        self.assertIsNone(rec)

    def test_high_load_is_not_quiet(self):
        rec = quiet_gate.wait_quiet(max_load=4, settle=0, timeout=0.2, interval=0.01,
                                    load_fn=lambda: 9.0, busy_fn=lambda: [])
        self.assertIsNone(rec)

    def test_settle_time_is_respected_and_reset_by_a_busy_sample(self):
        samples = iter([["clang:80"]] * 3)

        def busy():
            return next(samples, [])
        start = time.monotonic()
        rec = quiet_gate.wait_quiet(max_load=4, settle=0.3, timeout=5, interval=0.02,
                                    load_fn=lambda: 0.1, busy_fn=busy)
        self.assertIsNotNone(rec)
        self.assertGreaterEqual(time.monotonic() - start, 0.3)


class CommandFormTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.ps = self.dir / "ps.txt"
        self.ps.write_text("")

    def tearDown(self):
        self.tmp.cleanup()

    def run_gate(self, extra, command, ps_text="", tag="nested/dir/rec.json"):
        self.ps.write_text(ps_text)
        env = dict(os.environ, F16_QUIET_GATE_PS_FILE=str(self.ps))
        args = [sys.executable, "-I", str(TOOL), "--tag", str(self.dir / tag), "--max-load", "1000", "--settle", "0",
                "--interval", "0.05"] + extra + ["--"] + command
        done = subprocess.run(args, capture_output=True, text=True, timeout=60, env=env)
        record = self.dir / tag
        return done, (json.loads(record.read_text()) if record.exists() else None)

    def test_quiet_run_is_not_disturbed_and_creates_the_tag_directory(self):
        done, rec = self.run_gate(["--require-quiet"], ["sleep", "0.3"])
        self.assertEqual(done.returncode, 0)
        self.assertIsNotNone(rec)
        self.assertTrue(rec["ran"])
        self.assertFalse(rec["disturbed"])
        self.assertEqual(rec["busy_seen"], [])
        self.assertEqual(rec["exit"], 0)

    def test_busy_process_marks_the_run_disturbed(self):
        done, rec = self.run_gate(["--allow", "spinner"], ["sleep", "0.3"], ps_text="90.0 /bin/spinner\n")
        self.assertEqual(done.returncode, 0, "without --require-quiet the command's exit code is returned")
        self.assertTrue(rec["disturbed"])
        self.assertIn("spinner:90", rec["busy_seen"])

    def test_require_quiet_exits_7_when_disturbed(self):
        done, rec = self.run_gate(["--allow", "spinner", "--require-quiet"], ["sleep", "0.3"], ps_text="90.0 /bin/spinner\n")
        self.assertEqual(done.returncode, 7)
        self.assertTrue(rec["disturbed"])

    def test_failing_command_wins_over_7(self):
        done, rec = self.run_gate(["--allow", "spinner", "--require-quiet"], ["sh", "-c", "sleep 0.3; exit 3"],
                                  ps_text="90.0 /bin/spinner\n")
        self.assertEqual(done.returncode, 3)
        self.assertTrue(rec["disturbed"])

    def test_no_quiet_window_exits_75_and_still_writes_the_record(self):
        env = dict(os.environ, F16_QUIET_GATE_PS_FILE=str(self.ps))
        tag = self.dir / "deep" / "er" / "none.json"
        done = subprocess.run([sys.executable, "-I", str(TOOL), "--tag", str(tag), "--max-load", "0", "--settle", "0",
                               "--timeout", "0.3", "--interval", "0.05", "--", "true"],
                              capture_output=True, text=True, timeout=60, env=env)
        self.assertEqual(done.returncode, 75)
        rec = json.loads(tag.read_text())
        self.assertFalse(rec["ran"])
        self.assertEqual(rec["reason"], "no quiet window")

    def test_missing_command_is_usage(self):
        env = dict(os.environ, F16_QUIET_GATE_PS_FILE=str(self.ps))
        done = subprocess.run([sys.executable, "-I", str(TOOL), "--tag", str(self.dir / "x.json")],
                              capture_output=True, text=True, timeout=60, env=env)
        self.assertEqual(done.returncode, 2)


if __name__ == "__main__":
    unittest.main()
