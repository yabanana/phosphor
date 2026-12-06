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


class AttributionTest(unittest.TestCase):
    """24.22.a8: a window that knows when its renderer runs tells a self-inflicted load from an external one; `disturbed` never relaxes."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ps = Path(self.tmp.name) / "ps.txt"
        self.old = os.environ.get("F16_QUIET_GATE_PS_FILE")
        os.environ["F16_QUIET_GATE_PS_FILE"] = str(self.ps)

    def tearDown(self):
        if self.old is None:
            os.environ.pop("F16_QUIET_GATE_PS_FILE", None)
        else:
            os.environ["F16_QUIET_GATE_PS_FILE"] = self.old
        self.tmp.cleanup()

    def sample(self, window, text):
        self.ps.write_text(text)
        window._sample()

    def test_a_load_seen_only_while_the_renderer_runs_is_attributed_to_it(self):
        window = quiet_gate.Window(max_load=1000, interval=3600)
        self.sample(window, "")  # idle, quiet
        window.run_started()
        self.sample(window, "55.0 /System/WindowServer\n")
        window.run_finished()
        record = {"busy_seen": sorted(window.seen), "busy_during_runs": sorted(window.seen_during),
                  "busy_between_runs": sorted(window.seen_between)}
        self.assertEqual(record["busy_during_runs"], ["WindowServer:55"])
        self.assertEqual(record["busy_between_runs"], [])
        text = quiet_gate.attribution(record)
        self.assertIn("WindowServer busy only while a renderer of this window ran", text)
        self.assertIn("--offscreen", text)

    def test_a_load_between_the_runs_is_external_and_the_grace_covers_the_decaying_average(self):
        window = quiet_gate.Window(max_load=1000, interval=3600)
        window.run_started()
        window.run_finished()
        for _ in range(quiet_gate.GRACE_SAMPLES):
            self.sample(window, "60.0 /usr/bin/spinner\n")  # ps still shows the run's decaying average: counted as during
        self.assertEqual(sorted(window.seen_during), ["spinner:60"])
        self.sample(window, "61.0 /usr/bin/spinner\n")  # one sample later it is not the run any more
        self.assertEqual(sorted(window.seen_between), ["spinner:61"])
        record = {"busy_seen": sorted(window.seen), "busy_during_runs": sorted(window.seen_during),
                  "busy_between_runs": sorted(window.seen_between)}
        text = quiet_gate.attribution(record)
        self.assertIn("spinner busy between the runs (external load)", text)
        self.assertNotIn("busy only while", text)

    def test_stop_keeps_disturbed_whoever_caused_the_load(self):
        self.ps.write_text("55.0 /System/WindowServer\n")
        window = quiet_gate.Window(max_load=1000, interval=0.05)
        window.run_started()
        window.start()
        time.sleep(0.2)
        window.run_finished()
        record = window.stop()
        self.assertTrue(record["disturbed"], "the attribution never relaxes a disturbed window")
        self.assertIn("WindowServer:55", record["busy_during_runs"])

    def test_only_the_compositor_is_blamed_on_a_presenting_rig(self):
        record = {"busy_seen": ["python3:61"], "busy_during_runs": ["python3:61"], "busy_between_runs": []}
        text = quiet_gate.attribution(record)
        self.assertIn("python3 busy only while a renderer of this window ran", text)
        self.assertIn("external job that coincided with the runs", text)
        self.assertNotIn("--offscreen", text, "a foreign python3 is not the compositor: no claim about presents")
        record = {"busy_seen": ["WindowServer:55", "python3:61"], "busy_during_runs": ["WindowServer:55", "python3:61"],
                  "busy_between_runs": []}
        text = quiet_gate.attribution(record)
        self.assertIn("WindowServer busy only while a renderer of this window ran (load caused by the measured process", text)
        self.assertIn("python3 busy only while a renderer of this window ran (the renderer's own side effect or an external", text)

    def test_no_busy_process_or_no_fields_means_no_attribution(self):
        self.assertIsNone(quiet_gate.attribution({"busy_seen": [], "busy_during_runs": [], "busy_between_runs": []}))
        self.assertIsNone(quiet_gate.attribution({"busy_seen": ["x:99"]}), "a record of an older tool has no attribution fields")

    def test_the_command_form_writes_the_attribution_fields(self):
        tag = Path(self.tmp.name) / "rec.json"
        self.ps.write_text("90.0 /bin/spinner\n")
        done = subprocess.run([sys.executable, "-I", str(TOOL), "--tag", str(tag), "--max-load", "1000", "--settle", "0",
                               "--interval", "0.05", "--allow", "spinner", "--", "sleep", "0.3"],
                              capture_output=True, text=True, timeout=60, env=dict(os.environ))
        self.assertEqual(done.returncode, 0)
        record = json.loads(tag.read_text())
        self.assertTrue(record["disturbed"])
        self.assertIn("spinner:90", record["busy_during_runs"])
        self.assertIn("busy_between_runs", record)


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
