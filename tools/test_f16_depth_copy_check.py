#!/usr/bin/env python3
"""F16 ticket 23b: tests of tools/f16_depth_copy_check.py (stdlib only).  A `fake-renderer` shell script records its argv, prints the
canned log of the case, copies the canned report to the path after `--report` and exits with the case's code; the backend's `main` runs
in process.  No GPU process, no lock, no wrapper through zsh."""
import contextlib
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f16_depth_copy_check as backend  # noqa: E402

FIXTURE = ("--scene SPONZA --bench 4 --render-path visibility --geometry-path mesh --rt off --shadows off --lighting legacy --gi off "
           "--reflections off --ao off --lighting-denoise off --post --upscaler native --resolution 1280x720 --frames 8 --warmup 0 "
           "--fixed-timestep --no-ui --no-vsync --offscreen --pipeline-sync --debug-opaque-depth 4")

# The rig lines typed from the ticket (option already present: values replaced in place; new option: appended), before the report.
RIG_LINES = {
    "meshlet": FIXTURE,
    "overflow": FIXTURE + " --debug-meshlets 1 --debug-meshlets-corrupt count",
    "rt": FIXTURE.replace("--rt off --shadows off --lighting legacy", "--rt on --shadows rt --lighting restir"),
    "temporal": FIXTURE.replace("--upscaler native", "--upscaler temporal"),
    "f14": FIXTURE + " --atmosphere on --fog on --clouds on",
    "async": FIXTURE + " --debug-async-compute",
    "transients": FIXTURE + " --debug-graph-transients",
    "apple9": FIXTURE + " --force-family apple9",
}
CONTROL_TOKENS = " --debug-opaque-depth-corrupt meshlet-depth"

FAKE_RENDERER = """#!/bin/sh
here="$(dirname "$0")"
printf '%s\\n' "$@" > "$here/argv.txt"
cat "$here/log.txt"
previous=""
for argument in "$@"; do
    if [ "$previous" = "--report" ] && [ -f "$here/report.json" ]; then
        cp "$here/report.json" "$argument"
    fi
    previous="$argument"
done
exit "$(cat "$here/exit.txt")"
"""

PASS_LINES = ("DEPTHCOPY frame 3 | texels 1280 x 720 | mismatches 0 | PASS\n"
              "DEPTHCOPY frame 7 | texels 1280 x 720 | mismatches 0 | PASS\n")
FAIL_LINES = ("DEPTHCOPY frame 3 | texels 1280 x 720 | mismatches 91 | FAIL\n"
              "DEPTHCOPY frame 7 | texels 1280 x 720 | mismatches 91 | FAIL\n")
PIPELINES = "PIPELINES requests 120 | hits 118 | fallbacks 0 (draws 0) | compiled 2\n"


def log_of(depthcopy, exit_code, pipelines=PIPELINES, extra=""):
    return extra + depthcopy + pipelines + f"EXIT {exit_code}\n"


def report_of(bytes_=3686400, deferred=0, capabilities=None, overflow_frames=None):
    report = {"transparency": {"opaque_depth_bytes": bytes_, "opaque_depth_deferred_frames_total": deferred}}
    if capabilities is not None:
        report["hardware"] = {"effective_capabilities": capabilities}
    if overflow_frames is not None:
        report["meshlets"] = {"overflow_frames": overflow_frames}
    return report


class DepthCopyCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-depth-copy-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.renderer = self.tmp / "fake-renderer"
        self.renderer.write_text(FAKE_RENDERER)
        os.chmod(self.renderer, 0o755)
        self.sponza = self.tmp / "Sponza.gltf"
        self.sponza.write_text("")
        env = mock.patch.dict(os.environ, {"F16_SPONZA": str(self.sponza)})
        env.start()
        self.addCleanup(env.stop)
        self.outdir = self.tmp / "out"

    def run_case(self, rig, log, exit_code, report=None, control=None, patched_run=None):
        (self.tmp / "log.txt").write_text(log)
        (self.tmp / "exit.txt").write_text(str(exit_code))
        report_file = self.tmp / "report.json"
        if report is not None:
            report_file.write_text(json.dumps(report))
        elif report_file.exists():
            report_file.unlink()
        argv = [str(self.renderer), str(self.outdir), rig] + (["--control", control] if control else [])
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            if patched_run is None:
                code = backend.main(argv)
            else:
                with mock.patch.object(backend.subprocess, "run", patched_run):
                    code = backend.main(argv)
        self.stdout = out.getvalue()
        return code

    def summary(self):
        return json.loads((self.outdir / "summary.json").read_text())

    def assert_verdict(self, code, expected):
        self.assertEqual(code, expected, self.stdout)
        self.assertEqual(self.summary()["exit"], expected)

    def recorded_argv(self):
        return (self.tmp / "argv.txt").read_text().splitlines()

    # --- the command -------------------------------------------------------------------------------------------------------

    def test_command_for_every_rig_and_the_control(self):
        for rig, line in RIG_LINES.items():
            with self.subTest(rig=rig):
                expected = [str(self.renderer)] + line.replace("SPONZA", str(self.sponza)).split() + ["--report", str(self.outdir / "report.json")]
                self.assertEqual(backend.build_command(self.renderer, self.outdir, rig, None, self.sponza), expected)
        expected = ([str(self.renderer)] + (RIG_LINES["overflow"] + CONTROL_TOKENS).replace("SPONZA", str(self.sponza)).split() +
                    ["--report", str(self.outdir / "report.json")])
        self.assertEqual(backend.build_command(self.renderer, self.outdir, "overflow", "meshlet-depth", self.sponza), expected)

    # --- verdicts ----------------------------------------------------------------------------------------------------------

    def test_pass_exit_0_and_the_recorded_argv(self):
        code = self.run_case("meshlet", log_of(PASS_LINES, 0), 0, report_of())
        self.assert_verdict(code, 0)
        expected = RIG_LINES["meshlet"].replace("SPONZA", str(self.sponza)).split() + ["--report", str(self.outdir / "report.json")]
        self.assertEqual(self.recorded_argv(), expected)
        summary = self.summary()
        self.assertEqual(summary["check_frames"], [3, 7])
        self.assertEqual(summary["absent_frames"], [])
        self.assertEqual(summary["mismatches"], [0, 0])
        self.assertEqual(summary["opaque_depth_bytes"], 3686400)
        self.assertEqual(summary["opaque_depth_deferred_frames_total"], 0)
        self.assertEqual(summary["reason"], "")
        self.assertIsNone(summary["control"])
        self.assertEqual(summary["returncode"], 0)

    def test_every_rig_passes(self):
        for rig in ("rt", "temporal", "f14", "async", "transients"):
            with self.subTest(rig=rig):
                shutil.rmtree(self.outdir, ignore_errors=True)
                self.assert_verdict(self.run_case(rig, log_of(PASS_LINES, 0), 0, report_of()), 0)

    def test_fail_line_is_gate_failed(self):
        code = self.run_case("meshlet", log_of(FAIL_LINES, 1), 1, report_of())
        self.assert_verdict(code, 1)
        self.assertEqual(self.summary()["mismatches"], [91, 91])

    def test_absent_line_is_gate_failed(self):
        lines = "DEPTHCOPY frame 3 | absent\nDEPTHCOPY frame 7 | texels 1280 x 720 | mismatches 0 | PASS\n"
        code = self.run_case("meshlet", log_of(lines, 0), 0, report_of())
        self.assert_verdict(code, 1)
        self.assertEqual(self.summary()["absent_frames"], [3])

    def test_missing_frame_7_is_gate_failed(self):
        code = self.run_case("meshlet", log_of("DEPTHCOPY frame 3 | texels 1280 x 720 | mismatches 0 | PASS\n", 0), 0, report_of())
        self.assert_verdict(code, 1)

    def test_wrong_texel_count_is_gate_failed(self):
        lines = PASS_LINES.replace("1280 x 720", "640 x 360")
        self.assert_verdict(self.run_case("meshlet", log_of(lines, 0), 0, report_of()), 1)

    def test_wrong_bytes_is_gate_failed(self):
        self.assert_verdict(self.run_case("meshlet", log_of(PASS_LINES, 0), 0, report_of(bytes_=1843200)), 1)

    def test_deferred_frames_is_gate_failed(self):
        self.assert_verdict(self.run_case("meshlet", log_of(PASS_LINES, 0), 0, report_of(deferred=2)), 1)

    def test_other_check_frames_are_gate_failed(self):
        lines = PASS_LINES.replace("frame 7", "frame 6")
        self.assert_verdict(self.run_case("meshlet", log_of(lines, 0), 0, report_of()), 1)

    # --- invalid runs ------------------------------------------------------------------------------------------------------

    def test_signal_is_invalid(self):
        real = subprocess.run

        def killed(*args, **kwargs):
            done = real(*args, **kwargs)  # the fake renderer really runs; only its status is replaced by a signal
            return subprocess.CompletedProcess(done.args, -6)
        code = self.run_case("meshlet", log_of(PASS_LINES, 0), 0, report_of(), patched_run=killed)
        self.assert_verdict(code, 3)
        self.assertEqual(self.summary()["returncode"], -6)

    def test_timeout_is_invalid(self):
        def hung(*args, **kwargs):
            raise subprocess.TimeoutExpired(args[0], 240)
        code = self.run_case("meshlet", "", 0, report_of(), patched_run=hung)
        self.assert_verdict(code, 3)
        self.assertIsNone(self.summary()["returncode"])

    def test_crash_of_the_renderer_start_is_invalid(self):
        def broken(*args, **kwargs):
            raise PermissionError(13, "Permission denied")
        for rig, control in (("meshlet", None), ("overflow", None), ("overflow", "meshlet-depth")):
            with self.subTest(rig=rig, control=control):
                shutil.rmtree(self.outdir, ignore_errors=True)
                code = self.run_case(rig, "", 0, report_of(), control=control, patched_run=broken)
                self.assert_verdict(code, 3)
                summary = self.summary()
                self.assertIn("PermissionError", summary["reason"])
                self.assertIsNone(summary["returncode"])
                self.assertEqual(summary["control"], control)

    def test_oserror_is_invalid(self):
        def broken(*args, **kwargs):
            raise OSError(8, "Exec format error")
        self.assert_verdict(self.run_case("meshlet", "", 0, report_of(), patched_run=broken), 3)
        self.assertIn("OSError", self.summary()["reason"])

    def test_exception_after_the_run_is_invalid(self):
        with mock.patch.object(backend, "judge", side_effect=RuntimeError("boom")):
            self.assert_verdict(self.run_case("meshlet", log_of(PASS_LINES, 0), 0, report_of()), 3)
        self.assertIn("RuntimeError: boom", self.summary()["reason"])

    def test_exit_line_disagreeing_with_the_return_code_is_invalid(self):
        self.assert_verdict(self.run_case("meshlet", log_of(PASS_LINES, 1), 0, report_of()), 3)

    def test_missing_exit_line_is_invalid(self):
        self.assert_verdict(self.run_case("meshlet", PASS_LINES + PIPELINES, 0, report_of()), 3)

    def test_no_report_is_invalid(self):
        code = self.run_case("meshlet", log_of(PASS_LINES, 0), 0, None)
        self.assert_verdict(code, 3)
        self.assertIsNone(self.summary()["opaque_depth_bytes"])
        self.assertIsNone(self.summary()["opaque_depth_deferred_frames_total"])

    def test_fallback_draws_are_invalid(self):
        pipelines = "PIPELINES requests 120 | hits 118 | fallbacks 3 (draws 2) | compiled 2\n"
        self.assert_verdict(self.run_case("meshlet", log_of(PASS_LINES, 0, pipelines), 0, report_of()), 3)

    def test_missing_pipelines_line_is_invalid(self):
        self.assert_verdict(self.run_case("meshlet", log_of(PASS_LINES, 0, ""), 0, report_of()), 3)

    def test_exit_1_without_a_fail_line_is_invalid(self):
        self.assert_verdict(self.run_case("meshlet", log_of(PASS_LINES, 1), 1, report_of()), 3)

    def test_apple9_needs_the_effective_capability(self):
        self.assert_verdict(self.run_case("apple9", log_of(PASS_LINES, 0), 0, report_of(capabilities="apple10")), 3)
        shutil.rmtree(self.outdir)
        self.assert_verdict(self.run_case("apple9", log_of(PASS_LINES, 0), 0, report_of(capabilities="apple9")), 0)

    # --- the forced-overflow rig and its control ---------------------------------------------------------------------------

    def overflow_log(self, depthcopy):
        meshlets = "MESHLETS checks 8 | failures 8 | FAIL\n"
        return depthcopy + meshlets + PIPELINES + "EXIT 1\n"

    def test_overflow_rig_exit_1_by_design_with_pass_lines(self):
        code = self.run_case("overflow", self.overflow_log(PASS_LINES), 1, report_of(overflow_frames=8))
        self.assert_verdict(code, 0)

    def test_overflow_rig_without_forced_overflow_is_invalid(self):
        code = self.run_case("overflow", self.overflow_log(PASS_LINES), 1, report_of(overflow_frames=0))
        self.assert_verdict(code, 3)

    def test_control_with_fail_lines_is_gate_failed(self):
        code = self.run_case("overflow", self.overflow_log(FAIL_LINES), 1, report_of(overflow_frames=8), control="meshlet-depth")
        self.assert_verdict(code, 1)
        self.assertEqual(self.summary()["control"], "meshlet-depth")
        self.assertIn("--debug-opaque-depth-corrupt", self.recorded_argv())

    def test_control_with_pass_lines_is_gate_met(self):
        code = self.run_case("overflow", self.overflow_log(PASS_LINES), 1, report_of(overflow_frames=8), control="meshlet-depth")
        self.assert_verdict(code, 0)

    # --- usage -------------------------------------------------------------------------------------------------------------

    def test_usage_errors_exit_2_without_a_run(self):
        self.assertEqual(self.run_case("meshlet", "", 0, None, control="meshlet-depth"), 2)
        self.assertEqual(self.run_case("nonsense", "", 0, None), 2)
        self.assertEqual(self.run_case("overflow", "", 0, None, control="other"), 2)
        self.assertFalse((self.tmp / "argv.txt").exists())
        self.assertFalse((self.outdir / "summary.json").exists())

    def test_missing_sponza_exits_2(self):
        with mock.patch.dict(os.environ, {"F16_SPONZA": str(self.tmp / "missing.gltf")}):
            self.assertEqual(self.run_case("meshlet", log_of(PASS_LINES, 0), 0, report_of()), 2)
        self.assertFalse((self.tmp / "argv.txt").exists())

    # --- the wrapper and the registry (static) -----------------------------------------------------------------------------

    def test_wrapper_text(self):
        text = (REPO / "tools" / "f16_depth_copy_check.sh").read_text()
        self.assertTrue(text.startswith("#!/bin/zsh"))
        self.assertIn('exec python3 -I "${0:A:h}/f16_depth_copy_check.py" "$@"', text)

    def test_registry_names_the_eight_rigs(self):
        text = (REPO / "tools" / "f16_keys" / "23b.py").read_text()
        for key, rig in (("depth-copy", "meshlet"), ("depth-copy@overflow", "overflow"), ("depth-copy@rt", "rt"),
                         ("depth-copy@temporal", "temporal"), ("depth-copy@f14", "f14"), ("depth-copy@async", "async"),
                         ("depth-copy@transients", "transients"), ("depth-copy@apple9", "apple9")):
            line = next(l for l in text.splitlines() if l.strip().startswith(f'"{key}":'))
            self.assertIn(f'"rig": "{rig}"', line)
            self.assertIn('"script": "tools/f16_depth_copy_check.sh"', line)
            self.assertEqual(('"controls": ["meshlet-depth"]' in line), key == "depth-copy@overflow")


if __name__ == "__main__":
    unittest.main()
