#!/usr/bin/env python3
"""F16 ticket 37 / brief 37b: tests of tools/f16_decal_mask_check.py (stdlib only).  A `fake-renderer` shell script records its argv,
prints the canned log of the case, copies the canned report to the path after `--report` and exits with the case's code; the backend's
`main` runs in process.  No GPU process, no lock, no wrapper through zsh."""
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
import f16_check  # noqa: E402
import f16_decal_mask_check as backend  # noqa: E402

BASE = ("--scene procedural --bench 2 --material-scenario decal-mask-64 --render-path visibility --geometry-path mesh --rt off "
        "--shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --resolution 1280x720 --warmup 32 "
        "--frames 32 --fixed-timestep --no-ui --no-vsync --offscreen --pipeline-sync --debug-decals 1")

# The rig lines typed from the brief's table (option already present: values replaced in place; new option: appended).
RIG_LINES = {
    "mask-64": BASE,
    "mask-64-1080": BASE.replace("--resolution 1280x720", "--resolution 1920x1080"),
    "near": BASE.replace("decal-mask-64", "decal-mask-near"),
    "behind": BASE.replace("decal-mask-64", "decal-mask-behind"),
    "appear": BASE.replace("decal-mask-64", "decal-mask-appear").replace("--warmup 32 --frames 32", "--warmup 64 --frames 64"),
    "appear-nosync": (BASE.replace("decal-mask-64", "decal-mask-appear").replace("--warmup 32 --frames 32", "--warmup 64 --frames 536")
                      .replace(" --pipeline-sync", "") + " --no-pipeline-archive"),
    "apple9": BASE + " --force-family apple9",
    "async": BASE + " --debug-async-compute",
    "transients": BASE + " --debug-graph-transients",
    "temporal": BASE + " --post --upscaler temporal",
    "resize": BASE + " --resize-every 20",
    "scale": BASE + " --post --upscaler native --render-scale 0.75",
}
CONTROL_TOKENS = " --debug-decals-corrupt mask"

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

PIPELINES = ("PIPELINES requests 120 | archive hits 118, misses 2, unavailable 0 (miss rate 1.7%) | compiler calls 2 (3.0 ms, max 2.0 ms) | "
             "render-thread compiles 2 (3.0 ms) | fallbacks 0 (draws 0) | failures 0 | reloads 0 (failed 0) | compile retries 0\n")
PIPELINES_DRAWS_2 = PIPELINES.replace("fallbacks 0 (draws 0)", "fallbacks 3 (draws 2)")
PIPELINES_DRAWS_3 = PIPELINES.replace("fallbacks 0 (draws 0)", "fallbacks 3 (draws 3)")

TOTAL = {"appear": 128, "appear-nosync": 600}  # appear-nosync: warmup 64 + 536 frames (the decal site pipelines compile cold, ticket 38b1)


def pass_line(frame, band=0):
    return f"DECALS check frame {frame} | PASS missing 0 outside-band 0 band {band} counter 36 nonzero 36\n"


def fail_line(frame, outside_band=5, missing=0):
    return f"DECALS check frame {frame} | FAIL missing {missing} outside-band {outside_band} band 0 counter 36 nonzero 35\n"


def absent_line(frame):
    return f"DECALS check frame {frame} | absent\n"


def lines(total, absent_until=0, fail=(), skip=(), duplicate=()):
    """Check lines for the frames 0 .. total - 1 (the first `absent_until` are absent)."""
    text = ""
    for frame in range(total):
        if frame in skip:
            continue
        if frame < absent_until:
            text += absent_line(frame)
        elif frame in fail:
            text += fail_line(frame)
        else:
            text += pass_line(frame)
        if frame in duplicate:
            text += pass_line(frame)
    return text


def log_of(decals, exit_code, pipelines=PIPELINES, extra=""):
    return extra + decals + pipelines + f"EXIT {exit_code}\n"


def default_report(rig, checks, **override):
    report = {
        "gpu_allocations": 0,
        "decals": {"present": True, "effective": True, "count_last": 1 if rig in ("near", "behind", "appear", "appear-nosync") else 64,
                   "tiles_touched_last": {"near": 3600, "behind": 0}.get(rig, 1200), "dropped_last": 0, "rejected_last": 0,
                   "deferred_frames_total": 2 if rig == "appear-nosync" else 0, "checks": checks, "check_failures": 0},
        "passes": [{"name": "Scene transforms", "passes": []}, {"name": "Decal tile mask", "passes": []}],
    }
    if rig == "apple9":
        report["hardware"] = {"effective_capabilities": "apple9"}
    for key, value in override.items():
        if key in report["decals"]:
            report["decals"][key] = value
        else:
            report[key] = value
    return report


def good_case(rig):
    """(log, report) of a passing gate run of the rig."""
    total = TOTAL.get(rig, 64)
    absent_until = {"appear": 60, "appear-nosync": 62}.get(rig, 0)
    return log_of(lines(total, absent_until), 0), default_report(rig, total - absent_until)


class DecalMaskCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-decal-mask-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.renderer = self.tmp / "fake-renderer"
        self.renderer.write_text(FAKE_RENDERER)
        os.chmod(self.renderer, 0o755)
        self.outdir = self.tmp / "out"

    def run_case(self, rig, log, exit_code, report=None, control=None, patched_run=None, stderr_out=None):
        (self.tmp / "log.txt").write_text(log)
        (self.tmp / "exit.txt").write_text(str(exit_code))
        report_file = self.tmp / "report.json"
        if report is None:
            if report_file.exists():
                report_file.unlink()
        elif isinstance(report, str):
            report_file.write_text(report)
        else:
            report_file.write_text(json.dumps(report))
        argv = [str(self.renderer), str(self.outdir), rig] + (["--control", control] if control else [])
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            if patched_run is None:
                code = backend.main(argv)
            else:
                with mock.patch.object(backend.subprocess, "run", patched_run):
                    code = backend.main(argv)
        self.stdout = out.getvalue()
        self.stderr = err.getvalue()
        return code

    def run_good(self, rig, **override):
        log, report = good_case(rig)
        if override:
            override = dict(override)
            checks = override.pop("checks", report["decals"]["checks"])
            report = default_report(rig, checks, **override)
        return self.run_case(rig, log, 0, report)

    def summary(self):
        return json.loads((self.outdir / "summary.json").read_text())

    def assert_verdict(self, code, expected):
        self.assertEqual(code, expected, self.stdout + self.stderr)
        self.assertEqual(self.summary()["exit"], expected)

    def recorded_argv(self):
        return (self.tmp / "argv.txt").read_text().splitlines()

    def fresh(self):
        shutil.rmtree(self.outdir, ignore_errors=True)

    # --- the command -------------------------------------------------------------------------------------------------------

    def test_command_for_every_rig_and_the_control(self):
        for rig, line in RIG_LINES.items():
            with self.subTest(rig=rig):
                expected = [str(self.renderer)] + line.split() + ["--report", str(self.outdir / "report.json")]
                self.assertEqual(backend.build_command(self.renderer, self.outdir, rig, None), expected)
        expected = [str(self.renderer)] + (RIG_LINES["mask-64"] + CONTROL_TOKENS).split() + ["--report", str(self.outdir / "report.json")]
        self.assertEqual(backend.build_command(self.renderer, self.outdir, "mask-64", "mask"), expected)

    def test_the_rig_table_is_the_twelve_rigs(self):
        self.assertEqual(set(backend.RIGS), set(RIG_LINES))

    # --- verdicts: every rig passes ----------------------------------------------------------------------------------------

    def test_every_rig_passes_and_the_recorded_argv(self):
        for rig in RIG_LINES:
            with self.subTest(rig=rig):
                self.fresh()
                self.assert_verdict(self.run_good(rig), 0)
                expected = RIG_LINES[rig].split() + ["--report", str(self.outdir / "report.json")]
                self.assertEqual(self.recorded_argv(), expected)
                summary = self.summary()
                self.assertEqual(summary["rig"], rig)
                self.assertIsNone(summary["control"])
                self.assertEqual(summary["returncode"], 0)
                self.assertEqual(summary["reason"], "")
                self.assertEqual(summary["fail_frames"], [])
                self.assertEqual(summary["fallback_draws"], 0)
                self.assertTrue(summary["decal_pass_in_report"])
                self.assertEqual(summary["gpu_allocations"], 0)
                self.assertIsInstance(summary["decals"], dict)
                self.assertEqual(summary["pass_frames"], TOTAL.get(rig, 64) - {"appear": 60, "appear-nosync": 62}.get(rig, 0))

    def test_summary_fields_of_a_pass(self):
        log = lines(63) + pass_line(63, band=3)
        self.assert_verdict(self.run_case("mask-64", log_of(log, 0), 0, default_report("mask-64", 64)), 0)
        summary = self.summary()
        for key in ("rig", "control", "exit", "returncode", "command", "pass_frames", "fail_frames", "absent_frames", "max_missing",
                    "max_outside_band", "band_total", "band_max", "decals", "gpu_allocations", "fallback_draws",
                    "decal_pass_in_report", "reason"):
            self.assertIn(key, summary)
        self.assertEqual((summary["band_total"], summary["band_max"]), (3, 3))
        self.assertEqual((summary["max_missing"], summary["max_outside_band"]), (0, 0))

    # --- verdicts: gate failed ---------------------------------------------------------------------------------------------

    def test_one_fail_line_is_gate_failed(self):
        log = log_of(lines(64, fail=(10,)), 1)
        self.assert_verdict(self.run_case("mask-64", log, 1, default_report("mask-64", 63)), 1)
        summary = self.summary()
        self.assertEqual(summary["fail_frames"], [10])
        self.assertEqual(summary["max_outside_band"], 5)

    def test_absent_line_on_mask_64_is_gate_failed(self):
        log = log_of(lines(64, absent_until=1), 0)
        self.assert_verdict(self.run_case("mask-64", log, 0, default_report("mask-64", 63)), 1)
        self.assertEqual(self.summary()["absent_frames"], [0])

    def test_missing_frame_is_gate_failed(self):
        log = log_of(lines(64, skip=(30,)), 0)
        self.assert_verdict(self.run_case("mask-64", log, 0, default_report("mask-64", 63)), 1)

    def test_duplicated_frame_is_gate_failed(self):
        log = log_of(lines(64, duplicate=(30,)), 0)
        self.assert_verdict(self.run_case("mask-64", log, 0, default_report("mask-64", 65)), 1)

    def test_near_with_3599_tiles_is_gate_failed(self):
        self.assert_verdict(self.run_good("near", tiles_touched_last=3599), 1)

    def test_behind_with_one_tile_is_gate_failed(self):
        self.assert_verdict(self.run_good("behind", tiles_touched_last=1), 1)

    def test_mask_64_without_tiles_is_gate_failed(self):
        self.assert_verdict(self.run_good("mask-64", tiles_touched_last=0), 1)

    def test_count_63_is_gate_failed(self):
        self.assert_verdict(self.run_good("mask-64", count_last=63), 1)

    def test_dropped_and_rejected_are_gate_failed(self):
        self.assert_verdict(self.run_good("mask-64", dropped_last=1), 1)
        self.fresh()
        self.assert_verdict(self.run_good("mask-64", rejected_last=1), 1)

    def test_decals_not_effective_is_gate_failed(self):
        self.assert_verdict(self.run_good("mask-64", effective=False), 1)

    def test_checks_must_equal_the_pass_lines(self):
        self.assert_verdict(self.run_good("mask-64", checks=63), 1)

    def test_check_failures_in_the_report_are_gate_failed(self):
        self.assert_verdict(self.run_good("mask-64", check_failures=1), 1)

    def test_report_without_a_decals_object_is_gate_failed(self):
        report = default_report("mask-64", 64)
        del report["decals"]
        log, _ = good_case("mask-64")
        self.assert_verdict(self.run_case("mask-64", log, 0, report), 1)

    def test_gpu_allocations(self):
        self.assert_verdict(self.run_good("mask-64", gpu_allocations=1), 1)
        self.fresh()
        self.assert_verdict(self.run_good("async", gpu_allocations=1), 0)
        for rig in ("mask-64-1080", "near", "behind", "apple9", "scale", "appear", "appear-nosync"):
            with self.subTest(rig=rig):
                self.fresh()
                self.assert_verdict(self.run_good(rig, gpu_allocations=1), 1)
        for rig in ("transients", "temporal", "resize"):
            with self.subTest(rig=rig):
                self.fresh()
                self.assert_verdict(self.run_good(rig, gpu_allocations=2), 0)
                self.assertEqual(self.summary()["gpu_allocations"], 2)

    def test_deferred_frames_on_mask_64_is_gate_failed(self):
        self.assert_verdict(self.run_good("mask-64", deferred_frames_total=1), 1)

    def test_decal_pass_must_be_in_the_report(self):
        report = default_report("mask-64", 64, passes=[{"name": "Scene transforms", "passes": []}])
        log, _ = good_case("mask-64")
        self.assert_verdict(self.run_case("mask-64", log, 0, report), 1)
        self.assertFalse(self.summary()["decal_pass_in_report"])

    def test_decal_pass_inside_a_fused_unit_counts(self):
        report = default_report("mask-64", 64, passes=[{"name": "Compute group", "passes": ["Scene transforms", "Decal tile mask"]}])
        log, _ = good_case("mask-64")
        self.assert_verdict(self.run_case("mask-64", log, 0, report), 0)
        self.assertTrue(self.summary()["decal_pass_in_report"])

    # --- appear ------------------------------------------------------------------------------------------------------------

    def test_appear_absent_0_to_59_then_pass(self):
        self.assert_verdict(self.run_good("appear"), 0)
        self.assertEqual(self.summary()["absent_frames"], list(range(60)))

    def test_appear_pass_at_59_is_gate_failed(self):
        log = log_of(lines(128, absent_until=59), 0)
        self.assert_verdict(self.run_case("appear", log, 0, default_report("appear", 69)), 1)

    def test_appear_absent_at_60_is_gate_failed(self):
        log = log_of(lines(128, absent_until=61), 0)
        self.assert_verdict(self.run_case("appear", log, 0, default_report("appear", 67)), 1)

    def test_appear_needs_128_frames(self):
        log = log_of(lines(64, absent_until=60), 0)
        self.assert_verdict(self.run_case("appear", log, 0, default_report("appear", 4)), 1)

    def test_nosync_absent_prefix_and_deferred(self):
        self.assert_verdict(self.run_good("appear-nosync"), 0)
        self.assertEqual(self.summary()["absent_frames"], list(range(62)))

    def test_nosync_without_deferred_frames_is_gate_failed(self):
        self.assert_verdict(self.run_good("appear-nosync", deferred_frames_total=0), 1)

    def test_nosync_prefix_shorter_than_60_is_gate_failed(self):
        log = log_of(lines(600, absent_until=59), 0)
        self.assert_verdict(self.run_case("appear-nosync", log, 0, default_report("appear-nosync", 541)), 1)

    def test_nosync_400_absent_frames_then_pass_lines_to_599_is_met(self):
        log = log_of(lines(600, absent_until=400), 0)
        self.assert_verdict(self.run_case("appear-nosync", log, 0, default_report("appear-nosync", 200)), 0)
        self.assertEqual(self.summary()["absent_frames"], list(range(400)))

    def test_nosync_pass_absent_pass_is_gate_failed(self):
        text = lines(600, absent_until=62).replace(pass_line(100), absent_line(100))
        self.assert_verdict(self.run_case("appear-nosync", log_of(text, 0), 0, default_report("appear-nosync", 65)), 1)

    def test_nosync_absent_on_the_last_frame_is_gate_failed(self):
        text = lines(599, absent_until=62) + absent_line(599)
        self.assert_verdict(self.run_case("appear-nosync", log_of(text, 0), 0, default_report("appear-nosync", 65)), 1)

    def test_nosync_tolerates_fallback_draws(self):
        log, report = good_case("appear-nosync")
        log = log.replace(PIPELINES, PIPELINES_DRAWS_3)
        self.assert_verdict(self.run_case("appear-nosync", log, 0, report), 0)
        self.assertEqual(self.summary()["fallback_draws"], 3)

    def test_nosync_command_has_no_pipeline_sync(self):
        self.run_good("appear-nosync")
        argv = self.recorded_argv()
        self.assertNotIn("--pipeline-sync", argv)
        self.assertIn("--no-pipeline-archive", argv)

    # --- the control -------------------------------------------------------------------------------------------------------

    def test_control_with_every_line_fail_is_gate_failed(self):
        log = log_of(lines(64, fail=range(64)), 1)
        self.assert_verdict(self.run_case("mask-64", log, 1, default_report("mask-64", 0), control="mask"), 1)
        self.assertEqual(self.summary()["control"], "mask")
        self.assertIn("--debug-decals-corrupt", self.recorded_argv())

    def test_control_with_outside_band_0_is_gate_met(self):
        text = "".join(fail_line(f, outside_band=0, missing=2) for f in range(64))
        self.assert_verdict(self.run_case("mask-64", log_of(text, 1), 1, default_report("mask-64", 0), control="mask"), 0)

    def test_control_with_one_pass_line_is_gate_met(self):
        text = lines(64, fail=range(1, 64))
        self.assert_verdict(self.run_case("mask-64", log_of(text, 1), 1, default_report("mask-64", 1), control="mask"), 0)

    def test_control_with_all_pass_is_gate_met(self):
        log, report = good_case("mask-64")
        self.assert_verdict(self.run_case("mask-64", log, 0, report, control="mask"), 0)

    def test_control_without_check_lines_is_gate_met(self):
        self.assert_verdict(self.run_case("mask-64", log_of("", 0), 0, default_report("mask-64", 0), control="mask"), 0)

    def test_control_exit_1_without_check_lines_is_invalid(self):
        self.assert_verdict(self.run_case("mask-64", log_of("", 1), 1, default_report("mask-64", 0), control="mask"), 3)

    # --- invalid runs ------------------------------------------------------------------------------------------------------

    def test_signal_is_invalid(self):
        real = subprocess.run

        def killed(*args, **kwargs):
            done = real(*args, **kwargs)  # the fake renderer really runs; only its status is replaced by a signal
            return subprocess.CompletedProcess(done.args, -6)
        log, report = good_case("mask-64")
        code = self.run_case("mask-64", log, 0, report, patched_run=killed)
        self.assert_verdict(code, 3)
        self.assertEqual(self.summary()["returncode"], -6)

    def test_return_code_above_1_is_invalid(self):
        log, report = good_case("mask-64")
        self.assert_verdict(self.run_case("mask-64", log.replace("EXIT 0", "EXIT 2"), 2, report), 3)

    def test_timeout_is_invalid(self):
        def hung(*args, **kwargs):
            raise subprocess.TimeoutExpired(args[0], 240)
        self.assert_verdict(self.run_case("mask-64", "", 0, default_report("mask-64", 64), patched_run=hung), 3)
        self.assertIsNone(self.summary()["returncode"])

    def test_exit_line_disagreeing_with_the_return_code_is_invalid(self):
        log, report = good_case("mask-64")
        self.assert_verdict(self.run_case("mask-64", log.replace("EXIT 0", "EXIT 1"), 0, report), 3)

    def test_missing_exit_line_is_invalid(self):
        log, report = good_case("mask-64")
        self.assert_verdict(self.run_case("mask-64", log.replace("EXIT 0\n", ""), 0, report), 3)

    def test_no_report_is_invalid(self):
        log, _ = good_case("mask-64")
        self.assert_verdict(self.run_case("mask-64", log, 0, None), 3)
        self.assertIsNone(self.summary()["decals"])

    def test_report_that_is_not_json_is_invalid(self):
        log, _ = good_case("mask-64")
        self.assert_verdict(self.run_case("mask-64", log, 0, "this is not json {"), 3)

    def test_fallback_draws_are_invalid(self):
        log, report = good_case("mask-64")
        self.assert_verdict(self.run_case("mask-64", log.replace(PIPELINES, PIPELINES_DRAWS_2), 0, report), 3)

    def test_missing_pipelines_line_is_invalid(self):
        log, report = good_case("mask-64")
        self.assert_verdict(self.run_case("mask-64", log.replace(PIPELINES, ""), 0, report), 3)

    def test_apple9_needs_the_effective_capability(self):
        log, _ = good_case("apple9")
        report = default_report("apple9", 64)
        report["hardware"]["effective_capabilities"] = "apple10"
        self.assert_verdict(self.run_case("apple9", log, 0, report), 3)
        self.fresh()
        self.assert_verdict(self.run_good("apple9"), 0)

    def test_exit_1_without_a_fail_line_is_invalid(self):
        log, report = good_case("mask-64")
        self.assert_verdict(self.run_case("mask-64", log.replace("EXIT 0", "EXIT 1"), 1, report), 3)

    def test_exit_0_with_a_fail_line_is_invalid(self):
        log = log_of(lines(64, fail=(5,)), 0)
        self.assert_verdict(self.run_case("mask-64", log, 0, default_report("mask-64", 63)), 3)

    def test_crash_of_the_renderer_start_is_invalid(self):
        def broken(*args, **kwargs):
            raise PermissionError(13, "Permission denied")
        for control in (None, "mask"):
            with self.subTest(control=control):
                self.fresh()
                code = self.run_case("mask-64", "", 0, default_report("mask-64", 64), control=control, patched_run=broken)
                self.assert_verdict(code, 3)
                summary = self.summary()
                self.assertIn("PermissionError", summary["reason"])
                self.assertIsNone(summary["returncode"])
                self.assertEqual(summary["control"], control)
                self.assertEqual(len(self.stderr.strip().splitlines()), 1, self.stderr)
                self.assertNotIn("Traceback", self.stderr)

    def test_oserror_is_invalid(self):
        def broken(*args, **kwargs):
            raise OSError(8, "Exec format error")
        self.assert_verdict(self.run_case("mask-64", "", 0, default_report("mask-64", 64), patched_run=broken), 3)
        self.assertIn("OSError", self.summary()["reason"])
        self.assertEqual(len(self.stderr.strip().splitlines()), 1, self.stderr)
        self.assertNotIn("Traceback", self.stderr)

    def test_exception_after_the_run_is_invalid(self):
        log, report = good_case("mask-64")
        with mock.patch.object(backend, "judge", side_effect=RuntimeError("boom")):
            self.assert_verdict(self.run_case("mask-64", log, 0, report), 3)
        self.assertIn("RuntimeError: boom", self.summary()["reason"])
        self.assertEqual(len(self.stderr.strip().splitlines()), 1, self.stderr)

    # --- usage -------------------------------------------------------------------------------------------------------------

    def test_usage_errors_exit_2_without_a_run(self):
        self.assertEqual(self.run_case("nonsense", "", 0, None), 2)
        self.assertEqual(self.run_case("near", "", 0, None, control="mask"), 2)
        self.assertEqual(self.run_case("mask-64", "", 0, None, control="other"), 2)
        self.assertFalse((self.tmp / "argv.txt").exists())
        self.assertFalse((self.outdir / "summary.json").exists())

    # --- the wrapper and the registry --------------------------------------------------------------------------------------

    def test_wrapper_text(self):
        text = (REPO / "tools" / "f16_decal_mask_check.sh").read_text()
        self.assertTrue(text.startswith("#!/bin/zsh"))
        self.assertIn('exec python3 -I "${0:A:h}/f16_decal_mask_check.py" "$@"', text)

    def test_registry_lists_the_twelve_keys(self):
        registry = f16_check.load_registry()
        expected = {"decal-mask-64": "mask-64", "decal-mask-64-1080": "mask-64-1080", "decal-mask-near": "near",
                    "decal-mask-behind": "behind", "decal-mask-appear": "appear", "decal-mask-appear-nosync": "appear-nosync",
                    "decal-mask-64-apple9": "apple9", "decal-mask-64-async": "async", "decal-mask-64-transients": "transients",
                    "decal-mask-64-temporal": "temporal", "decal-mask-64-resize": "resize", "decal-mask-64-scale": "scale"}
        owned = {name: spec for name, spec in registry.keys.items() if spec["owner"] == "37b"}
        self.assertEqual(set(owned), set(expected))
        for name, spec in owned.items():
            with self.subTest(key=name):
                self.assertEqual(spec["module"], "37b")
                self.assertEqual(spec["kind"], "script")
                self.assertEqual(spec["script"], "tools/f16_decal_mask_check.sh")
                self.assertEqual(spec["rig"], expected[name])
                self.assertIn(spec["rig"], backend.RIGS)
                self.assertEqual(spec["controls"], ["mask"] if name == "decal-mask-64" else [])
                self.assertIsNone(spec["gate"])
                self.assertIsNone(spec["threshold"])
                self.assertIsNone(spec["scene"])
                self.assertTrue(spec["gated"])
                self.assertFalse([v for v in spec.values() if isinstance(v, (int, float)) and not isinstance(v, bool)])
        self.assertTrue(set(expected) <= registry.activated)
        self.assertIn("37b", registry.modules)


if __name__ == "__main__":
    unittest.main()
