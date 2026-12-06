#!/usr/bin/env python3
"""Tests of tools/f16_lag_resets.py (F16 closure round, attempt 7, writer TESTS: the device check of the lag switch's reset rule).  No GPU: a fake
renderer writes the report it is told to and prints the EXIT marker.

  python3 -I tools/test_f16_lag_resets.py [Class ...]
"""
import contextlib
import io
import json
import pathlib
import shutil
import stat
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_lag_resets as tool  # noqa: E402

FAKE = """#!/bin/sh
# copies the canned report to --report, records the argv and the validation variables, prints the log the case asks for
here="$(dirname "$0")"
printf '%s\\n' "$@" > "$here/argv.txt"
env | grep '^MTL_' | sort > "$here/env.txt"
report=""
previous=""
for argument in "$@"; do
    if [ "$previous" = "--report" ]; then report="$argument"; fi
    previous="$argument"
done
if [ -f "$here/report.json" ] && [ -n "$report" ]; then cp "$here/report.json" "$report"; fi
cat "$here/log.txt"
code="$(cat "$here/exit.txt")"
echo "EXIT $code"
exit "$code"
"""

RETURNS = "Switching to test bench: Transparency validation\n"
SWITCH_LOG = RETURNS + "Switching to test bench: Other\n" + RETURNS
TOGGLE = [40, 119, 199, 279, 359, 439]  # the first return is held one frame, the others are not (ticket 22)
REGION = [0, 30, 60, 90, 120, 150]
CAP = list(range(0, 600, 8))  # 75 frames: the report lists the first 64 and counts all of them
PASS_LINE = "HOT-RELOAD reloads 1 | probe pixels 921600 | other pixels 0 in 0 colours | PASS\n"
RELOAD_LOG = ("[INFO] Shader reload: recompiling 312 pipelines (generation 2)\n[INFO] Shaders reloaded: generation 2, 312 pipelines swapped\n"
              + PASS_LINE)


def report(resets, allocations=0, count=None, held=None, deferred_frames=0):
    """A report whose count is the list's length unless told (the cap rig lists 64 of 75)."""
    if count is None:
        count = len(resets) if isinstance(resets, (list, dict, str)) else 0
    transparency = {"present": True, "lag_resets": resets, "lag_reset_count": count,
                    "deferred_frames_total": deferred_frames}
    if held is not None:
        transparency["deferred_draws"] = held
    return {"gpu_allocations": allocations, "transparency": transparency}


def toggle_report(resets=TOGGLE, **extra):
    return report(resets, held=extra.pop("held", 1), **extra)


def cap_report(resets=CAP):
    return report(resets[:64], count=len(resets))


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-lag-resets-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.renderer = self.tmp / "fake-renderer"
        self.renderer.write_text(FAKE)
        self.renderer.chmod(self.renderer.stat().st_mode | stat.S_IXUSR)
        (self.tmp / "shaders").mkdir()
        (self.tmp / "shaders" / tool.PROBE_NAME).write_text("probe")
        self.out = self.tmp / "out"

    def run_case(self, rig="switch", rep=None, log=SWITCH_LOG, exit_code=0, control=None):
        (self.tmp / "log.txt").write_text(log)
        (self.tmp / "exit.txt").write_text(str(exit_code))
        if rep is None:
            (self.tmp / "report.json").unlink(missing_ok=True)
        else:
            (self.tmp / "report.json").write_text(rep if isinstance(rep, str) else json.dumps(rep))
        out, err = io.StringIO(), io.StringIO()
        arguments = [str(self.renderer), str(self.out), rig] + (["--control", control] if control else [])
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = tool.main(arguments)
        self.stdout, self.stderr = out.getvalue(), err.getvalue()
        return code

    def summary(self):
        return json.loads((self.out / "summary.json").read_text())


class Expectation(unittest.TestCase):
    def test_the_switch_frames_are_the_returns_to_the_first_bench(self):
        self.assertEqual(tool.expected_switch_frames(), [0, 160])
        self.assertEqual(tool.expected_switch_frames(frames=400), [0, 160, 320])
        self.assertEqual(tool.expected_switch_frames(frames=100, every=20, benches=2), [0, 40, 80])

    def test_the_cap_rig_predicts_more_resets_than_the_list_holds(self):
        frames = tool.expected_switch_frames(tool.CAP_FRAMES, tool.CAP_EVERY)
        self.assertEqual(frames, CAP)
        self.assertGreater(len(frames), tool.LIST_MAX)

    def test_the_region_frames_are_the_scale_changes(self):
        self.assertEqual(tool.expected_region_frames(), REGION)
        self.assertEqual(tool.expected_region_frames(frames=100, every=25), [0, 25, 50, 75])

    def test_the_toggle_frames_are_the_returns_and_the_first_one_is_held(self):
        # flips at the updates 40, 80, 120, ... = frames 39, 79, 119, ...: the odd flips list the pane again, the first one a frame late
        self.assertEqual(tool.expected_toggle_frames(), TOGGLE)
        self.assertEqual([b - a for a, b in zip(TOGGLE, TOGGLE[1:])], [79, 80, 80, 80, 80])
        self.assertEqual(tool.expected_toggle_frames(held=0), [39, 119, 199, 279, 359, 439])
        self.assertEqual(tool.expected_toggle_frames(frames=300), [40, 119, 199, 279])
        self.assertEqual(tool.expected_toggle_frames(frames=40), [], "the flip at update 40 lists the pane at frame 40, past a 40-frame run")


class Command(unittest.TestCase):
    def test_the_switch_command(self):
        c = tool.command("BIN", "OUT", "switch")
        self.assertEqual(c[c.index("--material-scenario") + 1], "oit-quads")
        self.assertEqual(c[c.index("--switch-every") + 1], "20")
        self.assertEqual(c[c.index("--frames") + 1], "200")
        self.assertEqual(c[c.index("--warmup") + 1], "0")
        self.assertEqual(c[c.index("--debug-transparency-corrupt") + 1], "lag")
        self.assertEqual(c[c.index("--temporal-views") + 1], "1")  # the lag switch needs one view (the launcher refuses otherwise)
        self.assertIn("--pipeline-sync", c)
        self.assertEqual(c[-2:], ["--report", "OUT/report.json"])

    def test_the_toggle_command(self):
        c = tool.command("BIN", "OUT", "toggle")
        self.assertEqual(c[c.index("--material-scenario") + 1], "activation-toggle")
        self.assertEqual(c[c.index("--material-toggle-every") + 1], "40")
        self.assertEqual(c[c.index("--warmup") + 1], "100")
        self.assertNotIn("--switch-every", c)

    def test_the_region_command_changes_the_render_scale_at_a_fixed_output_size(self):
        c = tool.command("BIN", "OUT", "region")
        self.assertEqual(c[c.index("--resolution-script") + 1], "30")
        self.assertIn("--post", c)
        self.assertEqual(c[c.index("--resolution") + 1], "1280x720")  # the output size is fixed: only the render region changes
        self.assertEqual(c[c.index("--frames") + 1], "180")
        self.assertNotIn("--switch-every", c)

    def test_the_cap_command_switches_every_frame(self):
        c = tool.command("BIN", "OUT", "cap")
        self.assertEqual(c[c.index("--switch-every") + 1], "1")
        self.assertEqual(c[c.index("--frames") + 1], "600")
        self.assertIn("--pipeline-sync", c)

    def test_the_epoch_command_reloads_the_probe_library_and_never_switches(self):
        c = tool.command("/b/phosphor", "OUT", "epoch")
        self.assertEqual(c[c.index("--debug-hot-reload") + 1], "/b/shaders/" + tool.PROBE_NAME)
        self.assertEqual(c[c.index("--material-scenario") + 1], "oit-quads")
        self.assertEqual(c[c.index("--warmup") + 1], "0")
        self.assertEqual(c[c.index("--debug-frame-delay-ms") + 1], "20")  # the run must outlast the reload by far (a 5 ms frame ended it 1 s after the swap)
        self.assertGreater(int(c[c.index("--frames") + 1]) * (20 + 5), 14000 * 3)  # at least three times the measured compile time of the reload
        self.assertNotIn("--switch-every", c)  # no bench switch: the epoch must be the only cause
        self.assertNotIn("--resolution-script", c)  # no region change
        self.assertNotIn("--material-toggle-every", c)  # no presence gap
        self.assertNotIn("--pipeline-sync", c)  # a hot reload is refused under it (PipelineCache::reload)
        self.assertEqual(c[c.index("--capture") + 1], "OUT/epoch-capture.png")  # the option's own self-test needs a capture (the app exits 1 without)
        self.assertIn("--no-pipeline-archive", c)  # shader validation rejects archive lookups

    def test_the_control_only_changes_the_corrupt_kind(self):
        for rig in tool.RIGS:
            clean = tool.command("BIN", "OUT", rig)
            control = tool.command("BIN", "OUT", rig, "no-reset")
            self.assertEqual([t for t in clean if t != "lag"], [t for t in control if t != "lag-no-reset"])
            self.assertEqual(control[control.index("--debug-transparency-corrupt") + 1], "lag-no-reset")


class Judging(unittest.TestCase):
    def test_the_switch_passes_with_exactly_the_switch_frames(self):
        self.assertEqual(tool.judge("switch", report([0, 160]), SWITCH_LOG), [])

    def test_the_switch_fails_on_every_deviation(self):
        for resets in ([0], [0, 159], [0, 160, 161], [160], [], [0, 160, 160]):
            with self.subTest(resets=resets):
                problems = tool.judge("switch", report(resets), SWITCH_LOG)
                self.assertTrue(problems)
                self.assertIn("lag_resets", problems[0])

    def test_the_switch_needs_the_return_to_the_oit_bench(self):
        problems = tool.judge("switch", report([0, 160]), RETURNS)
        self.assertEqual(len(problems), 1)
        self.assertIn("did not come back", problems[0])

    def test_the_count_must_equal_the_expectation_too(self):
        problems = tool.judge("switch", report([0, 160], count=3), SWITCH_LOG)
        self.assertEqual(len(problems), 1)
        self.assertIn("lag_reset_count is 3", problems[0])

    def test_the_cap_rig_passes_with_the_first_64_listed_and_all_counted(self):
        self.assertEqual(tool.judge("cap", cap_report()), [])

    def test_the_cap_rig_fails_when_the_list_is_not_capped_or_the_count_stops_at_the_list(self):
        self.assertTrue(tool.judge("cap", report(CAP)))  # all 75 listed: the list is unbounded
        self.assertTrue(tool.judge("cap", report(CAP[:64])))  # the count stops at 64: the rest was not counted
        self.assertTrue(tool.judge("cap", report(CAP[:63], count=75)))  # one frame short in the list
        self.assertTrue(tool.judge("cap", report(CAP[1:65], count=75)))  # the wrong 64
        self.assertTrue(tool.judge("cap", report([0], count=1)))  # the lag-no-reset shape

    def test_the_region_passes_with_every_scale_change(self):
        self.assertEqual(tool.judge("region", report(REGION)), [])

    def test_the_region_fails_on_a_missing_or_extra_reset(self):
        for resets in ([0], [0, 30, 60, 90, 120], [0, 30, 60, 90, 120, 150, 151], [30, 60, 90, 120, 150], []):
            with self.subTest(resets=resets):
                problems = tool.judge("region", report(resets))
                self.assertTrue(problems)
                self.assertIn("render-scale change", problems[0])

    def test_the_toggle_passes_with_exactly_the_returns(self):
        self.assertEqual(tool.judge("toggle", toggle_report()), [])

    def test_the_toggle_is_an_exact_equality_not_a_floor(self):
        # a reset-every-frame rule, an extra or a missing or a shifted reset all fail (the review: the old judge was a floor)
        for resets in (list(range(40, 500)), TOGGLE + [440], TOGGLE[:-1], TOGGLE[1:], [39] + TOGGLE[1:], [40, 120, 200, 280, 360, 440],
                       sorted(TOGGLE + [60]), [], [40]):
            with self.subTest(resets=resets[:8]):
                problems = tool.judge("toggle", toggle_report(resets))
                self.assertTrue(problems)
                self.assertIn("lag_resets", problems[0])

    def test_the_toggle_fails_on_allocations(self):
        problems = tool.judge("toggle", toggle_report(allocations=2))
        self.assertEqual(len(problems), 1)
        self.assertIn("gpu_allocations", problems[0])
        absent = toggle_report()
        del absent["gpu_allocations"]
        self.assertTrue(tool.judge("toggle", absent))  # an absent counter is not zero

    def test_the_toggle_needs_the_one_held_frame_that_explains_the_first_interval(self):
        for held in (0, 2, None):
            with self.subTest(held=held):
                rep = toggle_report()
                if held is None:
                    del rep["transparency"]["deferred_draws"]
                else:
                    rep["transparency"]["deferred_draws"] = held
                problems = tool.judge("toggle", rep)
                self.assertEqual(len(problems), 1)
                self.assertIn("deferred_draws", problems[0])

    def test_the_toggle_control_shape_fails(self):
        # the lag-no-reset control: the first allocation only, no reset after the presence gaps
        problems = tool.judge("toggle", toggle_report([40]))
        self.assertTrue(problems)
        self.assertIn("lag_resets", problems[0])

    def test_the_epoch_rig_passes_with_the_allocation_and_one_reset_after_the_request(self):
        self.assertEqual(tool.judge("epoch", report([0, 412]), RELOAD_LOG), [])
        self.assertEqual(tool.judge("epoch", report([0, 6]), RELOAD_LOG), [])

    def test_the_epoch_rig_fails_without_the_epoch_reset(self):
        # the shape of the rule without its epoch term and of the lag-no-reset control
        problems = tool.judge("epoch", report([0]), RELOAD_LOG)
        self.assertEqual(len(problems), 1)
        self.assertIn("ONE reset at the scene epoch change", problems[0])

    def test_the_epoch_rig_fails_on_every_other_shape(self):
        for resets in ([0, 412, 413], [0, 3], [0, 5], [7, 412], [412], [], [0, 412, 800]):
            with self.subTest(resets=resets):
                self.assertTrue(tool.judge("epoch", report(resets), RELOAD_LOG))
        self.assertTrue(tool.judge("epoch", report([0, 412], count=3), RELOAD_LOG))

    def test_the_epoch_rig_needs_no_presence_gap(self):
        problems = tool.judge("epoch", report([0, 412], deferred_frames=1), RELOAD_LOG)
        self.assertEqual(len(problems), 1)
        self.assertIn("deferred_frames_total", problems[0])
        absent = report([0, 412])
        del absent["transparency"]["deferred_frames_total"]
        self.assertTrue(tool.judge("epoch", absent, RELOAD_LOG))

    def test_the_epoch_rig_needs_one_committed_reload_in_the_log(self):
        for log in ("", PASS_LINE, RELOAD_LOG.replace("Shaders reloaded", "Shaders reload"), RELOAD_LOG + RELOAD_LOG,
                    RELOAD_LOG.replace("Shader reload: recompiling", "Shader reload recompiling")):
            with self.subTest(log=log[:40]):
                self.assertTrue(tool.judge("epoch", report([0, 412]), log))
        reversed_log = "\n".join(reversed(RELOAD_LOG.splitlines())) + "\n"
        self.assertIn("before it was requested", "; ".join(tool.judge("epoch", report([0, 412]), reversed_log)))

    def test_a_malformed_counter_fails(self):
        for resets in (None, "x", [1.5], [True], {"a": 1}):
            with self.subTest(resets=resets):
                self.assertEqual(len(tool.judge("switch", report(resets), SWITCH_LOG)), 1)
        for rep in ({}, {"transparency": None}, [], {"transparency": {}}):
            with self.subTest(rep=rep):
                self.assertTrue(tool.judge("toggle", rep))
        for count in (None, "2", -1, True, 1.0):
            with self.subTest(count=count):
                rep = report([0, 160])
                rep["transparency"]["lag_reset_count"] = count
                self.assertEqual(len(tool.judge("switch", rep, SWITCH_LOG)), 1)


class Runs(Base):
    def test_a_switch_run_meets_the_gate(self):
        self.assertEqual(self.run_case(rep=report([0, 160])), 0, self.stdout)
        self.assertEqual(self.summary()["lag_resets"], [0, 160])
        self.assertEqual(self.summary()["lag_reset_count"], 2)
        argv = (self.tmp / "argv.txt").read_text().splitlines()
        self.assertEqual(argv[argv.index("--debug-transparency-corrupt") + 1], "lag")
        env = dict(line.split("=", 1) for line in (self.tmp / "env.txt").read_text().splitlines())
        self.assertEqual((env["MTL_DEBUG_LAYER"], env["MTL_SHADER_VALIDATION"]), ("1", "1"))
        self.assertIn("--no-pipeline-archive", argv)  # Metal rejects archive lookups under shader validation

    def test_the_control_on_a_run_without_resets_fails_the_gate(self):
        self.assertEqual(self.run_case(rep=report([0]), control="no-reset"), 1, self.stdout)
        argv = (self.tmp / "argv.txt").read_text().splitlines()
        self.assertEqual(argv[argv.index("--debug-transparency-corrupt") + 1], "lag-no-reset")
        self.assertIn("gate failed", self.stdout)

    def test_a_region_run_meets_the_gate_and_its_control_fails(self):
        self.assertEqual(self.run_case(rig="region", rep=report(REGION), log="frame\n"), 0, self.stdout)
        self.assertEqual(self.run_case(rig="region", rep=report([0]), log="frame\n", control="no-reset"), 1, self.stdout)

    def test_a_toggle_run_meets_the_gate(self):
        self.assertEqual(self.run_case(rig="toggle", rep=toggle_report(), log="frame\n"), 0, self.stdout)

    def test_a_toggle_control_fails_the_gate(self):
        self.assertEqual(self.run_case(rig="toggle", rep=toggle_report([40]), log="frame\n", control="no-reset"), 1, self.stdout)

    def test_a_cap_run_meets_the_gate_and_its_control_fails(self):
        self.assertEqual(self.run_case(rig="cap", rep=cap_report(), log="frame\n"), 0, self.stdout)
        self.assertEqual(self.summary()["lag_reset_count"], 75)
        self.assertEqual(self.run_case(rig="cap", rep=report([0], count=1), log="frame\n", control="no-reset"), 1, self.stdout)

    def test_an_epoch_run_meets_the_gate_with_exit_zero_and_the_options_pass_line(self):
        self.assertEqual(self.run_case(rig="epoch", rep=report([0, 412]), log=RELOAD_LOG, exit_code=0), 0, self.stdout)
        argv = (self.tmp / "argv.txt").read_text().splitlines()
        self.assertEqual(argv[argv.index("--debug-hot-reload") + 1], str(self.tmp / "shaders" / tool.PROBE_NAME))
        self.assertEqual(self.summary()["lag_resets"], [0, 412])

    def test_an_epoch_control_fails_the_gate(self):
        # the app still exits 0 with its PASS line: the gate fails on the lag list alone, and the message names it
        self.assertEqual(self.run_case(rig="epoch", rep=report([0]), log=RELOAD_LOG, exit_code=0, control="no-reset"), 1, self.stdout)
        self.assertIn("gate failed", self.stdout)
        self.assertIn("transparency.lag_resets is [0] (count 1), expected the first allocation and ONE reset at the scene epoch change", self.stdout)

    def test_an_epoch_run_that_exits_non_zero_is_invalid(self):
        # a status 1 is no longer an expected status: it is a failure of the app, whatever it printed (the old status was "needs --capture")
        for code in (1, 7):
            with self.subTest(code=code):
                self.assertEqual(self.run_case(rig="epoch", rep=report([0, 412]), log=RELOAD_LOG, exit_code=code), 3)
                self.assertIn(f"process exit {code}, expected 0", self.summary()["reason"])
        self.assertEqual(self.run_case(rig="epoch", rep=report([0, 412]), log=RELOAD_LOG.replace(PASS_LINE, "HOT-RELOAD FAIL: needs --capture\n"),
                                       exit_code=1), 3)

    def test_an_epoch_run_without_the_options_pass_line_is_invalid(self):
        failing = "HOT-RELOAD reloads 0 | probe pixels 0 | other pixels 921600 in 4+ colours | FAIL\n"
        for log in (RELOAD_LOG.replace(PASS_LINE, ""), RELOAD_LOG.replace(PASS_LINE, failing), RELOAD_LOG.replace(PASS_LINE, PASS_LINE + PASS_LINE),
                    RELOAD_LOG.replace(PASS_LINE, PASS_LINE.replace("reloads 1", "reloads 2")),
                    RELOAD_LOG.replace(PASS_LINE, PASS_LINE.replace("probe pixels 921600", "probe pixels 0"))):
            with self.subTest(log=log[-90:]):
                self.assertEqual(self.run_case(rig="epoch", rep=report([0, 412]), log=log, exit_code=0), 3)

    def test_an_epoch_run_with_a_validation_message_is_invalid(self):
        for bad in ("[ERROR] something\n", "Metal Validation Error: x\n", "failed assertion `x'\n", "Shader Validation Error\n"):
            with self.subTest(log=bad):
                self.assertEqual(self.run_case(rig="epoch", rep=report([0, 412]), log=RELOAD_LOG + bad, exit_code=0), 3)
                self.assertTrue(self.summary()["reason"].startswith("the renderer run failed"), self.summary()["reason"])

    def test_the_epoch_rig_needs_the_probe_library(self):
        (self.tmp / "shaders" / tool.PROBE_NAME).unlink()
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(tool.main([str(self.renderer), str(self.out), "epoch"]), 2)

    def test_a_validation_message_is_an_invalid_run(self):
        for bad in ("[ERROR] something\n", "Metal Validation Error: x\n", "failed assertion `x'\n", "Shader Validation Error\n"):
            with self.subTest(log=bad):
                self.assertEqual(self.run_case(rep=report([0, 160]), log=SWITCH_LOG + bad), 3)
                self.assertIn("error/validation failure in log", self.summary()["reason"])

    def test_a_failing_renderer_is_an_invalid_run(self):
        self.assertEqual(self.run_case(rep=report([0, 160]), exit_code=7), 3)
        self.assertIn("process exit 7, expected 0", self.summary()["reason"])

    def test_a_missing_or_broken_report_is_an_invalid_run(self):
        self.assertEqual(self.run_case(rep=None), 3)
        self.assertIn("report.json is missing", self.summary()["reason"])
        self.assertEqual(self.run_case(rep="{not json"), 3)


class Usage(Base):
    def test_bad_arguments_exit_two(self):
        for arguments in ([], [str(self.renderer), str(self.out)], [str(self.renderer), str(self.out), "bogus"],
                          [str(self.renderer), str(self.out), "switch", "--control", "bogus"], [str(self.renderer), str(self.out), "switch", "--control"],
                          [str(self.tmp / "missing"), str(self.out), "switch"]):
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(tool.main(arguments), 2)


if __name__ == "__main__":
    unittest.main()
