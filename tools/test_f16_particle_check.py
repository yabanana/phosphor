#!/usr/bin/env python3
"""F16 ticket 31b (runner side, brief 31c): tests of tools/f16_particle_check.py (stdlib only).  A `fake-renderer` shell script records its
argv, prints the canned log of the case, copies the canned report to the path after `--report` and the canned `dump/` folder into the
folder after `--debug-particles-dump`, and exits with the case's code; a `particle_resim_cli` beside it records its argv, prints the
canned totals and copies the canned pool files into the folder after `--dump`.  The backend's `main` runs in process.  No GPU process, no
lock, no wrapper through zsh."""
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
import f16_particle_check as backend  # noqa: E402

# The command typed from the ticket (frozen outputs of brief 31b, item d): the fixture, then the rig tokens, the control, the report.
BASE = ("--scene procedural --bench 2 --material-scenario {scene} --render-path visibility --geometry-path mesh --rt off --shadows off "
        "--lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native --resolution 1280x720 "
        "--frames {frames} --warmup {warmup} --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync --transparency on "
        "--particle-capacity 4096 --debug-particles {interval} --debug-particles-dump {dump}")
POOL_ROW = ("particles-pool", 600, 0, 600)
RIG_LITERALS = {  # rig: (scene, frames, warmup, interval, tokens appended after the dump option)
    "pool": (*POOL_ROW, ""),
    "late": ("particles-pool-late", 472, 128, 600, ""),
    "pause": ("particles-pool/pause=1", 630, 0, 1, ""),
    "overflow": (*POOL_ROW, " --debug-meshlets 1 --debug-meshlets-corrupt count"),
    "apple9": (*POOL_ROW, " --force-family apple9"),
    "rt": (*POOL_ROW, ""),  # `--rt on` replaces the fixture's value in place
    "async": (*POOL_ROW, " --debug-async-compute"),
    "transients": (*POOL_ROW, " --debug-graph-transients"),
    "no-emitter": ("particles-budget/bg=1", 8, 0, 4, ""),
}
CLI_SCENES = {"pool": "particles-pool", "late": "particles-pool-late", "pause": "particles-pool", "overflow": "particles-pool",
              "apple9": "particles-pool", "rt": "particles-pool", "async": "particles-pool", "transients": "particles-pool"}
MATRIX = ("overflow", "apple9", "rt", "async", "transients")

FAKE_RENDERER = """#!/bin/sh
here="$(dirname "$0")"
printf '%s\\n' "$@" > "$here/argv.txt"
cat "$here/log.txt"
previous=""
for argument in "$@"; do
    if [ "$previous" = "--report" ] && [ -f "$here/report.json" ]; then
        cp "$here/report.json" "$argument"
    fi
    if [ "$previous" = "--debug-particles-dump" ] && [ -d "$here/dump" ]; then
        mkdir -p "$argument"
        cp -R "$here/dump/." "$argument/"
    fi
    previous="$argument"
done
exit "$(cat "$here/exit.txt")"
"""

FAKE_CLI = """#!/bin/sh
here="$(dirname "$0")"
printf '%s\\n' "$*" >> "$here/cli-calls.txt"
steps=""
dump=""
previous=""
for argument in "$@"; do
    if [ "$previous" = "--steps" ]; then steps="$argument"; fi
    if [ "$previous" = "--dump" ]; then dump="$argument"; fi
    previous="$argument"
done
if [ -f "$here/cli-exit.txt" ]; then
    echo "particle_resim_cli: canned failure" >&2
    exit "$(cat "$here/cli-exit.txt")"
fi
cat "$here/totals-$steps.txt"
if [ -n "$dump" ]; then
    mkdir -p "$dump"
    cp "$here/pool-s$steps.bin" "$dump/"
    cp "$here/pool-s$steps.json" "$dump/"
fi
"""

PIPELINES = "PIPELINES requests 120 | hits 118 | fallbacks 0 (draws 0) | compiled 2\n"
PASS_FIELDS = "count ok | order ok | drops ok | state ok"
SIX = ("step", "alive", "capacity", "spawned", "dropped", "died")


def check_line(frame, step, fields=PASS_FIELDS, verdict="PASS"):
    return f"PARTICLES frame {frame} step {step} | {fields} | {verdict}\n"


def pause_step(frame):
    return frame + 1 if frame < 400 else 400 if frame < 430 else frame - 29


def pool_bytes(step):
    return f"pool-after-step-{step}-".encode() * 4


def cli_json(step):
    return {"step": step, "alive": 4096, "capacity": 4096, "spawned": [20000, 6980], "dropped": [0, 205, 2793], "died": [3, 4]}


def dump_json(frame, step):
    document = cli_json(step)
    document.update({"frame": frame, "emitter_words": [[0, 1, 2]], "params_words": [0, 1]})
    return document


def totals(step):
    return f"TOTALS steps {step} capacity 4096 alive 4096 spawned 26980 dropped 2998 died 7\n"


class Scenario:
    """The canned outputs of one renderer run and of its CLI runs; a test mutates a field before `Case.run`."""

    def __init__(self, rig):
        self.rig = rig
        if rig == "late":
            self.checks = {599: 480}
        elif rig == "pause":
            self.checks = {f: pause_step(f) for f in range(630)}
        elif rig == "no-emitter":
            self.checks = {}
        else:
            self.checks = {599: 600}
        count = len(self.checks)
        last = list(self.checks.values())[-1] if count else 0
        self.log_lines = [check_line(f, s) for f, s in self.checks.items()]
        self.summary_line = f"PARTICLES checks {count} | failures 0 | PASS\n" if count else ""
        self.meshlets = "MESHLETS checks 600 | failures 600 | FAIL\n" if rig == "overflow" else ""
        self.pipelines = PIPELINES
        self.code = 1 if rig == "overflow" else 0
        self.exit_line = None  # None: `EXIT <code>`
        self.report = {"particles": {"checks": count, "check_failures": 0, "capacity": 4096, "alive_last": 4096,
                                     "spawned_total": 26980, "dropped_total": 2998, "steps_total": last},
                       "gpu_allocations": 0,
                       "hardware": {"effective_capabilities": "apple9" if rig == "apple9" else "apple10"},
                       "meshlets": {"overflow_frames": 600 if rig == "overflow" else 0}}
        self.dump = {}
        for frame, step in self.checks.items():
            self.dump[f"pool-{frame}.bin"] = pool_bytes(step)
            self.dump[f"pool-{frame}.json"] = json.dumps(dump_json(frame, step))
        self.cli = {}
        for step in ([last, 400] if rig == "pause" else [last] if count else []):
            self.cli[step] = (totals(step), pool_bytes(step), json.dumps(cli_json(step)))
        self.cli_exit = None

    def log(self):
        exit_line = self.exit_line if self.exit_line is not None else f"EXIT {self.code}\n"
        return "".join(self.log_lines) + self.summary_line + self.meshlets + self.pipelines + exit_line


class ParticleCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-particle-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.cases = 0
        self.stdout = ""

    def write_executable(self, path, text):
        path.write_text(text)
        os.chmod(path, 0o755)

    def run_case(self, scenario, control=None, patched_run=None, cli=True, rig=None):
        self.cases += 1
        self.dir = self.tmp / f"case{self.cases}"
        self.dir.mkdir()
        self.outdir = self.dir / "out"
        self.renderer = self.dir / "fake-renderer"
        self.write_executable(self.renderer, FAKE_RENDERER)
        if cli:
            self.write_executable(self.dir / "particle_resim_cli", FAKE_CLI)
        (self.dir / "log.txt").write_text(scenario.log())
        (self.dir / "exit.txt").write_text(str(scenario.code))
        if scenario.report is not None:
            (self.dir / "report.json").write_text(json.dumps(scenario.report))
        if scenario.dump:
            (self.dir / "dump").mkdir()
            for name, content in scenario.dump.items():
                (self.dir / "dump" / name).write_bytes(content if isinstance(content, bytes) else content.encode())
        for step, (text, binary, document) in scenario.cli.items():
            (self.dir / f"totals-{step}.txt").write_text(text)
            (self.dir / f"pool-s{step}.bin").write_bytes(binary)
            (self.dir / f"pool-s{step}.json").write_text(document)
        if scenario.cli_exit is not None:
            (self.dir / "cli-exit.txt").write_text(str(scenario.cli_exit))
        argv = [str(self.renderer), str(self.outdir), rig or scenario.rig] + (["--control", control] if control else [])
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            if patched_run is None:
                code = backend.main(argv)
            else:
                with mock.patch.object(backend.subprocess, "run", patched_run):
                    code = backend.main(argv)
        self.stdout = out.getvalue() + err.getvalue()
        return code

    def summary(self):
        return json.loads((self.outdir / "summary.json").read_text())

    def assert_verdict(self, code, expected):
        self.assertEqual(code, expected, self.stdout)
        self.assertEqual(self.summary()["exit"], expected)

    def recorded_argv(self):
        return (self.dir / "argv.txt").read_text().splitlines()

    def cli_calls(self):
        path = self.dir / "cli-calls.txt"
        return path.read_text().splitlines() if path.exists() else []

    def expected_command(self, rig, control=None):
        scene, frames, warmup, interval, tail = RIG_LITERALS[rig]
        line = BASE.format(scene=scene, frames=frames, warmup=warmup, interval=interval, dump=self.outdir / "dump")
        if rig == "rt":
            line = line.replace("--rt off", "--rt on")
        line += tail
        if control:
            line += f" --debug-particles-corrupt {control}"
        return line.split() + ["--report", str(self.outdir / "report.json")]

    def run_pool(self, mutate=None, **kwargs):
        scenario = Scenario("pool")
        if mutate:
            mutate(scenario)
        return self.run_case(scenario, **kwargs)

    # --- the command -------------------------------------------------------------------------------------------------------

    def test_command_for_every_rig_and_control(self):
        self.outdir = self.tmp / "out"
        for rig in RIG_LITERALS:
            with self.subTest(rig=rig):
                self.assertEqual(backend.build_command("BINARY", self.outdir, rig, None), ["BINARY"] + self.expected_command(rig))
        for control in ("order", "seed", "drop"):
            with self.subTest(control=control):
                self.assertEqual(backend.build_command("BINARY", self.outdir, "pool", control),
                                 ["BINARY"] + self.expected_command("pool", control))

    def test_rigs_are_the_nine_of_the_ticket(self):
        self.assertEqual(set(backend.RIGS), set(RIG_LITERALS))

    # --- verdicts: gate met ------------------------------------------------------------------------------------------------

    def test_pool_pass_exit_0_argv_and_cli_call(self):
        code = self.run_case(Scenario("pool"))
        self.assert_verdict(code, 0)
        self.assertEqual(self.recorded_argv(), self.expected_command("pool"))
        self.assertEqual(self.cli_calls(), [f"--scenario particles-pool --steps 600 --dump {self.outdir / 'cli'}"])
        summary = self.summary()
        self.assertEqual(summary["rig"], "pool")
        self.assertIsNone(summary["control"])
        self.assertEqual(summary["returncode"], 0)
        self.assertEqual(summary["check_frames"], [599])
        self.assertEqual(summary["check_steps"], [600])
        self.assertEqual(summary["failed_fields"], [[]])
        self.assertIs(summary["summary_line"], True)
        self.assertEqual(summary["steps_total"], 600)
        self.assertEqual(summary["cli_steps"], [600])
        self.assertIn("pool-599.bin", summary["dumps_compared"])
        self.assertEqual(summary["threshold_ulp"], 0)
        self.assertEqual(summary["reason"], "")

    def test_matrix_rigs_pass(self):
        for rig in ("rt", "async", "transients"):
            with self.subTest(rig=rig):
                self.assert_verdict(self.run_case(Scenario(rig)), 0)
                self.assertEqual(self.recorded_argv(), self.expected_command(rig))

    def test_extra_named_field_is_accepted(self):
        scenario = Scenario("pool")
        scenario.log_lines = [check_line(599, 600, PASS_FIELDS + " | sort ok")]
        self.assert_verdict(self.run_case(scenario), 0)

    def test_apple9_needs_the_effective_capability(self):
        scenario = Scenario("apple9")
        scenario.report["hardware"]["effective_capabilities"] = "apple10"
        self.assert_verdict(self.run_case(scenario), 3)
        self.assert_verdict(self.run_case(Scenario("apple9")), 0)
        self.assertEqual(self.recorded_argv(), self.expected_command("apple9"))

    def test_overflow_rig_exit_1_by_design_with_pass_lines(self):
        self.assert_verdict(self.run_case(Scenario("overflow")), 0)
        self.assertEqual(self.recorded_argv(), self.expected_command("overflow"))

    def test_overflow_not_forced_is_invalid(self):
        scenario = Scenario("overflow")
        scenario.report["meshlets"]["overflow_frames"] = 8
        self.assert_verdict(self.run_case(scenario), 3)

    def test_late_rig_uses_its_own_step(self):
        self.assert_verdict(self.run_case(Scenario("late")), 0)
        self.assertEqual(self.cli_calls(), [f"--scenario particles-pool-late --steps 480 --dump {self.outdir / 'cli'}"])
        self.assertEqual(self.recorded_argv(), self.expected_command("late"))

    def test_late_rig_allocations_fail_o7(self):
        scenario = Scenario("late")
        scenario.report["gpu_allocations"] = 2
        self.assert_verdict(self.run_case(scenario), 1)

    def test_late_rig_without_a_step_fails(self):
        scenario = Scenario("late")
        scenario.checks = {599: 0}
        scenario.log_lines = [check_line(599, 0)]
        scenario.report["particles"]["steps_total"] = 0
        self.assert_verdict(self.run_case(scenario), 1)

    def test_pause_rig_pass_runs_the_cli_twice(self):
        code = self.run_case(Scenario("pause"))
        self.assert_verdict(code, 0)
        self.assertEqual(self.recorded_argv(), self.expected_command("pause"))
        steps = sorted(int(call.split()[3]) for call in self.cli_calls())
        self.assertEqual(steps, [400, 600])
        self.assertEqual(len(self.summary()["check_frames"]), 630)
        self.assertIn("pool-429.bin", self.summary()["dumps_compared"])

    def test_pause_window_dump_that_differs_fails(self):
        scenario = Scenario("pause")
        scenario.dump["pool-415.bin"] = b"different"
        self.assert_verdict(self.run_case(scenario), 1)

    def test_pause_window_json_step_401_fails(self):
        scenario = Scenario("pause")
        scenario.dump["pool-410.json"] = json.dumps(dump_json(410, 401))
        self.assert_verdict(self.run_case(scenario), 1)

    def test_pause_wrong_step_rule_fails(self):
        scenario = Scenario("pause")
        scenario.log_lines[420] = check_line(420, 421)
        self.assert_verdict(self.run_case(scenario), 1)

    def test_no_emitter_without_lines_passes_without_cli(self):
        self.assert_verdict(self.run_case(Scenario("no-emitter"), cli=False), 0)
        self.assertEqual(self.recorded_argv(), self.expected_command("no-emitter"))
        self.assertEqual(self.cli_calls(), [])

    def test_no_emitter_with_a_check_line_fails(self):
        scenario = Scenario("no-emitter")
        scenario.log_lines = [check_line(3, 4)]
        scenario.summary_line = "PARTICLES checks 1 | failures 0 | PASS\n"
        scenario.report["particles"].update({"checks": 1, "steps_total": 4})
        self.assert_verdict(self.run_case(scenario, cli=False), 1)

    def test_no_emitter_with_a_dump_fails(self):
        scenario = Scenario("no-emitter")
        scenario.dump = {"pool-3.bin": b""}
        self.assert_verdict(self.run_case(scenario, cli=False), 1)

    # --- verdicts: gate failed ---------------------------------------------------------------------------------------------

    def test_fail_line_is_gate_failed(self):
        def mutate(scenario):
            scenario.log_lines = [check_line(599, 600, "count ok | order FAIL (3 of 9, first 0) | drops ok | state ok", "FAIL")]
            scenario.summary_line = "PARTICLES checks 1 | failures 1 | FAIL\n"
            scenario.code = 1
        self.assert_verdict(self.run_pool(mutate), 1)
        self.assertEqual(self.summary()["failed_fields"], [["order"]])

    def test_dump_bytes_differ(self):
        self.assert_verdict(self.run_pool(lambda s: s.dump.update({"pool-599.bin": b"different"})), 1)

    def test_dump_json_key_differs(self):
        def mutate(scenario):
            document = dump_json(599, 600)
            document["alive"] = 4095
            scenario.dump["pool-599.json"] = json.dumps(document)
        self.assert_verdict(self.run_pool(mutate), 1)

    def test_dump_json_step_differs(self):
        self.assert_verdict(self.run_pool(lambda s: s.dump.update({"pool-599.json": json.dumps(dump_json(599, 599))})), 1)

    def test_dump_json_frame_differs(self):
        self.assert_verdict(self.run_pool(lambda s: s.dump.update({"pool-599.json": json.dumps(dump_json(598, 600))})), 1)

    def test_missing_dump_file_fails(self):
        self.assert_verdict(self.run_pool(lambda s: s.dump.pop("pool-599.json")), 1)

    def test_report_alive_last_differs(self):
        self.assert_verdict(self.run_pool(lambda s: s.report["particles"].update({"alive_last": 4000})), 1)

    def test_report_totals_that_differ_fail(self):
        for key in ("capacity", "spawned_total", "dropped_total"):
            with self.subTest(key=key):
                self.assert_verdict(self.run_pool(lambda s: s.report["particles"].update({key: 1})), 1)

    def test_no_summary_line_fails(self):
        self.assert_verdict(self.run_pool(lambda s: setattr(s, "summary_line", "")), 1)
        self.assertIs(self.summary()["summary_line"], False)

    def test_two_summary_lines_fail(self):
        self.assert_verdict(self.run_pool(lambda s: setattr(s, "summary_line", s.summary_line * 2)), 1)

    def test_check_frame_598_fails(self):
        def mutate(scenario):
            scenario.log_lines = [check_line(598, 600)]
        self.assert_verdict(self.run_pool(mutate), 1)

    def test_step_599_fails(self):
        def mutate(scenario):
            scenario.log_lines = [check_line(599, 599)]
            scenario.report["particles"]["steps_total"] = 599
        self.assert_verdict(self.run_pool(mutate), 1)

    def test_report_counts_that_differ_fail(self):
        self.assert_verdict(self.run_pool(lambda s: s.report["particles"].update({"checks": 2})), 1)
        self.assert_verdict(self.run_pool(lambda s: s.report["particles"].update({"check_failures": 1})), 1)
        self.assert_verdict(self.run_pool(lambda s: s.report["particles"].update({"steps_total": 599})), 1)

    def test_a_field_that_is_not_ok_on_a_pass_line_fails(self):
        self.assert_verdict(self.run_pool(lambda s: setattr(s, "log_lines", [check_line(599, 600, "count ok | order ok | drops ok | state FAIL (1 of 9, first 2)")])), 1)

    # --- invalid runs ------------------------------------------------------------------------------------------------------

    def test_signal_is_invalid(self):
        real = subprocess.run

        def killed(*args, **kwargs):
            done = real(*args, **kwargs)  # the fake renderer really runs; only its status is replaced by a signal
            return subprocess.CompletedProcess(done.args, -6)
        self.assert_verdict(self.run_pool(patched_run=killed), 3)
        self.assertEqual(self.summary()["returncode"], -6)

    def test_timeout_is_invalid(self):
        def hung(*args, **kwargs):
            raise subprocess.TimeoutExpired(args[0], 200)
        self.assert_verdict(self.run_pool(patched_run=hung), 3)
        self.assertIsNone(self.summary()["returncode"])

    def test_exit_line_disagreeing_with_the_return_code_is_invalid(self):
        self.assert_verdict(self.run_pool(lambda s: setattr(s, "exit_line", "EXIT 1\n")), 3)

    def test_missing_exit_line_is_invalid(self):
        self.assert_verdict(self.run_pool(lambda s: setattr(s, "exit_line", "")), 3)

    def test_code_0_with_a_fail_line_is_invalid(self):
        def mutate(scenario):
            scenario.log_lines = [check_line(599, 600, "count ok | order ok | drops FAIL (slot 1: gpu 0 cpu 205) | state ok", "FAIL")]
        self.assert_verdict(self.run_pool(mutate), 3)

    def test_code_0_with_a_failing_summary_is_invalid(self):
        self.assert_verdict(self.run_pool(lambda s: setattr(s, "summary_line", "PARTICLES checks 1 | failures 1 | FAIL\n")), 3)

    def test_no_report_is_invalid(self):
        self.assert_verdict(self.run_pool(lambda s: setattr(s, "report", None)), 3)

    def test_fallback_draws_are_invalid(self):
        self.assert_verdict(self.run_pool(lambda s: setattr(s, "pipelines", "PIPELINES requests 1 | hits 1 | fallbacks 3 (draws 2) | compiled 2\n")), 3)

    def test_missing_pipelines_line_is_invalid(self):
        self.assert_verdict(self.run_pool(lambda s: setattr(s, "pipelines", "")), 3)

    def test_code_1_without_a_fail_line_is_invalid(self):
        self.assert_verdict(self.run_pool(lambda s: setattr(s, "code", 1)), 3)

    def test_malformed_particles_lines_are_invalid(self):
        for line in ("PARTICLES oops\n", "PARTICLES frame 599 step 600 | count ok | order ok | state ok | PASS\n",
                     "PARTICLES frame 599 step 600 | count ok | order ok | drops ok | state maybe | PASS\n",
                     "PARTICLES frame 599 step 600 | count ok | order ok | drops ok | state ok | MAYBE\n"):
            with self.subTest(line=line):
                self.assert_verdict(self.run_pool(lambda s: setattr(s, "log_lines", s.log_lines + [line])), 3)

    def test_cli_exiting_1_is_invalid(self):
        self.assert_verdict(self.run_pool(lambda s: setattr(s, "cli_exit", 1)), 3)

    def test_cli_without_totals_is_invalid(self):
        self.assert_verdict(self.run_pool(lambda s: s.cli.update({600: ("no totals here\n", pool_bytes(600), json.dumps(cli_json(600)))})), 3)

    # --- the controls ------------------------------------------------------------------------------------------------------

    def test_order_control_with_order_fail_is_gate_failed_without_cli(self):
        def mutate(scenario):
            scenario.log_lines = [check_line(599, 600, "count ok | order FAIL (7 of 40, first 3) | drops ok | state FAIL (7 of 40, first 3)", "FAIL")]
            scenario.summary_line = "PARTICLES checks 1 | failures 1 | FAIL\n"
            scenario.code = 1
        self.assert_verdict(self.run_pool(mutate, control="order"), 1)
        self.assertEqual(self.summary()["control"], "order")
        self.assertIn("--debug-particles-corrupt", self.recorded_argv())
        self.assertEqual(self.recorded_argv(), self.expected_command("pool", "order"))
        self.assertEqual(self.cli_calls(), [])

    def test_order_control_failing_only_on_count_is_invalid(self):
        def mutate(scenario):
            scenario.log_lines = [check_line(599, 600, "count FAIL (gpu 1 cpu 2) | order ok | drops ok | state ok", "FAIL")]
            scenario.code = 1
        self.assert_verdict(self.run_pool(mutate, control="order"), 3)

    def test_seed_control_passing_is_gate_met(self):
        self.assert_verdict(self.run_pool(control="seed"), 0)

    def test_seed_control_with_state_fail_is_gate_failed(self):
        def mutate(scenario):
            scenario.log_lines = [check_line(599, 600, "count ok | order ok | drops ok | state FAIL (5 of 40, first 1)", "FAIL")]
            scenario.code = 1
        self.assert_verdict(self.run_pool(mutate, control="seed"), 1)

    def test_drop_control_with_drops_fail_is_gate_failed(self):
        def mutate(scenario):
            scenario.log_lines = [check_line(599, 600, "count ok | order ok | drops FAIL (slot 1: gpu 0 cpu 205) | state ok", "FAIL")]
            scenario.code = 1
        self.assert_verdict(self.run_pool(mutate, control="drop"), 1)
        self.assertEqual(self.summary()["failed_fields"], [["drops"]])

    # --- crashes -----------------------------------------------------------------------------------------------------------

    def test_crash_of_the_renderer_start_is_invalid(self):
        def broken(*args, **kwargs):
            raise PermissionError(13, "Permission denied")
        for control in (None, "order"):
            with self.subTest(control=control):
                self.assert_verdict(self.run_pool(control=control, patched_run=broken), 3)
                summary = self.summary()
                self.assertIn("PermissionError", summary["reason"])
                self.assertIsNone(summary["returncode"])
                self.assertEqual(summary["control"], control)

    def test_oserror_is_invalid(self):
        def broken(*args, **kwargs):
            raise OSError(8, "Exec format error")
        self.assert_verdict(self.run_pool(patched_run=broken), 3)
        self.assertIn("OSError", self.summary()["reason"])

    def test_exception_after_the_run_is_invalid(self):
        with mock.patch.object(backend, "judge", side_effect=RuntimeError("boom")):
            self.assert_verdict(self.run_pool(), 3)
        self.assertIn("RuntimeError: boom", self.summary()["reason"])

    # --- usage -------------------------------------------------------------------------------------------------------------

    def test_usage_errors_exit_2_without_a_run(self):
        self.assertEqual(self.run_case(Scenario("pool"), rig="nonsense"), 2)
        self.assertEqual(self.run_case(Scenario("late"), control="order"), 2)
        self.assertEqual(self.run_case(Scenario("pool"), control="other"), 2)
        self.assertEqual(self.run_case(Scenario("overflow"), control="drop"), 2)
        for case in range(1, self.cases + 1):
            self.assertFalse((self.tmp / f"case{case}" / "argv.txt").exists())
            self.assertFalse((self.tmp / f"case{case}" / "out" / "summary.json").exists())

    def test_missing_arguments_exit_2(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(backend.main([]), 2)
            self.assertEqual(backend.main(["BINARY", str(self.tmp / "out")]), 2)

    def test_missing_cli_exits_2(self):
        self.assertEqual(self.run_case(Scenario("pool"), cli=False), 2)
        self.assertFalse((self.dir / "argv.txt").exists())
        self.assertFalse((self.outdir / "summary.json").exists())

    def test_missing_cli_is_not_needed_without_an_emitter(self):
        self.assert_verdict(self.run_case(Scenario("no-emitter"), cli=False), 0)

    def test_a_tolerance_other_than_zero_exits_2(self):
        with mock.patch.dict(f16_check.THRESHOLDS["gates"]["par1"], {"ulp": 1}):
            self.assertEqual(self.run_case(Scenario("pool")), 2)
        self.assertFalse((self.dir / "argv.txt").exists())

    # --- the wrapper and the registry --------------------------------------------------------------------------------------

    def test_wrapper_text(self):
        text = (REPO / "tools" / "f16_particle_check.sh").read_text()
        self.assertTrue(text.startswith("#!/bin/zsh"))
        self.assertIn('exec python3 -I "${0:A:h}/f16_particle_check.py" "$@"', text)

    def test_registry_lists_the_nine_keys(self):
        registry = f16_check.load_registry()
        expected = {"particles-pool": "pool", "particles-pool@overflow": "overflow", "particles-pool@apple9": "apple9",
                    "particles-pool@rt": "rt", "particles-pool@async": "async", "particles-pool@transients": "transients",
                    "particles-pool-late": "late", "particles-pool-pause": "pause", "particles-check@no-emitter": "no-emitter"}
        owned = {name for name, spec in registry.keys.items() if spec["owner"] == "31b" and spec["kind"] == "script"}
        self.assertEqual(owned, set(expected))
        for name, rig in expected.items():
            spec = registry.keys[name]
            with self.subTest(key=name):
                self.assertEqual(spec["module"], "31b")
                self.assertIn(name, registry.activated)
                self.assertEqual(spec["rig"], rig)
                self.assertIn(rig, backend.RIGS)
                self.assertEqual(spec["script"], "tools/f16_particle_check.sh")
                self.assertIsNone(spec["scene"])
                self.assertEqual(f16_check._numbers(spec), [])
        self.assertIn("pending:PAR-1:31b", registry.retired)

    def test_registry_gates_and_controls(self):
        registry = f16_check.load_registry()
        par1 = {name for name, spec in registry.keys.items() if spec["gate"] == "PAR-1" and name not in registry.retired}
        self.assertEqual(par1, {"particles-pool", "particles-pool@overflow", "particles-pool@apple9", "particles-pool@rt",
                                "particles-pool@async", "particles-pool@transients"})
        for name in par1:
            self.assertEqual(registry.keys[name]["threshold"], "par1")
            self.assertEqual(registry.keys[name]["controls"], ["order", "seed", "drop"] if name == "particles-pool" else [])
        for name in ("particles-pool-late", "particles-pool-pause", "particles-check@no-emitter"):
            self.assertIsNone(registry.keys[name]["gate"])
            self.assertIsNone(registry.keys[name]["threshold"])
            self.assertEqual(registry.keys[name]["controls"], [])


if __name__ == "__main__":
    unittest.main()
