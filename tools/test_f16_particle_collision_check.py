#!/usr/bin/env python3
"""F16 ticket 34 (brief 34b): tests of tools/f16_particle_collision_check.py (stdlib only).  A `fake-renderer` shell script records its
argv, prints the canned log of the case, copies the canned report, dump folder and graph to the paths of its argv and exits with the
case's code; a `particle_resim_cli` beside it records its argv, prints a canned TOTALS line and copies canned `pool-s<n>.bin` files into
the folder after `--dump`.  The backend's `main` runs in process.  No GPU process, no lock, no wrapper through zsh."""
import contextlib
import io
import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f16_particle_collision_check as backend  # noqa: E402

# --- the commands, typed from the frozen rig list of brief 34b (e) ----------------------------------------------------------------
BASE_LINE = ("--scene procedural --bench 2 --material-scenario {scene} --render-path visibility --geometry-path mesh --rt off --shadows off "
             "--lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native --resolution 1280x720 "
             "--frames {frames} --warmup {warmup} --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync --transparency on "
             "--particle-capacity 4096 --debug-particles 1 --debug-particles-dump {dump}")
LIT_FROM = "--rt off --shadows off --lighting legacy"
LIT_TO = "--rt on --shadows rt --lighting restir"
SHAPE = {  # rig -> (scene, frames, warmup)
    "bounce": ("particles-bounce", 256, 0), "lit": ("particles-bounce-lit", 256, 0), "offscreen": ("particles-bounce-offscreen", 256, 0),
    "overflow": ("particles-bounce", 256, 0), "apple9": ("particles-bounce", 256, 0), "frustum": ("particles-bounce", 256, 0),
    "temporal": ("particles-bounce", 256, 0), "mirrored": ("particles-bounce/mirror=1", 256, 0),
    "late": ("particles-bounce-late", 256, 64), "late-async": ("particles-bounce-late", 472, 128),
    "lit-fog": ("particles-bounce-lit", 256, 0), "lit-async": ("particles-bounce-lit", 256, 0),
    "lit-transients": ("particles-bounce-lit", 256, 0), "transparency-off": ("particles-bounce", 256, 0),
}


def expected_line(rig, out, control=None):
    scene, frames, warmup = SHAPE[rig]
    if control == "onscreen":
        scene = "particles-bounce-offscreen/onscreen=1"
    line = BASE_LINE.format(scene=scene, frames=frames, warmup=warmup, dump=f"{out}/dump")
    if rig.startswith("lit"):
        line = line.replace(LIT_FROM, LIT_TO).replace("--lighting-denoise off", "--lighting-denoise custom")
    if rig == "overflow":
        line += " --debug-meshlets 1 --debug-meshlets-corrupt count"
    if rig == "apple9":
        line += " --force-family apple9"
    if rig == "frustum":
        line += " --meshlet-cull frustum"
    if rig == "temporal":
        line = line.replace("--upscaler native", "--upscaler temporal")
    if rig == "late-async":
        line = line.replace(" --pipeline-sync", "")
    if rig == "lit-fog":
        line += " --fog on"
    if rig == "lit-async":
        line += " --debug-async-compute"
    if rig == "lit-transients":
        line += " --debug-graph-transients"
    if rig == "transparency-off":
        line = line.replace("--transparency on", "--transparency off").replace(f" --debug-particles 1 --debug-particles-dump {out}/dump", "")
        line += f" --dump-graph {out}/graph.dot"
    return line


FAKE_RENDERER = r"""#!/bin/sh
here="$(dirname "$0")"
printf '%s ' "$@" >> "$here/calls.txt"
printf '\n' >> "$here/calls.txt"
set_dir="$here/run"
if [ -d "$here/base" ]; then
    case " $* " in
        *" --fog "*|*" --debug-async-compute "*|*" --debug-graph-transients "*) ;;
        *) set_dir="$here/base" ;;
    esac
fi
cat "$set_dir/log.txt"
previous=""
for argument in "$@"; do
    case "$previous" in
        --report) if [ -f "$set_dir/report.json" ]; then cp "$set_dir/report.json" "$argument"; fi ;;
        --debug-particles-dump) if [ -d "$set_dir/dump" ]; then mkdir -p "$argument"; cp "$set_dir/dump/"* "$argument/" 2>/dev/null; fi ;;
        --dump-graph) if [ -f "$set_dir/graph.dot" ]; then cp "$set_dir/graph.dot" "$argument"; fi ;;
    esac
    previous="$argument"
done
exit "$(cat "$set_dir/exit.txt")"
"""

FAKE_CLI = r"""#!/bin/sh
here="$(dirname "$0")"
printf '%s ' "$@" >> "$here/cli-calls.txt"
printf '\n' >> "$here/cli-calls.txt"
set_dir="$here/cli-set"
previous=""
target=""
for argument in "$@"; do
    if [ "$argument" = "--restitution" ]; then set_dir="$here/cli-set-e1"; fi
    if [ "$previous" = "--dump" ]; then target="$argument"; fi
    previous="$argument"
done
if [ -n "$target" ] && [ -d "$set_dir" ]; then
    mkdir -p "$target"
    cp "$set_dir/"* "$target/" 2>/dev/null
fi
if [ -f "$here/cli-totals.txt" ]; then cat "$here/cli-totals.txt"; fi
exit "$(cat "$here/cli-exit.txt" 2>/dev/null || echo 0)"
"""

# --- canned evidence ----------------------------------------------------------------------------------------------------------
SIZE = 0.025
STEPS = list(range(1, 15))
OFF_STEPS = [59, 120]
PIPELINES = "PIPELINES requests 120 | hits 118 | fallbacks 0 (draws 0) | compiled 2\n"


def frame_of(step):
    return step + 1  # frame 0 is a held frame: the step of frame f is f - 1


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def emitter_words():
    words = [0] * 52
    words[13] = bits(4.0)
    words[28] = bits(0.025)
    return [words]


def record(slot, birth, position, size=SIZE, flags=0):
    return struct.pack("<3ff3ffIIfI", *position, 0.0, 0.0, 0.0, 0.0, 1.0, birth, slot, size, flags)


def pool(step, dx=0.0, y=0.5, size=SIZE, flags=0, reverse=False):
    """The pool of one step: the evaluated particles b = 0..7 are alive during steps b+1 .. b+4 (particle 3 carries the offset dx), and
    one never-dying particle (slot 0, birth 8) is not evaluated."""
    records = [record(0, b, (0.1 * b + (dx if b == 3 else 0.0), y, 0.0), size, flags) for b in range(8) if b + 1 <= step <= b + 4]
    records.append(record(0, 8, (1.0, y, 0.0), size, flags))
    if reverse:
        records.reverse()
    return records


def off_pool(step, y120=-0.4, flags=0):
    y = y120 if step == 120 else 1.0
    return [record(0, 0, (30.0, y, 0.0), SIZE, flags if step == 120 else 0), record(0, 1, (30.5, y, 0.0))]


def dump_files(steps, make=pool):
    files = {}
    for step in steps:
        records = make(step)
        files[f"pool-{frame_of(step)}.bin"] = b"".join(records)
        files[f"pool-{frame_of(step)}.json"] = json.dumps({
            "step": step, "alive": len(records), "capacity": 4096, "spawned": step, "dropped": 0, "died": 0, "frame": frame_of(step),
            "emitter_words": emitter_words(), "params_words": [0] * 64}).encode()
    return files


def cli_files(steps, make=pool, drop=()):
    return {f"pool-s{step}.bin": b"".join(make(step)) for step in steps if step not in drop}


def check_line(step, alive, verdict="PASS", state=None):
    state = state if state is not None else f"state ok ({alive} skipped: depth collision)"
    return f"PARTICLES frame {frame_of(step)} step {step} | count ok | order ok | drops ok | {state} | {verdict}\n"


def log_of(lines, exit_code=0, failures=0, pipelines=PIPELINES, extra="", summary=True):
    text = "".join(lines)
    if summary:
        text += f"PARTICLES checks {len(lines)} | failures {failures} | {'PASS' if failures == 0 else 'FAIL'}\n"
    return text + extra + pipelines + f"EXIT {exit_code}\n"


def standard_lines(steps=STEPS, make=pool):
    return [check_line(step, len(make(step))) for step in steps]


def report_of(checks=len(STEPS), collided=5, allocations=0, deferred=0, capabilities=None, overflow_frames=None, effective=True,
              check_failures=0):
    report = {"particles": {"checks": checks, "check_failures": check_failures, "collided_total": collided,
                            "deferred_frames_total": deferred, "effective": effective},
              "gpu_allocations": allocations}
    if capabilities is not None:
        report["hardware"] = {"effective_capabilities": capabilities}
    if overflow_frames is not None:
        report["meshlets"] = {"overflow_frames": overflow_frames}
    return report


class CollisionCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-collision-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.renderer = self.tmp / "fake-renderer"
        self.renderer.write_text(FAKE_RENDERER)
        os.chmod(self.renderer, 0o755)
        self.cli = self.tmp / "particle_resim_cli"
        self.cli.write_text(FAKE_CLI)
        os.chmod(self.cli, 0o755)
        self.outdir = self.tmp / "out"
        self.stdout = self.stderr = ""

    # --- staging ---------------------------------------------------------------------------------------------------------------
    def stage_run(self, where, log, exit_code, report=None, dump=None, graph=None):
        folder = self.tmp / where
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()
        (folder / "log.txt").write_text(log)
        (folder / "exit.txt").write_text(str(exit_code))
        if report is not None:
            (folder / "report.json").write_text(json.dumps(report))
        if dump is not None:
            (folder / "dump").mkdir()
            for name, data in dump.items():
                (folder / "dump" / name).write_bytes(data)
        if graph is not None:
            (folder / "graph.dot").write_text(graph)

    def stage_cli(self, files, files_e1=None, last=None, totals=True, exit_code=0):
        for name, content in (("cli-set", files), ("cli-set-e1", files_e1)):
            folder = self.tmp / name
            shutil.rmtree(folder, ignore_errors=True)
            if content is not None:
                folder.mkdir()
                for file_name, data in content.items():
                    (folder / file_name).write_bytes(data)
        if totals:
            (self.tmp / "cli-totals.txt").write_text(f"TOTALS steps {last} capacity 4096 alive 5 spawned 14 dropped 0 died 9\n")
        elif (self.tmp / "cli-totals.txt").exists():
            (self.tmp / "cli-totals.txt").unlink()
        (self.tmp / "cli-exit.txt").write_text(str(exit_code))

    def stage_par3(self, gpu=pool, cli=pool, cli_e1=None, steps=STEPS, lines=None, exit_code=0, failures=0, report=None, cli_drop=(),
                   extra="", pipelines=PIPELINES, mutate=None, summary=True):
        lines = standard_lines(steps, gpu) if lines is None else lines
        report = report_of(checks=len(lines)) if report is None else report
        files = dump_files(steps, gpu)
        if mutate:
            mutate(files)
        self.stage_run("run", log_of(lines, exit_code, failures, pipelines, extra, summary), exit_code, report, files)
        self.stage_cli(cli_files(steps, cli, cli_drop), cli_files(steps, cli_e1) if cli_e1 else None, last=steps[-1])

    def stage_offscreen(self, y120=-0.4, flags=0, collided=0):
        lines = [check_line(step, 2) for step in OFF_STEPS]
        self.stage_run("run", log_of(lines), 0, report_of(checks=2, collided=collided), dump_files(OFF_STEPS, lambda s: off_pool(s, y120, flags)))

    def stage_identity(self, run_make=pool, base_make=pool, drop_from_run=(), exit_code=0, pipelines=PIPELINES):
        lines = standard_lines()
        for where, make in (("base", base_make), ("run", run_make)):
            files = dump_files(STEPS, make)
            for name in drop_from_run if where == "run" else ():
                del files[name]
            self.stage_run(where, log_of(lines, 0, 0, pipelines), exit_code, report_of(), files)

    # --- running ---------------------------------------------------------------------------------------------------------------
    def run_case(self, rig, control=None, patched_run=None, binary=None):
        argv = [str(binary or self.renderer), str(self.outdir), rig] + (["--control", control] if control else [])
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            if patched_run is None:
                code = backend.main(argv)
            else:
                with mock.patch.object(backend.subprocess, "run", patched_run):
                    code = backend.main(argv)
        self.stdout, self.stderr = out.getvalue(), err.getvalue()
        return code

    def summary(self):
        return json.loads((self.outdir / "summary.json").read_text())

    def assert_verdict(self, code, expected):
        self.assertEqual(code, expected, self.stdout + self.stderr)
        self.assertEqual(self.summary()["exit"], expected)

    def calls(self):
        return [line.split() for line in (self.tmp / "calls.txt").read_text().splitlines()]

    def cli_calls(self):
        path = self.tmp / "cli-calls.txt"
        return [line.split() for line in path.read_text().splitlines()] if path.exists() else []

    # --- the command -----------------------------------------------------------------------------------------------------------
    def test_command_of_every_rig_and_control(self):
        for rig in SHAPE:
            with self.subTest(rig=rig):
                expected = [str(self.renderer)] + expected_line(rig, self.outdir).split() + ["--report", str(self.outdir / "report.json")]
                self.assertEqual(backend.build_command(self.renderer, self.outdir, rig, None), expected)
        for rig, control in (("bounce", "restitution-1"), ("lit", "restitution-1")):
            with self.subTest(rig=rig, control=control):  # the control changes the reference only, never the renderer's command
                expected = [str(self.renderer)] + expected_line(rig, self.outdir).split() + ["--report", str(self.outdir / "report.json")]
                self.assertEqual(backend.build_command(self.renderer, self.outdir, rig, control), expected)
        expected = ([str(self.renderer)] + expected_line("offscreen", self.outdir, "onscreen").split() +
                    ["--report", str(self.outdir / "report.json")])
        self.assertEqual(backend.build_command(self.renderer, self.outdir, "offscreen", "onscreen"), expected)

    def test_rigs_of_the_backend_are_the_rigs_of_the_test(self):
        self.assertEqual(sorted(backend.RIGS), sorted(SHAPE))

    # --- PAR-3 -----------------------------------------------------------------------------------------------------------------
    def test_bounce_equal_is_met_and_the_cli_argv(self):
        self.stage_par3()
        self.assert_verdict(self.run_case("bounce"), 0)
        self.assertEqual(self.calls(), [expected_line("bounce", self.outdir).split() + ["--report", str(self.outdir / "report.json")]])
        self.assertEqual(self.cli_calls(), [["--scenario", "particles-bounce", "--steps", str(STEPS[-1]), "--plane-collider", "0", "--dump",
                                             str(self.outdir / "cli"), "--dump-steps"]])
        summary = self.summary()
        self.assertEqual(summary["steps"], {"first": 1, "last": 14, "count": 14})
        self.assertAlmostEqual(summary["fall_height_m"], 3.975, places=5)
        self.assertAlmostEqual(summary["bound_m"], 0.03975, places=6)
        self.assertEqual(summary["max_error_m"], 0.0)
        self.assertEqual(summary["collided_total"], 5)
        self.assertEqual(summary["evaluated"][0], {"birthIndex": 0, "first_step": 1, "last_step": 4})
        self.assertEqual(len(summary["evaluated"]), 8)
        self.assertEqual(summary["reason"], "")
        self.assertIsNone(summary["control"])
        self.assertEqual(summary["returncode"], 0)
        self.assertEqual(len(summary["files_compared"]), 14)

    def test_every_par3_rig_is_met(self):
        for rig in ("lit", "mirrored", "temporal", "frustum"):
            with self.subTest(rig=rig):
                shutil.rmtree(self.outdir, ignore_errors=True)
                self.stage_par3()
                self.assert_verdict(self.run_case(rig), 0)
                self.assertEqual(self.cli_calls()[-1][1], SHAPE[rig][0])

    def test_error_inside_and_outside_the_bound(self):
        self.stage_par3(gpu=lambda s: pool(s, dx=0.0397))
        self.assert_verdict(self.run_case("bounce"), 0)
        self.assertAlmostEqual(self.summary()["max_error_m"], 0.0397, places=5)
        self.assertEqual(self.summary()["worst"]["birthIndex"], 3)
        shutil.rmtree(self.outdir)
        self.stage_par3(gpu=lambda s: pool(s, dx=0.0398))
        self.assert_verdict(self.run_case("bounce"), 1)
        self.assertIn("max position error", self.summary()["reason"])

    def test_different_birth_sequence_is_gate_failed(self):
        self.stage_par3(gpu=lambda s: pool(s, reverse=(s == 5)))
        self.assert_verdict(self.run_case("bounce"), 1)
        self.assertIn("step 5", self.summary()["reason"])

    def test_resting_y_below_the_tolerance_fails_bounce_only(self):
        low = lambda s: pool(s, y=SIZE - 0.0011)  # noqa: E731 - y - size = -0.0011 m, equal on both sides: only G4 sees it
        self.stage_par3(gpu=low, cli=low)
        self.assert_verdict(self.run_case("bounce"), 1)
        self.assertLess(self.summary()["min_y_m"], -0.001)
        shutil.rmtree(self.outdir)
        self.assert_verdict(self.run_case("lit"), 0)

    def test_resting_y_inside_the_tolerance_is_met(self):
        near = lambda s: pool(s, y=SIZE - 0.0009)  # noqa: E731
        self.stage_par3(gpu=near, cli=near)
        self.assert_verdict(self.run_case("bounce"), 0)

    def test_fail_line_is_gate_failed(self):
        lines = standard_lines()
        lines[4] = check_line(5, len(pool(5)), "FAIL", "state FAIL (1 of 5, first 2; 5 skipped: depth collision)")
        self.stage_par3(lines=lines, exit_code=1, failures=1)
        self.assert_verdict(self.run_case("bounce"), 1)

    def test_collided_total_zero_is_gate_failed(self):
        self.stage_par3(report=report_of(collided=0))
        self.assert_verdict(self.run_case("bounce"), 1)
        self.assertIn("collided_total", self.summary()["reason"])

    def test_state_without_the_skip_note_is_gate_failed(self):
        lines = standard_lines()
        lines[2] = check_line(3, len(pool(3)), state="state ok")
        self.stage_par3(lines=lines)
        self.assert_verdict(self.run_case("bounce"), 1)

    def test_report_check_counts_must_match(self):
        self.stage_par3(report=report_of(checks=3))
        self.assert_verdict(self.run_case("bounce"), 1)

    def test_death_not_observed_is_invalid(self):
        self.stage_par3(steps=STEPS[:10])
        self.assert_verdict(self.run_case("bounce"), 3)
        self.assertIn("not observed", self.summary()["reason"])

    def test_dump_of_47_bytes_is_invalid(self):
        def cut(files):
            files["pool-6.bin"] = files["pool-6.bin"][:47]
        self.stage_par3(mutate=cut)
        self.assert_verdict(self.run_case("bounce"), 3)

    def test_missing_cli_file_for_a_step_is_invalid(self):
        self.stage_par3(cli_drop=(5,))
        self.assert_verdict(self.run_case("bounce"), 3)

    def test_cli_failures_are_invalid(self):
        self.stage_par3()
        self.stage_cli(cli_files(STEPS), last=STEPS[-1], exit_code=1)
        self.assert_verdict(self.run_case("bounce"), 3)
        shutil.rmtree(self.outdir)
        self.stage_cli(cli_files(STEPS), last=STEPS[-1], totals=False)
        self.assert_verdict(self.run_case("bounce"), 3)

    def test_cli_timeout_is_invalid(self):
        self.stage_par3()
        real = subprocess.run

        def only_the_cli_hangs(command, *args, **kwargs):
            if pathlib.Path(command[0]).name == "particle_resim_cli":
                raise subprocess.TimeoutExpired(command, 30)
            return real(command, *args, **kwargs)
        self.assert_verdict(self.run_case("bounce", patched_run=only_the_cli_hangs), 3)

    def test_signal_is_invalid(self):
        self.stage_par3()
        real = subprocess.run

        def killed(*args, **kwargs):
            done = real(*args, **kwargs)  # the fake renderer really runs; only its status is replaced by a signal
            return subprocess.CompletedProcess(done.args, -6)
        self.assert_verdict(self.run_case("bounce", patched_run=killed), 3)
        self.assertEqual(self.summary()["returncode"], -6)

    def test_timeout_is_invalid(self):
        def hung(*args, **kwargs):
            raise subprocess.TimeoutExpired(args[0], 200)
        self.stage_par3()
        self.assert_verdict(self.run_case("bounce", patched_run=hung), 3)
        self.assertIsNone(self.summary()["returncode"])

    def test_exit_line_mismatch_is_invalid(self):
        self.stage_par3(lines=standard_lines())
        self.stage_run("run", log_of(standard_lines(), 1), 0, report_of(), dump_files(STEPS))
        self.assert_verdict(self.run_case("bounce"), 3)

    def test_fallback_draws_are_invalid(self):
        self.stage_par3(pipelines="PIPELINES requests 120 | hits 118 | fallbacks 3 (draws 2) | compiled 2\n")
        self.assert_verdict(self.run_case("bounce"), 3)

    def test_malformed_particles_line_is_invalid(self):
        self.stage_par3(extra="PARTICLES frame 3 garbage\n")
        self.assert_verdict(self.run_case("bounce"), 3)

    def test_exit_1_without_a_fail_line_is_invalid(self):
        self.stage_par3(exit_code=1)
        self.assert_verdict(self.run_case("bounce"), 3)

    def test_no_report_is_invalid(self):
        self.stage_par3()
        (self.tmp / "run" / "report.json").unlink()
        self.assert_verdict(self.run_case("bounce"), 3)

    def test_apple9_needs_the_effective_capability(self):
        self.stage_par3(report=report_of(capabilities="apple10"))
        self.assert_verdict(self.run_case("apple9"), 3)
        shutil.rmtree(self.outdir)
        self.stage_par3(report=report_of(capabilities="apple9"))
        self.assert_verdict(self.run_case("apple9"), 0)

    def test_overflow_rig_accepted_evidence_is_met(self):
        meshlets = "MESHLETS checks 256 | failures 256 | FAIL\n"
        self.stage_par3(exit_code=1, extra=meshlets, report=report_of(overflow_frames=256))
        self.assert_verdict(self.run_case("overflow"), 0)

    def test_overflow_rig_not_forced_is_invalid(self):
        meshlets = "MESHLETS checks 256 | failures 256 | FAIL\n"
        self.stage_par3(exit_code=1, extra=meshlets, report=report_of(overflow_frames=0))
        self.assert_verdict(self.run_case("overflow"), 3)

    def test_late_allocations_and_async_deferred_frames(self):
        self.stage_par3(report=report_of(allocations=1))
        self.assert_verdict(self.run_case("late"), 1)
        shutil.rmtree(self.outdir)
        self.stage_par3(report=report_of(allocations=0))
        self.assert_verdict(self.run_case("late"), 0)
        shutil.rmtree(self.outdir)
        self.stage_par3(report=report_of(deferred=0))
        self.assert_verdict(self.run_case("late-async"), 1)
        shutil.rmtree(self.outdir)
        self.stage_par3(report=report_of(deferred=3))
        self.assert_verdict(self.run_case("late-async"), 0)

    # --- the control restitution-1 ---------------------------------------------------------------------------------------------
    def test_control_with_the_far_reference_fails_the_gate(self):
        self.stage_par3(cli_e1=lambda s: pool(s, dx=1.0))
        self.assert_verdict(self.run_case("bounce", "restitution-1"), 1)
        self.assertEqual(self.summary()["control"], "restitution-1")
        self.assertEqual(self.cli_calls()[0][-2:], ["--restitution", "1"])
        self.assertEqual(self.cli_calls()[0][:4], ["--scenario", "particles-bounce", "--steps", "14"])

    def test_control_with_an_equal_reference_does_not_fail(self):
        self.stage_par3(cli_e1=pool)
        self.assert_verdict(self.run_case("lit", "restitution-1"), 0)

    def test_control_failing_on_the_sequence_is_invalid(self):
        self.stage_par3(gpu=lambda s: pool(s, reverse=(s == 5)), cli_e1=pool)
        self.assert_verdict(self.run_case("bounce", "restitution-1"), 3)

    def test_control_with_a_fail_line_is_invalid(self):
        lines = standard_lines()
        lines[4] = check_line(5, len(pool(5)), "FAIL", "state FAIL (1 of 5, first 2; 5 skipped: depth collision)")
        self.stage_par3(lines=lines, exit_code=1, failures=1, cli_e1=pool)
        self.assert_verdict(self.run_case("bounce", "restitution-1"), 3)

    # --- the off-screen rig and its control -----------------------------------------------------------------------------------
    def test_offscreen_met_and_its_failures(self):
        self.stage_offscreen()
        self.assert_verdict(self.run_case("offscreen"), 0)
        self.assertEqual(self.cli_calls(), [])
        shutil.rmtree(self.outdir)
        self.stage_offscreen(flags=2)
        self.assert_verdict(self.run_case("offscreen"), 1)
        shutil.rmtree(self.outdir)
        self.stage_offscreen(y120=0.3)
        self.assert_verdict(self.run_case("offscreen"), 1)
        shutil.rmtree(self.outdir)
        self.stage_offscreen(collided=1)
        self.assert_verdict(self.run_case("offscreen"), 1)

    def test_onscreen_control(self):
        self.stage_offscreen(collided=3)
        self.assert_verdict(self.run_case("offscreen", "onscreen"), 1)
        self.assertIn("onscreen=1", " ".join(self.calls()[0]))
        shutil.rmtree(self.outdir)
        self.stage_offscreen(collided=0)
        self.assert_verdict(self.run_case("offscreen", "onscreen"), 0)

    # --- the byte-identity rows ------------------------------------------------------------------------------------------------
    def test_identity_rows(self):
        for rig in ("lit-fog", "lit-async", "lit-transients"):
            with self.subTest(rig=rig):
                shutil.rmtree(self.outdir, ignore_errors=True)
                self.stage_identity()
                self.assert_verdict(self.run_case(rig), 0)
                calls = self.calls()
                self.assertEqual(calls[0], expected_line("lit", self.outdir / "base").split() + ["--report", str(self.outdir / "base" / "report.json")])
                self.assertEqual(calls[1], expected_line(rig, self.outdir).split() + ["--report", str(self.outdir / "report.json")])
                self.assertEqual(self.cli_calls(), [])
                self.tmp.joinpath("calls.txt").unlink()

    def test_identity_one_byte_different_and_missing_file(self):
        self.stage_identity(run_make=lambda s: pool(s, dx=1e-3 if s == 6 else 0.0))
        self.assert_verdict(self.run_case("lit-fog"), 1)
        shutil.rmtree(self.outdir)
        self.stage_identity(drop_from_run=("pool-9.bin",))
        self.assert_verdict(self.run_case("lit-fog"), 1)
        self.assertIn("pool-9.bin", self.summary()["reason"])

    def test_identity_invalid_base_run(self):
        self.stage_identity()
        self.stage_run("base", log_of(standard_lines(), 0, 0, "PIPELINES requests 1 | hits 1 | fallbacks 1 (draws 1) | compiled 0\n"), 0,
                       report_of(), dump_files(STEPS))
        self.assert_verdict(self.run_case("lit-fog"), 3)
        self.assertIn("base run", self.summary()["reason"])

    # --- --transparency off ---------------------------------------------------------------------------------------------------
    def stage_transparency(self, graph, effective=False, exit_code=0, lines=()):
        self.stage_run("run", log_of(list(lines), exit_code, summary=bool(lines)), exit_code, report_of(effective=effective), graph=graph)

    def test_transparency_off(self):
        self.stage_transparency('digraph { "Forward" -> "Resolve" }')
        self.assert_verdict(self.run_case("transparency-off"), 0)
        self.assertNotIn("--debug-particles", self.calls()[0])
        shutil.rmtree(self.outdir)
        self.stage_transparency('digraph { "Particle step" -> "Forward" }')
        self.assert_verdict(self.run_case("transparency-off"), 1)
        shutil.rmtree(self.outdir)
        self.stage_transparency('digraph { "Opaque depth copy" -> "Forward" }')
        self.assert_verdict(self.run_case("transparency-off"), 1)
        shutil.rmtree(self.outdir)
        self.stage_transparency("")
        self.assert_verdict(self.run_case("transparency-off"), 3)
        shutil.rmtree(self.outdir)
        self.stage_transparency('digraph { "Forward" }', effective=True)
        self.assert_verdict(self.run_case("transparency-off"), 1)

    # --- crashes ---------------------------------------------------------------------------------------------------------------
    def test_crash_of_the_renderer_start_is_invalid(self):
        def broken(*args, **kwargs):
            raise PermissionError(13, "Permission denied")
        for rig, control in (("bounce", None), ("lit", "restitution-1"), ("offscreen", "onscreen")):
            with self.subTest(rig=rig, control=control):
                shutil.rmtree(self.outdir, ignore_errors=True)
                self.assert_verdict(self.run_case(rig, control, patched_run=broken), 3)
                summary = self.summary()
                self.assertIn("PermissionError", summary["reason"])
                self.assertEqual(summary["control"], control)
                self.assertEqual(summary["rig"], rig)

    def test_failure_to_write_the_summary_is_still_invalid(self):
        self.stage_par3()
        with mock.patch.object(backend, "write_summary", side_effect=OSError(28, "No space left on device")):
            self.assertEqual(self.run_case("bounce"), 3)
        self.assertIn("cannot write summary.json", self.stderr)
        self.assertFalse((self.outdir / "summary.json").exists())

    def test_exception_after_the_run_is_invalid(self):
        self.stage_par3()
        with mock.patch.object(backend, "evaluate_par3", side_effect=RuntimeError("boom")):
            self.assert_verdict(self.run_case("bounce"), 3)
        self.assertIn("RuntimeError: boom", self.summary()["reason"])

    # --- usage -----------------------------------------------------------------------------------------------------------------
    def test_usage_errors_exit_2_without_a_run_or_summary(self):
        self.stage_par3()
        self.assertEqual(self.run_case("nonsense"), 2)
        self.assertEqual(self.run_case("bounce", "other"), 2)
        self.assertEqual(self.run_case("offscreen", "restitution-1"), 2)
        self.assertEqual(self.run_case("temporal", "restitution-1"), 2)
        self.assertEqual(self.run_case("bounce", "onscreen"), 2)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(backend.main([str(self.renderer), str(self.outdir)]), 2)
            self.assertEqual(backend.main([str(self.renderer), str(self.outdir), "bounce", "--control"]), 2)
        self.assertFalse((self.tmp / "calls.txt").exists())
        self.assertFalse((self.outdir / "summary.json").exists())

    def test_missing_cli_exits_2(self):
        self.stage_par3()
        self.cli.unlink()
        self.assertEqual(self.run_case("bounce"), 2)
        self.assertFalse((self.tmp / "calls.txt").exists())
        self.assertFalse((self.outdir / "summary.json").exists())

    def test_missing_threshold_exits_2(self):
        self.stage_par3()
        with mock.patch.dict(backend.f16_check.THRESHOLDS["gates"], {"par3": {}}):
            self.assertEqual(self.run_case("bounce"), 2)
        self.assertFalse((self.tmp / "calls.txt").exists())

    def test_the_threshold_comes_from_the_threshold_file(self):
        self.stage_par3(gpu=lambda s: pool(s, dx=0.0398))
        with mock.patch.dict(backend.f16_check.THRESHOLDS["gates"], {"par3": {"max_fraction_of_fall_height": backend.f16_check.THRESHOLDS["gates"]["par3"]["max_fraction_of_fall_height"] * 2}}):
            self.assert_verdict(self.run_case("bounce"), 0)

    # --- the wrapper (static) --------------------------------------------------------------------------------------------------
    def test_wrapper_text(self):
        text = (REPO / "tools" / "f16_particle_collision_check.sh").read_text()
        self.assertTrue(text.startswith("#!/bin/zsh"))
        self.assertIn('exec python3 -I "${0:A:h}/f16_particle_collision_check.py" "$@"', text)
        self.assertFalse(os.access(REPO / "tools" / "f16_particle_collision_check.sh", os.X_OK))


class Registry(unittest.TestCase):
    """The real registry of tools/f16_check.py with the module tools/f16_keys/34.py."""

    @classmethod
    def setUpClass(cls):
        cls.registry = backend.f16_check.load_registry()
        cls.keys = {name: spec for name, spec in cls.registry.keys.items() if spec["owner"] == "34" and spec["module"] == "34"}

    def test_fourteen_keys_owned_and_activated(self):
        self.assertEqual(len(self.keys), 14)
        for name, spec in self.keys.items():
            self.assertIn(name, self.registry.activated)
            self.assertEqual(spec["kind"], "script")
            self.assertEqual(spec["script"], "tools/f16_particle_collision_check.sh")
            self.assertIsNone(spec["scene"])
            self.assertTrue(spec["gated"])
            self.assertIn(spec["rig"], backend.RIGS)
        self.assertEqual(sorted(spec["rig"] for spec in self.keys.values()), sorted(backend.RIGS))

    def test_the_placeholder_is_retired(self):
        self.assertIn("pending:PAR-3:34", self.registry.retired)
        self.assertIn("pending:PAR-3:34", self.registry.activated)

    def test_par3_is_covered_with_the_restitution_control(self):
        par3 = {name: spec for name, spec in self.keys.items() if spec["gate"] == "PAR-3"}
        self.assertEqual(len(par3), 9)
        self.assertTrue(all(spec["threshold"] == "par3" for spec in par3.values()))
        self.assertEqual(sorted(name for name, spec in par3.items() if spec["controls"] == ["restitution-1"]),
                         ["particles-bounce", "particles-bounce-lit"])
        self.assertTrue(all(not spec["controls"] for name, spec in par3.items() if name not in ("particles-bounce", "particles-bounce-lit")))
        others = {name: spec for name, spec in self.keys.items() if spec["gate"] is None}
        self.assertEqual(len(others), 5)
        self.assertEqual(others["particles-bounce-offscreen"]["controls"], ["onscreen"])

    def test_every_control_is_defined_by_the_backend(self):
        for name, spec in self.keys.items():
            for control in spec["controls"]:
                self.assertIn(spec["rig"], backend.CONTROLS[control], name)

    def test_the_module_has_no_number_and_one_line_per_key(self):
        text = (REPO / "tools" / "f16_keys" / "34.py").read_text()
        block = text.split("# f16-keys begin")[1].split("# f16-keys end")[0]
        lines = [line for line in block.splitlines() if line.strip().startswith('"')]
        self.assertEqual(len(lines), 14)
        for line in lines:
            self.assertLess(line.index('"kind"'), line.index('"scene"'))
        self.assertEqual(backend.f16_check._numbers(backend.f16_check.load_registry().keys["particles-bounce"]), [])


class JudgedFrameFallbacks(unittest.TestCase):
    """Closure attempt 7 (WP EXCL, task 2): the late-async rig omits --pipeline-sync, so its first frame draws with the generic pipeline (F3);
    the fallback draws are judged from the first checked step (report pipelines.lastFallbackFrame), not from start-up.  Failing first:
    the start-up total condemned every such run; a fallback draw in the first checked step still fails."""

    def reason(self, last):
        command = backend.build_command("/bin/phosphor", "/tmp/x", "late-async")
        report = {"particles": {"first_step_frame": 60}, "pipelines": {"fallbackDraws": 8, "lastFallbackFrame": last}}
        return backend.invalid_reason("late-async", 200, 0, "PIPELINES requests 120 | hits 118 | fallbacks 1 (draws 8) | compiled 2\nEXIT 0\n", report, ([], [], []), command) or ""

    def test_the_first_frame_draws_pass_and_a_draw_in_a_checked_frame_fails(self):
        self.assertNotIn("fallback", self.reason(0))
        self.assertIn("fallback pipelines served", self.reason(60))
        self.assertNotIn("--pipeline-sync", backend.build_command("/bin/phosphor", "/tmp/x", "late-async"))


if __name__ == "__main__":
    unittest.main()
