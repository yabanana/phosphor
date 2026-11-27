#!/usr/bin/env python3
"""F16 ticket 33a (brief 33a1): tests of tools/f16_particle_image_check.py (the backend of the PAR-4 / PAR-4b keys) and of the key module
tools/f16_keys/33a.py.

A `fake-renderer` shell script (a temporary folder, no GPU, no lock, the wrapper is never run) records its argv, prints the canned log, copies the
canned report, dump files, PFM and snapshot folder to the paths named by the options of its command line and exits with the canned code; the
backend's `main` runs in process.  The canned set is chosen by the argv: `--particles off` serves the background set, `--debug-particles-corrupt`
the control set, everything else the main set.  The canned scene is a 256 x 160 camera at the origin looking along -z with three overlapping alpha
particles (frozen numbers of the brief, typed here); the commands of the brief are typed as literals and the backend's builders must equal them.

Run offline (also `ctest -R f16_particle_image_check_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_particle_image_check.py [Class ...]
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import f16_check  # noqa: E402
import f16_particles_reference as ref  # noqa: E402
import f16_particle_image_check as check  # noqa: E402

# --- the commands of the brief (frozen b), typed ----------------------------------------------------------------------------------------
HEAD = ("--scene procedural --bench 2 --material-scenario {scene} --render-path visibility --geometry-path mesh --rt off --shadows off "
        "--lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native --resolution {resolution} "
        "--frames {frames} --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync --transparency on")


def image_line(scene, out):
    return (HEAD.format(scene=scene, resolution="1280x720", frames=120) + " --particle-capacity 4096 --particle-sort on --debug-particles 120 "
            f"--debug-particles-dump {out}/dump --capture-linear {out}/engine.pfm --capture-linear-frame 119 --capture-linear-signal hdr "
            f"--export-reference {out}/snapshot --export-reference-frame 119 --report {out}/report.json")


def background_line(scene, out):
    return (HEAD.format(scene=scene, resolution="1280x720", frames=120) + f" --particles off --capture-linear {out}/background/engine.pfm "
            f"--capture-linear-frame 119 --capture-linear-signal hdr --report {out}/background/report.json")


def count_line(out, corrupt=False):
    return (HEAD.format(scene="particles-budget", resolution="1920x1080", frames=300) + " --particle-capacity 65536 --particle-sort on "
            f"--debug-particles 300 --debug-particles-dump {out}/dump"
            + (" --debug-particles-corrupt skip-group" if corrupt else "") + f" --report {out}/report.json")


# --- the canned scene (256 x 160, camera at the origin looking along -z, fov pi / 3, near 0.05) -------------------------------------------
WIDTH, HEIGHT, FRAME = 256, 160, 119
CAMERA = {"position": [0.0, 0.0, 0.0], "direction": [0.0, 0.0, -1.0], "up": [0.0, 1.0, 0.0], "fov_y_radians": math.pi / 3.0, "near": 0.05,
          "width": WIDTH, "height": HEIGHT}
PARAMS = {"view_row": (0.0, 0.0, -1.0, 0.0), "near": 0.05, "sort": True}
EMITTER_LIT = 4
COLOURS = (((1.0, 0.25, 0.25), 0.75), ((0.25, 1.0, 0.25), 0.625), ((0.25, 0.25, 1.0), 0.5))
POSITIONS = ((-0.72, 0.0, -4.0), (0.0, 0.0, -5.0), (1.08, 0.0, -6.0))
SIZES = (1.75, 2.25, 2.5)
TINY = (0.0866, 0.108, 0.13)
PIPELINES = "PIPELINES requests 120 | hits 118 | fallbacks 0 (draws 0) | compiled 2\n"
SORT_FIELD = "sort ok (slices 3, control 2)"


def emitter(colour, opacity, flags=0):
    return {"color_start": (*colour, opacity), "color_end": (*colour, opacity), "size_start": 1.0, "size_end": 1.0, "flags": flags}


def dump_files(dump, frame):
    """pool-<f>.bin / .json and order-<f>.bin in the engine form."""
    info = {"frame": frame, "step": dump["step"], "alive": dump["alive"], "capacity": 4096,
            "emitter_words": [[int(w) for w in words] for words in dump["emitters"]], "params_words": [int(w) for w in dump["params"]]}
    files = {f"pool-{frame}.bin": dump["pool"].tobytes(), f"pool-{frame}.json": json.dumps(info).encode()}
    if dump["order"] is not None:
        files[f"order-{frame}.bin"] = np.asarray(dump["order"], dtype="<u4").tobytes()
    return files


def pfm(image):
    image = np.asarray(image)
    return b"PF\n%d %d\n-1.0\n" % (image.shape[1], image.shape[0]) + np.ascontiguousarray(image[::-1], dtype="<f4").tobytes()


def scene_json():
    camera = dict(CAMERA, projection="perspective_reverse_z_infinite")
    return json.dumps({"schema": 1, "linear": True, "camera": camera})


class Scene:
    """Three overlapping alpha particles.  Pool order nearest FIRST (draw order [2, 1, 0]); `reverse` puts them in pool order far ... near with
    the identity order file; `lit` makes every emitter lit (the reference refuses it); `sizes` change the radii."""

    def __init__(self, sizes=SIZES, reverse=False, lit=False):
        emitters = [emitter(colour, opacity, EMITTER_LIT if lit else 0) for colour, opacity in COLOURS]
        particles = [{"position": POSITIONS[i], "age": 0.0, "lifetime": 10.0, "size": sizes[i], "slot": i} for i in range(3)]
        if reverse:
            particles = particles[::-1]
        self.dump = ref.make_dump(particles, emitters, PARAMS, order=[0, 1, 2] if reverse else [2, 1, 0], frame=FRAME, step=120)
        self.files = dump_files(self.dump, FRAME)
        self.background = np.full((HEIGHT, WIDTH, 3), 0.25)
        self.reference = None if lit else ref.render(self.dump, dict(CAMERA), self.background)
        self.image = None if lit else self.reference.image


def check_line(frame=FRAME, sort=SORT_FIELD, verdict="PASS", alive=3):
    parts = [f"PARTICLES frame {frame} step {frame + 1}", f"count ok (alive {alive})", "order ok", "drops ok", "state ok"]
    if sort:
        parts.append(sort)
    return " | ".join(parts + [verdict])


def log_text(lines=(), summary="PARTICLES checks 1 | failures 0 | PASS", pipelines=PIPELINES, exit_line=0):
    return "".join(line + "\n" for line in lines) + (summary + "\n" if summary else "") + pipelines + f"EXIT {exit_line}\n"


def image_log(**over):
    lines = over.pop("lines", [check_line()])
    return log_text(lines, **over)


def image_report(**over):
    particles = {"checks": 1, "check_failures": 0, "sorted": True, "effective": True, "drawn_last": 3}
    particles.update(over.pop("particles", {}))
    report = {"particles": particles, "transparency": {"deferred_draws": 0}}
    report.update(over)
    return report


def background_set(scene, **over):
    case = {"log": log_text((), summary=""), "code": 0, "report": {"particles": {"effective": False}}, "dump": None, "pfm": pfm(scene.background),
            "snapshot": None}
    case.update(over)
    return case


def image_canned(scene, engine=None):
    engine = scene.image if engine is None else engine
    return {"main": {"log": image_log(), "code": 0, "report": image_report(), "dump": scene.files, "pfm": pfm(engine), "snapshot": scene_json()},
            "background": background_set(scene)}


# --- the canned count scene: 100 drawn particles, order [99 ... 0] (the rule's order), the first 32 entries are drawn -> deficit 32 ---------
COUNT, DEFICIT = 100, 32


def count_scene():
    particles = [{"position": ((i % 10 - 5) * 0.1, (i // 10 - 5) * 0.1, -4.0 - 0.01 * i), "age": 0.0, "lifetime": 10.0, "size": 0.5, "slot": 0}
                 for i in range(COUNT)]
    return ref.make_dump(particles, [emitter((1.0, 1.0, 1.0), 0.5)], PARAMS, order=list(range(COUNT - 1, -1, -1)), frame=299, step=300)


def count_log(**over):
    lines = over.pop("lines", [check_line(299, "sort ok (slices 80, control 5)", alive=COUNT)])
    return log_text(lines, **over)


def count_report(drawn_last):
    report = image_report(particles={"drawn_last": drawn_last})
    if drawn_last is None:
        del report["particles"]["drawn_last"]
    return report


def count_canned(drawn_last=COUNT, control_drawn_last=COUNT - DEFICIT, dump=None):
    files = dump_files(count_scene() if dump is None else dump, 299)
    return {"main": {"log": count_log(), "code": 0, "report": count_report(drawn_last), "dump": files, "pfm": None, "snapshot": None},
            "control": {"log": count_log(), "code": 0, "report": count_report(control_drawn_last), "dump": files, "pfm": None, "snapshot": None}}


FAKE_RENDERER = """#!/bin/sh
here="$(dirname "$0")"
set=main
previous=""
for argument in "$@"; do
    if [ "$previous" = "--particles" ] && [ "$argument" = "off" ]; then set=background; fi
    if [ "$argument" = "--debug-particles-corrupt" ]; then set=control; fi
    previous="$argument"
done
printf '%s\\n' "$@" > "$here/argv-$set.txt"
cat "$here/$set/log.txt"
previous=""
for argument in "$@"; do
    case "$previous" in
        --report)
            if [ -f "$here/$set/report.json" ]; then cp "$here/$set/report.json" "$argument"; fi ;;
        --debug-particles-dump)
            if [ -d "$here/$set/dump" ]; then mkdir -p "$argument"; cp "$here/$set/dump/"* "$argument/"; fi ;;
        --capture-linear)
            if [ -f "$here/$set/engine.pfm" ]; then mkdir -p "$(dirname "$argument")"; cp "$here/$set/engine.pfm" "$argument"; fi ;;
        --export-reference)
            if [ -d "$here/$set/snapshot" ]; then cp -R "$here/$set/snapshot" "$argument"; fi ;;
    esac
    previous="$argument"
done
exit "$(cat "$here/$set/exit.txt")"
"""


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-particle-image-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.renderer = self.tmp / "fake-renderer"
        self.renderer.write_text(FAKE_RENDERER)
        os.chmod(self.renderer, 0o755)
        self.outdir = self.tmp / "out"
        self.stdout = self.stderr = ""

    def reset(self):
        for name in ("main", "background", "control", "out"):
            shutil.rmtree(self.tmp / name, ignore_errors=True)
        for name in ("main", "background", "control"):
            (self.tmp / f"argv-{name}.txt").unlink(missing_ok=True)

    def write_canned(self, name, case):
        folder = self.tmp / name
        folder.mkdir(parents=True)
        (folder / "log.txt").write_text(case["log"])
        (folder / "exit.txt").write_text(str(case["code"]))
        if case["report"] is not None:
            (folder / "report.json").write_text(json.dumps(case["report"]))
        if case["dump"]:
            (folder / "dump").mkdir()
            for filename, data in case["dump"].items():
                (folder / "dump" / filename).write_bytes(data)
        if case["pfm"] is not None:
            (folder / "engine.pfm").write_bytes(case["pfm"])
        if case["snapshot"] is not None:
            (folder / "snapshot").mkdir()
            (folder / "snapshot" / "scene.json").write_text(case["snapshot"])

    def run_case(self, rig, canned, control=None, patched_run=None, arguments=None, busy=(), patched_write=None):
        """main([...]) in process on the canned sets (`main`, `background`, `control`), the GPU lock patched to `busy` (no process)."""
        self.reset()
        for name, case in canned.items():
            self.write_canned(name, case)
        argv = arguments
        if argv is None:
            argv = [str(self.renderer), str(self.outdir), rig] + (["--control", control] if control else [])
        out, err = io.StringIO(), io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(out))
            stack.enter_context(contextlib.redirect_stderr(err))
            stack.enter_context(mock.patch.object(check.gpu_lock, "running_gpu_processes", return_value=list(busy)))
            if patched_run is not None:
                stack.enter_context(mock.patch.object(check.subprocess, "run", patched_run))
            if patched_write is not None:
                stack.enter_context(mock.patch.object(check, "write_summary", patched_write))
            code = check.main(argv)
        self.stdout, self.stderr = out.getvalue(), err.getvalue()
        return code

    def summary(self):
        return json.loads((self.outdir / "summary.json").read_text())

    def reason(self):
        return self.summary()["reason"]

    def assert_verdict(self, code, expected):
        detail = self.stdout + self.stderr + (self.reason() if (self.outdir / "summary.json").exists() else "")
        self.assertEqual(code, expected, detail)
        self.assertEqual(self.summary()["exit"], expected)

    def recorded_argv(self, which="main"):
        return (self.tmp / f"argv-{which}.txt").read_text().splitlines()

    def calls(self):
        return sorted(path.name for path in self.tmp.glob("argv-*.txt"))

    def stderr_lines(self):
        return [line for line in self.stderr.splitlines() if line.strip()]


class Commands(Base):
    def test_the_rig_table(self):
        self.assertEqual(check.RIGS, {
            "sparse": {"kind": "image", "scene": "particles-image-sparse", "controls": ("pool-order",)},
            "dense": {"kind": "image", "scene": "particles-image-dense", "controls": ("pool-order",)},
            "budget-count": {"kind": "count", "scene": "particles-budget", "controls": ("skip-group",)}})
        self.assertEqual((check.BUDGET_SECONDS, check.RUN_TIMEOUT_SECONDS, check.COUNT_TIMEOUT_SECONDS), (280, 130, 200))

    def test_image_and_background_commands_of_every_image_rig(self):
        for rig, scene in (("sparse", "particles-image-sparse"), ("dense", "particles-image-dense")):
            with self.subTest(rig=rig):
                self.assertEqual(check.image_command(self.renderer, self.outdir, rig), [str(self.renderer)] + image_line(scene, self.outdir).split())
                self.assertEqual(check.background_command(self.renderer, self.outdir, rig),
                                 [str(self.renderer)] + background_line(scene, self.outdir).split())

    def test_count_command_and_its_control(self):
        self.assertEqual(check.count_command(self.renderer, self.outdir, "budget-count"), [str(self.renderer)] + count_line(self.outdir).split())
        self.assertEqual(check.count_command(self.renderer, self.outdir, "budget-count", "skip-group"),
                         [str(self.renderer)] + count_line(self.outdir, corrupt=True).split())


class ImageRigs(Base):
    def test_the_canned_scene_keeps_enough_pixels(self):
        scene = Scene()
        self.assertGreaterEqual(scene.reference.summary["kept_fraction"], 0.9)
        self.assertTrue(scene.reference.summary["order_matches_rule"])
        tiny = Scene(TINY)
        self.assertLess(tiny.reference.summary["kept_fraction"], 0.9)

    def test_engine_equal_to_the_reference_meets_the_gate(self):
        scene = Scene()
        for rig in ("sparse", "dense"):
            with self.subTest(rig=rig):
                self.assert_verdict(self.run_case(rig, image_canned(scene)), 0)
                summary = self.summary()
                self.assertEqual((summary["rig"], summary["control"], summary["returncode"], summary["background_returncode"]), (rig, None, 0, 0))
                self.assertEqual(summary["reason"], "")
                self.assertEqual(summary["check_frames"], [119])
                self.assertEqual(summary["drawn_last"], None)
                self.assertEqual(summary["deferred_draws"], 0)
                self.assertTrue(summary["judge"]["met"])
                self.assertEqual(summary["reference"]["drawn"], 3)
                scene_name = check.RIGS[rig]["scene"]
                self.assertEqual(summary["commands"], [[str(self.renderer)] + image_line(scene_name, self.outdir).split(),
                                                       [str(self.renderer)] + background_line(scene_name, self.outdir).split()])
                self.assertEqual(self.recorded_argv("main"), image_line(scene_name, self.outdir).split())
                self.assertEqual(self.recorded_argv("background"), background_line(scene_name, self.outdir).split())
                self.assertIn(f"particle image rig {rig}: gate met", self.stdout)

    def test_the_backend_never_creates_the_snapshot_folder_itself(self):
        # the fake `cp -R`s the canned snapshot to a path that must not exist: a pre-created folder would receive a nested copy, no scene.json
        scene = Scene()
        self.assert_verdict(self.run_case("sparse", image_canned(scene)), 0)
        self.assertTrue((self.outdir / "snapshot" / "scene.json").is_file())
        self.assertTrue((self.outdir / "background").is_dir())

    def test_an_engine_within_the_threshold_meets_it_and_one_above_fails(self):
        scene = Scene()
        self.assert_verdict(self.run_case("sparse", image_canned(scene, scene.image * 1.005)), 0)
        self.assert_verdict(self.run_case("sparse", image_canned(scene, scene.image * 1.02)), 1)
        self.assertFalse(self.reason().startswith("void"), self.reason())
        self.assertIn("gate failed", self.stdout)
        self.assertFalse(self.summary()["judge"]["met"])

    def test_an_engine_equal_to_the_background_fails_the_gate(self):
        scene = Scene()
        self.assert_verdict(self.run_case("sparse", image_canned(scene, scene.background)), 1)
        self.assertFalse(self.reason().startswith("void"), self.reason())
        self.assertGreater(self.summary()["judge"]["p99"], 0.5)

    def test_the_pool_order_control_fails_where_the_particles_overlap(self):
        scene = Scene()
        self.assert_verdict(self.run_case("sparse", image_canned(scene), control="pool-order"), 1)
        summary = self.summary()
        self.assertEqual(summary["control"], "pool-order")
        self.assertEqual(summary["reference"]["control"], "pool-order")
        self.assertFalse(summary["judge"]["met"])
        self.assertGreater(summary["judge"]["p99"], 0.2)
        self.assertEqual(len(summary["commands"]), 2)  # a control run starts both renderer processes
        self.assertIn("particle image rig sparse control pool-order: gate failed", self.stdout)

    def test_the_control_on_a_scene_whose_pool_order_is_the_draw_order_does_not_discriminate(self):
        scene = Scene(reverse=True)
        self.assert_verdict(self.run_case("sparse", image_canned(scene), control="pool-order"), 0)
        self.assertTrue(self.summary()["judge"]["met"])
        self.assertIn("did not discriminate", self.reason())

    def test_tiny_particles_are_a_void_gate_and_a_void_control(self):
        scene = Scene(TINY)
        self.assert_verdict(self.run_case("sparse", image_canned(scene)), 1)
        self.assertTrue(self.reason().startswith("void"), self.reason())
        self.assertTrue(self.summary()["judge"]["void"])
        self.assert_verdict(self.run_case("sparse", image_canned(scene), control="pool-order"), 3)
        self.assertTrue(self.reason().startswith("void"), self.reason())

    # --- invalid runs --------------------------------------------------------------------------------------------------------------

    def invalid(self, canned, expected, code=3, **options):
        self.assert_verdict(self.run_case("sparse", canned, **options), code)
        self.assertIn(expected, self.reason())
        self.assertIn("invalid run", self.stdout)

    def test_a_signal_is_invalid(self):
        def killed(command, *args, **kwargs):
            return subprocess.CompletedProcess(command, -6)
        self.invalid(image_canned(Scene()), "return code -6", patched_run=killed)

    def test_an_exit_line_that_differs_is_invalid(self):
        canned = image_canned(Scene())
        canned["main"]["log"] = image_log(exit_line=1)
        self.invalid(canned, "EXIT line")

    def test_fallback_draws_are_invalid(self):
        canned = image_canned(Scene())
        canned["main"]["log"] = image_log(pipelines="PIPELINES requests 120 | hits 118 | fallbacks 2 (draws 2) | compiled 2\n")
        self.invalid(canned, "fallback")
        canned["main"]["log"] = image_log(pipelines="")
        self.invalid(canned, "fallback")

    def test_a_missing_report_is_invalid(self):
        canned = image_canned(Scene())
        canned["main"]["report"] = None
        self.invalid(canned, "no readable report")

    def test_no_check_line_is_invalid(self):
        canned = image_canned(Scene())
        canned["main"]["log"] = image_log(lines=[], summary="PARTICLES checks 0 | failures 0 | PASS")
        self.invalid(canned, "0 PARTICLES check lines")

    def test_a_fail_check_line_is_invalid_not_a_failed_gate(self):
        canned = image_canned(Scene())
        canned["main"]["log"] = image_log(lines=[check_line(verdict="FAIL")], summary="PARTICLES checks 1 | failures 1 | FAIL", exit_line=1)
        canned["main"]["code"] = 1
        self.invalid(canned, "return code 1")
        canned["main"]["log"] = image_log(lines=[check_line(verdict="FAIL")])  # the same line with a zero exit: the verdict itself is read
        canned["main"]["code"] = 0
        self.invalid(canned, "reports FAIL")

    def test_a_check_without_a_sort_field_is_invalid(self):
        canned = image_canned(Scene())
        canned["main"]["log"] = image_log(lines=[check_line(sort=None)])
        self.invalid(canned, "sort field")
        canned["main"]["log"] = image_log(lines=[check_line(sort="sort ok (identity)")])
        self.invalid(canned, "sort field")

    def test_a_check_at_another_frame_or_a_second_check_is_invalid(self):
        canned = image_canned(Scene())
        canned["main"]["log"] = image_log(lines=[check_line(frame=59)])
        self.invalid(canned, "expected frame 119")
        canned["main"]["log"] = image_log(lines=[check_line(), check_line()])
        self.invalid(canned, "2 PARTICLES check lines")

    def test_a_malformed_check_line_is_invalid(self):
        canned = image_canned(Scene())
        canned["main"]["log"] = image_log(lines=["PARTICLES frame 119 step 120 | count ok | PASS"])
        self.invalid(canned, "malformed")

    def test_a_summary_with_a_failure_is_invalid(self):
        canned = image_canned(Scene())
        canned["main"]["log"] = image_log(summary="PARTICLES checks 1 | failures 1 | PASS")
        self.invalid(canned, "summary line")

    def test_a_report_that_disagrees_with_the_log_is_invalid(self):
        for over in ({"checks": 2}, {"check_failures": 1}, {"sorted": False}):
            with self.subTest(over=over):
                canned = image_canned(Scene())
                canned["main"]["report"] = image_report(particles=over)
                self.invalid(canned, "report particles.")

    def test_a_missing_order_file_is_invalid(self):
        canned = image_canned(Scene())
        canned["main"]["dump"] = {name: data for name, data in canned["main"]["dump"].items() if name != "order-119.bin"}
        self.invalid(canned, "order-119.bin")

    def test_a_missing_snapshot_is_invalid(self):
        canned = image_canned(Scene())
        canned["main"]["snapshot"] = None
        self.invalid(canned, "snapshot/scene.json")

    def test_a_missing_engine_pfm_is_invalid(self):
        canned = image_canned(Scene())
        canned["main"]["pfm"] = None
        self.invalid(canned, "engine.pfm")

    def test_skipped_particle_draws_are_invalid(self):
        canned = image_canned(Scene())
        canned["main"]["report"] = image_report(transparency={"deferred_draws": 3})
        self.invalid(canned, "deferred_draws")
        self.assertEqual(self.summary()["deferred_draws"], 3)
        report = image_report()
        del report["transparency"]  # an absent field is recorded as null and is not a problem
        canned["main"]["report"] = report
        self.assert_verdict(self.run_case("sparse", canned), 0)
        self.assertIsNone(self.summary()["deferred_draws"])

    def test_a_background_with_a_particles_line_is_invalid(self):
        canned = image_canned(Scene())
        canned["background"]["log"] = log_text([check_line()], summary="")
        self.invalid(canned, "background run: the background run printed a PARTICLES line")

    def test_a_background_with_effective_particles_is_invalid(self):
        canned = image_canned(Scene())
        canned["background"]["report"] = {"particles": {"effective": True}}
        self.invalid(canned, "particles.effective is true")

    def test_a_background_without_a_pfm_or_a_failing_background_is_invalid(self):
        canned = image_canned(Scene())
        canned["background"]["pfm"] = None
        self.invalid(canned, "background/engine.pfm")
        canned = image_canned(Scene())
        canned["background"]["code"] = 1
        canned["background"]["log"] = log_text((), summary="", exit_line=1)
        self.invalid(canned, "background run: return code 1")
        self.assertEqual(self.summary()["background_returncode"], 1)

    def test_a_refused_dump_is_invalid(self):
        lit = Scene(lit=True)
        canned = image_canned(Scene())
        canned["main"]["dump"] = lit.files
        self.invalid(canned, "reference refused")
        self.assertIn("lit", self.reason())

    def test_a_background_of_another_size_is_invalid(self):
        canned = image_canned(Scene())
        canned["background"]["pfm"] = pfm(np.full((80, 128, 3), 0.25))
        self.invalid(canned, "reference refused")

    def test_an_engine_image_of_another_size_is_invalid(self):
        canned = image_canned(Scene(), engine=np.full((80, 128, 3), 0.25))
        self.invalid(canned, "reference refused")

    def test_an_order_file_that_is_not_the_rule_is_invalid(self):
        scene = Scene()
        files = dict(scene.files)
        files["order-119.bin"] = np.asarray([0, 1, 2], dtype="<u4").tobytes()  # a permutation, but not ticket 32's order [2, 1, 0]
        canned = image_canned(scene)
        canned["main"]["dump"] = files
        self.invalid(canned, "not ticket 32's rule order")

    def test_a_busy_gpu_is_invalid_and_starts_nothing(self):
        self.invalid(image_canned(Scene()), "another GPU process", busy=["999 1 phosphor"])
        self.assertEqual(self.calls(), [])

    def test_an_exhausted_budget_is_invalid_and_starts_nothing(self):
        with mock.patch.object(check, "BUDGET_SECONDS", 0):
            self.invalid(image_canned(Scene()), "budget")
        self.assertEqual(self.calls(), [])


class CountRig(Base):
    def test_the_rule_of_the_count_is_exact(self):
        self.assertEqual(f16_check.THRESHOLDS["gates"]["par4b"]["count"], "exact")

    def test_drawn_last_equal_to_the_reference_count_meets_the_gate(self):
        self.assert_verdict(self.run_case("budget-count", count_canned()), 0)
        summary = self.summary()
        self.assertEqual((summary["rig"], summary["control"], summary["background_returncode"], summary["reference"], summary["judge"]),
                         ("budget-count", None, None, None, None))
        self.assertEqual((summary["drawn_last"], summary["reference_count"], summary["check_frames"]), (COUNT, COUNT, [299]))
        self.assertEqual(summary["commands"], [[str(self.renderer)] + count_line(self.outdir).split()])
        self.assertEqual(self.recorded_argv("main"), count_line(self.outdir).split())
        self.assertEqual(self.calls(), ["argv-main.txt"])

    def test_one_particle_fewer_fails_the_gate(self):
        self.assert_verdict(self.run_case("budget-count", count_canned(drawn_last=COUNT - 1)), 1)
        self.assertEqual(self.summary()["drawn_last"], COUNT - 1)
        self.assertIn("99", self.reason())

    def test_the_skip_group_control_fails_when_the_deficit_is_drawn(self):
        self.assert_verdict(self.run_case("budget-count", count_canned(), control="skip-group"), 1)
        summary = self.summary()
        self.assertEqual((summary["control"], summary["deficit"], summary["drawn_last"], summary["reference_count"]),
                         ("skip-group", DEFICIT, COUNT - DEFICIT, COUNT))
        self.assertEqual(self.recorded_argv("control"), count_line(self.outdir, corrupt=True).split())
        self.assertEqual(self.calls(), ["argv-control.txt"])

    def test_a_control_that_draws_every_particle_does_not_discriminate(self):
        self.assert_verdict(self.run_case("budget-count", count_canned(control_drawn_last=COUNT), control="skip-group"), 0)
        self.assertIn("did not discriminate", self.reason())

    def test_a_control_with_any_other_count_is_invalid(self):
        for value in (50, COUNT - DEFICIT + 1, COUNT + 1):
            with self.subTest(drawn_last=value):
                self.assert_verdict(self.run_case("budget-count", count_canned(control_drawn_last=value), control="skip-group"), 3)
                self.assertIn(str(value), self.reason())

    def test_a_control_without_a_deficit_is_invalid(self):
        # every entry of the first group of the order is culled (behind the camera): the corruption would lose nothing
        particles = [{"position": (0.0, 0.0, 4.0 if i >= 68 else -4.0 - 0.01 * i), "age": 0.0, "lifetime": 10.0, "size": 0.5, "slot": 0}
                     for i in range(COUNT)]
        dump = ref.make_dump(particles, [emitter((1.0, 1.0, 1.0), 0.5)], PARAMS, order=list(range(COUNT - 1, -1, -1)), frame=299, step=300)
        self.assert_verdict(self.run_case("budget-count", count_canned(dump=dump, drawn_last=68, control_drawn_last=68), control="skip-group"), 3)
        self.assertIn("deficit", self.reason())

    def test_a_missing_or_non_integer_drawn_last_is_invalid(self):
        for value in (None, "100", 100.0, True):
            with self.subTest(drawn_last=value):
                canned = count_canned()
                canned["main"]["report"] = count_report(value)  # None: the field is absent
                self.assert_verdict(self.run_case("budget-count", canned), 3)
                self.assertIn("drawn_last", self.reason())

    def test_the_run_rules_apply_to_the_count_run(self):
        canned = count_canned()
        canned["main"]["dump"] = {name: data for name, data in canned["main"]["dump"].items() if name != "order-299.bin"}
        self.assert_verdict(self.run_case("budget-count", canned), 3)
        self.assertIn("order-299.bin", self.reason())
        canned = count_canned()
        canned["main"]["log"] = count_log(lines=[check_line(119, "sort ok (slices 80, control 5)")])
        self.assert_verdict(self.run_case("budget-count", canned), 3)
        self.assertIn("expected frame 299", self.reason())
        canned = count_canned()
        canned["main"]["report"] = count_report(COUNT)
        canned["main"]["report"]["transparency"]["deferred_draws"] = 1
        self.assert_verdict(self.run_case("budget-count", canned), 3)
        self.assertIn("deferred_draws", self.reason())
        canned = count_canned()
        canned["main"]["log"] = count_log(pipelines="PIPELINES requests 1 | hits 1 | fallbacks 1 (draws 4) | compiled 0\n")
        self.assert_verdict(self.run_case("budget-count", canned), 3)
        self.assertIn("fallback", self.reason())

    def test_a_busy_gpu_is_invalid(self):
        self.assert_verdict(self.run_case("budget-count", count_canned(), busy=["999 1 phosphor"]), 3)
        self.assertEqual(self.calls(), [])


class Crashes(Base):
    def broken(self, error):
        def run(*args, **kwargs):
            raise error
        return run

    def cases(self):
        yield "sparse", None, lambda: image_canned(Scene())
        yield "sparse", "pool-order", lambda: image_canned(Scene())
        yield "budget-count", None, count_canned
        yield "budget-count", "skip-group", count_canned

    def test_a_crash_is_an_invalid_run_never_a_failed_gate(self):
        for error in (PermissionError("denied"), OSError("broken")):
            for rig, control, make in self.cases():
                with self.subTest(error=type(error).__name__, rig=rig, control=control):
                    self.assert_verdict(self.run_case(rig, make(), control=control, patched_run=self.broken(error)), 3)
                    self.assertIn(type(error).__name__, self.reason())
                    self.assertEqual(len(self.stderr_lines()), 1, self.stderr)
                    self.assertNotIn("Traceback", self.stderr)
                    self.assertIn("invalid run", self.stdout)

    def test_an_unwritable_summary_is_invalid(self):
        def broken_write(outdir, summary):
            raise OSError("disk full")
        for rig, control, make in self.cases():
            with self.subTest(rig=rig, control=control):
                self.assertEqual(self.run_case(rig, make(), control=control, patched_write=broken_write), 3)
                self.assertFalse((self.outdir / "summary.json").exists())
                self.assertEqual(len(self.stderr_lines()), 1, self.stderr)
                self.assertIn("summary.json", self.stderr)
                self.assertIn("disk full", self.stderr)
                self.assertNotIn("Traceback", self.stderr)
                self.assertIn("invalid run", self.stdout)

    def test_a_summary_path_that_is_a_directory_is_invalid(self):
        self.reset()
        self.write_canned("main", count_canned()["main"])
        (self.outdir / "summary.json").mkdir(parents=True)
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err), \
                mock.patch.object(check.gpu_lock, "running_gpu_processes", return_value=[]):
            code = check.main([str(self.renderer), str(self.outdir), "budget-count"])
        self.assertEqual(code, 3)
        self.assertEqual(len([line for line in err.getvalue().splitlines() if line.strip()]), 1, err.getvalue())

    def test_a_failing_run_and_an_unwritable_summary_give_one_line_with_both_reasons(self):
        def broken_write(outdir, summary):
            raise OSError("disk full")
        for rig, control, make in self.cases():
            with self.subTest(rig=rig, control=control):
                code = self.run_case(rig, make(), control=control, patched_run=self.broken(PermissionError("denied")), patched_write=broken_write)
                self.assertEqual(code, 3)
                lines = self.stderr_lines()
                self.assertEqual(len(lines), 1, self.stderr)
                self.assertIn("PermissionError", lines[0])
                self.assertIn("summary.json", lines[0])
                self.assertIn("disk full", lines[0])
                self.assertNotIn("Traceback", self.stderr)

    def test_a_malformed_report_or_dump_never_exits_1(self):
        canned = count_canned()
        canned["main"]["report"] = None
        self.assert_verdict(self.run_case("budget-count", canned), 3)
        canned = count_canned()
        canned["main"]["dump"]["pool-299.json"] = b"{not json"
        self.assert_verdict(self.run_case("budget-count", canned), 3)
        self.assertNotIn("Traceback", self.stderr)


class Usage(Base):
    def test_usage_errors_exit_2_without_a_summary(self):
        binary, out = str(self.renderer), str(self.outdir)
        cases = {"no argument": [], "one argument": [binary], "two arguments": [binary, out], "unknown rig": [binary, out, "nope"],
                 "unknown control": [binary, out, "sparse", "--control", "nope"],
                 "a control of another rig": [binary, out, "sparse", "--control", "skip-group"],
                 "a control of the count rig": [binary, out, "budget-count", "--control", "pool-order"],
                 "an extra argument": [binary, out, "sparse", "extra"], "a control without a value": [binary, out, "sparse", "--control"],
                 "a missing binary": [str(self.tmp / "absent"), out, "sparse"]}
        for name, arguments in cases.items():
            with self.subTest(case=name):
                self.assertEqual(self.run_case("sparse", {}, arguments=arguments), 2)
                self.assertFalse((self.outdir / "summary.json").exists())
                self.assertIn("usage", self.stderr)
                self.assertEqual(self.calls(), [])


KEY_NAMES = {"particles-image-sparse": ("PAR-4", "par4", "pool-order", "sparse"),
             "particles-image-dense": ("PAR-4", "par4", "pool-order", "dense"),
             "particles-budget@count": ("PAR-4b", "par4b", "skip-group", "budget-count")}
ACTIVATION = ("ACTIVATES = [" + ", ".join(repr(name) for name in (*KEY_NAMES, "pending:PAR-4:33b", "pending:PAR-4b:33b")) + "]\nKEYS = {}\n")


class Registry(unittest.TestCase):
    """The registry facts of the three keys (never the real state: pending today, active once ticket 33b's module exists)."""

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-particle-image-keys-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.folder = self.tmp / "keys"
        self.folder.mkdir()
        for path in sorted(f16_check.KEYS_DIR.glob("*.py")):
            if path.stem != "33b":
                shutil.copy(path, self.folder / path.name)

    def test_the_real_registry_lists_the_three_keys(self):
        registry = f16_check.load_registry()
        for name, (gate, threshold, control, rig) in KEY_NAMES.items():
            with self.subTest(key=name):
                spec = registry.keys[name]
                self.assertEqual((spec["module"], spec["owner"], spec["gate"], spec["threshold"]), ("33a", "33b", gate, threshold))
                self.assertEqual((spec["kind"], spec["controls"], spec["scene"], spec["gated"]), ("script", [control], None, True))
                self.assertEqual((spec["script"], spec["rig"]), ("tools/f16_particle_image_check.sh", rig))
                self.assertIn(rig, check.RIGS)
                self.assertIn(control, check.RIGS[rig]["controls"])
                self.assertEqual(f16_check._numbers(spec), [])

    def test_without_ticket_33b_the_keys_are_pending(self):
        registry = f16_check.load_registry(self.folder)
        for name in KEY_NAMES:
            self.assertEqual(f16_check.key_state(registry, name), "pending")
        table = f16_check.gate_table(registry)
        self.assertFalse(table["PAR-4"]["active"])
        self.assertFalse(table["PAR-4b"]["active"])
        self.assertNotIn("pending:PAR-4:33b", registry.retired)

    def test_a_module_of_ticket_33b_activates_the_keys_and_retires_the_placeholders(self):
        (self.folder / "33b.py").write_text(ACTIVATION)
        registry = f16_check.load_registry(self.folder)
        for name in KEY_NAMES:
            self.assertEqual(f16_check.key_state(registry, name), "active")
        self.assertEqual(f16_check.key_state(registry, "pending:PAR-4:33b"), "retired")
        self.assertEqual(f16_check.key_state(registry, "pending:PAR-4b:33b"), "retired")
        table = f16_check.gate_table(registry)
        self.assertTrue(table["PAR-4"]["active"])
        self.assertTrue(table["PAR-4b"]["active"])

    def test_the_same_activation_from_another_module_is_refused(self):
        (self.folder / "33c.py").write_text(ACTIVATION)
        with self.assertRaises(f16_check.RegistryError) as raised:
            f16_check.load_registry(self.folder)
        self.assertIn("owned by ticket 33b", str(raised.exception))

    def test_plan_mode_prints_the_pending_state_and_no_capture_line(self):
        for name, (gate, _, _, _) in KEY_NAMES.items():
            with self.subTest(key=name):
                out = io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                    try:
                        code = f16_check.main(["--out", str(self.tmp / "plan"), "--binary", "/b/phosphor", "--only", name, "--keys-dir",
                                               str(self.folder)])
                    except SystemExit as exit_:
                        code = exit_.code
                self.assertEqual(code, 0, out.getvalue())
                lines = [line for line in out.getvalue().splitlines() if line.startswith("#") or "particle_image_check" in line]
                self.assertEqual(lines, [f"# {name}: pending (ticket 33b, gate {gate})"])


class Wrapper(unittest.TestCase):
    def test_the_wrapper_is_the_uv_line_of_the_decal_wrapper_and_not_executable(self):
        path = HERE / "f16_particle_image_check.sh"
        lines = path.read_text().splitlines()
        self.assertEqual(lines[0], "#!/bin/zsh")
        self.assertIn('exec uv run --offline --no-project --python 3.13 --with numpy python -I "${0:A:h}/f16_particle_image_check.py" "$@"', lines)
        self.assertFalse(os.access(path, os.X_OK))


if __name__ == "__main__":
    unittest.main(verbosity=1)
