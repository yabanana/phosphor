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
        self.assertEqual({
            name: check.RIGS[name] for name in ("sparse", "dense", "budget-count")}, {  # ticket 33b (brief 33b1): the variant rows are VariantRigs'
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


# --- VariantRigs (ticket 33b, brief 33b1): the thirteen rows of tools/f16_keys/33b.py ----------------------------------------------------
# The expected rows and commands are typed from the brief (item 4 and R9), never read from the backend.
OVERFLOW_TOKENS = "--debug-meshlets 1 --debug-meshlets-corrupt count"
NEW_ROWS = {
    "cap-count": {"kind": "count", "scene": "oit-partial-render/particles=1", "controls": ("skip-group",), "resolution": "1280x720",
                  "capacity": "65536", "tokens": ("--meshlet-cull", "frustum")},
    "cap-surfaces": {"kind": "cap-surfaces", "scene": "oit-partial-render/particles=1", "controls": (), "resolution": "1280x720",
                     "capacity": "65536", "tokens": ("--meshlet-cull", "frustum")},
    "cap-overflow": {"kind": "cap-surfaces", "scene": "oit-partial-render/particles=1", "controls": (), "resolution": "1280x720",
                     "capacity": "65536", "tokens": ("--meshlet-cull", "frustum", "--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"),
                     "overflow": True, "frames": 30},
    "budget-big-count": {"kind": "count", "scene": "particles-budget/n=1048576", "controls": (), "capacity": "1048576", "frames": 150},
    "budget-repeat": {"kind": "repeat", "scene": "particles-budget", "controls": ()},
    "budget-big-repeat": {"kind": "repeat", "scene": "particles-budget/n=1048576", "controls": (), "capacity": "1048576", "frames": 150},
    "sparse-overflow": {"kind": "image-variant", "scene": "particles-image-sparse", "controls": (),
                        "tokens": ("--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"), "overflow": True, "background": True},
    "sparse-apple9": {"kind": "image-variant", "scene": "particles-image-sparse", "controls": (), "tokens": ("--force-family", "apple9"),
                      "background": True},
    "sparse-rt": {"kind": "image-variant", "scene": "particles-image-sparse", "controls": (), "tokens": ("--rt", "on")},
    "sparse-async": {"kind": "image-variant", "scene": "particles-image-sparse", "controls": (), "tokens": ("--debug-async-compute",)},
    "sparse-transients": {"kind": "image-variant", "scene": "particles-image-sparse", "controls": (), "tokens": ("--debug-graph-transients",)},
    "dense-sort-off": {"kind": "image-identity", "scene": "particles-image-dense", "controls": (), "tokens": ("--particle-sort", "off")},
    "late": {"kind": "image-late", "scene": "particles-image-sparse/late=1", "controls": ()},
}
CAP_COUNTS = {"triangles_last": 3145727, "capped_triangles": 1048577, "capped_instances": 2}
LATE_ACTIVATION = "TRANSPARENCY-ACTIVATION frame 60 | allocations 6 | measured 0"
LATE_GATE = ("TRANSPARENCY-GATE held-frames 0 | applies 0 | applied-absent-frames 0 | uncovered-blend-frames 0 | activation-allocations 6")
CAP_SCENE = "oit-partial-render/particles=1"

ROUTED_RENDERER = """#!/bin/sh
here="$(dirname "$0")"
set=main
control=""
previous=""
for argument in "$@"; do
    if [ "$previous" = "--report" ]; then
        name="$(basename "$(dirname "$argument")")"
        if [ "$name" != "out" ]; then set="$name"; fi
    fi
    if [ "$argument" = "--debug-particles-corrupt" ]; then control=1; fi
    previous="$argument"
done
if [ -n "$control" ]; then set=control; fi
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

FAKE_CLI = """#!/bin/sh
here="$(dirname "$0")"
printf '%s\\n' "$@" > "$here/argv-cli.txt"
steps=""
dump=""
previous=""
for argument in "$@"; do
    case "$previous" in
        --steps) steps="$argument" ;;
        --dump) dump="$argument" ;;
    esac
    previous="$argument"
done
code="$(cat "$here/cli/exit.txt")"
if [ "$code" != "0" ]; then echo "particle_resim_cli: refused" >&2; exit "$code"; fi
mkdir -p "$dump"
cp "$here/cli/pool.bin" "$dump/pool-s$steps.bin"
echo "TOTALS steps $steps capacity 4096 alive 12 spawned 12 dropped 0 died 0"
exit 0
"""


def count_dump(frame):
    """The canned count scene (100 drawn particles, rule order, deficit 32) at another frame: frame f is step f + 1."""
    particles = [{"position": ((i % 10 - 5) * 0.1, (i // 10 - 5) * 0.1, -4.0 - 0.01 * i), "age": 0.0, "lifetime": 10.0, "size": 0.5, "slot": 0}
                 for i in range(COUNT)]
    return ref.make_dump(particles, [emitter((1.0, 1.0, 1.0), 0.5)], PARAMS, order=list(range(COUNT - 1, -1, -1)), frame=frame, step=frame + 1)


def meshlet_fail(frames):
    return f"MESHLETS checks {frames} | failures {frames} | FAIL"


def counted_canned(frame, drawn_last=COUNT, control_drawn_last=COUNT - DEFICIT, overflow=0, transparency=None):
    """The canned count run (and its skip-group control) at `frame`; `overflow` = the frames of a forced-overflow log (exit 1)."""
    files = dump_files(count_dump(frame), frame)

    def one(value):
        report = count_report(value)
        report["transparency"].update(transparency or {})
        lines = [check_line(frame, "sort ok (slices 80, control 5)", alive=COUNT)] + ([meshlet_fail(overflow)] if overflow else [])
        if overflow:
            report["meshlets"] = {"overflow_frames": overflow}
        return {"log": log_text(lines, exit_line=1 if overflow else 0), "code": 1 if overflow else 0, "report": report, "dump": files,
                "pfm": None, "snapshot": None}
    return {"main": one(drawn_last), "control": one(control_drawn_last)}


def repeat_set(image, drawn_last=COUNT, log=None):
    report = {"particles": {"sorted": True, "drawn_last": drawn_last}, "transparency": {"deferred_draws": 0}}
    return {"log": log_text((), summary="") if log is None else log, "code": 0, "report": report, "dump": None, "pfm": pfm(image), "snapshot": None}


def variant_canned(scene, engine=None, plain_engine=None, overflow=False, apple9=False):
    """The plain run (`plain`), the variant run (`main`) and the variant's background (`background`) of an image-variant row."""
    canned = image_canned(scene, engine)
    canned["plain"] = image_canned(scene, plain_engine)["main"]
    if overflow:
        canned["main"].update(code=1, log=image_log(lines=[check_line(), meshlet_fail(120)], exit_line=1))
        canned["main"]["report"]["meshlets"] = {"overflow_frames": 120}
        canned["background"].update(code=1, log=log_text([meshlet_fail(120)], summary="", exit_line=1))
        canned["background"]["report"]["meshlets"] = {"overflow_frames": 120}
    if apple9:
        canned["main"]["report"]["hardware"] = {"effective_capabilities": "apple9"}
    return canned


class IdentityScene(Scene):
    """The canned scene of a `--particle-sort off` run: SORT bit clear, the order file is the identity (pool order, nearest first)."""

    def __init__(self):
        emitters = [emitter(colour, opacity) for colour, opacity in COLOURS]
        particles = [{"position": POSITIONS[i], "age": 0.0, "lifetime": 10.0, "size": SIZES[i], "slot": i} for i in range(3)]
        self.dump = ref.make_dump(particles, emitters, dict(PARAMS, sort=False), order=[0, 1, 2], frame=FRAME, step=120)
        self.files = dump_files(self.dump, FRAME)
        self.background = np.full((HEIGHT, WIDTH, 3), 0.25)
        self.reference = ref.render(self.dump, dict(CAMERA), self.background)
        self.image = self.reference.image


def late_canned(scene, activation=(LATE_ACTIVATION,), gate=(LATE_GATE,), deferred_frames=2, pipelines=PIPELINES, cli_pool=None, cli_exit=0):
    canned = image_canned(scene)
    canned["main"]["log"] = image_log(lines=[*activation, check_line(), *gate], pipelines=pipelines)
    canned["main"]["report"] = image_report(particles={"deferred_frames_total": deferred_frames}, transparency={"deferred_draws": 1})
    canned["cli"] = {"pool_name": "pool-s120.bin", "pool": scene.files["pool-119.bin"] if cli_pool is None else cli_pool, "exit": cli_exit}
    return canned


class VariantRigs(Base):
    def setUp(self):
        super().setUp()
        self.renderer.write_text(ROUTED_RENDERER)
        self.cli = self.tmp / "particle_resim_cli"
        self.cli.write_text(FAKE_CLI)
        os.chmod(self.cli, 0o755)

    def reset(self):
        for path in self.tmp.iterdir():
            if path.name in ("fake-renderer", "particle_resim_cli"):
                continue
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink()

    def write_canned(self, name, case):
        if name != "cli":
            super().write_canned(name, case)
            return
        folder = self.tmp / "cli"
        folder.mkdir()
        (folder / "pool.bin").write_bytes(case["pool"])
        (folder / "exit.txt").write_text(str(case["exit"]))

    def facts(self):
        return self.summary()["facts"]

    def command(self, head_frames, scene, resolution, tail):
        return [str(self.renderer)] + (HEAD.format(scene=scene, resolution=resolution, frames=head_frames) + " " + tail).split()

    def out(self, *parts):
        return "/".join([str(self.outdir), *parts])

    # --- rows, constants, budgets ----------------------------------------------------------------------------------------------

    def test_the_thirteen_new_rows(self):
        self.assertEqual(len(NEW_ROWS), 13)
        self.assertEqual({name: check.RIGS[name] for name in NEW_ROWS}, NEW_ROWS)
        self.assertEqual(set(check.RIGS), set(NEW_ROWS) | {"sparse", "dense", "budget-count"})
        self.assertEqual((check.ROW_BUDGET_SECONDS, check.ROW_PROCESS_SECONDS, check.CLI_TIMEOUT_SECONDS), (260, 120, 30))
        self.assertEqual((check.CAP_TRIANGLES_LAST, check.CAP_TRIANGLES_CAPPED, check.CAP_INSTANCES_CAPPED), (3145727, 1048577, 2))
        self.assertEqual((check.LATE_FRAMES, check.LATE_WARMUP), (56, 64))

    def test_renderer_processes_get_their_row_timeout(self):
        scene = Scene()
        cases = (("cap-count", counted_canned(299), None, [120]), ("budget-count", count_canned(), None, [200]),
                 ("sparse", image_canned(scene), None, [130, 130]), ("sparse-rt", variant_canned(scene), None, [120, 120]))
        for rig, canned, control, expected in cases:
            with self.subTest(rig=rig):
                with mock.patch.object(check, "run_renderer", wraps=check.run_renderer) as spy:
                    self.assert_verdict(self.run_case(rig, canned, control=control), 0)
                self.assertEqual([call.args[3] for call in spy.call_args_list], expected)

    def test_an_exhausted_row_budget_is_invalid_and_starts_nothing(self):
        with mock.patch.object(check, "ROW_BUDGET_SECONDS", 0):
            self.assert_verdict(self.run_case("cap-count", counted_canned(299)), 3)
        self.assertIn("0 s budget", self.reason())
        self.assertEqual(self.calls(), [])
        with mock.patch.object(check, "ROW_BUDGET_SECONDS", 0):
            self.assert_verdict(self.run_case("sparse-rt", variant_canned(Scene())), 3)
        self.assertEqual(self.calls(), [])
        with mock.patch.object(check, "BUDGET_SECONDS", 0):  # the frozen rows keep their own budget constant
            self.assert_verdict(self.run_case("cap-count", counted_canned(299)), 0)

    # --- commands --------------------------------------------------------------------------------------------------------------

    def test_the_cap_commands(self):
        tail = ("--meshlet-cull frustum --particle-capacity 65536 --particle-sort on --debug-particles 300 --debug-particles-dump {out}/dump")
        for rig in ("cap-count", "cap-surfaces"):
            with self.subTest(rig=rig):
                self.assertEqual(check.count_command(self.renderer, self.outdir, rig),
                                 self.command(300, CAP_SCENE, "1280x720", tail.format(out=self.outdir) + f" --report {self.outdir}/report.json"))
        self.assertEqual(check.count_command(self.renderer, self.outdir, "cap-count", "skip-group"),
                         self.command(300, CAP_SCENE, "1280x720", tail.format(out=self.outdir)
                                      + f" --debug-particles-corrupt skip-group --report {self.outdir}/report.json"))
        self.assertEqual(check.count_command(self.renderer, self.outdir, "cap-overflow"),
                         self.command(30, CAP_SCENE, "1280x720", f"--meshlet-cull frustum {OVERFLOW_TOKENS} --particle-capacity 65536 "
                                      f"--particle-sort on --debug-particles 30 --debug-particles-dump {self.outdir}/dump "
                                      f"--report {self.outdir}/report.json"))

    def test_the_big_budget_command(self):
        self.assertEqual(check.count_command(self.renderer, self.outdir, "budget-big-count"),
                         self.command(150, "particles-budget/n=1048576", "1920x1080",
                                      f"--particle-capacity 1048576 --particle-sort on --debug-particles 150 "
                                      f"--debug-particles-dump {self.outdir}/dump --report {self.outdir}/report.json"))

    def test_the_repeat_commands(self):
        folder = self.tmp / "out" / "run-1"
        self.assertEqual(check.repeat_command(self.renderer, folder, "budget-repeat"),
                         self.command(300, "particles-budget", "1920x1080",
                                      f"--particle-capacity 65536 --particle-sort on --capture-linear {folder}/engine.pfm "
                                      f"--capture-linear-frame 299 --capture-linear-signal hdr --report {folder}/report.json"))
        self.assertEqual(check.repeat_command(self.renderer, folder, "budget-big-repeat"),
                         self.command(150, "particles-budget/n=1048576", "1920x1080",
                                      f"--particle-capacity 1048576 --particle-sort on --capture-linear {folder}/engine.pfm "
                                      f"--capture-linear-frame 149 --capture-linear-signal hdr --report {folder}/report.json"))

    def test_the_variant_commands(self):
        scene = "particles-image-sparse"
        plain = image_line(scene, self.out("plain")).split()
        inserted = {"sparse-overflow": OVERFLOW_TOKENS, "sparse-apple9": "--force-family apple9", "sparse-async": "--debug-async-compute",
                    "sparse-transients": "--debug-graph-transients"}
        for rig in ("sparse-overflow", "sparse-apple9", "sparse-rt", "sparse-async", "sparse-transients"):
            with self.subTest(rig=rig):
                self.assertEqual(check.image_command(self.renderer, self.out("plain"), rig), [str(self.renderer)] + plain)
                line = image_line(scene, self.outdir)
                line = line.replace("--rt off", "--rt on") if rig == "sparse-rt" else line.replace(" --capture-linear ", f" {inserted[rig]} --capture-linear ", 1)
                self.assertEqual(check.variant_image_command(self.renderer, self.outdir, rig), [str(self.renderer)] + line.split())
        for rig in ("sparse-overflow", "sparse-apple9"):
            with self.subTest(background=rig):
                line = background_line(scene, self.outdir).replace(" --capture-linear ", f" {inserted[rig]} --capture-linear ", 1)
                self.assertEqual(check.variant_background_command(self.renderer, self.outdir, rig), [str(self.renderer)] + line.split())

    def test_the_identity_and_late_commands(self):
        self.assertEqual(check.variant_image_command(self.renderer, self.outdir, "dense-sort-off"),
                         [str(self.renderer)] + image_line("particles-image-dense", self.outdir).replace("--particle-sort on", "--particle-sort off").split())
        self.assertEqual(check.background_command(self.renderer, self.outdir, "dense-sort-off"),
                         [str(self.renderer)] + background_line("particles-image-dense", self.outdir).split())
        late = "particles-image-sparse/late=1"
        self.assertEqual(check.late_command(self.renderer, self.outdir, "late"),
                         [str(self.renderer)] + image_line(late, self.outdir).replace("--frames 120 --warmup 0", "--frames 56 --warmup 64")
                         .replace(" --pipeline-sync", "").split())
        self.assertEqual(check.late_background_command(self.renderer, self.outdir, "late"),
                         [str(self.renderer)] + background_line(late, self.outdir).replace("--frames 120 --warmup 0", "--frames 56 --warmup 64")
                         .replace(" --pipeline-sync", "").split())

    # --- count and cap rows ----------------------------------------------------------------------------------------------------

    def test_cap_count_meets_and_its_control_fails(self):
        self.assert_verdict(self.run_case("cap-count", counted_canned(299)), 0)
        self.assertEqual(len(self.facts()["process_seconds"]), 1)
        self.assertEqual(self.summary()["drawn_last"], COUNT)
        self.assert_verdict(self.run_case("cap-count", counted_canned(299), control="skip-group"), 1)
        self.assertEqual((self.summary()["deficit"], self.summary()["drawn_last"]), (DEFICIT, COUNT - DEFICIT))
        self.assertEqual(self.recorded_argv("control"),
                         self.command(300, CAP_SCENE, "1280x720", f"--meshlet-cull frustum --particle-capacity 65536 --particle-sort on "
                                      f"--debug-particles 300 --debug-particles-dump {self.outdir}/dump --debug-particles-corrupt skip-group "
                                      f"--report {self.outdir}/report.json")[1:])
        self.assert_verdict(self.run_case("cap-count", counted_canned(299, drawn_last=COUNT - 1)), 1)

    def test_the_big_budget_count_reads_the_dump_at_frame_149(self):
        self.assert_verdict(self.run_case("budget-big-count", counted_canned(149)), 0)
        self.assertEqual(self.summary()["check_frames"], [149])
        self.assertEqual(self.summary()["reference_count"], COUNT)
        self.assert_verdict(self.run_case("budget-big-count", counted_canned(299)), 3)  # a check at the wrong frame

    def test_cap_surfaces_meets_with_the_typed_counts(self):
        self.assert_verdict(self.run_case("cap-surfaces", counted_canned(299, transparency=CAP_COUNTS)), 0)
        self.assertEqual(len(self.facts()["process_seconds"]), 1)
        self.assertEqual(self.summary()["commands"], [check.count_command(self.renderer, self.outdir, "cap-surfaces")])

    def test_cap_surfaces_names_every_differing_field(self):
        for field, wrong in (("capped_instances", 0), ("capped_triangles", 0), ("triangles_last", 4194304)):
            with self.subTest(field=field):
                self.assert_verdict(self.run_case("cap-surfaces", counted_canned(299, transparency=dict(CAP_COUNTS, **{field: wrong}))), 1)
                self.assertIn(field, self.reason())
        self.assert_verdict(self.run_case("cap-surfaces", counted_canned(299, drawn_last=COUNT - 1, transparency=CAP_COUNTS)), 1)
        self.assertIn("drawn_last", self.reason())

    def test_cap_surfaces_with_a_missing_field_is_invalid(self):
        for field in CAP_COUNTS:
            with self.subTest(field=field):
                canned = counted_canned(299, transparency=CAP_COUNTS)
                del canned["main"]["report"]["transparency"][field]
                self.assert_verdict(self.run_case("cap-surfaces", canned), 3)
                self.assertIn(field, self.reason())

    def test_cap_overflow_runs_thirty_frames_and_reads_the_dump_at_frame_29(self):
        self.assert_verdict(self.run_case("cap-overflow", counted_canned(29, overflow=30, transparency=CAP_COUNTS)), 0)
        self.assertEqual(self.summary()["check_frames"], [29])
        self.assertEqual(self.summary()["returncode"], 1)
        canned = counted_canned(29, overflow=30, transparency=CAP_COUNTS)
        canned["main"]["report"]["meshlets"]["overflow_frames"] = 300
        self.assert_verdict(self.run_case("cap-overflow", canned), 3)
        self.assertIn("overflow_frames", self.reason())
        self.assert_verdict(self.run_case("cap-overflow", counted_canned(29, transparency=CAP_COUNTS)), 3)  # exit 0: overflow not forced

    # --- repeat rows -----------------------------------------------------------------------------------------------------------

    def repeat_canned(self, image=None, other=None, drawn_last=COUNT, other_drawn_last=COUNT, other_log=None):
        image = np.full((16, 24, 3), 0.25) if image is None else image
        return {"run-1": repeat_set(image, drawn_last), "run-2": repeat_set(image if other is None else other, other_drawn_last, other_log)}

    def test_two_equal_captures_meet(self):
        typed = {"budget-repeat": ("particles-budget", 300, "65536", 299), "budget-big-repeat": ("particles-budget/n=1048576", 150, "1048576", 149)}
        for rig, (scene, frames, capacity, frame) in typed.items():
            with self.subTest(rig=rig):
                self.assert_verdict(self.run_case(rig, self.repeat_canned()), 0)
                self.assertEqual(len(self.facts()["process_seconds"]), 2)
                self.assertEqual(len(self.summary()["commands"]), 2)
                for run in ("run-1", "run-2"):
                    folder = f"{self.outdir}/{run}"
                    self.assertEqual(self.recorded_argv(run), self.command(frames, scene, "1920x1080", f"--particle-capacity {capacity} "
                                     f"--particle-sort on --capture-linear {folder}/engine.pfm --capture-linear-frame {frame} "
                                     f"--capture-linear-signal hdr --report {folder}/report.json")[1:])
                self.assertEqual(self.calls(), ["argv-run-1.txt", "argv-run-2.txt"])

    def test_differing_captures_or_counts_fail_the_gate(self):
        other = np.full((16, 24, 3), 0.25)
        other[3, 4, 1] = 0.26
        self.assert_verdict(self.run_case("budget-repeat", self.repeat_canned(other=other)), 1)
        self.assertIn("engine.pfm", self.reason())
        self.assert_verdict(self.run_case("budget-repeat", self.repeat_canned(other_drawn_last=COUNT - 1)), 1)
        self.assertIn("drawn_last", self.reason())

    def test_a_repeat_run_that_checks_is_invalid(self):
        canned = self.repeat_canned(other_log=log_text([check_line(299, "sort ok (slices 80, control 5)")], summary=""))
        self.assert_verdict(self.run_case("budget-repeat", canned), 3)
        self.assertIn("PARTICLES", self.reason())

    def test_a_repeat_run_needs_its_capture_and_an_integer_count(self):
        canned = self.repeat_canned()
        canned["run-2"]["pfm"] = None
        self.assert_verdict(self.run_case("budget-repeat", canned), 3)
        self.assertIn("engine.pfm", self.reason())
        canned = self.repeat_canned()
        canned["run-1"]["report"]["particles"]["sorted"] = False
        self.assert_verdict(self.run_case("budget-repeat", canned), 3)
        canned = self.repeat_canned()
        canned["run-1"]["report"]["particles"]["drawn_last"] = "100"
        self.assert_verdict(self.run_case("budget-repeat", canned), 3)
        self.assertIn("drawn_last", self.reason())

    # --- image-variant rows ----------------------------------------------------------------------------------------------------

    def test_identical_captures_meet_the_zero_pixel_rows(self):
        scene = Scene()
        for rig in ("sparse-rt", "sparse-async", "sparse-transients"):
            with self.subTest(rig=rig):
                self.assert_verdict(self.run_case(rig, variant_canned(scene)), 0)
                self.assertEqual((self.facts()["pixels_8bit"], self.facts()["pixels_bitwise"]), (0, 0))
                self.assertEqual(len(self.facts()["process_seconds"]), 2)
                self.assertEqual(self.calls(), ["argv-main.txt", "argv-plain.txt"])  # no background run

    def test_one_8_bit_step_fails_and_a_sub_step_difference_meets(self):
        scene = Scene()
        plain = scene.image.copy()
        plain[10, 10] = (0.5, 0.5, 0.5)
        variant = plain.copy()
        variant[10, 10] = (0.51, 0.5, 0.5)  # 8 bit 130 against 128
        self.assert_verdict(self.run_case("sparse-rt", variant_canned(scene, engine=variant, plain_engine=plain)), 1)
        self.assertEqual(self.facts()["pixels_8bit"], 1)
        variant[10, 10] = (0.5001, 0.5, 0.5)  # 8 bit 128 against 128
        self.assert_verdict(self.run_case("sparse-rt", variant_canned(scene, engine=variant, plain_engine=plain)), 0)
        self.assertEqual((self.facts()["pixels_8bit"], self.facts()["pixels_bitwise"]), (0, 1))

    def test_captures_of_another_size_are_invalid(self):
        scene = Scene()
        self.assert_verdict(self.run_case("sparse-rt", variant_canned(scene, plain_engine=np.full((80, 128, 3), 0.25))), 3)

    def test_an_invalid_plain_run_is_invalid(self):
        canned = variant_canned(Scene())
        canned["plain"]["code"] = 1
        canned["plain"]["log"] = image_log(exit_line=1)
        self.assert_verdict(self.run_case("sparse-rt", canned), 3)
        self.assertEqual(self.calls(), ["argv-plain.txt"])

    def test_sparse_overflow_meets_with_equal_dumps_and_its_own_background(self):
        scene = Scene()
        self.assert_verdict(self.run_case("sparse-overflow", variant_canned(scene, overflow=True)), 0)
        self.assertEqual(len(self.facts()["process_seconds"]), 3)
        self.assertEqual(self.calls(), ["argv-background.txt", "argv-main.txt", "argv-plain.txt"])
        self.assertEqual(self.recorded_argv("background"), [
            *background_line("particles-image-sparse", self.outdir).replace(" --capture-linear ", f" {OVERFLOW_TOKENS} --capture-linear ", 1).split()])
        self.assertTrue(self.summary()["judge"]["met"])

    def test_sparse_overflow_failures(self):
        scene = Scene()
        self.assert_verdict(self.run_case("sparse-overflow", variant_canned(scene)), 3)  # the variant exits 0: the overflow was not forced
        self.assertIn("exit 0, expected 1", self.reason())
        canned = variant_canned(scene, overflow=True)
        canned["plain"]["dump"] = dict(scene.files, **{"order-119.bin": np.asarray([0, 1, 2], dtype="<u4").tobytes()})
        self.assert_verdict(self.run_case("sparse-overflow", canned), 1)
        self.assertIn("order-119.bin", self.reason())
        canned = variant_canned(scene, overflow=True)
        canned["plain"]["report"]["particles"]["drawn_last"] = 2
        self.assert_verdict(self.run_case("sparse-overflow", canned), 1)
        self.assertIn("drawn_last", self.reason())
        canned = variant_canned(scene, engine=scene.background, overflow=True)
        self.assert_verdict(self.run_case("sparse-overflow", canned), 1)  # an engine image equal to the background is not the reference
        canned = variant_canned(scene, overflow=True)
        canned["background"].update(code=0, log=log_text((), summary=""))
        self.assert_verdict(self.run_case("sparse-overflow", canned), 3)  # the background must overflow too

    def test_sparse_apple9(self):
        scene = Scene()
        self.assert_verdict(self.run_case("sparse-apple9", variant_canned(scene)), 3)  # no hardware.effective_capabilities
        self.assertIn("effective_capabilities", self.reason())
        self.assert_verdict(self.run_case("sparse-apple9", variant_canned(scene, apple9=True)), 0)
        self.assertEqual(self.facts()["pixels_8bit"], 0)
        self.assertEqual(len(self.facts()["process_seconds"]), 3)
        canned = variant_canned(scene, engine=scene.image * 1.5, apple9=True)  # differs from the plain capture and from the reference
        self.assert_verdict(self.run_case("sparse-apple9", canned), 1)
        canned = variant_canned(scene, engine=scene.image * 1.0, plain_engine=scene.image * 1.001, apple9=True)
        self.assert_verdict(self.run_case("sparse-apple9", canned), 1)  # PAR-4 met but 8 bit differs
        self.assertGreater(self.facts()["pixels_8bit"], 0)

    # --- the identity row ------------------------------------------------------------------------------------------------------

    def identity_canned(self, scene):
        canned = image_canned(scene)
        canned["main"]["log"] = image_log(lines=[check_line(sort="sort ok (identity)")])
        canned["main"]["report"] = image_report(particles={"sorted": False})
        return canned

    def test_dense_sort_off_is_declared_not_gated(self):
        scene = IdentityScene()
        self.assert_verdict(self.run_case("dense-sort-off", self.identity_canned(scene)), 0)
        self.assertTrue(self.reason().startswith("declared"), self.reason())
        self.assertIn("not gated", self.reason())
        self.assertTrue(self.summary()["judge"]["met"])
        self.assertEqual(len(self.facts()["process_seconds"]), 2)
        # an engine image far from the reference is still declared, not failed
        canned = self.identity_canned(scene)
        canned["main"]["pfm"] = pfm(scene.background)
        self.assert_verdict(self.run_case("dense-sort-off", canned), 0)
        self.assertFalse(self.summary()["judge"]["met"])

    def test_dense_sort_off_with_a_sorted_run_is_invalid(self):
        scene = IdentityScene()
        canned = self.identity_canned(scene)
        canned["main"]["log"] = image_log(lines=[check_line()])  # a `slices K, control M` field
        self.assert_verdict(self.run_case("dense-sort-off", canned), 3)
        self.assertIn("sort field", self.reason())
        canned = self.identity_canned(scene)
        canned["main"]["report"] = image_report()  # particles.sorted true
        self.assert_verdict(self.run_case("dense-sort-off", canned), 3)

    # --- the late row ----------------------------------------------------------------------------------------------------------

    def test_late_meets_with_an_equal_cli_pool(self):
        scene = Scene()
        self.assert_verdict(self.run_case("late", late_canned(scene)), 0)
        facts = self.facts()
        self.assertEqual(facts["activation"], [[60, 6, 0]])
        self.assertEqual(facts["gate"], {"held_frames": 0, "applies": 0, "applied_absent_frames": 0, "uncovered_blend_frames": 0,
                                         "activation_allocations": 6})
        self.assertEqual(len(facts["process_seconds"]), 2)
        self.assertEqual(self.summary()["deferred_draws"], 1)
        self.assertEqual(self.recorded_argv("cli"), ["--scenario", "particles-image-sparse/late=1", "--steps", "120", "--dump", f"{self.outdir}/cli"])
        self.assertEqual(self.recorded_argv("main"), check.late_command(self.renderer, self.outdir, "late")[1:])
        self.assertEqual(self.recorded_argv("background"), check.late_background_command(self.renderer, self.outdir, "late")[1:])
        self.assertNotIn("--pipeline-sync", self.recorded_argv("main"))

    def test_late_gate_failures(self):
        scene = Scene()
        self.assert_verdict(self.run_case("late", late_canned(scene, cli_pool=bytes([scene.files["pool-119.bin"][0] ^ 1]) + scene.files["pool-119.bin"][1:])), 1)
        self.assertIn("pool", self.reason())
        self.assert_verdict(self.run_case("late", late_canned(scene, deferred_frames=0)), 1)
        self.assertIn("deferred_frames_total", self.reason())

    def test_late_invalid_runs(self):
        scene = Scene()
        canned = late_canned(scene)
        del canned["main"]["report"]["transparency"]
        self.assert_verdict(self.run_case("late", canned), 3)
        self.assertIn("deferred_draws", self.reason())
        self.assert_verdict(self.run_case("late", late_canned(scene, pipelines="PIPELINES requests 1 | hits 1 | fallbacks 1 (draws 1) | compiled 0\n")), 3)
        self.assertIn("fallback", self.reason())
        self.assert_verdict(self.run_case("late", late_canned(scene, cli_exit=2)), 3)
        self.assertIn("particle_resim_cli", self.reason())
        self.assert_verdict(self.run_case("late", late_canned(scene, activation=())), 3)
        self.assertIn("TRANSPARENCY-ACTIVATION", self.reason())
        self.assert_verdict(self.run_case("late", late_canned(scene, gate=())), 3)
        self.assertIn("TRANSPARENCY-GATE", self.reason())
        zero = LATE_GATE.replace("activation-allocations 6", "activation-allocations 0")
        self.assert_verdict(self.run_case("late", late_canned(scene, gate=(zero,))), 3)
        self.assertIn("activation-allocations", self.reason())
        self.assert_verdict(self.run_case("late", late_canned(scene, gate=(LATE_GATE, LATE_GATE))), 3)

    def test_the_cli_runs_with_the_smaller_of_its_timeout_and_the_remaining_budget(self):
        scene = Scene()
        timeouts = []

        def spy(command, *args, **kwargs):
            if str(command[0]).endswith("particle_resim_cli"):
                timeouts.append(kwargs["timeout"])
            return real_run(command, *args, **kwargs)
        real_run = subprocess.run
        with mock.patch.object(check.subprocess, "run", spy):
            self.assert_verdict(self.run_case("late", late_canned(scene)), 0)
            self.assertEqual(timeouts, [30])
            with mock.patch.object(check, "ROW_BUDGET_SECONDS", 5):
                self.assert_verdict(self.run_case("late", late_canned(scene)), 0)
        self.assertEqual(len(timeouts), 2)
        self.assertTrue(0 < timeouts[1] <= 5, timeouts)


# --- the registry facts of the thirteen keys (tools/f16_keys/33b.py, brief 33b1) ---------------------------------------------------------
NEW_KEYS = {
    "particles-cap@count": ("PAR-4b", "par4b", ["skip-group"], True, "cap-count"),
    "particles-cap@surfaces": (None, None, [], True, "cap-surfaces"),
    "particles-cap@overflow": (None, None, [], True, "cap-overflow"),
    "particles-budget/n=1048576@count": (None, None, [], True, "budget-big-count"),
    "particles-budget@repeat": (None, None, [], True, "budget-repeat"),
    "particles-budget/n=1048576@repeat": (None, None, [], True, "budget-big-repeat"),
    "particles-image-sparse@overflow": (None, None, [], True, "sparse-overflow"),
    "particles-image-sparse@apple9": (None, None, [], True, "sparse-apple9"),
    "particles-image-sparse@rt": (None, None, [], True, "sparse-rt"),
    "particles-image-sparse@async": (None, None, [], True, "sparse-async"),
    "particles-image-sparse@transients": (None, None, [], True, "sparse-transients"),
    "particles-image-dense@sort-off": (None, None, [], False, "dense-sort-off"),
    "particles-image-late": (None, None, [], True, "late"),
}


class VariantRegistry(unittest.TestCase):
    def test_the_real_registry_lists_the_thirteen_keys(self):
        registry = f16_check.load_registry()
        self.assertEqual(len(NEW_KEYS), 13)
        for name, (gate, threshold, controls, gated, rig) in NEW_KEYS.items():
            with self.subTest(key=name):
                spec = registry.keys[name]
                self.assertEqual((spec["module"], spec["owner"], spec["gate"], spec["threshold"]), ("33b", "33b", gate, threshold))
                self.assertEqual((spec["kind"], spec["controls"], spec["scene"], spec["gated"]), ("script", controls, None, gated))
                self.assertEqual((spec["script"], spec["rig"]), ("tools/f16_particle_image_check.sh", rig))
                self.assertIn(rig, check.RIGS)
                self.assertEqual(list(check.RIGS[rig]["controls"]), controls)
                self.assertEqual(f16_check.key_state(registry, name), "active")
                self.assertEqual(f16_check._numbers(spec), [])

    def test_the_keys_of_33a_are_active_and_the_placeholders_retired(self):
        registry = f16_check.load_registry()
        for name in ("particles-image-sparse", "particles-image-dense", "particles-budget@count"):
            self.assertEqual(f16_check.key_state(registry, name), "active")
        self.assertEqual(f16_check.key_state(registry, "pending:PAR-4:33b"), "retired")
        self.assertEqual(f16_check.key_state(registry, "pending:PAR-4b:33b"), "retired")
        table = f16_check.gate_table(registry)
        self.assertTrue(table["PAR-4"]["active"])
        self.assertTrue(table["PAR-4b"]["active"])

    def test_plan_mode_prints_the_active_state(self):
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-particle-image-plan-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            try:
                code = f16_check.main(["--out", str(tmp / "plan"), "--binary", "/b/phosphor", "--only", "particles-image-sparse"])
            except SystemExit as exit_:
                code = exit_.code
        self.assertEqual(code, 0, out.getvalue())
        lines = [line for line in out.getvalue().splitlines() if line.startswith("# particles-image-sparse:")]
        self.assertEqual(lines, ["# particles-image-sparse: active (ticket 33b, gate PAR-4)"])


class JudgedFrameFallbacks(unittest.TestCase):
    """Closure attempt 7 (WP EXCL, task 2): the late async-compile run omits --pipeline-sync, so its first frame draws with the generic
    pipeline (F3); the fallback draws are judged from the first judged frame (report pipelines.lastFallbackFrame), not from start-up.
    Failing first: the start-up total condemned every such run; a fallback draw in a judged frame still fails."""

    def problems(self, last, command):
        report = {"particles": {"first_step_frame": 60}, "pipelines": {"fallbackDraws": 8, "lastFallbackFrame": last}}
        return [p for p in check.process_problems(check.Result(0, "PIPELINES requests 120 | hits 118 | fallbacks 1 (draws 8) | compiled 2\nEXIT 0\n", report, tuple(command))) if "fallback" in p]

    def test_the_first_frame_draws_pass_and_a_draw_in_a_judged_frame_fails(self):
        command = check.late_command("/bin/phosphor", pathlib.Path("/tmp/x"), "late")
        self.assertNotIn("--pipeline-sync", command)
        self.assertEqual(self.problems(0, command), [])
        self.assertEqual(len(self.problems(119, command)), 1)
        self.assertEqual(len(check.process_problems(check.Result(0, "PIPELINES requests 120 | hits 118 | fallbacks 1 (draws 8) | compiled 2\nEXIT 0\n", {"pipelines": {"fallbackDraws": 8}}, tuple(command)))), 1)


if __name__ == "__main__":
    unittest.main(verbosity=1)
