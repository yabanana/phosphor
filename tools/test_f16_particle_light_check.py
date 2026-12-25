#!/usr/bin/env python3
"""F16 ticket 35a (brief 35a1): tests of tools/f16_particle_light_check.py (the backend of the PAR-5 keys) and of the key module
tools/f16_keys/35a.py.

A routed fake renderer (a temporary folder, no GPU, no lock, the wrapper is never run) records its argv, prints the canned log, copies the canned
report, dump files, PFM and snapshot folder to the paths named by the options of its command line and exits with the canned code; the backend's
`main` runs in process.  The canned set is chosen by the folder of the `--report` path (`out` -> main, `out/background` -> background,
`out/run-2` -> run-2, `out/plain` -> plain).  The canned scene is the sun fixture's camera at 1280 x 720 with three lit particles on the sheet
y = 1 (x = -2.0 in the sun, -0.7 under the blocker, 1.5 in the sun); the expected commands and values are typed here from the brief and the
ticket, never read from the backend.

Run offline (also `ctest -R f16_particle_light_check_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_particle_light_check.py [Class ...]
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
import capture_run  # noqa: E402
import f16_particle_light_check as check  # noqa: E402
import particle_run  # noqa: E402
import gpu_lock  # noqa: E402

# --- the commands of the brief (item 3), typed -------------------------------------------------------------------------------------------
BASE = ("--scene procedural --bench 2 --material-scenario {scene} --render-path visibility --geometry-path mesh {lighting} --post --upscaler "
        "native --resolution 1280x720 --frames {frames} --warmup {warmup} --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync "
        "--transparency on{extra}")
SUN_LIGHTING = "--rt on --shadows rt --lighting restir --gi off --reflections off --ao off --lighting-denoise custom"
GI_LIGHTING = "--rt on --shadows off --lighting restir --gi ddgi --reflections off --ao off --lighting-denoise custom"
RT_OFF_LIGHTING = "--rt off --shadows csm --lighting legacy --gi off --reflections off --ao off --lighting-denoise custom"
GI_EXTRA = " --gi-grid 8x4x8 --gi-rays 64 --gi-probe-anchor 0.3,2.1,0.3 --gi-spacing 0.6"
OVERFLOW_EXTRA = " --debug-meshlets 1 --debug-meshlets-corrupt count"


def lit_line(scene, lighting, frames, out, extra="", warmup=0, debug=None, last=None):
    debug = frames if debug is None else debug
    last = frames - 1 if last is None else last
    return (BASE.format(scene=scene, lighting=lighting, frames=frames, warmup=warmup, extra=extra)
            + f" --particle-capacity 4096 --particle-sort on --lighting-seed 1 --debug-particles {debug} --debug-particles-dump {out}/dump "
              f"--capture-linear {out}/engine.pfm --capture-linear-frame {last} --capture-linear-signal hdr --export-reference {out}/snapshot "
              f"--export-reference-frame {last} --report {out}/report.json")


def background_line(scene, lighting, frames, out, extra="", warmup=0, last=None):
    last = frames - 1 if last is None else last
    return (BASE.format(scene=scene, lighting=lighting, frames=frames, warmup=warmup, extra=extra)
            + f" --particles off --capture-linear {out}/background/engine.pfm --capture-linear-frame {last} --capture-linear-signal hdr "
              f"--report {out}/background/report.json")


# --- the canned scene -------------------------------------------------------------------------------------------------------------------
WIDTH, HEIGHT, FRAME = 1280, 720, 119
CAMERA = {"position": [0.0, 3.5, 5.0], "direction": [0.0, -2.5, -5.0], "up": [0.0, 1.0, 0.0], "fov_y_radians": math.pi / 3.0, "near": 0.05,
          "width": WIDTH, "height": HEIGHT}
VIEW_ROW = (0.0, -0.4472135954999579, -0.894427190999916, 6.037383539249433)  # (f, -f.position) of the camera above
PARAMS = {"view_row": VIEW_ROW, "near": 0.05, "sort": True}
EMITTER_LIT = 4
FLAG_SUN_RT, FLAG_GI = 4, 8  # PARTICLE_PARAM_SUN_RT, PARTICLE_PARAM_GI (brief 35a "Frozen by brief 35a", b)
SUN_DIRECTION = (-0.19518001458970663, 0.9759000729485332, -0.09759000729485332)  # towards the sun: -normalize(0.2, -1, 0.1)
SUN_TRAVEL = (0.19518001458970663, -0.9759000729485332, 0.09759000729485332)  # the light's travel direction in scene.json
SUN_LIGHT = 0.7957747154594767  # 10 / (4 pi)
POINTS = ((-2.0, 1.0, 0.0), (-0.7, 1.0, 0.0), (1.5, 1.0, 0.0))
SUN_LIGHTS = [{"type": 0, "direction": list(SUN_TRAVEL), "color": [1.0, 1.0, 1.0], "intensity": 10.0}]
FURNACE_POINTS = ((-0.9, 1.8, 0.0), (0.0, 1.8, 0.0), (0.9, 1.8, 0.0))
FURNACE_CAMERA = {"position": [0.0, 1.8, 3.0], "direction": [0.0, 0.0, -3.0], "up": [0.0, 1.0, 0.0], "fov_y_radians": math.pi / 3.0,
                  "near": 0.05, "width": WIDTH, "height": HEIGHT}
FURNACE_VIEW_ROW = (0.0, 0.0, -1.0, 3.0)
PIPELINES = "PIPELINES requests 120 | hits 118 | fallbacks 0 (draws 0) | compiled 2\n"
SORT_FIELD = "sort ok (slices 1, control 1)"
LATE_ACTIVATION = "TRANSPARENCY-ACTIVATION frame 60 | allocations 6 | measured 0"
LATE_GATE = "TRANSPARENCY-GATE held-frames 0 | applies 0 | applied-absent-frames 0 | uncovered-blend-frames 0 | activation-allocations 6"


def emitter(colour, opacity, flags=0):
    return {"color_start": (*colour, opacity), "color_end": (*colour, opacity), "size_start": 1.0, "size_end": 1.0, "flags": flags}


def lit_dump(points=POINTS, sun=(10.0, 10.0, 10.0), direction=SUN_DIRECTION, environment=(0.0, 0.0, 0.0), flags=FLAG_SUN_RT, frame=FRAME,
             view_row=VIEW_ROW):
    """The engine dump of a lit sheet: one lit emitter (colour 0.9, opacity 0.8), radius 0.4 m, params words 24-26 / 28-30 / 32-34 and word 39."""
    particles = [{"position": point, "age": 0.0, "lifetime": 10.0, "size": 0.4, "slot": 0} for point in points]
    dump = ref.make_dump(particles, [emitter((0.9, 0.9, 0.9), 0.8, EMITTER_LIT)], dict(PARAMS, view_row=view_row), order=list(range(len(points))),
                         frame=frame, step=frame + 1)
    words = dump["params"].copy()
    floats = words.view(np.float32)
    floats[24:27] = direction
    floats[28:31] = sun
    floats[32:35] = environment
    words[39] |= flags
    return dict(dump, params=words)


def dump_files(dump, frame, records=None):
    """pool-<f>.bin / .json, order-<f>.bin (and lit-<f>.bin) in the engine form."""
    info = {"frame": frame, "step": dump["step"], "alive": dump["alive"], "capacity": 4096,
            "emitter_words": [[int(w) for w in words] for words in dump["emitters"]], "params_words": [int(w) for w in dump["params"]]}
    files = {f"pool-{frame}.bin": dump["pool"].tobytes(), f"pool-{frame}.json": json.dumps(info).encode()}
    if dump["order"] is not None:
        files[f"order-{frame}.bin"] = np.asarray(dump["order"], dtype="<u4").tobytes()
    if records is not None:
        files[f"lit-{frame}.bin"] = records
    return files


def records_bytes(light, visibility):
    return np.array([[value, value, value, seen] for value, seen in zip(light, visibility)], dtype="<f4").tobytes()


def pfm(image):
    image = np.asarray(image)
    return b"PF\n%d %d\n-1.0\n" % (image.shape[1], image.shape[0]) + np.ascontiguousarray(image[::-1], dtype="<f4").tobytes()


def scene_json(camera=CAMERA, lights=SUN_LIGHTS):
    return json.dumps({"schema": 1, "linear": True, "camera": dict(camera, projection="perspective_reverse_z_infinite"), "lights": lights})


class LitScene:
    """A lit sheet: its dump (the words of `options`), its records, the engine image of the model and the background."""

    def __init__(self, light=(SUN_LIGHT, 0.0, SUN_LIGHT), visibility=(1.0, 0.0, 1.0), points=POINTS, camera=CAMERA, lights=SUN_LIGHTS,
                 frame=FRAME, **options):
        self.frame = frame
        self.dump = lit_dump(points=points, frame=frame, **options)
        self.records = records_bytes(light, visibility)
        self.files = dump_files(self.dump, frame, self.records)
        self.background = np.full((HEIGHT, WIDTH, 3), 0.25)
        self.reference = ref.render(self.dump, dict(camera), self.background, light=np.array([[value] * 3 for value in light]))
        self.image = self.reference.image
        self.snapshot = scene_json(camera, lights)


def check_line(frame=FRAME, sort=SORT_FIELD, verdict="PASS", alive=3):
    parts = [f"PARTICLES frame {frame} step {frame + 1}", f"count ok (alive {alive})", "order ok", "drops ok", "state ok"]
    if sort:
        parts.append(sort)
    return " | ".join(parts + [verdict])


def log_text(lines=(), summary="PARTICLES checks 1 | failures 0 | PASS", pipelines=PIPELINES, exit_line=0):
    return "".join(line + "\n" for line in lines) + (summary + "\n" if summary else "") + pipelines + f"EXIT {exit_line}\n"


def lit_report(**over):
    particles = {"checks": 1, "check_failures": 0, "sorted": True, "effective": True, "drawn_last": 3}
    particles.update(over.pop("particles", {}))
    report = {"particles": particles, "transparency": {"deferred_draws": 0}, "gpu_allocations": 0}
    report.update(over)
    return report


def main_set(scene, engine=None, report=None, log=None, code=0, files=None, snapshot=None):
    return {"log": log if log is not None else log_text([check_line(scene.frame)]), "code": code, "report": report if report is not None else lit_report(),
            "dump": scene.files if files is None else files, "pfm": pfm(scene.image if engine is None else engine),
            "snapshot": scene.snapshot if snapshot is None else snapshot}


def background_set(scene, **over):
    case = {"log": log_text((), summary=""), "code": 0, "report": {"particles": {"effective": False}}, "dump": None, "pfm": pfm(scene.background),
            "snapshot": None}
    case.update(over)
    return case


def lit_canned(scene, **over):
    """The sets of a `lit` row: the run, its repeat (run-2) and the background."""
    main = main_set(scene, **over)
    return {"main": main, "run-2": dict(main), "background": background_set(scene)}


def meshlet_fail(frames):
    return f"MESHLETS checks {frames} | failures {frames} | FAIL"


def variant_canned(scene, overflow=False, **over):
    """The plain run (`plain`) and the variant run (`main`) of a `lit-variant` row (no background run)."""
    canned = {"plain": main_set(scene), "main": main_set(scene, **over)}
    if overflow:
        canned["main"].update(code=1, log=log_text([check_line(), meshlet_fail(120)], exit_line=1))
        canned["main"]["report"]["meshlets"] = {"overflow_frames": 120}
    return canned


ROUTED_RENDERER = """#!/bin/sh
here="$(dirname "$0")"
set=main
previous=""
for argument in "$@"; do
    if [ "$previous" = "--report" ]; then
        name="$(basename "$(dirname "$argument")")"
        if [ "$name" != "out" ]; then set="$name"; fi
    fi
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
echo "TOTALS steps $steps capacity 4096 alive 3 spawned 3 dropped 0 died 0"
exit 0
"""


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-particle-light-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.renderer = self.tmp / "fake-renderer"
        self.renderer.write_text(ROUTED_RENDERER)
        os.chmod(self.renderer, 0o755)
        self.cli = self.tmp / "particle_resim_cli"
        self.cli.write_text(FAKE_CLI)
        os.chmod(self.cli, 0o755)
        self.outdir = self.tmp / "out"
        self.stdout = self.stderr = ""

    def reset(self):
        for path in self.tmp.iterdir():
            if path.name in ("fake-renderer", "particle_resim_cli"):
                continue
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink()

    def write_canned(self, name, case):
        folder = self.tmp / name
        folder.mkdir(parents=True)
        if name == "cli":
            (folder / "exit.txt").write_text(str(case["exit"]))
            (folder / "pool.bin").write_bytes(case["pool"])
            return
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

    def run_case(self, rig, canned, control=None, arguments=None, busy=(), patched_run=None, patched_write=None):
        """main([...]) in process on the canned sets, the GPU lock patched to `busy` (no process)."""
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
            stack.enter_context(mock.patch.object(gpu_lock, "running_gpu_processes", return_value=list(busy)))
            if patched_run is not None:
                stack.enter_context(mock.patch.object(subprocess, "run", patched_run))
            if patched_write is not None:
                stack.enter_context(mock.patch.object(capture_run, "write_summary", patched_write))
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


class Commands(Base):
    def test_the_rig_table_names_every_key_row(self):
        self.assertEqual(sorted(check.RIGS), sorted(["sun", "gi", "sun-apple9", "gi-apple9", "sun-rt-off", "sun-atmosphere", "sun-clouds",
                                                     "sun-overflow", "sun-async", "sun-transients", "sun-late", "sun-late-async"]))
        self.assertEqual((check.ROW_BUDGET_SECONDS, check.ROW_PROCESS_SECONDS, particle_run.CLI_TIMEOUT_SECONDS), (270, 120, 30))
        self.assertEqual((check.SUN_FRAMES, check.GI_FRAMES, check.LATE_FRAMES, check.LATE_WARMUP, check.late_check_frame("sun-late")), (120, 256, 56, 64, 119))
        self.assertEqual((check.LATE_ASYNC_FRAMES, check.LATE_ASYNC_WARMUP, check.late_check_frame("sun-late-async")), (472, 128, 599))
        self.assertEqual(check.OVERFLOW_TOKENS, ("--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"))

    def test_the_sun_command_and_its_background(self):
        scene, out = "particles-lit-sun", self.outdir
        self.assertEqual(check.lit_command(self.renderer, out, "sun"), [str(self.renderer)] + lit_line(scene, SUN_LIGHTING, 120, out).split())
        self.assertEqual(check.lit_background_command(self.renderer, out, "sun"),
                         [str(self.renderer)] + background_line(scene, SUN_LIGHTING, 120, out).split())

    def test_the_furnace_command_and_its_background(self):
        scene, out = "particles-lit-gi", self.outdir
        self.assertEqual(check.lit_command(self.renderer, out, "gi"), [str(self.renderer)] + lit_line(scene, GI_LIGHTING, 256, out, GI_EXTRA).split())
        self.assertEqual(check.lit_background_command(self.renderer, out, "gi"),
                         [str(self.renderer)] + background_line(scene, GI_LIGHTING, 256, out, GI_EXTRA).split())

    def test_the_rt_off_command(self):
        scene, out = "particles-lit-sun", self.outdir
        self.assertEqual(check.lit_command(self.renderer, out, "sun-rt-off"),
                         [str(self.renderer)] + lit_line(scene, RT_OFF_LIGHTING, 120, out).split())

    def test_the_apple9_and_atmosphere_commands_add_their_tokens(self):
        scene, out = "particles-lit-sun", self.outdir
        self.assertEqual(check.lit_command(self.renderer, out, "sun-apple9"),
                         [str(self.renderer)] + lit_line(scene, SUN_LIGHTING, 120, out, " --force-family apple9").split())
        self.assertEqual(check.lit_command(self.renderer, out, "sun-atmosphere"),
                         [str(self.renderer)] + lit_line(scene, SUN_LIGHTING, 120, out, " --atmosphere on").split())
        self.assertEqual(check.lit_command(self.renderer, out, "sun-clouds"),
                         [str(self.renderer)] + lit_line(scene, SUN_LIGHTING, 120, out, " --atmosphere on --clouds on").split())

    def test_the_overflow_command(self):
        scene, out = "particles-lit-sun", self.outdir
        self.assertEqual(check.lit_command(self.renderer, out, "sun-overflow"),
                         [str(self.renderer)] + lit_line(scene, SUN_LIGHTING, 120, out, OVERFLOW_EXTRA).split())
        self.assertEqual(check.lit_background_command(self.renderer, out, "sun-overflow"),
                         [str(self.renderer)] + background_line(scene, SUN_LIGHTING, 120, out, OVERFLOW_EXTRA).split())

    def test_the_late_command_keeps_pipeline_sync_and_checks_frame_119(self):
        out = self.outdir
        expected = lit_line("particles-lit-sun/late=1", SUN_LIGHTING, 56, out, warmup=64, debug=1, last=119)
        self.assertEqual(check.late_command(self.renderer, out, "sun-late"), [str(self.renderer)] + expected.split())
        self.assertIn("--pipeline-sync", expected.split())
        tokens = expected.split()
        for option, value in (("--warmup", "64"), ("--frames", "56"), ("--debug-particles", "1"), ("--capture-linear-frame", "119"),
                              ("--export-reference-frame", "119")):
            self.assertEqual(tokens[tokens.index(option) + 1], value, option)
        self.assertEqual(check.late_background_command(self.renderer, out, "sun-late"),
                         [str(self.renderer)] + background_line("particles-lit-sun/late=1", SUN_LIGHTING, 56, out, warmup=64, last=119).split())


def sun_run_summary_commands(renderer, out, rig="sun", repeat=True):
    scene = "particles-lit-sun"
    lines = [lit_line(scene, SUN_LIGHTING, 120, out)]
    if repeat:
        lines.append(lit_line(scene, SUN_LIGHTING, 120, f"{out}/run-2"))
    lines.append(background_line(scene, SUN_LIGHTING, 120, out))
    return [[str(renderer)] + line.split() for line in lines]


def furnace_scene(environment=(0.5, 0.5, 0.5), flags=FLAG_SUN_RT | FLAG_GI):
    """The open furnace: no light, environment words, the checks at frame 255, three particles inside the probe grid."""
    return LitScene(light=(0.5, 0.5, 0.5), visibility=(1.0, 1.0, 1.0), points=FURNACE_POINTS, camera=FURNACE_CAMERA, lights=[], frame=255,
                    sun=(0.0, 0.0, 0.0), direction=(0.0, 0.0, 0.0), environment=environment, flags=flags, view_row=FURNACE_VIEW_ROW)


class Rows(Base):
    def test_a_valid_sun_run_meets_the_gate(self):
        scene = LitScene()
        self.assert_verdict(self.run_case("sun", lit_canned(scene)), 0)
        summary = self.summary()
        self.assertEqual((summary["rig"], summary["control"], summary["returncode"], summary["background_returncode"]), ("sun", None, 0, 0))
        self.assertEqual(summary["reason"], "")
        self.assertTrue(summary["judge_lit"]["met"])
        self.assertTrue(summary["judge_composite"]["met"])
        self.assertFalse(summary["judge_composite"]["void"])
        self.assertEqual(summary["acceptance"], [])
        self.assertEqual(summary["facts"]["inputs"]["source"], "fixture")
        self.assertEqual(summary["facts"]["input_problems"], [])
        self.assertEqual(len(summary["facts"]["process_seconds"]), 3)
        self.assertEqual(summary["commands"], sun_run_summary_commands(self.renderer, self.outdir))
        self.assertEqual(self.recorded_argv("main"), lit_line("particles-lit-sun", SUN_LIGHTING, 120, self.outdir).split())
        self.assertEqual(self.recorded_argv("run-2"), lit_line("particles-lit-sun", SUN_LIGHTING, 120, f"{self.outdir}/run-2").split())
        self.assertEqual(self.recorded_argv("background"), background_line("particles-lit-sun", SUN_LIGHTING, 120, self.outdir).split())
        self.assertIn("particle light rig sun: gate met", self.stdout)

    def test_a_record_off_by_ten_percent_fails_gate_a(self):
        scene = LitScene()  # the engine image is the model's: only the records are off
        files = dict(scene.files)
        files["lit-119.bin"] = records_bytes((SUN_LIGHT * 1.1, 0.0, SUN_LIGHT * 1.1), (1.0, 0.0, 1.0))
        self.assert_verdict(self.run_case("sun", lit_canned(scene, files=files)), 1)
        self.assertIn("PAR-5 (a)", self.reason())
        self.assertFalse(self.summary()["judge_lit"]["met"])

    def test_a_missing_lit_dump_is_an_invalid_run(self):
        scene = LitScene()
        files = {name: data for name, data in scene.files.items() if not name.startswith("lit-")}
        canned = lit_canned(scene, files=files)
        self.assert_verdict(self.run_case("sun", canned), 3)
        self.assertIn("lit-119.bin", self.reason())

    def test_a_second_run_with_another_capture_fails_the_gate(self):
        scene = LitScene()
        canned = lit_canned(scene)
        other = scene.image.copy()
        other[0, 0, 0] += 0.5
        canned["run-2"]["pfm"] = pfm(other)
        self.assert_verdict(self.run_case("sun", canned), 1)
        self.assertIn("engine.pfm differs", self.reason())

    def test_a_second_run_with_another_lit_dump_fails_the_gate(self):
        scene = LitScene()
        canned = lit_canned(scene)
        files = dict(scene.files)
        files["lit-119.bin"] = records_bytes((SUN_LIGHT * 1.25, 0.0, SUN_LIGHT), (1.0, 0.0, 1.0))
        canned["run-2"]["dump"] = files
        self.assert_verdict(self.run_case("sun", canned), 1)
        self.assertIn("lit-119.bin differs", self.reason())

    def test_the_control_fails_the_gate_with_one_engine_run_and_the_background(self):
        scene = LitScene()
        self.assert_verdict(self.run_case("sun", lit_canned(scene), control="lit-forced-unlit"), 1)
        self.assertEqual(self.calls(), ["argv-background.txt", "argv-main.txt"])
        self.assertEqual(self.summary()["commands"], sun_run_summary_commands(self.renderer, self.outdir, repeat=False))
        self.assertFalse(self.summary()["judge_lit"]["met"])
        self.assertIn("control", self.reason())

    def test_a_control_that_does_not_discriminate_exits_zero(self):
        scene = LitScene(light=(1.0, 1.0, 1.0), visibility=(1.0, 1.0, 1.0))
        canned = lit_canned(scene)
        # records and the composite equal to the unlit colour AND a model that is 1 everywhere: not the sun fixture, but the control must report it
        with mock.patch.object(check.ref, "light_model", return_value={"light": np.ones((3, 3)), "visibility": np.ones(3),
                                                                       "edge": np.zeros(3, dtype=bool), "sun": np.zeros(3),
                                                                       "direction": np.zeros(3), "environment": np.zeros(3)}):
            code = self.run_case("sun", canned, control="lit-forced-unlit")
        self.assert_verdict(code, 0)
        self.assertIn("did not discriminate", self.reason())

    def test_apple9_needs_the_effective_capabilities(self):
        scene = LitScene()
        canned = lit_canned(scene)
        canned["main"]["report"] = lit_report(hardware={"effective_capabilities": "apple9"})
        self.assert_verdict(self.run_case("sun-apple9", canned), 0)
        self.assertEqual(self.calls(), ["argv-background.txt", "argv-main.txt"])
        self.assert_verdict(self.run_case("sun-apple9", lit_canned(scene)), 3)
        self.assertIn("effective_capabilities", self.reason())

    def test_the_apple9_control_fails_the_gate_and_needs_the_effective_capabilities(self):  # F16 closure attempt 7
        scene = LitScene()
        canned = lit_canned(scene)
        canned["main"]["report"] = lit_report(hardware={"effective_capabilities": "apple9"})
        self.assert_verdict(self.run_case("sun-apple9", canned, control="lit-forced-unlit"), 1)
        self.assertEqual(self.calls(), ["argv-background.txt", "argv-main.txt"])
        self.assertFalse(self.summary()["judge_lit"]["met"])
        self.assertIn("control", self.reason())
        self.assert_verdict(self.run_case("sun-apple9", lit_canned(scene), control="lit-forced-unlit"), 3)
        self.assertIn("effective_capabilities", self.reason())

    def test_a_dump_sun_word_off_the_fixture_fails_the_gate_naming_the_word(self):
        scene = LitScene(sun=(10.5, 10.0, 10.0))
        self.assert_verdict(self.run_case("sun", lit_canned(scene)), 1)
        self.assertIn("word 28", self.reason())
        self.assertTrue(self.summary()["facts"]["input_problems"])

    def test_the_rt_flag_must_be_the_rows(self):
        self.assert_verdict(self.run_case("sun", lit_canned(LitScene(flags=0))), 3)
        self.assertIn("PARTICLE_PARAM_SUN_RT", self.reason())
        light = (SUN_LIGHT,) * 3
        valid = LitScene(light=light, visibility=(1.0, 1.0, 1.0), flags=0)
        self.assert_verdict(self.run_case("sun-rt-off", lit_canned(valid)), 0)
        self.assertTrue(self.summary()["judge_lit"]["met"])
        bad = LitScene(light=light, visibility=(1.0, 1.0, 1.0), flags=FLAG_SUN_RT)
        self.assert_verdict(self.run_case("sun-rt-off", lit_canned(bad)), 3)
        self.assertIn("PARTICLE_PARAM_SUN_RT", self.reason())

    def test_a_snapshot_without_a_directional_light_is_an_invalid_run(self):
        scene = LitScene(lights=[{"type": 1, "direction": [0.0, 0.0, 0.0], "color": [1.0, 1.0, 1.0], "intensity": 10.0}])
        self.assert_verdict(self.run_case("sun", lit_canned(scene)), 3)
        self.assertIn("directional", self.reason())

    def test_a_snapshot_sun_off_the_fixture_is_an_invalid_run(self):
        scene = LitScene(lights=[dict(SUN_LIGHTS[0], intensity=9.0)])
        self.assert_verdict(self.run_case("sun", lit_canned(scene)), 3)
        self.assertIn("scene.json", self.reason())

    def test_the_atmosphere_row_reads_its_inputs_from_the_dump(self):
        sun, environment = (8.0, 7.0, 6.0), (0.2, 0.3, 0.4)
        direction = (0.0, 0.7071068, -0.7071068)
        scene = LitScene(sun=sun, direction=direction, environment=environment)
        # per-channel records of the declared model (sun / (4 pi) + environment; the shadowed particle keeps the environment)
        channels =[[sun[c] / (4 * math.pi) + environment[c] for c in range(3)], [environment[c] for c in range(3)],
                    [sun[c] / (4 * math.pi) + environment[c] for c in range(3)]]
        records = np.array([channels[0] + [1.0], channels[1] + [0.0], channels[2] + [1.0]], dtype="<f4").tobytes()
        files = dict(scene.files)
        files["lit-119.bin"] = records
        image = ref.render(scene.dump, dict(CAMERA), scene.background, light=np.array(channels)).image
        canned = lit_canned(scene, files=files, engine=image)
        self.assert_verdict(self.run_case("sun-atmosphere", canned), 0)
        self.assertEqual(self.summary()["facts"]["inputs"]["source"], "dump")
        horizon = LitScene(sun=sun, direction=(0.0, 0.0, -1.0), environment=environment)
        self.assert_verdict(self.run_case("sun-atmosphere", lit_canned(horizon)), 3)
        self.assertIn("refused", self.reason())

    def test_the_furnace_run_reports_its_precheck(self):
        scene = furnace_scene()
        self.assert_verdict(self.run_case("gi", lit_canned(scene)), 0)
        summary = self.summary()
        self.assertTrue(summary["facts"]["precheck"]["ok"])
        self.assertEqual(summary["facts"]["inputs"]["source"], "fixture")
        self.assertEqual(self.recorded_argv("main")[self.recorded_argv("main").index("--frames") + 1], "256")
        self.assert_verdict(self.run_case("gi", lit_canned(scene), control="lit-forced-unlit"), 1)

    def test_a_failed_precheck_is_named_in_the_reason(self):
        scene = furnace_scene(environment=(0.25, 0.25, 0.25))
        self.assert_verdict(self.run_case("gi", lit_canned(scene)), 1)
        self.assertIn("pre-check", self.reason())
        self.assertFalse(self.summary()["facts"]["precheck"]["ok"])

    def test_the_gi_flag_is_required_on_the_furnace_only(self):
        scene = furnace_scene(flags=FLAG_SUN_RT)
        self.assert_verdict(self.run_case("gi", lit_canned(scene)), 3)
        self.assertIn("PARTICLE_PARAM_GI", self.reason())

    def test_clouds_publish_a_clean_run(self):
        scene = LitScene()
        canned = {"main": main_set(scene)}
        self.assert_verdict(self.run_case("sun-clouds", canned), 0)
        self.assertEqual(self.calls(), ["argv-main.txt"])
        self.assertTrue(any(path.endswith("engine.pfm") for path in self.summary()["facts"]["published"]))
        nan = LitScene(light=(float("nan"), 0.0, SUN_LIGHT))
        self.assert_verdict(self.run_case("sun-clouds", {"main": main_set(nan)}), 1)
        self.assertIn("finite", self.reason())
        ineffective = {"main": main_set(scene, report=lit_report(particles={"effective": False}))}
        self.assert_verdict(self.run_case("sun-clouds", ineffective), 3)


class VariantRows(Base):
    def test_overflow_meets_the_gate_when_the_dumps_are_identical(self):
        scene = LitScene()
        self.assert_verdict(self.run_case("sun-overflow", variant_canned(scene, overflow=True)), 0)
        self.assertEqual(self.calls(), ["argv-main.txt", "argv-plain.txt"])
        self.assertEqual(self.summary()["commands"][0],
                         [str(self.renderer)] + lit_line("particles-lit-sun", SUN_LIGHTING, 120, f"{self.outdir}/plain").split())

    def test_overflow_with_another_lit_dump_fails(self):
        scene = LitScene()
        canned = variant_canned(scene, overflow=True)
        files = dict(scene.files)
        files["lit-119.bin"] = records_bytes((SUN_LIGHT * 2, 0.0, SUN_LIGHT), (1.0, 0.0, 1.0))
        canned["main"]["dump"] = files
        self.assert_verdict(self.run_case("sun-overflow", canned), 1)
        self.assertIn("dump/lit-119.bin differs", self.reason())

    def test_overflow_that_never_overflowed_is_an_invalid_run(self):
        scene = LitScene()
        self.assert_verdict(self.run_case("sun-overflow", variant_canned(scene, overflow=False)), 3)

    def test_async_and_transients_compare_the_capture_and_the_lit_dump(self):
        scene = LitScene()
        for rig in ("sun-async", "sun-transients"):
            with self.subTest(rig=rig):
                self.assert_verdict(self.run_case(rig, variant_canned(scene)), 0)
                self.assertEqual(self.summary()["facts"]["pixels_8bit"], 0)
                other = scene.image.copy()
                other[100:200, 100:200] += 0.5
                self.assert_verdict(self.run_case(rig, variant_canned(scene, engine=other)), 1)
                self.assertIn("pixels differ at 8 bit", self.reason())
                files = dict(scene.files)
                files["lit-119.bin"] = records_bytes((SUN_LIGHT, 0.0, SUN_LIGHT * 1.5), (1.0, 0.0, 1.0))
                self.assert_verdict(self.run_case(rig, variant_canned(scene, files=files)), 1)
                self.assertIn("dump/lit-119.bin differs", self.reason())


def late_files(scene, first_frame=62, empty_frame=61):
    """The dumps of the late run: frame 61 (no particle yet), the first frame with particles and the check frame 119."""
    files = {}
    files.update(dump_files(scene.dump, FRAME, scene.records))
    first = lit_dump(frame=first_frame)
    files.update(dump_files(first, first_frame, scene.records))
    empty = ref.make_dump([], [emitter((0.9, 0.9, 0.9), 0.8, EMITTER_LIT)], dict(PARAMS), order=[], frame=empty_frame, step=empty_frame + 1)
    empty = dict(empty, params=first["params"])
    files.update(dump_files(empty, empty_frame, b""))
    return files


def late_canned(scene, activation=(LATE_ACTIVATION,), gate=(LATE_GATE,), report=None, cli_pool=None, cli_exit=0, files=None):
    lines = [*activation, check_line(61, sort=None, alive=0), check_line(62), check_line(FRAME), *gate]
    main = main_set(scene, log=log_text(lines, summary="PARTICLES checks 3 | failures 0 | PASS"),
                    report=report if report is not None else lit_report(particles={"checks": 3, "deferred_frames_total": 2},
                                                                        transparency={"deferred_draws": 1}),
                    files=late_files(scene) if files is None else files)
    return {"main": main, "background": background_set(scene),
            "cli": {"pool": scene.files["pool-119.bin"] if cli_pool is None else cli_pool, "exit": cli_exit}}


class LateRow(Base):
    def test_a_valid_late_run_meets_the_gate(self):
        scene = LitScene()
        self.assert_verdict(self.run_case("sun-late", late_canned(scene)), 0)
        summary = self.summary()
        facts = summary["facts"]
        self.assertEqual(facts["activation"], [[60, 6, 0]])
        self.assertEqual(facts["deferred_frames_total"], 2)
        self.assertEqual(facts["gpu_allocations"], 0)
        self.assertEqual(facts["first_lit_frame"], 62)
        self.assertEqual(facts["graph_compiles"], "not observable")
        self.assertTrue(summary["judge_lit"]["met"])
        self.assertEqual(summary["commands"][0], [str(self.renderer)] + lit_line("particles-lit-sun/late=1", SUN_LIGHTING, 56, self.outdir,
                                                                                warmup=64, debug=1, last=119).split())
        self.assertEqual(self.recorded_argv("main").count("--pipeline-sync"), 1)
        cli = (self.tmp / "argv-cli.txt").read_text().splitlines()
        self.assertEqual(cli[:4], ["--scenario", "particles-lit-sun/late=1", "--steps", "120"])

    def test_unwritten_allocations_fail_the_gate(self):
        scene = LitScene()
        self.assert_verdict(self.run_case("sun-late", late_canned(scene, report=lit_report(
            particles={"checks": 3, "deferred_frames_total": 2}, gpu_allocations=3))), 1)
        self.assertIn("gpu_allocations 3", self.reason())

    def test_no_held_frame_is_published_not_gated(self):
        # decision D9: under --pipeline-sync the run-time lit kernels are final at their request (0 held frames); the count is a fact
        scene = LitScene()
        report = lit_report(particles={"checks": 3, "deferred_frames_total": 0})
        self.assert_verdict(self.run_case("sun-late", late_canned(scene, report=report)), 0)
        self.assertEqual(self.summary()["facts"]["deferred_frames_total"], 0)

    def test_a_missing_activation_line_is_an_invalid_run(self):
        self.assert_verdict(self.run_case("sun-late", late_canned(LitScene(), activation=())), 3)
        self.assertIn("TRANSPARENCY-ACTIVATION", self.reason())

    def test_a_cli_pool_that_differs_fails_the_gate(self):
        scene = LitScene()
        pool = bytearray(scene.files["pool-119.bin"])
        pool[0] ^= 1
        self.assert_verdict(self.run_case("sun-late", late_canned(scene, cli_pool=bytes(pool))), 1)
        self.assertIn("cli/pool-s120.bin differs", self.reason())

    def test_a_first_frame_with_unwritten_records_fails_the_gate(self):
        scene = LitScene()
        files = late_files(scene)
        files["lit-62.bin"] = records_bytes((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))  # records that are not the model
        self.assert_verdict(self.run_case("sun-late", late_canned(scene, files=files)), 1)
        self.assertIn("frame 62", self.reason())

    def test_a_failed_check_line_is_an_invalid_run(self):
        scene = LitScene()
        canned = late_canned(scene)
        canned["main"]["log"] = log_text([LATE_ACTIVATION, check_line(62, verdict="FAIL"), check_line(FRAME), LATE_GATE],
                                         summary="PARTICLES checks 2 | failures 1 | FAIL")
        self.assert_verdict(self.run_case("sun-late", canned), 3)


class LateAsyncRow(Base):
    """Closure round, coverage gap D9: the late run without --pipeline-sync holds frames; its control keeps the flag and must fail the gate."""

    def setUp(self):
        super().setUp()
        # The canned dumps are those of the 56-frame late run (check frame 119): shrink the rig to that length for the verdict tests only.
        saved = {key: check.RIGS["sun-late-async"][key] for key in ("frames", "warmup")}
        self.addCleanup(check.RIGS["sun-late-async"].update, saved)

    def shrink(self):
        check.RIGS["sun-late-async"].update(frames=56, warmup=64)

    def test_the_command_drops_pipeline_sync_and_the_control_keeps_it(self):
        out = self.outdir
        expected = lit_line("particles-lit-sun/late=1", SUN_LIGHTING, 472, out, warmup=128, debug=1, last=599).split()
        self.assertIn("--pipeline-sync", expected)
        asynchronous = check.late_command(self.renderer, out, "sun-late-async")
        self.assertEqual(asynchronous, [str(self.renderer)] + [token for token in expected if token != "--pipeline-sync"])
        self.assertNotIn("--pipeline-sync", asynchronous)
        self.assertEqual(check.late_command(self.renderer, out, "sun-late-async", "pipeline-sync"), [str(self.renderer)] + expected)
        # The synchronous rig is unchanged.
        self.assertIn("--pipeline-sync", check.late_command(self.renderer, out, "sun-late"))
        for option, value in (("--warmup", "128"), ("--frames", "472"), ("--capture-linear-frame", "599"), ("--export-reference-frame", "599")):
            self.assertEqual(asynchronous[asynchronous.index(option) + 1], value, option)

    def test_a_run_that_held_frames_meets_the_gate(self):
        self.shrink()
        scene = LitScene()
        self.assert_verdict(self.run_case("sun-late-async", late_canned(scene)), 0)  # the canned report holds deferred_frames_total 2
        self.assertEqual(self.summary()["facts"]["deferred_frames_total"], 2)
        self.assertNotIn("--pipeline-sync", self.recorded_argv("main"))

    def test_a_run_that_held_no_frame_fails_the_gate(self):
        self.shrink()
        scene = LitScene()
        report = lit_report(particles={"checks": 3, "deferred_frames_total": 0})
        self.assert_verdict(self.run_case("sun-late-async", late_canned(scene, report=report)), 1)
        self.assertIn("held no frame", self.reason())

    def test_the_control_with_pipeline_sync_fails_the_gate(self):
        self.shrink()
        scene = LitScene()
        report = lit_report(particles={"checks": 3, "deferred_frames_total": 0})
        self.assert_verdict(self.run_case("sun-late-async", late_canned(scene, report=report), control="pipeline-sync"), 1)
        self.assertIn("held no frame", self.reason())
        self.assertEqual(self.recorded_argv("main").count("--pipeline-sync"), 1)

    def test_a_held_first_frame_with_unwritten_records_still_fails(self):
        self.shrink()
        scene = LitScene()
        files = late_files(scene)
        files["lit-62.bin"] = records_bytes((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        self.assert_verdict(self.run_case("sun-late-async", late_canned(scene, files=files)), 1)
        self.assertIn("frame 62", self.reason())

    def test_fallback_draws_count_from_the_first_step_or_the_warm_up(self):
        self.shrink()
        scene = LitScene()
        for last, expected in ((59, 0), (60, 3)):  # the pool first steps at frame 60, the warm-up ends at frame 64
            with self.subTest(last=last):
                report = lit_report(particles={"checks": 3, "deferred_frames_total": 2, "first_step_frame": 60},
                                    pipelines={"fallbackDraws": 8, "lastFallbackFrame": last})
                canned = late_canned(scene, report=report)
                canned["main"]["log"] = canned["main"]["log"].replace("fallbacks 0 (draws 0)", "fallbacks 1 (draws 8)")
                self.assert_verdict(self.run_case("sun-late-async", canned), expected)

    def test_the_synchronous_rig_still_publishes_without_gating(self):
        scene = LitScene()
        report = lit_report(particles={"checks": 3, "deferred_frames_total": 0})
        self.assert_verdict(self.run_case("sun-late", late_canned(scene, report=report)), 0)


class Crashes(Base):
    def test_a_busy_gpu_is_an_invalid_run(self):
        self.assert_verdict(self.run_case("sun", lit_canned(LitScene()), busy=("phosphor",)), 3)
        self.assertIn("another GPU process", self.reason())

    def test_a_renderer_that_exits_non_zero_is_an_invalid_run(self):
        canned = lit_canned(LitScene())
        canned["main"].update(code=2, log=log_text([check_line()], exit_line=2))
        self.assert_verdict(self.run_case("sun", canned), 3)

    def test_a_fallback_pipeline_is_an_invalid_run(self):
        canned = lit_canned(LitScene())
        canned["main"]["log"] = log_text([check_line()], pipelines="PIPELINES requests 120 | hits 118 | fallbacks 2 (draws 5) | compiled 2\n")
        self.assert_verdict(self.run_case("sun", canned), 3)
        self.assertIn("fallback", self.reason())

    def test_an_unexpected_exception_is_an_invalid_run(self):
        def boom(*arguments, **options):
            raise RuntimeError("boom")
        self.assert_verdict(self.run_case("sun", lit_canned(LitScene()), patched_run=boom), 3)
        self.assertIn("RuntimeError: boom", self.reason())

    def test_a_failed_summary_write_is_an_invalid_run(self):
        def refuse(outdir, summary):
            raise OSError("disk full")
        code = self.run_case("sun", lit_canned(LitScene()), patched_write=refuse)
        self.assertEqual(code, 3)
        self.assertIn("cannot write summary.json", self.stderr)


class Usage(Base):
    def test_bad_arguments_exit_two(self):
        scene = LitScene()
        for arguments in ([], [str(self.renderer)], [str(self.renderer), str(self.outdir), "bogus"],
                          [str(self.renderer), str(self.outdir), "sun", "--control", "bogus"],
                          [str(self.renderer), str(self.outdir), "sun-rt-off", "--control", "lit-forced-unlit"],
                          [str(self.tmp / "missing"), str(self.outdir), "sun"], [str(self.renderer), str(self.outdir), "sun", "--control"]):
            with self.subTest(arguments=arguments):
                code = self.run_case("sun", lit_canned(scene), arguments=arguments)
                self.assertEqual(code, 2)
                self.assertIn("usage:", self.stderr)

    def test_the_controls_of_the_rows(self):
        self.assertEqual(check.RIGS["sun"]["controls"], ("lit-forced-unlit",))
        self.assertEqual(check.RIGS["gi"]["controls"], ("lit-forced-unlit",))
        self.assertEqual(check.RIGS["sun-apple9"]["controls"], ("lit-forced-unlit",))   # F16 closure attempt 7
        self.assertEqual(check.RIGS["gi-apple9"]["controls"], ("lit-forced-unlit",))
        self.assertEqual(check.RIGS["sun-late-async"]["controls"], ("pipeline-sync",))
        for rig, spec in check.RIGS.items():
            if rig not in ("sun", "gi", "sun-apple9", "gi-apple9", "sun-late-async"):
                self.assertEqual(spec["controls"], (), rig)


NAMES = ("particles-lit-sun", "particles-lit-gi", "particles-lit-sun@overflow", "particles-lit-sun@apple9", "particles-lit-gi@apple9",
         "particles-lit-sun@rt-off", "particles-lit-sun@atmosphere", "particles-lit-sun@clouds", "particles-lit-sun-late",
         "particles-lit-sun@async", "particles-lit-sun@transients", "particles-lit-sun-late@async-compile")
RIG_OF = {"particles-lit-sun-late@async-compile": "sun-late-async", "particles-lit-sun": "sun", "particles-lit-gi": "gi", "particles-lit-sun@overflow": "sun-overflow",
          "particles-lit-sun@apple9": "sun-apple9", "particles-lit-gi@apple9": "gi-apple9", "particles-lit-sun@rt-off": "sun-rt-off",
          "particles-lit-sun@atmosphere": "sun-atmosphere", "particles-lit-sun@clouds": "sun-clouds", "particles-lit-sun-late": "sun-late",
          "particles-lit-sun@async": "sun-async", "particles-lit-sun@transients": "sun-transients"}


class Registry(unittest.TestCase):
    def test_the_real_registry_lists_the_twelve_keys(self):
        registry = f16_check.load_registry()
        for name in NAMES:
            with self.subTest(key=name):
                spec = registry.keys[name]
                self.assertEqual((spec["module"], spec["kind"], spec["scene"], spec["gated"]), ("35a", "script", None, True))
                self.assertEqual((spec["script"], spec["rig"]), ("tools/f16_particle_light_check.sh", RIG_OF[name]))
                self.assertIn(spec["rig"], check.RIGS)
                self.assertEqual(list(check.RIGS[spec["rig"]]["controls"]), spec["controls"])
                self.assertEqual(f16_check._numbers(spec), [])
                self.assertEqual(spec["gate"] == "PAR-5", spec["threshold"] == "par5")

    def test_the_module_owns_exactly_the_twelve_keys(self):
        registry = f16_check.load_registry()
        owned = sorted(name for name, spec in registry.keys.items() if spec["module"] == "35a")
        self.assertEqual(owned, sorted(NAMES))


class Wrapper(unittest.TestCase):
    def test_the_wrapper_is_the_uv_line_of_the_image_wrapper_and_not_executable(self):
        path = HERE / "f16_particle_light_check.sh"
        lines = path.read_text().splitlines()
        self.assertEqual(lines[0], "#!/bin/zsh")
        self.assertIn('exec uv run --offline --no-project --python 3.13 --with numpy python -I "${0:A:h}/f16_particle_light_check.py" "$@"', lines)
        self.assertFalse(os.access(path, os.X_OK))


if __name__ == "__main__":
    unittest.main(verbosity=1)
