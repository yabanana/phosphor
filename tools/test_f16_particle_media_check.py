#!/usr/bin/env python3
"""F16 ticket 35b (brief 35b1): tests of tools/f16_particle_media_check.py (the backend of the PAR-6 / PAR-7 keys and of the path matrix of
ticket 35b) and of the key module tools/f16_keys/35b.py.

A routed fake renderer (a temporary folder, no GPU, no lock, the wrapper is never run) records its argv, prints the canned log, copies the canned
report, dump files, PFM, snapshot, fog export and oracle folders to the paths named by the options of its command line and exits with the canned
code; it refuses an oracle directory that already exists, as the engine does (src/platform/metal/volume_diagnostics.cpp:142-143).  The backend's
`main` runs in process.  The canned set is chosen by the folder of the `--report` path (`out` -> main, `out/background` -> background,
`out/twin` -> twin).  The canned scenes are 640 x 360 twelve-particle scenes (a fog scene seen from the origin, a soft scene seen from the soft
fixture's camera); the expected command lines are typed here from brief 35b1 item 3, never read from the backend.

Run offline (also `ctest -R f16_particle_media_check_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_particle_media_check.py [Class ...]
"""
from __future__ import annotations

import ast
import contextlib
import functools
import importlib.util
import io
import json
import math
import os
import pathlib
import re
import shutil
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
import f16_particle_media_check as check  # noqa: E402
from test_f16_particles_reference import (HEIGHT, SOFT_CAMERA, WIDTH, camera, media_dump, media_export, soft_dump,  # noqa: E402
                                          write_export_files)

KEY_PATH = HERE / "f16_keys" / "35b.py"
KEY_17_PATH = HERE / "f16_keys" / "17.py"

# --- the commands of brief 35b1 item 3, typed (`{o}` = the key's folder) ---------------------------------------------------------------
FOG_LINE = ("--scene procedural --bench 2 --material-scenario particles-fog --render-path visibility --geometry-path mesh --rt on --shadows rt "
            "--lighting brute --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native --resolution 1280x720 "
            "--frames 120 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync --transparency on "
            "--particle-capacity 4096 --particle-sort on --debug-particles 120 --debug-particles-dump {o}/dump --atmosphere on "
            "--atmo-freeze-clock --start-hour 12 --fog on --clouds off --fog-homogeneous --volume-oracle {o}/oracle --debug-lighting 1 "
            "--export-fog {o}/fog --capture-linear {o}/engine.pfm --capture-linear-frame 119 --capture-linear-signal hdr "
            "--export-reference {o}/snapshot --export-reference-frame 119 --report {o}/report.json")
FOG_RT_OFF_LINE = ("--scene procedural --bench 2 --material-scenario particles-fog --render-path visibility --geometry-path mesh --rt off "
                   "--shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native "
                   "--resolution 1280x720 --frames 120 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync "
                   "--transparency on --particle-capacity 4096 --particle-sort on --debug-particles 120 --debug-particles-dump {o}/dump "
                   "--atmosphere on --atmo-freeze-clock --start-hour 12 --fog on --clouds off --fog-homogeneous --volume-oracle {o}/oracle "
                   "--debug-lighting 1 --export-fog {o}/fog --capture-linear {o}/engine.pfm --capture-linear-frame 119 "
                   "--capture-linear-signal hdr --export-reference {o}/snapshot --export-reference-frame 119 --report {o}/report.json")
FOG_BACKGROUND_LINE = ("--scene procedural --bench 2 --material-scenario particles-fog --render-path visibility --geometry-path mesh --rt on "
                       "--shadows rt --lighting brute --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native "
                       "--resolution 1280x720 --frames 120 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync "
                       "--transparency on --atmosphere on --atmo-freeze-clock --start-hour 12 --fog on --clouds off --fog-homogeneous "
                       "--volume-oracle {o}/background/oracle --debug-lighting 1 --export-fog {o}/background/fog --particles off "
                       "--capture-linear {o}/background/engine.pfm --capture-linear-frame 119 --capture-linear-signal hdr "
                       "--report {o}/background/report.json")
SOFT_LINE = ("--scene procedural --bench 2 --material-scenario particles-soft --render-path visibility --geometry-path mesh --rt off "
             "--shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native "
             "--resolution 1280x720 --frames 121 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync "
             "--transparency on --particle-capacity 4096 --particle-sort on --debug-particles 121 --debug-particles-dump {o}/dump "
             "--capture-linear {o}/engine.pfm --capture-linear-frame 120 --capture-linear-signal hdr --export-reference {o}/snapshot "
             "--export-reference-frame 120 --report {o}/report.json")
SOFT_BACKGROUND_LINE = ("--scene procedural --bench 2 --material-scenario particles-soft --render-path visibility --geometry-path mesh --rt off "
                        "--shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native "
                        "--resolution 1280x720 --frames 121 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync "
                        "--transparency on --particles off --capture-linear {o}/background/engine.pfm --capture-linear-frame 120 "
                        "--capture-linear-signal hdr --report {o}/background/report.json")
SOFT_TRANSPARENCY_OFF_LINE = ("--scene procedural --bench 2 --material-scenario particles-soft --render-path visibility --geometry-path mesh "
                              "--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post "
                              "--upscaler native --resolution 1280x720 --frames 121 --warmup 0 --fixed-timestep --no-ui --no-vsync "
                              "--no-gpu-timing --pipeline-sync --transparency off --particle-capacity 4096 --particle-sort on "
                              "--capture-linear {o}/engine.pfm --capture-linear-frame 120 --capture-linear-signal hdr "
                              "--export-reference {o}/snapshot --export-reference-frame 120 --report {o}/report.json")
SOFT_LATE_LINE = ("--scene procedural --bench 2 --material-scenario particles-soft/late=1 --render-path visibility --geometry-path mesh "
                  "--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native "
                  "--resolution 1280x720 --frames 56 --warmup 64 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync "
                  "--transparency on --particle-capacity 4096 --particle-sort on --debug-particles 1 --debug-particles-dump {o}/dump "
                  "--capture-linear {o}/engine.pfm --capture-linear-frame 119 --capture-linear-signal hdr --export-reference {o}/snapshot "
                  "--export-reference-frame 119 --report {o}/report.json")
SOFT_LATE_ASYNC_LINE = ("--scene procedural --bench 2 --material-scenario particles-soft/late=1 --render-path visibility --geometry-path mesh "
                        "--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post "
                        "--upscaler native --resolution 1280x720 --frames 472 --warmup 128 --fixed-timestep --no-ui --no-vsync "
                        "--no-gpu-timing --transparency on --particle-capacity 4096 --particle-sort on --debug-particles 1 "
                        "--debug-particles-dump {o}/dump --capture-linear {o}/engine.pfm --capture-linear-frame 599 "
                        "--capture-linear-signal hdr --export-reference {o}/snapshot --export-reference-frame 599 --report {o}/report.json")
LIT_RESEED_LINE = ("--scene procedural --bench 2 --material-scenario particles-lit-sun --render-path visibility --geometry-path mesh --rt on "
                   "--shadows rt --lighting restir --gi off --reflections off --ao off --lighting-denoise custom --post --upscaler native "
                   "--resolution 1280x720 --frames 120 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync "
                   "--transparency on --particle-capacity 4096 --particle-sort on --debug-particles 120 --debug-particles-dump {o}/dump "
                   "--lighting-seed 1 --debug-particles-corrupt reseed --capture-linear {o}/engine.pfm --capture-linear-frame 119 "
                   "--capture-linear-signal hdr --export-reference {o}/snapshot --export-reference-frame 119 --report {o}/report.json")
LIT_TWIN_LINE = ("--scene procedural --bench 2 --material-scenario particles-lit-sun --render-path visibility --geometry-path mesh --rt on "
                 "--shadows rt --lighting restir --gi off --reflections off --ao off --lighting-denoise custom --post --upscaler native "
                 "--resolution 1280x720 --frames 120 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync "
                 "--transparency on --particle-capacity 4096 --particle-sort on --debug-particles 120 --debug-particles-dump {o}/dump "
                 "--lighting-seed 1 --capture-linear {o}/engine.pfm --capture-linear-frame 119 --capture-linear-signal hdr "
                 "--export-reference {o}/snapshot --export-reference-frame 119 --report {o}/report.json")
REMOVED_FROM_BACKGROUNDS = ("--particle-capacity", "--particle-sort", "--debug-particles", "--debug-particles-dump", "--debug-particles-corrupt",
                            "--export-reference", "--export-reference-frame")
RIG_NAMES = ["fog", "fog-apple9", "fog-rt-off", "fog-additive", "soft", "soft-overflow", "soft-apple9", "soft-temporal", "soft-late",
             "soft-late-async", "soft-async", "soft-transients", "soft-transparency-off", "lit-reseed"]


def before_capture(line, extra):
    """`extra` inserted right before `--capture-linear` (where a new option of a rig goes)."""
    return line.replace(" --capture-linear ", f" {extra} --capture-linear ", 1)


def tokens(line, **folders):
    return line.format(**folders).split()


# --- the canned scenes -----------------------------------------------------------------------------------------------------------------
PIPELINES = "PIPELINES requests 120 | hits 118 | fallbacks 0 (draws 0) | compiled 2\n"
SORT_FIELD = "sort ok (slices 1, control 1)"
OVERFLOW_COUNT = 121


def scene_json(cam):
    return json.dumps({"schema": 1, "linear": True, "camera": dict(cam, projection="perspective_reverse_z_infinite"), "lights": []})


def dump_files(dump, frame, word43=None):
    """pool-<f>.bin / .json and order-<f>.bin in the engine form; `word43` overrides params_words[43] (GPUParticleParams::corrupt)."""
    params = dump["params"].copy()
    if word43 is not None:
        params[43] = word43
    info = {"frame": frame, "step": dump["step"], "alive": dump["alive"], "capacity": 4096,
            "emitter_words": [[int(w) for w in words] for words in dump["emitters"]], "params_words": [int(w) for w in params]}
    files = {f"pool-{frame}.bin": dump["pool"].tobytes(), f"pool-{frame}.json": json.dumps(info).encode()}
    if dump["order"] is not None:
        files[f"order-{frame}.bin"] = np.asarray(dump["order"], dtype="<u4").tobytes()
    return files


def pfm(image):
    image = np.asarray(image)
    return b"PF\n%d %d\n-1.0\n" % (image.shape[1], image.shape[0]) + np.ascontiguousarray(image[::-1], dtype="<f4").tobytes()


class FogScene:
    """The fog fixture (a camera at the origin, twelve particles at view depths 5-7 m, the third emitter additive) with a homogeneous medium."""
    fog, frame = True, 119

    def __init__(self, sigma=0.01, background_sigma=None, source=(0.06, 0.08, 0.1), background_source=None, export_frame=119, step=120,
                 reverse_order=False):
        self.camera = camera(WIDTH, HEIGHT)
        self.dump = media_dump(frame=self.frame, step=step)
        if reverse_order:
            self.dump = dict(self.dump, order=self.dump["order"][::-1].copy())
        self.files = dump_files(self.dump, self.frame)
        self.background = np.full((HEIGHT, WIDTH, 3), 0.25)
        self.export = media_export(sigma=sigma, source=source, frame=export_frame)
        self.background_export = media_export(sigma=sigma if background_sigma is None else background_sigma,
                                              source=source if background_source is None else background_source)
        self.snapshot = scene_json(self.camera)
        self.reference = ref.render(self.dump, self.camera, self.background, fog=ref.particle_fog(self.dump, self.camera, self.export))
        self.image = self.reference.image

    def control_image(self):
        return ref.render(self.dump, self.camera, self.background,
                          fog=ref.particle_fog(self.dump, self.camera, self.export, control="fog-at-opaque")).image

    def added_term_image(self):
        additive = ref.look(self.dump)["additive"]
        return ref.render(self.dump, self.camera, self.background, fog=ref.particle_fog(self.dump, self.camera, self.export),
                          exclude=~additive, additive_inscatter=True).image


class SoftScene:
    """The soft fixture (the camera (0, 6, 2) -> (0, 0, 0), twelve particles 0.05-0.5 m above the floor y = 0, softDistance 0.5 m)."""
    fog, frame = False, 120

    def __init__(self, jitter=(0.0, 0.0), heights=(0.05, 0.2, 0.35, 0.5), step=120, size=0.8):
        self.camera = dict(SOFT_CAMERA, jitter_pixels=[float(jitter[0]), float(jitter[1])])
        self.dump = soft_dump(heights=heights, step=step, size=size)
        self.files = dump_files(self.dump, self.frame)
        self.background = np.full((HEIGHT, WIDTH, 3), 0.25)
        self.snapshot = scene_json(self.camera)
        self.reference = ref.render(self.dump, self.camera, self.background, soft=ref.floor_depth(self.camera))
        self.image = self.reference.image

    def control_image(self):
        return ref.render(self.dump, self.camera, self.background, soft=np.full((HEIGHT, WIDTH), np.inf)).image


@functools.lru_cache(maxsize=None)
def fog_scene(**options):
    return FogScene(**dict(options))


@functools.lru_cache(maxsize=None)
def soft_scene(**options):
    return SoftScene(**dict(options))


def check_line(frame, alive=12, sort=SORT_FIELD, verdict="PASS"):
    parts = [f"PARTICLES frame {frame} step {frame + 1}", f"count ok (alive {alive})", "order ok", "drops ok", "state ok"]
    if sort:
        parts.append(sort)
    return " | ".join(parts + [verdict])


def log_text(lines=(), summary="PARTICLES checks 1 | failures 0 | PASS", pipelines=PIPELINES, exit_line=0):
    return "".join(line + "\n" for line in lines) + (summary + "\n" if summary else "") + pipelines + f"EXIT {exit_line}\n"


def run_report(deferred=0, **over):
    particles = {"checks": 1, "check_failures": 0, "sorted": True, "effective": True}
    particles.update(over.pop("particles", {}))
    report = {"particles": particles, "transparency": {"deferred_draws": deferred}, "gpu_allocations": 0}
    report.update(over)
    return report


def meshlet_fail(frames):
    return f"MESHLETS checks {frames} | failures {frames} | FAIL"


def run_set(scene, **over):
    """The canned set of one run of `scene`'s rig: its log, report, dump, capture, snapshot and (fog) export + oracle."""
    case = {"log": log_text([check_line(scene.frame)]), "code": 0, "report": run_report(deferred=0 if scene.fog else 1), "dump": scene.files,
            "pfm": pfm(scene.image), "snapshot": scene.snapshot, "fog": scene.export if scene.fog else None, "oracle": scene.fog}
    case.update(over)
    return case


def background_set(scene, **over):
    case = {"log": log_text((), summary=""), "code": 0, "report": {"particles": {"effective": False}}, "dump": None, "pfm": pfm(scene.background),
            "snapshot": None, "fog": scene.background_export if scene.fog else None, "oracle": scene.fog}
    case.update(over)
    return case


def image_canned(scene, **over):
    return {"main": run_set(scene, **over), "background": background_set(scene)}


def overflow_canned(scene, **over):
    """A forced-overflow run and its (also forced) background: both exit 1 by design (`--debug-meshlets-corrupt count`)."""
    main = run_set(scene, code=1, log=log_text([check_line(scene.frame), meshlet_fail(OVERFLOW_COUNT)], exit_line=1),
                   report=run_report(deferred=1, meshlets={"overflow_frames": OVERFLOW_COUNT}), **over)
    background = background_set(scene, code=1, log=log_text([meshlet_fail(OVERFLOW_COUNT)], summary="", exit_line=1),
                                report={"particles": {"effective": False}, "meshlets": {"overflow_frames": OVERFLOW_COUNT}})
    return {"main": main, "background": background}


def twin_canned(scene, **over):
    """The run of a 0-px rig and its twin (`soft`'s command): the same capture unless `over` says otherwise."""
    return {"main": run_set(scene, **over), "twin": run_set(scene)}


ROUTED_RENDERER = r"""#!/bin/sh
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
printf '%s\n' "$@" > "$here/argv-$set.txt"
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
        --export-fog)
            if [ -d "$here/$set/fog" ]; then cp -R "$here/$set/fog" "$argument"; fi ;;
        --volume-oracle)
            if [ -e "$argument" ]; then echo "volume oracle directory exists: $argument" >&2; exit 1; fi
            if [ -d "$here/$set/oracle" ]; then cp -R "$here/$set/oracle" "$argument"; fi ;;
    esac
    previous="$argument"
done
exit "$(cat "$here/$set/exit.txt")"
"""

FAKE_CLI = r"""#!/bin/sh
here="$(dirname "$0")"
printf '%s\n' "$@" > "$here/argv-cli.txt"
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


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-particle-media-test-"))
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
        if case.get("fog") is not None:
            write_export_files(folder / "fog", case["fog"])
        if case.get("oracle"):
            (folder / "oracle").mkdir()
            (folder / "oracle" / "frame-000119-view-0.json").write_text("{}")

    def invoke(self, argv, busy=(), patched_run=None, patched_write=None):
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

    def run_case(self, rig, canned, control=None, arguments=None, **options):
        """main([...]) in process on the canned sets (the GPU lock patched to `busy`: no process other than the fake renderer)."""
        self.reset()
        for name, case in canned.items():
            self.write_canned(name, case)
        argv = arguments
        if argv is None:
            argv = [str(self.renderer), str(self.outdir), rig] + (["--control", control] if control else [])
        return self.invoke(argv, **options)

    def run_control(self, rig, control, outdir=None, **options):
        """A control invocation after a gate run: OUTDIR = <key dir>/control-<name>, no reset, no canned sets."""
        out = outdir if outdir is not None else self.outdir / f"control-{control}"
        return self.invoke([str(self.renderer), str(out), rig, "--control", control], **options)

    def summary(self, folder=None):
        return json.loads(((self.outdir if folder is None else folder) / "summary.json").read_text())

    def reason(self, folder=None):
        return self.summary(folder)["reason"]

    def assert_verdict(self, code, expected, folder=None):
        path = (self.outdir if folder is None else folder) / "summary.json"
        detail = self.stdout + self.stderr + (self.reason(folder) if path.exists() else "")
        self.assertEqual(code, expected, detail)
        self.assertEqual(self.summary(folder)["exit"], expected)

    def recorded_argv(self, which="main"):
        return (self.tmp / f"argv-{which}.txt").read_text().splitlines()

    def calls(self):
        return sorted(path.name for path in self.tmp.glob("argv-*.txt"))

    def commands(self, *lines):
        return [[str(self.renderer)] + line for line in lines]


# --- the commands ----------------------------------------------------------------------------------------------------------------------
class Commands(Base):
    def test_the_rig_table_names_every_key_row(self):
        self.assertEqual(sorted(check.RIGS), sorted(RIG_NAMES))
        self.assertEqual((check.ROW_BUDGET_SECONDS, check.ROW_PROCESS_SECONDS, check.LATE_ASYNC_PROCESS_SECONDS, check.CLI_TIMEOUT_SECONDS),
                         (270, 120, 200, 30))
        self.assertEqual(check.FOG_FOLDER, ["--volume-oracle", "oracle", "--export-fog", "fog"])

    def test_the_fog_folder_is_17bs_list(self):
        spec = importlib.util.spec_from_file_location("f16_keys_17", KEY_17_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(check.FOG_FOLDER, module.FOG_FOLDER)   # key modules are loaded by path, never imported: the backend keeps a copy

    def test_the_typed_commands(self):
        out = self.outdir
        typed = {"fog": FOG_LINE, "fog-rt-off": FOG_RT_OFF_LINE, "soft": SOFT_LINE, "soft-transparency-off": SOFT_TRANSPARENCY_OFF_LINE,
                 "soft-late": SOFT_LATE_LINE, "soft-late-async": SOFT_LATE_ASYNC_LINE, "lit-reseed": LIT_RESEED_LINE}
        for rig, line in typed.items():
            with self.subTest(rig):
                self.assertEqual(check.rig_command(self.renderer, out, rig), [str(self.renderer)] + tokens(line, o=out))

    def test_the_derived_rigs_add_their_tokens_before_the_capture(self):
        out = self.outdir
        derived = {"fog-apple9": before_capture(FOG_LINE, "--force-family apple9"), "fog-additive": FOG_LINE,
                   "soft-overflow": before_capture(SOFT_LINE, "--debug-meshlets 1 --debug-meshlets-corrupt count"),
                   "soft-apple9": before_capture(SOFT_LINE, "--force-family apple9"),
                   "soft-temporal": SOFT_LINE.replace("--upscaler native", "--upscaler temporal"),
                   "soft-async": before_capture(SOFT_LINE, "--debug-async-compute"),
                   "soft-transients": before_capture(SOFT_LINE, "--debug-graph-transients")}
        for rig, line in derived.items():
            with self.subTest(rig):
                self.assertEqual(check.rig_command(self.renderer, out, rig), [str(self.renderer)] + tokens(line, o=out))
        self.assertIn("--upscaler temporal", SOFT_LINE.replace("--upscaler native", "--upscaler temporal"))   # control: the in-place replace changed it
        self.assertNotEqual(tokens(SOFT_LINE, o=out), tokens(derived["soft-temporal"], o=out))

    def test_the_backgrounds(self):
        out = self.outdir
        self.assertEqual(check.background_command(self.renderer, out, "fog"), [str(self.renderer)] + tokens(FOG_BACKGROUND_LINE, o=out))
        self.assertEqual(check.background_command(self.renderer, out, "soft"), [str(self.renderer)] + tokens(SOFT_BACKGROUND_LINE, o=out))
        overflow = before_capture(SOFT_BACKGROUND_LINE.replace(" --particles off", ""), "--debug-meshlets 1 --debug-meshlets-corrupt count --particles off")
        self.assertEqual(check.background_command(self.renderer, out, "soft-overflow"), [str(self.renderer)] + tokens(overflow, o=out))
        for rig in ("fog", "fog-apple9", "fog-rt-off", "fog-additive", "soft", "soft-overflow", "soft-temporal", "soft-transparency-off"):
            with self.subTest(rig):
                command = check.background_command(self.renderer, out, rig)
                self.assertEqual(set(command) & set(REMOVED_FROM_BACKGROUNDS), set())
                self.assertEqual(command[command.index("--capture-linear") - 2:command.index("--capture-linear")], ["--particles", "off"])
                self.assertEqual(command[command.index("--report") + 1], f"{out}/background/report.json")

    def test_the_soft_background_has_121_frames_and_judges_frame_120_and_the_fog_one_120_and_119(self):
        soft = check.background_command(self.renderer, self.outdir, "soft")
        self.assertEqual((soft[soft.index("--frames") + 1], soft[soft.index("--capture-linear-frame") + 1]), ("121", "120"))
        fog = check.background_command(self.renderer, self.outdir, "fog")
        self.assertEqual((fog[fog.index("--frames") + 1], fog[fog.index("--capture-linear-frame") + 1]), ("120", "119"))

    def test_the_four_oracle_and_export_directories_are_distinct_and_typed(self):
        out = self.outdir
        main, background = check.rig_command(self.renderer, out, "fog"), check.background_command(self.renderer, out, "fog")
        values = [command[command.index(option) + 1] for command in (main, background) for option in ("--volume-oracle", "--export-fog")]
        self.assertEqual(values, [f"{out}/oracle", f"{out}/fog", f"{out}/background/oracle", f"{out}/background/fog"])
        self.assertEqual(len(set(values)), 4)
        # the oracle value is a DIRECTORY of the run's own folder (the engine refuses an existing one): canary against a fixed directory
        fixed = FOG_LINE.format(o=out).replace(f"{out}/oracle", "/fixed/oracle")
        self.assertNotEqual(" ".join(main[1:]), fixed)
        self.assertEqual(" ".join(main[1:]), FOG_LINE.format(o=out))

    def test_no_pipeline_sync_in_the_async_late_rig_and_one_in_the_other(self):
        self.assertNotIn("--pipeline-sync", check.rig_command(self.renderer, self.outdir, "soft-late-async"))
        self.assertEqual(check.rig_command(self.renderer, self.outdir, "soft-late").count("--pipeline-sync"), 1)
        late = check.rig_command(self.renderer, self.outdir, "soft-late")
        self.assertEqual([late[late.index(option) + 1] for option in ("--frames", "--warmup", "--debug-particles", "--capture-linear-frame")],
                         ["56", "64", "1", "119"])

    def test_the_twins(self):
        out = self.outdir
        twin_out = out / "twin"
        self.assertEqual(check.twin_command(self.renderer, out, "lit-reseed"), [str(self.renderer)] + tokens(LIT_TWIN_LINE, o=twin_out))
        self.assertNotIn("--debug-particles-corrupt", check.twin_command(self.renderer, out, "lit-reseed"))
        for rig in ("soft-apple9", "soft-async", "soft-transients"):
            with self.subTest(rig):
                self.assertEqual(check.twin_command(self.renderer, out, rig), [str(self.renderer)] + tokens(SOFT_LINE, o=twin_out))

    def test_every_rig_command_starts_with_the_binary_and_carries_its_own_folder(self):
        for rig in RIG_NAMES:
            with self.subTest(rig):
                command = check.rig_command(self.renderer, self.outdir, rig)
                self.assertEqual(command[0], str(self.renderer))
                self.assertEqual(command[command.index("--report") + 1], f"{self.outdir}/report.json")
                self.assertEqual(command[command.index("--capture-linear") + 1], f"{self.outdir}/engine.pfm")
                self.assertEqual(check.rig_command(self.renderer, self.tmp / "other", rig)[command.index("--report") + 1],
                                 f"{self.tmp / 'other'}/report.json")


# --- the image rigs (PAR-6 / PAR-7) -----------------------------------------------------------------------------------------------------
def fog_commands(renderer, out):
    return [[str(renderer)] + tokens(FOG_LINE, o=out), [str(renderer)] + tokens(FOG_BACKGROUND_LINE, o=out)]


class FogRows(Base):
    def test_a_valid_fog_run_meets_the_gate(self):
        scene = fog_scene()
        self.assert_verdict(self.run_case("fog", image_canned(scene)), 0)
        summary = self.summary()
        self.assertEqual((summary["rig"], summary["control"], summary["returncode"], summary["background_returncode"]), ("fog", None, 0, 0))
        self.assertEqual(summary["reason"], "")
        self.assertTrue(summary["judge"]["met"], summary["judge"])
        self.assertFalse(summary["judge"]["void"])
        self.assertEqual(summary["judge"]["threshold"], 0.01)
        self.assertEqual(summary["commands"], fog_commands(self.renderer, self.outdir))
        self.assertEqual(self.recorded_argv("main"), tokens(FOG_LINE, o=self.outdir))
        self.assertEqual(self.recorded_argv("background"), tokens(FOG_BACKGROUND_LINE, o=self.outdir))
        self.assertEqual(len(summary["facts"]["process_seconds"]), 2)
        self.assertEqual(summary["facts"]["oracle"], {"path": f"{self.outdir}/oracle/frame-000119-view-0.json", "present": True})
        self.assertEqual(summary["facts"]["export_frame"], 119)
        self.assertEqual(summary["reference"]["fog"], True)
        self.assertEqual(summary["reference"]["alive"], 12)
        self.assertIn("particle media rig fog: gate met", self.stdout)

    def test_a_capture_with_fog_at_the_opaque_depth_fails_the_gate(self):
        scene = fog_scene()
        self.assert_verdict(self.run_case("fog", image_canned(scene, pfm=pfm(scene.control_image()))), 1)
        self.assertIn("PAR-6", self.reason())
        self.assertFalse(self.summary()["judge"]["met"])

    def test_the_rt_off_row_uses_its_own_export_not_the_backgrounds(self):
        # the run's export has sigma 0.02, the background's 0.01: PAR-6 reads O/fog (a reference from the background's export would miss the bound)
        scene = fog_scene(sigma=0.02, background_sigma=0.01)
        self.assert_verdict(self.run_case("fog-rt-off", image_canned(scene)), 0)
        self.assertEqual(self.recorded_argv("main"), tokens(FOG_RT_OFF_LINE, o=self.outdir))
        reference_with_background_export = ref.render(scene.dump, scene.camera, scene.background,
                                                      fog=ref.particle_fog(scene.dump, scene.camera, scene.background_export))
        self.assertFalse(ref.par6_judge(scene.image, reference_with_background_export)["met"])   # canary: the two exports are distinguishable

    def test_the_apple9_row_needs_the_effective_capabilities(self):
        scene = fog_scene()
        canned = image_canned(scene, report=run_report(hardware={"effective_capabilities": "apple9"}))
        self.assert_verdict(self.run_case("fog-apple9", canned), 0)
        self.assertEqual(self.recorded_argv("main"), tokens(before_capture(FOG_LINE, "--force-family apple9"), o=self.outdir))
        self.assert_verdict(self.run_case("fog-apple9", image_canned(scene)), 3)
        self.assertIn("effective_capabilities", self.reason())

    def test_an_export_of_another_frame_is_an_invalid_run(self):
        scene = fog_scene(export_frame=118)
        self.assert_verdict(self.run_case("fog", image_canned(scene)), 3)
        self.assertIn("frame", self.reason())

    def test_a_missing_export_file_is_an_invalid_run(self):
        scene = fog_scene()
        canned = image_canned(scene)
        canned["main"]["fog"] = None
        self.assert_verdict(self.run_case("fog", canned), 3)
        self.assertIn("fog/params.json", self.reason())

    def test_a_missing_oracle_file_is_recorded_not_a_failure(self):
        scene = fog_scene()
        self.assert_verdict(self.run_case("fog", image_canned(scene, oracle=False)), 0)
        self.assertEqual(self.summary()["facts"]["oracle"]["present"], False)

    def test_a_renderer_that_exits_one_is_an_invalid_run(self):
        # the engine exits 1 when an oracle or lighting check fails (src/app/engine.cpp:2332-2337): never a gate result
        scene = fog_scene()
        self.assert_verdict(self.run_case("fog", image_canned(scene, code=1, log=log_text([check_line(119)], exit_line=1))), 3)
        self.assertIn("return code 1", self.reason())

    def test_a_skipped_draw_is_an_invalid_run_on_a_fog_rig(self):
        scene = fog_scene()
        self.assert_verdict(self.run_case("fog", image_canned(scene, report=run_report(deferred=1))), 3)
        self.assertIn("deferred_draws", self.reason())

    def test_a_dump_that_is_not_step_120_with_12_particles_is_an_invalid_run(self):
        scene = fog_scene(step=119)
        self.assert_verdict(self.run_case("fog", image_canned(scene)), 3)
        self.assertIn("step", self.reason())

    def test_an_order_file_that_is_not_the_rule_order_is_an_invalid_run(self):
        scene = fog_scene(reverse_order=True)
        self.assert_verdict(self.run_case("fog", image_canned(scene)), 3)
        self.assertIn("order", self.reason())

    def test_a_failed_particles_check_is_an_invalid_run(self):
        scene = fog_scene()
        canned = image_canned(scene, log=log_text([check_line(119, verdict="FAIL")], summary="PARTICLES checks 1 | failures 1 | FAIL"))
        self.assert_verdict(self.run_case("fog", canned), 3)

    def test_a_background_that_drew_particles_is_an_invalid_run(self):
        scene = fog_scene()
        canned = image_canned(scene)
        canned["background"]["report"] = {"particles": {"effective": True}}
        self.assert_verdict(self.run_case("fog", canned), 3)
        self.assertIn("background run", self.reason())


class SoftRows(Base):
    def test_a_valid_soft_run_meets_the_gate(self):
        scene = soft_scene()
        self.assert_verdict(self.run_case("soft", image_canned(scene)), 0)
        summary = self.summary()
        self.assertTrue(summary["judge"]["met"], summary["judge"])
        self.assertEqual(summary["reference"]["soft"], True)
        self.assertNotIn("fog", summary["reference"])
        self.assertEqual(summary["commands"], [[str(self.renderer)] + tokens(SOFT_LINE, o=self.outdir),
                                               [str(self.renderer)] + tokens(SOFT_BACKGROUND_LINE, o=self.outdir)])
        self.assertEqual(self.summary()["deferred_draws"], 1)   # the held first frame: recorded, not judged on a soft rig
        self.assertEqual(self.recorded_argv("background"), tokens(SOFT_BACKGROUND_LINE, o=self.outdir))
        self.assertEqual(calls_of(self.calls()), ["background", "main"])

    def test_a_capture_with_the_fade_off_fails_the_gate(self):
        scene = soft_scene()
        self.assert_verdict(self.run_case("soft", image_canned(scene, pfm=pfm(scene.control_image()))), 1)
        self.assertIn("PAR-7", self.reason())

    def test_the_overflow_row_judges_against_that_runs_background(self):
        scene = soft_scene()
        self.assert_verdict(self.run_case("soft-overflow", overflow_canned(scene)), 0)
        self.assertEqual(self.summary()["returncode"], 1)
        self.assertEqual(self.summary()["background_returncode"], 1)
        self.assertEqual(self.recorded_argv("main"), tokens(before_capture(SOFT_LINE, "--debug-meshlets 1 --debug-meshlets-corrupt count"),
                                                            o=self.outdir))

    def test_an_overflow_that_never_overflowed_is_an_invalid_run(self):
        scene = soft_scene()
        self.assert_verdict(self.run_case("soft-overflow", image_canned(scene)), 3)

    def test_the_temporal_row_uses_the_snapshots_jitter(self):
        scene = soft_scene(jitter=(0.25, -0.5))
        self.assert_verdict(self.run_case("soft-temporal", image_canned(scene)), 0)
        self.assertEqual(self.summary()["reference"]["jitter"], [0.25, -0.5])
        self.assertEqual(self.recorded_argv("main"), tokens(SOFT_LINE.replace("--upscaler native", "--upscaler temporal"), o=self.outdir))

    def test_a_soft_dump_that_is_not_step_120_is_an_invalid_run(self):
        self.assert_verdict(self.run_case("soft", image_canned(soft_scene(step=121))), 3)
        self.assertIn("step", self.reason())


def calls_of(names):
    return [name[len("argv-"):-len(".txt")] for name in names]


class ZeroPixelRows(Base):
    def test_a_capture_equal_to_the_twins_meets_the_gate(self):
        scene = soft_scene()
        for rig, extra in (("soft-apple9", "--force-family apple9"), ("soft-async", "--debug-async-compute"),
                           ("soft-transients", "--debug-graph-transients")):
            with self.subTest(rig):
                canned = twin_canned(scene, report=run_report(deferred=1, hardware={"effective_capabilities": "apple9"}))
                self.assert_verdict(self.run_case(rig, canned), 0)
                self.assertEqual(self.summary()["facts"]["pixels_8bit"], 0)
                self.assertEqual(self.calls(), ["argv-main.txt", "argv-twin.txt"])
                self.assertEqual(self.summary()["commands"], self.commands(tokens(before_capture(SOFT_LINE, extra), o=self.outdir),
                                                                           tokens(SOFT_LINE, o=self.outdir / "twin")))

    def test_a_different_capture_fails_the_gate(self):
        scene = soft_scene()
        other = scene.image.copy()
        other[100:200, 100:200] += 0.5
        for rig in ("soft-apple9", "soft-async", "soft-transients"):
            with self.subTest(rig):
                canned = twin_canned(scene, pfm=pfm(other), report=run_report(deferred=1, hardware={"effective_capabilities": "apple9"}))
                self.assert_verdict(self.run_case(rig, canned), 1)
                self.assertIn("pixels differ at 8 bit", self.reason())

    def test_apple9_needs_the_effective_capabilities(self):
        self.assert_verdict(self.run_case("soft-apple9", twin_canned(soft_scene(), report=run_report(deferred=1))), 3)
        self.assertIn("effective_capabilities", self.reason())

    def test_the_twin_that_fails_is_an_invalid_run(self):
        scene = soft_scene()
        canned = twin_canned(scene)
        canned["twin"]["code"] = 1
        canned["twin"]["log"] = log_text([check_line(120)], exit_line=1)
        self.assert_verdict(self.run_case("soft-async", canned), 3)
        self.assertIn("return code 1", self.reason())


class TransparencyOffRow(Base):
    def canned(self, scene, reason="transparency off", engine=None):
        report = {"particles": {"effective": False, "reason": reason}, "transparency": {"deferred_draws": 0}, "gpu_allocations": 0}
        main = {"log": log_text((), summary=""), "code": 0, "report": report, "dump": None,
                "pfm": pfm(scene.background if engine is None else engine), "snapshot": scene.snapshot, "fog": None, "oracle": False}
        return {"main": main, "background": background_set(scene)}

    def test_a_clean_run_equal_to_its_background_at_zero_ulp_meets_the_gate(self):
        scene = soft_scene()
        self.assert_verdict(self.run_case("soft-transparency-off", self.canned(scene)), 0)
        self.assertEqual(self.summary()["facts"]["pixels_bitwise"], 0)
        self.assertEqual(self.summary()["facts"]["reason"], "transparency off")
        self.assertEqual(self.recorded_argv("main"), tokens(SOFT_TRANSPARENCY_OFF_LINE, o=self.outdir))
        self.assertEqual(self.calls(), ["argv-background.txt", "argv-main.txt"])

    def test_one_ulp_in_one_pixel_fails_the_gate(self):
        scene = soft_scene()
        image = scene.background.astype(np.float32)
        image[10, 10, 0] = np.nextafter(image[10, 10, 0], np.float32(1.0))
        self.assert_verdict(self.run_case("soft-transparency-off", self.canned(scene, engine=image)), 1)
        self.assertEqual(self.summary()["facts"]["pixels_bitwise"], 1)
        self.assertEqual(self.summary()["facts"]["pixels_8bit"], 0)

    def test_another_reason_fails_the_gate(self):
        self.assert_verdict(self.run_case("soft-transparency-off", self.canned(soft_scene(), reason="")), 1)
        self.assertIn("transparency off", self.reason())


def late_check_lines(last, first=61):
    return [check_line(first, sort=None, alive=0), check_line(first + 1), check_line(last)]


def late_canned(scene, frame, async_=False, deferred=2, allocations=0, activation=True, cli_pool=None, cli_exit=0, report=None, log=None):
    lines = late_check_lines(frame)
    if activation:
        lines = ["TRANSPARENCY-ACTIVATION frame 60 | allocations 6 | measured 0"] + lines
    pool = scene.files[f"pool-{frame}.bin"]
    main = {"log": log if log is not None else log_text(lines, summary="PARTICLES checks 3 | failures 0 | PASS"), "code": 0,
            "report": report if report is not None else run_report(particles={"checks": 3, "deferred_frames_total": deferred},
                                                                   transparency={"deferred_draws": 1}, gpu_allocations=allocations),
            "dump": scene.files, "pfm": pfm(scene.image), "snapshot": scene.snapshot, "fog": None, "oracle": False}
    return {"main": main, "cli": {"pool": pool if cli_pool is None else cli_pool, "exit": cli_exit}}


class LateRows(Base):
    def scene(self, frame):
        dump = soft_dump(frame=frame)
        scene = soft_scene()
        late = mock.Mock(files=dump_files(dump, frame), image=scene.image, snapshot=scene.snapshot)
        return late

    def test_a_valid_late_run_meets_the_gate(self):
        scene = self.scene(119)
        self.assert_verdict(self.run_case("soft-late", late_canned(scene, 119)), 0)
        summary = self.summary()
        facts = summary["facts"]
        self.assertEqual((facts["deferred_frames_total"], facts["gpu_allocations"], facts["graph_compiles"]), (2, 0, "not observable"))
        self.assertEqual(facts["step"], 120)
        self.assertEqual(summary["commands"], self.commands(tokens(SOFT_LATE_LINE, o=self.outdir)))
        self.assertEqual(self.recorded_argv("main").count("--pipeline-sync"), 1)
        self.assertEqual((self.tmp / "argv-cli.txt").read_text().splitlines()[:4], ["--scenario", "particles-soft/late=1", "--steps", "120"])
        self.assertEqual(self.calls(), ["argv-cli.txt", "argv-main.txt"])   # no background run: the late keys judge no image

    def test_an_async_late_run_meets_the_gate_without_judging_allocations(self):
        scene = self.scene(599)
        self.assert_verdict(self.run_case("soft-late-async", late_canned(scene, 599, allocations=3)), 0)
        self.assertEqual(self.recorded_argv("main"), tokens(SOFT_LATE_ASYNC_LINE, o=self.outdir))
        self.assertNotIn("--pipeline-sync", self.recorded_argv("main"))
        self.assertEqual(self.summary()["facts"]["gpu_allocations"], 3)

    def test_unwritten_allocations_fail_the_pipeline_sync_row(self):
        self.assert_verdict(self.run_case("soft-late", late_canned(self.scene(119), 119, allocations=3)), 1)
        self.assertIn("gpu_allocations 3", self.reason())

    def test_no_held_frame_fails_both_rows(self):
        for rig, frame in (("soft-late", 119), ("soft-late-async", 599)):
            with self.subTest(rig):
                self.assert_verdict(self.run_case(rig, late_canned(self.scene(frame), frame, deferred=0)), 1)
                self.assertIn("deferred_frames_total", self.reason())

    def test_a_cli_pool_that_differs_fails_the_gate(self):
        scene = self.scene(119)
        pool = bytearray(scene.files["pool-119.bin"])
        pool[0] ^= 1
        self.assert_verdict(self.run_case("soft-late", late_canned(scene, 119, cli_pool=bytes(pool))), 1)
        self.assertIn("cli/pool-s120.bin differs", self.reason())

    def test_a_cli_that_fails_is_an_invalid_run(self):
        self.assert_verdict(self.run_case("soft-late", late_canned(self.scene(119), 119, cli_exit=2)), 3)
        self.assertIn("particle_resim_cli", self.reason())

    def test_a_failed_check_line_is_an_invalid_run(self):
        log = log_text([check_line(62, verdict="FAIL"), check_line(119)], summary="PARTICLES checks 2 | failures 1 | FAIL")
        self.assert_verdict(self.run_case("soft-late", late_canned(self.scene(119), 119, log=log)), 3)

    def test_the_last_check_must_be_the_capture_frame(self):
        self.assert_verdict(self.run_case("soft-late", late_canned(self.scene(119), 119, log=log_text(
            [check_line(61), check_line(62)], summary="PARTICLES checks 2 | failures 0 | PASS"), report=run_report(
                particles={"checks": 2, "deferred_frames_total": 2}))), 3)

    def test_the_activation_line_is_recorded_when_present_and_not_required(self):
        scene = self.scene(119)
        self.assert_verdict(self.run_case("soft-late", late_canned(scene, 119, activation=False)), 0)


class ReseedRow(Base):
    def canned(self, word_main=5, word_twin=0, bin_flip=False, json_other_word=False, engine_equal=False):
        scene = fog_scene()
        main_files, twin_files = dump_files(scene.dump, 119, word43=word_main), dump_files(scene.dump, 119, word43=word_twin)
        if bin_flip:
            bad = bytearray(twin_files["pool-119.bin"])
            bad[0] ^= 1
            twin_files["pool-119.bin"] = bytes(bad)
        if json_other_word:
            info = json.loads(twin_files["pool-119.json"])
            info["params_words"][42] += 1
            twin_files["pool-119.json"] = json.dumps(info).encode()
        twin_image = scene.image
        main_image = scene.image.copy() if engine_equal else scene.image + np.float32(0.01)
        main = {"log": log_text([check_line(119)]), "code": 0, "report": run_report(), "dump": main_files, "pfm": pfm(main_image),
                "snapshot": scene.snapshot, "fog": None, "oracle": False}
        twin = dict(main, dump=twin_files, pfm=pfm(twin_image))
        return {"main": main, "twin": twin}

    def test_a_pair_that_differs_only_at_word_43_meets_the_gate(self):
        self.assert_verdict(self.run_case("lit-reseed", self.canned()), 0)
        facts = self.summary()["facts"]
        self.assertEqual(facts["params_word_43"], {"reseed": 5, "twin": 0})
        self.assertGreater(facts["engine_pixels_bitwise"], 0)
        self.assertEqual(self.summary()["commands"], self.commands(tokens(LIT_RESEED_LINE, o=self.outdir),
                                                                   tokens(LIT_TWIN_LINE, o=self.outdir / "twin")))
        self.assertEqual(self.calls(), ["argv-main.txt", "argv-twin.txt"])

    def test_a_pool_bin_that_differs_in_one_byte_fails_the_gate(self):
        self.assert_verdict(self.run_case("lit-reseed", self.canned(bin_flip=True)), 1)
        self.assertIn("pool-119.bin", self.reason())

    def test_a_json_that_differs_in_another_word_fails_the_gate(self):
        self.assert_verdict(self.run_case("lit-reseed", self.canned(json_other_word=True)), 1)
        self.assertIn("pool-119.json", self.reason())

    def test_a_reseed_run_without_the_switch_word_is_an_invalid_run(self):
        self.assert_verdict(self.run_case("lit-reseed", self.canned(word_main=0)), 3)
        self.assertIn("params_words[43]", self.reason())

    def test_a_twin_with_the_switch_word_is_an_invalid_run(self):
        self.assert_verdict(self.run_case("lit-reseed", self.canned(word_twin=5)), 3)
        self.assertIn("params_words[43]", self.reason())

    def test_an_identical_capture_fails_the_gate(self):
        self.assert_verdict(self.run_case("lit-reseed", self.canned(engine_equal=True)), 1)
        self.assertIn("engine.pfm", self.reason())

    def test_the_comparison_is_parsed_json_not_a_text_comparison(self):
        # the same document written with other whitespace is not a difference (control: a changed word is)
        canned = self.canned()
        info = json.loads(canned["twin"]["dump"]["pool-119.json"])
        canned["twin"]["dump"]["pool-119.json"] = json.dumps(info, indent=4, sort_keys=True).encode()
        self.assert_verdict(self.run_case("lit-reseed", canned), 0)


# --- the controls ----------------------------------------------------------------------------------------------------------------------
class Controls(Base):
    def test_the_fog_control_fails_the_gate_without_a_renderer_process(self):
        scene = fog_scene()
        self.assert_verdict(self.run_case("fog", image_canned(scene)), 0)
        before = self.calls()
        code = self.run_control("fog", "fog-at-opaque-depth")
        folder = self.outdir / "control-fog-at-opaque-depth"
        self.assert_verdict(code, 1, folder)
        self.assertEqual(self.calls(), before)   # RB17: a control invocation starts no renderer
        summary = self.summary(folder)
        self.assertEqual((summary["rig"], summary["control"]), ("fog", "fog-at-opaque-depth"))
        self.assertFalse(summary["judge"]["met"])
        self.assertGreater(summary["judge"]["p99"], 0.01)
        self.assertEqual(summary["commands"], [])
        discrimination = summary["control_discrimination"]
        self.assertGreater(discrimination["p99"], 0.01)
        self.assertEqual(discrimination["threshold"], 0.01)
        self.assertIn("control discrimination", self.stdout)
        self.assertIn("the control fails the gate", summary["reason"])

    def test_the_soft_control_fails_the_gate_without_a_renderer_process(self):
        scene = soft_scene()
        self.assert_verdict(self.run_case("soft", image_canned(scene)), 0)
        before = self.calls()
        code = self.run_control("soft", "soft-fade-off")
        folder = self.outdir / "control-soft-fade-off"
        self.assert_verdict(code, 1, folder)
        self.assertEqual(self.calls(), before)
        self.assertGreater(self.summary(folder)["control_discrimination"]["p99"], 0.01)

    def test_a_control_after_a_failed_gate_run_is_still_judged(self):
        scene = fog_scene()
        self.assert_verdict(self.run_case("fog", image_canned(scene, pfm=pfm(scene.control_image()))), 1)
        code = self.run_control("fog", "fog-at-opaque-depth")
        # the capture IS the control's reference: the control does not exceed the bound against itself
        self.assert_verdict(code, 0, self.outdir / "control-fog-at-opaque-depth")
        self.assertIn("did not discriminate", self.reason(self.outdir / "control-fog-at-opaque-depth"))

    def test_a_fixture_whose_control_is_not_discriminating_is_an_invalid_run(self):
        scene = fog_scene(sigma=0.0, source=(0.0, 0.0, 0.0))   # no fog: the control reference equals the plain one
        self.assert_verdict(self.run_case("fog", image_canned(scene)), 0)
        code = self.run_control("fog", "fog-at-opaque-depth")
        self.assert_verdict(code, 3, self.outdir / "control-fog-at-opaque-depth")
        self.assertIn("non-discriminating fixture: move the backdrop", self.reason(self.outdir / "control-fog-at-opaque-depth"))
        high = soft_scene(heights=(3.0, 3.1, 3.2, 3.3), size=0.3)   # small discs far above the floor: the fade is 1 everywhere
        self.assertIn(self.run_case("soft", image_canned(high)), (0, 1))   # a small disc may leave too small a region of interest: the gate run is not the point
        code = self.run_control("soft", "soft-fade-off")
        self.assert_verdict(code, 3, self.outdir / "control-soft-fade-off")
        self.assertIn("non-discriminating fixture", self.reason(self.outdir / "control-soft-fade-off"))

    def test_the_discrimination_is_computed_from_the_backgrounds_export(self):
        # the run's export is dense (sigma 0.02), the background's has no fog: with the background's export the control cannot discriminate
        scene = fog_scene(sigma=0.02, background_sigma=0.0, background_source=(0.0, 0.0, 0.0))
        self.assert_verdict(self.run_case("fog", image_canned(scene)), 0)
        code = self.run_control("fog", "fog-at-opaque-depth")
        self.assert_verdict(code, 3, self.outdir / "control-fog-at-opaque-depth")
        self.assertIn("non-discriminating fixture", self.reason(self.outdir / "control-fog-at-opaque-depth"))

    def test_the_folder_must_be_control_name(self):
        scene = fog_scene()
        self.assert_verdict(self.run_case("fog", image_canned(scene)), 0)
        wrong = self.outdir / "control-other"
        wrong.mkdir()
        code = self.run_control("fog", "fog-at-opaque-depth", outdir=wrong)
        self.assert_verdict(code, 3, wrong)
        self.assertIn("control-fog-at-opaque-depth", self.reason(wrong))

    def test_a_parent_without_a_gate_summary_is_refused(self):
        folder = self.tmp / "lonely" / "control-fog-at-opaque-depth"
        folder.mkdir(parents=True)
        self.reset_calls()
        code = self.run_control("fog", "fog-at-opaque-depth", outdir=folder)
        self.assert_verdict(code, 3, folder)
        self.assertIn("summary.json", self.reason(folder))
        self.assertEqual(self.calls(), [])

    def reset_calls(self):
        for path in self.tmp.glob("argv-*.txt"):
            path.unlink()

    def test_a_parent_summary_of_an_invalid_run_or_another_rig_is_refused(self):
        scene = fog_scene()
        self.assert_verdict(self.run_case("fog", image_canned(scene, code=1, log=log_text([check_line(119)], exit_line=1))), 3)
        code = self.run_control("fog", "fog-at-opaque-depth")
        self.assert_verdict(code, 3, self.outdir / "control-fog-at-opaque-depth")
        self.assertIn("gate run", self.reason(self.outdir / "control-fog-at-opaque-depth"))
        self.assert_verdict(self.run_case("fog", image_canned(scene)), 0)
        summary = self.summary()
        summary["rig"] = "fog-rt-off"
        (self.outdir / "summary.json").write_text(json.dumps(summary))
        code = self.run_control("fog", "fog-at-opaque-depth")
        self.assert_verdict(code, 3, self.outdir / "control-fog-at-opaque-depth")
        self.assertIn("rig", self.reason(self.outdir / "control-fog-at-opaque-depth"))

    def test_a_missing_capture_in_the_parent_is_an_invalid_run(self):
        scene = fog_scene()
        self.assert_verdict(self.run_case("fog", image_canned(scene)), 0)
        (self.outdir / "background" / "engine.pfm").unlink()
        code = self.run_control("fog", "fog-at-opaque-depth")
        self.assert_verdict(code, 3, self.outdir / "control-fog-at-opaque-depth")

    def test_the_control_names_are_mapped_to_the_references(self):
        self.assertEqual(check.CONTROL_REFERENCE, {"fog-at-opaque-depth": "fog-at-opaque", "soft-fade-off": "soft-off"})

    def test_a_control_on_another_rig_is_a_usage_error(self):
        scene = fog_scene()
        for rig, control in (("fog-rt-off", "fog-at-opaque-depth"), ("soft", "fog-at-opaque-depth"), ("fog", "soft-fade-off"),
                             ("soft-overflow", "soft-fade-off"), ("lit-reseed", "fog-at-opaque-depth"), ("soft-late", "soft-fade-off")):
            with self.subTest((rig, control)):
                code = self.run_case(rig, image_canned(scene), control=control)
                self.assertEqual(code, 2)
                self.assertIn("usage:", self.stderr)
                self.assertEqual(self.calls(), [])


# --- the additive acceptance -------------------------------------------------------------------------------------------------------------
class AdditiveRow(Base):
    def test_the_plain_capture_meets_both_judgements(self):
        scene = fog_scene()
        canned = image_canned(scene, pfm=pfm(scene.image))
        self.assert_verdict(self.run_case("fog-additive", canned), 0)
        summary = self.summary()
        self.assertTrue(summary["judge"]["plain"]["met"], summary["judge"])
        self.assertFalse(summary["judge"]["added_term"]["met"], summary["judge"])
        self.assertGreater(summary["facts"]["additive_discrimination"], 0.01)
        self.assertEqual(summary["reference"]["excluded_particles"], 8)   # the two alpha emitters' particles leave the region of interest
        self.assertRegex(self.stdout, r"additive discrimination: p99 \d")
        self.assertEqual(self.recorded_argv("main"), tokens(FOG_LINE, o=self.outdir))
        self.assertEqual(self.calls(), ["argv-background.txt", "argv-main.txt"])

    def test_a_capture_with_the_in_scatter_term_on_the_additive_discs_fails(self):
        scene = fog_scene()
        # the additive discs carry `C T + L` (the term added); the alpha discs stay as they are (they are excluded from the judgement)
        image = scene.image.copy()
        added = scene.added_term_image()
        additive_only = ref.render(scene.dump, scene.camera, scene.background, exclude=~ref.look(scene.dump)["additive"])
        mask = additive_only.roi
        image[mask] = added[mask]
        self.assert_verdict(self.run_case("fog-additive", image_canned(scene, pfm=pfm(image))), 1)
        self.assertIn("(a)", self.reason())

    def test_a_fixture_without_a_discriminating_added_term_is_an_invalid_run(self):
        scene = fog_scene(sigma=0.0, source=(0.0, 0.0, 0.0))   # no in-scatter anywhere: the added term changes nothing
        self.assert_verdict(self.run_case("fog-additive", image_canned(scene)), 3)
        self.assertIn("non-discriminating fixture", self.reason())

    def test_a_pool_without_an_additive_particle_is_an_invalid_run(self):
        scene = fog_scene()
        dump = dict(scene.dump)
        flags = dump["emitters"][2].copy()
        flags[ref.E_FLAGS] = int(flags[ref.E_FLAGS]) & ~ref.EMITTER_FLAG_ADDITIVE
        emitters = list(dump["emitters"])
        emitters[2] = flags
        dump["emitters"] = emitters
        canned = image_canned(scene, dump=dump_files(dump, 119))
        self.assert_verdict(self.run_case("fog-additive", canned), 3)
        self.assertIn("additive", self.reason())


# --- crashes, timeouts and arguments ---------------------------------------------------------------------------------------------------------
class Crashes(Base):
    def test_a_busy_gpu_is_an_invalid_run(self):
        self.assert_verdict(self.run_case("fog", image_canned(fog_scene()), busy=("phosphor",)), 3)
        self.assertIn("another GPU process", self.reason())

    def test_a_fallback_pipeline_is_an_invalid_run(self):
        canned = image_canned(fog_scene(), log=log_text([check_line(119)], pipelines="PIPELINES requests 120 | hits 118 | fallbacks 2 (draws 5) | compiled 2\n"))
        self.assert_verdict(self.run_case("fog", canned), 3)
        self.assertIn("fallback", self.reason())

    def test_a_missing_dump_file_is_an_invalid_run(self):
        scene = fog_scene()
        files = {name: data for name, data in scene.files.items() if not name.startswith("order-")}
        self.assert_verdict(self.run_case("fog", image_canned(scene, dump=files)), 3)
        self.assertIn("order-119.bin", self.reason())

    def test_an_unexpected_exception_is_an_invalid_run(self):
        def boom(*arguments, **options):
            raise RuntimeError("boom")
        self.assert_verdict(self.run_case("fog", image_canned(fog_scene()), patched_run=boom), 3)
        self.assertIn("RuntimeError: boom", self.reason())

    def test_a_failed_summary_write_is_an_invalid_run(self):
        def refuse(outdir, summary):
            raise OSError("disk full")
        code = self.run_case("fog", image_canned(fog_scene()), patched_write=refuse)
        self.assertEqual(code, 3)
        self.assertIn("cannot write summary.json", self.stderr)

    def test_the_timeouts_of_every_process(self):
        recorded = []
        real = check.subprocess.run

        def spy(command, *arguments, **options):
            recorded.append((pathlib.Path(command[0]).name, options.get("timeout")))
            return real(command, *arguments, **options)
        self.assert_verdict(self.run_case("fog", image_canned(fog_scene()), patched_run=spy), 0)
        self.assertEqual(recorded, [("fake-renderer", 120), ("fake-renderer", 120)])
        scene = mock.Mock(files=dump_files(soft_dump(frame=599), 599), image=soft_scene().image, snapshot=soft_scene().snapshot)
        recorded.clear()
        self.assert_verdict(self.run_case("soft-late-async", late_canned(scene, 599), patched_run=spy), 0)
        self.assertEqual(recorded, [("fake-renderer", 200), ("particle_resim_cli", 30)])

    def test_a_renderer_that_hangs_is_an_invalid_run(self):
        def hang(command, *arguments, **options):
            raise check.subprocess.TimeoutExpired(command, options.get("timeout"))
        self.assert_verdict(self.run_case("fog", image_canned(fog_scene()), patched_run=hang), 3)
        self.assertIn("timed out", self.reason())


class Usage(Base):
    def test_bad_arguments_exit_two(self):
        scene = fog_scene()
        for arguments in ([], [str(self.renderer)], [str(self.renderer), str(self.outdir), "bogus"],
                          [str(self.renderer), str(self.outdir), "fog", "--control", "bogus"],
                          [str(self.renderer), str(self.outdir), "fog-apple9", "--control", "fog-at-opaque-depth"],
                          [str(self.tmp / "missing"), str(self.outdir), "fog"], [str(self.renderer), str(self.outdir), "fog", "--control"]):
            with self.subTest(arguments=arguments):
                code = self.run_case("fog", image_canned(scene), arguments=arguments)
                self.assertEqual(code, 2)
                self.assertIn("usage:", self.stderr)

    def test_the_controls_of_the_rigs(self):
        self.assertEqual(check.RIGS["fog"]["controls"], ("fog-at-opaque-depth",))
        self.assertEqual(check.RIGS["soft"]["controls"], ("soft-fade-off",))
        for rig, spec in check.RIGS.items():
            if rig not in ("fog", "soft"):
                self.assertEqual(spec["controls"], (), rig)


# --- the key module ----------------------------------------------------------------------------------------------------------------------
KEY_LINES = [  # (name, gate, threshold, controls, rig)
    ("particles-fog@apple9", "PAR-6", "par6", [], "fog-apple9"),
    ("particles-fog@rt-off", "PAR-6", "par6", [], "fog-rt-off"),
    ("particles-fog@additive", None, None, [], "fog-additive"),
    ("particles-soft@overflow", "PAR-7", "par7", [], "soft-overflow"),
    ("particles-soft@temporal", "PAR-7", "par7", [], "soft-temporal"),
    ("particles-soft@apple9", None, None, [], "soft-apple9"),
    ("particles-soft@async", None, None, [], "soft-async"),
    ("particles-soft@transients", None, None, [], "soft-transients"),
    ("particles-soft@transparency-off", None, None, [], "soft-transparency-off"),
    ("particles-soft-late", None, None, [], "soft-late"),
    ("particles-soft-late@async-compile", None, None, [], "soft-late-async"),
    ("particles-lit-sun@reseed", None, None, [], "lit-reseed"),
]
FOUR_ROWS = [("particles-fog", "PAR-6", "par6", ["fog-at-opaque-depth"], "fog", "04"),
             ("particles-soft", "PAR-7", "par7", ["soft-fade-off"], "soft", "04")]
SCRIPT = "tools/f16_particle_media_check.sh"


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def keys_without(folder, skip):
    """A key folder of symlinks to every module of tools/f16_keys except `skip` (a registry that lacks one module)."""
    folder.mkdir(parents=True)
    for path in sorted((REPO / "tools" / "f16_keys").glob("*.py")):
        if path.name != skip:
            os.symlink(path, folder / path.name)
    return folder


class Registry(unittest.TestCase):
    def test_the_module_keys_are_the_twelve_script_keys_and_the_clip_key(self):
        registry = f16_check.load_registry()
        for name, gate, threshold, controls, rig in KEY_LINES:
            with self.subTest(name):
                spec = registry.keys[name]
                self.assertEqual((spec["module"], spec["owner"], spec["kind"], spec["scene"], spec["gated"]), ("35b", "35b", "script", None, True))
                self.assertEqual((spec["gate"], spec["threshold"], spec["controls"]), (gate, threshold, controls))
                self.assertEqual((spec["script"], spec["rig"]), (SCRIPT, rig))
                self.assertIn(spec["rig"], check.RIGS)
                self.assertEqual(f16_check.key_state(registry, name), "active")
                self.assertEqual(f16_check._numbers(spec), [])
                self.assertNotIn("folder_extra", spec)   # RB11: dead on a script key
        clip = registry.keys["clip-particles-light"]
        self.assertEqual((clip["module"], clip["owner"], clip["kind"], clip["gate"], clip["gated"]), ("35b", "35b", "particles-clip", "temporal", True))
        self.assertEqual(clip["controls"], ["stale-clip", "reseed"])
        self.assertEqual(f16_check.key_state(registry, "clip-particles-light"), "active")

    def test_04s_two_rows_became_script_keys(self):
        registry = f16_check.load_registry()
        for name, gate, threshold, controls, rig, module in FOUR_ROWS:
            with self.subTest(name):
                spec = registry.keys[name]
                self.assertEqual(spec, {"gate": gate, "kind": "script", "owner": "35b", "threshold": threshold, "controls": controls,
                                        "scene": None, "gated": True, "script": SCRIPT, "rig": rig, "module": module})
                self.assertEqual(f16_check.key_state(registry, name), "active")
                self.assertEqual(list(check.RIGS[rig]["controls"]), controls)
        self.assertEqual(f16_check.key_state(registry, "pending:temporal:35b"), "retired")

    def test_the_gates_par6_and_par7_are_active(self):
        table = f16_check.gate_table(f16_check.load_registry())
        self.assertTrue(table["PAR-6"]["active"])
        self.assertTrue(table["PAR-7"]["active"])
        self.assertEqual(sorted(table["PAR-6"]["keys"]), ["particles-fog", "particles-fog@apple9", "particles-fog@rt-off"])
        self.assertEqual(sorted(table["PAR-7"]["keys"]), ["particles-soft", "particles-soft@overflow", "particles-soft@temporal"])

    def test_the_module_owns_exactly_fifteen_keys(self):
        registry = f16_check.load_registry()
        owned = sorted(name for name, spec in registry.keys.items() if spec["owner"] == "35b" and not name.startswith("pending:"))
        expected = sorted([row[0] for row in KEY_LINES] + ["particles-fog", "particles-soft", "clip-particles-light"])
        self.assertEqual(owned, expected)
        self.assertEqual(len(owned), 15)
        self.assertTrue(all(name in registry.activated for name in owned))

    def test_the_module_activates_in_this_order(self):
        module = load_module(KEY_PATH, "f16_keys_35b")
        self.assertEqual(module.ACTIVATES[:3], ["particles-fog", "particles-soft", "pending:temporal:35b"])
        self.assertEqual(module.ACTIVATES[3:], list(module.KEYS))
        self.assertEqual(sorted(module.KINDS), ["particles-clip"])

    def test_without_the_module_the_two_rows_are_pending_again(self):
        with tempfile.TemporaryDirectory(prefix="f16-35b-keys-") as folder:
            registry = f16_check.load_registry(keys_without(pathlib.Path(folder) / "keys", "35b.py"))
            self.assertEqual(f16_check.key_state(registry, "particles-fog"), "pending")
            self.assertEqual(f16_check.key_state(registry, "pending:temporal:35b"), "pending")
            with self.assertRaises(f16_check.RegistryError):
                f16_check.select(registry, ["particles-soft@temporal"])

    def test_plan_mode_prints_the_state_line_only_for_a_script_key(self):
        with tempfile.TemporaryDirectory(prefix="f16-35b-plan-") as folder:
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = f16_check.main(["--out", str(pathlib.Path(folder) / "plan"), "--only", "particles-fog", "--only", "particles-soft-late"])
            self.assertEqual(code, 0)
            lines = stdout.getvalue().splitlines()
            self.assertEqual(lines[0], "# particles-fog: active (ticket 35b, gate PAR-6)")
            self.assertEqual(lines[1], "# particles-soft-late: active (ticket 35b, gate None)")
            self.assertTrue(lines[2].startswith("NOT_EXECUTED"), lines[2])


class ModuleText(unittest.TestCase):
    def test_the_key_lines(self):
        text = KEY_PATH.read_text()
        block = text.split("# f16-keys begin")[1].split("# f16-keys end")[0]
        key_lines = [line for line in block.splitlines() if line.startswith('    "')]
        self.assertEqual([line.split('"')[1] for line in key_lines], [row[0] for row in KEY_LINES] + ["clip-particles-light"])
        for line in key_lines:
            self.assertLess(line.index('"kind"'), line.index('"scene"'))   # the runner doctest's regex (tests/test_transparency_validation.cpp:752)
        self.assertEqual(len(key_lines), 13)

    def test_the_module_imports_json_pathlib_and_sys_only(self):
        text = KEY_PATH.read_text()
        imports = sorted(line.split()[1] for line in text.splitlines() if line.startswith(("import ", "from ")))
        self.assertEqual(imports, ["json", "pathlib", "sys"])
        extra = sorted(line.split()[1] for line in (text + "\nimport numpy\n").splitlines() if line.startswith(("import ", "from ")))
        self.assertNotEqual(extra, ["json", "pathlib", "sys"])   # canary

    def test_no_number_in_the_module(self):
        def numbers(text):
            return [node.value for node in ast.walk(ast.parse(text)) if isinstance(node, ast.Constant)
                    and isinstance(node.value, (int, float)) and not isinstance(node.value, bool)]
        self.assertEqual(numbers(KEY_PATH.read_text()), [])
        self.assertEqual(numbers(KEY_PATH.read_text() + "\nX = 1\n"), [1])   # canary

    def test_no_numeric_value_in_the_registry_specs(self):
        registry = f16_check.load_registry()
        for name, spec in registry.keys.items():
            if spec["owner"] == "35b":
                self.assertEqual(f16_check._numbers(spec), [], name)


class Wrapper(unittest.TestCase):
    def test_the_wrapper_is_the_uv_line_of_the_light_wrapper_and_not_executable(self):
        path = HERE / "f16_particle_media_check.sh"
        lines = path.read_text().splitlines()
        self.assertEqual(lines[0], "#!/bin/zsh")
        self.assertIn('exec uv run --offline --no-project --python 3.13 --with numpy python -I "${0:A:h}/f16_particle_media_check.py" "$@"', lines)
        self.assertFalse(os.access(path, os.X_OK))


class Hygiene(unittest.TestCase):
    def test_the_backend_never_runs_a_subprocess_without_a_timeout(self):
        tree = ast.parse((HERE / "f16_particle_media_check.py").read_text())
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                 and node.func.attr == "run" and isinstance(node.func.value, ast.Name) and node.func.value.id == "subprocess"]
        self.assertGreaterEqual(len(calls), 2)
        for call in calls:
            self.assertIn("timeout", [keyword.arg for keyword in call.keywords])

    def test_the_backend_writes_one_summary_and_the_logs_and_deletes_nothing(self):
        tree = ast.parse((HERE / "f16_particle_media_check.py").read_text())
        attributes = [node.func.attr for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)]
        self.assertEqual(attributes.count("write_text"), 1)   # OUTDIR/summary.json
        self.assertEqual(attributes.count("write_bytes"), 0)
        for forbidden in ("unlink", "rmtree", "remove", "rename", "copy", "copyfile", "move", "chmod"):
            self.assertNotIn(forbidden, attributes)


class JudgedFrameFallbacks(unittest.TestCase):
    """Closure attempt 7 (WP EXCL, task 2): the late async-compile run omits --pipeline-sync, so its first frame draws with the generic
    pipeline (F3); the fallback draws are judged from the first judged frame (report pipelines.lastFallbackFrame), not from start-up.
    Failing first: the start-up total condemned every such run; a fallback draw in a judged frame still fails."""

    def problems(self, last, command):
        report = {"particles": {"first_step_frame": 60}, "pipelines": {"fallbackDraws": 8, "lastFallbackFrame": last}}
        return [p for p in check.process_problems(check.Result(0, "PIPELINES requests 120 | hits 118 | fallbacks 1 (draws 8) | compiled 2\nEXIT 0\n", report, tuple(command))) if "fallback" in p]

    def test_the_first_frame_draws_pass_and_a_draw_in_a_judged_frame_fails(self):
        command = check.rig_command("/bin/phosphor", pathlib.Path("/tmp/x"), "soft-late-async")
        self.assertNotIn("--pipeline-sync", command)
        self.assertEqual(self.problems(0, command), [])
        self.assertEqual(len(self.problems(60, command)), 1)
        self.assertEqual(len(check.process_problems(check.Result(0, "PIPELINES requests 120 | hits 118 | fallbacks 1 (draws 8) | compiled 2\nEXIT 0\n", {"pipelines": {"fallbackDraws": 8}}, tuple(command)))), 1)


if __name__ == "__main__":
    unittest.main(verbosity=1)
