#!/usr/bin/env python3
"""F16 ticket 18a (brief 18a1): tests of tools/f16_blend_ray.py, the backend of the SHD-1 / SHD-3 keys and the acceptance keys of
tools/f16_keys/18a.py.

B1 the plans (every rig's and control's arms and commands against literals typed below from tests/test_rt_blend.cpp:576-597 and the brief);
B2 the per-arm rule through `main` against a fake renderer (a script in a temporary folder that prints exactly the forms the engine prints,
Engine forms of the brief: no GPU, no lock, the wrapper is never run); B3-B7 the judges and `main`.

Run offline (also `ctest -R f16_blend_ray_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_blend_ray.py [Class ...]
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import shutil
import sys
import tempfile
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import capture_run  # noqa: E402
import f15_check  # noqa: E402
import f16_blend_ray as blend  # noqa: E402

# --- literals typed from tests/test_rt_blend.cpp:576-597 and the brief (item 5) ---------------------------------------------------------
COVERAGE = ("--scene procedural --bench 2 --material-scenario {scene} --render-path visibility --geometry-path mesh --rt on --shadows rt "
            "--lighting legacy --gi off --reflections off --ao off --lighting-denoise off --resolution 1280x720 --frames 128 --warmup 0 "
            "--fixed-timestep --lighting-seed 1 --no-ui --no-vsync --no-gpu-timing --pipeline-sync --offscreen")
GHOST = ("--scene procedural --bench 2 --material-scenario {scene} --render-path visibility --geometry-path mesh --resolution 1280x720 "
         "--frames 64 --warmup 0 --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --no-gpu-timing --pipeline-sync --offscreen")
MODES = {
    "A": ("--rt on --shadows rt --lighting restir --gi ddgi --gi-grid 16x8x16 --gi-rays 64 --reflections rt --ao rtao --lighting-denoise custom "
          "--atmosphere on --atmo-freeze-clock --fog on --clouds off"),
    "B": "--rt on --shadows rt --lighting clustered --gi cache --reflections rt --ao rtao --lighting-denoise custom",
    "C": "--rt on --shadows rt --lighting brute --gi restir --reflections rt --ao rtao --lighting-denoise custom",
}
OVERFLOW = ("--debug-meshlets", "1", "--debug-meshlets-corrupt", "count")
APPLE9 = ("--force-family", "apple9")
ASYNC = ("--debug-async-compute",)
TRANSIENTS = ("--debug-graph-transients",)
TLAS_OPAQUE = ("--debug-transparency-corrupt", "tlas-opaque")
CASTER_OPAQUE = ("--debug-transparency-corrupt", "caster-opaque")
TRANSPARENCY_OFF = ("--transparency", "off")
SHADOWS_OFF = ("--shadows", "off")
DEBUG_RT = ("--debug-rt", "1", "--frames", "16")
SHORT = ("--frames", "16")
PANES, TWIN, GHOST_PANE, GHOST_NONE = "coverage-shadow-panes-sun", "coverage-shadow-opaque-twin", "blend-ghost", "blend-ghost-none"
BINARY, OUT = pathlib.Path("/fake/phosphor-binary"), pathlib.Path("/fake/out")


def A(name, scene, form, extras=(), capture=True, snap=False, contract="plain"):
    return blend.Arm(name, scene, form, tuple(extras), capture, snap, contract)


PROBES = ("primary", "shadow", "ao", "diffuse")
CORRUPTIONS = ("transform", "mask", "blas")
# rig -> (judge, gate arms, {control: arms})
RIG_TABLE = {
    "coverage-rt": ("shd1", [A("coverage", PANES, "f15")], {"caster-opaque": [A("coverage", PANES, "f15", CASTER_OPAQUE)]}),
    "coverage-rt-apple9": ("shd1", [A("coverage", PANES, "f15", APPLE9)],
                           {"caster-opaque": [A("coverage", PANES, "f15", CASTER_OPAQUE + APPLE9)]}),
    "coverage-checks": ("checks",
                        [A(f"{short}-{probe}", scene, "coverage", DEBUG_RT + ("--rt-probe", probe), capture=False, contract="debug-rt")
                         for short, scene in (("panes", PANES), ("twin", TWIN)) for probe in PROBES],
                        {f"rt-corrupt-{x}": [A(f"panes-corrupt-{x}", PANES, "coverage", DEBUG_RT + ("--debug-rt-corrupt", x), capture=False,
                                               contract="debug-rt")] for x in CORRUPTIONS}),
    "coverage-twin": ("twin", [A("panes", PANES, "coverage", SHORT, snap=True), A("twin", TWIN, "coverage", SHORT)],
                      {"shadows-off": [A("panes-shadows-off", PANES, "coverage", SHORT + SHADOWS_OFF, snap=True),
                                       A("twin", TWIN, "coverage", SHORT)]}),
}
for _mode in "ABC":
    RIG_TABLE[f"ghost-{_mode}"] = ("ulp", [A("pane", GHOST_PANE, f"ghost-{_mode}"), A("none", GHOST_NONE, f"ghost-{_mode}")],
                                   {"tlas-opaque": [A("pane-tlas", GHOST_PANE, f"ghost-{_mode}", TLAS_OPAQUE),
                                                    A("none", GHOST_NONE, f"ghost-{_mode}")]})
RIG_TABLE["ghost-A-overflow"] = (
    "ulp", [A("pane", GHOST_PANE, "ghost-A", OVERFLOW, contract="overflow"), A("none", GHOST_NONE, "ghost-A", OVERFLOW, contract="overflow")],
    {"tlas-opaque": [A("pane-tlas", GHOST_PANE, "ghost-A", OVERFLOW + TLAS_OPAQUE, contract="overflow"),
                     A("none", GHOST_NONE, "ghost-A", OVERFLOW, contract="overflow")]})
RIG_TABLE["ghost-A-apple9"] = (
    "ulp", [A("pane", GHOST_PANE, "ghost-A", APPLE9), A("none", GHOST_NONE, "ghost-A", APPLE9)],
    {"tlas-opaque": [A("pane-tlas", GHOST_PANE, "ghost-A", APPLE9 + TLAS_OPAQUE), A("none", GHOST_NONE, "ghost-A", APPLE9)]})
RIG_TABLE["ghost-A-async"] = (
    "ulp", [A("pane-async", GHOST_PANE, "ghost-A", ASYNC), A("pane", GHOST_PANE, "ghost-A")],
    {"tlas-opaque": [A("pane-async-tlas", GHOST_PANE, "ghost-A", ASYNC + TLAS_OPAQUE), A("pane", GHOST_PANE, "ghost-A")]})
RIG_TABLE["ghost-A-transients"] = (
    "ulp", [A("pane-transients", GHOST_PANE, "ghost-A", TRANSIENTS), A("pane", GHOST_PANE, "ghost-A")],
    {"tlas-opaque": [A("pane-transients-tlas", GHOST_PANE, "ghost-A", TRANSIENTS + TLAS_OPAQUE), A("pane", GHOST_PANE, "ghost-A")]})
RIG_TABLE["ghost-lights"] = (
    "lights", [A("pane", GHOST_PANE, "ghost-A", capture=False, snap=True), A("none", GHOST_NONE, "ghost-A", capture=False, snap=True)],
    {"transparency-off": [A("pane-off", GHOST_PANE, "ghost-A", TRANSPARENCY_OFF, capture=False, snap=True),
                          A("none", GHOST_NONE, "ghost-A", capture=False, snap=True)]})
RIG_TABLE["ghost-checks"] = ("checks", [A("pane-debug-rt", GHOST_PANE, "ghost-A", ("--debug-rt", "1"), capture=False, contract="debug-rt")], {})
# brief 18b1 (item 3): the CSM rigs
CACHE = ("--shadow-cache", "on")
# D12 (battery attempt 4): F14 off, so the scene sun reaches the room (the clock sun of F14 lies behind its back wall).
GHOST_CSM = ("--rt off --shadows csm --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --atmosphere off "
             "--fog off --clouds off")
RIG_TABLE["coverage-csm"] = ("shd2", [A("coverage", PANES, "f15csm")], {"caster-opaque": [A("coverage", PANES, "f15csm", CASTER_OPAQUE)]})
RIG_TABLE["coverage-csm-cache"] = ("shd2", [A("coverage", PANES, "f15csm", CACHE)],
                                   {"caster-opaque": [A("coverage", PANES, "f15csm", CACHE + CASTER_OPAQUE)]})
RIG_TABLE["coverage-csm-apple9"] = ("shd2", [A("coverage", PANES, "f15csm", APPLE9)],
                                    {"caster-opaque": [A("coverage", PANES, "f15csm", CASTER_OPAQUE + APPLE9)]})
RIG_TABLE["coverage-csm-async"] = ("ulp", [A("coverage-async", PANES, "f15csm", ASYNC), A("coverage", PANES, "f15csm")],
                                   {"caster-opaque": [A("coverage-async-opaque", PANES, "f15csm", ASYNC + CASTER_OPAQUE),
                                                      A("coverage", PANES, "f15csm")]})
RIG_TABLE["coverage-csm-transients"] = ("ulp", [A("coverage-transients", PANES, "f15csm", TRANSIENTS), A("coverage", PANES, "f15csm")],
                                        {"caster-opaque": [A("coverage-transients-opaque", PANES, "f15csm", TRANSIENTS + CASTER_OPAQUE),
                                                           A("coverage", PANES, "f15csm")]})
RIG_TABLE["ghost-csm"] = ("ulp", [A("pane", GHOST_PANE, "ghost-csm"), A("none", GHOST_NONE, "ghost-csm")],
                          {"caster-opaque": [A("pane-opaque", GHOST_PANE, "ghost-csm", CASTER_OPAQUE), A("none", GHOST_NONE, "ghost-csm")]})
# Closure round (attempt 7), decision D12's coverage gap: the CSM froxel source with a ghost pane -- the open scenes (no room) under F14 ON: the
# atmosphere's frozen clock sun and the froxel fog (which reads the CSM depth maps).  The command is the one of the original ghost CSM rig of
# tests/test_csm_blend.cpp (before D12 switched F14 off), typed here.
OPEN_PANE, OPEN_NONE = "blend-ghost-open", "blend-ghost-open-none"
GHOST_CSM_FOG = ("--rt off --shadows csm --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --atmosphere on "
                 "--atmo-freeze-clock --fog on --clouds off")
RIG_TABLE["ghost-csm-fog"] = ("ulp", [A("pane", OPEN_PANE, "ghost-csm-fog"), A("none", OPEN_NONE, "ghost-csm-fog")],
                              {"caster-opaque": [A("pane-opaque", OPEN_PANE, "ghost-csm-fog", CASTER_OPAQUE), A("none", OPEN_NONE, "ghost-csm-fog")]})
CSM_RIGS = ("coverage-csm", "coverage-csm-cache", "coverage-csm-apple9", "coverage-csm-async", "coverage-csm-transients", "ghost-csm",
            "ghost-csm-fog")


def tokens(template, scene, mode=None):
    return template.format(scene=scene).split() + (MODES[mode].split() if mode else [])


def captured(command, name, frame, snap=False):
    command = command + ["--capture-linear", f"{OUT}/{name}.pfm", "--capture-linear-frame", str(frame), "--capture-linear-signal", "hdr"]
    if snap:
        command += ["--export-reference", f"{OUT}/{name}-snap", "--export-reference-frame", str(frame)]
    return command + ["--report", f"{OUT}/{name}.json"]


def with_frames(command, frames):
    command = list(command)
    command[command.index("--frames") + 1] = str(frames)
    return command


def with_option(command, option, value):
    command = list(command)
    command[command.index(option) + 1] = value
    return command


def command_of(rig, control, name):
    return blend.build_command(BINARY, OUT, {a.name: a for a in blend.plan(rig, control)["arms"]}[name])


class PlanCases(unittest.TestCase):
    def test_b1_the_rigs_and_their_arms(self):
        self.assertEqual(sorted(blend.RIGS), sorted(RIG_TABLE))
        for rig, (judge, gate, controls) in RIG_TABLE.items():
            with self.subTest(rig=rig):
                plan = blend.plan(rig, None)
                self.assertEqual((plan["judge"], plan["arms"]), (judge, gate))
                self.assertEqual(sorted(blend.RIGS[rig]["controls"]), sorted(controls))
                for control, arms in controls.items():
                    with self.subTest(rig=rig, control=control):
                        control_plan = blend.plan(rig, control)
                        self.assertEqual((control_plan["judge"], control_plan["arms"]), (judge, arms))

    def test_b1_the_launcher_forms_are_the_typed_ones(self):
        self.assertEqual(blend.COVERAGE, COVERAGE)
        self.assertEqual(blend.GHOST, GHOST)
        self.assertEqual(blend.MODES, MODES)

    def test_b1_the_coverage_and_ghost_commands(self):
        panes = tokens(COVERAGE, PANES)
        self.assertEqual(command_of("coverage-twin", None, "panes"),
                         [str(BINARY)] + captured(with_frames(panes, 16), "panes", 15, snap=True))
        self.assertEqual(command_of("coverage-twin", "shadows-off", "panes-shadows-off"),
                         [str(BINARY)] + captured(with_option(with_frames(panes, 16), "--shadows", "off"), "panes-shadows-off", 15, snap=True))
        self.assertEqual(command_of("coverage-twin", None, "twin"),
                         [str(BINARY)] + captured(with_frames(tokens(COVERAGE, TWIN), 16), "twin", 15))
        self.assertEqual(command_of("coverage-checks", None, "panes-primary"),
                         [str(BINARY)] + with_frames(panes, 16) + ["--debug-rt", "1", "--rt-probe", "primary", "--report", f"{OUT}/panes-primary.json"])
        self.assertEqual(command_of("coverage-checks", "rt-corrupt-mask", "panes-corrupt-mask"),
                         [str(BINARY)] + with_frames(panes, 16) + ["--debug-rt", "1", "--debug-rt-corrupt", "mask", "--report",
                                                                   f"{OUT}/panes-corrupt-mask.json"])
        self.assertEqual(command_of("ghost-A", None, "pane"), [str(BINARY)] + captured(tokens(GHOST, GHOST_PANE, "A"), "pane", 63))
        self.assertEqual(command_of("ghost-B", None, "none"), [str(BINARY)] + captured(tokens(GHOST, GHOST_NONE, "B"), "none", 63))
        self.assertEqual(command_of("ghost-C", "tlas-opaque", "pane-tlas"),
                         [str(BINARY)] + captured(tokens(GHOST, GHOST_PANE, "C") + list(TLAS_OPAQUE), "pane-tlas", 63))
        self.assertEqual(command_of("ghost-A-overflow", "tlas-opaque", "pane-tlas"),
                         [str(BINARY)] + captured(tokens(GHOST, GHOST_PANE, "A") + list(OVERFLOW + TLAS_OPAQUE), "pane-tlas", 63))
        self.assertEqual(command_of("ghost-A-apple9", None, "none"),
                         [str(BINARY)] + captured(tokens(GHOST, GHOST_NONE, "A") + list(APPLE9), "none", 63))
        self.assertEqual(command_of("ghost-lights", "transparency-off", "pane-off"),
                         [str(BINARY)] + tokens(GHOST, GHOST_PANE, "A") + ["--transparency", "off", "--export-reference", f"{OUT}/pane-off-snap",
                                                                          "--export-reference-frame", "63", "--report", f"{OUT}/pane-off.json"])
        self.assertEqual(command_of("ghost-checks", None, "pane-debug-rt"),
                         [str(BINARY)] + tokens(GHOST, GHOST_PANE, "A") + ["--debug-rt", "1", "--report", f"{OUT}/pane-debug-rt.json"])

    def test_b1_ghost_arms_hold_the_tokens_of_their_own_mode_only(self):
        for mode, token in (("A", "ddgi"), ("B", "cache"), ("C", "restir")):
            for arm in blend.plan(f"ghost-{mode}", None)["arms"]:
                command = " ".join(blend.build_command(BINARY, OUT, arm))
                self.assertIn(MODES[mode], command)
                for other in "ABC":
                    if other != mode:
                        self.assertNotIn(MODES[other], command)
        for rig in ("ghost-A", "ghost-B"):
            for arm in blend.plan(rig, None)["arms"]:
                self.assertNotIn("--gi restir", " ".join(blend.build_command(BINARY, OUT, arm)))
        for arm in blend.plan("ghost-C", None)["arms"]:
            self.assertIn("--gi restir", " ".join(blend.build_command(BINARY, OUT, arm)))

    def test_b1_the_f15_arm_is_the_f15_capture_command(self):
        folder = OUT / "coverage"
        plain = f15_check.capture_command(BINARY, "coverage-shadow-panes-sun@rt", folder)
        self.assertEqual(command_of("coverage-rt", None, "coverage"), plain)
        for needle in ("--material-scenario coverage-shadow-panes-sun", "--lighting-denoise off", "--capture-linear-accumulate 8",
                       "--capture-linear-signal hdr", "--pipeline-sync", f"--capture-linear {folder}/engine.pfm", f"--report {folder}/report.json",
                       f"--export-reference {folder}/snapshot"):
            self.assertIn(needle, " ".join(plain))
        self.assertNotIn("--debug-transparency-corrupt", plain)
        self.assertNotIn("--force-family", plain)
        control = command_of("coverage-rt", "caster-opaque", "coverage")
        self.assertEqual(control.count("--debug-transparency-corrupt"), 1)
        self.assertEqual(control[control.index("--debug-transparency-corrupt") + 1], "caster-opaque")
        self.assertLess(control.index("--debug-transparency-corrupt"), control.index("--capture-linear"))
        for control_name in (None, "caster-opaque"):
            command = command_of("coverage-rt-apple9", control_name, "coverage")
            self.assertEqual(command.count("--force-family"), 1)
            self.assertEqual(command[command.index("--force-family") + 1], "apple9")
            self.assertLess(command.index("--force-family"), command.index("--capture-linear"))
            self.assertEqual(command.count("--pipeline-sync"), 1)
            self.assertEqual(command.count("--debug-transparency-corrupt"), 1 if control_name else 0)

    def test_b1_usage_errors_exit_2_without_a_renderer_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            renderer = tmp / "phosphor-fake"
            renderer.write_text("#!/bin/sh\necho called >> \"$(dirname \"$0\")/calls.txt\"\n")
            os.chmod(renderer, 0o755)
            cases = [([str(renderer), str(tmp / "o"), "no-such-rig"], "unknown rig"),
                     ([str(renderer), str(tmp / "o"), "ghost-A", "--control", "no-such-control"], "unknown control"),
                     ([str(renderer), str(tmp / "o"), "coverage-rt", "--control", "tlas-opaque"], "tlas-opaque"),
                     ([str(renderer), str(tmp / "o"), "coverage-rt-apple9", "--control", "tlas-opaque"], "tlas-opaque"),
                     ([str(renderer), str(tmp / "o"), "ghost-checks", "--control", "tlas-opaque"], "tlas-opaque"),
                     ([str(renderer), str(tmp / "o"), "ghost-checks", "--control", "transparency-off"], "transparency-off"),
                     ([str(tmp / "missing-binary"), str(tmp / "o"), "ghost-A"], "not a file"),
                     ([str(renderer), str(tmp / "o")], "expected")]
            for argv, fragment in cases:
                with self.subTest(argv=argv[2:]):
                    err = io.StringIO()
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                        code = blend.main(argv)
                    self.assertEqual(code, 2)
                    self.assertIn("usage", err.getvalue())
                    self.assertIn(fragment, err.getvalue())
            self.assertFalse((tmp / "calls.txt").exists())


# --- B2: the per-arm rule through the fake renderer -------------------------------------------------------------------------------------
# Engine forms the fake prints (Engine forms of the brief): src/pipeline/pipeline_registry.cpp:24-26, src/app/engine.cpp:1145 (`RT checks`),
# :2460-2467 (`RT check frame`), :2416 (`missing same-frame readback`), :1172 (`MESHLETS checks`), :2304 (`MESHLETS frame`), src/main.cpp:67.
PIPELINES = ("PIPELINES requests 10 | archive hits 10, misses 0, unavailable 0 (miss rate 0.0%) | fallbacks 0 (draws 0) | failures 0 | "
             "reloads 0 (failed 0) | compile retries 0\n")
RT_PASS = "RT checks 900 failures 0 | PASS | edge-excluded rays 3 of 1200\n"
RT_FAIL = "RT checks 16 failures 3 | FAIL | edge-excluded rays 3 of 1200\n"
RT_FRAME = "RT check frame {frame} | checked 70 ambiguous 0 edge-excluded 0 skipped 0 unsupported 0 | failures {failures} opaque-alpha {alpha} invalid-mesh 0 | {verdict}\n"
MESHLET_FRAME = ("MESHLETS frame 0 | history valid (generation 1, last reset: none) | candidates 0 | ambiguous A 0 B 0 | occluded B 0 | FAIL | "
                 "overflow: overflow 1 gate 0 (capacity 4); \n")
MESHLET_SUMMARY = "MESHLETS checks 64 | failures 64 | FAIL\n"
MISSING_READBACK = "RT check frame 4 | FAIL: missing same-frame readback\n"

FAKE_RENDERER = """#!/bin/sh
here="$(dirname "$0")"
{ printf '%s\\n' "$@"; printf '===\\n'; } >> "$here/calls.txt"
previous=""
pfm=""
report=""
snap=""
for argument in "$@"; do
    case "$previous" in
        --capture-linear) pfm="$argument" ;;
        --report) report="$argument" ;;
        --export-reference) snap="$argument" ;;
    esac
    previous="$argument"
done
run="$(basename "$report" .json)"
[ "$run" = report ] && run="$(basename "$(dirname "$report")")"
canned="$here/canned/$run"
[ -n "$pfm" ] && [ -f "$canned/capture.pfm" ] && cp "$canned/capture.pfm" "$pfm"
[ -n "$report" ] && [ -f "$canned/report.json" ] && cp "$canned/report.json" "$report"
[ -n "$snap" ] && [ -d "$canned/snap" ] && cp -R "$canned/snap" "$snap"
cat "$canned/log.txt"
if [ -f "$canned/signal.txt" ]; then kill -9 $$; fi
exit "$(cat "$canned/exit.txt")"
"""


def pfm_bytes(image):
    image = np.asarray(image, dtype=np.float32)
    header = f"PF\n{image.shape[1]} {image.shape[0]}\n-1.0\n".encode()
    return header + np.ascontiguousarray(image[::-1], dtype="<f4").tobytes()


def merge(target, update):
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            merge(target[key], value)
        else:
            target[key] = value
    return target


class Harness(unittest.TestCase):
    WIDTH, HEIGHT = 16, 8

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-blend-ray-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.renderer = self.tmp / "phosphor-fake"
        self.renderer.write_text(FAKE_RENDERER)
        os.chmod(self.renderer, 0o755)
        self.ps = self.tmp / "ps.txt"
        self.ps.write_text("")
        for patch in (mock.patch.dict(os.environ, {"F16_GPU_LOCK_PS_FILE": str(self.ps)}),
                      mock.patch.object(blend, "extent", lambda command: (self.WIDTH, self.HEIGHT))):
            patch.start()
            self.addCleanup(patch.stop)
        self.outdir = self.tmp / "out"
        self.rig, self.control, self.plan, self.arms = None, None, None, {}

    def image(self, value=0.25):
        return np.full((self.HEIGHT, self.WIDTH, 3), value, dtype=np.float32)

    def report_for(self, arm):
        return {"gpu_allocations": 0, "hardware": {"effective_capabilities": "apple9" if "apple9" in arm.extras else "apple10"},
                "meshlets": {"overflow_frames": 64 if arm.contract == "overflow" else 0}, "rt": {"opaque_alpha_tests": 0}}

    def log_for(self, arm):
        if arm.contract == "overflow":
            return MESHLET_FRAME + MESHLET_SUMMARY + PIPELINES + "EXIT 1\n"
        if arm.contract == "debug-rt":
            failing = bool(self.control and self.control.startswith("rt-corrupt"))
            frames = RT_FRAME.format(frame=15, failures=3 if failing else 0, alpha=0, verdict="FAIL" if failing else "PASS")
            return frames + (RT_FAIL if failing else RT_PASS) + PIPELINES + f"EXIT {1 if failing else 0}\n"
        return PIPELINES + "EXIT 0\n"

    def exit_for(self, arm):
        if arm.contract == "overflow":
            return 1
        return 1 if arm.contract == "debug-rt" and self.control and self.control.startswith("rt-corrupt") else 0

    def canned(self, name, image=None, log=None, exit_code=None, report_update=None, report=True, pfm=True, signal=False, lights=0, scene=True):
        arm = self.arms[name]
        folder = self.tmp / "canned" / name
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        if arm.capture and pfm:
            (folder / "capture.pfm").write_bytes(pfm_bytes(self.image() if image is None else image))
        if report:
            (folder / "report.json").write_text(json.dumps(merge(self.report_for(arm), report_update or {})))
        (folder / "log.txt").write_text(log if log is not None else self.log_for(arm))
        (folder / "exit.txt").write_text(str(exit_code if exit_code is not None else self.exit_for(arm)))
        if signal:
            (folder / "signal.txt").write_text("kill")
        if arm.snap:
            (folder / "snap").mkdir()
            if scene:
                (folder / "snap" / "scene.json").write_text(json.dumps({"sampled_lights": [{"type": 1}] * lights}))

    def prepare(self, rig, control=None, clean=True):
        self.rig, self.control = rig, control
        self.plan = blend.plan(rig, control)
        self.arms = {a.name: a for a in self.plan["arms"]}
        for name in self.arms:
            self.canned(name)
        if clean:
            shutil.rmtree(self.outdir, ignore_errors=True)
            (self.tmp / "calls.txt").unlink(missing_ok=True)

    def run_main(self, rig=None, control=None, binary=None):
        control = control if control is not None else self.control
        argv = [str(binary or self.renderer), str(self.outdir), rig or self.rig] + (["--control", control] if control else [])
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = blend.main(argv)
        self.stdout, self.stderr = out.getvalue(), err.getvalue()
        return code

    def summary(self):
        return json.loads((self.outdir / "summary.json").read_text())

    def calls(self):
        path = self.tmp / "calls.txt"
        text = path.read_text() if path.exists() else ""
        return [block.splitlines() for block in text.split("===\n") if block]

    def verdict(self, expected):
        code = self.run_main()
        self.assertEqual(code, expected, self.stdout + self.stderr)
        self.assertEqual(self.summary()["exit"], expected)
        return self.summary()


class ArmRule(Harness):
    """B2: the per-arm rule (arm_problems, R13) through `main` and the fake renderer."""

    def invalid(self, fragment):
        summary = self.verdict(3)
        self.assertIn(fragment, summary["reason"])
        self.assertIn("invalid run", self.stdout)
        return summary

    def test_b2_a_valid_plain_run_is_judged(self):
        self.prepare("ghost-A")
        summary = self.verdict(0)
        self.assertEqual([r["name"] for r in summary["runs"]], ["pane", "none"])
        self.assertEqual([r["returncode"] for r in summary["runs"]], [0, 0])
        self.assertEqual([c[0] for c in self.calls()], ["--scene"] * 2)  # the fake records its arguments (argv without the program)
        self.assertIn("gate met", self.stdout)

    def test_b2_a_signal_a_missing_exit_line_and_a_wrong_status_are_invalid(self):
        self.prepare("ghost-A")
        self.canned("pane", signal=True)
        self.invalid("signal")
        self.prepare("ghost-A")
        self.canned("pane", log=PIPELINES)
        self.invalid("EXIT")
        self.prepare("ghost-A")
        self.canned("pane", log=PIPELINES + "EXIT 0\n", exit_code=1)
        self.invalid("EXIT")
        self.prepare("ghost-A")
        self.canned("pane", log=PIPELINES + "EXIT 1\n", exit_code=1)  # a plain arm exiting 1 is never a gate failure
        self.invalid("return code 1")

    def test_b2_pipelines_report_and_pfm_are_required(self):
        self.prepare("ghost-A")
        self.canned("pane", log=PIPELINES.replace("fallbacks 0 (draws 0)", "fallbacks 1 (draws 1)") + "EXIT 0\n")
        self.invalid("fallback")
        self.prepare("ghost-A")
        self.canned("pane", log="EXIT 0\n")
        self.invalid("fallback")
        self.prepare("ghost-A")
        self.canned("pane", report=False)
        self.invalid("report")
        self.prepare("ghost-A")
        self.canned("pane", pfm=False)
        self.invalid("PFM")
        self.prepare("coverage-rt")
        self.canned("coverage", pfm=False)
        self.invalid("PFM")

    def test_b2_an_apple9_arm_needs_apple9_in_the_effective_capabilities(self):
        self.prepare("ghost-A-apple9")
        self.verdict(0)
        self.prepare("ghost-A-apple9")
        self.canned("pane", report_update={"hardware": {"effective_capabilities": "apple10"}})
        self.invalid("apple9")
        self.prepare("coverage-rt-apple9")
        self.canned("coverage", report_update={"hardware": {"effective_capabilities": "apple10"}})
        self.invalid("apple9")

    def test_b2_an_overflow_arm_exits_1_with_the_meshlet_forms_and_64_overflow_frames(self):
        self.prepare("ghost-A-overflow")
        self.verdict(0)
        self.prepare("ghost-A-overflow")
        self.canned("pane", log=PIPELINES + "EXIT 0\n", exit_code=0)
        self.invalid("overflow")
        self.prepare("ghost-A-overflow")
        self.canned("pane", report_update={"meshlets": {"overflow_frames": 63}})
        self.invalid("overflow_frames")

    def test_b2_a_debug_rt_arm_passed_failed_or_invalid(self):
        self.prepare("ghost-checks")
        summary = self.verdict(0)
        arm = summary["judge"]["arms"]["pane-debug-rt"]
        self.assertEqual((arm["checks"], arm["failures"], arm["passed"]), (900, 0, True))
        self.prepare("coverage-checks")
        self.canned("panes-shadow", log=RT_FRAME.format(frame=15, failures=3, alpha=0, verdict="FAIL") + RT_FAIL + PIPELINES + "EXIT 1\n",
                    exit_code=1)
        summary = self.verdict(1)  # a valid failed check in a gate run: the gate failed, the run is evidence
        self.assertFalse(summary["judge"]["arms"]["panes-shadow"]["passed"])
        self.assertEqual(summary["judge"]["arms"]["panes-shadow"]["failures"], 3)
        self.assertIn("panes-shadow", summary["reason"])
        self.prepare("ghost-checks")
        self.canned("pane-debug-rt", log="RT checks 0 failures 0 | FAIL | edge-excluded rays 0 of 0\n" + PIPELINES + "EXIT 0\n", exit_code=0)
        self.invalid("RT checks")
        self.prepare("ghost-checks")
        self.canned("pane-debug-rt", log=PIPELINES + "EXIT 1\n", exit_code=1)
        self.invalid("RT checks")
        self.prepare("ghost-checks")
        self.canned("pane-debug-rt", log=RT_PASS + PIPELINES + "EXIT 1\n", exit_code=1)  # exit 1 with a PASS line
        self.invalid("RT checks")
        self.prepare("ghost-checks")
        self.canned("pane-debug-rt", log=RT_FAIL + PIPELINES + "EXIT 0\n", exit_code=0)  # exit 0 with a FAIL line
        self.invalid("RT checks")

    def test_b2_a_missing_readback_is_invalid_in_a_gate_run_and_in_a_control(self):
        log = MISSING_READBACK + "RT checks 16 failures 1 | FAIL | edge-excluded rays 0 of 0\n" + PIPELINES + "EXIT 1\n"
        self.prepare("coverage-checks")
        self.canned("panes-primary", log=log, exit_code=1)
        self.invalid("same-frame readback")
        self.prepare("coverage-checks", "rt-corrupt-transform")
        self.canned("panes-corrupt-transform", log=log, exit_code=1)
        self.invalid("same-frame readback")
        self.prepare("coverage-checks", "rt-corrupt-mask")
        summary = self.verdict(1)  # the control's own expected failure is valid evidence
        self.assertFalse(summary["judge"]["arms"]["panes-corrupt-mask"]["passed"])

    def test_b2_a_foreign_gpu_process_an_exhausted_budget_and_an_existing_output_are_invalid(self):
        self.prepare("ghost-A")
        with mock.patch.object(blend.gpu_lock, "running_gpu_processes", return_value=["99:phosphor"]):
            self.invalid("99:phosphor")
        self.assertEqual(self.calls(), [])
        self.prepare("ghost-A")
        clock = iter([0.0] + [1000.0] * 100)
        with mock.patch.object(blend, "now", lambda: next(clock)):
            self.invalid("budget")
        self.assertEqual(self.calls(), [])
        self.prepare("ghost-A")
        self.outdir.mkdir()
        (self.outdir / "pane.pfm").write_bytes(b"stale")
        self.invalid("already exists")
        self.assertEqual(self.calls(), [])
        self.assertEqual((self.outdir / "pane.pfm").read_bytes(), b"stale")  # nothing is deleted


class Ulp(Harness):
    """B3: the `ulp` judge (ticket SHD-3: 0 ULP; the control: more than 1 % of the pixels differ)."""
    WIDTH, HEIGHT = 100, 100

    def test_b3_identical_images_pass_and_one_ulp_in_one_channel_fails(self):
        self.prepare("ghost-A")
        summary = self.verdict(0)
        self.assertEqual((summary["judge"]["max_ulp"], summary["judge"]["differing_pixels"]), (0, 0))
        self.prepare("ghost-A")
        image = self.image()
        image[3, 3, 1] = np.nextafter(np.float32(0.25), np.float32(1.0))
        self.canned("pane", image=image)
        summary = self.verdict(1)
        self.assertEqual((summary["judge"]["max_ulp"], summary["judge"]["differing_pixels"]), (1, 1))
        self.assertIn("max ULP 1", summary["reason"])

    def test_b3_plus_zero_against_minus_zero_is_0_ulp(self):
        self.prepare("ghost-A")
        self.canned("pane", image=self.image(0.0))
        self.canned("none", image=-self.image(0.0))
        summary = self.verdict(0)
        self.assertEqual(summary["judge"]["max_ulp"], 0)

    def test_b3_a_control_needs_more_than_one_percent_of_the_pixels(self):
        for pixels, expected in ((200, 1), (100, 0), (0, 0)):
            self.prepare("ghost-A", "tlas-opaque")
            image = self.image()
            image.reshape(-1, 3)[:pixels] += np.float32(0.5)
            self.canned("pane-tlas", image=image)
            summary = self.verdict(expected)
            self.assertEqual(summary["judge"]["differing_pixels"], pixels)

    def test_b3_the_pair_is_the_first_two_arms(self):
        self.prepare("ghost-A-async")
        self.canned("pane-async", image=self.image(0.5))
        summary = self.verdict(1)
        self.assertEqual(summary["judge"]["compared"], ["pane-async", "pane"])


def scene_document(extra_instance=None, camera_x=0.0, revisions=(0, 0, 0)):
    def world(x, y):
        return [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, x, y, 0.0, 1.0]

    instances = [{"slot": i, "mesh": 2, "world": world(x, y)} for i, (x, y) in enumerate([(0.0, 0.0), (-3.2, 0.8), (0.0, 0.8), (1.6, 0.8)])]
    if extra_instance:
        instances.append({"slot": 9, "mesh": 2, "world": world(*extra_instance)})
    return {"camera": {"position": [camera_x, 3.0, 5.0]}, "instances": instances, "revisions": list(revisions), "sampled_lights": []}


class Twin(Harness):
    """B4: the `twin` judge with a patched mask render (the reference render itself is tested in tools/test_f15_shadow_reference.py)."""

    def setUp(self):
        super().setUp()
        self.mask_calls = []
        self.mask_roi = np.zeros((self.HEIGHT, self.WIDTH), dtype=bool)
        self.mask_roi[2:6, 2:6] = True
        self.mask_sphere = np.full((self.HEIGHT, self.WIDTH), -1, dtype=np.int32)
        self.mask_sphere[2:6, 2:6] = 3  # the twin pane is instance 3 of scene_document
        self.mask_sphere[2:6, 10:14] = 2
        self.mask_roi[2:6, 10:14] = True
        patch = mock.patch.object(blend, "render_mask", self.fake_render_mask)
        patch.start()
        self.addCleanup(patch.stop)

    def fake_render_mask(self, snapshot, out):
        from f12_reference import scene_digest
        from f15_common import sha256_file
        self.mask_calls.append(pathlib.Path(snapshot))
        out = pathlib.Path(out)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "masks.npz", roi=self.mask_roi, sphere=self.mask_sphere)
        (out / "reference.pfm").write_bytes(b"x")
        meta = {"tool": "tools/f15_shadow_reference.py", "tool_sha256": sha256_file(REPO / "tools" / "f15_shadow_reference.py"),
                "tool_sha256_base": sha256_file(REPO / "tools" / "f15_transmission_reference.py"),
                "snapshot_sha256": scene_digest(pathlib.Path(snapshot).resolve()), "kind": "declared-model",
                "margin_m": f15_check.SHADOW_ENVELOPE["rt"], "controls": {}}
        (out / "reference.json").write_text(json.dumps(meta))

    def set_scene(self, arm, document):
        (self.tmp / "canned" / arm / "snap" / "scene.json").write_text(json.dumps(document))

    def prepare_twin(self, control=None, clean=True):
        self.prepare("coverage-twin", control, clean)
        for name, arm in self.arms.items():
            if arm.snap:
                self.set_scene(name, scene_document())

    def test_b4_equal_region_passes_and_one_ulp_inside_fails(self):
        self.prepare_twin()
        summary = self.verdict(0)
        self.assertEqual((summary["judge"]["instance"], summary["judge"]["region_pixels"], summary["judge"]["max_ulp"]), (3, 16, 0))
        self.assertEqual(self.mask_calls, [self.outdir / "panes-snap"])
        self.assertTrue((self.outdir / "mask" / "reference" / "masks.npz").is_file())
        self.prepare_twin()
        image = self.image()
        image[3, 3, 0] = np.nextafter(np.float32(0.25), np.float32(1.0))
        self.canned("panes", image=image)
        self.set_scene("panes", scene_document())
        summary = self.verdict(1)
        self.assertEqual((summary["judge"]["max_ulp"], summary["judge"]["differing_pixels"]), (1, 1))

    def test_b4_a_difference_outside_the_region_is_not_judged(self):
        self.prepare_twin()
        image = self.image()
        image[0, 0, :] = 0.9
        self.canned("panes", image=image)
        self.set_scene("panes", scene_document())
        summary = self.verdict(0)
        self.assertEqual(summary["judge"]["max_ulp"], 0)

    def test_b4_an_empty_region_and_two_instances_at_the_twin_pane_are_invalid(self):
        self.prepare_twin()
        self.mask_sphere[:] = -1
        self.invalid_run("empty")
        self.prepare_twin()
        self.set_scene("panes", scene_document(extra_instance=blend.TWIN_PANE))
        self.invalid_run("exactly one")

    def invalid_run(self, fragment):
        summary = self.verdict(3)
        self.assertIn(fragment, summary["reason"])

    def test_b4_the_control_seeds_the_mask_and_checks_the_cache_against_the_gates_snapshot(self):
        key = self.tmp / "key"
        self.prepare_twin()
        self.outdir = key
        self.verdict(0)
        self.assertEqual(self.mask_calls, [key / "panes-snap"])
        self.prepare_twin("shadows-off", clean=False)
        self.canned("panes-shadows-off", image=self.image(0.9))
        document = scene_document(revisions=(7, 7, 7))  # a byte outside `camera` and `instances` differs from the gate's snapshot
        self.set_scene("panes-shadows-off", document)
        self.outdir = key / "control-shadows-off"
        summary = self.verdict(1)  # lit against black: the umbra is a region the comparison sees
        self.assertGreater(summary["judge"]["max_ulp"], 0)
        self.assertEqual(self.mask_calls, [key / "panes-snap"])  # ONE render over gate and control, with the gate's snapshot
        self.assertEqual(summary["judge"]["region_max"]["panes-shadows-off"], np.float32(0.9))
        self.assertIsNotNone(summary["judge"]["sanity"])

    def test_b4_a_control_snapshot_with_another_camera_is_invalid(self):
        key = self.tmp / "key"
        self.prepare_twin()
        self.outdir = key
        self.verdict(0)
        self.prepare_twin("shadows-off", clean=False)
        self.set_scene("panes-shadows-off", scene_document(camera_x=0.5))
        self.outdir = key / "control-shadows-off"
        self.invalid_run("camera")

    def test_b4_a_control_without_the_gates_snapshot_is_invalid(self):
        self.prepare_twin("shadows-off")
        self.outdir = self.tmp / "orphan" / "control-shadows-off"
        self.invalid_run("panes-snap")
        self.assertEqual(self.mask_calls, [])


class Lights(Harness):
    """B5: the `lights` judge."""

    def test_b5_both_empty_pass_and_a_listed_light_fails(self):
        self.prepare("ghost-lights")
        summary = self.verdict(0)
        self.assertEqual(summary["judge"]["sampled_lights"], {"pane": 0, "none": 0})
        self.assertEqual([c[0] for c in self.calls()], ["--scene"] * 2)  # the fake records its arguments (argv without the program)
        self.prepare("ghost-lights")
        self.canned("pane", lights=2)
        summary = self.verdict(1)
        self.assertEqual(summary["judge"]["sampled_lights"], {"pane": 2, "none": 0})
        self.prepare("ghost-lights", "transparency-off")
        self.canned("pane-off", lights=1)
        self.verdict(1)

    def test_b5_a_snapshot_without_scene_json_is_invalid(self):
        self.prepare("ghost-lights")
        self.canned("pane", scene=False)
        summary = self.verdict(3)
        self.assertIn("scene.json", summary["reason"])


class Shd1(Harness):
    """B6: the `shd1` judge end to end on the real fixture (640 x 360, R16) through f15's own evaluator."""

    @classmethod
    def setUpClass(cls):
        import f12_reference
        import f15_shadow_fixtures as fx
        import f15_shadow_reference as sr
        cls.tmp_fixture = tempfile.TemporaryDirectory()
        cls.fixture = pathlib.Path(cls.tmp_fixture.name)
        fx.write_snapshot(cls.fixture / "snapshot", "coverage-shadow-panes-sun", width=640, height=360, **fx.COVERAGE_CAMERA)
        scene = json.loads((cls.fixture / "snapshot" / "scene.json").read_text())
        cls.checker = [i for i, inst in enumerate(scene["instances"]) if abs(inst["world"][12] - 3.2) < 1e-4][0]
        with contextlib.redirect_stdout(io.StringIO()):
            code = sr.main(["render", str(cls.fixture / "snapshot"), "--out", str(cls.fixture / "reference"), "--margin", "0.06",
                            "--no-ground-truth", "--controls", "caster-opaque"])
        assert code == 0
        masks = dict(np.load(cls.fixture / "reference" / "masks.npz"))
        cls.checker_pixels = int((masks["roi"] & (masks["sphere"] == cls.checker)).sum())
        cls.model = (cls.fixture / "reference" / "model.pfm").read_bytes()
        cls.opaque = (cls.fixture / "reference" / "control-caster-opaque.pfm").read_bytes()
        assert f12_reference.read_pfm(cls.fixture / "reference" / "model.pfm").shape == (360, 640, 3)

    @classmethod
    def tearDownClass(cls):
        cls.tmp_fixture.cleanup()

    def serve(self, image_bytes):
        folder = self.tmp / "canned" / "coverage"
        (folder / "capture.pfm").write_bytes(image_bytes)
        shutil.rmtree(folder / "snap", ignore_errors=True)
        shutil.copytree(self.fixture / "snapshot", folder / "snap")

    def test_b6_the_checker_region_holds_enough_pixels(self):
        print(f"B6 checker region: {self.checker_pixels} pixels", flush=True)
        self.assertGreaterEqual(self.checker_pixels, 400)

    def test_b6_the_model_meets_the_gate_and_the_control_image_fails_it_with_one_reference_render(self):
        import f15_shadow_reference as sr
        key = self.tmp / "key"
        self.prepare("coverage-rt")
        self.serve(self.model)
        self.outdir = key
        with mock.patch.object(sr, "main", wraps=sr.main) as render:
            with contextlib.redirect_stdout(io.StringIO()):
                summary = self.verdict(0)
                self.assertEqual(render.call_count, 1)
                self.assertTrue(summary["judge"]["gates_pass"] and summary["judge"]["discriminating"])
                self.assertGreaterEqual(next(o for o in summary["judge"]["regions"] if o["instance"] == self.checker)["pixels"], 400)
                self.prepare("coverage-rt", "caster-opaque", clean=False)
                self.serve(self.opaque)
                self.outdir = key / "control-caster-opaque"
                summary = self.verdict(1)
            self.assertEqual(render.call_count, 1)  # the control reused the gate's reference
        self.assertIsNone(summary["judge"]["reference_seed"])
        self.assertIn("SHD-1 failed", summary["reason"])
        self.assertEqual([c[0] for c in self.calls()], ["--scene"] * 2)  # the fake records its arguments (argv without the program)

    def test_b6_a_guard_mismatch_is_an_invalid_run(self):
        self.prepare("coverage-rt")
        self.serve(self.model)
        with mock.patch.dict(f15_check.THRESHOLDS["transmissive_shadow"], {"mean_per_object": 0.5}):
            summary = self.verdict(3)
        self.assertIn("bound", summary["reason"])


class MainCases(Harness):
    """B7: `main`."""

    def test_b7_an_exception_inside_a_judge_is_an_invalid_run_with_a_summary(self):
        self.prepare("ghost-A")

        def boom(arms, control, data, summary):
            raise RuntimeError("boom")

        with mock.patch.dict(blend.JUDGES, {"ulp": boom}):
            summary = self.verdict(3)
        self.assertIn("RuntimeError: boom", summary["reason"])
        self.assertIn("invalid run", self.stdout)

    def test_b7_an_unwritable_summary_is_an_invalid_run(self):
        self.prepare("ghost-A")
        with mock.patch.object(capture_run, "write_summary", side_effect=OSError("disk full")):
            code = self.run_main()
        self.assertEqual(code, 3)
        self.assertIn("cannot write summary.json", self.stderr)
        self.assertIn("invalid run", self.stdout)

    def test_b7_the_result_line_forms(self):
        self.prepare("ghost-A")
        self.verdict(0)
        self.assertEqual(self.stdout.strip(), "blend ray rig ghost-A: gate met")
        self.prepare("ghost-A")
        self.canned("pane", image=self.image(0.5))
        self.verdict(1)
        self.assertTrue(self.stdout.startswith("blend ray rig ghost-A: gate failed: max ULP"), self.stdout)
        self.prepare("ghost-A", "tlas-opaque")
        self.canned("pane-tlas", image=self.image(0.5))
        self.verdict(1)
        self.assertTrue(self.stdout.startswith("blend ray rig ghost-A control tlas-opaque: gate failed: "), self.stdout)
        self.prepare("ghost-A")
        self.canned("pane", report=False)
        self.verdict(3)
        self.assertTrue(self.stdout.startswith("blend ray rig ghost-A: invalid run: pane: "), self.stdout)
        summary = self.summary()
        self.assertEqual(sorted(summary), ["control", "exit", "judge", "reason", "rig", "runs"])


class CsmCases(Harness):
    """Brief 18b1: C1 the commands of the CSM rigs, C2 the `ghost-csm` rig, C3 `shd2` end to end, C4 the `ulp` rig `coverage-csm-async`."""

    WIDTH, HEIGHT = 20, 10  # 200 pixels: 1 % is exactly 2 pixels

    @classmethod
    def setUpClass(cls):
        import f15_shadow_fixtures as fx
        import f15_shadow_reference as sr
        cls.tmp_fixture = tempfile.TemporaryDirectory()
        cls.fixture = pathlib.Path(cls.tmp_fixture.name)
        fx.write_snapshot(cls.fixture / "snapshot", "coverage-shadow-panes-sun", width=640, height=360, **fx.COVERAGE_CAMERA)
        scene = json.loads((cls.fixture / "snapshot" / "scene.json").read_text())
        cls.checker = [i for i, inst in enumerate(scene["instances"]) if abs(inst["world"][12] - 3.2) < 1e-4][0]
        with contextlib.redirect_stdout(io.StringIO()):
            code = sr.main(["render", str(cls.fixture / "snapshot"), "--out", str(cls.fixture / "reference"), "--margin", "0.08",
                            "--no-ground-truth", "--coverage-ring", "0.045", "--controls", "caster-opaque"])
            assert code == 0
            code = sr.main(["render", str(cls.fixture / "snapshot"), "--out", str(cls.fixture / "reference-rt-ring"), "--margin", "0.08",
                            "--no-ground-truth", "--controls", "caster-opaque"])
            assert code == 0
        masks = dict(np.load(cls.fixture / "reference" / "masks.npz"))
        cls.checker_pixels = int((masks["roi"] & (masks["sphere"] == cls.checker)).sum())
        cls.model = (cls.fixture / "reference" / "model.pfm").read_bytes()
        cls.opaque = (cls.fixture / "reference" / "control-caster-opaque.pfm").read_bytes()

    @classmethod
    def tearDownClass(cls):
        cls.tmp_fixture.cleanup()

    def serve(self, image_bytes):
        folder = self.tmp / "canned" / "coverage"
        (folder / "capture.pfm").write_bytes(image_bytes)
        shutil.rmtree(folder / "snap", ignore_errors=True)
        shutil.copytree(self.fixture / "snapshot", folder / "snap")

    def differing(self, count):
        image = self.image()
        image.reshape(-1, 3)[:count, 0] = 0.5
        return image

    def test_c1_the_commands(self):
        expected = f15_check.capture_command(BINARY, "coverage-shadow-panes-sun@csm", OUT / "coverage")
        self.assertEqual(command_of("coverage-csm", None, "coverage"), expected)
        joined = " ".join(expected)
        for needle in ("--rt off", "--shadows csm", "--lighting-denoise off", "--capture-linear-accumulate 8", "--capture-linear-signal hdr"):
            self.assertIn(needle, joined)
        for control in (None, "caster-opaque"):  # --shadow-cache on: src/core/launch_options.cpp:599-602
            command = command_of("coverage-csm-cache", control, "coverage")
            self.assertEqual(command.count("--shadow-cache"), 1)
            self.assertEqual(command[command.index("--shadow-cache") + 1], "on")
            self.assertLess(command.index("--shadow-cache"), command.index("--capture-linear"))
            self.assertEqual(command.count("--pipeline-sync"), 1)
        for rig in CSM_RIGS:
            for arm in blend.plan(rig, "caster-opaque")["arms"]:
                command = blend.build_command(BINARY, OUT, arm)
                self.assertEqual(command.count("--debug-transparency-corrupt"), 1 if "caster-opaque" in arm.extras else 0, (rig, arm.name))
                if "caster-opaque" in arm.extras:
                    self.assertEqual(command[command.index("--debug-transparency-corrupt") + 1], "caster-opaque")
        for control in (None, "caster-opaque"):
            for arm in blend.plan("coverage-csm-apple9", control)["arms"]:
                command = blend.build_command(BINARY, OUT, arm)
                self.assertEqual(command.count("--force-family"), 1)
                self.assertEqual(command[command.index("--force-family") + 1], "apple9")
        for name, scene in (("pane", GHOST_PANE), ("none", GHOST_NONE)):
            command = command_of("ghost-csm", None, name)
            self.assertEqual(command, [str(BINARY)] + captured(GHOST.format(scene=scene).split() + GHOST_CSM.split(), name, 63))
            self.assertNotIn("--rt on", " ".join(command))
            self.assertIn("--rt off", " ".join(command))
        self.assertEqual(command_of("ghost-csm", "caster-opaque", "pane-opaque"),
                         [str(BINARY)] + captured(GHOST.format(scene=GHOST_PANE).split() + GHOST_CSM.split() + list(CASTER_OPAQUE),
                                                  "pane-opaque", 63))
        # The open ghost rig: the F14-on CSM set on the room-less scenes (decision D12's coverage gap).
        for name, scene in (("pane", OPEN_PANE), ("none", OPEN_NONE)):
            command = command_of("ghost-csm-fog", None, name)
            self.assertEqual(command, [str(BINARY)] + captured(GHOST.format(scene=scene).split() + GHOST_CSM_FOG.split(), name, 63))
            text = " ".join(command)
            for needle in ("--rt off", "--shadows csm", "--atmosphere on", "--atmo-freeze-clock", "--fog on", "--clouds off"):
                self.assertIn(needle, text, (name, needle))
            self.assertNotIn("--atmosphere off", text)  # the one difference to the room rig: F14 is ON here
            self.assertNotIn("--fog off", text)
        self.assertEqual(command_of("ghost-csm-fog", "caster-opaque", "pane-opaque"),
                         [str(BINARY)] + captured(GHOST.format(scene=OPEN_PANE).split() + GHOST_CSM_FOG.split() + list(CASTER_OPAQUE),
                                                  "pane-opaque", 63))
        self.assertIn("--atmosphere off", " ".join(command_of("ghost-csm", None, "pane")))  # the room rig is unchanged
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            renderer = tmp / "phosphor-fake"
            renderer.write_text("#!/bin/sh\necho called >> \"$(dirname \"$0\")/calls.txt\"\n")
            os.chmod(renderer, 0o755)
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                code = blend.main([str(renderer), str(tmp / "o"), "coverage-csm", "--control", "tlas-opaque"])
            self.assertEqual(code, 2)
            self.assertIn("tlas-opaque", err.getvalue())
            self.assertFalse((tmp / "calls.txt").exists())

    def test_c2_the_ghost_csm_rig(self):
        self.prepare("ghost-csm")
        summary = self.verdict(0)  # pane == none bit for bit
        self.assertEqual(summary["judge"]["max_ulp"], 0)
        self.prepare("ghost-csm")
        image = self.image()
        image[3, 3, 0] = np.nextafter(np.float32(0.25), np.float32(1.0))
        self.canned("pane", image=image)
        summary = self.verdict(1)
        self.assertEqual((summary["judge"]["max_ulp"], summary["judge"]["differing_pixels"]), (1, 1))
        self.prepare("ghost-csm", "caster-opaque")
        self.canned("pane-opaque", image=self.differing(4))  # 2 % of 200 pixels
        self.verdict(1)
        self.prepare("ghost-csm", "caster-opaque")
        self.canned("pane-opaque", image=self.differing(2))  # exactly 1 %
        self.verdict(0)
        self.prepare("ghost-csm")
        self.canned("pane", image=np.full((self.HEIGHT + 2, self.WIDTH, 3), 0.25, dtype=np.float32))
        self.verdict(3)

    def test_c2b_the_open_ghost_rig_is_the_same_judge_on_the_open_scenes(self):
        self.prepare("ghost-csm-fog")
        summary = self.verdict(0)  # pane == none bit for bit
        self.assertEqual(summary["judge"]["max_ulp"], 0)
        self.assertEqual(summary["judge"]["compared"], ["pane", "none"])
        self.prepare("ghost-csm-fog")
        image = self.image()
        image[3, 3, 0] = np.nextafter(np.float32(0.25), np.float32(1.0))
        self.canned("pane", image=image)
        summary = self.verdict(1)  # one ULP in one pixel fails the gate
        self.assertEqual((summary["judge"]["max_ulp"], summary["judge"]["differing_pixels"]), (1, 1))
        self.prepare("ghost-csm-fog", "caster-opaque")
        self.canned("pane-opaque", image=self.differing(4))  # the control must change more than 1 % of the pixels: 2 % does (fails the gate = effect seen)
        self.verdict(1)
        self.prepare("ghost-csm-fog", "caster-opaque")
        self.canned("pane-opaque", image=self.differing(2))  # exactly 1 %: no effect seen
        self.verdict(0)

    def test_c3_shd2_end_to_end(self):
        import f15_shadow_reference as sr
        print(f"C3 checker region: {self.checker_pixels} pixels", flush=True)
        self.assertGreaterEqual(self.checker_pixels, 90)
        key = self.tmp / "key"
        self.prepare("coverage-csm")
        self.serve(self.model)
        self.outdir = key
        with mock.patch.object(sr, "main", wraps=sr.main) as render:
            with contextlib.redirect_stdout(io.StringIO()):
                summary = self.verdict(0)
                self.assertEqual(render.call_count, 1)
                self.assertTrue(summary["judge"]["gates_pass"] and summary["judge"]["discriminating"])
                self.assertGreaterEqual(next(o for o in summary["judge"]["regions"] if o["instance"] == self.checker)["pixels"], 90)
                self.prepare("coverage-csm", "caster-opaque", clean=False)
                self.serve(self.opaque)
                self.outdir = key / "control-caster-opaque"
                summary = self.verdict(1)
            self.assertEqual(render.call_count, 1)  # the control reused the gate's reference
        self.assertTrue(summary["reason"].startswith("SHD-2 failed"), summary["reason"])
        self.assertEqual([c[0] for c in self.calls()], ["--scene"] * 2)

    def test_c3_a_reference_of_another_ring_is_an_invalid_run(self):
        key = self.tmp / "key"
        self.prepare("coverage-csm")
        self.serve(self.model)
        self.outdir = key
        with contextlib.redirect_stdout(io.StringIO()):
            self.verdict(0)
            shutil.rmtree(key / "coverage" / "reference")
            shutil.copytree(self.fixture / "reference-rt-ring", key / "coverage" / "reference")  # rendered with the default ring 0.03
            self.prepare("coverage-csm", "caster-opaque", clean=False)
            self.serve(self.opaque)
            self.outdir = key / "control-caster-opaque"
            summary = self.verdict(3)
        self.assertIn("coverage_ring_m", summary["reason"])
        self.assertIn("0.03", summary["reason"])

    def test_c3_a_guard_mismatch_is_an_invalid_run(self):
        self.prepare("coverage-csm")
        self.serve(self.model)
        with mock.patch.dict(f15_check.THRESHOLDS["transmissive_shadow"], {"mean_per_object": 0.5}):
            summary = self.verdict(3)
        self.assertIn("bound", summary["reason"])

    def test_c4_the_async_ulp_rig(self):
        self.prepare("coverage-csm-async")
        summary = self.verdict(0)
        self.assertEqual(summary["judge"]["compared"], ["coverage-async", "coverage"])
        self.prepare("coverage-csm-async")
        image = self.image()
        image[2, 2, 1] = np.nextafter(np.float32(0.25), np.float32(1.0))
        self.canned("coverage-async", image=image)
        summary = self.verdict(1)
        self.assertEqual(summary["judge"]["max_ulp"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
