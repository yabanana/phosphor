#!/usr/bin/env python3
"""F16 ticket 18a (brief 18a1): the backend of the `script` keys of tools/f16_keys/18a.py (SHD-1 coverage shadow, SHD-3 ghost identity and the
acceptance keys of the ray and light-list rules of blended instances).

  uv run ... python -I tools/f16_blend_ray.py BINARY OUTDIR RIG [--control NAME]     (through tools/f16_blend_ray_check.sh)

Rigs (gate arms; judge) and controls (the arms the control runs; the same judge):
  coverage-rt          coverage (panes-sun, the f15 capture command of coverage-shadow-panes-sun@rt)      shd1
                         caster-opaque: coverage + --debug-transparency-corrupt caster-opaque
  coverage-rt-apple9   as coverage-rt with --force-family apple9 (ticket path matrix)                      shd1
                         caster-opaque: caster-opaque + apple9
  coverage-checks      8 arms <panes|twin>-<probe>: --debug-rt 1 --frames 16 --rt-probe P, no capture      checks
                         rt-corrupt-transform | -mask | -blas: panes-sun with --debug-rt-corrupt X (1 arm)
  coverage-twin        panes (panes-sun, 16 frames, snapshot) and twin (opaque twin, 16 frames)             twin
                         shadows-off: panes-shadows-off (--shadows off, snapshot) and twin
  ghost-A / -B / -C    pane (blend-ghost) and none (blend-ghost-none) in the mode of the rig               ulp
                         tlas-opaque: pane-tlas (+ --debug-transparency-corrupt tlas-opaque) and none
  ghost-A-overflow / -apple9 / -async / -transients    the same with the form's extras                       ulp
  ghost-lights         pane and none (mode A, snapshot, no capture)                                       lights
                         transparency-off: pane-off (--transparency off) and none
  ghost-checks         pane-debug-rt (--debug-rt 1, mode A, no capture)                                   checks
  coverage-csm         coverage (the f15 capture command of coverage-shadow-panes-sun@csm, brief 18b1)    shd2
                         caster-opaque: coverage + --debug-transparency-corrupt caster-opaque
  coverage-csm-cache   as coverage-csm with --shadow-cache on (control: + caster-opaque)                  shd2
  coverage-csm-apple9  as coverage-csm with --force-family apple9                                         shd2
  coverage-csm-async / -transients    coverage-async | -transients and coverage (f15 CSM form)           ulp
                         caster-opaque: the extra arm + caster-opaque, and coverage
  ghost-csm            pane and none in the CSM set (--rt off --shadows csm --lighting legacy, F14 off: D12) ulp
                         caster-opaque: pane-opaque (+ --debug-transparency-corrupt caster-opaque) and none
  ghost-csm-fog        the same arms on the open scenes blend-ghost-open / -none with the F14 clock sun, atmosphere and froxel fog on (the CSM
                       froxel source: D12 coverage gap, closure round attempt 7)                           ulp
                         caster-opaque: as ghost-csm
Judges: shd1 / shd2 = f15's own evaluator on the f15 capture folder OUTDIR/coverage (the reference, its reference-side controls and the
model check are rendered in process; shd2 also requires the reference's coverage_ring_m to be the CSM ring 0.045); checks = every arm's RT check passed; twin = the floor pixels of the alpha-1 pane's shadow region must be
0 ULP against the opaque twin; ulp = max ULP between the first two arms <= shd3.ulp (a control: more than 1 % of the pixels differ bit for
bit); lights = `sampled_lights` of both snapshots empty.
Per-arm rule (arm_problems): a timeout or a signal, a missing or mismatched EXIT line, the contract (plain exit 0; overflow
f16_check.overflow_problems; debug-rt the last `RT checks` line passed or failed with its exit code), a `missing same-frame readback` line,
fallback pipeline draws, a missing report / PFM / snapshot, an apple9 arm without apple9 in the effective capabilities, a GPU process
running, an output that already exists: an invalid run (exit 3), never a failed gate.
Exit status: 0 gate met, 1 gate failed, 2 usage, 3 invalid run (ANY exception after the argument checks, a failed write of summary.json
included).  Budget: BUDGET_SECONDS per invocation (one deadline; each renderer gets min(RUN_TIMEOUT_SECONDS, remaining)).  Nothing is
deleted.
"""
from __future__ import annotations

import fractions
import json
import pathlib
import re
import subprocess
import sys
import time
import typing

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f12_reference  # noqa: E402
import f15_check  # noqa: E402
import f16_check  # noqa: E402
import f16_decal_check as dc  # noqa: E402
import gpu_lock  # noqa: E402

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = dc.EXIT_MET, dc.EXIT_FAILED, dc.EXIT_USAGE, dc.EXIT_INVALID
InvalidRun = dc.InvalidRun
USAGE = "usage: f16_blend_ray.py BINARY OUTDIR RIG [--control NAME]"
BUDGET_SECONDS = dc.BUDGET_SECONDS  # 270 s (tools/f16_decal_check.py:58), below the runner's default --timeout 300 (tools/f16_check.py:747)
RUN_TIMEOUT_SECONDS = dc.RUN_TIMEOUT_SECONDS  # tools/f16_decal_check.py:59
# The launcher forms tests/test_rt_blend.cpp:576-581 (coverageCommand) and :585-597 (ghostCommand and its three modes) accept.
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
OVERFLOW = tuple(f16_check.OVERFLOW_ARGS)  # tools/f16_check.py:61
APPLE9 = ("--force-family", "apple9")  # src/core/launch_options.cpp:457
ASYNC = ("--debug-async-compute",)  # launch_options.cpp:225
TRANSIENTS = ("--debug-graph-transients",)  # launch_options.cpp:195
TLAS_OPAQUE = ("--debug-transparency-corrupt", "tlas-opaque")  # src/core/launch_options_f16.cpp:106-107, refused without --rt on :243
CASTER_OPAQUE = ("--debug-transparency-corrupt", "caster-opaque")  # launch_options_f16.cpp:106-107, refused without --shadows rt|csm :240
TRANSPARENCY_OFF = ("--transparency", "off")  # launch_options_f16.cpp:148
SHADOWS_OFF = ("--shadows", "off")
DEBUG_RT = ("--debug-rt", "1", "--frames", "16")  # --debug-rt launch_options.cpp:880
SHORT = ("--frames", "16")
PROBES = ("primary", "shadow", "ao", "diffuse")  # --rt-probe launch_options.cpp:903-910
CORRUPTIONS = ("transform", "mask", "blas")  # --debug-rt-corrupt launch_options.cpp:895
SHD1_KEY = "coverage-shadow-panes-sun@rt"
SHD2_KEY = "coverage-shadow-panes-sun@csm"
F15_KEYS = {"f15": SHD1_KEY, "f15csm": SHD2_KEY}  # the Arm forms whose command is the capture of an f15 key
CACHE = ("--shadow-cache", "on")  # src/core/launch_options.cpp:599-602, refused without --shadows csm :1431
# The blend-ghost CSM set (ticket 18b Fixtures, brief 18b "Frozen for brief 18b1") with F14 off: battery attempt 4 decision D12.  With
# --atmosphere / --fog / --clouds on the engine replaces the scene's directional lights by the clock sun (src/app/engine.cpp:1606-1610),
# which at the frozen noon (latitude 45, declination 0) lies towards -Z, behind the room's back wall: no sunlight reached the room, the
# pane's CSM shadow could not show and the caster-opaque control was 0 ULP.  The scene sun (towards +Z, 20 degrees) lights it.
GHOST_CSM = ("--rt off --shadows csm --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --atmosphere off "
             "--fog off --clouds off")
CONTROL_MIN_FRACTION = 0.01  # ticket SHD-3 control: more than 1 % of the pixels differ
TWIN_PANE = (1.6, 0.8)  # world x, y of caster 3 (blendPane(1.6f, 1.0f, false) at CasterHeight, transmissive_shadow_validation.cpp:233, .h:98)
TWIN_ULP = 0  # ticket acceptance: 0 ULP on the pane's floor pixels
PANE_TWO = (0.0, 0.8)  # world x, y of the alpha-0.75 pane (the sanity region of the twin judge)
# The CSM froxel source with a ghost pane (decision D12's coverage gap, closure round attempt 7): the same CSM set with F14 ON (atmosphere with its
# frozen clock sun, froxel fog; the froxel fog reads the CSM depth maps, shaders/fog.metal:11-17) on the open scenes of the room-less ghost rig, whose
# pane's sun-shadow volume cuts the camera's near field while its floor shadow falls behind the camera (src/testbench/transmissive_shadow_validation.cpp).
GHOST_CSM_FOG = ("--rt off --shadows csm --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --atmosphere on "
                 "--atmo-freeze-clock --fog on --clouds off")
CSM_COMMANDS = {"ghost-csm": GHOST_CSM, "ghost-csm-fog": GHOST_CSM_FOG}
PANES, TWIN, GHOST_PANE, GHOST_NONE = "coverage-shadow-panes-sun", "coverage-shadow-opaque-twin", "blend-ghost", "blend-ghost-none"
OPEN_PANE, OPEN_NONE = "blend-ghost-open", "blend-ghost-open-none"
# Engine forms: src/app/engine.cpp:1145 (`RT checks`), :2460-2467 (`RT check frame`), :2416 (`missing same-frame readback`).
RT_SUMMARY = re.compile(r"^RT checks (\d+) failures (\d+) \| (PASS|FAIL) \|", re.M)
RT_FRAME = re.compile(r"^RT check frame (\d+) \| checked (\d+) ambiguous (\d+) edge-excluded (\d+) skipped (\d+) unsupported (\d+) \| "
                      r"failures (\d+) opaque-alpha (\d+) invalid-mesh (\d+) \| (PASS|FAIL)", re.M)
MISSING_READBACK = re.compile(r"^RT check frame \d+ \| FAIL: missing same-frame readback", re.M)


class Arm(typing.NamedTuple):
    """One renderer process: `name` (the file stem under OUTDIR), the bench scene, the launcher form, extra options, whether it captures
    the hdr signal and exports the reference snapshot, the contract of its exit status and the environment pairs it adds."""
    name: str
    scene: str
    form: str  # "f15", "f15csm", "coverage", "ghost-A", "ghost-B", "ghost-C", "ghost-csm", "ghost-csm-fog"
    extras: tuple = ()
    capture: bool = True
    snap: bool = False
    contract: str = "plain"  # "plain", "overflow", "debug-rt"
    env: tuple = ()


def _arm(name, scene, form, extras=(), **options):
    return Arm(name, scene, form, tuple(extras), **options)


def _build_rigs():
    rigs = {
        "coverage-rt": ("shd1", [_arm("coverage", PANES, "f15")], {"caster-opaque": [_arm("coverage", PANES, "f15", CASTER_OPAQUE)]}),
        "coverage-rt-apple9": ("shd1", [_arm("coverage", PANES, "f15", APPLE9)],
                               {"caster-opaque": [_arm("coverage", PANES, "f15", CASTER_OPAQUE + APPLE9)]}),
        "coverage-checks": (
            "checks",
            [_arm(f"{short}-{probe}", scene, "coverage", DEBUG_RT + ("--rt-probe", probe), capture=False, contract="debug-rt")
             for short, scene in (("panes", PANES), ("twin", TWIN)) for probe in PROBES],
            {f"rt-corrupt-{x}": [_arm(f"panes-corrupt-{x}", PANES, "coverage", DEBUG_RT + ("--debug-rt-corrupt", x), capture=False,
                                      contract="debug-rt")] for x in CORRUPTIONS}),
        "coverage-twin": ("twin", [_arm("panes", PANES, "coverage", SHORT, snap=True), _arm("twin", TWIN, "coverage", SHORT)],
                          {"shadows-off": [_arm("panes-shadows-off", PANES, "coverage", SHORT + SHADOWS_OFF, snap=True),
                                           _arm("twin", TWIN, "coverage", SHORT)]}),
    }
    for mode in "ABC":
        form = f"ghost-{mode}"
        rigs[form] = ("ulp", [_arm("pane", GHOST_PANE, form), _arm("none", GHOST_NONE, form)],
                      {"tlas-opaque": [_arm("pane-tlas", GHOST_PANE, form, TLAS_OPAQUE), _arm("none", GHOST_NONE, form)]})
    a = "ghost-A"
    rigs["ghost-A-overflow"] = (
        "ulp", [_arm("pane", GHOST_PANE, a, OVERFLOW, contract="overflow"), _arm("none", GHOST_NONE, a, OVERFLOW, contract="overflow")],
        {"tlas-opaque": [_arm("pane-tlas", GHOST_PANE, a, OVERFLOW + TLAS_OPAQUE, contract="overflow"),
                         _arm("none", GHOST_NONE, a, OVERFLOW, contract="overflow")]})
    rigs["ghost-A-apple9"] = (
        "ulp", [_arm("pane", GHOST_PANE, a, APPLE9), _arm("none", GHOST_NONE, a, APPLE9)],
        {"tlas-opaque": [_arm("pane-tlas", GHOST_PANE, a, APPLE9 + TLAS_OPAQUE), _arm("none", GHOST_NONE, a, APPLE9)]})
    rigs["ghost-A-async"] = (
        "ulp", [_arm("pane-async", GHOST_PANE, a, ASYNC), _arm("pane", GHOST_PANE, a)],
        {"tlas-opaque": [_arm("pane-async-tlas", GHOST_PANE, a, ASYNC + TLAS_OPAQUE), _arm("pane", GHOST_PANE, a)]})
    rigs["ghost-A-transients"] = (
        "ulp", [_arm("pane-transients", GHOST_PANE, a, TRANSIENTS), _arm("pane", GHOST_PANE, a)],
        {"tlas-opaque": [_arm("pane-transients-tlas", GHOST_PANE, a, TRANSIENTS + TLAS_OPAQUE), _arm("pane", GHOST_PANE, a)]})
    rigs["ghost-lights"] = (
        "lights", [_arm("pane", GHOST_PANE, a, capture=False, snap=True), _arm("none", GHOST_NONE, a, capture=False, snap=True)],
        {"transparency-off": [_arm("pane-off", GHOST_PANE, a, TRANSPARENCY_OFF, capture=False, snap=True),
                              _arm("none", GHOST_NONE, a, capture=False, snap=True)]})
    rigs["ghost-checks"] = ("checks", [_arm("pane-debug-rt", GHOST_PANE, a, ("--debug-rt", "1"), capture=False, contract="debug-rt")], {})
    # brief 18b1: the CSM rigs (the f15 CSM form of coverage-shadow-panes-sun@csm; the ticket's blend-ghost CSM acceptance)
    rigs["coverage-csm"] = ("shd2", [_arm("coverage", PANES, "f15csm")], {"caster-opaque": [_arm("coverage", PANES, "f15csm", CASTER_OPAQUE)]})
    rigs["coverage-csm-cache"] = ("shd2", [_arm("coverage", PANES, "f15csm", CACHE)],
                                  {"caster-opaque": [_arm("coverage", PANES, "f15csm", CACHE + CASTER_OPAQUE)]})
    rigs["coverage-csm-apple9"] = ("shd2", [_arm("coverage", PANES, "f15csm", APPLE9)],
                                   {"caster-opaque": [_arm("coverage", PANES, "f15csm", CASTER_OPAQUE + APPLE9)]})
    rigs["coverage-csm-async"] = ("ulp", [_arm("coverage-async", PANES, "f15csm", ASYNC), _arm("coverage", PANES, "f15csm")],
                                  {"caster-opaque": [_arm("coverage-async-opaque", PANES, "f15csm", ASYNC + CASTER_OPAQUE),
                                                     _arm("coverage", PANES, "f15csm")]})
    rigs["coverage-csm-transients"] = ("ulp", [_arm("coverage-transients", PANES, "f15csm", TRANSIENTS), _arm("coverage", PANES, "f15csm")],
                                       {"caster-opaque": [_arm("coverage-transients-opaque", PANES, "f15csm", TRANSIENTS + CASTER_OPAQUE),
                                                          _arm("coverage", PANES, "f15csm")]})
    rigs["ghost-csm"] = ("ulp", [_arm("pane", GHOST_PANE, "ghost-csm"), _arm("none", GHOST_NONE, "ghost-csm")],
                         {"caster-opaque": [_arm("pane-opaque", GHOST_PANE, "ghost-csm", CASTER_OPAQUE), _arm("none", GHOST_NONE, "ghost-csm")]})
    rigs["ghost-csm-fog"] = ("ulp", [_arm("pane", OPEN_PANE, "ghost-csm-fog"), _arm("none", OPEN_NONE, "ghost-csm-fog")],
                             {"caster-opaque": [_arm("pane-opaque", OPEN_PANE, "ghost-csm-fog", CASTER_OPAQUE), _arm("none", OPEN_NONE, "ghost-csm-fog")]})
    return {rig: {"judge": judge_name, "gate": gate, "controls": controls} for rig, (judge_name, gate, controls) in rigs.items()}


RIGS = _build_rigs()
ALL_CONTROLS = sorted({control for entry in RIGS.values() for control in entry["controls"]})


def plan(rig, control=None):
    """{"judge", "arms"} of a rig (or of one of its controls); a usage error raises ValueError."""
    if rig not in RIGS:
        raise ValueError(f"unknown rig {rig!r} (one of {', '.join(RIGS)})")
    entry = RIGS[rig]
    if control is None:
        return {"judge": entry["judge"], "arms": list(entry["gate"])}
    if control not in ALL_CONTROLS:
        raise ValueError(f"unknown control {control!r} (one of {', '.join(ALL_CONTROLS)})")
    if control not in entry["controls"]:
        defined = ", ".join(entry["controls"]) or "none"
        raise ValueError(f"the control {control} is not defined for the rig {rig} (its controls: {defined})")
    return {"judge": entry["judge"], "arms": list(entry["controls"][control])}


def now():
    return time.monotonic()


# --- the command and the paths ----------------------------------------------------------------------------------------------------------

def build_command(binary, outdir, arm):
    outdir = pathlib.Path(outdir)
    if arm.form in F15_KEYS:  # the exact capture command of the f15 key (folder layout: engine.pfm, snapshot, report.json)
        return f16_check.replace_options(f15_check.capture_command(binary, F15_KEYS[arm.form], outdir / arm.name), list(arm.extras))
    base = COVERAGE if arm.form == "coverage" else GHOST + " " + (CSM_COMMANDS[arm.form] if arm.form in CSM_COMMANDS else MODES[arm.form[-1]])
    command = [str(binary)] + f16_check.replace_options(base.format(scene=arm.scene).split(), list(arm.extras))
    last = str(f16_check.command_frames(command) - 1)
    if arm.capture:
        command += ["--capture-linear", str(outdir / f"{arm.name}.pfm"), "--capture-linear-frame", last, "--capture-linear-signal", "hdr"]
    if arm.snap:
        command += ["--export-reference", str(outdir / f"{arm.name}-snap"), "--export-reference-frame", last]
    return command + ["--report", str(outdir / f"{arm.name}.json")]


def arm_paths(outdir, arm):
    outdir = pathlib.Path(outdir)
    paths = {"log": outdir / f"{arm.name}.log"}
    if arm.form in F15_KEYS:
        folder = outdir / arm.name
        paths.update(folder=folder, pfm=folder / "engine.pfm", report=folder / "report.json", snap=folder / "snapshot")
    else:
        paths.update(folder=None, pfm=outdir / f"{arm.name}.pfm", report=outdir / f"{arm.name}.json", snap=outdir / f"{arm.name}-snap")
    return paths


def extent(command):
    """The (width, height) of the `--resolution` of a command (the tests patch this)."""
    width, height = command[command.index("--resolution") + 1].split("x")
    return int(width), int(height)


# --- the per-arm rule -------------------------------------------------------------------------------------------------------------------

def rt_summary(text):
    """{"checks", "failures", "passed", "opaque_alpha_frames"} of a debug-rt log (the LAST `RT checks` line); None without one."""
    found = RT_SUMMARY.findall(text)
    if not found:
        return None
    checks, failures, verdict = found[-1]
    return {"checks": int(checks), "failures": int(failures), "passed": verdict == "PASS" and int(checks) > 0 and int(failures) == 0,
            "opaque_alpha_frames": sum(int(m[7]) for m in RT_FRAME.findall(text))}


def arm_problems(arm, returncode, text, report, pfm_error, frames=None):
    """Why an arm is not valid evidence (empty list = valid), in the order of the brief (R13)."""
    if returncode is None:
        return [f"the renderer timed out (at most {RUN_TIMEOUT_SECONDS} s per run)"]
    if returncode < 0:
        return [f"killed by signal {-returncode}"]
    problems = []
    exit_lines = [m.group(1) for m in (dc.EXIT_LINE.match(line) for line in text.splitlines()) if m]
    if not exit_lines or int(exit_lines[-1]) != returncode:
        problems.append(f"the last EXIT line ({exit_lines[-1] if exit_lines else 'missing'}) differs from the return code {returncode}")
    if arm.contract == "overflow":
        problems += f16_check.overflow_problems(returncode, text, report, f16_check.FRAMES if frames is None else frames)
    elif arm.contract == "debug-rt":
        summary = rt_summary(text)
        verdict = RT_SUMMARY.findall(text)[-1][2] if summary else None
        if summary is None:
            problems.append("no `RT checks N failures N | PASS|FAIL` line in the log (src/app/engine.cpp:1145)")
        elif not ((returncode == 0 and summary["passed"]) or
                  (returncode == 1 and verdict == "FAIL" and summary["failures"] > 0)):
            problems.append(f"RT checks {summary['checks']} failures {summary['failures']} | {verdict} with return code {returncode} "
                            "is neither a passed check nor a failed one")
    elif returncode != 0:
        problems.append(f"return code {returncode}, expected 0")
    if MISSING_READBACK.search(text):  # engine.cpp:2416: no ray was judged, whatever the summary says
        problems.append("RT check frame: missing same-frame readback (an infrastructure failure, no ray was compared)")
    draws = f16_check.fallback_draws(text)
    if draws is None or draws > 0:
        problems.append(f"fallback pipelines served (fallback draws {draws}): not the engine's own pipelines")
    if report is None:
        problems.append("no readable report json")
    elif "apple9" in arm.extras and "apple9" not in str((report.get("hardware") or {}).get("effective_capabilities", "")).lower():
        problems.append("hardware.effective_capabilities is not apple9")
    if pfm_error:
        problems.append(pfm_error)
    return problems


def execute_arm(binary, outdir, arm, deadline):
    """Runs one renderer process; returns (record, data) - data is None for an invalid arm."""
    command = build_command(binary, outdir, arm)
    paths = arm_paths(outdir, arm)
    record = {"name": arm.name, "command": command, "returncode": None, "problems": [], "report": str(paths["report"])}
    busy = gpu_lock.running_gpu_processes()
    if busy:
        raise InvalidRun(f"{arm.name}: another GPU process is running ({', '.join(busy)})")
    remaining = deadline - now()
    if remaining <= 0:
        raise InvalidRun(f"{arm.name}: the {BUDGET_SECONDS} s budget of the invocation is exhausted")
    for key in ("log", "folder", "pfm", "report", "snap"):
        path = paths[key]
        if path is not None and path.exists():
            raise InvalidRun(f"{arm.name}: {path} already exists (nothing is deleted: the runner hands every invocation a fresh folder)")
    if paths["folder"] is not None:
        paths["folder"].mkdir(parents=True)
    with paths["log"].open("wb") as output:
        try:
            record["returncode"] = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, timeout=min(RUN_TIMEOUT_SECONDS, remaining),
                                                  check=False, env=dc.child_environment(arm)).returncode
        except subprocess.TimeoutExpired:
            record["returncode"] = None
    text = paths["log"].read_text(errors="replace")
    report = dc.read_report_file(paths["report"])
    image = pfm_error = None
    finished = record["returncode"] is not None and record["returncode"] >= 0
    if finished and arm.capture:
        try:
            image = f12_reference.read_pfm(paths["pfm"]) if arm.form in F15_KEYS else dc.read_pfm(paths["pfm"].read_bytes(), *extent(command))
        except (OSError, ValueError) as error:
            pfm_error = f"capture PFM unreadable: {type(error).__name__}: {error}"
    problems = arm_problems(arm, record["returncode"], text, report, pfm_error, f16_check.command_frames(command))
    if finished and arm.snap and not (paths["snap"] / "scene.json").is_file():
        problems.append(f"the reference snapshot {paths['snap']} holds no scene.json")
    record["problems"] = problems
    if problems:
        return record, None
    return record, {"arm": arm, "command": command, "pfm": image, "report": report, "log": text,
                    "snap": paths["snap"] if arm.snap else None, "folder": paths["folder"],
                    "rt": rt_summary(text) if arm.contract == "debug-rt" else None}


# --- the judges --------------------------------------------------------------------------------------------------------------------------

def _judge_coverage_shadow(key, threshold, gate_name, ring, control, data, summary):
    outdir = data["outdir"]
    folder = outdir / "coverage"
    gate = f15_check.THRESHOLDS["transmissive_shadow"]
    for field, bound in (("mean", "mean_per_object"), ("p95", "p95_per_object")):
        if dc.threshold(threshold, field) != gate[bound]:
            raise InvalidRun(f"the {threshold} {field} bound of tools/f16_thresholds.json differs from f15's transmissive_shadow {bound}: "
                             "the gate id and the evaluator must say the same")
    seeded = None
    if control is not None and outdir.name == f"control-{control}":  # the gate's reference is reused when f15's cache check accepts it
        seeded = f15_check.seed_reference_from_cache(outdir.parent / "coverage", folder)
    entry = f15_check.evaluate_shadow_scenario(np, key, folder, "green")
    if ring is not None:  # brief 18b1 R4: f15's cache check ignores the coverage ring, so the reference's own report is checked
        reported = json.loads((folder / "reference" / "reference.json").read_text()).get("coverage_ring_m")
        if reported != ring:
            raise InvalidRun(f"the reference was rendered with coverage_ring_m {reported!r}, not {ring} (brief 18b1 R4)")
    summary["judge"] = {"regions": entry["result"]["objects"], "model_gate": entry["model_gate"], "controls": entry["controls"],
                        "lit_floor_diagnostic": entry["lit_floor_diagnostic"], "gates_pass": entry["gates_pass"],
                        "discriminating": entry["discriminating"], "reference_seed": seeded}
    if not entry["discriminating"]:
        raise InvalidRun("a reference-side control passes the gate or the declared model fails it: the fixture cannot judge")
    if entry["result"]["pass"]:
        return EXIT_MET, []
    worst = max(entry["result"]["objects"], key=lambda o: o.get("mean", 0.0))
    return EXIT_FAILED, [f"{gate_name} failed: worst region {worst.get('label') or worst['instance']} mean {worst.get('mean')} p95 {worst.get('p95')}"]


def judge_shd1(arms, control, data, summary):
    return _judge_coverage_shadow(SHD1_KEY, "shd1", "SHD-1", None, control, data, summary)


def judge_shd2(arms, control, data, summary):
    import f15_shadow_reference  # lazily, as render_mask does
    return _judge_coverage_shadow(SHD2_KEY, "shd2", "SHD-2", f15_shadow_reference.COVERAGE_RING_CSM, control, data, summary)


def judge_checks(arms, control, data, summary):
    rows, reasons = {}, []
    for arm in arms:
        entry = data["arms"][arm.name]
        rt = entry["rt"]
        alpha_tests = (entry["report"].get("rt") or {}).get("opaque_alpha_tests")
        rows[arm.name] = {"checks": rt["checks"], "failures": rt["failures"], "passed": rt["passed"], "opaque_alpha_tests": alpha_tests,
                          "opaque_alpha_frames": rt["opaque_alpha_frames"]}
        if not rt["passed"]:
            reasons.append(f"{arm.name}: RT checks {rt['checks']} failures {rt['failures']}")
    # PUBLISHED, never part of the verdict (brief R4: no engine control can make it fail without an engine change)
    zero = all(row["opaque_alpha_tests"] == 0 and row["opaque_alpha_frames"] == 0 for row in rows.values())
    summary["judge"] = {"arms": rows, "opaque_alpha_zero": zero}
    return (EXIT_FAILED if reasons else EXIT_MET), reasons


def judge_ulp(arms, control, data, summary):
    first, second = (data["arms"][arm.name]["pfm"] for arm in arms[:2])
    if first.shape != second.shape:
        raise InvalidRun(f"the two captures differ in size ({first.shape} and {second.shape})")
    maximum = int(dc.ulp_distance(first, second).max())
    differing = int(dc.bit_differs(first, second).sum())
    total = int(first.shape[0] * first.shape[1])
    summary["judge"] = {"compared": [arms[0].name, arms[1].name], "max_ulp": maximum, "differing_pixels": differing, "pixels": total,
                        "fraction": differing / total}
    if control is not None:  # the ticket's expected effect: more than 1 % of the pixels differ (exact rational comparison)
        if differing > fractions.Fraction(str(CONTROL_MIN_FRACTION)) * total:
            return EXIT_FAILED, [f"{differing} of {total} pixels differ bit for bit under the control (more than {CONTROL_MIN_FRACTION:.0%})"]
        return EXIT_MET, []
    bound = dc.threshold("shd3", "ulp")
    if maximum > bound:
        return EXIT_FAILED, [f"max ULP {maximum} between {arms[0].name} and {arms[1].name} (at most {bound}); {differing} pixels differ"]
    return EXIT_MET, []


def lights_count(snap):
    document = json.loads((pathlib.Path(snap) / "scene.json").read_text())
    if "sampled_lights" not in document:
        raise InvalidRun(f"{snap}/scene.json has no sampled_lights")
    return len(document["sampled_lights"])


def judge_lights(arms, control, data, summary):
    counts = {arm.name: lights_count(data["arms"][arm.name]["snap"]) for arm in arms}
    summary["judge"] = {"sampled_lights": counts}
    if any(counts.values()):
        return EXIT_FAILED, [f"sampled_lights is not empty: {counts}"]
    return EXIT_MET, []


def render_mask(snapshot, out):
    """The F15 declared-model render of a snapshot at the RT envelope (the tests patch this); writes masks.npz and reference.json in `out`."""
    import f15_shadow_reference
    code = f15_shadow_reference.main(["render", str(snapshot), "--out", str(out), "--margin", str(f15_check.SHADOW_ENVELOPE["rt"]),
                                      "--no-ground-truth"])
    if code:
        raise InvalidRun(f"the mask render of {snapshot} failed ({code})")


def instance_at(scene, x, y):
    found = [i for i, instance in enumerate(scene["instances"]) if abs(instance["world"][12] - x) < 1e-4 and abs(instance["world"][13] - y) < 1e-4]
    return found


def snapshot_identity(path):
    scene = json.loads((pathlib.Path(path) / "scene.json").read_text())
    return scene["camera"], [(i["slot"], i["mesh"], i["world"]) for i in scene["instances"]]


def judge_twin(arms, control, data, summary):
    outdir = data["outdir"]
    gate_snap = outdir / "panes-snap" if control is None else outdir.parent / "panes-snap"
    if not (gate_snap / "scene.json").is_file():
        raise InvalidRun(f"the gate's panes snapshot {gate_snap} is missing")
    scene = json.loads((gate_snap / "scene.json").read_text())
    found = instance_at(scene, *TWIN_PANE)
    if len(found) != 1:
        raise InvalidRun(f"{len(found)} instances of the panes snapshot sit at the twin pane {TWIN_PANE} (exactly one expected)")
    k = found[0]
    reference = outdir / "mask" / "reference"
    margin = f15_check.SHADOW_ENVELOPE["rt"]
    if control is None:
        render_mask(gate_snap, reference)
    else:
        if snapshot_identity(outdir / "panes-shadows-off-snap") != snapshot_identity(gate_snap):
            raise InvalidRun("the control's snapshot and the gate's have another camera or other instances: the mask would not describe the image")
        summary["mask_seed"] = f15_check.seed_reference_from_cache(outdir.parent / "mask", outdir / "mask")
        if not f15_check.cached_transmission_reference_usable(reference, gate_snap, [], 0, "f15_shadow_reference.py", "samples", margin,
                                                              "f15_transmission_reference.py"):
            render_mask(gate_snap, reference)
    masks = dict(np.load(reference / "masks.npz"))
    first, second = data["arms"][arms[0].name]["pfm"], data["arms"][arms[1].name]["pfm"]
    if masks["roi"].shape != first.shape[:2] or first.shape != second.shape:
        raise InvalidRun(f"the mask {masks['roi'].shape} and the captures {first.shape} / {second.shape} differ in size")
    region = masks["roi"] & (masks["sphere"] == k)
    if not region.any():
        raise InvalidRun(f"the shadow region of instance {k} (the twin pane) is empty")
    distance = dc.ulp_distance(first, second)[region]
    maximum = int(distance.max())
    pane_two = instance_at(scene, *PANE_TWO)
    sanity = None
    if len(pane_two) == 1:
        other = masks["roi"] & (masks["sphere"] == pane_two[0])
        sanity = {"pane2_region_pixels": int(other.sum()), "pane2_mean": float(second[other].mean()) if other.any() else None,
                  "pane3_mean": float(second[region].mean())}
        sanity["pane2_differs"] = sanity["pane2_mean"] is not None and sanity["pane2_mean"] != sanity["pane3_mean"]
    summary["judge"] = {"instance": k, "region_pixels": int(region.sum()), "max_ulp": maximum,
                        "differing_pixels": int(dc.bit_differs(first, second)[region].sum()),
                        "region_max": {arms[0].name: float(first[region].max()), arms[1].name: float(second[region].max())},
                        "sanity": sanity}
    if maximum > TWIN_ULP:
        return EXIT_FAILED, [f"max ULP {maximum} over the {int(region.sum())} pixels of the twin pane's region (at most {TWIN_ULP})"]
    return EXIT_MET, []


JUDGES = {"shd1": judge_shd1, "shd2": judge_shd2, "checks": judge_checks, "twin": judge_twin, "ulp": judge_ulp, "lights": judge_lights}


def judge(rig, control, data, summary):
    """(exit, reasons) of a rig whose arms all executed validly."""
    the_plan = plan(rig, control)
    return JUDGES[the_plan["judge"]](the_plan["arms"], control, data, summary)


# --- running and the command line -----------------------------------------------------------------------------------------------------------

def run_rig(binary, outdir, rig, control, summary):
    the_plan = plan(rig, control)
    deadline = now() + BUDGET_SECONDS
    data = {"outdir": pathlib.Path(outdir), "arms": {}}
    for arm in the_plan["arms"]:
        record, arm_data = execute_arm(binary, outdir, arm, deadline)
        summary["runs"].append(record)
        if record["problems"]:
            raise InvalidRun(f"{arm.name}: " + "; ".join(record["problems"]))
        data["arms"][arm.name] = arm_data
    exit_code, reasons = judge(rig, control, data, summary)
    return exit_code, "; ".join(reasons)


def parse_arguments(argv):
    """(binary, outdir, rig, control) or an error text."""
    arguments, control = list(argv), None
    if "--control" in arguments:
        at = arguments.index("--control")
        if at + 1 >= len(arguments):
            return "--control needs a value"
        control = arguments[at + 1]
        del arguments[at:at + 2]
    if len(arguments) != 3:
        return "expected BINARY OUTDIR RIG"
    binary, outdir, rig = arguments
    try:
        plan(rig, control)
    except ValueError as error:
        return str(error)
    if not pathlib.Path(binary).is_file():
        return f"BINARY {binary!r} is not a file"
    return binary, outdir, rig, control


def main(argv=None):
    parsed = parse_arguments(sys.argv[1:] if argv is None else argv)
    if isinstance(parsed, str):
        print(f"{USAGE}\nerror: {parsed}", file=sys.stderr)
        return EXIT_USAGE
    binary, outdir, rig, control = parsed
    summary = {"rig": rig, "control": control, "exit": EXIT_INVALID, "reason": "", "runs": [], "judge": {}}
    run_error = write_error = None
    try:
        pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
        verdict, reason = run_rig(binary, outdir, rig, control, summary)
    except Exception as error:  # noqa: BLE001 - ANY failure of this script is an invalid run, never a failed gate (exit 1)
        verdict = EXIT_INVALID
        reason = run_error = str(error) if isinstance(error, InvalidRun) else f"{type(error).__name__}: {error}"
    reason = dc.one_line(reason)
    summary["exit"], summary["reason"] = verdict, reason
    try:
        dc.write_summary(outdir, summary)
    except Exception as error:  # noqa: BLE001 - a failed write is an invalid run too
        write_error = f"cannot write summary.json: {type(error).__name__}: {error}"
        verdict = EXIT_INVALID
    problems = ([f"invalid run: {dc.one_line(run_error)}"] if run_error else []) + ([dc.one_line(write_error)] if write_error else [])
    if problems:
        print(f"blend ray rig {rig}: " + "; ".join(problems), file=sys.stderr)
    name = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}[verdict]
    print(f"blend ray rig {rig}{' control ' + control if control else ''}: {name}" + (f": {reason}" if reason else ""))
    return verdict


if __name__ == "__main__":
    sys.exit(main())
