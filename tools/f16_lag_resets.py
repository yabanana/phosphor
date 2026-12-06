#!/usr/bin/env python3
"""F16 closure round (attempt 7), writer TESTS: the device check of the lag switch's reset rule (ticket 20b, residue W10-R10 and the review of the reset).

  f16_lag_resets.py BINARY OUTDIR RIG [--control no-reset]        (through the step fragments of .scratch/f16/closure-a7/steps/TESTS.json)

`--debug-transparency-corrupt lag` makes the Transparency composite read the previous frame's accumulation.  That target is only valid for a frame whose
history it is, so the engine resets it (TransparencyPasses::updateLag): the composite reads the identity composite in the first frame after a presence
gap, a scene epoch change (a bench switch, a shader generation, a history cut) or a change of the render region, and the target is reallocated only when
its backing size really changes.  The report lists the frames of the resets: `transparency.lag_resets` (the engine's frame indices, warm-up included).
Three rigs, one renderer process each, API and shader validation (the run ends clean or it is an invalid run):

  switch  `oit-quads` with `--switch-every 20` over 200 frames, warm-up 0: the eight benches come round, the transparency pass is present on the first
          bench only, so the module's frames at a switch are 0 (the first allocation) and 160 (back on the first bench after a presence gap).  The
          reset frames must EQUAL the switch frames at which the module's bench is current, and the run must come back to the oit bench (the log).
  toggle  `activation-toggle` with `--material-toggle-every 40` over 400 frames, warm-up 100: the pane's blend flag flips every 40 updates, so the
          transparency pass has a presence gap every other 40 frames at an unchanged size.  The first use (frame < warm-up) allocates the target; every
          later return must reset by the identity and allocate NOTHING: the report's `gpu_allocations` over the measured frames is 0 (rule O7), and at
          least TOGGLE_MIN_RESETS resets are listed after the warm-up.
  region  `oit-quads` at 1280x720 with `--post --resolution-script 30` over 180 frames, warm-up 0: the render scale cycles 1.0, 0.75, 0.5, 0.875 every 30
          frames at a FIXED output size, so the lag target's backing size (max of the output and the render size) never changes while the region its
          content covers does: the reset frames are the frame 0 allocation and every region change, [0, 30, 60, 90, 120, 150] (review of the reset:
          a size-only rule missed this).

The control `no-reset` runs the same rig with `--debug-transparency-corrupt lag-no-reset` (the lag switch with its reset rule disabled, the target still
created when missing): the same predicate must fail (no reset after the first allocation), which exits 1.

Exit 0 gate met, 1 gate failed, 2 usage, 3 invalid run (the renderer failed or printed a validation message, the report is missing or unreadable).
OUTDIR/summary.json for 0, 1 and 3.  One renderer process, no lock of its own (the step holds the GPU lock).
"""
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_checked  # noqa: E402

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
TIMEOUT_SECONDS = 300
USAGE = "usage: f16_lag_resets.py BINARY OUTDIR switch|toggle|region [--control no-reset]"
VALIDATE_ENV = {"MTL_DEBUG_LAYER": "1", "MTL_SHADER_VALIDATION": "1", "MTL_DEBUG_LAYER_WARNING_MODE": "nslog",
                "MTL_SHADER_VALIDATION_REPORT_TO_STDERR": "1"}  # tools/f16_check.py VALIDATE_ENV
SWITCH_FRAMES, SWITCH_EVERY, SWITCH_BENCHES = 200, 20, 8  # 8 benches, a switch every 20 frames: the first bench returns at frame 160
TOGGLE_FRAMES, TOGGLE_WARMUP, TOGGLE_EVERY = 400, 100, 40
TOGGLE_MIN_RESETS = 3  # the returns at 120, 200, 280, 360 (the first presence is inside the warm-up); three is the floor of the judgement
REGION_FRAMES, REGION_EVERY = 180, 30  # --resolution-script cycles four render scales (src/app/engine.cpp), one every REGION_EVERY frames
RETURN_LINE = "Switching to test bench: Transparency validation"
RIGS = ("switch", "toggle", "region")

COMMON = ["--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off",
          "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--fixed-timestep", "--no-ui",
          "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--offscreen", "--no-pipeline-archive", "--transparency", "on", "--temporal-views", "1"]


class InvalidRun(Exception):
    """A run that is not evidence: exit 3."""


def expected_switch_frames(frames=SWITCH_FRAMES, every=SWITCH_EVERY, benches=SWITCH_BENCHES):
    """The frames at which the module's bench is current at a switch (or at the start): f % every == 0 and the bench index f / every is a multiple of the
    bench count.  Frame 0 is the first allocation; the others follow a presence gap and a scene epoch change."""
    return [f for f in range(frames) if f % every == 0 and (f // every) % benches == 0]


def expected_region_frames(frames=REGION_FRAMES, every=REGION_EVERY):
    """Frame 0 (the first allocation) and every frame at which the scripted render scale changes (the scales differ pairwise in sequence)."""
    return [f for f in range(frames) if f % every == 0]


def command(binary, outdir, rig, control=None):
    corrupt = "lag-no-reset" if control == "no-reset" else "lag"
    if rig == "switch":
        specific = ["--material-scenario", "oit-quads", "--resolution", "1280x720", "--frames", str(SWITCH_FRAMES), "--warmup", "0", "--switch-every",
                    str(SWITCH_EVERY)]
    elif rig == "region":
        specific = ["--material-scenario", "oit-quads", "--resolution", "1280x720", "--post", "--resolution-script", str(REGION_EVERY), "--frames",
                    str(REGION_FRAMES), "--warmup", "0"]
    else:
        specific = ["--material-scenario", "activation-toggle", "--material-toggle-every", str(TOGGLE_EVERY), "--resolution", "960x540", "--frames",
                    str(TOGGLE_FRAMES), "--warmup", str(TOGGLE_WARMUP)]
    return [str(binary), *COMMON, *specific, "--debug-transparency-corrupt", corrupt, "--report", str(pathlib.Path(outdir) / "report.json")]


def judge(rig, report, log_text=""):
    """[problems] of a parsed report (and the engine log) against the rig's expectation."""
    transparency = report.get("transparency") if isinstance(report, dict) else None
    if not isinstance(transparency, dict):
        return ["the report has no transparency object"]
    resets = transparency.get("lag_resets")
    if not isinstance(resets, list) or not all(isinstance(f, int) and not isinstance(f, bool) for f in resets):
        return [f"transparency.lag_resets is {resets!r}, expected a list of frame indices"]
    problems = []
    if rig == "switch":
        expected = expected_switch_frames()
        if resets != expected:
            problems.append(f"transparency.lag_resets is {resets}, expected the switch frames {expected} of the module's bench")
        returns = log_text.count(RETURN_LINE)
        if returns < 2:
            problems.append(f"the run did not come back to the oit bench ({returns} '{RETURN_LINE}' lines, expected at least 2)")
    elif rig == "region":
        expected = expected_region_frames()
        if resets != expected:
            problems.append(f"transparency.lag_resets is {resets}, expected the first allocation and every render-scale change {expected}")
    else:
        allocations = report.get("gpu_allocations")
        if allocations != 0:
            problems.append(f"gpu_allocations is {allocations!r} over the measured frames, expected 0 (a reset after a presence gap must not allocate)")
        if not resets or resets[0] >= TOGGLE_WARMUP:
            problems.append(f"the first lag allocation is at frame {resets[0] if resets else None}, expected inside the warm-up (< {TOGGLE_WARMUP})")
        measured = [f for f in resets if f >= TOGGLE_WARMUP]
        if len(measured) < TOGGLE_MIN_RESETS:
            problems.append(f"{len(measured)} reset(s) after the warm-up, expected at least {TOGGLE_MIN_RESETS} (the presence returns of the toggle)")
        if resets != sorted(set(resets)):
            problems.append(f"transparency.lag_resets {resets} is not strictly increasing")
    return problems


def run(binary, outdir, rig, control):
    out = pathlib.Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "engine.log"
    status = run_checked.run_checked(command(binary, out, rig, control), log, expected=0, timeout=TIMEOUT_SECONDS,
                                     env=dict(os.environ, **VALIDATE_ENV))
    if not status["passed"]:
        raise InvalidRun("the renderer run failed: " + "; ".join(status["failures"]))
    try:
        report = json.loads((out / "report.json").read_text())
    except (OSError, ValueError) as error:
        raise InvalidRun(f"report.json is missing or unreadable: {error}") from None
    try:
        log_text = log.read_text(errors="replace")
    except OSError:
        log_text = ""
    return judge(rig, report, log_text), report


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    control = None
    if "--control" in arguments:
        at = arguments.index("--control")
        if at + 1 >= len(arguments):
            print(f"{USAGE}\nerror: --control needs a value", file=sys.stderr)
            return EXIT_USAGE
        control = arguments[at + 1]
        del arguments[at:at + 2]
    if len(arguments) != 3 or control not in (None, "no-reset") or arguments[2] not in RIGS:
        print(f"{USAGE}\nerror: expected BINARY OUTDIR switch|toggle|region [--control no-reset]", file=sys.stderr)
        return EXIT_USAGE
    binary, outdir, rig = arguments
    if not pathlib.Path(binary).is_file():
        print(f"{USAGE}\nerror: BINARY {binary!r} is not a file", file=sys.stderr)
        return EXIT_USAGE
    summary = {"rig": rig, "control": control}
    try:
        problems, report = run(binary, outdir, rig, control)
        transparency = report.get("transparency") if isinstance(report, dict) else None
        summary["lag_resets"] = transparency.get("lag_resets") if isinstance(transparency, dict) else None
        summary["gpu_allocations"] = report.get("gpu_allocations") if isinstance(report, dict) else None
        verdict, reason = (EXIT_FAILED, "; ".join(problems)) if problems else (EXIT_MET, "")
    except InvalidRun as error:
        verdict, reason = EXIT_INVALID, str(error)
    except Exception as error:  # noqa: BLE001 - any failure of this script is an invalid run, never a failed gate
        verdict, reason = EXIT_INVALID, f"{type(error).__name__}: {error}"
    summary["exit"], summary["reason"] = verdict, reason
    pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
    (pathlib.Path(outdir) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    name = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}[verdict]
    print(f"lag resets {rig}{' control ' + control if control else ''}: {name}" + (f": {reason}" if reason else ""))
    return verdict


if __name__ == "__main__":
    sys.exit(main())
