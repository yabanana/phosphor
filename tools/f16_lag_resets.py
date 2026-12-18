#!/usr/bin/env python3
"""F16 closure round (attempt 7), writer TESTS: the device check of the lag switch's reset rule (ticket 20b, residue W10-R10 and the review of the reset).

  f16_lag_resets.py BINARY OUTDIR RIG [--control no-reset]        (through the step fragments of .scratch/f16/closure-a7/steps/TESTS.json)

`--debug-transparency-corrupt lag` makes the Transparency composite read the previous frame's accumulation.  That target is only valid for a frame whose
history it is, so the engine resets it (TransparencyPasses::updateLag): the composite reads the identity composite in the first frame after a presence
gap, a scene epoch change (a bench switch, a shader generation, a history cut) or a change of the render region, and the target is reallocated only when
its backing size really changes.  The report lists the frames of the resets: `transparency.lag_resets` (the engine's frame indices, warm-up included;
the module keeps the first LIST_MAX = 64 of them) and `transparency.lag_reset_count` (all of them).  Every judgement below is an EXACT equality of the
list with the frames the rig's schedule predicts, and of the count with their number.  Five rigs, one renderer process each, API and shader validation
(the run ends clean or it is an invalid run):

  switch  `oit-quads` with `--switch-every 20` over 200 frames, warm-up 0: the eight benches come round, the transparency pass is present on the first
          bench only, so the module's frames at a switch are 0 (the first allocation) and 160 (back on the first bench after a presence gap AND a scene
          epoch change: the cause of this reset alone is not told apart here, the epoch rig does).  The run must come back to the oit bench (the log).
  toggle  `activation-toggle` with `--material-toggle-every 40` over 400 frames, warm-up 100: the pane's blend flag flips at the engine updates 40, 80,
          120, ... (TransparencyValidation::update: `++updates_ % toggleEvery_`; update u runs in frame u - 1), the pane starts opaque, so the odd
          flips bring the pane back to the transparent list and the even ones take it away: the transparency pass has a presence gap every other 40
          frames at an unchanged size.  The returns are the frames u - 1 = 119, 199, 279, 359, 439 and the FIRST activation, which lists the pane at
          frame 40, not 39: SceneStore holds a BLEND edit until Engine::f16BlendGateOpen says every pipeline of the new gate bits is final (ticket 22),
          the first activation of this run requests them, so exactly one frame is held (the report's `deferred_draws` counts held frames: HELD_FRAMES = 1)
          and the pane is applied one frame later; the later returns find every pipeline final and are not held.  Hence the first interval is 79 frames
          (119 - 40) and the others 80: [40, 119, 199, 279, 359, 439].  Nothing is allocated by a reset: the report's `gpu_allocations` over the measured
          frames is 0 (rule O7; the first allocation is at frame 40, inside the warm-up).
  region  `oit-quads` at 1280x720 with `--post --resolution-script 30` over 180 frames, warm-up 0: the render scale cycles 1.0, 0.75, 0.5, 0.875 every 30
          frames at a FIXED output size, so the lag target's backing size (max of the output and the render size) never changes while the region its
          content covers does: the reset frames are the frame 0 allocation and every region change, [0, 30, 60, 90, 120, 150] (review of the reset:
          a size-only rule missed this).
  epoch   `oit-quads` on ONE bench with `--debug-hot-reload` (the probe library of the build is swapped in through the hot-reload path at the frame the
          engine reaches 5 presented frames, and served once every pipeline of the new generation is final): Engine::frame then increments
          `sceneEpoch_` (a shader generation) at a frame the rig does not choose.  No bench switch, no presence gap (the pass is present from frame 0
          and never deferred: `deferred_frames_total` 0), no change of the render region, so the epoch term of the rule is the ONLY cause: the resets
          must be exactly two, the first allocation at frame 0 and one after the reload request (the log shows exactly one reload, committed).  The
          option has a self-test of its own (Engine::checkHotReloadCapture): with `--capture` it reads the last frame, which must hold only the probe's
          magenta (the probe `post_fs` writes it over the whole frame), and prints `HOT-RELOAD reloads 1 | probe pixels N | ... | PASS`.  The rig passes
          `--capture`, so the clean run EXITS 0 and the judge requires that exit and that one PASS line: an app failure never hides behind the
          expected status.  A control that fails does so on the lag list alone (the app still exits 0 with its PASS).  The hot reload is refused under
          `--pipeline-sync`, so this rig runs asynchronously (the one image it writes is the capture).
  cap     the switch rig with `--switch-every 1` over 600 frames: the first bench returns every 8 frames, 75 resets; the report lists the first 64 and
          counts all 75 (the list cannot grow without bound).

The control `no-reset` runs the same rig with `--debug-transparency-corrupt lag-no-reset` (the lag switch with its reset rule disabled, the target still
created when missing): the same predicate must fail (no reset after the first allocation), which exits 1.

Exit 0 gate met, 1 gate failed (the judged lag list or count differs), 2 usage, 3 invalid run (the renderer failed or exited non-zero, printed a
validation message or lacks its own PASS line, the report is missing or unreadable).
OUTDIR/summary.json for 0, 1 and 3.  One renderer process, no lock of its own (the step holds the GPU lock).
"""
import json
import os
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_checked  # noqa: E402

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
TIMEOUT_SECONDS = 300
USAGE = "usage: f16_lag_resets.py BINARY OUTDIR switch|toggle|region|epoch|cap [--control no-reset]"
VALIDATE_ENV = {"MTL_DEBUG_LAYER": "1", "MTL_SHADER_VALIDATION": "1", "MTL_DEBUG_LAYER_WARNING_MODE": "nslog",
                "MTL_SHADER_VALIDATION_REPORT_TO_STDERR": "1"}  # tools/f16_check.py VALIDATE_ENV
LIST_MAX = 64  # TransparencyPasses::LagResetListMax: the report lists the first 64 reset frames and counts the rest (tests/test_blend_clip.cpp L6)
SWITCH_FRAMES, SWITCH_EVERY, SWITCH_BENCHES = 200, 20, 8  # 8 benches, a switch every 20 frames: the first bench returns at frame 160
CAP_FRAMES, CAP_EVERY = 600, 1  # a switch every frame: the first bench returns every 8 frames, 75 resets (more than LIST_MAX)
TOGGLE_FRAMES, TOGGLE_WARMUP, TOGGLE_EVERY = 400, 100, 40
TOGGLE_HELD_FRAMES = 1  # the first activation's held BLEND edit (ticket 22: SceneStore holds it until the gate bits' pipelines are final)
REGION_FRAMES, REGION_EVERY = 180, 30  # --resolution-script cycles four render scales (src/app/engine.cpp), one every REGION_EVERY frames
EPOCH_FRAMES = 2400  # long enough for a COLD reload: the 79 pipelines of the probe library compiled from scratch took ~14 s on the M5 Max; with the Metal shader cache warm
# the same reload takes 0.2 s and the reset lands at frame 6 (measured: [0, 6] three times); the judge accepts any frame after the request
EPOCH_FRAME_DELAY_MS = 20  # --debug-frame-delay-ms: ~25 ms per frame, so the run lasts ~60 s: a cold reload (~14 s, frame ~550) lands with a wide margin (at 5 ms a cold reload landed 1.2 s before the end)
EPOCH_REQUEST_FRAME = 5  # Engine::pollShaderReload: --debug-hot-reload swaps the probe in once presentedFrames_ >= 5
PROBE_NAME = "hot-reload-probe.metallib"  # built beside the binary (cmake/App.cmake: shaders/hot-reload-probe.metallib)
RELOAD_LINES = ("Shader reload: recompiling", "Shaders reloaded: generation")  # PipelineCache::reload / drain: one each, in this order
HOT_RELOAD_PREFIX = "HOT-RELOAD "  # Engine::checkHotReloadCapture prints exactly one line with it: "HOT-RELOAD reloads 1 | probe pixels N | ... | PASS" or FAIL
HOT_RELOAD_PASS = r"^HOT-RELOAD reloads 1 \| probe pixels [1-9][0-9]* \| other pixels [0-9]+ in [01] colours \| PASS$"
RETURN_LINE = "Switching to test bench: Transparency validation"
RIGS = ("switch", "toggle", "region", "epoch", "cap")

COMMON = ["--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off",
          "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--fixed-timestep", "--no-ui",
          "--no-vsync", "--no-gpu-timing", "--offscreen", "--no-pipeline-archive", "--transparency", "on", "--temporal-views", "1"]
SYNC = ["--pipeline-sync"]  # every rig but the epoch one: the schedule does not depend on compile timing (a hot reload is refused under it)


class InvalidRun(Exception):
    """A run that is not evidence: exit 3."""


def expected_switch_frames(frames=SWITCH_FRAMES, every=SWITCH_EVERY, benches=SWITCH_BENCHES):
    """The frames at which the module's bench is current at a switch (or at the start): f % every == 0 and the bench index f / every is a multiple of the
    bench count.  Frame 0 is the first allocation; the others follow a presence gap and a scene epoch change."""
    return [f for f in range(frames) if f % every == 0 and (f // every) % benches == 0]


def expected_region_frames(frames=REGION_FRAMES, every=REGION_EVERY):
    """Frame 0 (the first allocation) and every frame at which the scripted render scale changes (the scales differ pairwise in sequence)."""
    return [f for f in range(frames) if f % every == 0]


def expected_toggle_frames(frames=TOGGLE_FRAMES + TOGGLE_WARMUP, every=TOGGLE_EVERY, held=TOGGLE_HELD_FRAMES):
    """The frames at which the toggled pane is listed again.  The flag flips at the engine updates every, 2 every, ... (update u runs in frame u - 1);
    the pane starts opaque, so the odd flips (every, 3 every, ...) bring it back: frame u - 1, and `held` frames later for the very first one (the
    gate's one held frame).  `frames` is the number of engine frames of the run (warm-up included)."""
    out = []
    flip = 1
    while flip * every <= frames:
        if flip % 2 == 1:
            frame = flip * every - 1 + (held if flip == 1 else 0)
            if frame < frames:
                out.append(frame)
        flip += 1
    return out


def command(binary, outdir, rig, control=None):
    corrupt = "lag-no-reset" if control == "no-reset" else "lag"
    if rig == "switch":
        specific = SYNC + ["--material-scenario", "oit-quads", "--resolution", "1280x720", "--frames", str(SWITCH_FRAMES), "--warmup", "0",
                           "--switch-every", str(SWITCH_EVERY)]
    elif rig == "cap":
        specific = SYNC + ["--material-scenario", "oit-quads", "--resolution", "1280x720", "--frames", str(CAP_FRAMES), "--warmup", "0",
                           "--switch-every", str(CAP_EVERY)]
    elif rig == "region":
        specific = SYNC + ["--material-scenario", "oit-quads", "--resolution", "1280x720", "--post", "--resolution-script", str(REGION_EVERY),
                           "--frames", str(REGION_FRAMES), "--warmup", "0"]
    elif rig == "epoch":
        probe = pathlib.Path(binary).parent / "shaders" / PROBE_NAME
        specific = ["--material-scenario", "oit-quads", "--resolution", "1280x720", "--frames", str(EPOCH_FRAMES), "--warmup", "0",
                    "--debug-frame-delay-ms", str(EPOCH_FRAME_DELAY_MS), "--debug-hot-reload", str(probe),
                    "--capture", str(pathlib.Path(outdir) / "epoch-capture.png")]  # the option's self-test reads this capture: without it the app exits 1
    else:
        specific = SYNC + ["--material-scenario", "activation-toggle", "--material-toggle-every", str(TOGGLE_EVERY), "--resolution", "960x540",
                           "--frames", str(TOGGLE_FRAMES), "--warmup", str(TOGGLE_WARMUP)]
    return [str(binary), *COMMON, *specific, "--debug-transparency-corrupt", corrupt, "--report", str(pathlib.Path(outdir) / "report.json")]


def _is_frame_list(value):
    return isinstance(value, list) and all(isinstance(f, int) and not isinstance(f, bool) for f in value)


def _is_count(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def reset_problems(resets, count, expected, label):
    """Exact equality of the listed frames with the first LIST_MAX expected ones and of the count with all of them."""
    problems = []
    if resets != expected[:LIST_MAX]:
        problems.append(f"transparency.lag_resets is {resets}, expected {label} {expected[:LIST_MAX]}")
    if count != len(expected):
        problems.append(f"transparency.lag_reset_count is {count!r}, expected {len(expected)} ({label})")
    return problems


def judge(rig, report, log_text=""):
    """[problems] of a parsed report (and the engine log) against the rig's expectation."""
    transparency = report.get("transparency") if isinstance(report, dict) else None
    if not isinstance(transparency, dict):
        return ["the report has no transparency object"]
    resets, count = transparency.get("lag_resets"), transparency.get("lag_reset_count")
    if not _is_frame_list(resets):
        return [f"transparency.lag_resets is {resets!r}, expected a list of frame indices"]
    if not _is_count(count):
        return [f"transparency.lag_reset_count is {count!r}, expected a count"]
    problems = []
    if rig == "switch":
        problems += reset_problems(resets, count, expected_switch_frames(), "the switch frames of the module's bench")
        returns = log_text.count(RETURN_LINE)
        if returns < 2:
            problems.append(f"the run did not come back to the oit bench ({returns} '{RETURN_LINE}' lines, expected at least 2)")
    elif rig == "cap":
        expected = expected_switch_frames(CAP_FRAMES, CAP_EVERY)
        problems += reset_problems(resets, count, expected, "the first %d switch frames of the module's bench" % LIST_MAX)
        if len(expected) <= LIST_MAX:
            problems.append(f"the rig predicts {len(expected)} resets, not more than the list cap {LIST_MAX}: it does not exercise the cap")
    elif rig == "region":
        problems += reset_problems(resets, count, expected_region_frames(), "the first allocation and every render-scale change")
    elif rig == "epoch":
        problems += epoch_problems(resets, count, transparency, log_text)
    else:
        allocations = report.get("gpu_allocations")
        if allocations != 0:
            problems.append(f"gpu_allocations is {allocations!r} over the measured frames, expected 0 (a reset after a presence gap must not allocate)")
        problems += reset_problems(resets, count, expected_toggle_frames(), "the toggle's returns (the first one held %d frame)" % TOGGLE_HELD_FRAMES)
        if transparency.get("deferred_draws") != TOGGLE_HELD_FRAMES:
            problems.append(f"transparency.deferred_draws is {transparency.get('deferred_draws')!r}, expected {TOGGLE_HELD_FRAMES} "
                            "(the first activation's held frame explains the first interval of 79 frames)")
    return problems


def epoch_problems(resets, count, transparency, log_text):
    """The epoch rig: the first allocation at frame 0 and ONE reset after the reload request, with the reload visible in the log and no deferred frame
    (no presence gap before the pass was first present; the scene, the output size and the render region never change)."""
    problems = []
    if count != 2 or len(resets) != 2:
        problems.append(f"transparency.lag_resets is {resets} (count {count}), expected the first allocation and ONE reset at the scene epoch change")
    else:
        if resets[0] != 0:
            problems.append(f"the first lag allocation is at frame {resets[0]}, expected frame 0 (the pass is present from the start)")
        if resets[1] <= EPOCH_REQUEST_FRAME:
            problems.append(f"the second reset is at frame {resets[1]}, expected after the reload request (frame {EPOCH_REQUEST_FRAME})")
    if transparency.get("deferred_frames_total") != 0:
        problems.append(f"transparency.deferred_frames_total is {transparency.get('deferred_frames_total')!r}, expected 0 (no presence gap: the epoch "
                        "must be the only cause)")
    positions = []
    for line in RELOAD_LINES:
        found = log_text.count(line)
        if found != 1:
            problems.append(f"the log has {found} '{line}' lines, expected exactly 1 (the reload of the probe library, committed)")
        positions.append(log_text.find(line))
    if all(at >= 0 for at in positions) and positions != sorted(positions):
        problems.append("the reload is committed before it was requested in the log")
    return problems


def run(binary, outdir, rig, control):
    out = pathlib.Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "engine.log"
    # Every rig's renderer exits 0 (run_checked also scans the log for validation messages then).  The epoch rig's renderer also runs the option's
    # own self-test on its capture: that one PASS line is required, so an app failure cannot hide behind an expected status.
    required = (HOT_RELOAD_PASS,) if rig == "epoch" else ()
    status = run_checked.run_checked(command(binary, out, rig, control), log, expected=0, required=required, timeout=TIMEOUT_SECONDS,
                                     env=dict(os.environ, **VALIDATE_ENV))
    if not status["passed"]:
        raise InvalidRun("the renderer run failed: " + "; ".join(status["failures"]))
    try:
        log_text = log.read_text(errors="replace")
    except OSError:
        log_text = ""
    if rig == "epoch":
        lines = [line for line in log_text.splitlines() if line.startswith(HOT_RELOAD_PREFIX)]
        if len(lines) != 1 or not re.match(HOT_RELOAD_PASS, lines[0]):
            raise InvalidRun(f"the option's self-test did not print exactly one PASS line (got {lines[:3]})")
    try:
        report = json.loads((out / "report.json").read_text())
    except (OSError, ValueError) as error:
        raise InvalidRun(f"report.json is missing or unreadable: {error}") from None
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
        print(f"{USAGE}\nerror: expected BINARY OUTDIR {'|'.join(RIGS)} [--control no-reset]", file=sys.stderr)
        return EXIT_USAGE
    binary, outdir, rig = arguments
    if not pathlib.Path(binary).is_file():
        print(f"{USAGE}\nerror: BINARY {binary!r} is not a file", file=sys.stderr)
        return EXIT_USAGE
    probe = pathlib.Path(binary).parent / "shaders" / PROBE_NAME
    if rig == "epoch" and not probe.is_file():
        print(f"{USAGE}\nerror: the probe library {str(probe)!r} is not a file (build the phosphor_probe_shaders target)", file=sys.stderr)
        return EXIT_USAGE
    summary = {"rig": rig, "control": control}
    try:
        problems, report = run(binary, outdir, rig, control)
        transparency = report.get("transparency") if isinstance(report, dict) else None
        transparency = transparency if isinstance(transparency, dict) else {}
        for key in ("lag_resets", "lag_reset_count", "deferred_draws", "deferred_frames_total"):
            summary[key] = transparency.get(key)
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
