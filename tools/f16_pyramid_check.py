#!/usr/bin/env python3
"""F16 ticket 23: the backend of the PYR-1 keys of tools/f16_keys/23.py (`pyr-checker@levels`, `pyr-checker@overflow`, ...).

  python3 -I tools/f16_pyramid_check.py BINARY OUTDIR RIG [--control box]

The runner (tools/f16_check.py, kind `script`) starts it through tools/f16_pyramid_check.sh while it holds the GPU lock, so this file
takes no lock.  It is stdlib only and runs the renderer processes one after the other: per arm the eleven (levels) `opaque-pyramid`
captures of the pyr-checker fixture and `opaque` captures of the same frame 3 (`--capture-linear-level k`, the level capture path of
src/platform/metal/linear_capture.cpp).  A judged arm captures `opaque` as its first and again (`opaque-repeat`) as its last process: a
byte difference is an invalid run (determinism across processes is a precondition, judged before any level comparison).  A failure to
write summary.json is an invalid run too.  The numpy evaluator (tools/f16_pyramid_compare.py: the twin of ticket 25, the thresholds of
tools/f16_thresholds.json) runs in a CPU-only `uv` subprocess of its own, one per judged arm, so that the runner's timeout never
orphans a renderer behind `uv`.

  RIG      levels (1280x720 and 1920x1080) | overflow | apple9 | rt | temporal | f14 | async | transients
  control  box (rig levels only): the reduce is a 2x2 box (`--debug-opaque-pyramid-corrupt box`), so PYR-1 must fail on level 1
           (the gate is "failed" = exit 1, which is what the runner requires of a control)

Exit status: 0 gate met, 1 gate failed, 2 usage (unknown rig or control, `box` with another rig, a bad budget), 3 invalid run (a timeout,
a signal, a return code or EXIT line that disagrees, fallback pipelines, no report or capture, forced Apple9 not effective, overflow not
forced, the evaluator failing, the time budget, a crash of this backend).  For 0, 1 and 3 the backend writes OUTDIR/summary.json (the
runner refuses exit 0 without it).

Time: the budget is F16_PYRAMID_BUDGET_SECONDS (a positive integer, default 280) of the runner's 300 s.  Before every subprocess the
backend computes left = budget - elapsed: below 20 s it stops with 3, otherwise the subprocess gets min(60, left) seconds.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import time
from collections import namedtuple

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_check  # noqa: E402

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
USAGE = "usage: f16_pyramid_check.py BINARY OUTDIR RIG [--control box]"

BUDGET_VARIABLE = "F16_PYRAMID_BUDGET_SECONDS"
BUDGET_DEFAULT = 280
START_MARGIN = 20  # seconds: below this the backend starts nothing
PROCESS_CAP = 60   # seconds: the longest a renderer or the evaluator may run
OVERFLOW_FRAMES = 4

# The fixture of the ticket (the pyr-checker rig, 4 frames, capture frame 3), in its order; rig tokens replace an option in place.
FIXTURE = ["--scene", "procedural", "--bench", "2", "--material-scenario", "pyr-checker", "--render-path", "visibility",
           "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
           "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4",
           "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--debug-opaque-pyramid"]
PYRAMID_FLAG = "--debug-opaque-pyramid"
CAPTURE_FRAME = "3"
CONTROLS = {"box": ["--debug-opaque-pyramid-corrupt", "box"]}

# kind "pyramid": the level captures and the opaque capture; kind "reactive": the reactive-mask pair of the temporal rig.
Arm = namedtuple("Arm", "name tokens width height judged kind")


def _arm(name, tokens=(), size=(1280, 720), judged=True):
    return Arm(name, list(tokens), size[0], size[1], judged, "pyramid")


RIGS = {
    "levels": [_arm("1280x720"), _arm("1920x1080", ["--resolution", "1920x1080"], (1920, 1080))],
    "overflow": [_arm("overflow", f16_check.OVERFLOW_ARGS)],
    "apple9": [_arm("apple9", ["--force-family", "apple9"]), _arm("native", judged=False)],
    "rt": [_arm("rt", ["--rt", "on", "--shadows", "rt", "--lighting", "restir"])],
    "temporal": [_arm("temporal", ["--upscaler", "temporal"]),
                 Arm("reactive", ["--upscaler", "temporal"], 1280, 720, False, "reactive")],
    "f14": [_arm("f14", ["--atmosphere", "on", "--fog", "on", "--clouds", "on"])],
    "async": [_arm("async", ["--debug-async-compute"]), _arm("plain", judged=False)],
    "transients": [_arm("transients", ["--debug-graph-transients"]), _arm("plain", judged=False)],
}
# Arm pairs whose every PFM must be byte-identical (the second of the pair is the plain run).
IDENTITY = {"apple9": [("apple9", "native")], "async": [("async", "plain")], "transients": [("transients", "plain")]}

EXIT_LINE = re.compile(r"^EXIT (-?\d+)$", re.M)


class InvalidRun(Exception):
    """An invalid run (verdict 3): the reason goes into the summary."""


class CompareFailed(InvalidRun):
    """The numpy evaluator could not give a verdict (exit not 0, timeout, unparsable output, `uv` not found)."""


# --- commands -----------------------------------------------------------------------------------------------------------------
def level_count(width, height):
    """The backend's own rule: floor(log2(max)) + 1."""
    return max(width, height).bit_length()


def expected_bytes(width, height):
    """The RGBA16F texel bytes of the whole chain: the sum over the levels of max(w >> l, 1) * max(h >> l, 1) * 8."""
    return sum(max(width >> level, 1) * max(height >> level, 1) * 8 for level in range(level_count(width, height)))


def capture_names(arm):
    if arm.kind == "reactive":
        return ["reactive-on", "reactive-off"]
    levels = [f"level{level}" for level in range(level_count(arm.width, arm.height))]
    if arm.judged:
        # Determinism precondition: `opaque` is the arm's first renderer process and `opaque-repeat` its last.
        return ["opaque"] + levels + ["opaque-repeat"]
    return levels + ["opaque"]


def capture_tokens(capture, folder):
    path = str(pathlib.Path(folder) / f"{capture}.pfm")
    head = ["--capture-linear", path, "--capture-linear-frame", CAPTURE_FRAME, "--capture-linear-signal"]
    if capture in ("opaque", "opaque-repeat"):
        return head + ["opaque"]
    if capture.startswith("reactive-"):
        return head + ["reactive"]
    return head + ["opaque-pyramid", "--capture-linear-level", capture[len("level"):]]


def fixture(binary):
    return [str(binary)] + FIXTURE


def rig_commands(binary, outdir, rig, control=None):
    """The ordered list of (arm, capture, argv) of one backend run: the fixture with the arm's tokens replacing options in place, the
    control tokens, the capture tokens, then `--report ARM/report-<capture>.json`."""
    commands = []
    for arm in RIGS[rig]:
        folder = pathlib.Path(outdir) / arm.name
        for capture in capture_names(arm):
            command = f16_check.replace_options(fixture(binary), arm.tokens)
            if capture == "reactive-off":
                command = [token for token in command if token != PYRAMID_FLAG]
            if control:
                command += CONTROLS[control]
            command += capture_tokens(capture, folder)
            command += ["--report", str(folder / f"report-{capture}.json")]
            commands.append((arm.name, capture, command))
    return commands


# --- one renderer process and one evaluator process -----------------------------------------------------------------------------
def run_renderer(command, log, timeout):
    """The return code, or None when the renderer timed out (and was killed by subprocess.run)."""
    with pathlib.Path(log).open("wb") as output:
        try:
            return subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, timeout=timeout, check=False).returncode
        except subprocess.TimeoutExpired:
            return None


def run_compare(arm_dir, width, height, timeout):
    """The evaluator's JSON object (tools/f16_pyramid_compare.py through a CPU-only uv process in its own session)."""
    uv = shutil.which("uv")
    if uv is None:
        raise CompareFailed("uv not found: the numpy evaluator cannot run")
    arm_dir = pathlib.Path(arm_dir)
    command = [uv, "run", "--offline", "--no-project", "--python", "3.13", "--with", "mitsuba==3.9.1", "--with", "numpy", "python", "-I",
               str(HERE / "f16_pyramid_compare.py"), str(arm_dir), f"{width}x{height}"]
    with (arm_dir / "compare.json").open("wb") as output, (arm_dir / "compare.log").open("wb") as errors:
        process = subprocess.Popen(command, stdout=output, stderr=errors, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise CompareFailed(f"the evaluator timed out after {timeout:.0f} s") from None
    if code != 0:
        raise CompareFailed(f"the evaluator exited {code} (see {arm_dir / 'compare.log'})")
    lines = [line for line in (arm_dir / "compare.json").read_text().splitlines() if line.strip()]
    try:
        result = json.loads(lines[-1])
    except (IndexError, ValueError):
        raise CompareFailed("the evaluator printed no JSON object") from None
    if not isinstance(result, dict):
        raise CompareFailed("the evaluator's last line is not a JSON object")
    return result


# --- judging --------------------------------------------------------------------------------------------------------------------
def pyramid_fields(report):
    transparency = (report or {}).get("transparency") or {}
    return {"levels": transparency.get("pyramid_levels"), "width": transparency.get("pyramid_width"),
            "height": transparency.get("pyramid_height"), "bytes": transparency.get("pyramid_bytes"),
            "deferred_frames_total": transparency.get("pyramid_deferred_frames_total")}


def run_problem(rig, arm, returncode, text, report, capture_file):
    """Why a renderer run is invalid (None when it is a valid run), in the order of the contract."""
    if returncode is None:
        return "the renderer timed out"
    if returncode < 0 or returncode > 1:
        return f"return code {returncode}"
    exit_lines = EXIT_LINE.findall(text)
    if not exit_lines or int(exit_lines[-1]) != returncode:
        return f"the last EXIT line ({exit_lines[-1] if exit_lines else 'missing'}) differs from the return code {returncode}"
    if returncode == 1 and rig != "overflow":
        return "return code 1 outside the forced-overflow rig"
    if rig == "overflow":
        problems = f16_check.overflow_problems(returncode, text, report, OVERFLOW_FRAMES)
        if problems:
            return "forced overflow: " + "; ".join(problems)
    draws = f16_check.fallback_draws(text)
    if draws is None or draws > 0:
        return f"fallback pipelines served (fallback draws {draws}): not the engine's own pipelines"
    if report is None:
        return "no readable report"
    if arm == "apple9":
        effective = str(((report.get("hardware") or {}).get("effective_capabilities", ""))).lower()
        if "apple9" not in effective:
            return "hardware.effective_capabilities is not apple9"
    if not pathlib.Path(capture_file).is_file():
        return f"the capture {capture_file} is missing"
    return None


def read_report(path):
    """The report JSON, or None when it is missing or unreadable."""
    try:
        return json.loads(pathlib.Path(path).read_text())
    except (OSError, ValueError):
        return None


def identity_of(folder_a, folder_b, names=None):
    """{equal, differing}: byte comparison of every PFM of the two folders (or of `names`)."""
    folder_a, folder_b = pathlib.Path(folder_a), pathlib.Path(folder_b)
    if names is None:
        names = sorted({p.name for p in folder_a.glob("*.pfm")} | {p.name for p in folder_b.glob("*.pfm")})
    differing = [name for name in names
                 if not (folder_a / name).is_file() or not (folder_b / name).is_file() or
                 (folder_a / name).read_bytes() != (folder_b / name).read_bytes()]
    return {"equal": bool(names) and not differing, "differing": differing}


def left_seconds(budget, started):
    return budget - (time.monotonic() - started)


def process_timeout(budget, started):
    """The timeout of the next subprocess; the budget rule: below START_MARGIN seconds left nothing starts."""
    left = left_seconds(budget, started)
    if left < START_MARGIN:
        raise InvalidRun(f"budget: {left:.0f} s left of {budget} s; set {BUDGET_VARIABLE} and the runner's --timeout above it")
    return min(PROCESS_CAP, left)


def new_state(rig, control, budget):
    return {"rig": rig, "control": control, "exit": None, "reason": "", "budget_seconds": budget, "elapsed_seconds": 0.0,
            "commands": [], "arms": {}, "identity": {}, "level1_above_fraction": {}}


def run(binary, outdir, rig, control, budget, state, started):
    """The whole run of one rig; fills `state` as it goes and returns (verdict, reason). Raises InvalidRun for verdict 3."""
    outdir = pathlib.Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    commands = rig_commands(binary, outdir, rig, control)
    state["commands"] = [command for _, _, command in commands]
    arms = {arm.name: arm for arm in RIGS[rig]}
    for arm in arms.values():
        state["arms"][arm.name] = {"resolution": f"{arm.width}x{arm.height}", "runs": [], "report": {}, "pyr1": None}
    reports = {}
    for arm_name, capture, command in commands:
        folder = outdir / arm_name
        folder.mkdir(parents=True, exist_ok=True)
        timeout = process_timeout(budget, started)
        begun = time.monotonic()
        returncode = run_renderer(command, folder / f"engine-{capture}.log", timeout)
        seconds = round(time.monotonic() - begun, 2)
        state["arms"][arm_name]["runs"].append({"capture": capture, "returncode": returncode, "seconds": seconds})
        text = (folder / f"engine-{capture}.log").read_text(errors="replace")
        report = read_report(folder / f"report-{capture}.json")
        problem = run_problem(rig, arm_name, returncode, text, report, folder / f"{capture}.pfm")
        if problem:
            raise InvalidRun(f"{arm_name} {capture}: {problem}")
        reports[(arm_name, capture)] = report
        state["arms"][arm_name]["report"][capture] = pyramid_fields(report)

    # Precondition, judged before anything else: the opaque capture of an arm is bit-reproducible across renderer processes (every level
    # comes from its own process and is judged against the twin of a level of ANOTHER process).
    for arm in arms.values():
        if arm.kind != "pyramid" or not arm.judged:
            continue
        folder = outdir / arm.name
        first, again = folder / "opaque.pfm", folder / "opaque-repeat.pfm"
        same = first.is_file() and again.is_file() and first.read_bytes() == again.read_bytes()
        state["identity"][f"{arm.name}/repeat"] = {"equal": same, "differing": [] if same else ["opaque.pfm", "opaque-repeat.pfm"]}
        if not same:
            raise InvalidRun(f"arm {arm.name}: the opaque capture is not reproducible across processes")

    reasons = []
    # Presence: the five report fields of every run of a judged arm.
    for arm in arms.values():
        if arm.kind != "pyramid" or not arm.judged:
            continue
        expected = {"levels": level_count(arm.width, arm.height), "width": arm.width, "height": arm.height,
                    "bytes": expected_bytes(arm.width, arm.height), "deferred_frames_total": 0}
        for capture in capture_names(arm):
            fields = state["arms"][arm.name]["report"][capture]
            if fields != expected:
                reasons.append(f"{arm.name}: report-{capture}.json pyramid fields {fields}, expected {expected}")
                break
    # Identity pairs and the reactive pair (byte comparison only).
    for first, second in IDENTITY.get(rig, []):
        plain = next(arm for arm in RIGS[rig] if arm.name == second)
        result = identity_of(outdir / first, outdir / second, [f"{capture}.pfm" for capture in capture_names(plain)])
        state["identity"][f"{first}/{second}"] = result
        if not result["equal"]:
            reasons.append(f"{first} differs from {second}: {', '.join(result['differing']) or 'no capture'}")
    if "reactive" in arms:
        folder = outdir / "reactive"
        pair = {"equal": False, "differing": ["reactive-on.pfm", "reactive-off.pfm"]}
        if (folder / "reactive-on.pfm").is_file() and (folder / "reactive-off.pfm").is_file():
            same = (folder / "reactive-on.pfm").read_bytes() == (folder / "reactive-off.pfm").read_bytes()
            pair = {"equal": same, "differing": [] if same else ["reactive-on.pfm", "reactive-off.pfm"]}
        state["identity"]["reactive-on/reactive-off"] = pair
        if not pair["equal"]:
            reasons.append("the reactive mask differs with and without --debug-opaque-pyramid")
        off = state["arms"]["reactive"]["report"]["reactive-off"]
        if any(off[key] != 0 for key in ("levels", "bytes", "deferred_frames_total")):
            reasons.append(f"the run without --debug-opaque-pyramid reports pyramid fields {off}, expected 0")
    # PYR-1 per judged arm (the numpy evaluator).
    for arm in arms.values():
        if arm.kind != "pyramid" or not arm.judged:
            continue
        result = run_compare(outdir / arm.name, arm.width, arm.height, process_timeout(budget, started))
        state["arms"][arm.name]["pyr1"] = result
        row = next((r for r in result.get("levels", []) if r.get("level") == 1), None)
        state["level1_above_fraction"][arm.name] = (row["above"] / row["texels"]) if row and row.get("texels") else None
        if not result.get("met"):
            reasons.append(f"{arm.name}: PYR-1 not met: " + "; ".join(str(f) for f in result.get("failures", [])[:3]))
    return (EXIT_FAILED if reasons else EXIT_MET), "; ".join(reasons)


# --- command line ---------------------------------------------------------------------------------------------------------------
def parse_arguments(argv):
    """(binary, outdir, rig, control) or an error text."""
    arguments = list(argv)
    control = None
    if "--control" in arguments:
        at = arguments.index("--control")
        if at + 1 >= len(arguments):
            return "--control needs a value"
        control = arguments[at + 1]
        del arguments[at:at + 2]
    if len(arguments) != 3:
        return "expected BINARY OUTDIR RIG"
    binary, outdir, rig = arguments
    if rig not in RIGS:
        return f"unknown rig {rig!r} (one of {', '.join(RIGS)})"
    if control is not None and control not in CONTROLS:
        return f"unknown control {control!r} (box)"
    if control is not None and rig != "levels":
        return "the control box is defined for the rig levels only"
    return binary, outdir, rig, control


def parse_budget():
    """The time budget in seconds, or an error text."""
    text = os.environ.get(BUDGET_VARIABLE)
    if text is None:
        return BUDGET_DEFAULT
    if not re.fullmatch(r"[0-9]+", text) or int(text) <= 0:
        return f"{BUDGET_VARIABLE} must be a positive integer, got {text!r}"
    return int(text)


def write_summary(outdir, state):
    folder = pathlib.Path(outdir)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(state, indent=2) + "\n")


def main(argv=None):
    parsed = parse_arguments(sys.argv[1:] if argv is None else argv)
    if isinstance(parsed, str):
        print(f"{USAGE}\nerror: {parsed}", file=sys.stderr)
        return EXIT_USAGE
    binary, outdir, rig, control = parsed
    budget = parse_budget()
    if isinstance(budget, str):
        print(f"{USAGE}\nerror: {budget}", file=sys.stderr)
        return EXIT_USAGE
    started = time.monotonic()
    state = new_state(rig, control, budget)
    crashed = False
    try:
        verdict, reason = run(binary, outdir, rig, control, budget, state, started)
    except InvalidRun as error:
        verdict, reason = EXIT_INVALID, str(error)
    except Exception as error:  # a crash of the backend is an invalid run (3), never a failed gate (1)
        verdict, reason, crashed = EXIT_INVALID, f"{type(error).__name__}: {error}", True
        print(f"pyramid rig {rig}: backend crashed: {reason}", file=sys.stderr)
    state["exit"] = verdict
    state["reason"] = reason
    state["elapsed_seconds"] = round(time.monotonic() - started, 2)
    try:
        write_summary(outdir, state)
    except Exception as write_error:  # a verdict without its evidence is an invalid run, whatever the verdict was
        print(f"pyramid: cannot write summary.json: {type(write_error).__name__}: {write_error}", file=sys.stderr)
        verdict = EXIT_INVALID
        reason = f"cannot write summary.json: {type(write_error).__name__}: {write_error}"
    if not crashed:
        name = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}[verdict]
        print(f"pyramid rig {rig}{' control ' + control if control else ''}: {name}" + (f": {reason}" if reason else ""))
    return verdict


if __name__ == "__main__":
    sys.exit(main())
